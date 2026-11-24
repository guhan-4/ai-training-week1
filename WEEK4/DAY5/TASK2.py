"""AI Resume Analyzer API with retries, timeouts, token limits, and request IDs."""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Awaitable, Callable, TypeVar

import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
logger = logging.getLogger("uvicorn.error")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "5"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_RESUME_TOKENS = int(os.getenv("MAX_RESUME_TOKENS", "12000"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
MAX_ATTEMPTS = 3
MAX_JOB_DESCRIPTION_CHARS = 20_000

SYSTEM_PROMPT = """You are an AI resume analyzer. Compare the supplied resume with the job description.
Extract the candidate name when stated and evaluate only job-related evidence. Score from 0 to 100 based on explicit evidence of required skills and qualifications. List requirements supported by the resume as matched_skills and requirements not evidenced by the resume as missing_skills. Do not infer or invent facts. If the name is absent, use null. Keep reasoning concise, factual, and tied to the supplied text. The score is advisory and is not a hiring decision."""


class ModelResult(BaseModel):
    candidate_name: str | None
    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str


class TokenUsage(BaseModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class AnalyzeResponse(ModelResult):
    token_usage: TokenUsage
    estimated_cost_usd: float = Field(ge=0)
    cost_basis: str


app = FastAPI(
    title="AI Resume Analyzer (Gemini Free Tier)",
    version="1.2.0",
    description=(
        "Compare resume text or a PDF/TXT upload with a job description. "
        "POST /analyze accepts resume_file or resume_text and job_description."
    ),
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Add a request ID to responses and use it in server logs."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(
            status_code=503,
            detail="Analyzer is not configured. Set GEMINI_API_KEY and restart the server.",
        )

    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=int(LLM_TIMEOUT_SECONDS * 1000)
        ),
    )


def extract_resume(data: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()

    if suffix not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a .pdf or .txt file.",
        )

    if suffix == ".txt":
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=422,
                detail="Text file must use UTF-8 encoding.",
            )
    else:
        if not data.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=415,
                detail="File extension is .pdf but the content is not a PDF.",
            )

        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                text = "\n".join(page.get_text("text") for page in pdf)
        except Exception:
            raise HTTPException(
                status_code=422,
                detail="Could not read PDF. Check that it is valid and not encrypted.",
            )

        if not text.strip():
            raise HTTPException(
                status_code=422,
                detail="PDF has no selectable text; scanned PDFs require OCR before analysis.",
            )

    cleaned = "\n".join(
        line.strip()
        for line in text.replace("\u00a0", " ").splitlines()
        if line.strip()
    )

    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail="Resume contains no readable text.",
        )

    return cleaned


def status_code_from_error(exc: Exception) -> int | None:
    """Find an HTTP status code in common Google SDK/httpx errors."""
    values = (
        getattr(exc, "code", None),
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    )

    for value in values:
        try:
            number = int(value)
            if 100 <= number <= 599:
                return number
        except (TypeError, ValueError):
            pass

    label = str(getattr(exc, "status", "")).upper()

    if "RESOURCE_EXHAUSTED" in label or "RATE_LIMIT" in label:
        return 429
    if "UNAVAILABLE" in label or "SERVICE_UNAVAILABLE" in label:
        return 503

    return None


T = TypeVar("T")


async def retry_llm(
    operation: Callable[[], Awaitable[T]],
    request_id: str,
) -> T:
    """Retry timeouts, rate limits, server errors, and malformed model output."""
    last_error: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return await asyncio.wait_for(
                operation(),
                timeout=LLM_TIMEOUT_SECONDS,
            )
        except HTTPException:
            raise
        except Exception as exc:
            last_error = exc
            status = status_code_from_error(exc)
            is_timeout = (
                isinstance(exc, (asyncio.TimeoutError, TimeoutError))
                or "timeout" in type(exc).__name__.lower()
            )

            retryable = (
                is_timeout
                or isinstance(exc, (ValueError, ValidationError))
                or status == 429
                or (status is not None and status >= 500)
            )

            logger.warning(
                "LLM attempt failed request_id=%s attempt=%s/%s "
                "error_type=%s upstream_status=%s",
                request_id,
                attempt,
                MAX_ATTEMPTS,
                type(exc).__name__,
                status,
            )

            if not retryable or attempt == MAX_ATTEMPTS:
                break

            await asyncio.sleep(0.4 * attempt)

    assert last_error is not None
    status = status_code_from_error(last_error)
    is_timeout = (
        isinstance(last_error, (asyncio.TimeoutError, TimeoutError))
        or "timeout" in type(last_error).__name__.lower()
    )

    if is_timeout:
        raise HTTPException(
            status_code=503,
            detail="The resume analysis timed out after retries. Try again shortly.",
        )

    if status == 429:
        raise HTTPException(
            status_code=503,
            detail="The model is busy or its free-tier quota is exhausted. Retry later.",
        )

    if status is not None and status >= 500:
        raise HTTPException(
            status_code=503,
            detail="The model service is temporarily unavailable. Retry later.",
        )

    if isinstance(last_error, (ValueError, ValidationError)):
        raise HTTPException(
            status_code=502,
            detail="The model returned invalid structured output after retries. Try again.",
        )

    if status in (401, 403):
        raise HTTPException(
            status_code=503,
            detail="The model rejected the configured key or project. Check GEMINI_API_KEY.",
        )

    raise HTTPException(
        status_code=502,
        detail="Resume analysis failed after retries. Try again or check the server configuration.",
    )


@app.get("/health", tags=["health"], summary="Health check")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    tags=["analysis"],
    summary="Analyze a resume against a job description",
    description=(
        "Submit exactly one of resume_file (.pdf/.txt) or resume_text, "
        "plus job_description. A 413 response means the resume exceeds "
        "MAX_RESUME_TOKENS."
    ),
)
async def analyze(
    request: Request,
    job_description: Annotated[str, Form(description="Target job description")],
    resume_file: Annotated[
        UploadFile | None,
        File(description="PDF or UTF-8 TXT resume"),
    ] = None,
    resume_text: Annotated[
        str | None,
        Form(description="Plain-text resume instead of a file"),
    ] = None,
) -> AnalyzeResponse:
    request_id = request.state.request_id

    if resume_file is not None and resume_text is not None:
        raise HTTPException(
            status_code=400,
            detail="Send either resume_file or resume_text, not both.",
        )

    if resume_file is None and (resume_text is None or not resume_text.strip()):
        raise HTTPException(
            status_code=400,
            detail="Provide a resume_file upload or non-empty resume_text.",
        )

    if not job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="job_description is required and cannot be empty.",
        )

    if len(job_description) > MAX_JOB_DESCRIPTION_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"job_description exceeds {MAX_JOB_DESCRIPTION_CHARS} characters.",
        )

    if resume_file is not None:
        content = await resume_file.read(MAX_UPLOAD_BYTES + 1)

        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Resume file exceeds the {MAX_UPLOAD_MB} MB limit.",
            )

        resume = extract_resume(content, resume_file.filename or "")
    else:
        assert resume_text is not None

        if len(resume_text.encode("utf-8")) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"resume_text exceeds the {MAX_UPLOAD_MB} MB limit.",
            )

        resume = resume_text.strip()

    client = get_client()

    # Use Gemini's tokenizer to enforce the resume token limit.
    try:
        count = await retry_llm(
            lambda: client.aio.models.count_tokens(
                model=MODEL,
                contents=resume,
            ),
            request_id,
        )
    except HTTPException as exc:
        logger.error(
            "Token count failed request_id=%s status=%s",
            request_id,
            exc.status_code,
        )
        raise

    resume_tokens = int(count.total_tokens or 0)

    if resume_tokens > MAX_RESUME_TOKENS:
        logger.info(
            "Resume rejected request_id=%s resume_tokens=%s limit=%s",
            request_id,
            resume_tokens,
            MAX_RESUME_TOKENS,
        )
        raise HTTPException(
            status_code=413,
            detail=(
                f"Resume is {resume_tokens} tokens; the limit is "
                f"{MAX_RESUME_TOKENS}. Shorten the resume and retry."
            ),
        )

    prompt = (
        f"JOB DESCRIPTION:\n{job_description.strip()}"
        f"\n\nRESUME:\n{resume}"
    )

    async def generate_and_validate() -> tuple[object, ModelResult]:
        response = await client.aio.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0,
                response_mime_type="application/json",
                response_schema=ModelResult,
            ),
        )

        if not response.text:
            raise ValueError("Model returned an empty response")

        result = ModelResult.model_validate_json(response.text)
        return response, result

    try:
        response, result = await retry_llm(
            generate_and_validate,
            request_id,
        )
    except HTTPException as exc:
        logger.error(
            "Analysis failed request_id=%s status=%s",
            request_id,
            exc.status_code,
        )
        raise

    usage = response.usage_metadata

    if usage is None:
        logger.error("Missing token usage request_id=%s", request_id)
        raise HTTPException(
            status_code=502,
            detail="The model response omitted token usage. Try again.",
        )

    input_tokens = int(usage.prompt_token_count or 0)
    total_tokens = int(
        usage.total_token_count
        or (input_tokens + int(usage.candidates_token_count or 0))
    )
    output_tokens = max(0, total_tokens - input_tokens)

    logger.info(
        "Analysis succeeded request_id=%s resume_tokens=%s",
        request_id,
        resume_tokens,
    )

    return AnalyzeResponse(
        **result.model_dump(),
        token_usage=TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        ),
        estimated_cost_usd=0.0,
        cost_basis=(
            "Gemini API Free Tier estimate; assumes request remains within "
            "free quota and billing is not enabled."
        ),
    )