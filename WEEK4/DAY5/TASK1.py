"""AI Resume Analyzer API using the Gemini Developer API free tier."""
from __future__ import annotations

import os
import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
logger = logging.getLogger("uvicorn.error")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "5"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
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
    version="1.1.0",
    description=("Compare resume text or a PDF/TXT upload with a job description. "
                 "POST /analyze accepts multipart fields `resume_file` or `resume_text` and `job_description`."),
)

@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(status_code=503, detail="Server is not configured with a Gemini API key.")
    return genai.Client(api_key=key)


def extract_resume(data: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise HTTPException(status_code=415, detail="Unsupported file type. Upload a .pdf or .txt file.")
    if suffix == ".txt":
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(status_code=422, detail="Text file must use UTF-8 encoding.")
    else:
        if not data.startswith(b"%PDF-"):
            raise HTTPException(status_code=415, detail="File extension is .pdf but the content is not a PDF.")
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                text = "\n".join(page.get_text("text") for page in pdf)
        except Exception:
            raise HTTPException(status_code=422, detail="Could not read PDF. Check that it is valid and not encrypted.")
        if not text.strip():
            raise HTTPException(status_code=422, detail="PDF has no selectable text; scanned PDFs require OCR before analysis.")
    cleaned = "\n".join(line.strip() for line in text.replace("\u00a0", " ").splitlines() if line.strip())
    if not cleaned:
        raise HTTPException(status_code=422, detail="Resume contains no readable text.")
    return cleaned

@app.get("/health", tags=["health"], summary="Health check")
async def health() -> dict[str, str]:
    return {"status": "ok"}

@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    tags=["analysis"],
    summary="Analyze a resume against a job description",
    description=("Submit exactly one of `resume_file` (.pdf/.txt) or `resume_text`, "
                 "plus `job_description`. Example text: Jordan Lee, Python developer with 4 years; "
                 "skills Python, FastAPI, SQL. Example job: Python developer; required Python, REST APIs, SQL."),
)
async def analyze(
    job_description: Annotated[str, Form(description="Target job description")],
    resume_file: Annotated[UploadFile | None, File(description="PDF or UTF-8 TXT resume")] = None,
    resume_text: Annotated[str | None, Form(description="Plain-text resume instead of a file")] = None,
) -> AnalyzeResponse:
    if resume_file is not None and resume_text is not None:
        raise HTTPException(status_code=400, detail="Send either resume_file or resume_text, not both.")
    if resume_file is None and (resume_text is None or not resume_text.strip()):
        raise HTTPException(status_code=400, detail="Provide a resume_file upload or non-empty resume_text.")
    if not job_description.strip():
        raise HTTPException(status_code=400, detail="job_description is required and cannot be empty.")
    if len(job_description) > MAX_JOB_DESCRIPTION_CHARS:
        raise HTTPException(status_code=413, detail=f"job_description exceeds {MAX_JOB_DESCRIPTION_CHARS} characters.")

    if resume_file is not None:
        content = await resume_file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Resume file exceeds the {MAX_UPLOAD_MB} MB limit.")
        resume = extract_resume(content, resume_file.filename or "")
    else:
        assert resume_text is not None
        if len(resume_text.encode("utf-8")) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"resume_text exceeds the {MAX_UPLOAD_MB} MB limit.")
        resume = resume_text.strip()

    prompt = f"JOB DESCRIPTION:\n{job_description.strip()}\n\nRESUME:\n{resume}"
    try:
        response = await get_client().aio.models.generate_content(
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
            raise ValueError("Gemini returned no text")
        result = ModelResult.model_validate_json(response.text)
    except HTTPException:
        raise
    except Exception as exc:
        status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        # Log only exception class and HTTP status; never log the key, resume, or request.
        logger.error("Gemini request failed: error_type=%s status=%s", type(exc).__name__, status)
        if status == 429:
            raise HTTPException(status_code=429, detail="Gemini free-tier quota reached. Try again after the quota resets.")
        if status == 503:
            raise HTTPException(status_code=503, detail="Gemini is temporarily unavailable or overloaded. Retry later.")
        if status in (401, 403):
            raise HTTPException(status_code=503, detail="Gemini rejected the key or project. Check GEMINI_API_KEY and API access.")
        if status == 400:
            raise HTTPException(status_code=502, detail="Gemini rejected the model or request schema. Check GEMINI_MODEL and update google-genai.")
        raise HTTPException(status_code=502, detail="Resume analysis failed. Check the Uvicorn terminal for the safe error type and status.")

    usage = response.usage_metadata
    if usage is None:
        raise HTTPException(status_code=502, detail="Gemini response did not include token usage.")
    input_tokens = int(usage.prompt_token_count or 0)
    output_tokens = int(usage.candidates_token_count or 0)
    total_tokens = int(usage.total_token_count or (input_tokens + output_tokens))
    return AnalyzeResponse(
        **result.model_dump(),
        token_usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens),
        estimated_cost_usd=0.0,
        cost_basis="Gemini API Free Tier estimate; assumes request remains within free quota and billing is not enabled.",
    )
