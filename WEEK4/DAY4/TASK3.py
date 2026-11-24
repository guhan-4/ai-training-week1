"""Validate local-LLM resume extraction with Pydantic retries and token logs.

Requires Ollama with a local model and Pydantic v2. No OpenAI API key is used.
Runs one messy and one empty resume, with at most three total model attempts each.
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

try:
    from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, ValidationError
except ImportError:
    raise SystemExit("Pydantic v2 required: python -m pip install 'pydantic>=2'")

ROOT = Path(__file__).resolve().parent
MAX_ATTEMPTS = 3

class ResumeData(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_name: StrictStr | None
    skills: list[StrictStr] = Field(min_length=1)
    years_of_experience: StrictInt | None = Field(ge=0, le=50)
    education: list[StrictStr] = Field(default_factory=list)
    strengths: list[StrictStr] = Field(default_factory=list)
    gaps: list[StrictStr] = Field(default_factory=list)

SYSTEM_PROMPT = """You are a careful resume information extractor.
Return exactly one JSON object with keys candidate_name, skills, years_of_experience, education, strengths, gaps.
Use only facts supported by the resume. candidate_name may be null. skills must contain at least one explicit skill. years_of_experience must be an integer from 0 to 50, or null only if it cannot be determined. Do not add other keys or markdown."""

TEST_RESUMES = {
    "messy_resume": """JORDAN LEE | Senior Software Developer\nPhone: 555-0100 | Email: jordan@example.invalid\n\nTOTAL PROFESSIONAL EXPERIENCE: 61 years. Recent role: software developer, 2018-2024. Skills include Python, SQL, and Git. Education: BSc Information Systems.\n\nNotes: copied formatting is inconsistent; extract the stated facts.""",
    "empty_resume": "",
}


def token_counts(text):
    """Fallback token estimate used only if Ollama CLI metrics are unavailable."""
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def run_ollama(model, prompt):
    proc = subprocess.run(["ollama", "run", "--verbose", model, prompt],
                          capture_output=True, text=True, encoding="utf-8", timeout=900)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or "Ollama inference failed")
    metrics_text = proc.stdout + "\n" + proc.stderr
    input_match = re.search(r"prompt eval count:\s*(\d+)", metrics_text, re.I)
    output_match = re.search(r"^\s*eval count:\s*(\d+)", metrics_text, re.I | re.M)
    usage = {
        "input_tokens": int(input_match.group(1)) if input_match else token_counts(prompt),
        "output_tokens": int(output_match.group(1)) if output_match else token_counts(proc.stdout),
        "estimated": not (input_match and output_match),
    }
    return proc.stdout.strip(), usage


def validation_errors(exc):
    # Keep feedback compact and readable for the next model attempt.
    return "\n".join(
        f"- {'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
        for item in exc.errors()
    )


def extract_with_retry(model, resume_text, case_name, log_path):
    previous_output = None
    previous_error = None
    attempts = []
    for attempt_no in range(1, MAX_ATTEMPTS + 1):
        prompt = SYSTEM_PROMPT + "\n\nResume text:\n" + (resume_text if resume_text.strip() else "[EMPTY RESUME]")
        if previous_error:
            prompt += (
                "\n\nYour previous response failed Pydantic validation. Fix it using the feedback below. "
                "Return only the corrected JSON object. Do not invent missing facts. If a stated years value "
                "is outside the allowed 0-to-50 range, represent it as null rather than changing or capping it.\n"
                f"Validation errors:\n{previous_error}\nPrevious response:\n{previous_output}"
            )
        raw, usage = run_ollama(model, prompt)
        record = {"timestamp_utc":datetime.now(timezone.utc).isoformat(), "case":case_name,
                  "attempt":attempt_no, "token_usage":usage, "raw_output":raw}
        try:
            parsed = ResumeData.model_validate_json(raw)
            record["status"] = "success"
            record["validation_errors"] = []
            result = parsed.model_dump()
            attempts.append(record)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{case_name} Attempt {attempt_no}: success | tokens: {usage}")
            return {"status":"success", "attempts":attempt_no, "data":result, "validation_errors":[]}, attempts
        except ValidationError as exc:
            previous_output = raw
            previous_error = validation_errors(exc)
            record["status"] = "validation_error"
            record["validation_errors"] = [item["msg"] for item in exc.errors()]
            attempts.append(record)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{case_name} Attempt {attempt_no}: validation error | tokens: {usage}")
            for message in record["validation_errors"]:
                print("  " + message)

    failure = {"status":"failure", "attempts":MAX_ATTEMPTS,
               "message":f"Resume output failed validation after {MAX_ATTEMPTS} attempts.",
               "validation_errors":attempts[-1]["validation_errors"], "data":None}
    return failure, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="llama3.2", help="Installed local Ollama model")
    parser.add_argument("--log", default="attempt_log.jsonl", help="JSONL attempt log path")
    args = parser.parse_args()
    if not shutil.which("ollama"):
        raise SystemExit("Ollama not found. Install Ollama and download a local model first.")

    tag = "resume-validation-t0"
    with tempfile.TemporaryDirectory(prefix="resume_validation_") as temp:
        modelfile = Path(temp) / "Modelfile"
        modelfile.write_text(
            f'FROM {args.model}\nSYSTEM """\n{SYSTEM_PROMPT}\n"""\nPARAMETER temperature 0\n',
            encoding="utf-8")
        create = subprocess.run(["ollama", "create", tag, "-f", str(modelfile)],
                                capture_output=True, text=True, encoding="utf-8", timeout=1800)
        if create.returncode:
            raise SystemExit(create.stderr.strip() or "Could not prepare the local model")
        log_path = Path(args.log).resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")
        results = {"model":args.model, "temperature":0, "max_attempts":MAX_ATTEMPTS,
                   "results":{}, "attempt_log":str(log_path)}
        try:
            for case_name, text in TEST_RESUMES.items():
                result, _ = extract_with_retry(tag, text, case_name, log_path)
                results["results"][case_name] = result
                print(f"{case_name} final: {json.dumps(result, ensure_ascii=False)}")
        finally:
            subprocess.run(["ollama", "rm", tag], capture_output=True, text=True,
                           encoding="utf-8", timeout=120)
    results_path = Path("validation_results.json").resolve()
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAttempt log: {log_path}")
    print(f"Final results: {results_path}")

if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        raise SystemExit("Error: " + str(exc))
