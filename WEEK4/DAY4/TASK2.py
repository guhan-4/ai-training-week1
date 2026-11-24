"""Extract structured data from eight local resumes using Ollama JSON mode.

Requires PyMuPDF and a local Ollama model. No OpenAI API key is used.
By default reads ../sample_resumes (next to this script's parent folder).
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

try:
    import pymupdf
except ImportError:
    raise SystemExit("PyMuPDF is required. Install with: python -m pip install PyMuPDF")

ROOT = Path(__file__).resolve().parent
PROMPT_FILE = ROOT / "resume_extraction_prompts" / "v1.txt"
SCHEMA = {
    "type":"object",
    "properties":{
        "candidate_name":{"type":["string","null"]},
        "skills":{"type":"array","items":{"type":"string"}},
        "years_of_experience":{"type":["integer","null"],"minimum":0},
        "education":{"type":"array","items":{"type":"string"}},
        "strengths":{"type":"array","items":{"type":"string"}},
        "gaps":{"type":"array","items":{"type":"string"}},
    },
    "required":["candidate_name","skills","years_of_experience","education","strengths","gaps"],
    "additionalProperties":False,
}
FIELDS = tuple(SCHEMA["required"])

# Hand-checked reference values for three generated dummy resumes.
# These are used for the manual audit only; remaining resumes are still extracted.
MANUAL_GOLD = {
    "resume_01.pdf": {"candidate_name":"Maya Chen", "skills":["Python","Django","PostgreSQL","Docker"],
        "years_of_experience":5, "education":["BSc Computer Science"], "strengths":[], "gaps":[]},
    "resume_02.pdf": {"candidate_name":"Noah Patel", "skills":["SQL","Excel","Power BI","Python"],
        "years_of_experience":3, "education":[], "strengths":[], "gaps":[]},
    "resume_03.pdf": {"candidate_name":"Leila Morgan", "skills":["Figma","prototyping","usability testing","accessibility"],
        "years_of_experience":6, "education":[], "strengths":["Led mobile redesign projects"], "gaps":[]},
}


def read_resume(path):
    """Read plain text or extract text from PDF with PyMuPDF; return cleaned text."""
    path = Path(path)
    if path.suffix.lower() == ".txt":
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    elif path.suffix.lower() == ".pdf":
        try:
            with pymupdf.open(path) as doc:
                text = "\n".join(page.get_text("text") for page in doc)
        except Exception as exc:
            raise ValueError(f"could not read PDF: {exc}") from exc
    else:
        raise ValueError(f"unsupported file type: {path.suffix}")
    text = re.sub(r"[\t ]+", " ", text.replace("\u00a0", " "))
    text = re.sub(r"(?im)^\s*(?:page\s*)?\d+(?:\s+of\s+\d+)?\s*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def validate_shape(data):
    """Simple standard-library validation of the declared JSON schema."""
    if not isinstance(data, dict) or set(data) != set(FIELDS):
        return False, "object must contain exactly the six schema keys"
    if data["candidate_name"] is not None and not isinstance(data["candidate_name"], str):
        return False, "candidate_name must be a string or null"
    if data["years_of_experience"] is not None and (
        type(data["years_of_experience"]) is not int or data["years_of_experience"] < 0
    ):
        return False, "years_of_experience must be a non-negative integer or null"
    for key in ("skills", "education", "strengths", "gaps"):
        if not isinstance(data[key], list) or not all(isinstance(x, str) for x in data[key]):
            return False, f"{key} must be an array of strings"
    return True, ""


def create_prompt_model(base_model, tag):
    system_prompt = PROMPT_FILE.read_text(encoding="utf-8-sig")
    modelfile = Path(tempfile.gettempdir()) / f"{tag}_Modelfile"
    modelfile.write_text(
        f'FROM {base_model}\nSYSTEM """\n{system_prompt}\n"""\nPARAMETER temperature 0\n',
        encoding="utf-8")
    proc = subprocess.run(["ollama", "create", tag, "-f", str(modelfile)],
                          capture_output=True, text=True, encoding="utf-8", timeout=1800)
    modelfile.unlink(missing_ok=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or "Ollama could not create the extraction model")
    return system_prompt


def extract_one(model, text):
    user_prompt = "Resume text follows. Extract only supported facts and return the requested JSON object.\n\n"
    user_prompt += text if text else "[NO TEXT COULD BE EXTRACTED FROM THIS FILE]"
    proc = subprocess.run(["ollama", "run", model, "--format", "json", user_prompt],
                          capture_output=True, text=True, encoding="utf-8", timeout=900)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or "Ollama inference failed")
    raw = proc.stdout.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return raw, None, f"invalid JSON: {exc.msg}"
    ok, error = validate_shape(data)
    return raw, data if ok else None, error


def compare_gold(data, gold):
    if data is None:
        return list(FIELDS)
    errors = []
    for key in FIELDS:
        actual, expected = data.get(key), gold[key]
        if key == "skills":
            same = {str(x).casefold() for x in actual} == {str(x).casefold() for x in expected}
        else:
            same = actual == expected
        if not same:
            errors.append(key)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=str(ROOT / "sample_resumes"),
                        help="Folder containing the eight PDF/TXT resumes")
    parser.add_argument("--model", default="llama3.2", help="Downloaded local Ollama model")
    args = parser.parse_args()
    if not shutil.which("ollama"):
        raise SystemExit("Ollama not found. Install Ollama and download a local model first.")
    folder = Path(args.input_dir)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".pdf", ".txt"))
    if len(files) != 8:
        raise SystemExit(f"Expected 8 PDF/TXT resumes in {folder}; found {len(files)}")

    tag = "resume-extract-v1"
    create_prompt_model(args.model, tag)
    results = {"model":args.model, "temperature":0, "prompt_version":"v1",
               "prompt_file":str(PROMPT_FILE), "json_schema":SCHEMA, "resumes":[]}
    try:
        for path in files:
            try:
                text = read_resume(path)
                read_error = None if text else "no text found (scanned/image-only or blank PDF)"
            except ValueError as exc:
                text, read_error = "", str(exc)
            raw, extracted, validation_error = extract_one(tag, text)
            row = {"file":path.name, "characters":len(text), "read_error":read_error,
                   "raw_response":raw, "data":extracted, "validation_error":validation_error}
            if path.name in MANUAL_GOLD:
                row["manual_field_errors"] = compare_gold(extracted, MANUAL_GOLD[path.name])
            results["resumes"].append(row)
            if validation_error:
                print(f"{path.name}: Error - {validation_error}")
            else:
                print(f"{path.name}: {json.dumps(extracted, ensure_ascii=False)}")
    finally:
        subprocess.run(["ollama", "rm", tag], capture_output=True, text=True,
                       encoding="utf-8", timeout=120)

    audited = [r for r in results["resumes"] if "manual_field_errors" in r]
    error_count = sum(len(r["manual_field_errors"]) for r in audited)
    results["manual_audit"] = {"files":[r["file"] for r in audited], "fields_checked":len(audited)*len(FIELDS),
                                "field_error_count":error_count}
    json_path = ROOT / "resume_extraction_results.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nManual audit: {error_count} field error(s) across {len(audited)} resumes "
          f"({len(audited)*len(FIELDS)} fields checked). Details: {json_path}")

if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        raise SystemExit("Error: " + str(exc))
