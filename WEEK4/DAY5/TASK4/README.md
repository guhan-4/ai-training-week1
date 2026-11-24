# AI Resume Analyzer

An educational FastAPI service that compares a resume with a job description. It returns a structured skill match, an advisory score, concise reasoning, and token usage. Use dummy or consented resume data only.

## Purpose

The analyzer accepts either resume text or a PDF/TXT upload and checks it against a supplied job description. It is a learning project; it does not make hiring decisions.

## Architecture

1. FastAPI accepts multipart form data at `POST /analyze` and validates that exactly one resume input was provided.
2. The API checks upload type and size, extracts selectable text from PDFs with PyMuPDF, and counts resume tokens with Gemini.
3. A system prompt asks Gemini for structured JSON with candidate name, score, matched skills, missing skills, and reasoning.
4. Pydantic validates the model output before the API returns JSON, token usage, and an estimated cost.
5. Timeouts and transient model errors are retried. Responses include an `X-Request-ID` for log tracing.

## Setup

Use the Python environment and project folder that contain `TASK3.py`.

```powershell
& 'C:\Users\Lenovo\AppData\Local\Python\pythoncore-3.15-64\python.exe' -m pip install fastapi 'uvicorn[standard]' google-genai python-dotenv python-multipart PyMuPDF
```

Copy `.env.example` to `.env` beside `TASK3.py`, then replace the placeholder with a key from Google AI Studio. Keep `.env` private and out of Git. Model availability and free-tier quota depend on your Google AI Studio project; check the model name shown as available to your key.

## Run

Start the API from the directory containing `TASK3.py`:

```powershell
& 'C:\Users\Lenovo\AppData\Local\Python\pythoncore-3.15-64\python.exe' -m uvicorn TASK3:app --reload
```

Open `http://127.0.0.1:8000/docs`. Use `GET /health` to check that the server is running and `POST /analyze` to submit a resume and job description.

## Example request

Upload a UTF-8 text resume named `resume.txt`:

```powershell
curl.exe -X POST 'http://127.0.0.1:8000/analyze' `
  -H 'accept: application/json' `
  -F 'job_description=Python developer; required skills: Python, REST APIs, SQL.' `
  -F 'resume_file=@resume.txt;type=text/plain'
```

Or send resume text instead of a file:

```powershell
curl.exe -X POST 'http://127.0.0.1:8000/analyze' `
  -H 'accept: application/json' `
  -F 'job_description=Python developer; required skills: Python, REST APIs, SQL.' `
  -F 'resume_text=Jordan Lee, Python developer with 4 years of experience; skills: Python, FastAPI, SQL.'
```

The response includes `candidate_name`, `score`, `matched_skills`, `missing_skills`, `reasoning`, `token_usage`, `estimated_cost_usd`, and `cost_basis`.

## Limitations

- The score is an LLM estimate, not a calibrated probability or hiring decision; results can vary between runs.
- The model can miss information, misread context, or return an incorrect match. Review the resume and job criteria manually.
- Scanned/image-only PDFs do not contain selectable text and need OCR before upload.
- Upload size and resume-token limits apply. Gemini free-tier quotas and model availability can change; transient provider errors can still prevent a request from completing.
- The cost field is an estimate based on the free-tier assumption. It is not a billing guarantee if the project has billing enabled.

## Fairness note

Resume scoring can reflect bias in model training data and may treat names, schools, career gaps, or writing style as proxies for protected traits. Do not use this score to automatically reject or rank candidates. Keep demographic details out of scoring inputs where possible, evaluate the system on diverse, consented test data, and have a qualified human review the original resume and job-related evidence before making decisions.

## Task 3 evaluation

Run the mocked tests and coverage using the commands in [TESTING.md](TESTING.md). The golden-set evaluator uses live Gemini calls and reports measured precision, recall, exact skill-set accuracy, and score variation; do not substitute example metrics for your actual run.
