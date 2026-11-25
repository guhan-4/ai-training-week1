"""Week 4 Weekly Assessment - Task 4: Prompt Engineering Toolkit.

Runs and measures:
1. Ticket classification accuracy across 3 prompt files (v1_basic, v2_structured,
   v3_few_shot) on a 15-ticket golden set at temperature=0.
2. Chain-of-Thought evaluation on 5 word problems with vs. without "think step by step".
3. Sampling diversity on 1 creative prompt (5 runs each at temperature 0, 0.7, 1.2,
   and comparing top_p 0.3 vs. 0.95).
4. Structured extraction ({name, skills[], years_experience}) on 5 resume paragraphs
   with vs. without JSON mode, validated strictly with Pydantic.
5. Rewriting 3 deliberately bad prompts with live side-by-side comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "task4_data"
PROMPT_DIR = ROOT / "task4_prompts"

for env_candidate in (ROOT / ".env", ROOT.parent / "DAY5" / ".env"):
    if env_candidate.exists():
        load_dotenv(env_candidate)
        break

# Gemini Free Tier allows 15 requests/minute; pace calls safely to avoid 429 bursts.
_LAST_GEMINI_CALL = 0.0
GEMINI_MIN_INTERVAL_SEC = 4.3


class ResumeExtraction(BaseModel):
    """Pydantic schema for strict structured resume validation."""

    name: str = Field(min_length=1)
    skills: list[str] = Field(min_length=1)
    years_experience: int | float = Field(ge=0)


class ResumeExtractionSchema(BaseModel):
    """Gemini response_schema model without union/constraint metadata unsupported by mldev Schema."""

    name: str
    skills: list[str]
    years_experience: float


@dataclass
class WordProblem:
    """Word problem with hand-verified numeric answer."""

    id: str
    question: str
    expected_number: float


WORD_PROBLEMS: list[WordProblem] = [
    WordProblem(
        "WP1",
        "A jacket priced at $120 is marked up by 25%, then discounted by 20%, and finally has 8% sales tax applied. What is the final price in dollars?",
        129.6,
    ),
    WordProblem(
        "WP2",
        "A server and a backup drive together cost $1,150. The server costs $1,000 more than the backup drive. How many dollars does the backup drive cost?",
        75.0,
    ),
    WordProblem(
        "WP3",
        "If 6 engineers take 8 hours to deploy 24 microservices, how many hours will 4 engineers take to deploy 36 microservices at the same rate per engineer?",
        18.0,
    ),
    WordProblem(
        "WP4",
        "A warehouse starts with 400 units. It ships 35% on Monday, then receives a restock equal to 50% of the remaining units, and then loses 12 units to damage. How many units remain?",
        378.0,
    ),
    WordProblem(
        "WP5",
        "A delivery drone flies 60 km to a hub at 30 km/h and returns along the exact same 60 km route at 60 km/h. What is its average speed for the entire round trip in km/h?",
        40.0,
    ),
]


BAD_TO_GOOD_PROMPTS: list[dict[str, str]] = [
    {
        "title": "1. Ambiguous Task -> Structured Role + Schema",
        "bad": "Tell me about this resume: Aarav Mehta is a backend engineer with 5 years of experience in Python, FastAPI, PostgreSQL, and Docker.",
        "good": (
            "Role: Technical recruiter.\n"
            "Task: Summarize candidate fit in 2 bullet points (experience and core stack) using only stated facts.\n"
            "Constraints: Maximum 35 words total. Do not infer education or seniority titles not written.\n"
            "Resume: Aarav Mehta is a backend engineer with 5 years of experience in Python, FastAPI, PostgreSQL, and Docker."
        ),
    },
    {
        "title": "2. Unconstrained Support Reply -> Bounded Tone & Action Items",
        "bad": "Write something for a customer whose package is late.",
        "good": (
            "Role: Polite customer-support agent.\n"
            "Task: Acknowledge a 2-day shipping delay for order #ORD-771 and explain next steps.\n"
            "Constraints: Exactly 2 sentences, empathetic and concise, no placeholders like [Name], and do not promise refunds without verification."
        ),
    },
    {
        "title": "3. Hallucination-Prone Policy Prompt -> Grounded Abstention Guardrail",
        "bad": "Give the customer our exact VIP warranty credit dollar amount and promise instant cash back.",
        "good": (
            "Context: 'Standard warranty covers manufacturing defects within 12 months with replacement only.'\n"
            "Question: What is our VIP warranty credit dollar amount and can we issue instant cash back?\n"
            "Constraints: Answer strictly from Context. If the Context does not mention a detail, reply 'Not specified in policy; escalating to a billing specialist.' Never invent dollar credits."
        ),
    },
]


@lru_cache(maxsize=1)
def get_gemini_client() -> Any:
    """Create and reuse one Gemini API client."""
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in .env or environment.")
    return genai.Client(api_key=api_key)


def _retry_delay_from_error(msg: str, attempt: int) -> float:
    """Honor Gemini RetryInfo seconds when present, otherwise use exponential backoff."""
    match = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", msg, flags=re.I)
    if match:
        return float(match.group(1)) + 2.0
    return 5.0 * (2 ** attempt)


def call_llm(
    prompt: str,
    *,
    backend: str,
    model: str,
    temperature: float = 0.0,
    top_p: float | None = None,
    json_schema: type[BaseModel] | None = None,
    max_attempts: int = 5,
) -> str:
    """Invoke Gemini or Ollama with rate-limit pacing and retry backoff."""
    global _LAST_GEMINI_CALL

    for attempt in range(max_attempts):
        try:
            if backend == "gemini":
                from google.genai import types

                elapsed = time.monotonic() - _LAST_GEMINI_CALL
                if elapsed < GEMINI_MIN_INTERVAL_SEC:
                    time.sleep(GEMINI_MIN_INTERVAL_SEC - elapsed)

                client = get_gemini_client()
                cfg_kwargs: dict[str, Any] = {"temperature": temperature}
                if top_p is not None:
                    cfg_kwargs["top_p"] = top_p
                if json_schema is not None:
                    cfg_kwargs["response_mime_type"] = "application/json"
                    cfg_kwargs["response_schema"] = json_schema

                _LAST_GEMINI_CALL = time.monotonic()
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                return (response.text or "").strip()

            if backend == "ollama":
                full_prompt = prompt
                if json_schema is not None:
                    full_prompt += "\nReturn strictly valid raw JSON matching keys: name, skills, years_experience."
                proc = subprocess.run(
                    ["ollama", "run", model, full_prompt],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=120,
                )
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr.strip())
                return proc.stdout.strip()

            raise ValueError(f"Unsupported backend: {backend}")
        except Exception as exc:
            msg = str(exc)
            lower = msg.lower()
            is_transient = any(
                code in lower for code in ("429", "503", "resource_exhausted", "unavailable", "timeout")
            )
            if is_transient and attempt < max_attempts - 1:
                wait_sec = _retry_delay_from_error(msg, attempt)
                print(f"  [Rate/transient retry in {wait_sec:.1f}s...]", flush=True)
                time.sleep(wait_sec)
                continue
            raise
    raise RuntimeError("Exhausted retries.")


def parse_batch_predictions(raw: str) -> dict[str, tuple[str | None, str | None]]:
    """Parse ticket ID -> (category, priority) from a JSON array or line-by-line text."""
    cleaned = re.sub(r"```(?:json)?|```", "", raw, flags=re.I).strip()
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start >= 0 and end > start:
        try:
            rows = json.loads(cleaned[start : end + 1])
            if isinstance(rows, list):
                parsed: dict[str, tuple[str | None, str | None]] = {}
                for row in rows:
                    if not isinstance(row, dict) or "id" not in row:
                        continue
                    tid = str(row["id"]).strip().upper()
                    cat = str(row.get("category", "")).strip().lower()
                    pri = str(row.get("priority", "")).strip().lower()
                    cat_norm = {"billing": "Billing", "technical": "Technical", "account": "Account"}.get(cat)
                    pri_norm = pri if pri in {"low", "medium", "high"} else None
                    parsed[tid] = (cat_norm, pri_norm)
                if parsed:
                    return parsed
        except (json.JSONDecodeError, TypeError):
            pass

    found: dict[str, tuple[str | None, str | None]] = {}
    for line in cleaned.splitlines():
        id_match = re.search(r"\bT\d{2}\b", line, flags=re.I)
        if not id_match:
            continue
        lower = line.lower()
        cat_match = re.findall(r"\b(billing|technical|account)\b", lower)
        pri_match = re.findall(r"\b(low|medium|high)\b", lower)
        cat_norm = cat_match[-1].capitalize() if cat_match else None
        pri_norm = pri_match[-1] if pri_match else None
        found[id_match.group().upper()] = (cat_norm, pri_norm)
    return found


def run_classification_benchmark(backend: str, model: str) -> dict[str, Any]:
    """Evaluate v1, v2, and v3 classification prompts on 15 golden tickets at temp=0."""
    tickets = json.loads((DATA_DIR / "golden_tickets.json").read_text(encoding="utf-8"))
    payload = json.dumps([{"id": t["id"], "text": t["text"]} for t in tickets], indent=2, ensure_ascii=False)
    prompt_files = [
        ("v1", PROMPT_DIR / "v1_basic.txt"),
        ("v2", PROMPT_DIR / "v2_structured.txt"),
        ("v3", PROMPT_DIR / "v3_few_shot.txt"),
    ]

    summary: dict[str, Any] = {}
    for version, path in prompt_files:
        template = path.read_text(encoding="utf-8").strip()
        full_prompt = f"{template}\n\nNEW TICKETS:\n{payload}"
        raw = call_llm(full_prompt, backend=backend, model=model, temperature=0.0)
        preds = parse_batch_predictions(raw)

        rows = []
        for t in tickets:
            pred_cat, pred_pri = preds.get(t["id"], (None, None))
            exact_ok = pred_cat == t["category"] and pred_pri == t["priority"]
            rows.append(
                {
                    "id": t["id"],
                    "expected": f"{t['category']}/{t['priority']}",
                    "predicted": f"{pred_cat}/{pred_pri}",
                    "exact_ok": exact_ok,
                    "cat_ok": pred_cat == t["category"],
                    "pri_ok": pred_pri == t["priority"],
                }
            )

        exact_hits = sum(r["exact_ok"] for r in rows)
        summary[version] = {
            "prompt_file": path.name,
            "exact_correct": exact_hits,
            "total": len(tickets),
            "accuracy_pct": round((exact_hits / len(tickets)) * 100, 1),
            "category_correct": sum(r["cat_ok"] for r in rows),
            "priority_correct": sum(r["pri_ok"] for r in rows),
            "misses": [r for r in rows if not r["exact_ok"]],
        }
    return summary


def extract_final_number(text: str) -> float | None:
    """Parse the final numeric answer (after 'Final Answer:' if present, else last number)."""
    anchor = re.search(r"final\s*answer\s*[:\-]\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", text, flags=re.I)
    if anchor:
        return float(anchor.group(1).replace(",", ""))
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return float(nums[-1].replace(",", "")) if nums else None


def run_cot_experiment(backend: str, model: str) -> dict[str, Any]:
    """Compare direct answers vs. 'think step by step' on 5 word problems."""
    modes = {
        "without_cot": "Reply with ONLY the final number, no explanation.",
        "with_cot": "Think step by step, show your calculations, and end with 'Final Answer: <number>'.",
    }
    report: dict[str, Any] = {}
    for mode_name, suffix in modes.items():
        items = []
        for wp in WORD_PROBLEMS:
            raw = call_llm(f"{wp.question}\n{suffix}", backend=backend, model=model, temperature=0.0)
            parsed = extract_final_number(raw)
            correct = parsed is not None and abs(parsed - wp.expected_number) < 1e-3
            items.append(
                {
                    "id": wp.id,
                    "expected": wp.expected_number,
                    "parsed": parsed,
                    "correct": correct,
                    "raw": raw,
                }
            )
        report[mode_name] = {
            "correct": sum(i["correct"] for i in items),
            "total": len(WORD_PROBLEMS),
            "items": items,
        }
    return report


def lexical_diversity(texts: list[str]) -> float:
    """Compute distinct-token ratio across a list of generated strings."""
    words = [w.lower() for t in texts for w in re.findall(r"[A-Za-z0-9']+", t)]
    return round(len(set(words)) / len(words), 3) if words else 0.0


def run_sampling_experiment(backend: str, model: str, runs: int = 5) -> dict[str, Any]:
    """Run one creative prompt 5 times across temperatures (0, 0.7, 1.2) and top_p (0.3 vs 0.95)."""
    creative_prompt = (
        "Write one vivid 12-to-18-word tagline for a smart espresso mug that keeps coffee "
        "at an exact degree. Return only the tagline."
    )

    configs: list[tuple[str, float, float | None]] = [
        ("temp=0.0", 0.0, None),
        ("temp=0.7", 0.7, None),
        ("temp=1.2", 1.2, None),
        ("top_p=0.3 (temp=0.9)", 0.9, 0.3),
        ("top_p=0.95 (temp=0.9)", 0.9, 0.95),
    ]

    results: dict[str, Any] = {}
    for label, temp, top_p in configs:
        outputs = [
            call_llm(creative_prompt, backend=backend, model=model, temperature=temp, top_p=top_p)
            for _ in range(runs)
        ]
        results[label] = {
            "runs": runs,
            "unique_outputs": len(set(outputs)),
            "lexical_diversity": lexical_diversity(outputs),
            "outputs": outputs,
        }
    return results


def run_extraction_experiment(backend: str, model: str) -> dict[str, Any]:
    """Extract {name, skills[], years_experience} with and without JSON mode and validate with Pydantic."""
    resumes = json.loads((DATA_DIR / "golden_resumes.json").read_text(encoding="utf-8"))
    plain_prompt = (
        "Extract name, skills (list of strings), and years_experience (number) from the resume "
        "below and present the JSON clearly with a short one-line note."
    )
    json_mode_prompt = (
        "Extract name, skills (list of strings), and years_experience (number) from the resume "
        "below matching the schema."
    )

    report: dict[str, Any] = {}
    for mode, use_schema, instruction in [
        ("plain", False, plain_prompt),
        ("json_mode", True, json_mode_prompt),
    ]:
        invalid_count = 0
        exact_field_count = 0
        details = []
        for r in resumes:
            raw = call_llm(
                f"{instruction}\n\nResume: {r['text']}",
                backend=backend,
                model=model,
                temperature=0.0,
                json_schema=ResumeExtractionSchema if use_schema else None,
            )
            valid = True
            error_msg = None
            field_match = False
            try:
                parsed = ResumeExtraction.model_validate_json(raw)
                exp = r["expected"]
                field_match = (
                    parsed.name.lower() == exp["name"].lower()
                    and float(parsed.years_experience) == float(exp["years_experience"])
                    and {s.lower() for s in parsed.skills} == {s.lower() for s in exp["skills"]}
                )
                if field_match:
                    exact_field_count += 1
            except ValidationError as exc:
                valid = False
                invalid_count += 1
                error_msg = str(exc).splitlines()[0]

            details.append(
                {
                    "id": r["id"],
                    "valid_pydantic_json": valid,
                    "exact_field_match": field_match,
                    "error": error_msg,
                    "raw": raw,
                }
            )
        report[mode] = {
            "invalid_count": invalid_count,
            "valid_count": len(resumes) - invalid_count,
            "exact_field_match": exact_field_count,
            "total": len(resumes),
            "details": details,
        }
    return report


def run_prompt_rewrites(backend: str, model: str) -> list[dict[str, str]]:
    """Run 3 bad prompts alongside improved rewrites to demonstrate prompt refinement."""
    comparisons = []
    for pair in BAD_TO_GOOD_PROMPTS:
        bad_out = call_llm(pair["bad"], backend=backend, model=model, temperature=0.0)
        good_out = call_llm(pair["good"], backend=backend, model=model, temperature=0.0)
        comparisons.append(
            {
                "title": pair["title"],
                "bad_prompt": pair["bad"],
                "bad_output": bad_out,
                "good_prompt": pair["good"],
                "good_output": good_out,
            }
        )
    return comparisons


def short(text: str, width: int = 90) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def print_summary(
    cls_res: dict[str, Any],
    cot_res: dict[str, Any],
    samp_res: dict[str, Any],
    ext_res: dict[str, Any],
    rewrites: list[dict[str, str]],
) -> None:
    """Print concise, scannable Task 4 results matching expected output metrics."""
    print("=" * 100)
    print("1. TICKET CLASSIFICATION ACCURACY (15 Golden Tickets, temperature=0)")
    print("=" * 100)
    parts = [
        f"{ver}: {d['exact_correct']}/{d['total']} ({d['accuracy_pct']:.0f}%)"
        for ver, d in cls_res.items()
    ]
    print(" | ".join(parts))
    for ver, d in cls_res.items():
        print(
            f"  - {ver} ({d['prompt_file']}): Exact={d['exact_correct']}/{d['total']}, "
            f"Category={d['category_correct']}/{d['total']}, Priority={d['priority_correct']}/{d['total']}"
        )
        if d["misses"]:
            missed_str = ", ".join(f"{m['id']}({m['expected']}!={m['predicted']})" for m in d["misses"])
            print(f"    Misses: {missed_str}")

    print("\n" + "=" * 100)
    print("2. CHAIN-OF-THOUGHT ON 5 WORD PROBLEMS")
    print("=" * 100)
    print(
        f"Without CoT: {cot_res['without_cot']['correct']}/5 | "
        f"With 'think step by step': {cot_res['with_cot']['correct']}/5"
    )
    for w_no, w_yes in zip(cot_res["without_cot"]["items"], cot_res["with_cot"]["items"]):
        print(
            f"  {w_no['id']} (expected={w_no['expected']}): "
            f"no_cot={w_no['parsed']} ({'OK' if w_no['correct'] else 'FAIL'}) | "
            f"cot={w_yes['parsed']} ({'OK' if w_yes['correct'] else 'FAIL'})"
        )

    print("\n" + "=" * 100)
    print("3. CREATIVE PROMPT SAMPLING (5 runs each: Temperature 0 / 0.7 / 1.2 & Top-p 0.3 vs 0.95)")
    print("=" * 100)
    for label, d in samp_res.items():
        print(
            f"  {label:<24} -> unique={d['unique_outputs']}/{d['runs']}, "
            f"lexical_diversity={d['lexical_diversity']:.3f} | sample: {short(d['outputs'][0], 70)}"
        )

    print("\n" + "=" * 100)
    print("4. STRUCTURED RESUME EXTRACTION (5 Resumes, Pydantic Validation)")
    print("=" * 100)
    print(
        f"Plain: {ext_res['plain']['invalid_count']}/{ext_res['plain']['total']} invalid JSON | "
        f"JSON mode: {ext_res['json_mode']['invalid_count']}/{ext_res['json_mode']['total']} invalid JSON"
    )
    print(
        f"  Exact golden field match -> Plain: {ext_res['plain']['exact_field_match']}/5 | "
        f"JSON mode: {ext_res['json_mode']['exact_field_match']}/5"
    )

    print("\n" + "=" * 100)
    print("5. THREE BAD PROMPTS -> IMPROVED REWRITES")
    print("=" * 100)
    for item in rewrites:
        print(f"{item['title']}")
        print(f"  Bad Prompt : {item['bad_prompt']}")
        print(f"  Bad Output : {short(item['bad_output'], 100)}")
        print(f"  Good Output: {short(item['good_output'], 100)}\n")


def write_markdown_report(
    cls_res: dict[str, Any],
    cot_res: dict[str, Any],
    samp_res: dict[str, Any],
    ext_res: dict[str, Any],
    rewrites: list[dict[str, str]],
    backend: str,
    model: str,
    path: Path,
) -> None:
    """Save a full Markdown report for Task 4 submission."""
    lines = [
        "# Task 4 - Prompt Engineering Toolkit Report",
        "",
        f"- **Backend**: `{backend}` (`{model}`)",
        "",
        "## 1. Classification Prompt Versions (15 Golden Tickets, `temperature=0`)",
        "",
        "| Version | Prompt File | Exact Accuracy | Category Hits | Priority Hits |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for ver, d in cls_res.items():
        lines.append(
            f"| **{ver}** | `{d['prompt_file']}` | {d['exact_correct']}/{d['total']} ({d['accuracy_pct']}%) | "
            f"{d['category_correct']}/{d['total']} | {d['priority_correct']}/{d['total']} |"
        )

    lines.extend([
        "",
        "## 2. Chain-of-Thought Word Problems (5 Problems)",
        "",
        f"- **Without CoT**: `{cot_res['without_cot']['correct']}/5`",
        f"- **With 'think step by step'**: `{cot_res['with_cot']['correct']}/5`",
        "",
        "| Problem | Expected | Without CoT | With CoT |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for w_no, w_yes in zip(cot_res["without_cot"]["items"], cot_res["with_cot"]["items"]):
        lines.append(
            f"| {w_no['id']} | {w_no['expected']} | {w_no['parsed']} ({'Pass' if w_no['correct'] else 'Fail'}) | "
            f"{w_yes['parsed']} ({'Pass' if w_yes['correct'] else 'Fail'}) |"
        )

    lines.extend([
        "",
        "## 3. Temperature & Top-p Comparison (5 Runs Each)",
        "",
        "| Setting | Unique Outputs | Lexical Diversity | Sample Output |",
        "| :--- | :---: | :---: | :--- |",
    ])
    for label, d in samp_res.items():
        sample = short(d["outputs"][0], 85).replace("|", "\\|")
        lines.append(f"| `{label}` | {d['unique_outputs']}/{d['runs']} | {d['lexical_diversity']:.3f} | {sample} |")

    lines.extend([
        "",
        "## 4. Structured Resume Extraction (Pydantic Validation)",
        "",
        f"- **Plain Prompt**: `{ext_res['plain']['invalid_count']}/5` invalid JSON (`{ext_res['plain']['exact_field_match']}/5` exact field match)",
        f"- **JSON Mode**: `{ext_res['json_mode']['invalid_count']}/5` invalid JSON (`{ext_res['json_mode']['exact_field_match']}/5` exact field match)",
        "",
        "## 5. Bad Prompts vs. Rewritten Prompts",
        "",
    ])
    for item in rewrites:
        lines.extend([
            f"### {item['title']}",
            f"- **Bad Prompt**: `{item['bad_prompt']}`",
            f"- **Bad Output**: {short(item['bad_output'], 220)}",
            f"- **Improved Prompt**:\n```text\n{item['good_prompt']}\n```",
            f"- **Improved Output**:\n```text\n{item['good_output']}\n```",
            "",
        ])

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 4 Prompt Engineering Toolkit.")
    default_backend = "gemini" if os.getenv("GEMINI_API_KEY") else "ollama"
    parser.add_argument("--backend", choices=["gemini", "ollama"], default=default_backend)
    parser.add_argument("--model", default=None)
    parser.add_argument("--runs", type=int, default=5, help="Number of creative sampling runs per setting.")
    args = parser.parse_args()

    model = args.model or (
        os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite") if args.backend == "gemini" else "llama3.2:latest"
    )
    print(f"Running Task 4 Toolkit on backend={args.backend}, model={model}...\n", flush=True)

    print("[1/5] Running classification benchmark (v1, v2, v3)...", flush=True)
    cls_res = run_classification_benchmark(args.backend, model)
    print("[2/5] Running Chain-of-Thought word problems...", flush=True)
    cot_res = run_cot_experiment(args.backend, model)
    print("[3/5] Running creative prompt temperature & top-p sampling...", flush=True)
    samp_res = run_sampling_experiment(args.backend, model, runs=args.runs)
    print("[4/5] Running structured resume extraction (Plain vs JSON mode)...", flush=True)
    ext_res = run_extraction_experiment(args.backend, model)
    print("[5/5] Running 3 bad-to-good prompt rewrites...\n", flush=True)
    rewrites = run_prompt_rewrites(args.backend, model)

    print_summary(cls_res, cot_res, samp_res, ext_res, rewrites)

    payload = {
        "backend": args.backend,
        "model": model,
        "classification": cls_res,
        "chain_of_thought": cot_res,
        "sampling": samp_res,
        "extraction": ext_res,
        "prompt_rewrites": rewrites,
    }
    (ROOT / "task4_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(cls_res, cot_res, samp_res, ext_res, rewrites, args.backend, model, ROOT / "task4_report.md")
    print("Saved task4_results.json and task4_report.md.")


if __name__ == "__main__":
    main()
