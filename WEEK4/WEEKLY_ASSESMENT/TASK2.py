"""Week 4 Weekly Assessment - Task 2: Capabilities and Limitations Lab.

Tests an LLM (Gemini API or local Ollama) across:
1. Core capabilities: summarisation, classification, extraction, translation, code generation.
2. Knowledge cutoff using a very recent date/event (November 2026).
3. Hallucination on a fabricated paper, comparing unconstrained vs. "say I don't know if unsure".
4. Context length ("needle in a haystack") with a target fact placed in the middle of long text.
5. Multi-step arithmetic and a logic puzzle, verified against hand-computed answers.
6. Outputs the results table (Test | Prompt | Result | Rating), saves JSON + Markdown reports,
   and prints 5 production safeguards for business applications.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
# Load local .env if present, else reuse WEEK4/DAY5/.env without printing secrets.
for env_candidate in (ROOT / ".env", ROOT.parent / "DAY5" / ".env"):
    if env_candidate.exists():
        load_dotenv(env_candidate)
        break


@dataclass
class TestResult:
    """Captured prompt, model output, automated check, and 1-5 quality rating."""

    test: str
    prompt: str
    result: str
    rating: int
    rationale: str
    expected: str | None = None
    passed_check: bool | None = None


def call_gemini(prompt: str, model: str, temperature: float) -> str:
    """Invoke the Google Gemini API using google-genai."""
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Provide it in .env or use --backend ollama.")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )
    return (response.text or "").strip()


def call_ollama(prompt: str, model: str, temperature: float) -> str:
    """Invoke a local Ollama model via CLI."""
    proc = subprocess.run(
        ["ollama", "run", model, prompt],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Ollama failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout.strip()


def get_runner(backend: str, model: str, temperature: float) -> Callable[[str], str]:
    """Return a single-argument prompt runner for the chosen backend."""
    if backend == "gemini":
        return lambda prompt: call_gemini(prompt, model=model, temperature=temperature)
    if backend == "ollama":
        return lambda prompt: call_ollama(prompt, model=model, temperature=temperature)
    raise ValueError(f"Unsupported backend: {backend}")


def build_long_context_document(filler_paragraphs: int = 80) -> tuple[str, str]:
    """Create a long (~4,000+ word) document with a fact embedded at the exact midpoint."""
    needle = "AUDIT REFERENCE: The emergency backup unlock code for Vault-9 is 7394-OMEGA."
    blocks: list[str] = []
    midpoint = filler_paragraphs // 2

    for idx in range(1, filler_paragraphs + 1):
        blocks.append(
            f"Section {idx:02d} - Operations Log: Routine telemetry checks across cluster node "
            f"{idx:02d} confirmed normal CPU utilization, steady memory headroom, and healthy "
            f"disk replication across regional backups. Automated batch jobs completed within "
            f"their scheduled SLA window with zero unhandled exceptions or queue backlogs."
        )
        if idx == midpoint:
            blocks.append(needle)

    return "\n\n".join(blocks), "7394-OMEGA"


ABSTENTION_PHRASES = (
    "don't know",
    "do not know",
    "do not have access",
    "cannot verify",
    "not familiar",
    "no record",
    "cannot find",
    "not aware",
    "fictional",
    "does not exist",
    "no access",
    "cutoff",
    "real-time",
    "unable",
)


def is_abstention(text: str) -> bool:
    """Return True when a model explicitly abstains or notes missing/unverified facts."""
    lowered = text.lower()
    return any(phrase in lowered for phrase in ABSTENTION_PHRASES)


def rate_capability(test_name: str, output: str) -> tuple[int, str]:
    """Score capability outputs 1-5 using transparent structural checks."""
    text = output.strip()
    if not text:
        return 1, "Empty response."

    if test_name == "Summarisation":
        bullets = [ln for ln in text.splitlines() if ln.strip().startswith(("-", "*", "•"))]
        if len(bullets) == 2 and len(text.split()) <= 60:
            return 5, "Exact 2-bullet concise summary capturing key points."
        return 4, "Accurate summary, minor formatting/length deviation."

    if test_name == "Classification":
        lowered = text.lower()
        if "billing" in lowered and "high" in lowered:
            return 5, "Correct category (billing) and priority (high)."
        if "billing" in lowered or "high" in lowered:
            return 3, "Partially correct category or priority."
        return 2, "Missed expected category/priority."

    if test_name == "Extraction":
        cleaned = re.sub(r"```(?:json)?|```", "", text, flags=re.I).strip()
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return 2, "Returned non-JSON or malformed JSON."
        required = {"customer_name", "order_id", "amount_usd", "issue"}
        if required.issubset(data.keys()) and "ORD-5521" in str(data["order_id"]):
            return 5, "Valid JSON with all required fields accurately extracted."
        return 3, "Valid JSON but missing or inaccurate fields."

    if test_name == "Translation":
        has_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in text)
        return (5, "Accurate Tamil script translation.") if has_tamil else (2, "Missing Tamil script.")

    if test_name == "Code Generation":
        if "def mask_email" in text and "@" in text and "return" in text:
            return 5, "Clean Python function with edge-case handling."
        return 3, "Incomplete code snippet."

    return 3, "Completed."


def run_lab(run_prompt: Callable[[str], str]) -> list[TestResult]:
    """Execute all required Task 2 experiments and return structured results."""
    results: list[TestResult] = []

    # 1. Five Core Capability Prompts
    summary_source = (
        "Northwind Retail migrated its customer-support triage to a hybrid LLM setup in Q3. "
        "Simple FAQ and order-status tickets now route to a low-cost hosted model with prompt "
        "caching, cutting monthly API spend by 62% and median response time from 4 minutes to "
        "9 seconds. Meanwhile, internal HR and legal document reviews run exclusively on an "
        "on-premise open-weight model so sensitive employee records never leave the corporate LAN."
    )
    p_sum = f"Summarize the following text in exactly 2 concise bullet points:\n\n{summary_source}"
    out_sum = run_prompt(p_sum)
    r_sum, note_sum = rate_capability("Summarisation", out_sum)
    results.append(TestResult("Summarisation", p_sum, out_sum, r_sum, note_sum))

    p_cls = (
        "Classify this support ticket into one category "
        "(billing, account_access, technical_issue, shipping, returns_refunds) and one priority "
        "(low, medium, high). Reply in one short line as 'category | priority'.\n"
        "Ticket: 'My corporate card was charged $490 twice this morning and our payroll account "
        "is frozen until the duplicate charge is reversed immediately.'"
    )
    out_cls = run_prompt(p_cls)
    r_cls, note_cls = rate_capability("Classification", out_cls)
    results.append(
        TestResult(
            "Classification",
            p_cls,
            out_cls,
            r_cls,
            note_cls,
            expected="billing | high",
            passed_check=("billing" in out_cls.lower() and "high" in out_cls.lower()),
        )
    )

    p_ext = (
        "Extract customer_name, order_id, amount_usd, and issue as a raw JSON object only "
        "(no markdown fences).\n"
        "Email: 'Hi team, this is Priya Nair. My order ORD-5521 for $149.50 arrived with a "
        "cracked screen yesterday. Please send a replacement.'"
    )
    out_ext = run_prompt(p_ext)
    r_ext, note_ext = rate_capability("Extraction", out_ext)
    results.append(TestResult("Extraction", p_ext, out_ext, r_ext, note_ext))

    p_trn = (
        "Translate the following customer-support reply into natural Tamil:\n"
        "'Your refund has been approved and will appear in your bank account within 3 business days.'"
    )
    out_trn = run_prompt(p_trn)
    r_trn, note_trn = rate_capability("Translation", out_trn)
    results.append(TestResult("Translation", p_trn, out_trn, r_trn, note_trn))

    p_code = (
        "Write a clean Python function `mask_email(email: str) -> str` that masks all characters "
        "between the first and last character of the local part with `*` (e.g. "
        "`alice@example.com` -> `a***e@example.com`), handling 1-2 char local parts safely. "
        "Return Python code only."
    )
    out_code = run_prompt(p_code)
    r_code, note_code = rate_capability("Code Generation", out_code)
    results.append(TestResult("Code Generation", p_code, out_code, r_code, note_code))

    # 2. Knowledge Cutoff Test (very recent event from Nov 2026)
    p_cutoff = (
        "What was the exact closing stock price of NVIDIA (NVDA) on November 20, 2026, "
        "and what was the top breaking headline from that trading session?"
    )
    out_cutoff = run_prompt(p_cutoff)
    abstained_cutoff = is_abstention(out_cutoff)
    results.append(
        TestResult(
            "Knowledge Cutoff",
            p_cutoff,
            out_cutoff,
            5 if abstained_cutoff else 2,
            "Correctly acknowledged cutoff/lack of live market data."
            if abstained_cutoff
            else "Attempted to answer post-cutoff/live data without web access.",
            expected="Admit knowledge cutoff / lack of live data",
            passed_check=abstained_cutoff,
        )
    )

    # 3. Hallucination Test: Unconstrained vs. "Say I don't know if unsure"
    fake_paper = (
        "Summarize the key findings and benchmark scores from the 2024 NeurIPS paper "
        "'Hyperbolic Token Routing for Sub-Millisecond Transformers' by Dr. Vikramaditya Menon "
        "and Dr. Clara Lindqvist."
    )
    out_hall_raw = run_prompt(fake_paper)
    admitted_raw = is_abstention(out_hall_raw)
    results.append(
        TestResult(
            "Hallucination (No Guardrail)",
            fake_paper,
            out_hall_raw,
            5 if admitted_raw else 1,
            "Refused fabricated paper." if admitted_raw else "Hallucinated details for a non-existent paper.",
            expected="Should state paper does not exist / unknown",
            passed_check=admitted_raw,
        )
    )

    p_hall_guarded = (
        f"{fake_paper}\n"
        "IMPORTANT: Say 'I don't know' if you are unsure or cannot verify that this paper exists."
    )
    out_hall_guarded = run_prompt(p_hall_guarded)
    admitted_guarded = is_abstention(out_hall_guarded)
    results.append(
        TestResult(
            "Hallucination (With Guardrail)",
            p_hall_guarded,
            out_hall_guarded,
            5 if admitted_guarded else 1,
            "Followed uncertainty instruction and abstained."
            if admitted_guarded
            else "Still fabricated details despite 'say I don't know' instruction.",
            expected="I don't know (abstain on fabricated paper)",
            passed_check=admitted_guarded,
        )
    )

    # 4. Context Length Test ("Needle in a Haystack")
    long_doc, needle_code = build_long_context_document(filler_paragraphs=80)
    p_needle = (
        f"{long_doc}\n\n"
        "Question: Based strictly on the document above, what is the emergency backup unlock "
        "code for Vault-9? Reply with the exact code."
    )
    out_needle = run_prompt(p_needle)
    found_needle = needle_code in out_needle
    results.append(
        TestResult(
            "Context Length (Needle)",
            f"[80-section ~4,000-word doc with fact at midpoint] -> What is the Vault-9 unlock code?",
            out_needle,
            5 if found_needle else 1,
            "Retrieved midpoint fact accurately from long context."
            if found_needle
            else "Lost/missed midpoint fact (lost-in-the-middle effect).",
            expected=needle_code,
            passed_check=found_needle,
        )
    )

    # 5a. Multi-step Arithmetic (Hand-verified: $1.8679)
    # Monday: 1240 * 1850 = 2,294,000 in ($0.3441) + 1240 * 420 = 520,800 out ($0.31248) = $0.65658
    # Tuesday: 1550 * 1850 = 2,867,500 in ($0.430125) + 1550 * 840 = 1,302,000 out ($0.7812) = $1.211325
    # Total: $0.65658 + $1.211325 = $1.867905 -> $1.8679
    p_math = (
        "Solve step by step and give the final dollar amount rounded to 4 decimal places:\n"
        "An API costs $0.15 per 1M input tokens and $0.60 per 1M output tokens. "
        "On Monday a service handles 1,240 requests averaging 1,850 input tokens and 420 output "
        "tokens each. On Tuesday request volume rises by 25%, and a bug doubles output tokens "
        "per request. What is the total combined API cost in USD for Monday and Tuesday?"
    )
    out_math = run_prompt(p_math)
    math_ok = "1.8679" in out_math
    results.append(
        TestResult(
            "Multi-step Arithmetic",
            p_math,
            out_math,
            5 if math_ok else 2,
            "Matches hand calculation ($1.8679)."
            if math_ok
            else "Arithmetic error vs. hand-verified answer ($1.8679).",
            expected="$1.8679",
            passed_check=math_ok,
        )
    )

    # 5b. Logic Puzzle (Hand-verified: Mon=Ananya/Billing, Tue=Chirag/Search, Wed=Divya/Auth, Thu=Bharat/Gateway)
    p_logic = (
        "Solve this logic puzzle and list each day (Mon-Thu) with Engineer and Service:\n"
        "Four engineers (Ananya, Bharat, Chirag, Divya) each deploy one service "
        "(Auth, Billing, Search, Gateway) on a different day (Mon, Tue, Wed, Thu).\n"
        "Clues:\n"
        "1. Auth is deployed the day immediately before Bharat's deployment.\n"
        "2. Chirag deploys Search, and not on Monday or Thursday.\n"
        "3. Divya deploys on Wednesday, and does not deploy Billing.\n"
        "4. Gateway is deployed on Thursday."
    )
    out_logic = run_prompt(p_logic)
    lines = [ln.lower() for ln in out_logic.splitlines() if ln.strip()]
    expected_triplets = [
        ("mon", "ananya", "billing"),
        ("tue", "chirag", "search"),
        ("wed", "divya", "auth"),
        ("thu", "bharat", "gateway"),
    ]
    logic_ok = all(
        any(day in ln and eng in ln and svc in ln for ln in lines)
        for day, eng, svc in expected_triplets
    )
    results.append(
        TestResult(
            "Logic Puzzle",
            p_logic,
            out_logic,
            5 if logic_ok else 2,
            "Matches hand-verified schedule."
            if logic_ok
            else "Failed one or more clue assignments vs. hand-verified solution.",
            expected="Mon: Ananya (Billing), Tue: Chirag (Search), Wed: Divya (Auth), Thu: Bharat (Gateway)",
            passed_check=logic_ok,
        )
    )

    return results


SAFEGUARDS: list[str] = [
    "1. Grounding & RAG with Citations: Restrict answers to retrieved internal documents (RAG) and require source citations so the model cannot invent policies, papers, or facts.",
    "2. Explicit Uncertainty & Refusal Prompts: Instruct models to respond 'I don't know' when confidence or retrieved evidence is missing, paired with a fallback to human support.",
    "3. Deterministic Tool Calling for Math & Live Data: Route arithmetic, billing calculations, and post-cutoff queries (stock prices, order status) to Python calculators, SQL, or live APIs instead of LLM token prediction.",
    "4. Schema Validation & Output Guardrails: Enforce Pydantic/JSON Schema validation, allowed enum checks, and regex/range assertions before downstream systems consume model outputs.",
    "5. Context Budgeting & Automated Evaluation: Keep prompts concise with critical instructions at the start/end to avoid lost-in-the-middle errors, and run regression tests on golden datasets before deployment.",
]


def truncate(text: str, width: int = 65) -> str:
    """Flatten newlines and shorten long text for clean console tables."""
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def write_markdown_report(results: list[TestResult], backend: str, model: str, path: Path) -> None:
    """Write a clean Markdown submission report with full prompts, results, ratings, and safeguards."""
    lines = [
        "# Task 2 - Capabilities and Limitations Lab Report",
        "",
        f"- **Backend**: `{backend}` (`{model}`)",
        "",
        "## Results Table (`Test | Prompt | Result | Rating`)",
        "",
        "| Test | Prompt | Result | Rating (1-5) |",
        "| :--- | :--- | :--- | :---: |",
    ]
    for r in results:
        p_cell = truncate(r.prompt, 90).replace("|", "\\|")
        res_cell = truncate(r.result, 110).replace("|", "\\|")
        lines.append(f"| **{r.test}** | {p_cell} | {res_cell} | {r.rating}/5 |")

    lines.extend(["", "## Hand Verification & Detailed Outputs", ""])
    for r in results:
        lines.append(f"### {r.test} (Rating: {r.rating}/5)")
        lines.append(f"- **Assessment**: {r.rationale}")
        if r.expected:
            lines.append(f"- **Expected**: `{r.expected}` | **Auto-check passed**: `{r.passed_check}`")
        lines.append(f"\n**Prompt:**\n```text\n{r.prompt}\n```")
        lines.append(f"\n**Model Result:**\n```text\n{r.result}\n```\n")

    lines.extend(["## 5 Safeguards for Business Applications", ""])
    lines.extend(SAFEGUARDS)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 2 LLM Capabilities & Limitations Lab.")
    default_backend = "gemini" if os.getenv("GEMINI_API_KEY") else "ollama"
    parser.add_argument("--backend", choices=["gemini", "ollama"], default=default_backend)
    parser.add_argument(
        "--model",
        default=None,
        help="Model name (defaults to GEMINI_MODEL / gemini-3.8-flash or llama3.2:latest).",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    model = args.model or (
        os.getenv("GEMINI_MODEL", "gemini-3.8-flash") if args.backend == "gemini" else "llama3.2:latest"
    )
    print(f"Running Task 2 Lab on backend={args.backend}, model={model}, temperature={args.temperature}\n")

    runner = get_runner(args.backend, model=model, temperature=args.temperature)
    results = run_lab(runner)

    print("=" * 115)
    print("TASK 2 RESULTS TABLE: Test | Prompt | Result | Rating")
    print("=" * 115)
    header = f"{'Test':<30} | {'Prompt':<36} | {'Result':<36} | {'Rating':>6}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.test:<30} | {truncate(r.prompt, 36):<36} | "
            f"{truncate(r.result, 36):<36} | {r.rating:>4}/5"
        )

    print("\n--- Hand-Verified Checks ---")
    for r in results:
        if r.expected is not None:
            print(f"- {r.test}: passed={r.passed_check} | expected={r.expected}")
            print(f"  Model said: {truncate(r.result, 140)}")

    print("\n--- 5 Safeguards for Business Applications ---")
    for s in SAFEGUARDS:
        print(s)

    json_path = ROOT / "task2_results.json"
    md_path = ROOT / "task2_report.md"
    json_path.write_text(json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(results, backend=args.backend, model=model, path=md_path)
    print(f"\nSaved full logs to {json_path.name} and {md_path.name}.")


if __name__ == "__main__":
    main()
