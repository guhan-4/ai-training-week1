"""Run the prompt comparison with a local Ollama language model.

Requires Ollama installed and a model downloaded (default: llama3.2).
No OpenAI key, cloud API, or third-party Python package is used.
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPT_DIR = ROOT / "prompts"

TICKETS = [
    {"id":"T01", "text":"I was charged twice for my monthly subscription. Please reverse the duplicate charge.", "category":"billing", "priority":"medium"},
    {"id":"T02", "text":"I cannot sign in because the password reset email never arrives, and I am locked out of my account.", "category":"account_access", "priority":"high"},
    {"id":"T03", "text":"The mobile app closes every time I tap the invoices screen. I can still use the website.", "category":"technical_issue", "priority":"medium"},
    {"id":"T04", "text":"My package is marked delivered, but it is not at my address. I need it for an event tomorrow.", "category":"shipping", "priority":"high"},
    {"id":"T05", "text":"I would like to return the headphones I bought last week and get a refund.", "category":"returns_refunds", "priority":"low"},
    {"id":"T06", "text":"Please update the card on file. The old card expires next month, and no payment is due yet.", "category":"billing", "priority":"low"},
    {"id":"T07", "text":"My account appears compromised: someone changed my email, and I can no longer access it.", "category":"account_access", "priority":"high"},
    {"id":"T08", "text":"Tracking has not changed for two days. The parcel is still within the estimated delivery window.", "category":"shipping", "priority":"low"},
    {"id":"T09", "text":"The exported report has missing rows, so our team cannot finish today's compliance filing.", "category":"technical_issue", "priority":"high"},
    {"id":"T10", "text":"The sweater I received is the wrong size. Please exchange it for a medium.", "category":"returns_refunds", "priority":"medium"},
]

PROMPTS = {
    "v1": """Role: You are a careful customer-support ticket classifier.
Task: For each ticket, assign exactly one category and one priority.
Categories: billing, account_access, technical_issue, shipping, returns_refunds.
Priorities: low, medium, high.
Tone: Be neutral, concise, and consistent. Do not address the customer; classify only.
Constraints:
- Use only information stated in the ticket; do not invent facts.
- Choose the single best-fitting category and priority from the allowed values.
- Priority: high = blocked, severe, or time-sensitive; medium = meaningful problem without immediate severe impact; low = minor request with no urgent impact.
- Return one result per ticket, preserving IDs and input order.
- Do not add explanations or extra fields.
Output format: Return only a JSON array. Each object must contain id, category, and priority.""",
    "v2": """Role: You are a careful customer-support ticket classifier.
Task: For each ticket, assign exactly one category and one priority.
Categories: billing, account_access, technical_issue, shipping, returns_refunds.
Priorities: low, medium, high.
Tone: Be neutral, concise, and consistent. Do not address the customer; classify only.
Constraints:
- Use only information stated in the ticket; do not invent facts.
- Choose the single best-fitting category and priority from the allowed values.
- Priority: high = blocked, severe, or time-sensitive; medium = meaningful problem without immediate severe impact; low = minor request with no urgent impact.
- Return one result per ticket, preserving IDs and input order.
- Do not add explanations or extra fields.""",
    "v3": """Role: You are a careful customer-support ticket classifier.
Task: For each ticket, assign exactly one category and one priority.
Categories: billing, account_access, technical_issue, shipping, returns_refunds.
Priorities: low, medium, high.
Tone: Be neutral, concise, and consistent. Do not address the customer; classify only.""",
}

def get_text(response):
    """Extract Ollama CLI output across CLI versions (which may add status lines)."""
    return response.strip()

def parse_answer(answer):
    """Read JSON output or common ID/category/priority lines from a model."""
    cleaned = re.sub(r"```(?:json)?|```", "", answer, flags=re.I).strip()
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start >= 0 and end > start:
        try:
            data = json.loads(cleaned[start:end + 1])
            if isinstance(data, list):
                return {str(r["id"]).upper(): {"category": str(r["category"]).lower(),
                                               "priority": str(r["priority"]).lower()}
                        for r in data if all(k in r for k in ("id", "category", "priority"))}
        except (json.JSONDecodeError, TypeError, KeyError):
            pass

    found = {}
    category_re = r"billing|account_access|technical_issue|shipping|returns_refunds"
    for line in cleaned.splitlines():
        id_match = re.search(r"\bT\d{2}\b", line, re.I)
        if not id_match:
            continue
        cats = re.findall(category_re, line.lower())
        pris = re.findall(r"\b(low|medium|high)\b", line.lower())
        if cats and pris:
            found[id_match.group().upper()] = {"category": cats[-1], "priority": pris[-1]}
    return found

def run_local_model(model, version, system_prompt, tickets):
    """Build a temporary local model with a true SYSTEM prompt, then run it."""
    if shutil.which("ollama") is None:
        raise RuntimeError("Ollama was not found. Install Ollama and download a local model first.")
    user_message = "Classify these support tickets.\n" + json.dumps(
        [{"id": t["id"], "text": t["text"]} for t in tickets], ensure_ascii=False)
    local_name = f"task1-{version}"
    with tempfile.TemporaryDirectory(prefix="task1_ollama_") as temp_dir:
        modelfile = Path(temp_dir) / "Modelfile"
        # Modelfile SYSTEM puts the assignment text in the model's actual system role.
        modelfile.write_text(f'FROM {model}\nSYSTEM """\n{system_prompt}\n"""\n', encoding="utf-8")
        try:
            create = subprocess.run(["ollama", "create", local_name, "-f", str(modelfile)],
                                    capture_output=True, text=True, encoding="utf-8", timeout=1800)
            if create.returncode:
                raise RuntimeError(create.stderr.strip() or "Ollama could not create the prompt variant.")
            run = subprocess.run(["ollama", "run", local_name, user_message], capture_output=True,
                                 text=True, encoding="utf-8", timeout=600)
            if run.returncode:
                raise RuntimeError(run.stderr.strip() or "Ollama failed to run the model.")
            return get_text(run.stdout)
        except FileNotFoundError:
            raise RuntimeError("Ollama was not found. Install Ollama and download a local model first.")
        finally:
            subprocess.run(["ollama", "rm", local_name], capture_output=True,
                           text=True, encoding="utf-8", timeout=120)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="llama3.2", help="Installed local Ollama model name")
    args = parser.parse_args()

    PROMPT_DIR.mkdir(exist_ok=True)
    results = {"model": args.model, "method": "local Ollama model", "versions": {}}
    for version, prompt in PROMPTS.items():
        (PROMPT_DIR / f"{version}.txt").write_text(prompt + "\n", encoding="utf-8")
        print(f"Running {version} on {args.model}...")
        answer = run_local_model(args.model, version, prompt, TICKETS)
        predicted = parse_answer(answer)
        rows, correct = [], 0
        for t in TICKETS:
            p = predicted.get(t["id"], {})
            cat, pri = p.get("category", "MISSING"), p.get("priority", "MISSING")
            ok = cat == t["category"] and pri == t["priority"]
            correct += int(ok)
            rows.append({"id": t["id"], "predicted_category": cat,
                         "predicted_priority": pri, "label_category": t["category"],
                         "label_priority": t["priority"], "correct": ok})
        result = {"accuracy": f"{correct}/10", "raw_model_response": answer, "tickets": rows}
        results["versions"][version] = result
        print(f"{version} ({version}.txt): {correct}/10 correct")
        for row in rows:
            print(f"  {row['id']}: predicted {row['predicted_category']}, {row['predicted_priority']} | "
                  f"label {row['label_category']}, {row['label_priority']} | "
                  f"{'correct' if row['correct'] else 'incorrect'}")

    (ROOT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDetailed model responses and scores saved to {ROOT / 'results.json'}")

if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(f"Error: {error}")
