"""Few-shot prompting experiment using a local Ollama LLM (no OpenAI API key).

The script uses the same 10 hand-labeled tickets for all runs. It compares 2, 3,
and 5 edge-case examples, then reversed example order and one wrong example.
"""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPT_DIR = ROOT / "prompts"
TICKETS = [
 {"id":"T01","text":"I was charged twice for my monthly subscription. Please reverse the duplicate charge.","category":"billing","priority":"medium"},
 {"id":"T02","text":"I cannot sign in because the password reset email never arrives, and I am locked out of my account.","category":"account_access","priority":"high"},
 {"id":"T03","text":"The mobile app closes every time I tap the invoices screen. I can still use the website.","category":"technical_issue","priority":"medium"},
 {"id":"T04","text":"My package is marked delivered, but it is not at my address. I need it for an event tomorrow.","category":"shipping","priority":"high"},
 {"id":"T05","text":"I would like to return the headphones I bought last week and get a refund.","category":"returns_refunds","priority":"low"},
 {"id":"T06","text":"Please update the card on file. The old card expires next month, and no payment is due yet.","category":"billing","priority":"low"},
 {"id":"T07","text":"My account appears compromised: someone changed my email, and I can no longer access it.","category":"account_access","priority":"high"},
 {"id":"T08","text":"Tracking has not changed for two days. The parcel is still within the estimated delivery window.","category":"shipping","priority":"low"},
 {"id":"T09","text":"The exported report has missing rows, so our team cannot finish today's compliance filing.","category":"technical_issue","priority":"high"},
 {"id":"T10","text":"The sweater I received is the wrong size. Please exchange it for a medium.","category":"returns_refunds","priority":"medium"},
]
# Separate calibration examples cover urgency, ambiguity, and category overlap.
EXAMPLES = [
 {"id":"E1","text":"My subscription renewed, but I intended to cancel before the renewal date. Can you review the charge?","category":"billing","priority":"medium"},
 {"id":"E2","text":"I can sign in, but the verification code goes to my old phone and I cannot change it.","category":"account_access","priority":"high"},
 {"id":"E3","text":"The parcel has no tracking updates since yesterday, though delivery is not expected until Friday.","category":"shipping","priority":"low"},
 {"id":"E4","text":"The product works, but I changed my mind and want to return it for a refund.","category":"returns_refunds","priority":"low"},
 {"id":"E5","text":"The checkout page freezes after I submit payment; I do not know whether the order went through.","category":"technical_issue","priority":"high"},
]
SYSTEM = """Role: You are a careful customer-support ticket classifier.
Task: Assign exactly one category and priority to each NEW ticket.
Categories: billing, account_access, technical_issue, shipping, returns_refunds.
Priorities: low, medium, high.
Tone: Neutral, concise, classify only.
Constraints: Use ticket evidence only. Choose allowed labels. High means blocked, severe, or time-sensitive; medium means meaningful impact without immediate severe impact; low means minor or non-urgent. Treat examples as demonstrations, not tickets to classify.
Output format: Return only a JSON array with exactly id, category, and priority for every new ticket, in input order."""

def user_prompt(examples):
    heldout = [{"id":t["id"],"text":t["text"]} for t in TICKETS]
    if examples:
        return ("Use these labeled examples, then classify the NEW tickets. Do not include example IDs.\n"
                "EXAMPLES:\n" + json.dumps(examples, ensure_ascii=False) +
                "\nNEW TICKETS:\n" + json.dumps(heldout, ensure_ascii=False))
    return "Classify these NEW tickets:\n" + json.dumps(heldout, ensure_ascii=False)

def parse_predictions(raw):
    text = re.sub(r"```(?:json)?|```", "", raw, flags=re.I).strip()
    a, b = text.find("["), text.rfind("]")
    if a >= 0 and b > a:
        try:
            rows = json.loads(text[a:b+1])
            if isinstance(rows, list):
                parsed = {str(x["id"]).upper(): {"category":str(x["category"]).strip().lower(),
                                                   "priority":str(x["priority"]).strip().lower()}
                          for x in rows if isinstance(x, dict) and all(k in x for k in ("id","category","priority"))}
                if parsed:
                    return parsed
        except (json.JSONDecodeError, TypeError, KeyError):
            pass
    # Accommodate common table and bullet responses when JSON is ignored.
    parsed = {}
    cat_pattern = r"billing|account_access|technical_issue|shipping|returns_refunds"
    for line in text.splitlines():
        ticket_id = re.search(r"\bT\d{2}\b", line, re.I)
        cats = re.findall(cat_pattern, line, re.I)
        priorities = re.findall(r"\b(low|medium|high)\b", line, re.I)
        if ticket_id and cats and priorities:
            parsed[ticket_id.group().upper()] = {"category":cats[-1].lower(), "priority":priorities[-1].lower()}
    if parsed:
        return parsed
    raise ValueError("Could not read predictions; see task2_debug_response.txt for the raw model output")

def rough_tokens(text):
    # Clearly marked fallback; this is not a model tokenizer.
    return len(re.findall(r"\w+|[^\w\s]", text))

def call_ollama(model, prompt):
    # The CLI takes one prompt string, so prepend the fixed classifier instructions.
    full_prompt = "CLASSIFIER INSTRUCTIONS:\n" + SYSTEM + "\n\n" + prompt
    p = subprocess.run(["ollama","run","--verbose",model,full_prompt], capture_output=True,
                       text=True, encoding="utf-8", timeout=900)
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or "Ollama inference failed")
    all_output = p.stdout + "\n" + p.stderr
    m = re.search(r"prompt eval count:\s*(\d+)", all_output, re.I)
    return p.stdout.strip(), (int(m.group(1)) if m else rough_tokens(full_prompt)), not bool(m)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="llama3.2", help="Downloaded local Ollama model")
    args = ap.parse_args()
    if not shutil.which("ollama"):
        raise SystemExit("Ollama not found. Install Ollama and download a local model first.")
    PROMPT_DIR.mkdir(exist_ok=True)
    runs = [("0_examples",[]),("2_examples",EXAMPLES[:2]),("3_examples",EXAMPLES[:3]),
            ("5_examples",EXAMPLES[:5]),("5_examples_reversed",list(reversed(EXAMPLES[:5])))]
    wrong = [dict(e) for e in EXAMPLES[:5]]
    wrong[2] = {**wrong[2],"category":"technical_issue"}  # intentionally incorrect demonstration
    runs.append(("5_examples_one_wrong",wrong))
    for name, demos in runs:
        (PROMPT_DIR/f"{name}.txt").write_text(SYSTEM+"\n\n"+user_prompt(demos)+"\n",encoding="utf-8")
    report = {"model":args.model,"runs":{}}
    print("Run                         | Examples | Accuracy | Tokens per call")
    print("----------------------------|----------|----------|----------------")
    for name, demos in runs:
        print("Running "+name+"...")
        raw, tokens, estimated = call_ollama(args.model,user_prompt(demos))
        (ROOT/"task2_debug_response.txt").write_text(raw,encoding="utf-8")
        predictions = parse_predictions(raw)
        rows=[]; correct=0
        for t in TICKETS:
            p=predictions.get(t["id"],{})
            cat=p.get("category","MISSING"); pri=p.get("priority","MISSING")
            ok=(cat==t["category"] and pri==t["priority"]); correct+=int(ok)
            rows.append({"id":t["id"],"predicted_category":cat,"predicted_priority":pri,
                         "label_category":t["category"],"label_priority":t["priority"],"correct":ok})
        report["runs"][name]={"examples":len(demos),"accuracy":f"{correct}/10",
            "prompt_tokens":tokens,"token_count_estimated":estimated,"demonstrations":demos,
            "model_response":raw,"tickets":rows}
        t=f"~{tokens} (estimate)" if estimated else str(tokens)
        print(f"{name:27} | {len(demos):8} | {correct}/10     | {t}")
    main_runs=[report["runs"][f"{n}_examples"] for n in (2,3,5)]
    best=max(main_runs,key=lambda r:(int(r["accuracy"].split("/")[0]),-r["prompt_tokens"]))
    report["recommendation"]=(f"Best observed: {best['examples']} examples, {best['accuracy']} accuracy, "
        f"{best['prompt_tokens']} prompt tokens/call. Highest accuracy wins; ties favor fewer tokens.")
    report["when_few_shot_is_better"] = [
        "Few-shot helps when category boundaries are ambiguous and examples show how to resolve them.",
        "It is useful when the task has specialized rules that are hard to explain briefly.",
        "It can improve consistency when examples closely match the real tickets being classified.",
        "Use it when measured accuracy gains justify the extra prompt tokens and latency.",
    ]
    (ROOT/"task2_results.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print("\n"+report["recommendation"])
    print("\nWhen few-shot is better than zero-shot:")
    for line in report["when_few_shot_is_better"]:
        print("- "+line)
    print("Detailed output: task2_results.json")
    if any(x["token_count_estimated"] for x in report["runs"].values()):
        print("Some token counts are approximate: this Ollama CLI did not report prompt eval count.")

if __name__=="__main__":
    try: main()
    except (RuntimeError,ValueError,json.JSONDecodeError) as e: raise SystemExit("Error: "+str(e))
