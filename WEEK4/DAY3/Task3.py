"""Chain-of-thought and sampling experiment using a local Ollama model.

No OpenAI key or third-party Python package is needed. Requires Ollama and a
local model (default llama3.2). Writes experiment_report.md and results.json.
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PROBLEMS = [
    {"id":"W1", "question":"24 apples are shared equally among 6 boxes. How many apples go in each box?", "answer":4},
    {"id":"W2", "question":"A bus has 18 passengers. At a stop, 7 get off and then 5 get on. How many passengers are on the bus now?", "answer":16},
    {"id":"W3", "question":"A notebook costs $3. Maya buys 4 notebooks and pays with a $20 bill. How many dollars should she get back?", "answer":8},
    {"id":"W4", "question":"A rectangular garden is 9 meters long and 7 meters wide. What is its area in square meters?", "answer":63},
    {"id":"W5", "question":"A car travels 180 miles at a steady speed of 60 miles per hour. How many hours does the trip take?", "answer":3},
]
CREATIVE_PROMPT = "Write a playful short story about a tiny robot discovering music."
SYSTEM = "You are a helpful assistant. Follow the user's requested format and answer accurately."


def run_cmd(args, timeout=900):
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or f"Command failed: {' '.join(args[:3])}")
    return p.stdout.strip(), p.stderr


def create_variant(base_model, name, temperature, top_p, folder):
    modelfile = folder / f"Modelfile_{name}"
    modelfile.write_text(
        f'FROM {base_model}\nSYSTEM """{SYSTEM}"""\n'
        f"PARAMETER temperature {temperature}\nPARAMETER top_p {top_p}\nPARAMETER num_predict 250\n",
        encoding="utf-8",
    )
    run_cmd(["ollama", "create", name, "-f", str(modelfile)], timeout=1800)
    return name


def ask(model_tag, prompt):
    output, _ = run_cmd(["ollama", "run", model_tag, prompt])
    return output


def answer_number(text):
    """Prefer an explicit final answer; fall back to the last number in the reply."""
    matches = re.findall(r"final answer\s*[:=]\s*(-?\d+(?:\.\d+)?)", text, flags=re.I)
    if not matches:
        matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(matches[-1]) if matches else None


def norm(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in row) + " |" for row in rows)
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="llama3.2", help="Installed local Ollama model name")
    args = parser.parse_args()
    if shutil.which("ollama") is None:
        raise SystemExit("Ollama was not found. Install Ollama and download a local model first.")

    results = {"model": args.model, "word_problems": {}, "creative_temperature": {}, "creative_top_p": {}}
    created = []
    with tempfile.TemporaryDirectory(prefix="task3_ollama_") as tmp:
        folder = Path(tmp)
        try:
            # Same questions, model, and sampling settings; only this phrase changes.
            for label, add_cot in (("without_step_by_step", False), ("with_step_by_step", True)):
                tag = f"task3-{label.replace('_', '-')}-t0"
                create_variant(args.model, tag, 0, 0.95, folder)
                created.append(tag)
                scored = []
                for item in PROBLEMS:
                    cot = " Think step by step before giving the final answer." if add_cot else ""
                    prompt = (f"Solve this word problem.{cot} Give a concise response ending with "
                              f"'Final answer: <number>'.\nProblem: {item['question']}")
                    raw = ask(tag, prompt)
                    number = answer_number(raw)
                    scored.append({"id": item["id"], "question": item["question"],
                                   "expected": item["answer"], "predicted": number,
                                   "correct": number == item["answer"], "response": raw})
                results["word_problems"][label] = {
                    "accuracy": f"{sum(x['correct'] for x in scored)}/5", "items": scored}

            # Temperature sweep: five identical prompt calls for each temperature.
            for temp in (0, 0.7, 1.2):
                tag = f"task3-temp-{str(temp).replace('.', '-')}-p095"
                create_variant(args.model, tag, temp, 0.95, folder)
                created.append(tag)
                texts = [ask(tag, CREATIVE_PROMPT) for _ in range(5)]
                unique = len({norm(x) for x in texts})
                results["creative_temperature"][str(temp)] = {
                    "unique_responses": f"{unique}/5", "responses": texts}

            # Top-p sweep at fixed temperature 0.7, with five identical calls each.
            for top_p in (0.3, 0.95):
                tag = f"task3-temp-0-7-p-{str(top_p).replace('.', '-') }"
                create_variant(args.model, tag, 0.7, top_p, folder)
                created.append(tag)
                texts = [ask(tag, CREATIVE_PROMPT) for _ in range(5)]
                unique = len({norm(x) for x in texts})
                results["creative_top_p"][str(top_p)] = {
                    "temperature": 0.7, "unique_responses": f"{unique}/5", "responses": texts}
        finally:
            for tag in created:
                subprocess.run(["ollama", "rm", tag], capture_output=True, text=True,
                               encoding="utf-8", timeout=120)

    # Build the requested comparison tables and interpret the observed variation.
    cot_rows = []
    for label, friendly in (("without_step_by_step", "No step-by-step"),
                            ("with_step_by_step", "Think step by step")):
        data = results["word_problems"][label]
        cot_rows.append([friendly, data["accuracy"]])

    temp_rows = [[t, results["creative_temperature"][str(t)]["unique_responses"]] for t in (0, 0.7, 1.2)]
    top_rows = [[p, 0.7, results["creative_top_p"][str(p)]["unique_responses"]] for p in (0.3, 0.95)]
    temp_unique = [int(results["creative_temperature"][str(t)]["unique_responses"].split("/")[0]) for t in (0, 0.7, 1.2)]
    if temp_unique[2] > temp_unique[0]:
        temp_note = "The 1.2 setting produced more distinct stories than 0, showing greater variation in this run; 0.7 was between them or tied."
    elif temp_unique[1] > temp_unique[0]:
        temp_note = "The sampled stories varied more at 0.7 than at 0; 1.2 did not exceed 0 in distinct count in this run."
    else:
        temp_note = "The five outputs had similar distinct counts across temperatures in this run; a different model or run may vary."
    low_p = int(results["creative_top_p"]["0.3"]["unique_responses"].split("/")[0])
    high_p = int(results["creative_top_p"]["0.95"]["unique_responses"].split("/")[0])
    top_note = ("Top-p 0.95 produced more distinct responses than 0.3 in this run." if high_p > low_p else
                "Top-p 0.3 produced more distinct responses than 0.95 in this run." if low_p > high_p else
                "Both top-p settings produced the same number of distinct responses in this run.")

    report = [
        "# Chain-of-Thought and Sampling Experiment", "",
        f"Local model: `{args.model}`. Each creative setting was sampled five times with the same prompt.", "",
        "## Word problems: accuracy", "", md_table(["Prompt condition", "Accuracy"], cot_rows), "",
        "### Per-question results", "",
        md_table(["Problem", "Expected", "Without step-by-step", "With step-by-step"], [
            [x["id"], x["expected"], x["predicted"], results["word_problems"]["with_step_by_step"]["items"][i]["predicted"]]
            for i, x in enumerate(results["word_problems"]["without_step_by_step"]["items"])]), "",
        "## Creative prompt: temperature variation", "",
        md_table(["Temperature", "Distinct responses"], temp_rows), "", temp_note, "",
        "## Creative prompt: top-p variation", "",
        md_table(["Top-p", "Temperature", "Distinct responses"], top_rows), "", top_note, "",
        "## Recommended settings", "",
        md_table(["Task", "Temperature", "Top-p", "Reason"], [
            ["Extraction", "0", "0.95", "Favor repeatable, schema-following answers."],
            ["Summarisation", "0.2", "0.95", "Keep wording stable while allowing natural phrasing."],
            ["Brainstorming", "0.8", "0.95", "Encourage varied ideas while keeping outputs relevant."],
        ]), "",
        "## When chain-of-thought is a waste of tokens", "",
        "Use it sparingly for trivial arithmetic or direct factual lookups where a concise answer is enough. ",
        "It is usually unnecessary for extraction, classification, and strict-format output. ",
        "For summaries, step-by-step reasoning can add length without improving the source-grounded summary. ",
        "Use a short rationale or direct answer when it meets the accuracy and auditability needs.", "",
        "## Sampled creative responses", "",
        "Full outputs from each repeated prompt are in `results.json`.",
    ]
    (ROOT / "experiment_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (ROOT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(report))
    print(f"\nSaved report to {ROOT / 'experiment_report.md'} and raw results to {ROOT / 'results.json'}")

if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Error: {exc}")
