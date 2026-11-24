"""Structured-output experiment with a local Ollama model and Pydantic.

Compares plain JSON-instruction prompting with Ollama JSON mode, and tests four
weak prompts against rewrites on the same five resume paragraphs. No OpenAI
account or key is used. Requires Ollama, a downloaded model, and pydantic.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

try:
    from pydantic import BaseModel, Field, StrictInt, StrictStr, ValidationError
except ImportError:
    raise SystemExit("Missing Pydantic. Install it in this Python environment: python -m pip install pydantic")

ROOT = Path(__file__).resolve().parent
RESUMES = [
    {"id":"R1", "text":"Aarav Mehta is a software developer with 3 years of experience building web applications. His skills include Python, Django, PostgreSQL, and Docker.", "expected":{"name":"Aarav Mehta","skills":["Python","Django","PostgreSQL","Docker"],"years_experience":3}},
    {"id":"R2", "text":"Mina Park has worked as a data analyst for 5 years. She uses SQL, Excel, Power BI, and Python to create reports and dashboards.", "expected":{"name":"Mina Park","skills":["SQL","Excel","Power BI","Python"],"years_experience":5}},
    {"id":"R3", "text":"Luis Ortega is a cybersecurity analyst with 2 years of professional experience. His technical skills are Linux, Wireshark, Splunk, and incident response.", "expected":{"name":"Luis Ortega","skills":["Linux","Wireshark","Splunk","incident response"],"years_experience":2}},
    {"id":"R4", "text":"Nadia Hassan has 7 years of experience as a UX designer. She is skilled in Figma, prototyping, usability testing, and accessibility design.", "expected":{"name":"Nadia Hassan","skills":["Figma","prototyping","usability testing","accessibility design"],"years_experience":7}},
    {"id":"R5", "text":"Ethan Brooks is a cloud engineer with 4 years of experience managing infrastructure. His skills include AWS, Terraform, Kubernetes, and CI/CD.", "expected":{"name":"Ethan Brooks","skills":["AWS","Terraform","Kubernetes","CI/CD"],"years_experience":4}},
]

class Resume(BaseModel):
    name: StrictStr
    skills: list[StrictStr]
    years_experience: StrictInt = Field(ge=0)

    class Config:
        extra = "forbid"

SCHEMA_INSTRUCTION = (
    "Extract the resume into exactly one JSON object with exactly these keys: "
    "name (string), skills (array of strings), years_experience (non-negative integer). "
    "Use only information in the paragraph. Return JSON only, with no markdown or explanation.\nResume: "
)
EXAMPLE = (
    "Example resume: Jordan Lee is a QA engineer with 6 years of experience. Skills: Selenium, Java.\n"
    'Example JSON: {"name":"Jordan Lee","skills":["Selenium","Java"],"years_experience":6}\n'
)

BAD_PROMPTS = {
    "vague_instruction": "Read this resume and do the right thing.\nResume: {resume}",
    "no_output_format": "Extract the person's name, skills, and years of experience from this resume.\nResume: {resume}",
    "no_examples": "Extract name, skills, and years_experience. Return JSON only.\nResume: {resume}",
    "conflicting_instructions": "Return only a JSON object with name, skills, and years_experience. Also explain your reasoning in prose outside the JSON, and do not return JSON.\nResume: {resume}",
}
REWRITES = {
    "vague_instruction": SCHEMA_INSTRUCTION + "{resume}",
    "no_output_format": SCHEMA_INSTRUCTION + "{resume}",
    "no_examples": EXAMPLE + SCHEMA_INSTRUCTION + "{resume}",
    "conflicting_instructions": SCHEMA_INSTRUCTION + "Do not include explanation text. {resume}",
}


def call_model(model, prompt, json_mode=False):
    cmd = ["ollama", "run", model]
    if json_mode:
        cmd += ["--format", "json"]
    cmd.append(prompt)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=600)
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or "Ollama failed to generate a response")
    return p.stdout.strip()


def validate_output(raw):
    result = {"raw": raw, "json_valid": False, "pydantic_valid": False, "parsed": None, "errors": []}
    try:
        obj = json.loads(raw)
        result["json_valid"] = True
    except json.JSONDecodeError as exc:
        result["errors"].append(f"json.loads: {exc.msg} at character {exc.pos}")
        return result
    try:
        if hasattr(Resume, "model_validate"):
            parsed = Resume.model_validate(obj)
            result["parsed"] = parsed.model_dump()
        else:
            parsed = Resume.parse_obj(obj)
            result["parsed"] = parsed.dict()
        result["pydantic_valid"] = True
    except ValidationError as exc:
        result["errors"].append("Pydantic: " + str(exc))
    return result


def run_condition(model, prompt_template, condition, json_mode=False):
    outputs = []
    for resume in RESUMES:
        prompt = prompt_template.replace("{resume}", resume["text"])
        raw = call_model(model, prompt, json_mode=json_mode)
        checked = validate_output(raw)
        parsed = checked["parsed"]
        checked["id"] = resume["id"]
        checked["field_correct"] = bool(parsed and parsed["name"].casefold() == resume["expected"]["name"].casefold()
            and set(x.casefold() for x in parsed["skills"]) == set(x.casefold() for x in resume["expected"]["skills"])
            and parsed["years_experience"] == resume["expected"]["years_experience"])
        outputs.append(checked)
    return outputs


def summary(outputs):
    return {"invalid_json": sum(not x["json_valid"] for x in outputs),
            "invalid_pydantic": sum(not x["pydantic_valid"] for x in outputs),
            "field_correct": sum(x["field_correct"] for x in outputs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="llama3.2", help="Downloaded local Ollama model")
    args = parser.parse_args()
    if not shutil.which("ollama"):
        raise SystemExit("Ollama not found. Install Ollama and download a local model first.")

    results = {"model": args.model, "resumes": RESUMES, "prompt_texts": {
        "plain_and_json_mode": SCHEMA_INSTRUCTION + "{resume}",
        "bad": BAD_PROMPTS, "rewritten": REWRITES,
    }, "conditions": {}, "rewrite_tests": {}}
    print("Running plain prompting (5 resumes)...")
    results["conditions"]["plain"] = run_condition(args.model, SCHEMA_INSTRUCTION + "{resume}", "plain")
    print("Running Ollama JSON mode (5 resumes)...")
    results["conditions"]["json_mode"] = run_condition(args.model, SCHEMA_INSTRUCTION + "{resume}", "json_mode", json_mode=True)

    for name, bad_template in BAD_PROMPTS.items():
        print(f"Testing prompt: {name}...")
        before = run_condition(args.model, bad_template, name + "_bad")
        after = run_condition(args.model, REWRITES[name], name + "_rewritten")
        results["rewrite_tests"][name] = {"bad": before, "rewritten": after}

    plain = summary(results["conditions"]["plain"])
    json_mode = summary(results["conditions"]["json_mode"])
    print("\nPlain prompting: " + str(plain["invalid_json"]) + "/5 invalid JSON")
    print("JSON mode: " + str(json_mode["invalid_json"]) + "/5 invalid JSON")
    print("\nPrompt rewrite improvement (Pydantic-valid / 5):")
    rewrite_rows = []
    for name, pair in results["rewrite_tests"].items():
        before, after = summary(pair["bad"]), summary(pair["rewritten"])
        rewrite_rows.append({"prompt": name, "before_valid": 5-before["invalid_pydantic"],
                             "after_valid": 5-after["invalid_pydantic"],
                             "before_invalid_json": before["invalid_json"],
                             "after_invalid_json": after["invalid_json"]})
        print(f"{name}: {5-before['invalid_pydantic']}/5 -> {5-after['invalid_pydantic']}/5 Pydantic-valid; "
              f"invalid JSON {before['invalid_json']}/5 -> {after['invalid_json']}/5")
    results["summary"] = {"plain": plain, "json_mode": json_mode, "rewrites": rewrite_rows}

    output_json = ROOT / "task2_structured_results.json"
    output_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    report = ["# Structured Output and Common Mistakes", "",
              f"Local model: `{args.model}`. Pydantic-valid outputs are also valid JSON.", "",
              "## Plain prompting vs JSON mode", "",
              "| Mode | Invalid JSON outputs | Pydantic-valid | Field-correct |", "|---|---:|---:|---:|",
              f"| Plain prompting | {plain['invalid_json']}/5 | {5-plain['invalid_pydantic']}/5 | {plain['field_correct']}/5 |",
              f"| JSON mode | {json_mode['invalid_json']}/5 | {5-json_mode['invalid_pydantic']}/5 | {json_mode['field_correct']}/5 |", "",
              "## Bad prompts and rewrites", "",
              "| Weak prompt | Rewrite | Pydantic-valid before → after | Invalid JSON before → after |", "|---|---|---:|---:|"]
    display = {
      "vague_instruction":"Replace vague request with explicit fields, types, and JSON-only output.",
      "no_output_format":"Specify one JSON object and exact key/value types.",
      "no_examples":"Add a labeled example that demonstrates the target schema.",
      "conflicting_instructions":"Remove the prose-vs-JSON conflict and require JSON only.",
    }
    for r in rewrite_rows:
        report.append(f"| {r['prompt'].replace('_',' ')} | {display[r['prompt']]} | {r['before_valid']}/5 → {r['after_valid']}/5 | {r['before_invalid_json']}/5 → {r['after_invalid_json']}/5 |")
    report += ["", "## Prompt texts", ""]
    for name, bad in BAD_PROMPTS.items():
        report += [f"### {name.replace('_',' ').title()}", "", "**Bad prompt:**", "", "```text", bad, "```", "",
                   "**Rewrite:**", "", "```text", REWRITES[name], "```", ""]
    report += ["", "## Notes", "",
               "JSON mode constrains formatting; Pydantic checks that the parsed object also has the required fields and types. Field-correct counts compare extracted values with the hand-written labels.",
               "The model may produce different values or validity counts on another model/version; the JSON file stores every raw response and validation result.", ""]
    report_path = ROOT / "task2_structured_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"\nSaved report: {report_path}")
    print(f"Saved per-response validation: {output_json}")

if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        raise SystemExit("Error: " + str(exc))
