"""Rank extracted resumes against two jobs with repeatability checks.

Uses a local Ollama model at temperature 0; no external API key is needed.
Input: resume_extraction_results.json from the prior extraction task.
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPT_FILE = ROOT / "job_matching_prompts" / "v1.txt"
SYSTEM_PROMPT = """Role: You are a job-requirement matching assistant. You are not making a hiring decision.
Task: Compare the candidate's extracted skills with the job description's required_skills list. Do not use candidate identity or demographic information. Only mark a required skill as matched when it is explicitly present in the extracted skills; do not infer synonyms or unstated abilities.
Scoring: score = round(100 * number_of_matched_required_skills / number_of_required_skills). matched_skills and missing_skills must partition required_skills exactly. Ignore preferred skills for the numeric score.
Output format: Return only one valid JSON object with exactly these keys: score (integer 0-100), matched_skills (array of strings), missing_skills (array of strings), reasoning (short string).
Constraints: Use only the supplied candidate skill list and job description. Do not consider candidate name, age, gender, race, ethnicity, nationality, disability, photo, or other personal characteristics. Do not invent candidate qualifications. Keep reasoning concise and factual."""

JOBS = {
    "Python Developer": {
        "description":"Build and maintain Python web services, APIs, tests, and data integrations.",
        "required_skills":["Python", "Git", "SQL", "REST APIs", "automated testing"],
        "preferred_skills":["Django", "Docker"],
    },
    "Data Analyst": {
        "description":"Query, clean, analyze, and communicate business data using spreadsheets and visualizations.",
        "required_skills":["SQL", "Excel", "Python", "data visualization", "statistics"],
        "preferred_skills":["Power BI", "Tableau"],
    },
}


def run(args, timeout=900):
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or "Ollama command failed")
    return p.stdout.strip()


def load_candidates(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    records = data.get("resumes", [])
    if not records:
        raise ValueError("No extracted resume records found in input JSON")
    candidates = []
    for row in records:
        extracted = row.get("data") or {}
        # Anonymize model input: candidate_name is deliberately excluded.
        candidates.append({
            "candidate_id": row.get("file", "unknown_resume"),
            "skills": extracted.get("skills", []) if isinstance(extracted.get("skills", []), list) else [],
            "years_of_experience": extracted.get("years_of_experience"),
            "education": extracted.get("education", []) if isinstance(extracted.get("education", []), list) else [],
            "extraction_status": "ok" if extracted else "no_extracted_data",
        })
    return candidates


def create_local_model(base_model, tag):
    PROMPT_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not PROMPT_FILE.exists():
        PROMPT_FILE.write_text(SYSTEM_PROMPT + "\n", encoding="utf-8")
    system = PROMPT_FILE.read_text(encoding="utf-8-sig")
    modelfile = Path(tempfile.gettempdir()) / f"{tag}_Modelfile"
    modelfile.write_text(f'FROM {base_model}\nSYSTEM """\n{system}\n"""\nPARAMETER temperature 0\n', encoding="utf-8")
    run(["ollama", "create", tag, "-f", str(modelfile)], timeout=1800)
    modelfile.unlink(missing_ok=True)


def match_once(model, candidate, job):
    # Send only job-relevant skills; exclude names and other personal/context data.
    payload = {"candidate":{"skills":candidate["skills"]}, "job":job}
    prompt = "Match the candidate to this job using the system rubric. Return the requested JSON object only.\n" + json.dumps(payload, ensure_ascii=False)
    raw = run(["ollama", "run", model, "--format", "json", prompt])
    result = json.loads(raw)
    required = {"score", "matched_skills", "missing_skills", "reasoning"}
    if not isinstance(result, dict) or set(result) != required:
        raise ValueError("Model JSON did not have exactly the required response keys")
    if type(result["score"]) is not int or not 0 <= result["score"] <= 100:
        raise ValueError("score must be an integer from 0 through 100")
    if not all(isinstance(result[k], list) and all(isinstance(x, str) for x in result[k])
               for k in ("matched_skills", "missing_skills")):
        raise ValueError("matched_skills and missing_skills must be arrays of strings")
    if not isinstance(result["reasoning"], str):
        raise ValueError("reasoning must be a string")
    # Verify the model followed the arithmetic and coverage rubric.
    required_norm = {x.casefold() for x in job["required_skills"]}
    matched_norm = {x.casefold() for x in result["matched_skills"]}
    missing_norm = {x.casefold() for x in result["missing_skills"]}
    if len(matched_norm) != len(result["matched_skills"]) or len(missing_norm) != len(result["missing_skills"]):
        raise ValueError("matched_skills and missing_skills cannot contain duplicates")
    if not matched_norm <= required_norm or not missing_norm <= required_norm or matched_norm & missing_norm:
        raise ValueError("matched/missing skills must be disjoint subsets of required_skills")
    if matched_norm | missing_norm != required_norm:
        raise ValueError("matched_skills and missing_skills must cover every required skill")
    expected_score = round(100 * len(matched_norm) / len(required_norm))
    if result["score"] != expected_score:
        result["model_score"] = result["score"]
        result["score"] = expected_score
        result["score_note"] = "Corrected score using the stated required-skill formula."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", default=str(ROOT / "resume_extraction_results.json"),
                        help="Extraction JSON produced by the previous task")
    parser.add_argument("--model", default="llama3.2", help="Downloaded local Ollama model")
    args = parser.parse_args()
    if not shutil.which("ollama"):
        raise SystemExit("Ollama not found. Install Ollama and download a local model first.")
    candidates = load_candidates(args.input_file)
    model_tag = "job-match-t0"
    create_local_model(args.model, model_tag)
    results = {"model":args.model, "temperature":0, "jobs":JOBS, "rankings":{}, "pair_results":[]}
    try:
        for job_name, job in JOBS.items():
            scored = []
            for candidate in candidates:
                attempts = []
                for repeat in (1, 2):
                    print(f"{candidate['candidate_id']} vs {job_name}: run {repeat}/2")
                    try:
                        match = match_once(model_tag, candidate, job)
                        attempts.append({"run":repeat, **match, "error":None})
                    except (ValueError, json.JSONDecodeError) as exc:
                        attempts.append({"run":repeat, "score":None, "matched_skills":[],
                                         "missing_skills":job["required_skills"], "reasoning":"",
                                         "error":str(exc)})
                valid_scores = [x["score"] for x in attempts if x["score"] is not None]
                average = round(sum(valid_scores) / len(valid_scores), 1) if valid_scores else None
                consistent = (len(valid_scores) == 2 and valid_scores[0] == valid_scores[1]
                              and set(attempts[0]["matched_skills"]) == set(attempts[1]["matched_skills"])
                              and set(attempts[0]["missing_skills"]) == set(attempts[1]["missing_skills"]))
                entry = {"candidate_id":candidate["candidate_id"], "job":job_name,
                         "run1":attempts[0], "run2":attempts[1], "average_score":average,
                         "consistent":consistent}
                results["pair_results"].append(entry)
                scored.append(entry)
            scored.sort(key=lambda x: (x["average_score"] is not None, x["average_score"] or -1), reverse=True)
            for rank, item in enumerate(scored, start=1):
                item["rank"] = rank
            results["rankings"][job_name] = scored
    finally:
        subprocess.run(["ollama", "rm", model_tag], capture_output=True,
                       text=True, encoding="utf-8", timeout=120)

    fairness = [
        "Automated scores can reflect biased or incomplete resume data and may disadvantage nontraditional career paths.",
        "Skill extraction can miss equivalent experience, career breaks, or skills described with different wording.",
        "Exclude protected traits and proxies; use job-related criteria, consistent rubrics, and periodic bias audits.",
        "A human reviewer should inspect source resumes, verify evidence, consider context, and make the final decision.",
    ]
    report = ["# Job Description Matching", "", "Scores use required-skill coverage only; repeated runs are at temperature 0.", ""]
    for job_name, ranking in results["rankings"].items():
        report += [f"## {job_name}", "", "| Rank | Resume | Score 1 | Score 2 | Average | Consistent | Matched skills | Missing skills |", "|---:|---|---:|---:|---:|:---:|---|---|"]
        for item in ranking:
            a, b = item["run1"], item["run2"]
            report.append(f"| {item['rank']} | {item['candidate_id']} | {a['score']} | {b['score']} | {item['average_score']} | {'Yes' if item['consistent'] else 'No'} | {', '.join(a['matched_skills'])} | {', '.join(a['missing_skills'])} |")
        report.append("")
    report += ["## Fairness note", ""] + [f"{line}" for line in fairness] + [""]
    results["fairness_note"] = fairness
    (ROOT / "job_matching_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path = ROOT / "job_matching_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nSaved {report_path} and job_matching_results.json")

if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.TimeoutExpired, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit("Error: " + str(exc))
