"""Run the eight-resume golden set against two prompt versions using TASK3.py."""
import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

import TASK3 as analyzer

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "golden_resumes.json").read_text(encoding="utf-8"))
PROMPTS = {
    "v1": (HERE / "TASK3_prompts" / "v1.txt").read_text(encoding="utf-8"),
    "v2": (HERE / "TASK3_prompts" / "v2.txt").read_text(encoding="utf-8"),
}
ALL_SKILLS = sorted({skill for item in DATA for skill in item["expected_skills"]}, key=str.lower)
JOB_DESCRIPTION = "Evaluate these required skills individually: " + ", ".join(ALL_SKILLS) + "."


def normalized(items):
    return {re.sub(r"\s+", " ", str(item)).strip().casefold() for item in items}


def skill_metrics(predicted_sets, expected_sets):
    true_positive = sum(len(pred & gold) for pred, gold in zip(predicted_sets, expected_sets))
    false_positive = sum(len(pred - gold) for pred, gold in zip(predicted_sets, expected_sets))
    false_negative = sum(len(gold - pred) for pred, gold in zip(predicted_sets, expected_sets))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    exact_accuracy = sum(pred == gold for pred, gold in zip(predicted_sets, expected_sets)) / len(expected_sets)
    return precision, recall, exact_accuracy


def run_prompt(client, prompt, pass_name):
    analyzer.SYSTEM_PROMPT = prompt
    results = []
    for item in DATA:
        response = client.post(
            "/analyze",
            data={"job_description": JOB_DESCRIPTION, "resume_text": item["resume_text"]},
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"{pass_name} failed for {item['id']}: HTTP {response.status_code}: {response.text}"
            )
        results.append(response.json())
        print(f"{pass_name}: completed {item['id']}")
    return results


def main():
    expected = [normalized(item["expected_skills"]) for item in DATA]
    with TestClient(analyzer.app) as client:
        v1 = run_prompt(client, PROMPTS["v1"], "v1")
        v2_run1 = run_prompt(client, PROMPTS["v2"], "v2 run 1")
        # A second pass with the same improved prompt measures score stability.
        v2_run2 = run_prompt(client, PROMPTS["v2"], "v2 run 2")

    outputs = {"v1": v1, "v2": v2_run1}
    print("\nGolden-set evaluation (micro skill metrics)")
    print("Prompt | Precision | Recall | Exact skill-set accuracy")
    print("-------|-----------|--------|------------------------")
    for version, rows in outputs.items():
        predicted = [normalized(row["matched_skills"]) for row in rows]
        precision, recall, accuracy = skill_metrics(predicted, expected)
        print(f"{version} | {precision:.2f} | {recall:.2f} | {accuracy:.2f}")

    differences = [
        abs(int(first["score"]) - int(second["score"]))
        for first, second in zip(v2_run1, v2_run2)
    ]
    average_difference = sum(differences) / len(differences)
    print(f"\nAverage absolute score difference across two v2 runs: {average_difference:.2f} points")
    report = {
        "resume_count": len(DATA),
        "v1": dict(zip(("precision", "recall", "exact_skill_set_accuracy"), skill_metrics([normalized(r["matched_skills"]) for r in v1], expected))),
        "v2": dict(zip(("precision", "recall", "exact_skill_set_accuracy"), skill_metrics([normalized(r["matched_skills"]) for r in v2_run1], expected))),
        "v2_average_absolute_score_difference": average_difference,
        "score_differences": differences,
    }
    output = HERE / "TASK3_evaluation_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved detailed metrics to {output}")


if __name__ == "__main__":
    main()