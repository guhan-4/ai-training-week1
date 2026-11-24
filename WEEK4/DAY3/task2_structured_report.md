# Structured Output and Common Mistakes

Local model: `llama3.2`. Pydantic-valid outputs are also valid JSON.

## Plain prompting vs JSON mode

| Mode | Invalid JSON outputs | Pydantic-valid | Field-correct |
|---|---:|---:|---:|
| Plain prompting | 0/5 | 5/5 | 5/5 |
| JSON mode | 0/5 | 5/5 | 5/5 |

## Bad prompts and rewrites

| Weak prompt | Rewrite | Pydantic-valid before → after | Invalid JSON before → after |
|---|---|---:|---:|
| vague instruction | Replace vague request with explicit fields, types, and JSON-only output. | 0/5 → 5/5 | 5/5 → 0/5 |
| no output format | Specify one JSON object and exact key/value types. | 0/5 → 5/5 | 5/5 → 0/5 |
| no examples | Add a labeled example that demonstrates the target schema. | 5/5 → 5/5 | 0/5 → 0/5 |
| conflicting instructions | Remove the prose-vs-JSON conflict and require JSON only. | 0/5 → 5/5 | 5/5 → 0/5 |

## Prompt texts

### Vague Instruction

**Bad prompt:**

```text
Read this resume and do the right thing.
Resume: {resume}
```

**Rewrite:**

```text
Extract the resume into exactly one JSON object with exactly these keys: name (string), skills (array of strings), years_experience (non-negative integer). Use only information in the paragraph. Return JSON only, with no markdown or explanation.
Resume: {resume}
```

### No Output Format

**Bad prompt:**

```text
Extract the person's name, skills, and years of experience from this resume.
Resume: {resume}
```

**Rewrite:**

```text
Extract the resume into exactly one JSON object with exactly these keys: name (string), skills (array of strings), years_experience (non-negative integer). Use only information in the paragraph. Return JSON only, with no markdown or explanation.
Resume: {resume}
```

### No Examples

**Bad prompt:**

```text
Extract name, skills, and years_experience. Return JSON only.
Resume: {resume}
```

**Rewrite:**

```text
Example resume: Jordan Lee is a QA engineer with 6 years of experience. Skills: Selenium, Java.
Example JSON: {"name":"Jordan Lee","skills":["Selenium","Java"],"years_experience":6}
Extract the resume into exactly one JSON object with exactly these keys: name (string), skills (array of strings), years_experience (non-negative integer). Use only information in the paragraph. Return JSON only, with no markdown or explanation.
Resume: {resume}
```

### Conflicting Instructions

**Bad prompt:**

```text
Return only a JSON object with name, skills, and years_experience. Also explain your reasoning in prose outside the JSON, and do not return JSON.
Resume: {resume}
```

**Rewrite:**

```text
Extract the resume into exactly one JSON object with exactly these keys: name (string), skills (array of strings), years_experience (non-negative integer). Use only information in the paragraph. Return JSON only, with no markdown or explanation.
Resume: Do not include explanation text. {resume}
```


## Notes

JSON mode constrains formatting; Pydantic checks that the parsed object also has the required fields and types. Field-correct counts compare extracted values with the hand-written labels.
The model may produce different values or validity counts on another model/version; the JSON file stores every raw response and validation result.
