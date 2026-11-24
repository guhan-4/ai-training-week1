# Chain-of-Thought and Sampling Experiment

Local model: `llama3.2`. Each creative setting was sampled five times with the same prompt.

## Word problems: accuracy

| Prompt condition | Accuracy |
|---|---|
| No step-by-step | 5/5 |
| Think step by step | 5/5 |

### Per-question results

| Problem | Expected | Without step-by-step | With step-by-step |
|---|---|---|---|
| W1 | 4 | 4.0 | 4.0 |
| W2 | 16 | 16.0 | 16.0 |
| W3 | 8 | 8.0 | 8.0 |
| W4 | 63 | 63.0 | 63.0 |
| W5 | 3 | 3.0 | 3.0 |

## Creative prompt: temperature variation

| Temperature | Distinct responses |
|---|---|
| 0 | 2/5 |
| 0.7 | 5/5 |
| 1.2 | 5/5 |

The 1.2 setting produced more distinct stories than 0, showing greater variation in this run; 0.7 was between them or tied.

## Creative prompt: top-p variation

| Top-p | Temperature | Distinct responses |
|---|---|---|
| 0.3 | 0.7 | 5/5 |
| 0.95 | 0.7 | 5/5 |

Both top-p settings produced the same number of distinct responses in this run.

## Recommended settings

| Task | Temperature | Top-p | Reason |
|---|---|---|---|
| Extraction | 0 | 0.95 | Favor repeatable, schema-following answers. |
| Summarisation | 0.2 | 0.95 | Keep wording stable while allowing natural phrasing. |
| Brainstorming | 0.8 | 0.95 | Encourage varied ideas while keeping outputs relevant. |

## When chain-of-thought is a waste of tokens

Use it sparingly for trivial arithmetic or direct factual lookups where a concise answer is enough. 
It is usually unnecessary for extraction, classification, and strict-format output. 
For summaries, step-by-step reasoning can add length without improving the source-grounded summary. 
Use a short rationale or direct answer when it meets the accuracy and auditability needs.

## Sampled creative responses

Full outputs from each repeated prompt are in `results.json`.
