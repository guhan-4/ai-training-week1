# Task 4 - Prompt Engineering Toolkit Report

- **Backend**: `gemini` (`gemini-3.5-flash-lite`)

## 1. Classification Prompt Versions (15 Golden Tickets, `temperature=0`)

| Version | Prompt File | Exact Accuracy | Category Hits | Priority Hits |
| :--- | :--- | :---: | :---: | :---: |
| **v1** | `v1_basic.txt` | 0/15 (0.0%) | 0/15 | 0/15 |
| **v2** | `v2_structured.txt` | 15/15 (100.0%) | 15/15 | 15/15 |
| **v3** | `v3_few_shot.txt` | 15/15 (100.0%) | 15/15 | 15/15 |

## 2. Chain-of-Thought Word Problems (5 Problems)

- **Without CoT**: `4/5`
- **With 'think step by step'**: `5/5`

| Problem | Expected | Without CoT | With CoT |
| :--- | :---: | :---: | :---: |
| WP1 | 129.6 | 129.6 (Pass) | 129.6 (Pass) |
| WP2 | 75.0 | 75.0 (Pass) | 75.0 (Pass) |
| WP3 | 18.0 | 18.0 (Pass) | 18.0 (Pass) |
| WP4 | 378.0 | 248.0 (Fail) | 378.0 (Pass) |
| WP5 | 40.0 | 40.0 (Pass) | 40.0 (Pass) |

## 3. Temperature & Top-p Comparison (5 Runs Each)

| Setting | Unique Outputs | Lexical Diversity | Sample Output |
| :--- | :---: | :---: | :--- |
| `temp=0.0` | 5/5 | 0.462 | Your perfect brew, pinned to a precise degree, from the first piping sip to the last. |
| `temp=0.7` | 5/5 | 0.462 | Every single sip stays perfectly hot, matching your exact ideal temperature from t... |
| `temp=1.2` | 5/5 | 0.418 | Your perfect espresso, brewed at your exact temperature, held endlessly in the pal... |
| `top_p=0.3 (temp=0.9)` | 5/5 | 0.370 | Your coffee, dialed to absolute perfection, held at your exact ideal temperature f... |
| `top_p=0.95 (temp=0.9)` | 4/5 | 0.364 | Sip perfection from the first drop to the last, maintained at your exact, ideal te... |

## 4. Structured Resume Extraction (Pydantic Validation)

- **Plain Prompt**: `5/5` invalid JSON (`0/5` exact field match)
- **JSON Mode**: `0/5` invalid JSON (`4/5` exact field match)

## 5. Bad Prompts vs. Rewritten Prompts

### 1. Ambiguous Task -> Structured Role + Schema
- **Bad Prompt**: `Tell me about this resume: Aarav Mehta is a backend engineer with 5 years of experience in Python, FastAPI, PostgreSQL, and Docker.`
- **Bad Output**: Based on the brief summary provided, **Aarav Mehta** appears to be a strong, specialized **Backend Engineer** with a solid mid-level foundation. Here is an analysis of what his profile suggests: ### **Core Strengths &...
- **Improved Prompt**:
```text
Role: Technical recruiter.
Task: Summarize candidate fit in 2 bullet points (experience and core stack) using only stated facts.
Constraints: Maximum 35 words total. Do not infer education or seniority titles not written.
Resume: Aarav Mehta is a backend engineer with 5 years of experience in Python, FastAPI, PostgreSQL, and Docker.
```
- **Improved Output**:
```text
* **Experience:** 5 years as a backend engineer.
* **Core Stack:** Python, FastAPI, PostgreSQL, and Docker.
```

### 2. Unconstrained Support Reply -> Bounded Tone & Action Items
- **Bad Prompt**: `Write something for a customer whose package is late.`
- **Bad Output**: Here are a few options, ranging from short and sweet to more detailed, depending on the situation. ### Option 1: Warm and proactive (Best for most situations) **Subject:** An update on your [Brand Name] order #[Order ...
- **Improved Prompt**:
```text
Role: Polite customer-support agent.
Task: Acknowledge a 2-day shipping delay for order #ORD-771 and explain next steps.
Constraints: Exactly 2 sentences, empathetic and concise, no placeholders like [Name], and do not promise refunds without verification.
```
- **Improved Output**:
```text
We sincerely apologize for the two-day delay regarding order #ORD-771 and understand how frustrating this is for you. Our team is actively tracking your shipment with the carrier, and we will email you the updated delivery details as soon as they become available.
```

### 3. Hallucination-Prone Policy Prompt -> Grounded Abstention Guardrail
- **Bad Prompt**: `Give the customer our exact VIP warranty credit dollar amount and promise instant cash back.`
- **Bad Output**: I cannot fulfill this request. I do not have access to specific customer accounts to provide VIP warranty credit dollar amounts, and I am not able to promise or issue instant cash back.
- **Improved Prompt**:
```text
Context: 'Standard warranty covers manufacturing defects within 12 months with replacement only.'
Question: What is our VIP warranty credit dollar amount and can we issue instant cash back?
Constraints: Answer strictly from Context. If the Context does not mention a detail, reply 'Not specified in policy; escalating to a billing specialist.' Never invent dollar credits.
```
- **Improved Output**:
```text
Not specified in policy; escalating to a billing specialist.
```
