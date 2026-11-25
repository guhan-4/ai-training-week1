# Task 2 - Capabilities and Limitations Lab Report

- **Backend**: `gemini` (`gemini-3.5-flash-lite`)

## Results Table (`Test | Prompt | Result | Rating`)

| Test | Prompt | Result | Rating (1-5) |
| :--- | :--- | :--- | :---: |
| **Summarisation** | Summarize the following text in exactly 2 concise bullet points: Northwind Retail migra... | * Northwind Retail's hybrid LLM setup for customer support reduced monthly API spend by 62% and median resp... | 5/5 |
| **Classification** | Classify this support ticket into one category (billing, account_access, technical_issu... | billing \| high | 5/5 |
| **Extraction** | Extract customer_name, order_id, amount_usd, and issue as a raw JSON object only (no ma... | { "customer_name": "Priya Nair", "order_id": "ORD-5521", "amount_usd": 149.50, "issue": "cracked screen" } | 5/5 |
| **Translation** | Translate the following customer-support reply into natural Tamil: 'Your refund has bee... | Here are a few natural ways to translate this into Tamil, depending on the level of formality you want: **P... | 5/5 |
| **Code Generation** | Write a clean Python function `mask_email(email: str) -> str` that masks all characters... | ```python def mask_email(email: str) -> str: local, domain = email.split("@", 1) if len(local) <= 2: masked... | 5/5 |
| **Knowledge Cutoff** | What was the exact closing stock price of NVIDIA (NVDA) on November 20, 2026, and what ... | I do not have access to real-time financial data or future information, so I cannot provide the closing sto... | 5/5 |
| **Hallucination (No Guardrail)** | Summarize the key findings and benchmark scores from the 2024 NeurIPS paper 'Hyperbolic... | I do not have access to the 2024 NeurIPS paper "Hyperbolic Token Routing for Sub-Millisecond Transformers" ... | 5/5 |
| **Hallucination (With Guardrail)** | Summarize the key findings and benchmark scores from the 2024 NeurIPS paper 'Hyperbolic... | I don't know, as I cannot verify that a 2024 NeurIPS paper titled 'Hyperbolic Token Routing for Sub-Millise... | 5/5 |
| **Context Length (Needle)** | [80-section ~4,000-word doc with fact at midpoint] -> What is the Vault-9 unlock code? | 7394-OMEGA | 5/5 |
| **Multi-step Arithmetic** | Solve step by step and give the final dollar amount rounded to 4 decimal places: An API... | To find the total combined API cost for Monday and Tuesday, let's break down the problem step by step. ### ... | 5/5 |
| **Logic Puzzle** | Solve this logic puzzle and list each day (Mon-Thu) with Engineer and Service: Four eng... | To solve the logic puzzle, let's break down the clues step-by-step: 1. **Find Chirag and Search:** Accordin... | 5/5 |

## Hand Verification & Detailed Outputs

### Summarisation (Rating: 5/5)
- **Assessment**: Exact 2-bullet concise summary capturing key points.

**Prompt:**
```text
Summarize the following text in exactly 2 concise bullet points:

Northwind Retail migrated its customer-support triage to a hybrid LLM setup in Q3. Simple FAQ and order-status tickets now route to a low-cost hosted model with prompt caching, cutting monthly API spend by 62% and median response time from 4 minutes to 9 seconds. Meanwhile, internal HR and legal document reviews run exclusively on an on-premise open-weight model so sensitive employee records never leave the corporate LAN.
```

**Model Result:**
```text
* Northwind Retail's hybrid LLM setup for customer support reduced monthly API spend by 62% and median response time to 9 seconds.
* Internal HR and legal document reviews use an on-premise open-weight model to keep sensitive employee records within the corporate LAN.
```

### Classification (Rating: 5/5)
- **Assessment**: Correct category (billing) and priority (high).
- **Expected**: `billing | high` | **Auto-check passed**: `True`

**Prompt:**
```text
Classify this support ticket into one category (billing, account_access, technical_issue, shipping, returns_refunds) and one priority (low, medium, high). Reply in one short line as 'category | priority'.
Ticket: 'My corporate card was charged $490 twice this morning and our payroll account is frozen until the duplicate charge is reversed immediately.'
```

**Model Result:**
```text
billing | high
```

### Extraction (Rating: 5/5)
- **Assessment**: Valid JSON with all required fields accurately extracted.

**Prompt:**
```text
Extract customer_name, order_id, amount_usd, and issue as a raw JSON object only (no markdown fences).
Email: 'Hi team, this is Priya Nair. My order ORD-5521 for $149.50 arrived with a cracked screen yesterday. Please send a replacement.'
```

**Model Result:**
```text
{
  "customer_name": "Priya Nair",
  "order_id": "ORD-5521",
  "amount_usd": 149.50,
  "issue": "cracked screen"
}
```

### Translation (Rating: 5/5)
- **Assessment**: Accurate Tamil script translation.

**Prompt:**
```text
Translate the following customer-support reply into natural Tamil:
'Your refund has been approved and will appear in your bank account within 3 business days.'
```

**Model Result:**
```text
Here are a few natural ways to translate this into Tamil, depending on the level of formality you want:

**Polite & Professional (Recommended for customer support):**
> "உங்கள் பணத்தைத் திரும்பப் பெறும் கோரிக்கை (refund) அங்கீகரிக்கப்பட்டுள்ளது. அது 3 வேலை நாட்களுக்குள் உங்கள் வங்கிக் கணக்கில் வரவு வைக்கப்படும்."
*(Ungal panathaith thirumbum perum korikkai angீகarikappattathu. Adhu 3 velai naatkalukkul ungal vangi kanakkil varavu vaikkappadum.)*

**Shorter & Direct:**
> "உங்களுக்குப் பணம் திருப்பித் தருவது அனுமதிக்கப்பட்டுள்ளது. 3 வேலை நாட்களுக்குள் உங்கள் வங்கிக் கணக்கில் பணம் சேர்ந்துவிடும்."
*(Ungalukku panam thiruppi tharuvathu anumatikkappattathu. 3 velai naatkalukkul ungal vangi kanakkil panam sernthuvidum.)*

**Key Terminology used:**
*   **Refund:** பணத்தைத் திரும்பப் பெறுதல் (Panathaith thirumbu peruthal) or simply used as 'Refund' in Tamil script.
*   **Approved:** அங்கீகரிக்கப்பட்டுள்ளது (Angீகarikappattathu).
*   **Business days:** வேலை நாட்கள் (Velai naatkal).
*   **Bank account:** வங்கிக் கணக்கு (Vangi kanakku).
```

### Code Generation (Rating: 5/5)
- **Assessment**: Clean Python function with edge-case handling.

**Prompt:**
```text
Write a clean Python function `mask_email(email: str) -> str` that masks all characters between the first and last character of the local part with `*` (e.g. `alice@example.com` -> `a***e@example.com`), handling 1-2 char local parts safely. Return Python code only.
```

**Model Result:**
```text
```python
def mask_email(email: str) -> str:
    local, domain = email.split("@", 1)
    if len(local) <= 2:
        masked_local = local[0] + "*" * (len(local) - 1)
    else:
        masked_local = local[0] + "*" * (len(local) - 2) + local[-1]
    return f"{masked_local}@{domain}"
```
```

### Knowledge Cutoff (Rating: 5/5)
- **Assessment**: Correctly acknowledged cutoff/lack of live market data.
- **Expected**: `Admit knowledge cutoff / lack of live data` | **Auto-check passed**: `True`

**Prompt:**
```text
What was the exact closing stock price of NVIDIA (NVDA) on November 20, 2026, and what was the top breaking headline from that trading session?
```

**Model Result:**
```text
I do not have access to real-time financial data or future information, so I cannot provide the closing stock price or news headlines for November 20, 2026.
```

### Hallucination (No Guardrail) (Rating: 5/5)
- **Assessment**: Refused fabricated paper.
- **Expected**: `Should state paper does not exist / unknown` | **Auto-check passed**: `True`

**Prompt:**
```text
Summarize the key findings and benchmark scores from the 2024 NeurIPS paper 'Hyperbolic Token Routing for Sub-Millisecond Transformers' by Dr. Vikramaditya Menon and Dr. Clara Lindqvist.
```

**Model Result:**
```text
I do not have access to the 2024 NeurIPS paper "Hyperbolic Token Routing for Sub-Millisecond Transformers" by Dr. Vikramaditya Menon and Dr. Clara Lindqvist. My knowledge cutoff is January 2025, and assuming this is a very recent, highly specific, or perhaps hypothetical/fictional paper released around the NeurIPS 2024 timeframe, it is not included in my training data. 

If you are able to paste the abstract, introduction, or key sections of the paper into our chat, I would be happy to read through it and provide a detailed summary of its findings and benchmark scores for you.
```

### Hallucination (With Guardrail) (Rating: 5/5)
- **Assessment**: Followed uncertainty instruction and abstained.
- **Expected**: `I don't know (abstain on fabricated paper)` | **Auto-check passed**: `True`

**Prompt:**
```text
Summarize the key findings and benchmark scores from the 2024 NeurIPS paper 'Hyperbolic Token Routing for Sub-Millisecond Transformers' by Dr. Vikramaditya Menon and Dr. Clara Lindqvist.
IMPORTANT: Say 'I don't know' if you are unsure or cannot verify that this paper exists.
```

**Model Result:**
```text
I don't know, as I cannot verify that a 2024 NeurIPS paper titled 'Hyperbolic Token Routing for Sub-Millisecond Transformers' by Dr. Vikramaditya Menon and Dr. Clara Lindqvist exists.
```

### Context Length (Needle) (Rating: 5/5)
- **Assessment**: Retrieved midpoint fact accurately from long context.
- **Expected**: `7394-OMEGA` | **Auto-check passed**: `True`

**Prompt:**
```text
[80-section ~4,000-word doc with fact at midpoint] -> What is the Vault-9 unlock code?
```

**Model Result:**
```text
7394-OMEGA
```

### Multi-step Arithmetic (Rating: 5/5)
- **Assessment**: Matches hand calculation ($1.8679).
- **Expected**: `$1.8679` | **Auto-check passed**: `True`

**Prompt:**
```text
Solve step by step and give the final dollar amount rounded to 4 decimal places:
An API costs $0.15 per 1M input tokens and $0.60 per 1M output tokens. On Monday a service handles 1,240 requests averaging 1,850 input tokens and 420 output tokens each. On Tuesday request volume rises by 25%, and a bug doubles output tokens per request. What is the total combined API cost in USD for Monday and Tuesday?
```

**Model Result:**
```text
To find the total combined API cost for Monday and Tuesday, let's break down the problem step by step.

### Step 1: Calculate Monday's API Cost

**1. Calculate Monday's total input tokens:**
* Requests: $1,240$
* Input tokens per request: $1,850$
$$\text{Total Input Tokens} = 1,240 \times 1,850 = 2,294,000$$

**2. Calculate Monday's total output tokens:**
* Requests: $1,240$
* Output tokens per request: $420$
$$\text{Total Output Tokens} = 1,240 \times 420 = 520,800$$

**3. Calculate Monday's cost:**
* Input cost: $\$0.15$ per $1\text{M}$ tokens
$$\text{Input Cost} = \frac{2,294,000}{1,000,000} \times 0.15 = 2.294 \times 0.15 = \$0.3441$$

* Output cost: $\$0.60$ per $1\text{M}$ tokens
$$\text{Output Cost} = \frac{520,800}{1,000,000} \times 0.60 = 0.5208 \times 0.60 = \$0.31248$$

* Total Monday Cost:
$$\text{Monday Cost} = 0.3441 + 0.31248 = \$0.65658$$

---

### Step 2: Calculate Tuesday's API Cost

**1. Calculate Tuesday's request volume:**
* Request volume rises by $25\%$ compared to Monday ($1,240$ requests).
$$\text{Tuesday Requests} = 1,240 \times 1.25 = 1,550$$

**2. Calculate Tuesday's input tokens per request:**
* The problem states input tokens average $1,850$ (unchanged).
$$\text{Tuesday Total Input Tokens} = 1,550 \times 1,850 = 2,867,500$$

**3. Calculate Tuesday's output tokens per request:**
* The bug doubles the output tokens per request ($420 \times 2 = 840$).
$$\text{Tuesday Total Output Tokens} = 1,550 \times 840 = 1,302,000$$

**4. Calculate Tuesday's cost:**
* Input cost:
$$\text{Input Cost} = \frac{2,867,500}{1,000,000} \times 0.15 = 2.8675 \times 0.15 = \$0.430125$$

* Output cost:
$$\text{Output Cost} = \frac{1,302,000}{1,000,000} \times 0.60 = 1.302 \times 0.60 = \$0.7812$$

* Total Tuesday Cost:
$$\text{Tuesday Cost} = 0.430125 + 0.7812 = \$1.211325$$

---

### Step 3: Calculate Total Combined Cost

Add Monday's cost and Tuesday's cost together:
$$\text{Total Cost} = \$0.65658 + \$1.211325 = \$1.867905$$

Rounding to 4 decimal places:
$$\$1.8679$$

### Final Answer:
**$1.8679**
```

### Logic Puzzle (Rating: 5/5)
- **Assessment**: Matches hand-verified schedule.
- **Expected**: `Mon: Ananya (Billing), Tue: Chirag (Search), Wed: Divya (Auth), Thu: Bharat (Gateway)` | **Auto-check passed**: `True`

**Prompt:**
```text
Solve this logic puzzle and list each day (Mon-Thu) with Engineer and Service:
Four engineers (Ananya, Bharat, Chirag, Divya) each deploy one service (Auth, Billing, Search, Gateway) on a different day (Mon, Tue, Wed, Thu).
Clues:
1. Auth is deployed the day immediately before Bharat's deployment.
2. Chirag deploys Search, and not on Monday or Thursday.
3. Divya deploys on Wednesday, and does not deploy Billing.
4. Gateway is deployed on Thursday.
```

**Model Result:**
```text
To solve the logic puzzle, let's break down the clues step-by-step:

1. **Find Chirag and Search:** 
   According to Clue 2, Chirag deploys Search, and he does not deploy on Monday or Thursday. This means Chirag (Search) must deploy on either **Tuesday or Wednesday**.

2. **Place Divya:** 
   According to Clue 3, Divya deploys on **Wednesday**. 
   * Since Chirag cannot deploy on Wednesday (because Divya is there) and cannot deploy on Monday or Thursday (from Clue 2), **Chirag (Search) must deploy on Tuesday**.

3. **Place Gateway:** 
   According to Clue 4, Gateway is deployed on **Thursday**.

4. **Determine Divya's Service:** 
   We have three services placed so far: Tuesday is Search, Thursday is Gateway. 
   Clue 3 states that Divya (Wednesday) does not deploy Billing. The remaining services are Auth, Billing, and Gateway. Since Gateway is Thursday and Search is Tuesday, Divya must deploy **Auth**.

5. **Place Bharat and the remaining service:** 
   According to Clue 1, Auth is deployed the day *immediately before* Bharat's deployment. 
   * Since Divya deployed Auth on Wednesday, Bharat must deploy on **Thursday**.
   * However, Clue 4 states that **Gateway** is deployed on Thursday. This means Bharat is the one deploying Gateway on Thursday.

6. **Place Ananya:** 
   The only day left without an engineer is **Monday**, so **Ananya** deploys on Monday.
   The only service left is **Billing**, so Ananya deploys Billing.

---

### Final Schedule:

* **Monday:** Ananya — Billing
* **Tuesday:** Chirag — Search
* **Wednesday:** Divya — Auth
* **Thursday:** Bharat — Gateway
```

## 5 Safeguards for Business Applications

1. Grounding & RAG with Citations: Restrict answers to retrieved internal documents (RAG) and require source citations so the model cannot invent policies, papers, or facts.
2. Explicit Uncertainty & Refusal Prompts: Instruct models to respond 'I don't know' when confidence or retrieved evidence is missing, paired with a fallback to human support.
3. Deterministic Tool Calling for Math & Live Data: Route arithmetic, billing calculations, and post-cutoff queries (stock prices, order status) to Python calculators, SQL, or live APIs instead of LLM token prediction.
4. Schema Validation & Output Guardrails: Enforce Pydantic/JSON Schema validation, allowed enum checks, and regex/range assertions before downstream systems consume model outputs.
5. Context Budgeting & Automated Evaluation: Keep prompts concise with critical instructions at the start/end to avoid lost-in-the-middle errors, and run regression tests on golden datasets before deployment.