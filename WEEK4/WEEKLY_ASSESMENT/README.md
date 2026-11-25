# Week 4 - Weekly Assessment: Task 1 (Models, Tokens and Cost)

## Design Decisions
- **Tokenizer (`o200k_base`)**: Uses OpenAI's `o200k_base` BPE encoding via `tiktoken`, which matches modern GPT-4o / GPT-5 tokenization and provides a consistent cross-sample baseline.
- **Word Counting**: Uses whitespace splitting (`len(text.split())`) across all five samples so English prose, JSON, and Tamil text follow one uniform rule.
- **Context Windows**: Evaluates against standard binary context limits (`8k = 8,192` tokens, `128k = 131,072` tokens).
- **Monthly Cost Baseline**: Assumes a 30-day month (`1,000 chats/day * 30 = 30,000 chats/month`), yielding `45,000,000` input tokens and `12,000,000` output tokens.

---

## 1. Model Family Comparison (Official Sources)

| Family | Owner | Weights | Context Window | Strengths | Official Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT (GPT-4o / GPT-5)** | OpenAI | Closed weights (proprietary API) | 128K (GPT-4o) to 400K–1.05M (GPT-5 series) | Strong reasoning, coding, native structured JSON, multimodal & mature tool calling | [OpenAI Models Docs](https://platform.openai.com/docs/models) / [Pricing](https://openai.com/api/pricing/) |
| **Claude (Haiku / Sonnet / Opus)** | Anthropic | Closed weights (proprietary API) | 200K (legacy) to 1M tokens (Claude 5.5 series) | Precise instruction following, coding/agents, long-context recall, prompt caching | [Anthropic Models Overview](https://platform.claude.com/docs/en/models/overview) / [Pricing](https://www.anthropic.com/pricing) |
| **Llama (3.1 / 3.3 / Llama 4)** | Meta | Open weights (Llama Community License) | 8K (Llama 3), 128K (3.1–3.3), up to 10M (Llama 4 Scout) | Full on-premise privacy, fine-tuning/quantization freedom, $0 per-token API fees | [Meta Llama Docs](https://www.llama.com/) / [Meta AI](https://ai.meta.com/llama/) |
| **Gemini (Flash / Pro)** | Google (DeepMind) | Closed weights (API; Gemma is open-weight) | 1M (Gemini 2.0 / 4) up to 2M (Gemini 1.5 Pro) | Native text/image/audio/video multimodality, context caching, low-cost Flash tiers | [Google Gemini Models](https://ai.google.dev/gemini-api/docs/models) / [Pricing](https://ai.google.dev/gemini-api/docs/pricing) |

---

## 2. Token Count & Context Window Fit (`tiktoken: o200k_base`)

| Text Type | Chars | Words | Tokens | Words / Token | Fits 8k (8,192) | Fits 128k (131,072) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| Sentence | 106 | 16 | 18 | 0.8889 | Yes (0.22%) | Yes (0.01%) |
| Paragraph | 516 | 69 | 79 | 0.8734 | Yes (0.96%) | Yes (0.06%) |
| Page | 2,442 | 330 | 431 | 0.7657 | Yes (5.26%) | Yes (0.33%) |
| JSON | 709 | 72 | 219 | 0.3288 | Yes (2.67%) | Yes (0.17%) |
| Tamil sentence | 103 | 10 | 37 | 0.2703 | Yes (0.45%) | Yes (0.03%) |

All five individual samples fit within both 8k and 128k windows. Notice that JSON punctuation/keys (`0.3288` words/token) and Tamil script (`0.2703` words/token) tokenize into significantly more tokens per word than English prose (`~0.77–0.89` words/token).

---

## 3. Monthly Cost Calculation

- **Formula**: `cost = (input_tokens / 1,000,000) * price_in + (output_tokens / 1,000,000) * price_out`
- **Monthly volume** (`1,000 chats/day * 30 days = 30,000 chats`):
  - Input: `30,000 * 1,500 = 45,000,000` tokens (`45.0M`)
  - Output: `30,000 * 400 = 12,000,000` tokens (`12.0M`)

| Model | Input $/1M | Output $/1M | Cost / Chat | Daily Cost | Monthly Cost (30d) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku (<100K) | $0.10 | $0.50 | $0.00035 | $0.35 | **$10.50** |
| GPT-4o mini | $0.15 | $0.60 | $0.00047 | $0.47 | **$13.95** |
| Gemini Flash (Intro) | $0.75 | $3.75 | $0.00263 | $2.62 | **$78.75** |
| Gemini Flash (Std) | $1.50 | $7.50 | $0.00525 | $5.25 | **$157.50** |
| GPT-5 | $1.25 | $10.00 | $0.00588 | $5.88 | **$176.25** |
| Claude Sonnet | $2.00 | $10.00 | $0.00700 | $7.00 | **$210.00** |
| GPT-4o | $2.50 | $10.00 | $0.00775 | $7.75 | **$232.50** |
| Llama 3.3 70B (On-Prem) | $0.00 | $0.00 | $0.00000 | $0.00 | **$0.00** *(GPU infra only)* |

---

## 4. Model Recommendations (5-Line Justification Each)

### Public Customer-Support Bot: **Claude Haiku**
1. Cost efficiency: At $0.10/1M input and $0.50/1M output, 30,000 chats/month costs only $10.50.
2. Prompt caching: Repeated system prompts and FAQ docs can be cached to cut input costs by up to 90%.
3. Large context headroom: A 1M-token window fits long ticket threads and policy guides without truncation.
4. Customer-facing quality: Strong instruction following and safety alignment keep replies polite and accurate.
5. Managed reliability: Zero GPU ops overhead with low latency for real-time 1,000+ daily support chats.

### Private On-Premise Tool: **Meta Llama 3.3 70B** *(or Llama 3.1 8B on smaller GPUs)*
1. Data privacy: Open weights allow 100% local execution with zero customer or company data leaving the LAN.
2. Predictable zero API fees: Eliminates per-token cloud billing ($0 API token cost) for high-volume internal jobs.
3. Generous context: Supports a 128K-token context window, handling multi-page internal memos and logs easily.
4. Customizability: Can be quantized (e.g., 4-bit) for available GPUs or fine-tuned on proprietary workflows.
5. Ecosystem tooling: Runs cleanly via Ollama or vLLM behind internal auth with full version-pinning control.

---

## How to Run

```bash
python TASK1.py
```
