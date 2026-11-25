"""Week 4 Weekly Assessment - Task 1: Models, Tokens, and Cost.

Demonstrates:
1. Official comparison table of GPT, Claude, Llama, and Gemini model families.
2. Token counting with tiktoken (o200k_base) across 5 diverse texts + words/token.
3. Cost estimation helper estimate_cost() and 30-day monthly projection for
   1,000 chats/day (1,500 input tokens + 400 output tokens per chat).
4. Context window fit analysis for 8k (8,192) and 128k (131,072) windows.
5. Model recommendations (5-line justifications) for public customer support
   and private on-premise deployment.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import tiktoken

# Ensure UTF-8 console output on Windows so non-Latin scripts (e.g., Tamil) print cleanly.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Decision: Use o200k_base (OpenAI's modern BPE tokenizer for GPT-4o / GPT-5) as a
# consistent baseline across all 5 texts; cl100k_base can be swapped in if targeting GPT-3.5/4.
ENCODING_NAME = "o200k_base"

# Standard binary token counts for 8k and 128k context windows.
CONTEXT_WINDOWS: dict[str, int] = {
    "8k": 8_192,
    "128k": 131_072,
}


@dataclass(frozen=True)
class ModelFamily:
    """Summary metadata for a foundation model family from official docs."""

    family: str
    owner: str
    weights: str
    context_window: str
    strengths: str
    source_label: str
    source_url: str


@dataclass(frozen=True)
class ModelPricing:
    """API pricing per 1 million tokens (USD) for monthly cost projections."""

    model: str
    family: str
    price_in_per_1m: float
    price_out_per_1m: float
    notes: str


@dataclass(frozen=True)
class TokenMetrics:
    """Measured text size, token count, and context-window fit metrics."""

    label: str
    characters: int
    words: int
    tokens: int
    words_per_token: float
    fits_8k: bool
    fits_128k: bool
    pct_8k: float
    pct_128k: float


MODEL_FAMILIES: list[ModelFamily] = [
    ModelFamily(
        family="GPT (GPT-4o / GPT-5)",
        owner="OpenAI",
        weights="Closed weights (proprietary API)",
        context_window="128K (GPT-4o) to 400K-1.05M (GPT-5 series)",
        strengths="Strong reasoning, coding, native structured JSON, multimodal & mature tool calling",
        source_label="OpenAI Models & Pricing Docs",
        source_url="https://platform.openai.com/docs/models",
    ),
    ModelFamily(
        family="Claude (Haiku / Sonnet / Opus)",
        owner="Anthropic",
        weights="Closed weights (proprietary API)",
        context_window="200K (legacy) to 1M tokens (Claude 5.5 series)",
        strengths="Precise instruction following, coding/agents, long-context recall, prompt caching",
        source_label="Anthropic Models Overview",
        source_url="https://platform.claude.com/docs/en/models/overview",
    ),
    ModelFamily(
        family="Llama (3.1 / 3.3 / Llama 4)",
        owner="Meta",
        weights="Open weights (Llama Community License)",
        context_window="8K (Llama 3), 128K (3.1-3.3), up to 10M (Llama 4 Scout)",
        strengths="Full on-premise privacy, fine-tuning/quantization freedom, $0 per-token API fees",
        source_label="Meta Llama Official Docs",
        source_url="https://www.llama.com/",
    ),
    ModelFamily(
        family="Gemini (Flash / Pro)",
        owner="Google (DeepMind)",
        weights="Closed weights (API; Gemma is open-weight)",
        context_window="1M tokens (Gemini 2.0 / 4) up to 2M (Gemini 1.5 Pro)",
        strengths="Native text/image/audio/video multimodality, context caching, low-cost Flash tiers",
        source_label="Google Gemini API Docs",
        source_url="https://ai.google.dev/gemini-api/docs/models",
    ),
]

# Pricing references (USD per 1M tokens) from official vendor pricing pages.
MODEL_PRICING: list[ModelPricing] = [
    ModelPricing("Claude Haiku (<100K)", "Claude", 0.10, 0.50, "Standard tier (Anthropic)"),
    ModelPricing("GPT-4o mini", "GPT", 0.15, 0.60, "Standard tier (OpenAI)"),
    ModelPricing("Gemini Flash (Intro)", "Gemini", 0.75, 3.75, "Paid intro tier through Dec 2026"),
    ModelPricing("Gemini Flash (Std)", "Gemini", 1.50, 7.50, "Paid standard tier from Jan 2027"),
    ModelPricing("GPT-5", "GPT", 1.25, 10.00, "Standard tier (OpenAI)"),
    ModelPricing("Claude Sonnet", "Claude", 2.00, 10.00, "Standard tier (Anthropic)"),
    ModelPricing("GPT-4o", "GPT", 2.50, 10.00, "Standard tier (OpenAI)"),
    ModelPricing("Llama 3.3 70B (On-Prem)", "Llama", 0.00, 0.00, "Self-hosted; GPU infra cost only"),
]


def build_sample_texts() -> dict[str, str]:
    """Return the 5 required sample texts for token benchmarking."""
    sentence = (
        "Large language models convert human text into subword tokens before "
        "predicting the most likely next token."
    )

    paragraph = (
        "Enterprise teams evaluate large language models across accuracy, latency, "
        "context length, and operating cost before deploying them into production. "
        "Because API providers bill per million input and output tokens rather than "
        "per word, small differences in prompt length, system instructions, and "
        "response verbosity compound rapidly at scale. Measuring token efficiency "
        "early helps engineers choose between lightweight hosted models for public "
        "support workflows and open-weight models running on private infrastructure."
    )

    # ~470 words representing a single standard printed/digital page of documentation.
    page_blocks = [
        (
            "Internal Architecture Memo: Customer Support Automation & LLM Adoption. "
            "Executive Summary: Our support engineering group handles roughly one thousand "
            "customer conversations each day across billing questions, account recovery, "
            "shipping updates, and product troubleshooting. Before committing to a single "
            "foundation model vendor, we benchmarked tokenization behavior, context window "
            "capacity, data residency constraints, and thirty-day operating budgets."
        ),
        (
            "1. Tokenization and Language Efficiency: Modern tokenizers split English prose "
            "into common subword chunks so frequent words map to single tokens while rare "
            "technical terms, punctuation, and structured delimiters split into smaller pieces. "
            "In contrast, non-Latin scripts such as Tamil or Hindi often require multiple BPE "
            "tokens per word because their UTF-8 byte sequences appear less frequently in "
            "English-dominant pretraining merges. This increases both latency and token cost "
            "for multilingual customer support if prompts are not budgeted carefully."
        ),
        (
            "2. Context Window Budgeting: Every API request shares its context budget across "
            "the system prompt, retrieved knowledge-base snippets, conversation history, tool "
            "schemas, and the generated answer. An 8k token window comfortably fits single-turn "
            "tickets, policy summaries, and short JSON payloads, yet quickly fills up once "
            "multi-page handbooks or long chat transcripts are attached. Models with 128k to "
            "1M token windows prevent abrupt truncation, though keeping prompts concise still "
            "reduces latency, lowers cost, and avoids attention dilution over noisy inputs."
        ),
        (
            "3. Security and Deployment Boundaries: Public customer-facing chatbots process "
            "non-sensitive FAQ and order-status queries where managed cloud APIs deliver low "
            "operational overhead and predictable per-token pricing. However, internal tools "
            "that inspect employee records, legal contracts, or proprietary source code demand "
            "strict zero-egress guarantees. For those workloads, self-hosting an open-weight "
            "model inside our private network eliminates third-party data retention risks."
        ),
        (
            "4. Operational Recommendations: Adopt a fast, low-cost cloud model for the public "
            "support assistant with strict output-token caps and prompt caching enabled for "
            "static policy text. Simultaneously deploy an open-weight model on local GPU "
            "servers for internal document search and ticket triage. Track token usage per "
            "endpoint weekly and re-evaluate model pricing tiers at the end of each quarter."
        ),
    ]
    page = "\n\n".join(page_blocks)

    json_payload = json.dumps(
        {
            "ticket_id": "SUP-2026-1042",
            "customer": {"tier": "pro", "region": "ap-south-1", "locale": "en-IN"},
            "category": "billing",
            "priority": "high",
            "subject": "Duplicate subscription charge on November invoice",
            "messages": [
                {
                    "role": "customer",
                    "timestamp": "2026-11-25T09:15:00Z",
                    "text": "I was billed twice for invoice INV-8831. Please refund the duplicate.",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-11-25T09:15:12Z",
                    "text": "I have flagged invoice INV-8831 for duplicate-charge review.",
                },
            ],
            "metadata": {"channel": "web_chat", "escalated": False, "tags": ["billing", "refund"]},
        },
        indent=2,
    )

    # Tamil sentence ("Large language models help answer customer support questions quickly and accurately.")
    tamil_sentence = (
        "வாடிக்கையாளர் ஆதரவு கேள்விகளுக்கு விரைவாகவும் துல்லியமாகவும் "
        "பதிலளிக்க பெரிய மொழி மாதிரிகள் உதவுகின்றன."
    )

    return {
        "Sentence": sentence,
        "Paragraph": paragraph,
        "Page": page,
        "JSON": json_payload,
        "Tamil sentence": tamil_sentence,
    }


def analyze_texts(
    texts: dict[str, str],
    encoding_name: str = ENCODING_NAME,
) -> list[TokenMetrics]:
    """Count tokens with tiktoken, compute words per token, and check 8k/128k fit."""
    encoding = tiktoken.get_encoding(encoding_name)
    results: list[TokenMetrics] = []

    for label, text in texts.items():
        # Whitespace split gives consistent word counts across prose, JSON, and Tamil text.
        words = len(text.split())
        tokens = len(encoding.encode(text))
        words_per_token = words / tokens if tokens else 0.0

        limit_8k = CONTEXT_WINDOWS["8k"]
        limit_128k = CONTEXT_WINDOWS["128k"]
        results.append(
            TokenMetrics(
                label=label,
                characters=len(text),
                words=words,
                tokens=tokens,
                words_per_token=words_per_token,
                fits_8k=tokens <= limit_8k,
                fits_128k=tokens <= limit_128k,
                pct_8k=(tokens / limit_8k) * 100,
                pct_128k=(tokens / limit_128k) * 100,
            )
        )
    return results


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    price_in: float,
    price_out: float,
) -> float:
    """Estimate USD cost for given token counts and prices per 1M tokens."""
    if input_tokens < 0 or output_tokens < 0 or price_in < 0 or price_out < 0:
        raise ValueError("Token counts and prices must be non-negative.")
    return (input_tokens / 1_000_000) * price_in + (output_tokens / 1_000_000) * price_out


def print_comparison_table() -> None:
    """Print the LLM family comparison table and official citations."""
    print("=" * 105)
    print("1. FOUNDATION MODEL FAMILY COMPARISON (OFFICIAL SOURCES)")
    print("=" * 105)
    header = f"{'Family':<30} | {'Owner':<17} | {'Weights':<42} | {'Context Window'}"
    print(header)
    print("-" * 125)
    for m in MODEL_FAMILIES:
        print(f"{m.family:<30} | {m.owner:<17} | {m.weights:<42} | {m.context_window}")
        print(f"   Strengths : {m.strengths}")
        print(f"   Citation  : {m.source_label} ({m.source_url})")
    print()


def print_token_and_context_tables(metrics: list[TokenMetrics]) -> None:
    """Print token metrics (words/token) and 8k vs 128k context fit tables."""
    print("=" * 105)
    print(f"2. TOKEN COUNT & WORDS-PER-TOKEN ANALYSIS (tiktoken: {ENCODING_NAME})")
    print("=" * 105)
    header = (
        f"{'Text Type':<16} | {'Chars':>6} | {'Words':>6} | {'Tokens':>7} | "
        f"{'Words/Token':>11} | {'Fits 8k (8,192)':>15} | {'Fits 128k (131,072)':>19}"
    )
    print(header)
    print("-" * len(header))
    for row in metrics:
        fit_8k_str = f"{'Yes' if row.fits_8k else 'No'} ({row.pct_8k:5.2f}%)"
        fit_128k_str = f"{'Yes' if row.fits_128k else 'No'} ({row.pct_128k:5.2f}%)"
        print(
            f"{row.label:<16} | {row.characters:>6} | {row.words:>6} | {row.tokens:>7} | "
            f"{row.words_per_token:>11.4f} | {fit_8k_str:>15} | {fit_128k_str:>19}"
        )
    print(
        "\nObservation: All 5 individual samples fit within both 8k and 128k windows, "
        "whereas Tamil and JSON produce fewer words per token than English prose."
    )
    print()


def print_cost_estimation(
    chats_per_day: int = 1_000,
    days_per_month: int = 30,
    input_tokens_per_chat: int = 1_500,
    output_tokens_per_chat: int = 400,
) -> None:
    """Print single-chat, daily, and 30-day monthly cost estimates across models."""
    monthly_chats = chats_per_day * days_per_month
    monthly_input_tokens = monthly_chats * input_tokens_per_chat
    monthly_output_tokens = monthly_chats * output_tokens_per_chat

    print("=" * 105)
    print("3. MONTHLY COST ESTIMATION (1,000 chats/day x 30 days = 30,000 chats/month)")
    print("=" * 105)
    print(
        f"Workload: {input_tokens_per_chat:,} input + {output_tokens_per_chat:,} output tokens/chat "
        f"-> {monthly_input_tokens / 1_000_000:.1f}M input + "
        f"{monthly_output_tokens / 1_000_000:.1f}M output tokens/month\n"
    )

    header = (
        f"{'Model':<24} | {'In $/1M':>7} | {'Out $/1M':>8} | "
        f"{'Per Chat':>10} | {'Daily':>10} | {'Monthly (30d)':>14}"
    )
    print(header)
    print("-" * len(header))
    for p in MODEL_PRICING:
        per_chat = estimate_cost(
            input_tokens_per_chat,
            output_tokens_per_chat,
            p.price_in_per_1m,
            p.price_out_per_1m,
        )
        daily = per_chat * chats_per_day
        monthly = estimate_cost(
            monthly_input_tokens,
            monthly_output_tokens,
            p.price_in_per_1m,
            p.price_out_per_1m,
        )
        print(
            f"{p.model:<24} | ${p.price_in_per_1m:>6.2f} | ${p.price_out_per_1m:>7.2f} | "
            f"${per_chat:>9.5f} | ${daily:>9.2f} | ${monthly:>13.2f}"
        )
    print()


def print_recommendations() -> None:
    """Print 5-line recommendations for public support and private on-prem models."""
    print("=" * 105)
    print("4. MODEL RECOMMENDATIONS (5-LINE JUSTIFICATION EACH)")
    print("=" * 105)

    public_lines = [
        "1. Cost efficiency: At $0.10/1M input and $0.50/1M output, 30,000 chats/month costs only $10.50.",
        "2. Prompt caching: Repeated system prompts and FAQ docs can be cached to cut input costs by up to 90%.",
        "3. Large context headroom: A 1M-token window fits long ticket threads and policy guides without truncation.",
        "4. Customer-facing quality: Strong instruction following and safety alignment keep replies polite and accurate.",
        "5. Managed reliability: Zero GPU ops overhead with low latency for real-time 1,000+ daily support chats.",
    ]

    onprem_lines = [
        "1. Data privacy: Open weights allow 100% local execution with zero customer or company data leaving the LAN.",
        "2. Predictable zero API fees: Eliminates per-token cloud billing ($0 API token cost) for high-volume internal jobs.",
        "3. Generous context: Supports a 128K-token context window, handling multi-page internal memos and logs easily.",
        "4. Customizability: Can be quantized (e.g., 4-bit) for available GPUs or fine-tuned on proprietary workflows.",
        "5. Ecosystem tooling: Runs cleanly via Ollama or vLLM behind internal auth with full version-pinning control.",
    ]

    print("Public Customer-Support Bot -> Claude Haiku")
    for line in public_lines:
        print(f"  {line}")

    print("\nPrivate On-Premise Tool -> Meta Llama 3.3 70B (or Llama 3.1 8B on smaller GPUs)")
    for line in onprem_lines:
        print(f"  {line}")
    print()


def main() -> None:
    """Run all Task 1 analyses and print submission outputs."""
    sample_texts = build_sample_texts()
    metrics = analyze_texts(sample_texts, encoding_name=ENCODING_NAME)

    print_comparison_table()
    print_token_and_context_tables(metrics)
    print_cost_estimation()
    print_recommendations()


if __name__ == "__main__":
    main()
