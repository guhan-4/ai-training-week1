"""Week 4 Weekly Assessment - Task 3: Transformer Concepts in Code.

Demonstrates:
1. Single-head self-attention in NumPy (Q, K, V, scaled scores, row-wise softmax,
   4x4 attention matrix, and row-sum == 1.0 verification).
2. Multi-head self-attention (2 heads), concatenation, and output projection.
3. Sinusoidal positional encoding for 10 positions and 8 dimensions + plot saved
   to positional_encoding.png.
4. Hugging Face fill-mask (bert-base-uncased) and text-generation (gpt2) examples.
5. 6-line explanation of encoder-only vs. decoder-only models and why
   transformers replaced RNNs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along the given axis."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d_k)) @ V."""
    d_k = K.shape[-1]
    scores = (Q @ K.T) / np.sqrt(d_k)
    weights = softmax(scores, axis=-1)
    output = weights @ V
    return weights, output


def run_single_head_attention(rng: np.random.Generator) -> None:
    """Run single-head self-attention on a 4-token sequence and verify row sums."""
    print("=" * 80)
    print("1. SINGLE-HEAD SELF-ATTENTION (NumPy, 4 tokens)")
    print("=" * 80)

    seq_len, d_model, d_k = 4, 8, 8
    X = rng.normal(0.0, 1.0, size=(seq_len, d_model))
    W_q = rng.normal(0.0, 0.5, size=(d_model, d_k))
    W_k = rng.normal(0.0, 0.5, size=(d_model, d_k))
    W_v = rng.normal(0.0, 0.5, size=(d_model, d_k))

    Q = X @ W_q
    K = X @ W_k
    V = X @ W_v

    weights, output = scaled_dot_product_attention(Q, K, V)
    row_sums = weights.sum(axis=-1)
    assert np.allclose(row_sums, 1.0), f"Expected row sums of 1.0, got {row_sums}"

    print(f"Input X shape: {X.shape} | Q, K, V shapes: {Q.shape}, {K.shape}, {V.shape}")
    print("\nAttention weights (4x4):")
    print(np.round(weights, 4))
    print(f"\nRow sums: {np.round(row_sums, 6)} -> Verified all rows sum to 1.0")
    print(f"Single-head output shape: {output.shape}\n")


def run_multi_head_attention(rng: np.random.Generator) -> None:
    """Extend self-attention to 2 heads, concatenate, and project via W_o."""
    print("=" * 80)
    print("2. MULTI-HEAD SELF-ATTENTION (2 heads, concat + output projection)")
    print("=" * 80)

    seq_len, d_model, num_heads = 4, 8, 2
    d_head = d_model // num_heads  # 4 dimensions per head
    X = rng.normal(0.0, 1.0, size=(seq_len, d_model))

    head_outputs: list[np.ndarray] = []
    for head_idx in range(num_heads):
        W_q = rng.normal(0.0, 0.5, size=(d_model, d_head))
        W_k = rng.normal(0.0, 0.5, size=(d_model, d_head))
        W_v = rng.normal(0.0, 0.5, size=(d_model, d_head))

        Q_h, K_h, V_h = X @ W_q, X @ W_k, X @ W_v
        weights_h, out_h = scaled_dot_product_attention(Q_h, K_h, V_h)
        assert np.allclose(weights_h.sum(axis=-1), 1.0)
        head_outputs.append(out_h)

        print(f"Head {head_idx + 1} attention weights (4x4), row sums = {np.round(weights_h.sum(axis=-1), 6)}:")
        print(np.round(weights_h, 4))

    concat = np.concatenate(head_outputs, axis=-1)
    W_o = rng.normal(0.0, 0.5, size=(d_model, d_model))
    mha_output = concat @ W_o

    print(f"\nHead outputs: {[h.shape for h in head_outputs]}")
    print(f"Concatenated shape: {concat.shape}")
    print(f"Projected output shape (concat @ W_o): {mha_output.shape}\n")


def sinusoidal_positional_encoding(num_positions: int = 10, d_model: int = 8) -> np.ndarray:
    """Generate sinusoidal positional encodings of shape (num_positions, d_model)."""
    positions = np.arange(num_positions)[:, np.newaxis]  # (num_positions, 1)
    div_terms = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))

    pe = np.zeros((num_positions, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(positions * div_terms)
    pe[:, 1::2] = np.cos(positions * div_terms)
    return pe


def run_positional_encoding(show_plot: bool = False) -> Path:
    """Compute (10, 8) sinusoidal positional encoding, print it, and save a plot."""
    print("=" * 80)
    print("3. SINUSOIDAL POSITIONAL ENCODING (10 positions x 8 dimensions)")
    print("=" * 80)

    pe = sinusoidal_positional_encoding(num_positions=10, d_model=8)
    print("Positional Encoding matrix (10x8):")
    print(np.round(pe, 4))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    im = axes[0].imshow(pe, cmap="coolwarm", aspect="auto", vmin=-1.0, vmax=1.0)
    axes[0].set_title("Sinusoidal Positional Encoding (10 x 8)")
    axes[0].set_xlabel("Embedding Dimension (i)")
    axes[0].set_ylabel("Token Position (pos)")
    axes[0].set_xticks(range(8))
    axes[0].set_yticks(range(10))
    fig.colorbar(im, ax=axes[0], shrink=0.85)

    for dim in range(4):
        axes[1].plot(range(10), pe[:, dim], marker="o", label=f"dim {dim}")
    axes[1].set_title("Waveforms Across Positions (dims 0-3)")
    axes[1].set_xlabel("Token Position (pos)")
    axes[1].set_ylabel("Encoding Value")
    axes[1].set_xticks(range(10))
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plot_path = ROOT / "positional_encoding.png"
    fig.savefig(plot_path, dpi=150)
    if show_plot:
        plt.show()
    plt.close(fig)

    print(f"\nSaved positional encoding plot to: {plot_path}\n")
    return plot_path


def run_huggingface_demos() -> None:
    """Run one Hugging Face fill-mask (BERT) and one text-generation (GPT-2) example."""
    print("=" * 80)
    print("4. HUGGING FACE DEMOS: FILL-MASK (BERT) & TEXT-GENERATION (GPT-2)")
    print("=" * 80)

    from transformers import logging as hf_logging
    from transformers import pipeline

    hf_logging.set_verbosity_error()

    # Encoder-only example: BERT fill-mask
    fill_mask = pipeline("fill-mask", model="bert-base-uncased")
    masked_prompt = "The transformer architecture uses [MASK] attention to connect distant words."
    mask_results = fill_mask(masked_prompt, top_k=3)
    print(f"[BERT fill-mask] Prompt: {masked_prompt}")
    for rank, item in enumerate(mask_results, start=1):
        print(f"  Top {rank}: token='{item['token_str'].strip()}' (score={item['score']:.4f}) -> {item['sequence']}")

    # Decoder-only example: GPT-2 text-generation
    generator = pipeline("text-generation", model="gpt2")
    gen_prompt = "Self-attention allows every token in a sequence to"
    gen_results = generator(
        gen_prompt,
        max_new_tokens=20,
        num_return_sequences=1,
        do_sample=False,
        pad_token_id=generator.tokenizer.eos_token_id,
    )
    print(f"\n[GPT-2 text-generation] Prompt: {gen_prompt}")
    print(f"  Generated: {gen_results[0]['generated_text']}\n")


def print_architecture_explanation() -> None:
    """Print 6 concise lines comparing encoder-only vs decoder-only and Transformers vs RNNs."""
    print("=" * 80)
    print("5. ENCODER-ONLY VS DECODER-ONLY & WHY TRANSFORMERS REPLACED RNNs (6 LINES)")
    print("=" * 80)
    lines = [
        "1. Encoder-only models (e.g., BERT) use bidirectional self-attention so every token sees full left and right context.",
        "2. This makes encoders ideal for understanding tasks such as classification, embeddings, NER, and fill-mask prediction.",
        "3. Decoder-only models (e.g., GPT-2, Llama) apply causal masking so each token attends only to earlier tokens for generation.",
        "4. RNNs process sequences strictly one token at a time, blocking parallel GPU computation across the sequence length.",
        "5. RNN hidden states also compress history over steps, causing vanishing gradients and forgetting across long texts.",
        "6. Transformers replace recurrence with O(1)-path self-attention plus positional encodings, enabling parallel training and long-range context.",
    ]
    for line in lines:
        print(line)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 3 Transformer Concepts lab.")
    parser.add_argument("--show-plot", action="store_true", help="Display the matplotlib plot window interactively.")
    parser.add_argument("--skip-hf", action="store_true", help="Skip Hugging Face model downloads/inference.")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    run_single_head_attention(rng)
    run_multi_head_attention(rng)
    run_positional_encoding(show_plot=args.show_plot)
    if not args.skip_hf:
        run_huggingface_demos()
    print_architecture_explanation()


if __name__ == "__main__":
    main()
