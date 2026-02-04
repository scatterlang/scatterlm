#!/usr/bin/env python3
"""
Test using transposed matrix convention: x @ W instead of x @ W.T
GGUF may store weights as [out, in] row-major instead of [in, out] col-major
"""

import os
import numpy as np
from gguf import GGUFReader

def rmsnorm(x, weight, eps=1e-5):
    """RMSNorm: y = x / rms(x) * weight"""
    rms = np.sqrt(np.mean(x**2) + eps)
    return (x / rms) * weight

def silu(x):
    """SiLU activation: x * sigmoid(x)"""
    return x * (1.0 / (1.0 + np.exp(-x)))

def rope_freqs(dim, base=10000.0):
    """Compute RoPE frequency components"""
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    return freqs

def apply_rope(x, pos, head_dim, n_heads, base=10000.0):
    """Apply RoPE to Q or K tensor"""
    freqs = rope_freqs(head_dim, base)
    result = x.copy()
    for h in range(n_heads):
        offset = h * head_dim
        for i in range(head_dim // 2):
            freq = freqs[i]
            theta = pos * freq
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            x0 = x[offset + 2*i]
            x1 = x[offset + 2*i + 1]
            result[offset + 2*i] = x0 * cos_theta - x1 * sin_theta
            result[offset + 2*i + 1] = x0 * sin_theta + x1 * cos_theta
    return result

def forward_attention(x_normed, wq, wk, wv, wo, config, pos):
    """Single-token attention - using TRANSPOSED convention: x @ W"""
    embed_dim = config['embed_dim']
    n_heads = config['n_heads']
    n_head_kv = config['n_head_kv']
    head_dim = embed_dim // n_heads
    kv_dim = n_head_kv * head_dim

    # TRANSPOSED: q = x @ wq (treating wq as row-major [out, in] = [embed_dim, embed_dim])
    # Actually, gguf returns shape (2048, 2048) which numpy treats as (row, col)
    # If stored as [out_features, in_features], then x @ W gives correct output
    q = x_normed @ wq.T  # x @ wq where wq has shape [embed_dim, embed_dim]
    k = x_normed @ wk.T  # wk has shape [kv_dim, embed_dim], so transpose to [embed_dim, kv_dim]
    v = x_normed @ wv.T

    # Apply RoPE
    q = apply_rope(q, pos, head_dim, n_heads, config['rope_base'])
    k = apply_rope(k, pos, head_dim, n_head_kv, config['rope_base'])

    # For single token, attention output = V
    attn_out = np.zeros(embed_dim, dtype=np.float32)
    for h in range(n_heads):
        kv_head_idx = h // (n_heads // n_head_kv)
        q_offset = h * head_dim
        kv_offset = kv_head_idx * head_dim
        for d in range(head_dim):
            attn_out[q_offset + d] = v[kv_offset + d]

    # Output projection
    result = attn_out @ wo.T
    return result

def forward_ffn(x_normed, w_gate, w_up, w_down, config):
    """FFN with SwiGLU - using TRANSPOSED convention"""
    # gate/up: [ffn_dim, embed_dim], down: [embed_dim, ffn_dim]
    gate = x_normed @ w_gate.T
    up = x_normed @ w_up.T
    hidden = silu(gate) * up
    result = hidden @ w_down.T
    return result

def forward_layer(x, layer_weights, config, pos, add_norm_offset=True):
    """Forward through one transformer layer"""
    eps = config['norm_eps']

    attn_norm = layer_weights['attn_norm']
    ffn_norm = layer_weights['ffn_norm']

    if add_norm_offset:
        attn_norm = attn_norm + 1.0
        ffn_norm = ffn_norm + 1.0

    # Pre-attention norm
    x_normed = rmsnorm(x, attn_norm, eps)

    # Attention
    attn_out = forward_attention(
        x_normed,
        layer_weights['wq'], layer_weights['wk'],
        layer_weights['wv'], layer_weights['wo'],
        config, pos
    )
    x = x + attn_out

    # Pre-FFN norm
    x_normed = rmsnorm(x, ffn_norm, eps)

    # FFN
    ffn_out = forward_ffn(
        x_normed,
        layer_weights['w_gate'], layer_weights['w_up'], layer_weights['w_down'],
        config
    )
    x = x + ffn_out
    return x

def main():
    model_path = "models/tinyllama-f16.gguf"
    if not os.path.exists(model_path):
        model_path = "../models/tinyllama-f16.gguf"
    if not os.path.exists(model_path):
        model_path = "scatterlm/models/tinyllama-f16.gguf"

    print("Loading GGUF file...")
    reader = GGUFReader(model_path)

    tensors = {}
    for tensor in reader.tensors:
        tensors[tensor.name] = tensor.data

    config = {
        'embed_dim': 2048,
        'n_heads': 32,
        'n_head_kv': 4,
        'ffn_dim': 5632,
        'vocab_size': 32000,
        'n_layers': 22,
        'norm_eps': 1e-5,
        'rope_base': 10000.0,
    }

    embeddings = tensors["token_embd.weight"]
    output_norm = tensors["output_norm.weight"]
    output_weights = tensors["output.weight"]

    token_id = 1  # BOS
    x = embeddings[token_id, :].astype(np.float32)

    print(f"BOS embedding norm: {np.linalg.norm(x):.6f}")

    # Test both with and without norm offset
    for add_offset in [True, False]:
        print(f"\n{'='*60}")
        print(f"Testing with norm offset = {add_offset}")
        print(f"{'='*60}")

        x_test = x.copy()

        for layer_idx in range(config['n_layers']):
            prefix = f"blk.{layer_idx}."
            layer_weights = {
                'attn_norm': tensors[prefix + "attn_norm.weight"].flatten(),
                'ffn_norm': tensors[prefix + "ffn_norm.weight"].flatten(),
                'wq': tensors[prefix + "attn_q.weight"],
                'wk': tensors[prefix + "attn_k.weight"],
                'wv': tensors[prefix + "attn_v.weight"],
                'wo': tensors[prefix + "attn_output.weight"],
                'w_gate': tensors[prefix + "ffn_gate.weight"],
                'w_up': tensors[prefix + "ffn_up.weight"],
                'w_down': tensors[prefix + "ffn_down.weight"],
            }

            x_test = forward_layer(x_test, layer_weights, config, pos=0, add_norm_offset=add_offset)

            if layer_idx == 0:
                print(f"After layer 0: norm={np.linalg.norm(x_test):.4f}")

        print(f"After layer 21: norm={np.linalg.norm(x_test):.4f}")

        # Final norm (no offset for output_norm)
        x_normed = rmsnorm(x_test, output_norm, config['norm_eps'])

        # Output projection - using transposed convention
        logits = x_normed @ output_weights

        print(f"Logits range: [{logits.min():.4f}, {logits.max():.4f}]")

        top_indices = np.argsort(logits)[-5:][::-1]
        print(f"Top 5 tokens:")
        for idx in top_indices:
            print(f"  Token {idx}: logit={logits[idx]:.4f}")

    # Compare with llama-cpp
    print(f"\n{'='*60}")
    print("llama-cpp reference")
    print(f"{'='*60}")

    try:
        from llama_cpp import Llama
        llm = Llama(model_path=model_path, n_ctx=32, verbose=False, logits_all=True)
        llm.reset()
        llm.eval([1])
        llama_logits = np.array(llm.scores[0], dtype=np.float32)

        print(f"Logits range: [{llama_logits.min():.4f}, {llama_logits.max():.4f}]")
        top_indices = np.argsort(llama_logits)[-5:][::-1]
        print(f"Top 5 tokens:")
        for idx in top_indices:
            print(f"  Token {idx}: logit={llama_logits[idx]:.4f}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
