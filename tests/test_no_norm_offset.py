#!/usr/bin/env python3
"""
Test forward pass WITHOUT the +1 norm offset.
The norm values might already be correct (not gamma-1).
"""

import os
import numpy as np
from gguf import GGUFReader

def rmsnorm(x, weight, eps=1e-5):
    rms = np.sqrt(np.mean(x**2) + eps)
    return (x / rms) * weight

def silu(x):
    return x * (1.0 / (1.0 + np.exp(-x)))

def rope_freqs(dim, base=10000.0):
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    return freqs

def apply_rope(x, pos, head_dim, n_heads, base=10000.0):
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

def matmul_colmajor(x, w_flat, in_dim, out_dim):
    """Column-major matmul: W[in, out] = w_flat[in + out * in_dim]"""
    y = np.zeros(out_dim, dtype=np.float32)
    for out_idx in range(out_dim):
        s = 0.0
        for in_idx in range(in_dim):
            s += x[in_idx] * w_flat[in_idx + out_idx * in_dim]
        y[out_idx] = s
    return y

def forward_attention(x_normed, wq, wk, wv, wo, config, pos):
    embed_dim = config['embed_dim']
    n_heads = config['n_heads']
    n_head_kv = config['n_head_kv']
    head_dim = embed_dim // n_heads
    kv_dim = n_head_kv * head_dim

    q = matmul_colmajor(x_normed, wq, embed_dim, embed_dim)
    k = matmul_colmajor(x_normed, wk, embed_dim, kv_dim)
    v = matmul_colmajor(x_normed, wv, embed_dim, kv_dim)

    q = apply_rope(q, pos, head_dim, n_heads, config['rope_base'])
    k = apply_rope(k, pos, head_dim, n_head_kv, config['rope_base'])

    attn_out = np.zeros(embed_dim, dtype=np.float32)
    for h in range(n_heads):
        kv_head_idx = h // (n_heads // n_head_kv)
        q_offset = h * head_dim
        kv_offset = kv_head_idx * head_dim
        for d in range(head_dim):
            attn_out[q_offset + d] = v[kv_offset + d]

    result = matmul_colmajor(attn_out, wo, embed_dim, embed_dim)
    return result

def forward_ffn(x_normed, w_gate, w_up, w_down, config):
    embed_dim = config['embed_dim']
    ffn_dim = config['ffn_dim']
    gate = matmul_colmajor(x_normed, w_gate, embed_dim, ffn_dim)
    up = matmul_colmajor(x_normed, w_up, embed_dim, ffn_dim)
    hidden = silu(gate) * up
    result = matmul_colmajor(hidden, w_down, ffn_dim, embed_dim)
    return result

def forward_layer(x, layer_weights, config, pos, add_norm_offset=False):
    eps = config['norm_eps']

    attn_norm = layer_weights['attn_norm'].copy()
    ffn_norm = layer_weights['ffn_norm'].copy()

    if add_norm_offset:
        attn_norm = attn_norm + 1.0
        ffn_norm = ffn_norm + 1.0

    x_normed = rmsnorm(x, attn_norm, eps)
    attn_out = forward_attention(
        x_normed,
        layer_weights['wq'], layer_weights['wk'],
        layer_weights['wv'], layer_weights['wo'],
        config, pos
    )
    x = x + attn_out

    x_normed = rmsnorm(x, ffn_norm, eps)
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

    # Check raw norm values
    print(f"\nRaw norm values:")
    print(f"  blk.0.attn_norm mean: {tensors['blk.0.attn_norm.weight'].mean():.6f}")
    print(f"  blk.0.ffn_norm mean: {tensors['blk.0.ffn_norm.weight'].mean():.6f}")
    print(f"  output_norm mean: {output_norm.mean():.6f}")

    # Test WITHOUT norm offset
    print(f"\n{'='*60}")
    print("Testing WITHOUT norm offset (+0)")
    print(f"{'='*60}")

    x_test = x.copy()

    for layer_idx in range(config['n_layers']):
        prefix = f"blk.{layer_idx}."
        layer_weights = {
            'attn_norm': tensors[prefix + "attn_norm.weight"].flatten(),
            'ffn_norm': tensors[prefix + "ffn_norm.weight"].flatten(),
            'wq': tensors[prefix + "attn_q.weight"].flatten(),
            'wk': tensors[prefix + "attn_k.weight"].flatten(),
            'wv': tensors[prefix + "attn_v.weight"].flatten(),
            'wo': tensors[prefix + "attn_output.weight"].flatten(),
            'w_gate': tensors[prefix + "ffn_gate.weight"].flatten(),
            'w_up': tensors[prefix + "ffn_up.weight"].flatten(),
            'w_down': tensors[prefix + "ffn_down.weight"].flatten(),
        }

        x_test = forward_layer(x_test, layer_weights, config, pos=0, add_norm_offset=False)

        if layer_idx == 0 or layer_idx == 21:
            print(f"After layer {layer_idx}: norm={np.linalg.norm(x_test):.4f}")

    x_normed = rmsnorm(x_test, output_norm, config['norm_eps'])
    logits = matmul_colmajor(x_normed, output_weights.flatten(), config['embed_dim'], config['vocab_size'])

    print(f"Logits range: [{logits.min():.4f}, {logits.max():.4f}]")

    top_indices = np.argsort(logits)[-5:][::-1]
    print(f"Top 5 tokens: {top_indices}")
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
        print(f"Top 5 tokens: {top_indices}")
        for idx in top_indices:
            print(f"  Token {idx}: logit={llama_logits[idx]:.4f}")

        # Correlation
        corr = np.corrcoef(logits, llama_logits)[0, 1]
        print(f"\nCorrelation: {corr:.6f}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
