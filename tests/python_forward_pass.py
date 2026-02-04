#!/usr/bin/env python3
"""
Implement full forward pass in Python to compare with llama-cpp at each step.
This helps identify exactly where our computation diverges.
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
    # x has shape [n_heads * head_dim]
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
    """Matrix multiply with column-major weight storage.

    w_flat stores W[in, out] = w_flat[in + out * in_dim]
    y[out] = sum_in(x[in] * W[in, out])
    """
    y = np.zeros(out_dim, dtype=np.float32)
    for out_idx in range(out_dim):
        s = 0.0
        for in_idx in range(in_dim):
            s += x[in_idx] * w_flat[in_idx + out_idx * in_dim]
        y[out_idx] = s
    return y

def forward_attention(x_normed, wq, wk, wv, wo, config, pos):
    """Single-token attention without KV cache"""
    embed_dim = config['embed_dim']
    n_heads = config['n_heads']
    n_head_kv = config['n_head_kv']
    head_dim = embed_dim // n_heads
    kv_dim = n_head_kv * head_dim

    # Q/K/V projections (column-major)
    q = matmul_colmajor(x_normed, wq, embed_dim, embed_dim)
    k = matmul_colmajor(x_normed, wk, embed_dim, kv_dim)
    v = matmul_colmajor(x_normed, wv, embed_dim, kv_dim)

    # Apply RoPE
    q = apply_rope(q, pos, head_dim, n_heads, config['rope_base'])
    k = apply_rope(k, pos, head_dim, n_head_kv, config['rope_base'])

    # For single token, attention is trivial: output = V
    # But we still need proper head mapping for GQA
    attn_out = np.zeros(embed_dim, dtype=np.float32)
    for h in range(n_heads):
        kv_head_idx = h // (n_heads // n_head_kv)
        q_offset = h * head_dim
        kv_offset = kv_head_idx * head_dim

        # Copy V to output (softmax([score]) = [1.0])
        for d in range(head_dim):
            attn_out[q_offset + d] = v[kv_offset + d]

    # Output projection
    result = matmul_colmajor(attn_out, wo, embed_dim, embed_dim)
    return result

def forward_ffn(x_normed, w_gate, w_up, w_down, config):
    """Feed-forward network with SwiGLU"""
    embed_dim = config['embed_dim']
    ffn_dim = config['ffn_dim']

    # Gate and up projections
    gate = matmul_colmajor(x_normed, w_gate, embed_dim, ffn_dim)
    up = matmul_colmajor(x_normed, w_up, embed_dim, ffn_dim)

    # SwiGLU: silu(gate) * up
    hidden = silu(gate) * up

    # Down projection
    result = matmul_colmajor(hidden, w_down, ffn_dim, embed_dim)
    return result

def forward_layer(x, layer_weights, config, pos):
    """Forward through one transformer layer"""
    embed_dim = config['embed_dim']
    eps = config['norm_eps']

    # Pre-attention norm
    x_normed = rmsnorm(x, layer_weights['attn_norm'], eps)

    # Attention
    attn_out = forward_attention(
        x_normed,
        layer_weights['wq'], layer_weights['wk'],
        layer_weights['wv'], layer_weights['wo'],
        config, pos
    )

    # Residual
    x = x + attn_out

    # Pre-FFN norm
    x_normed = rmsnorm(x, layer_weights['ffn_norm'], eps)

    # FFN
    ffn_out = forward_ffn(
        x_normed,
        layer_weights['w_gate'], layer_weights['w_up'], layer_weights['w_down'],
        config
    )

    # Residual
    x = x + ffn_out

    return x

def main():
    model_path = "models/tinyllama-f16.gguf"
    if not os.path.exists(model_path):
        model_path = "../models/tinyllama-f16.gguf"
    if not os.path.exists(model_path):
        model_path = "scatterlm/models/tinyllama-f16.gguf"

    if not os.path.exists(model_path):
        print("Error: Model file not found")
        return

    print("Loading GGUF file...")
    reader = GGUFReader(model_path)

    # Load tensors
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

    print(f"Config: {config}")
    print()

    # Get embeddings
    embeddings = tensors["token_embd.weight"]  # Shape: (vocab, dim)
    print(f"Embeddings shape: {embeddings.shape}")

    # Get output weights
    output_norm = tensors["output_norm.weight"]
    output_weights = tensors["output.weight"]  # Shape: (vocab, dim) or (dim, vocab)?
    print(f"Output norm shape: {output_norm.shape}")
    print(f"Output weights shape: {output_weights.shape}")

    # Token to process
    token_id = 1  # BOS

    # Get embedding
    x = embeddings[token_id, :].astype(np.float32)
    print(f"\nBOS embedding (first 5): {x[:5]}")
    print(f"BOS embedding norm: {np.linalg.norm(x):.6f}")

    # Process through layers
    for layer_idx in range(config['n_layers']):
        prefix = f"blk.{layer_idx}."

        # Load layer weights
        attn_norm = tensors[prefix + "attn_norm.weight"].flatten()
        ffn_norm = tensors[prefix + "ffn_norm.weight"].flatten()

        # Apply +1 offset to norms (as in Nim code)
        attn_norm = attn_norm + 1.0
        ffn_norm = ffn_norm + 1.0

        wq = tensors[prefix + "attn_q.weight"].flatten()
        wk = tensors[prefix + "attn_k.weight"].flatten()
        wv = tensors[prefix + "attn_v.weight"].flatten()
        wo = tensors[prefix + "attn_output.weight"].flatten()

        w_gate = tensors[prefix + "ffn_gate.weight"].flatten()
        w_up = tensors[prefix + "ffn_up.weight"].flatten()
        w_down = tensors[prefix + "ffn_down.weight"].flatten()

        layer_weights = {
            'attn_norm': attn_norm,
            'ffn_norm': ffn_norm,
            'wq': wq, 'wk': wk, 'wv': wv, 'wo': wo,
            'w_gate': w_gate, 'w_up': w_up, 'w_down': w_down,
        }

        x = forward_layer(x, layer_weights, config, pos=0)

        if layer_idx == 0 or layer_idx == config['n_layers'] - 1:
            print(f"After layer {layer_idx}: x[0:5]={x[:5]}, norm={np.linalg.norm(x):.4f}")

    # Final norm and output projection
    # Note: output_norm does NOT get +1 offset (different from layer norms)
    x_normed = rmsnorm(x, output_norm, config['norm_eps'])
    print(f"\nAfter output norm: x[0:5]={x_normed[:5]}, norm={np.linalg.norm(x_normed):.4f}")

    # Output projection: logits = x_normed @ output_weights
    # output.weight shape is (vocab, dim) in gguf
    # So logits[vocab] = sum_dim(x_normed[dim] * output_weights[vocab, dim])
    # In column-major: W[dim, vocab] = data[dim + vocab * dim]
    # But gguf returns (vocab, dim), so W[vocab, dim] = data[vocab * dim + dim] (row-major)

    # Let's try both ways
    output_flat = output_weights.flatten()

    # Method 1: Column-major (like Nim code)
    logits1 = matmul_colmajor(x_normed, output_flat, config['embed_dim'], config['vocab_size'])

    # Method 2: Direct numpy matmul
    logits2 = x_normed @ output_weights.T

    # Method 3: Direct without transpose
    logits3 = x_normed @ output_weights.reshape(config['vocab_size'], config['embed_dim']).T

    print(f"\nLogits comparison:")
    print(f"  Method 1 (col-major): range=[{logits1.min():.4f}, {logits1.max():.4f}]")
    print(f"  Method 2 (x @ W.T): range=[{logits2.min():.4f}, {logits2.max():.4f}]")
    print(f"  Method 3 (reshaped): range=[{logits3.min():.4f}, {logits3.max():.4f}]")

    # Use method 1 (matching Nim)
    logits = logits1

    print(f"\nPython forward pass logits:")
    print(f"  Range: [{logits.min():.4f}, {logits.max():.4f}]")

    # Top 10
    top_indices = np.argsort(logits)[-10:][::-1]
    print(f"\nTop 10 tokens (Python):")
    for i, idx in enumerate(top_indices):
        print(f"  {i+1}. Token {idx}: logit={logits[idx]:.4f}")

    print(f"\nExpected from llama-cpp:")
    print(f"  Range: [-20.1406, 10.8191]")
    print(f"  Top token: 529 ' <' logit=10.8191")

    # Compare with llama-cpp
    print("\n" + "="*60)
    print("llama-cpp verification")
    print("="*60)

    try:
        from llama_cpp import Llama

        llm = Llama(model_path=model_path, n_ctx=32, verbose=False, logits_all=True)
        llm.reset()
        llm.eval([1])  # BOS

        llama_logits = np.array(llm.scores[0], dtype=np.float32)

        print(f"\nllama-cpp logits:")
        print(f"  Range: [{llama_logits.min():.4f}, {llama_logits.max():.4f}]")

        # Compare element by element
        print(f"\nComparing specific token logits:")
        test_tokens = [529, 20740, 0, 1, 2, 100, 1000]
        for tok in test_tokens:
            print(f"  Token {tok}: Python={logits[tok]:.4f}, llama-cpp={llama_logits[tok]:.4f}, diff={abs(logits[tok]-llama_logits[tok]):.4f}")

        # Correlation
        corr = np.corrcoef(logits, llama_logits)[0, 1]
        print(f"\nCorrelation between Python and llama-cpp logits: {corr:.6f}")

    except ImportError:
        print("llama-cpp-python not available")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
