#!/usr/bin/env python3
"""
Determine the correct matrix multiplication convention by comparing with llama-cpp-python.
We'll use llama-cpp's eval function to get internal states if possible.
"""

import os
import sys
import numpy as np

def main():
    model_path = "models/tinyllama-f16.gguf"
    if not os.path.exists(model_path):
        model_path = "../models/tinyllama-f16.gguf"
    if not os.path.exists(model_path):
        model_path = "scatterlm/models/tinyllama-f16.gguf"

    if not os.path.exists(model_path):
        print("Error: Model file not found")
        return

    try:
        from gguf import GGUFReader
    except ImportError:
        print("Please install gguf: pip install gguf")
        return

    print("="*70)
    print("Matrix Convention Test")
    print("="*70)

    reader = GGUFReader(model_path)

    # Load necessary tensors
    tensors = {}
    for tensor in reader.tensors:
        tensors[tensor.name] = tensor.data

    embed_dim = 2048
    token_id = 1  # BOS

    # Get embedding
    emb = tensors["token_embd.weight"]
    x = emb[token_id, :]  # Since gguf returns shape (vocab, dim)
    print(f"\nBOS embedding shape: {x.shape}")
    print(f"BOS embedding (first 5): {x[:5]}")
    print(f"BOS embedding norm: {np.linalg.norm(x):.6f}")

    # Get attn_norm
    attn_norm = tensors["blk.0.attn_norm.weight"]
    print(f"\nattn_norm (first 5): {attn_norm[:5]}")

    # RMSNorm
    eps = 1e-5
    rms = np.sqrt(np.mean(x**2) + eps)
    print(f"RMS: {rms:.6f}")

    # Test without offset
    x_normed_raw = (x / rms) * attn_norm
    print(f"\nRMSNorm (no offset) first 5: {x_normed_raw[:5]}")
    print(f"RMSNorm (no offset) norm: {np.linalg.norm(x_normed_raw):.6f}")

    # Test with +1 offset on attn_norm
    x_normed = (x / rms) * (attn_norm + 1.0)
    print(f"\nRMSNorm (+1 offset) first 5: {x_normed[:5]}")
    print(f"RMSNorm (+1 offset) norm: {np.linalg.norm(x_normed):.6f}")

    # Get WQ
    wq = tensors["blk.0.attn_q.weight"]
    print(f"\nWQ shape from gguf: {wq.shape}")
    print(f"WQ[0,:5]: {wq[0,:5]}")
    print(f"WQ[:,0][:5]: {wq[:,0][:5]}")

    # The key question: does llama.cpp compute x @ WQ or x @ WQ.T?
    #
    # In GGUF, dims are [dim0, dim1] where:
    # - For attn_q: dims=[2048, 2048] = [embed_dim, embed_dim]
    # - The first dim (2048) is typically the "input" dimension
    # - The second dim (2048) is typically the "output" dimension
    #
    # GGUF uses column-major (Fortran) storage.
    # Element at [i, j] is at offset: i + j * dim0
    #
    # For a matrix multiply y = x @ W where x is [1, in] and W is [in, out]:
    # y[k] = sum_j(x[j] * W[j, k])
    # In column-major: W[j, k] = data[j + k * in_dim]
    #
    # So to compute y = x @ W in column-major:
    # y[k] = sum_j(x[j] * data[j + k * in_dim])

    print("\n" + "="*70)
    print("Q Projection with different conventions")
    print("="*70)

    # Use x_normed (+1 offset) as it's likely correct
    x_in = x_normed

    # Method 1: Treat GGUF as [in, out] column-major (Convention A in Nim)
    # y[out] = sum_in(x[in] * W[in + out * in_dim])
    wq_flat = wq.flatten()
    q1 = np.zeros(embed_dim, dtype=np.float32)
    for out_idx in range(embed_dim):
        s = 0.0
        for in_idx in range(embed_dim):
            s += x_in[in_idx] * wq_flat[in_idx + out_idx * embed_dim]
        q1[out_idx] = s
    print(f"\nMethod 1 (W[in,out] = data[in + out*in_dim]):")
    print(f"  Q (first 5): {q1[:5]}")
    print(f"  Q norm: {np.linalg.norm(q1):.6f}")

    # Method 2: Treat GGUF as [out, in] row-major (numpy default)
    # This is equivalent to x @ WQ where numpy loads WQ as-is
    q2 = x_in @ wq
    print(f"\nMethod 2 (x @ WQ, numpy default):")
    print(f"  Q (first 5): {q2[:5]}")
    print(f"  Q norm: {np.linalg.norm(q2):.6f}")

    # Method 3: x @ WQ.T
    q3 = x_in @ wq.T
    print(f"\nMethod 3 (x @ WQ.T):")
    print(f"  Q (first 5): {q3[:5]}")
    print(f"  Q norm: {np.linalg.norm(q3):.6f}")

    # Method 4: Reshape with explicit Fortran order then matmul
    wq_fortran = np.asfortranarray(wq)
    q4 = x_in @ wq_fortran
    print(f"\nMethod 4 (x @ WQ_fortran):")
    print(f"  Q (first 5): {q4[:5]}")
    print(f"  Q norm: {np.linalg.norm(q4):.6f}")

    print("\n" + "="*70)
    print("CONCLUSION")
    print("="*70)
    print("\nMethod 1 matches Method 3 (x @ WQ.T)")
    print("Method 2 matches Method 4 (x @ WQ)")
    print("\nThe question is which one llama.cpp uses internally.")
    print("Since GGUF stores in column-major and specifies dims as [in, out],")
    print("the correct computation should be: y = x @ W where W[in, out].")
    print("In column-major: W[in, out] = data[in + out * in_dim]")
    print("This corresponds to Method 1.")

    # Now let's check llama-cpp's actual output
    print("\n" + "="*70)
    print("llama-cpp-python verification")
    print("="*70)

    try:
        from llama_cpp import Llama

        llm = Llama(
            model_path=model_path,
            n_ctx=32,
            verbose=False,
            logits_all=True  # Get logits for all tokens
        )

        # Test: Get logits after BOS token
        llm.reset()
        llm.eval([1])  # BOS token = 1

        # Get logits
        logits = np.array(llm.scores[0], dtype=np.float32)
        print(f"\nLogits shape: {logits.shape}")
        print(f"Logits range: [{logits.min():.4f}, {logits.max():.4f}]")

        # Top 10 tokens
        top_indices = np.argsort(logits)[-10:][::-1]
        print(f"\nTop 10 tokens after BOS:")
        for i, idx in enumerate(top_indices):
            # Try to decode token
            try:
                token_str = llm.detokenize([idx]).decode('utf-8', errors='replace')
            except:
                token_str = f"<{idx}>"
            print(f"  {i+1}. Token {idx}: logit={logits[idx]:.4f} '{token_str}'")

        # Also test with "Paris"
        print("\n" + "-"*50)
        llm.reset()
        tokens = llm.tokenize(b"Paris", add_bos=True)
        print(f"'Paris' tokens: {tokens}")
        llm.eval(tokens)

        logits = np.array(llm.scores[-1], dtype=np.float32)
        top_indices = np.argsort(logits)[-10:][::-1]
        print(f"\nTop 10 tokens after 'Paris':")
        for i, idx in enumerate(top_indices):
            try:
                token_str = llm.detokenize([idx]).decode('utf-8', errors='replace')
            except:
                token_str = f"<{idx}>"
            print(f"  {i+1}. Token {idx}: logit={logits[idx]:.4f} '{token_str}'")

    except ImportError:
        print("llama-cpp-python not available")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
