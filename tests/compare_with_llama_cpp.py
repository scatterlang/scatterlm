#!/usr/bin/env python3
"""Extract intermediate tensor values from llama-cpp for comparison with Nim implementation."""

import os
import sys
import struct
import numpy as np

def read_gguf_tensor(filepath, tensor_name):
    """Read a specific tensor from GGUF file by parsing the format."""
    with open(filepath, 'rb') as f:
        # Read magic
        magic = f.read(4)
        if magic != b'GGUF':
            raise ValueError("Not a GGUF file")

        # Read version
        version = struct.unpack('<I', f.read(4))[0]
        print(f"GGUF version: {version}")

        # Read tensor count and metadata key-value count
        tensor_count = struct.unpack('<Q', f.read(8))[0]
        kv_count = struct.unpack('<Q', f.read(8))[0]
        print(f"Tensor count: {tensor_count}, KV count: {kv_count}")

        # Skip metadata (we need to parse it properly)
        # This is simplified - real GGUF has complex metadata

        # For now, let's use a simpler approach - use gguf Python library
        pass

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
        print("Installing gguf library...")
        os.system("pip install gguf")
        from gguf import GGUFReader

    print(f"Loading model from: {model_path}")
    reader = GGUFReader(model_path)

    # Print all tensor names
    print("\n" + "="*60)
    print("GGUF Tensors")
    print("="*60)

    tensors_to_check = [
        "token_embd.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "output_norm.weight",
        "output.weight",
    ]

    for tensor in reader.tensors:
        if tensor.name in tensors_to_check:
            data = tensor.data
            print(f"\n{tensor.name}:")
            print(f"  Shape: {tensor.shape}")
            print(f"  Type: {tensor.tensor_type}")
            print(f"  Data range: [{data.min():.6f}, {data.max():.6f}]")
            print(f"  Mean: {data.mean():.6f}")
            print(f"  Std: {data.std():.6f}")

            # For norm weights, show first 10 values
            if "norm" in tensor.name:
                flat = data.flatten()
                print(f"  First 10: {flat[:10]}")

    # Now let's compute Q projection manually using the GGUF data
    print("\n" + "="*60)
    print("Manual Q Projection Test")
    print("="*60)

    # Get embeddings
    emb_tensor = None
    wq_tensor = None
    attn_norm_tensor = None

    for tensor in reader.tensors:
        if tensor.name == "token_embd.weight":
            emb_tensor = tensor
        elif tensor.name == "blk.0.attn_q.weight":
            wq_tensor = tensor
        elif tensor.name == "blk.0.attn_norm.weight":
            attn_norm_tensor = tensor

    if emb_tensor is None or wq_tensor is None or attn_norm_tensor is None:
        print("Error: Could not find required tensors")
        return

    embeddings = emb_tensor.data  # Shape should be [embed_dim, vocab_size] or similar
    wq = wq_tensor.data  # Shape should be [embed_dim, embed_dim]
    attn_norm = attn_norm_tensor.data  # Shape should be [embed_dim]

    print(f"\nEmbeddings shape: {embeddings.shape}")
    print(f"WQ shape: {wq.shape}")
    print(f"Attn norm shape: {attn_norm.shape}")

    # Get BOS token embedding (token ID 1)
    # GGUF stores as [dim, vocab] column-major, so in numpy it's [vocab, dim] row-major
    embed_dim = 2048
    token_id = 1  # BOS

    # Extract embedding for BOS token
    # If stored as [embed_dim, vocab_size] column-major, then in numpy...
    # Let's figure out the actual storage
    print(f"\nEmbeddings flat shape: {embeddings.flatten().shape}")
    print(f"Expected: {embed_dim} x 32000 = {embed_dim * 32000}")

    # Column-major: emb[dim, token] = data[dim + token * embed_dim]
    # So for numpy (which is row-major by default), we might need to reshape
    emb_flat = embeddings.flatten()
    x = np.array([emb_flat[i + token_id * embed_dim] for i in range(embed_dim)], dtype=np.float32)

    print(f"\nBOS embedding (first 10): {x[:10]}")
    print(f"BOS embedding norm: {np.linalg.norm(x):.6f}")

    # Apply RMSNorm
    # RMSNorm: y = x / rms(x) * gamma
    # where rms(x) = sqrt(mean(x^2) + eps)
    eps = 1e-5
    rms = np.sqrt(np.mean(x**2) + eps)

    # Check if we need to add 1 to norm weights
    gamma = attn_norm.flatten()
    print(f"\nAttn norm (first 10): {gamma[:10]}")
    print(f"Attn norm mean: {gamma.mean():.6f}")

    # Try without adding 1
    x_normed_no_offset = (x / rms) * gamma
    print(f"\nAfter RMSNorm (no offset, first 10): {x_normed_no_offset[:10]}")
    print(f"After RMSNorm (no offset) norm: {np.linalg.norm(x_normed_no_offset):.6f}")

    # Try with adding 1
    gamma_with_offset = gamma + 1.0
    x_normed_with_offset = (x / rms) * gamma_with_offset
    print(f"\nAfter RMSNorm (+1 offset, first 10): {x_normed_with_offset[:10]}")
    print(f"After RMSNorm (+1 offset) norm: {np.linalg.norm(x_normed_with_offset):.6f}")

    # Now compute Q projection with both conventions
    print("\n" + "="*60)
    print("Q Projection Comparison")
    print("="*60)

    wq_flat = wq.flatten()
    print(f"WQ flat shape: {wq_flat.shape}")
    print(f"Expected: {embed_dim} x {embed_dim} = {embed_dim * embed_dim}")

    # Use x_normed_with_offset as input (assuming +1 offset is correct for now)
    x_in = x_normed_with_offset

    # Convention A: W[in, out] = data[in + out * in_features]
    # q[out] = sum_in(x[in] * W[in + out * embed_dim])
    q_conv_a = np.zeros(embed_dim, dtype=np.float32)
    for out_idx in range(embed_dim):
        s = 0.0
        for in_idx in range(embed_dim):
            s += x_in[in_idx] * wq_flat[in_idx + out_idx * embed_dim]
        q_conv_a[out_idx] = s

    print(f"\nConvention A (W[in, out] = data[in + out * embed_dim]):")
    print(f"  Q (first 10): {q_conv_a[:10]}")
    print(f"  Q norm: {np.linalg.norm(q_conv_a):.6f}")

    # Convention B: W[out, in] = data[out + in * embed_dim]
    # q[out] = sum_in(x[in] * W[out + in * embed_dim])
    q_conv_b = np.zeros(embed_dim, dtype=np.float32)
    for out_idx in range(embed_dim):
        s = 0.0
        for in_idx in range(embed_dim):
            s += x_in[in_idx] * wq_flat[out_idx + in_idx * embed_dim]
        q_conv_b[out_idx] = s

    print(f"\nConvention B (W[out, in] = data[out + in * embed_dim]):")
    print(f"  Q (first 10): {q_conv_b[:10]}")
    print(f"  Q norm: {np.linalg.norm(q_conv_b):.6f}")

    # Use numpy matmul with different reshapes
    print("\n" + "="*60)
    print("Numpy Matrix Multiplication Test")
    print("="*60)

    # Reshape WQ as [in_features, out_features]
    wq_mat_a = wq_flat.reshape(embed_dim, embed_dim, order='F')  # Fortran order = column-major
    q_numpy_a = x_in @ wq_mat_a
    print(f"\nNumpy with column-major reshape [in, out]:")
    print(f"  Q (first 10): {q_numpy_a[:10]}")
    print(f"  Q norm: {np.linalg.norm(q_numpy_a):.6f}")

    # Reshape WQ as [out_features, in_features] and transpose
    wq_mat_b = wq_flat.reshape(embed_dim, embed_dim, order='C')  # C order = row-major
    q_numpy_b = x_in @ wq_mat_b.T
    print(f"\nNumpy with row-major reshape [out, in].T:")
    print(f"  Q (first 10): {q_numpy_b[:10]}")
    print(f"  Q norm: {np.linalg.norm(q_numpy_b):.6f}")

    # Direct matmul with different interpretations
    wq_2d = wq.reshape(embed_dim, embed_dim) if len(wq.shape) == 1 else wq
    print(f"\nDirect WQ 2D shape: {wq_2d.shape}")

    # Test: x @ WQ
    q_direct = x_in @ wq_2d
    print(f"\nx @ WQ:")
    print(f"  Q (first 10): {q_direct[:10]}")
    print(f"  Q norm: {np.linalg.norm(q_direct):.6f}")

    # Test: x @ WQ.T
    q_direct_t = x_in @ wq_2d.T
    print(f"\nx @ WQ.T:")
    print(f"  Q (first 10): {q_direct_t[:10]}")
    print(f"  Q norm: {np.linalg.norm(q_direct_t):.6f}")

    print("\n" + "="*60)
    print("llama-cpp-python Reference")
    print("="*60)

    try:
        from llama_cpp import Llama

        print(f"\nLoading llama-cpp model...")
        llm = Llama(model_path=model_path, n_ctx=512, verbose=False, embedding=True)

        # Try to get embeddings or logits for comparison
        # Unfortunately llama-cpp-python doesn't expose intermediate values easily
        # But we can at least verify the final output

        print("\nRunning llama-cpp inference for reference...")
        output = llm.create_completion(
            prompt="<s>",
            max_tokens=1,
            temperature=0.0,
            echo=False
        )
        print(f"First token after BOS: '{output['choices'][0]['text']}'")

    except ImportError:
        print("llama-cpp-python not available for reference comparison")
    except Exception as e:
        print(f"Error running llama-cpp: {e}")

if __name__ == "__main__":
    main()
