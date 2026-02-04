#!/usr/bin/env python3
"""Verify model output against llama-cpp-python reference."""

import os
import sys

try:
    from llama_cpp import Llama
except ImportError:
    print("Please install llama-cpp-python: pip install llama-cpp-python")
    sys.exit(1)

def main():
    model_path = "models/tinyllama-f16.gguf"
    if not os.path.exists(model_path):
        model_path = "../models/tinyllama-f16.gguf"
    if not os.path.exists(model_path):
        model_path = "scatterlm/models/tinyllama-f16.gguf"

    if not os.path.exists(model_path):
        print("Error: Model file not found")
        return

    print(f"Loading model from: {model_path}")
    llm = Llama(model_path=model_path, n_ctx=512, verbose=False)

    # Test 1: Generate from BOS token
    print("\nTest 1: Generate 10 tokens from BOS")
    print("=" * 50)

    output = llm.create_completion(
        prompt="<s>",  # BOS token
        max_tokens=10,
        temperature=0.0,  # Greedy
        echo=True
    )
    print(f"Output: {output['choices'][0]['text']}")

    # Test 2: Generate from "Paris"
    print("\nTest 2: Generate 10 tokens from 'Paris'")
    print("=" * 50)

    output = llm.create_completion(
        prompt="Paris",
        max_tokens=10,
        temperature=0.0,
        echo=True
    )
    print(f"Output: {output['choices'][0]['text']}")

    # Test 3: Generate from "The capital of France is"
    print("\nTest 3: Generate 10 tokens from 'The capital of France is'")
    print("=" * 50)

    output = llm.create_completion(
        prompt="The capital of France is",
        max_tokens=10,
        temperature=0.0,
        echo=True
    )
    print(f"Output: {output['choices'][0]['text']}")

    # Test 4: Check tokenization
    print("\nTest 4: Tokenization")
    print("=" * 50)
    tokens = llm.tokenize(b"Paris")
    print(f"'Paris' tokens: {tokens}")
    tokens = llm.tokenize(b"The capital of France is")
    print(f"'The capital of France is' tokens: {tokens}")

    # Test 5: Get logits for BOS token
    print("\nTest 5: Top 10 tokens after BOS (greedy)")
    print("=" * 50)

    # Reset and eval just BOS
    llm.reset()
    llm.eval([1])  # BOS token

    # Get logits - this is internal but we can check via generation
    output = llm.create_completion(
        prompt="<s>",
        max_tokens=1,
        temperature=0.0,
        echo=False,
        logprobs=10
    )

    if 'logprobs' in output['choices'][0]:
        print("Top tokens:")
        logprobs = output['choices'][0]['logprobs']
        if logprobs and 'top_logprobs' in logprobs:
            for i, top in enumerate(logprobs['top_logprobs'][:1]):
                for token, prob in sorted(top.items(), key=lambda x: -x[1])[:10]:
                    print(f"  {token}: {prob:.4f}")
    else:
        print(f"Generated: {output['choices'][0]['text']}")

if __name__ == "__main__":
    main()
