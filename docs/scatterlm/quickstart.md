# ScatterLM Quick Start Guide

A guide to getting started with ScatterLM for distributed LLM inference.

---

## Prerequisites

- [Scatter](https://github.com/arnaud-music/scatter) language and runtime installed
- Nim >= 2.0
- macOS with Metal (for GPU acceleration) or Linux
- A GGUF model file (e.g., TinyLlama, Mistral 7B)

---

## Installation

1. Clone the repository:
```bash
git clone https://github.com/arnaud-music/scatterlm.git
cd scatterlm
```

2. Build the runtime:
```bash
cd poc
./build.sh
```

---

## Basic Usage

### Loading a Model

```scatter
import ml/gguf_loader
import ml/inference

# Load a GGUF model
let model = loadModel("models/tinyllama-1.1b-q4_k.gguf")

# Check model info
print("Model loaded: " + model.name)
print("Parameters: " + string(model.paramCount))
```

### Simple Inference

```scatter
import ml/llm

# Generate text
let response = model.generate(
    prompt: "Hello, how are you?",
    maxTokens: 100,
    temperature: 0.7
)

print(response)
```

### Distributed Inference

ScatterLM automatically distributes model layers across available nodes:

```scatter
import ml/llm_distributed

# Enable distributed mode with automatic node discovery
@scopes:lan,distributed
@model_shard(strategy: "memory_balanced")
@gpu
func generateDistributed(prompt string, maxTokens int) string {
    # Scatter runtime automatically:
    # - Discovers available nodes
    # - Shards model layers based on available RAM
    # - Routes inference through the pipeline
    # - Handles failures with circuit breakers

    return model.generate(prompt, maxTokens)
}

# Use it
let response = generateDistributed("Explain quantum computing", 200)
print(response)
```

---

## Project Structure

```
scatterlm/
├── examples/           # Example Scatter scripts
│   ├── llm_simple.sct              # Basic inference
│   ├── llm_inference.sct           # Standard inference
│   ├── distributed_llm_inference.sct  # Multi-node inference
│   └── scatterlm_simple.sct        # Simple demo
├── poc/src/            # Core Scatter implementation
│   ├── gguf_loader.sct   # GGUF file parsing
│   ├── tensor.sct        # Tensor operations
│   ├── inference.sct     # Inference engine
│   └── ...
├── src/runtime/        # Nim runtime modules
│   ├── gguf.nim          # GGUF parser
│   ├── metal_gpu.nim     # Metal GPU kernels
│   └── ...
└── stdlib/ml/          # ML standard library
```

---

## Running Examples

```bash
# Simple LLM inference
scatter run examples/llm_simple.sct

# Distributed inference demo
scatter run examples/distributed_llm_inference.sct
```

---

## Key Features

### Automatic Distribution
Scatter's runtime handles all distribution automatically:
- Node discovery via `@scopes:lan,distributed`
- GPU selection via `@gpu`
- Parallel execution via `@parallel`
- Load balancing built-in

### Model Sharding
Large models are automatically split across nodes:
- Memory-balanced sharding
- Layer-wise distribution
- Pipeline parallelism

### Quantization Support
Native support for GGML quantization formats:
- Q4_K, Q6_K formats
- Metal GPU dequantization
- Optimized for Apple Silicon

---

## Next Steps

- See [Model Sharding](model-sharding.md) for advanced distribution options
- See [Distributed Inference](distributed-inference.md) for multi-node setup
- Check [Architecture](technical/architecture.md) for technical details

---

## Troubleshooting

### Model not loading
- Ensure the GGUF file path is correct
- Check that the model format is supported (Q4_K, Q6_K)

### GPU not detected
- Ensure Metal is available (macOS only)
- Check GPU memory availability

### Distribution not working
- Verify nodes are on the same network
- Check that Scatter runtime is installed on all nodes
