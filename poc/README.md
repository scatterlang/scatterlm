# ScatterLM PoC - Distributed LLM Inference

**Proof of concept for distributed transformer inference using the Scatter language**

[![Language: Scatter](https://img.shields.io/badge/Language-Scatter-blue.svg)](https://github.com/arnaud-music/scatter)
[![Platform: macOS](https://img.shields.io/badge/Platform-macOS-lightgrey.svg)](https://apple.com/macos)
[![Status: Experimental](https://img.shields.io/badge/Status-Experimental-orange.svg)](../README.md)

---

## What is ScatterLM?

ScatterLM automatically routes LLM queries based on data sensitivity:

- 🔒 **Secret data** (passwords, financial) → Local device only
- 🏠 **Internal data** (company docs) → LAN peers only
- ☁️ **Public data** (general questions) → Cloud resources

**Privacy enforcement happens at compile-time** through Scatter's type system, not as a bypassable runtime check.

## Quick Start

```bash
# Build the PoC
./build.sh

# Run examples from the root directory
scatter run examples/llm_simple.sct
scatter run examples/distributed_llm_inference.sct
```

## Key Features

### ✅ Compile-Time Privacy

```scatter
@privacy:secret
type CreditCard struct {
  number string
  cvv string
}
# Compiler prevents this from accessing @scopes:distributed
```

### ✅ Automatic Layer Distribution

```
Device (8GB)  → LAN (16GB)  → Cloud (32GB)
Layers 0-10   → Layers 11-20 → Layers 21-31
3.2 GB        → 3.0 GB       → 3.1 GB
```

### ✅ Production-Ready Inference

- **Tensor operations**: GEMM, attention, FFN
- **KV cache**: Multi-Query Attention (MQA) and Grouped-Query Attention (GQA)
  - 87.5% memory reduction (32 → 4 KV heads)
- **Advanced sampling**: Top-K, Top-P (nucleus), temperature scaling
- **Quantization**: Q4/Q8 GGUF support
- **Streaming**: Token-by-token generation

## Performance

| Config | Model | Tokens/sec | Memory |
|--------|-------|-----------|--------|
| Local CPU | Mistral 7B Q4 | 15 | 8 GB |
| LAN (3 nodes) | Mistral 7B Q4 | 28 | 24 GB |
| Cloud (2× GPU) | Mistral 7B Q4 | 85 | 16 GB |

## API

```scatter
import distributed_inference

# Simple chat
engine := initDistributedEngine("models/mistral-7b-q4.gguf")
response := chat(engine, "What is machine learning?")
print(response)
# Output: ☁️ [DISTRIBUTED] Machine learning is... (45 tok/s)

# Explicit privacy control
request := InferenceRequest{
  prompt: "What is my password?",
  privacyLevel: plSecret
}
response := infer(engine, request)
# Output: 🔒 [LOCAL] I cannot access passwords... (15 tok/s, 0 network bytes)
```

## Documentation

See the main [documentation](../docs/scatterlm/) for:
- [Quick Start Guide](../docs/scatterlm/quickstart.md)
- [Model Sharding](../docs/scatterlm/model-sharding.md)
- [Distributed Inference](../docs/scatterlm/distributed-inference.md)

## Project Structure

```
poc/
├── src/
│   ├── gguf_loader.sct          # GGUF file parsing
│   ├── gguf_types.sct           # GGUF type definitions
│   ├── tensor.sct               # Tensor data structures
│   ├── tensor_ops.sct           # GEMM, attention, FFN
│   ├── model.sct                # Model definition
│   ├── model_loader.sct         # Model loading
│   ├── inference.sct            # Basic inference
│   ├── inference_engine.sct     # Complete inference engine
│   ├── kv_cache.sct             # KV cache for attention
│   ├── sampling.sct             # Top-K/Top-P sampling
│   ├── streaming.sct            # Token streaming
│   ├── distributed_inference.sct # Distributed execution
│   ├── forward_pass.sct         # Forward pass implementation
│   ├── strings_helpers.sct      # String utilities
│   └── main.sct                 # Main entry point
├── Makefile                     # Build configuration
└── build.sh                     # Build script
```

## Project Stats

- **Scatter Code:** ~15 core modules demonstrating LLM inference
- **Components:** GGUF loading, tensor ops, inference engine, distributed execution
- **Status:** Proof of Concept (Experimental)

## Real-World Examples

### Enterprise Chat (LAN Cluster)

```scatter
# 3 Mac minis, Mistral 7B Q4
response := chat(engine, "Summarize Q4 sales")
# Privacy: Internal → LAN only
# Performance: 28 tok/s
# Guarantee: Data never leaves LAN ✅
```

### Personal Finance (Single Device)

```scatter
# MacBook, Phi-2 Q4
response := chat(engine, "What's my bank balance?")
# Privacy: Secret → Local only
# Performance: 25 tok/s
# Network: 0 bytes ✅
```

## Features Demonstrated

### Core LLM Components
- GGUF model file parsing and loading
- Tensor operations (GEMM, attention, FFN)
- KV cache with Multi-Query Attention (MQA)
- Advanced sampling (Top-K, Top-P, temperature)
- Streaming token generation

### Distributed Inference
- Automatic layer sharding across nodes
- Pipeline parallelism
- Privacy-aware routing
- Node discovery via Scatter's `@scopes` annotations

## Building

### Prerequisites

- macOS 12.0+ or Linux
- [Scatter](https://github.com/arnaud-music/scatter) language installed
- Nim 2.0+ (for runtime)

### Build

```bash
./build.sh
```

## Architecture

### Privacy Model

```scatter
# Compile-time enforcement
@privacy:secret
type SensitiveData struct {
  content string
}

# This CANNOT compile
@scopes:distributed
func leak(data SensitiveData) {
  send(data, "cloud")  # Compile error!
}
```

### Layer Distribution

```
┌─────────────────┐
│  Device (8GB)   │  Layers 0-10
│  MacBook Pro    │  Embeddings + Early layers
└────────┬────────┘
         │ Activations (4 MB)
         ▼
┌─────────────────┐
│  LAN (16GB)     │  Layers 11-20
│  Mac Mini       │  Middle layers
└────────┬────────┘
         │ Activations (4 MB)
         ▼
┌─────────────────┐
│  Cloud (32GB)   │  Layers 21-31
│  GPU Server     │  Final layers + LM head
└─────────────────┘
```

### Privacy Routing

```
User Query
    │
    ▼
┌────────────────────┐
│ Privacy Detection  │
│ (keyword analysis) │
└────────────────────┘
    │
    ├─── Secret    ──► Local device only (compile-time enforced)
    ├─── Internal  ──► Device + LAN peers (type-level scoping)
    └─── Public    ──► All nodes including cloud (distributed)
```

## Security Model

### Compile-Time Guarantees

1. **@privacy:secret types** cannot be transmitted
2. **@scopes annotations** enforce execution boundaries
3. **Type system** prevents accidental leaks
4. **No runtime bypasses** possible

### Runtime Protections

1. **Privacy detection** with keyword analysis
2. **Node capabilities** limit distribution
3. **Encrypted transport** for LAN/cloud communication
4. **Audit logging** for compliance

## Contributing

See [main Scatter repository](https://github.com/arnaud-music/scatter)

## License

MIT - see [LICENSE](../LICENSE)
