# ScatterLM Architecture - Distributed Transformers

## Vision

**ScatterLM** = Un LLM distribué avec des transformers réels, où les données définissent où elles peuvent aller, et le runtime distribue automatiquement les calculs.

### Principes

1. **Privacy-First**: Les données sensibles restent locales via `@privacy:secret`
2. **Real Transformers**: Inférence avec de vrais modèles (Llama, Mistral, etc.)
3. **Distributed Execution**: Les layers peuvent s'exécuter sur différents nœuds
4. **Scope-Based Routing**: Le système route automatiquement selon les scopes

---

## Architecture Générale

```
┌─────────────────────────────────────────────────────────────┐
│                        User Input                            │
│              "What is my password security?"                 │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Privacy Classifier                        │
│   Détecte: sensitive → @privacy:secret                       │
│           internal → @scopes:lan                             │
│           generic → @scopes:distributed                      │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   Router (based on scopes)                   │
│                                                              │
│  @privacy:secret  ──────►  Local Inference Only             │
│  @scopes:lan      ──────►  LAN Peers (P2P)                  │
│  @scopes:distributed ───►  Cloud/Edge Nodes                 │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                 Transformer Inference Engine                 │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Layer Distribution (Scatter @parallel)              │  │
│  │                                                       │  │
│  │  Layer 0-10  → Device (local GPU/CPU)               │  │
│  │  Layer 11-20 → LAN Peer 1                           │  │
│  │  Layer 21-31 → LAN Peer 2 or Cloud                  │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Transformer Operations                              │  │
│  │  - Tokenization                                      │  │
│  │  - Embedding lookup                                  │  │
│  │  - Multi-head attention                              │  │
│  │  - Feed-forward networks                             │  │
│  │  - Layer normalization                               │  │
│  │  - Sampling (top-k, top-p, temperature)             │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## Options d'Implémentation

### Option 1: llama.cpp via FFI (Pragmatique) ⭐ Recommandé

**Avantages:**
- ✅ Mature, optimisé (SIMD, quantization, CUDA)
- ✅ Support de nombreux modèles (Llama, Mistral, Phi, etc.)
- ✅ Format GGUF standardisé
- ✅ Quantization 4-bit, 8-bit
- ✅ GPU acceleration (CUDA, Metal, Vulkan)

**Architecture:**
```nim
# Wrapper Nim pour llama.cpp
type
  LlamaContext* = ptr object
  LlamaModel* = ptr object
  LlamaToken* = int32

proc llama_load_model*(path: cstring): LlamaModel {.importc.}
proc llama_new_context*(model: LlamaModel): LlamaContext {.importc.}
proc llama_tokenize*(ctx: LlamaContext, text: cstring): seq[LlamaToken]
proc llama_eval*(ctx: LlamaContext, tokens: ptr LlamaToken, n: int): int
proc llama_sample*(ctx: LlamaContext, temperature: float): LlamaToken
```

**Scatter Integration:**
```scatter
# Model wrapper
@scopes:device
type ModelShard struct {
  layers []int        # Which layers this shard contains
  weights []float     # Model weights (quantized)
  context LlamaContext
}

# Local inference (sensitive data)
@privacy:secret
func inferLocal(prompt string) string {
  model := loadModel("mistral-7b-q4.gguf")
  tokens := tokenize(prompt)
  output := generateTokens(model, tokens, 512)
  return decode(output)
}

# Distributed inference (generic data)
@scopes:distributed
@parallel
func inferDistributed(prompt string, layerStart int, layerEnd int) []float {
  # Each node processes a subset of layers
  shard := loadShard(layerStart, layerEnd)
  return runLayers(shard, prompt)
}
```

---

### Option 2: Nim Native Implementation (Éducatif)

Implémenter les transformers from scratch en Nim pour démontrer la puissance de Scatter.

**Architecture:**
```nim
# Core tensor operations
type Tensor* = object
  shape*: seq[int]
  data*: seq[float32]

proc matmul*(a, b: Tensor): Tensor
proc softmax*(x: Tensor): Tensor
proc layerNorm*(x: Tensor, weight, bias: Tensor): Tensor

# Attention mechanism
proc multiHeadAttention*(
  query, key, value: Tensor,
  numHeads: int,
  kvCache: var KVCache
): Tensor

# Transformer layer
type TransformerLayer* = object
  attnWeights*: AttentionWeights
  ffnWeights*: FFNWeights
  normWeights*: NormWeights

proc forwardLayer*(
  layer: TransformerLayer,
  input: Tensor,
  position: int
): Tensor
```

**Scatter Integration:**
```scatter
# Tensor type avec scope annotation
@scopes:device,edge
type Tensor struct {
  shape []int
  data []float
}

# Attention layer (peut être distribuée)
@scopes:device,lan
@parallel
func attention(q Tensor, k Tensor, v Tensor, numHeads int) Tensor {
  # Multi-head attention implementation
  ...
}

# FFN layer (peut être sur un autre nœud)
@scopes:lan,distributed
@parallel
func feedForward(x Tensor, w1 Tensor, w2 Tensor) Tensor {
  # Feed-forward implementation
  ...
}

# Full transformer
func transformerLayer(x Tensor, layer int) Tensor {
  attn := attention(x, x, x, 8)     # Peut aller sur peer 1
  ffn := feedForward(attn, w1, w2)  # Peut aller sur peer 2
  return ffn
}
```

---

### Option 3: Hybrid (llama.cpp + Scatter Distribution)

Utiliser llama.cpp pour les opérations de base, mais Scatter pour distribuer les layers.

```scatter
# Wrapper autour de llama.cpp
import llamacpp  # FFI wrapper

type ModelConfig struct {
  modelPath string
  nLayers int
  layersPerNode int
}

# Chaque nœud gère un subset de layers
@scopes:lan
@parallel
func runLayerRange(input []float, startLayer int, endLayer int) []float {
  ctx := llamacpp.loadLayers(modelPath, startLayer, endLayer)
  return llamacpp.forward(ctx, input)
}

# Orchestrateur
func distributedInference(prompt string) string {
  tokens := tokenize(prompt)

  # Pipeline de layers distribuées
  h := embed(tokens)

  # Layers 0-10 sur device local
  h = runLayerRange(h, 0, 10)

  # Layers 11-20 sur peer LAN
  h = runLayerRange(h, 11, 20)

  # Layers 21-31 sur cloud (si @scopes:distributed)
  h = runLayerRange(h, 21, 31)

  return decode(h)
}
```

---

## Implémentation Détaillée (Option 1 - Recommandée)

### Phase 1: llama.cpp FFI Wrapper

```nim
# src/inference/llamacpp.nim
{.passL: "-lllama".}

type
  llama_context* = ptr object
  llama_model* = ptr object
  llama_token* = int32

proc llama_backend_init*() {.importc, cdecl.}
proc llama_backend_free*() {.importc, cdecl.}

proc llama_load_model_from_file*(
  path: cstring,
  params: ptr llama_model_params
): llama_model {.importc, cdecl.}

proc llama_new_context_with_model*(
  model: llama_model,
  params: ptr llama_context_params
): llama_context {.importc, cdecl.}

proc llama_tokenize*(
  model: llama_model,
  text: cstring,
  text_len: int32,
  tokens: ptr llama_token,
  n_tokens_max: int32,
  add_special: bool,
  parse_special: bool
): int32 {.importc, cdecl.}

proc llama_decode*(
  ctx: llama_context,
  batch: llama_batch
): int32 {.importc, cdecl.}

proc llama_sample_token_greedy*(
  ctx: llama_context,
  candidates: ptr llama_token_data_array
): llama_token {.importc, cdecl.}
```

### Phase 2: Scatter Wrapper

```scatter
# poc/scatterlm/src/transformer.sct
import llamacpp

# Model handle (device-local)
@scopes:device
type Model struct {
  path string
  handle LlamaModel
  context LlamaContext
  nLayers int
}

# Load model from disk (device only)
@scopes:device
func loadModel(path string) Model {
  llamacpp.init()
  handle := llamacpp.loadModelFromFile(path)
  ctx := llamacpp.newContext(handle)
  return Model{
    path: path,
    handle: handle,
    context: ctx,
    nLayers: 32  # Mistral-7B has 32 layers
  }
}

# Tokenization (device-local)
@scopes:device
func tokenize(model Model, text string) []int {
  tokens := llamacpp.tokenize(model.handle, text)
  return tokens
}

# Single inference step (can be distributed)
@scopes:device,lan,distributed
@parallel
func inferStep(
  model Model,
  tokens []int,
  position int
) []float {
  # Run one forward pass
  logits := llamacpp.decode(model.context, tokens, position)
  return logits
}

# Sampling (local only for security)
@scopes:device
func sample(logits []float, temperature float) int {
  return llamacpp.sampleGreedy(logits)
}

# Full generation
@scopes:device
func generate(model Model, prompt string, maxTokens int) string {
  tokens := tokenize(model, prompt)

  for i := 0; i < maxTokens; i++ {
    logits := inferStep(model, tokens, len(tokens))
    nextToken := sample(logits, 0.7)

    if nextToken == eosToken {
      break
    }

    tokens = append(tokens, nextToken)
  }

  return decode(tokens)
}
```

### Phase 3: Layer Distribution

```scatter
# Split model across nodes
@scopes:lan,distributed
type LayerShard struct {
  startLayer int
  endLayer int
  weights []float
}

# Load only specific layers (memory efficient)
@scopes:device,lan
func loadShard(modelPath string, start int, end int) LayerShard {
  # Load only layers [start, end) from GGUF file
  weights := loadPartialWeights(modelPath, start, end)
  return LayerShard{
    startLayer: start,
    endLayer: end,
    weights: weights
  }
}

# Run a range of layers
@scopes:lan,distributed
@parallel
func runShard(shard LayerShard, input []float) []float {
  output := input
  for layer := shard.startLayer; layer < shard.endLayer; layer++ {
    output = transformerLayer(output, shard.weights, layer)
  }
  return output
}

# Distributed pipeline
@scopes:device,lan,distributed
func distributedGenerate(prompt string, maxTokens int) string {
  tokens := tokenize(prompt)

  # Determine node distribution
  totalLayers := 32
  layersPerNode := 10

  for i := 0; i < maxTokens; i++ {
    h := embed(tokens)

    # Pipeline through nodes
    h = runShard(loadShard("model.gguf", 0, 10), h)   # Local
    h = runShard(loadShard("model.gguf", 10, 20), h)  # LAN peer
    h = runShard(loadShard("model.gguf", 20, 32), h)  # Cloud/another peer

    nextToken := sample(h, 0.7)
    tokens = append(tokens, nextToken)
  }

  return decode(tokens)
}
```

---

## Performance Optimizations

### 1. KV Cache Distribution

```scatter
# Cache les key/value pour éviter recalcul
@scopes:device,lan
type KVCache struct {
  keys [][]float
  values [][]float
  position int
}

@scopes:device,lan
func updateCache(cache KVCache, k []float, v []float) {
  cache.keys[cache.position] = k
  cache.values[cache.position] = v
  cache.position++
}
```

### 2. Quantization

```scatter
# 4-bit quantization pour réduire la bande passante
type QuantizedTensor struct {
  data []uint8     # 4-bit packed
  scale []float    # Quantization scale
  shape []int
}

func quantize(tensor []float) QuantizedTensor {
  # Pack floats into 4-bit integers
  ...
}

func dequantize(qt QuantizedTensor) []float {
  # Unpack back to floats
  ...
}
```

### 3. Speculative Decoding

```scatter
# Small model generates candidates, big model verifies
@scopes:device
func speculativeDecoding(
  smallModel Model,
  bigModel Model,
  prompt string
) string {
  # Small model generates 4-5 tokens quickly
  candidates := generateN(smallModel, prompt, 5)

  # Big model verifies in parallel
  verified := verify(bigModel, candidates)

  # Accept verified prefix
  return verified
}
```

---

## Example Usage

```scatter
# main.sct
import scatterlm

func main() {
  # Initialize model
  model := loadModel("mistral-7b-instruct-q4.gguf")

  # Test 1: Sensitive query (local only)
  print("=== SENSITIVE QUERY ===")
  sensitive := "What is my password: hunter2?"
  response1 := generateLocal(model, sensitive)
  print(response1)

  # Test 2: Generic query (can distribute)
  print("=== DISTRIBUTED QUERY ===")
  generic := "Explain quantum computing"
  response2 := generateDistributed(model, generic)
  print(response2)

  # Test 3: Benchmark
  print("=== BENCHMARK ===")
  start := time.now()
  generate(model, "Write a poem", 100)
  elapsed := time.since(start)
  print("Tokens/sec:", 100.0 / elapsed)
}
```

---

## Build Instructions

```bash
# 1. Build llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make libllama.so

# 2. Download model
wget https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q4_K_M.gguf

# 3. Compile ScatterLM
cd poc/scatterlm
../../src/transpiler/main transpile src/main.sct -o build/main.nim
nim c --passL:"-L/path/to/llama.cpp -lllama" build/main.nim

# 4. Run
./build/main
```

---

## Next Steps

1. **Phase 1** (1 week):
   - ✅ FFI wrapper pour llama.cpp
   - ✅ Load model, tokenize, generate
   - ✅ Test avec Mistral-7B

2. **Phase 2** (1 week):
   - ✅ Layer distribution simple (split model)
   - ✅ P2P communication for activations
   - ✅ Benchmark vs single-node

3. **Phase 3** (1 week):
   - ✅ KV cache distribution
   - ✅ Quantization pour réduire bandwidth
   - ✅ Speculative decoding

4. **Phase 4** (ongoing):
   - ✅ Support GPU (CUDA, Metal)
   - ✅ Multi-GPU pipeline parallelism
   - ✅ Production deployment

---

**Auteur**: Claude (Sonnet 4.5)
**Date**: 24 janvier 2026
**Status**: 📐 Architecture Design
