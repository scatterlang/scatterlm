# Scatter ML Library

High-performance tensor operations and distributed machine learning for Scatter.

## Overview

The Scatter ML library provides:
- **Tensor operations**: Multi-dimensional arrays with efficient operations
- **Neural Networks**: Building blocks for deep learning with automatic differentiation
- **Reinforcement Learning**: Modern RL algorithms (DQN, PPO, A3C) for distributed training
- **Distributed computing**: Automatic sharding and parallelization
- **GGML integration**: Native bindings for high-performance computation
- **LLM inference**: High-level API for large language models

## Quick Start

### Basic Tensor Operations

```scatter
import ml.tensor

# Create tensors
a := tensor([]float{1.0, 2.0, 3.0, 4.0}, []int{2, 2})
b := ones([]int{2, 2})

# Operations
sum := add(a, b)
product := matmul(a, b)
activated := relu(sum)
```

### Distributed Matrix Multiplication

```scatter
import ml.tensor
import ml.distributed

@scopes:edge
func distributedCompute() {
  # Create large matrix
  bigMatrix := zeros([]int{10000, 10000})

  # Shard across nodes
  strategy := ShardStrategy{dimension: 0, numShards: 4}
  shards := shardTensor(bigMatrix, strategy)

  # Compute on each shard (automatically distributed)
  results := []TensorShard{}
  for shard in shards {
    result := distributedElemwise(shard, "relu")
    results = append(results, result)
  }

  # Gather results
  final := gatherShards(results)
}
```

### LLM Inference (Mistral 7B)

```scatter
import ml.llm

@scopes:edge
func runInference() {
  # Configure model
  config := mistral7BConfig("./models/mistral-7b.gguf")

  # Load distributed across edge nodes
  llm := loadDistributedLLM(config, shardId, totalShards)

  # Generate
  result := generate(llm, "Explain quantum computing")
  print(result.text)
}
```

## Architecture

### Tensor Module (`tensor.sct`)

Core tensor data structure and operations:
- **Types**: `Tensor`, `Shape`, `DType`
- **Creation**: `tensor()`, `zeros()`, `ones()`, `eye()`
- **Operations**: `add()`, `mul()`, `matmul()`, `transpose()`
- **Activations**: `relu()`, `gelu()`, `silu()`, `softmax()`
- **Reduction**: `sum()`, `mean()`, `max()`, `min()`

### Neural Networks Module (`nn.sct`)

Deep learning components with automatic differentiation:
- **Layers**: `DenseLayer`, `Conv2DLayer`, `BatchNormLayer`, `DropoutLayer`, `MaxPool2D`, `AvgPool2D`
- **Models**: `Sequential` API for stacking layers
- **Optimizers**: `sgd()`, `sgdMomentum()`, `adam()`, `rmsprop()`
- **Loss Functions**: MSE, Binary Cross-Entropy, Categorical Cross-Entropy
- **Training**: `fit()`, `predict()`, forward/backward passes
- **Activations**: ReLU, Sigmoid, Tanh, Softmax with gradients

### Reinforcement Learning Module (`rl.sct`)

Modern RL algorithms for distributed edge/cloud training:
- **Environments**: `CartPole`, `MountainCar`, `Pendulum`, custom environment interface
- **Agents**: `DQNAgent`, `PPOAgent`, `A3CAgent`
- **Networks**: `PolicyNetwork`, `ValueNetwork`, `QNetwork`
- **Utilities**: `ReplayBuffer`, `Trajectory`, experience collection
- **Training**: `trainDQN()`, `trainPPO()`, distributed workers with `@scopes:edge @parallel`
- **Algorithms**: Deep Q-Network, Proximal Policy Optimization, Asynchronous Advantage Actor-Critic

### Distributed Module (`distributed.sct`)

Distributed tensor computation:
- **Sharding**: `shardTensor()`, `gatherShards()`
- **Parallel ops**: `distributedMatmul()`, `distributedElemwise()`
- **Model sharding**: `shardModelLayers()`, `computeLayerShard()`
- **Pipeline parallelism**: `executePipelineStage()`
- **KV cache**: `DistributedKVCache` for efficient attention

### GGML Module (`ggml.sct`)

Native bindings to GGML for performance:
- **Context**: `ggmlInit()`, `ggmlFree()`
- **Operations**: `ggmlMatmul()`, `ggmlRoPE()`, `ggmlRMSNorm()`
- **Quantization**: `ggmlQuantize()`, `quantQ4_0()`, `quantQ8_0()`
- **Model loading**: `loadGGUF()` for GGUF format files

### LLM Module (`llm.sct`)

High-level LLM inference API:
- **Models**: `mistral7BConfig()`, `llama3Config()`
- **Loading**: `loadDistributedLLM()` with automatic sharding
- **Generation**: `generate()` with distributed pipeline
- **Components**: `computeAttention()`, `computeFFN()`

## Distributed Inference Flow

```
1. Model Loading (per node)
   ┌─────────────────────────────────┐
   │ Node 0: Layers 0-7              │
   │ Node 1: Layers 8-15             │
   │ Node 2: Layers 16-23            │
   │ Node 3: Layers 24-31            │
   └─────────────────────────────────┘

2. Forward Pass (pipeline)
   Input → Node 0 → Node 1 → Node 2 → Node 3 → Output
          [L0-7]   [L8-15]  [L16-23]  [L24-31]

3. Token Generation (autoregressive)
   for each token:
     hidden = pipeline(previous_tokens)
     next_token = sample(hidden)
     previous_tokens.append(next_token)
```

## Performance Optimizations

### 1. Quantization
```scatter
# Load model in 4-bit quantization (4x smaller, faster)
config := mistral7BConfig("mistral-7b-q4.gguf")
```

### 2. KV Cache
```scatter
# Reuse previous attention keys/values
cache := DistributedKVCache{...}
cache = updateKVCache(cache, layerId, key, value)
```

### 3. Pipeline Parallelism
```scatter
# Compute layer N+1 while transferring layer N results
@parallel
func executePipelineStage(stage PipelineStage, input Tensor) Tensor
```

### 4. GGML Native Operations
```scatter
# Use optimized SIMD/GPU implementations
ctx := ggmlInit(2048)
result := ggmlMatmul(ctx, a, b)  # 10-100x faster than naive
```

## Examples

See `examples/ml/` for complete examples:

### LLM Inference
- `mistral_distributed.sct` - Distributed Mistral 7B inference across edge nodes

### Neural Networks
- `mnist_classification.sct` - Handwritten digit classification with feedforward and CNN
- `data_utils.sct` - Data loading, preprocessing, augmentation utilities

### Reinforcement Learning
- `cartpole_dqn.sct` - Balance CartPole using Deep Q-Network
- `pendulum_ppo.sct` - Continuous control with Proximal Policy Optimization

## Security & Privacy

The ML library respects Scatter's security model:

```scatter
# Sensitive data stays local
@privacy:secret
type SensitivePrompt struct {
  content string
}

func inferLocal(prompt SensitivePrompt) string {
  # COMPILE-TIME GUARANTEE: Cannot be distributed
  return generate(localModel, prompt)
}

# Internal data can use LAN nodes
@scopes:lan
func inferInternal(prompt InternalPrompt) string {
  # Can distribute to trusted LAN peers
  return generate(lanModel, prompt)
}

# Generic data can use cloud
@scopes:distributed
func inferCloud(prompt GenericPrompt) string {
  # Can use any available compute
  return generate(distributedModel, prompt)
}
```

## Requirements

### Native Dependencies
- **GGML**: For high-performance tensor operations
- **llama.cpp**: For GGUF model loading and inference

### Model Files
- Download GGUF format models from HuggingFace
- Recommended: Q4_K_M quantization (good speed/quality tradeoff)
- Examples:
  - Mistral 7B Instruct: `TheBloke/Mistral-7B-Instruct-v0.2-GGUF`
  - Llama 3 8B: `TheBloke/Meta-Llama-3-8B-Instruct-GGUF`

## Future Enhancements

### LLM
- [ ] Streaming token generation
- [ ] Speculative decoding
- [ ] Flash Attention 2
- [ ] Multi-GPU support
- [ ] Custom LoRA adapters
- [ ] Automatic prompt optimization

### Neural Networks
- [ ] Recurrent layers (LSTM, GRU)
- [ ] Attention mechanisms
- [ ] Transformer blocks
- [ ] Model checkpointing and saving
- [ ] Learning rate scheduling
- [ ] Advanced data augmentation

### Reinforcement Learning
- [ ] More environments (Atari, MuJoCo)
- [ ] Multi-agent RL (MADDPG, QMIX)
- [ ] Model-based RL (Dreamer, MuZero)
- [ ] Offline RL algorithms
- [ ] Hierarchical RL
- [ ] Curriculum learning

## Implementation Status

### ✅ Implemented
- Core tensor types and operations
- Distributed sharding strategies
- GGML integration design
- LLM inference API
- Pipeline parallelism support
- **Neural network layers** (Dense, Conv2D, BatchNorm, Dropout, Pooling)
- **NN optimizers** (SGD, Momentum, Adam, RMSprop)
- **NN loss functions** (MSE, BCE, CCE)
- **RL algorithms** (DQN, PPO, A3C)
- **RL environments** (CartPole, MountainCar, Pendulum)
- **Data utilities** (loading, preprocessing, augmentation, batching)

### 🚧 In Progress
- Native FFI bindings to GGML
- GGUF model file parsing
- Efficient attention mechanisms
- Token sampling strategies
- Automatic differentiation engine
- Gradient checkpointing

### 📋 Planned
- GPU acceleration
- Quantization-aware training
- Dynamic batching
- Continuous batching for serving
- Recurrent neural networks
- Advanced RL algorithms

## Contributing

The ML library is designed to be extensible. To add new operations:

1. Add function to appropriate module (`tensor.sct`, `distributed.sct`, etc.)
2. Add tests in `tests/ml/`
3. Update documentation
4. Benchmark performance

For native operations:
1. Add FFI declaration in `ggml.sct`
2. Implement wrapper function
3. Add type safety checks
4. Document memory management

## License

See [../../LICENSE](../../LICENSE)
