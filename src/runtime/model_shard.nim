## Model Sharding and Distribution Coordinator
##
## Analyzes GGUF models and creates distributed execution plans
## that split transformer layers across heterogeneous nodes.

import std/[tables, json, algorithm, sequtils, strutils]
import gguf, distribute, tiers

export gguf, distribute, tiers

# =============================================================================
# Types
# =============================================================================

type
  LayerType* = enum
    ltEmbedding       ## Token + position embeddings
    ltTransformer     ## Self-attention + FFN block
    ltNormalization   ## Final layer norm
    ltOutput          ## Output projection (lm_head)

  LayerInfo* = object
    index*: int                    ## Layer number (0-based, -1 for embedding)
    layerType*: LayerType
    tensorNames*: seq[string]      ## GGUF tensor names in this layer
    tensorOffsets*: seq[uint64]    ## Byte offsets in GGUF file
    tensorSizes*: seq[uint64]      ## Bytes per tensor
    estimatedMemory*: int          ## Total RAM needed (MB)
    estimatedFlops*: int64         ## FLOPs for forward pass
    dependencies*: seq[int]        ## Previous layers required

  ShardPlan* = object
    shardId*: int
    nodeId*: string
    nodeTier*: Tier
    layers*: seq[LayerInfo]        ## Layers assigned to this shard
    totalMemory*: int              ## Total RAM for all layers (MB)
    totalFlops*: int64             ## Total compute load
    loadFactor*: float64           ## 0.0-1.0, for balancing

  ModelTopology* = object
    modelPath*: string
    architecture*: string          ## "llama", "gpt2", "mistral", etc.
    numLayers*: int
    hiddenDim*: int
    numHeads*: int
    numKVHeads*: int               ## For GQA (Grouped Query Attention)
    vocabSize*: int
    contextLen*: int
    layers*: seq[LayerInfo]
    totalMemory*: int              ## Total model size (MB)
    totalParams*: int64            ## Total parameters

  ShardCoordinator* = ref object
    topology*: ModelTopology
    shards*: seq[ShardPlan]
    modelFile*: GGUFFile           ## Cached GGUF file handle

# =============================================================================
# GGUF Helper Functions
# =============================================================================

proc extractHyperparams(gguf: GGUFFile): Table[string, GGUFValue] =
  ## Extract hyperparameters from GGUF metadata
  result = initTable[string, GGUFValue]()

  for key, value in gguf.metadata:
    result[key] = value

proc getMetadataStr(metadata: Table[string, GGUFValue], key: string, default: string = ""): string =
  ## Get string value from metadata
  if key in metadata:
    let val = metadata[key]
    if val.kind == GGUF_TYPE_STRING:
      return val.stringVal
  return default

proc getMetadataInt(metadata: Table[string, GGUFValue], key: string, default: int = 0): int =
  ## Get integer value from metadata
  if key in metadata:
    let val = metadata[key]
    case val.kind:
    of GGUF_TYPE_UINT8: return int(val.uint8Val)
    of GGUF_TYPE_INT8: return int(val.int8Val)
    of GGUF_TYPE_UINT16: return int(val.uint16Val)
    of GGUF_TYPE_INT16: return int(val.int16Val)
    of GGUF_TYPE_UINT32: return int(val.uint32Val)
    of GGUF_TYPE_INT32: return int(val.int32Val)
    of GGUF_TYPE_UINT64: return int(val.uint64Val)
    of GGUF_TYPE_INT64: return int(val.int64Val)
    else: discard
  return default

proc getMetadataFloat(metadata: Table[string, GGUFValue], key: string, default: float = 0.0): float =
  ## Get float value from metadata
  if key in metadata:
    let val = metadata[key]
    case val.kind:
    of GGUF_TYPE_FLOAT32: return float(val.float32Val)
    of GGUF_TYPE_FLOAT64: return float(val.float64Val)
    else: discard
  return default

# =============================================================================
# Model Topology Analysis
# =============================================================================

# Forward declaration
proc buildLayerInfo(idx: int, layerType: LayerType, tensors: seq[TensorInfo]): LayerInfo

proc analyzeModelTopology*(ggufPath: string): ModelTopology =
  ## Parse GGUF file and extract layer topology
  echo "Analyzing model topology: ", ggufPath

  let gguf = loadGGUFFile(ggufPath)
  let metadata = extractHyperparams(gguf)

  result.modelPath = ggufPath
  result.architecture = getMetadataStr(metadata, "general.architecture", "llama")

  # Extract architecture-specific metadata
  let arch = result.architecture
  result.numLayers = getMetadataInt(metadata, arch & ".block_count", 22)
  result.hiddenDim = getMetadataInt(metadata, arch & ".embedding_length", 2048)
  result.numHeads = getMetadataInt(metadata, arch & ".attention.head_count", 32)
  result.numKVHeads = getMetadataInt(metadata, arch & ".attention.head_count_kv", result.numHeads)
  result.vocabSize = getMetadataInt(metadata, arch & ".vocab_size", 32000)
  result.contextLen = getMetadataInt(metadata, arch & ".context_length", 2048)

  echo "  Architecture: ", result.architecture
  echo "  Layers: ", result.numLayers
  echo "  Hidden dim: ", result.hiddenDim
  echo "  Heads: ", result.numHeads, " (KV: ", result.numKVHeads, ")"
  echo "  Vocab: ", result.vocabSize
  echo "  Context: ", result.contextLen

  # Group tensors into layers by name pattern
  var layerMap = initTable[int, seq[TensorInfo]]()

  for tensorInfo in gguf.tensorInfo:
    let name = tensorInfo.name

    if name.contains("token_embd") or name.contains("embed") or name.contains("tok_embeddings"):
      # Embedding layer
      if -1 notin layerMap:
        layerMap[-1] = @[]
      layerMap[-1].add(tensorInfo)

    elif name.contains(".blk.") or name.contains(".layers."):
      # Extract layer number: "blk.5.attn_q.weight" -> layer 5
      let parts = name.split(".")
      for i, part in parts:
        if (part == "blk" or part == "layers") and i + 1 < parts.len:
          try:
            let layerNum = parseInt(parts[i + 1])
            if layerNum notin layerMap:
              layerMap[layerNum] = @[]
            layerMap[layerNum].add(tensorInfo)
            break
          except ValueError:
            discard

    elif name.contains("output") or name.contains("lm_head"):
      # Output projection
      let outputLayerIdx = result.numLayers
      if outputLayerIdx notin layerMap:
        layerMap[outputLayerIdx] = @[]
      layerMap[outputLayerIdx].add(tensorInfo)

  # Build LayerInfo for each layer
  result.layers = @[]

  # Embedding layer
  if -1 in layerMap:
    result.layers.add(buildLayerInfo(-1, ltEmbedding, layerMap[-1]))

  # Transformer blocks
  for layerIdx in 0 ..< result.numLayers:
    if layerIdx in layerMap:
      result.layers.add(buildLayerInfo(layerIdx, ltTransformer, layerMap[layerIdx]))

  # Output layer
  if result.numLayers in layerMap:
    result.layers.add(buildLayerInfo(result.numLayers, ltOutput, layerMap[result.numLayers]))

  # Calculate totals
  result.totalMemory = 0
  result.totalParams = 0
  for layer in result.layers:
    result.totalMemory += layer.estimatedMemory
    # Estimate params from memory (assumes mixed quantization)
    result.totalParams += int64(layer.estimatedMemory) * 1024 * 1024 div 2

  echo "  Total layers identified: ", result.layers.len
  echo "  Total memory: ", result.totalMemory, " MB"
  echo "  Total params (est): ", float(result.totalParams) / 1e9, " B"

proc buildLayerInfo(idx: int, layerType: LayerType,
                    tensors: seq[TensorInfo]): LayerInfo =
  ## Create LayerInfo from GGUF tensor metadata
  result.index = idx
  result.layerType = layerType
  result.tensorNames = @[]
  result.tensorOffsets = @[]
  result.tensorSizes = @[]
  result.estimatedMemory = 0

  for t in tensors:
    result.tensorNames.add(t.name)
    result.tensorOffsets.add(t.offset)

    # Calculate tensor size in bytes
    var numElements = 1'u64
    for dim in t.dims:
      numElements *= dim

    # Bytes per element depends on quantization
    let bytesPerElem = case t.ggmlType:
      of GGML_TYPE_F32: 4
      of GGML_TYPE_F16: 2
      of GGML_TYPE_Q4_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1: 1  # Approx after compression
      of GGML_TYPE_Q8_0, GGML_TYPE_Q8_1, GGML_TYPE_Q8_K: 1
      of GGML_TYPE_Q2_K: 1
      of GGML_TYPE_Q3_K: 1
      of GGML_TYPE_Q5_K, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1: 1
      of GGML_TYPE_Q6_K: 2
      else: 4

    let tensorBytes = numElements * uint64(bytesPerElem)
    result.tensorSizes.add(tensorBytes)
    result.estimatedMemory += int(tensorBytes div (1024 * 1024))  # Convert to MB

  # Estimate FLOPs based on layer type and tensor sizes
  # More accurate estimates for different layer types
  case layerType:
  of ltTransformer:
    # Transformer block FLOPs per token:
    # - QKV projection: 3 * hidden * hidden = 3h²
    # - Attention scores: seq_len * hidden = s*h
    # - Attention output: hidden * hidden = h²
    # - FFN: 2 * hidden * 4*hidden = 8h² (typical FFN expansion)
    # Total: ~12h² per token
    # For batch/sequence, multiply by batch_size * seq_len
    # Rough estimate: 2 * params (forward pass)
    result.estimatedFlops = int64(result.estimatedMemory) * 1024 * 1024 * 2

  of ltEmbedding:
    # Embedding lookup: O(1) per token, but memory bandwidth bound
    # FLOPs ~ vocab_size for lookup (negligible vs transformer)
    result.estimatedFlops = int64(result.estimatedMemory) * 1024 * 256

  of ltOutput:
    # Output projection: hidden * vocab_size matmul
    # Typically large vocab (32k-128k) makes this significant
    result.estimatedFlops = int64(result.estimatedMemory) * 1024 * 1024

  of ltNormalization:
    # Layer norm: 2 passes over hidden dim (mean, variance)
    # Very cheap compared to matmuls
    result.estimatedFlops = int64(result.estimatedMemory) * 1024 * 64

  # Dependencies: transformer layers depend on previous layer
  result.dependencies = @[]
  if layerType == ltTransformer and idx > 0:
    result.dependencies.add(idx - 1)
  elif layerType == ltOutput:
    result.dependencies.add(idx - 1)

# =============================================================================
# Layer Distribution Algorithm
# =============================================================================

proc createShardPlan*(coordinator: ShardCoordinator,
                      availableNodes: seq[HiveNode],
                      hints: PlacementHint = emptyPlacementHint()): seq[ShardPlan] =
  ## Distribute layers across nodes based on capabilities
  ##
  ## Algorithm:
  ## 1. Sort nodes by tier (cloud > edge > device)
  ## 2. Estimate capacity of each node (available RAM - overhead)
  ## 3. Greedily assign layers to nodes, respecting memory constraints
  ## 4. Balance load using layer FLOP estimates
  ##
  ## Returns: Sequence of shard plans (one per node)

  echo "Creating shard plan for ", availableNodes.len, " nodes"

  let topology = coordinator.topology
  var nodes = availableNodes

  # Sort by tier + available memory (prefer higher tier, more RAM)
  nodes.sort(proc (a, b: HiveNode): int =
    let tierCmp = -cmp(ord(a.capabilities.tier), ord(b.capabilities.tier))
    if tierCmp != 0:
      return tierCmp
    return -cmp(a.capabilities.memoryFree, b.capabilities.memoryFree)
  )

  echo "Node ordering (tier, memory):"
  for node in nodes:
    echo "  ", node.id, " - ", node.capabilities.tier, ", ",
         node.capabilities.memoryFree, " MB free"

  # Calculate available memory per node (leave 500MB overhead for runtime)
  var nodeCapacity: seq[int] = @[]
  for node in nodes:
    let available = max(0, node.capabilities.memoryFree - 500)
    nodeCapacity.add(available)

  # Initialize shard plans
  result = @[]
  for i, node in nodes:
    result.add(ShardPlan(
      shardId: i,
      nodeId: node.id,
      nodeTier: node.capabilities.tier,
      layers: @[],
      totalMemory: 0,
      totalFlops: 0,
      loadFactor: 0.0
    ))

  # Greedy layer assignment
  # Strategy: Assign each layer to the node with most available capacity
  # that hasn't exceeded its memory limit
  echo "Assigning layers:"
  for layer in topology.layers:
    var bestNodeIdx = -1
    var bestCapacity = 0

    for i in 0 ..< nodes.len:
      let remaining = nodeCapacity[i] - result[i].totalMemory
      if remaining >= layer.estimatedMemory and remaining > bestCapacity:
        bestNodeIdx = i
        bestCapacity = remaining

    if bestNodeIdx < 0:
      # No node has capacity - try to make room by redistributing
      echo "WARNING: No node can fit layer ", layer.index,
           " (needs ", layer.estimatedMemory, " MB)"
      # Fallback: assign to node with most total capacity (will overcommit)
      bestNodeIdx = 0
      for i in 1 ..< nodes.len:
        if nodeCapacity[i] > nodeCapacity[bestNodeIdx]:
          bestNodeIdx = i

    # Assign layer to best node
    result[bestNodeIdx].layers.add(layer)
    result[bestNodeIdx].totalMemory += layer.estimatedMemory
    result[bestNodeIdx].totalFlops += layer.estimatedFlops

    let layerName = case layer.layerType:
      of ltEmbedding: "embedding"
      of ltTransformer: "layer " & $layer.index
      of ltNormalization: "norm"
      of ltOutput: "output"
    echo "  ", layerName, " (", layer.estimatedMemory, " MB) -> shard ",
         bestNodeIdx, " (", nodes[bestNodeIdx].id, ")"

  # Calculate load factors for balancing
  let maxFlops = result.mapIt(it.totalFlops).max()
  for i in 0 ..< result.len:
    if maxFlops > 0:
      result[i].loadFactor = float64(result[i].totalFlops) / float64(maxFlops)
    else:
      result[i].loadFactor = 0.0

  # Log plan summary
  echo "\n=== Shard Distribution Plan ==="
  for shard in result:
    echo "Shard ", shard.shardId, " (", shard.nodeId, ", ", shard.nodeTier, "):"
    echo "  Layers: ", shard.layers.mapIt(
      if it.layerType == ltTransformer: $it.index else: $it.layerType
    ).join(", ")
    echo "  Memory: ", shard.totalMemory, " MB / ", nodeCapacity[shard.shardId], " MB"
    echo "  Load factor: ", (shard.loadFactor * 100).int, "%"

proc rebalanceShards*(coordinator: ShardCoordinator,
                      currentShards: seq[ShardPlan],
                      newNode: HiveNode): seq[ShardPlan] =
  ## Rebalance layer distribution when a new node joins
  ##
  ## Strategy: Move layers from most loaded shards to the new node
  ## to improve overall balance

  echo "Rebalancing shards with new node: ", newNode.id

  # Find most overloaded shard
  var shards = currentShards
  shards.sort(proc (a, b: ShardPlan): int = -cmp(a.loadFactor, b.loadFactor))

  # Create new shard for the new node
  let newShardId = shards.len
  var newShard = ShardPlan(
    shardId: newShardId,
    nodeId: newNode.id,
    nodeTier: newNode.capabilities.tier,
    layers: @[],
    totalMemory: 0,
    totalFlops: 0,
    loadFactor: 0.0
  )

  let newNodeCapacity = max(0, newNode.capabilities.memoryFree - 500)
  echo "New node capacity: ", newNodeCapacity, " MB"

  # Migrate layers from overloaded shards
  for i in 0 ..< shards.len:
    if shards[i].loadFactor > 0.7:  # Move from shards >70% loaded
      var j = shards[i].layers.len - 1
      while j >= 0 and newShard.totalMemory < newNodeCapacity:
        let layer = shards[i].layers[j]
        if newShard.totalMemory + layer.estimatedMemory <= newNodeCapacity:
          # Migrate this layer
          echo "  Migrating layer ", layer.index, " from shard ", i, " to new shard"
          newShard.layers.add(layer)
          newShard.totalMemory += layer.estimatedMemory
          newShard.totalFlops += layer.estimatedFlops
          shards[i].layers.delete(j)
          shards[i].totalMemory -= layer.estimatedMemory
          shards[i].totalFlops -= layer.estimatedFlops
        j -= 1

  # Recalculate load factors
  shards.add(newShard)
  let maxFlops = shards.mapIt(it.totalFlops).max()
  for i in 0 ..< shards.len:
    if maxFlops > 0:
      shards[i].loadFactor = float64(shards[i].totalFlops) / float64(maxFlops)

  echo "Rebalancing complete. New load factors:"
  for shard in shards:
    echo "  Shard ", shard.shardId, ": ", (shard.loadFactor * 100).int, "%"

  return shards

# =============================================================================
# Partial Model Loading from GGUF
# =============================================================================

proc loadLayerTensors*(ggufPath: string, layer: LayerInfo,
                       dataOffset: uint64): Table[string, seq[byte]] =
  ## Load only the tensors for a specific layer from GGUF file
  ## Uses tensor offsets for efficient partial loading

  echo "Loading tensors for layer ", layer.index
  result = initTable[string, seq[byte]]()

  var file = open(ggufPath, fmRead)
  defer: file.close()

  # Load each tensor in this layer
  for i, tensorName in layer.tensorNames:
    let offset = layer.tensorOffsets[i]
    let size = layer.tensorSizes[i]

    # Seek to tensor position (data section start + tensor offset)
    file.setFilePos(int64(dataOffset + offset))

    # Read tensor data
    var tensorData = newSeq[byte](int(size))
    discard file.readBytes(tensorData, 0, int(size))

    result[tensorName] = tensorData
    echo "  Loaded: ", tensorName, " (", size div 1024, " KB)"

# =============================================================================
# Constructor
# =============================================================================

proc newShardCoordinator*(topology: ModelTopology): ShardCoordinator =
  ## Create new shard coordinator with model topology
  result = ShardCoordinator(
    topology: topology,
    shards: @[],
    modelFile: loadGGUFFile(topology.modelPath)
  )

# =============================================================================
# Compute-Aware Sharding (FLOP-balanced)
# =============================================================================

proc computeLayerWeight(layer: LayerInfo): float64 =
  ## Weight layer by compute intensity, not just memory
  ## Transformer layers are compute-heavy, embedding/output are memory-bound
  case layer.layerType:
  of ltTransformer:
    # Full weight for transformer blocks (attention + FFN)
    float64(layer.estimatedFlops)
  of ltEmbedding:
    # Embedding is mostly memory lookup, ~10% compute weight
    float64(layer.estimatedFlops) * 0.1
  of ltOutput:
    # Output projection is a single matmul, ~50% weight
    float64(layer.estimatedFlops) * 0.5
  of ltNormalization:
    # Normalization is very cheap
    float64(layer.estimatedFlops) * 0.05

proc estimateNodeComputePower(node: HiveNode): float64 =
  ## Estimate relative compute power of a node
  ## Based on tier, CPU cores, and GPU presence
  let basePower = case node.capabilities.tier:
    of tierCloud: 100.0      # Cloud instances are fastest
    of tierEdge: 50.0        # Edge servers moderate
    of tierDevice: 20.0      # Laptops/phones
    of tierWearable: 5.0     # IoT devices

  # Adjust for CPU cores (diminishing returns)
  let cpuFactor = 1.0 + (float64(node.capabilities.cpuCores) - 1) * 0.3

  # GPU bonus (10x for GPU-accelerated inference)
  let gpuFactor = if "gpu" in node.capabilities.capabilities: 10.0 else: 1.0

  basePower * cpuFactor * gpuFactor

proc createShardPlanBalanced*(coordinator: ShardCoordinator,
                              availableNodes: seq[HiveNode],
                              hints: PlacementHint = emptyPlacementHint()): seq[ShardPlan] =
  ## Compute-aware layer distribution that balances by FLOPs
  ##
  ## Algorithm:
  ## 1. Compute layer weights based on FLOP intensity (not memory)
  ## 2. Estimate relative compute power of each node
  ## 3. Target equal FLOP-weighted load per unit of compute power
  ## 4. Use bin-packing with load balancing to assign layers
  ##
  ## Benefits:
  ## - All shards finish at roughly the same time
  ## - Faster nodes get more layers
  ## - Better GPU utilization

  echo "Creating FLOP-balanced shard plan for ", availableNodes.len, " nodes"

  let topology = coordinator.topology
  var nodes = availableNodes

  # Sort by estimated compute power (highest first)
  nodes.sort(proc (a, b: HiveNode): int =
    -cmp(estimateNodeComputePower(a), estimateNodeComputePower(b))
  )

  echo "Node ordering (by compute power):"
  for node in nodes:
    let power = estimateNodeComputePower(node)
    echo "  ", node.id, " - power=", power.int, ", tier=", node.capabilities.tier,
         ", mem=", node.capabilities.memoryFree, " MB"

  # Calculate layer weights (compute intensity)
  var layerWeights: seq[float64] = @[]
  var totalWeight = 0.0
  for layer in topology.layers:
    let weight = computeLayerWeight(layer)
    layerWeights.add(weight)
    totalWeight += weight

  # Calculate compute power shares
  var nodePowers: seq[float64] = @[]
  var totalPower = 0.0
  for node in nodes:
    let power = estimateNodeComputePower(node)
    nodePowers.add(power)
    totalPower += power

  # Target FLOP budget per node (proportional to compute power)
  var targetBudgets: seq[float64] = @[]
  for power in nodePowers:
    targetBudgets.add((power / totalPower) * totalWeight)

  echo "\nTarget FLOP budgets:"
  for i, budget in targetBudgets:
    echo "  ", nodes[i].id, ": ", (budget / 1e12).int, " TFLOPs (",
         ((budget / totalWeight) * 100).int, "%)"

  # Calculate memory constraints
  var nodeCapacity: seq[int] = @[]
  for node in nodes:
    let available = max(0, node.capabilities.memoryFree - 500)
    nodeCapacity.add(available)

  # Initialize shard plans with tracking
  result = @[]
  var currentLoad: seq[float64] = @[]
  for i, node in nodes:
    result.add(ShardPlan(
      shardId: i,
      nodeId: node.id,
      nodeTier: node.capabilities.tier,
      layers: @[],
      totalMemory: 0,
      totalFlops: 0,
      loadFactor: 0.0
    ))
    currentLoad.add(0.0)

  # Assign layers using FLOP-aware bin-packing
  # Strategy: For each layer, find node that:
  # 1. Has enough memory
  # 2. Is furthest below its target FLOP budget
  echo "\nAssigning layers (FLOP-balanced):"

  for layerIdx, layer in topology.layers:
    let layerWeight = layerWeights[layerIdx]
    var bestNodeIdx = -1
    var bestDeficit = -1e100  # How far below target budget

    for i in 0 ..< nodes.len:
      # Check memory constraint
      let memRemaining = nodeCapacity[i] - result[i].totalMemory
      if memRemaining < layer.estimatedMemory:
        continue

      # Calculate how far below target this node is
      let deficit = targetBudgets[i] - currentLoad[i]
      if deficit > bestDeficit:
        bestNodeIdx = i
        bestDeficit = deficit

    if bestNodeIdx < 0:
      # No node has capacity - fall back to node with most memory
      echo "WARNING: Memory-constrained assignment for layer ", layer.index
      bestNodeIdx = 0
      for i in 1 ..< nodes.len:
        let memRemaining = nodeCapacity[i] - result[i].totalMemory
        let bestRemaining = nodeCapacity[bestNodeIdx] - result[bestNodeIdx].totalMemory
        if memRemaining > bestRemaining:
          bestNodeIdx = i

    # Assign layer
    result[bestNodeIdx].layers.add(layer)
    result[bestNodeIdx].totalMemory += layer.estimatedMemory
    result[bestNodeIdx].totalFlops += layer.estimatedFlops
    currentLoad[bestNodeIdx] += layerWeight

    let layerName = case layer.layerType:
      of ltEmbedding: "embedding"
      of ltTransformer: "layer " & $layer.index
      of ltNormalization: "norm"
      of ltOutput: "output"

    let usage = (currentLoad[bestNodeIdx] / targetBudgets[bestNodeIdx] * 100).int
    echo "  ", layerName, " (weight=", (layerWeight / 1e9).int, " GFLOPs) -> shard ",
         bestNodeIdx, " (", usage, "% of budget)"

  # Calculate final load factors (relative to target)
  for i in 0 ..< result.len:
    if targetBudgets[i] > 0:
      result[i].loadFactor = currentLoad[i] / targetBudgets[i]
    else:
      result[i].loadFactor = 0.0

  # Log plan summary with balance metrics
  echo "\n=== FLOP-Balanced Shard Plan ==="
  var loadFactors: seq[float64] = @[]
  for shard in result:
    echo "Shard ", shard.shardId, " (", shard.nodeId, ", ", shard.nodeTier, "):"
    echo "  Layers: ", shard.layers.mapIt(
      if it.layerType == ltTransformer: $it.index else: $it.layerType
    ).join(", ")
    echo "  Memory: ", shard.totalMemory, " MB / ", nodeCapacity[shard.shardId], " MB"
    echo "  Compute: ", (float64(shard.totalFlops) / 1e12), " TFLOPs"
    echo "  Budget utilization: ", (shard.loadFactor * 100).int, "%"
    loadFactors.add(shard.loadFactor)

  # Report balance quality
  if loadFactors.len > 1:
    let minLoad = loadFactors.min()
    let maxLoad = loadFactors.max()
    let imbalance = if maxLoad > 0: (maxLoad - minLoad) / maxLoad else: 0.0
    echo "\nBalance quality:"
    echo "  Min utilization: ", (minLoad * 100).int, "%"
    echo "  Max utilization: ", (maxLoad * 100).int, "%"
    echo "  Imbalance: ", (imbalance * 100).int, "% (lower is better)"
    if imbalance > 0.3:
      echo "  WARNING: High imbalance detected, consider adding more nodes"

# =============================================================================
# Auto Strategy Selection
# =============================================================================

type
  ShardingStrategy* = enum
    ssMemoryFirst    ## Original: fill nodes by available memory
    ssComputeAware   ## Balance by compute (FLOPs)
    ssAuto           ## Automatically choose based on node heterogeneity

proc createShardPlanAuto*(coordinator: ShardCoordinator,
                          availableNodes: seq[HiveNode],
                          strategy: ShardingStrategy = ssAuto,
                          hints: PlacementHint = emptyPlacementHint()): seq[ShardPlan] =
  ## Create shard plan with automatic strategy selection
  ##
  ## - ssMemoryFirst: Use original greedy memory-based assignment
  ## - ssComputeAware: Use FLOP-balanced assignment
  ## - ssAuto: Choose based on node heterogeneity
  ##   - If nodes have similar compute power (< 2x difference): use memory-first
  ##   - If nodes are heterogeneous (GPUs, mixed tiers): use compute-aware

  case strategy:
  of ssMemoryFirst:
    return coordinator.createShardPlan(availableNodes, hints)

  of ssComputeAware:
    return coordinator.createShardPlanBalanced(availableNodes, hints)

  of ssAuto:
    # Detect heterogeneity
    if availableNodes.len <= 1:
      return coordinator.createShardPlan(availableNodes, hints)

    var powers: seq[float64] = @[]
    for node in availableNodes:
      powers.add(estimateNodeComputePower(node))

    let minPower = powers.min()
    let maxPower = powers.max()
    let heterogeneity = if minPower > 0: maxPower / minPower else: 1.0

    echo "Node heterogeneity ratio: ", heterogeneity.int, "x"

    if heterogeneity > 2.0:
      # Heterogeneous cluster - use compute-aware balancing
      echo "Using FLOP-balanced sharding for heterogeneous cluster"
      return coordinator.createShardPlanBalanced(availableNodes, hints)
    else:
      # Homogeneous cluster - memory-first is sufficient
      echo "Using memory-first sharding for homogeneous cluster"
      return coordinator.createShardPlan(availableNodes, hints)
