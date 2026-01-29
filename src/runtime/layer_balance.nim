## Layer-Level Load Balancing for Distributed Models
##
## Dynamically rebalances layer assignments based on:
## - Node resource utilization
## - Network latency between shards
## - Inference throughput metrics

import std/[tables, times, algorithm, asyncdispatch, options, sequtils]
import model_shard, distribute, resources

export model_shard, distribute

# =============================================================================
# Types
# =============================================================================

type
  LoadMetrics* = object
    nodeId*: string
    shardId*: int
    layerIndices*: seq[int]
    avgLatencyMs*: float64         ## Average layer execution time
    cpuUsage*: float64             ## Current CPU %
    memoryUsage*: int              ## Current RAM MB
    throughputTps*: float64        ## Tokens per second
    lastUpdated*: float64

  BalanceStrategy* = enum
    bsMinLatency                   ## Minimize total pipeline latency
    bsMaxThroughput                ## Maximize tokens/sec
    bsBalancedCPU                  ## Balance CPU across nodes
    bsMinCost                      ## Minimize cloud compute cost

  LayerBalancer* = ref object
    coordinator*: ShardCoordinator
    metrics*: Table[int, LoadMetrics]  ## Shard ID -> metrics
    strategy*: BalanceStrategy
    rebalanceThreshold*: float64   ## Trigger rebalance when imbalance > this
    lastRebalance*: float64
    cooldownPeriod*: float64       ## Seconds between rebalances (default 60)
    enabled*: bool

# =============================================================================
# Metrics Collection
# =============================================================================

proc collectShardMetrics*(balancer: LayerBalancer,
                          shardId: int): LoadMetrics =
  ## Collect current metrics for a shard

  let shard = balancer.coordinator.shards[shardId]

  # Find node in registry
  var nodeOpt: Option[HiveNode] = none(HiveNode)
  for id, node in registry.nodes:
    if id == shard.nodeId:
      nodeOpt = some(node)
      break

  if nodeOpt.isNone:
    echo "WARNING: Node ", shard.nodeId, " not found in registry"
    return LoadMetrics(
      nodeId: shard.nodeId,
      shardId: shardId,
      layerIndices: shard.layers.mapIt(it.index),
      lastUpdated: epochTime()
    )

  let node = nodeOpt.get

  result = LoadMetrics(
    nodeId: shard.nodeId,
    shardId: shardId,
    layerIndices: shard.layers.mapIt(it.index),
    cpuUsage: node.capabilities.cpuUsage,
    memoryUsage: node.capabilities.memoryTotal - node.capabilities.memoryFree,
    lastUpdated: epochTime()
  )

  # Calculate average latency from layer FLOPs and node capabilities
  result.avgLatencyMs = estimateLayerLatency(shard, node)
  result.throughputTps = if result.avgLatencyMs > 0:
    1000.0 / result.avgLatencyMs
  else:
    0.0

  echo "Collected metrics for shard ", shardId, ":"
  echo "  CPU: ", (result.cpuUsage * 100).int, "%"
  echo "  Memory: ", result.memoryUsage, " MB"
  echo "  Latency: ", result.avgLatencyMs.int, " ms"
  echo "  Throughput: ", result.throughputTps, " tokens/sec"

proc estimateLayerLatency(shard: ShardPlan, node: HiveNode): float64 =
  ## Estimate latency for executing layers in this shard
  ## Based on FLOPs and node capabilities

  # Simple model: latency = FLOPs / (cores * giga_ops_per_core)
  # Assume 1 GFLOP/s per core
  let gflopsPerCore = 1.0
  let totalGflops = float64(node.capabilities.cpuCores) * gflopsPerCore

  if totalGflops > 0:
    result = float64(shard.totalFlops) / (totalGflops * 1e9) * 1000  # Convert to ms
  else:
    result = float64(shard.totalFlops) / 1e9  # Assume 1 GFLOP/s

  # Adjust for CPU usage (higher usage = slower)
  if node.capabilities.cpuUsage > 0:
    result = result / (1.0 - node.capabilities.cpuUsage + 0.1)  # Avoid div by zero

# =============================================================================
# Imbalance Detection
# =============================================================================

proc calculateImbalance*(balancer: LayerBalancer): float64 =
  ## Calculate load imbalance across shards
  ## Returns: 0.0 = perfectly balanced, 1.0 = maximally imbalanced

  if balancer.metrics.len < 2:
    return 0.0

  var latencies: seq[float64] = @[]
  for metrics in balancer.metrics.values:
    latencies.add(metrics.avgLatencyMs)

  if latencies.len == 0:
    return 0.0

  let maxLatency = latencies.max()
  let minLatency = latencies.min()

  if maxLatency == 0.0:
    return 0.0

  # Imbalance = (max - min) / max
  result = (maxLatency - minLatency) / maxLatency

  echo "Load imbalance: ", (result * 100).int, "% (max: ", maxLatency.int,
       " ms, min: ", minLatency.int, " ms)"

proc shouldRebalance*(balancer: LayerBalancer): bool =
  ## Decide if rebalancing is needed

  if not balancer.enabled:
    return false

  let now = epochTime()
  let timeSinceRebalance = now - balancer.lastRebalance

  # Don't rebalance too frequently (cooldown period)
  if timeSinceRebalance < balancer.cooldownPeriod:
    echo "Rebalance cooldown: ", (balancer.cooldownPeriod - timeSinceRebalance).int, " sec remaining"
    return false

  # Check imbalance threshold
  let imbalance = balancer.calculateImbalance()

  return imbalance > balancer.rebalanceThreshold

# =============================================================================
# Rebalancing Algorithms
# =============================================================================

proc rebalanceByLatency*(balancer: LayerBalancer): seq[ShardPlan] =
  ## Rebalance to minimize total pipeline latency
  ##
  ## Strategy:
  ## 1. Find bottleneck shard (highest latency)
  ## 2. Move layers from bottleneck to fastest shard
  ## 3. Repeat until balanced

  echo "\n=== Rebalancing by Latency ==="

  var shards = balancer.coordinator.shards
  var metrics = balancer.metrics

  # Find bottleneck
  var maxLatency = 0.0
  var bottleneckIdx = -1
  for shardId, m in metrics:
    if m.avgLatencyMs > maxLatency:
      maxLatency = m.avgLatencyMs
      bottleneckIdx = shardId

  if bottleneckIdx < 0 or shards[bottleneckIdx].layers.len <= 1:
    echo "No rebalancing needed (bottleneck has only 1 layer)"
    return shards

  echo "Bottleneck: Shard ", bottleneckIdx, " (", maxLatency.int, " ms)"

  # Find fastest shard with capacity
  var minLatency = maxLatency
  var targetIdx = -1

  for shardId, m in metrics:
    if shardId != bottleneckIdx and m.avgLatencyMs < minLatency:
      # Check if node has capacity (>500MB free)
      var nodeOpt: Option[HiveNode] = none(HiveNode)
      for id, node in registry.nodes:
        if id == shards[shardId].nodeId:
          nodeOpt = some(node)
          break

      if nodeOpt.isSome and nodeOpt.get.capabilities.memoryFree > 500:
        minLatency = m.avgLatencyMs
        targetIdx = shardId

  if targetIdx < 0:
    echo "No target shard with capacity found"
    return shards

  echo "Target: Shard ", targetIdx, " (", minLatency.int, " ms)"

  # Move one layer from bottleneck to target
  if shards[bottleneckIdx].layers.len > 1:
    # Move last layer (typically has fewer dependencies)
    let layer = shards[bottleneckIdx].layers[^1]
    shards[bottleneckIdx].layers.delete(shards[bottleneckIdx].layers.len - 1)
    shards[targetIdx].layers.add(layer)

    # Update shard statistics
    shards[bottleneckIdx].totalMemory -= layer.estimatedMemory
    shards[bottleneckIdx].totalFlops -= layer.estimatedFlops
    shards[targetIdx].totalMemory += layer.estimatedMemory
    shards[targetIdx].totalFlops += layer.estimatedFlops

    let layerName = if layer.layerType == ltTransformer:
      "Layer " & $layer.index
    else:
      $layer.layerType

    echo "Moved ", layerName, " from shard ", bottleneckIdx, " to shard ", targetIdx
    echo "  Memory delta: -", layer.estimatedMemory, " MB / +", layer.estimatedMemory, " MB"

  # Recalculate load factors
  let maxFlops = shards.mapIt(it.totalFlops).max()
  for i in 0 ..< shards.len:
    if maxFlops > 0:
      shards[i].loadFactor = float64(shards[i].totalFlops) / float64(maxFlops)

  echo "Rebalancing complete"
  for shard in shards:
    echo "  Shard ", shard.shardId, ": ", (shard.loadFactor * 100).int,
         "% load, ", shard.layers.len, " layers"

  return shards

proc rebalanceByThroughput*(balancer: LayerBalancer): seq[ShardPlan] =
  ## Rebalance to maximize overall throughput
  ## Similar to latency but considers batch processing capacity

  echo "\n=== Rebalancing by Throughput ==="

  # Find shard with lowest throughput
  var minThroughput = 1e9
  var bottleneckIdx = -1
  for shardId, m in balancer.metrics:
    if m.throughputTps < minThroughput and m.throughputTps > 0:
      minThroughput = m.throughputTps
      bottleneckIdx = shardId

  if bottleneckIdx < 0:
    echo "No rebalancing needed"
    return balancer.coordinator.shards

  echo "Bottleneck: Shard ", bottleneckIdx, " (", minThroughput, " tps)"

  # Use latency-based rebalancing for now
  # In production, would consider batch size and parallel processing
  return balancer.rebalanceByLatency()

proc rebalanceByCPU*(balancer: LayerBalancer): seq[ShardPlan] =
  ## Rebalance to balance CPU usage across nodes

  echo "\n=== Rebalancing by CPU Usage ==="

  var shards = balancer.coordinator.shards
  var metrics = balancer.metrics

  # Find shard on most overloaded node
  var maxCPU = 0.0
  var bottleneckIdx = -1
  for shardId, m in metrics:
    if m.cpuUsage > maxCPU:
      maxCPU = m.cpuUsage
      bottleneckIdx = shardId

  if bottleneckIdx < 0 or maxCPU < 0.7:  # Only rebalance if CPU > 70%
    echo "No rebalancing needed (max CPU: ", (maxCPU * 100).int, "%)"
    return shards

  echo "Bottleneck: Shard ", bottleneckIdx, " (CPU: ", (maxCPU * 100).int, "%)"

  # Find shard with lowest CPU usage
  var minCPU = maxCPU
  var targetIdx = -1
  for shardId, m in metrics:
    if shardId != bottleneckIdx and m.cpuUsage < minCPU:
      minCPU = m.cpuUsage
      targetIdx = shardId

  if targetIdx < 0:
    echo "No target shard found"
    return shards

  echo "Target: Shard ", targetIdx, " (CPU: ", (minCPU * 100).int, "%)"

  # Move one layer
  if shards[bottleneckIdx].layers.len > 1:
    let layer = shards[bottleneckIdx].layers[^1]
    shards[bottleneckIdx].layers.delete(shards[bottleneckIdx].layers.len - 1)
    shards[targetIdx].layers.add(layer)

    shards[bottleneckIdx].totalMemory -= layer.estimatedMemory
    shards[bottleneckIdx].totalFlops -= layer.estimatedFlops
    shards[targetIdx].totalMemory += layer.estimatedMemory
    shards[targetIdx].totalFlops += layer.estimatedFlops

    echo "Moved layer ", layer.index, " from shard ", bottleneckIdx, " to shard ", targetIdx

  return shards

# =============================================================================
# Rebalancing Loop
# =============================================================================

proc runRebalanceLoop*(balancer: LayerBalancer) {.async.} =
  ## Continuous rebalancing loop
  ## Checks metrics every 30 seconds and rebalances if needed

  echo "Starting rebalance loop (check interval: 30s)"

  while balancer.enabled:
    await sleepAsync(30000)  # Check every 30 seconds

    echo "\n=== Rebalance Check ==="

    # Collect metrics from all shards
    for shardId in 0 ..< balancer.coordinator.shards.len:
      try:
        let metrics = balancer.collectShardMetrics(shardId)
        balancer.metrics[shardId] = metrics
      except:
        echo "ERROR: Failed to collect metrics for shard ", shardId

    # Check if rebalancing needed
    if balancer.shouldRebalance():
      echo "Triggering rebalance (strategy: ", balancer.strategy, ")"

      let newShards = case balancer.strategy:
        of bsMinLatency: balancer.rebalanceByLatency()
        of bsMaxThroughput: balancer.rebalanceByThroughput()
        of bsBalancedCPU: balancer.rebalanceByCPU()
        of bsMinCost:
          # For cost optimization, prefer lower-tier nodes
          # This is a simplified version
          balancer.rebalanceByLatency()

      # Apply new shard plan
      balancer.coordinator.shards = newShards
      balancer.lastRebalance = epochTime()

      echo "Rebalance applied successfully"
    else:
      echo "No rebalancing needed"

proc startBalancer*(balancer: LayerBalancer) =
  ## Start the load balancer loop
  balancer.enabled = true
  asyncCheck balancer.runRebalanceLoop()
  echo "Layer balancer started"

proc stopBalancer*(balancer: LayerBalancer) =
  ## Stop the load balancer loop
  balancer.enabled = false
  echo "Layer balancer stopped"

# =============================================================================
# Manual Rebalancing
# =============================================================================

proc triggerRebalance*(balancer: LayerBalancer) =
  ## Manually trigger a rebalance (ignores cooldown)

  echo "\n=== Manual Rebalance Triggered ==="

  # Collect current metrics
  for shardId in 0 ..< balancer.coordinator.shards.len:
    let metrics = balancer.collectShardMetrics(shardId)
    balancer.metrics[shardId] = metrics

  # Apply rebalancing
  let newShards = case balancer.strategy:
    of bsMinLatency: balancer.rebalanceByLatency()
    of bsMaxThroughput: balancer.rebalanceByThroughput()
    of bsBalancedCPU: balancer.rebalanceByCPU()
    of bsMinCost: balancer.rebalanceByLatency()

  balancer.coordinator.shards = newShards
  balancer.lastRebalance = epochTime()

  echo "Manual rebalance complete"

# =============================================================================
# Statistics
# =============================================================================

proc getBalancerStats*(balancer: LayerBalancer): JsonNode =
  ## Get current balancer statistics
  var stats = %*{
    "enabled": balancer.enabled,
    "strategy": $balancer.strategy,
    "rebalanceThreshold": balancer.rebalanceThreshold,
    "lastRebalance": balancer.lastRebalance,
    "cooldownPeriod": balancer.cooldownPeriod,
    "shards": []
  }

  for shardId, metrics in balancer.metrics:
    stats["shards"].add(%*{
      "shardId": metrics.shardId,
      "nodeId": metrics.nodeId,
      "layers": metrics.layerIndices,
      "avgLatencyMs": metrics.avgLatencyMs,
      "cpuUsage": metrics.cpuUsage,
      "memoryUsage": metrics.memoryUsage,
      "throughputTps": metrics.throughputTps,
      "lastUpdated": metrics.lastUpdated
    })

  return stats

# =============================================================================
# Constructor
# =============================================================================

proc newLayerBalancer*(coordinator: ShardCoordinator,
                       strategy: BalanceStrategy = bsMinLatency,
                       rebalanceThreshold: float64 = 0.3,
                       cooldownPeriod: float64 = 60.0): LayerBalancer =
  ## Create new layer balancer
  ##
  ## Args:
  ##   coordinator: Shard coordinator managing the model shards
  ##   strategy: Balancing strategy to use
  ##   rebalanceThreshold: Trigger rebalance when imbalance > this (0.0-1.0)
  ##   cooldownPeriod: Seconds to wait between rebalances

  result = LayerBalancer(
    coordinator: coordinator,
    metrics: initTable[int, LoadMetrics](),
    strategy: strategy,
    rebalanceThreshold: rebalanceThreshold,
    lastRebalance: epochTime(),
    cooldownPeriod: cooldownPeriod,
    enabled: false
  )

  echo "Created layer balancer:"
  echo "  Strategy: ", strategy
  echo "  Rebalance threshold: ", (rebalanceThreshold * 100).int, "%"
  echo "  Cooldown period: ", cooldownPeriod.int, " seconds"
