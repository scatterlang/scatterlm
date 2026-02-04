## Unit tests for model_shard_loader module
## Tests: ShardType, ModelShardConfig, TransformerConfig, utility functions

import unittest
import std/[json]
import ../src/runtime/model_shard_loader

suite "ShardType":

  test "ShardType enum values":
    check stEmbedding != stLayers
    check stLayers != stOutput
    check stOutput != stComplete
    check stComplete != stEmbedding

  test "ShardType string conversion":
    check $stEmbedding == "stEmbedding"
    check $stLayers == "stLayers"
    check $stOutput == "stOutput"
    check $stComplete == "stComplete"

suite "ModelShardConfig":

  test "ModelShardConfig creation":
    let config = ModelShardConfig(
      startLayer: 0,
      endLayer: 10,
      hasEmbedding: true,
      hasOutput: false,
      shardType: stEmbedding
    )
    check config.startLayer == 0
    check config.endLayer == 10
    check config.hasEmbedding == true
    check config.hasOutput == false
    check config.shardType == stEmbedding

  test "ModelShardConfig for middle shard":
    let config = ModelShardConfig(
      startLayer: 10,
      endLayer: 20,
      hasEmbedding: false,
      hasOutput: false,
      shardType: stLayers
    )
    check config.startLayer == 10
    check config.endLayer == 20
    check config.hasEmbedding == false
    check config.hasOutput == false
    check config.shardType == stLayers

  test "ModelShardConfig for last shard":
    let config = ModelShardConfig(
      startLayer: 20,
      endLayer: 32,
      hasEmbedding: false,
      hasOutput: true,
      shardType: stOutput
    )
    check config.hasOutput == true
    check config.shardType == stOutput

  test "ModelShardConfig for complete model":
    let config = ModelShardConfig(
      startLayer: 0,
      endLayer: 32,
      hasEmbedding: true,
      hasOutput: true,
      shardType: stComplete
    )
    check config.hasEmbedding == true
    check config.hasOutput == true
    check config.shardType == stComplete

suite "TransformerConfig":

  test "TransformerConfig creation":
    let config = TransformerConfig(
      nLayers: 32,
      nHeads: 32,
      nHeadKV: 8,
      embedDim: 4096,
      ffnDim: 11008,
      vocabSize: 32000,
      maxSeqLen: 4096,
      normEps: 1e-5,
      ropeFreqBase: 10000.0
    )
    check config.nLayers == 32
    check config.nHeads == 32
    check config.nHeadKV == 8
    check config.embedDim == 4096
    check config.ffnDim == 11008
    check config.vocabSize == 32000
    check config.maxSeqLen == 4096

  test "TransformerConfig TinyLlama-like":
    let config = TransformerConfig(
      nLayers: 22,
      nHeads: 32,
      nHeadKV: 4,
      embedDim: 2048,
      ffnDim: 5632,
      vocabSize: 32000,
      maxSeqLen: 2048,
      normEps: 1e-5,
      ropeFreqBase: 10000.0
    )
    check config.nLayers == 22
    check config.embedDim == 2048

  test "TransformerConfig Mistral-like":
    let config = TransformerConfig(
      nLayers: 32,
      nHeads: 32,
      nHeadKV: 8,  # GQA
      embedDim: 4096,
      ffnDim: 14336,
      vocabSize: 32000,
      maxSeqLen: 32768,
      normEps: 1e-5,
      ropeFreqBase: 10000.0
    )
    check config.nHeadKV == 8
    check config.ffnDim == 14336

suite "LayerMemoryInfo":

  test "LayerMemoryInfo creation":
    let info = LayerMemoryInfo(
      layerIdx: 5,
      attnNormBytes: 8192,
      wqBytes: 67108864,
      wkBytes: 16777216,
      wvBytes: 16777216,
      woBytes: 67108864,
      ffnNormBytes: 8192,
      wGateBytes: 180355072,
      wUpBytes: 180355072,
      wDownBytes: 180355072,
      totalBytes: 708853760
    )
    check info.layerIdx == 5
    check info.totalBytes == 708853760'u64

  test "LayerMemoryInfo default values":
    let info = LayerMemoryInfo()
    check info.layerIdx == 0
    check info.totalBytes == 0

suite "AttentionWeights":

  test "AttentionWeights creation":
    let attn = AttentionWeights(
      wq: @[1.0'f32, 2.0, 3.0],
      wk: @[4.0'f32, 5.0, 6.0],
      wv: @[7.0'f32, 8.0, 9.0],
      wo: @[10.0'f32, 11.0, 12.0]
    )
    check attn.wq.len == 3
    check attn.wk.len == 3
    check attn.wv.len == 3
    check attn.wo.len == 3

  test "AttentionWeights empty":
    let attn = AttentionWeights()
    check attn.wq.len == 0
    check attn.wk.len == 0

suite "FFNWeights":

  test "FFNWeights creation":
    let ffn = FFNWeights(
      wGate: @[1.0'f32, 2.0],
      wUp: @[3.0'f32, 4.0],
      wDown: @[5.0'f32, 6.0]
    )
    check ffn.wGate.len == 2
    check ffn.wUp.len == 2
    check ffn.wDown.len == 2

  test "FFNWeights empty":
    let ffn = FFNWeights()
    check ffn.wGate.len == 0

suite "TransformerLayer":

  test "TransformerLayer creation":
    let layer = TransformerLayer(
      attnNorm: @[1.0'f32, 1.0, 1.0],
      attn: AttentionWeights(
        wq: @[0.1'f32],
        wk: @[0.2'f32],
        wv: @[0.3'f32],
        wo: @[0.4'f32]
      ),
      ffnNorm: @[1.0'f32, 1.0, 1.0],
      ffn: FFNWeights(
        wGate: @[0.5'f32],
        wUp: @[0.6'f32],
        wDown: @[0.7'f32]
      )
    )
    check layer.attnNorm.len == 3
    check layer.attn.wq.len == 1
    check layer.ffnNorm.len == 3
    check layer.ffn.wGate.len == 1

suite "LLMModelShard":

  test "LLMModelShard structure":
    let shard = LLMModelShard(
      config: TransformerConfig(
        nLayers: 22,
        embedDim: 2048,
        vocabSize: 32000
      ),
      shardConfig: ModelShardConfig(
        startLayer: 0,
        endLayer: 8,
        hasEmbedding: true,
        hasOutput: false,
        shardType: stEmbedding
      ),
      embeddings: @[1.0'f32, 2.0, 3.0],
      layers: @[],
      outputNorm: @[],
      outputWeights: @[],
      filePath: "/path/to/model.gguf"
    )
    check shard.config.nLayers == 22
    check shard.shardConfig.hasEmbedding == true
    check shard.embeddings.len == 3
    check shard.filePath == "/path/to/model.gguf"

  test "LLMModelShard with layers":
    var shard = LLMModelShard()
    shard.layers = @[
      TransformerLayer(attnNorm: @[1.0'f32]),
      TransformerLayer(attnNorm: @[2.0'f32]),
      TransformerLayer(attnNorm: @[3.0'f32])
    ]
    check shard.layers.len == 3
    check shard.layers[0].attnNorm[0] == 1.0'f32

suite "ShardPlan":

  test "ShardPlan creation":
    let plan = ShardPlan(
      nodeId: 0,
      startLayer: 0,
      endLayer: 8,
      hasEmbedding: true,
      hasOutput: false,
      estimatedMemory: 1073741824  # 1GB
    )
    check plan.nodeId == 0
    check plan.startLayer == 0
    check plan.endLayer == 8
    check plan.hasEmbedding == true
    check plan.hasOutput == false
    check plan.estimatedMemory == 1073741824'u64

  test "ShardPlan for multiple nodes":
    var plans: seq[ShardPlan] = @[]

    # Node 0: embedding + first layers
    plans.add(ShardPlan(
      nodeId: 0,
      startLayer: 0,
      endLayer: 8,
      hasEmbedding: true,
      hasOutput: false,
      estimatedMemory: 2000000000
    ))

    # Node 1: middle layers
    plans.add(ShardPlan(
      nodeId: 1,
      startLayer: 8,
      endLayer: 16,
      hasEmbedding: false,
      hasOutput: false,
      estimatedMemory: 1500000000
    ))

    # Node 2: last layers + output
    plans.add(ShardPlan(
      nodeId: 2,
      startLayer: 16,
      endLayer: 22,
      hasEmbedding: false,
      hasOutput: true,
      estimatedMemory: 1800000000
    ))

    check plans.len == 3
    check plans[0].hasEmbedding == true
    check plans[1].hasEmbedding == false
    check plans[1].hasOutput == false
    check plans[2].hasOutput == true

suite "Utility Functions":

  test "isFirstShard":
    let shard = LLMModelShard(
      shardConfig: ModelShardConfig(hasEmbedding: true, hasOutput: false)
    )
    check isFirstShard(shard) == true

  test "isLastShard":
    let shard = LLMModelShard(
      shardConfig: ModelShardConfig(hasEmbedding: false, hasOutput: true)
    )
    check isLastShard(shard) == true

  test "getLayerRange":
    let shard = LLMModelShard(
      shardConfig: ModelShardConfig(startLayer: 5, endLayer: 15)
    )
    let (start, stop) = getLayerRange(shard)
    check start == 5
    check stop == 15

  test "getShardInfo returns JSON":
    let shard = LLMModelShard(
      config: TransformerConfig(embedDim: 2048, vocabSize: 32000),
      shardConfig: ModelShardConfig(
        startLayer: 0,
        endLayer: 10,
        hasEmbedding: true,
        hasOutput: false,
        shardType: stEmbedding
      ),
      layers: @[TransformerLayer(), TransformerLayer()]
    )
    let info = getShardInfo(shard)
    check info["startLayer"].getInt() == 0
    check info["endLayer"].getInt() == 10
    check info["hasEmbedding"].getBool() == true
    check info["hasOutput"].getBool() == false
    check info["nLayers"].getInt() == 2
    check info["embedDim"].getInt() == 2048
    check info["vocabSize"].getInt() == 32000

when isMainModule:
  echo "Running model_shard_loader tests..."
