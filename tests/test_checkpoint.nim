## Unit tests for checkpoint module
## Tests: GenerationState, Checkpoint serialization, CheckpointManager

import unittest
import std/[json, times, os, options, strutils]
import ../src/runtime/checkpoint

suite "GenerationState":

  test "newGenerationState creates state":
    let state = newGenerationState("sess-123", @[1, 2, 3, 4, 5])
    check state.sessionId == "sess-123"
    check state.promptTokens == @[1, 2, 3, 4, 5]
    check state.generatedTokens.len == 0
    check state.currentPosition == 5

  test "newGenerationState with custom params":
    let state = newGenerationState(
      "sess",
      @[1, 2],
      temperature = 0.7,
      topK = 50,
      topP = 0.95,
      seed = 12345
    )
    check state.temperature == 0.7'f32
    check state.topK == 50
    check state.topP == 0.95'f32
    check state.seed == 12345

  test "addGeneratedToken":
    var state = newGenerationState("sess", @[1, 2, 3])
    state.addGeneratedToken(100)
    state.addGeneratedToken(101)
    check state.generatedTokens == @[100, 101]
    check state.currentPosition == 5

  test "GenerationState toJson":
    let state = newGenerationState("sess-json", @[1, 2])
    let json = state.toJson()
    check json["sessionId"].getStr() == "sess-json"
    check json["promptTokens"].len == 2
    check json["currentPosition"].getInt() == 2

  test "parseGenerationState roundtrip":
    var original = newGenerationState("sess-rt", @[10, 20, 30])
    original.addGeneratedToken(100)
    let json = original.toJson()
    let parsed = parseGenerationState(json)
    check parsed.sessionId == original.sessionId
    check parsed.promptTokens == original.promptTokens
    check parsed.generatedTokens == original.generatedTokens
    check parsed.currentPosition == original.currentPosition

suite "NodeCheckpoint":

  test "NodeCheckpoint toJson":
    let node = NodeCheckpoint(
      nodeId: "node-0",
      layerStart: 0,
      layerEnd: 10,
      kvCacheData: @[1'u8, 2, 3, 4],
      kvCachePositions: 5
    )
    let json = node.toJson()
    check json["nodeId"].getStr() == "node-0"
    check json["layerStart"].getInt() == 0
    check json["layerEnd"].getInt() == 10
    check json["kvCachePositions"].getInt() == 5
    check json.hasKey("kvCacheData")  # base64 encoded

  test "parseNodeCheckpoint roundtrip":
    let original = NodeCheckpoint(
      nodeId: "node-test",
      layerStart: 5,
      layerEnd: 15,
      kvCacheData: @[10'u8, 20, 30, 40, 50],
      kvCachePositions: 100
    )
    let json = original.toJson()
    let parsed = parseNodeCheckpoint(json)
    check parsed.nodeId == original.nodeId
    check parsed.layerStart == original.layerStart
    check parsed.layerEnd == original.layerEnd
    check parsed.kvCacheData == original.kvCacheData
    check parsed.kvCachePositions == original.kvCachePositions

suite "Checkpoint":

  test "createCheckpoint":
    let state = newGenerationState("sess", @[1, 2, 3])
    let ckpt = createCheckpoint("sess", state)
    check ckpt.version == cvV1
    check ckpt.checkpointType == ctFull
    check ckpt.sessionId == "sess"
    check ckpt.timestamp > 0

  test "createCheckpoint with nodes":
    let state = newGenerationState("sess", @[1])
    let nodes = @[
      NodeCheckpoint(nodeId: "n0", layerStart: 0, layerEnd: 5, kvCacheData: @[], kvCachePositions: 1),
      NodeCheckpoint(nodeId: "n1", layerStart: 6, layerEnd: 10, kvCacheData: @[], kvCachePositions: 1)
    ]
    let ckpt = createCheckpoint("sess", state, nodes)
    check ckpt.nodes.len == 2

  test "Checkpoint toJson":
    let state = newGenerationState("sess-json", @[1, 2])
    let ckpt = createCheckpoint("sess-json", state)
    let json = ckpt.toJson()
    check json["magic"].getStr() == CHECKPOINT_MAGIC
    check json["version"].getInt() == ord(cvV1)
    check json["sessionId"].getStr() == "sess-json"

  test "parseCheckpoint roundtrip":
    var state = newGenerationState("sess-rt", @[1, 2, 3])
    state.addGeneratedToken(100)
    let original = createCheckpoint("sess-rt", state, @[], ctFull, %*{"custom": "data"})
    let json = original.toJson()
    let parsed = parseCheckpoint(json)
    check parsed.sessionId == original.sessionId
    check parsed.version == original.version
    check parsed.checkpointType == original.checkpointType
    check parsed.generation.generatedTokens == @[100]

  test "parseCheckpoint invalid magic raises":
    let json = %*{
      "magic": "INVALID",
      "version": 1,
      "checkpointType": 0,
      "timestamp": 0.0,
      "sessionId": "test",
      "generation": {"sessionId": "", "promptTokens": [], "generatedTokens": [],
                     "currentPosition": 0, "temperature": 1.0, "topK": 40,
                     "topP": 0.9, "seed": 0},
      "nodes": [],
      "metadata": {}
    }
    expect(CheckpointError):
      discard parseCheckpoint(json)

suite "Checkpoint Filename":

  test "getCheckpointFilename format":
    let filename = getCheckpointFilename("sess-123", 100)
    check "sess-123" in filename
    check "100" in filename
    check filename.endsWith(".json")
    check filename.startsWith("checkpoint_")

suite "CheckpointVersion":

  test "CheckpointVersion values":
    check ord(cvV1) == 1

suite "CheckpointType":

  test "CheckpointType values":
    check ctFull != ctIncremental
    check ctIncremental != ctKVCache
    check ctKVCache != ctFull

suite "Constants":

  test "CHECKPOINT_MAGIC":
    check CHECKPOINT_MAGIC == "HVMCKPT"

  test "DEFAULT_MAX_CHECKPOINTS":
    check DEFAULT_MAX_CHECKPOINTS > 0

  test "DEFAULT_AUTO_INTERVAL":
    check DEFAULT_AUTO_INTERVAL > 0

when isMainModule:
  echo "Running checkpoint tests..."
