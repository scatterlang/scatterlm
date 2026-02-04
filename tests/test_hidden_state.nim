## Unit tests for hidden_state_protocol module
## Tests: Float16 conversion, compression, messages, pipeline sessions

import unittest
import std/[math, json, strutils]
import ../src/runtime/hidden_state_protocol

suite "Float16 Conversion":

  test "float32ToFloat16 zero":
    check float32ToFloat16(0.0'f32) == 0x0000'u16

  test "float32ToFloat16 negative zero":
    let negZero = cast[float32](0x80000000'u32)
    check float32ToFloat16(negZero) == 0x8000'u16

  test "float32ToFloat16 one":
    check float32ToFloat16(1.0'f32) == 0x3C00'u16

  test "float32ToFloat16 negative one":
    check float32ToFloat16(-1.0'f32) == 0xBC00'u16

  test "float32ToFloat16 infinity":
    check float32ToFloat16(Inf) == 0x7C00'u16
    check float32ToFloat16(-Inf) == 0xFC00'u16

  test "float16ToFloat32 zero":
    check float16ToFloat32(0x0000'u16) == 0.0'f32

  test "float16ToFloat32 one":
    check abs(float16ToFloat32(0x3C00'u16) - 1.0'f32) < 0.001

  test "float16 roundtrip preserves sign":
    let positive = 3.14'f32
    let negative = -3.14'f32
    check float16ToFloat32(float32ToFloat16(positive)) > 0
    check float16ToFloat32(float32ToFloat16(negative)) < 0

  test "float16 roundtrip small values":
    let original = 0.001'f32
    let roundtrip = float16ToFloat32(float32ToFloat16(original))
    check abs(roundtrip - original) < 0.001

suite "CRC32 Checksum":

  test "crc32 empty data":
    let data: seq[byte] = @[]
    let checksum = crc32(data)
    # CRC32 of empty data is 0 in this implementation
    check checksum == 0

  test "crc32 deterministic":
    let data = @[1'u8, 2, 3, 4, 5]
    let checksum1 = crc32(data)
    let checksum2 = crc32(data)
    check checksum1 == checksum2

  test "crc32 different data gives different checksum":
    let data1 = @[1'u8, 2, 3, 4, 5]
    let data2 = @[5'u8, 4, 3, 2, 1]
    check crc32(data1) != crc32(data2)

suite "Compression":

  test "compressNone preserves data":
    let original = @[1.0'f32, 2.0, 3.0, 4.0]
    let compressed = compressNone(original)
    let decompressed = decompressNone(compressed, original.len)
    check decompressed.len == original.len
    for i in 0..<original.len:
      check abs(decompressed[i] - original[i]) < 0.0001

  test "compressToFloat16 reduces size":
    let original = @[1.0'f32, 2.0, 3.0, 4.0]
    let compressed = compressToFloat16(original)
    check compressed.len == original.len * 2  # float16 is 2 bytes vs 4

  test "decompressFromFloat16 roundtrip":
    let original = @[1.0'f32, 2.0, 3.0, -1.5]
    let compressed = compressToFloat16(original)
    let decompressed = decompressFromFloat16(compressed, original.len)
    check decompressed.len == original.len
    for i in 0..<original.len:
      check abs(decompressed[i] - original[i]) < 0.01

  test "compressHiddenState with ctNone":
    let state = @[1.0'f32, 2.0, 3.0, 4.0]
    let compressed = compressHiddenState(state, ctNone)
    check compressed.len == state.len * 4

  test "compressHiddenState with ctFloat16":
    let state = @[1.0'f32, 2.0, 3.0, 4.0]
    let compressed = compressHiddenState(state, ctFloat16)
    check compressed.len == state.len * 2

  test "decompressHiddenState roundtrip":
    let state = @[1.0'f32, 2.0, 3.0, 4.0]
    let compressed = compressHiddenState(state, ctFloat16)
    let decompressed = decompressHiddenState(compressed, state.len, ctFloat16)
    check decompressed.len == state.len

suite "Hidden State Messages":

  test "createHiddenStateMessage basic":
    let state = @[1.0'f32, 2.0, 3.0, 4.0]
    let msg = createHiddenStateMessage(
      state = state,
      sessionId = "test-session",
      sequenceNum = 1,
      layerIndex = 0,
      batchSize = 1,
      seqLen = 2,
      hiddenDim = 2,
      compression = ctNone
    )
    check msg.version == PROTOCOL_VERSION
    check msg.sessionId == "test-session"
    check msg.sequenceNum == 1
    check msg.layerIndex == 0
    check msg.batchSize == 1
    check msg.seqLen == 2
    check msg.hiddenDim == 2
    check msg.compression == ctNone

  test "extractHiddenState roundtrip":
    let state = @[1.0'f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    let msg = createHiddenStateMessage(
      state = state,
      sessionId = "test",
      sequenceNum = 1,
      layerIndex = 0,
      batchSize = 1,
      seqLen = 4,
      hiddenDim = 2,
      compression = ctFloat16
    )
    let extracted = extractHiddenState(msg)
    check extracted.len == state.len
    for i in 0..<state.len:
      check abs(extracted[i] - state[i]) < 0.01

  test "toJson creates valid JSON":
    let state = @[1.0'f32, 2.0]
    let msg = createHiddenStateMessage(
      state = state,
      sessionId = "json-test",
      sequenceNum = 42,
      layerIndex = 5,
      batchSize = 1,
      seqLen = 1,
      hiddenDim = 2,
      compression = ctNone
    )
    let json = msg.toJson()
    check json["version"].getInt() == PROTOCOL_VERSION
    check json["sessionId"].getStr() == "json-test"
    check json["sequenceNum"].getInt() == 42
    check json["layerIndex"].getInt() == 5

  test "parseHiddenStateMessage roundtrip":
    let state = @[1.0'f32, 2.0, 3.0, 4.0]
    let original = createHiddenStateMessage(
      state = state,
      sessionId = "parse-test",
      sequenceNum = 100,
      layerIndex = 3,
      batchSize = 2,
      seqLen = 1,
      hiddenDim = 2,
      compression = ctNone
    )
    let json = original.toJson()
    let parsed = parseHiddenStateMessage(json)
    check parsed.sessionId == original.sessionId
    check parsed.sequenceNum == original.sequenceNum
    check parsed.layerIndex == original.layerIndex
    check parsed.batchSize == original.batchSize

suite "Pipeline Sessions":

  test "newPipelineSession creates valid session":
    let session = newPipelineSession("sess-123", @["node-a", "node-b", "node-c"])
    check session.sessionId == "sess-123"
    check session.nodeOrder.len == 3
    check session.currentNode == 0

  test "getNextNode returns correct node":
    let session = newPipelineSession("sess", @["a", "b", "c"])
    check session.getNextNode() == "b"

  test "getPrevNode returns empty for first":
    let session = newPipelineSession("sess", @["a", "b", "c"])
    check session.getPrevNode() == ""

  test "isFirstNode and isLastNode":
    let session = newPipelineSession("sess", @["a", "b", "c"])
    check session.isFirstNode() == true
    check session.isLastNode() == false

  test "toHeader creates valid header":
    let state = @[1.0'f32]
    let msg = createHiddenStateMessage(
      state = state,
      sessionId = "header-test",
      sequenceNum = 1,
      layerIndex = 0,
      batchSize = 1,
      seqLen = 1,
      hiddenDim = 1,
      compression = ctNone
    )
    let header = msg.toHeader("node-src", "node-dst")
    check header.sessionId == "header-test"
    check header.sourceNode == "node-src"
    check header.targetNode == "node-dst"

suite "Utility Functions":

  test "generateSessionId produces valid IDs":
    let id1 = generateSessionId()
    check id1.len > 0
    check id1.startsWith("sess-")

  test "estimateTransferSize for no compression":
    let size = estimateTransferSize(1, 512, 4096, ctNone)
    check size == 1 * 512 * 4096 * 4  # float32 = 4 bytes

  test "estimateTransferSize for float16 compression":
    let size = estimateTransferSize(1, 512, 4096, ctFloat16)
    check size == 1 * 512 * 4096 * 2  # float16 = 2 bytes

suite "Constants":

  test "PROTOCOL_VERSION is set":
    check PROTOCOL_VERSION == 1

  test "MAX_HIDDEN_DIM is reasonable":
    check MAX_HIDDEN_DIM == 16384

  test "MAX_BATCH_SIZE is reasonable":
    check MAX_BATCH_SIZE == 128

  test "MAX_SEQ_LEN supports 128K context":
    check MAX_SEQ_LEN == 131072

when isMainModule:
  echo "Running hidden_state_protocol tests..."
