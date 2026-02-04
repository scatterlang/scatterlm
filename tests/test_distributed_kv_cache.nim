## Unit tests for distributed_kv_cache module
## Tests: Float16 conversion, LayerKVCache, SessionKVCache, KVCacheManager, Compression

import unittest
import std/[math, json, tables, times]
import ../src/runtime/distributed_kv_cache

suite "Float16 Conversion":

  test "toFloat16 zero":
    let f16 = toFloat16(0.0'f32)
    check f16 == 0x0000'u16

  test "toFloat16 one":
    let f16 = toFloat16(1.0'f32)
    check f16 == 0x3C00'u16

  test "toFloat16 negative one":
    let f16 = toFloat16(-1.0'f32)
    check f16 == 0xBC00'u16

  test "fromFloat16 zero":
    let f32 = fromFloat16(0x0000'u16)
    check f32 == 0.0'f32

  test "fromFloat16 one":
    let f32 = fromFloat16(0x3C00'u16)
    check abs(f32 - 1.0'f32) < 0.001

  test "float16 roundtrip":
    let values = @[0.5'f32, 1.0, 2.0, 10.0, 100.0, -0.5, -1.0, -10.0]
    for v in values:
      let f16 = toFloat16(v)
      let back = fromFloat16(f16)
      check abs(back - v) < abs(v) * 0.01 + 0.001  # Within 1% + small epsilon

suite "LayerKVCache":

  test "newLayerKVCache creates empty cache":
    let cache = newLayerKVCache(0, 4, 64)
    check cache.layerIndex == 0
    check cache.seqLen == 0
    check cache.keys.len == 0
    check cache.values.len == 0

  test "appendKV adds KV pair":
    var cache = newLayerKVCache(0, 4, 64)
    let key = newSeq[float32](256)
    let value = newSeq[float32](256)
    cache.appendKV(key, value)
    check cache.seqLen == 1
    check cache.keys.len == 1
    check cache.values.len == 1

  test "getKeys returns correct range":
    var cache = newLayerKVCache(0, 1, 4)
    for i in 0..<5:
      var key = newSeq[float32](4)
      key[0] = float32(i)
      cache.appendKV(key, newSeq[float32](4))

    let keys = cache.getKeys(1, 3)
    check keys.len == 2
    check keys[0][0] == 1.0'f32
    check keys[1][0] == 2.0'f32

  test "getValues returns correct range":
    var cache = newLayerKVCache(0, 1, 4)
    for i in 0..<5:
      var value = newSeq[float32](4)
      value[0] = float32(i * 10)
      cache.appendKV(newSeq[float32](4), value)

    let values = cache.getValues(2, 4)
    check values.len == 2
    check values[0][0] == 20.0'f32
    check values[1][0] == 30.0'f32

  test "clear resets cache":
    var cache = newLayerKVCache(0, 4, 64)
    cache.appendKV(newSeq[float32](256), newSeq[float32](256))
    cache.clear()
    check cache.seqLen == 0
    check cache.keys.len == 0

  test "memoryBytes calculation":
    var cache = newLayerKVCache(0, 4, 64)
    let key = newSeq[float32](256)
    let value = newSeq[float32](256)
    cache.appendKV(key, value)
    cache.appendKV(key, value)
    # 2 positions * 256 dim * 4 bytes * 2 (K+V) = 4096 bytes
    check cache.memoryBytes() == 4096'u64

suite "SessionKVCache":

  test "newSessionKVCache creates cache":
    let cache = newSessionKVCache("sess-123", 4, 64)
    check cache.sessionId == "sess-123"
    check cache.nHeadKV == 4
    check cache.headDim == 64
    check cache.layers.len == 0

  test "getOrCreateLayer creates layer":
    var cache = newSessionKVCache("sess", 4, 64)
    var layer = cache.getOrCreateLayer(5)
    check 5 in cache.layers
    check layer.layerIndex == 5

  test "appendKV to layer":
    var cache = newSessionKVCache("sess", 4, 64)
    let key = newSeq[float32](256)
    let value = newSeq[float32](256)
    cache.appendKV(0, key, value)
    cache.appendKV(0, key, value)
    check cache.getSeqLen(0) == 2

  test "getSeqLen returns 0 for missing layer":
    let cache = newSessionKVCache("sess", 4, 64)
    check cache.getSeqLen(99) == 0

  test "clear removes all layers":
    var cache = newSessionKVCache("sess", 4, 64)
    cache.appendKV(0, newSeq[float32](256), newSeq[float32](256))
    cache.appendKV(1, newSeq[float32](256), newSeq[float32](256))
    cache.clear()
    check cache.layers.len == 0

  test "memoryBytes totals all layers":
    var cache = newSessionKVCache("sess", 4, 64)
    cache.appendKV(0, newSeq[float32](256), newSeq[float32](256))
    cache.appendKV(1, newSeq[float32](256), newSeq[float32](256))
    check cache.memoryBytes() == 4096'u64  # 2 layers * 2048 each

suite "KVCacheManager":

  test "newKVCacheManager creates manager":
    let manager = newKVCacheManager("node-0")
    check manager.nodeId == "node-0"
    check manager.sessions.len == 0
    check manager.maxSessions == DEFAULT_MAX_SESSIONS

  test "newKVCacheManager with custom params":
    let manager = newKVCacheManager("node-0", maxSessions = 8, maxMemoryMB = 512)
    check manager.maxSessions == 8
    check manager.maxMemoryBytes == 512'u64 * 1024 * 1024

  test "getOrCreateSession creates session":
    let manager = newKVCacheManager("node-0")
    var session = manager.getOrCreateSession("sess-1", 4, 64)
    check manager.hasSession("sess-1")
    check session.sessionId == "sess-1"

  test "hasSession":
    let manager = newKVCacheManager("node-0")
    check not manager.hasSession("nonexistent")
    discard manager.getOrCreateSession("exists", 4, 64)
    check manager.hasSession("exists")

  test "deleteSession":
    let manager = newKVCacheManager("node-0")
    discard manager.getOrCreateSession("to-delete", 4, 64)
    check manager.hasSession("to-delete")
    manager.deleteSession("to-delete")
    check not manager.hasSession("to-delete")

  test "getStats returns JSON":
    let manager = newKVCacheManager("node-test")
    discard manager.getOrCreateSession("sess-1", 4, 64)
    let stats = manager.getStats()
    check stats["nodeId"].getStr() == "node-test"
    check stats["sessions"].getInt() == 1

suite "KVCacheUpdate":

  test "createKVCacheUpdate":
    let update = createKVCacheUpdate(
      sessionId = "sess-123",
      layerIndex = 5,
      position = 10,
      keys = @[1.0'f32, 2.0, 3.0],
      values = @[4.0'f32, 5.0, 6.0],
      sourceNode = "node-0"
    )
    check update.sessionId == "sess-123"
    check update.layerIndex == 5
    check update.position == 10

  test "KVCacheUpdate toJson":
    let update = createKVCacheUpdate("sess", 0, 0, @[1.0'f32], @[2.0'f32], "node")
    let json = update.toJson()
    check json["sessionId"].getStr() == "sess"
    check json["layerIndex"].getInt() == 0

  test "parseKVCacheUpdate roundtrip":
    let original = createKVCacheUpdate(
      sessionId = "sess-rt",
      layerIndex = 3,
      position = 7,
      keys = @[1.0'f32, 2.0, 3.0],
      values = @[4.0'f32, 5.0, 6.0],
      sourceNode = "node-1"
    )
    let json = original.toJson()
    let parsed = parseKVCacheUpdate(json)
    check parsed.sessionId == original.sessionId
    check parsed.layerIndex == original.layerIndex
    check parsed.position == original.position
    check parsed.sourceNode == original.sourceNode

suite "Compression":

  test "compressKVCache empty":
    let compressed = compressKVCache(@[], @[])
    check compressed.len == 0

  test "compressKVCache float16":
    let keys = @[@[1.0'f32, 2.0], @[3.0'f32, 4.0]]
    let values = @[@[5.0'f32, 6.0], @[7.0'f32, 8.0]]
    let compressed = compressKVCache(keys, values, useFloat16 = true)
    # 2 seq * 2 dim * 2 bytes * 2 (K+V) = 16 bytes
    check compressed.len == 16

  test "compressKVCache no compression":
    let keys = @[@[1.0'f32, 2.0], @[3.0'f32, 4.0]]
    let values = @[@[5.0'f32, 6.0], @[7.0'f32, 8.0]]
    let compressed = compressKVCache(keys, values, useFloat16 = false)
    # 2 seq * 2 dim * 4 bytes * 2 (K+V) = 32 bytes
    check compressed.len == 32

  test "decompressKVCache roundtrip float16":
    let keys = @[@[1.0'f32, 2.0, 3.0], @[4.0'f32, 5.0, 6.0]]
    let values = @[@[7.0'f32, 8.0, 9.0], @[10.0'f32, 11.0, 12.0]]
    let compressed = compressKVCache(keys, values, useFloat16 = true)
    let (decompKeys, decompValues) = decompressKVCache(compressed, 2, 3, useFloat16 = true)

    check decompKeys.len == 2
    check decompValues.len == 2
    for i in 0..<2:
      for j in 0..<3:
        check abs(decompKeys[i][j] - keys[i][j]) < 0.01
        check abs(decompValues[i][j] - values[i][j]) < 0.01

  test "decompressKVCache roundtrip no compression":
    let keys = @[@[1.0'f32, 2.0], @[3.0'f32, 4.0]]
    let values = @[@[5.0'f32, 6.0], @[7.0'f32, 8.0]]
    let compressed = compressKVCache(keys, values, useFloat16 = false)
    let (decompKeys, decompValues) = decompressKVCache(compressed, 2, 2, useFloat16 = false)

    check decompKeys == keys
    check decompValues == values

suite "Constants":

  test "DEFAULT_MAX_SEQ_LEN":
    check DEFAULT_MAX_SEQ_LEN == 2048

  test "DEFAULT_MAX_SESSIONS":
    check DEFAULT_MAX_SESSIONS == 16

  test "DEFAULT_MAX_MEMORY_MB":
    check DEFAULT_MAX_MEMORY_MB == 1024

when isMainModule:
  echo "Running distributed_kv_cache tests..."
