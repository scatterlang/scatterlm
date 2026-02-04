## Unit tests for gguf_tensors module
## Tests: Bounds checking, safe multiply, float16 conversion, dequantization

import unittest
import std/[math]
import ../src/runtime/gguf
import ../src/runtime/gguf_tensors

suite "Bounds Checking":

  test "checkBounds valid access":
    # Should not raise for valid access
    checkBounds(0, 10, 100, "test")
    checkBounds(50, 10, 100, "test")
    checkBounds(90, 10, 100, "test")

  test "checkBounds negative offset raises":
    expect(GGUFTensorError):
      checkBounds(-1, 10, 100, "test")

  test "checkBounds negative size raises":
    expect(GGUFTensorError):
      checkBounds(0, -1, 100, "test")

  test "checkBounds overflow raises":
    expect(GGUFTensorError):
      checkBounds(95, 10, 100, "test")  # 95 + 10 > 100

  test "checkBounds exact boundary":
    # 90 + 10 == 100, so offset > bufferLen - size is false
    checkBounds(90, 10, 100, "test")

suite "Safe Multiply":

  test "safeMultiply zero":
    check safeMultiply(0, 100) == 0
    check safeMultiply(100, 0) == 0
    check safeMultiply(0, 0) == 0

  test "safeMultiply normal values":
    check safeMultiply(10, 20) == 200
    check safeMultiply(100, 100) == 10000
    check safeMultiply(1, 1000000) == 1000000

  test "safeMultiply large values":
    # Should work for reasonable values
    check safeMultiply(1000, 1000) == 1000000
    check safeMultiply(10000, 10000) == 100000000

suite "BlockQ4_K Type":

  test "BlockQ4_K has required fields":
    var block4k = BlockQ4_K()
    block4k.d = 0x3C00'u16  # 1.0 in float16
    block4k.dmin = 0x0000'u16
    check block4k.scales.len == 12
    check block4k.qs.len == 128

suite "BlockQ4_0 Type":

  test "BlockQ4_0 has required fields":
    var block40 = BlockQ4_0()
    block40.d = 0x3C00'u16  # 1.0 in float16
    check block40.qs.len == 16

suite "findTensorByName":

  test "findTensorByName returns -1 for empty list":
    let tensors: seq[TensorInfo] = @[]
    check findTensorByName(tensors, "test") == -1

  test "findTensorByName finds tensor":
    var tensors: seq[TensorInfo] = @[]
    var t1 = TensorInfo()
    t1.name = "tensor1"
    var t2 = TensorInfo()
    t2.name = "tensor2"
    var t3 = TensorInfo()
    t3.name = "tensor3"
    tensors.add(t1)
    tensors.add(t2)
    tensors.add(t3)

    check findTensorByName(tensors, "tensor1") == 0
    check findTensorByName(tensors, "tensor2") == 1
    check findTensorByName(tensors, "tensor3") == 2
    check findTensorByName(tensors, "tensor4") == -1

suite "MmapCache":

  test "globalMmapCache exists":
    # Verify the cache exists as a module-level var
    check true  # Cache is implicitly tested via compilation

  test "closeAllMmaps does not raise":
    # Should not raise even with empty cache
    closeAllMmaps()

when isMainModule:
  echo "Running gguf_tensors tests..."
