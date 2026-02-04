## Unit tests for quants module
## Tests: FP16 conversion, Q4_K dequantization

import unittest
import std/math
import ../src/runtime/quants

suite "Quantization":

  test "fp16ToFloat32 zero":
    check fp16ToFloat32(0x0000'u16) == 0.0'f32
    check fp16ToFloat32(0x8000'u16) == -0.0'f32

  test "fp16ToFloat32 one":
    # 0x3C00 is 1.0 in FP16
    check abs(fp16ToFloat32(0x3C00'u16) - 1.0'f32) < 0.0001

  test "fp16ToFloat32 negative one":
    # 0xBC00 is -1.0 in FP16
    check abs(fp16ToFloat32(0xBC00'u16) - (-1.0'f32)) < 0.0001

  test "fp16ToFloat32 infinity":
    check fp16ToFloat32(0x7C00'u16) == Inf
    check fp16ToFloat32(0xFC00'u16) == -Inf

  test "fp16ToFloat32 NaN":
    let result = fp16ToFloat32(0x7C01'u16)
    check result != result  # NaN != NaN

  test "fp16ToFloat32 small values":
    # 0x3800 is 0.5 in FP16
    check abs(fp16ToFloat32(0x3800'u16) - 0.5'f32) < 0.001

  test "isQ4KM identifies Q4_K_M dtype":
    check isQ4KM(15) == true
    check isQ4KM(0) == false
    check isQ4KM(1) == false
    check isQ4KM(14) == false

  test "getBlockSizeBytes returns correct sizes":
    check getBlockSizeBytes(0) == 4    # F32
    check getBlockSizeBytes(1) == 2    # F16
    check getBlockSizeBytes(15) == 144 # Q4_K

  test "getBlockValues returns correct counts":
    check getBlockValues(0) == 1    # F32
    check getBlockValues(1) == 1    # F16
    check getBlockValues(15) == 256 # Q4_K

  test "QK_K constant is 256":
    check QK_K == 256

  test "dequantizeQ4K produces correct length":
    # Create a minimal Q4_K block (144 bytes for 256 values)
    var blockData: array[144, uint8]
    # Set d and dmin to 1.0 in FP16 (0x3C00)
    blockData[0] = 0x00
    blockData[1] = 0x3C
    blockData[2] = 0x00
    blockData[3] = 0x3C
    # Rest is zeros

    let result = dequantizeQ4K(blockData, 256)
    check result.len == 256

  test "dequantizeBlockQ4K processes full block":
    var blockData: array[144, uint8]
    var output: array[256, float32]

    # Set d = 1.0, dmin = 0.0
    blockData[0] = 0x00
    blockData[1] = 0x3C  # 1.0 in FP16
    blockData[2] = 0x00
    blockData[3] = 0x00  # 0.0 in FP16

    # Set scales to 1
    for i in 4..<16:
      blockData[i] = 1

    # Set quantized values to 0
    for i in 16..<144:
      blockData[i] = 0

    let blockPtr = cast[ptr UncheckedArray[uint8]](addr blockData[0])
    dequantizeBlockQ4K(blockPtr, output)

    # All outputs should be finite
    for v in output:
      check v.classify != fcNan
      check v.classify != fcInf
      check v.classify != fcNegInf

when isMainModule:
  echo "Running quants tests..."
