# Q4_K_M Dequantization for GGUF models
# Based on llama.cpp's ggml-quants.c implementation

import std/math

const
  QK_K* = 256  # Super-block size
  K_SCALE_SIZE* = 12

# Convert IEEE 754 half-float (FP16) to float32
proc fp16ToFloat32*(h: uint16): float32 =
  let sign = (h shr 15) and 1
  let exp = (h shr 10) and 0x1F
  let mant = h and 0x3FF

  if exp == 0:
    # Subnormal or zero
    if mant == 0:
      return if sign == 1: -0.0'f32 else: 0.0'f32
    else:
      # Subnormal
      var m = mant.float32 / 1024.0'f32
      var e = -14
      while m < 1.0'f32:
        m *= 2.0'f32
        e -= 1
      let result = m * pow(2.0'f32, e.float32)
      return if sign == 1: -result else: result
  elif exp == 31:
    # Inf or NaN
    if mant == 0:
      return if sign == 1: -Inf else: Inf
    else:
      return NaN
  else:
    # Normal number
    let result = (1.0'f32 + mant.float32 / 1024.0'f32) * pow(2.0'f32, (exp.int - 15).float32)
    return if sign == 1: -result else: result

# Get scale and min from packed 6-bit values
# Q4_K stores 8 scale/min pairs in 12 bytes using special packing
proc getScaleMinK4*(j: int, scales: ptr UncheckedArray[uint8], d: var uint8, m: var uint8) =
  if j < 4:
    d = scales[j] and 63
    m = scales[j + 4] and 63
  else:
    d = (scales[j + 4] and 0xF) or ((scales[j - 4] shr 6) shl 4)
    m = (scales[j + 4] shr 4) or ((scales[j] shr 6) shl 4)

# Dequantize a block of Q4_K data
# Input: raw bytes from GGUF file (144 bytes per block of 256 values)
# Output: 256 float32 values
proc dequantizeBlockQ4K*(blockData: ptr UncheckedArray[uint8], output: var openArray[float32]) =
  # Block layout:
  # - 2 bytes: d (half float) - super-block scale
  # - 2 bytes: dmin (half float) - super-block min scale
  # - 12 bytes: scales (packed 6-bit scale/min pairs)
  # - 128 bytes: quantized values (4-bit, 2 per byte)

  let dHalf = cast[ptr uint16](addr blockData[0])[]
  let dminHalf = cast[ptr uint16](addr blockData[2])[]

  let d = fp16ToFloat32(dHalf)
  let minVal = fp16ToFloat32(dminHalf)

  let scales = cast[ptr UncheckedArray[uint8]](addr blockData[4])
  let qs = cast[ptr UncheckedArray[uint8]](addr blockData[16])  # After 4 + 12 bytes

  var outIdx = 0
  var qIdx = 0
  var scaleIdx = 0

  # Process in 64-value chunks (256 = 4 * 64)
  for chunk in 0..<4:
    var sc, m: uint8

    # First 32 values use low nibble
    getScaleMinK4(scaleIdx, scales, sc, m)
    let d1 = d * sc.float32
    let m1 = minVal * m.float32

    # Second 32 values use high nibble
    getScaleMinK4(scaleIdx + 1, scales, sc, m)
    let d2 = d * sc.float32
    let m2 = minVal * m.float32

    # Dequantize 32 low-nibble values
    for l in 0..<32:
      output[outIdx] = d1 * float32(qs[qIdx + l] and 0xF) - m1
      outIdx += 1

    # Dequantize 32 high-nibble values
    for l in 0..<32:
      output[outIdx] = d2 * float32(qs[qIdx + l] shr 4) - m2
      outIdx += 1

    qIdx += 32
    scaleIdx += 2

# Dequantize multiple blocks of Q4_K data
# numElements must be a multiple of 256
proc dequantizeQ4K*(data: openArray[uint8], numElements: int): seq[float32] =
  let numBlocks = numElements div QK_K
  let blockSize = 144  # 2 + 2 + 12 + 128 bytes per block

  result = newSeq[float32](numElements)

  for i in 0..<numBlocks:
    let blockData = cast[ptr UncheckedArray[uint8]](unsafeAddr data[i * blockSize])
    var blockOutput: array[QK_K, float32]
    dequantizeBlockQ4K(blockData, blockOutput)

    for j in 0..<QK_K:
      result[i * QK_K + j] = blockOutput[j]

# Check if a dtype is Q4_K_M (dtype value 15 in GGUF)
proc isQ4KM*(dtype: int): bool =
  dtype == 15

# Get the block size in bytes for a given dtype
proc getBlockSizeBytes*(dtype: int): int =
  case dtype
  of 0: 4    # F32
  of 1: 2    # F16
  of 15: 144 # Q4_K (144 bytes per 256 values)
  else: 0

# Get the number of values per block for a dtype
proc getBlockValues*(dtype: int): int =
  case dtype
  of 0: 1    # F32: 1 value per 4 bytes
  of 1: 1    # F16: 1 value per 2 bytes
  of 15: 256 # Q4_K: 256 values per 144 bytes
  else: 1
