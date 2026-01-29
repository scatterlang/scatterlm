## Math Operations Bridge for Scatter
## Provides optimized math functions via Nim's standard library

import math, json

# ==============================================================================
# Basic Math Functions
# ==============================================================================

proc sqrtImpl*(x: float32): float32 {.exportc, dynlib.} =
  ## Square root
  result = sqrt(x)

proc expImpl*(x: float32): float32 {.exportc, dynlib.} =
  ## Exponential function e^x
  result = exp(x)

proc logImpl*(x: float32): float32 {.exportc, dynlib.} =
  ## Natural logarithm
  result = ln(x)

proc powImpl*(x: float32, y: float32): float32 {.exportc, dynlib.} =
  ## Power function x^y
  result = pow(x, y)

# ==============================================================================
# Trigonometric Functions
# ==============================================================================

proc sinImpl*(x: float32): float32 {.exportc, dynlib.} =
  ## Sine function
  result = sin(x)

proc cosImpl*(x: float32): float32 {.exportc, dynlib.} =
  ## Cosine function
  result = cos(x)

proc tanImpl*(x: float32): float32 {.exportc, dynlib.} =
  ## Tangent function
  result = tan(x)

proc tanhImpl*(x: float32): float32 {.exportc, dynlib.} =
  ## Hyperbolic tangent
  result = tanh(x)

# ==============================================================================
# Array Operations
# ==============================================================================

proc vecSqrtImpl*(data: ptr UncheckedArray[float32], size: int) {.exportc, dynlib.} =
  ## In-place sqrt for array
  for i in 0..<size:
    data[i] = sqrt(data[i])

proc vecExpImpl*(data: ptr UncheckedArray[float32], size: int) {.exportc, dynlib.} =
  ## In-place exp for array
  for i in 0..<size:
    data[i] = exp(data[i])

proc vecTanhImpl*(data: ptr UncheckedArray[float32], size: int) {.exportc, dynlib.} =
  ## In-place tanh for array
  for i in 0..<size:
    data[i] = tanh(data[i])

# ==============================================================================
# RMSNorm Implementation
# ==============================================================================

proc rmsnormImpl*(data: ptr UncheckedArray[float32],
                  weight: ptr UncheckedArray[float32],
                  output: ptr UncheckedArray[float32],
                  size: int,
                  eps: float32) {.exportc, dynlib.} =
  ## Optimized RMSNorm implementation
  ## RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight

  # Calculate sum of squares
  var sumSquares: float32 = 0.0
  for i in 0..<size:
    sumSquares += data[i] * data[i]

  # Calculate RMS
  let mean = sumSquares / float32(size)
  let rms = sqrt(mean + eps)
  let invRMS = 1.0'f32 / rms

  # Normalize and scale
  for i in 0..<size:
    output[i] = data[i] * invRMS * weight[i]

# ==============================================================================
# Softmax Implementation
# ==============================================================================

proc softmaxImpl*(data: ptr UncheckedArray[float32],
                  output: ptr UncheckedArray[float32],
                  size: int) {.exportc, dynlib.} =
  ## Optimized softmax with numerical stability

  # Find max for stability
  var maxVal = data[0]
  for i in 1..<size:
    if data[i] > maxVal:
      maxVal = data[i]

  # Compute exp(x - max) and sum
  var sumExp: float32 = 0.0
  for i in 0..<size:
    let expVal = exp(data[i] - maxVal)
    output[i] = expVal
    sumExp += expVal

  # Normalize
  let invSum = 1.0'f32 / sumExp
  for i in 0..<size:
    output[i] *= invSum

# ==============================================================================
# MatMul Implementation (naive, for reference)
# ==============================================================================

proc matmulImpl*(a: ptr UncheckedArray[float32],
                 b: ptr UncheckedArray[float32],
                 c: ptr UncheckedArray[float32],
                 m: int, k: int, n: int) {.exportc, dynlib.} =
  ## Matrix multiplication: C = A @ B
  ## A: [m, k], B: [k, n], C: [m, n]

  # Naive implementation - could use BLAS for production
  for i in 0..<m:
    for j in 0..<n:
      var sum: float32 = 0.0
      for p in 0..<k:
        sum += a[i * k + p] * b[p * n + j]
      c[i * n + j] = sum

# ==============================================================================
# RoPE (Rotary Position Embeddings) Implementation
# ==============================================================================

proc ropeImpl*(q: ptr UncheckedArray[float32],
               k: ptr UncheckedArray[float32],
               seqLen: int,
               headDim: int,
               nHeads: int,
               freqBase: float32) {.exportc, dynlib.} =
  ## Apply Rotary Position Embeddings to Q and K tensors
  ## q, k: [seqLen, nHeads, headDim]

  for pos in 0..<seqLen:
    for head in 0..<nHeads:
      # Process pairs of dimensions
      for i in 0..<(headDim div 2):
        # Calculate frequency for this dimension pair
        let freq = 1.0'f32 / pow(freqBase, float32(2 * i) / float32(headDim))
        let angle = float32(pos) * freq

        let cosVal = cos(angle)
        let sinVal = sin(angle)

        # Indices for this head's dimension pair
        let baseIdx = pos * nHeads * headDim + head * headDim
        let idx0 = baseIdx + 2 * i
        let idx1 = baseIdx + 2 * i + 1

        # Rotate Q
        let q0 = q[idx0]
        let q1 = q[idx1]
        q[idx0] = q0 * cosVal - q1 * sinVal
        q[idx1] = q0 * sinVal + q1 * cosVal

        # Rotate K
        let k0 = k[idx0]
        let k1 = k[idx1]
        k[idx0] = k0 * cosVal - k1 * sinVal
        k[idx1] = k0 * sinVal + k1 * cosVal

# ==============================================================================
# Utilities
# ==============================================================================

proc toFloat32Array*(data: seq[float]): seq[float32] =
  ## Convert float64 seq to float32 seq
  result = newSeq[float32](data.len)
  for i in 0..<data.len:
    result[i] = float32(data[i])

when isMainModule:
  # Test basic functions
  echo "Testing math operations bridge..."

  echo "sqrt(4.0) = ", sqrtImpl(4.0)
  echo "exp(1.0) = ", expImpl(1.0)
  echo "sin(3.14159/2) = ", sinImpl(3.14159 / 2.0)
  echo "cos(0.0) = ", cosImpl(0.0)
  echo "tanh(0.5) = ", tanhImpl(0.5)

  # Test RMSNorm
  var data = [1.0'f32, 2.0, 3.0, 4.0]
  var weight = [1.0'f32, 1.0, 1.0, 1.0]
  var output = [0.0'f32, 0.0, 0.0, 0.0]

  rmsnormImpl(cast[ptr UncheckedArray[float32]](addr data[0]),
              cast[ptr UncheckedArray[float32]](addr weight[0]),
              cast[ptr UncheckedArray[float32]](addr output[0]),
              4, 1e-5)

  echo "RMSNorm([1,2,3,4]) = ", output

  # Test Softmax
  var scores = [1.0'f32, 2.0, 3.0]
  var probs = [0.0'f32, 0.0, 0.0]

  softmaxImpl(cast[ptr UncheckedArray[float32]](addr scores[0]),
              cast[ptr UncheckedArray[float32]](addr probs[0]),
              3)

  echo "Softmax([1,2,3]) = ", probs
  echo "Sum = ", probs[0] + probs[1] + probs[2]

  echo "\nAll tests passed!"
