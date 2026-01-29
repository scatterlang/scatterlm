## Runtime Tensor Operations for Scatter LLM
## Provides efficient implementations of tensor operations

import std/[math, random, sequtils]
import hive  # For distributed execution

# =============================================================================
# Tensor Creation
# =============================================================================

proc zerosImpl*(shape: seq[int64]): tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## Create tensor filled with zeros
  var size = 1'i64
  for dim in shape:
    size = size * dim

  result.data = newSeq[float64](size)
  result.shape = shape
  result.size = size

proc fullImpl*(shape: seq[int64], value: float64): tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## Create tensor filled with value
  var size = 1'i64
  for dim in shape:
    size = size * dim

  result.data = newSeqWith(size.int, value)
  result.shape = shape
  result.size = size

proc randnImpl*(shape: seq[int64]): tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## Create tensor with random normal values
  ##
  ## Note: Uses standard PRNG (rand) intentionally for performance.
  ## ML tensor initialization doesn't require cryptographic randomness.
  ## For differential privacy or secure ML, use a separate secure_randn.
  var size = 1'i64
  for dim in shape:
    size = size * dim

  result.data = newSeq[float64](size)
  for i in 0..<size:
    # Box-Muller transform for normal distribution
    let u1 = rand(1.0)
    let u2 = rand(1.0)
    result.data[i] = sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2)

  result.shape = shape
  result.size = size

# =============================================================================
# Basic Tensor Operations
# =============================================================================

proc addImpl*(a: tuple[data: seq[float64], shape: seq[int64], size: int64],
              b: tuple[data: seq[float64], shape: seq[int64], size: int64]):
             tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## Element-wise addition
  result.shape = a.shape
  result.size = a.size
  result.data = newSeq[float64](a.size)

  for i in 0..<a.size:
    result.data[i] = a.data[i] + b.data[i]

proc multiplyImpl*(a: tuple[data: seq[float64], shape: seq[int64], size: int64],
                   b: tuple[data: seq[float64], shape: seq[int64], size: int64]):
                  tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## Element-wise multiplication
  result.shape = a.shape
  result.size = a.size
  result.data = newSeq[float64](a.size)

  for i in 0..<a.size:
    result.data[i] = a.data[i] * b.data[i]

proc scaleImpl*(a: tuple[data: seq[float64], shape: seq[int64], size: int64],
                scalar: float64):
               tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## Scalar multiplication
  result.shape = a.shape
  result.size = a.size
  result.data = newSeq[float64](a.size)

  for i in 0..<a.size:
    result.data[i] = a.data[i] * scalar

# =============================================================================
# Matrix Operations
# =============================================================================

proc matmulImpl*(a: tuple[data: seq[float64], shape: seq[int64], size: int64],
                 b: tuple[data: seq[float64], shape: seq[int64], size: int64]):
                tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## Matrix multiplication (naive implementation)
  ## a: [m, k], b: [k, n] -> result: [m, n]
  let m = a.shape[0]
  let k = a.shape[1]
  let n = b.shape[1]

  result.shape = @[m, n]
  result.size = m * n
  result.data = newSeq[float64](result.size)

  # Naive O(n^3) implementation
  # TODO: Optimize with BLAS, cache blocking, or SIMD
  for i in 0..<m:
    for j in 0..<n:
      var sum = 0.0
      for p in 0..<k:
        sum += a.data[i * k + p] * b.data[p * n + j]
      result.data[i * n + j] = sum

# =============================================================================
# Activation Functions
# =============================================================================

proc geluImpl*(x: tuple[data: seq[float64], shape: seq[int64], size: int64]):
              tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## GELU activation: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
  result.shape = x.shape
  result.size = x.size
  result.data = newSeq[float64](x.size)

  const sqrt2OverPi = sqrt(2.0 / PI)

  for i in 0..<x.size:
    let xi = x.data[i]
    let inner = sqrt2OverPi * (xi + 0.044715 * xi * xi * xi)
    result.data[i] = 0.5 * xi * (1.0 + tanh(inner))

proc reluImpl*(x: tuple[data: seq[float64], shape: seq[int64], size: int64]):
              tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## ReLU activation: max(0, x)
  result.shape = x.shape
  result.size = x.size
  result.data = newSeq[float64](x.size)

  for i in 0..<x.size:
    result.data[i] = max(0.0, x.data[i])

proc softmaxImpl*(x: tuple[data: seq[float64], shape: seq[int64], size: int64]):
                 tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## Softmax activation (applied to last dimension)
  result.shape = x.shape
  result.size = x.size
  result.data = newSeq[float64](x.size)

  # Find max for numerical stability
  var maxVal = x.data[0]
  for i in 1..<x.size:
    maxVal = max(maxVal, x.data[i])

  # Compute exp(x - max) and sum
  var expSum = 0.0
  for i in 0..<x.size:
    result.data[i] = exp(x.data[i] - maxVal)
    expSum += result.data[i]

  # Normalize
  for i in 0..<x.size:
    result.data[i] = result.data[i] / expSum

proc siluImpl*(x: tuple[data: seq[float64], shape: seq[int64], size: int64]):
              tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## SILU (Swish) activation: x * sigmoid(x) = x / (1 + exp(-x))
  ## Used in Llama, GPT-NeoX, and modern transformers
  result.shape = x.shape
  result.size = x.size
  result.data = newSeq[float64](x.size)

  for i in 0..<x.size:
    let xi = x.data[i]
    result.data[i] = xi / (1.0 + exp(-xi))

# =============================================================================
# Normalization
# =============================================================================

proc layerNormImpl*(x: tuple[data: seq[float64], shape: seq[int64], size: int64],
                    gamma: tuple[data: seq[float64], shape: seq[int64], size: int64],
                    beta: tuple[data: seq[float64], shape: seq[int64], size: int64],
                    eps: float64):
                   tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## Layer normalization
  ## output = gamma * (x - mean) / sqrt(var + eps) + beta
  result.shape = x.shape
  result.size = x.size
  result.data = newSeq[float64](x.size)

  # Compute mean
  var mean = 0.0
  for val in x.data:
    mean += val
  mean = mean / x.size.float64

  # Compute variance
  var variance = 0.0
  for val in x.data:
    let diff = val - mean
    variance += diff * diff
  variance = variance / x.size.float64

  # Normalize and scale
  let stdDev = sqrt(variance + eps)
  for i in 0..<x.size:
    let normalized = (x.data[i] - mean) / stdDev
    result.data[i] = gamma.data[i] * normalized + beta.data[i]

# =============================================================================
# Quantization (int8 GEMM)
# =============================================================================

proc quantizeToInt8*(x: seq[float64], groupSize: int): tuple[data: seq[int64], scales: seq[float64], groupSize: int] =
  ## Quantize float32 to int8 with per-group scaling
  let numGroups = (x.len + groupSize - 1) div groupSize

  result.data = newSeq[int64](x.len)
  result.scales = newSeq[float64](numGroups)
  result.groupSize = groupSize

  for g in 0..<numGroups:
    let startIdx = g * groupSize
    let endIdx = min(startIdx + groupSize, x.len)

    # Find max absolute value in group
    var maxAbs = 0.0
    for i in startIdx..<endIdx:
      maxAbs = max(maxAbs, abs(x[i]))

    # Compute scale: map maxAbs to 127
    let scale = if maxAbs > 0: maxAbs / 127.0 else: 1.0
    result.scales[g] = scale

    # Quantize values
    for i in startIdx..<endIdx:
      result.data[i] = int64(round(x[i] / scale))

proc qMatmulImpl*(a: tuple[data: seq[int64], scales: seq[float64], shape: seq[int64], size: int64, groupSize: int64],
                  b: tuple[data: seq[int64], scales: seq[float64], shape: seq[int64], size: int64, groupSize: int64]):
                 tuple[data: seq[float64], shape: seq[int64], size: int64] =
  ## Quantized int8 matrix multiplication with dequantization
  ## This is a simplified implementation; real int8 GEMM would use SIMD and kernel fusion
  let m = a.shape[0]
  let k = a.shape[1]
  let n = b.shape[1]

  result.shape = @[m, n]
  result.size = m * n
  result.data = newSeq[float64](result.size)

  # Perform int8 multiplication and accumulate
  for i in 0..<m:
    for j in 0..<n:
      var acc = 0'i64
      for p in 0..<k:
        acc += a.data[i * k + p] * b.data[p * n + j]

      # Dequantize using scales
      let aGroup = i div a.groupSize.int
      let bGroup = j div b.groupSize.int
      let scale = a.scales[aGroup] * b.scales[bGroup]

      result.data[i * n + j] = acc.float64 * scale

# =============================================================================
# Utility Functions
# =============================================================================

proc appendImpl*[T](s: seq[T], elem: T): seq[T] =
  ## Append element to sequence (creates new sequence)
  result = s
  result.add(elem)

proc argmaxImpl*(x: seq[float64]): int64 =
  ## Return index of maximum value
  result = 0
  var maxVal = x[0]
  for i in 1..<x.len:
    if x[i] > maxVal:
      maxVal = x[i]
      result = int64(i)
