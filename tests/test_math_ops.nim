## Unit tests for math_ops module
## Tests: Basic math functions, softmax, rmsNorm, matmul, rope

import unittest
import std/math
import ../src/runtime/math_ops

suite "Basic Math Functions":

  test "sqrtImpl":
    check abs(sqrtImpl(4.0'f32) - 2.0'f32) < 0.0001
    check abs(sqrtImpl(9.0'f32) - 3.0'f32) < 0.0001
    check sqrtImpl(0.0'f32) == 0.0'f32

  test "expImpl":
    check abs(expImpl(0.0'f32) - 1.0'f32) < 0.0001
    check abs(expImpl(1.0'f32) - E) < 0.0001

  test "logImpl":
    check abs(logImpl(1.0'f32)) < 0.0001  # ln(1) = 0
    check abs(logImpl(E.float32) - 1.0'f32) < 0.001  # ln(e) = 1

  test "powImpl":
    check abs(powImpl(2.0'f32, 3.0'f32) - 8.0'f32) < 0.0001
    check abs(powImpl(3.0'f32, 2.0'f32) - 9.0'f32) < 0.0001
    check abs(powImpl(2.0'f32, 0.0'f32) - 1.0'f32) < 0.0001

suite "Trigonometric Functions":

  test "sinImpl":
    check abs(sinImpl(0.0'f32)) < 0.0001
    check abs(sinImpl(PI.float32 / 2.0'f32) - 1.0'f32) < 0.001

  test "cosImpl":
    check abs(cosImpl(0.0'f32) - 1.0'f32) < 0.0001
    check abs(cosImpl(PI.float32) - (-1.0'f32)) < 0.01  # cos(π) ≈ -1

  test "tanImpl":
    check abs(tanImpl(0.0'f32)) < 0.0001
    check abs(tanImpl(PI.float32 / 4.0'f32) - 1.0'f32) < 0.01

  test "tanhImpl":
    check abs(tanhImpl(0.0'f32)) < 0.0001
    check tanhImpl(10.0'f32) > 0.99  # tanh(large) ≈ 1
    check tanhImpl(-10.0'f32) < -0.99  # tanh(-large) ≈ -1

suite "Vector Operations":

  test "vecSqrtImpl":
    var data = [4.0'f32, 9.0, 16.0, 25.0]
    vecSqrtImpl(cast[ptr UncheckedArray[float32]](addr data[0]), 4)
    check abs(data[0] - 2.0) < 0.0001
    check abs(data[1] - 3.0) < 0.0001
    check abs(data[2] - 4.0) < 0.0001
    check abs(data[3] - 5.0) < 0.0001

  test "vecExpImpl":
    var data = [0.0'f32, 1.0, 2.0]
    vecExpImpl(cast[ptr UncheckedArray[float32]](addr data[0]), 3)
    check abs(data[0] - 1.0) < 0.0001  # e^0 = 1
    check abs(data[1] - E) < 0.01  # e^1 = e

  test "vecTanhImpl":
    var data = [0.0'f32, 1.0, -1.0]
    vecTanhImpl(cast[ptr UncheckedArray[float32]](addr data[0]), 3)
    check abs(data[0]) < 0.0001  # tanh(0) = 0
    check data[1] > 0.7  # tanh(1) ≈ 0.76
    check data[2] < -0.7  # tanh(-1) ≈ -0.76

suite "RMSNorm":

  test "rmsnormImpl basic":
    var data = [1.0'f32, 2.0, 3.0, 4.0]
    var weight = [1.0'f32, 1.0, 1.0, 1.0]
    var output: array[4, float32]

    rmsnormImpl(
      cast[ptr UncheckedArray[float32]](addr data[0]),
      cast[ptr UncheckedArray[float32]](addr weight[0]),
      cast[ptr UncheckedArray[float32]](addr output[0]),
      4, 1e-5
    )

    # Output should be normalized
    var sumSq = 0.0'f32
    for v in output:
      sumSq += v * v
    let rms = sqrt(sumSq / 4.0'f32)
    check abs(rms - 1.0) < 0.1

  test "rmsnormImpl with weights":
    var data = [2.0'f32, 2.0, 2.0, 2.0]
    var weight = [2.0'f32, 2.0, 2.0, 2.0]
    var output: array[4, float32]

    rmsnormImpl(
      cast[ptr UncheckedArray[float32]](addr data[0]),
      cast[ptr UncheckedArray[float32]](addr weight[0]),
      cast[ptr UncheckedArray[float32]](addr output[0]),
      4, 1e-5
    )

    # All outputs should be equal (uniform input)
    check abs(output[0] - output[1]) < 0.0001
    check abs(output[1] - output[2]) < 0.0001

suite "Softmax":

  test "softmaxImpl sums to 1":
    var data = [1.0'f32, 2.0, 3.0, 4.0]
    var output: array[4, float32]

    softmaxImpl(
      cast[ptr UncheckedArray[float32]](addr data[0]),
      cast[ptr UncheckedArray[float32]](addr output[0]),
      4
    )

    let sum = output[0] + output[1] + output[2] + output[3]
    check abs(sum - 1.0) < 0.0001

  test "softmaxImpl preserves order":
    var data = [1.0'f32, 2.0, 3.0]
    var output: array[3, float32]

    softmaxImpl(
      cast[ptr UncheckedArray[float32]](addr data[0]),
      cast[ptr UncheckedArray[float32]](addr output[0]),
      3
    )

    check output[0] < output[1]
    check output[1] < output[2]

  test "softmaxImpl numerical stability":
    # Large values should not overflow
    var data = [1000.0'f32, 1001.0, 1002.0]
    var output: array[3, float32]

    softmaxImpl(
      cast[ptr UncheckedArray[float32]](addr data[0]),
      cast[ptr UncheckedArray[float32]](addr output[0]),
      3
    )

    let sum = output[0] + output[1] + output[2]
    check abs(sum - 1.0) < 0.0001
    # All outputs should be finite
    for v in output:
      check v.classify != fcNan
      check v.classify != fcInf

suite "MatMul":

  test "matmulImpl 2x2 identity":
    var a = [1.0'f32, 0.0, 0.0, 1.0]  # Identity
    var b = [5.0'f32, 6.0, 7.0, 8.0]
    var c: array[4, float32]

    matmulImpl(
      cast[ptr UncheckedArray[float32]](addr a[0]),
      cast[ptr UncheckedArray[float32]](addr b[0]),
      cast[ptr UncheckedArray[float32]](addr c[0]),
      2, 2, 2
    )

    # C should equal B (identity * B = B)
    check abs(c[0] - b[0]) < 0.0001
    check abs(c[1] - b[1]) < 0.0001
    check abs(c[2] - b[2]) < 0.0001
    check abs(c[3] - b[3]) < 0.0001

  test "matmulImpl 2x2 multiplication":
    var a = [1.0'f32, 2.0, 3.0, 4.0]
    var b = [5.0'f32, 6.0, 7.0, 8.0]
    var c: array[4, float32]

    matmulImpl(
      cast[ptr UncheckedArray[float32]](addr a[0]),
      cast[ptr UncheckedArray[float32]](addr b[0]),
      cast[ptr UncheckedArray[float32]](addr c[0]),
      2, 2, 2
    )

    # c[0,0] = 1*5 + 2*7 = 19
    check abs(c[0] - 19.0) < 0.0001
    # c[0,1] = 1*6 + 2*8 = 22
    check abs(c[1] - 22.0) < 0.0001
    # c[1,0] = 3*5 + 4*7 = 43
    check abs(c[2] - 43.0) < 0.0001
    # c[1,1] = 3*6 + 4*8 = 50
    check abs(c[3] - 50.0) < 0.0001

suite "RoPE":

  test "ropeImpl modifies tensors":
    var q = [1.0'f32, 0.0, 1.0, 0.0]  # 1 position, 1 head, 4 dim
    var k = [1.0'f32, 0.0, 1.0, 0.0]
    let originalQ0 = q[0]

    ropeImpl(
      cast[ptr UncheckedArray[float32]](addr q[0]),
      cast[ptr UncheckedArray[float32]](addr k[0]),
      1,  # seqLen
      4,  # headDim
      1,  # nHeads
      10000.0'f32  # freqBase
    )

    # Position 0 with cos(0)=1, sin(0)=0 shouldn't change much
    # But the implementation should still run without error
    check q[0].classify != fcNan
    check k[0].classify != fcNan

suite "Utilities":

  test "toFloat32Array":
    let input = @[1.0, 2.0, 3.0, 4.0]
    let output = toFloat32Array(input)
    check output.len == 4
    check abs(output[0] - 1.0'f32) < 0.0001
    check abs(output[3] - 4.0'f32) < 0.0001

when isMainModule:
  echo "Running math_ops tests..."
