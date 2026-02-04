## Debug Q projection computation
import os, math
import ../src/runtime/gguf
import ../src/runtime/gguf_tensors
import ../src/runtime/llm_inference
import ../src/runtime/math_ops

proc main() =
  echo "Debugging Q Projection"
  echo "======================"
  echo ""

  var modelPath = "models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    modelPath = "../models/tinyllama-f16.gguf"

  let gguf = loadGGUFFile(modelPath)
  let model = loadModel(modelPath, fullModel=false)  # Just layer 0
  let config = model.config

  echo "Model config:"
  echo "  embedDim: ", config.embedDim
  echo "  nHeads: ", config.nHeads
  echo "  headDim: ", config.embedDim div config.nHeads
  echo ""

  # Get BOS embedding
  let tokenId = 1
  var x = embedTokenFromModel(model, tokenId)

  echo "BOS embedding (first 10):"
  for i in 0..<10:
    echo "  x[", i, "] = ", x[i]
  echo ""

  # Compute x norm
  var xNorm = 0.0'f32
  for i in 0..<x.len:
    xNorm += x[i] * x[i]
  xNorm = sqrt(xNorm)
  echo "Embedding L2 norm: ", xNorm
  echo ""

  # Apply RMSNorm
  var xNormed = newSeq[float32](config.embedDim)
  rmsnormImpl(cast[ptr UncheckedArray[float32]](addr x[0]),
              cast[ptr UncheckedArray[float32]](addr model.layers[0].attnNorm[0]),
              cast[ptr UncheckedArray[float32]](addr xNormed[0]),
              config.embedDim, config.normEps)

  echo "After RMSNorm (first 10):"
  for i in 0..<10:
    echo "  xNormed[", i, "] = ", xNormed[i]
  echo ""

  # Compute RMSNormed L2 norm
  var xNormedNorm = 0.0'f32
  for i in 0..<xNormed.len:
    xNormedNorm += xNormed[i] * xNormed[i]
  xNormedNorm = sqrt(xNormedNorm)
  echo "RMSNormed L2 norm: ", xNormedNorm
  echo ""

  # Check norm weights
  echo "attn_norm weights (first 10):"
  for i in 0..<10:
    echo "  norm[", i, "] = ", model.layers[0].attnNorm[i]
  echo ""

  # Now compute Q projection manually
  echo "Computing Q projection..."
  let wq = model.layers[0].attn.wq

  echo "Wq stats:"
  var wqMin = wq[0]
  var wqMax = wq[0]
  var wqSum = 0.0'f32
  for v in wq:
    wqSum += v
    if v < wqMin: wqMin = v
    if v > wqMax: wqMax = v
  echo "  Mean: ", wqSum / float32(wq.len)
  echo "  Min: ", wqMin
  echo "  Max: ", wqMax
  echo ""

  # Test two different indexing conventions
  echo "Testing Q projection with two indexing conventions:"
  echo ""

  # Convention A: W[in, out] = data[in + out * in_features]
  # q[out] = sum_in(x[in] * W[in, out]) = sum_in(x[in] * data[in + out * embedDim])
  var qA = newSeq[float32](config.embedDim)
  for out_idx in 0..<config.embedDim:
    var sum = 0.0'f32
    for in_idx in 0..<config.embedDim:
      sum += xNormed[in_idx] * wq[in_idx + out_idx * config.embedDim]
    qA[out_idx] = sum

  echo "Convention A: W[in, out] = data[in + out * embedDim]"
  echo "  Q (first 10):"
  for i in 0..<10:
    echo "    q[", i, "] = ", qA[i]
  var qA_norm = 0.0'f32
  for v in qA:
    qA_norm += v * v
  echo "  Q L2 norm: ", sqrt(qA_norm)
  echo ""

  # Convention B: W[out, in] = data[out + in * out_features]
  # q[out] = sum_in(x[in] * W[out, in]) = sum_in(x[in] * data[out + in * embedDim])
  var qB = newSeq[float32](config.embedDim)
  for out_idx in 0..<config.embedDim:
    var sum = 0.0'f32
    for in_idx in 0..<config.embedDim:
      sum += xNormed[in_idx] * wq[out_idx + in_idx * config.embedDim]
    qB[out_idx] = sum

  echo "Convention B: W[out, in] = data[out + in * embedDim]"
  echo "  Q (first 10):"
  for i in 0..<10:
    echo "    q[", i, "] = ", qB[i]
  var qB_norm = 0.0'f32
  for v in qB:
    qB_norm += v * v
  echo "  Q L2 norm: ", sqrt(qB_norm)
  echo ""

  echo "Done."

when isMainModule:
  main()
