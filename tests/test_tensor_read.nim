## Verify tensor data reading is correct
## Run with: nim c -r tests/test_tensor_read.nim

import os, streams, strutils
import ../src/runtime/gguf
import ../src/runtime/gguf_tensors

proc main() =
  echo "Verifying Tensor Reading"
  echo "========================"

  var modelPath = "models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    modelPath = "../models/tinyllama-f16.gguf"

  if not fileExists(modelPath):
    echo "Error: Model file not found"
    quit(1)

  let gguf = loadGGUFFile(modelPath)
  echo "Data offset: ", gguf.dataOffset, " (0x", toHex(gguf.dataOffset), ")"
  echo ""

  # Check attn_norm tensor
  let normIdx = findTensorByName(gguf.tensorInfo, "blk.0.attn_norm.weight")
  if normIdx >= 0:
    let info = gguf.tensorInfo[normIdx]
    echo "blk.0.attn_norm.weight:"
    echo "  Type: ", info.ggmlType
    echo "  Dims: ", info.dims
    echo "  Relative offset: ", info.offset
    echo "  Absolute offset: ", gguf.dataOffset + info.offset

    # Calculate what the absolute byte offset should be
    let absOffset = gguf.dataOffset + info.offset
    echo "  Expected bytes at offset: 2048 * 4 = 8192 bytes"

    # Load with our function
    let data = loadTensorData(modelPath, info, gguf.dataOffset)
    echo "  Loaded elements: ", data.len
    echo "  First 10 values: ", data[0..9]

    # Calculate statistics
    var sum = 0.0'f32
    var minVal = data[0]
    var maxVal = data[0]
    for v in data:
      sum += v
      if v < minVal: minVal = v
      if v > maxVal: maxVal = v
    echo "  Mean: ", sum / float32(data.len)
    echo "  Min: ", minVal
    echo "  Max: ", maxVal

    # Now manually read the bytes to verify
    echo ""
    echo "  Manual byte read verification:"
    let f = open(modelPath, fmRead)
    f.setFilePos(int64(absOffset))
    var buffer = newSeq[float32](10)
    discard f.readBuffer(addr buffer[0], 40)
    f.close()
    echo "  First 10 values (direct read): ", buffer

  echo ""

  # Check output_norm
  let outNormIdx = findTensorByName(gguf.tensorInfo, "output_norm.weight")
  if outNormIdx >= 0:
    let info = gguf.tensorInfo[outNormIdx]
    echo "output_norm.weight:"
    let data = loadTensorData(modelPath, info, gguf.dataOffset)
    echo "  Loaded elements: ", data.len
    echo "  First 10 values: ", data[0..9]
    var sum = 0.0'f32
    for v in data:
      sum += v
    echo "  Mean: ", sum / float32(data.len)
  echo ""

  # Also check embeddings
  let embIdx = findTensorByName(gguf.tensorInfo, "token_embd.weight")
  if embIdx >= 0:
    let info = gguf.tensorInfo[embIdx]
    echo "token_embd.weight:"
    echo "  Type: ", info.ggmlType
    echo "  Dims: ", info.dims
    echo "  Relative offset: ", info.offset
    echo "  Absolute offset: ", gguf.dataOffset + info.offset

    # Load first 100 elements
    let data = loadTensorData(modelPath, info, gguf.dataOffset)
    echo "  Loaded elements: ", data.len
    echo "  First 10 values: ", data[0..9]

    # Check embedding for token 1 (BOS) - should be at indices 1*2048 = 2048
    # But with GGUF dims=[2048, 32000], token embeddings should be at index token*2048
    echo ""
    echo "  Token 1 (BOS) embedding (first 5 dims):"
    for i in 0..<5:
      echo "    dim ", i, ": ", data[i + 1 * 2048]

    echo ""
    echo "  Token 450 (The) embedding (first 5 dims):"
    for i in 0..<5:
      echo "    dim ", i, ": ", data[i + 450 * 2048]

when isMainModule:
  main()
