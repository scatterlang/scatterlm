## Debug test for generation with KV cache
## Run with: nim c -r tests/test_generation_debug.nim

import os, times, strutils, math, algorithm
import ../src/runtime/gguf
import ../src/runtime/gguf_tensors
import ../src/runtime/llm_inference

proc main() =
  echo "════════════════════════════════════════════════════════════════"
  echo "  Generation Debug Test"
  echo "════════════════════════════════════════════════════════════════"
  echo ""

  # Find model - try multiple paths
  var modelPath = "models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    modelPath = "../models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    modelPath = "scatterlm/models/tinyllama-f16.gguf"

  if not fileExists(modelPath):
    echo "Error: Model file not found"
    echo "Please ensure tinyllama-f16.gguf is in the models/ directory"
    quit(1)

  echo "Loading model from: ", modelPath
  let startTime = cpuTime()

  # Load model with all layers
  let ggufFile = loadGGUFFile(modelPath)
  let model = loadModel(modelPath, fullModel=true)
  let tokenizer = loadTokenizer(ggufFile)

  let loadTime = cpuTime() - startTime
  echo "Model loaded in ", formatFloat(loadTime, ffDecimal, 2), " seconds"
  echo ""

  # Debug: Check embedding and weight values
  echo "Debug: Checking embedding and weight values..."
  var embNorm = 0.0'f32
  let testTokId = 450  # "The"
  for i in 0..<100:  # First 100 dims
    let val = model.embeddings[testTokId * model.config.embedDim + i]
    embNorm += val * val
  embNorm = sqrt(embNorm)
  echo "  Embedding[450] first 100 dims norm: ", formatFloat(embNorm, ffDecimal, 4)
  echo "  Embedding[450][0..4]: ", model.embeddings[testTokId * model.config.embedDim + 0], ", ",
       model.embeddings[testTokId * model.config.embedDim + 1], ", ",
       model.embeddings[testTokId * model.config.embedDim + 2], ", ",
       model.embeddings[testTokId * model.config.embedDim + 3], ", ",
       model.embeddings[testTokId * model.config.embedDim + 4]

  # Check wq weights
  var wqNorm = 0.0'f32
  for i in 0..<100:
    let val = model.layers[0].attn.wq[i]
    wqNorm += val * val
  wqNorm = sqrt(wqNorm)
  echo "  WQ[0] first 100 elements norm: ", formatFloat(wqNorm, ffDecimal, 4)
  echo "  WQ[0][0..4]: ", model.layers[0].attn.wq[0], ", ",
       model.layers[0].attn.wq[1], ", ",
       model.layers[0].attn.wq[2], ", ",
       model.layers[0].attn.wq[3], ", ",
       model.layers[0].attn.wq[4]

  # Check attn_norm weights (RMSNorm) - print tensor info
  echo "  GGUF dataOffset: ", ggufFile.dataOffset
  let attnNormIdx = findTensorByName(ggufFile.tensorInfo, "blk.0.attn_norm.weight")
  if attnNormIdx >= 0:
    let info = ggufFile.tensorInfo[attnNormIdx]
    echo "  attn_norm tensor info:"
    echo "    Type: ", info.ggmlType
    echo "    Dims: ", info.dims
    echo "    Relative offset: ", info.offset
    echo "    Absolute offset: ", ggufFile.dataOffset + info.offset
    echo "    Expected (from gguf lib): 262880160"

  var normNorm = 0.0'f32
  for i in 0..<100:
    let val = model.layers[0].attnNorm[i]
    normNorm += val * val
  normNorm = sqrt(normNorm)
  echo "  attnNorm[0] first 100 elements norm: ", formatFloat(normNorm, ffDecimal, 4)
  echo "  attnNorm[0][0..4]: ", model.layers[0].attnNorm[0], ", ",
       model.layers[0].attnNorm[1], ", ",
       model.layers[0].attnNorm[2], ", ",
       model.layers[0].attnNorm[3], ", ",
       model.layers[0].attnNorm[4]

  # Also check WQ tensor info
  let wqIdx = findTensorByName(ggufFile.tensorInfo, "blk.0.attn_q.weight")
  if wqIdx >= 0:
    let info = ggufFile.tensorInfo[wqIdx]
    echo "  attn_q.weight tensor info:"
    echo "    Type: ", info.ggmlType
    echo "    Dims: ", info.dims

  # Check WQ total size (to verify dimensions)
  echo "  WQ total elements: ", model.layers[0].attn.wq.len
  echo "  WK total elements: ", model.layers[0].attn.wk.len
  echo "  Expected WQ: ", model.config.embedDim * model.config.embedDim
  echo "  Expected WK: ", model.config.embedDim * model.config.nHeadKV * (model.config.embedDim div model.config.nHeads)
  echo ""

  # Simple prompt - just complete from BOS
  let prompt = "Paris"
  echo "Simple prompt: \"", prompt, "\""
  echo ""

  # Encode prompt
  let promptTokens = tokenizer.encode(prompt, addBos=true)
  echo "Encoded tokens: ", promptTokens
  echo "Decoded: ", tokenizer.decode(promptTokens, skipSpecial=false)
  echo ""

  # First, let's test single token forward pass and check logits
  echo "Testing single token forward (greedy, no KV cache)..."
  let testToken = promptTokens[^1]  # Last token before generation
  echo "  Input token: ", testToken, " (\"", tokenizer.decodeOne(testToken), "\")"

  # Get embedding (column-major: emb[dim, token] = data[dim + token * embedDim])
  var x = newSeq[float32](model.config.embedDim)
  for dim in 0..<model.config.embedDim:
    x[dim] = model.embeddings[dim + testToken * model.config.embedDim]
  var xNorm = 0.0'f32
  for i in 0..<min(100, x.len):
    xNorm += x[i] * x[i]
  echo "  Embedding norm (first 100): ", formatFloat(sqrt(xNorm), ffDecimal, 4)
  echo "  Embedding[0..4]: ", x[0], ", ", x[1], ", ", x[2], ", ", x[3], ", ", x[4]

  # Run full forward pass
  let logits = forwardOneToken(model, testToken, verbose=false)
  echo "  Output logits computed"

  # Find top 5 predictions
  var topLogits: seq[tuple[idx: int, val: float32]] = @[]
  for i in 0..<logits.len:
    topLogits.add((idx: i, val: logits[i]))
  topLogits.sort(proc(a, b: auto): int = cmp(b.val, a.val))

  echo "  Top 5 predicted tokens:"
  for i in 0..<5:
    let tok = topLogits[i].idx
    let logit = topLogits[i].val
    echo "    ", i+1, ". Token ", tok, " (", tokenizer.decodeOne(tok), "): logit=", formatFloat(logit, ffDecimal, 4)
  echo ""

  # Generate with debug - try greedy decoding
  echo "Starting generation with GREEDY decoding (temp=0)..."
  echo "════════════════════════════════════════════════════════════════"
  let generated = generateWithKVCache(model, promptTokens,
                                       maxTokens=20,
                                       temperature=0.0,  # Greedy - pick highest logit
                                       topK=1,
                                       debug=false)  # Disable attention debug
  echo "════════════════════════════════════════════════════════════════"
  echo ""

  # Decode output
  let outputText = tokenizer.decode(generated, skipSpecial=true)
  echo "Generated text: \"", outputText, "\""
  echo ""

  # Show token-by-token output
  echo "Token breakdown:"
  for i, token in generated:
    let tokenText = tokenizer.decodeOne(token)
    let marker = if i < promptTokens.len: "[prompt]" else: "[gen]"
    echo "  ", marker, " [", i, "] Token ", token, ": \"", tokenText, "\""
  echo ""

  echo "════════════════════════════════════════════════════════════════"
  echo "  Debug Test Complete"
  echo "════════════════════════════════════════════════════════════════"

when isMainModule:
  main()
