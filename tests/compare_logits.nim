## Compare logits output with llama-cpp reference
## llama-cpp produces:
##   Top token after BOS: 529 ' <' with logit 10.82
##   Logits range: [-20.14, 10.82]

import os, math, algorithm, strutils
import ../src/runtime/gguf
import ../src/runtime/gguf_tensors
import ../src/runtime/llm_inference

proc main() =
  echo "Comparing Nim logits with llama-cpp reference"
  echo "=============================================="
  echo ""

  var modelPath = "models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    modelPath = "../models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    echo "Error: Model file not found"
    quit(1)

  echo "Loading model..."
  let gguf = loadGGUFFile(modelPath)
  let model = loadModel(modelPath, fullModel=true)
  let tokenizer = loadTokenizer(gguf)
  echo "Model loaded."
  echo ""

  # Test BOS token
  let tokenId = 1  # BOS
  echo "Computing forward pass for BOS token (", tokenId, ")..."
  echo ""

  let logits = forwardOneToken(model, tokenId, verbose=false)

  # Compute logits stats
  var minLogit = logits[0]
  var maxLogit = logits[0]
  for v in logits:
    if v < minLogit: minLogit = v
    if v > maxLogit: maxLogit = v

  echo "Nim logits:"
  echo "  Range: [", formatFloat(minLogit, ffDecimal, 4), ", ", formatFloat(maxLogit, ffDecimal, 4), "]"
  echo ""

  # Find top 10 tokens
  var indexed: seq[tuple[idx: int, val: float32]] = @[]
  for i in 0..<logits.len:
    indexed.add((idx: i, val: logits[i]))
  indexed.sort(proc(a, b: auto): int = cmp(b.val, a.val))

  echo "Top 10 tokens (Nim):"
  for i in 0..<min(10, indexed.len):
    let tok = indexed[i].idx
    let logit = indexed[i].val
    let tokenStr = tokenizer.decodeOne(tok)
    echo "  ", i+1, ". Token ", tok, ": logit=", formatFloat(logit, ffDecimal, 4), " '", tokenStr, "'"
  echo ""

  echo "llama-cpp reference:"
  echo "  Range: [-20.1406, 10.8191]"
  echo "  Top token: 529 ' <' logit=10.8191"
  echo ""

  if indexed[0].idx == 529:
    echo "✓ Top token MATCHES llama-cpp!"
  else:
    echo "✗ Top token MISMATCH - expected 529, got ", indexed[0].idx

  let logitDiff = abs(indexed[0].val - 10.8191)
  if logitDiff < 0.1:
    echo "✓ Top logit value close to llama-cpp (diff=", formatFloat(logitDiff, ffDecimal, 4), ")"
  else:
    echo "✗ Top logit MISMATCH - expected 10.8191, got ", formatFloat(indexed[0].val, ffDecimal, 4)

when isMainModule:
  main()
