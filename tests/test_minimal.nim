## Minimal test to compare single token forward pass
## Run with: nim c -r tests/test_minimal.nim

import os, strutils, math, algorithm
import ../src/runtime/gguf
import ../src/runtime/gguf_tensors
import ../src/runtime/llm_inference

proc main() =
  echo "Minimal Forward Pass Test"
  echo "========================="

  var modelPath = "models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    modelPath = "../models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    modelPath = "scatterlm/models/tinyllama-f16.gguf"

  if not fileExists(modelPath):
    echo "Error: Model file not found"
    quit(1)

  echo "Loading model..."
  let ggufFile = loadGGUFFile(modelPath)
  let model = loadModel(modelPath, fullModel=true)
  let tokenizer = loadTokenizer(ggufFile)
  echo "Model loaded."
  echo ""

  # Test with BOS token (1)
  echo "Test 1: Forward pass with BOS token (1)"
  echo "----------------------------------------"
  let logits1 = forwardOneToken(model, 1, verbose=false)

  # Show top 10 tokens
  var topLogits: seq[tuple[idx: int, val: float32]] = @[]
  for i in 0..<logits1.len:
    topLogits.add((idx: i, val: logits1[i]))
  topLogits.sort(proc(a, b: auto): int = cmp(b.val, a.val))

  echo "Top 10 tokens after BOS:"
  for i in 0..<10:
    let tok = topLogits[i].idx
    let logit = topLogits[i].val
    let tokStr = tokenizer.decodeOne(tok).replace("\n", "\\n")
    echo "  ", i+1, ". Token ", tok, " (\"", tokStr, "\"): ", formatFloat(logit, ffDecimal, 4)
  echo ""

  # Compare with expected: after BOS, common tokens should have high logits
  # Typical first tokens: "The", "A", "I", "In", "\n", "<s>" etc.
  let commonFirstTokens = @[
    (450, "The"),
    (319, "A"),
    (306, "I"),
    (512, "In"),
    (13, "\\n"),
  ]

  echo "Logits for common first tokens:"
  for (tokId, name) in commonFirstTokens:
    if tokId < logits1.len:
      echo "  Token ", tokId, " (", name, "): ", formatFloat(logits1[tokId], ffDecimal, 4)
  echo ""

  # Test 2: Check if logits have reasonable distribution
  echo "Test 2: Logit distribution check"
  echo "--------------------------------"
  var minLogit = logits1[0]
  var maxLogit = logits1[0]
  var sumLogits = 0.0'f32
  for l in logits1:
    if l < minLogit: minLogit = l
    if l > maxLogit: maxLogit = l
    sumLogits += l

  echo "  Min logit: ", formatFloat(minLogit, ffDecimal, 4)
  echo "  Max logit: ", formatFloat(maxLogit, ffDecimal, 4)
  echo "  Mean logit: ", formatFloat(sumLogits / float32(logits1.len), ffDecimal, 4)
  echo "  Range: ", formatFloat(maxLogit - minLogit, ffDecimal, 4)
  echo ""

  # Generate just 5 tokens from BOS
  echo "Test 3: Generate 5 tokens from BOS"
  echo "-----------------------------------"
  let generated = generateWithKVCache(model, @[1], maxTokens=5, temperature=0.0, topK=1, debug=false)
  echo "Generated tokens: ", generated
  echo "Decoded: \"", tokenizer.decode(generated, skipSpecial=true), "\""
  echo ""

  echo "Done."

when isMainModule:
  main()
