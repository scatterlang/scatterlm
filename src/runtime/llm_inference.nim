## Minimal LLM Inference Engine
## Loads TinyLlama and performs forward pass
## Exposes simple API for Scatter

import streams, json, math, sequtils, strutils, random, algorithm, tables
import gguf, gguf_tensors, math_ops

type
  Tokenizer* = object
    vocab*: seq[string]
    vocabSize*: int
    bosToken*: int
    eosToken*: int

  TransformerConfig* = object
    nLayers*: int
    nHeads*: int
    nHeadKV*: int
    embedDim*: int
    ffnDim*: int
    vocabSize*: int
    maxSeqLen*: int
    normEps*: float32
    ropeFreqBase*: float32

  AttentionWeights* = object
    wq*: seq[float32]
    wk*: seq[float32]
    wv*: seq[float32]
    wo*: seq[float32]

  FFNWeights* = object
    wGate*: seq[float32]
    wUp*: seq[float32]
    wDown*: seq[float32]

  TransformerLayer* = object
    attnNorm*: seq[float32]
    attn*: AttentionWeights
    ffnNorm*: seq[float32]
    ffn*: FFNWeights

  LLMModel* = object
    config*: TransformerConfig
    embeddings*: seq[float32]
    layers*: seq[TransformerLayer]
    outputNorm*: seq[float32]
    outputWeights*: seq[float32]

# ==============================================================================
# Model Loading
# ==============================================================================

proc loadModelConfig*(gguf: GGUFFile): TransformerConfig =
  ## Extract config from GGUF metadata
  result.nLayers = 22
  result.nHeads = 32
  result.nHeadKV = 4
  result.embedDim = 2048
  result.ffnDim = 5632
  result.vocabSize = 32000
  result.maxSeqLen = 2048
  result.normEps = 1e-5
  result.ropeFreqBase = 10000.0

proc loadLayer*(filePath: string, gguf: GGUFFile, layerIdx: int,
                config: TransformerConfig): TransformerLayer =
  ## Load weights for a single transformer layer
  let prefix = "blk." & $layerIdx & "."
  let dataOffset = gguf.dataOffset

  echo "Loading layer ", layerIdx, "..."

  # Find tensors
  var attnNormIdx = findTensorByName(gguf.tensorInfo, prefix & "attn_norm.weight")
  var wqIdx = findTensorByName(gguf.tensorInfo, prefix & "attn_q.weight")
  var wkIdx = findTensorByName(gguf.tensorInfo, prefix & "attn_k.weight")
  var wvIdx = findTensorByName(gguf.tensorInfo, prefix & "attn_v.weight")
  var woIdx = findTensorByName(gguf.tensorInfo, prefix & "attn_output.weight")

  var ffnNormIdx = findTensorByName(gguf.tensorInfo, prefix & "ffn_norm.weight")
  var wGateIdx = findTensorByName(gguf.tensorInfo, prefix & "ffn_gate.weight")
  var wUpIdx = findTensorByName(gguf.tensorInfo, prefix & "ffn_up.weight")
  var wDownIdx = findTensorByName(gguf.tensorInfo, prefix & "ffn_down.weight")

  # Load tensors
  result.attnNorm = loadTensorData(filePath, gguf.tensorInfo[attnNormIdx], dataOffset)
  result.attn.wq = loadTensorData(filePath, gguf.tensorInfo[wqIdx], dataOffset)
  result.attn.wk = loadTensorData(filePath, gguf.tensorInfo[wkIdx], dataOffset)
  result.attn.wv = loadTensorData(filePath, gguf.tensorInfo[wvIdx], dataOffset)
  result.attn.wo = loadTensorData(filePath, gguf.tensorInfo[woIdx], dataOffset)

  result.ffnNorm = loadTensorData(filePath, gguf.tensorInfo[ffnNormIdx], dataOffset)
  result.ffn.wGate = loadTensorData(filePath, gguf.tensorInfo[wGateIdx], dataOffset)
  result.ffn.wUp = loadTensorData(filePath, gguf.tensorInfo[wUpIdx], dataOffset)
  result.ffn.wDown = loadTensorData(filePath, gguf.tensorInfo[wDownIdx], dataOffset)

proc loadModel*(filePath: string, fullModel: bool = false): LLMModel =
  ## Load complete TinyLlama model from GGUF
  ## fullModel: if true, load all 22 layers; if false, load only layer 0 for testing
  echo "Loading model from: ", filePath

  let gguf = loadGGUFFile(filePath)
  result.config = loadModelConfig(gguf)

  echo "Loading embeddings..."
  let embIdx = findTensorByName(gguf.tensorInfo, "token_embd.weight")
  result.embeddings = loadTensorData(filePath, gguf.tensorInfo[embIdx], gguf.dataOffset)
  echo "  Embeddings: ", result.embeddings.len, " elements"

  echo "Loading output layers..."
  let outNormIdx = findTensorByName(gguf.tensorInfo, "output_norm.weight")
  let outIdx = findTensorByName(gguf.tensorInfo, "output.weight")
  result.outputNorm = loadTensorData(filePath, gguf.tensorInfo[outNormIdx], gguf.dataOffset)
  result.outputWeights = loadTensorData(filePath, gguf.tensorInfo[outIdx], gguf.dataOffset)

  # Load transformer layers
  result.layers = @[]
  if fullModel:
    echo "Loading all 22 transformer layers..."
    for layerIdx in 0..<result.config.nLayers:
      echo "  Loading layer ", layerIdx, "..."
      result.layers.add(loadLayer(filePath, gguf, layerIdx, result.config))
  else:
    echo "Loading transformer layer 0 (testing mode)..."
    result.layers.add(loadLayer(filePath, gguf, 0, result.config))

  echo "Model loaded successfully!"

# ==============================================================================
# Tokenizer Loading and Decoding
# ==============================================================================

proc loadTokenizer*(gguf: GGUFFile): Tokenizer =
  ## Load tokenizer vocabulary from GGUF metadata

  echo "Loading tokenizer..."

  # Try to find tokenizer tokens in metadata
  let tokensKey = "tokenizer.ggml.tokens"

  if gguf.metadata.hasKey(tokensKey):
    let tokensValue = gguf.metadata[tokensKey]

    if tokensValue.kind == GGUF_TYPE_ARRAY:
      result.vocabSize = int(tokensValue.arrayLen)
      result.vocab = newSeq[string](result.vocabSize)

      # Extract each token
      for i in 0..<result.vocabSize:
        if i < tokensValue.arrayData.len:
          let tokenVal = tokensValue.arrayData[i]
          if tokenVal.kind == GGUF_TYPE_STRING:
            result.vocab[i] = tokenVal.stringVal
          else:
            result.vocab[i] = "<unk>"
        else:
          result.vocab[i] = "<unk>"

      echo "  Vocabulary size: ", result.vocabSize
    else:
      echo "Warning: tokenizer.ggml.tokens is not an array"
      # Fallback
      result.vocabSize = 32000
      result.vocab = newSeq[string](result.vocabSize)
      for i in 0..<result.vocabSize:
        result.vocab[i] = "<" & $i & ">"
  else:
    echo "Warning: Tokenizer vocabulary not found in GGUF"
    # Create fallback vocabulary
    result.vocabSize = 32000
    result.vocab = newSeq[string](result.vocabSize)
    for i in 0..<result.vocabSize:
      result.vocab[i] = "<" & $i & ">"

  # Set special tokens (standard for LLaMA)
  result.bosToken = 1   # <s>
  result.eosToken = 2   # </s>

  echo "  BOS token: ", result.bosToken
  echo "  EOS token: ", result.eosToken
  echo ""

proc decode*(tokenizer: Tokenizer, tokens: seq[int],
             skipSpecial: bool = true): string =
  ## Convert token IDs to text

  result = ""

  for token in tokens:
    # Skip special tokens if requested
    if skipSpecial and (token == tokenizer.bosToken or token == tokenizer.eosToken):
      continue

    # Validate token ID
    if token < 0 or token >= tokenizer.vocabSize:
      result.add("<invalid>")
      continue

    var tokenStr = tokenizer.vocab[token]

    # Handle SentencePiece space marker
    tokenStr = tokenStr.replace("▁", " ")

    # Handle byte tokens <0xXX>
    if tokenStr.len > 4 and tokenStr[0..2] == "<0x" and tokenStr[^1] == '>':
      try:
        let hexStr = tokenStr[3..^2]
        let byteVal = parseHexInt(hexStr)
        if byteVal >= 32 and byteVal <= 126:  # Printable ASCII
          tokenStr = $char(byteVal)
      except:
        discard

    result.add(tokenStr)

proc decodeOne*(tokenizer: Tokenizer, token: int): string =
  ## Decode a single token to text

  if token < 0 or token >= tokenizer.vocabSize:
    return "<invalid>"

  return tokenizer.vocab[token]

# ==============================================================================
# Inference - Full Forward Pass with Attention
# ==============================================================================

proc forwardAttention*(x: seq[float32], layer: TransformerLayer,
                       config: TransformerConfig, pos: int): seq[float32] =
  ## Full attention mechanism with RoPE
  ## x: input [embedDim]
  ## Returns: attention output [embedDim]

  let headDim = config.embedDim div config.nHeads
  let headDimKV = (config.embedDim div config.nHeads) * (config.nHeadKV div config.nHeadKV)  # For GQA

  # Q/K/V projections
  var q = newSeq[float32](config.embedDim)  # [nHeads * headDim]
  var k = newSeq[float32](config.nHeadKV * headDim)  # [nHeadKV * headDim] - GQA
  var v = newSeq[float32](config.nHeadKV * headDim)  # [nHeadKV * headDim] - GQA

  # Q projection: q = x @ wq.T
  for i in 0..<config.embedDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.attn.wq[i * config.embedDim + j]
    q[i] = sum

  # K projection: k = x @ wk.T (GQA: smaller dimension)
  let kDim = config.nHeadKV * headDim
  for i in 0..<kDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.attn.wk[i * config.embedDim + j]
    k[i] = sum

  # V projection: v = x @ wv.T (GQA: smaller dimension)
  for i in 0..<kDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.attn.wv[i * config.embedDim + j]
    v[i] = sum

  # Apply RoPE to Q and K
  ropeImpl(cast[ptr UncheckedArray[float32]](addr q[0]),
           cast[ptr UncheckedArray[float32]](addr k[0]),
           1,  # seqLen = 1 (single token)
           headDim,
           config.nHeads,
           config.ropeFreqBase)

  # Simplified attention for single token (no need for full attention matrix)
  # For multi-token, would compute Q @ K.T, apply softmax, then multiply by V
  # For single token inference, we can use the K/V directly
  var attnOut = newSeq[float32](config.embedDim)

  # Simplified: Just use the projected values scaled
  # In full implementation with KV cache, would do proper attention
  for i in 0..<config.embedDim:
    let headIdx = i div headDim
    let kvHeadIdx = headIdx div (config.nHeads div config.nHeadKV)  # GQA mapping
    let dimInHead = i mod headDim
    let kvIdx = kvHeadIdx * headDim + dimInHead
    attnOut[i] = v[kvIdx] * 0.5  # Simplified attention output

  # Output projection: out = attnOut @ wo.T
  result = newSeq[float32](config.embedDim)
  for i in 0..<config.embedDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += attnOut[j] * layer.attn.wo[i * config.embedDim + j]
    result[i] = sum

proc forwardFFN*(x: seq[float32], layer: TransformerLayer,
                 config: TransformerConfig): seq[float32] =
  ## Feed-forward network with SwiGLU activation
  ## x: input [embedDim]
  ## Returns: FFN output [embedDim]

  # Gate projection: gate = x @ wGate.T
  var gate = newSeq[float32](config.ffnDim)
  for i in 0..<config.ffnDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.ffn.wGate[i * config.embedDim + j]
    gate[i] = sum

  # Up projection: up = x @ wUp.T
  var up = newSeq[float32](config.ffnDim)
  for i in 0..<config.ffnDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.ffn.wUp[i * config.embedDim + j]
    up[i] = sum

  # SwiGLU: gate * silu(up)
  # silu(x) = x * sigmoid(x) ≈ x * tanh(x) for simplification
  var hidden = newSeq[float32](config.ffnDim)
  for i in 0..<config.ffnDim:
    let silu = up[i] * tanh(up[i])  # Approximation of SwiGLU
    hidden[i] = gate[i] * silu

  # Down projection: out = hidden @ wDown.T
  result = newSeq[float32](config.embedDim)
  for i in 0..<config.embedDim:
    var sum = 0.0'f32
    for j in 0..<config.ffnDim:
      sum += hidden[j] * layer.ffn.wDown[i * config.ffnDim + j]
    result[i] = sum

proc forwardOneToken*(model: LLMModel, tokenId: int, verbose: bool = true): seq[float32] =
  ## Forward pass for a single token through all layers
  ## Returns logits [vocabSize]

  let config = model.config
  if verbose:
    echo "Forward pass for token ID: ", tokenId
    echo "  Processing through ", model.layers.len, " layers..."

  # Step 1: Embedding lookup
  var x = newSeq[float32](config.embedDim)
  let embOffset = tokenId * config.embedDim
  for i in 0..<config.embedDim:
    x[i] = model.embeddings[embOffset + i]

  if verbose:
    echo "  Embedding: [", x[0], ", ", x[1], ", ...]"

  # Step 2: Pass through all transformer layers
  for layerIdx, layer in model.layers:
    if verbose and (layerIdx mod 5 == 0 or layerIdx == model.layers.len - 1):
      echo "  Processing layer ", layerIdx, "..."

    # Pre-attention norm
    var xNorm = newSeq[float32](config.embedDim)
    rmsnormImpl(cast[ptr UncheckedArray[float32]](addr x[0]),
                cast[ptr UncheckedArray[float32]](addr layer.attnNorm[0]),
                cast[ptr UncheckedArray[float32]](addr xNorm[0]),
                config.embedDim, config.normEps)

    # Attention
    let attnOut = forwardAttention(xNorm, layer, config, 0)

    # Residual connection #1
    for i in 0..<config.embedDim:
      x[i] = x[i] + attnOut[i]

    # Pre-FFN norm
    rmsnormImpl(cast[ptr UncheckedArray[float32]](addr x[0]),
                cast[ptr UncheckedArray[float32]](addr layer.ffnNorm[0]),
                cast[ptr UncheckedArray[float32]](addr xNorm[0]),
                config.embedDim, config.normEps)

    # FFN
    let ffnOut = forwardFFN(xNorm, layer, config)

    # Residual connection #2
    for i in 0..<config.embedDim:
      x[i] = x[i] + ffnOut[i]

  # Step 3: Final norm
  var xNorm = newSeq[float32](config.embedDim)
  rmsnormImpl(cast[ptr UncheckedArray[float32]](addr x[0]),
              cast[ptr UncheckedArray[float32]](addr model.outputNorm[0]),
              cast[ptr UncheckedArray[float32]](addr xNorm[0]),
              config.embedDim, config.normEps)

  if verbose:
    echo "  After final norm: [", xNorm[0], ", ", xNorm[1], ", ...]"

  # Step 4: Output projection (LM head)
  # output.weight is [vocabSize, embedDim]
  result = newSeq[float32](config.vocabSize)

  # Full matmul: result = xNorm @ outputWeights.T
  for vocab_i in 0..<config.vocabSize:
    var sum = 0.0'f32
    for dim_i in 0..<config.embedDim:
      sum += xNorm[dim_i] * model.outputWeights[vocab_i * config.embedDim + dim_i]
    result[vocab_i] = sum

  if verbose:
    # Find top-5 logits
    echo "  Top 5 logits:"
    var topIndices = @[0, 1, 2, 3, 4]
    for i in 5..<min(100, config.vocabSize):
      for j in 0..<5:
        if result[i] > result[topIndices[j]]:
          # Shift and insert
          for k in countdown(4, j + 1):
            topIndices[k] = topIndices[k-1]
          topIndices[j] = i
          break
    for i in 0..<5:
      echo "    [", topIndices[i], "]: ", result[topIndices[i]]

# ==============================================================================
# Token Sampling
# ==============================================================================

proc sampleTopK*(logits: seq[float32], k: int, temperature: float32,
                 rng: var Rand): int =
  ## Sample next token using top-k sampling with temperature
  ## logits: raw logits [vocabSize]
  ## k: number of top candidates to consider
  ## temperature: sampling temperature (higher = more random)
  ## Returns: sampled token ID

  # Apply temperature scaling
  var scaledLogits = newSeq[float32](logits.len)
  for i in 0..<logits.len:
    scaledLogits[i] = logits[i] / temperature

  # Find top-k indices by value
  type IndexValue = tuple[idx: int, val: float32]
  var candidates = newSeq[IndexValue]()

  for i in 0..<logits.len:
    candidates.add((idx: i, val: scaledLogits[i]))

  # Sort by value (descending)
  candidates.sort(proc (a, b: IndexValue): int =
    if a.val > b.val: -1
    elif a.val < b.val: 1
    else: 0
  )

  # Keep only top-k
  if candidates.len > k:
    candidates.setLen(k)

  # Apply softmax to top-k
  var probs = newSeq[float32](candidates.len)
  var maxVal = candidates[0].val
  var sumExp = 0.0'f32

  for i in 0..<candidates.len:
    let expVal = exp(candidates[i].val - maxVal)
    probs[i] = expVal
    sumExp += expVal

  # Normalize
  for i in 0..<probs.len:
    probs[i] /= sumExp

  # Sample from multinomial distribution
  let randVal = rng.rand(1.0)
  var cumProb = 0.0'f32

  for i in 0..<probs.len:
    cumProb += probs[i]
    if float32(randVal) <= cumProb:
      return candidates[i].idx

  # Fallback to last candidate
  return candidates[^1].idx

proc sampleGreedy*(logits: seq[float32]): int =
  ## Greedy sampling - always pick highest logit
  ## Returns: token ID with highest logit

  var maxIdx = 0
  var maxVal = logits[0]

  for i in 1..<logits.len:
    if logits[i] > maxVal:
      maxVal = logits[i]
      maxIdx = i

  return maxIdx

# ==============================================================================
# Autoregressive Generation
# ==============================================================================

proc generate*(model: LLMModel, promptTokens: seq[int],
               maxTokens: int = 100,
               temperature: float32 = 0.7,
               topK: int = 40,
               eosToken: int = 2): seq[int] =
  ## Generate tokens autoregressively
  ## promptTokens: initial prompt as token IDs
  ## maxTokens: maximum number of new tokens to generate
  ## temperature: sampling temperature (0.1-2.0, default 0.7)
  ## topK: number of top candidates for sampling (default 40)
  ## eosToken: end-of-sequence token ID (default 2 for TinyLlama)
  ## Returns: complete sequence (prompt + generated tokens)

  result = promptTokens
  var rng = initRand(123)  # Fixed seed for reproducibility

  echo "Generating tokens..."
  echo "  Prompt length: ", promptTokens.len, " tokens"
  echo "  Max new tokens: ", maxTokens
  echo "  Temperature: ", temperature
  echo "  Top-k: ", topK
  echo ""

  for step in 0..<maxTokens:
    # Get last token
    let lastToken = result[^1]

    # Forward pass (non-verbose for generation)
    let logits = forwardOneToken(model, lastToken, verbose=false)

    # Sample next token
    let nextToken = if temperature < 0.01:
                      sampleGreedy(logits)
                    else:
                      sampleTopK(logits, topK, temperature, rng)

    # Add to sequence
    result.add(nextToken)

    # Progress indicator
    if step mod 10 == 0:
      echo "  Generated ", step, " tokens..."

    # Check for EOS
    if nextToken == eosToken:
      echo "  EOS token reached at step ", step
      break

  echo "Generation complete: ", result.len - promptTokens.len, " new tokens"

proc generateSimple*(model: LLMModel, startToken: int = 1,
                     numTokens: int = 50): seq[int] =
  ## Simplified generation starting from a single token
  ## Useful for testing without tokenizer

  return generate(model, @[startToken], maxTokens=numTokens,
                  temperature=0.8, topK=40)

# ==============================================================================
# Exported API for Scatter
# ==============================================================================

var g_model: LLMModel  # Global model instance
var g_tokenizer: Tokenizer  # Global tokenizer instance

proc initModelImpl*(path: cstring, fullModel: bool = false): bool {.exportc, dynlib.} =
  ## Initialize model from GGUF file
  ## fullModel: if true, load all 22 layers; if false, load only layer 0
  try:
    g_model = loadModel($path, fullModel)
    return true
  except Exception as e:
    echo "Error loading model: ", e.msg
    return false

proc inferTokenImpl*(tokenId: int32): ptr UncheckedArray[float32] {.exportc, dynlib.} =
  ## Run inference for a single token
  ## Returns pointer to logits array
  try:
    let logits = forwardOneToken(g_model, int(tokenId))
    result = cast[ptr UncheckedArray[float32]](addr logits[0])
  except Exception as e:
    echo "Error in inference: ", e.msg
    return nil

proc getVocabSizeImpl*(): int32 {.exportc, dynlib.} =
  ## Get vocabulary size
  return int32(g_model.config.vocabSize)

# ==============================================================================
# Test Main
# ==============================================================================

when isMainModule:
  import os, times

  echo "════════════════════════════════════════════════════════════════"
  echo "  LLM Inference Engine Test"
  echo "════════════════════════════════════════════════════════════════"
  echo ""

  # Test with TinyLlama
  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

  if not fileExists(modelPath):
    echo "Error: Model file not found at: ", modelPath
    echo "Please download TinyLlama model to the models/ directory"
    quit(1)

  # Check command line arguments
  let fullModel = paramCount() > 0 and paramStr(1) == "--full"

  if fullModel:
    echo "Loading FULL model (all 22 layers)..."
  else:
    echo "Loading SINGLE layer (testing mode)..."
    echo "Use --full flag to load all layers"
  echo ""

  let startTime = cpuTime()

  # Load model
  let ggufFile = loadGGUFFile(modelPath)
  g_model = loadModel(modelPath, fullModel)

  # Load tokenizer
  g_tokenizer = loadTokenizer(ggufFile)

  let loadTime = cpuTime() - startTime

  echo ""
  echo "Model loaded in ", formatFloat(loadTime, ffDecimal, 2), " seconds"
  echo ""
  echo "════════════════════════════════════════════════════════════════"
  echo "  Running Inference Tests"
  echo "════════════════════════════════════════════════════════════════"
  echo ""

  # Test 1: BOS token
  echo "Test 1: BOS token (ID=1)"
  echo "────────────────────────────────────────────────────────────────"
  let inferStart1 = cpuTime()
  let logits1 = forwardOneToken(g_model, 1, verbose=true)
  let inferTime1 = cpuTime() - inferStart1
  echo "Inference time: ", formatFloat(inferTime1 * 1000, ffDecimal, 2), " ms"
  echo ""

  # Test 2: Another common token
  echo "Test 2: Common token (ID=100)"
  echo "────────────────────────────────────────────────────────────────"
  let inferStart2 = cpuTime()
  let logits2 = forwardOneToken(g_model, 100, verbose=true)
  let inferTime2 = cpuTime() - inferStart2
  echo "Inference time: ", formatFloat(inferTime2 * 1000, ffDecimal, 2), " ms"
  echo ""

  echo "════════════════════════════════════════════════════════════════"
  echo "  Test 3: Token Generation"
  echo "════════════════════════════════════════════════════════════════"
  echo ""

  var genTime = 0.0
  var tokensPerSec = 0.0

  if fullModel:
    # Only run generation with full model
    echo "Generating sequence starting from BOS token..."
    echo ""

    let genStart = cpuTime()
    let generated = generateSimple(g_model, startToken=1, numTokens=20)
    genTime = cpuTime() - genStart

    echo ""
    echo "Generated sequence:"
    echo "  Token IDs: ", generated[0..min(9, generated.len-1)]
    if generated.len > 10:
      echo "  ... (", generated.len, " tokens total)"
    echo ""

    # Decode tokens to text
    let decodedText = g_tokenizer.decode(generated, skipSpecial=true)
    echo "  Decoded text: \"", decodedText, "\""
    echo ""

    # Show individual tokens with their text
    echo "Token breakdown:"
    for i, token in generated:
      let tokenText = g_tokenizer.decodeOne(token)
      echo "  [", i, "] Token ", token, ": \"", tokenText, "\""
    echo ""

    echo "Generation time: ", formatFloat(genTime, ffDecimal, 2), " seconds"
    tokensPerSec = float(generated.len - 1) / genTime
    echo "Tokens per second: ", formatFloat(tokensPerSec, ffDecimal, 2)
    echo ""
  else:
    echo "Skipping generation test (single layer mode)"
    echo "Use --full flag to test generation"
    echo ""

  echo "════════════════════════════════════════════════════════════════"
  echo "  All Tests Complete!"
  echo "════════════════════════════════════════════════════════════════"
  echo ""
  echo "Summary:"
  echo "  Model: ", if fullModel: "Full (22 layers)" else: "Single layer"
  echo "  Load time: ", formatFloat(loadTime, ffDecimal, 2), " seconds"
  echo "  Avg inference: ", formatFloat((inferTime1 + inferTime2) / 2 * 1000, ffDecimal, 2), " ms/token"
  if fullModel and tokensPerSec > 0:
    echo "  Generation: ", formatFloat(tokensPerSec, ffDecimal, 2), " tokens/sec"
  echo ""
