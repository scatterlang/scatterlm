## Minimal LLM Inference Engine
## Loads TinyLlama and performs forward pass
## Exposes simple API for Scatter

import math, strutils, random, algorithm, tables
import gguf, gguf_tensors, math_ops
import distributed_kv_cache

# Import common types from model_shard_loader to ensure compatibility
from model_shard_loader import TransformerConfig, TransformerLayer,
                               AttentionWeights, FFNWeights

export TransformerConfig, TransformerLayer, AttentionWeights, FFNWeights

type
  Tokenizer* = object
    vocab*: seq[string]
    vocabSize*: int
    bosToken*: int
    eosToken*: int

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

  # Note: TinyLlama norm weights are stored as-is (small values ~0.006 for attn_norm)
  # Do NOT add +1 offset - the model is designed to work with these small gamma values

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
# Tokenizer Encoding (Text to Tokens)
# ==============================================================================

type
  TokenizerEncoder* = object
    tokenizer*: Tokenizer
    tokenToId*: Table[string, int]
    initialized*: bool

var globalEncoder*: TokenizerEncoder

proc initEncoder*(tokenizer: Tokenizer): TokenizerEncoder =
  ## Initialize encoder with reverse lookup table
  result.tokenizer = tokenizer
  result.tokenToId = initTable[string, int]()

  # Build token -> id mapping
  for id, token in tokenizer.vocab:
    result.tokenToId[token] = id

    # Also add version without SentencePiece space marker
    if token.len > 0 and token[0] == '\xe2':  # ▁ in UTF-8
      let plainToken = token.replace("▁", "")
      if plainToken.len > 0 and not result.tokenToId.hasKey(plainToken):
        result.tokenToId[plainToken] = id

  result.initialized = true

proc findLongestMatch(encoder: TokenizerEncoder, text: string, startPos: int): tuple[tokenId: int, length: int] =
  ## Find the longest matching token starting at position
  result = (tokenId: -1, length: 0)

  # Try progressively shorter substrings
  let maxLen = min(text.len - startPos, 32)  # Max token length
  for length in countdown(maxLen, 1):
    let substr = text[startPos..<startPos + length]

    # Check with SentencePiece space prefix if at word boundary
    var candidate = substr
    if startPos == 0 or text[startPos - 1] == ' ':
      candidate = "▁" & substr

    if encoder.tokenToId.hasKey(candidate):
      return (encoder.tokenToId[candidate], length)

    # Try without space prefix
    if encoder.tokenToId.hasKey(substr):
      return (encoder.tokenToId[substr], length)

  # No match found - return unknown token for single char
  if encoder.tokenizer.vocabSize > 0:
    return (0, 1)  # UNK token
  else:
    return (-1, 1)

proc encode*(tokenizer: Tokenizer, text: string, addBos: bool = true): seq[int] =
  ## Convert text to token IDs
  ## Uses greedy longest-match tokenization (simplified BPE)

  # Initialize encoder if needed
  if not globalEncoder.initialized or globalEncoder.tokenizer.vocabSize != tokenizer.vocabSize:
    globalEncoder = initEncoder(tokenizer)

  result = @[]

  # Add BOS token
  if addBos:
    result.add(tokenizer.bosToken)

  # Preprocess text - normalize spaces
  var normalized = text.strip()

  # Tokenize using greedy longest-match
  var pos = 0
  while pos < normalized.len:
    # Skip space (will be encoded as part of next token with ▁ prefix)
    if normalized[pos] == ' ':
      pos += 1
      continue

    let (tokenId, matchLen) = findLongestMatch(globalEncoder, normalized, pos)

    if tokenId >= 0:
      result.add(tokenId)
    else:
      # Fallback: encode as byte tokens
      let byteVal = int(normalized[pos])
      let hexToken = "<0x" & toHex(byteVal, 2) & ">"
      if globalEncoder.tokenToId.hasKey(hexToken):
        result.add(globalEncoder.tokenToId[hexToken])
      else:
        result.add(0)  # UNK

    pos += matchLen

proc encodeMessages*(tokenizer: Tokenizer, messages: seq[tuple[role: string, content: string]]): seq[int] =
  ## Encode chat messages using LLaMA/Mistral chat template
  ## Format: <s>[INST] {system}\n{user} [/INST] {assistant}</s>

  result = @[tokenizer.bosToken]

  var hasSystem = false
  var systemContent = ""

  for msg in messages:
    case msg.role
    of "system":
      hasSystem = true
      systemContent = msg.content

    of "user":
      # Start instruction
      if hasSystem:
        result.add(tokenizer.encode("<<SYS>>\n" & systemContent & "\n<</SYS>>\n\n", addBos = false))
        hasSystem = false

      result.add(tokenizer.encode("[INST] " & msg.content & " [/INST]", addBos = false))

    of "assistant":
      result.add(tokenizer.encode(msg.content, addBos = false))
      result.add(tokenizer.eosToken)

    else:
      discard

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

  # Q projection: q = x @ wq
  # GGUF wq dims=[embedDim, embedDim] = [in_features, out_features] column-major
  # wq[in, out] = data[in + out * embedDim]
  # q[out] = sum_in(x[in] * wq[in, out]) = sum_in(x[in] * wq[in + out * embedDim])
  for i in 0..<config.embedDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.attn.wq[j + i * config.embedDim]
    q[i] = sum

  # K projection: k = x @ wk (GQA: smaller output dimension)
  # GGUF wk dims=[embedDim, kDim] = [in_features, out_features]
  # wk[in, out] = data[in + out * embedDim]
  let kDim = config.nHeadKV * headDim
  for i in 0..<kDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.attn.wk[j + i * config.embedDim]
    k[i] = sum

  # V projection: v = x @ wv (GQA: smaller output dimension)
  # GGUF wv dims=[embedDim, kDim]
  for i in 0..<kDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.attn.wv[j + i * config.embedDim]
    v[i] = sum

  # Apply RoPE to Q and K separately with correct position
  # GQA: Q has nHeads, K has nHeadKV (fewer heads)
  ropeApplySingle(cast[ptr UncheckedArray[float32]](addr q[0]),
                  pos, headDim, config.nHeads, config.ropeFreqBase)
  ropeApplySingle(cast[ptr UncheckedArray[float32]](addr k[0]),
                  pos, headDim, config.nHeadKV, config.ropeFreqBase)

  # Self-attention for single token (position pos)
  # For single token: attention_weights = softmax(Q·K^T / √headDim) = [1.0]
  # So output = 1.0 * V = V (no attention weighting needed for single pos)
  # We still need to properly scale by √headDim for the QK product

  let scale = 1.0'f32 / sqrt(float32(headDim))
  var attnOut = newSeq[float32](config.embedDim)

  # For each query head, compute attention output
  for h in 0..<config.nHeads:
    let kvHeadIdx = h div (config.nHeads div config.nHeadKV)  # GQA mapping
    let qOffset = h * headDim
    let kvOffset = kvHeadIdx * headDim

    # For single token: attn_score = Q·K^T * scale
    var score = 0.0'f32
    for d in 0..<headDim:
      score += q[qOffset + d] * k[kvOffset + d]
    score = score * scale

    # Softmax of single value = 1.0, so attention weight is always 1.0
    # Therefore attnOut = V directly
    for d in 0..<headDim:
      attnOut[qOffset + d] = v[kvOffset + d]

  # Output projection: out = attnOut @ wo
  # GGUF wo dims=[embedDim, embedDim] = [in_features, out_features]
  # wo[in, out] = data[in + out * embedDim]
  result = newSeq[float32](config.embedDim)
  for i in 0..<config.embedDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += attnOut[j] * layer.attn.wo[j + i * config.embedDim]
    result[i] = sum

var g_debugAttn* = false  # Global debug flag for attention

proc forwardAttentionWithKVCache*(x: seq[float32], layer: TransformerLayer,
                                   config: TransformerConfig, pos: int,
                                   layerCache: var LayerKVCache): seq[float32] =
  ## Attention with KV-cache for efficient multi-token generation
  ## Caches K/V projections for each position to avoid recomputation
  ##
  ## x: input [embedDim]
  ## layer: transformer layer weights
  ## config: model configuration
  ## pos: position in sequence (for RoPE)
  ## layerCache: per-layer KV cache (mutated to append new K/V)
  ## Returns: attention output [embedDim]

  let headDim = config.embedDim div config.nHeads
  let kDim = config.nHeadKV * headDim

  # Q/K/V projections for current token
  # GGUF stores weights as [in_features, out_features] in column-major
  # W[in, out] = data[in + out * in_features]
  var q = newSeq[float32](config.embedDim)
  var k = newSeq[float32](kDim)
  var v = newSeq[float32](kDim)

  # Q projection: wq[j, i] = wq[j + i * embedDim]
  for i in 0..<config.embedDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.attn.wq[j + i * config.embedDim]
    q[i] = sum

  # K projection: wk[j, i] = wk[j + i * embedDim]
  for i in 0..<kDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.attn.wk[j + i * config.embedDim]
    k[i] = sum

  # V projection: wv[j, i] = wv[j + i * embedDim]
  for i in 0..<kDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.attn.wv[j + i * config.embedDim]
    v[i] = sum

  # Debug: Print Q/K before RoPE
  if g_debugAttn and layerCache.layerIndex == 0 and pos < 3:
    var qNormBefore = 0.0'f32
    var kNormBefore = 0.0'f32
    for d in 0..<headDim:
      qNormBefore += q[d] * q[d]
      kNormBefore += k[d] * k[d]
    echo "  Before RoPE pos=", pos, ": Q[0..3]=", q[0], ",", q[1], ",", q[2], ",", q[3],
         " | K[0..3]=", k[0], ",", k[1], ",", k[2], ",", k[3]
    echo "    Q head0 norm=", formatFloat(sqrt(qNormBefore), ffDecimal, 4),
         " K head0 norm=", formatFloat(sqrt(kNormBefore), ffDecimal, 4)

  # Apply RoPE to Q and K separately with correct position
  # GQA: Q has nHeads, K has nHeadKV (fewer heads)
  ropeApplySingle(cast[ptr UncheckedArray[float32]](addr q[0]),
                  pos, headDim, config.nHeads, config.ropeFreqBase)
  ropeApplySingle(cast[ptr UncheckedArray[float32]](addr k[0]),
                  pos, headDim, config.nHeadKV, config.ropeFreqBase)

  # Debug: Print Q/K after RoPE
  if g_debugAttn and layerCache.layerIndex == 0 and pos < 3:
    var qNormAfter = 0.0'f32
    var kNormAfter = 0.0'f32
    for d in 0..<headDim:
      qNormAfter += q[d] * q[d]
      kNormAfter += k[d] * k[d]
    echo "  After RoPE pos=", pos, ": Q[0..3]=", q[0], ",", q[1], ",", q[2], ",", q[3],
         " | K[0..3]=", k[0], ",", k[1], ",", k[2], ",", k[3]
    echo "    Q head0 norm=", formatFloat(sqrt(qNormAfter), ffDecimal, 4),
         " K head0 norm=", formatFloat(sqrt(kNormAfter), ffDecimal, 4)

  # Append current K/V to cache
  layerCache.appendKV(k, v)

  # Now compute attention over all cached K/V
  let seqLen = layerCache.seqLen
  let scale = 1.0'f32 / sqrt(float32(headDim))

  var attnOut = newSeq[float32](config.embedDim)

  # Process each query head
  for h in 0..<config.nHeads:
    let kvHeadIdx = h div (config.nHeads div config.nHeadKV)  # GQA mapping
    let qOffset = h * headDim
    let kvOffset = kvHeadIdx * headDim

    # Compute attention scores for this head: q @ K_cache.T
    var scores = newSeq[float32](seqLen)
    for t in 0..<seqLen:
      var score = 0.0'f32
      let cachedK = layerCache.keys[t]
      for d in 0..<headDim:
        score += q[qOffset + d] * cachedK[kvOffset + d]
      scores[t] = score * scale

    # Debug: print raw scores before softmax for first head of first layer
    if g_debugAttn and h == 0 and layerCache.layerIndex == 0 and pos < 5:
      var debugStr = "  RAW scores pos=" & $pos & ": ["
      for t in 0..<min(seqLen, 8):
        debugStr.add(formatFloat(scores[t], ffDecimal, 4))
        if t < min(seqLen, 8) - 1:
          debugStr.add(", ")
      debugStr.add("]")
      echo debugStr
      # Also print Q and K norms to check
      var qNorm = 0.0'f32
      for d in 0..<headDim:
        qNorm += q[qOffset + d] * q[qOffset + d]
      qNorm = sqrt(qNorm)
      var kNorm = 0.0'f32
      let cachedK0 = layerCache.keys[0]
      for d in 0..<headDim:
        kNorm += cachedK0[kvOffset + d] * cachedK0[kvOffset + d]
      kNorm = sqrt(kNorm)
      echo "  Q norm: ", formatFloat(qNorm, ffDecimal, 4), " K[0] norm: ", formatFloat(kNorm, ffDecimal, 4)

    # Softmax over scores
    var maxScore = scores[0]
    for t in 1..<seqLen:
      if scores[t] > maxScore:
        maxScore = scores[t]

    var sumExp = 0.0'f32
    for t in 0..<seqLen:
      scores[t] = exp(scores[t] - maxScore)
      sumExp += scores[t]

    for t in 0..<seqLen:
      scores[t] /= sumExp

    # Debug: print attention distribution for first head of first layer
    if g_debugAttn and h == 0 and layerCache.layerIndex == 0:
      var debugStr = "  Attn[L0,H0] pos=" & $pos & " scores=["
      for t in 0..<min(seqLen, 8):
        debugStr.add(formatFloat(scores[t], ffDecimal, 3))
        if t < min(seqLen, 8) - 1:
          debugStr.add(", ")
      if seqLen > 8:
        debugStr.add(", ...")
      debugStr.add("]")
      echo debugStr

    # Weighted sum of V: attn_weights @ V_cache
    for d in 0..<headDim:
      var sum = 0.0'f32
      for t in 0..<seqLen:
        let cachedV = layerCache.values[t]
        sum += scores[t] * cachedV[kvOffset + d]
      attnOut[qOffset + d] = sum

  # Output projection: out = attnOut @ wo
  # GGUF wo dims=[embedDim, embedDim] = [in_features, out_features]
  result = newSeq[float32](config.embedDim)
  for i in 0..<config.embedDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += attnOut[j] * layer.attn.wo[j + i * config.embedDim]
    result[i] = sum

proc forwardFFN*(x: seq[float32], layer: TransformerLayer,
                 config: TransformerConfig): seq[float32] =
  ## Feed-forward network with SwiGLU activation
  ## x: input [embedDim]
  ## Returns: FFN output [embedDim]

  # Gate projection: gate = x @ wGate
  # GGUF wGate: dims=[embedDim, ffnDim] = [in_features, out_features]
  # wGate[in, out] = data[in + out * embedDim]
  var gate = newSeq[float32](config.ffnDim)
  for i in 0..<config.ffnDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.ffn.wGate[j + i * config.embedDim]
    gate[i] = sum

  # Up projection: up = x @ wUp
  # GGUF wUp: dims=[embedDim, ffnDim] = [in_features, out_features]
  var up = newSeq[float32](config.ffnDim)
  for i in 0..<config.ffnDim:
    var sum = 0.0'f32
    for j in 0..<config.embedDim:
      sum += x[j] * layer.ffn.wUp[j + i * config.embedDim]
    up[i] = sum

  # SwiGLU: hidden = silu(gate) * up
  # silu(x) = x * sigmoid(x)
  # LLaMA FFN: (silu(x @ W_gate) * (x @ W_up)) @ W_down
  var hidden = newSeq[float32](config.ffnDim)
  for i in 0..<config.ffnDim:
    let sigmoid = 1.0'f32 / (1.0'f32 + exp(-gate[i]))
    let siluGate = gate[i] * sigmoid
    hidden[i] = siluGate * up[i]

  # Down projection: out = hidden @ wDown
  # GGUF wDown: dims=[ffnDim, embedDim] = [in_features, out_features]
  # wDown[in, out] = data[in + out * ffnDim]
  result = newSeq[float32](config.embedDim)
  for i in 0..<config.embedDim:
    var sum = 0.0'f32
    for j in 0..<config.ffnDim:
      sum += hidden[j] * layer.ffn.wDown[j + i * config.ffnDim]
    result[i] = sum

# ==============================================================================
# Modular Forward Pass Components (for distributed inference)
# ==============================================================================

proc embedToken*(embeddings: seq[float32], tokenId: int, embedDim: int): seq[float32] =
  ## Extract embedding vector for a single token
  ## Used by first node in pipeline parallelism
  ##
  ## embeddings: GGUF dims=[embedDim, vocabSize] stored column-major
  ## emb[dim, token] = data[dim + token * embedDim]
  ## tokenId: token ID to lookup
  ## embedDim: embedding dimension
  ## Returns: hidden state [embedDim]

  result = newSeq[float32](embedDim)
  # Column-major: emb[dim, token] = data[dim + token * embedDim]
  for i in 0..<embedDim:
    result[i] = embeddings[i + tokenId * embedDim]

proc embedTokenFromModel*(model: LLMModel, tokenId: int): seq[float32] =
  ## Convenience wrapper for embedToken using model
  embedToken(model.embeddings, tokenId, model.config.embedDim)

proc forwardSingleLayer*(x: seq[float32], layer: TransformerLayer,
                          config: TransformerConfig, pos: int = 0): seq[float32] =
  ## Forward pass through a single transformer layer
  ## Used for processing individual layers in distributed setting
  ##
  ## x: input hidden state [embedDim]
  ## layer: transformer layer weights
  ## config: model configuration
  ## pos: position in sequence (for RoPE)
  ## Returns: output hidden state [embedDim]

  result = x  # Start with input for residual connections

  # Pre-attention norm
  var xNorm = newSeq[float32](config.embedDim)
  rmsnormImpl(cast[ptr UncheckedArray[float32]](addr result[0]),
              cast[ptr UncheckedArray[float32]](addr layer.attnNorm[0]),
              cast[ptr UncheckedArray[float32]](addr xNorm[0]),
              config.embedDim, config.normEps)

  # Attention
  let attnOut = forwardAttention(xNorm, layer, config, pos)

  # Residual connection #1
  for i in 0..<config.embedDim:
    result[i] = result[i] + attnOut[i]

  # Pre-FFN norm
  rmsnormImpl(cast[ptr UncheckedArray[float32]](addr result[0]),
              cast[ptr UncheckedArray[float32]](addr layer.ffnNorm[0]),
              cast[ptr UncheckedArray[float32]](addr xNorm[0]),
              config.embedDim, config.normEps)

  # FFN
  let ffnOut = forwardFFN(xNorm, layer, config)

  # Residual connection #2
  for i in 0..<config.embedDim:
    result[i] = result[i] + ffnOut[i]

proc forwardLayers*(x: seq[float32], layers: seq[TransformerLayer],
                     config: TransformerConfig, startPos: int = 0,
                     verbose: bool = false): seq[float32] =
  ## Forward pass through multiple transformer layers
  ## Core function for pipeline parallelism - each node processes its assigned layers
  ##
  ## x: input hidden state [embedDim]
  ## layers: sequence of transformer layers to process
  ## config: model configuration
  ## startPos: starting position in sequence (for RoPE)
  ## verbose: print progress
  ## Returns: output hidden state [embedDim]

  result = x

  for layerIdx, layer in layers:
    if verbose and (layerIdx mod 5 == 0 or layerIdx == layers.len - 1):
      echo "  Processing layer ", layerIdx, "..."

    result = forwardSingleLayer(result, layer, config, startPos)

proc forwardSingleLayerWithKVCache*(x: seq[float32], layer: TransformerLayer,
                                     config: TransformerConfig, pos: int,
                                     layerCache: var LayerKVCache): seq[float32] =
  ## Forward pass through a single transformer layer with KV-cache
  ## Uses cached K/V for efficient attention computation
  ##
  ## x: input hidden state [embedDim]
  ## layer: transformer layer weights
  ## config: model configuration
  ## pos: position in sequence (for RoPE)
  ## layerCache: per-layer KV cache (mutated)
  ## Returns: output hidden state [embedDim]

  result = x  # Start with input for residual connections

  # Pre-attention norm
  var xNorm = newSeq[float32](config.embedDim)
  rmsnormImpl(cast[ptr UncheckedArray[float32]](addr result[0]),
              cast[ptr UncheckedArray[float32]](addr layer.attnNorm[0]),
              cast[ptr UncheckedArray[float32]](addr xNorm[0]),
              config.embedDim, config.normEps)

  # Attention with KV-cache
  let attnOut = forwardAttentionWithKVCache(xNorm, layer, config, pos, layerCache)

  # Residual connection #1
  for i in 0..<config.embedDim:
    result[i] = result[i] + attnOut[i]

  # Pre-FFN norm
  rmsnormImpl(cast[ptr UncheckedArray[float32]](addr result[0]),
              cast[ptr UncheckedArray[float32]](addr layer.ffnNorm[0]),
              cast[ptr UncheckedArray[float32]](addr xNorm[0]),
              config.embedDim, config.normEps)

  # FFN
  let ffnOut = forwardFFN(xNorm, layer, config)

  # Residual connection #2
  for i in 0..<config.embedDim:
    result[i] = result[i] + ffnOut[i]

proc forwardLayersWithKVCache*(x: seq[float32], layers: seq[TransformerLayer],
                                config: TransformerConfig, pos: int,
                                sessionCache: var SessionKVCache,
                                startLayerIdx: int = 0,
                                verbose: bool = false): seq[float32] =
  ## Forward pass through multiple transformer layers with KV-cache
  ## Used for efficient multi-token generation
  ##
  ## x: input hidden state [embedDim]
  ## layers: sequence of transformer layers to process
  ## config: model configuration
  ## pos: position in sequence (current token position)
  ## sessionCache: session-level KV cache (mutated)
  ## startLayerIdx: global layer index of first layer (for distributed)
  ## verbose: print progress
  ## Returns: output hidden state [embedDim]

  result = x

  for localIdx, layer in layers:
    let globalIdx = startLayerIdx + localIdx

    if verbose and (localIdx mod 5 == 0 or localIdx == layers.len - 1):
      echo "  Processing layer ", globalIdx, " (pos=", pos, ")..."

    var layerCache = sessionCache.getOrCreateLayer(globalIdx)
    result = forwardSingleLayerWithKVCache(result, layer, config, pos, layerCache)
    sessionCache.layers[globalIdx] = layerCache

proc projectToVocab*(x: seq[float32], outputNorm: seq[float32],
                      outputWeights: seq[float32], config: TransformerConfig): seq[float32] =
  ## Apply final normalization and project to vocabulary
  ## Used by last node in pipeline parallelism
  ##
  ## x: hidden state [embedDim]
  ## outputNorm: final layer norm weights [embedDim]
  ## outputWeights: LM head weights [vocabSize * embedDim]
  ## config: model configuration
  ## Returns: logits [vocabSize]

  # Final norm
  var xNorm = newSeq[float32](config.embedDim)
  rmsnormImpl(cast[ptr UncheckedArray[float32]](addr x[0]),
              cast[ptr UncheckedArray[float32]](addr outputNorm[0]),
              cast[ptr UncheckedArray[float32]](addr xNorm[0]),
              config.embedDim, config.normEps)

  # Output projection (LM head)
  # GGUF output.weight: dims=[embedDim, vocabSize] = [in_features, out_features]
  # W[in, out] = data[in + out * embedDim]
  result = newSeq[float32](config.vocabSize)
  for vocab_i in 0..<config.vocabSize:
    var sum = 0.0'f32
    for dim_i in 0..<config.embedDim:
      sum += xNorm[dim_i] * outputWeights[dim_i + vocab_i * config.embedDim]
    result[vocab_i] = sum

proc projectToVocabFromModel*(x: seq[float32], model: LLMModel): seq[float32] =
  ## Convenience wrapper for projectToVocab using model
  projectToVocab(x, model.outputNorm, model.outputWeights, model.config)

# ==============================================================================
# Full Forward Pass (uses modular components internally)
# ==============================================================================

proc forwardOneToken*(model: LLMModel, tokenId: int, verbose: bool = true): seq[float32] =
  ## Forward pass for a single token through all layers
  ## Returns logits [vocabSize]
  ## Now uses modular components for distributed inference compatibility

  let config = model.config
  if verbose:
    echo "Forward pass for token ID: ", tokenId
    echo "  Processing through ", model.layers.len, " layers..."

  # Step 1: Embedding lookup (using modular function)
  var x = embedTokenFromModel(model, tokenId)

  if verbose:
    echo "  Embedding: [", x[0], ", ", x[1], ", ...]"

  # Step 2: Pass through all transformer layers (using modular function)
  x = forwardLayers(x, model.layers, config, startPos=0, verbose=verbose)

  if verbose:
    echo "  After layers: [", x[0], ", ", x[1], ", ...]"

  # Step 3 & 4: Final norm + output projection (using modular function)
  result = projectToVocabFromModel(x, model)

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

proc generateWithKVCache*(model: LLMModel, promptTokens: seq[int],
                          maxTokens: int = 100,
                          temperature: float32 = 0.7,
                          topK: int = 40,
                          eosToken: int = 2,
                          debug: bool = false): seq[int] =
  ## Generate tokens with KV-cache for coherent autoregressive generation
  ## This maintains context from previous tokens for proper attention
  ##
  ## promptTokens: initial prompt as token IDs
  ## maxTokens: maximum number of new tokens to generate
  ## temperature: sampling temperature (0.1-2.0, default 0.7)
  ## topK: number of top candidates for sampling (default 40)
  ## eosToken: end-of-sequence token ID (default 2 for TinyLlama)
  ## debug: enable debug output for attention scores
  ## Returns: complete sequence (prompt + generated tokens)

  result = promptTokens
  var rng = initRand(42)  # Fixed seed for reproducibility
  g_debugAttn = debug  # Enable debug if requested

  let config = model.config
  let headDim = config.embedDim div config.nHeads

  # Create session KV cache
  var cache = newSessionKVCache("gen-session", config.nHeadKV, headDim, config.maxSeqLen)

  echo "Generating with KV cache..."
  echo "  Prompt length: ", promptTokens.len, " tokens"
  echo "  Max new tokens: ", maxTokens
  echo "  Temperature: ", temperature
  if debug:
    echo "  Debug mode: ON"
  echo ""

  # Process prompt tokens to build KV cache (prefill phase)
  echo "  Prefill phase: processing prompt..."
  for pos, tokenId in promptTokens:
    # Embedding lookup
    var x = embedTokenFromModel(model, tokenId)

    # Forward through all layers with KV cache
    x = forwardLayersWithKVCache(x, model.layers, config, pos, cache, 0, false)

    # We don't need logits for prompt tokens (except the last one)
    if pos == promptTokens.len - 1:
      let logits = projectToVocabFromModel(x, model)

      # Sample first new token
      let nextToken = if temperature < 0.01:
                        sampleGreedy(logits)
                      else:
                        sampleTopK(logits, topK, temperature, rng)
      result.add(nextToken)

  echo "  Prefill complete, starting generation..."

  # Generation phase: generate new tokens one by one
  for step in 1..<maxTokens:
    let pos = promptTokens.len + step - 1
    let lastToken = result[^1]

    # Check for EOS
    if lastToken == eosToken:
      echo "  EOS token reached at step ", step
      break

    # Embedding lookup
    var x = embedTokenFromModel(model, lastToken)

    # Forward through all layers with KV cache
    x = forwardLayersWithKVCache(x, model.layers, config, pos, cache, 0, false)

    # Project to vocabulary
    let logits = projectToVocabFromModel(x, model)

    # Sample next token
    let nextToken = if temperature < 0.01:
                      sampleGreedy(logits)
                    else:
                      sampleTopK(logits, topK, temperature, rng)

    result.add(nextToken)

    # Progress indicator
    if step mod 10 == 0:
      echo "  Generated ", step, " tokens..."

  echo "Generation complete: ", result.len - promptTokens.len, " new tokens"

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
