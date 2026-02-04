## Unit tests for speculative module
## Tests: Config, Decoder, Softmax, Sampling, Draft/Verify operations

import unittest
import std/[math, json, random]
import ../src/runtime/speculative

suite "SpeculativeConfig":

  test "newSpeculativeConfig default values":
    let config = newSpeculativeConfig()
    check config.maxDraftTokens == DEFAULT_MAX_DRAFT_TOKENS
    check abs(config.draftTemperature - DEFAULT_DRAFT_TEMPERATURE) < 0.001
    check abs(config.targetTemperature - DEFAULT_TARGET_TEMPERATURE) < 0.001
    check abs(config.acceptanceThreshold - DEFAULT_ACCEPTANCE_THRESHOLD) < 0.001

  test "newSpeculativeConfig custom values":
    let config = newSpeculativeConfig(
      maxDraftTokens = 8,
      draftTemperature = 0.5,
      targetTemperature = 0.7,
      acceptanceThreshold = 0.1
    )
    check config.maxDraftTokens == 8
    check abs(config.draftTemperature - 0.5'f32) < 0.001
    check abs(config.targetTemperature - 0.7'f32) < 0.001
    check abs(config.acceptanceThreshold - 0.1'f32) < 0.001

suite "SpeculativeDecoder":

  test "newSpeculativeDecoder creates decoder":
    let decoder = newSpeculativeDecoder()
    check decoder.config.maxDraftTokens == DEFAULT_MAX_DRAFT_TOKENS
    check decoder.stats.totalDraftTokens == 0

  test "newSpeculativeDecoder with custom config":
    let config = newSpeculativeConfig(maxDraftTokens = 10)
    let decoder = newSpeculativeDecoder(config)
    check decoder.config.maxDraftTokens == 10

suite "Softmax":

  test "softmax empty input":
    let result = softmax(@[])
    check result.len == 0

  test "softmax sums to 1":
    let logits = @[1.0'f32, 2.0, 3.0, 4.0]
    let probs = softmax(logits)
    var sum = 0.0'f32
    for p in probs:
      sum += p
    check abs(sum - 1.0) < 0.0001

  test "softmax with temperature":
    let logits = @[1.0'f32, 2.0, 3.0]
    let probs1 = softmax(logits, 1.0)
    let probs2 = softmax(logits, 2.0)  # Higher temp = more uniform
    # With higher temp, max prob should be smaller
    check probs2[2] < probs1[2]  # Index 2 has highest logit

  test "softmax preserves order":
    let logits = @[1.0'f32, 3.0, 2.0]
    let probs = softmax(logits)
    check probs[1] > probs[2]
    check probs[2] > probs[0]

  test "softmax numerical stability":
    # Large logits should still work
    let logits = @[1000.0'f32, 1001.0, 1002.0]
    let probs = softmax(logits)
    var sum = 0.0'f32
    for p in probs:
      sum += p
    check abs(sum - 1.0) < 0.0001

suite "logProb":

  test "logProb valid token":
    let probs = @[0.1'f32, 0.2, 0.3, 0.4]
    let lp = logProb(probs, 2)
    check abs(lp - ln(0.3)) < 0.0001

  test "logProb invalid token negative":
    let probs = @[0.5'f32, 0.5]
    let lp = logProb(probs, -1)
    check lp < -1e30  # Very negative

  test "logProb invalid token too large":
    let probs = @[0.5'f32, 0.5]
    let lp = logProb(probs, 10)
    check lp < -1e30

suite "sampleFromProbs":

  test "sampleFromProbs returns valid index":
    var rng = initRand(42)
    let probs = @[0.25'f32, 0.25, 0.25, 0.25]
    for _ in 0..<100:
      let idx = sampleFromProbs(probs, rng)
      check idx >= 0
      check idx < probs.len

  test "sampleFromProbs respects distribution":
    var rng = initRand(42)
    let probs = @[0.0'f32, 0.0, 1.0, 0.0]  # All weight on index 2
    for _ in 0..<10:
      let idx = sampleFromProbs(probs, rng)
      check idx == 2

suite "DraftResult":

  test "DraftResult structure":
    let draft = DraftResult(
      tokens: @[1, 2, 3, 4],
      logprobs: @[-0.5'f32, -0.6, -0.7, -0.8],
      hiddenStates: @[]
    )
    check draft.tokens.len == 4
    check draft.logprobs.len == 4

suite "VerificationResult":

  test "VerificationResult structure":
    let result = VerificationResult(
      acceptedTokens: @[1, 2],
      acceptedCount: 2,
      nextToken: 3,
      targetLogprobs: @[]
    )
    check result.acceptedCount == 2
    check result.nextToken == 3

suite "SpeculativeStats":

  test "SpeculativeStats initial values":
    let stats = SpeculativeStats()
    check stats.totalDraftTokens == 0
    check stats.totalAccepted == 0
    check stats.totalRejected == 0
    check stats.totalVerifications == 0

  test "getStats returns JSON":
    let decoder = newSpeculativeDecoder()
    let stats = decoder.getStats()
    check stats.hasKey("totalDraftTokens")
    check stats.hasKey("totalAccepted")
    check stats.hasKey("totalRejected")
    check stats.hasKey("avgAcceptanceRate")

  test "resetStats clears stats":
    let decoder = newSpeculativeDecoder()
    decoder.stats.totalDraftTokens = 100
    decoder.stats.totalAccepted = 50
    decoder.resetStats()
    check decoder.stats.totalDraftTokens == 0
    check decoder.stats.totalAccepted == 0

suite "Constants":

  test "DEFAULT_MAX_DRAFT_TOKENS":
    check DEFAULT_MAX_DRAFT_TOKENS == 4

  test "DEFAULT_DRAFT_TEMPERATURE":
    check DEFAULT_DRAFT_TEMPERATURE == 0.8'f32

  test "DEFAULT_TARGET_TEMPERATURE":
    check DEFAULT_TARGET_TEMPERATURE == 1.0'f32

  test "DEFAULT_ACCEPTANCE_THRESHOLD":
    check DEFAULT_ACCEPTANCE_THRESHOLD == 0.0'f32

when isMainModule:
  echo "Running speculative tests..."
