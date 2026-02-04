## Unit tests for llm_pipeline module
## Tests: NodeStatus, PipelineNode, PipelineConfig, GenerationConfig, LLMPipeline

import unittest
import std/[json, options, math, times]
import ../src/runtime/model_shard_loader
import ../src/runtime/hidden_state_protocol
import ../src/runtime/llm_pipeline

suite "NodeStatus":

  test "NodeStatus enum values":
    check nsUnknown != nsReady
    check nsReady != nsProcessing
    check nsProcessing != nsError
    check nsError != nsOffline

  test "NodeStatus string conversion":
    check $nsUnknown == "unknown"
    check $nsReady == "ready"
    check $nsProcessing == "processing"
    check $nsError == "error"
    check $nsOffline == "offline"

suite "PipelineNode":

  test "PipelineNode creation":
    let node = PipelineNode(
      nodeId: "node-0",
      address: "192.168.1.100",
      port: 8080,
      startLayer: 0,
      endLayer: 10,
      hasEmbedding: true,
      hasOutput: false,
      status: nsReady,
      lastSeen: 1234567890.0,
      modelShard: none(LLMModelShard)
    )
    check node.nodeId == "node-0"
    check node.address == "192.168.1.100"
    check node.port == 8080
    check node.startLayer == 0
    check node.endLayer == 10
    check node.hasEmbedding == true
    check node.hasOutput == false
    check node.status == nsReady
    check node.modelShard.isNone

  test "PipelineNode for first node":
    let node = PipelineNode(
      nodeId: "node-0",
      address: "localhost",
      port: 8080,
      startLayer: 0,
      endLayer: 8,
      hasEmbedding: true,
      hasOutput: false,
      status: nsUnknown
    )
    check node.hasEmbedding == true
    check node.hasOutput == false

  test "PipelineNode for middle node":
    let node = PipelineNode(
      nodeId: "node-1",
      address: "localhost",
      port: 8081,
      startLayer: 8,
      endLayer: 16,
      hasEmbedding: false,
      hasOutput: false,
      status: nsUnknown
    )
    check node.hasEmbedding == false
    check node.hasOutput == false

  test "PipelineNode for last node":
    let node = PipelineNode(
      nodeId: "node-2",
      address: "localhost",
      port: 8082,
      startLayer: 16,
      endLayer: 22,
      hasEmbedding: false,
      hasOutput: true,
      status: nsUnknown
    )
    check node.hasEmbedding == false
    check node.hasOutput == true

suite "PipelineConfig":

  test "defaultPipelineConfig returns valid config":
    let config = defaultPipelineConfig()
    check config.numNodes == 1
    check config.timeoutMs == 30000
    check config.maxRetries == 3

  test "PipelineConfig custom values":
    let config = PipelineConfig(
      modelPath: "/path/to/model.gguf",
      numNodes: 4,
      compressionType: ctFloat16,
      timeoutMs: 60000,
      maxRetries: 5
    )
    check config.modelPath == "/path/to/model.gguf"
    check config.numNodes == 4
    check config.timeoutMs == 60000
    check config.maxRetries == 5

suite "GenerationConfig":

  test "defaultGenerationConfig returns valid config":
    let config = defaultGenerationConfig()
    check config.maxNewTokens == 256
    check abs(config.temperature - 0.7) < 0.01
    check config.topK == 40
    check abs(config.topP - 0.9) < 0.01
    check config.eosTokenId == 2
    check abs(config.repetitionPenalty - 1.1) < 0.01

  test "GenerationConfig custom values":
    let config = GenerationConfig(
      maxNewTokens: 512,
      temperature: 0.5,
      topK: 50,
      topP: 0.95,
      eosTokenId: 3,
      repetitionPenalty: 1.2
    )
    check config.maxNewTokens == 512
    check abs(config.temperature - 0.5) < 0.01
    check config.topK == 50
    check abs(config.topP - 0.95) < 0.01
    check config.eosTokenId == 3
    check abs(config.repetitionPenalty - 1.2) < 0.01

  test "GenerationConfig greedy decoding":
    let config = GenerationConfig(
      maxNewTokens: 100,
      temperature: 0.0,  # Greedy
      topK: 1,
      topP: 1.0,
      eosTokenId: 2,
      repetitionPenalty: 1.0
    )
    check abs(config.temperature) < 0.01
    check config.topK == 1

suite "LLMPipeline Structure":

  test "LLMPipeline type fields":
    # Test that LLMPipeline has expected fields
    let pipeline = LLMPipeline(
      sessionId: "test-session",
      modelPath: "/path/to/model.gguf",
      nodes: @[],
      localNodeIndex: 0,
      localShard: none(LLMModelShard),
      compressionType: ctFloat16,
      isInitialized: false
    )
    check pipeline.sessionId == "test-session"
    check pipeline.modelPath == "/path/to/model.gguf"
    check pipeline.nodes.len == 0
    check pipeline.localNodeIndex == 0
    check pipeline.isInitialized == false

  test "LLMPipeline with nodes":
    var pipeline = LLMPipeline(
      sessionId: "test",
      modelPath: "/model.gguf",
      localNodeIndex: 0,
      isInitialized: false
    )

    pipeline.nodes = @[
      PipelineNode(nodeId: "n0", startLayer: 0, endLayer: 8, hasEmbedding: true),
      PipelineNode(nodeId: "n1", startLayer: 8, endLayer: 16, hasEmbedding: false),
      PipelineNode(nodeId: "n2", startLayer: 16, endLayer: 22, hasOutput: true)
    ]

    check pipeline.nodes.len == 3
    check pipeline.nodes[0].hasEmbedding == true
    check pipeline.nodes[2].hasOutput == true

suite "Pipeline Utility Functions":

  test "isFirstNode returns true for index 0":
    let pipeline = LLMPipeline(
      localNodeIndex: 0,
      nodes: @[
        PipelineNode(nodeId: "n0"),
        PipelineNode(nodeId: "n1")
      ]
    )
    check pipeline.isFirstNode() == true

  test "isFirstNode returns false for non-zero index":
    let pipeline = LLMPipeline(
      localNodeIndex: 1,
      nodes: @[
        PipelineNode(nodeId: "n0"),
        PipelineNode(nodeId: "n1")
      ]
    )
    check pipeline.isFirstNode() == false

  test "isLastNode returns true for last index":
    let pipeline = LLMPipeline(
      localNodeIndex: 2,
      nodes: @[
        PipelineNode(nodeId: "n0"),
        PipelineNode(nodeId: "n1"),
        PipelineNode(nodeId: "n2")
      ]
    )
    check pipeline.isLastNode() == true

  test "isLastNode returns false for non-last index":
    let pipeline = LLMPipeline(
      localNodeIndex: 0,
      nodes: @[
        PipelineNode(nodeId: "n0"),
        PipelineNode(nodeId: "n1")
      ]
    )
    check pipeline.isLastNode() == false

  test "getNextNode returns next node":
    let pipeline = LLMPipeline(
      localNodeIndex: 0,
      nodes: @[
        PipelineNode(nodeId: "n0"),
        PipelineNode(nodeId: "n1"),
        PipelineNode(nodeId: "n2")
      ]
    )
    let next = pipeline.getNextNode()
    check next.isSome
    check next.get().nodeId == "n1"

  test "getNextNode returns none for last node":
    let pipeline = LLMPipeline(
      localNodeIndex: 2,
      nodes: @[
        PipelineNode(nodeId: "n0"),
        PipelineNode(nodeId: "n1"),
        PipelineNode(nodeId: "n2")
      ]
    )
    let next = pipeline.getNextNode()
    check next.isNone

  test "getPreviousNode returns previous node":
    let pipeline = LLMPipeline(
      localNodeIndex: 2,
      nodes: @[
        PipelineNode(nodeId: "n0"),
        PipelineNode(nodeId: "n1"),
        PipelineNode(nodeId: "n2")
      ]
    )
    let prev = pipeline.getPreviousNode()
    check prev.isSome
    check prev.get().nodeId == "n1"

  test "getPreviousNode returns none for first node":
    let pipeline = LLMPipeline(
      localNodeIndex: 0,
      nodes: @[
        PipelineNode(nodeId: "n0"),
        PipelineNode(nodeId: "n1")
      ]
    )
    let prev = pipeline.getPreviousNode()
    check prev.isNone

suite "Pipeline Info":

  test "getInfo returns JSON":
    let pipeline = LLMPipeline(
      sessionId: "test-session-123",
      modelPath: "/path/to/model.gguf",
      localNodeIndex: 0,
      isInitialized: true,
      config: TransformerConfig(
        embedDim: 2048,
        nLayers: 22,
        nHeads: 32,
        vocabSize: 32000
      ),
      nodes: @[
        PipelineNode(
          nodeId: "node-0",
          address: "localhost",
          port: 8080,
          startLayer: 0,
          endLayer: 22,
          hasEmbedding: true,
          hasOutput: true,
          status: nsReady
        )
      ]
    )

    let info = pipeline.getInfo()
    check info["sessionId"].getStr() == "test-session-123"
    check info["modelPath"].getStr() == "/path/to/model.gguf"
    check info["numNodes"].getInt() == 1
    check info["localNodeIndex"].getInt() == 0
    check info["isInitialized"].getBool() == true
    check info["config"]["embedDim"].getInt() == 2048
    check info["config"]["nLayers"].getInt() == 22
    check info["nodes"].len == 1
    check info["nodes"][0]["nodeId"].getStr() == "node-0"

suite "PipelineError":

  test "PipelineError is catchable":
    var caught = false
    try:
      raise newException(PipelineError, "Test error")
    except PipelineError as e:
      caught = true
      check e.msg == "Test error"
    check caught == true

  test "TimeoutError is catchable":
    var caught = false
    try:
      raise newException(TimeoutError, "Timeout error")
    except TimeoutError as e:
      caught = true
      check e.msg == "Timeout error"
    check caught == true

  test "CircuitOpenError is catchable":
    var caught = false
    try:
      raise newException(CircuitOpenError, "Circuit open")
    except CircuitOpenError as e:
      caught = true
      check e.msg == "Circuit open"
    check caught == true

suite "CircuitBreaker":

  test "defaultCircuitBreaker returns closed state":
    let cb = defaultCircuitBreaker()
    check cb.state == csClosed
    check cb.failureCount == 0
    check cb.successCount == 0
    check cb.failureThreshold == DEFAULT_CIRCUIT_FAILURE_THRESHOLD

  test "CircuitBreaker isOpen returns false for closed":
    var cb = defaultCircuitBreaker()
    check cb.isOpen() == false

  test "CircuitBreaker isHalfOpen returns false for closed":
    var cb = defaultCircuitBreaker()
    check cb.isHalfOpen() == false

  test "CircuitBreaker shouldTryRequest for closed":
    var cb = defaultCircuitBreaker()
    check cb.shouldTryRequest() == true

  test "CircuitBreaker recordSuccess resets failure count":
    var cb = defaultCircuitBreaker()
    cb.failureCount = 3
    cb.recordSuccess()
    check cb.failureCount == 0
    check cb.state == csClosed

  test "CircuitBreaker recordFailure increments count":
    var cb = defaultCircuitBreaker()
    cb.recordFailure()
    check cb.failureCount == 1
    check cb.state == csClosed  # Still closed, haven't hit threshold

  test "CircuitBreaker opens after threshold failures":
    var cb = defaultCircuitBreaker()
    cb.failureThreshold = 3  # Lower threshold for testing

    cb.recordFailure()
    check cb.state == csClosed
    cb.recordFailure()
    check cb.state == csClosed
    cb.recordFailure()  # Third failure triggers open
    check cb.state == csOpen
    check cb.failureCount == 3

  test "CircuitBreaker shouldTryRequest returns false when open":
    var cb = defaultCircuitBreaker()
    cb.state = csOpen
    cb.lastStateChange = epochTime()  # Recent state change
    check cb.shouldTryRequest() == false

  test "CircuitBreaker transitions to halfOpen after timeout":
    var cb = defaultCircuitBreaker()
    cb.state = csOpen
    cb.resetTimeout = 0.001  # Very short timeout for testing
    cb.lastStateChange = epochTime() - 1.0  # 1 second ago

    check cb.shouldTryRequest() == true
    check cb.state == csHalfOpen

  test "CircuitBreaker closes after success in halfOpen":
    var cb = defaultCircuitBreaker()
    cb.state = csHalfOpen
    cb.successThreshold = 2

    cb.recordSuccess()
    check cb.state == csHalfOpen
    check cb.successCount == 1

    cb.recordSuccess()
    check cb.state == csClosed  # Recovered
    check cb.failureCount == 0
    check cb.successCount == 0

  test "CircuitBreaker reopens on failure in halfOpen":
    var cb = defaultCircuitBreaker()
    cb.state = csHalfOpen
    cb.successCount = 1

    cb.recordFailure()
    check cb.state == csOpen  # Back to open
    check cb.successCount == 0

suite "CircuitState":

  test "CircuitState enum values":
    check csClosed != csOpen
    check csOpen != csHalfOpen

suite "InferenceSessionState":

  test "InferenceSessionState enum values":
    check issInitialized != issProcessing
    check issProcessing != issComplete
    check issComplete != issFailed

suite "PipelineInferenceSession":

  test "PipelineInferenceSession creation":
    let session = PipelineInferenceSession(
      sessionId: "test-session",
      sequenceNum: 0,
      tokens: @[1, 2, 3],
      currentPos: 0,
      state: issInitialized,
      startTime: 1234567890.0,
      lastActivity: 1234567890.0,
      error: ""
    )
    check session.sessionId == "test-session"
    check session.tokens.len == 3
    check session.state == issInitialized
    check session.error == ""

suite "Extended PipelineConfig":

  test "defaultPipelineConfig has new fields":
    let config = defaultPipelineConfig()
    check config.retryDelayMs == DEFAULT_RETRY_DELAY_MS
    check config.maxRetryDelayMs == DEFAULT_MAX_RETRY_DELAY_MS
    check config.circuitFailureThreshold == DEFAULT_CIRCUIT_FAILURE_THRESHOLD
    check config.circuitResetTimeout == DEFAULT_CIRCUIT_RESET_TIMEOUT

  test "PipelineConfig custom retry values":
    let config = PipelineConfig(
      modelPath: "/model.gguf",
      numNodes: 2,
      timeoutMs: 5000,
      maxRetries: 5,
      retryDelayMs: 500,
      maxRetryDelayMs: 10000,
      circuitFailureThreshold: 10,
      circuitResetTimeout: 30.0
    )
    check config.retryDelayMs == 500
    check config.maxRetryDelayMs == 10000
    check config.circuitFailureThreshold == 10
    check config.circuitResetTimeout == 30.0

suite "Extended PipelineNode":

  test "PipelineNode with circuit breaker":
    let cb = defaultCircuitBreaker()
    let node = PipelineNode(
      nodeId: "node-0",
      address: "192.168.1.100",
      port: 8080,
      startLayer: 0,
      endLayer: 10,
      hasEmbedding: true,
      status: nsReady,
      circuitBreaker: cb,
      latencyMs: 25.5,
      requestsProcessed: 100,
      requestsFailed: 2
    )
    check node.circuitBreaker.state == csClosed
    check node.latencyMs == 25.5
    check node.requestsProcessed == 100
    check node.requestsFailed == 2

suite "Extended NodeStatus":

  test "NodeStatus includes new values":
    check $nsDisconnected == "disconnected"
    check $nsDraining == "draining"

suite "Extended Pipeline Info":

  test "getInfo includes circuit breaker info":
    let pipeline = LLMPipeline(
      sessionId: "test-session",
      modelPath: "/model.gguf",
      localNodeIndex: 0,
      isInitialized: true,
      running: true,
      pipelineConfig: defaultPipelineConfig(),
      config: TransformerConfig(
        embedDim: 2048,
        nLayers: 22,
        nHeads: 32,
        vocabSize: 32000
      ),
      nodes: @[
        PipelineNode(
          nodeId: "node-0",
          address: "localhost",
          port: 8080,
          startLayer: 0,
          endLayer: 22,
          status: nsReady,
          circuitBreaker: defaultCircuitBreaker(),
          latencyMs: 10.0,
          requestsProcessed: 50,
          requestsFailed: 1
        )
      ]
    )

    let info = pipeline.getInfo()
    check info["running"].getBool() == true
    check info.hasKey("pipelineConfig")
    check info["pipelineConfig"]["timeoutMs"].getInt() == DEFAULT_TIMEOUT_MS
    check info["nodes"][0]["circuitBreaker"]["state"].getStr() == "csClosed"
    check info["nodes"][0]["latencyMs"].getFloat() == 10.0
    check info["nodes"][0]["requestsProcessed"].getInt() == 50

when isMainModule:
  echo "Running llm_pipeline tests..."
