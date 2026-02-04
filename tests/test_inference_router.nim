## Unit tests for inference_router module
## Tests: Routing logic, configuration, request state

import unittest
import std/[json, options, tables, times]
import ../src/p2p/discovery
import ../src/p2p/message_protocol
import ../src/p2p/inference_router

suite "Router Configuration":

  test "defaultConfig returns valid config":
    let config = defaultConfig()
    check config.maxRetries >= 0
    check config.requestTimeout > 0

  test "RouterConfig default values":
    let config = RouterConfig()
    check config.maxRetries == 0  # Default int value

  test "RouterConfig custom values":
    let config = RouterConfig(
      strategy: rsLocalFirst,
      maxRetries: 5,
      requestTimeout: 60000,
      preferLocal: true,
      loadThreshold: 0.8
    )
    check config.maxRetries == 5
    check config.requestTimeout == 60000
    check config.preferLocal == true
    check config.loadThreshold == 0.8'f32

suite "Request State":

  test "RequestState enum values exist":
    check rsQueued != rsRouting
    check rsRouting != rsProcessing
    check rsProcessing != rsComplete
    check rsFailed != rsCancelled

  test "RequestState ordering":
    # These states should be different
    check rsQueued != rsComplete

suite "Active Request Creation":

  test "createActiveRequest sets initial state":
    let req = InferenceRequest(
      requestId: "req-test",
      model: "test-model",
      messages: @[ChatMessage(role: "user", content: "hi")],
      temperature: 0.7,
      topP: 1.0,
      maxTokens: 100,
      stream: false,
      stop: @[],
      presencePenalty: 0.0,
      frequencyPenalty: 0.0
    )
    let active = createActiveRequest(req)
    check active.request.requestId == "req-test"
    check active.state == rsQueued
    check active.retries == 0

  test "createActiveRequest sets timestamps":
    let req = InferenceRequest(
      requestId: "req-ts",
      model: "model",
      messages: @[],
      temperature: 0.7,
      topP: 1.0,
      maxTokens: 100,
      stream: false,
      stop: @[],
      presencePenalty: 0.0,
      frequencyPenalty: 0.0
    )
    let active = createActiveRequest(req)
    check active.startTime > 0.0

suite "Routing Strategy":

  test "RoutingStrategy enum values":
    check rsLocalFirst != rsRoundRobin
    check rsLowestLatency != rsLowestLoad
    check rsRandom != rsLocalFirst

  test "RoutingStrategy rsLocalFirst exists":
    let strategy = rsLocalFirst
    check strategy == rsLocalFirst

suite "PeerLoadCache":

  test "PeerLoadCache has required fields":
    let cache = PeerLoadCache(
      load: PeerLoad(
        nodeId: "test-node",
        activeSessions: 1,
        queuedRequests: 2,
        gpuMemoryUsedMB: 4096,
        gpuMemoryFreeMB: 4096,
        cpuPercent: 50.0,
        tokensPerSec: 20.0
      ),
      updatedAt: epochTime()
    )
    check cache.load.nodeId == "test-node"
    check cache.updatedAt > 0.0

when isMainModule:
  echo "Running inference_router tests..."
