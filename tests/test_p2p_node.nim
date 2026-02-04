## Unit tests for p2p_node module
## Tests: P2PNodeConfig, NodeState, P2PNode, configuration functions

import unittest
import std/[json, os, options]
import ../src/p2p/p2p_node

suite "NodeState":

  test "NodeState enum values":
    check nsInitialized != nsStarting
    check nsStarting != nsRunning
    check nsRunning != nsStopping
    check nsStopping != nsStopped

  test "NodeState lifecycle order":
    # Verify the typical state transitions
    let states = [nsInitialized, nsStarting, nsRunning, nsStopping, nsStopped]
    check states.len == 5

suite "P2PNodeConfig":

  test "newP2PNode uses default config values":
    # Test default config via newP2PNode since defaultConfig() is ambiguous
    let node = newP2PNode()
    # nodeId is auto-generated so it won't be empty
    check node.config.nodeId.len > 0
    check node.config.listenPort == BROADCAST_PORT
    check node.config.advertise == true
    check node.config.models.len == 0
    check node.config.hasGPU == false
    check node.config.memoryMB == 8192
    check node.config.gpuMemoryMB == 0
    check node.config.routingStrategy == rsLocalFirst
    check node.config.maxPeers == DEFAULT_MAX_PEERS

  test "P2PNodeConfig custom values":
    let config = P2PNodeConfig(
      nodeId: "custom-node-123",
      listenPort: 12345,
      advertise: false,
      models: @["mistral-7b", "llama-3-8b"],
      hasGPU: true,
      memoryMB: 16384,
      gpuMemoryMB: 8192,
      routingStrategy: rsLowestLatency,
      maxPeers: 64
    )
    check config.nodeId == "custom-node-123"
    check config.listenPort == 12345
    check config.advertise == false
    check config.models.len == 2
    check config.models[0] == "mistral-7b"
    check config.hasGPU == true
    check config.memoryMB == 16384
    check config.gpuMemoryMB == 8192
    check config.routingStrategy == rsLowestLatency
    check config.maxPeers == 64

  test "P2PNodeConfig toJson":
    let config = P2PNodeConfig(
      nodeId: "test-node",
      listenPort: 11435,
      advertise: true,
      models: @["model-a"],
      hasGPU: false,
      memoryMB: 8192,
      gpuMemoryMB: 0,
      routingStrategy: rsRoundRobin,
      maxPeers: 32
    )
    let json = config.toJson()
    check json["nodeId"].getStr() == "test-node"
    check json["listenPort"].getInt() == 11435
    check json["advertise"].getBool() == true
    check json["models"].len == 1
    check json["models"][0].getStr() == "model-a"
    check json["hasGPU"].getBool() == false
    check json["memoryMB"].getInt() == 8192
    check json["maxPeers"].getInt() == 32

suite "loadConfig":

  test "loadConfig returns default for missing file":
    let config = loadConfig("/nonexistent/path/config.json")
    # Should return default config values
    check config.advertise == true
    check config.memoryMB == 8192

  test "loadConfig with valid JSON file":
    # Create a temp config file
    let tempPath = getTempDir() / "test_p2p_config.json"
    let content = """
    {
      "nodeId": "loaded-node",
      "listenPort": 9999,
      "advertise": false,
      "models": ["model1", "model2"],
      "hasGPU": true,
      "memoryMB": 4096,
      "gpuMemoryMB": 2048,
      "routingStrategy": "lowest_latency",
      "maxPeers": 16
    }
    """
    writeFile(tempPath, content)

    let config = loadConfig(tempPath)
    check config.nodeId == "loaded-node"
    check config.listenPort == 9999
    check config.advertise == false
    check config.models.len == 2
    check config.hasGPU == true
    check config.memoryMB == 4096
    check config.gpuMemoryMB == 2048
    check config.routingStrategy == rsLowestLatency
    check config.maxPeers == 16

    # Cleanup
    removeFile(tempPath)

  test "loadConfig parses routing strategies":
    let tempPath = getTempDir() / "test_routing_config.json"

    # Test each routing strategy
    for (stratName, stratVal) in [
      ("lowest_latency", rsLowestLatency),
      ("round_robin", rsRoundRobin),
      ("lowest_load", rsLowestLoad),
      ("random", rsRandom),
      ("local_first", rsLocalFirst)
    ]:
      let content = "{\"routingStrategy\": \"" & stratName & "\"}"
      writeFile(tempPath, content)
      let config = loadConfig(tempPath)
      check config.routingStrategy == stratVal

    # Cleanup
    removeFile(tempPath)

suite "P2PNode Creation":

  test "newP2PNode creates node with default config":
    let node = newP2PNode()
    check node.state == nsInitialized
    check node.config.nodeId.len > 0  # Auto-generated
    check node.config.advertise == true
    check node.requestsHandled == 0
    check node.requestsRouted == 0
    check node.startTime == 0.0

  test "newP2PNode creates node with custom config":
    let config = P2PNodeConfig(
      nodeId: "custom-id",
      listenPort: 12000,
      advertise: true,
      models: @["test-model"],
      hasGPU: false,
      memoryMB: 4096,
      gpuMemoryMB: 0,
      routingStrategy: rsRoundRobin,
      maxPeers: 16
    )
    let node = newP2PNode(config)
    check node.state == nsInitialized
    check node.config.nodeId == "custom-id"
    check node.config.listenPort == 12000
    check node.config.models == @["test-model"]
    check node.config.routingStrategy == rsRoundRobin

  test "newP2PNode auto-generates nodeId if empty":
    let config = P2PNodeConfig(
      nodeId: "",  # Empty, should be auto-generated
      listenPort: 11435
    )
    let node = newP2PNode(config)
    check node.config.nodeId.len > 0
    check node.config.nodeId != ""

  test "newP2PNode creates discovery service":
    let node = newP2PNode()
    check node.discovery != nil

  test "newP2PNode creates peer manager":
    let node = newP2PNode()
    check node.peerManager != nil

  test "newP2PNode creates router":
    let node = newP2PNode()
    check node.router != nil

suite "P2PNode State":

  test "isRunning returns false for initialized node":
    let node = newP2PNode()
    check node.isRunning() == false

  test "initial state is nsInitialized":
    let node = newP2PNode()
    check node.state == nsInitialized

suite "P2PNode Callbacks":

  test "callbacks are nil by default":
    let node = newP2PNode()
    check node.onPeerJoined == nil
    check node.onPeerLeft == nil
    check node.onInferenceRequest == nil

  test "callbacks can be set":
    let node = newP2PNode()
    var peerJoinedCalled = false

    node.onPeerJoined = proc(peer: PeerInfo) =
      peerJoinedCalled = true

    check node.onPeerJoined != nil

suite "P2PNode Models":

  test "updateModels changes local models":
    let config = P2PNodeConfig(
      nodeId: "test",
      models: @["initial-model"]
    )
    let node = newP2PNode(config)

    node.updateModels(@["new-model-1", "new-model-2"])

    check node.config.models.len == 2
    check node.config.models[0] == "new-model-1"
    check node.config.models[1] == "new-model-2"

suite "P2PNode Statistics":

  test "getStats returns JSON":
    let config = P2PNodeConfig(
      nodeId: "stats-test-node",
      models: @["test-model"]
    )
    let node = newP2PNode(config)

    let stats = node.getStats()
    check stats["nodeId"].getStr() == "stats-test-node"
    check stats["state"].getStr() == "nsInitialized"
    check stats["requestsHandled"].getInt() == 0
    check stats["requestsRouted"].getInt() == 0
    check stats.hasKey("config")
    check stats.hasKey("discovery")
    check stats.hasKey("peerManager")
    check stats.hasKey("router")

  test "getStats includes uptime":
    let node = newP2PNode()
    let stats = node.getStats()
    check stats.hasKey("uptime")
    check stats["uptime"].getFloat() >= 0.0

suite "P2PNodeError":

  test "P2PNodeError is catchable":
    var caught = false
    try:
      raise newException(P2PNodeError, "Test P2P error")
    except P2PNodeError as e:
      caught = true
      check e.msg == "Test P2P error"
    check caught == true

suite "Peer Management API":

  test "getPeers returns empty list initially":
    let node = newP2PNode()
    let peers = node.getPeers()
    check peers.len == 0

  test "getConnectedPeers returns empty list initially":
    let node = newP2PNode()
    let peers = node.getConnectedPeers()
    check peers.len == 0

  test "findPeersWithModel returns empty for unknown model":
    let node = newP2PNode()
    let peers = node.findPeersWithModel("nonexistent-model")
    check peers.len == 0

  test "getBestPeerForModel returns none for unknown model":
    let node = newP2PNode()
    let best = node.getBestPeerForModel("nonexistent-model")
    check best.isNone

when isMainModule:
  echo "Running p2p_node tests..."
