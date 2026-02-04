## Unit tests for discovery module
## Tests: PeerInfo, DiscoveryMessage, serialization, node ID generation

import unittest
import std/[json, times, sets, strutils, options, sequtils]
import ../src/p2p/discovery

suite "PeerInfo":

  test "PeerInfo toJson creates valid JSON":
    let peer = PeerInfo(
      nodeId: "test-node",
      address: "192.168.1.100",
      port: 11435,
      capabilities: {pcInference, pcGPU},
      models: @["model-a", "model-b"],
      memoryMB: 16384,
      gpuMemoryMB: 8192,
      lastSeen: 1234567890.0,
      latencyMs: 5.5
    )
    let json = peer.toJson()
    check json["nodeId"].getStr() == "test-node"
    check json["address"].getStr() == "192.168.1.100"
    check json["port"].getInt() == 11435
    check json["memoryMB"].getInt() == 16384
    check json["gpuMemoryMB"].getInt() == 8192

  test "PeerInfo fromJson parses correctly":
    let json = %*{
      "nodeId": "parsed-node",
      "address": "10.0.0.1",
      "port": 8080,
      "capabilities": ["inference", "gpu", "model"],
      "models": ["llama", "mistral"],
      "memoryMB": 32768,
      "gpuMemoryMB": 16384,
      "lastSeen": 0.0,
      "latencyMs": 10.0
    }
    let peer = fromJson(json)
    check peer.nodeId == "parsed-node"
    check peer.address == "10.0.0.1"
    check peer.port == 8080
    check pcInference in peer.capabilities
    check pcGPU in peer.capabilities
    check pcModel in peer.capabilities
    check peer.models.len == 2

  test "PeerInfo roundtrip":
    let original = PeerInfo(
      nodeId: "roundtrip",
      address: "127.0.0.1",
      port: 5000,
      capabilities: {pcRelay},
      models: @["test"],
      memoryMB: 4096,
      gpuMemoryMB: 0,
      lastSeen: epochTime(),
      latencyMs: 0.0
    )
    let parsed = fromJson(original.toJson())
    check parsed.nodeId == original.nodeId
    check parsed.address == original.address
    check parsed.port == original.port
    check pcRelay in parsed.capabilities

suite "PeerCapability":

  test "capabilities set operations":
    var caps: set[PeerCapability] = {pcInference}
    caps.incl(pcGPU)
    check pcInference in caps
    check pcGPU in caps
    check pcModel notin caps

  test "empty capabilities":
    let caps: set[PeerCapability] = {}
    check pcInference notin caps
    check caps.card == 0

suite "DiscoveryMessage":

  test "toJson creates valid JSON":
    let peer = PeerInfo(
      nodeId: "msg-node",
      address: "192.168.1.1",
      port: 11435,
      capabilities: {},
      models: @[],
      memoryMB: 0,
      gpuMemoryMB: 0,
      lastSeen: 0.0,
      latencyMs: 0.0
    )
    let msg = DiscoveryMessage(
      msgType: dmtAnnounce,
      nodeId: "msg-node",
      peer: peer,
      timestamp: 1234567890.0
    )
    let json = msg.toJson()
    check json["type"].getStr() == "dmtAnnounce"
    check json["nodeId"].getStr() == "msg-node"

  test "parseDiscoveryMessage parses announce":
    let json = %*{
      "type": "dmtAnnounce",
      "nodeId": "announce-node",
      "peer": {
        "nodeId": "announce-node",
        "address": "10.0.0.1",
        "port": 11435,
        "capabilities": [],
        "models": [],
        "memoryMB": 8192,
        "gpuMemoryMB": 0,
        "lastSeen": 0.0,
        "latencyMs": 0.0
      },
      "timestamp": 1234567890.0
    }
    let msg = parseDiscoveryMessage($json)
    check msg.msgType == dmtAnnounce
    check msg.nodeId == "announce-node"

  test "parseDiscoveryMessage handles all types":
    for msgType in [dmtAnnounce, dmtQuery, dmtResponse, dmtHeartbeat, dmtLeave]:
      let json = %*{
        "type": $msgType,
        "nodeId": "type-test",
        "peer": {
          "nodeId": "type-test",
          "address": "127.0.0.1",
          "port": 11435,
          "capabilities": [],
          "models": [],
          "memoryMB": 0,
          "gpuMemoryMB": 0,
          "lastSeen": 0.0,
          "latencyMs": 0.0
        },
        "timestamp": 0.0
      }
      let msg = parseDiscoveryMessage($json)
      check msg.msgType == msgType

suite "Node ID Generation":

  test "generateNodeId produces non-empty ID":
    let id = generateNodeId()
    check id.len > 0

  test "generateNodeId starts with 'node-'":
    let id = generateNodeId()
    check id.startsWith("node-")

  test "generateNodeId has correct format":
    let id = generateNodeId()
    # Should be "node-" followed by 8 lowercase letters
    check id.len == 13  # "node-" (5) + 8 letters
    check id[5..12].allIt(it in 'a'..'z')

suite "Local IP Detection":

  test "getLocalIP returns non-empty string":
    let ip = getLocalIP()
    check ip.len > 0

  test "getLocalIP returns valid format":
    let ip = getLocalIP()
    # Should contain dots (IPv4)
    check '.' in ip

suite "Discovery Constants":

  test "MDNS_PORT is standard":
    check MDNS_PORT == 5353

  test "BROADCAST_PORT is set":
    check BROADCAST_PORT == 11435

  test "DISCOVERY_INTERVAL is reasonable":
    check DISCOVERY_INTERVAL > 0

  test "PEER_TIMEOUT is reasonable":
    check PEER_TIMEOUT > DISCOVERY_INTERVAL

suite "Discovery Service Creation":

  test "newDiscoveryService creates service":
    let service = newDiscoveryService(
      models = @["test-model"],
      hasGPU = true,
      memoryMB = 16384
    )
    check service.nodeId.len > 0
    check service.localInfo.models.len == 1
    check pcGPU in service.localInfo.capabilities
    check service.running == false

  test "newDiscoveryService with custom nodeId":
    let service = newDiscoveryService(
      nodeId = "custom-node-id",
      models = @[],
      hasGPU = false
    )
    check service.nodeId == "custom-node-id"

  test "newDiscoveryService sets inference capability":
    let service = newDiscoveryService()
    check pcInference in service.localInfo.capabilities

  test "newDiscoveryService sets model capability when models provided":
    let service = newDiscoveryService(models = @["model"])
    check pcModel in service.localInfo.capabilities

suite "Peer Query Functions":

  test "getPeers returns empty initially":
    let service = newDiscoveryService()
    check service.getPeers().len == 0

  test "getPeerById returns none for unknown":
    let service = newDiscoveryService()
    check service.getPeerById("unknown").isNone()

  test "updateLocalModels modifies capability":
    let service = newDiscoveryService(models = @[])
    check pcModel notin service.localInfo.capabilities

    service.updateLocalModels(@["new-model"])
    check pcModel in service.localInfo.capabilities
    check service.localInfo.models == @["new-model"]

  test "updateLocalModels clears capability when empty":
    let service = newDiscoveryService(models = @["old"])
    check pcModel in service.localInfo.capabilities

    service.updateLocalModels(@[])
    check pcModel notin service.localInfo.capabilities

suite "Statistics":

  test "getStats returns valid JSON":
    let service = newDiscoveryService(
      nodeId = "stats-test",
      models = @["model-x"]
    )
    let stats = service.getStats()
    check stats["nodeId"].getStr() == "stats-test"
    check stats["running"].getBool() == false
    check stats["peerCount"].getInt() == 0

when isMainModule:
  echo "Running discovery tests..."
