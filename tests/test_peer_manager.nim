## Unit tests for peer_manager module
## Tests: Message serialization, peer connection state, utilities

import unittest
import std/[json, options, strutils]
import ../src/p2p/discovery
import ../src/p2p/peer_manager

suite "Message Serialization":

  test "Message toJson creates valid JSON":
    let msg = Message(
      msgType: mtHeartbeat,
      requestId: "req-123",
      nodeId: "node-abc",
      payload: %*{"key": "value"},
      timestamp: 1234567890.0
    )
    let json = msg.toJson()
    check json["type"].getStr() == "mtHeartbeat"
    check json["requestId"].getStr() == "req-123"
    check json["nodeId"].getStr() == "node-abc"

  test "parseMessage roundtrip":
    let original = Message(
      msgType: mtHeartbeat,
      requestId: "req-456",
      nodeId: "node-xyz",
      payload: %*{"data": 123},
      timestamp: 0.0
    )
    let encoded = $original.toJson()
    let parsed = parseMessage(encoded)
    check parsed.msgType == original.msgType
    check parsed.requestId == original.requestId
    check parsed.payload["data"].getInt() == 123

  test "generateRequestId produces IDs":
    let id1 = generateRequestId()
    check id1.len > 0
    check '-' in id1  # Format: timestamp-random

  test "encodeMessage format":
    let msg = Message(
      msgType: mtHeartbeat,
      requestId: "test",
      nodeId: "node",
      payload: %*{},
      timestamp: 0.0
    )
    let encoded = encodeMessage(msg)
    # Should have length prefix
    check encoded.len > 4

  test "decodeMessageLength parses header":
    # Create a valid 4-byte header for length 256 (big-endian)
    var header = "\x00\x00\x01\x00"  # 256 in big-endian
    let length = decodeMessageLength(header)
    check length == 256

suite "Peer Connection":

  test "newPeerConnection creates connection":
    let peerInfo = PeerInfo(
      nodeId: "test-node",
      address: "127.0.0.1",
      port: 8080,
      capabilities: {pcInference},
      models: @["test-model"],
      memoryMB: 8192,
      gpuMemoryMB: 0,
      lastSeen: 0.0,
      latencyMs: 0.0
    )
    let conn = newPeerConnection(peerInfo)
    check conn.info.nodeId == "test-node"
    check conn.state == psDisconnected

  test "isConnected returns false for new connection":
    let peerInfo = PeerInfo(
      nodeId: "test",
      address: "127.0.0.1",
      port: 8080,
      capabilities: {},
      models: @[],
      memoryMB: 0,
      gpuMemoryMB: 0,
      lastSeen: 0.0,
      latencyMs: 0.0
    )
    let conn = newPeerConnection(peerInfo)
    check conn.isConnected() == false

suite "Peer Manager Creation":

  test "newPeerManager creates manager":
    let localInfo = PeerInfo(
      nodeId: "local-node",
      address: "127.0.0.1",
      port: 11436,
      capabilities: {pcInference},
      models: @["model-a"],
      memoryMB: 16384,
      gpuMemoryMB: 8192,
      lastSeen: 0.0,
      latencyMs: 0.0
    )
    let pm = newPeerManager("local-node", localInfo)
    check pm.localInfo.nodeId == "local-node"
    check pm.running == false

  test "getConnectedPeers empty initially":
    let localInfo = PeerInfo(
      nodeId: "local",
      address: "127.0.0.1",
      port: 11436,
      capabilities: {},
      models: @[],
      memoryMB: 0,
      gpuMemoryMB: 0,
      lastSeen: 0.0,
      latencyMs: 0.0
    )
    let pm = newPeerManager("local", localInfo)
    check pm.getConnectedPeers().len == 0

  test "getPeerConnection returns none for unknown peer":
    let localInfo = PeerInfo(
      nodeId: "local",
      address: "127.0.0.1",
      port: 11436,
      capabilities: {},
      models: @[],
      memoryMB: 0,
      gpuMemoryMB: 0,
      lastSeen: 0.0,
      latencyMs: 0.0
    )
    let pm = newPeerManager("local", localInfo)
    check pm.getPeerConnection("unknown-node").isNone()

suite "Protocol Constants":

  test "DEFAULT_CONNECTION_TIMEOUT is reasonable":
    check DEFAULT_CONNECTION_TIMEOUT > 0

  test "DEFAULT_HEARTBEAT_INTERVAL is reasonable":
    check DEFAULT_HEARTBEAT_INTERVAL > 0

  test "DEFAULT_MAX_PEERS is reasonable":
    check DEFAULT_MAX_PEERS > 0

when isMainModule:
  echo "Running peer_manager tests..."
