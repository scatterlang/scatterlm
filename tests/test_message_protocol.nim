## Unit tests for message_protocol module
## Tests: Message types, serialization, protocol messages

import unittest
import std/[json, times, math]
import ../src/p2p/message_protocol

suite "ChatMessage":

  test "toJson creates valid JSON":
    let msg = ChatMessage(role: "user", content: "Hello!")
    let json = msg.toJson()
    check json["role"].getStr() == "user"
    check json["content"].getStr() == "Hello!"

  test "chatMessageFromJson parses correctly":
    let json = %*{"role": "assistant", "content": "Hi there!"}
    let msg = chatMessageFromJson(json)
    check msg.role == "assistant"
    check msg.content == "Hi there!"

  test "roundtrip preserves data":
    let original = ChatMessage(role: "system", content: "You are helpful.")
    let parsed = chatMessageFromJson(original.toJson())
    check parsed.role == original.role
    check parsed.content == original.content

suite "InferenceRequest":

  test "toJson creates valid JSON":
    let req = InferenceRequest(
      requestId: "req-123",
      model: "mistral-7b",
      messages: @[ChatMessage(role: "user", content: "test")],
      temperature: 0.7,
      topP: 1.0,
      maxTokens: 100,
      stream: true,
      stop: @["STOP"],
      presencePenalty: 0.0,
      frequencyPenalty: 0.0
    )
    let json = req.toJson()
    check json["requestId"].getStr() == "req-123"
    check json["model"].getStr() == "mistral-7b"
    check abs(json["temperature"].getFloat() - 0.7) < 0.01
    check json["stream"].getBool() == true

  test "inferenceRequestFromJson parses correctly":
    let json = %*{
      "requestId": "req-456",
      "model": "llama-2",
      "messages": [{"role": "user", "content": "hi"}],
      "temperature": 0.5,
      "top_p": 0.9,
      "max_tokens": 50,
      "stream": false,
      "stop": [],
      "presence_penalty": 0.1,
      "frequency_penalty": 0.2
    }
    let req = inferenceRequestFromJson(json)
    check req.requestId == "req-456"
    check req.model == "llama-2"
    check req.temperature == 0.5

suite "InferenceChunk":

  test "toJson creates valid JSON":
    let chunk = InferenceChunk(
      requestId: "req-789",
      index: 0,
      delta: "Hello",
      finishReason: "",
      isComplete: false
    )
    let json = chunk.toJson()
    check json["requestId"].getStr() == "req-789"
    check json["delta"].getStr() == "Hello"
    check json["is_complete"].getBool() == false

  test "inferenceChunkFromJson parses correctly":
    let json = %*{
      "requestId": "req-abc",
      "index": 1,
      "delta": " world",
      "finish_reason": "stop",
      "is_complete": true
    }
    let chunk = inferenceChunkFromJson(json)
    check chunk.requestId == "req-abc"
    check chunk.index == 1
    check chunk.delta == " world"
    check chunk.isComplete == true

suite "InferenceResponse":

  test "toJson creates valid JSON":
    let resp = InferenceResponse(
      requestId: "req-final",
      model: "model-x",
      content: "Generated text",
      finishReason: "stop",
      promptTokens: 10,
      completionTokens: 5,
      totalTokens: 15,
      latencyMs: 123.45
    )
    let json = resp.toJson()
    check json["requestId"].getStr() == "req-final"
    check json["content"].getStr() == "Generated text"
    check json["usage"]["total_tokens"].getInt() == 15

  test "inferenceResponseFromJson parses correctly":
    let json = %*{
      "requestId": "req-resp",
      "model": "model-y",
      "content": "Output",
      "finish_reason": "length",
      "usage": {
        "prompt_tokens": 20,
        "completion_tokens": 30,
        "total_tokens": 50
      },
      "latency_ms": 200.5
    }
    let resp = inferenceResponseFromJson(json)
    check resp.requestId == "req-resp"
    check resp.finishReason == "length"
    check resp.totalTokens == 50

suite "ModelInfo":

  test "toJson creates valid JSON":
    let info = ModelInfo(
      name: "mistral-7b-q4",
      size: 4_000_000_000,
      quantization: "Q4_K_M",
      contextLength: 8192,
      loaded: true
    )
    let json = info.toJson()
    check json["name"].getStr() == "mistral-7b-q4"
    check json["quantization"].getStr() == "Q4_K_M"
    check json["loaded"].getBool() == true

  test "modelInfoFromJson parses correctly":
    let json = %*{
      "name": "llama-2-7b",
      "size": 3_500_000_000,
      "quantization": "Q5_K_M",
      "context_length": 4096,
      "loaded": false
    }
    let info = modelInfoFromJson(json)
    check info.name == "llama-2-7b"
    check info.contextLength == 4096

suite "PeerLoad":

  test "toJson creates valid JSON":
    let load = PeerLoad(
      nodeId: "node-123",
      activeSessions: 2,
      queuedRequests: 5,
      gpuMemoryUsedMB: 4096,
      gpuMemoryFreeMB: 4096,
      cpuPercent: 45.5,
      tokensPerSec: 25.3
    )
    let json = load.toJson()
    check json["nodeId"].getStr() == "node-123"
    check json["active_sessions"].getInt() == 2
    check abs(json["tokens_per_sec"].getFloat() - 25.3) < 0.01

  test "peerLoadFromJson parses correctly":
    let json = %*{
      "nodeId": "node-456",
      "active_sessions": 3,
      "queued_requests": 10,
      "gpu_memory_used_mb": 8000,
      "gpu_memory_free_mb": 192,
      "cpu_percent": 80.0,
      "tokens_per_sec": 15.0
    }
    let load = peerLoadFromJson(json)
    check load.nodeId == "node-456"
    check load.activeSessions == 3

suite "Protocol Messages":

  test "newProtocolMessage creates message":
    let msg = newProtocolMessage("test.action", %*{"key": "value"})
    check msg.version == PROTOCOL_VERSION
    check msg.action == "test.action"

  test "toJson creates valid JSON":
    let msg = newProtocolMessage("ping", newJObject())
    let json = msg.toJson()
    check json["v"].getInt() == PROTOCOL_VERSION
    check json["action"].getStr() == "ping"

  test "protocolMessageFromJson parses correctly":
    let json = %*{
      "v": 1,
      "action": "pong",
      "payload": {"data": 123},
      "ts": 1234567890.0
    }
    let msg = protocolMessageFromJson(json)
    check msg.version == 1
    check msg.action == "pong"

suite "Message Factories":

  test "createInferenceRequest":
    let req = InferenceRequest(
      requestId: "req-1",
      model: "test",
      messages: @[],
      temperature: 0.7,
      topP: 1.0,
      maxTokens: 100,
      stream: false,
      stop: @[],
      presencePenalty: 0.0,
      frequencyPenalty: 0.0
    )
    let msg = createInferenceRequest(req)
    check msg.action == "inference.request"

  test "createInferenceChunk":
    let chunk = InferenceChunk(
      requestId: "req-2",
      index: 0,
      delta: "text",
      finishReason: "",
      isComplete: false
    )
    let msg = createInferenceChunk(chunk)
    check msg.action == "inference.chunk"

  test "createInferenceComplete":
    let resp = InferenceResponse(
      requestId: "req-3",
      model: "test",
      content: "output",
      finishReason: "stop",
      promptTokens: 1,
      completionTokens: 1,
      totalTokens: 2,
      latencyMs: 10.0
    )
    let msg = createInferenceComplete(resp)
    check msg.action == "inference.complete"

  test "createInferenceError":
    let msg = createInferenceError("req-4", "Something went wrong")
    check msg.action == "inference.error"

  test "createModelQuery":
    let msg = createModelQuery("llama")
    check msg.action == "model.query"

  test "createLoadQuery":
    let msg = createLoadQuery()
    check msg.action == "load.query"

  test "createError":
    let msg = createError("ERR_001", "Test error")
    check msg.action == "error"

suite "Streaming Session":

  test "newStreamingSession creates session":
    let session = newStreamingSession("req-stream", "node-1", "model-a")
    check session.requestId == "req-stream"
    check session.nodeId == "node-1"
    check session.chunks.len == 0

  test "addChunk accumulates chunks":
    var session = newStreamingSession("req-s", "node", "model")
    let chunk1 = InferenceChunk(requestId: "req-s", index: 0, delta: "Hello", finishReason: "", isComplete: false)
    let chunk2 = InferenceChunk(requestId: "req-s", index: 1, delta: " World", finishReason: "", isComplete: false)
    session.addChunk(chunk1)
    session.addChunk(chunk2)
    check session.chunks.len == 2

  test "getFullResponse concatenates chunks":
    var session = newStreamingSession("req-full", "node", "model")
    session.addChunk(InferenceChunk(requestId: "req-full", index: 0, delta: "A", finishReason: "", isComplete: false))
    session.addChunk(InferenceChunk(requestId: "req-full", index: 1, delta: "B", finishReason: "", isComplete: false))
    session.addChunk(InferenceChunk(requestId: "req-full", index: 2, delta: "C", finishReason: "", isComplete: false))
    check session.getFullResponse() == "ABC"

when isMainModule:
  echo "Running message_protocol tests..."
