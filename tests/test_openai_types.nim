## Unit tests for openai_types module
## Tests: Request/Response types, JSON serialization/parsing

import unittest
import std/[json, options, times, strutils]
import ../src/runtime/openai_types

suite "ChatMessage":

  test "ChatMessage creation":
    let msg = ChatMessage(role: "user", content: "Hello!")
    check msg.role == "user"
    check msg.content == "Hello!"

  test "ChatMessage toJson":
    let msg = ChatMessage(role: "assistant", content: "Hi there!")
    let json = msg.toJson()
    check json["role"].getStr() == "assistant"
    check json["content"].getStr() == "Hi there!"

  test "parseChatMessage":
    let json = %*{"role": "system", "content": "You are helpful."}
    let msg = parseChatMessage(json)
    check msg.role == "system"
    check msg.content == "You are helpful."

suite "ChatCompletionRequest":

  test "parseChatCompletionRequest basic":
    let json = %*{
      "model": "mistral-7b",
      "messages": [
        {"role": "user", "content": "Hello"}
      ]
    }
    let req = parseChatCompletionRequest(json)
    check req.model == "mistral-7b"
    check req.messages.len == 1
    check req.messages[0].content == "Hello"

  test "parseChatCompletionRequest with options":
    let json = %*{
      "model": "test",
      "messages": [{"role": "user", "content": "test"}],
      "temperature": 0.7,
      "top_p": 0.9,
      "n": 1,
      "stream": true,
      "max_tokens": 256,
      "presence_penalty": 0.5,
      "frequency_penalty": 0.3
    }
    let req = parseChatCompletionRequest(json)
    check req.temperature.get() == 0.7'f32
    check req.top_p.get() == 0.9'f32
    check req.n.get() == 1
    check req.stream.get() == true
    check req.max_tokens.get() == 256

  test "parseChatCompletionRequest stop string":
    let json = %*{
      "model": "test",
      "messages": [{"role": "user", "content": "test"}],
      "stop": "STOP"
    }
    let req = parseChatCompletionRequest(json)
    check req.stop.isSome
    check req.stop.get() == @["STOP"]

  test "parseChatCompletionRequest stop array":
    let json = %*{
      "model": "test",
      "messages": [{"role": "user", "content": "test"}],
      "stop": ["END", "STOP", "###"]
    }
    let req = parseChatCompletionRequest(json)
    check req.stop.get().len == 3

suite "CompletionRequest":

  test "parseCompletionRequest":
    let json = %*{
      "model": "test",
      "prompt": "Once upon a time",
      "max_tokens": 100,
      "temperature": 0.8
    }
    let req = parseCompletionRequest(json)
    check req.model == "test"
    check req.prompt == "Once upon a time"
    check req.max_tokens.get() == 100
    check req.temperature.get() == 0.8'f32

suite "UsageInfo":

  test "UsageInfo toJson":
    let usage = UsageInfo(
      prompt_tokens: 10,
      completion_tokens: 20,
      total_tokens: 30
    )
    let json = usage.toJson()
    check json["prompt_tokens"].getInt() == 10
    check json["completion_tokens"].getInt() == 20
    check json["total_tokens"].getInt() == 30

suite "ChatChoice":

  test "ChatChoice toJson":
    let choice = ChatChoice(
      index: 0,
      message: ChatMessage(role: "assistant", content: "Response"),
      finish_reason: "stop"
    )
    let json = choice.toJson()
    check json["index"].getInt() == 0
    check json["finish_reason"].getStr() == "stop"
    check json["message"]["content"].getStr() == "Response"

suite "ChatCompletionResponse":

  test "ChatCompletionResponse toJson":
    let resp = ChatCompletionResponse(
      id: "chatcmpl-123",
      objectType: "chat.completion",
      created: 1234567890,
      model: "test-model",
      choices: @[ChatChoice(
        index: 0,
        message: ChatMessage(role: "assistant", content: "Hello"),
        finish_reason: "stop"
      )],
      usage: UsageInfo(prompt_tokens: 5, completion_tokens: 3, total_tokens: 8)
    )
    let json = resp.toJson()
    check json["id"].getStr() == "chatcmpl-123"
    check json["object"].getStr() == "chat.completion"
    check json["model"].getStr() == "test-model"
    check json["choices"].len == 1
    check json["usage"]["total_tokens"].getInt() == 8

suite "ChatDelta":

  test "ChatDelta toJson empty":
    let delta = ChatDelta()
    let json = delta.toJson()
    check json.kind == JObject

  test "ChatDelta toJson with content":
    let delta = ChatDelta(role: "assistant", content: "Hello")
    let json = delta.toJson()
    check json["role"].getStr() == "assistant"
    check json["content"].getStr() == "Hello"

suite "ChatChoiceDelta":

  test "ChatChoiceDelta toJson without finish":
    let choice = ChatChoiceDelta(
      index: 0,
      delta: ChatDelta(content: "Hi"),
      finish_reason: none(string)
    )
    let json = choice.toJson()
    check json["index"].getInt() == 0
    check json["finish_reason"].kind == JNull

  test "ChatChoiceDelta toJson with finish":
    let choice = ChatChoiceDelta(
      index: 0,
      delta: ChatDelta(),
      finish_reason: some("stop")
    )
    let json = choice.toJson()
    check json["finish_reason"].getStr() == "stop"

suite "ChatCompletionChunk":

  test "ChatCompletionChunk toJson":
    let chunk = ChatCompletionChunk(
      id: "chatcmpl-chunk-1",
      objectType: "chat.completion.chunk",
      created: 1234567890,
      model: "test",
      choices: @[ChatChoiceDelta(
        index: 0,
        delta: ChatDelta(content: "token"),
        finish_reason: none(string)
      )]
    )
    let json = chunk.toJson()
    check json["object"].getStr() == "chat.completion.chunk"
    check json["choices"].len == 1

suite "ModelInfo":

  test "ModelInfo toJson":
    let model = ModelInfo(
      id: "test-model",
      objectType: "model",
      created: 0,
      owned_by: "scatterlm"
    )
    let json = model.toJson()
    check json["id"].getStr() == "test-model"
    check json["object"].getStr() == "model"
    check json["owned_by"].getStr() == "scatterlm"

suite "ModelsResponse":

  test "ModelsResponse toJson":
    let resp = ModelsResponse(
      objectType: "list",
      data: @[
        ModelInfo(id: "model-1", objectType: "model", created: 0, owned_by: "test"),
        ModelInfo(id: "model-2", objectType: "model", created: 0, owned_by: "test")
      ]
    )
    let json = resp.toJson()
    check json["object"].getStr() == "list"
    check json["data"].len == 2

suite "APIError":

  test "APIError toJson basic":
    let err = APIError(
      message: "Something went wrong",
      errorType: "invalid_request"
    )
    let json = err.toJson()
    check json["message"].getStr() == "Something went wrong"
    check json["type"].getStr() == "invalid_request"

  test "APIError toJson with optional fields":
    let err = APIError(
      message: "Invalid param",
      errorType: "invalid_request",
      param: some("temperature"),
      code: some("invalid_value")
    )
    let json = err.toJson()
    check json["param"].getStr() == "temperature"
    check json["code"].getStr() == "invalid_value"

suite "ErrorResponse":

  test "ErrorResponse toJson":
    let resp = ErrorResponse(
      error: APIError(message: "Error", errorType: "server_error")
    )
    let json = resp.toJson()
    check json["error"]["message"].getStr() == "Error"

suite "Helpers":

  test "generateCompletionId":
    let id1 = generateCompletionId()
    check id1.startsWith("chatcmpl-")
    check id1.len > 9

  test "currentTimestamp":
    let ts = currentTimestamp()
    check ts > 0

when isMainModule:
  echo "Running openai_types tests..."
