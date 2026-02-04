## Unit tests for openai_sse module
## Tests: SSEWriter, SSEResponseBuilder, SSE formatting helpers

import unittest
import std/[json, options, strutils]
import ../src/runtime/openai_types
import ../src/runtime/openai_sse

suite "SSEResponseBuilder":

  test "newSSEResponseBuilder creates builder":
    let builder = newSSEResponseBuilder("mistral-7b")
    check builder.model == "mistral-7b"
    check builder.completionId.len > 0
    check builder.completionId.startsWith("chatcmpl-")
    check builder.created > 0

  test "createRoleChunk creates role-only chunk":
    let builder = newSSEResponseBuilder("test-model")
    let chunk = builder.createRoleChunk()
    check chunk.model == "test-model"
    check chunk.objectType == "chat.completion.chunk"
    check chunk.choices.len == 1
    check chunk.choices[0].delta.role == "assistant"
    check chunk.choices[0].delta.content == ""
    check chunk.choices[0].finish_reason.isNone

  test "createContentChunk creates content chunk":
    let builder = newSSEResponseBuilder("test-model")
    let chunk = builder.createContentChunk("Hello")
    check chunk.model == "test-model"
    check chunk.choices.len == 1
    check chunk.choices[0].delta.content == "Hello"
    check chunk.choices[0].finish_reason.isNone

  test "createFinishChunk creates finish chunk":
    let builder = newSSEResponseBuilder("test-model")
    let chunk = builder.createFinishChunk("stop")
    check chunk.model == "test-model"
    check chunk.choices.len == 1
    check chunk.choices[0].delta.content == ""
    check chunk.choices[0].finish_reason.isSome
    check chunk.choices[0].finish_reason.get() == "stop"

  test "createFinishChunk with length reason":
    let builder = newSSEResponseBuilder("test-model")
    let chunk = builder.createFinishChunk("length")
    check chunk.choices[0].finish_reason.get() == "length"

  test "createChunk with isFirst sets role":
    let builder = newSSEResponseBuilder("test-model")
    let chunk = builder.createChunk("Hi", isFirst=true)
    check chunk.choices[0].delta.role == "assistant"
    check chunk.choices[0].delta.content == "Hi"
    check chunk.choices[0].finish_reason.isNone

  test "createChunk with isLast sets finish_reason":
    let builder = newSSEResponseBuilder("test-model")
    let chunk = builder.createChunk("", isLast=true)
    check chunk.choices[0].finish_reason.isSome
    check chunk.choices[0].finish_reason.get() == "stop"

  test "chunks share completionId":
    let builder = newSSEResponseBuilder("test-model")
    let chunk1 = builder.createRoleChunk()
    let chunk2 = builder.createContentChunk("Hello")
    let chunk3 = builder.createFinishChunk()
    check chunk1.id == chunk2.id
    check chunk2.id == chunk3.id

  test "chunks share created timestamp":
    let builder = newSSEResponseBuilder("test-model")
    let chunk1 = builder.createRoleChunk()
    let chunk2 = builder.createContentChunk("text")
    check chunk1.created == chunk2.created

suite "SSE Formatting Helpers":

  test "sseHeaders contains required headers":
    let headers = sseHeaders()
    check "Content-Type: text/event-stream" in headers
    check "Cache-Control: no-cache" in headers
    check "Connection: keep-alive" in headers
    check "Access-Control-Allow-Origin: *" in headers

  test "formatSSEData single line":
    let formatted = formatSSEData("hello")
    check formatted == "data: hello\n\n"

  test "formatSSEData multi-line":
    let formatted = formatSSEData("line1\nline2\nline3")
    check "data: line1\n" in formatted
    check "data: line2\n" in formatted
    check "data: line3\n" in formatted
    check formatted.endsWith("\n\n")

  test "formatSSEData empty string":
    let formatted = formatSSEData("")
    check formatted == "data: \n\n"

  test "formatSSEDone returns [DONE] marker":
    let done = formatSSEDone()
    check done == "data: [DONE]\n\n"

  test "formatSSEChunk formats chunk as JSON":
    let builder = newSSEResponseBuilder("test-model")
    let chunk = builder.createContentChunk("test")
    let formatted = formatSSEChunk(chunk)
    check formatted.startsWith("data: ")
    check formatted.endsWith("\n\n")
    # Parse the JSON part
    let jsonPart = formatted[6..^3]  # Remove "data: " and "\n\n"
    let parsed = parseJson(jsonPart)
    check parsed["model"].getStr() == "test-model"

suite "SSEWriter":

  test "newSSEWriter creates writer":
    # We can't test with real sockets, but we can test the state
    let writer = SSEWriter(
      socket: nil,
      headersSent: false,
      closed: false
    )
    check writer.headersSent == false
    check writer.closed == false

  test "SSEWriter close marks as closed":
    var writer = SSEWriter(
      socket: nil,
      headersSent: false,
      closed: false
    )
    writer.close()
    check writer.closed == true

  test "SSEWriter initial state":
    let writer = SSEWriter(
      socket: nil,
      headersSent: false,
      closed: false
    )
    check not writer.headersSent
    check not writer.closed

suite "ChatCompletionChunk JSON Serialization":

  test "ChatCompletionChunk toJson":
    let builder = newSSEResponseBuilder("test")
    let chunk = builder.createContentChunk("hello")
    let json = chunk.toJson()
    check json["object"].getStr() == "chat.completion.chunk"
    check json["model"].getStr() == "test"
    check json["choices"][0]["delta"]["content"].getStr() == "hello"

  test "ChatCompletionChunk with finish_reason":
    let builder = newSSEResponseBuilder("test")
    let chunk = builder.createFinishChunk("stop")
    let json = chunk.toJson()
    check json["choices"][0]["finish_reason"].getStr() == "stop"

  test "ChatCompletionChunk without finish_reason":
    let builder = newSSEResponseBuilder("test")
    let chunk = builder.createContentChunk("text")
    let json = chunk.toJson()
    # When finish_reason is none, it should be null
    check json["choices"][0]["finish_reason"].kind == JNull

suite "Streaming Sequence":

  test "complete streaming sequence":
    let builder = newSSEResponseBuilder("model")

    # First chunk: role
    let roleChunk = builder.createRoleChunk()
    check roleChunk.choices[0].delta.role == "assistant"

    # Content chunks
    var allContent = ""
    for token in ["Hello", "!", " How", " are", " you", "?"]:
      let chunk = builder.createContentChunk(token)
      allContent &= chunk.choices[0].delta.content
    check allContent == "Hello! How are you?"

    # Final chunk: finish reason
    let finishChunk = builder.createFinishChunk("stop")
    check finishChunk.choices[0].finish_reason.get() == "stop"

  test "streaming sequence IDs are consistent":
    let builder = newSSEResponseBuilder("model")
    var ids: seq[string] = @[]

    ids.add(builder.createRoleChunk().id)
    for i in 0..5:
      ids.add(builder.createContentChunk("tok" & $i).id)
    ids.add(builder.createFinishChunk().id)

    # All IDs should be the same
    for id in ids:
      check id == ids[0]

when isMainModule:
  echo "Running openai_sse tests..."
