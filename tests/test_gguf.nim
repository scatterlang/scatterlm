## Unit tests for gguf module
## Tests: Security validation, types, parsing

import unittest
import std/[strutils, json]
import ../src/runtime/gguf

suite "GGUF Security Validation":

  test "validateTensorName accepts valid names":
    # Should not raise
    validateTensorName("model.layers.0.attention.wq.weight")
    validateTensorName("token_embd.weight")
    validateTensorName("output_norm.weight")
    validateTensorName("lm_head.weight")

  test "validateTensorName rejects empty name":
    expect(GGUFSecurityError):
      validateTensorName("")

  test "validateTensorName rejects path traversal":
    expect(GGUFSecurityError):
      validateTensorName("../etc/passwd")
    expect(GGUFSecurityError):
      validateTensorName("model..weight")

  test "validateTensorName rejects absolute paths":
    expect(GGUFSecurityError):
      validateTensorName("/etc/passwd")
    expect(GGUFSecurityError):
      validateTensorName("C:\\Windows\\system32")

  test "validateTensorName rejects dangerous characters":
    expect(GGUFSecurityError):
      validateTensorName("tensor`whoami`")
    expect(GGUFSecurityError):
      validateTensorName("tensor;rm -rf")
    expect(GGUFSecurityError):
      validateTensorName("tensor$HOME")
    expect(GGUFSecurityError):
      validateTensorName("tensor|cat")

  test "validateTensorName rejects too long names":
    let longName = 'a'.repeat(MAX_TENSOR_NAME_LENGTH + 1)
    expect(GGUFSecurityError):
      validateTensorName(longName)

  test "validateMetadataKey accepts valid keys":
    validateMetadataKey("general.name")
    validateMetadataKey("llama.context_length")
    validateMetadataKey("tokenizer.ggml.tokens")

  test "validateMetadataKey rejects empty key":
    expect(GGUFSecurityError):
      validateMetadataKey("")

  test "validateMetadataKey rejects too long keys":
    let longKey = 'x'.repeat(MAX_METADATA_KEY_LENGTH + 1)
    expect(GGUFSecurityError):
      validateMetadataKey(longKey)

  test "validateMetadataKey rejects control characters":
    expect(GGUFSecurityError):
      validateMetadataKey("key\x00value")
    expect(GGUFSecurityError):
      validateMetadataKey("key\nvalue")

suite "GGUF Types":

  test "GGUFType enum values":
    check ord(GGUF_TYPE_UINT8) == 0
    check ord(GGUF_TYPE_STRING) == 8
    check ord(GGUF_TYPE_ARRAY) == 9

  test "GGMLType enum values":
    check ord(GGML_TYPE_F32) == 0
    check ord(GGML_TYPE_F16) == 1
    check ord(GGML_TYPE_Q4_K) == 12

  test "GGUFValue uint8":
    let val = GGUFValue(kind: GGUF_TYPE_UINT8, uint8Val: 42)
    check val.kind == GGUF_TYPE_UINT8
    check val.uint8Val == 42

  test "GGUFValue string":
    let val = GGUFValue(kind: GGUF_TYPE_STRING, stringVal: "test")
    check val.kind == GGUF_TYPE_STRING
    check val.stringVal == "test"

  test "GGUFValue toJson for integers":
    let val = GGUFValue(kind: GGUF_TYPE_INT32, int32Val: 123)
    let json = val.toJson()
    check json.getInt() == 123

  test "GGUFValue toJson for string":
    let val = GGUFValue(kind: GGUF_TYPE_STRING, stringVal: "hello")
    let json = val.toJson()
    check json.getStr() == "hello"

  test "GGUFValue toJson for bool":
    let valTrue = GGUFValue(kind: GGUF_TYPE_BOOL, boolVal: true)
    let valFalse = GGUFValue(kind: GGUF_TYPE_BOOL, boolVal: false)
    check valTrue.toJson().getBool() == true
    check valFalse.toJson().getBool() == false

  test "GGUFValue toJson for float":
    let val = GGUFValue(kind: GGUF_TYPE_FLOAT32, float32Val: 3.14)
    let json = val.toJson()
    check abs(json.getFloat() - 3.14) < 0.001

suite "GGUF Constants":

  test "MAX_TENSOR_NAME_LENGTH is reasonable":
    check MAX_TENSOR_NAME_LENGTH == 1024

  test "MAX_METADATA_KEY_LENGTH is reasonable":
    check MAX_METADATA_KEY_LENGTH == 1024

  test "MAX_STRING_VALUE_LENGTH is reasonable":
    check MAX_STRING_VALUE_LENGTH == 1_000_000

when isMainModule:
  echo "Running gguf tests..."
