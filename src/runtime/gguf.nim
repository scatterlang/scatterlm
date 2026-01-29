## GGUF File Format Parser
## Based on llama.cpp GGUF specification
## Bridge for Scatter to load GGUF model files
##
## ✅ SECURITY: Includes validation for tensor names and metadata

import streams, strutils, tables, json

# =============================================================================
# Security Validation
# =============================================================================

const
  MAX_TENSOR_NAME_LENGTH* = 1024   ## Maximum tensor name length
  MAX_METADATA_KEY_LENGTH* = 1024  ## Maximum metadata key length
  MAX_STRING_VALUE_LENGTH* = 1_000_000  ## Maximum string value length

type
  GGUFSecurityError* = object of CatchableError

proc validateTensorName*(name: string) =
  ## Validate tensor name to prevent path traversal and injection
  ## ✅ SECURITY: Prevents malicious tensor names from being used in file operations
  if name.len == 0:
    raise newException(GGUFSecurityError, "Empty tensor name")

  if name.len > MAX_TENSOR_NAME_LENGTH:
    raise newException(GGUFSecurityError,
      "Tensor name too long: " & $name.len & " > " & $MAX_TENSOR_NAME_LENGTH)

  # Check for path traversal
  if ".." in name:
    raise newException(GGUFSecurityError,
      "Tensor name contains path traversal: " & name)

  # Check for absolute path
  if name.startsWith("/") or (name.len >= 2 and name[1] == ':'):
    raise newException(GGUFSecurityError,
      "Tensor name looks like absolute path: " & name)

  # Check for dangerous characters
  for c in name:
    if c in {'\0', '\n', '\r', '\\', '|', '&', ';', '$', '`', '\'', '"', '<', '>'}:
      raise newException(GGUFSecurityError,
        "Tensor name contains dangerous character: " & $c)

proc validateMetadataKey*(key: string) =
  ## Validate metadata key
  ## ✅ SECURITY: Prevents malicious keys
  if key.len == 0:
    raise newException(GGUFSecurityError, "Empty metadata key")

  if key.len > MAX_METADATA_KEY_LENGTH:
    raise newException(GGUFSecurityError,
      "Metadata key too long: " & $key.len)

  for c in key:
    if c in {'\0', '\n', '\r'}:
      raise newException(GGUFSecurityError,
        "Metadata key contains control character")

type
  GGUFType* = enum
    GGUF_TYPE_UINT8 = 0
    GGUF_TYPE_INT8 = 1
    GGUF_TYPE_UINT16 = 2
    GGUF_TYPE_INT16 = 3
    GGUF_TYPE_UINT32 = 4
    GGUF_TYPE_INT32 = 5
    GGUF_TYPE_FLOAT32 = 6
    GGUF_TYPE_BOOL = 7
    GGUF_TYPE_STRING = 8
    GGUF_TYPE_ARRAY = 9
    GGUF_TYPE_UINT64 = 10
    GGUF_TYPE_INT64 = 11
    GGUF_TYPE_FLOAT64 = 12

  GGMLType* = enum
    GGML_TYPE_F32 = 0
    GGML_TYPE_F16 = 1
    GGML_TYPE_Q4_0 = 2
    GGML_TYPE_Q4_1 = 3
    GGML_TYPE_Q5_0 = 6
    GGML_TYPE_Q5_1 = 7
    GGML_TYPE_Q8_0 = 8
    GGML_TYPE_Q8_1 = 9
    GGML_TYPE_Q2_K = 10
    GGML_TYPE_Q3_K = 11
    GGML_TYPE_Q4_K = 12
    GGML_TYPE_Q5_K = 13
    GGML_TYPE_Q6_K = 14
    GGML_TYPE_Q8_K = 15
    GGML_TYPE_IQ2_XXS = 16
    GGML_TYPE_IQ2_XS = 17
    GGML_TYPE_IQ3_XXS = 18
    GGML_TYPE_IQ1_S = 19
    GGML_TYPE_IQ4_NL = 20
    GGML_TYPE_IQ3_S = 21
    GGML_TYPE_IQ2_S = 22
    GGML_TYPE_IQ4_XS = 23
    GGML_TYPE_I8 = 24
    GGML_TYPE_I16 = 25
    GGML_TYPE_I32 = 26
    GGML_TYPE_I64 = 27
    GGML_TYPE_F64 = 28
    GGML_TYPE_IQ1_M = 29

  GGUFValue* = ref object
    case kind*: GGUFType
    of GGUF_TYPE_UINT8: uint8Val*: uint8
    of GGUF_TYPE_INT8: int8Val*: int8
    of GGUF_TYPE_UINT16: uint16Val*: uint16
    of GGUF_TYPE_INT16: int16Val*: int16
    of GGUF_TYPE_UINT32: uint32Val*: uint32
    of GGUF_TYPE_INT32: int32Val*: int32
    of GGUF_TYPE_UINT64: uint64Val*: uint64
    of GGUF_TYPE_INT64: int64Val*: int64
    of GGUF_TYPE_FLOAT32: float32Val*: float32
    of GGUF_TYPE_FLOAT64: float64Val*: float64
    of GGUF_TYPE_BOOL: boolVal*: bool
    of GGUF_TYPE_STRING: stringVal*: string
    of GGUF_TYPE_ARRAY:
      arrayType*: GGUFType
      arrayLen*: uint64
      arrayData*: seq[GGUFValue]

  TensorInfo* = object
    name*: string
    nDims*: uint32
    dims*: seq[uint64]
    ggmlType*: GGMLType
    offset*: uint64

  GGUFHeader* = object
    magic*: string
    version*: uint32
    nTensors*: uint64
    nKV*: uint64

  GGUFFile* = object
    header*: GGUFHeader
    metadata*: Table[string, GGUFValue]
    tensorInfo*: seq[TensorInfo]
    dataOffset*: uint64

# Read a GGUF string (length-prefixed)
proc readGGUFString(stream: Stream): string =
  let len = stream.readUint64()
  result = stream.readStr(int(len))

# Read a GGUF value based on type
proc readGGUFValue(stream: Stream, valueType: GGUFType): GGUFValue =
  result = GGUFValue(kind: valueType)

  case valueType
  of GGUF_TYPE_UINT8:
    result.uint8Val = stream.readUint8()
  of GGUF_TYPE_INT8:
    result.int8Val = stream.readInt8()
  of GGUF_TYPE_UINT16:
    result.uint16Val = stream.readUint16()
  of GGUF_TYPE_INT16:
    result.int16Val = stream.readInt16()
  of GGUF_TYPE_UINT32:
    result.uint32Val = stream.readUint32()
  of GGUF_TYPE_INT32:
    result.int32Val = stream.readInt32()
  of GGUF_TYPE_UINT64:
    result.uint64Val = stream.readUint64()
  of GGUF_TYPE_INT64:
    result.int64Val = stream.readInt64()
  of GGUF_TYPE_FLOAT32:
    result.float32Val = stream.readFloat32()
  of GGUF_TYPE_FLOAT64:
    result.float64Val = stream.readFloat64()
  of GGUF_TYPE_BOOL:
    result.boolVal = stream.readBool()
  of GGUF_TYPE_STRING:
    result.stringVal = stream.readGGUFString()
  of GGUF_TYPE_ARRAY:
    result.arrayType = GGUFType(stream.readUint32())
    result.arrayLen = stream.readUint64()
    result.arrayData = @[]
    for i in 0..<result.arrayLen:
      result.arrayData.add(stream.readGGUFValue(result.arrayType))

# Convert GGUFValue to JSON for Scatter bridge
proc toJson*(val: GGUFValue): JsonNode =
  case val.kind
  of GGUF_TYPE_UINT8: result = %val.uint8Val
  of GGUF_TYPE_INT8: result = %val.int8Val
  of GGUF_TYPE_UINT16: result = %val.uint16Val
  of GGUF_TYPE_INT16: result = %val.int16Val
  of GGUF_TYPE_UINT32: result = %val.uint32Val
  of GGUF_TYPE_INT32: result = %val.int32Val
  of GGUF_TYPE_UINT64: result = %val.uint64Val.int64
  of GGUF_TYPE_INT64: result = %val.int64Val
  of GGUF_TYPE_FLOAT32: result = %val.float32Val
  of GGUF_TYPE_FLOAT64: result = %val.float64Val
  of GGUF_TYPE_BOOL: result = %val.boolVal
  of GGUF_TYPE_STRING: result = %val.stringVal
  of GGUF_TYPE_ARRAY:
    result = newJArray()
    for item in val.arrayData:
      result.add(item.toJson())

# Load GGUF file and parse header + metadata
proc loadGGUFFile*(path: string): GGUFFile =
  var stream = newFileStream(path, fmRead)
  if stream.isNil:
    raise newException(IOError, "Cannot open file: " & path)

  try:
    # Read header
    result.header.magic = stream.readStr(4)
    if result.header.magic != "GGUF":
      raise newException(ValueError, "Invalid GGUF magic number: " & result.header.magic)

    result.header.version = stream.readUint32()
    result.header.nTensors = stream.readUint64()
    result.header.nKV = stream.readUint64()

    echo "GGUF Header:"
    echo "  Magic: ", result.header.magic
    echo "  Version: ", result.header.version
    echo "  Tensors: ", result.header.nTensors
    echo "  Metadata KV pairs: ", result.header.nKV
    echo ""

    # Read metadata key-value pairs
    # ✅ SECURITY: Validate metadata keys
    result.metadata = initTable[string, GGUFValue]()
    for i in 0..<result.header.nKV:
      let key = stream.readGGUFString()
      validateMetadataKey(key)
      let valueType = GGUFType(stream.readUint32())
      let value = stream.readGGUFValue(valueType)
      result.metadata[key] = value

    # Read tensor info
    # ✅ SECURITY: Validate tensor names to prevent path traversal
    result.tensorInfo = @[]
    for i in 0..<result.header.nTensors:
      var info: TensorInfo
      info.name = stream.readGGUFString()
      validateTensorName(info.name)  # Security validation
      info.nDims = stream.readUint32()
      info.dims = @[]
      for d in 0..<info.nDims:
        info.dims.add(stream.readUint64())
      info.ggmlType = GGMLType(stream.readUint32())
      info.offset = stream.readUint64()
      result.tensorInfo.add(info)

    # Calculate data offset (aligned to 32 bytes)
    let currentPos = uint64(stream.getPosition())
    let alignment = uint64(32)
    result.dataOffset = ((currentPos + alignment - 1) div alignment) * alignment

  finally:
    stream.close()

# Export metadata as JSON for Scatter
proc extractMetadata*(gguf: GGUFFile): JsonNode =
  result = newJObject()

  for key, val in gguf.metadata:
    result[key] = val.toJson()

# Extract model hyperparameters
proc extractHyperparams*(gguf: GGUFFile): JsonNode =
  result = newJObject()

  # Helper to get metadata value
  template getMeta(key: string, default: untyped): untyped =
    if gguf.metadata.hasKey(key):
      gguf.metadata[key]
    else:
      default

  # Architecture
  if gguf.metadata.hasKey("general.architecture"):
    result["architecture"] = %gguf.metadata["general.architecture"].stringVal

  # Get arch prefix (e.g., "llama")
  let arch = if gguf.metadata.hasKey("general.architecture"):
    gguf.metadata["general.architecture"].stringVal
  else:
    "llama"

  # Model dimensions
  if gguf.metadata.hasKey(arch & ".embedding_length"):
    result["nEmbed"] = %gguf.metadata[arch & ".embedding_length"].uint32Val
  if gguf.metadata.hasKey(arch & ".block_count"):
    result["nLayer"] = %gguf.metadata[arch & ".block_count"].uint32Val
  if gguf.metadata.hasKey(arch & ".attention.head_count"):
    result["nHead"] = %gguf.metadata[arch & ".attention.head_count"].uint32Val
  if gguf.metadata.hasKey(arch & ".attention.head_count_kv"):
    result["nHeadKV"] = %gguf.metadata[arch & ".attention.head_count_kv"].uint32Val
  if gguf.metadata.hasKey(arch & ".context_length"):
    result["nCtx"] = %gguf.metadata[arch & ".context_length"].uint32Val
  if gguf.metadata.hasKey(arch & ".feed_forward_length"):
    result["nFF"] = %gguf.metadata[arch & ".feed_forward_length"].uint32Val

  # Vocabulary
  if gguf.metadata.hasKey("tokenizer.ggml.tokens"):
    let tokens = gguf.metadata["tokenizer.ggml.tokens"]
    result["nVocab"] = %tokens.arrayLen.uint32

  # RoPE
  if gguf.metadata.hasKey(arch & ".rope.freq_base"):
    result["ropeFreqBase"] = %gguf.metadata[arch & ".rope.freq_base"].float32Val
  if gguf.metadata.hasKey(arch & ".rope.dimension_count"):
    result["ropeDimCount"] = %gguf.metadata[arch & ".rope.dimension_count"].uint32Val

  # Normalization
  if gguf.metadata.hasKey(arch & ".attention.layer_norm_rms_epsilon"):
    result["normRMSEps"] = %gguf.metadata[arch & ".attention.layer_norm_rms_epsilon"].float32Val

  # Special tokens
  if gguf.metadata.hasKey("tokenizer.ggml.bos_token_id"):
    result["bosTokenId"] = %gguf.metadata["tokenizer.ggml.bos_token_id"].uint32Val
  if gguf.metadata.hasKey("tokenizer.ggml.eos_token_id"):
    result["eosTokenId"] = %gguf.metadata["tokenizer.ggml.eos_token_id"].uint32Val

# Export tensor info as JSON
proc extractTensorInfo*(gguf: GGUFFile): JsonNode =
  result = newJArray()

  for info in gguf.tensorInfo:
    var tensorJson = newJObject()
    tensorJson["name"] = %info.name
    tensorJson["nDims"] = %info.nDims
    tensorJson["dims"] = newJArray()
    for dim in info.dims:
      tensorJson["dims"].add(%dim.int64)
    tensorJson["type"] = %info.ggmlType.int
    tensorJson["offset"] = %info.offset.int64
    result.add(tensorJson)

# Bridge function for Scatter
proc loadGGUFImpl*(path: string): JsonNode {.exportc, dynlib.} =
  result = newJObject()

  try:
    let gguf = loadGGUFFile(path)

    result["success"] = %true
    result["header"] = newJObject()
    result["header"]["version"] = %gguf.header.version
    result["header"]["nTensors"] = %gguf.header.nTensors.int64
    result["header"]["nKV"] = %gguf.header.nKV.int64

    result["metadata"] = extractMetadata(gguf)
    result["hyperparams"] = extractHyperparams(gguf)
    result["tensorInfo"] = extractTensorInfo(gguf)
    result["dataOffset"] = %gguf.dataOffset.int64

  except Exception as e:
    result["success"] = %false
    result["error"] = %e.msg

when isMainModule:
  # Test with TinyLlama model
  let path = "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
  let result = loadGGUFImpl(path)
  echo result.pretty()
