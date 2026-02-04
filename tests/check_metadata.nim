## Check GGUF metadata for model architecture details
import os, tables
import ../src/runtime/gguf

proc main() =
  var modelPath = "models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    modelPath = "../models/tinyllama-f16.gguf"

  if not fileExists(modelPath):
    echo "Error: Model file not found"
    quit(1)

  let gguf = loadGGUFFile(modelPath)

  echo "GGUF Metadata"
  echo "============="
  echo ""

  for key, value in gguf.metadata.pairs:
    echo key, ":"
    echo "  Kind: ", value.kind
    case value.kind
    of GGUF_TYPE_UINT32: echo "  Value: ", value.uint32Val
    of GGUF_TYPE_INT32: echo "  Value: ", value.int32Val
    of GGUF_TYPE_FLOAT32: echo "  Value: ", value.float32Val
    of GGUF_TYPE_STRING: echo "  Value: ", value.stringVal
    of GGUF_TYPE_ARRAY: echo "  Array length: ", value.arrayLen
    else: echo "  (other type)"
    echo ""

when isMainModule:
  main()
