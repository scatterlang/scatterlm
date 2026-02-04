## Check tensor dimensions in GGUF file
## Run with: nim c -r tests/test_tensor_dims.nim

import os
import ../src/runtime/gguf
import ../src/runtime/gguf_tensors

proc main() =
  echo "Checking GGUF tensor dimensions"
  echo "================================"

  var modelPath = "models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    modelPath = "../models/tinyllama-f16.gguf"
  if not fileExists(modelPath):
    modelPath = "scatterlm/models/tinyllama-f16.gguf"

  if not fileExists(modelPath):
    echo "Error: Model file not found"
    quit(1)

  let gguf = loadGGUFFile(modelPath)

  echo ""
  echo "Key tensors:"
  echo "------------"

  let tensorsToCheck = @[
    "token_embd.weight",
    "blk.0.attn_q.weight",
    "blk.0.attn_k.weight",
    "blk.0.attn_v.weight",
    "blk.0.attn_output.weight",
    "blk.0.ffn_gate.weight",
    "blk.0.ffn_up.weight",
    "blk.0.ffn_down.weight",
    "blk.0.attn_norm.weight",
    "blk.0.ffn_norm.weight",
    "output_norm.weight",
    "output.weight"
  ]

  for name in tensorsToCheck:
    let idx = findTensorByName(gguf.tensorInfo, name)
    if idx >= 0:
      let info = gguf.tensorInfo[idx]
      let totalElements = block:
        var prod = 1
        for d in info.dims:
          prod *= int(d)
        prod
      echo name, ":"
      echo "  Type: ", info.ggmlType
      echo "  Dims: ", info.dims, " (", totalElements, " elements)"
      echo "  Offset: ", info.offset
    else:
      echo name, ": NOT FOUND"
    echo ""

  echo "Expected dimensions for TinyLlama:"
  echo "  embed_dim = 2048"
  echo "  ffn_dim = 5632"
  echo "  vocab_size = 32000"
  echo "  n_heads = 32 (head_dim = 64)"
  echo "  n_head_kv = 4 (kv_dim = 256)"
  echo ""
  echo "Expected tensor shapes:"
  echo "  token_embd: [vocab_size, embed_dim] = [32000, 2048] = 65536000"
  echo "  attn_q: [embed_dim, embed_dim] = [2048, 2048] = 4194304"
  echo "  attn_k: [kv_dim, embed_dim] = [256, 2048] = 524288"
  echo "  attn_v: [kv_dim, embed_dim] = [256, 2048] = 524288"
  echo "  attn_output: [embed_dim, embed_dim] = [2048, 2048] = 4194304"
  echo "  ffn_gate: [ffn_dim, embed_dim] = [5632, 2048] = 11534336"
  echo "  ffn_up: [ffn_dim, embed_dim] = [5632, 2048] = 11534336"
  echo "  ffn_down: [embed_dim, ffn_dim] = [2048, 5632] = 11534336"
  echo "  output: [vocab_size, embed_dim] = [32000, 2048] = 65536000"

when isMainModule:
  main()
