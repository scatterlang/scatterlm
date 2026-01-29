# Package

version       = "0.1.0"
author        = "Scatter Team"
description   = "ScatterLM - Distributed LLM inference on Scatter"
license       = "MIT"
srcDir        = "src"
binDir        = "bin"
installExt    = @["nim"]

# Dependencies

requires "nim >= 2.0.0"

# Tasks

task build_inference, "Build the inference runtime":
  exec "nim c -d:release -o:bin/scatterlm_inference src/runtime/inference_runtime_bridge.nim"
  echo "Built inference runtime"

task test_gguf, "Test GGUF loading":
  exec "nim c -d:release -r src/runtime/gguf.nim"

task test_tensor, "Test tensor operations":
  exec "nim c -d:release -r src/runtime/tensor.nim"
