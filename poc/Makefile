# ScatterLM Makefile
.PHONY: help deps model test clean build run

help:
	@echo "ScatterLM - Privacy-First Distributed LLM"
	@echo ""
	@echo "Available targets:"
	@echo "  deps    - Build llama.cpp library"
	@echo "  model   - Download Mistral-7B model"
	@echo "  test    - Run FFI tests"
	@echo "  build   - Build ScatterLM"
	@echo "  run     - Run ScatterLM"
	@echo "  clean   - Clean build artifacts"

# Build llama.cpp
deps:
	@echo "Building llama.cpp..."
	@if [ ! -d "lib/llama.cpp" ]; then \
		echo "Cloning llama.cpp..."; \
		git clone https://github.com/ggerganov/llama.cpp lib/llama.cpp; \
	fi
	@cd lib/llama.cpp && make libllama.so -j4
	@echo "✅ llama.cpp built"

# Download model
model:
	@echo "Downloading Mistral-7B-Instruct-v0.2 (Q4_K_M, ~4.4GB)..."
	@mkdir -p models
	@if [ ! -f "models/mistral-7b-instruct-q4.gguf" ]; then \
		wget -O models/mistral-7b-instruct-q4.gguf \
		  "https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q4_K_M.gguf"; \
	else \
		echo "Model already downloaded"; \
	fi
	@echo "✅ Model ready"

# Test FFI
test: deps
	@echo "Building FFI tests..."
	@nim c --path:src/ffi --passL:"-Llib/llama.cpp -lllama" -o:build/test_llamacpp tests/test_llamacpp.nim
	@echo "Running tests..."
	@LD_LIBRARY_PATH=lib/llama.cpp ./build/test_llamacpp

# Build ScatterLM
build: deps
	@echo "Transpiling Scatter to Nim..."
	@../../src/transpiler/main transpile src/main.sct -o build/main.nim
	@echo "Compiling to binary..."
	@nim c -d:scatterDev -d:scopes=ScopeDevice,ScopeLan,ScopeDistributed \
	  --path:../../src \
	  --path:src/ffi \
	  --passL:"-Llib/llama.cpp -lllama" \
	  --hints:off \
	  -o:build/scatterlm \
	  build/main.nim
	@echo "✅ Built build/scatterlm"

# Run ScatterLM
run: build
	@echo "Running ScatterLM..."
	@LD_LIBRARY_PATH=lib/llama.cpp ./build/scatterlm

# Clean
clean:
	@echo "Cleaning build artifacts..."
	@rm -rf build/*
	@echo "✅ Clean"

# Clean everything
distclean: clean
	@echo "Cleaning dependencies..."
	@rm -rf lib/llama.cpp
	@echo "✅ Full clean"
