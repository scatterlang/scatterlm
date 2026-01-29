## Metal GPU Dequantization for Q4_K and Q6_K
## Uses Metal compute shaders for fast parallel dequantization
##
## This module provides GPU-accelerated dequantization that's significantly
## faster than CPU dequantization for large tensors.

import os, strutils, sequtils

# Metal framework bindings (using Objective-C FFI)
{.passL: "-framework Metal -framework MetalKit -framework Foundation".}

type
  MTLDevice {.importobjc: "id<MTLDevice>", header: "<Metal/Metal.h>".} = pointer
  MTLCommandQueue {.importobjc: "id<MTLCommandQueue>", header: "<Metal/Metal.h>".} = pointer
  MTLLibrary {.importobjc: "id<MTLLibrary>", header: "<Metal/Metal.h>".} = pointer
  MTLFunction {.importobjc: "id<MTLFunction>", header: "<Metal/Metal.h>".} = pointer
  MTLComputePipelineState {.importobjc: "id<MTLComputePipelineState>", header: "<Metal/Metal.h>".} = pointer
  MTLBuffer {.importobjc: "id<MTLBuffer>", header: "<Metal/Metal.h>".} = pointer
  MTLCommandBuffer {.importobjc: "id<MTLCommandBuffer>", header: "<Metal/Metal.h>".} = pointer
  MTLComputeCommandEncoder {.importobjc: "id<MTLComputeCommandEncoder>", header: "<Metal/Metal.h>".} = pointer
  NSError {.importobjc: "NSError*", header: "<Foundation/Foundation.h>".} = pointer
  NSString {.importobjc: "NSString*", header: "<Foundation/Foundation.h>".} = pointer

# Metal functions via Objective-C
proc MTLCreateSystemDefaultDevice(): MTLDevice {.importc, header: "<Metal/Metal.h>".}

{.emit: """
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

// Global Metal state
static id<MTLDevice> metalDevice = nil;
static id<MTLCommandQueue> metalQueue = nil;
static id<MTLLibrary> metalLibrary = nil;
static id<MTLComputePipelineState> q4kPipeline = nil;
static id<MTLComputePipelineState> q6kPipeline = nil;
static id<MTLComputePipelineState> q4kMatmulPipeline = nil;
static id<MTLComputePipelineState> q6kMatmulPipeline = nil;
static bool metalInitialized = false;

// Persistent buffers for the weights (mmap)
static id<MTLBuffer> persistentWeightsBuffer = nil;
static const void* currentMmapBase = nil;
static size_t currentMmapSize = 0;

bool initMetalDequant(const char* shaderPath) {
    if (metalInitialized) return true;

    @autoreleasepool {
        // Get default Metal device
        metalDevice = MTLCreateSystemDefaultDevice();
        if (!metalDevice) {
            NSLog(@"Metal device not available");
            return false;
        }

        // Create command queue
        metalQueue = [metalDevice newCommandQueue];
        if (!metalQueue) {
            NSLog(@"Failed to create Metal command queue");
            return false;
        }

        // Load shader source
        NSString* path = [NSString stringWithUTF8String:shaderPath];
        NSError* error = nil;
        NSString* source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSUTF8StringEncoding
                                                        error:&error];
        if (error) {
            NSLog(@"Failed to load shader: %@", error);
            return false;
        }

        // Compile shader library
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        metalLibrary = [metalDevice newLibraryWithSource:source options:options error:&error];
        if (error) {
            NSLog(@"Failed to compile shader: %@", error);
            return false;
        }

        // Create Q4_K pipeline
        id<MTLFunction> q4kFunc = [metalLibrary newFunctionWithName:@"dequantize_q4k"];
        if (q4kFunc) {
            q4kPipeline = [metalDevice newComputePipelineStateWithFunction:q4kFunc error:&error];
            if (error) NSLog(@"Q4K pipeline error: %@", error);
        }

        // Create Q6_K pipeline
        id<MTLFunction> q6kFunc = [metalLibrary newFunctionWithName:@"dequantize_q6k"];
        if (q6kFunc) {
            q6kPipeline = [metalDevice newComputePipelineStateWithFunction:q6kFunc error:&error];
            if (error) NSLog(@"Q6K pipeline error: %@", error);
        }

        // Create fused dequant+matmul pipelines
        id<MTLFunction> q4kMatmulFunc = [metalLibrary newFunctionWithName:@"dequant_matmul_q4k"];
        if (q4kMatmulFunc) {
            q4kMatmulPipeline = [metalDevice newComputePipelineStateWithFunction:q4kMatmulFunc error:&error];
            if (error) NSLog(@"Q4K matmul pipeline error: %@", error);
            else NSLog(@"Q4K fused matmul pipeline ready");
        }

        id<MTLFunction> q6kMatmulFunc = [metalLibrary newFunctionWithName:@"dequant_matmul_q6k"];
        if (q6kMatmulFunc) {
            q6kMatmulPipeline = [metalDevice newComputePipelineStateWithFunction:q6kMatmulFunc error:&error];
            if (error) NSLog(@"Q6K matmul pipeline error: %@", error);
            else NSLog(@"Q6K fused matmul pipeline ready");
        }

        metalInitialized = (q4kPipeline != nil) && (q6kPipeline != nil);
        if (metalInitialized) {
            NSLog(@"Metal dequantization initialized successfully");
            if (q4kMatmulPipeline && q6kMatmulPipeline) {
                NSLog(@"Fused dequant+matmul kernels available (zero-copy)");
            }
        }
        return metalInitialized;
    }
}

// Set persistent weights buffer from mmap
void setWeightsBuffer(const void* mmapBase, size_t size) {
    if (mmapBase == currentMmapBase && size == currentMmapSize) return;

    @autoreleasepool {
        // Create buffer that references mmap memory (no copy!)
        persistentWeightsBuffer = [metalDevice newBufferWithBytesNoCopy:(void*)mmapBase
                                                                 length:size
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:nil];
        if (persistentWeightsBuffer) {
            currentMmapBase = mmapBase;
            currentMmapSize = size;
            NSLog(@"[GPU] Weights buffer set: %zu bytes (zero-copy mmap)", size);
        } else {
            NSLog(@"[GPU] Failed to create zero-copy weights buffer");
        }
    }
}

// Fused dequant + matmul for Q4_K
// input: [K] float vector on CPU
// weights: quantized at offset in mmap
// output: [N] float vector
// Returns: N floats (the result)
bool fusedMatmulQ4K(const float* input, float* output, uint32_t K, uint32_t N, uint32_t weightsOffset) {
    if (!metalInitialized || !q4kMatmulPipeline || !persistentWeightsBuffer) return false;

    @autoreleasepool {
        // Create input buffer
        id<MTLBuffer> inputBuffer = [metalDevice newBufferWithBytes:input
                                                             length:K * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
        // Create output buffer
        id<MTLBuffer> outputBuffer = [metalDevice newBufferWithLength:N * sizeof(float)
                                                              options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> commandBuffer = [metalQueue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];

        [encoder setComputePipelineState:q4kMatmulPipeline];
        [encoder setBuffer:inputBuffer offset:0 atIndex:0];
        [encoder setBuffer:persistentWeightsBuffer offset:0 atIndex:1];
        [encoder setBuffer:outputBuffer offset:0 atIndex:2];
        [encoder setBytes:&K length:sizeof(uint32_t) atIndex:3];
        [encoder setBytes:&N length:sizeof(uint32_t) atIndex:4];
        [encoder setBytes:&weightsOffset length:sizeof(uint32_t) atIndex:5];

        NSUInteger threadGroupSize = MIN(256, q4kMatmulPipeline.maxTotalThreadsPerThreadgroup);
        MTLSize threadsPerGroup = MTLSizeMake(threadGroupSize, 1, 1);
        MTLSize numThreadGroups = MTLSizeMake((N + threadGroupSize - 1) / threadGroupSize, 1, 1);

        [encoder dispatchThreadgroups:numThreadGroups threadsPerThreadgroup:threadsPerGroup];
        [encoder endEncoding];

        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        memcpy(output, [outputBuffer contents], N * sizeof(float));
        return true;
    }
}

// Fused dequant + matmul for Q6_K
bool fusedMatmulQ6K(const float* input, float* output, uint32_t K, uint32_t N, uint32_t weightsOffset) {
    if (!metalInitialized || !q6kMatmulPipeline || !persistentWeightsBuffer) return false;

    @autoreleasepool {
        id<MTLBuffer> inputBuffer = [metalDevice newBufferWithBytes:input
                                                             length:K * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> outputBuffer = [metalDevice newBufferWithLength:N * sizeof(float)
                                                              options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> commandBuffer = [metalQueue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];

        [encoder setComputePipelineState:q6kMatmulPipeline];
        [encoder setBuffer:inputBuffer offset:0 atIndex:0];
        [encoder setBuffer:persistentWeightsBuffer offset:0 atIndex:1];
        [encoder setBuffer:outputBuffer offset:0 atIndex:2];
        [encoder setBytes:&K length:sizeof(uint32_t) atIndex:3];
        [encoder setBytes:&N length:sizeof(uint32_t) atIndex:4];
        [encoder setBytes:&weightsOffset length:sizeof(uint32_t) atIndex:5];

        NSUInteger threadGroupSize = MIN(256, q6kMatmulPipeline.maxTotalThreadsPerThreadgroup);
        MTLSize threadsPerGroup = MTLSizeMake(threadGroupSize, 1, 1);
        MTLSize numThreadGroups = MTLSizeMake((N + threadGroupSize - 1) / threadGroupSize, 1, 1);

        [encoder dispatchThreadgroups:numThreadGroups threadsPerThreadgroup:threadsPerGroup];
        [encoder endEncoding];

        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        memcpy(output, [outputBuffer contents], N * sizeof(float));
        return true;
    }
}

// Check if fused matmul is available
bool hasFusedMatmul() {
    return metalInitialized && q4kMatmulPipeline != nil && q6kMatmulPipeline != nil;
}

bool dequantQ4K_Metal(const uint8_t* input, float* output, uint32_t numBlocks, uint32_t inputOffset) {
    if (!metalInitialized || !q4kPipeline) return false;

    @autoreleasepool {
        // Create buffers - only copy the actual data we need, not the entire offset
        size_t dataSize = numBlocks * 144;
        size_t outputSize = numBlocks * 256 * sizeof(float);

        // Copy only the data starting at input+inputOffset
        id<MTLBuffer> inputBuffer = [metalDevice newBufferWithBytes:(input + inputOffset)
                                                             length:dataSize
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> outputBuffer = [metalDevice newBufferWithLength:outputSize
                                                              options:MTLResourceStorageModeShared];

        // Create command buffer and encoder
        id<MTLCommandBuffer> commandBuffer = [metalQueue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];

        [encoder setComputePipelineState:q4kPipeline];
        [encoder setBuffer:inputBuffer offset:0 atIndex:0];
        [encoder setBuffer:outputBuffer offset:0 atIndex:1];
        [encoder setBytes:&numBlocks length:sizeof(uint32_t) atIndex:2];
        // Since we already offset the input pointer, use offset 0 in the kernel
        uint32_t zeroOffset = 0;
        [encoder setBytes:&zeroOffset length:sizeof(uint32_t) atIndex:3];

        // Calculate thread groups
        NSUInteger threadGroupSize = MIN(256, q4kPipeline.maxTotalThreadsPerThreadgroup);
        MTLSize threadsPerGroup = MTLSizeMake(threadGroupSize, 1, 1);
        MTLSize numThreadGroups = MTLSizeMake((numBlocks + threadGroupSize - 1) / threadGroupSize, 1, 1);

        [encoder dispatchThreadgroups:numThreadGroups threadsPerThreadgroup:threadsPerGroup];
        [encoder endEncoding];

        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        // Copy result back
        memcpy(output, [outputBuffer contents], outputSize);
        return true;
    }
}

bool dequantQ6K_Metal(const uint8_t* input, float* output, uint32_t numBlocks, uint32_t inputOffset) {
    if (!metalInitialized || !q6kPipeline) return false;

    @autoreleasepool {
        size_t dataSize = numBlocks * 210;
        size_t outputSize = numBlocks * 256 * sizeof(float);

        // Allocate temp buffer and copy the exact data
        void* tempData = malloc(dataSize);
        memcpy(tempData, input + inputOffset, dataSize);

        id<MTLBuffer> inputBuffer = [metalDevice newBufferWithBytes:tempData
                                                             length:dataSize
                                                            options:MTLResourceStorageModeShared];
        free(tempData);

        id<MTLBuffer> outputBuffer = [metalDevice newBufferWithLength:outputSize
                                                              options:MTLResourceStorageModeShared];

        // Create command buffer and encoder
        id<MTLCommandBuffer> commandBuffer = [metalQueue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];

        [encoder setComputePipelineState:q6kPipeline];
        [encoder setBuffer:inputBuffer offset:0 atIndex:0];
        [encoder setBuffer:outputBuffer offset:0 atIndex:1];
        [encoder setBytes:&numBlocks length:sizeof(uint32_t) atIndex:2];
        // Since we copied starting from inputOffset, use 0 in kernel
        uint32_t zeroOffset = 0;
        [encoder setBytes:&zeroOffset length:sizeof(uint32_t) atIndex:3];

        // Calculate thread groups
        NSUInteger threadGroupSize = MIN(256, q6kPipeline.maxTotalThreadsPerThreadgroup);
        MTLSize threadsPerGroup = MTLSizeMake(threadGroupSize, 1, 1);
        MTLSize numThreadGroups = MTLSizeMake((numBlocks + threadGroupSize - 1) / threadGroupSize, 1, 1);

        [encoder dispatchThreadgroups:numThreadGroups threadsPerThreadgroup:threadsPerGroup];
        [encoder endEncoding];

        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];

        // Copy result back
        memcpy(output, [outputBuffer contents], outputSize);
        return true;
    }
}

// Direct mmap-based dequantization (input is already mmap'd)
bool dequantQ4K_MetalMmap(const void* mmapBase, float* output, uint32_t numBlocks, uint32_t dataOffset) {
    return dequantQ4K_Metal((const uint8_t*)mmapBase, output, numBlocks, dataOffset);
}

bool dequantQ6K_MetalMmap(const void* mmapBase, float* output, uint32_t numBlocks, uint32_t dataOffset) {
    return dequantQ6K_Metal((const uint8_t*)mmapBase, output, numBlocks, dataOffset);
}
""".}

# Nim wrappers for basic dequant
proc initMetalDequant(shaderPath: cstring): bool {.importc, nodecl.}
proc dequantQ4K_Metal(input: ptr uint8, output: ptr float32, numBlocks: uint32, inputOffset: uint32): bool {.importc, nodecl.}
proc dequantQ6K_Metal(input: ptr uint8, output: ptr float32, numBlocks: uint32, inputOffset: uint32): bool {.importc, nodecl.}
proc dequantQ4K_MetalMmap(mmapBase: pointer, output: ptr float32, numBlocks: uint32, dataOffset: uint32): bool {.importc, nodecl.}
proc dequantQ6K_MetalMmap(mmapBase: pointer, output: ptr float32, numBlocks: uint32, dataOffset: uint32): bool {.importc, nodecl.}

# Nim wrappers for fused dequant+matmul (zero-copy)
proc setWeightsBuffer(mmapBase: pointer, size: csize_t) {.importc, nodecl.}
proc fusedMatmulQ4K(input: ptr float32, output: ptr float32, K: uint32, N: uint32, weightsOffset: uint32): bool {.importc, nodecl.}
proc fusedMatmulQ6K(input: ptr float32, output: ptr float32, K: uint32, N: uint32, weightsOffset: uint32): bool {.importc, nodecl.}
proc hasFusedMatmul(): bool {.importc, nodecl.}

var metalDequantReady* = false
var fusedMatmulReady* = false

proc initGpuDequant*(): bool =
  ## Initialize Metal GPU dequantization
  ## Call this once at startup
  if metalDequantReady:
    return true

  echo "[GPU] Initializing Metal dequantization..."

  # Find shader path (relative to executable or absolute)
  var shaderPath = "src/runtime/dequant.metal"
  echo "[GPU] Trying shader path: " & shaderPath
  if not fileExists(shaderPath):
    shaderPath = getAppDir() / "dequant.metal"
    echo "[GPU] Trying shader path: " & shaderPath
  if not fileExists(shaderPath):
    shaderPath = getAppDir() / ".." / "src" / "runtime" / "dequant.metal"
    echo "[GPU] Trying shader path: " & shaderPath
  if not fileExists(shaderPath):
    # Also try absolute path
    shaderPath = "/Users/arnaudbruyer/Code/hive/src/runtime/dequant.metal"
    echo "[GPU] Trying absolute shader path: " & shaderPath

  if not fileExists(shaderPath):
    echo "Warning: Metal shader not found, GPU dequant disabled"
    return false

  echo "[GPU] Using shader: " & shaderPath

  metalDequantReady = initMetalDequant(shaderPath.cstring)
  if metalDequantReady:
    echo "[GPU] Metal dequantization initialized"
  else:
    echo "[GPU] Metal dequantization failed to initialize"
  return metalDequantReady

proc gpuDequantQ4K*(data: ptr UncheckedArray[uint8], numElements: int, offset: int = 0): seq[float32] =
  ## GPU-accelerated Q4_K dequantization
  ## Returns float32 array with dequantized values
  let numBlocks = numElements div 256
  result = newSeq[float32](numElements)

  if metalDequantReady:
    let success = dequantQ4K_Metal(
      cast[ptr uint8](data),
      addr result[0],
      numBlocks.uint32,
      offset.uint32
    )
    if not success:
      echo "Warning: GPU Q4K dequant failed, using CPU fallback"
      # Fall through to CPU implementation
    else:
      return result

  # CPU fallback (using existing implementation)
  # This should import from the quants module
  echo "Using CPU Q4K dequantization (slower)"

proc gpuDequantQ6K*(data: ptr UncheckedArray[uint8], numElements: int, offset: int = 0): seq[float32] =
  ## GPU-accelerated Q6_K dequantization
  ## Returns float32 array with dequantized values
  let numBlocks = numElements div 256
  result = newSeq[float32](numElements)

  if metalDequantReady:
    let success = dequantQ6K_Metal(
      cast[ptr uint8](data),
      addr result[0],
      numBlocks.uint32,
      offset.uint32
    )
    if not success:
      echo "Warning: GPU Q6K dequant failed, using CPU fallback"
    else:
      return result

  # CPU fallback
  echo "Using CPU Q6K dequantization (slower)"

proc gpuDequantQ4KMmap*(mmapBase: pointer, numElements: int, dataOffset: int): seq[float32] =
  ## GPU-accelerated Q4_K dequantization from mmap'd memory
  let numBlocks = numElements div 256
  result = newSeq[float32](numElements)

  if metalDequantReady:
    let success = dequantQ4K_MetalMmap(
      mmapBase,
      addr result[0],
      numBlocks.uint32,
      dataOffset.uint32
    )
    if success:
      return result

  # CPU fallback would go here
  echo "GPU Q4K mmap dequant failed"

proc gpuDequantQ6KMmap*(mmapBase: pointer, numElements: int, dataOffset: int): seq[float32] =
  ## GPU-accelerated Q6_K dequantization from mmap'd memory
  let numBlocks = numElements div 256
  result = newSeq[float32](numElements)

  if metalDequantReady:
    let success = dequantQ6K_MetalMmap(
      mmapBase,
      addr result[0],
      numBlocks.uint32,
      dataOffset.uint32
    )
    if success:
      return result

  # CPU fallback would go here
  echo "GPU Q6K mmap dequant failed"

# =============================================================================
# Fused Dequant + Matmul Functions (Zero-Copy)
# =============================================================================

proc setupFusedMatmul*(mmapBase: pointer, fileSize: int): bool =
  ## Setup the persistent weights buffer for fused matmul
  ## Call this once after opening the mmap file

  # Auto-initialize Metal if not already done
  if not metalDequantReady:
    discard initGpuDequant()

  if not metalDequantReady:
    echo "[GPU] Metal not available, fused matmul disabled"
    return false

  setWeightsBuffer(mmapBase, fileSize.csize_t)
  fusedMatmulReady = hasFusedMatmul()
  if fusedMatmulReady:
    echo "[GPU] Fused dequant+matmul ready (zero-copy weights)"
  else:
    echo "[GPU] Fused matmul pipelines not available"
  return fusedMatmulReady

proc gpuFusedMatmulQ4K*(input: seq[float32], K: int, N: int, weightsOffset: int): seq[float32] =
  ## Fused dequant+matmul for Q4_K weights
  ## input: [K] input vector
  ## K: input dimension (hidden_size)
  ## N: output dimension (output_size)
  ## weightsOffset: byte offset to quantized weights in mmap
  ## Returns: [N] output vector
  result = newSeq[float32](N)

  if fusedMatmulReady:
    let success = fusedMatmulQ4K(
      unsafeAddr input[0],
      addr result[0],
      K.uint32,
      N.uint32,
      weightsOffset.uint32
    )
    if success:
      return result
    echo "Warning: GPU fused Q4K matmul failed"

  # If fused fails, would need CPU fallback
  echo "Fused Q4K matmul not available"

proc gpuFusedMatmulQ6K*(input: seq[float32], K: int, N: int, weightsOffset: int): seq[float32] =
  ## Fused dequant+matmul for Q6_K weights
  result = newSeq[float32](N)

  if fusedMatmulReady:
    let success = fusedMatmulQ6K(
      unsafeAddr input[0],
      addr result[0],
      K.uint32,
      N.uint32,
      weightsOffset.uint32
    )
    if success:
      return result
    echo "Warning: GPU fused Q6K matmul failed"

  echo "Fused Q6K matmul not available"

proc gpuFusedMatmulQ4KFloat64*(input: seq[float64], K: int, N: int, weightsOffset: int): seq[float64] =
  ## Float64 wrapper for Scatter compatibility
  var input32 = newSeq[float32](input.len)
  for i in 0..<input.len:
    input32[i] = input[i].float32

  let result32 = gpuFusedMatmulQ4K(input32, K, N, weightsOffset)

  result = newSeq[float64](N)
  for i in 0..<N:
    result[i] = result32[i].float64

proc gpuFusedMatmulQ6KFloat64*(input: seq[float64], K: int, N: int, weightsOffset: int): seq[float64] =
  ## Float64 wrapper for Scatter compatibility
  var input32 = newSeq[float32](input.len)
  for i in 0..<input.len:
    input32[i] = input[i].float32

  let result32 = gpuFusedMatmulQ6K(input32, K, N, weightsOffset)

  result = newSeq[float64](N)
  for i in 0..<N:
    result[i] = result32[i].float64

when isMainModule:
  # Test
  echo "Testing Metal dequantization..."
  if initGpuDequant():
    echo "Metal dequant ready!"
  else:
    echo "Metal dequant not available"
