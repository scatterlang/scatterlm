# GGUF Binary File I/O Bridge
# Minimal Nim code for binary file operations
# Everything else (parsing logic, dequantization) is in Scatter!

import std/[streams, endians, strutils]

# GGUF constants
const
  GGUF_MAGIC* = 0x46554747'u32  # "GGUF" in hex
  GGUF_VERSION* = 3'u32

# GGUF value types
const
  GGUF_TYPE_UINT8* = 0'u32
  GGUF_TYPE_INT8* = 1'u32
  GGUF_TYPE_UINT16* = 2'u32
  GGUF_TYPE_INT16* = 3'u32
  GGUF_TYPE_UINT32* = 4'u32
  GGUF_TYPE_INT32* = 5'u32
  GGUF_TYPE_FLOAT32* = 6'u32
  GGUF_TYPE_BOOL* = 7'u32
  GGUF_TYPE_STRING* = 8'u32
  GGUF_TYPE_ARRAY* = 9'u32
  GGUF_TYPE_UINT64* = 10'u32
  GGUF_TYPE_INT64* = 11'u32
  GGUF_TYPE_FLOAT64* = 12'u32

# GGUF tensor types (quantization)
const
  GGML_TYPE_F32* = 0'u32
  GGML_TYPE_F16* = 1'u32
  GGML_TYPE_Q4_0* = 2'u32
  GGML_TYPE_Q4_1* = 3'u32
  GGML_TYPE_Q5_0* = 6'u32
  GGML_TYPE_Q5_1* = 7'u32
  GGML_TYPE_Q8_0* = 8'u32
  GGML_TYPE_Q8_1* = 9'u32

type
  GGUFHeader* = object
    magic*: int64
    version*: int64
    tensorCount*: int64
    metadataCount*: int64

  GGUFMetadata* = object
    key*: string
    valueType*: int64
    value*: string

  GGUFTensorInfo* = object
    name*: string
    ndim*: int64
    shape*: seq[int64]
    ggmlType*: int64
    offset*: int64
    size*: int64

  GGUFFile* = object
    header*: GGUFHeader
    metadata*: seq[GGUFMetadata]
    tensors*: seq[GGUFTensorInfo]
    dataOffset*: int64
    filePath*: string

# =============================================================================
# Binary Reading Utilities
# =============================================================================

proc readUint32LE*(s: FileStream): uint32 =
  ## Read uint32 little-endian
  result = s.readUint32()
  when system.cpuEndian == bigEndian:
    result = swapEndian32(result)

proc readUint64LE*(s: FileStream): uint64 =
  ## Read uint64 little-endian
  result = s.readUint64()
  when system.cpuEndian == bigEndian:
    result = swapEndian64(result)

proc readInt32LE*(s: FileStream): int32 =
  ## Read int32 little-endian
  result = cast[int32](readUint32LE(s))

proc readInt64LE*(s: FileStream): int64 =
  ## Read int64 little-endian
  result = cast[int64](readUint64LE(s))

proc readFloat32LE*(s: FileStream): float32 =
  ## Read float32 little-endian
  let bits = readUint32LE(s)
  result = cast[float32](bits)

proc readGGUFString*(s: FileStream): string =
  ## Read length-prefixed string
  let length = readUint64LE(s)
  if length == 0:
    return ""
  result = s.readStr(int(length))

proc skipBytes*(s: FileStream, count: int) =
  ## Skip N bytes in stream
  s.setPosition(s.getPosition() + count)

# =============================================================================
# GGUF Metadata Parsing
# =============================================================================

proc readMetadataValue*(s: FileStream, valueType: uint32): string =
  ## Read and serialize metadata value to string
  case valueType
  of GGUF_TYPE_UINT8:
    result = $s.readUint8()
  of GGUF_TYPE_INT8:
    result = $s.readInt8()
  of GGUF_TYPE_UINT16:
    result = $readUint32LE(s)  # GGUF stores as uint32
  of GGUF_TYPE_INT16:
    result = $readInt32LE(s)   # GGUF stores as int32
  of GGUF_TYPE_UINT32:
    result = $readUint32LE(s)
  of GGUF_TYPE_INT32:
    result = $readInt32LE(s)
  of GGUF_TYPE_UINT64:
    result = $readUint64LE(s)
  of GGUF_TYPE_INT64:
    result = $readInt64LE(s)
  of GGUF_TYPE_FLOAT32:
    result = $readFloat32LE(s)
  of GGUF_TYPE_FLOAT64:
    let f = s.readFloat64()
    result = $f
  of GGUF_TYPE_BOOL:
    result = $(s.readUint8() != 0)
  of GGUF_TYPE_STRING:
    result = readGGUFString(s)
  of GGUF_TYPE_ARRAY:
    # Array: read type and length, then skip elements
    let arrayType = readUint32LE(s)
    let arrayLen = readUint64LE(s)
    result = "array[" & $arrayLen & "]"
    # Skip array contents for now
    for i in 0..<arrayLen:
      discard readMetadataValue(s, arrayType)
  else:
    result = "unknown"

proc skipMetadataValue*(s: FileStream, valueType: uint32) =
  ## Skip metadata value without reading
  case valueType
  of GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_BOOL:
    skipBytes(s, 1)
  of GGUF_TYPE_UINT16, GGUF_TYPE_INT16:
    skipBytes(s, 4)  # GGUF stores as 32-bit
  of GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_FLOAT32:
    skipBytes(s, 4)
  of GGUF_TYPE_UINT64, GGUF_TYPE_INT64, GGUF_TYPE_FLOAT64:
    skipBytes(s, 8)
  of GGUF_TYPE_STRING:
    let length = readUint64LE(s)
    skipBytes(s, int(length))
  of GGUF_TYPE_ARRAY:
    let arrayType = readUint32LE(s)
    let arrayLen = readUint64LE(s)
    for i in 0..<arrayLen:
      skipMetadataValue(s, arrayType)
  else:
    discard

# =============================================================================
# Main GGUF Loading Function
# =============================================================================

proc openGGUFFile*(path: string): GGUFFile =
  ## Open GGUF file and read header + metadata + tensor info
  ## This is the ONLY Nim function needed for GGUF loading!
  ## All dequantization and tensor operations are in Scatter.

  let s = newFileStream(path, fmRead)
  if s.isNil:
    raise newException(IOError, "Failed to open GGUF file: " & path)

  # Read header
  let magic = readUint32LE(s)
  if magic != GGUF_MAGIC:
    raise newException(ValueError, "Invalid GGUF magic number")

  let version = readUint32LE(s)
  if version != GGUF_VERSION:
    raise newException(ValueError, "Unsupported GGUF version: " & $version)

  let tensorCount = readUint64LE(s)
  let metadataCount = readUint64LE(s)

  result.header = GGUFHeader(
    magic: int64(magic),
    version: int64(version),
    tensorCount: int64(tensorCount),
    metadataCount: int64(metadataCount)
  )

  # Read metadata KV pairs
  result.metadata = @[]
  for i in 0..<metadataCount:
    let key = readGGUFString(s)
    let valueType = readUint32LE(s)
    let value = readMetadataValue(s, valueType)

    result.metadata.add(GGUFMetadata(
      key: key,
      valueType: int64(valueType),
      value: value
    ))

  # Read tensor info
  result.tensors = @[]
  for i in 0..<tensorCount:
    let tensorName = readGGUFString(s)

    # Read dimensions
    let numDims = readUint32LE(s)
    var shape = newSeq[int64](numDims)
    for j in 0..<numDims:
      shape[j] = int64(readUint64LE(s))

    # Read type and offset
    let ggmlType = readUint32LE(s)
    let offset = readUint64LE(s)

    # Calculate tensor size (simplified - exact calculation in Scatter)
    var tensorSize = int64(1)
    for dim in shape:
      tensorSize *= dim

    # Adjust for quantization (approximate)
    case ggmlType
    of GGML_TYPE_F32:
      tensorSize *= 4
    of GGML_TYPE_F16:
      tensorSize *= 2
    of GGML_TYPE_Q4_0:
      tensorSize = (tensorSize * 4 + 31) div 32 * 18  # 4 bits per value, 18 bytes per block
    of GGML_TYPE_Q8_0:
      tensorSize = (tensorSize + 31) div 32 * 34  # 8 bits per value, 34 bytes per block
    else:
      tensorSize *= 4  # Default to F32

    result.tensors.add(GGUFTensorInfo(
      name: tensorName,
      ndim: int64(numDims),
      shape: shape,
      ggmlType: int64(ggmlType),
      offset: int64(offset),
      size: tensorSize
    ))

  # Record data offset (where tensor data begins)
  result.dataOffset = s.getPosition()
  result.filePath = path

  s.close()

# =============================================================================
# Tensor Data Reading
# =============================================================================

proc readTensorData*(file: GGUFFile, tensorInfo: GGUFTensorInfo): seq[byte] =
  ## Read raw tensor data from file
  ## Returns raw bytes - dequantization is done in Scatter!

  let s = newFileStream(file.filePath, fmRead)
  if s.isNil:
    raise newException(IOError, "Failed to open GGUF file: " & file.filePath)

  # Seek to tensor data
  s.setPosition(int(file.dataOffset + tensorInfo.offset))

  # Read raw bytes
  result = newSeq[byte](tensorInfo.size)
  let bytesRead = s.readData(addr result[0], int(tensorInfo.size))

  if bytesRead != int(tensorInfo.size):
    raise newException(IOError, "Failed to read tensor data")

  s.close()

# =============================================================================
# Type Conversion Helpers
# =============================================================================

proc floatFromBytes*(data: seq[byte], offset: int): float =
  ## Convert 4 bytes to float32
  if offset + 3 >= data.len:
    return 0.0

  var bytes: array[4, byte]
  bytes[0] = data[offset]
  bytes[1] = data[offset + 1]
  bytes[2] = data[offset + 2]
  bytes[3] = data[offset + 3]

  result = cast[ptr float32](addr bytes[0])[]

proc float16ToFloat32*(data: seq[byte], offset: int): float =
  ## Convert float16 (2 bytes) to float32
  if offset + 1 >= data.len:
    return 0.0

  let h = uint16(data[offset]) or (uint16(data[offset + 1]) shl 8)

  # Extract sign, exponent, mantissa
  let sign = (h and 0x8000'u16) shr 15
  let exponent = (h and 0x7C00'u16) shr 10
  let mantissa = h and 0x03FF'u16

  # Convert to float32
  var f32bits: uint32

  if exponent == 0:
    if mantissa == 0:
      # Zero
      f32bits = uint32(sign) shl 31
    else:
      # Subnormal
      f32bits = uint32(sign) shl 31 or (uint32(112) shl 23) or (uint32(mantissa) shl 13)
  elif exponent == 31:
    # Infinity or NaN
    f32bits = uint32(sign) shl 31 or (uint32(255) shl 23) or (uint32(mantissa) shl 13)
  else:
    # Normal
    f32bits = uint32(sign) shl 31 or ((uint32(exponent) + 112) shl 23) or (uint32(mantissa) shl 13)

  result = cast[ptr float32](addr f32bits)[]

proc floatFromByte*(b: byte): float =
  ## Convert single byte to float (for quantization delta)
  ## Treat as unsigned normalized: 0-255 -> 0.0-1.0
  result = float(b) / 255.0

# =============================================================================
# Export for Scatter Bridge
# =============================================================================

# These functions are called from transpiled Scatter code
# via the @bridge annotation system

{.exportc: "gguf_openFile".}
proc gguf_openFile*(path: cstring): GGUFFile =
  openGGUFFile($path)

{.exportc: "gguf_readTensorData".}
proc gguf_readTensorData*(file: GGUFFile, info: GGUFTensorInfo): seq[byte] =
  readTensorData(file, info)

{.exportc: "gguf_floatFromBytes".}
proc gguf_floatFromBytes*(data: ptr UncheckedArray[byte], offset: int): float =
  var seqData = newSeq[byte](offset + 4)
  for i in 0..<(offset + 4):
    seqData[i] = data[i]
  floatFromBytes(seqData, offset)

{.exportc: "gguf_float16ToFloat32".}
proc gguf_float16ToFloat32*(data: ptr UncheckedArray[byte], offset: int): float =
  var seqData = newSeq[byte](offset + 2)
  for i in 0..<(offset + 2):
    seqData[i] = data[i]
  float16ToFloat32(seqData, offset)

{.exportc: "gguf_floatFromByte".}
proc gguf_floatFromByte*(b: byte): float =
  floatFromByte(b)
