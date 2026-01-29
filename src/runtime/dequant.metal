// Metal shaders for Q4_K and Q6_K dequantization
// Scatter Language Runtime - GPU Accelerated Dequantization

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// FP16 to FP32 conversion
// =============================================================================

inline float fp16_to_f32(uint16_t h) {
    // Use Metal's built-in half type for conversion
    return float(as_type<half>(h));
}

// =============================================================================
// Q4_K Dequantization Kernel
// Block layout (144 bytes per 256 values):
//   - d: 2 bytes (float16 scale)
//   - dmin: 2 bytes (float16 min)
//   - scales: 12 bytes (packed 6-bit scale/min pairs)
//   - qs: 128 bytes (4-bit quantized values, 2 per byte)
// =============================================================================

kernel void dequantize_q4k(
    device const uint8_t* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint32_t& num_blocks [[buffer(2)]],
    constant uint32_t& input_offset [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_blocks) return;

    const uint block_size = 144;
    const uint out_size = 256;

    device const uint8_t* block = input + input_offset + tid * block_size;
    device float* out = output + tid * out_size;

    // Read d and dmin (stored as float16)
    uint16_t d_half = uint16_t(block[0]) | (uint16_t(block[1]) << 8);
    uint16_t dmin_half = uint16_t(block[2]) | (uint16_t(block[3]) << 8);
    float d = fp16_to_f32(d_half);
    float dmin = fp16_to_f32(dmin_half);

    device const uint8_t* scales = block + 4;
    device const uint8_t* qs = block + 16;

    // Process 4 chunks of 64 elements each
    uint out_idx = 0;
    uint q_idx = 0;

    for (int chunk = 0; chunk < 4; chunk++) {
        // Extract scale and min for this chunk using Q4_K packing
        uint8_t sc, m;
        int scale_idx = chunk * 2;

        if (scale_idx < 4) {
            sc = scales[scale_idx] & 63;
            m = scales[scale_idx + 4] & 63;
        } else {
            sc = (scales[scale_idx + 4] & 0xF) | ((scales[scale_idx - 4] >> 6) << 4);
            m = (scales[scale_idx + 4] >> 4) | ((scales[scale_idx] >> 6) << 4);
        }
        float d1 = d * float(sc);
        float m1 = dmin * float(m);

        // Second scale/min for high nibbles
        scale_idx = chunk * 2 + 1;
        uint8_t sc2, m2;
        if (scale_idx < 4) {
            sc2 = scales[scale_idx] & 63;
            m2 = scales[scale_idx + 4] & 63;
        } else {
            sc2 = (scales[scale_idx + 4] & 0xF) | ((scales[scale_idx - 4] >> 6) << 4);
            m2 = (scales[scale_idx + 4] >> 4) | ((scales[scale_idx] >> 6) << 4);
        }
        float d2 = d * float(sc2);
        float mm2 = dmin * float(m2);

        // Dequantize 32 values (low nibbles)
        for (int l = 0; l < 32; l++) {
            out[out_idx + l] = d1 * float(qs[q_idx + l] & 0xF) - m1;
        }
        // Dequantize 32 values (high nibbles)
        for (int l = 0; l < 32; l++) {
            out[out_idx + 32 + l] = d2 * float(qs[q_idx + l] >> 4) - mm2;
        }

        out_idx += 64;
        q_idx += 32;
    }
}

// =============================================================================
// Q6_K Dequantization Kernel
// Block layout (210 bytes per 256 values):
//   - ql[128]: lower 4 bits of quants
//   - qh[64]: upper 2 bits of quants
//   - scales[16]: 8-bit signed scales
//   - d[2]: half-float super-block scale (at end)
// =============================================================================

kernel void dequantize_q6k(
    device const uint8_t* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint32_t& num_blocks [[buffer(2)]],
    constant uint32_t& input_offset [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_blocks) return;

    const uint block_size = 210;
    const uint out_size = 256;

    device const uint8_t* block = input + input_offset + tid * block_size;
    device float* out = output + tid * out_size;

    // Q6_K layout
    device const uint8_t* ql = block;           // 128 bytes
    device const uint8_t* qh = block + 128;     // 64 bytes
    device const uint8_t* scales = block + 192; // 16 bytes

    // d is at offset 208 (stored as float16)
    uint16_t d_half = uint16_t(block[208]) | (uint16_t(block[209]) << 8);
    float d = fp16_to_f32(d_half);

    // Safety check: if d is extreme, zero out this block's output
    if (d > 1e6 || d < -1e6 || d != d) {
        for (int i = 0; i < 256; i++) {
            out[i] = 0.0f;
        }
        return;
    }

    // Process 2 chunks of 128 values each
    for (int chunk = 0; chunk < 2; chunk++) {
        uint ql_base = chunk * 64;
        uint qh_base = chunk * 32;
        uint sc_base = chunk * 8;
        uint out_base = chunk * 128;

        for (int l = 0; l < 32; l++) {
            int is_idx = l / 16;

            uint8_t ql_low = ql[ql_base + l];
            uint8_t ql_high = ql[ql_base + 32 + l];
            uint8_t qh_val = qh[qh_base + l];

            // Extract 6-bit quants (combine 4 lower bits from ql with 2 upper bits from qh)
            int q1 = int((ql_low & 0xF) | (((qh_val >> 0) & 3) << 4)) - 32;
            int q2 = int((ql_high & 0xF) | (((qh_val >> 2) & 3) << 4)) - 32;
            int q3 = int((ql_low >> 4) | (((qh_val >> 4) & 3) << 4)) - 32;
            int q4 = int((ql_high >> 4) | (((qh_val >> 6) & 3) << 4)) - 32;

            // Get scales (8-bit signed)
            int8_t sc0 = as_type<int8_t>(scales[sc_base + is_idx]);
            int8_t sc2 = as_type<int8_t>(scales[sc_base + is_idx + 2]);
            int8_t sc4 = as_type<int8_t>(scales[sc_base + is_idx + 4]);
            int8_t sc6 = as_type<int8_t>(scales[sc_base + is_idx + 6]);

            out[out_base + l + 0]  = d * float(sc0) * float(q1);
            out[out_base + l + 32] = d * float(sc2) * float(q2);
            out[out_base + l + 64] = d * float(sc4) * float(q3);
            out[out_base + l + 96] = d * float(sc6) * float(q4);
        }
    }
}

// =============================================================================
// Combined dequantize + matmul kernel for maximum efficiency
// Dequantizes weights on-the-fly during matrix multiplication
// =============================================================================

kernel void dequant_matmul_q4k(
    device const float* input_vec [[buffer(0)]],      // [1, K] input vector
    device const uint8_t* weights [[buffer(1)]],      // Quantized weights
    device float* output [[buffer(2)]],               // [1, N] output vector
    constant uint32_t& K [[buffer(3)]],               // Input dimension
    constant uint32_t& N [[buffer(4)]],               // Output dimension
    constant uint32_t& weights_offset [[buffer(5)]],  // Offset into weights buffer
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= N) return;

    // Each thread computes one output element
    // Need to dequantize the tid-th row of weights and dot with input

    const uint block_size = 144;
    const uint vals_per_block = 256;
    const uint num_blocks_per_row = (K + vals_per_block - 1) / vals_per_block;

    float sum = 0.0f;

    // Iterate over blocks in this row
    for (uint b = 0; b < num_blocks_per_row; b++) {
        uint block_offset = weights_offset + (tid * num_blocks_per_row + b) * block_size;
        device const uint8_t* block = weights + block_offset;

        // Read d and dmin
        uint16_t d_half = uint16_t(block[0]) | (uint16_t(block[1]) << 8);
        uint16_t dmin_half = uint16_t(block[2]) | (uint16_t(block[3]) << 8);
        float d = fp16_to_f32(d_half);
        float dmin = fp16_to_f32(dmin_half);

        device const uint8_t* scales = block + 4;
        device const uint8_t* qs = block + 16;

        uint base_k = b * vals_per_block;
        uint q_idx = 0;

        // Process 4 chunks
        for (int chunk = 0; chunk < 4; chunk++) {
            uint8_t sc, m;
            int scale_idx = chunk * 2;
            if (scale_idx < 4) {
                sc = scales[scale_idx] & 63;
                m = scales[scale_idx + 4] & 63;
            } else {
                sc = (scales[scale_idx + 4] & 0xF) | ((scales[scale_idx - 4] >> 6) << 4);
                m = (scales[scale_idx + 4] >> 4) | ((scales[scale_idx] >> 6) << 4);
            }
            float d1 = d * float(sc);
            float m1 = dmin * float(m);

            scale_idx++;
            uint8_t sc2, m2;
            if (scale_idx < 4) {
                sc2 = scales[scale_idx] & 63;
                m2 = scales[scale_idx + 4] & 63;
            } else {
                sc2 = (scales[scale_idx + 4] & 0xF) | ((scales[scale_idx - 4] >> 6) << 4);
                m2 = (scales[scale_idx + 4] >> 4) | ((scales[scale_idx] >> 6) << 4);
            }
            float d2 = d * float(sc2);
            float mm2 = dmin * float(m2);

            // Low nibbles
            for (int l = 0; l < 32; l++) {
                uint k_idx = base_k + chunk * 64 + l;
                if (k_idx < K) {
                    float w = d1 * float(qs[q_idx + l] & 0xF) - m1;
                    sum += input_vec[k_idx] * w;
                }
            }
            // High nibbles
            for (int l = 0; l < 32; l++) {
                uint k_idx = base_k + chunk * 64 + 32 + l;
                if (k_idx < K) {
                    float w = d2 * float(qs[q_idx + l] >> 4) - mm2;
                    sum += input_vec[k_idx] * w;
                }
            }
            q_idx += 32;
        }
    }

    output[tid] = sum;
}

// =============================================================================
// Combined dequantize + matmul kernel for Q6_K
// =============================================================================

kernel void dequant_matmul_q6k(
    device const float* input_vec [[buffer(0)]],      // [1, K] input vector
    device const uint8_t* weights [[buffer(1)]],      // Quantized weights
    device float* output [[buffer(2)]],               // [1, N] output vector
    constant uint32_t& K [[buffer(3)]],               // Input dimension
    constant uint32_t& N [[buffer(4)]],               // Output dimension
    constant uint32_t& weights_offset [[buffer(5)]],  // Offset into weights buffer
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= N) return;

    const uint block_size = 210;
    const uint vals_per_block = 256;
    const uint num_blocks_per_row = (K + vals_per_block - 1) / vals_per_block;

    float sum = 0.0f;

    for (uint b = 0; b < num_blocks_per_row; b++) {
        uint block_offset = weights_offset + (tid * num_blocks_per_row + b) * block_size;
        device const uint8_t* block = weights + block_offset;

        // Q6_K layout
        device const uint8_t* ql = block;           // 128 bytes
        device const uint8_t* qh = block + 128;     // 64 bytes
        device const uint8_t* scales = block + 192; // 16 bytes

        uint16_t d_half = uint16_t(block[208]) | (uint16_t(block[209]) << 8);
        float d = fp16_to_f32(d_half);

        uint base_k = b * vals_per_block;

        // Process 2 chunks of 128 values each
        for (int chunk = 0; chunk < 2; chunk++) {
            uint ql_base = chunk * 64;
            uint qh_base = chunk * 32;
            uint sc_base = chunk * 8;
            uint out_base = chunk * 128;

            for (int l = 0; l < 32; l++) {
                int is_idx = l / 16;

                uint8_t ql_low = ql[ql_base + l];
                uint8_t ql_high = ql[ql_base + 32 + l];
                uint8_t qh_val = qh[qh_base + l];

                int q1 = int((ql_low & 0xF) | (((qh_val >> 0) & 3) << 4)) - 32;
                int q2 = int((ql_high & 0xF) | (((qh_val >> 2) & 3) << 4)) - 32;
                int q3 = int((ql_low >> 4) | (((qh_val >> 4) & 3) << 4)) - 32;
                int q4 = int((ql_high >> 4) | (((qh_val >> 6) & 3) << 4)) - 32;

                int8_t sc0 = as_type<int8_t>(scales[sc_base + is_idx]);
                int8_t sc2 = as_type<int8_t>(scales[sc_base + is_idx + 2]);
                int8_t sc4 = as_type<int8_t>(scales[sc_base + is_idx + 4]);
                int8_t sc6 = as_type<int8_t>(scales[sc_base + is_idx + 6]);

                // Dot product for 4 elements
                uint k0 = base_k + out_base + l;
                uint k1 = base_k + out_base + l + 32;
                uint k2 = base_k + out_base + l + 64;
                uint k3 = base_k + out_base + l + 96;

                if (k0 < K) sum += input_vec[k0] * (d * float(sc0) * float(q1));
                if (k1 < K) sum += input_vec[k1] * (d * float(sc2) * float(q2));
                if (k2 < K) sum += input_vec[k2] * (d * float(sc4) * float(q3));
                if (k3 < K) sum += input_vec[k3] * (d * float(sc6) * float(q4));
            }
        }
    }

    output[tid] = sum;
}

// =============================================================================
// Batched matmul kernel - input remains on GPU, multiple output rows
// =============================================================================

kernel void dequant_matmul_q4k_batched(
    device const float* input_vec [[buffer(0)]],
    device const uint8_t* weights [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint32_t& K [[buffer(3)]],
    constant uint32_t& N [[buffer(4)]],
    constant uint32_t& weights_offset [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    uint row = tid.x;
    if (row >= N) return;

    const uint block_size = 144;
    const uint vals_per_block = 256;
    const uint num_blocks_per_row = (K + vals_per_block - 1) / vals_per_block;

    // Use threadgroup memory for partial sums
    threadgroup float partial_sums[256];

    float sum = 0.0f;

    for (uint b = 0; b < num_blocks_per_row; b++) {
        uint block_offset = weights_offset + (row * num_blocks_per_row + b) * block_size;
        device const uint8_t* block = weights + block_offset;

        uint16_t d_half = uint16_t(block[0]) | (uint16_t(block[1]) << 8);
        uint16_t dmin_half = uint16_t(block[2]) | (uint16_t(block[3]) << 8);
        float d = fp16_to_f32(d_half);
        float dmin = fp16_to_f32(dmin_half);

        device const uint8_t* scales = block + 4;
        device const uint8_t* qs = block + 16;

        uint base_k = b * vals_per_block;
        uint q_idx = 0;

        for (int chunk = 0; chunk < 4; chunk++) {
            uint8_t sc, m;
            int scale_idx = chunk * 2;
            if (scale_idx < 4) {
                sc = scales[scale_idx] & 63;
                m = scales[scale_idx + 4] & 63;
            } else {
                sc = (scales[scale_idx + 4] & 0xF) | ((scales[scale_idx - 4] >> 6) << 4);
                m = (scales[scale_idx + 4] >> 4) | ((scales[scale_idx] >> 6) << 4);
            }
            float d1 = d * float(sc);
            float m1 = dmin * float(m);

            scale_idx++;
            uint8_t sc2, m2;
            if (scale_idx < 4) {
                sc2 = scales[scale_idx] & 63;
                m2 = scales[scale_idx + 4] & 63;
            } else {
                sc2 = (scales[scale_idx + 4] & 0xF) | ((scales[scale_idx - 4] >> 6) << 4);
                m2 = (scales[scale_idx + 4] >> 4) | ((scales[scale_idx] >> 6) << 4);
            }
            float d2 = d * float(sc2);
            float mm2 = dmin * float(m2);

            for (int l = 0; l < 32; l++) {
                uint k_idx = base_k + chunk * 64 + l;
                if (k_idx < K) {
                    float w = d1 * float(qs[q_idx + l] & 0xF) - m1;
                    sum += input_vec[k_idx] * w;
                }
            }
            for (int l = 0; l < 32; l++) {
                uint k_idx = base_k + chunk * 64 + 32 + l;
                if (k_idx < K) {
                    float w = d2 * float(qs[q_idx + l] >> 4) - mm2;
                    sum += input_vec[k_idx] * w;
                }
            }
            q_idx += 32;
        }
    }

    output[row] = sum;
}
