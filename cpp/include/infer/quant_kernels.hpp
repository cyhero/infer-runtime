#pragma once

#include "infer/kv_cache.hpp"

#include <cstddef>
#include <cstdint>

namespace infer {

inline constexpr std::size_t kQ8GroupSize = 32;
inline constexpr std::size_t kQ4GroupSize = 32;

// Q8_0 per-group symmetric quantization block (32 weights -> 36 bytes, ~3.56x smaller than FP32).
struct BlockQ8_0 {
    float scale;
    std::int8_t qs[kQ8GroupSize];
};

static_assert(sizeof(BlockQ8_0) == 36, "BlockQ8_0 must be tightly packed to 36 bytes");

// Q4_0 per-group symmetric quantization block (32 weights -> 20 bytes, ~6.4x smaller than FP32).
// Two 4-bit signed values in [-8, 7] packed per byte as (q + 8) in low/high nibbles.
struct BlockQ4_0 {
    float scale;
    std::uint8_t qs[kQ4GroupSize / 2];
};

static_assert(sizeof(BlockQ4_0) == 20, "BlockQ4_0 must be tightly packed to 20 bytes");

struct QuantErrorMetrics {
    double max_abs_error = 0.0;
    double mean_abs_error = 0.0;
    double rmse = 0.0;
    double cosine_similarity = 0.0;
    double sqnr_db = 0.0;
};

// Quantize n FP32 values (n must be a multiple of kQ8GroupSize) into Q8_0 blocks.
void quantize_q8_0(const float* src, BlockQ8_0* dst, std::size_t n) noexcept;

// Dequantize Q8_0 blocks back to FP32.
void dequantize_q8_0(const BlockQ8_0* src, float* dst, std::size_t n) noexcept;

// Quantize n FP32 values (n must be a multiple of kQ4GroupSize) into Q4_0 blocks.
void quantize_q4_0(const float* src, BlockQ4_0* dst, std::size_t n) noexcept;

// Dequantize Q4_0 blocks back to FP32.
void dequantize_q4_0(const BlockQ4_0* src, float* dst, std::size_t n) noexcept;

// Exact numerical accuracy comparison between reference and quantized/approximated vectors.
QuantErrorMetrics compute_quant_error(const float* ref,
                                      const float* approx,
                                      std::size_t n) noexcept;

// Tiled FP32 GEMM: C[M, N] = A[M, K] * B[N, K]^T (B stored row-major as [N, K]).
// Uses AVX2+FMA fast path when compiled with __AVX2__, portable C++20 fallback otherwise.
// ldc: row stride of C in floats (0 = N, i.e. densely packed [M, N]). ldc must be >= N.
// A non-zero ldc lets callers write an N-column slice straight into a wider row-major
// matrix, avoiding a temporary buffer plus a strided copy.
void gemm_f32(const float* A,
              const float* B,
              float* C,
              std::size_t M,
              std::size_t N,
              std::size_t K,
              std::size_t ldc = 0) noexcept;

// Quantized INT8 Q8_0 GEMM: C[M, N] = A[M, K] * dequant(B_q8[N, K/32])^T.
// K must be a multiple of kQ8GroupSize (32). Quantizes activation rows to Q8_0 on the fly
// and executes AVX2 integer dot-products when available.
// ldc: row stride of C in floats (0 = N), see gemm_f32.
void gemm_q8_0(const float* A,
               const BlockQ8_0* B_q8,
               float* C,
               std::size_t M,
               std::size_t N,
               std::size_t K,
               std::size_t ldc = 0) noexcept;

// Quantized INT4 Q4_0 GEMM: C[M, N] = A[M, K] * dequant(B_q4[N, K/32])^T.
// K must be a multiple of kQ4GroupSize (32).
void gemm_q4_0(const float* A,
               const BlockQ4_0* B_q4,
               float* C,
               std::size_t M,
               std::size_t N,
               std::size_t K) noexcept;

// Paged Scaled Dot-Product Attention over non-contiguous KV-Cache physical blocks.
// Computes softmax(query * K^T / sqrt(head_dim)) * V using numerically stable online softmax.
// If causal_limit > 0, attends only to the first min(num_tokens, causal_limit) positions.
bool paged_attention_f32(const float* query,
                         const PagedKVCache& kv,
                         std::uint64_t seq_id,
                         std::size_t layer,
                         std::size_t head,
                         float* out,
                         std::size_t causal_limit = 0) noexcept;

// Contiguous reference Scaled Dot-Product Attention for exact numerical verification.
void reference_attention_f32(const float* query,
                             const float* keys,
                             const float* values,
                             std::size_t seq_len,
                             std::size_t head_dim,
                             float* out) noexcept;

// Returns active SIMD ISA string ("avx2+fma" or "scalar").
const char* active_simd_isa() noexcept;

// Returns the ISA used by the Q8_0 GEMM micro-kernel ("avx2+vnni", "avx2" or "scalar").
const char* q8_kernel_isa() noexcept;

}  // namespace infer
