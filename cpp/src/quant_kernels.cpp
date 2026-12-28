#include "infer/quant_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace infer {

const char* active_simd_isa() noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    return "avx2+fma";
#elif defined(__AVX2__)
    return "avx2";
#else
    return "scalar";
#endif
}

namespace {

// Scalar reference implementation (also the fallback for blocks containing NaN/Inf
// and for builds without AVX2).
void quantize_q8_0_scalar(const float* src, BlockQ8_0* dst, std::size_t n) noexcept {
    const std::size_t num_blocks = n / kQ8GroupSize;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float* x = src + b * kQ8GroupSize;
        float amax = 0.0f;
        bool all_finite = true;
        for (std::size_t i = 0; i < kQ8GroupSize; ++i) {
            if (!std::isfinite(x[i])) {
                all_finite = false;
                continue;  // NaN/Inf never participate in the scale
            }
            const float v = std::fabs(x[i]);
            if (v > amax) {
                amax = v;
            }
        }
        const float scale = amax / 127.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[b].scale = scale;
        for (std::size_t i = 0; i < kQ8GroupSize; ++i) {
            float xi = x[i];
            if (!all_finite && !std::isfinite(xi)) {
                // NaN -> 0; +/-Inf -> +/-max finite magnitude of the block (or 0 if none).
                xi = std::isnan(xi) ? 0.0f : (std::signbit(xi) ? -amax : amax);
            }
            const float scaled = xi * inv_scale;
            const int q = std::isfinite(scaled) ? static_cast<int>(std::lrintf(scaled)) : 0;
            dst[b].qs[i] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
        }
    }
}

#if defined(__AVX2__)
// Phase 8: SIMD activation/weight quantization. Bit-identical to the scalar path for
// finite inputs: same max-abs reduction value, same IEEE division for the inverse
// scale, and cvtps_epi32 uses the same default round-to-nearest-even mode as lrintf.
inline bool quantize_q8_0_block_avx2(const float* x, BlockQ8_0& dst) noexcept {
    const __m256 v0 = _mm256_loadu_ps(x);
    const __m256 v1 = _mm256_loadu_ps(x + 8);
    const __m256 v2 = _mm256_loadu_ps(x + 16);
    const __m256 v3 = _mm256_loadu_ps(x + 24);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 a0 = _mm256_andnot_ps(sign, v0);
    const __m256 a1 = _mm256_andnot_ps(sign, v1);
    const __m256 a2 = _mm256_andnot_ps(sign, v2);
    const __m256 a3 = _mm256_andnot_ps(sign, v3);
    // Finite check: |x| < +Inf for every lane (NaN compares false -> not finite).
    const __m256 inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 fin = _mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(a0, inf, _CMP_LT_OQ), _mm256_cmp_ps(a1, inf, _CMP_LT_OQ)),
                                     _mm256_and_ps(_mm256_cmp_ps(a2, inf, _CMP_LT_OQ), _mm256_cmp_ps(a3, inf, _CMP_LT_OQ)));
    if (_mm256_movemask_ps(fin) != 0xFF) {
        return false;
    }
    // max is commutative for non-negative finite values, so amax matches the scalar scan.
    const __m256 m = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
    const __m128 lo = _mm256_castps256_ps128(m);
    const __m128 hi = _mm256_extractf128_ps(m, 1);
    __m128 t = _mm_max_ps(lo, hi);
    t = _mm_max_ps(t, _mm_movehl_ps(t, t));
    t = _mm_max_ss(t, _mm_shuffle_ps(t, t, 1));
    const float amax = _mm_cvtss_f32(t);
    const float scale = amax / 127.0f;
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    dst.scale = scale;
    const __m256 vinv = _mm256_set1_ps(inv_scale);
    const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
    const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
    const __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv));
    const __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv));
    // packs operates within 128-bit lanes; permute restores element order.
    const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
    const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
    const __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.qs), p);
    return true;
}
#endif

}  // namespace

void quantize_q8_0(const float* src, BlockQ8_0* dst, std::size_t n) noexcept {
#if defined(__AVX2__)
    const std::size_t num_blocks = n / kQ8GroupSize;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        if (!quantize_q8_0_block_avx2(src + b * kQ8GroupSize, dst[b])) {
            quantize_q8_0_scalar(src + b * kQ8GroupSize, dst + b, kQ8GroupSize);
        }
    }
#else
    quantize_q8_0_scalar(src, dst, n);
#endif
}

void dequantize_q8_0(const BlockQ8_0* src, float* dst, std::size_t n) noexcept {
    const std::size_t num_blocks = n / kQ8GroupSize;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float scale = src[b].scale;
        float* y = dst + b * kQ8GroupSize;
        for (std::size_t i = 0; i < kQ8GroupSize; ++i) {
            y[i] = static_cast<float>(src[b].qs[i]) * scale;
        }
    }
}


void quantize_q4_0(const float* src, BlockQ4_0* dst, std::size_t n) noexcept {
    const std::size_t num_blocks = n / kQ4GroupSize;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float* x = src + b * kQ4GroupSize;
        float amax = 0.0f;
        bool all_finite = true;
        for (std::size_t i = 0; i < kQ4GroupSize; ++i) {
            if (!std::isfinite(x[i])) {
                all_finite = false;
                continue;
            }
            const float v = std::fabs(x[i]);
            if (v > amax) {
                amax = v;
            }
        }
        const float scale = amax / 7.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[b].scale = scale;
        for (std::size_t i = 0; i < kQ4GroupSize / 2; ++i) {
            float x0 = x[2 * i];
            float x1 = x[2 * i + 1];
            if (!all_finite) {
                if (!std::isfinite(x0)) {
                    x0 = std::isnan(x0) ? 0.0f : (std::signbit(x0) ? -amax : amax);
                }
                if (!std::isfinite(x1)) {
                    x1 = std::isnan(x1) ? 0.0f : (std::signbit(x1) ? -amax : amax);
                }
            }
            const float s0 = x0 * inv_scale;
            const float s1 = x1 * inv_scale;
            const int q0 = std::clamp(std::isfinite(s0) ? static_cast<int>(std::lrintf(s0)) : 0, -8, 7);
            const int q1 = std::clamp(std::isfinite(s1) ? static_cast<int>(std::lrintf(s1)) : 0, -8, 7);
            dst[b].qs[i] = static_cast<std::uint8_t>(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
    }
}

void dequantize_q4_0(const BlockQ4_0* src, float* dst, std::size_t n) noexcept {
    const std::size_t num_blocks = n / kQ4GroupSize;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float scale = src[b].scale;
        float* y = dst + b * kQ4GroupSize;
        for (std::size_t i = 0; i < kQ4GroupSize / 2; ++i) {
            const std::uint8_t packed = src[b].qs[i];
            const int q0 = static_cast<int>(packed & 0x0F) - 8;
            const int q1 = static_cast<int>((packed >> 4) & 0x0F) - 8;
            y[2 * i] = static_cast<float>(q0) * scale;
            y[2 * i + 1] = static_cast<float>(q1) * scale;
        }
    }
}

void gemm_q4_0(const float* A,
               const BlockQ4_0* B_q4,
               float* C,
               std::size_t M,
               std::size_t N,
               std::size_t K) noexcept {
    const std::size_t blocks_per_row = K / kQ4GroupSize;
    for (std::size_t i = 0; i < M; ++i) {
        const float* a_row = A + i * K;
        float* c_row = C + i * N;
        for (std::size_t j = 0; j < N; ++j) {
            const BlockQ4_0* b_row = B_q4 + j * blocks_per_row;
            float acc = 0.0f;
            for (std::size_t b = 0; b < blocks_per_row; ++b) {
                const float* a_blk = a_row + b * kQ4GroupSize;
                const float scale = b_row[b].scale;
                float blk_sum = 0.0f;
                for (std::size_t k = 0; k < kQ4GroupSize / 2; ++k) {
                    const std::uint8_t packed = b_row[b].qs[k];
                    const int q0 = static_cast<int>(packed & 0x0F) - 8;
                    const int q1 = static_cast<int>((packed >> 4) & 0x0F) - 8;
                    blk_sum += a_blk[2 * k] * static_cast<float>(q0) +
                               a_blk[2 * k + 1] * static_cast<float>(q1);
                }
                acc += blk_sum * scale;
            }
            c_row[j] = acc;
        }
    }
}

QuantErrorMetrics compute_quant_error(const float* ref,
                                      const float* approx,
                                      std::size_t n) noexcept {
    QuantErrorMetrics m;
    if (n == 0) {
        return m;
    }
    double sum_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    double sum_sq_app = 0.0;
    double dot = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double a = static_cast<double>(approx[i]);
        const double err = std::fabs(r - a);
        if (err > m.max_abs_error) {
            m.max_abs_error = err;
        }
        sum_abs_err += err;
        sum_sq_err += err * err;
        sum_sq_ref += r * r;
        sum_sq_app += a * a;
        dot += r * a;
    }
    m.mean_abs_error = sum_abs_err / static_cast<double>(n);
    m.rmse = std::sqrt(sum_sq_err / static_cast<double>(n));
    const double denom = std::sqrt(sum_sq_ref * sum_sq_app);
    m.cosine_similarity = (denom > 0.0) ? (dot / denom) : 1.0;
    m.sqnr_db = (sum_sq_err > 0.0 && sum_sq_ref > 0.0)
                    ? (10.0 * std::log10(sum_sq_ref / sum_sq_err))
                    : 120.0;
    return m;
}

namespace {

inline float dot_f32(const float* a, const float* b, std::size_t n) noexcept {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 va0 = _mm256_loadu_ps(a + i);
        const __m256 vb0 = _mm256_loadu_ps(b + i);
        const __m256 va1 = _mm256_loadu_ps(a + i + 8);
        const __m256 vb1 = _mm256_loadu_ps(b + i + 8);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(va0, vb0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(va1, vb1));
#endif
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(va, vb));
#endif
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc0);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

inline void axpy_f32(float alpha, const float* x, float* y, std::size_t n) noexcept {
#if defined(__AVX2__)
    const __m256 va = _mm256_set1_ps(alpha);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 vy = _mm256_loadu_ps(y + i);
#if defined(__FMA__)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, vx, vy));
#else
        _mm256_storeu_ps(y + i, _mm256_add_ps(vy, _mm256_mul_ps(va, vx)));
#endif
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
#else
    for (std::size_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
#endif
}

}  // namespace

namespace {

// ---------------------------------------------------------------------------
// F32 GEMM micro-kernel (Phase 8).
//
// Register blocking: an MR x NR tile of C is held in SIMD accumulators. For each
// K-step the MR activation vectors are loaded once and reused across NR weight
// rows, and each of the NR weight vectors is reused across MR activation rows.
// The v0.7.0 kernel computed one independent dot product per output element, so
// every weight row was re-read once per activation row and every activation row
// once per weight row.
//
// ISA selection (compile time):
//   * AVX-512F : 16-wide accumulators, masked tail loads for K % 16 != 0
//   * AVX2+FMA : 8-wide accumulators (two per output), scalar tail
//   * scalar   : portable fallback (the original dot-product loop)
// The reduction order differs from the v0.7.0 kernel, so results may differ in
// the last bits (verified against the Hugging Face FP32 reference).
// ---------------------------------------------------------------------------

#if defined(__AVX512F__)
template <int MR, int NR>
inline void gemm_f32_tile_avx512(const float* A, const float* B, float* C, std::size_t ldc, std::size_t K) noexcept {
    __m512 acc[MR][NR];
    for (int i = 0; i < MR; ++i) {
        for (int j = 0; j < NR; ++j) {
            acc[i][j] = _mm512_setzero_ps();
        }
    }
    std::size_t k = 0;
    for (; k + 16 <= K; k += 16) {
        __m512 a[MR];
        for (int i = 0; i < MR; ++i) {
            a[i] = _mm512_loadu_ps(A + static_cast<std::size_t>(i) * K + k);
        }
        for (int j = 0; j < NR; ++j) {
            const __m512 b = _mm512_loadu_ps(B + static_cast<std::size_t>(j) * K + k);
            for (int i = 0; i < MR; ++i) {
                acc[i][j] = _mm512_fmadd_ps(a[i], b, acc[i][j]);
            }
        }
    }
    if (k < K) {
        const __mmask16 mask = static_cast<__mmask16>((1U << (K - k)) - 1U);
        __m512 a[MR];
        for (int i = 0; i < MR; ++i) {
            a[i] = _mm512_maskz_loadu_ps(mask, A + static_cast<std::size_t>(i) * K + k);
        }
        for (int j = 0; j < NR; ++j) {
            const __m512 b = _mm512_maskz_loadu_ps(mask, B + static_cast<std::size_t>(j) * K + k);
            for (int i = 0; i < MR; ++i) {
                acc[i][j] = _mm512_fmadd_ps(a[i], b, acc[i][j]);
            }
        }
    }
    for (int i = 0; i < MR; ++i) {
        for (int j = 0; j < NR; ++j) {
            C[static_cast<std::size_t>(i) * ldc + static_cast<std::size_t>(j)] = _mm512_reduce_add_ps(acc[i][j]);
        }
    }
}
#elif defined(__AVX2__)
inline float hsum256_f32(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline __m256 fmadd_f32(__m256 a, __m256 b, __m256 c) noexcept {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(c, _mm256_mul_ps(a, b));
#endif
}

template <int MR, int NR>
inline void gemm_f32_tile_avx2(const float* A, const float* B, float* C, std::size_t ldc, std::size_t K) noexcept {
    __m256 acc[MR][NR][2];
    for (int i = 0; i < MR; ++i) {
        for (int j = 0; j < NR; ++j) {
            acc[i][j][0] = _mm256_setzero_ps();
            acc[i][j][1] = _mm256_setzero_ps();
        }
    }
    std::size_t k = 0;
    for (; k + 16 <= K; k += 16) {
        __m256 a0[MR];
        __m256 a1[MR];
        for (int i = 0; i < MR; ++i) {
            a0[i] = _mm256_loadu_ps(A + static_cast<std::size_t>(i) * K + k);
            a1[i] = _mm256_loadu_ps(A + static_cast<std::size_t>(i) * K + k + 8);
        }
        for (int j = 0; j < NR; ++j) {
            const float* bj = B + static_cast<std::size_t>(j) * K + k;
            const __m256 b0 = _mm256_loadu_ps(bj);
            const __m256 b1 = _mm256_loadu_ps(bj + 8);
            for (int i = 0; i < MR; ++i) {
                acc[i][j][0] = fmadd_f32(a0[i], b0, acc[i][j][0]);
                acc[i][j][1] = fmadd_f32(a1[i], b1, acc[i][j][1]);
            }
        }
    }
    for (; k + 8 <= K; k += 8) {
        __m256 a0[MR];
        for (int i = 0; i < MR; ++i) {
            a0[i] = _mm256_loadu_ps(A + static_cast<std::size_t>(i) * K + k);
        }
        for (int j = 0; j < NR; ++j) {
            const __m256 b0 = _mm256_loadu_ps(B + static_cast<std::size_t>(j) * K + k);
            for (int i = 0; i < MR; ++i) {
                acc[i][j][0] = fmadd_f32(a0[i], b0, acc[i][j][0]);
            }
        }
    }
    for (int i = 0; i < MR; ++i) {
        for (int j = 0; j < NR; ++j) {
            float sum = hsum256_f32(_mm256_add_ps(acc[i][j][0], acc[i][j][1]));
            for (std::size_t kk = k; kk < K; ++kk) {
                sum += A[static_cast<std::size_t>(i) * K + kk] * B[static_cast<std::size_t>(j) * K + kk];
            }
            C[static_cast<std::size_t>(i) * ldc + static_cast<std::size_t>(j)] = sum;
        }
    }
}
#endif

#if defined(__AVX512F__) || defined(__AVX2__)
template <int MR, int NR>
inline void gemm_f32_tile(const float* A, const float* B, float* C, std::size_t ldc, std::size_t K) noexcept {
#if defined(__AVX512F__)
    gemm_f32_tile_avx512<MR, NR>(A, B, C, ldc, K);
#else
    gemm_f32_tile_avx2<MR, NR>(A, B, C, ldc, K);
#endif
}

// Processes an MR-row panel (MR rows starting at A) against all N weight rows.
template <int MR>
inline void gemm_f32_panel(const float* A, const float* B, float* C, std::size_t ldc, std::size_t N, std::size_t K) noexcept {
    constexpr int kNR = 6;
    std::size_t n = 0;
    for (; n + kNR <= N; n += kNR) {
        gemm_f32_tile<MR, kNR>(A, B + n * K, C + n, ldc, K);
    }
    // Tail columns: one weight row at a time.
    for (; n < N; ++n) {
        gemm_f32_tile<MR, 1>(A, B + n * K, C + n, ldc, K);
    }
}
#endif

}  // namespace

void gemm_f32(const float* A,
              const float* B,
              float* C,
              std::size_t M,
              std::size_t N,
              std::size_t K,
              std::size_t ldc) noexcept {
    const std::size_t ldc_eff = (ldc == 0) ? N : ldc;
#if defined(__AVX512F__) || defined(__AVX2__)
    constexpr std::size_t kMR = 4;
    std::size_t m = 0;
    if (M == 1) {
        // GEMV: a 1 x 8 tile keeps eight independent accumulators in flight.
        std::size_t n = 0;
        for (; n + 8 <= N; n += 8) {
            gemm_f32_tile<1, 8>(A, B + n * K, C + n, ldc_eff, K);
        }
        for (; n < N; ++n) {
            gemm_f32_tile<1, 1>(A, B + n * K, C + n, ldc_eff, K);
        }
        return;
    }
    // Cache blocking (Phase 8): sweep M-panels inside N-panels of kPanelN columns so a
    // weight panel stays in L2 while it is reused by every activation row, instead of
    // re-streaming the whole weight matrix once per 4-row M panel.
    constexpr std::size_t kPanelN = 192;  // multiple of the 6-column tile
    for (std::size_t p0 = 0; p0 < N; p0 += kPanelN) {
        const std::size_t pn = std::min(kPanelN, N - p0);
        m = 0;
        for (; m + kMR <= M; m += kMR) {
            gemm_f32_panel<4>(A + m * K, B + p0 * K, C + m * ldc_eff + p0, ldc_eff, pn, K);
        }
        switch (M - m) {
            case 3: gemm_f32_panel<3>(A + m * K, B + p0 * K, C + m * ldc_eff + p0, ldc_eff, pn, K); break;
            case 2: gemm_f32_panel<2>(A + m * K, B + p0 * K, C + m * ldc_eff + p0, ldc_eff, pn, K); break;
            case 1: gemm_f32_panel<1>(A + m * K, B + p0 * K, C + m * ldc_eff + p0, ldc_eff, pn, K); break;
            default: break;
        }
    }
#else
    constexpr std::size_t kTileM = 4;
    constexpr std::size_t kTileN = 4;

    for (std::size_t m0 = 0; m0 < M; m0 += kTileM) {
        const std::size_t m_end = std::min(m0 + kTileM, M);
        for (std::size_t n0 = 0; n0 < N; n0 += kTileN) {
            const std::size_t n_end = std::min(n0 + kTileN, N);
            for (std::size_t m = m0; m < m_end; ++m) {
                const float* a_row = A + m * K;
                float* c_row = C + m * ldc_eff;
                for (std::size_t n = n0; n < n_end; ++n) {
                    c_row[n] = dot_f32(a_row, B + n * K, K);
                }
            }
        }
    }
#endif
}

namespace {
// ---------------------------------------------------------------------------
// Q8_0 micro-kernel (Phase 2 tuning).
//
// Register blocking: an MR x NR tile of C is held in SIMD accumulators. For every
// K-block the MR activation blocks are loaded once and reused across NR weight
// rows, and each of the NR weight blocks is reused across MR activation rows,
// cutting loads of A by ~NR and loads of B by ~MR versus the v0.1.0
// one-dot-product-per-output loop. Software prefetch brings the next weight
// blocks into L1 ahead of use.
//
// ISA selection (compile time, -march=native):
//   * AVX-512-VNNI : vpdpbusd on 256-bit lanes (one uop dot product per block)
//   * AVX2         : vpsignb/vpmaddubsw/vpmaddwd chain
//   * scalar       : portable fallback
// 256-bit lanes are used on purpose: one Q8_0 block is exactly 32 int8 values.
// ---------------------------------------------------------------------------

inline constexpr std::size_t kPrefetchBlocks = 6;

inline void prefetch_block(const BlockQ8_0* p) noexcept {
#if defined(__AVX2__) || defined(__AVX512F__)
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#else
    (void)p;
#endif
}

#if defined(__AVX2__)
// Horizontal sum of 8 float lanes.
inline float hsum256(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// 32 signed int8 products reduced to 8 int32 lanes.
inline __m256i dot_i8_block(__m256i qa, __m256i qb) noexcept {
    // Signed x signed via the sign trick: |qa| (unsigned) * sign(qb, qa).
    // Q8_0 quantization clamps to [-127, 127], so |qa| never hits -128.
    const __m256i abs_a = _mm256_sign_epi8(qa, qa);
    const __m256i signed_b = _mm256_sign_epi8(qb, qa);
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), abs_a, signed_b);
#else
    const __m256i prod16 = _mm256_maddubs_epi16(abs_a, signed_b);
    return _mm256_madd_epi16(prod16, _mm256_set1_epi16(1));
#endif
}

inline __m256i load_qs(const BlockQ8_0& b) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.qs));
}

inline __m256 fmadd_compat(__m256 a, __m256 b, __m256 c) noexcept {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(c, _mm256_mul_ps(a, b));
#endif
}

// MR x NR micro-kernel. MR, NR are compile-time tile sizes (<= 4).
template <int MR, int NR>
inline void gemm_q8_tile(const BlockQ8_0* const* a_rows,
                         const BlockQ8_0* const* b_rows,
                         float* const* c_rows,
                         std::size_t n0,
                         std::size_t nb) noexcept {
    __m256 acc[MR][NR];
    for (int i = 0; i < MR; ++i) {
        for (int j = 0; j < NR; ++j) {
            acc[i][j] = _mm256_setzero_ps();
        }
    }
    for (std::size_t blk = 0; blk < nb; ++blk) {
        __m256i va[MR];
        __m256 sa[MR];
        for (int i = 0; i < MR; ++i) {
            va[i] = load_qs(a_rows[i][blk]);
            sa[i] = _mm256_set1_ps(a_rows[i][blk].scale);
        }
        for (int j = 0; j < NR; ++j) {
            const BlockQ8_0& wb = b_rows[j][blk];
            if (blk + kPrefetchBlocks < nb) {
                prefetch_block(&b_rows[j][blk + kPrefetchBlocks]);
            }
            const __m256i vb = load_qs(wb);
            const __m256 sb = _mm256_set1_ps(wb.scale);
            for (int i = 0; i < MR; ++i) {
                const __m256 p = _mm256_cvtepi32_ps(dot_i8_block(va[i], vb));
                acc[i][j] = fmadd_compat(p, _mm256_mul_ps(sa[i], sb), acc[i][j]);
            }
        }
    }
    for (int i = 0; i < MR; ++i) {
        for (int j = 0; j < NR; ++j) {
            c_rows[i][n0 + static_cast<std::size_t>(j)] = hsum256(acc[i][j]);
        }
    }
}
#endif  // __AVX2__

inline float dot_q8_0_scalar(const BlockQ8_0* a, const BlockQ8_0* b, std::size_t num_blocks) noexcept {
    float total = 0.0f;
    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
        std::int32_t isum = 0;
        for (std::size_t i = 0; i < kQ8GroupSize; ++i) {
            isum += static_cast<std::int32_t>(a[blk].qs[i]) *
                    static_cast<std::int32_t>(b[blk].qs[i]);
        }
        total += static_cast<float>(isum) * (a[blk].scale * b[blk].scale);
    }
    return total;
}


}

const char* q8_kernel_isa() noexcept {
#if defined(__AVX2__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
    return "avx2+vnni";
#elif defined(__AVX2__)
    return "avx2";
#else
    return "scalar";
#endif
}

void gemm_q8_0(const float* A,
               const BlockQ8_0* B_q8,
               float* C,
               std::size_t M,
               std::size_t N,
               std::size_t K,
               std::size_t ldc) noexcept {
    const std::size_t ldc_eff = (ldc == 0) ? N : ldc;
    const std::size_t nb = K / kQ8GroupSize;
    if (M == 0 || N == 0) {
        return;
    }
    // Reused per-thread scratch avoids a heap allocation on every GEMM call.
    thread_local std::vector<BlockQ8_0> a_q8;
    a_q8.resize(M * nb);
    for (std::size_t m = 0; m < M; ++m) {
        quantize_q8_0(A + m * K, a_q8.data() + m * nb, K);
    }

#if defined(__AVX2__)
    constexpr std::size_t kMR = 4;
    constexpr std::size_t kNR = 4;
    // Cache blocking (Phase 8): for M > 1 sweep all activation rows inside panels of
    // kPanelN weight rows so each weight panel is re-read from L2 instead of DRAM.
    constexpr std::size_t kPanelN = 384;  // multiple of kNR
    const std::size_t panel = (M > 1) ? kPanelN : N;
    for (std::size_t p0 = 0; p0 < N; p0 += panel) {
    const std::size_t p1 = std::min(p0 + panel, N);
    std::size_t m = 0;
    for (; m + kMR <= M; m += kMR) {
        const BlockQ8_0* a_rows[kMR];
        float* c_rows[kMR];
        for (std::size_t i = 0; i < kMR; ++i) {
            a_rows[i] = a_q8.data() + (m + i) * nb;
            c_rows[i] = C + (m + i) * ldc_eff;
        }
        std::size_t n = p0;
        for (; n + kNR <= p1; n += kNR) {
            const BlockQ8_0* b_rows[kNR] = {B_q8 + (n + 0) * nb, B_q8 + (n + 1) * nb,
                                            B_q8 + (n + 2) * nb, B_q8 + (n + 3) * nb};
            gemm_q8_tile<4, 4>(a_rows, b_rows, c_rows, n, nb);
        }
        for (; n < p1; ++n) {
            const BlockQ8_0* b_rows[1] = {B_q8 + n * nb};
            gemm_q8_tile<4, 1>(a_rows, b_rows, c_rows, n, nb);
        }
    }
    for (; m < M; ++m) {
        const BlockQ8_0* a_rows[1] = {a_q8.data() + m * nb};
        float* c_rows[1] = {C + m * ldc_eff};
        std::size_t n = p0;
        for (; n + kNR <= p1; n += kNR) {
            const BlockQ8_0* b_rows[kNR] = {B_q8 + (n + 0) * nb, B_q8 + (n + 1) * nb,
                                            B_q8 + (n + 2) * nb, B_q8 + (n + 3) * nb};
            gemm_q8_tile<1, 4>(a_rows, b_rows, c_rows, n, nb);
        }
        for (; n < p1; ++n) {
            const BlockQ8_0* b_rows[1] = {B_q8 + n * nb};
            gemm_q8_tile<1, 1>(a_rows, b_rows, c_rows, n, nb);
        }
    }
    }
#else
    for (std::size_t m = 0; m < M; ++m) {
        const BlockQ8_0* a_row = a_q8.data() + m * nb;
        float* c_row = C + m * ldc_eff;
        for (std::size_t n = 0; n < N; ++n) {
            c_row[n] = dot_q8_0_scalar(a_row, B_q8 + n * nb, nb);
        }
    }
#endif
}

bool paged_attention_f32(const float* query,
                         const PagedKVCache& kv,
                         std::uint64_t seq_id,
                         std::size_t layer,
                         std::size_t head,
                         float* out,
                         std::size_t causal_limit) noexcept {
    std::vector<std::uint32_t> block_table;
    std::size_t num_tokens = 0;
    if (!kv.get_block_table(seq_id, block_table, num_tokens) || num_tokens == 0) {
        return false;
    }

    const auto& cfg = kv.config();
    const std::size_t bs = cfg.block_size_tokens;
    const std::size_t d = cfg.head_dim;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));

    std::memset(out, 0, d * sizeof(float));

    // Numerically stable online softmax (FlashAttention-style running max & normalizer).
    float running_max = -std::numeric_limits<float>::infinity();
    float running_sum = 0.0f;

    std::size_t remaining = (causal_limit > 0 && causal_limit < num_tokens) ? causal_limit : num_tokens;
    for (std::uint32_t phys_id : block_table) {
        const std::size_t tokens_in_blk = std::min(bs, remaining);
        const float* k_base = kv.k_block_ptr(phys_id, layer, head);
        const float* v_base = kv.v_block_ptr(phys_id, layer, head);

        for (std::size_t t = 0; t < tokens_in_blk; ++t) {
            const float* k_vec = k_base + t * d;
            const float* v_vec = v_base + t * d;
            const float score = dot_f32(query, k_vec, d) * inv_sqrt_d;

            if (score > running_max) {
                const float rescale = std::exp(running_max - score);
                for (std::size_t i = 0; i < d; ++i) {
                    out[i] *= rescale;
                }
                running_sum = running_sum * rescale + 1.0f;
                running_max = score;
                axpy_f32(1.0f, v_vec, out, d);
            } else {
                const float w = std::exp(score - running_max);
                running_sum += w;
                axpy_f32(w, v_vec, out, d);
            }
        }
        remaining -= tokens_in_blk;
        if (remaining == 0) {
            break;
        }
    }

    if (running_sum > 0.0f) {
        const float inv_sum = 1.0f / running_sum;
        for (std::size_t i = 0; i < d; ++i) {
            out[i] *= inv_sum;
        }
    }
    return true;
}

void reference_attention_f32(const float* query,
                             const float* keys,
                             const float* values,
                             std::size_t seq_len,
                             std::size_t head_dim,
                             float* out) noexcept {
    std::memset(out, 0, head_dim * sizeof(float));
    if (seq_len == 0) {
        return;
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(seq_len);
    float max_s = -std::numeric_limits<float>::infinity();
    for (std::size_t t = 0; t < seq_len; ++t) {
        float s = 0.0f;
        const float* k_vec = keys + t * head_dim;
        for (std::size_t i = 0; i < head_dim; ++i) {
            s += query[i] * k_vec[i];
        }
        s *= inv_sqrt_d;
        scores[t] = s;
        if (s > max_s) {
            max_s = s;
        }
    }
    float sum_exp = 0.0f;
    for (std::size_t t = 0; t < seq_len; ++t) {
        scores[t] = std::exp(scores[t] - max_s);
        sum_exp += scores[t];
    }
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (std::size_t t = 0; t < seq_len; ++t) {
        const float w = scores[t] * inv_sum;
        const float* v_vec = values + t * head_dim;
        for (std::size_t i = 0; i < head_dim; ++i) {
            out[i] += w * v_vec[i];
        }
    }
}

}  // namespace infer
