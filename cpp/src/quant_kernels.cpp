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

void quantize_q8_0(const float* src, BlockQ8_0* dst, std::size_t n) noexcept {
    const std::size_t num_blocks = n / kQ8GroupSize;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float* x = src + b * kQ8GroupSize;
        float amax = 0.0f;
        for (std::size_t i = 0; i < kQ8GroupSize; ++i) {
            const float v = std::fabs(x[i]);
            if (v > amax) {
                amax = v;
            }
        }
        const float scale = amax / 127.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[b].scale = scale;
        for (std::size_t i = 0; i < kQ8GroupSize; ++i) {
            const int q = static_cast<int>(std::lrintf(x[i] * inv_scale));
            dst[b].qs[i] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
        }
    }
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

QuantErrorMetrics compute_quant_error(const float* ref,
                                      const float* approx,
                                      std::size_t n) noexcept {
    QuantErrorMetrics m;
    if (n == 0) {
        return m;
    }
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
        sum_sq_err += err * err;
        sum_sq_ref += r * r;
        sum_sq_app += a * a;
        dot += r * a;
    }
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

inline float dot_q8_0(const BlockQ8_0* a, const BlockQ8_0* b, std::size_t num_blocks) noexcept {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    const __m256i ones_16 = _mm256_set1_epi16(1);
    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
        const __m256i qa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[blk].qs));
        const __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[blk].qs));
        // Signed 8-bit x 8-bit dot product via sign trick + _mm256_maddubs_epi16:
        // |qa| * sign(qb, qa) produces exact pairwise int16 sums of qa[i]*qb[i].
        const __m256i abs_a = _mm256_sign_epi8(qa, qa);
        const __m256i signed_b = _mm256_sign_epi8(qb, qa);
        const __m256i prod16 = _mm256_maddubs_epi16(abs_a, signed_b);
        const __m256i prod32 = _mm256_madd_epi16(prod16, ones_16);
        const __m256 prod_f = _mm256_cvtepi32_ps(prod32);
        const __m256 scale = _mm256_set1_ps(a[blk].scale * b[blk].scale);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(prod_f, scale, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(prod_f, scale));
#endif
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
#else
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

void gemm_f32(const float* A,
              const float* B,
              float* C,
              std::size_t M,
              std::size_t N,
              std::size_t K) noexcept {
    constexpr std::size_t kTileM = 4;
    constexpr std::size_t kTileN = 4;

    for (std::size_t m0 = 0; m0 < M; m0 += kTileM) {
        const std::size_t m_end = std::min(m0 + kTileM, M);
        for (std::size_t n0 = 0; n0 < N; n0 += kTileN) {
            const std::size_t n_end = std::min(n0 + kTileN, N);
            for (std::size_t m = m0; m < m_end; ++m) {
                const float* a_row = A + m * K;
                float* c_row = C + m * N;
                for (std::size_t n = n0; n < n_end; ++n) {
                    c_row[n] = dot_f32(a_row, B + n * K, K);
                }
            }
        }
    }
}

void gemm_q8_0(const float* A,
               const BlockQ8_0* B_q8,
               float* C,
               std::size_t M,
               std::size_t N,
               std::size_t K) noexcept {
    const std::size_t blocks_per_row = K / kQ8GroupSize;
    std::vector<BlockQ8_0> a_q8(M * blocks_per_row);
    for (std::size_t m = 0; m < M; ++m) {
        quantize_q8_0(A + m * K, a_q8.data() + m * blocks_per_row, K);
    }

    constexpr std::size_t kTileN = 8;
    for (std::size_t m = 0; m < M; ++m) {
        const BlockQ8_0* a_row = a_q8.data() + m * blocks_per_row;
        float* c_row = C + m * N;
        for (std::size_t n0 = 0; n0 < N; n0 += kTileN) {
            const std::size_t n_end = std::min(n0 + kTileN, N);
            for (std::size_t n = n0; n < n_end; ++n) {
                c_row[n] = dot_q8_0(a_row, B_q8 + n * blocks_per_row, blocks_per_row);
            }
        }
    }
}

bool paged_attention_f32(const float* query,
                         const PagedKVCache& kv,
                         std::uint64_t seq_id,
                         std::size_t layer,
                         std::size_t head,
                         float* out) noexcept {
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

    std::size_t remaining = num_tokens;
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
