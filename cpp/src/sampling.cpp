#include "infer/sampling.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace infer {

namespace {

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

std::atomic<std::uint64_t> g_unseeded_counter{0x243F6A8885A308D3ULL};

}  // namespace

bool validate_sampling_params(const SamplingParams& params, std::string& err) {
    if (!std::isfinite(params.temperature) || params.temperature < 0.0f) {
        err = "temperature must be a finite number >= 0";
        return false;
    }
    if (params.top_k < 0) {
        err = "top_k must be an integer >= 0";
        return false;
    }
    if (!std::isfinite(params.top_p) || params.top_p <= 0.0f || params.top_p > 1.0f) {
        err = "top_p must be a finite number in (0, 1]";
        return false;
    }
    if (!std::isfinite(params.repetition_penalty) || params.repetition_penalty <= 0.0f) {
        err = "repetition_penalty must be a finite number > 0";
        return false;
    }
    if (params.stop_sequences.size() > 16) {
        err = "stop must contain at most 16 sequences";
        return false;
    }
    for (const auto& s : params.stop_sequences) {
        if (s.empty()) {
            err = "stop sequences must be non-empty strings";
            return false;
        }
        if (s.size() > 256) {
            err = "stop sequence length exceeds 256 bytes";
            return false;
        }
    }
    return true;
}

double deterministic_uniform_01(std::uint64_t seed, std::uint64_t step_index) noexcept {
    const std::uint64_t h = splitmix64(seed ^ splitmix64(step_index));
    // 53-bit uniform double in [0, 1).
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

std::int32_t sample_next_token(float* logits,
                               std::size_t vocab_size,
                               const SamplingParams& params,
                               const std::vector<std::int32_t>& seen_tokens,
                               std::uint64_t step_index) {
    if (!logits || vocab_size == 0) {
        return 0;
    }

    // 1. Repetition penalty (CTRL / Hugging Face formulation):
    //    if logit > 0: logit /= penalty; else: logit *= penalty.
    if (params.repetition_penalty != 1.0f && !seen_tokens.empty()) {
        std::unordered_set<std::int32_t> unique_seen;
        unique_seen.reserve(seen_tokens.size());
        for (std::int32_t tok : seen_tokens) {
            if (tok >= 0 && static_cast<std::size_t>(tok) < vocab_size &&
                unique_seen.insert(tok).second) {
                float& val = logits[static_cast<std::size_t>(tok)];
                if (val > 0.0f) {
                    val /= params.repetition_penalty;
                } else {
                    val *= params.repetition_penalty;
                }
            }
        }
    }

    // 2. Greedy fast path (temperature == 0.0).
    if (params.temperature <= 0.0f) {
        std::size_t best_id = 0;
        float best_val = logits[0];
        for (std::size_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return static_cast<std::int32_t>(best_id);
    }

    // 3. Temperature scaling + candidate list.
    const float inv_temp = 1.0f / params.temperature;
    struct Candidate {
        std::int32_t id;
        float logit;
        float prob;
    };

    std::vector<Candidate> cands;
    cands.reserve(vocab_size);
    for (std::size_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        cands.push_back({static_cast<std::int32_t>(i), std::isfinite(v) ? (v * inv_temp) : -1e30f, 0.0f});
    }

    // 4. Top-K filtering.
    std::size_t keep = cands.size();
    if (params.top_k > 0 && static_cast<std::size_t>(params.top_k) < keep) {
        keep = static_cast<std::size_t>(params.top_k);
        std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep), cands.end(),
                         [](const Candidate& a, const Candidate& b) {
                             if (a.logit != b.logit) return a.logit > b.logit;
                             return a.id < b.id;
                         });
        cands.resize(keep);
    }

    // Sort descending by logit (with deterministic tie-break on token id) for stable top-p & CDF.
    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    });

    // 5. Numerically stable softmax.
    const float max_logit = cands[0].logit;
    double sum_exp = 0.0;
    for (auto& c : cands) {
        const double e = std::exp(static_cast<double>(c.logit - max_logit));
        c.prob = static_cast<float>(e);
        sum_exp += e;
    }
    if (sum_exp <= 0.0 || !std::isfinite(sum_exp)) {
        return cands[0].id;
    }
    const double inv_sum = 1.0 / sum_exp;
    for (auto& c : cands) {
        c.prob = static_cast<float>(static_cast<double>(c.prob) * inv_sum);
    }

    // 6. Top-P (nucleus) filtering: keep smallest prefix with cumulative prob >= top_p.
    if (params.top_p < 1.0f) {
        double cum = 0.0;
        std::size_t cut = 0;
        for (std::size_t i = 0; i < cands.size(); ++i) {
            cum += static_cast<double>(cands[i].prob);
            cut = i + 1;
            if (cum >= static_cast<double>(params.top_p)) {
                break;
            }
        }
        cands.resize(std::max<std::size_t>(1, cut));
        double renorm = 0.0;
        for (const auto& c : cands) renorm += static_cast<double>(c.prob);
        if (renorm > 0.0) {
            const double inv_r = 1.0 / renorm;
            for (auto& c : cands) {
                c.prob = static_cast<float>(static_cast<double>(c.prob) * inv_r);
            }
        }
    }

    // 7. Inverse-CDF sampling.
    const std::uint64_t effective_seed =
        params.has_seed ? params.seed
                        : g_unseeded_counter.fetch_add(1, std::memory_order_relaxed);
    const double u = deterministic_uniform_01(effective_seed, step_index);
    double cdf = 0.0;
    for (const auto& c : cands) {
        cdf += static_cast<double>(c.prob);
        if (u < cdf) {
            return c.id;
        }
    }
    return cands.back().id;
}

bool find_stop_sequence(const std::string& text,
                        const std::vector<std::string>& stop_sequences,
                        std::size_t& out_trim_pos) noexcept {
    if (stop_sequences.empty() || text.empty()) {
        return false;
    }
    std::size_t earliest = std::string::npos;
    for (const auto& s : stop_sequences) {
        if (s.empty()) continue;
        const std::size_t pos = text.find(s);
        if (pos != std::string::npos && (earliest == std::string::npos || pos < earliest)) {
            earliest = pos;
        }
    }
    if (earliest != std::string::npos) {
        out_trim_pos = earliest;
        return true;
    }
    return false;
}

}  // namespace infer
