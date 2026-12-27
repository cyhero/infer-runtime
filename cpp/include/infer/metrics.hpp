#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <thread>

namespace infer {

inline constexpr std::size_t kMetricCacheLine = 64;

// Lock-free HDR-style log-linear microsecond latency histogram.
// Covers 1 us .. ~16.7 s with <= 6.25% relative error in 320 buckets.
class LatencyHistogram {
public:
    static constexpr std::size_t kSubBuckets = 16;
    static constexpr std::size_t kNumGroups = 20;
    static constexpr std::size_t kTotalBuckets = kSubBuckets * kNumGroups;

    LatencyHistogram() { reset(); }

    void record_us(std::uint64_t value_us) noexcept {
        const std::size_t idx = bucket_index(value_us);
        buckets_[idx].fetch_add(1, std::memory_order_relaxed);
        count_.fetch_add(1, std::memory_order_relaxed);
        sum_us_.fetch_add(value_us, std::memory_order_relaxed);

        std::uint64_t cur_min = min_us_.load(std::memory_order_relaxed);
        while (value_us < cur_min &&
               !min_us_.compare_exchange_weak(cur_min, value_us, std::memory_order_relaxed)) {
        }
        std::uint64_t cur_max = max_us_.load(std::memory_order_relaxed);
        while (value_us > cur_max &&
               !max_us_.compare_exchange_weak(cur_max, value_us, std::memory_order_relaxed)) {
        }
    }

    struct Summary {
        std::uint64_t count = 0;
        double mean_us = 0.0;
        std::uint64_t min_us = 0;
        std::uint64_t p50_us = 0;
        std::uint64_t p95_us = 0;
        std::uint64_t p99_us = 0;
        std::uint64_t max_us = 0;
    };

    [[nodiscard]] Summary snapshot() const noexcept {
        Summary s;
        s.count = count_.load(std::memory_order_relaxed);
        if (s.count == 0) {
            return s;
        }
        s.mean_us = static_cast<double>(sum_us_.load(std::memory_order_relaxed)) /
                    static_cast<double>(s.count);
        s.min_us = min_us_.load(std::memory_order_relaxed);
        s.max_us = max_us_.load(std::memory_order_relaxed);

        std::array<std::uint64_t, kTotalBuckets> snap{};
        for (std::size_t i = 0; i < kTotalBuckets; ++i) {
            snap[i] = buckets_[i].load(std::memory_order_relaxed);
        }
        s.p50_us = percentile(snap, s.count, 0.50);
        s.p95_us = percentile(snap, s.count, 0.95);
        s.p99_us = percentile(snap, s.count, 0.99);
        return s;
    }

    void reset() noexcept {
        for (auto& b : buckets_) {
            b.store(0, std::memory_order_relaxed);
        }
        count_.store(0, std::memory_order_relaxed);
        sum_us_.store(0, std::memory_order_relaxed);
        min_us_.store(UINT64_MAX, std::memory_order_relaxed);
        max_us_.store(0, std::memory_order_relaxed);
    }

private:
    static std::size_t bucket_index(std::uint64_t v) noexcept {
        if (v < kSubBuckets) {
            return static_cast<std::size_t>(v);
        }
        unsigned lz = 0;
        std::uint64_t tmp = v;
        while (tmp >= (kSubBuckets << 1)) {
            tmp >>= 1;
            ++lz;
        }
        const std::size_t group = std::min<std::size_t>(lz + 1, kNumGroups - 1);
        const std::size_t sub = static_cast<std::size_t>((v >> lz) - kSubBuckets);
        return std::min<std::size_t>(group * kSubBuckets + std::min(sub, kSubBuckets - 1),
                                     kTotalBuckets - 1);
    }

    static std::uint64_t bucket_upper_us(std::size_t idx) noexcept {
        if (idx < kSubBuckets) {
            return idx;
        }
        const std::size_t group = idx / kSubBuckets;
        const std::size_t sub = idx % kSubBuckets;
        return (kSubBuckets + sub + 1ULL) << (group - 1);
    }

    static std::uint64_t percentile(const std::array<std::uint64_t, kTotalBuckets>& snap,
                                    std::uint64_t total,
                                    double p) noexcept {
        const auto target = static_cast<std::uint64_t>(std::ceil(p * static_cast<double>(total)));
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < kTotalBuckets; ++i) {
            acc += snap[i];
            if (acc >= target) {
                return bucket_upper_us(i);
            }
        }
        return bucket_upper_us(kTotalBuckets - 1);
    }

    std::array<std::atomic<std::uint64_t>, kTotalBuckets> buckets_{};
    alignas(kMetricCacheLine) std::atomic<std::uint64_t> count_{0};
    std::atomic<std::uint64_t> sum_us_{0};
    std::atomic<std::uint64_t> min_us_{UINT64_MAX};
    std::atomic<std::uint64_t> max_us_{0};
};

// 64-byte cache-line-sharded atomic counters eliminating cross-core contention.
class ShardedCounter {
public:
    static constexpr std::size_t kNumShards = 16;

    void add(std::uint64_t delta = 1) noexcept {
        shards_[shard_index()].value.fetch_add(delta, std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t load() const noexcept {
        std::uint64_t sum = 0;
        for (const auto& s : shards_) {
            sum += s.value.load(std::memory_order_relaxed);
        }
        return sum;
    }

    void reset() noexcept {
        for (auto& s : shards_) {
            s.value.store(0, std::memory_order_relaxed);
        }
    }

private:
    struct alignas(kMetricCacheLine) Shard {
        std::atomic<std::uint64_t> value{0};
    };

    static std::size_t shard_index() noexcept {
        thread_local const std::size_t idx =
            std::hash<std::thread::id>{}(std::this_thread::get_id()) & (kNumShards - 1);
        return idx;
    }

    std::array<Shard, kNumShards> shards_{};
};

class MetricsRegistry {
public:
    ShardedCounter requests_total;
    ShardedCounter requests_completed;
    ShardedCounter requests_failed;
    ShardedCounter prompt_tokens_total;
    ShardedCounter prefix_skipped_tokens_total;
    ShardedCounter generated_tokens_total;
    ShardedCounter scheduler_steps_total;
    ShardedCounter preemptions_total;
    ShardedCounter preemptions_recompute_total;
    ShardedCounter preemptions_swap_total;
    ShardedCounter swap_in_total;
    ShardedCounter swap_out_blocks_total;

    LatencyHistogram ttft_us;
    LatencyHistogram tpot_us;
    LatencyHistogram request_latency_us;

    [[nodiscard]] std::string to_prometheus(std::size_t kv_used_blocks,
                                            std::size_t kv_total_blocks,
                                            std::uint64_t kv_prefix_hits,
                                            std::uint64_t kv_prefix_misses,
                                            std::uint64_t kv_cow_copies,
                                            std::size_t active_sequences) const {
        const auto req_lat = request_latency_us.snapshot();
        const auto ttft = ttft_us.snapshot();
        const auto tpot = tpot_us.snapshot();
        std::ostringstream oss;
        oss << "# HELP infer_requests_total Total inference requests received\n"
            << "# TYPE infer_requests_total counter\n"
            << "infer_requests_total " << requests_total.load() << "\n"
            << "infer_requests_completed_total " << requests_completed.load() << "\n"
            << "infer_requests_failed_total " << requests_failed.load() << "\n"
            << "infer_prompt_tokens_total " << prompt_tokens_total.load() << "\n"
            << "# TYPE infer_prefix_skipped_tokens_total counter\n"
            << "infer_prefix_skipped_tokens_total " << prefix_skipped_tokens_total.load() << "\n"
            << "infer_generated_tokens_total " << generated_tokens_total.load() << "\n"
            << "infer_scheduler_steps_total " << scheduler_steps_total.load() << "\n"
            << "infer_preemptions_total " << preemptions_total.load() << "\n"
            << "infer_active_sequences " << active_sequences << "\n"
            << "infer_kv_blocks_used " << kv_used_blocks << "\n"
            << "infer_kv_blocks_total " << kv_total_blocks << "\n"
            << "infer_kv_prefix_hits_total " << kv_prefix_hits << "\n"
            << "infer_kv_prefix_misses_total " << kv_prefix_misses << "\n"
            << "infer_kv_cow_copies_total " << kv_cow_copies << "\n"
            << "infer_request_latency_us{quantile=\"0.5\"} " << req_lat.p50_us << "\n"
            << "infer_request_latency_us{quantile=\"0.95\"} " << req_lat.p95_us << "\n"
            << "infer_request_latency_us{quantile=\"0.99\"} " << req_lat.p99_us << "\n"
            << "infer_ttft_us{quantile=\"0.99\"} " << ttft.p99_us << "\n"
            << "infer_tpot_us{quantile=\"0.99\"} " << tpot.p99_us << "\n";
        return oss.str();
    }

    [[nodiscard]] std::string to_json(std::size_t kv_used_blocks,
                                      std::size_t kv_total_blocks,
                                      std::uint64_t kv_prefix_hits,
                                      std::uint64_t kv_prefix_misses,
                                      std::uint64_t kv_cow_copies,
                                      std::size_t active_sequences) const {
        const auto req_lat = request_latency_us.snapshot();
        const auto ttft = ttft_us.snapshot();
        const auto tpot = tpot_us.snapshot();
        std::ostringstream oss;
        oss << "{\"requests_total\":" << requests_total.load()
            << ",\"requests_completed\":" << requests_completed.load()
            << ",\"requests_failed\":" << requests_failed.load()
            << ",\"prompt_tokens_total\":" << prompt_tokens_total.load()
            << ",\"prefix_skipped_tokens_total\":" << prefix_skipped_tokens_total.load()
            << ",\"generated_tokens_total\":" << generated_tokens_total.load()
            << ",\"scheduler_steps_total\":" << scheduler_steps_total.load()
            << ",\"preemptions_total\":" << preemptions_total.load()
            << ",\"active_sequences\":" << active_sequences
            << ",\"kv_cache\":{\"used_blocks\":" << kv_used_blocks
            << ",\"total_blocks\":" << kv_total_blocks
            << ",\"prefix_hits\":" << kv_prefix_hits
            << ",\"prefix_misses\":" << kv_prefix_misses
            << ",\"cow_copies\":" << kv_cow_copies << "}"
            << ",\"latency_us\":{\"p50\":" << req_lat.p50_us
            << ",\"p95\":" << req_lat.p95_us
            << ",\"p99\":" << req_lat.p99_us
            << ",\"ttft_p99\":" << ttft.p99_us
            << ",\"tpot_p99\":" << tpot.p99_us << "}"
            << ",\"ttft_us\":{\"count\":" << ttft.count << ",\"p50\":" << ttft.p50_us
            << ",\"p95\":" << ttft.p95_us << ",\"p99\":" << ttft.p99_us << "}"
            << ",\"tpot_us\":{\"count\":" << tpot.count << ",\"p50\":" << tpot.p50_us
            << ",\"p95\":" << tpot.p95_us << ",\"p99\":" << tpot.p99_us << "}}";
        return oss.str();
    }
};

}  // namespace infer
