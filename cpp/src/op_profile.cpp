#include "infer/op_profile.hpp"

#include <atomic>
#include <cstdio>

namespace infer::op_profile {

namespace {
std::atomic<bool> g_enabled{false};
constexpr int kPhases = static_cast<int>(Phase::kCount);
constexpr int kOps = static_cast<int>(Op::kCount);
std::atomic<std::uint64_t> g_ns[kPhases][kOps];
std::atomic<std::uint64_t> g_calls[kPhases][kOps];

const char* op_name(int op) {
    switch (static_cast<Op>(op)) {
        case Op::Embed: return "embed";
        case Op::AttnNorm: return "attn_rmsnorm";
        case Op::QkvProj: return "qkv_proj";
        case Op::RopeKvWrite: return "rope_kv_write";
        case Op::Attention: return "paged_attention";
        case Op::OProj: return "o_proj_residual";
        case Op::FfnNorm: return "ffn_rmsnorm";
        case Op::GateUpProj: return "gate_up_proj";
        case Op::SwiGlu: return "swiglu";
        case Op::DownProj: return "down_proj_residual";
        case Op::FinalNorm: return "final_rmsnorm";
        case Op::LmHead: return "lm_head";
        case Op::ScratchAlloc: return "scratch_alloc";
        case Op::kCount: break;
    }
    return "unknown";
}

const char* phase_name(int p) {
    switch (static_cast<Phase>(p)) {
        case Phase::Prefill: return "prefill";
        case Phase::DecodeSingle: return "decode_single";
        case Phase::DecodeBatch: return "decode_batch";
        case Phase::kCount: break;
    }
    return "unknown";
}
}  // namespace

bool enabled() noexcept { return g_enabled.load(std::memory_order_relaxed); }
void set_enabled(bool on) noexcept { g_enabled.store(on, std::memory_order_relaxed); }

void reset() noexcept {
    for (int p = 0; p < kPhases; ++p) {
        for (int o = 0; o < kOps; ++o) {
            g_ns[p][o].store(0, std::memory_order_relaxed);
            g_calls[p][o].store(0, std::memory_order_relaxed);
        }
    }
}

void add(Phase phase, Op op, std::uint64_t ns) noexcept {
    const int p = static_cast<int>(phase);
    const int o = static_cast<int>(op);
    g_ns[p][o].fetch_add(ns, std::memory_order_relaxed);
    g_calls[p][o].fetch_add(1, std::memory_order_relaxed);
}

void report(const char* label) {
    std::printf("{\n  \"label\": \"%s\",\n  \"phases\": {\n", label ? label : "");
    bool first_phase = true;
    for (int p = 0; p < kPhases; ++p) {
        std::uint64_t total = 0;
        for (int o = 0; o < kOps; ++o) total += g_ns[p][o].load(std::memory_order_relaxed);
        if (total == 0) continue;
        std::printf("%s    \"%s\": {\n      \"total_ms\": %.3f,\n      \"ops\": [\n", first_phase ? "" : ",\n",
                    phase_name(p), static_cast<double>(total) / 1e6);
        first_phase = false;
        bool first_op = true;
        for (int o = 0; o < kOps; ++o) {
            const std::uint64_t ns = g_ns[p][o].load(std::memory_order_relaxed);
            const std::uint64_t calls = g_calls[p][o].load(std::memory_order_relaxed);
            if (calls == 0) continue;
            std::printf("%s        {\"op\": \"%s\", \"calls\": %llu, \"ms\": %.3f, \"us_per_call\": %.2f, \"pct\": %.2f}",
                        first_op ? "" : ",\n", op_name(o), static_cast<unsigned long long>(calls),
                        static_cast<double>(ns) / 1e6, static_cast<double>(ns) / 1e3 / static_cast<double>(calls),
                        100.0 * static_cast<double>(ns) / static_cast<double>(total));
            first_op = false;
        }
        std::printf("\n      ]\n    }");
    }
    std::printf("\n  }\n}\n");
}

}  // namespace infer::op_profile
