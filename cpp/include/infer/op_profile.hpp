#pragma once

#include <chrono>
#include <cstdint>

// Phase 8 per-op wall-clock profiler for the real-model forward pass.
// Disabled by default: every probe is a single relaxed atomic load + predictable branch.
namespace infer::op_profile {

enum class Op : int {
    Embed = 0,
    AttnNorm,
    QkvProj,
    RopeKvWrite,
    Attention,
    OProj,
    FfnNorm,
    GateUpProj,
    SwiGlu,
    DownProj,
    FinalNorm,
    LmHead,
    ScratchAlloc,
    kCount
};

enum class Phase : int { Prefill = 0, DecodeSingle = 1, DecodeBatch = 2, kCount = 3 };

bool enabled() noexcept;
void set_enabled(bool on) noexcept;
void reset() noexcept;
void add(Phase phase, Op op, std::uint64_t ns) noexcept;
// Prints a JSON breakdown (per phase: calls, total ms, share) to stdout.
void report(const char* label);

// Sequential lap timer: attributes the time since construction (or the previous mark)
// to the current op. One relaxed load when profiling is disabled.
class Lap {
public:
    Lap(Phase phase, Op op) noexcept : active_(enabled()), enabled_once_(active_), phase_(phase), op_(op) {
        if (active_) t0_ = std::chrono::steady_clock::now();
    }
    ~Lap() { flush(); }
    Lap(const Lap&) = delete;
    Lap& operator=(const Lap&) = delete;
    void mark(Op next) noexcept {
        if (!enabled_once_) return;
        flush();
        op_ = next;
        active_ = true;
        t0_ = std::chrono::steady_clock::now();
    }

private:
    void flush() noexcept {
        if (!active_) return;
        active_ = false;  // each interval is attributed exactly once (mark + destructor)
        const auto now = std::chrono::steady_clock::now();
        add(phase_, op_, static_cast<std::uint64_t>(
                             std::chrono::duration_cast<std::chrono::nanoseconds>(now - t0_).count()));
    }
    bool active_;
    bool enabled_once_;
    Phase phase_;
    Op op_;
    std::chrono::steady_clock::time_point t0_{};
};

}  // namespace infer::op_profile
