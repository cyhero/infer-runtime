#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace infer {

inline constexpr std::size_t kCacheLineSize = 64;

struct MemoryPoolStats {
    std::size_t total_blocks = 0;
    std::size_t used_blocks = 0;
    std::size_t free_blocks = 0;
    std::size_t peak_used_blocks = 0;
    std::size_t block_size_bytes = 0;
    std::size_t alignment_bytes = 0;
    std::size_t total_slab_bytes = 0;
    std::uint64_t alloc_count = 0;
    std::uint64_t free_count = 0;
    std::uint64_t oom_count = 0;
    int numa_node_hint = -1;
};

// 64-byte cache-line aligned Slab/Arena Memory Pool with O(1) free-list
// allocation and zero heap fragmentation on the hot path.
class AlignedSlabPool {
public:
    AlignedSlabPool(std::size_t num_blocks,
                    std::size_t block_size_bytes,
                    std::size_t alignment_bytes = kCacheLineSize,
                    int numa_node_hint = -1);
    ~AlignedSlabPool();

    AlignedSlabPool(const AlignedSlabPool&) = delete;
    AlignedSlabPool& operator=(const AlignedSlabPool&) = delete;
    AlignedSlabPool(AlignedSlabPool&&) = delete;
    AlignedSlabPool& operator=(AlignedSlabPool&&) = delete;

    // O(1) block allocation returning a pointer aligned to alignment_bytes.
    // Returns nullptr if the pool is exhausted.
    [[nodiscard]] void* allocate() noexcept;

    // O(1) index-based allocation for block managers (returns kInvalidBlock on OOM).
    static constexpr std::uint32_t kInvalidBlock = UINT32_MAX;
    [[nodiscard]] std::uint32_t allocate_index() noexcept;

    // O(1) deallocation. Returns false if pointer/index is invalid or already free.
    bool deallocate(void* ptr) noexcept;
    bool deallocate_index(std::uint32_t idx) noexcept;

    [[nodiscard]] void* block_ptr(std::uint32_t idx) const noexcept;
    [[nodiscard]] std::uint32_t ptr_to_index(const void* ptr) const noexcept;
    [[nodiscard]] bool contains(const void* ptr) const noexcept;

    [[nodiscard]] std::size_t total_blocks() const noexcept { return num_blocks_; }
    [[nodiscard]] std::size_t block_size() const noexcept { return stride_bytes_; }
    [[nodiscard]] std::size_t alignment() const noexcept { return alignment_bytes_; }
    [[nodiscard]] MemoryPoolStats stats() const noexcept;

private:
    static std::size_t align_up(std::size_t value, std::size_t alignment) noexcept;

    std::size_t num_blocks_;
    std::size_t requested_block_size_;
    std::size_t alignment_bytes_;
    std::size_t stride_bytes_;
    std::size_t total_bytes_;
    int numa_node_hint_;

    std::uint8_t* slab_ = nullptr;

    mutable std::mutex mu_;
    std::vector<std::uint32_t> free_stack_;
    std::vector<std::uint8_t> in_use_;

    alignas(kCacheLineSize) std::atomic<std::size_t> used_blocks_{0};
    alignas(kCacheLineSize) std::atomic<std::size_t> peak_used_blocks_{0};
    alignas(kCacheLineSize) std::atomic<std::uint64_t> alloc_count_{0};
    alignas(kCacheLineSize) std::atomic<std::uint64_t> free_count_{0};
    alignas(kCacheLineSize) std::atomic<std::uint64_t> oom_count_{0};
};

}  // namespace infer
