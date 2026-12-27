#include "infer/memory_pool.hpp"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace infer {

std::size_t AlignedSlabPool::align_up(std::size_t value, std::size_t alignment) noexcept {
    // Saturates instead of wrapping on overflow (callers validate sizes first).
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        return std::numeric_limits<std::size_t>::max() & ~(alignment - 1);
    }
    return (value + alignment - 1) & ~(alignment - 1);
}

AlignedSlabPool::AlignedSlabPool(std::size_t num_blocks,
                                 std::size_t block_size_bytes,
                                 std::size_t alignment_bytes,
                                 int numa_node_hint)
    : num_blocks_(num_blocks),
      requested_block_size_(block_size_bytes),
      alignment_bytes_(alignment_bytes),
      stride_bytes_(0),
      total_bytes_(0),
      numa_node_hint_(numa_node_hint) {
    if (num_blocks_ == 0 || requested_block_size_ == 0) {
        throw std::invalid_argument("AlignedSlabPool requires non-zero blocks and block size");
    }
    if (alignment_bytes_ < sizeof(void*) || (alignment_bytes_ & (alignment_bytes_ - 1)) != 0) {
        throw std::invalid_argument("AlignedSlabPool alignment must be a power of two >= sizeof(void*)");
    }

    if (num_blocks_ >= AlignedSlabPool::kInvalidBlock) {
        throw std::invalid_argument("AlignedSlabPool block count exceeds 32-bit index range");
    }
    if (requested_block_size_ > std::numeric_limits<std::size_t>::max() - alignment_bytes_) {
        throw std::invalid_argument("AlignedSlabPool block size overflow");
    }
    stride_bytes_ = align_up(requested_block_size_, alignment_bytes_);
    if (stride_bytes_ == 0 || num_blocks_ > (std::numeric_limits<std::size_t>::max() - alignment_bytes_) / stride_bytes_) {
        throw std::invalid_argument("AlignedSlabPool total size overflow");
    }
    total_bytes_ = align_up(num_blocks_ * stride_bytes_, alignment_bytes_);

    void* raw = nullptr;
    if (posix_memalign(&raw, alignment_bytes_, total_bytes_) != 0 || raw == nullptr) {
        throw std::bad_alloc();
    }
    slab_ = static_cast<std::uint8_t*>(raw);
    // Fault pages eagerly so first-touch latency stays off the serving hot path.
    std::memset(slab_, 0, total_bytes_);

    free_stack_.resize(num_blocks_);
    in_use_.assign(num_blocks_, 0);
    // Push in reverse so index 0 is handed out first (sequential cache locality).
    for (std::size_t i = 0; i < num_blocks_; ++i) {
        free_stack_[i] = static_cast<std::uint32_t>(num_blocks_ - 1 - i);
    }
}

AlignedSlabPool::~AlignedSlabPool() {
    if (slab_ != nullptr) {
        std::free(slab_);
        slab_ = nullptr;
    }
}

std::uint32_t AlignedSlabPool::allocate_index() noexcept {
    std::uint32_t idx = kInvalidBlock;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (free_stack_.empty()) {
            oom_count_.fetch_add(1, std::memory_order_relaxed);
            return kInvalidBlock;
        }
        idx = free_stack_.back();
        free_stack_.pop_back();
        in_use_[idx] = 1;
    }

    alloc_count_.fetch_add(1, std::memory_order_relaxed);
    const std::size_t cur = used_blocks_.fetch_add(1, std::memory_order_relaxed) + 1;
    std::size_t peak = peak_used_blocks_.load(std::memory_order_relaxed);
    while (cur > peak && !peak_used_blocks_.compare_exchange_weak(
                             peak, cur, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
    return idx;
}

void* AlignedSlabPool::allocate() noexcept {
    const std::uint32_t idx = allocate_index();
    if (idx == kInvalidBlock) {
        return nullptr;
    }
    return block_ptr(idx);
}

bool AlignedSlabPool::deallocate_index(std::uint32_t idx) noexcept {
    if (idx >= num_blocks_) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (in_use_[idx] == 0) {
            return false;  // Guard against double-free.
        }
        in_use_[idx] = 0;
        free_stack_.push_back(idx);
    }
    used_blocks_.fetch_sub(1, std::memory_order_relaxed);
    free_count_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool AlignedSlabPool::deallocate(void* ptr) noexcept {
    const std::uint32_t idx = ptr_to_index(ptr);
    if (idx == kInvalidBlock) {
        return false;
    }
    return deallocate_index(idx);
}

void* AlignedSlabPool::block_ptr(std::uint32_t idx) const noexcept {
    if (idx >= num_blocks_) {
        return nullptr;
    }
    return slab_ + static_cast<std::size_t>(idx) * stride_bytes_;
}

std::uint32_t AlignedSlabPool::ptr_to_index(const void* ptr) const noexcept {
    if (!contains(ptr)) {
        return kInvalidBlock;
    }
    const auto offset = static_cast<std::size_t>(static_cast<const std::uint8_t*>(ptr) - slab_);
    if (offset % stride_bytes_ != 0) {
        return kInvalidBlock;
    }
    return static_cast<std::uint32_t>(offset / stride_bytes_);
}

bool AlignedSlabPool::contains(const void* ptr) const noexcept {
    if (ptr == nullptr || slab_ == nullptr) {
        return false;
    }
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    const auto base = reinterpret_cast<std::uintptr_t>(slab_);
    return addr >= base && addr < (base + num_blocks_ * stride_bytes_);
}

MemoryPoolStats AlignedSlabPool::stats() const noexcept {
    MemoryPoolStats s;
    s.total_blocks = num_blocks_;
    s.used_blocks = used_blocks_.load(std::memory_order_relaxed);
    s.free_blocks = (s.used_blocks <= num_blocks_) ? (num_blocks_ - s.used_blocks) : 0;
    s.peak_used_blocks = peak_used_blocks_.load(std::memory_order_relaxed);
    s.block_size_bytes = stride_bytes_;
    s.alignment_bytes = alignment_bytes_;
    s.total_slab_bytes = total_bytes_;
    s.alloc_count = alloc_count_.load(std::memory_order_relaxed);
    s.free_count = free_count_.load(std::memory_order_relaxed);
    s.oom_count = oom_count_.load(std::memory_order_relaxed);
    s.numa_node_hint = numa_node_hint_;
    return s;
}

}  // namespace infer
