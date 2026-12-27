#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace infer {

inline constexpr std::size_t kQueueCacheLine = 64;

// Wait-Free Single-Producer Single-Consumer (SPSC) bounded ring buffer.
// Capacity must be a power of two >= 2. Uses cache-line padding and shadow
// head/tail indices to avoid false sharing and minimize cross-core traffic.
template <typename T, std::size_t Capacity>
class SPSCQueue {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "SPSCQueue Capacity must be a power of two >= 2");
    static_assert(std::is_nothrow_move_constructible_v<T> || std::is_copy_constructible_v<T>,
                  "SPSCQueue element type must be movable or copyable");

public:
    SPSCQueue() = default;
    ~SPSCQueue() {
        T tmp;
        while (try_pop(tmp)) {
        }
    }

    SPSCQueue(const SPSCQueue&) = delete;
    SPSCQueue& operator=(const SPSCQueue&) = delete;

    bool try_push(const T& value) noexcept(std::is_nothrow_copy_assignable_v<T>) {
        return emplace_impl(value);
    }

    bool try_push(T&& value) noexcept(std::is_nothrow_move_assignable_v<T>) {
        return emplace_impl(std::move(value));
    }

    bool try_pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head == cached_tail_) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (head == cached_tail_) {
                return false;
            }
        }
        out = std::move(buffer_[head & kMask]);
        head_.store(head + 1, std::memory_order_release);
        return true;
    }

    [[nodiscard]] std::size_t size_approx() const noexcept {
        const std::size_t tail = tail_.load(std::memory_order_acquire);
        const std::size_t head = head_.load(std::memory_order_acquire);
        return tail - head;
    }

    [[nodiscard]] static constexpr std::size_t capacity() noexcept { return Capacity; }

private:
    template <typename U>
    bool emplace_impl(U&& value) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail - cached_head_ == Capacity) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (tail - cached_head_ == Capacity) {
                return false;
            }
        }
        buffer_[tail & kMask] = std::forward<U>(value);
        tail_.store(tail + 1, std::memory_order_release);
        return true;
    }

    static constexpr std::size_t kMask = Capacity - 1;

    alignas(kQueueCacheLine) std::atomic<std::size_t> tail_{0};
    std::size_t cached_head_{0};

    alignas(kQueueCacheLine) std::atomic<std::size_t> head_{0};
    std::size_t cached_tail_{0};

    alignas(kQueueCacheLine) std::array<T, Capacity> buffer_{};
};

// Bounded Lock-Free Multi-Producer Multi-Consumer (MPMC) ring buffer
// based on Dmitry Vyukov's per-slot sequence protocol with 64-byte padding.
template <typename T>
class MPMCQueue {
public:
    explicit MPMCQueue(std::size_t capacity) : capacity_(capacity), mask_(capacity - 1) {
        if (capacity < 2 || (capacity & (capacity - 1)) != 0) {
            throw std::invalid_argument("MPMCQueue capacity must be a power of two >= 2");
        }
        slots_ = std::make_unique<Slot[]>(capacity_);
        for (std::size_t i = 0; i < capacity_; ++i) {
            slots_[i].sequence.store(i, std::memory_order_relaxed);
        }
    }

    MPMCQueue(const MPMCQueue&) = delete;
    MPMCQueue& operator=(const MPMCQueue&) = delete;

    bool try_push(const T& value) { return push_impl(value); }
    bool try_push(T&& value) { return push_impl(std::move(value)); }

    bool try_pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
        Slot* slot = nullptr;
        std::size_t pos = dequeue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            slot = &slots_[pos & mask_];
            const std::size_t seq = slot->sequence.load(std::memory_order_acquire);
            const auto diff = static_cast<std::ptrdiff_t>(seq) - static_cast<std::ptrdiff_t>(pos + 1);
            if (diff == 0) {
                if (dequeue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false;  // Empty.
            } else {
                pos = dequeue_pos_.load(std::memory_order_relaxed);
            }
        }
        out = std::move(slot->data);
        slot->sequence.store(pos + mask_ + 1, std::memory_order_release);
        return true;
    }

    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

    [[nodiscard]] std::size_t size_approx() const noexcept {
        const std::size_t enq = enqueue_pos_.load(std::memory_order_acquire);
        const std::size_t deq = dequeue_pos_.load(std::memory_order_acquire);
        return (enq >= deq) ? (enq - deq) : 0;
    }

private:
    struct alignas(kQueueCacheLine) Slot {
        std::atomic<std::size_t> sequence{0};
        T data{};
    };

    template <typename U>
    bool push_impl(U&& value) {
        Slot* slot = nullptr;
        std::size_t pos = enqueue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            slot = &slots_[pos & mask_];
            const std::size_t seq = slot->sequence.load(std::memory_order_acquire);
            const auto diff = static_cast<std::ptrdiff_t>(seq) - static_cast<std::ptrdiff_t>(pos);
            if (diff == 0) {
                if (enqueue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false;  // Full.
            } else {
                pos = enqueue_pos_.load(std::memory_order_relaxed);
            }
        }
        slot->data = std::forward<U>(value);
        slot->sequence.store(pos + 1, std::memory_order_release);
        return true;
    }

    std::size_t capacity_;
    std::size_t mask_;
    std::unique_ptr<Slot[]> slots_;

    alignas(kQueueCacheLine) std::atomic<std::size_t> enqueue_pos_{0};
    alignas(kQueueCacheLine) std::atomic<std::size_t> dequeue_pos_{0};
};

}  // namespace infer
