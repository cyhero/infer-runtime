#pragma once

#include "infer/memory_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace infer {

enum class PrefixCacheMode {
    Hash,   // Legacy block-chained content-hashed prefix index (v0.1..v0.3)
    Radix,  // SGLang-style RadixAttention compressed token-sequence radix tree (default)
};

struct KVCacheConfig {
    std::size_t num_blocks = 256;
    std::size_t block_size_tokens = 16;
    std::size_t num_layers = 4;
    std::size_t num_kv_heads = 4;
    std::size_t head_dim = 64;
    bool enable_prefix_caching = true;
    PrefixCacheMode prefix_cache_mode = PrefixCacheMode::Radix;
    // Optional prefix-hash transform used to deterministically force hash
    // collisions in adversarial tests (nullptr = identity). When non-null,
    // Hash mode is used automatically; lookups always compare full prefix
    // token content so collisions never alias blocks.
    std::uint64_t (*prefix_hash_hook)(std::uint64_t) = nullptr;
};

struct KVCacheStats {
    std::size_t total_blocks = 0;
    std::size_t active_blocks = 0;
    std::size_t cached_evictable_blocks = 0;
    std::size_t free_blocks = 0;
    std::size_t active_sequences = 0;
    std::uint64_t prefix_hit_blocks = 0;
    std::uint64_t prefix_miss_blocks = 0;
    std::uint64_t cow_copies = 0;
    std::uint64_t lru_evictions = 0;
    std::uint64_t prefix_hash_collisions = 0;  // hash matches rejected by content comparison
    std::size_t radix_nodes = 0;
    std::uint64_t radix_splits = 0;
    std::uint64_t radix_evicted_leaves = 0;
};

// Host-memory snapshot of a preempted sequence's KV blocks for vLLM-style SwapOut.
struct SwappedSequence {
    std::vector<std::int32_t> tokens;
    std::vector<float> kv_data;
    std::size_t num_blocks = 0;
};

// vLLM-style Paged KV-Cache Block Manager backed by a 64B-aligned SlabPool.
// Features:
//   - Logical-to-physical block tables per sequence
//   - SGLang-style RadixAttention compressed token-sequence RadixTree prefix cache
//     (with legacy Hash mode retained for A/B benchmarking and collision tests)
//   - Copy-on-Write (CoW) for forked/beam sequences
//   - Leaf-first LRU eviction of unreferenced cached prefix blocks under memory pressure
//   - Swap-out / swap-in to host buffer for preemption without recomputation
class PagedKVCache {
public:
    explicit PagedKVCache(const KVCacheConfig& cfg);

    PagedKVCache(const PagedKVCache&) = delete;
    PagedKVCache& operator=(const PagedKVCache&) = delete;

    // Allocates physical blocks for a sequence's prompt tokens.
    // Returns false if insufficient blocks remain even after LRU eviction.
    bool allocate_sequence(std::uint64_t seq_id, const std::vector<std::int32_t>& prompt_tokens);

    // Appends one decoded token to an existing sequence (triggers CoW if last block is shared).
    bool append_token(std::uint64_t seq_id, std::int32_t token_id);

    // Zero-copy fork of a sequence (shares all physical blocks via refcounting).
    bool fork_sequence(std::uint64_t src_seq_id, std::uint64_t dst_seq_id);

    // Releases a sequence's references; full cached blocks remain evictable in LRU order.
    bool free_sequence(std::uint64_t seq_id);

    // Copies a sequence's KV blocks into a host buffer and releases its physical blocks.
    bool swap_out_sequence(std::uint64_t seq_id, SwappedSequence& out);

    // Restores a previously swapped-out sequence into newly acquired physical blocks.
    bool swap_in_sequence(std::uint64_t seq_id, const SwappedSequence& in);

    // Writes K and V vectors (each of length head_dim) at a sequence's token position.
    bool write_kv(std::uint64_t seq_id,
                  std::size_t token_pos,
                  std::size_t layer,
                  std::size_t head,
                  const float* k_vec,
                  const float* v_vec);

    // Returns the number of leading prompt tokens whose full KV blocks are already populated
    // and safe to skip during prefill (always a multiple of block_size_tokens).
    [[nodiscard]] std::size_t ready_prefix_tokens(std::uint64_t seq_id) const;

    // Marks all full blocks covering [0, num_tokens_computed) as having valid KV entries.
    void mark_kv_ready(std::uint64_t seq_id, std::size_t num_tokens_computed);

    // Copies the sequence's physical block table and token length for lock-free attention reads.
    bool get_block_table(std::uint64_t seq_id,
                         std::vector<std::uint32_t>& out_blocks,
                         std::size_t& out_num_tokens) const;

    // Direct 64B-aligned tensor pointers for a physical block:
    // Layout per block: [layer][head][K(block_size * head_dim), V(block_size * head_dim)]
    [[nodiscard]] float* k_block_ptr(std::uint32_t phys_block,
                                     std::size_t layer,
                                     std::size_t head) const noexcept;
    [[nodiscard]] float* v_block_ptr(std::uint32_t phys_block,
                                     std::size_t layer,
                                     std::size_t head) const noexcept;

    [[nodiscard]] const KVCacheConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] std::size_t available_blocks() const noexcept;
    [[nodiscard]] KVCacheStats stats() const noexcept;

    static std::uint64_t hash_block(std::uint64_t parent_hash,
                                    const std::int32_t* tokens,
                                    std::size_t count) noexcept;

private:
    struct RadixBlockKey {
        std::vector<std::int32_t> tokens;
        bool operator==(const RadixBlockKey& other) const noexcept {
            return tokens == other.tokens;
        }
    };

    struct RadixBlockKeyHash {
        std::size_t operator()(const RadixBlockKey& k) const noexcept {
            return static_cast<std::size_t>(
                PagedKVCache::hash_block(0, k.tokens.data(), k.tokens.size()));
        }
    };

    struct RadixNode {
        RadixNode* parent = nullptr;
        std::vector<std::int32_t> tokens;     // length == blocks.size() * block_size_tokens
        std::vector<std::uint32_t> blocks;    // physical block IDs on this compressed edge
        std::unordered_map<RadixBlockKey, std::unique_ptr<RadixNode>, RadixBlockKeyHash> children;
        std::uint32_t lock_ref = 0;           // number of blocks in this node with ref_count > 0
        bool in_lru = false;
        std::list<RadixNode*>::iterator lru_it;
    };

    struct BlockMeta {
        std::uint32_t ref_count = 0;
        bool in_prefix_cache = false;
        std::uint64_t content_hash = 0;
        bool in_lru = false;
        std::vector<std::int32_t> prefix_tokens;
        std::list<std::uint32_t>::iterator lru_it;
        RadixNode* radix_node = nullptr;
        bool kv_ready = false;
    };

    struct SequenceState {
        std::vector<std::uint32_t> blocks;
        std::vector<std::int32_t> tokens;
        std::uint64_t last_full_block_hash = 0;
    };

    [[nodiscard]] bool use_radix_mode() const noexcept {
        return cfg_.enable_prefix_caching &&
               cfg_.prefix_cache_mode == PrefixCacheMode::Radix &&
               cfg_.prefix_hash_hook == nullptr;
    }

    std::uint32_t acquire_physical_block_locked();
    void release_physical_block_locked(std::uint32_t phys_id);
    void remove_from_lru_locked(std::uint32_t phys_id);
    void register_prefix_block_locked(std::uint32_t phys_id,
                                      std::uint64_t hash,
                                      const std::int32_t* prefix,
                                      std::size_t prefix_len);
    [[nodiscard]] std::uint64_t prefix_key(std::uint64_t hash) const noexcept;

    // RadixTree helpers (all called under mu_).
    void radix_remove_leaf_lru_locked(RadixNode* node);
    void radix_push_leaf_lru_locked(RadixNode* node, bool to_front);
    RadixNode* radix_split_node_locked(RadixNode* node, std::size_t split_block_idx);
    void radix_register_completed_block_locked(const SequenceState& seq, std::uint32_t phys_id);

    std::size_t kv_floats_per_head_block() const noexcept {
        return cfg_.block_size_tokens * cfg_.head_dim;
    }

    KVCacheConfig cfg_;
    std::size_t floats_per_block_;
    AlignedSlabPool pool_;

    mutable std::mutex mu_;
    std::vector<BlockMeta> meta_;
    std::unordered_map<std::uint64_t, SequenceState> sequences_;

    // Legacy Hash prefix-cache state.
    std::unordered_map<std::uint64_t, std::uint32_t> prefix_index_;
    std::list<std::uint32_t> lru_evictable_;  // front = MRU, back = LRU

    // RadixTree prefix-cache state.
    std::unique_ptr<RadixNode> radix_root_;
    std::list<RadixNode*> radix_lru_leaves_;  // front = MRU, back = LRU (evictable leaves only)
    std::size_t radix_node_count_ = 0;
    std::size_t radix_evictable_blocks_ = 0;
    std::uint64_t radix_splits_ = 0;
    std::uint64_t radix_evicted_leaves_ = 0;

    std::uint64_t prefix_hit_blocks_ = 0;
    std::uint64_t prefix_miss_blocks_ = 0;
    std::uint64_t cow_copies_ = 0;
    std::uint64_t lru_evictions_ = 0;
    std::uint64_t prefix_hash_collisions_ = 0;
};

}  // namespace infer
