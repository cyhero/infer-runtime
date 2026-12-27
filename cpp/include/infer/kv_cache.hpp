#pragma once

#include "infer/memory_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace infer {

struct KVCacheConfig {
    std::size_t num_blocks = 256;
    std::size_t block_size_tokens = 16;
    std::size_t num_layers = 4;
    std::size_t num_kv_heads = 4;
    std::size_t head_dim = 64;
    bool enable_prefix_caching = true;
    // Optional prefix-hash transform used to deterministically force hash
    // collisions in adversarial tests (nullptr = identity). Lookups always
    // compare the full prefix token content, so collisions never alias blocks.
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
};

// vLLM-style Paged KV-Cache Block Manager backed by a 64B-aligned SlabPool.
// Features:
//   - Logical-to-physical block tables per sequence
//   - Content-hashed Prefix Caching (shared prompt blocks with refcounting)
//   - Copy-on-Write (CoW) for forked/beam sequences
//   - LRU eviction of unreferenced cached prefix blocks under memory pressure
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

    // Releases a sequence's references; full hashed blocks move into the LRU prefix cache.
    bool free_sequence(std::uint64_t seq_id);

    // Writes K and V vectors (each of length head_dim) at a sequence's token position.
    bool write_kv(std::uint64_t seq_id,
                  std::size_t token_pos,
                  std::size_t layer,
                  std::size_t head,
                  const float* k_vec,
                  const float* v_vec);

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
    struct BlockMeta {
        std::uint32_t ref_count = 0;
        bool in_prefix_cache = false;
        std::uint64_t content_hash = 0;
        bool in_lru = false;
        // Full token prefix covered by this cached block (content verification).
        std::vector<std::int32_t> prefix_tokens;
        std::list<std::uint32_t>::iterator lru_it;
    };

    struct SequenceState {
        std::vector<std::uint32_t> blocks;
        std::vector<std::int32_t> tokens;
        std::uint64_t last_full_block_hash = 0;
    };

    std::uint32_t acquire_physical_block_locked();
    void release_physical_block_locked(std::uint32_t phys_id);
    void remove_from_lru_locked(std::uint32_t phys_id);
    void register_prefix_block_locked(std::uint32_t phys_id,
                                      std::uint64_t hash,
                                      const std::int32_t* prefix,
                                      std::size_t prefix_len);
    [[nodiscard]] std::uint64_t prefix_key(std::uint64_t hash) const noexcept;
    std::size_t kv_floats_per_head_block() const noexcept {
        return cfg_.block_size_tokens * cfg_.head_dim;
    }

    KVCacheConfig cfg_;
    std::size_t floats_per_block_;
    AlignedSlabPool pool_;

    mutable std::mutex mu_;
    std::vector<BlockMeta> meta_;
    std::unordered_map<std::uint64_t, SequenceState> sequences_;
    std::unordered_map<std::uint64_t, std::uint32_t> prefix_index_;
    std::list<std::uint32_t> lru_evictable_;  // front = MRU, back = LRU

    std::uint64_t prefix_hit_blocks_ = 0;
    std::uint64_t prefix_miss_blocks_ = 0;
    std::uint64_t cow_copies_ = 0;
    std::uint64_t lru_evictions_ = 0;
    std::uint64_t prefix_hash_collisions_ = 0;
};

}  // namespace infer
