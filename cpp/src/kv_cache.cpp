#include "infer/kv_cache.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace infer {

namespace {
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
}  // namespace

std::uint64_t PagedKVCache::hash_block(std::uint64_t parent_hash,
                                       const std::int32_t* tokens,
                                       std::size_t count) noexcept {
    std::uint64_t h = parent_hash == 0 ? kFnvOffset : parent_hash;
    for (std::size_t i = 0; i < count; ++i) {
        const auto v = static_cast<std::uint64_t>(static_cast<std::uint32_t>(tokens[i]));
        h ^= v;
        h *= kFnvPrime;
        h ^= (h >> 33);
    }
    return h == 0 ? 1ULL : h;
}

PagedKVCache::PagedKVCache(const KVCacheConfig& cfg)
    : cfg_(cfg),
      floats_per_block_(cfg.num_layers * cfg.num_kv_heads * 2 * cfg.block_size_tokens * cfg.head_dim),
      pool_(cfg.num_blocks, floats_per_block_ * sizeof(float), kCacheLineSize),
      meta_(cfg.num_blocks) {
    if (cfg_.num_blocks == 0 || cfg_.block_size_tokens == 0 || cfg_.num_layers == 0 ||
        cfg_.num_kv_heads == 0 || cfg_.head_dim == 0) {
        throw std::invalid_argument("PagedKVCache config dimensions must be non-zero");
    }
    // Detect overflow of the per-block element count (the pool checks bytes).
    std::size_t prod = 1;
    for (std::size_t f : {cfg_.num_layers, cfg_.num_kv_heads, std::size_t{2}, cfg_.block_size_tokens,
                          cfg_.head_dim}) {
        if (f != 0 && prod > std::numeric_limits<std::size_t>::max() / f) {
            throw std::invalid_argument("PagedKVCache block size overflows size_t");
        }
        prod *= f;
    }
    if (prod != floats_per_block_ && floats_per_block_ != prod) {
        throw std::invalid_argument("PagedKVCache block size overflows size_t");
    }
}

std::uint64_t PagedKVCache::prefix_key(std::uint64_t hash) const noexcept {
    return cfg_.prefix_hash_hook ? cfg_.prefix_hash_hook(hash) : hash;
}

void PagedKVCache::remove_from_lru_locked(std::uint32_t phys_id) {
    auto& m = meta_[phys_id];
    if (m.in_lru) {
        lru_evictable_.erase(m.lru_it);
        m.in_lru = false;
    }
}

std::uint32_t PagedKVCache::acquire_physical_block_locked() {
    std::uint32_t idx = pool_.allocate_index();
    if (idx != AlignedSlabPool::kInvalidBlock) {
        meta_[idx].ref_count = 1;
        meta_[idx].in_prefix_cache = false;
        meta_[idx].content_hash = 0;
        meta_[idx].in_lru = false;
        return idx;
    }
    // Under pressure: evict least-recently-used unreferenced prefix-cached block.
    if (lru_evictable_.empty()) {
        return AlignedSlabPool::kInvalidBlock;
    }
    idx = lru_evictable_.back();
    lru_evictable_.pop_back();
    auto& m = meta_[idx];
    m.in_lru = false;
    if (m.in_prefix_cache) {
        prefix_index_.erase(m.content_hash);
        m.in_prefix_cache = false;
        m.content_hash = 0;
    }
    m.ref_count = 1;
    ++lru_evictions_;
    return idx;
}

void PagedKVCache::register_prefix_block_locked(std::uint32_t phys_id,
                                               std::uint64_t hash,
                                               const std::int32_t* prefix,
                                               std::size_t prefix_len) {
    if (!cfg_.enable_prefix_caching) {
        return;
    }
    const std::uint64_t key = prefix_key(hash);
    auto it = prefix_index_.find(key);
    if (it == prefix_index_.end()) {
        prefix_index_.emplace(key, phys_id);
        meta_[phys_id].in_prefix_cache = true;
        meta_[phys_id].content_hash = key;
        meta_[phys_id].prefix_tokens.assign(prefix, prefix + prefix_len);
        return;
    }
    if (it->second == phys_id) {
        return;
    }
    // Hash collision with different content: keep the incumbent cached block and
    // leave this one uncached (it is freed normally when unreferenced).
}

void PagedKVCache::release_physical_block_locked(std::uint32_t phys_id) {
    auto& m = meta_[phys_id];
    if (m.ref_count == 0) {
        return;
    }
    --m.ref_count;
    if (m.ref_count == 0) {
        if (cfg_.enable_prefix_caching && m.in_prefix_cache) {
            // Keep in LRU prefix cache for future prompt hits.
            lru_evictable_.push_front(phys_id);
            m.lru_it = lru_evictable_.begin();
            m.in_lru = true;
        } else {
            pool_.deallocate_index(phys_id);
        }
    }
}

bool PagedKVCache::allocate_sequence(std::uint64_t seq_id,
                                     const std::vector<std::int32_t>& prompt_tokens) {
    std::lock_guard<std::mutex> lock(mu_);
    if (sequences_.find(seq_id) != sequences_.end()) {
        return false;
    }

    const std::size_t bs = cfg_.block_size_tokens;
    const std::size_t num_tokens = prompt_tokens.size();
    const std::size_t num_logical = (num_tokens == 0) ? 1 : ((num_tokens + bs - 1) / bs);

    SequenceState seq;
    seq.tokens = prompt_tokens;
    seq.blocks.reserve(num_logical);

    std::uint64_t parent_hash = 0;
    for (std::size_t b = 0; b < num_logical; ++b) {
        const std::size_t start = b * bs;
        const std::size_t count = (start < num_tokens) ? std::min(bs, num_tokens - start) : 0;
        const bool is_full = (count == bs);

        if (cfg_.enable_prefix_caching && is_full) {
            const std::uint64_t h = hash_block(parent_hash, prompt_tokens.data() + start, bs);
            auto it = prefix_index_.find(prefix_key(h));
            if (it != prefix_index_.end()) {
                const std::uint32_t cand = it->second;
                const auto& pm = meta_[cand].prefix_tokens;
                const bool content_match =
                    pm.size() == start + bs &&
                    std::equal(pm.begin(), pm.end(), prompt_tokens.begin());
                if (!content_match) {
                    // Same hash bucket but different tokens: not a hit.
                    it = prefix_index_.end();
                    ++prefix_hash_collisions_;
                }
            }
            if (it != prefix_index_.end()) {
                const std::uint32_t phys_id = it->second;
                remove_from_lru_locked(phys_id);
                ++meta_[phys_id].ref_count;
                seq.blocks.push_back(phys_id);
                ++prefix_hit_blocks_;
                parent_hash = h;
                seq.last_full_block_hash = h;
                continue;
            }
            ++prefix_miss_blocks_;
            const std::uint32_t phys_id = acquire_physical_block_locked();
            if (phys_id == AlignedSlabPool::kInvalidBlock) {
                for (std::uint32_t allocated : seq.blocks) {
                    release_physical_block_locked(allocated);
                }
                return false;
            }
            register_prefix_block_locked(phys_id, h, prompt_tokens.data(), start + bs);
            seq.blocks.push_back(phys_id);
            parent_hash = h;
            seq.last_full_block_hash = h;
        } else {
            const std::uint32_t phys_id = acquire_physical_block_locked();
            if (phys_id == AlignedSlabPool::kInvalidBlock) {
                for (std::uint32_t allocated : seq.blocks) {
                    release_physical_block_locked(allocated);
                }
                return false;
            }
            seq.blocks.push_back(phys_id);
        }
    }

    sequences_.emplace(seq_id, std::move(seq));
    return true;
}

bool PagedKVCache::append_token(std::uint64_t seq_id, std::int32_t token_id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
        return false;
    }
    auto& seq = it->second;
    const std::size_t bs = cfg_.block_size_tokens;
    const std::size_t pos = seq.tokens.size();
    const std::size_t offset_in_block = pos % bs;

    if (pos > 0 && offset_in_block == 0) {
        // Need a brand-new logical block.
        const std::uint32_t new_phys = acquire_physical_block_locked();
        if (new_phys == AlignedSlabPool::kInvalidBlock) {
            return false;
        }
        seq.blocks.push_back(new_phys);
    } else if (!seq.blocks.empty()) {
        // Writing into the last block: trigger Copy-on-Write if shared!
        const std::uint32_t cur_phys = seq.blocks.back();
        if (meta_[cur_phys].ref_count > 1) {
            const std::uint32_t copy_phys = acquire_physical_block_locked();
            if (copy_phys == AlignedSlabPool::kInvalidBlock) {
                return false;
            }
            std::memcpy(pool_.block_ptr(copy_phys),
                        pool_.block_ptr(cur_phys),
                        floats_per_block_ * sizeof(float));
            release_physical_block_locked(cur_phys);
            seq.blocks.back() = copy_phys;
            ++cow_copies_;
        }
    }

    seq.tokens.push_back(token_id);

    // If this token just completed a full block, register it in the prefix cache.
    if (cfg_.enable_prefix_caching && (seq.tokens.size() % bs == 0)) {
        const std::size_t block_start = seq.tokens.size() - bs;
        const std::uint64_t h =
            hash_block(seq.last_full_block_hash, seq.tokens.data() + block_start, bs);
        register_prefix_block_locked(seq.blocks.back(), h, seq.tokens.data(), seq.tokens.size());
        seq.last_full_block_hash = h;
    }
    return true;
}

bool PagedKVCache::fork_sequence(std::uint64_t src_seq_id, std::uint64_t dst_seq_id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto src_it = sequences_.find(src_seq_id);
    if (src_it == sequences_.end() || sequences_.find(dst_seq_id) != sequences_.end()) {
        return false;
    }
    SequenceState copy = src_it->second;
    for (std::uint32_t phys_id : copy.blocks) {
        remove_from_lru_locked(phys_id);
        ++meta_[phys_id].ref_count;
    }
    sequences_.emplace(dst_seq_id, std::move(copy));
    return true;
}

bool PagedKVCache::free_sequence(std::uint64_t seq_id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
        return false;
    }
    for (std::uint32_t phys_id : it->second.blocks) {
        release_physical_block_locked(phys_id);
    }
    sequences_.erase(it);
    return true;
}

bool PagedKVCache::write_kv(std::uint64_t seq_id,
                            std::size_t token_pos,
                            std::size_t layer,
                            std::size_t head,
                            const float* k_vec,
                            const float* v_vec) {
    if (layer >= cfg_.num_layers || head >= cfg_.num_kv_heads || k_vec == nullptr || v_vec == nullptr) {
        return false;
    }
    // Hold the lock across the copy: releasing it earlier would let another
    // thread free the sequence and recycle the physical block before the write.
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end() || token_pos >= it->second.tokens.size()) {
        return false;
    }
    const std::size_t logical_idx = token_pos / cfg_.block_size_tokens;
    if (logical_idx >= it->second.blocks.size()) {
        return false;
    }
    std::uint32_t phys_id = it->second.blocks[logical_idx];
    // Copy-on-write safety if writing into a shared block.
    if (meta_[phys_id].ref_count > 1) {
        const std::uint32_t copy_phys = acquire_physical_block_locked();
        if (copy_phys == AlignedSlabPool::kInvalidBlock) {
            return false;
        }
        std::memcpy(pool_.block_ptr(copy_phys),
                    pool_.block_ptr(phys_id),
                    floats_per_block_ * sizeof(float));
        release_physical_block_locked(phys_id);
        it->second.blocks[logical_idx] = copy_phys;
        phys_id = copy_phys;
        ++cow_copies_;
    }
    const std::size_t slot = token_pos % cfg_.block_size_tokens;
    float* k_dst = k_block_ptr(phys_id, layer, head) + slot * cfg_.head_dim;
    float* v_dst = v_block_ptr(phys_id, layer, head) + slot * cfg_.head_dim;
    std::memcpy(k_dst, k_vec, cfg_.head_dim * sizeof(float));
    std::memcpy(v_dst, v_vec, cfg_.head_dim * sizeof(float));
    return true;
}

bool PagedKVCache::get_block_table(std::uint64_t seq_id,
                                   std::vector<std::uint32_t>& out_blocks,
                                   std::size_t& out_num_tokens) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
        return false;
    }
    out_blocks = it->second.blocks;
    out_num_tokens = it->second.tokens.size();
    return true;
}

float* PagedKVCache::k_block_ptr(std::uint32_t phys_block,
                                 std::size_t layer,
                                 std::size_t head) const noexcept {
    auto* base = static_cast<float*>(pool_.block_ptr(phys_block));
    const std::size_t per_head = kv_floats_per_head_block();
    const std::size_t head_slot = layer * cfg_.num_kv_heads + head;
    return base + head_slot * (2 * per_head);
}

float* PagedKVCache::v_block_ptr(std::uint32_t phys_block,
                                 std::size_t layer,
                                 std::size_t head) const noexcept {
    return k_block_ptr(phys_block, layer, head) + kv_floats_per_head_block();
}

std::size_t PagedKVCache::available_blocks() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return pool_.stats().free_blocks + lru_evictable_.size();
}

KVCacheStats PagedKVCache::stats() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    const auto ps = pool_.stats();
    KVCacheStats s;
    s.total_blocks = cfg_.num_blocks;
    s.cached_evictable_blocks = lru_evictable_.size();
    s.free_blocks = ps.free_blocks;
    s.active_blocks = (ps.used_blocks >= s.cached_evictable_blocks)
                          ? (ps.used_blocks - s.cached_evictable_blocks)
                          : 0;
    s.active_sequences = sequences_.size();
    s.prefix_hit_blocks = prefix_hit_blocks_;
    s.prefix_miss_blocks = prefix_miss_blocks_;
    s.cow_copies = cow_copies_;
    s.lru_evictions = lru_evictions_;
    s.prefix_hash_collisions = prefix_hash_collisions_;
    return s;
}

}  // namespace infer
