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
      meta_(cfg.num_blocks),
      radix_root_(std::make_unique<RadixNode>()) {
    if (cfg_.num_blocks == 0 || cfg_.block_size_tokens == 0 || cfg_.num_layers == 0 ||
        cfg_.num_kv_heads == 0 || cfg_.head_dim == 0) {
        throw std::invalid_argument("PagedKVCache config dimensions must be non-zero");
    }
    std::size_t prod = 1;
    for (std::size_t f : {cfg_.num_layers, cfg_.num_kv_heads, std::size_t{2}, cfg_.block_size_tokens,
                          cfg_.head_dim}) {
        if (f != 0 && prod > std::numeric_limits<std::size_t>::max() / f) {
            throw std::invalid_argument("PagedKVCache block size overflows size_t");
        }
        prod *= f;
    }
    if (prod != floats_per_block_) {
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

void PagedKVCache::radix_remove_leaf_lru_locked(RadixNode* node) {
    if (node != nullptr && node->in_lru) {
        radix_lru_leaves_.erase(node->lru_it);
        node->in_lru = false;
    }
}

void PagedKVCache::radix_push_leaf_lru_locked(RadixNode* node, bool to_front) {
    if (node == nullptr || node == radix_root_.get() || node->in_lru) {
        return;
    }
    if (to_front) {
        radix_lru_leaves_.push_front(node);
        node->lru_it = radix_lru_leaves_.begin();
    } else {
        radix_lru_leaves_.push_back(node);
        node->lru_it = std::prev(radix_lru_leaves_.end());
    }
    node->in_lru = true;
}

PagedKVCache::RadixNode* PagedKVCache::radix_split_node_locked(RadixNode* node,
                                                               std::size_t split_block_idx) {
    const std::size_t bs = cfg_.block_size_tokens;
    radix_remove_leaf_lru_locked(node);

    auto tail = std::make_unique<RadixNode>();
    tail->parent = node;
    tail->blocks.assign(node->blocks.begin() + static_cast<std::ptrdiff_t>(split_block_idx),
                        node->blocks.end());
    tail->tokens.assign(node->tokens.begin() + static_cast<std::ptrdiff_t>(split_block_idx * bs),
                        node->tokens.end());
    tail->children = std::move(node->children);
    node->children.clear();
    for (auto& [k, gc] : tail->children) {
        gc->parent = tail.get();
    }

    node->blocks.resize(split_block_idx);
    node->tokens.resize(split_block_idx * bs);

    node->lock_ref = 0;
    for (std::uint32_t p : node->blocks) {
        meta_[p].radix_node = node;
        if (meta_[p].ref_count > 0) {
            ++node->lock_ref;
        }
    }

    tail->lock_ref = 0;
    for (std::uint32_t p : tail->blocks) {
        meta_[p].radix_node = tail.get();
        if (meta_[p].ref_count > 0) {
            ++tail->lock_ref;
        }
    }

    RadixBlockKey tail_key;
    tail_key.tokens.assign(tail->tokens.begin(), tail->tokens.begin() + static_cast<std::ptrdiff_t>(bs));
    RadixNode* tail_ptr = tail.get();
    node->children.emplace(std::move(tail_key), std::move(tail));

    if (tail_ptr->children.empty() && tail_ptr->lock_ref == 0) {
        radix_push_leaf_lru_locked(tail_ptr, false);
    }

    ++radix_node_count_;
    ++radix_splits_;
    return node;
}

std::uint32_t PagedKVCache::acquire_physical_block_locked() {
    std::uint32_t idx = pool_.allocate_index();
    if (idx != AlignedSlabPool::kInvalidBlock) {
        meta_[idx].ref_count = 1;
        meta_[idx].in_prefix_cache = false;
        meta_[idx].content_hash = 0;
        meta_[idx].in_lru = false;
        meta_[idx].radix_node = nullptr;
        meta_[idx].kv_ready = false;
        return idx;
    }

    // Under pressure: evict least-recently-used unreferenced cached block.
    if (use_radix_mode()) {
        if (radix_lru_leaves_.empty()) {
            return AlignedSlabPool::kInvalidBlock;
        }
        RadixNode* leaf = radix_lru_leaves_.back();
        idx = leaf->blocks.back();
        leaf->blocks.pop_back();
        leaf->tokens.resize(leaf->blocks.size() * cfg_.block_size_tokens);

        auto& m = meta_[idx];
        m.radix_node = nullptr;
        m.in_prefix_cache = false;
        m.content_hash = 0;
        m.in_lru = false;
        m.kv_ready = false;
        m.ref_count = 1;

        if (radix_evictable_blocks_ > 0) {
            --radix_evictable_blocks_;
        }
        ++lru_evictions_;

        if (leaf->blocks.empty()) {
            radix_remove_leaf_lru_locked(leaf);
            RadixNode* parent = leaf->parent;
            if (parent != nullptr) {
                for (auto it = parent->children.begin(); it != parent->children.end(); ++it) {
                    if (it->second.get() == leaf) {
                        parent->children.erase(it);
                        break;
                    }
                }
                if (radix_node_count_ > 0) {
                    --radix_node_count_;
                }
                ++radix_evicted_leaves_;
                if (parent != radix_root_.get() && parent->children.empty() && parent->lock_ref == 0) {
                    radix_push_leaf_lru_locked(parent, false);
                }
            }
        }
        return idx;
    }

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
    m.radix_node = nullptr;
    m.kv_ready = false;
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
}

void PagedKVCache::radix_register_completed_block_locked(const SequenceState& seq,
                                                         std::uint32_t phys_id) {
    const std::size_t bs = cfg_.block_size_tokens;
    const std::size_t num_full = seq.tokens.size() / bs;
    if (num_full == 0 || meta_[phys_id].radix_node != nullptr) {
        return;
    }

    RadixNode* cur = radix_root_.get();
    std::size_t b = 0;
    while (b + 1 < num_full) {
        RadixBlockKey key;
        key.tokens.assign(seq.tokens.begin() + static_cast<std::ptrdiff_t>(b * bs),
                          seq.tokens.begin() + static_cast<std::ptrdiff_t>((b + 1) * bs));
        auto it = cur->children.find(key);
        if (it == cur->children.end()) {
            return;
        }
        RadixNode* child = it->second.get();
        std::size_t matched = 0;
        while (matched < child->blocks.size() && (b + matched + 1) < num_full) {
            const std::int32_t* node_toks = child->tokens.data() + matched * bs;
            const std::int32_t* seq_toks = seq.tokens.data() + (b + matched) * bs;
            if (!std::equal(node_toks, node_toks + bs, seq_toks)) {
                break;
            }
            ++matched;
        }
        if (matched == 0) {
            return;
        }
        if (matched < child->blocks.size()) {
            if (b + matched + 1 < num_full) {
                return;
            }
            radix_split_node_locked(child, matched);
        }
        b += matched;
        cur = child;
    }

    RadixBlockKey last_key;
    last_key.tokens.assign(seq.tokens.begin() + static_cast<std::ptrdiff_t>(b * bs),
                           seq.tokens.begin() + static_cast<std::ptrdiff_t>((b + 1) * bs));
    if (cur->children.find(last_key) != cur->children.end()) {
        return;
    }

    radix_remove_leaf_lru_locked(cur);
    auto leaf = std::make_unique<RadixNode>();
    leaf->parent = cur;
    leaf->tokens = last_key.tokens;
    leaf->blocks.push_back(phys_id);
    leaf->lock_ref = (meta_[phys_id].ref_count > 0) ? 1U : 0U;

    meta_[phys_id].radix_node = leaf.get();
    meta_[phys_id].in_prefix_cache = true;
    cur->children.emplace(std::move(last_key), std::move(leaf));
    ++radix_node_count_;
}

void PagedKVCache::release_physical_block_locked(std::uint32_t phys_id) {
    auto& m = meta_[phys_id];
    if (m.ref_count == 0) {
        return;
    }
    --m.ref_count;
    if (m.ref_count == 0) {
        if (m.radix_node != nullptr) {
            RadixNode* node = m.radix_node;
            if (node->lock_ref > 0) {
                --node->lock_ref;
            }
            ++radix_evictable_blocks_;
            if (node->lock_ref == 0 && node->children.empty() && node != radix_root_.get()) {
                radix_push_leaf_lru_locked(node, true);
            }
        } else if (cfg_.enable_prefix_caching && m.in_prefix_cache) {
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
    const std::size_t num_full = num_tokens / bs;
    const bool has_partial = (num_tokens == 0) || (num_tokens % bs != 0);

    SequenceState seq;
    seq.tokens = prompt_tokens;
    seq.blocks.reserve(num_logical);

    if (use_radix_mode()) {
        RadixNode* cur = radix_root_.get();
        std::size_t b = 0;
        while (b < num_full) {
            RadixBlockKey key;
            key.tokens.assign(prompt_tokens.begin() + static_cast<std::ptrdiff_t>(b * bs),
                              prompt_tokens.begin() + static_cast<std::ptrdiff_t>((b + 1) * bs));
            auto it = cur->children.find(key);
            if (it == cur->children.end()) {
                break;
            }
            RadixNode* child = it->second.get();
            std::size_t matched = 0;
            while (matched < child->blocks.size() && (b + matched) < num_full) {
                const std::int32_t* node_toks = child->tokens.data() + matched * bs;
                const std::int32_t* seq_toks = prompt_tokens.data() + (b + matched) * bs;
                if (!std::equal(node_toks, node_toks + bs, seq_toks)) {
                    break;
                }
                ++matched;
            }
            if (matched == 0) {
                break;
            }

            for (std::size_t j = 0; j < matched; ++j) {
                const std::uint32_t phys_id = child->blocks[j];
                auto& m = meta_[phys_id];
                if (m.ref_count == 0) {
                    ++child->lock_ref;
                    if (radix_evictable_blocks_ > 0) {
                        --radix_evictable_blocks_;
                    }
                    radix_remove_leaf_lru_locked(child);
                }
                ++m.ref_count;
                seq.blocks.push_back(phys_id);
                ++prefix_hit_blocks_;
            }

            b += matched;
            if (matched < child->blocks.size()) {
                radix_split_node_locked(child, matched);
                cur = child;
                break;
            }
            cur = child;
        }

        // Allocate remaining missed full blocks and insert as one compressed RadixNode under cur.
        if (b < num_full) {
            const std::size_t rem_full = num_full - b;
            std::vector<std::uint32_t> new_blocks;
            new_blocks.reserve(rem_full);
            for (std::size_t i = 0; i < rem_full; ++i) {
                ++prefix_miss_blocks_;
                const std::uint32_t phys_id = acquire_physical_block_locked();
                if (phys_id == AlignedSlabPool::kInvalidBlock) {
                    for (std::uint32_t nb : new_blocks) {
                        release_physical_block_locked(nb);
                    }
                    for (std::uint32_t allocated : seq.blocks) {
                        release_physical_block_locked(allocated);
                    }
                    return false;
                }
                new_blocks.push_back(phys_id);
            }

            radix_remove_leaf_lru_locked(cur);
            auto leaf = std::make_unique<RadixNode>();
            leaf->parent = cur;
            leaf->tokens.assign(prompt_tokens.begin() + static_cast<std::ptrdiff_t>(b * bs),
                                prompt_tokens.begin() + static_cast<std::ptrdiff_t>(num_full * bs));
            leaf->blocks = new_blocks;
            leaf->lock_ref = static_cast<std::uint32_t>(new_blocks.size());

            for (std::uint32_t phys_id : new_blocks) {
                meta_[phys_id].radix_node = leaf.get();
                meta_[phys_id].in_prefix_cache = true;
                seq.blocks.push_back(phys_id);
            }

            RadixBlockKey first_key;
            first_key.tokens.assign(leaf->tokens.begin(),
                                    leaf->tokens.begin() + static_cast<std::ptrdiff_t>(bs));
            cur->children.emplace(std::move(first_key), std::move(leaf));
            ++radix_node_count_;
        }

        if (has_partial) {
            const std::uint32_t phys_id = acquire_physical_block_locked();
            if (phys_id == AlignedSlabPool::kInvalidBlock) {
                for (std::uint32_t allocated : seq.blocks) {
                    release_physical_block_locked(allocated);
                }
                return false;
            }
            seq.blocks.push_back(phys_id);
        }

        sequences_.emplace(seq_id, std::move(seq));
        return true;
    }

    // Legacy Hash prefix-cache mode (or prefix caching disabled).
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
        const std::uint32_t new_phys = acquire_physical_block_locked();
        if (new_phys == AlignedSlabPool::kInvalidBlock) {
            return false;
        }
        seq.blocks.push_back(new_phys);
    } else if (!seq.blocks.empty()) {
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

    if (cfg_.enable_prefix_caching && (seq.tokens.size() % bs == 0)) {
        if (use_radix_mode()) {
            radix_register_completed_block_locked(seq, seq.blocks.back());
        } else {
            const std::size_t block_start = seq.tokens.size() - bs;
            const std::uint64_t h =
                hash_block(seq.last_full_block_hash, seq.tokens.data() + block_start, bs);
            register_prefix_block_locked(seq.blocks.back(), h, seq.tokens.data(), seq.tokens.size());
            seq.last_full_block_hash = h;
        }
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

bool PagedKVCache::swap_out_sequence(std::uint64_t seq_id, SwappedSequence& out) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
        return false;
    }
    const auto& seq = it->second;
    out.tokens = seq.tokens;
    out.num_blocks = seq.blocks.size();
    out.kv_data.resize(out.num_blocks * floats_per_block_);
    for (std::size_t i = 0; i < out.num_blocks; ++i) {
        std::memcpy(out.kv_data.data() + i * floats_per_block_,
                    pool_.block_ptr(seq.blocks[i]),
                    floats_per_block_ * sizeof(float));
    }
    for (std::uint32_t phys_id : seq.blocks) {
        release_physical_block_locked(phys_id);
    }
    sequences_.erase(it);
    return true;
}

bool PagedKVCache::swap_in_sequence(std::uint64_t seq_id, const SwappedSequence& in) {
    std::lock_guard<std::mutex> lock(mu_);
    if (sequences_.find(seq_id) != sequences_.end() || in.num_blocks == 0 ||
        in.kv_data.size() != in.num_blocks * floats_per_block_) {
        return false;
    }
    SequenceState seq;
    seq.tokens = in.tokens;
    seq.blocks.reserve(in.num_blocks);

    for (std::size_t i = 0; i < in.num_blocks; ++i) {
        const std::uint32_t phys_id = acquire_physical_block_locked();
        if (phys_id == AlignedSlabPool::kInvalidBlock) {
            for (std::uint32_t allocated : seq.blocks) {
                release_physical_block_locked(allocated);
            }
            return false;
        }
        std::memcpy(pool_.block_ptr(phys_id),
                    in.kv_data.data() + i * floats_per_block_,
                    floats_per_block_ * sizeof(float));
        if ((i + 1) * cfg_.block_size_tokens <= seq.tokens.size()) {
            meta_[phys_id].kv_ready = true;
        }
        seq.blocks.push_back(phys_id);
    }

    if (!use_radix_mode() && cfg_.enable_prefix_caching) {
        const std::size_t bs = cfg_.block_size_tokens;
        const std::size_t num_full = seq.tokens.size() / bs;
        std::uint64_t parent_hash = 0;
        for (std::size_t b = 0; b < num_full; ++b) {
            parent_hash = hash_block(parent_hash, seq.tokens.data() + b * bs, bs);
        }
        seq.last_full_block_hash = parent_hash;
    }

    sequences_.emplace(seq_id, std::move(seq));
    return true;
}

bool PagedKVCache::write_kv(std::uint64_t seq_id,
                            std::size_t token_pos,
                            std::size_t layer,
                            std::size_t head,
                            const float* k_vec,
                            const float* v_vec) {
    if (k_vec == nullptr || v_vec == nullptr || layer >= cfg_.num_layers ||
        head >= cfg_.num_kv_heads) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end() || token_pos >= it->second.tokens.size()) {
        return false;
    }
    const std::size_t logical_blk = token_pos / cfg_.block_size_tokens;
    const std::size_t slot = token_pos % cfg_.block_size_tokens;
    if (logical_blk >= it->second.blocks.size()) {
        return false;
    }
    const std::uint32_t phys_id = it->second.blocks[logical_blk];
    float* k_dst = k_block_ptr(phys_id, layer, head) + slot * cfg_.head_dim;
    float* v_dst = v_block_ptr(phys_id, layer, head) + slot * cfg_.head_dim;
    std::memcpy(k_dst, k_vec, cfg_.head_dim * sizeof(float));
    std::memcpy(v_dst, v_vec, cfg_.head_dim * sizeof(float));
    return true;
}

std::size_t PagedKVCache::ready_prefix_tokens(std::uint64_t seq_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
        return 0;
    }
    const auto& seq = it->second;
    const std::size_t bs = cfg_.block_size_tokens;
    const std::size_t num_full = seq.tokens.size() / bs;
    std::size_t ready_blocks = 0;
    for (std::size_t b = 0; b < num_full && b < seq.blocks.size(); ++b) {
        if (!meta_[seq.blocks[b]].kv_ready) {
            break;
        }
        ++ready_blocks;
    }
    return ready_blocks * bs;
}

void PagedKVCache::mark_kv_ready(std::uint64_t seq_id, std::size_t num_tokens_computed) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
        return;
    }
    const auto& seq = it->second;
    const std::size_t bs = cfg_.block_size_tokens;
    const std::size_t valid_tokens = std::min(num_tokens_computed, seq.tokens.size());
    const std::size_t num_full = valid_tokens / bs;
    for (std::size_t b = 0; b < num_full && b < seq.blocks.size(); ++b) {
        meta_[seq.blocks[b]].kv_ready = true;
    }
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
    const std::size_t evictable = use_radix_mode() ? radix_evictable_blocks_ : lru_evictable_.size();
    return pool_.stats().free_blocks + evictable;
}

KVCacheStats PagedKVCache::stats() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    const auto ps = pool_.stats();
    KVCacheStats s;
    s.total_blocks = cfg_.num_blocks;
    s.cached_evictable_blocks = use_radix_mode() ? radix_evictable_blocks_ : lru_evictable_.size();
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
    s.radix_nodes = radix_node_count_;
    s.radix_splits = radix_splits_;
    s.radix_evicted_leaves = radix_evicted_leaves_;
    return s;
}

}  // namespace infer
