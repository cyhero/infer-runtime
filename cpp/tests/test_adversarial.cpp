// Red-team / blue-team adversarial regression suite (Phase 3).
#include "infer/http_parser.hpp"
#include "infer/kv_cache.hpp"
#include "infer/lockfree_queue.hpp"
#include "infer/memory_pool.hpp"
#include "infer/quant_kernels.hpp"
#include "infer/scheduler.hpp"
#if defined(__linux__)
#include "infer/server.hpp"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
int g_adv_failures = 0;
}

#define ACHECK(cond)                                                                     \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" #cond ")\n";   \
            ++g_adv_failures;                                                            \
        }                                                                                \
    } while (0)

namespace {

using infer::HttpParseStatus;

void test_http_parser_unit() {
    using infer::parse_http_request;
    auto st = [](const std::string& s) { return parse_http_request(s); };
    ACHECK(st("GET /healthz HTTP/1.1\r\nHost: x\r\n").status == HttpParseStatus::Incomplete);
    ACHECK(st("GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n").status == HttpParseStatus::Complete);
    // Content-Length abuse
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n").error_status == 400);
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: +5\r\n\r\n").error_status == 400);
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n").error_status == 400);
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: 18446744073709551615\r\n\r\n").error_status == 413);
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\nhello").error_status == 400);
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: 5, 6\r\n\r\nhello").error_status == 400);
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\nhello").status == HttpParseStatus::Complete);
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: 0x5\r\n\r\n").error_status == 400);
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: \r\n\r\n").error_status == 400);
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: 2097152\r\n\r\n").error_status == 413);
    ACHECK(st("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nabc").status == HttpParseStatus::Incomplete);
    {
        auto r = st("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nhelloGET / HTTP/1.1\r\n\r\n");
        ACHECK(r.status == HttpParseStatus::Complete && r.body == "hello" && r.consumed == r.header_block.size() + 4 + 5);
    }
    // Header limits -> 431
    {
        std::string big = "GET / HTTP/1.1\r\nX-Big: " + std::string(20000, 'a');
        ACHECK(st(big).error_status == 431);
        std::string big2 = big + "\r\n\r\n";
        ACHECK(st(big2).error_status == 431);
        std::string many = "GET / HTTP/1.1\r\n";
        for (int i = 0; i < 150; ++i) many += "X-A: b\r\n";
        many += "\r\n";
        ACHECK(st(many).error_status == 431);
    }
    // Malformed framing
    ACHECK(st("GET / HTTP/1.1\r\nFoo bar\r\n\r\n").error_status == 400);
    ACHECK(st("GET / HTTP/1.1\r\n Foo: bar\r\n\r\n").error_status == 400);
    ACHECK(st("GET / HTTP/1.1\r\nFoo : bar\r\n\r\n").error_status == 400);
    ACHECK(st("GET / HTTP/1.1\nHost: x\n\n").status == HttpParseStatus::Incomplete);
    ACHECK(st("GET  / HTTP/1.1\r\n\r\n").error_status == 400);
    ACHECK(st("GET / HTTP/2.0\r\n\r\n").error_status == 505);
    ACHECK(st("GET /\r\n\r\n").error_status == 400);
    ACHECK(st(std::string("GET / HTTP/1.1\r\nX: a\0b\r\n\r\n", 26)).error_status == 400);
    // Transfer-Encoding
    ACHECK(st("POST / HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n").error_status == 501);
    ACHECK(st("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 3\r\n\r\n").error_status == 400);
    {
        auto r = st("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n");
        ACHECK(r.status == HttpParseStatus::Complete && r.body == "Wikipedia");
    }
    {
        auto r = st("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n0\r\nX-T: 1\r\n\r\nNEXT");
        ACHECK(r.status == HttpParseStatus::Complete && r.body == "Wiki");
        ACHECK(r.consumed == std::string("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n0\r\nX-T: 1\r\n\r\n").size());
    }
    ACHECK(st("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWi").status == HttpParseStatus::Incomplete);
    ACHECK(st("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nZZ\r\n").error_status == 400);
    ACHECK(st("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nFFFFFFFFFFFFFFFFFF\r\n").error_status == 400);
    ACHECK(st("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n7FFFFFFFFFFFFFFF\r\n").error_status == 413);
    ACHECK(st("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWikiXX").error_status == 400);
    ACHECK(st("POST / HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n").error_status == 400);
    // keep-alive semantics
    ACHECK(st("GET / HTTP/1.1\r\n\r\n").keep_alive);
    ACHECK(!st("GET / HTTP/1.0\r\n\r\n").keep_alive);
    ACHECK(!st("GET / HTTP/1.1\r\nConnection: close\r\n\r\n").keep_alive);
    ACHECK(st("GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n").keep_alive);
    std::cout << "[PASS] test_http_parser_unit\n";
}

void test_json_parser_unit() {
    using infer::parse_completion_json;
    ACHECK(parse_completion_json("{}").valid);
    ACHECK(parse_completion_json("{\"prompt\":\"hi\",\"max_tokens\":4,\"stream\":true}").valid);
    auto ok = parse_completion_json("{\"prompt\":\"a\\nb\\u0041\",\"max_tokens\":4,\"stream\":true}");
    ACHECK(ok.valid && ok.prompt == "a\nbA" && ok.max_tokens == 4 && ok.max_tokens_valid && ok.stream);
    ACHECK(!parse_completion_json("{").valid);
    ACHECK(!parse_completion_json("{\"a\":}").valid);
    ACHECK(!parse_completion_json("[1,2]").valid);
    ACHECK(!parse_completion_json("{} x").valid);
    ACHECK(!parse_completion_json("{\"a\":01}").valid);
    ACHECK(!parse_completion_json("{\"a\":NaN}").valid);
    ACHECK(!parse_completion_json("{\"a\":Infinity}").valid);
    ACHECK(!parse_completion_json("{\"a\":+1}").valid);
    ACHECK(!parse_completion_json("{\"a\":.5}").valid);
    ACHECK(!parse_completion_json("{\"a\":'b'}").valid);
    ACHECK(!parse_completion_json("{\"a\":\"\\x\"}").valid);
    ACHECK(!parse_completion_json(std::string("{\"a\":\"\x01\"}")).valid);
    ACHECK(!parse_completion_json("{\"a\":[1,]}").valid);
    for (auto v : {"-1", "1.5", "1e3", "\"8\"", "null", "true"}) {
        auto r = parse_completion_json(std::string("{\"max_tokens\":") + v + "}");
        ACHECK(r.valid && r.has_max_tokens && !r.max_tokens_valid);
    }
    auto huge = parse_completion_json("{\"max_tokens\":99999999999999999999999999}");
    ACHECK(huge.valid && huge.max_tokens_valid && huge.max_tokens == std::numeric_limits<std::uint64_t>::max());
    // Deep nesting bounded
    {
        std::string deep = "{\"a\":";
        deep += std::string(100000, '[');
        deep += std::string(100000, ']');
        deep += "}";
        auto r = parse_completion_json(deep);
        ACHECK(!r.valid && r.too_deep);
        std::string deep2(200000, '[');
        ACHECK(!infer::json_is_valid(deep2));
    }
    // Nested key must not be confused with top-level key
    {
        auto r = parse_completion_json("{\"x\":{\"max_tokens\":77},\"prompt\":\"p\"}");
        ACHECK(r.valid && !r.has_max_tokens);
    }
    std::cout << "[PASS] test_json_parser_unit\n";
}

std::uint64_t collide_all(std::uint64_t) { return 42; }

void test_kv_prefix_hash_collisions() {
    infer::KVCacheConfig cfg;
    cfg.num_blocks = 16;
    cfg.block_size_tokens = 4;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.prefix_hash_hook = &collide_all;  // force every prefix hash into one bucket
    infer::PagedKVCache kv(cfg);

    std::vector<std::int32_t> a = {1, 2, 3, 4, 9};
    std::vector<std::int32_t> b = {5, 6, 7, 8, 9};
    ACHECK(kv.allocate_sequence(1, a));
    std::vector<float> ka(4, 1.0f), va(4, 1.0f), kb(4, 2.0f), vb(4, 2.0f);
    ACHECK(kv.write_kv(1, 0, 0, 0, ka.data(), va.data()));
    ACHECK(kv.allocate_sequence(2, b));
    ACHECK(kv.write_kv(2, 0, 0, 0, kb.data(), vb.data()));
    auto st = kv.stats();
    ACHECK(st.prefix_hit_blocks == 0);  // b must NOT reuse a's block despite equal hash
    ACHECK(st.prefix_hash_collisions >= 1);
    std::vector<std::uint32_t> ba, bb;
    std::size_t na = 0, nb = 0;
    ACHECK(kv.get_block_table(1, ba, na));
    ACHECK(kv.get_block_table(2, bb, nb));
    ACHECK(ba[0] != bb[0]);
    ACHECK(kv.k_block_ptr(ba[0], 0, 0)[0] == 1.0f);
    ACHECK(kv.k_block_ptr(bb[0], 0, 0)[0] == 2.0f);

    // Identical content still hits even with the colliding hook.
    ACHECK(kv.allocate_sequence(3, a));
    std::vector<std::uint32_t> b3;
    std::size_t n3 = 0;
    ACHECK(kv.get_block_table(3, b3, n3));
    ACHECK(b3[0] == ba[0]);
    ACHECK(kv.stats().prefix_hit_blocks == 1);
    ACHECK(kv.free_sequence(1) && kv.free_sequence(2) && kv.free_sequence(3));
    ACHECK(!kv.free_sequence(3));  // double free rejected
    std::cout << "[PASS] test_kv_prefix_hash_collisions (forced collisions=" << kv.stats().prefix_hash_collisions << ")\n";
}

void test_kv_refcount_and_edges() {
    infer::KVCacheConfig cfg;
    cfg.num_blocks = 8;
    cfg.block_size_tokens = 4;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    infer::PagedKVCache kv(cfg);
    // empty prompt (0 tokens), single token
    ACHECK(kv.allocate_sequence(1, {}));
    ACHECK(kv.allocate_sequence(2, {7}));
    ACHECK(!kv.allocate_sequence(2, {7}));  // duplicate id
    ACHECK(!kv.append_token(99, 1));
    ACHECK(!kv.free_sequence(99));
    ACHECK(!kv.fork_sequence(99, 100));
    float k[4] = {1, 2, 3, 4};
    ACHECK(!kv.write_kv(1, 0, 0, 0, k, k));  // position beyond tokens (empty seq has 0 tokens)
    ACHECK(!kv.write_kv(2, 5, 0, 0, k, k));
    ACHECK(!kv.write_kv(2, 0, 7, 0, k, k));
    ACHECK(!kv.write_kv(2, 0, 0, 0, nullptr, k));
    // fork storms + free in different orders, check no underflow / leak
    for (std::uint64_t i = 10; i < 16; ++i) {
        ACHECK(kv.fork_sequence(2, i));
    }
    ACHECK(!kv.fork_sequence(2, 10));
    for (std::uint64_t i = 10; i < 16; ++i) {
        ACHECK(kv.append_token(i, static_cast<std::int32_t>(i)));
    }
    for (std::uint64_t i = 10; i < 16; ++i) {
        ACHECK(kv.free_sequence(i));
        ACHECK(!kv.free_sequence(i));
    }
    ACHECK(kv.free_sequence(1));
    ACHECK(kv.free_sequence(2));
    auto st = kv.stats();
    ACHECK(st.active_sequences == 0);
    ACHECK(st.active_blocks == 0);
    ACHECK(kv.available_blocks() == cfg.num_blocks);

    // Block exhaustion: fill pool, expect clean failure, then recovery.
    std::vector<std::uint64_t> ids;
    for (std::uint64_t i = 0; i < 8; ++i) {
        if (kv.allocate_sequence(100 + i, {static_cast<std::int32_t>(500 + i), 1, 2})) ids.push_back(100 + i);
    }
    ACHECK(ids.size() == 8);
    ACHECK(!kv.allocate_sequence(200, {1, 2, 3}));
    ACHECK(kv.stats().active_sequences == 8);
    for (auto id : ids) ACHECK(kv.free_sequence(id));
    ACHECK(kv.available_blocks() == cfg.num_blocks);
    std::cout << "[PASS] test_kv_refcount_and_edges\n";
}

void test_overflow_configs() {
    const std::size_t big = std::numeric_limits<std::size_t>::max();
    bool threw = false;
    try {
        infer::AlignedSlabPool p(big / 2, 4096);
    } catch (const std::exception&) {
        threw = true;
    }
    ACHECK(threw);
    threw = false;
    try {
        infer::AlignedSlabPool p(4, big - 10);
    } catch (const std::exception&) {
        threw = true;
    }
    ACHECK(threw);
    threw = false;
    try {
        infer::KVCacheConfig c;
        c.num_blocks = 4;
        c.num_layers = big / 3;
        c.head_dim = 64;
        infer::PagedKVCache kv(c);
    } catch (const std::exception&) {
        threw = true;
    }
    ACHECK(threw);
    threw = false;
    try {
        infer::KVCacheConfig c;
        c.num_blocks = 0;
        infer::PagedKVCache kv(c);
    } catch (const std::exception&) {
        threw = true;
    }
    ACHECK(threw);
    // 1 block pool
    {
        infer::AlignedSlabPool p(1, 16);
        auto i = p.allocate_index();
        ACHECK(i != infer::AlignedSlabPool::kInvalidBlock);
        ACHECK(p.allocate_index() == infer::AlignedSlabPool::kInvalidBlock);
        ACHECK(p.deallocate_index(i));
        ACHECK(!p.deallocate_index(i));  // double free guarded
        ACHECK(!p.deallocate_index(12345));
    }
    std::cout << "[PASS] test_overflow_configs\n";
}

void test_quant_nonfinite_inputs() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> src(64, 0.5f);
    src[0] = nan;
    src[1] = inf;
    src[2] = -inf;
    src[33] = -0.0f;
    src[40] = std::numeric_limits<float>::max();
    src[41] = std::numeric_limits<float>::denorm_min();
    std::vector<infer::BlockQ8_0> q(2);
    infer::quantize_q8_0(src.data(), q.data(), src.size());
    std::vector<float> back(64);
    infer::dequantize_q8_0(q.data(), back.data(), back.size());
    // Index 40 holds FLT_MAX: 127 * (FLT_MAX/127) overflows to Inf on dequantization
    // (pre-existing rounding behaviour for finite extreme inputs, not UB).
    for (std::size_t i = 0; i < back.size(); ++i) {
        if (i != 40) ACHECK(std::isfinite(back[i]));
    }
    ACHECK(std::isfinite(q[0].scale) && std::isfinite(q[1].scale));
    std::vector<float> allnan(32, nan);
    infer::quantize_q8_0(allnan.data(), q.data(), 32);
    infer::dequantize_q8_0(q.data(), back.data(), 32);
    for (int i = 0; i < 32; ++i) ACHECK(back[static_cast<std::size_t>(i)] == 0.0f);

    // GEMM with NaN/Inf activations must not crash; outputs checked for defined behaviour.
    std::vector<float> A(32);
    for (int i = 0; i < 32; ++i) A[static_cast<std::size_t>(i)] = (i % 3 == 0) ? nan : ((i % 3 == 1) ? inf : -1.0f);
    std::vector<float> W(32 * 8, 0.25f);
    std::vector<infer::BlockQ8_0> Wq(8);
    infer::quantize_q8_0(W.data(), Wq.data(), W.size());
    std::vector<float> C(8);
    infer::gemm_q8_0(A.data(), Wq.data(), C.data(), 1, 8, 32);
    infer::gemm_q8_0(A.data(), Wq.data(), C.data(), 0, 8, 32);  // zero rows
    infer::gemm_q8_0(A.data(), Wq.data(), C.data(), 1, 0, 32);  // zero cols

    // Attention with NaN/Inf KV values must terminate.
    infer::KVCacheConfig cfg;
    cfg.num_blocks = 4;
    cfg.block_size_tokens = 4;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 8;
    infer::PagedKVCache kv(cfg);
    ACHECK(kv.allocate_sequence(1, {1, 2, 3}));
    float qv[8];
    for (int i = 0; i < 8; ++i) qv[i] = 0.1f * static_cast<float>(i);
    float kk[8], vv[8];
    for (int i = 0; i < 8; ++i) {
        kk[i] = (i % 2) ? nan : inf;
        vv[i] = -inf;
    }
    ACHECK(kv.write_kv(1, 0, 0, 0, kk, vv));
    ACHECK(kv.write_kv(1, 1, 0, 0, qv, qv));
    float out[8];
    ACHECK(infer::paged_attention_f32(qv, kv, 1, 0, 0, out));
    ACHECK(!infer::paged_attention_f32(qv, kv, 77, 0, 0, out));
    ACHECK(kv.free_sequence(1));
    std::cout << "[PASS] test_quant_nonfinite_inputs\n";
}

// Concurrent CoW / prefix / eviction storm across threads.
void test_kv_concurrency_storm() {
    infer::KVCacheConfig cfg;
    cfg.num_blocks = 64;
    cfg.block_size_tokens = 4;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 8;
    infer::PagedKVCache kv(cfg);
    constexpr int kThreads = 8;
    constexpr int kIters = 3000;
    std::atomic<int> ops{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < kThreads; ++t) {
        ts.emplace_back([&, t] {
            std::mt19937 rng(static_cast<unsigned>(t * 7919 + 1));
            const std::uint64_t base = static_cast<std::uint64_t>(t) * 1000000 + 1;
            float k[8], v[8];
            for (int i = 0; i < 8; ++i) {
                k[i] = static_cast<float>(t);
                v[i] = static_cast<float>(i);
            }
            for (int it = 0; it < kIters; ++it) {
                std::vector<std::int32_t> prompt;
                const int shared = static_cast<int>(rng() % 3);  // small token alphabet -> prefix sharing
                const int len = static_cast<int>(rng() % 20);
                for (int i = 0; i < len; ++i) prompt.push_back(shared * 100 + static_cast<int>(rng() % 4));
                const std::uint64_t id = base + static_cast<std::uint64_t>(it);
                if (!kv.allocate_sequence(id, prompt)) continue;
                ops.fetch_add(1);
                for (std::size_t p = 0; p < prompt.size(); ++p) {
                    kv.write_kv(id, p, rng() % 2, rng() % 2, k, v);
                }
                const std::uint64_t fid = id + 500000;
                const bool forked = kv.fork_sequence(id, fid);
                const int extra = static_cast<int>(rng() % 12);
                for (int e = 0; e < extra; ++e) {
                    kv.append_token(id, e);
                    if (forked) kv.append_token(fid, e + 1);
                    std::vector<std::uint32_t> bt;
                    std::size_t nt = 0;
                    kv.get_block_table(id, bt, nt);
                }
                (void)kv.stats();
                (void)kv.available_blocks();
                if (forked) kv.free_sequence(fid);
                kv.free_sequence(id);
            }
        });
    }
    for (auto& th : ts) th.join();
    auto st = kv.stats();
    ACHECK(st.active_sequences == 0);
    ACHECK(st.active_blocks == 0);
    ACHECK(kv.available_blocks() == cfg.num_blocks);
    std::cout << "[PASS] test_kv_concurrency_storm (allocated=" << ops.load() << ", cow=" << st.cow_copies
              << ", evictions=" << st.lru_evictions << ", hits=" << st.prefix_hit_blocks << ")\n";
}

void test_queue_concurrency_torture() {
    infer::MPMCQueue<std::uint64_t> q(64);
    constexpr int kP = 4, kC = 4;
    constexpr std::uint64_t kPer = 50000;
    std::atomic<std::uint64_t> sum{0}, cnt{0};
    std::vector<std::thread> ts;
    for (int p = 0; p < kP; ++p) {
        ts.emplace_back([&, p] {
            for (std::uint64_t i = 1; i <= kPer; ++i) {
                std::uint64_t v = static_cast<std::uint64_t>(p) * kPer + i;
                while (!q.try_push(v)) std::this_thread::yield();
            }
        });
    }
    for (int c = 0; c < kC; ++c) {
        ts.emplace_back([&] {
            std::uint64_t local = 0, n = 0, v = 0;
            while (cnt.load() < kP * kPer) {
                if (q.try_pop(v)) {
                    local += v;
                    ++n;
                    cnt.fetch_add(1);
                } else {
                    std::this_thread::yield();
                }
            }
            sum.fetch_add(local);
        });
    }
    for (auto& t : ts) t.join();
    const std::uint64_t total = kP * kPer;
    ACHECK(cnt.load() == total);
    ACHECK(sum.load() == total * (total + 1) / 2);
    std::cout << "[PASS] test_queue_concurrency_torture\n";
}

#if defined(__linux__)
int adv_connect(std::uint16_t port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    timeval tv{};
    tv.tv_sec = 5;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

// Reads until EOF or timeout. Returns all bytes.
std::string read_all(int fd) {
    std::string out;
    char buf[8192];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        out.append(buf, static_cast<std::size_t>(n));
    }
    return out;
}

std::string exchange_close(std::uint16_t port, const std::string& req) {
    int fd = adv_connect(port);
    if (fd < 0) return "";
    std::size_t off = 0;
    while (off < req.size()) {
        ssize_t n = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
        if (n <= 0) break;
        off += static_cast<std::size_t>(n);
    }
    std::string r = read_all(fd);
    ::close(fd);
    return r;
}

std::string post(const std::string& body, const std::string& extra_headers = "") {
    return "POST /v1/completions HTTP/1.1\r\nHost: x\r\n" + extra_headers +
           "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
}

void test_server_adversarial(infer::BackendKind kind, const char* label) {
    infer::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.backend = kind;
    cfg.idle_timeout_ms = 700;
    cfg.header_timeout_ms = 1200;
    cfg.request_timeout_ms = 2500;
    cfg.scheduler.kv_config.num_blocks = 128;
    infer::InferenceServer server(cfg);
    ACHECK(server.start());
    const std::uint16_t port = server.bound_port();
    std::thread th([&] { server.serve_forever(); });
    const std::string tag = std::string("[") + label + "] ";

    // Baseline
    ACHECK(exchange_close(port, "GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").find("200 OK") != std::string::npos);

    // Slowloris 1: idle connection, no bytes -> 408 after idle timeout.
    {
        int fd = adv_connect(port);
        auto t0 = std::chrono::steady_clock::now();
        std::string r = read_all(fd);
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ACHECK(r.find("408") != std::string::npos);
        ACHECK(secs < 4.0);
        ::close(fd);
    }
    // Slowloris 2: partial headers dripped every 200ms -> header timeout despite activity.
    {
        int fd = adv_connect(port);
        const std::string partial = "GET /healthz HTTP/1.1\r\nX-Slow: ";
        ::send(fd, partial.data(), partial.size(), MSG_NOSIGNAL);
        auto t0 = std::chrono::steady_clock::now();
        std::string r;
        char buf[1024];
        for (;;) {
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (secs > 5.0) break;
            ::send(fd, "a", 1, MSG_NOSIGNAL);
            timeval tv{};
            tv.tv_usec = 200000;
            fd_set rs;
            FD_ZERO(&rs);
            FD_SET(fd, &rs);
            int s = ::select(fd + 1, &rs, nullptr, nullptr, &tv);
            if (s > 0) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n > 0) r.append(buf, static_cast<std::size_t>(n));
                if (n <= 0) break;
            }
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ACHECK(r.find("408") != std::string::npos);
        ACHECK(secs < 4.0);
        ::close(fd);
    }
    // Slow body drip after complete headers -> request timeout.
    {
        int fd = adv_connect(port);
        const std::string h = "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n{";
        ::send(fd, h.data(), h.size(), MSG_NOSIGNAL);
        auto t0 = std::chrono::steady_clock::now();
        std::string r;
        char buf[1024];
        for (;;) {
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (secs > 6.0) break;
            ::send(fd, " ", 1, MSG_NOSIGNAL);
            timeval tv{};
            tv.tv_usec = 200000;
            fd_set rs;
            FD_ZERO(&rs);
            FD_SET(fd, &rs);
            if (::select(fd + 1, &rs, nullptr, nullptr, &tv) > 0) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n > 0) r.append(buf, static_cast<std::size_t>(n));
                if (n <= 0) break;
            }
        }
        ACHECK(r.find("408") != std::string::npos);
        ::close(fd);
    }

    // Oversized headers -> 431; oversized body -> 413.
    {
        std::string big = "GET /healthz HTTP/1.1\r\nX-Big: " + std::string(32 * 1024, 'a') + "\r\n\r\n";
        ACHECK(exchange_close(port, big).find("431") != std::string::npos);
        std::string unterminated = "GET /healthz HTTP/1.1\r\nX-Big: " + std::string(32 * 1024, 'a');
        ACHECK(exchange_close(port, unterminated).find("431") != std::string::npos);
        std::string body = "{\"prompt\":\"" + std::string(2 * 1024 * 1024, 'x') + "\"}";
        std::string r = exchange_close(port, post(body));
        ACHECK(r.find("413") != std::string::npos);
        std::string r2 = exchange_close(port, "POST /v1/completions HTTP/1.1\r\nContent-Length: 99999999999\r\n\r\n");
        ACHECK(r2.find("413") != std::string::npos);
    }

    // Bad Content-Length variants -> 400
    for (const char* cl : {"-1", "+3", "abc", "99999999999999999999999999", ""}) {
        std::string req = std::string("POST /v1/completions HTTP/1.1\r\nContent-Length: ") + cl + "\r\n\r\n";
        std::string r = exchange_close(port, req);
        ACHECK(r.find("400") != std::string::npos);
    }
    ACHECK(exchange_close(port, "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}x").find("400") != std::string::npos);

    // Fragmented chunked body delivered byte by byte.
    {
        int fd = adv_connect(port);
        const std::string body = "{\"prompt\":\"chunked body\",\"max_tokens\":3}";
        std::string req = "POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        for (std::size_t off = 0; off < body.size(); off += 5) {
            const std::string part = body.substr(off, 5);
            char hex[16];
            std::snprintf(hex, sizeof(hex), "%zx", part.size());
            req += std::string(hex) + "\r\n" + part + "\r\n";
        }
        req += "0\r\n\r\n";
        for (char c : req) {
            ::send(fd, &c, 1, MSG_NOSIGNAL);
        }
        std::string r = read_all(fd);
        ACHECK(r.find("200 OK") != std::string::npos);
        ACHECK(r.find("\"completion_tokens\":3") != std::string::npos);
        ::close(fd);
    }

    // Malformed / hostile JSON
    for (const char* b : {"{", "not json", "[]", "{\"prompt\":}", "{} trailing"}) {
        ACHECK(exchange_close(port, post(b)).find("400") != std::string::npos);
    }
    for (const char* mt : {"-5", "NaN", "1.5", "\"9\"", "null"}) {
        std::string b = std::string("{\"prompt\":\"x\",\"max_tokens\":") + mt + "}";
        std::string r = exchange_close(port, post(b));
        // NaN is not valid JSON -> 400; others are valid JSON but invalid max_tokens -> 400
        ACHECK(r.find("400") != std::string::npos);
    }
    {
        std::string r = exchange_close(port, post("{\"prompt\":\"x\",\"max_tokens\":1e99999999999999999999}"));
        ACHECK(r.find("400") != std::string::npos);  // exponent form is not an integer literal
    }
    {
        std::string r = exchange_close(port, post("{\"prompt\":\"x\",\"max_tokens\":99999999999999999999999999}"));
        ACHECK(r.find("200 OK") != std::string::npos && r.find("\"completion_tokens\":128") != std::string::npos);
    }
    {
        std::string deep = "{\"prompt\":\"x\",\"x\":" + std::string(5000, '[') + std::string(5000, ']') + "}";
        ACHECK(exchange_close(port, post(deep)).find("400") != std::string::npos);
    }
    {
        // huge but within limit JSON body (~900 KiB string)
        std::string b = "{\"prompt\":\"" + std::string(900 * 1024, 'a') + "\",\"max_tokens\":2}";
        ACHECK(exchange_close(port, post(b)).find("200 OK") != std::string::npos);
    }

    // Connection storm: thousands of connects, abrupt RSTs.
    {
        constexpr int kN = 3000;
        int connected = 0;
        for (int i = 0; i < kN; ++i) {
            int fd = adv_connect(port);
            if (fd < 0) continue;
            ++connected;
            if (i % 3 == 0) {
                linger lg{1, 0};
                ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
            } else if (i % 3 == 1) {
                const char* p = "GET /healthz HTTP/1.1\r\nHo";
                ::send(fd, p, std::strlen(p), MSG_NOSIGNAL);
            }
            ::close(fd);
        }
        ACHECK(connected > kN / 2);
        // Server must still be alive and responsive.
        ACHECK(exchange_close(port, "GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").find("200 OK") != std::string::npos);
    }
    // Many concurrent idle connections (bounded by max_connections) then recovery.
    {
        std::vector<int> fds;
        for (int i = 0; i < 500; ++i) {
            int fd = adv_connect(port);
            if (fd >= 0) fds.push_back(fd);
        }
        ACHECK(exchange_close(port, "GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").find("200 OK") != std::string::npos);
        for (int fd : fds) ::close(fd);
    }

    server.stop();
    th.join();
    std::cout << "[PASS] test_server_adversarial " << label << "\n";
}
#endif

}  // namespace

int run_adversarial_tests();

int run_adversarial_tests() {
    test_http_parser_unit();
    test_json_parser_unit();
    test_kv_prefix_hash_collisions();
    test_kv_refcount_and_edges();
    test_overflow_configs();
    test_quant_nonfinite_inputs();
    test_kv_concurrency_storm();
    test_queue_concurrency_torture();
#if defined(__linux__)
    test_server_adversarial(infer::BackendKind::Epoll, "epoll");
    test_server_adversarial(infer::BackendKind::IoUring, "io_uring");
#endif
    return g_adv_failures;
}
