#include "infer/llama_model.hpp"
#include "infer/sampling.hpp"
#include "infer/scheduler.hpp"
#include "infer/server.hpp"
#include "infer/tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace {

int g_p9_failures = 0;

#define P9_CHECK(cond)                                                                     \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" #cond ")\n";     \
            ++g_p9_failures;                                                               \
        }                                                                                  \
    } while (0)

const std::string kModelDir = "models/SmolLM2-135M";

bool model_present() {
    return std::filesystem::exists(kModelDir + "/model.safetensors") &&
           std::filesystem::exists(kModelDir + "/tokenizer.json") &&
           std::filesystem::exists(kModelDir + "/config.json");
}

std::string read_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

void write_file(const std::string& path, const std::string& data) {
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
}

std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const auto pos = s.find(from);
    if (pos != std::string::npos) s.replace(pos, from.size(), to);
    return s;
}

std::filesystem::path make_tmp_dir(const std::string& name) {
    auto dir = std::filesystem::temp_directory_path() / ("infer_p9_" + name);
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

void test_malformed_tokenizer() {
    if (!model_present()) {
        std::cout << "[SKIP] test_malformed_tokenizer (weights absent)\n";
        return;
    }
    const auto dir = make_tmp_dir("tok");
    const std::string real = read_file(kModelDir + "/tokenizer.json");
    struct Case { std::string name; std::string data; bool expect_ok; };
    std::vector<Case> cases = {
        {"real", real, true},
        {"empty", "", false},
        {"array_root", "[]", false},
        {"truncated", real.substr(0, real.size() / 2), false},
        {"huge_vocab_id", "{\"model\":{\"vocab\":{\"a\": 100000000000}, \"merges\":[]}}", false},
        {"huge_added_id", "{\"added_tokens\":[{\"id\": 5000000000, \"content\":\"<x>\"}], \"model\":{\"vocab\":{\"a\": 1}, \"merges\":[]}}", false},
        {"overflow_digits", "{\"model\":{\"vocab\":{\"a\": 99999999999999999999999999}, \"merges\":[]}}", false},
        {"int64_min_overflow", "{\"model\":{\"vocab\":{\"a\": -99999999999999999999999}, \"merges\":[]}}", false},
        {"float_id", "{\"model\":{\"vocab\":{\"a\": 1.5}, \"merges\":[]}}", false},
    };
    for (const auto& c : cases) {
        const std::string path = (dir / (c.name + ".json")).string();
        write_file(path, c.data);
        infer::BpeTokenizer tok;
        std::string err;
        const bool ok = tok.load_from_file(path, err);
        if (ok != c.expect_ok) {
            std::cerr << "[FAIL] tokenizer case " << c.name << " ok=" << ok << " err=" << err << "\n";
            ++g_p9_failures;
        }
        if (ok) {
            const auto ids = tok.encode(std::string("Hello\xff\xfe world"));
            (void)tok.decode(ids);
        }
    }
    std::filesystem::remove_all(dir);
    std::cout << "[PASS] test_malformed_tokenizer (huge/overflow ids rejected, truncated rejected)\n";
}

void test_malformed_config_and_shapes() {
    if (!model_present()) {
        std::cout << "[SKIP] test_malformed_config_and_shapes (weights absent)\n";
        return;
    }
    const std::string cfg = read_file(kModelDir + "/config.json");
    struct Case { std::string name; std::string cfg; bool expect_ok; };
    std::vector<Case> cases = {
        {"real", cfg, true},
        {"truncated", cfg.substr(0, 100), false},
        {"not_json", "vocab_size 49152", false},
        {"nan", replace_once(cfg, "\"hidden_size\": 576", "\"hidden_size\": NaN"), false},
        {"inf", replace_once(cfg, "\"hidden_size\": 576", "\"hidden_size\": 1e400"), false},
        {"fractional", replace_once(cfg, "\"hidden_size\": 576", "\"hidden_size\": 576.5"), false},
        {"negative", replace_once(cfg, "\"hidden_size\": 576", "\"hidden_size\": -576"), false},
        {"huge_layers", replace_once(cfg, "\"num_hidden_layers\": 30", "\"num_hidden_layers\": 1000000000000"), false},
        {"huge_hidden", replace_once(cfg, "\"hidden_size\": 576", "\"hidden_size\": 1000000000000000"), false},
        {"layers_31", replace_once(cfg, "\"num_hidden_layers\": 30", "\"num_hidden_layers\": 31"), false},
        {"vocab_big", replace_once(cfg, "\"vocab_size\": 49152", "\"vocab_size\": 49153"), false},
        {"trailing_garbage", cfg + " garbage", false},
    };
    for (const auto& c : cases) {
        const auto dir = make_tmp_dir("cfg_" + c.name);
        write_file((dir / "config.json").string(), c.cfg);
        std::filesystem::create_symlink(std::filesystem::absolute(kModelDir + "/model.safetensors"),
                                        dir / "model.safetensors");
        infer::LlamaModel m;
        std::string err;
        const bool ok = m.load_from_dir(dir.string(), infer::ModelQuantMode::F32, 1, err);
        if (ok != c.expect_ok) {
            std::cerr << "[FAIL] config case " << c.name << " ok=" << ok << " err=" << err << "\n";
            ++g_p9_failures;
        }
        if (c.name == "real" && ok) {
            P9_CHECK(m.context_limit() == 8192);
        }
        std::filesystem::remove_all(dir);
    }

    // Transposed down_proj: same element count, wrong layout. Must be rejected by
    // exact dimension checks.
    {
        const auto dir = make_tmp_dir("transpose");
        write_file((dir / "config.json").string(), cfg);
        std::string st = read_file(kModelDir + "/model.safetensors");
        const std::string key = "\"model.layers.0.mlp.down_proj.weight\"";
        const auto kpos = st.find(key);
        P9_CHECK(kpos != std::string::npos);
        const std::string shape = "\"shape\":[576,1536]";
        const auto spos = st.find(shape, kpos);
        P9_CHECK(spos != std::string::npos && spos - kpos < 200);
        if (spos != std::string::npos) {
            st.replace(spos, shape.size(), "\"shape\":[1536,576]");
        }
        write_file((dir / "model.safetensors").string(), st);
        infer::LlamaModel m;
        std::string err;
        const bool ok = m.load_from_dir(dir.string(), infer::ModelQuantMode::F32, 1, err);
        P9_CHECK(!ok);
        P9_CHECK(err.find("shape mismatch") != std::string::npos);
        std::filesystem::remove_all(dir);
    }
    std::cout << "[PASS] test_malformed_config_and_shapes (invalid JSON/NaN/fractional/huge dims/transposed tensor rejected)\n";
}

#if defined(__linux__)
int connect_local(std::uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

std::string http_post(std::uint16_t port, const std::string& body) {
    const int fd = connect_local(port);
    if (fd < 0) return {};
    const std::string req = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                            "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    std::size_t sent = 0;
    while (sent < req.size()) {
        const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += static_cast<std::size_t>(n);
    }
    std::string resp;
    char buf[8192];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return resp;
}

// Concatenates the "text" fields of SSE data events (decoding JSON escapes).
std::string sse_text(const std::string& resp) {
    std::string out;
    std::size_t pos = 0;
    while ((pos = resp.find("\"text\":\"", pos)) != std::string::npos) {
        pos += 8;
        while (pos < resp.size() && resp[pos] != '"') {
            if (resp[pos] == '\\' && pos + 1 < resp.size()) {
                const char e = resp[pos + 1];
                if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else if (e == 'r') out.push_back('\r');
                else out.push_back(e);
                pos += 2;
            } else {
                out.push_back(resp[pos++]);
            }
        }
    }
    return out;
}

std::string json_text_field(const std::string& resp) {
    const auto pos = resp.find("\"text\":\"");
    if (pos == std::string::npos) return {};
    return sse_text(resp.substr(pos));
}

void test_real_model_http_hardening() {
    if (!model_present()) {
        std::cout << "[SKIP] test_real_model_http_hardening (weights absent)\n";
        return;
    }
    infer::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.scheduler.model_dir = kModelDir;
    scfg.scheduler.model_threads = 4;
    infer::InferenceServer server(scfg);
    P9_CHECK(server.start());
    std::thread srv_t([&] { server.serve_forever(); });
    const std::uint16_t port = server.bound_port();

    // Invalid UTF-8 and non-string prompts.
    P9_CHECK(http_post(port, std::string("{\"prompt\":\"ab\xff\xfe") + "cd\",\"max_tokens\":4}").find("400 Bad Request") != std::string::npos);
    {
        std::string body = "{\"prompt\":\"caf\xc3";
        body += "\",\"max_tokens\":4}";
        P9_CHECK(http_post(port, body).find("prompt must be valid UTF-8") != std::string::npos);
    }
    {
        std::string b(1, static_cast<char>(0xc0));
        b.push_back(static_cast<char>(0xaf));
        const std::string body = std::string("{\"prompt\":\"") + b + "\",\"max_tokens\":4}";
        if (http_post(port, body).find("400 Bad Request") == std::string::npos) { std::cerr << "[FAIL] overlong utf8 accepted\n"; ++g_p9_failures; }
    }
    {
        std::string b;
        b.push_back(static_cast<char>(0xed));
        b.push_back(static_cast<char>(0xa0));
        b.push_back(static_cast<char>(0x80));
        const std::string body = std::string("{\"prompt\":\"") + b + "\",\"max_tokens\":4}";
        if (http_post(port, body).find("400 Bad Request") == std::string::npos) { std::cerr << "[FAIL] surrogate utf8 accepted\n"; ++g_p9_failures; }
    }
    P9_CHECK(http_post(port, "{\"prompt\":[\"a\"],\"max_tokens\":4}").find("prompt must be a string") != std::string::npos);
    P9_CHECK(http_post(port, "{\"prompt\":\"h\xc3\xa9llo \xf0\x9f\x98\x80\",\"max_tokens\":2}").find("200 OK") != std::string::npos);

    // Invalid sampling parameters.
    for (const char* body : {"{\"prompt\":\"hi\",\"temperature\":NaN}",
                             "{\"prompt\":\"hi\",\"temperature\":-0.5}",
                             "{\"prompt\":\"hi\",\"temperature\":1e39}",
                             "{\"prompt\":\"hi\",\"top_p\":0}",
                             "{\"prompt\":\"hi\",\"top_p\":1.01}",
                             "{\"prompt\":\"hi\",\"top_p\":-0.1}",
                             "{\"prompt\":\"hi\",\"top_k\":-1}",
                             "{\"prompt\":\"hi\",\"top_k\":2.5}",
                             "{\"prompt\":\"hi\",\"repetition_penalty\":-1}",
                             "{\"prompt\":\"hi\",\"repetition_penalty\":0}"}) {
        const std::string r = http_post(port, body);
        if (r.find("400 Bad Request") == std::string::npos) {
            std::cerr << "[FAIL] expected 400 for " << body << " got: " << r.substr(0, 120) << "\n";
            ++g_p9_failures;
        }
    }

    // Oversized prompt: previously made the scheduler spin forever and blocked
    // all later requests. Must be rejected promptly, and the server must keep serving.
    {
        std::string big;
        for (int i = 0; i < 3000; ++i) big += "hello world ";
        const auto t0 = std::chrono::steady_clock::now();
        const std::string r = http_post(port, "{\"prompt\":\"" + big + "\",\"max_tokens\":2}");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        P9_CHECK(r.find("400 Bad Request") != std::string::npos);
        P9_CHECK(r.find("prompt too long") != std::string::npos);
        P9_CHECK(ms < 5000);
        const std::string ok = http_post(port, "{\"prompt\":\"The capital of France is\",\"max_tokens\":4}");
        P9_CHECK(ok.find("200 OK") != std::string::npos);
        P9_CHECK(ok.find("capital") != std::string::npos);
    }

    // SSE stop-sequence holdback: no prefix of a multi-token stop string may be streamed.
    {
        const std::string base = http_post(port, "{\"prompt\":\"The capital of France is\",\"max_tokens\":12}");
        P9_CHECK(json_text_field(base) == " the capital of the country.\n\nThe capital of France");

        const std::string s1 = http_post(port, "{\"prompt\":\"The capital of France is\",\"max_tokens\":12,\"stream\":true,\"stop\":[\"country.\"]}");
        P9_CHECK(sse_text(s1) == " the capital of the ");
        P9_CHECK(s1.find("data: [DONE]") != std::string::npos);
        const std::string n1 = http_post(port, "{\"prompt\":\"The capital of France is\",\"max_tokens\":12,\"stop\":[\"country.\"]}");
        P9_CHECK(json_text_field(n1) == " the capital of the ");

        const std::string s2 = http_post(port, "{\"prompt\":\"The capital of France is\",\"max_tokens\":12,\"stream\":true,\"stop\":[\"\\n\\n\"]}");
        P9_CHECK(sse_text(s2) == " the capital of the country.");
        const std::string n2 = http_post(port, "{\"prompt\":\"The capital of France is\",\"max_tokens\":12,\"stop\":[\"\\n\\n\"]}");
        P9_CHECK(json_text_field(n2) == " the capital of the country.");

        // A stop prefix that never completes must be flushed at the end.
        const std::string s3 = http_post(port, "{\"prompt\":\"The capital of France is\",\"max_tokens\":12,\"stream\":true,\"stop\":[\"France is the\"]}");
        P9_CHECK(sse_text(s3) == " the capital of the country.\n\nThe capital of France");

        // Multi-byte characters split across byte tokens are streamed intact.
        const std::string s4 = http_post(port, "{\"prompt\":\"List some emojis: \xf0\x9f\x98\x80 \xf0\x9f\x9a\x80\",\"max_tokens\":12,\"stream\":true}");
        const std::string t4 = sse_text(s4);
        P9_CHECK(t4.find("\xf0\x9f\x9a\x80") != std::string::npos);
        // Validate UTF-8 of concatenated stream.
        std::size_t i = 0;
        bool valid = true;
        while (i < t4.size()) {
            const auto c = static_cast<unsigned char>(t4[i]);
            std::size_t len = c < 0x80 ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : ((c & 0xF8) == 0xF0 ? 4 : 0)));
            if (len == 0 || i + len > t4.size()) { valid = false; break; }
            for (std::size_t k = 1; k < len; ++k) {
                if ((static_cast<unsigned char>(t4[i + k]) & 0xC0) != 0x80) valid = false;
            }
            i += len;
        }
        P9_CHECK(valid);
    }

    // Client disconnect mid-generation: generation must stop promptly and KV freed.
    for (int backend_round = 0; backend_round < 1; ++backend_round) {
        const auto gen_before = server.scheduler().metrics().generated_tokens_total.load();
        const int fd = connect_local(port);
        P9_CHECK(fd >= 0);
        const std::string body = "{\"prompt\":\"Write a long story about a dragon.\",\"max_tokens\":128,\"stream\":true}";
        const std::string req = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
        P9_CHECK(::send(fd, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        char buf[65536];
        (void)::recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
        ::close(fd);
        // Wait (generously, sanitizer builds are slow) until the cancelled
        // request has left the scheduler, then confirm generation stays stopped.
        for (int i = 0; i < 200 && server.scheduler().active_sequences() != 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const auto gen_after_close = server.scheduler().metrics().generated_tokens_total.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        const auto gen_later = server.scheduler().metrics().generated_tokens_total.load();
        P9_CHECK(gen_after_close - gen_before < 64);
        P9_CHECK(gen_later == gen_after_close);
        P9_CHECK(server.scheduler().active_sequences() == 0);
        P9_CHECK(server.scheduler().kv_cache().stats().active_blocks == 0);
    }

    server.stop();
    srv_t.join();
    std::cout << "[PASS] test_real_model_http_hardening (utf8+prompt type+sampling+oversized+sse stop holdback+disconnect cancel)\n";
}

void test_real_model_uring_disconnect() {
    if (!model_present()) {
        std::cout << "[SKIP] test_real_model_uring_disconnect (weights absent)\n";
        return;
    }
    if (!infer::probe_io_uring().available) {
        std::cout << "[SKIP] test_real_model_uring_disconnect (io_uring unavailable)\n";
        return;
    }
    infer::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.backend = infer::BackendKind::IoUring;
    scfg.scheduler.model_dir = kModelDir;
    scfg.scheduler.model_threads = 4;
    infer::InferenceServer server(scfg);
    P9_CHECK(server.start());
    std::thread srv_t([&] { server.serve_forever(); });
    const std::uint16_t port = server.bound_port();
    for (const bool stream : {true, false}) {
        const auto gen_before = server.scheduler().metrics().generated_tokens_total.load();
        const int fd = connect_local(port);
        P9_CHECK(fd >= 0);
        const std::string body = stream ? "{\"prompt\":\"Write a long story about a dragon.\",\"max_tokens\":128,\"stream\":true}"
                                : "{\"prompt\":\"Write a long story about a dragon.\",\"max_tokens\":128}";
        const std::string req = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
        P9_CHECK(::send(fd, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        ::close(fd);
        for (int i = 0; i < 200 && server.scheduler().active_sequences() != 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const auto g1 = server.scheduler().metrics().generated_tokens_total.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(1200));
        const auto g2 = server.scheduler().metrics().generated_tokens_total.load();
        P9_CHECK(g1 - gen_before < 64);
        P9_CHECK(g2 == g1);
        P9_CHECK(server.scheduler().kv_cache().stats().active_blocks == 0);
    }
    const std::string ok = http_post(port, "{\"prompt\":\"The capital of France is\",\"max_tokens\":4}");
    P9_CHECK(ok.find("capital") != std::string::npos);
    server.stop();
    srv_t.join();
    std::cout << "[PASS] test_real_model_uring_disconnect (io_uring client disconnect cancels streaming and non-streaming generation)\n";
}
#endif

}  // namespace

int run_phase9_tests() {
    g_p9_failures = 0;
    test_malformed_tokenizer();
    test_malformed_config_and_shapes();
#if defined(__linux__)
    test_real_model_http_hardening();
    test_real_model_uring_disconnect();
#endif
    return g_p9_failures;
}
