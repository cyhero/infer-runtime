#include <cstring>
#include <string_view>
// libFuzzer harness for the Hugging Face tokenizer.json loader (BpeTokenizer)
// plus encode/decode of arbitrary bytes with a successfully loaded tokenizer.
#include "infer/tokenizer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
std::string g_path;
}

extern "C" int LLVMFuzzerInitialize(int*, char***) {
    char tmpl[] = "/tmp/fuzz_tokenizer_XXXXXX";
    const int fd = mkstemp(tmpl);
    if (fd >= 0) close(fd);
    g_path = tmpl;
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size == 0 || size > 4 * 1024 * 1024) return 0;
    // First byte selects the mode: even = input is a tokenizer.json candidate,
    // odd = input is text to encode with the real SmolLM2 tokenizer.
    const bool text_mode = (data[0] & 1U) != 0;
    ++data;
    --size;
    infer::BpeTokenizer tok;
    std::string err;
    if (text_mode) {
        static bool loaded = tok.load_from_file("models/SmolLM2-135M/tokenizer.json", err);
        static infer::BpeTokenizer real = [] {
            infer::BpeTokenizer t;
            std::string e;
            (void)t.load_from_file("models/SmolLM2-135M/tokenizer.json", e);
            return t;
        }();
        (void)loaded;
        const std::string_view text(reinterpret_cast<const char*>(data), size);
        const auto ids = real.encode(text);
        const std::string dec = real.decode(ids);
        if (size <= 4096) {
            std::vector<std::int32_t> raw;
            for (std::size_t i = 0; i + 4 <= size; i += 4) {
                std::int32_t v = 0;
                std::memcpy(&v, data + i, 4);
                raw.push_back(v);
            }
            (void)real.decode(raw);
        }
        (void)dec;
        return 0;
    }
    FILE* f = std::fopen(g_path.c_str(), "wb");
    if (!f) return 0;
    std::fwrite(data, 1, size, f);
    std::fclose(f);
    if (tok.load_from_file(g_path, err)) {
        const auto ids = tok.encode("Hello, world! 123 <|endoftext|>");
        (void)tok.decode(ids);
        (void)tok.decode_token(0);
        (void)tok.decode_token(-1);
        (void)tok.decode_token(2147483647);
    }
    return 0;
}
