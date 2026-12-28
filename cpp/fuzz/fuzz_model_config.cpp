// libFuzzer harness for the real-model loader: config.json parsing and tensor
// shape validation against a (small or real) safetensors file.
// Layout: byte0 selects the safetensors source, remaining bytes are config.json.
#include "infer/llama_model.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

namespace {
std::string g_dir;
}

extern "C" int LLVMFuzzerInitialize(int*, char***) {
    char tmpl[] = "/tmp/fuzz_model_XXXXXX";
    const char* d = mkdtemp(tmpl);
    if (d) g_dir = d;
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size == 0 || size > 1024 * 1024 || g_dir.empty()) return 0;
    const std::uint8_t mode = data[0];
    ++data;
    --size;
    const std::string cfg = g_dir + "/config.json";
    FILE* f = std::fopen(cfg.c_str(), "wb");
    if (!f) return 0;
    std::fwrite(data, 1, size, f);
    std::fclose(f);
    const std::string st = g_dir + "/model.safetensors";
    unlink(st.c_str());
    const char* src = (mode & 1U) ? "models/SmolLM2-135M/model.safetensors" : nullptr;
    if (src) {
        char* resolved = realpath(src, nullptr);
        if (resolved) {
            (void)symlink(resolved, st.c_str());
            std::free(resolved);
        }
    }
    infer::LlamaModel m;
    std::string err;
    (void)m.load_from_dir(g_dir, (mode & 2U) ? infer::ModelQuantMode::Q8_0 : infer::ModelQuantMode::F32, 1, err);
    return 0;
}
