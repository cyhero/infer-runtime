#include "infer/server.hpp"

#include <csignal>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {
infer::InferenceServer* g_server = nullptr;
void handle_signal(int) {
    if (g_server != nullptr) {
        g_server->stop();
    }
}
}  // namespace

int main(int argc, char** argv) {
    infer::ServerConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--host") {
            cfg.host = next_val("--host");
        } else if (arg == "--port") {
            cfg.port = static_cast<std::uint16_t>(std::atoi(next_val("--port").c_str()));
        } else if (arg == "--kv-blocks") {
            cfg.scheduler.kv_config.num_blocks = std::strtoull(next_val("--kv-blocks").c_str(), nullptr, 10);
        } else if (arg == "--block-size") {
            cfg.scheduler.kv_config.block_size_tokens = std::strtoull(next_val("--block-size").c_str(), nullptr, 10);
        } else if (arg == "--hidden-dim") {
            cfg.scheduler.hidden_dim = std::strtoull(next_val("--hidden-dim").c_str(), nullptr, 10);
        } else if (arg == "--max-batch") {
            cfg.scheduler.max_batch_size = std::strtoull(next_val("--max-batch").c_str(), nullptr, 10);
        } else if (arg == "--model-dir") {
            cfg.scheduler.model_dir = next_val("--model-dir");
        } else if (arg == "--quant") {
            const std::string q = next_val("--quant");
            if (q == "f32") {
                cfg.scheduler.quant_mode = infer::ModelQuantMode::F32;
            } else if (q == "q8_0") {
                cfg.scheduler.quant_mode = infer::ModelQuantMode::Q8_0;
            } else {
                std::cerr << "Unknown --quant '" << q << "' (expected f32|q8_0)\n";
                return 2;
            }
        } else if (arg == "--threads") {
            cfg.scheduler.model_threads = std::strtoull(next_val("--threads").c_str(), nullptr, 10);
        } else if (arg == "--stop-on-eos") {
            cfg.scheduler.stop_on_eos = true;
        } else if (arg == "--no-prefix-cache") {
            cfg.scheduler.kv_config.enable_prefix_caching = false;
        } else if (arg == "--no-batched-decode") {
            cfg.scheduler.enable_batched_decode = false;
        } else if (arg == "--prefill-chunk-size") {
            cfg.scheduler.prefill_chunk_size = std::strtoull(next_val("--prefill-chunk-size").c_str(), nullptr, 10);
        } else if (arg == "--backend") {
            const std::string v = next_val("--backend");
            if (v == "epoll") {
                cfg.backend = infer::BackendKind::Epoll;
            } else if (v == "io_uring" || v == "io_uring-sqpoll") {
                cfg.backend = infer::BackendKind::IoUring;
                if (v == "io_uring-sqpoll") {
                    cfg.sqpoll = true;
                }
            } else {
                std::cerr << "Unknown --backend '" << v << "' (expected epoll|io_uring)\n";
                return 2;
            }
        } else if (arg == "--sqpoll") {
            cfg.sqpoll = true;
        } else if (arg == "--log-json") {
            cfg.log_json = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "infer_server — High-performance C++20 AI Inference Serving Engine\n"
                      << "Usage: infer_server [--host 127.0.0.1] [--port 8080] [--kv-blocks 512]\n"
                      << "                    [--block-size 16] [--hidden-dim 64] [--max-batch 16] [--log-json]\n"
                      << "                    [--model-dir <path>] [--quant f32|q8_0] [--threads 4] [--stop-on-eos]\n"
                      << "                    [--no-prefix-cache] [--backend epoll|io_uring] [--sqpoll]\n"
                      << "  When --model-dir is omitted, runs in deterministic synthetic Q8_0 benchmark mode.\n"
                      << "  --backend io_uring falls back to epoll at runtime if io_uring_setup fails;\n"
                      << "  --sqpoll requests an io_uring kernel submission-polling thread (optional).\n"
                      << "  INFER_DISABLE_IO_URING=1 forces the io_uring -> epoll fallback path.\n";
            return 0;
        }
    }

    infer::InferenceServer server(cfg);
    if (!server.start()) {
        std::cerr << "Failed to start infer_server on " << cfg.host << ":" << cfg.port << "\n";
        return 1;
    }

    g_server = &server;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::cout << "[infer_server] listening on http://" << cfg.host << ":" << server.bound_port()
              << " backend=" << server.backend_name()
              << " (" << server.backend_detail() << ")"
              << " simd=" << infer::active_simd_isa()
              << " model=" << (cfg.scheduler.model_dir.empty() ? "synthetic" : cfg.scheduler.model_dir)
              << " quant=" << (cfg.scheduler.quant_mode == infer::ModelQuantMode::Q8_0 ? "q8_0" : "f32")
              << " kv_blocks=" << cfg.scheduler.kv_config.num_blocks << std::endl;

    server.serve_forever();
    g_server = nullptr;
    return 0;
}
