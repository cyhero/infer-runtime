#pragma once

#include "infer/scheduler.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace infer {

struct ServerConfig {
    std::string host = "127.0.0.1";
    std::uint16_t port = 8080;
    std::size_t max_connections = 4096;
    bool log_json = false;
    SchedulerConfig scheduler{};
};

// Clean event-loop backend abstraction (Linux epoll in v0.1.0; io_uring backend in Phase 2).
class EventLoopBackend {
public:
    virtual ~EventLoopBackend() = default;
    virtual const char* name() const noexcept = 0;
    virtual bool add_fd(int fd, std::uint32_t events) = 0;
    virtual bool mod_fd(int fd, std::uint32_t events) = 0;
    virtual bool del_fd(int fd) = 0;
    struct Event {
        int fd = -1;
        bool readable = false;
        bool writable = false;
        bool error = false;
    };
    virtual int wait(std::vector<Event>& out, int timeout_ms) = 0;
};

// High-concurrency non-blocking Linux epoll HTTP/1.1 + SSE Inference Server.
// Exposes:
//   GET  /healthz
//   GET  /v1/metrics      (Prometheus text or JSON via ?format=json / Accept: application/json)
//   POST /v1/completions  (streaming SSE when "stream":true, else JSON)
class InferenceServer {
public:
    explicit InferenceServer(const ServerConfig& cfg);
    ~InferenceServer();

    InferenceServer(const InferenceServer&) = delete;
    InferenceServer& operator=(const InferenceServer&) = delete;

    // Binds listening socket and prepares epoll + eventfd wakeup.
    bool start();
    // Blocks in the event loop until stop() is called.
    void serve_forever();
    // Thread-safe shutdown trigger.
    void stop();

    [[nodiscard]] std::uint16_t bound_port() const noexcept { return bound_port_; }
    [[nodiscard]] ContinuousScheduler& scheduler() noexcept { return scheduler_; }
    [[nodiscard]] const char* backend_name() const noexcept {
        return backend_ ? backend_->name() : "none";
    }

private:
    struct Connection {
        int fd = -1;
        std::string read_buf;
        std::string write_buf;
        std::size_t write_offset = 0;
        bool keep_alive = true;
        bool close_after_write = false;
        bool in_flight = false;
        bool sse_started = false;
    };

    struct PendingWrite {
        int fd = -1;
        std::string payload;
        bool finish_request = false;
        bool close_after = false;
    };

    void accept_connections();
    void handle_read(int fd);
    void handle_write(int fd);
    void close_connection(int fd);
    void drain_pending_writes();
    void enqueue_write(int fd, std::string data, bool finish_request, bool close_after);
    void wakeup_loop();

    void dispatch_http_request(Connection& conn,
                               const std::string& method,
                               const std::string& target,
                               const std::string& headers,
                               const std::string& body);

    static std::string build_http_response(int status,
                                           const char* reason,
                                           const char* content_type,
                                           const std::string& body,
                                           bool keep_alive);

    ServerConfig cfg_;
    ContinuousScheduler scheduler_;
    std::unique_ptr<EventLoopBackend> backend_;

    int listen_fd_ = -1;
    int wakeup_fd_ = -1;
    std::uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::chrono::steady_clock::time_point start_time_;

    std::unordered_map<int, Connection> conns_;

    std::mutex pending_mu_;
    std::vector<PendingWrite> pending_writes_;
};

}  // namespace infer
