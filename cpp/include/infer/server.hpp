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
#include "infer/http_parser.hpp"

namespace infer {

// Serving event-loop backend selection (--backend epoll|io_uring).
enum class BackendKind { Epoll, IoUring };

// Result of probing whether the running kernel permits io_uring_setup.
struct IoUringProbe {
    bool available = false;
    int error_code = 0;  // errno from io_uring_setup when unavailable
};
IoUringProbe probe_io_uring() noexcept;

struct ServerConfig {
    std::string host = "127.0.0.1";
    std::uint16_t port = 8080;
    std::size_t max_connections = 4096;
    bool log_json = false;
    SchedulerConfig scheduler{};
    BackendKind backend = BackendKind::Epoll;
    bool sqpoll = false;  // request IORING_SETUP_SQPOLL (falls back to regular io_uring)
    // Slowloris / idle protection. A connection that sends no bytes for
    // idle_timeout_ms, or that has not finished sending its request headers
    // within header_timeout_ms (even if it keeps dripping bytes), or that has
    // not completed the whole request within request_timeout_ms, is closed
    // with 408 Request Timeout. 0 disables the respective timer.
    std::uint32_t idle_timeout_ms = 30000;
    std::uint32_t header_timeout_ms = 15000;
    std::uint32_t request_timeout_ms = 60000;
    HttpParseLimits parse_limits{};
};

// Clean readiness-based event-loop backend abstraction (implemented by epoll).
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
    ~InferenceServer();  // defined in server_uring.cpp (needs complete UringState)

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
        if (use_uring_) {
            return uring_sqpoll_ ? "io_uring-sqpoll" : "io_uring";
        }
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
        // io_uring completion-path state.
        bool recv_armed = false;     // a recv SQE is outstanding
        bool send_armed = false;     // a send SQE is outstanding
        bool peer_closed = false;    // peer half-closed; close once writes drain
        bool closing = false;        // close requested; waiting for outstanding CQEs
        int recv_buf_idx = -1;       // registered buffer used by outstanding recv (-1 = scratch)
        int send_buf_idx = -1;       // registered buffer used by outstanding send (-1 = scratch)
        std::size_t send_len = 0;    // bytes submitted in outstanding send
        std::unique_ptr<char[]> recv_scratch;
        std::unique_ptr<char[]> send_scratch;
        std::uint64_t generation = 0; // unique per accepted connection (fd numbers are reused)
        std::chrono::steady_clock::time_point last_activity{};
        std::chrono::steady_clock::time_point request_start{};
        bool request_pending = false;  // bytes of an unfinished request are buffered
        // In-flight generation for this connection; cancelled when the client disconnects.
        std::shared_ptr<std::atomic<bool>> active_cancel;
    };

    struct PendingWrite {
        int fd = -1;
        std::string payload;
        bool finish_request = false;
        bool close_after = false;
        std::uint64_t generation = 0;
    };

    void accept_connections();
    void handle_read(int fd);
    void process_read_buffer(int fd);
    void handle_write(int fd);
    void close_connection(int fd);
    void drain_pending_writes();
    void enqueue_write(int fd, std::uint64_t generation, std::string data, bool finish_request, bool close_after);
    void wakeup_loop();

    // io_uring completion-based path (implemented in cpp/src/server_uring.cpp).
    bool start_uring();
    void serve_uring();
    void uring_flush_writes(int fd);
    void uring_close_connection(int fd);
    void uring_teardown();
    void check_timeouts();
    void reject_request(int fd, int status, const char* reason, const std::string& message);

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
    std::uint64_t next_conn_generation_ = 1;

    bool use_uring_ = false;
    bool uring_sqpoll_ = false;
    std::string backend_detail_;
    struct UringState;
    std::unique_ptr<UringState> uring_;

public:
    // Human-readable description of the active backend and any fallback reason.
    [[nodiscard]] const std::string& backend_detail() const noexcept { return backend_detail_; }
    [[nodiscard]] bool using_io_uring() const noexcept { return use_uring_; }
};

}  // namespace infer
