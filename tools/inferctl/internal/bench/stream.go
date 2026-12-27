package bench

import (
	"bufio"
	"bytes"
	"context"
	"io"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// StreamConfig configures the SSE streaming benchmark.
type StreamConfig struct {
	URL         string
	Bodies      []string // request bodies, handed out round-robin; each should set "stream":true
	Concurrency int
	Duration    time.Duration
	Timeout     time.Duration
}

// StreamResult holds client-observed streaming metrics.
//
// TTFT is measured from just before the request is written to the arrival of
// the first SSE "data:" token event. TPOT is, per request, (time of last token
// event - time of first token event) / (tokens - 1); requests with fewer than
// two tokens are excluded from TPOT percentiles. E2E covers the full stream
// until the connection is closed by the server.
type StreamResult struct {
	URL           string        `json:"url"`
	Concurrency   int           `json:"concurrency"`
	DurationSec   float64       `json:"duration_sec"`
	TotalReqs     int64         `json:"total_reqs"`
	SuccessReqs   int64         `json:"success_reqs"`
	ErrorReqs     int64         `json:"error_reqs"`
	RPS           float64       `json:"rps"`
	OutputTokens  int64         `json:"output_tokens"`
	OutputTokPerS float64       `json:"output_tokens_per_sec"`
	Bodies        int           `json:"bodies"`
	TTFTSamples   int           `json:"ttft_samples"`
	TTFTP50Ms     float64       `json:"ttft_p50_ms"`
	TTFTP95Ms     float64       `json:"ttft_p95_ms"`
	TTFTP99Ms     float64       `json:"ttft_p99_ms"`
	TPOTSamples   int           `json:"tpot_samples"`
	TPOTP50Ms     float64       `json:"tpot_p50_ms"`
	TPOTP95Ms     float64       `json:"tpot_p95_ms"`
	TPOTP99Ms     float64       `json:"tpot_p99_ms"`
	E2EP50Ms      float64       `json:"e2e_p50_ms"`
	E2EP95Ms      float64       `json:"e2e_p95_ms"`
	E2EP99Ms      float64       `json:"e2e_p99_ms"`
	StatusCodes   map[int]int64 `json:"status_codes"`
}

// LoadBodies reads newline-delimited request bodies (blank lines and lines
// starting with '#' are skipped).
func LoadBodies(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		out = append(out, line)
	}
	return out, sc.Err()
}

type sseOutcome struct {
	tokens   int
	ttft     time.Duration
	last     time.Duration
	done     bool
	sawError bool
}

// parseSSE consumes an SSE completion stream, timestamping token events.
func parseSSE(r io.Reader, t0 time.Time) (sseOutcome, error) {
	var out sseOutcome
	br := bufio.NewReaderSize(r, 16*1024)
	for {
		line, err := br.ReadBytes('\n')
		if len(line) > 0 {
			trim := bytes.TrimRight(line, "\r\n")
			if bytes.HasPrefix(trim, []byte("data:")) {
				payload := bytes.TrimSpace(trim[len("data:"):])
				now := time.Since(t0)
				switch {
				case bytes.Equal(payload, []byte("[DONE]")):
					out.done = true
				case bytes.Contains(payload, []byte("\"error\"")):
					out.sawError = true
				case bytes.Contains(payload, []byte("\"token_id\"")):
					if out.tokens == 0 {
						out.ttft = now
					}
					out.tokens++
					out.last = now
				}
			}
		}
		if err != nil {
			if err == io.EOF {
				return out, nil
			}
			return out, err
		}
	}
}

// RunStream runs a closed-loop streaming (SSE) load test.
func RunStream(ctx context.Context, cfg StreamConfig) (*StreamResult, error) {
	if cfg.Concurrency <= 0 {
		cfg.Concurrency = 8
	}
	if cfg.Duration <= 0 {
		cfg.Duration = 3 * time.Second
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 30 * time.Second
	}
	if len(cfg.Bodies) == 0 {
		cfg.Bodies = []string{`{"prompt":"infer runtime","max_tokens":16,"stream":true}`}
	}

	transport := &http.Transport{
		MaxIdleConns:        cfg.Concurrency * 2,
		MaxIdleConnsPerHost: cfg.Concurrency * 2,
		IdleConnTimeout:     30 * time.Second,
		DisableCompression:  true,
	}
	client := &http.Client{Transport: transport, Timeout: cfg.Timeout}
	defer transport.CloseIdleConnections()

	runCtx, cancel := context.WithTimeout(ctx, cfg.Duration)
	defer cancel()

	var totalReqs, okReqs, errReqs, outTokens int64
	var nextBody int64
	var mu sync.Mutex
	var ttfts, tpots, e2es []float64
	statusCodes := make(map[int]int64)

	start := time.Now()
	var wg sync.WaitGroup
	for w := 0; w < cfg.Concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var lTTFT, lTPOT, lE2E []float64
			lCodes := make(map[int]int64)
			for runCtx.Err() == nil {
				idx := atomic.AddInt64(&nextBody, 1) - 1
				body := cfg.Bodies[int(idx%int64(len(cfg.Bodies)))]
				req, err := http.NewRequestWithContext(runCtx, http.MethodPost, cfg.URL, strings.NewReader(body))
				if err != nil {
					atomic.AddInt64(&errReqs, 1)
					continue
				}
				req.Header.Set("Content-Type", "application/json")
				req.Header.Set("Accept", "text/event-stream")
				t0 := time.Now()
				resp, err := client.Do(req)
				if err != nil {
					if runCtx.Err() != nil {
						break
					}
					atomic.AddInt64(&totalReqs, 1)
					atomic.AddInt64(&errReqs, 1)
					continue
				}
				out, rerr := parseSSE(resp.Body, t0)
				resp.Body.Close()
				e2e := time.Since(t0)
				if runCtx.Err() != nil && (rerr != nil || !out.done) {
					// Request was cut off by the measurement window; do not count it.
					break
				}
				atomic.AddInt64(&totalReqs, 1)
				lCodes[resp.StatusCode]++
				if resp.StatusCode != http.StatusOK || rerr != nil || !out.done || out.sawError || out.tokens == 0 {
					atomic.AddInt64(&errReqs, 1)
					continue
				}
				atomic.AddInt64(&okReqs, 1)
				atomic.AddInt64(&outTokens, int64(out.tokens))
				lTTFT = append(lTTFT, ms(out.ttft))
				lE2E = append(lE2E, ms(e2e))
				if out.tokens > 1 {
					lTPOT = append(lTPOT, ms(out.last-out.ttft)/float64(out.tokens-1))
				}
			}
			mu.Lock()
			ttfts = append(ttfts, lTTFT...)
			tpots = append(tpots, lTPOT...)
			e2es = append(e2es, lE2E...)
			for c, n := range lCodes {
				statusCodes[c] += n
			}
			mu.Unlock()
		}()
	}
	wg.Wait()
	elapsed := time.Since(start).Seconds()
	if elapsed <= 0 {
		elapsed = 0.001
	}
	sort.Float64s(ttfts)
	sort.Float64s(tpots)
	sort.Float64s(e2es)
	return &StreamResult{
		URL:           cfg.URL,
		Concurrency:   cfg.Concurrency,
		DurationSec:   elapsed,
		TotalReqs:     totalReqs,
		SuccessReqs:   okReqs,
		ErrorReqs:     errReqs,
		RPS:           float64(okReqs) / elapsed,
		OutputTokens:  outTokens,
		OutputTokPerS: float64(outTokens) / elapsed,
		Bodies:        len(cfg.Bodies),
		TTFTSamples:   len(ttfts),
		TTFTP50Ms:     pct(ttfts, 0.50),
		TTFTP95Ms:     pct(ttfts, 0.95),
		TTFTP99Ms:     pct(ttfts, 0.99),
		TPOTSamples:   len(tpots),
		TPOTP50Ms:     pct(tpots, 0.50),
		TPOTP95Ms:     pct(tpots, 0.95),
		TPOTP99Ms:     pct(tpots, 0.99),
		E2EP50Ms:      pct(e2es, 0.50),
		E2EP95Ms:      pct(e2es, 0.95),
		E2EP99Ms:      pct(e2es, 0.99),
		StatusCodes:   statusCodes,
	}, nil
}

func ms(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e6 }
