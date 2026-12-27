package bench

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"html"
	"io"
	"math"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type Config struct {
	URL         string
	Method      string
	Body        string
	ContentType string
	Concurrency int
	Duration    time.Duration
	Timeout     time.Duration
}

type Result struct {
	URL         string        `json:"url"`
	Method      string        `json:"method"`
	Concurrency int           `json:"concurrency"`
	DurationSec float64       `json:"duration_sec"`
	TotalReqs   int64         `json:"total_reqs"`
	SuccessReqs int64         `json:"success_reqs"`
	ErrorReqs   int64         `json:"error_reqs"`
	RPS         float64       `json:"rps"`
	BytesRead   int64         `json:"bytes_read"`
	P50Ms       float64       `json:"p50_ms"`
	P95Ms       float64       `json:"p95_ms"`
	P99Ms       float64       `json:"p99_ms"`
	MaxMs       float64       `json:"max_ms"`
	MeanMs      float64       `json:"mean_ms"`
	StatusCodes map[int]int64 `json:"status_codes"`
}

func Run(ctx context.Context, cfg Config) (*Result, error) {
	if cfg.Concurrency <= 0 {
		cfg.Concurrency = 8
	}
	if cfg.Duration <= 0 {
		cfg.Duration = 3 * time.Second
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 5 * time.Second
	}
	if cfg.Method == "" {
		if cfg.Body != "" {
			cfg.Method = http.MethodPost
		} else {
			cfg.Method = http.MethodGet
		}
	}
	if cfg.ContentType == "" && cfg.Body != "" {
		cfg.ContentType = "application/json"
	}

	transport := &http.Transport{
		MaxIdleConns:        cfg.Concurrency * 2,
		MaxIdleConnsPerHost: cfg.Concurrency * 2,
		IdleConnTimeout:     30 * time.Second,
	}
	client := &http.Client{Transport: transport, Timeout: cfg.Timeout}

	runCtx, cancel := context.WithTimeout(ctx, cfg.Duration)
	defer cancel()

	var totalReqs, okReqs, errReqs, bytesRead int64
	var mu sync.Mutex
	latencies := make([]float64, 0, 4096)
	statusCodes := make(map[int]int64)

	start := time.Now()
	var wg sync.WaitGroup
	for w := 0; w < cfg.Concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			localLat := make([]float64, 0, 512)
			localCodes := make(map[int]int64)
			bodyBytes := []byte(cfg.Body)

			for {
				if runCtx.Err() != nil {
					break
				}
				var bodyReader io.Reader
				if len(bodyBytes) > 0 {
					bodyReader = bytes.NewReader(bodyBytes)
				}
				req, err := http.NewRequestWithContext(runCtx, cfg.Method, cfg.URL, bodyReader)
				if err != nil {
					atomic.AddInt64(&errReqs, 1)
					continue
				}
				if cfg.ContentType != "" {
					req.Header.Set("Content-Type", cfg.ContentType)
				}
				t0 := time.Now()
				resp, err := client.Do(req)
				latMs := float64(time.Since(t0).Microseconds()) / 1000.0
				if err != nil {
					if runCtx.Err() != nil {
						break
					}
					atomic.AddInt64(&totalReqs, 1)
					atomic.AddInt64(&errReqs, 1)
					continue
				}
				n, _ := io.Copy(io.Discard, resp.Body)
				resp.Body.Close()

				atomic.AddInt64(&totalReqs, 1)
				atomic.AddInt64(&bytesRead, n)
				localCodes[resp.StatusCode]++
				if resp.StatusCode >= 200 && resp.StatusCode < 400 {
					atomic.AddInt64(&okReqs, 1)
					localLat = append(localLat, latMs)
				} else {
					atomic.AddInt64(&errReqs, 1)
				}
			}

			mu.Lock()
			latencies = append(latencies, localLat...)
			for code, cnt := range localCodes {
				statusCodes[code] += cnt
			}
			mu.Unlock()
		}()
	}
	wg.Wait()
	elapsed := time.Since(start).Seconds()
	if elapsed <= 0 {
		elapsed = 0.001
	}

	res := &Result{
		URL:         cfg.URL,
		Method:      cfg.Method,
		Concurrency: cfg.Concurrency,
		DurationSec: elapsed,
		TotalReqs:   totalReqs,
		SuccessReqs: okReqs,
		ErrorReqs:   errReqs,
		RPS:         float64(okReqs) / elapsed,
		BytesRead:   bytesRead,
		StatusCodes: statusCodes,
	}

	if len(latencies) > 0 {
		sort.Float64s(latencies)
		var sum float64
		for _, v := range latencies {
			sum += v
		}
		res.MeanMs = sum / float64(len(latencies))
		res.P50Ms = pct(latencies, 0.50)
		res.P95Ms = pct(latencies, 0.95)
		res.P99Ms = pct(latencies, 0.99)
		res.MaxMs = latencies[len(latencies)-1]
	}
	return res, nil
}

func pct(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func CheckRegression(cur, base *Result, maxP99IncreasePct float64) (bool, string) {
	if base == nil || base.P99Ms <= 0 {
		return true, "no baseline"
	}
	deltaPct := ((cur.P99Ms - base.P99Ms) / base.P99Ms) * 100.0
	if deltaPct > maxP99IncreasePct {
		return false, fmt.Sprintf("P99 regressed by +%.1f%% (%.2fms -> %.2fms, limit %.1f%%)",
			deltaPct, base.P99Ms, cur.P99Ms, maxP99IncreasePct)
	}
	return true, fmt.Sprintf("P99 delta %+.1f%% (%.2fms -> %.2fms)", deltaPct, base.P99Ms, cur.P99Ms)
}

func SaveJSON(path string, r *Result) error {
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0644)
}

func LoadJSON(path string) (*Result, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var r Result
	if err := json.Unmarshal(b, &r); err != nil {
		return nil, err
	}
	return &r, nil
}

func RenderHTML(r *Result) string {
	maxVal := math.Max(r.MaxMs, 0.001)
	bar := func(label string, val float64, y int, color string) string {
		w := int((val / maxVal) * 320.0)
		if w < 4 {
			w = 4
		}
		return fmt.Sprintf(`<text x="10" y="%d" fill="#e2e8f0" font-size="13">%s</text><rect x="70" y="%d" width="%d" height="20" rx="4" fill="%s"/><text x="%d" y="%d" fill="#cbd5e1" font-size="12">%.2f ms</text>`,
			y+15, html.EscapeString(label), y, w, color, 78+w, y+15, val)
	}
	var sb strings.Builder
	sb.WriteString(`<!DOCTYPE html><html><head><meta charset="utf-8"><title>inferctl bench report</title><style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px;max-width:780px;margin:auto}.card{background:#1e293b;border-radius:10px;padding:18px;margin-bottom:16px}.kpi{display:flex;gap:24px;flex-wrap:wrap}.k b{font-size:22px;color:#38bdf8;display:block}</style></head><body>`)
	sb.WriteString(fmt.Sprintf(`<h1>inferctl bench — %s %s</h1>`, html.EscapeString(r.Method), html.EscapeString(r.URL)))
	sb.WriteString(fmt.Sprintf(`<div class="card kpi"><div class="k"><span>Throughput</span><b>%.1f req/s</b></div><div class="k"><span>Success / Total</span><b>%d / %d</b></div><div class="k"><span>P50</span><b>%.2f ms</b></div><div class="k"><span>P99</span><b>%.2f ms</b></div></div>`,
		r.RPS, r.SuccessReqs, r.TotalReqs, r.P50Ms, r.P99Ms))
	sb.WriteString(`<div class="card"><h3>Latency Percentiles</h3><svg width="480" height="140">`)
	sb.WriteString(bar("P50", r.P50Ms, 10, "#22c55e"))
	sb.WriteString(bar("P95", r.P95Ms, 42, "#eab308"))
	sb.WriteString(bar("P99", r.P99Ms, 74, "#f97316"))
	sb.WriteString(bar("Max", r.MaxMs, 106, "#ef4444"))
	sb.WriteString(`</svg></div></body></html>`)
	return sb.String()
}
