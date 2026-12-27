package logs

import (
	"bufio"
	"encoding/json"
	"io"
	"math"
	"sort"
)

type Entry struct {
	Path      string  `json:"path"`
	Status    int     `json:"status"`
	LatencyMs float64 `json:"latency_ms"`
	Tokens    int     `json:"tokens"`
}

type Anomaly struct {
	Line      int     `json:"line"`
	Path      string  `json:"path"`
	Status    int     `json:"status"`
	LatencyMs float64 `json:"latency_ms"`
	Reason    string  `json:"reason"`
}

type Summary struct {
	TotalLines  int       `json:"total_lines"`
	Parsed      int       `json:"parsed"`
	Errors5xx   int       `json:"errors_5xx"`
	TotalTokens int       `json:"total_tokens"`
	P50Ms       float64   `json:"p50_ms"`
	P95Ms       float64   `json:"p95_ms"`
	P99Ms       float64   `json:"p99_ms"`
	Anomalies   []Anomaly `json:"anomalies"`
}

func Analyze(r io.Reader) (*Summary, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	type rec struct {
		line int
		e    Entry
	}
	var records []rec
	var latencies []float64
	sum := &Summary{}

	lineNo := 0
	for sc.Scan() {
		lineNo++
		sum.TotalLines++
		line := sc.Bytes()
		var e Entry
		if err := json.Unmarshal(line, &e); err != nil {
			continue
		}
		if e.Path == "" && e.Status == 0 && e.LatencyMs == 0 {
			continue
		}
		sum.Parsed++
		sum.TotalTokens += e.Tokens
		if e.Status >= 500 {
			sum.Errors5xx++
		}
		latencies = append(latencies, e.LatencyMs)
		records = append(records, rec{line: lineNo, e: e})
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(latencies) == 0 {
		return sum, nil
	}

	sorted := append([]float64(nil), latencies...)
	sort.Float64s(sorted)
	sum.P50Ms = pct(sorted, 0.50)
	sum.P95Ms = pct(sorted, 0.95)
	sum.P99Ms = pct(sorted, 0.99)

	spikeThresh := math.Max(sum.P50Ms*3.0, 50.0)
	for _, item := range records {
		if item.e.Status >= 500 {
			sum.Anomalies = append(sum.Anomalies, Anomaly{
				Line: item.line, Path: item.e.Path, Status: item.e.Status,
				LatencyMs: item.e.LatencyMs, Reason: "5xx server error",
			})
		} else if item.e.LatencyMs > spikeThresh {
			sum.Anomalies = append(sum.Anomalies, Anomaly{
				Line: item.line, Path: item.e.Path, Status: item.e.Status,
				LatencyMs: item.e.LatencyMs, Reason: "tail latency spike (>3x P50)",
			})
		}
	}
	return sum, nil
}

func pct(sorted []float64, p float64) float64 {
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}
