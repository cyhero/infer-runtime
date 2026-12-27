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
	// OversizedLines counts lines longer than MaxLineBytes that were skipped.
	OversizedLines int `json:"oversized_lines"`
}

// MaxLineBytes is the largest log line retained; longer lines are skipped (counted
// in Summary.OversizedLines) instead of aborting the whole analysis.
const MaxLineBytes = 4 * 1024 * 1024

// readLine reads one '\n'-terminated line. If the line exceeds max bytes, the
// remainder is discarded and oversized=true is returned.
func readLine(br *bufio.Reader, max int) (line []byte, oversized bool, err error) {
	var buf []byte
	for {
		chunk, e := br.ReadSlice('\n')
		if len(buf)+len(chunk) > max+1 {
			oversized = true
			buf = nil
		}
		if !oversized {
			buf = append(buf, chunk...)
		}
		if e == bufio.ErrBufferFull {
			continue
		}
		if len(buf) > 0 && buf[len(buf)-1] == '\n' {
			buf = buf[:len(buf)-1]
		}
		if len(buf) > 0 && buf[len(buf)-1] == '\r' {
			buf = buf[:len(buf)-1]
		}
		return buf, oversized, e
	}
}

func Analyze(r io.Reader) (*Summary, error) {
	br := bufio.NewReaderSize(r, 64*1024)

	type rec struct {
		line int
		e    Entry
	}
	var records []rec
	var latencies []float64
	sum := &Summary{}

	lineNo := 0
	for {
		line, oversized, rerr := readLine(br, MaxLineBytes)
		if len(line) == 0 && !oversized && rerr != nil {
			if rerr != io.EOF {
				return nil, rerr
			}
			break
		}
		lineNo++
		sum.TotalLines++
		if oversized {
			sum.OversizedLines++
			if rerr != nil {
				if rerr != io.EOF {
					return nil, rerr
				}
				break
			}
			continue
		}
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
