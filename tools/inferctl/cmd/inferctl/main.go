package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/cyhero/infer-runtime/tools/inferctl/internal/bench"
	"github.com/cyhero/infer-runtime/tools/inferctl/internal/binsize"
	"github.com/cyhero/infer-runtime/tools/inferctl/internal/logs"
	"github.com/cyhero/infer-runtime/tools/inferctl/internal/preflight"
)

const version = "0.5.0"

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "bench":
		cmdBench(os.Args[2:])
	case "logs":
		cmdLogs(os.Args[2:])
	case "binsize":
		cmdBinsize(os.Args[2:])
	case "preflight":
		cmdPreflight(os.Args[2:])
	case "version", "-v", "--version":
		fmt.Printf("inferctl %s\n", version)
	default:
		usage()
		os.Exit(2)
	}
}

func usage() {
	fmt.Println(`inferctl — Unified Operations & Preflight CLI for infer-runtime
Usage:
  inferctl bench     -url http://127.0.0.1:8080/v1/completions [-body '{...}'] [-c 16] [-d 5s] [--html report.html] [--baseline base.json]
  inferctl bench     -stream -url http://127.0.0.1:8080/v1/completions [-bodies-file prompts.jsonl] [-c 16] [-d 5s] [--json]  (client TTFT/TPOT)
  inferctl logs      -file serving.jsonl [--json]
  inferctl binsize   -bin ./build-release/infer_server [-top 12] [--json]
  inferctl preflight -dir . [--tls host:443] [--sarif out.sarif] [--html out.html]
  inferctl version`)
}

func cmdBench(args []string) {
	fs := flag.NewFlagSet("bench", flag.ExitOnError)
	url := fs.String("url", "http://127.0.0.1:8080/healthz", "target URL")
	method := fs.String("method", "", "HTTP method (default GET, or POST when -body set)")
	body := fs.String("body", "", "request JSON body")
	conc := fs.Int("c", 16, "concurrency")
	dur := fs.Duration("d", 3*time.Second, "duration")
	savePath := fs.String("save", "", "save JSON result path")
	basePath := fs.String("baseline", "", "compare against baseline JSON")
	maxReg := fs.Float64("max-p99-regression", 25.0, "max allowed P99 regression %")
	htmlPath := fs.String("html", "", "write offline SVG HTML report")
	asJSON := fs.Bool("json", false, "output JSON")
	stream := fs.Bool("stream", false, "SSE streaming mode: measure client-side TTFT/TPOT")
	bodiesFile := fs.String("bodies-file", "", "streaming mode: newline-delimited JSON request bodies, sent round-robin")
	_ = fs.Parse(args)

	if *stream {
		var bodies []string
		if *bodiesFile != "" {
			var err error
			bodies, err = bench.LoadBodies(*bodiesFile)
			if err != nil {
				fmt.Fprintf(os.Stderr, "bodies-file error: %v\n", err)
				os.Exit(1)
			}
			if len(bodies) == 0 {
				fmt.Fprintln(os.Stderr, "bodies-file contains no request bodies")
				os.Exit(1)
			}
		} else if *body != "" {
			bodies = []string{*body}
		}
		sres, err := bench.RunStream(context.Background(), bench.StreamConfig{
			URL: *url, Bodies: bodies, Concurrency: *conc, Duration: *dur,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "bench error: %v\n", err)
			os.Exit(1)
		}
		if *savePath != "" {
			b, _ := json.MarshalIndent(sres, "", "  ")
			_ = os.WriteFile(*savePath, append(b, '\n'), 0644)
		}
		if *asJSON {
			b, _ := json.MarshalIndent(sres, "", "  ")
			fmt.Println(string(b))
		} else {
			fmt.Printf("inferctl bench (stream) | %s | c=%d | %.2fs | bodies=%d\n", sres.URL, sres.Concurrency, sres.DurationSec, sres.Bodies)
			fmt.Printf("  Throughput : %.1f req/s, %.1f output tok/s (%d ok, %d err)\n", sres.RPS, sres.OutputTokPerS, sres.SuccessReqs, sres.ErrorReqs)
			fmt.Printf("  TTFT ms    : p50=%.3f  p95=%.3f  p99=%.3f\n", sres.TTFTP50Ms, sres.TTFTP95Ms, sres.TTFTP99Ms)
			fmt.Printf("  TPOT ms    : p50=%.3f  p95=%.3f  p99=%.3f\n", sres.TPOTP50Ms, sres.TPOTP95Ms, sres.TPOTP99Ms)
			fmt.Printf("  E2E ms     : p50=%.3f  p95=%.3f  p99=%.3f\n", sres.E2EP50Ms, sres.E2EP95Ms, sres.E2EP99Ms)
		}
		if sres.SuccessReqs == 0 {
			os.Exit(1)
		}
		return
	}

	res, err := bench.Run(context.Background(), bench.Config{
		URL: *url, Method: *method, Body: *body, Concurrency: *conc, Duration: *dur,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "bench error: %v\n", err)
		os.Exit(1)
	}
	if *savePath != "" {
		_ = bench.SaveJSON(*savePath, res)
	}
	if *htmlPath != "" {
		_ = os.WriteFile(*htmlPath, []byte(bench.RenderHTML(res)), 0644)
	}
	if *asJSON {
		b, _ := json.MarshalIndent(res, "", "  ")
		fmt.Println(string(b))
	} else {
		fmt.Printf("inferctl bench | %s %s | c=%d | %.2fs\n", res.Method, res.URL, res.Concurrency, res.DurationSec)
		fmt.Printf("  Throughput : %.1f req/s (%d ok, %d err)\n", res.RPS, res.SuccessReqs, res.ErrorReqs)
		fmt.Printf("  Latency ms : mean=%.2f  p50=%.2f  p95=%.2f  p99=%.2f  max=%.2f\n",
			res.MeanMs, res.P50Ms, res.P95Ms, res.P99Ms, res.MaxMs)
	}
	if *basePath != "" {
		base, err := bench.LoadJSON(*basePath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "baseline load error: %v\n", err)
			os.Exit(1)
		}
		ok, msg := bench.CheckRegression(res, base, *maxReg)
		fmt.Printf("  Gate       : %s\n", msg)
		if !ok {
			os.Exit(1)
		}
	}
}

func cmdLogs(args []string) {
	fs := flag.NewFlagSet("logs", flag.ExitOnError)
	file := fs.String("file", "", "JSONL serving log file (defaults to stdin)")
	asJSON := fs.Bool("json", false, "output JSON")
	_ = fs.Parse(args)

	r := os.Stdin
	if *file != "" {
		f, err := os.Open(*file)
		if err != nil {
			fmt.Fprintf(os.Stderr, "open log error: %v\n", err)
			os.Exit(1)
		}
		defer f.Close()
		r = f
	}
	sum, err := logs.Analyze(r)
	if err != nil {
		fmt.Fprintf(os.Stderr, "logs error: %v\n", err)
		os.Exit(1)
	}
	if *asJSON {
		b, _ := json.MarshalIndent(sum, "", "  ")
		fmt.Println(string(b))
		return
	}
	fmt.Printf("inferctl logs | parsed=%d/%d | 5xx=%d | tokens=%d\n",
		sum.Parsed, sum.TotalLines, sum.Errors5xx, sum.TotalTokens)
	fmt.Printf("  Latency ms : p50=%.2f  p95=%.2f  p99=%.2f | anomalies=%d\n",
		sum.P50Ms, sum.P95Ms, sum.P99Ms, len(sum.Anomalies))
}

func cmdBinsize(args []string) {
	fs := flag.NewFlagSet("binsize", flag.ExitOnError)
	bin := fs.String("bin", "", "path to ELF binary")
	topN := fs.Int("top", 10, "top N symbols")
	asJSON := fs.Bool("json", false, "output JSON")
	_ = fs.Parse(args)
	if *bin == "" {
		fmt.Fprintln(os.Stderr, "missing -bin path")
		os.Exit(2)
	}
	rep, err := binsize.AnalyzeELF(*bin, *topN)
	if err != nil {
		fmt.Fprintf(os.Stderr, "binsize error: %v\n", err)
		os.Exit(1)
	}
	if *asJSON {
		b, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Println(string(b))
		return
	}
	fmt.Printf("inferctl binsize | %s | arch=%s | size=%d bytes (%.1f KiB)\n",
		rep.Path, rep.Arch, rep.FileBytes, float64(rep.FileBytes)/1024.0)
	fmt.Println("  Top Sections:")
	for i, s := range rep.Sections {
		if i >= 6 {
			break
		}
		fmt.Printf("    %-18s %8d B  (%s)\n", s.Name, s.Size, s.Type)
	}
	if len(rep.TopSymbols) > 0 {
		fmt.Println("  Top Symbols:")
		for _, s := range rep.TopSymbols {
			fmt.Printf("    %8d B  %s\n", s.Size, s.Name)
		}
	}
}

func cmdPreflight(args []string) {
	fs := flag.NewFlagSet("preflight", flag.ExitOnError)
	dir := fs.String("dir", ".", "directory to scan")
	tlsAddr := fs.String("tls", "", "optional TLS endpoint host:port to probe")
	sarifPath := fs.String("sarif", "", "write SARIF 2.1.0 report")
	htmlPath := fs.String("html", "", "write offline HTML report")
	_ = fs.Parse(args)

	findings, err := preflight.ScanDir(*dir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "preflight scan error: %v\n", err)
		os.Exit(1)
	}
	if *tlsAddr != "" {
		findings = append(findings, preflight.ProbeTLS(*tlsAddr, 3*time.Second)...)
	}
	if *sarifPath != "" {
		b, _ := preflight.ToSARIF(findings)
		_ = os.WriteFile(*sarifPath, b, 0644)
	}
	if *htmlPath != "" {
		_ = os.WriteFile(*htmlPath, []byte(preflight.RenderHTML(findings)), 0644)
	}
	fmt.Printf("inferctl preflight | dir=%s | findings=%d\n", *dir, len(findings))
	for _, f := range findings {
		fmt.Printf("  [%s] %-7s (%s) %s:%d — %s\n", f.Severity, f.RuleID, f.Category, f.File, f.Line, f.Message)
	}
}
