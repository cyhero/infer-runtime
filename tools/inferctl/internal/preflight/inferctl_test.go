package preflight_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/cyhero/infer-runtime/tools/inferctl/internal/bench"
	"github.com/cyhero/infer-runtime/tools/inferctl/internal/binsize"
	"github.com/cyhero/infer-runtime/tools/inferctl/internal/logs"
	"github.com/cyhero/infer-runtime/tools/inferctl/internal/preflight"
)

func TestBenchAndRegressionGate(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()

	res, err := bench.Run(context.Background(), bench.Config{
		URL: srv.URL, Concurrency: 4, Duration: 250 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("bench.Run: %v", err)
	}
	if res.SuccessReqs == 0 || res.RPS <= 0 {
		t.Fatalf("expected successful requests, got %+v", res)
	}
	ok, _ := bench.CheckRegression(res, &bench.Result{P99Ms: res.P99Ms * 2}, 10.0)
	if !ok {
		t.Fatalf("expected regression gate pass")
	}
	if !strings.Contains(bench.RenderHTML(res), "<svg") {
		t.Fatalf("expected SVG chart in HTML report")
	}
}

func TestLogsAnalyzer(t *testing.T) {
	sample := strings.Join([]string{
		`{"path":"/v1/completions","status":200,"latency_ms":2.1,"tokens":8}`,
		`{"path":"/v1/completions","status":200,"latency_ms":2.4,"tokens":8}`,
		`{"path":"/v1/completions","status":200,"latency_ms":2.0,"tokens":8}`,
		`{"path":"/v1/completions","status":200,"latency_ms":120.5,"tokens":8}`,
		`{"path":"/v1/completions","status":503,"latency_ms":1.0,"tokens":0}`,
	}, "\n")
	sum, err := logs.Analyze(strings.NewReader(sample))
	if err != nil {
		t.Fatalf("logs.Analyze: %v", err)
	}
	if sum.Parsed != 5 || sum.Errors5xx != 1 || len(sum.Anomalies) != 2 {
		t.Fatalf("unexpected log summary: %+v", sum)
	}
}

func TestBinsizeOnSelf(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	rep, err := binsize.AnalyzeELF(exe, 5)
	if err != nil {
		t.Fatalf("AnalyzeELF: %v", err)
	}
	if rep.FileBytes <= 0 || len(rep.Sections) == 0 {
		t.Fatalf("unexpected ELF report: %+v", rep)
	}
}

func TestPreflightAndSARIF(t *testing.T) {
	dir := t.TempDir()
	_ = os.WriteFile(filepath.Join(dir, "Dockerfile"), []byte("FROM ubuntu:latest\nRUN echo hi\n"), 0644)
	_ = os.WriteFile(filepath.Join(dir, "infer.service"), []byte("[Service]\nUser=root\nExecStart=/usr/bin/infer_server\n"), 0644)
	_ = os.WriteFile(filepath.Join(dir, "nginx.conf"), []byte("server { ssl_protocols TLSv1 TLSv1.2; }\n"), 0644)
	_ = os.WriteFile(filepath.Join(dir, "deploy.yaml"), []byte("apiVersion: apps/v1\nkind: Deployment\nspec:\n  privileged: true\n"), 0644)

	findings, err := preflight.ScanDir(dir)
	if err != nil {
		t.Fatalf("ScanDir: %v", err)
	}
	if len(findings) < 6 {
		t.Fatalf("expected >=6 findings across docker/systemd/nginx/k8s, got %d: %+v", len(findings), findings)
	}
	sarif, err := preflight.ToSARIF(findings)
	if err != nil || !strings.Contains(string(sarif), `"version": "2.1.0"`) {
		t.Fatalf("invalid SARIF output")
	}
	htmlOut := preflight.RenderHTML(findings)
	if !strings.Contains(htmlOut, "DOCK001") || !strings.Contains(htmlOut, "UNIT001") {
		t.Fatalf("missing findings in HTML")
	}
}
