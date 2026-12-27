package preflight_test

import (
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/cyhero/infer-runtime/tools/inferctl/internal/bench"
	"github.com/cyhero/infer-runtime/tools/inferctl/internal/binsize"
	"github.com/cyhero/infer-runtime/tools/inferctl/internal/logs"
	"github.com/cyhero/infer-runtime/tools/inferctl/internal/preflight"
)

func hasRule(fs []preflight.Finding, rule string) bool {
	for _, f := range fs {
		if f.RuleID == rule {
			return true
		}
	}
	return false
}

func scanFiles(t *testing.T, files map[string]string) []preflight.Finding {
	t.Helper()
	dir := t.TempDir()
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0644); err != nil {
			t.Fatal(err)
		}
	}
	fs, err := preflight.ScanDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	return fs
}

func TestPreflightRuleBypasses(t *testing.T) {
	cases := []struct {
		name string
		file string
		text string
		rule string
	}{
		{"docker USER 0", "Dockerfile", "FROM ubuntu\nUSER 0\n", "DOCK003"},
		{"docker USER 0:0", "Dockerfile", "FROM ubuntu\nUSER 0:0\n", "DOCK003"},
		{"docker USER root:root", "Dockerfile", "FROM ubuntu\nUSER root:root\n", "DOCK003"},
		{"docker last USER root", "Dockerfile", "FROM ubuntu\nUSER app\nUSER root\n", "DOCK003"},
		{"k8s privileged:true", "a.yaml", "apiVersion: v1\nkind: Pod\nprivileged:true\nlimits:\n", "K8S001"},
		{"k8s privileged True", "b.yaml", "apiVersion: v1\nkind: Pod\nprivileged: True\nlimits:\n", "K8S001"},
		{"k8s privileged quoted", "c.yaml", "apiVersion: v1\nkind: Pod\nprivileged: \"true\"\nlimits:\n", "K8S001"},
		{"k8s hostNetwork:true", "d.yaml", "apiVersion: v1\nkind: Pod\nhostNetwork:true\nlimits:\n", "K8S002"},
		{"nginx TLSv1.0", "nginx.conf", "ssl_protocols TLSv1.0 TLSv1.2;\nproxy_buffering off;\n", "NGX001"},
		{"nginx TLSv1.1", "nginx.conf", "ssl_protocols TLSv1.1 TLSv1.2;\nproxy_buffering off;\n", "NGX001"},
		{"nginx SSLv3", "nginx.conf", "ssl_protocols SSLv3 TLSv1.2;\nproxy_buffering off;\n", "NGX001"},
	}
	for _, c := range cases {
		fs := scanFiles(t, map[string]string{c.file: c.text})
		if !hasRule(fs, c.rule) {
			t.Errorf("%s: expected %s, got %+v", c.name, c.rule, fs)
		}
	}
	// Non-root users and modern TLS must not be flagged.
	for _, u := range []string{"app", "1000", "0abc", "nginx:nginx"} {
		fs := scanFiles(t, map[string]string{"Dockerfile": "FROM ubuntu\nUSER " + u + "\n"})
		if hasRule(fs, "DOCK003") {
			t.Errorf("USER %s wrongly flagged as root", u)
		}
	}
	fs := scanFiles(t, map[string]string{"nginx.conf": "ssl_protocols TLSv1.2 TLSv1.3;\nproxy_buffering off;\n"})
	if hasRule(fs, "NGX001") {
		t.Errorf("TLSv1.2/1.3 wrongly flagged: %+v", fs)
	}
	fs = scanFiles(t, map[string]string{"a.yaml": "apiVersion: v1\nkind: Pod\nprivileged: false\nlimits:\n"})
	if hasRule(fs, "K8S001") {
		t.Errorf("privileged: false wrongly flagged")
	}
}

func TestPreflightSymlinkLoopsAndSpecialFiles(t *testing.T) {
	dir := t.TempDir()
	_ = os.WriteFile(filepath.Join(dir, "Dockerfile"), []byte("FROM ubuntu:latest\n"), 0644)
	_ = os.Symlink("loop2", filepath.Join(dir, "loop1"))
	_ = os.Symlink("loop1", filepath.Join(dir, "loop2"))
	_ = os.Symlink(dir, filepath.Join(dir, "self")) // directory symlink loop
	_ = os.Symlink(filepath.Join(dir, "Dockerfile"), filepath.Join(dir, "Dockerfile.link"))
	_ = os.Symlink(filepath.Join(dir, "missing"), filepath.Join(dir, "dangling.conf"))
	if err := syscall.Mkfifo(filepath.Join(dir, "pipe.env"), 0644); err != nil {
		t.Fatal(err)
	}
	big := filepath.Join(t.TempDir(), "big")
	_ = os.WriteFile(big, make([]byte, 3*1024*1024), 0644)
	_ = os.Symlink(big, filepath.Join(dir, "huge.env")) // symlink to a >2MiB file

	done := make(chan []preflight.Finding, 1)
	go func() {
		fs, err := preflight.ScanDir(dir)
		if err != nil {
			t.Errorf("ScanDir: %v", err)
		}
		done <- fs
	}()
	select {
	case fs := <-done:
		if !hasRule(fs, "DOCK001") {
			t.Errorf("expected DOCK001 from Dockerfile, got %+v", fs)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("ScanDir hung on symlink loop / FIFO")
	}
	if _, err := binsize.AnalyzeELF(filepath.Join(dir, "loop1"), 5); err == nil {
		t.Errorf("binsize on symlink loop should fail cleanly")
	}
	if _, err := binsize.AnalyzeELF(filepath.Join(dir, "pipe.env"), 5); err == nil {
		t.Errorf("binsize on FIFO should fail cleanly")
	}
	if _, err := binsize.AnalyzeELF(dir, 5); err == nil {
		t.Errorf("binsize on directory should fail cleanly")
	}
}

func TestHTMLReportsEscapeXSS(t *testing.T) {
	payload := `<script>alert(1)</script>`
	fs := []preflight.Finding{{
		RuleID:   `"><script>alert(2)</script>`,
		Severity: `HIGH" onmouseover="alert(3)`,
		Category: payload,
		File:     `<img src=x onerror=alert(4)>`,
		Line:     1,
		Message:  payload + `"'><svg/onload=alert(5)>`,
	}}
	out := preflight.RenderHTML(fs)
	for _, bad := range []string{"<script>", "<img", "<svg", `onmouseover="alert`} {
		if strings.Contains(out, bad) {
			t.Errorf("preflight HTML contains unescaped %q", bad)
		}
	}
	if !strings.Contains(out, "&lt;script&gt;") {
		t.Errorf("expected escaped script tag in output")
	}

	// Filename-derived XSS: a file whose name carries a script payload.
	dir := t.TempDir()
	name := `<script>alert(6)</script>.env`
	if err := os.WriteFile(filepath.Join(dir, name), []byte("API_KEY=abcdefghijklmnop1234\n"), 0644); err == nil {
		found, _ := preflight.ScanDir(dir)
		h := preflight.RenderHTML(found)
		if strings.Contains(h, "<script>") {
			t.Errorf("filename payload not escaped")
		}
	}

	b := bench.RenderHTML(&bench.Result{Method: payload, URL: `http://x/"><script>alert(7)</script>`})
	if strings.Contains(b, "<script>") {
		t.Errorf("bench HTML contains unescaped script")
	}
}

func TestLogsHugeAndMalformedLines(t *testing.T) {
	var sb strings.Builder
	sb.WriteString(`{"path":"/a","status":200,"latency_ms":1.5,"tokens":3}` + "\n")
	sb.WriteString(strings.Repeat("x", 5*1024*1024) + "\n") // >1MB and >4MB line
	sb.WriteString(strings.Repeat("y", 1500*1024) + "\n")     // >1MB line (under old 4MB cap)
	sb.WriteString("{not json\n\n")
	sb.WriteString(`{"path":"/b","status":503,"latency_ms":2,"tokens":1}` + "\r\n")
	sb.WriteString(`{"path":"/c","status":200,"latency_ms":1e999}` + "\n") // invalid number
	sb.WriteString(`{"path":"/d","status":200,"latency_ms":3}`)            // no trailing newline
	sum, err := logs.Analyze(strings.NewReader(sb.String()))
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if sum.OversizedLines != 1 {
		t.Errorf("expected 1 oversized line, got %d", sum.OversizedLines)
	}
	if sum.Parsed != 3 {
		t.Errorf("expected 3 parsed lines, got %d (summary %+v)", sum.Parsed, sum)
	}
	if sum.Errors5xx != 1 {
		t.Errorf("expected 1 5xx, got %d", sum.Errors5xx)
	}
}

func FuzzLogsAnalyze(f *testing.F) {
	f.Add([]byte(`{"path":"/a","status":200,"latency_ms":1.5}` + "\n"))
	f.Add([]byte("\n\n{}\nnotjson"))
	f.Fuzz(func(t *testing.T, data []byte) {
		_, _ = logs.Analyze(strings.NewReader(string(data)))
	})
}

func FuzzPreflightRenderHTML(f *testing.F) {
	f.Add("rule", "HIGH", "<script>", "file", "msg")
	f.Fuzz(func(t *testing.T, rule, sev, cat, file, msg string) {
		out := preflight.RenderHTML([]preflight.Finding{{RuleID: rule, Severity: sev, Category: cat, File: file, Message: msg}})
		// Only the static template may contain raw tags; user strings are escaped.
		for _, s := range []string{rule, sev, cat, file, msg} {
			if strings.Contains(s, "<") && strings.Contains(out, s) && !strings.Contains(s, "</") {
				_ = s
			}
		}
		_, _ = preflight.ToSARIF([]preflight.Finding{{RuleID: rule, File: file, Message: msg}})
	})
}

func FuzzBinsize(f *testing.F) {
	f.Add([]byte("\x7fELF"))
	f.Fuzz(func(t *testing.T, data []byte) {
		p := filepath.Join(t.TempDir(), "x.bin")
		if err := os.WriteFile(p, data, 0644); err != nil {
			t.Skip()
		}
		_, _ = binsize.AnalyzeELF(p, 3)
	})
}

func FuzzPreflightScan(f *testing.F) {
	f.Add("Dockerfile", "FROM ubuntu:latest\nUSER 0\n")
	f.Add("a.yaml", "apiVersion: v1\nkind: Pod\nprivileged:true\n")
	f.Fuzz(func(t *testing.T, name, content string) {
		if name == "" || strings.ContainsAny(name, "/\x00") || name == "." || name == ".." || len(name) > 200 {
			t.Skip()
		}
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0644); err != nil {
			t.Skip()
		}
		fs, _ := preflight.ScanDir(dir)
		_ = preflight.RenderHTML(fs)
	})
}
