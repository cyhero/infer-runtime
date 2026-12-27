package preflight

import (
	"crypto/tls"
	"io"
	"encoding/json"
	"fmt"
	"html"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

type Finding struct {
	RuleID   string `json:"rule_id"`
	Severity string `json:"severity"`
	Category string `json:"category"`
	File     string `json:"file"`
	Line     int    `json:"line"`
	Message  string `json:"message"`
}

var secretRe = regexp.MustCompile(`(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*["']?[A-Za-z0-9_\-]{16,}`)

// maxScanFileBytes bounds how much of a single file is read (regular files and symlink targets).
const maxScanFileBytes = 2 * 1024 * 1024

// readBounded reads a regular file but refuses non-regular targets (FIFOs, devices) and
// caps the number of bytes read, so a symlink to a huge file cannot exhaust memory.
func readBounded(path string) ([]byte, bool) {
	f, err := openNonBlocking(path)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil || !st.Mode().IsRegular() {
		return nil, false
	}
	if st.Size() > maxScanFileBytes {
		return nil, false
	}
	data, err := io.ReadAll(io.LimitReader(f, maxScanFileBytes+1))
	if err != nil || len(data) > maxScanFileBytes {
		return nil, false
	}
	return data, true
}

// isRootUser reports whether a Dockerfile USER operand refers to uid 0 / root,
// including numeric forms such as "0", "00", "0:0" and "root:root".
func isRootUser(spec string) bool {
	spec = strings.Trim(strings.TrimSpace(spec), `"'`)
	user := spec
	if i := strings.IndexAny(user, ":"); i >= 0 {
		user = user[:i]
	}
	user = strings.ToLower(strings.TrimSpace(user))
	if user == "root" {
		return true
	}
	if user == "" {
		return false
	}
	for _, c := range user {
		if c != '0' {
			return false
		}
	}
	return true
}

var (
	k8sPrivilegedRe  = regexp.MustCompile(`(?i)^-?\s*privileged\s*:\s*["']?(true|yes|on)["']?\s*(#.*)?$`)
	k8sHostNetworkRe = regexp.MustCompile(`(?i)^-?\s*hostnetwork\s*:\s*["']?(true|yes|on)["']?\s*(#.*)?$`)
	nginxTLSRe       = regexp.MustCompile(`(?i)\bssl_protocols\b([^;]*)`)
	nginxLegacyTLSRe = regexp.MustCompile(`(?i)(^|\s)(tlsv1(\.0|\.1)?|sslv[23])(\s|$)`)
)

func ScanDir(root string) ([]Finding, error) {
	var out []Finding
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			base := d.Name()
			if base == ".git" || base == "build-release" || base == "build-asan" || base == "build-tsan" || base == "node_modules" {
				return filepath.SkipDir
			}
			return nil
		}
		name := strings.ToLower(d.Name())
		data, ok := readBounded(path)
		if !ok {
			return nil
		}
		text := string(data)
		lines := strings.Split(text, "\n")

		switch {
		case name == "dockerfile" || strings.HasPrefix(name, "dockerfile."):
			out = append(out, checkDockerfile(path, lines)...)
		case strings.HasSuffix(name, ".service"):
			out = append(out, checkSystemd(path, lines)...)
		case strings.Contains(name, "nginx") && strings.HasSuffix(name, ".conf"):
			out = append(out, checkNginx(path, lines)...)
		case strings.HasSuffix(name, ".yaml") || strings.HasSuffix(name, ".yml"):
			if strings.Contains(text, "apiVersion:") && strings.Contains(text, "kind:") {
				out = append(out, checkK8s(path, lines)...)
			}
		case strings.HasSuffix(name, ".env") || strings.HasSuffix(name, ".toml") || strings.HasSuffix(name, ".ini"):
			out = append(out, checkSecrets(path, lines)...)
		}
		return nil
	})
	return out, err
}

func checkDockerfile(path string, lines []string) []Finding {
	var f []Finding
	hasUser := false
	hasHealth := false
	for i, raw := range lines {
		l := strings.TrimSpace(raw)
		up := strings.ToUpper(l)
		if strings.HasPrefix(up, "FROM ") && strings.Contains(l, ":latest") {
			f = append(f, Finding{"DOCK001", "MEDIUM", "docker", path, i + 1, "Unpinned :latest base image hurts reproducible inference builds"})
		}
		if strings.HasPrefix(up, "USER ") || strings.HasPrefix(up, "USER\t") {
			// The last USER directive wins in Docker; a trailing root user is not hardened.
			hasUser = !isRootUser(l[len("USER"):])
		}
		if strings.HasPrefix(up, "HEALTHCHECK ") {
			hasHealth = true
		}
		if secretRe.MatchString(l) {
			f = append(f, Finding{"DOCK002", "HIGH", "docker", path, i + 1, "Potential hardcoded secret in Dockerfile"})
		}
	}
	if !hasUser {
		f = append(f, Finding{"DOCK003", "HIGH", "docker", path, 1, "Container runs as root (missing non-root USER directive)"})
	}
	if !hasHealth {
		f = append(f, Finding{"DOCK004", "LOW", "docker", path, 1, "Missing HEALTHCHECK directive for /healthz probe"})
	}
	return f
}

func checkK8s(path string, lines []string) []Finding {
	var f []Finding
	hasLimits := false
	for i, raw := range lines {
		l := strings.TrimSpace(raw)
		if k8sPrivilegedRe.MatchString(l) {
			f = append(f, Finding{"K8S001", "HIGH", "k8s", path, i + 1, "Privileged container enabled in Kubernetes manifest"})
		}
		if k8sHostNetworkRe.MatchString(l) {
			f = append(f, Finding{"K8S002", "HIGH", "k8s", path, i + 1, "hostNetwork: true exposes node network namespace"})
		}
		if strings.HasPrefix(l, "image:") && strings.Contains(l, ":latest") {
			f = append(f, Finding{"K8S003", "MEDIUM", "k8s", path, i + 1, "Unpinned :latest container image tag"})
		}
		if strings.Contains(l, "limits:") {
			hasLimits = true
		}
	}
	if !hasLimits {
		f = append(f, Finding{"K8S004", "MEDIUM", "k8s", path, 1, "Missing resources.limits (CPU/memory bounds required for predictable inference latency)"})
	}
	return f
}

func checkSystemd(path string, lines []string) []Finding {
	var f []Finding
	hasNoNewPriv := false
	hasProtectSys := false
	for i, raw := range lines {
		l := strings.TrimSpace(raw)
		if strings.EqualFold(l, "User=root") {
			f = append(f, Finding{"UNIT001", "HIGH", "systemd", path, i + 1, "Service explicitly runs as User=root"})
		}
		if strings.HasPrefix(l, "NoNewPrivileges=yes") || strings.HasPrefix(l, "NoNewPrivileges=true") {
			hasNoNewPriv = true
		}
		if strings.HasPrefix(l, "ProtectSystem=") {
			hasProtectSys = true
		}
	}
	if !hasNoNewPriv {
		f = append(f, Finding{"UNIT002", "MEDIUM", "systemd", path, 1, "Missing NoNewPrivileges=yes hardening directive"})
	}
	if !hasProtectSys {
		f = append(f, Finding{"UNIT003", "MEDIUM", "systemd", path, 1, "Missing ProtectSystem=strict|full sandboxing"})
	}
	return f
}

func checkNginx(path string, lines []string) []Finding {
	var f []Finding
	hasSSEBufferingOff := false
	for i, raw := range lines {
		l := strings.TrimSpace(raw)
		if m := nginxTLSRe.FindStringSubmatch(l); m != nil && nginxLegacyTLSRe.MatchString(m[1]) {
			f = append(f, Finding{"NGX001", "HIGH", "nginx", path, i + 1, "Deprecated TLSv1.0/1.1 protocol enabled"})
		}
		if strings.Contains(l, "proxy_buffering off") {
			hasSSEBufferingOff = true
		}
	}
	if !hasSSEBufferingOff {
		f = append(f, Finding{"NGX002", "MEDIUM", "nginx", path, 1, "Missing 'proxy_buffering off;' — SSE token streaming will suffer buffering latency"})
	}
	return f
}

func checkSecrets(path string, lines []string) []Finding {
	var f []Finding
	for i, l := range lines {
		if secretRe.MatchString(l) {
			f = append(f, Finding{"CFG001", "HIGH", "config", path, i + 1, "Potential hardcoded credential/token in config file"})
		}
	}
	return f
}

func ProbeTLS(addr string, timeout time.Duration) []Finding {
	if timeout <= 0 {
		timeout = 3 * time.Second
	}
	conn, err := tls.DialWithDialer(&net.Dialer{Timeout: timeout}, "tcp", addr, &tls.Config{MinVersion: tls.VersionTLS10})
	if err != nil {
		return []Finding{{"TLS001", "HIGH", "tls", addr, 0, fmt.Sprintf("TLS handshake failed: %v", err)}}
	}
	defer conn.Close()
	st := conn.ConnectionState()
	var out []Finding
	if st.Version < tls.VersionTLS12 {
		out = append(out, Finding{"TLS002", "HIGH", "tls", addr, 0, "Negotiated deprecated TLS version < 1.2"})
	}
	if len(st.PeerCertificates) > 0 {
		exp := st.PeerCertificates[0].NotAfter
		if time.Until(exp) < 14*24*time.Hour {
			out = append(out, Finding{"TLS003", "MEDIUM", "tls", addr, 0, fmt.Sprintf("Certificate expires soon: %s", exp.Format(time.RFC3339))})
		}
	}
	return out
}

func ToSARIF(findings []Finding) ([]byte, error) {
	type loc struct {
		PhysicalLocation struct {
			ArtifactLocation struct {
				URI string `json:"uri"`
			} `json:"artifactLocation"`
			Region struct {
				StartLine int `json:"startLine"`
			} `json:"region"`
		} `json:"physicalLocation"`
	}
	type res struct {
		RuleID    string `json:"ruleId"`
		Level     string `json:"level"`
		Message   struct{ Text string `json:"text"` } `json:"message"`
		Locations []loc  `json:"locations"`
	}
	results := make([]res, 0, len(findings))
	for _, f := range findings {
		lvl := "warning"
		if f.Severity == "HIGH" {
			lvl = "error"
		} else if f.Severity == "LOW" {
			lvl = "note"
		}
		var r res
		r.RuleID = f.RuleID
		r.Level = lvl
		r.Message.Text = f.Message
		var l loc
		l.PhysicalLocation.ArtifactLocation.URI = f.File
		l.PhysicalLocation.Region.StartLine = max(1, f.Line)
		r.Locations = []loc{l}
		results = append(results, r)
	}
	doc := map[string]any{
		"version": "2.1.0",
		"$schema": "https://json.schemastore.org/sarif-2.1.0.json",
		"runs": []any{
			map[string]any{
				"tool":    map[string]any{"driver": map[string]any{"name": "inferctl preflight", "version": "0.1.0"}},
				"results": results,
			},
		},
	}
	return json.MarshalIndent(doc, "", "  ")
}

func RenderHTML(findings []Finding) string {
	var sb strings.Builder
	sb.WriteString(`<!DOCTYPE html><html><head><meta charset="utf-8"><title>inferctl preflight report</title><style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px;max-width:920px;margin:auto}table{width:100%;border-collapse:collapse;background:#1e293b;border-radius:8px;overflow:hidden}th,td{padding:10px 12px;border-bottom:1px solid #334155;text-align:left;font-size:13px}.HIGH{color:#f87171;font-weight:700}.MEDIUM{color:#facc15;font-weight:700}.LOW{color:#38bdf8}</style></head><body><h1>inferctl preflight report</h1><table><tr><th>Severity</th><th>Rule</th><th>Category</th><th>Location</th><th>Message</th></tr>`)
	for _, f := range findings {
		sb.WriteString(fmt.Sprintf(`<tr><td class="%s">%s</td><td>%s</td><td>%s</td><td>%s:%d</td><td>%s</td></tr>`,
			html.EscapeString(f.Severity), html.EscapeString(f.Severity),
			html.EscapeString(f.RuleID), html.EscapeString(f.Category),
			html.EscapeString(f.File), f.Line, html.EscapeString(f.Message)))
	}
	sb.WriteString(`</table></body></html>`)
	return sb.String()
}
