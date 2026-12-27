package bench

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestParseSSECountsTokensAndDone(t *testing.T) {
	stream := "data: {\"token_id\":1,\"text\":\"a\",\"finished\":false}\n\n" +
		"data: {\"token_id\":2,\"text\":\"b\",\"finished\":false}\n\n" +
		"data: {\"token_id\":3,\"text\":\"c\",\"finished\":true}\n\n" +
		"data: [DONE]\n\n"
	out, err := parseSSE(strings.NewReader(stream), time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if out.tokens != 3 || !out.done || out.sawError {
		t.Fatalf("unexpected outcome: %+v", out)
	}
	if out.last < out.ttft {
		t.Fatalf("last token before first: %+v", out)
	}
}

func TestParseSSEDetectsErrorEventAndMissingDone(t *testing.T) {
	out, err := parseSSE(strings.NewReader("data: {\"error\":\"KV cache exhausted\"}\n\n"), time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if !out.sawError || out.done || out.tokens != 0 {
		t.Fatalf("unexpected outcome: %+v", out)
	}
}

func TestLoadBodiesSkipsBlankAndComments(t *testing.T) {
	p := filepath.Join(t.TempDir(), "bodies.jsonl")
	content := "# comment\n\n{\"prompt\":\"a\",\"stream\":true}\n  {\"prompt\":\"b\",\"stream\":true}  \n"
	if err := os.WriteFile(p, []byte(content), 0644); err != nil {
		t.Fatal(err)
	}
	bodies, err := LoadBodies(p)
	if err != nil {
		t.Fatal(err)
	}
	if len(bodies) != 2 || bodies[1] != `{"prompt":"b","stream":true}` {
		t.Fatalf("unexpected bodies: %#v", bodies)
	}
}

// sseServer mimics infer_server's streaming completions endpoint and records
// which request bodies it received.
func sseServer(t *testing.T, tokens int, seen chan<- string) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		buf := new(strings.Builder)
		b := make([]byte, 4096)
		for {
			n, err := r.Body.Read(b)
			buf.Write(b[:n])
			if err != nil {
				break
			}
		}
		select {
		case seen <- buf.String():
		default:
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Connection", "close")
		fl, _ := w.(http.Flusher)
		for i := 0; i < tokens; i++ {
			fmt.Fprintf(w, "data: {\"token_id\":%d,\"text\":\"t\",\"finished\":%v}\n\n", i, i == tokens-1)
			if fl != nil {
				fl.Flush()
			}
			time.Sleep(200 * time.Microsecond)
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
}

func TestRunStreamRoundRobinsBodies(t *testing.T) {
	seen := make(chan string, 100000)
	srv := sseServer(t, 4, seen)
	defer srv.Close()
	bodies := []string{`{"prompt":"one","stream":true}`, `{"prompt":"two","stream":true}`, `{"prompt":"three","stream":true}`}
	res, err := RunStream(context.Background(), StreamConfig{
		URL: srv.URL, Bodies: bodies, Concurrency: 3, Duration: 700 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.SuccessReqs == 0 || res.ErrorReqs != 0 {
		t.Fatalf("unexpected result: %+v", res)
	}
	if res.TTFTSamples != int(res.SuccessReqs) || res.TPOTSamples != int(res.SuccessReqs) {
		t.Fatalf("sample counts mismatch: %+v", res)
	}
	if res.OutputTokens != 4*res.SuccessReqs {
		t.Fatalf("output tokens = %d, want %d", res.OutputTokens, 4*res.SuccessReqs)
	}
	if res.TTFTP99Ms < res.TTFTP50Ms || res.E2EP99Ms < res.TTFTP50Ms {
		t.Fatalf("percentiles not ordered: %+v", res)
	}
	close(seen)
	counts := map[string]int{}
	for b := range seen {
		counts[b]++
	}
	for _, b := range bodies {
		if counts[b] == 0 {
			t.Fatalf("body %s was never sent; counts=%v", b, counts)
		}
	}
}

func TestRunStreamCountsTruncatedStreamsAsErrors(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"token_id\":1,\"text\":\"t\",\"finished\":false}\n\n")
		// No [DONE]: simulates a stream cut short by the server.
	}))
	defer srv.Close()
	res, err := RunStream(context.Background(), StreamConfig{
		URL: srv.URL, Concurrency: 2, Duration: 400 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.SuccessReqs != 0 || res.ErrorReqs == 0 {
		t.Fatalf("truncated streams must be errors: %+v", res)
	}
}
