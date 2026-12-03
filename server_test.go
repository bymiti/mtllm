package main

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

const coreClientKey = "client-key"

// coreConfig points provider "oa" (openai) and "an" (anthropic) at baseURL.
func coreConfig(baseURL string) *config {
	return &config{
		Listen:     defaultListen,
		ClientKeys: []string{coreClientKey},
		Providers: map[string]*provider{
			"oa": {Type: formatOpenAI, BaseURL: baseURL, APIKey: "oa-key"},
			"an": {Type: formatAnthropic, BaseURL: baseURL, APIKey: "an-key"},
		},
		Models: map[string]string{"zeta": "oa/m", "alpha": "an/m"},
	}
}

// coreSeen records the last request a mock upstream received.
type coreSeen struct {
	mu     sync.Mutex
	path   string
	header http.Header
	body   []byte
}

func (s *coreSeen) get() (string, http.Header, []byte) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.path, s.header, s.body
}

// coreStart runs a mock upstream with handler and mtllm in front of it, and
// returns mtllm's URL, a client for it and what the upstream received.
func coreStart(t *testing.T, handler http.HandlerFunc) (string, *http.Client, *coreSeen) {
	t.Helper()
	seen := &coreSeen{}
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		seen.mu.Lock()
		seen.path, seen.header, seen.body = r.URL.Path, r.Header.Clone(), body
		seen.mu.Unlock()
		handler(w, r)
	}))
	t.Cleanup(up.Close)
	upClient := &http.Client{Transport: &http.Transport{}}
	t.Cleanup(upClient.CloseIdleConnections)
	px := httptest.NewServer(newServer(coreConfig(up.URL+"/v1"), upClient))
	t.Cleanup(px.Close)
	client := &http.Client{Transport: &http.Transport{}}
	t.Cleanup(client.CloseIdleConnections)
	return px.URL, client, seen
}

// coreDo sends a POST to mtllm and returns the status, headers and body.
func coreDo(t *testing.T, client *http.Client, url, body string, header map[string]string) (int, http.Header, []byte) {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range header {
		req.Header.Set(k, v)
	}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	out, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, resp.Header, out
}

// coreErrorType returns the error type of an error body and checks that its
// shape matches the inbound format.
func coreErrorType(t *testing.T, in apiFormat, body []byte) string {
	t.Helper()
	var e struct {
		Type  string `json:"type"`
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &e); err != nil {
		t.Fatalf("error body %q: %v", body, err)
	}
	if in == formatAnthropic && e.Type != "error" {
		t.Errorf("anthropic error shape: type = %q in %s", e.Type, body)
	}
	if in == formatOpenAI && e.Type != "" {
		t.Errorf("openai error shape has top-level type: %s", body)
	}
	return e.Error.Type
}

func coreJSONEqual(t *testing.T, got, want []byte) {
	t.Helper()
	var g, w any
	if err := json.Unmarshal(got, &g); err != nil {
		t.Fatalf("got %q: %v", got, err)
	}
	if err := json.Unmarshal(want, &w); err != nil {
		t.Fatalf("want %q: %v", want, err)
	}
	if !reflect.DeepEqual(g, w) {
		t.Errorf("got %s, want %s", got, want)
	}
}

func coreOK(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"ok":true}`))
}

func TestServerAuth(t *testing.T) {
	url, client, _ := coreStart(t, coreOK)
	routes := []struct {
		in   apiFormat
		path string
		body string
	}{
		{formatOpenAI, "/v1/chat/completions", `{"model":"oa/m","messages":[]}`},
		{formatAnthropic, "/v1/messages", `{"model":"an/m","messages":[],"max_tokens":1}`},
		{formatOpenAI, "/v1/embeddings", `{"model":"oa/m","input":"hi"}`},
	}
	cases := []struct {
		name   string
		header map[string]string
		ok     bool
	}{
		{"bearer", map[string]string{"Authorization": "Bearer " + coreClientKey}, true},
		{"lowercase bearer", map[string]string{"Authorization": "bearer " + coreClientKey}, true},
		{"x-api-key", map[string]string{"X-Api-Key": coreClientKey}, true},
		{"bad bearer good x-api-key", map[string]string{"Authorization": "Bearer wrong", "X-Api-Key": coreClientKey}, true},
		{"good bearer bad x-api-key", map[string]string{"Authorization": "Bearer " + coreClientKey, "X-Api-Key": "wrong"}, true},
		{"wrong key", map[string]string{"Authorization": "Bearer wrong", "X-Api-Key": "wrong"}, false},
		{"key without bearer", map[string]string{"Authorization": coreClientKey}, false},
		{"missing", nil, false},
	}
	for _, rt := range routes {
		for _, c := range cases {
			t.Run(string(rt.in)+"/"+c.name, func(t *testing.T) {
				status, _, body := coreDo(t, client, url+rt.path, rt.body, c.header)
				if c.ok {
					if status != http.StatusOK {
						t.Fatalf("status = %d, body %s", status, body)
					}
					return
				}
				if status != http.StatusUnauthorized {
					t.Fatalf("status = %d, want 401", status)
				}
				if typ := coreErrorType(t, rt.in, body); typ != "authentication_error" {
					t.Errorf("error type = %q", typ)
				}
			})
		}
	}
}

func TestServerHealthNeedsNoAuth(t *testing.T) {
	h := newServer(coreConfig("http://unused"), http.DefaultClient)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/health", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	coreJSONEqual(t, rec.Body.Bytes(), []byte(`{"status":"ok"}`))
}

func TestServerModels(t *testing.T) {
	cfg := coreConfig("http://unused")
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Authorization", "Bearer "+coreClientKey)

	rec := httptest.NewRecorder()
	newServer(cfg, http.DefaultClient).ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	coreJSONEqual(t, rec.Body.Bytes(), []byte(`{"object":"list","data":[
		{"id":"alpha","object":"model","created":0,"owned_by":"mtllm"},
		{"id":"zeta","object":"model","created":0,"owned_by":"mtllm"}]}`))

	cfg.Models = nil
	rec = httptest.NewRecorder()
	newServer(cfg, http.DefaultClient).ServeHTTP(rec, req)
	if !strings.Contains(rec.Body.String(), `"data":[]`) {
		t.Errorf("empty list body = %s", rec.Body)
	}

	rec = httptest.NewRecorder()
	newServer(cfg, http.DefaultClient).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("no key: status = %d", rec.Code)
	}
	if typ := coreErrorType(t, formatOpenAI, rec.Body.Bytes()); typ != "authentication_error" {
		t.Errorf("error type = %q", typ)
	}
}

func TestServerSetModelKeepsUnknownFields(t *testing.T) {
	in := `{"model":"alias","max_tokens":10,"thinking":{"type":"enabled","budget_tokens":1024},
		"messages":[{"role":"user","content":[{"type":"text","text":"a < b & c","cache_control":{"type":"ephemeral"}}]}]}`
	got, err := setModel([]byte(in), "real-model")
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Replace(in, `"alias"`, `"real-model"`, 1)
	coreJSONEqual(t, got, []byte(want))
	if !strings.Contains(string(got), "a < b & c") {
		t.Errorf("text was escaped: %s", got)
	}
	if _, err := setModel([]byte(`[1]`), "m"); err == nil {
		t.Error("non-object body: want error")
	}
}

func TestServerBadRequests(t *testing.T) {
	url, client, _ := coreStart(t, coreOK)
	auth := map[string]string{"X-Api-Key": coreClientKey}
	for _, rt := range []struct {
		in   apiFormat
		path string
	}{{formatOpenAI, "/v1/chat/completions"}, {formatAnthropic, "/v1/messages"}} {
		for _, c := range []struct {
			name, body, typ string
			status          int
		}{
			{"bad json", `{"model":`, "invalid_request_error", 400},
			{"no model", `{"messages":[]}`, "invalid_request_error", 400},
			{"unknown model", `{"model":"nope/m"}`, "not_found_error", 404},
			{"unknown alias", `{"model":"nope"}`, "not_found_error", 404},
		} {
			t.Run(string(rt.in)+"/"+c.name, func(t *testing.T) {
				status, _, body := coreDo(t, client, url+rt.path, c.body, auth)
				if status != c.status {
					t.Fatalf("status = %d, want %d, body %s", status, c.status, body)
				}
				if typ := coreErrorType(t, rt.in, body); typ != c.typ {
					t.Errorf("error type = %q, want %q", typ, c.typ)
				}
			})
		}
	}
}

func TestServerUpstreamErrorPassthrough(t *testing.T) {
	const upBody = `{"error":{"message":"bad thing","type":"invalid_request_error","extra":1}}`
	url, client, _ := coreStart(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Retry-After", "7")
		w.Header().Set("X-Upstream-Secret", "nope")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(upBody))
	})
	status, header, body := coreDo(t, client, url+"/v1/chat/completions",
		`{"model":"zeta","messages":[{"role":"user","content":"hi"}]}`,
		map[string]string{"X-Api-Key": coreClientKey})
	if status != http.StatusTooManyRequests || string(body) != upBody {
		t.Fatalf("got %d %s", status, body)
	}
	if header.Get("Retry-After") != "7" {
		t.Errorf("Retry-After = %q", header.Get("Retry-After"))
	}
	if header.Get("X-Upstream-Secret") != "" {
		t.Error("unlisted upstream header was copied")
	}
}

func TestServerUpstreamErrorTranslated(t *testing.T) {
	url, client, _ := coreStart(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Retry-After", "7")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`))
	})
	status, header, body := coreDo(t, client, url+"/v1/chat/completions",
		`{"model":"an/m","messages":[{"role":"user","content":"hi"}]}`,
		map[string]string{"X-Api-Key": coreClientKey})
	if status != http.StatusTooManyRequests {
		t.Fatalf("status = %d, body %s", status, body)
	}
	if typ := coreErrorType(t, formatOpenAI, body); typ != "rate_limit_error" {
		t.Errorf("error type = %q", typ)
	}
	if !strings.Contains(string(body), "upstream: slow down") {
		t.Errorf("body = %s", body)
	}
	if header.Get("Retry-After") != "7" {
		t.Errorf("Retry-After = %q", header.Get("Retry-After"))
	}
}

func TestServerUpstreamUnreachable(t *testing.T) {
	dead := httptest.NewServer(http.NotFoundHandler())
	deadURL := dead.URL
	dead.Close()
	upClient := &http.Client{Transport: &http.Transport{}}
	defer upClient.CloseIdleConnections()
	h := newServer(coreConfig(deadURL+"/v1"), upClient)
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(`{"model":"an/m","messages":[],"max_tokens":1}`))
	req.Header.Set("X-Api-Key", coreClientKey)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("status = %d", rec.Code)
	}
	if typ := coreErrorType(t, formatAnthropic, rec.Body.Bytes()); typ != "api_error" {
		t.Errorf("error type = %q", typ)
	}
}

func TestServerUpstreamHeaders(t *testing.T) {
	url, client, seen := coreStart(t, coreOK)
	clientHeaders := map[string]string{
		"Authorization":   "Bearer " + coreClientKey,
		"X-Api-Key":       coreClientKey,
		"Accept-Encoding": "br",
		"Anthropic-Beta":  "some-beta",
		"X-Other":         "x",
	}
	checkNoClientAuth := func(t *testing.T, h http.Header) {
		t.Helper()
		if strings.Contains(h.Get("Authorization"), coreClientKey) || h.Get("X-Api-Key") == coreClientKey {
			t.Error("client key forwarded upstream")
		}
		if h.Get("Accept-Encoding") == "br" {
			t.Error("client Accept-Encoding forwarded")
		}
		if h.Get("X-Other") != "" {
			t.Error("unrelated client header forwarded")
		}
	}

	t.Run("openai passthrough", func(t *testing.T) {
		status, _, body := coreDo(t, client, url+"/v1/chat/completions?beta=true", `{"model":"zeta","messages":[]}`, clientHeaders)
		if status != http.StatusOK {
			t.Fatalf("status = %d, body %s", status, body)
		}
		path, h, upBody := seen.get()
		if path != "/v1/chat/completions" {
			t.Errorf("path = %q", path)
		}
		if h.Get("Authorization") != "Bearer oa-key" || h.Get("X-Api-Key") != "" {
			t.Errorf("auth headers: Authorization set=%v, X-Api-Key set=%v", h.Get("Authorization") != "", h.Get("X-Api-Key") != "")
		}
		if h.Get("Anthropic-Beta") != "" || h.Get("Anthropic-Version") != "" {
			t.Error("anthropic headers sent to an openai provider")
		}
		checkNoClientAuth(t, h)
		coreJSONEqual(t, upBody, []byte(`{"model":"m","messages":[]}`))
	})

	t.Run("anthropic passthrough", func(t *testing.T) {
		hdr := map[string]string{"Anthropic-Version": "2099-01-01"}
		for k, v := range clientHeaders {
			hdr[k] = v
		}
		status, _, body := coreDo(t, client, url+"/v1/messages?beta=true", `{"model":"alpha","messages":[],"max_tokens":1}`, hdr)
		if status != http.StatusOK {
			t.Fatalf("status = %d, body %s", status, body)
		}
		path, h, _ := seen.get()
		if path != "/v1/messages" {
			t.Errorf("path = %q", path)
		}
		if h.Get("X-Api-Key") != "an-key" || h.Get("Authorization") != "" {
			t.Error("wrong auth headers for anthropic provider")
		}
		if h.Get("Anthropic-Beta") != "some-beta" || h.Get("Anthropic-Version") != "2099-01-01" {
			t.Errorf("anthropic-* not forwarded: beta=%q version=%q", h.Get("Anthropic-Beta"), h.Get("Anthropic-Version"))
		}
		checkNoClientAuth(t, h)
	})

	t.Run("anthropic default version", func(t *testing.T) {
		coreDo(t, client, url+"/v1/messages", `{"model":"an/m","messages":[],"max_tokens":1}`,
			map[string]string{"X-Api-Key": coreClientKey})
		_, h, _ := seen.get()
		if h.Get("Anthropic-Version") != anthropicVersion {
			t.Errorf("anthropic-version = %q", h.Get("Anthropic-Version"))
		}
	})

	t.Run("translated to anthropic drops client anthropic headers", func(t *testing.T) {
		coreDo(t, client, url+"/v1/chat/completions", `{"model":"an/m","messages":[{"role":"user","content":"hi"}]}`, clientHeaders)
		path, h, _ := seen.get()
		if path != "/v1/messages" {
			t.Errorf("path = %q", path)
		}
		if h.Get("Anthropic-Beta") != "" {
			t.Error("client anthropic-beta forwarded on a translated request")
		}
		if h.Get("Anthropic-Version") != anthropicVersion || h.Get("X-Api-Key") != "an-key" {
			t.Error("missing anthropic-version or provider key")
		}
		checkNoClientAuth(t, h)
	})
}

func TestServerClientCancelStream(t *testing.T) {
	release := make(chan struct{})
	upstreamCanceled := make(chan struct{})
	url, client, _ := coreStart(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("data: {\"first\":true}\n\n"))
		_ = http.NewResponseController(w).Flush()
		select {
		case <-r.Context().Done():
			close(upstreamCanceled)
		case <-release:
		}
	})
	// Registered after coreStart, so it runs before the servers close.
	t.Cleanup(func() { close(release) })

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url+"/v1/chat/completions",
		strings.NewReader(`{"model":"oa/m","stream":true,"messages":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+coreClientKey)
	resp, err := client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	line, err := bufio.NewReader(resp.Body).ReadString('\n')
	if err != nil || !strings.Contains(line, "first") {
		t.Fatalf("first line %q, err %v", line, err)
	}
	if resp.Header.Get("Content-Type") != "text/event-stream" {
		t.Errorf("content-type = %q", resp.Header.Get("Content-Type"))
	}
	cancel()
	select {
	case <-upstreamCanceled:
	case <-time.After(5 * time.Second):
		t.Fatal("upstream request was not canceled with the client")
	}
	// The server Close in cleanup waits for the handler to return; goleak in
	// TestMain then checks that nothing is left running.
}

func TestServerUpstreamRedirectNotFollowed(t *testing.T) {
	gotKey := make(chan string, 1)
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotKey <- r.Header.Get("X-Api-Key")
		coreOK(w, r)
	}))
	t.Cleanup(other.Close)
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, other.URL+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	t.Cleanup(up.Close)
	upClient := newUpstreamClient()
	upClient.Transport = &http.Transport{}
	t.Cleanup(upClient.CloseIdleConnections)
	px := httptest.NewServer(newServer(coreConfig(up.URL+"/v1"), upClient))
	t.Cleanup(px.Close)
	client := &http.Client{Transport: &http.Transport{}}
	t.Cleanup(client.CloseIdleConnections)

	for _, c := range []struct {
		in         apiFormat
		path, body string
	}{
		{formatAnthropic, "/v1/messages", `{"model":"an/m","messages":[],"max_tokens":1}`},
		{formatOpenAI, "/v1/chat/completions", `{"model":"an/m","messages":[]}`},
		{formatOpenAI, "/v1/embeddings", `{"model":"oa/m","input":"hi"}`},
	} {
		status, _, body := coreDo(t, client, px.URL+c.path, c.body, map[string]string{"X-Api-Key": coreClientKey})
		if status != http.StatusBadGateway || !strings.Contains(string(body), "redirected") {
			t.Errorf("%s: status %d, body %s", c.path, status, body)
		}
		coreErrorType(t, c.in, body)
	}
	select {
	case k := <-gotKey:
		t.Errorf("redirect was followed; provider key sent to another host: %v", k != "")
	default:
	}
}

func TestServerPassthroughBrokenStreamAborts(t *testing.T) {
	url, client, _ := coreStart(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("data: {\"partial\":"))
		_ = http.NewResponseController(w).Flush()
		panic(http.ErrAbortHandler)
	})
	req, err := http.NewRequest(http.MethodPost, url+"/v1/chat/completions",
		strings.NewReader(`{"model":"oa/m","stream":true,"messages":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+coreClientKey)
	resp, err := client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	if _, err := io.ReadAll(resp.Body); err == nil {
		t.Error("a broken passthrough stream must reach the client as a read error, not a clean end")
	}
}

func TestServerTranslatedBrokenStreamEndsWithError(t *testing.T) {
	url, client, _ := coreStart(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`data: {"choices":[{"index":0,"delta":{"content":"a reply cut off mid-w`))
		_ = http.NewResponseController(w).Flush()
		panic(http.ErrAbortHandler)
	})
	status, _, body := coreDo(t, client, url+"/v1/messages",
		`{"model":"oa/m","stream":true,"max_tokens":1,"messages":[{"role":"user","content":"q"}]}`,
		map[string]string{"X-Api-Key": coreClientKey})
	if status != http.StatusOK {
		t.Fatalf("status %d", status)
	}
	if !strings.Contains(string(body), "event: error") || strings.Contains(string(body), "message_stop") {
		t.Errorf("a broken translated stream must end with an error event and no message_stop:\n%s", body)
	}
}

func TestServerUnknownRouteLogged(t *testing.T) {
	logs := captureLogs(t)

	h := newServer(coreConfig("http://127.0.0.1:1/v1"), &http.Client{})
	for _, c := range []struct {
		method, path string
		in           apiFormat
	}{
		{http.MethodPost, "/v1/messages/count_tokens", formatAnthropic},
		{http.MethodGet, "/v1/messages", formatAnthropic},
		{http.MethodGet, "/.env", formatOpenAI},
	} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(c.method, c.path, nil))
		if rec.Code != http.StatusNotFound {
			t.Errorf("%s %s: status %d", c.method, c.path, rec.Code)
		}
		if typ := coreErrorType(t, c.in, rec.Body.Bytes()); typ != "not_found_error" {
			t.Errorf("%s %s: error type %q", c.method, c.path, typ)
		}
		if !strings.Contains(logs(), "path="+c.path+" status=404") {
			t.Errorf("%s %s: no log line", c.method, c.path)
		}
	}
}

// captureLogs routes slog's default logger into a buffer for the rest of the
// test and returns a function that reads what has been logged so far.
func captureLogs(t *testing.T) func() string {
	t.Helper()
	var buf strings.Builder
	var mu sync.Mutex
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(lockedWriter{&mu, &buf}, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })
	return func() string {
		mu.Lock()
		defer mu.Unlock()
		return buf.String()
	}
}

type lockedWriter struct {
	mu *sync.Mutex
	w  io.Writer
}

func (l lockedWriter) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.w.Write(p)
}

func TestServerIsOpenAIItself(t *testing.T) {
	for in, want := range map[string]bool{
		"https://api.openai.com/v1":             true,
		"https://API.openai.com/v1":             true,
		"https://openrouter.ai/api/v1":          false,
		"https://api.z.ai/api/paas/v4":          false,
		"http://localhost:11434/v1":             false,
		"https://api.openai.com.example.com/v1": false,
	} {
		if got := isOpenAIItself(in); got != want {
			t.Errorf("isOpenAIItself(%q) = %v, want %v", in, got, want)
		}
	}
}

func TestServerEmbeddingsPassthrough(t *testing.T) {
	const upResp = `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,-0.2]}],"model":"m","usage":{"prompt_tokens":1,"total_tokens":1}}`
	url, client, seen := coreStart(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(upResp))
	})
	for _, c := range []struct{ name, model, upModel string }{
		{"alias", "zeta", "m"},
		{"provider/model", "oa/vendor/embed-1", "vendor/embed-1"},
	} {
		t.Run(c.name, func(t *testing.T) {
			status, header, body := coreDo(t, client, url+"/v1/embeddings",
				`{"model":"`+c.model+`","input":["a","b"],"dimensions":256,"encoding_format":"float","user":"<u>"}`,
				map[string]string{"Authorization": "Bearer " + coreClientKey})
			if status != http.StatusOK || string(body) != upResp {
				t.Fatalf("got %d %s", status, body)
			}
			if !strings.HasPrefix(header.Get("Content-Type"), "application/json") {
				t.Errorf("content-type = %q", header.Get("Content-Type"))
			}
			path, h, upBody := seen.get()
			if path != "/v1/embeddings" {
				t.Errorf("upstream path = %q", path)
			}
			if h.Get("Authorization") != "Bearer oa-key" || h.Get("X-Api-Key") != "" {
				t.Errorf("upstream auth: authorization %q, x-api-key %q", h.Get("Authorization"), h.Get("X-Api-Key"))
			}
			coreJSONEqual(t, upBody, []byte(`{"model":"`+c.upModel+`","input":["a","b"],"dimensions":256,"encoding_format":"float","user":"<u>"}`))
			if !strings.Contains(string(upBody), `"<u>"`) {
				t.Errorf("body was HTML-escaped: %s", upBody)
			}
		})
	}
}

func TestServerEmbeddingsAnthropicProviderRejected(t *testing.T) {
	url, client, seen := coreStart(t, coreOK)
	for _, model := range []string{"alpha", "an/m"} {
		status, _, body := coreDo(t, client, url+"/v1/embeddings", `{"model":"`+model+`","input":"hi"}`,
			map[string]string{"X-Api-Key": coreClientKey})
		if status != http.StatusBadRequest {
			t.Fatalf("%s: status = %d, body %s", model, status, body)
		}
		if typ := coreErrorType(t, formatOpenAI, body); typ != "invalid_request_error" {
			t.Errorf("%s: error type = %q", model, typ)
		}
		if !strings.Contains(string(body), "no embeddings API") {
			t.Errorf("%s: body = %s", model, body)
		}
	}
	if path, _, _ := seen.get(); path != "" {
		t.Errorf("upstream was called at %q", path)
	}
}

func TestServerEmbeddingsBadRequests(t *testing.T) {
	url, client, seen := coreStart(t, coreOK)
	for _, c := range []struct {
		body   string
		status int
	}{
		{`{"input":"hi"}`, http.StatusBadRequest},
		{`not json`, http.StatusBadRequest},
		{`{"model":"nope/m","input":"hi"}`, http.StatusNotFound},
	} {
		status, _, body := coreDo(t, client, url+"/v1/embeddings", c.body, map[string]string{"X-Api-Key": coreClientKey})
		if status != c.status {
			t.Errorf("%s: status = %d, want %d, body %s", c.body, status, c.status, body)
		}
		coreErrorType(t, formatOpenAI, body)
	}
	if path, _, _ := seen.get(); path != "" {
		t.Errorf("upstream was called at %q", path)
	}
}

func TestServerEmbeddingsUpstreamError(t *testing.T) {
	const upBody = `{"error":{"message":"quota","type":"rate_limit_error"}}`
	url, client, _ := coreStart(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Retry-After", "7")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(upBody))
	})
	status, header, body := coreDo(t, client, url+"/v1/embeddings", `{"model":"zeta","input":"hi"}`,
		map[string]string{"X-Api-Key": coreClientKey})
	if status != http.StatusTooManyRequests || string(body) != upBody {
		t.Fatalf("got %d %s", status, body)
	}
	if header.Get("Retry-After") != "7" {
		t.Errorf("Retry-After = %q", header.Get("Retry-After"))
	}
}

// roundTripFunc lets a test answer upstream calls without a network.
type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// TestServerEmbeddingsGeminiPreset checks that the gemini preset, loaded
// from a config file, sends embeddings to Google AI Studio's
// OpenAI-compatible /embeddings endpoint with the Bearer key.
func TestServerEmbeddingsGeminiPreset(t *testing.T) {
	t.Setenv("MTLLM_TEST_GEMINI_KEY", "gem-key")
	cfg := coreMustLoad(t, `
client_keys: [k]
providers:
  gemini:
    api_key: ${MTLLM_TEST_GEMINI_KEY}
models:
  embedding: gemini/gemini-embedding-001
`)
	var gotURL, gotAuth string
	var gotBody []byte
	upClient := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		gotURL, gotAuth = r.URL.String(), r.Header.Get("Authorization")
		gotBody, _ = io.ReadAll(r.Body)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"object":"list","data":[]}`)),
		}, nil
	})}
	captured := captureLogs(t)

	h := newServer(cfg, upClient)
	req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", strings.NewReader(`{"model":"embedding","input":"hi"}`))
	req.Header.Set("Authorization", "Bearer k")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || rec.Body.String() != `{"object":"list","data":[]}` {
		t.Fatalf("got %d %s", rec.Code, rec.Body)
	}
	if want := "https://generativelanguage.googleapis.com/v1beta/openai/embeddings"; gotURL != want {
		t.Errorf("upstream url = %q, want %q", gotURL, want)
	}
	if gotAuth != "Bearer gem-key" {
		t.Error("upstream Authorization is not the provider's Bearer key")
	}
	coreJSONEqual(t, gotBody, []byte(`{"model":"gemini-embedding-001","input":"hi"}`))
	logs := captured()
	if n := strings.Count(logs, "path=/v1/embeddings status=200"); n != 1 ||
		!strings.Contains(logs, "model=embedding provider=gemini upstream_model=gemini-embedding-001") {
		t.Errorf("want one log line for the request, got %d:\n%s", n, logs)
	}
	if strings.Contains(logs, "gem-key") {
		t.Error("provider key was logged")
	}
}

// TestServerEmbeddingsIgnoresToolFields checks that the tool check covers
// chat routes only: embeddings bodies pass through whatever they carry.
func TestServerEmbeddingsIgnoresToolFields(t *testing.T) {
	url, client, seen := coreStart(t, coreOK)
	status, _, body := coreDo(t, client, url+"/v1/embeddings", `{"model":"zeta","input":"hi","tools":[{"x":1}]}`,
		map[string]string{"X-Api-Key": coreClientKey})
	if status != http.StatusOK {
		t.Fatalf("status = %d, body %s", status, body)
	}
	if path, _, _ := seen.get(); path != "/v1/embeddings" {
		t.Errorf("upstream path = %q", path)
	}
}

func TestServerIsOpenCodeGo(t *testing.T) {
	for in, want := range map[string]bool{
		"https://opencode.ai/inference/go/openai/v1":    true,
		"https://opencode.ai/inference/go":              true,
		"https://OpenCode.ai/inference/go/anthropic/v1": true,
		"https://opencode.ai/inference/openai/v1":       false,
		"https://opencode.ai/inference/gopher/v1":       false,
		"http://opencode.ai/inference/go/openai/v1":     false,
		"https://opencode.ai.example.com/inference/go":  false,
		"https://api.openai.com/v1":                     false,
	} {
		if got := isOpenCodeGo(in); got != want {
			t.Errorf("isOpenCodeGo(%q) = %v, want %v", in, got, want)
		}
	}
}

// TestServerOpenCodeGoSession checks that the opencode-go preset, loaded
// from a config file, always sends x-opencode-session: the client's value
// when it sent one, otherwise a new ID per request; other providers get none.
func TestServerOpenCodeGoSession(t *testing.T) {
	cfg := coreMustLoad(t, `
client_keys: [k]
providers:
  opencode-go:
    api_key: go-key
  opencode-zen:
    api_key: zen-key
`)
	var mu sync.Mutex
	var gotURL, gotSession string
	upClient := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		mu.Lock()
		gotURL, gotSession = r.URL.String(), r.Header.Get("X-Opencode-Session")
		mu.Unlock()
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"ok":true}`)),
		}, nil
	})}
	h := newServer(cfg, upClient)
	send := func(t *testing.T, model, session string) (url, sent string) {
		t.Helper()
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
			strings.NewReader(`{"model":"`+model+`","messages":[{"role":"user","content":"hi"}]}`))
		req.Header.Set("Authorization", "Bearer k")
		if session != "" {
			req.Header.Set("X-Opencode-Session", session)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body %s", rec.Code, rec.Body)
		}
		mu.Lock()
		defer mu.Unlock()
		return gotURL, gotSession
	}

	t.Run("client session forwarded", func(t *testing.T) {
		url, sent := send(t, "opencode-go/glm-5", "ses_client123")
		if url != "https://opencode.ai/inference/go/openai/v1/chat/completions" {
			t.Errorf("upstream url = %q", url)
		}
		if sent != "ses_client123" {
			t.Errorf("session = %q, want the client's", sent)
		}
	})
	t.Run("generated when absent, new per request", func(t *testing.T) {
		_, first := send(t, "opencode-go/glm-5", "")
		_, second := send(t, "opencode-go/glm-5", "")
		trAssertID(t, first, "ses_")
		trAssertID(t, second, "ses_")
		if first == second {
			t.Errorf("two requests got the same session %q", first)
		}
	})
	t.Run("not sent to other providers", func(t *testing.T) {
		url, sent := send(t, "opencode-zen/glm-5", "ses_client123")
		if url != "https://opencode.ai/inference/openai/v1/chat/completions" {
			t.Errorf("upstream url = %q", url)
		}
		if sent != "" {
			t.Errorf("session %q sent to opencode-zen", sent)
		}
	})
}
