package main

import (
	"bytes"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"time"
)

// anthropicVersion is sent to Anthropic upstreams when the client set none.
const anthropicVersion = "2023-06-01"

// maxBodyBytes caps request bodies; base64 images make them large.
const maxBodyBytes = 32 << 20

// maxErrorBodyBytes caps an upstream error body read for translation.
const maxErrorBodyBytes = 1 << 20

type server struct {
	cfg    *config
	client *http.Client
}

// newServer returns the proxy handler. The client is injected so tests can
// close its idle connections.
func newServer(cfg *config, client *http.Client) http.Handler {
	s := &server{cfg: cfg, client: client}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("GET /v1/models", s.handleModels)
	mux.HandleFunc("POST /v1/chat/completions", s.handleProxy(formatOpenAI, false))
	mux.HandleFunc("POST /v1/messages", s.handleProxy(formatAnthropic, false))
	mux.HandleFunc("POST /v1/embeddings", s.handleProxy(formatOpenAI, true))
	mux.HandleFunc("/", s.handleNotFound)
	return mux
}

// newUpstreamClient returns the client for provider calls. It does not
// follow redirects: Go would carry the x-api-key header to another host and
// turn the POST into a GET, so a redirect is reported as an error instead.
func newUpstreamClient() *http.Client {
	return &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}}
}

// requestLog collects the fields of the one log line written per request.
type requestLog struct {
	start         time.Time
	status        int
	model         string
	provider      string
	upstreamModel string
	stream        bool
	err           error
}

func (l *requestLog) write(r *http.Request) {
	attrs := []any{
		"method", r.Method,
		"path", r.URL.Path,
		"status", l.status,
		"duration_ms", time.Since(l.start).Milliseconds(),
		"model", l.model,
		"provider", l.provider,
		"upstream_model", l.upstreamModel,
		"stream", l.stream,
	}
	if l.err != nil {
		attrs = append(attrs, "err", l.err.Error())
	}
	slog.Info("request", attrs...)
}

func (s *server) handleHealth(w http.ResponseWriter, r *http.Request) {
	l := requestLog{start: time.Now(), status: http.StatusOK}
	writeJSON(w, http.StatusOK, []byte(`{"status":"ok"}`))
	l.write(r)
}

// handleNotFound answers every unregistered route and method with a 404, in
// the Anthropic error shape under /v1/messages and the OpenAI shape elsewhere.
func (s *server) handleNotFound(w http.ResponseWriter, r *http.Request) {
	l := requestLog{start: time.Now(), status: http.StatusNotFound}
	errBody := openAIError
	if strings.HasPrefix(r.URL.Path, "/v1/messages") {
		errBody = anthropicError
	}
	writeJSON(w, l.status, errBody(l.status, "not found"))
	l.write(r)
}

func (s *server) handleModels(w http.ResponseWriter, r *http.Request) {
	l := requestLog{start: time.Now()}
	defer l.write(r)
	if !s.authorized(r) {
		l.status = http.StatusUnauthorized
		writeJSON(w, l.status, openAIError(l.status, "invalid API key"))
		return
	}
	type model struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int64  `json:"created"`
		OwnedBy string `json:"owned_by"`
	}
	aliases := make([]string, 0, len(s.cfg.Models))
	for alias := range s.cfg.Models {
		aliases = append(aliases, alias)
	}
	sort.Strings(aliases)
	data := make([]model, 0, len(aliases))
	for _, alias := range aliases {
		data = append(data, model{ID: alias, Object: "model", OwnedBy: "mtllm"})
	}
	body, _ := json.Marshal(map[string]any{"object": "list", "data": data})
	l.status = http.StatusOK
	writeJSON(w, l.status, body)
}

// authorized reports whether the request carries a configured client key as
// "Authorization: Bearer <key>" or "x-api-key: <key>". Either may match.
func (s *server) authorized(r *http.Request) bool {
	var candidates []string
	if auth := r.Header.Get("Authorization"); len(auth) > 7 && strings.EqualFold(auth[:7], "bearer ") {
		candidates = append(candidates, strings.TrimSpace(auth[7:]))
	}
	candidates = append(candidates, r.Header.Get("X-Api-Key"))
	for _, c := range candidates {
		if c == "" {
			continue
		}
		for _, k := range s.cfg.ClientKeys {
			if subtle.ConstantTimeCompare([]byte(c), []byte(k)) == 1 {
				return true
			}
		}
	}
	return false
}

// handleProxy serves one inbound API format and forwards to the provider
// the request's model resolves to, translating when the formats differ.
// With embeddings set it serves OpenAI embeddings, which only openai-type
// providers have, so the body always passes through.
func (s *server) handleProxy(in apiFormat, embeddings bool) http.HandlerFunc {
	errBody := openAIError
	if in == formatAnthropic {
		errBody = anthropicError
	}
	return func(w http.ResponseWriter, r *http.Request) {
		l := requestLog{start: time.Now()}
		defer l.write(r)
		fail := func(status int, msg string) {
			l.status = status
			if l.err == nil {
				l.err = errors.New(msg)
			}
			writeJSON(w, status, errBody(status, msg))
		}

		if !s.authorized(r) {
			fail(http.StatusUnauthorized, "invalid API key")
			return
		}

		body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBodyBytes))
		if err != nil {
			var tooLarge *http.MaxBytesError
			if errors.As(err, &tooLarge) {
				fail(http.StatusRequestEntityTooLarge, "request body too large")
				return
			}
			fail(http.StatusBadRequest, "cannot read request body")
			return
		}
		var head struct {
			Model         string `json:"model"`
			Stream        bool   `json:"stream"`
			StreamOptions *struct {
				IncludeUsage bool `json:"include_usage"`
			} `json:"stream_options"`
			Tools        json.RawMessage `json:"tools"`
			ToolChoice   json.RawMessage `json:"tool_choice"`
			Functions    json.RawMessage `json:"functions"`     // legacy OpenAI tools
			FunctionCall json.RawMessage `json:"function_call"` // legacy OpenAI tool_choice
		}
		if err := json.Unmarshal(body, &head); err != nil {
			fail(http.StatusBadRequest, "invalid JSON body")
			return
		}
		if head.Model == "" {
			fail(http.StatusBadRequest, "model is required")
			return
		}
		l.model, l.stream = head.Model, head.Stream
		// Checked on passthrough too, so a provider never runs tools for a
		// client: mtllm serves chat and embeddings only.
		if !embeddings && (jsonSet(head.Tools) || jsonSet(head.ToolChoice) ||
			in == formatOpenAI && (jsonSet(head.Functions) || jsonSet(head.FunctionCall))) {
			fail(http.StatusBadRequest, errToolCalls.Error())
			return
		}
		includeUsage := head.StreamOptions != nil && head.StreamOptions.IncludeUsage

		name, p, upstreamModel, err := s.cfg.resolve(head.Model)
		if err != nil {
			fail(http.StatusNotFound, err.Error())
			return
		}
		l.provider, l.upstreamModel = name, upstreamModel
		if embeddings && p.Type != formatOpenAI {
			fail(http.StatusBadRequest, fmt.Sprintf("provider %q is type %s, which has no embeddings API", name, p.Type))
			return
		}

		same := in == p.Type
		var upBody []byte
		switch {
		case same:
			upBody, err = setModel(body, upstreamModel)
		case in == formatOpenAI:
			upBody, err = openAIToAnthropicRequest(body, upstreamModel)
		default:
			upBody, err = anthropicToOpenAIRequest(body, upstreamModel, isOpenAIItself(p.BaseURL))
		}
		if err != nil {
			l.err = err
			msg := "invalid request: " + err.Error()
			if errors.Is(err, errToolCalls) {
				msg = errToolCalls.Error()
			}
			fail(http.StatusBadRequest, msg)
			return
		}

		path := "/chat/completions"
		switch {
		case embeddings:
			path = "/embeddings"
		case p.Type == formatAnthropic:
			path = "/messages"
		}
		req, err := s.upstreamRequest(r, p, path, upBody, same)
		if err != nil {
			l.err = err
			fail(http.StatusInternalServerError, "cannot build upstream request")
			return
		}
		resp, err := s.client.Do(req)
		if err != nil {
			if r.Context().Err() != nil {
				l.err = errors.New("client canceled")
				return
			}
			l.err = err
			fail(http.StatusBadGateway, "upstream request failed")
			return
		}
		defer func() { _ = resp.Body.Close() }()

		if resp.StatusCode >= 300 && resp.StatusCode < 400 {
			fail(http.StatusBadGateway, fmt.Sprintf("upstream redirected (%d); check the provider base_url", resp.StatusCode))
			return
		}

		copyResponseHeaders(w.Header(), resp.Header, same)
		l.status = resp.StatusCode

		// relay copies the upstream response as is. When the copy breaks
		// while the client is still there, it aborts the connection, so the
		// client sees a cut response rather than a clean end. The deferred
		// log line still runs.
		relay := func() {
			w.WriteHeader(resp.StatusCode)
			if l.err = copyFlush(w, resp.Body); l.err != nil && r.Context().Err() == nil {
				panic(http.ErrAbortHandler)
			}
		}

		if resp.StatusCode >= 400 {
			if same {
				relay()
				return
			}
			raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodyBytes))
			writeJSON(w, resp.StatusCode, errBody(resp.StatusCode, upstreamErrorMessage(resp.StatusCode, raw)))
			return
		}

		switch {
		case same:
			relay()
		case head.Stream:
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.WriteHeader(http.StatusOK)
			l.status = http.StatusOK
			if in == formatAnthropic {
				l.err = streamOpenAIToAnthropic(w, resp.Body, head.Model)
			} else {
				l.err = streamAnthropicToOpenAI(w, resp.Body, head.Model, includeUsage)
			}
		default:
			raw, err := io.ReadAll(resp.Body)
			if err != nil {
				l.err = err
				fail(http.StatusBadGateway, "upstream response read failed")
				return
			}
			var out []byte
			if in == formatAnthropic {
				out, err = openAIToAnthropicResponse(raw, head.Model)
			} else {
				out, err = anthropicToOpenAIResponse(raw, head.Model)
			}
			if err != nil {
				l.err = err
				fail(http.StatusBadGateway, "invalid upstream response")
				return
			}
			l.status = http.StatusOK
			writeJSON(w, http.StatusOK, out)
		}
	}
}

// isOpenAIItself reports whether baseURL is OpenAI's own API. Its reasoning
// models reject max_tokens and need max_completion_tokens; other
// OpenAI-compatible servers keep max_tokens, which they all accept.
func isOpenAIItself(baseURL string) bool {
	u, err := url.Parse(baseURL)
	return err == nil && strings.EqualFold(u.Hostname(), "api.openai.com")
}

// openCodeSessionHeader carries the conversation's session ID that OpenCode
// Go requires on every request.
const openCodeSessionHeader = "X-Opencode-Session"

// isOpenCodeGo reports whether baseURL is the OpenCode Go API, which
// rejects requests without an x-opencode-session header.
func isOpenCodeGo(baseURL string) bool {
	u, err := url.Parse(baseURL)
	return err == nil && strings.EqualFold(u.Scheme, "https") && strings.EqualFold(u.Hostname(), "opencode.ai") &&
		(u.Path == "/inference/go" || strings.HasPrefix(u.Path, "/inference/go/"))
}

// upstreamRequest builds the provider request to base_url plus path, with
// headers made from scratch. Client anthropic-* headers are copied only on
// Anthropic passthrough; the client's own auth headers are never forwarded.
// OpenCode Go gets the client's x-opencode-session, or a new ID when the
// client sent none.
func (s *server) upstreamRequest(r *http.Request, p *provider, path string, body []byte, passthrough bool) (*http.Request, error) {
	req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, p.BaseURL+path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if isOpenCodeGo(p.BaseURL) {
		session := r.Header.Get(openCodeSessionHeader)
		if session == "" {
			session = newID("ses_")
		}
		req.Header.Set(openCodeSessionHeader, session)
	}
	if p.Type == formatOpenAI {
		if p.APIKey != "" {
			req.Header.Set("Authorization", "Bearer "+p.APIKey)
		}
		return req, nil
	}
	if passthrough {
		for k, v := range r.Header {
			if strings.HasPrefix(k, "Anthropic-") {
				req.Header[k] = v
			}
		}
	}
	if req.Header.Get("Anthropic-Version") == "" {
		req.Header.Set("Anthropic-Version", anthropicVersion)
	}
	if p.APIKey != "" {
		req.Header.Set("X-Api-Key", p.APIKey)
	}
	return req, nil
}

// copyResponseHeaders copies the retry hints on every response, plus the
// content type and Anthropic rate-limit headers when the formats match.
func copyResponseHeaders(dst, src http.Header, same bool) {
	for k, v := range src {
		switch {
		case k == "Retry-After", k == "X-Should-Retry":
		case same && (k == "Content-Type" || strings.HasPrefix(k, "Anthropic-Ratelimit-")):
		default:
			continue
		}
		dst[k] = v
	}
}

// setModel rewrites only the model field and keeps every other field as is.
func setModel(body []byte, model string) ([]byte, error) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(body, &m); err != nil {
		return nil, err
	}
	if m == nil {
		return nil, errors.New("body is not a JSON object")
	}
	b, err := json.Marshal(model)
	if err != nil {
		return nil, err
	}
	m["model"] = b
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(m); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

// copyFlush copies src to w, flushing after every chunk so streams pass
// through without buffering.
func copyFlush(w http.ResponseWriter, src io.Reader) error {
	rc := http.NewResponseController(w)
	buf := make([]byte, 32<<10)
	for {
		n, err := src.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return werr
			}
			if ferr := rc.Flush(); ferr != nil && !errors.Is(ferr, http.ErrNotSupported) {
				return ferr
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

func writeJSON(w http.ResponseWriter, status int, body []byte) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}
