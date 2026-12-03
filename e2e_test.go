package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// End-to-end tests: the real handler in front of mock OpenAI and Anthropic
// upstreams, driven over HTTP the way clients such as Claude Code drive it.

const (
	e2eClientKey = "e2e-client-key"
	e2eOAKey     = "e2e-openai-provider-key"
	e2eANKey     = "e2e-anthropic-provider-key"
	e2eSchema    = `{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`
)

// ---- mock upstreams ----

// e2eSeen is one request a mock upstream received.
type e2eSeen struct {
	path, query string
	header      http.Header
	body        []byte
}

// e2eMock is a mock provider of one wire format. It answers with canned
// JSON or SSE picked by the request's stream flag and whether it has tools.
// It never calls t.Fatal; a wrong path or key gets a 404 or 401 so the
// test fails on the client side.
type e2eMock struct {
	format apiFormat
	key    string
	mu     sync.Mutex
	seen   []e2eSeen
}

func (m *e2eMock) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	m.mu.Lock()
	m.seen = append(m.seen, e2eSeen{r.URL.Path, r.URL.RawQuery, r.Header.Clone(), body})
	m.mu.Unlock()

	wantPath, gotKey := "/v1/chat/completions", strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
	if m.format == formatAnthropic {
		wantPath, gotKey = "/v1/messages", r.Header.Get("X-Api-Key")
	}
	if r.Method != http.MethodPost || r.URL.Path != wantPath {
		http.Error(w, `{"error":{"message":"mock: wrong path"}}`, http.StatusNotFound)
		return
	}
	if gotKey != m.key {
		http.Error(w, `{"error":{"message":"mock: wrong provider key"}}`, http.StatusUnauthorized)
		return
	}
	var req struct {
		Model  string          `json:"model"`
		Stream bool            `json:"stream"`
		Tools  json.RawMessage `json:"tools"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		http.Error(w, `{"error":{"message":"mock: bad JSON"}}`, http.StatusBadRequest)
		return
	}
	if req.Model == "limited" {
		w.Header().Set("Retry-After", "7")
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(e2eLimitedBody))
		return
	}
	tools := len(req.Tools) > 0
	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(e2eCannedStream(m.format, tools)))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(e2eCannedJSON(m.format, tools)))
}

// last returns the most recent request and how many were received.
func (m *e2eMock) last() (e2eSeen, int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.seen) == 0 {
		return e2eSeen{}, 0
	}
	return m.seen[len(m.seen)-1], len(m.seen)
}

func (m *e2eMock) count() int {
	_, n := m.last()
	return n
}

const e2eLimitedBody = `{"error":{"type":"rate_limit_error","message":"slow down"}}`

// e2eCannedJSON is a mock non-streaming reply. The OpenAI mock answers
// "Hello from OpenAI" or calls get_weather(Hanoi) after "Let me check.";
// the Anthropic mock does the same with "Hello from Anthropic" / "Checking.".
func e2eCannedJSON(format apiFormat, tools bool) string {
	switch {
	case format == formatOpenAI && !tools:
		return `{"id":"chatcmpl-up","object":"chat.completion","created":1,"model":"gpt-up",
			"choices":[{"index":0,"message":{"role":"assistant","content":"Hello from OpenAI"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":11,"completion_tokens":5,"total_tokens":16}}`
	case format == formatOpenAI:
		return `{"id":"chatcmpl-up","object":"chat.completion","created":1,"model":"gpt-up",
			"choices":[{"index":0,"message":{"role":"assistant","content":"Let me check.",
				"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Hanoi\"}"}}]},
				"finish_reason":"tool_calls"}],
			"usage":{"prompt_tokens":11,"completion_tokens":5,"total_tokens":16}}`
	case !tools:
		return `{"id":"msg_up1","type":"message","role":"assistant","model":"claude-up",
			"content":[{"type":"text","text":"Hello from Anthropic"}],
			"stop_reason":"end_turn","stop_sequence":null,
			"usage":{"input_tokens":9,"output_tokens":4,"cache_read_input_tokens":3}}`
	default:
		return `{"id":"msg_up1","type":"message","role":"assistant","model":"claude-up",
			"content":[{"type":"text","text":"Checking."},
				{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Hanoi"}}],
			"stop_reason":"tool_use","stop_sequence":null,
			"usage":{"input_tokens":9,"output_tokens":4,"cache_read_input_tokens":3}}`
	}
}

// e2eCannedStream is the streaming form of e2eCannedJSON, written the way
// real providers write it: an OpenAI keep-alive comment, a role chunk, tool
// arguments in fragments and a usage chunk after the finish chunk; Anthropic
// event: lines, a ping, an empty first partial_json and usage in
// message_delta.
func e2eCannedStream(format apiFormat, tools bool) string {
	var b strings.Builder
	if format == formatOpenAI {
		chunk := func(choice string) {
			b.WriteString(`data: {"id":"chatcmpl-up","object":"chat.completion.chunk","created":1,"model":"gpt-up","choices":[` + choice + "]}\n\n")
		}
		b.WriteString(": keep-alive\n\n")
		chunk(`{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}`)
		finish := "stop"
		if tools {
			chunk(`{"index":0,"delta":{"content":"Let me check."},"finish_reason":null}`)
			chunk(`{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}`)
			chunk(`{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]},"finish_reason":null}`)
			chunk(`{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Hanoi\"}"}}]},"finish_reason":null}`)
			finish = "tool_calls"
		} else {
			chunk(`{"index":0,"delta":{"content":"Hello"},"finish_reason":null}`)
			chunk(`{"index":0,"delta":{"content":" from OpenAI"},"finish_reason":null}`)
		}
		chunk(`{"index":0,"delta":{},"finish_reason":"` + finish + `"}`)
		b.WriteString(`data: {"id":"chatcmpl-up","object":"chat.completion.chunk","created":1,"model":"gpt-up","choices":[],"usage":{"prompt_tokens":11,"completion_tokens":5,"total_tokens":16}}` + "\n\n")
		b.WriteString("data: [DONE]\n\n")
		return b.String()
	}

	event := func(name, data string) {
		b.WriteString("event: " + name + "\ndata: " + data + "\n\n")
	}
	event("message_start", `{"type":"message_start","message":{"id":"msg_up1","type":"message","role":"assistant","model":"claude-up","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":9,"output_tokens":1,"cache_read_input_tokens":3}}}`)
	event("ping", `{"type":"ping"}`)
	event("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`)
	stop := "end_turn"
	if tools {
		event("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Checking."}}`)
		event("content_block_stop", `{"type":"content_block_stop","index":0}`)
		event("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{}}}`)
		event("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":""}}`)
		event("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}`)
		event("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"Hanoi\"}"}}`)
		event("content_block_stop", `{"type":"content_block_stop","index":1}`)
		stop = "tool_use"
	} else {
		event("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}`)
		event("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" from Anthropic"}}`)
		event("content_block_stop", `{"type":"content_block_stop","index":0}`)
	}
	event("message_delta", `{"type":"message_delta","delta":{"stop_reason":"`+stop+`","stop_sequence":null},"usage":{"output_tokens":4}}`)
	event("message_stop", `{"type":"message_stop"}`)
	return b.String()
}

// ---- the proxy under test ----

type e2eEnv struct {
	url    string
	client *http.Client
	oa, an *e2eMock
}

// e2eStart runs both mocks and mtllm in front of them. Provider "oa" is the
// OpenAI mock and "an" the Anthropic mock; alias "client-model" points to
// oa/gpt-up and "sonnet" to an/claude-up.
func e2eStart(t *testing.T) *e2eEnv {
	t.Helper()
	env := &e2eEnv{
		oa: &e2eMock{format: formatOpenAI, key: e2eOAKey},
		an: &e2eMock{format: formatAnthropic, key: e2eANKey},
	}
	oaSrv := httptest.NewServer(env.oa)
	t.Cleanup(oaSrv.Close)
	anSrv := httptest.NewServer(env.an)
	t.Cleanup(anSrv.Close)
	upClient := &http.Client{Transport: &http.Transport{}}
	t.Cleanup(upClient.CloseIdleConnections)

	cfg := &config{
		Listen:     defaultListen,
		ClientKeys: []string{e2eClientKey},
		Providers: map[string]*provider{
			"oa": {Type: formatOpenAI, BaseURL: oaSrv.URL + "/v1", APIKey: e2eOAKey},
			"an": {Type: formatAnthropic, BaseURL: anSrv.URL + "/v1", APIKey: e2eANKey},
		},
		Models: map[string]string{"client-model": "oa/gpt-up", "sonnet": "an/claude-up"},
	}
	px := httptest.NewServer(newServer(cfg, upClient))
	t.Cleanup(px.Close)
	env.url = px.URL
	env.client = &http.Client{Transport: &http.Transport{}}
	t.Cleanup(env.client.CloseIdleConnections)
	return env
}

// do sends a request to mtllm and returns the status, headers and body.
func (env *e2eEnv) do(t *testing.T, method, path, body string, header map[string]string) (int, http.Header, []byte) {
	t.Helper()
	var rd io.Reader
	if body != "" {
		rd = strings.NewReader(body)
	}
	req, err := http.NewRequest(method, env.url+path, rd)
	if err != nil {
		t.Fatal(err)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, v := range header {
		req.Header.Set(k, v)
	}
	resp, err := env.client.Do(req)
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

// e2eRoute is the path, auth and extra headers each inbound format uses:
// the OpenAI SDK's Bearer key, and Claude Code's x-api-key, anthropic-*
// headers and ?beta=true query.
func e2eRoute(in apiFormat) (string, map[string]string) {
	if in == formatOpenAI {
		return "/v1/chat/completions", map[string]string{"Authorization": "Bearer " + e2eClientKey}
	}
	return "/v1/messages?beta=true", map[string]string{
		"X-Api-Key":         e2eClientKey,
		"Anthropic-Version": "2023-06-01",
		"Anthropic-Beta":    "e2e-beta-2025",
	}
}

// ---- client requests ----

// e2eRequest builds a client request. The tools form carries a finished
// tool round trip (call, result) and asks again, as an agent loop does.
func e2eRequest(in apiFormat, model string, stream, tools bool) string {
	m := map[string]any{"model": model, "max_tokens": 1024}
	if stream {
		m["stream"] = true
	}
	raw := func(s string) json.RawMessage { return json.RawMessage(s) }
	if in == formatOpenAI {
		if stream {
			m["stream_options"] = map[string]any{"include_usage": true}
		}
		if !tools {
			m["messages"] = raw(`[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]`)
		} else {
			m["messages"] = raw(`[
				{"role":"system","content":"Be brief."},
				{"role":"user","content":"Weather in Hue?"},
				{"role":"assistant","content":null,"tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Hue\"}"}}]},
				{"role":"tool","tool_call_id":"call_0","content":"Sunny"},
				{"role":"user","content":"And Hanoi?"}]`)
			m["tools"] = raw(`[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":` + e2eSchema + `}}]`)
			m["tool_choice"] = "auto"
		}
	} else {
		m["system"] = raw(`[{"type":"text","text":"Be brief.","cache_control":{"type":"ephemeral"}}]`)
		if !tools {
			m["messages"] = raw(`[{"role":"user","content":"Hi"}]`)
		} else {
			m["messages"] = raw(`[
				{"role":"user","content":[{"type":"text","text":"Weather in Hue?"}]},
				{"role":"assistant","content":[{"type":"text","text":"Checking."},{"type":"tool_use","id":"toolu_0","name":"get_weather","input":{"city":"Hue"}}]},
				{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_0","content":"Sunny"},{"type":"text","text":"And Hanoi?","cache_control":{"type":"ephemeral"}}]}]`)
			m["tools"] = raw(`[{"name":"get_weather","description":"Weather","input_schema":` + e2eSchema + `}]`)
			m["tool_choice"] = map[string]any{"type": "auto"}
		}
	}
	b, _ := json.Marshal(m)
	return string(b)
}

// e2eTranslatedRequest is what the upstream must receive when the request
// is translated to the other format.
func e2eTranslatedRequest(in apiFormat, stream, tools bool) string {
	if in == formatAnthropic { // to OpenAI
		m := map[string]any{"model": "gpt-up", "max_tokens": 1024}
		if stream {
			m["stream"] = true
			m["stream_options"] = map[string]any{"include_usage": true}
		}
		if !tools {
			m["messages"] = json.RawMessage(`[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]`)
		} else {
			m["messages"] = json.RawMessage(`[
				{"role":"system","content":"Be brief."},
				{"role":"user","content":"Weather in Hue?"},
				{"role":"assistant","content":"Checking.","tool_calls":[{"id":"toolu_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Hue\"}"}}]},
				{"role":"tool","tool_call_id":"toolu_0","content":"Sunny"},
				{"role":"user","content":"And Hanoi?"}]`)
			m["tools"] = json.RawMessage(`[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":` + e2eSchema + `}}]`)
			m["tool_choice"] = "auto"
		}
		b, _ := json.Marshal(m)
		return string(b)
	}
	// to Anthropic
	m := map[string]any{"model": "claude-up", "max_tokens": 1024, "system": "Be brief."}
	if stream {
		m["stream"] = true
	}
	if !tools {
		m["messages"] = json.RawMessage(`[{"role":"user","content":[{"type":"text","text":"Hi"}]}]`)
	} else {
		m["messages"] = json.RawMessage(`[
			{"role":"user","content":[{"type":"text","text":"Weather in Hue?"}]},
			{"role":"assistant","content":[{"type":"tool_use","id":"call_0","name":"get_weather","input":{"city":"Hue"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_0","content":"Sunny"},{"type":"text","text":"And Hanoi?"}]}]`)
		m["tools"] = json.RawMessage(`[{"name":"get_weather","description":"Weather","input_schema":` + e2eSchema + `}]`)
		m["tool_choice"] = map[string]any{"type": "auto"}
	}
	b, _ := json.Marshal(m)
	return string(b)
}

// ---- client responses ----

// e2eReply is a client response reduced to what the tests compare.
type e2eReply struct {
	model, text, stop       string
	toolID, toolName, args  string // the first tool call; args compacted
	inTokens, outTokens     int    // input/prompt and output/completion
	hasUsage, streamWasDone bool
}

// e2eEvents splits an SSE body into events, skipping ":" comment lines, so
// it also reads raw provider streams that pass through unchanged.
func e2eEvents(t *testing.T, body string) []sseEvent {
	t.Helper()
	var evs []sseEvent
	for _, block := range strings.Split(strings.ReplaceAll(body, "\r\n", "\n"), "\n\n") {
		var ev sseEvent
		for _, line := range strings.Split(block, "\n") {
			switch {
			case strings.HasPrefix(line, "event: "):
				ev.name = strings.TrimPrefix(line, "event: ")
			case strings.HasPrefix(line, "data: "):
				ev.raw = strings.TrimPrefix(line, "data: ")
			}
		}
		if ev.raw == "" {
			continue
		}
		if ev.raw != "[DONE]" {
			if err := json.Unmarshal([]byte(ev.raw), &ev.data); err != nil {
				t.Fatalf("bad JSON payload %q: %v", ev.raw, err)
			}
		}
		evs = append(evs, ev)
	}
	return evs
}

func e2eCompact(t *testing.T, s string) string {
	t.Helper()
	var b bytes.Buffer
	if err := json.Compact(&b, []byte(s)); err != nil {
		t.Fatalf("arguments %q are not JSON: %v", s, err)
	}
	return b.String()
}

// e2eParse reduces a successful client response of format in.
func e2eParse(t *testing.T, in apiFormat, stream bool, body []byte) e2eReply {
	t.Helper()
	var r e2eReply
	num := func(v any) int { f, _ := v.(float64); return int(f) }
	switch {
	case in == formatOpenAI && !stream:
		var resp struct {
			Object  string `json:"object"`
			Model   string `json:"model"`
			Choices []struct {
				Message struct {
					Role      string           `json:"role"`
					Content   *string          `json:"content"`
					ToolCalls []openAIToolCall `json:"tool_calls"`
				} `json:"message"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
			Usage *openAIUsage `json:"usage"`
		}
		if err := json.Unmarshal(body, &resp); err != nil || len(resp.Choices) != 1 {
			t.Fatalf("not an OpenAI completion: %s", body)
		}
		if resp.Object != "chat.completion" || resp.Choices[0].Message.Role != "assistant" {
			t.Errorf("completion shape: %s", body)
		}
		c := resp.Choices[0]
		r.model, r.stop = resp.Model, c.FinishReason
		if c.Message.Content != nil {
			r.text = *c.Message.Content
		}
		if len(c.Message.ToolCalls) > 0 {
			tc := c.Message.ToolCalls[0]
			if tc.Type != "function" {
				t.Errorf("tool call type %q", tc.Type)
			}
			r.toolID, r.toolName, r.args = tc.ID, tc.Function.Name, e2eCompact(t, tc.Function.Arguments)
		}
		if resp.Usage != nil {
			r.hasUsage, r.inTokens, r.outTokens = true, resp.Usage.PromptTokens, resp.Usage.CompletionTokens
		}

	case in == formatAnthropic && !stream:
		var resp anthropicResponse
		if err := json.Unmarshal(body, &resp); err != nil {
			t.Fatalf("not an Anthropic message: %s", body)
		}
		if resp.Type != "message" || resp.Role != "assistant" || !strings.HasPrefix(resp.ID, "msg_") {
			t.Errorf("message shape: %s", body)
		}
		r.model, r.stop = resp.Model, resp.StopReason
		for _, b := range resp.Content {
			switch b.Type {
			case "text":
				r.text += b.Text
			case "tool_use":
				if r.toolID == "" {
					r.toolID, r.toolName, r.args = b.ID, b.Name, e2eCompact(t, string(b.Input))
				}
			}
		}
		r.hasUsage, r.inTokens, r.outTokens = true, resp.Usage.InputTokens, resp.Usage.OutputTokens

	case in == formatOpenAI:
		evs := e2eEvents(t, string(body))
		res := sseCollectOpenAI(t, evs)
		r.streamWasDone, r.text = res.done, res.content
		if len(evs) > 0 {
			r.model, _ = evs[0].data["model"].(string)
		}
		if n := len(res.finishes); n > 0 {
			r.stop = res.finishes[n-1]
			if n != 1 {
				t.Errorf("finish chunks: %v", res.finishes)
			}
		}
		if tc, ok := res.tools[0]; ok {
			r.toolID, r.toolName, r.args = tc[0], tc[1], e2eCompact(t, tc[2])
		}
		if res.usage != nil {
			r.hasUsage, r.inTokens, r.outTokens = true, num(res.usage["prompt_tokens"]), num(res.usage["completion_tokens"])
		}

	default: // Anthropic stream
		evs := e2eEvents(t, string(body))
		if len(evs) == 0 || evs[0].name != "message_start" || evs[len(evs)-1].name != "message_stop" {
			t.Fatalf("not an Anthropic event stream: %s", body)
		}
		msg, _ := evs[0].data["message"].(map[string]any)
		r.model, _ = msg["model"].(string)
		r.streamWasDone = true
		var args string
		for _, ev := range evs {
			switch ev.name {
			case "content_block_start":
				cb := ev.data["content_block"].(map[string]any)
				if cb["type"] == "tool_use" && r.toolID == "" {
					r.toolID, _ = cb["id"].(string)
					r.toolName, _ = cb["name"].(string)
				}
			case "content_block_delta":
				d := ev.data["delta"].(map[string]any)
				switch d["type"] {
				case "text_delta":
					r.text += d["text"].(string)
				case "input_json_delta":
					args += d["partial_json"].(string)
				}
			case "message_delta":
				d := ev.data["delta"].(map[string]any)
				r.stop, _ = d["stop_reason"].(string)
				if u, ok := ev.data["usage"].(map[string]any); ok {
					r.hasUsage, r.outTokens = true, num(u["output_tokens"])
					if v, ok := u["input_tokens"]; ok {
						r.inTokens = num(v)
					}
				}
			}
		}
		if r.toolID != "" {
			r.args = e2eCompact(t, args)
		}
	}
	return r
}

// ---- tests ----

// TestE2EMatrix runs every inbound format against every provider type,
// streaming and not, with and without a tool round trip.
func TestE2EMatrix(t *testing.T) {
	env := e2eStart(t)
	for _, in := range []apiFormat{formatOpenAI, formatAnthropic} {
		for _, prov := range []apiFormat{formatOpenAI, formatAnthropic} {
			for _, stream := range []bool{false, true} {
				for _, tools := range []bool{false, true} {
					name := fmt.Sprintf("%s_to_%s/stream=%v/tools=%v", in, prov, stream, tools)
					t.Run(name, func(t *testing.T) {
						e2eRunCase(t, env, in, prov, stream, tools)
					})
				}
			}
		}
	}
}

func e2eRunCase(t *testing.T, env *e2eEnv, in, prov apiFormat, stream, tools bool) {
	// The OpenAI provider is reached through an alias, the Anthropic one by
	// provider/model.
	model, upModel, mock := "client-model", "gpt-up", env.oa
	if prov == formatAnthropic {
		model, upModel, mock = "an/claude-up", "claude-up", env.an
	}
	same := in == prov
	reqBody := e2eRequest(in, model, stream, tools)
	path, header := e2eRoute(in)
	status, h, body := env.do(t, http.MethodPost, path, reqBody, header)
	if status != http.StatusOK {
		t.Fatalf("status = %d, body %s", status, body)
	}

	// What the upstream received.
	seen, n := mock.last()
	if n == 0 {
		t.Fatal("upstream got no request")
	}
	if seen.query != "" {
		t.Errorf("client query string reached the upstream: %q", seen.query)
	}
	for k, vs := range seen.header {
		for _, v := range vs {
			if strings.Contains(v, e2eClientKey) {
				t.Errorf("client key forwarded in header %s", k)
			}
		}
	}
	if prov == formatAnthropic {
		if v := seen.header.Get("Anthropic-Version"); v != "2023-06-01" {
			t.Errorf("anthropic-version = %q", v)
		}
		if got, want := seen.header.Get("Anthropic-Beta") != "", same; got != want {
			t.Errorf("anthropic-beta forwarded = %v, want %v", got, want)
		}
	}
	if same {
		var want map[string]json.RawMessage
		if err := json.Unmarshal([]byte(reqBody), &want); err != nil {
			t.Fatal(err)
		}
		want["model"], _ = json.Marshal(upModel)
		wantBody, _ := json.Marshal(want)
		coreJSONEqual(t, seen.body, wantBody) // cache_control and the rest kept as sent
	} else {
		coreJSONEqual(t, seen.body, []byte(e2eTranslatedRequest(in, stream, tools)))
	}

	// What the client received.
	ct := h.Get("Content-Type")
	if stream && !strings.HasPrefix(ct, "text/event-stream") || !stream && !strings.HasPrefix(ct, "application/json") {
		t.Errorf("content-type = %q", ct)
	}
	if same {
		if want := e2eCannedJSON(prov, tools); stream {
			want = e2eCannedStream(prov, tools)
			if string(body) != want {
				t.Errorf("stream not passed through byte for byte:\n%s", body)
			}
		} else if string(body) != want {
			t.Errorf("body not passed through byte for byte:\n%s", body)
		}
	}
	if in == formatAnthropic && prov == formatOpenAI && stream {
		// Strict protocol check of the translated event stream.
		m := sseCheckAnthropic(t, sseParse(t, string(body)))
		if m.input != 11 || m.output != 5 {
			t.Errorf("stream usage = %v/%v, want 11/5", m.input, m.output)
		}
	}

	got := e2eParse(t, in, stream, body)
	want := e2eReply{text: "Hello from OpenAI", streamWasDone: stream}
	if prov == formatAnthropic {
		want.text = "Hello from Anthropic"
	}
	if tools {
		want.text, want.toolID, want.toolName, want.args = "Let me check.", "call_1", "get_weather", `{"city":"Hanoi"}`
		if prov == formatAnthropic {
			want.text, want.toolID = "Checking.", "toolu_1"
		}
	}
	switch {
	case in == formatOpenAI && tools:
		want.stop = "tool_calls"
	case in == formatOpenAI:
		want.stop = "stop"
	case tools:
		want.stop = "tool_use"
	default:
		want.stop = "end_turn"
	}
	// Passthrough echoes the upstream's model; translation echoes the client's.
	want.model = model
	if same {
		want.model = upModel
	}
	// Translated usage: Anthropic cache reads count as OpenAI prompt tokens.
	switch {
	case same:
		want.hasUsage, want.inTokens, want.outTokens = got.hasUsage, got.inTokens, got.outTokens
	case prov == formatOpenAI:
		want.hasUsage, want.inTokens, want.outTokens = true, 11, 5
	default:
		want.hasUsage, want.inTokens, want.outTokens = true, 12, 4
	}
	if got != want {
		t.Errorf("reply:\n got %+v\nwant %+v", got, want)
	}
}

func TestE2ERouting(t *testing.T) {
	env := e2eStart(t)
	for _, c := range []struct {
		name, model, upModel string
		mock                 *e2eMock
	}{
		{"alias to openai provider", "client-model", "gpt-up", env.oa},
		{"alias to anthropic provider", "sonnet", "claude-up", env.an},
		{"provider/model", "oa/gpt-direct", "gpt-direct", env.oa},
		{"model id with slashes", "oa/vendor/family/gpt-up", "vendor/family/gpt-up", env.oa},
	} {
		t.Run(c.name, func(t *testing.T) {
			path, header := e2eRoute(formatOpenAI)
			status, _, body := env.do(t, http.MethodPost, path, e2eRequest(formatOpenAI, c.model, false, false), header)
			if status != http.StatusOK {
				t.Fatalf("status = %d, body %s", status, body)
			}
			seen, _ := c.mock.last()
			var up struct {
				Model string `json:"model"`
			}
			if err := json.Unmarshal(seen.body, &up); err != nil || up.Model != c.upModel {
				t.Errorf("upstream model = %q, want %q", up.Model, c.upModel)
			}
			if got := e2eParse(t, formatOpenAI, false, body); got.text == "" {
				t.Errorf("empty reply: %s", body)
			}
		})
	}
}

func TestE2EUnknownModel(t *testing.T) {
	env := e2eStart(t)
	for _, in := range []apiFormat{formatOpenAI, formatAnthropic} {
		for _, model := range []string{"no-such-alias", "nope/m", "oa/"} {
			t.Run(string(in)+"/"+model, func(t *testing.T) {
				before := env.oa.count() + env.an.count()
				path, header := e2eRoute(in)
				status, _, body := env.do(t, http.MethodPost, path, e2eRequest(in, model, false, false), header)
				if status != http.StatusNotFound {
					t.Fatalf("status = %d, want 404, body %s", status, body)
				}
				if typ := coreErrorType(t, in, body); typ != "not_found_error" {
					t.Errorf("error type = %q", typ)
				}
				if !strings.Contains(string(body), "unknown model: "+model) {
					t.Errorf("message does not name the model: %s", body)
				}
				if env.oa.count()+env.an.count() != before {
					t.Error("an upstream was called")
				}
			})
		}
	}
}

func TestE2EAuthRejected(t *testing.T) {
	env := e2eStart(t)
	for _, c := range []struct {
		name, method, path string
		in                 apiFormat
		header             map[string]string
	}{
		{"chat no key", http.MethodPost, "/v1/chat/completions", formatOpenAI, nil},
		{"chat wrong bearer", http.MethodPost, "/v1/chat/completions", formatOpenAI, map[string]string{"Authorization": "Bearer nope"}},
		{"messages no key", http.MethodPost, "/v1/messages", formatAnthropic, nil},
		{"messages wrong x-api-key", http.MethodPost, "/v1/messages", formatAnthropic, map[string]string{"X-Api-Key": "nope"}},
		{"messages provider key", http.MethodPost, "/v1/messages", formatAnthropic, map[string]string{"X-Api-Key": e2eANKey}},
		{"embeddings no key", http.MethodPost, "/v1/embeddings", formatOpenAI, nil},
		{"embeddings wrong bearer", http.MethodPost, "/v1/embeddings", formatOpenAI, map[string]string{"Authorization": "Bearer nope"}},
		{"models no key", http.MethodGet, "/v1/models", formatOpenAI, nil},
	} {
		t.Run(c.name, func(t *testing.T) {
			before := env.oa.count() + env.an.count()
			body := ""
			if c.method == http.MethodPost {
				body = e2eRequest(c.in, "client-model", false, false)
			}
			status, _, resp := env.do(t, c.method, c.path, body, c.header)
			if status != http.StatusUnauthorized {
				t.Fatalf("status = %d, want 401, body %s", status, resp)
			}
			if typ := coreErrorType(t, c.in, resp); typ != "authentication_error" {
				t.Errorf("error type = %q", typ)
			}
			if env.oa.count()+env.an.count() != before {
				t.Error("an upstream was called")
			}
		})
	}
}

// TestE2EUpstreamError sends a model the mocks rate-limit: a 429 with
// Retry-After reaches every client, raw on passthrough and in the client's
// error shape when translated.
func TestE2EUpstreamError(t *testing.T) {
	env := e2eStart(t)
	for _, in := range []apiFormat{formatOpenAI, formatAnthropic} {
		for _, prov := range []string{"oa", "an"} {
			for _, stream := range []bool{false, true} {
				same := (in == formatOpenAI) == (prov == "oa")
				t.Run(fmt.Sprintf("%s_to_%s/stream=%v", in, prov, stream), func(t *testing.T) {
					path, header := e2eRoute(in)
					status, h, body := env.do(t, http.MethodPost, path, e2eRequest(in, prov+"/limited", stream, false), header)
					if status != http.StatusTooManyRequests {
						t.Fatalf("status = %d, want 429, body %s", status, body)
					}
					if h.Get("Retry-After") != "7" {
						t.Errorf("retry-after = %q", h.Get("Retry-After"))
					}
					if same {
						if string(body) != e2eLimitedBody {
							t.Errorf("error body not passed through: %s", body)
						}
						return
					}
					if typ := coreErrorType(t, in, body); typ != "rate_limit_error" {
						t.Errorf("error type = %q", typ)
					}
					if !strings.Contains(string(body), "upstream: slow down") {
						t.Errorf("upstream message lost: %s", body)
					}
				})
			}
		}
	}
}

func TestE2EModelsAndHealth(t *testing.T) {
	env := e2eStart(t)
	want := `{"object":"list","data":[
		{"id":"client-model","object":"model","created":0,"owned_by":"mtllm"},
		{"id":"sonnet","object":"model","created":0,"owned_by":"mtllm"}]}`
	for _, header := range []map[string]string{
		{"Authorization": "Bearer " + e2eClientKey},
		{"X-Api-Key": e2eClientKey, "Anthropic-Version": "2023-06-01"},
	} {
		status, _, body := env.do(t, http.MethodGet, "/v1/models", "", header)
		if status != http.StatusOK {
			t.Fatalf("models: status = %d, body %s", status, body)
		}
		coreJSONEqual(t, body, []byte(want))
	}

	status, h, body := env.do(t, http.MethodGet, "/health", "", nil)
	if status != http.StatusOK || !strings.HasPrefix(h.Get("Content-Type"), "application/json") {
		t.Fatalf("health: status = %d, content-type %q", status, h.Get("Content-Type"))
	}
	coreJSONEqual(t, body, []byte(`{"status":"ok"}`))
}
