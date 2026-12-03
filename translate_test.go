package main

import (
	"encoding/json"
	"errors"
	"reflect"
	"regexp"
	"strings"
	"testing"
)

// trDecode unmarshals JSON into a generic value for semantic comparison.
func trDecode(t *testing.T, b []byte) any {
	t.Helper()
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		t.Fatalf("invalid JSON %q: %v", b, err)
	}
	return v
}

// trAssertJSON compares got and want as JSON values, ignoring key order.
func trAssertJSON(t *testing.T, got []byte, want string) {
	t.Helper()
	if !reflect.DeepEqual(trDecode(t, got), trDecode(t, []byte(want))) {
		t.Errorf("JSON mismatch\n got: %s\nwant: %s", got, want)
	}
}

// trPop removes a top-level key from a JSON object and returns the rest
// re-encoded, plus the removed value.
func trPop(t *testing.T, b []byte, key string) ([]byte, any) {
	t.Helper()
	m, ok := trDecode(t, b).(map[string]any)
	if !ok {
		t.Fatalf("not a JSON object: %s", b)
	}
	v := m[key]
	delete(m, key)
	out, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return out, v
}

var trIDPattern = regexp.MustCompile(`^[0-9a-f]{24}$`)

// trAssertID checks that id is prefix plus 24 lowercase hex characters.
func trAssertID(t *testing.T, id any, prefix string) {
	t.Helper()
	s, _ := id.(string)
	rest, ok := strings.CutPrefix(s, prefix)
	if !ok || !trIDPattern.MatchString(rest) {
		t.Errorf("id %q is not %q plus 24 hex characters", s, prefix)
	}
}

type trCase struct {
	name string
	in   string
	want string
}

func TestTranslateAnthropicToOpenAIRequest(t *testing.T) {
	cases := []trCase{
		{
			name: "system string and text-only user, dropped fields",
			in: `{"model":"claude-x","system":"be brief","max_tokens":100,"temperature":0.5,"top_p":0.9,"top_k":5,
				"metadata":{"user_id":"u"},"thinking":{"type":"enabled","budget_tokens":1024},
				"messages":[{"role":"user","content":"hi"}]}`,
			want: `{"model":"up","max_tokens":100,"temperature":0.5,"top_p":0.9,"messages":[
				{"role":"system","content":"be brief"},
				{"role":"user","content":"hi"}]}`,
		},
		{
			name: "system blocks joined and cache_control dropped, single text block becomes a string",
			in: `{"model":"m","max_tokens":10,"system":[
					{"type":"text","text":"a","cache_control":{"type":"ephemeral"}},
					{"type":"text","text":"b"}],
				"messages":[{"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]}]}`,
			want: `{"model":"up","max_tokens":10,"messages":[
				{"role":"system","content":"a\n\nb"},
				{"role":"user","content":"hi"}]}`,
		},
		{
			name: "empty system omitted",
			in:   `{"model":"m","max_tokens":10,"system":[],"messages":[{"role":"user","content":"hi"}]}`,
			want: `{"model":"up","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "mixed text and images",
			in: `{"model":"m","max_tokens":10,"messages":[{"role":"user","content":[
				{"type":"text","text":"look"},
				{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},
				{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]}`,
			want: `{"model":"up","max_tokens":10,"messages":[{"role":"user","content":[
				{"type":"text","text":"look"},
				{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
				{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}`,
		},
		{
			name: "assistant text blocks joined",
			in: `{"model":"m","max_tokens":10,"messages":[
				{"role":"user","content":"q"},
				{"role":"assistant","content":[
					{"type":"text","text":"let me"},
					{"type":"text","text":"check"}]},
				{"role":"user","content":[{"type":"text","text":"next"}]}]}`,
			want: `{"model":"up","max_tokens":10,"messages":[
				{"role":"user","content":"q"},
				{"role":"assistant","content":"let me\n\ncheck"},
				{"role":"user","content":"next"}]}`,
		},
		{
			name: "thinking blocks dropped",
			in: `{"model":"m","max_tokens":10,"messages":[
				{"role":"user","content":"q"},
				{"role":"assistant","content":[
					{"type":"thinking","thinking":"hmm","signature":"sig"},
					{"type":"redacted_thinking","data":"xyz"},
					{"type":"text","text":"answer"}]}]}`,
			want: `{"model":"up","max_tokens":10,"messages":[
				{"role":"user","content":"q"},
				{"role":"assistant","content":"answer"}]}`,
		},
		{
			name: "thinking-only assistant skipped",
			in: `{"model":"m","max_tokens":10,
				"messages":[
					{"role":"user","content":"q"},
					{"role":"assistant","content":[{"type":"thinking","thinking":"hmm","signature":"sig"}]},
					{"role":"user","content":"again"}]}`,
			want: `{"model":"up","max_tokens":10,"messages":[
				{"role":"user","content":"q"},
				{"role":"user","content":"again"}]}`,
		},
		{
			name: "stop_sequences become stop",
			in:   `{"model":"m","max_tokens":10,"stop_sequences":["END","STOP"],"messages":[{"role":"user","content":"q"}]}`,
			want: `{"model":"up","max_tokens":10,"stop":["END","STOP"],"messages":[{"role":"user","content":"q"}]}`,
		},
		{
			name: "stream adds stream_options",
			in:   `{"model":"m","max_tokens":10,"stream":true,"messages":[{"role":"user","content":"q"}]}`,
			want: `{"model":"up","max_tokens":10,"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"q"}]}`,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := anthropicToOpenAIRequest([]byte(c.in), "up", false)
			if err != nil {
				t.Fatal(err)
			}
			trAssertJSON(t, got, c.want)
		})
	}
}

func TestTranslateOpenAIToAnthropicRequest(t *testing.T) {
	cases := []trCase{
		{
			name: "system and developer joined, string content becomes blocks, default max_tokens",
			in: `{"model":"gpt","n":2,"seed":1,"user":"u","messages":[
				{"role":"system","content":"a"},
				{"role":"user","content":"hi"},
				{"role":"developer","content":[{"type":"text","text":"b"},{"type":"text","text":"c"}]}]}`,
			want: `{"model":"up","max_tokens":8192,"system":"a\n\nb\n\nc","messages":[
				{"role":"user","content":[{"type":"text","text":"hi"}]}]}`,
		},
		{
			name: "data URL and http images, other parts dropped",
			in: `{"model":"gpt","messages":[{"role":"user","content":[
				{"type":"text","text":"see"},
				{"type":"text","text":""},
				{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,QUJD","detail":"high"}},
				{"type":"image_url","image_url":{"url":"https://example.com/x.png"}},
				{"type":"image_url","image_url":{"url":"ftp://example.com/x.png"}},
				{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}},
				{"type":"file","file":{"file_id":"f1"}}]}]}`,
			want: `{"model":"up","max_tokens":8192,"messages":[{"role":"user","content":[
				{"type":"text","text":"see"},
				{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"QUJD"}},
				{"type":"image","source":{"type":"url","url":"https://example.com/x.png"}}]}]}`,
		},
		{
			name: "consecutive messages of one role merge, empty tool_calls is not a tool call",
			in: `{"model":"gpt","messages":[
				{"role":"user","content":"q"},
				{"role":"user","content":"more"},
				{"role":"assistant","content":"a","tool_calls":[]},
				{"role":"assistant","content":"b","tool_calls":null,"function_call":null}]}`,
			want: `{"model":"up","max_tokens":8192,"messages":[
				{"role":"user","content":[{"type":"text","text":"q"},{"type":"text","text":"more"}]},
				{"role":"assistant","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}`,
		},
		{
			name: "max_completion_tokens wins over max_tokens",
			in:   `{"model":"gpt","max_completion_tokens":50,"max_tokens":20,"messages":[{"role":"user","content":"q"}]}`,
			want: `{"model":"up","max_tokens":50,"messages":[{"role":"user","content":[{"type":"text","text":"q"}]}]}`,
		},
		{
			name: "max_tokens used when max_completion_tokens is absent",
			in:   `{"model":"gpt","max_tokens":20,"messages":[{"role":"user","content":"q"}]}`,
			want: `{"model":"up","max_tokens":20,"messages":[{"role":"user","content":[{"type":"text","text":"q"}]}]}`,
		},
		{
			name: "temperature clamped to 1, top_p dropped when both are set",
			in:   `{"model":"gpt","temperature":1.7,"top_p":0.5,"messages":[{"role":"user","content":"q"}]}`,
			want: `{"model":"up","max_tokens":8192,"temperature":1,"messages":[{"role":"user","content":[{"type":"text","text":"q"}]}]}`,
		},
		{
			name: "top_p kept without temperature",
			in:   `{"model":"gpt","top_p":0.5,"messages":[{"role":"user","content":"q"}]}`,
			want: `{"model":"up","max_tokens":8192,"top_p":0.5,"messages":[{"role":"user","content":[{"type":"text","text":"q"}]}]}`,
		},
		{
			name: "temperature in range kept",
			in:   `{"model":"gpt","temperature":0.3,"messages":[{"role":"user","content":"q"}]}`,
			want: `{"model":"up","max_tokens":8192,"temperature":0.3,"messages":[{"role":"user","content":[{"type":"text","text":"q"}]}]}`,
		},
		{
			name: "stop as a string",
			in:   `{"model":"gpt","stop":"END","messages":[{"role":"user","content":"q"}]}`,
			want: `{"model":"up","max_tokens":8192,"stop_sequences":["END"],"messages":[{"role":"user","content":[{"type":"text","text":"q"}]}]}`,
		},
		{
			name: "stop as an array",
			in:   `{"model":"gpt","stop":["a","","b"],"messages":[{"role":"user","content":"q"}]}`,
			want: `{"model":"up","max_tokens":8192,"stop_sequences":["a","b"],"messages":[{"role":"user","content":[{"type":"text","text":"q"}]}]}`,
		},
		{
			name: "stream kept, stream_options dropped",
			in:   `{"model":"gpt","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"q"}]}`,
			want: `{"model":"up","max_tokens":8192,"stream":true,"messages":[{"role":"user","content":[{"type":"text","text":"q"}]}]}`,
		},
		{
			name: "audio-only user message skipped",
			in: `{"model":"gpt","messages":[
				{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]},
				{"role":"user","content":"hi"}]}`,
			want: `{"model":"up","max_tokens":8192,"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}`,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := openAIToAnthropicRequest([]byte(c.in), "up")
			if err != nil {
				t.Fatal(err)
			}
			trAssertJSON(t, got, c.want)
		})
	}
}

// TestTranslateToolHistoryRejected checks that tool content in the history
// fails with errToolCalls instead of being dropped.
func TestTranslateToolHistoryRejected(t *testing.T) {
	anthropic := map[string]string{
		"assistant tool_use": `[{"role":"user","content":"q"},
			{"role":"assistant","content":[{"type":"text","text":"calling"},{"type":"tool_use","id":"t1","name":"f","input":{}}]}]`,
		"user tool_result": `[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"},{"type":"text","text":"next"}]}]`,
	}
	for name, msgs := range anthropic {
		t.Run("anthropic/"+name, func(t *testing.T) {
			out, err := anthropicToOpenAIRequest([]byte(`{"model":"m","max_tokens":10,"messages":`+msgs+`}`), "up", false)
			if !errors.Is(err, errToolCalls) {
				t.Errorf("err = %v, want errToolCalls; out %s", err, out)
			}
		})
	}
	openAI := map[string]string{
		"assistant tool_calls": `[{"role":"user","content":"q"},
			{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]`,
		"assistant function_call": `[{"role":"user","content":"q"},
			{"role":"assistant","content":null,"function_call":{"name":"f","arguments":"{}"}}]`,
		"tool message":     `[{"role":"user","content":"q"},{"role":"tool","tool_call_id":"c1","content":"ok"}]`,
		"function message": `[{"role":"user","content":"q"},{"role":"function","name":"f","content":"ok"}]`,
	}
	for name, msgs := range openAI {
		t.Run("openai/"+name, func(t *testing.T) {
			out, err := openAIToAnthropicRequest([]byte(`{"model":"gpt","messages":`+msgs+`}`), "up")
			if !errors.Is(err, errToolCalls) {
				t.Errorf("err = %v, want errToolCalls; out %s", err, out)
			}
		})
	}
}

func TestTranslateOpenAIToAnthropicResponse(t *testing.T) {
	cases := []trCase{
		{
			name: "text only, reasoning dropped",
			in: `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"up",
				"choices":[{"index":0,"message":{"role":"assistant","content":"hi","reasoning_content":"thinking"},"finish_reason":"stop"}],
				"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}`,
			want: `{"type":"message","role":"assistant","model":"client","content":[{"type":"text","text":"hi"}],
				"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":4}}`,
		},
		{
			name: "unknown finish_reason maps to end_turn, missing usage is zero",
			in:   `{"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"tool_calls"}]}`,
			want: `{"type":"message","role":"assistant","model":"client","content":[{"type":"text","text":"ok"}],
				"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}`,
		},
		{
			name: "empty content gives []",
			in:   `{"choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":0}}`,
			want: `{"type":"message","role":"assistant","model":"client","content":[],
				"stop_reason":"max_tokens","stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":0}}`,
		},
		{
			name: "content_filter maps to refusal",
			in:   `{"choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":"content_filter"}]}`,
			want: `{"type":"message","role":"assistant","model":"client","content":[],
				"stop_reason":"refusal","stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}`,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := openAIToAnthropicResponse([]byte(c.in), "client")
			if err != nil {
				t.Fatal(err)
			}
			rest, id := trPop(t, got, "id")
			trAssertID(t, id, "msg_")
			trAssertJSON(t, rest, c.want)
		})
	}
}

func TestTranslateAnthropicToOpenAIResponse(t *testing.T) {
	cases := []trCase{
		{
			name: "text blocks joined, usage includes cache tokens",
			in: `{"id":"msg_up","type":"message","role":"assistant","model":"claude-up",
				"content":[{"type":"text","text":"Hello, "},{"type":"text","text":"world"}],
				"stop_reason":"end_turn","stop_sequence":null,
				"usage":{"input_tokens":10,"cache_creation_input_tokens":2,"cache_read_input_tokens":3,"output_tokens":5}}`,
			want: `{"id":"msg_up","object":"chat.completion","model":"client","choices":[{"index":0,
				"message":{"role":"assistant","content":"Hello, world"},"finish_reason":"stop"}],
				"usage":{"prompt_tokens":15,"completion_tokens":5,"total_tokens":20}}`,
		},
		{
			name: "thinking and other blocks dropped, unknown stop_reason maps to stop",
			in: `{"id":"msg_up","type":"message","role":"assistant","model":"claude-up","content":[
					{"type":"thinking","thinking":"hmm","signature":"sig"},
					{"type":"text","text":"calling"},
					{"type":"tool_use","id":"t1","name":"f","input":{"a": 1}}],
				"stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":2}}`,
			want: `{"id":"msg_up","object":"chat.completion","model":"client","choices":[{"index":0,
				"message":{"role":"assistant","content":"calling"},"finish_reason":"stop"}],
				"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`,
		},
		{
			name: "empty content gives null",
			in:   `{"id":"msg_up","type":"message","role":"assistant","content":[],"stop_reason":"max_tokens","usage":{"input_tokens":1,"output_tokens":0}}`,
			want: `{"id":"msg_up","object":"chat.completion","model":"client","choices":[{"index":0,
				"message":{"role":"assistant","content":null},"finish_reason":"length"}],
				"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}`,
		},
		{
			name: "context window exceeded maps to length",
			in:   `{"id":"msg_up","type":"message","role":"assistant","content":[{"type":"text","text":"x"}],"stop_reason":"model_context_window_exceeded","usage":{"input_tokens":1,"output_tokens":1}}`,
			want: `{"id":"msg_up","object":"chat.completion","model":"client","choices":[{"index":0,
				"message":{"role":"assistant","content":"x"},"finish_reason":"length"}],
				"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := anthropicToOpenAIResponse([]byte(c.in), "client")
			if err != nil {
				t.Fatal(err)
			}
			rest, created := trPop(t, got, "created")
			if n, _ := created.(float64); n <= 0 {
				t.Errorf("created = %v, want a unix time", created)
			}
			trAssertJSON(t, rest, c.want)
		})
	}
}

func TestTranslateMaxCompletionTokens(t *testing.T) {
	in := `{"model":"m","max_tokens":32000,"messages":[{"role":"user","content":"q"}]}`
	got, err := anthropicToOpenAIRequest([]byte(in), "up", true)
	if err != nil {
		t.Fatal(err)
	}
	trAssertJSON(t, got, `{"model":"up","max_completion_tokens":32000,"messages":[{"role":"user","content":"q"}]}`)
}

func TestTranslateMalformedInput(t *testing.T) {
	converters := map[string]func([]byte, string) ([]byte, error){
		"anthropicToOpenAIRequest": func(b []byte, m string) ([]byte, error) {
			return anthropicToOpenAIRequest(b, m, false)
		},
		"openAIToAnthropicRequest":  openAIToAnthropicRequest,
		"openAIToAnthropicResponse": openAIToAnthropicResponse,
		"anthropicToOpenAIResponse": anthropicToOpenAIResponse,
	}
	cases := []struct{ name, conv, in string }{
		{"bad JSON", "anthropicToOpenAIRequest", `{"model":`},
		{"bad JSON", "openAIToAnthropicRequest", `{"model":`},
		{"bad JSON", "openAIToAnthropicResponse", `not json`},
		{"bad JSON", "anthropicToOpenAIResponse", `not json`},
		{"numeric content", "anthropicToOpenAIRequest", `{"model":"m","max_tokens":1,"messages":[{"role":"user","content":42}]}`},
		{"object system", "anthropicToOpenAIRequest", `{"model":"m","max_tokens":1,"system":{"a":1},"messages":[]}`},
		{"numeric content", "openAIToAnthropicRequest", `{"model":"m","messages":[{"role":"user","content":42}]}`},
		{"object system content", "openAIToAnthropicRequest", `{"model":"m","messages":[{"role":"system","content":{"a":1}}]}`},
		{"numeric stop", "openAIToAnthropicRequest", `{"model":"m","stop":1,"messages":[]}`},
		{"no choices", "openAIToAnthropicResponse", `{"id":"x","choices":[]}`},
		{"content not an array", "anthropicToOpenAIResponse", `{"id":"x","content":"text"}`},
	}
	for _, c := range cases {
		t.Run(c.conv+"/"+c.name, func(t *testing.T) {
			if out, err := converters[c.conv]([]byte(c.in), "m"); err == nil {
				t.Errorf("want an error, got %s", out)
			}
		})
	}
}

func TestTranslateEmptyMessages(t *testing.T) {
	got, err := anthropicToOpenAIRequest([]byte(`{"model":"m","max_tokens":1,"messages":[]}`), "up", false)
	if err != nil {
		t.Fatal(err)
	}
	trAssertJSON(t, got, `{"model":"up","max_tokens":1,"messages":[]}`)
	got, err = openAIToAnthropicRequest([]byte(`{"model":"m","messages":[]}`), "up")
	if err != nil {
		t.Fatal(err)
	}
	trAssertJSON(t, got, `{"model":"up","max_tokens":8192,"messages":[]}`)
}

func TestTranslateStopReasonMaps(t *testing.T) {
	toAnthropic := map[string]string{
		"length":         "max_tokens",
		"content_filter": "refusal",
		"stop":           "end_turn",
		"":               "end_turn",
		"tool_calls":     "end_turn",
		"something_new":  "end_turn",
	}
	for in, want := range toAnthropic {
		if got := anthropicStopReason(in); got != want {
			t.Errorf("anthropicStopReason(%q) = %q, want %q", in, got, want)
		}
	}
	toOpenAI := map[string]string{
		"tool_use":                      "stop",
		"max_tokens":                    "length",
		"model_context_window_exceeded": "length",
		"refusal":                       "content_filter",
		"end_turn":                      "stop",
		"stop_sequence":                 "stop",
		"pause_turn":                    "stop",
		"":                              "stop",
		"something_new":                 "stop",
	}
	for in, want := range toOpenAI {
		if got := openAIFinishReason(in); got != want {
			t.Errorf("openAIFinishReason(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestTranslateErrorType(t *testing.T) {
	cases := map[int]string{
		400: "invalid_request_error",
		401: "authentication_error",
		403: "permission_error",
		404: "not_found_error",
		413: "request_too_large",
		429: "rate_limit_error",
		529: "overloaded_error",
		500: "api_error",
		502: "api_error",
		503: "api_error",
		409: "invalid_request_error",
		422: "invalid_request_error",
	}
	for status, want := range cases {
		if got := errorType(status); got != want {
			t.Errorf("errorType(%d) = %q, want %q", status, got, want)
		}
	}
}

func TestTranslateErrorBodies(t *testing.T) {
	if got, want := string(openAIError(429, "slow down")),
		`{"error":{"code":null,"message":"slow down","param":null,"type":"rate_limit_error"}}`; got != want {
		t.Errorf("openAIError = %s, want %s", got, want)
	}
	if got, want := string(anthropicError(529, "busy")),
		`{"error":{"message":"busy","type":"overloaded_error"},"type":"error"}`; got != want {
		t.Errorf("anthropicError = %s, want %s", got, want)
	}
}

func TestTranslateUpstreamErrorMessage(t *testing.T) {
	long := strings.Repeat("a", 600)
	cases := []struct {
		name   string
		status int
		body   string
		want   string
	}{
		{"OpenAI and Anthropic shape", 400, `{"error":{"message":"bad key","type":"invalid_request_error"}}`, "upstream: bad key"},
		{"Anthropic envelope", 529, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, "upstream: Overloaded"},
		{"Gemini-style array", 400, `[{"error":{"code":400,"message":"gemini bad","status":"INVALID_ARGUMENT"}}]`, "upstream: gemini bad"},
		{"error string", 500, `{"error":"plain failure"}`, "upstream: plain failure"},
		{"top-level message", 404, `{"message":"no such model"}`, "upstream: no such model"},
		{"plain text trimmed", 502, "  bad gateway from proxy \n", "upstream: bad gateway from proxy"},
		{"long text truncated", 500, long, "upstream: " + long[:500]},
		{"empty body", 503, "", "upstream: Service Unavailable"},
		{"invalid UTF-8", 502, "\xff\xfe", "upstream: Bad Gateway"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := upstreamErrorMessage(c.status, []byte(c.body)); got != c.want {
				t.Errorf("got %q, want %q", got, c.want)
			}
		})
	}
}

func TestTranslateJSONSet(t *testing.T) {
	for raw, want := range map[string]bool{
		``: false, `null`: false, ` null `: false, `""`: false, `[]`: false, `[ ]`: false, `{}`: false, "{\n}": false,
		`"none"`: true, `[1]`: true, `{"a":1}`: true, `0`: true, `false`: true,
	} {
		if got := jsonSet(json.RawMessage(raw)); got != want {
			t.Errorf("jsonSet(%q) = %v, want %v", raw, got, want)
		}
	}
}

func TestTranslateNewID(t *testing.T) {
	seen := map[string]bool{}
	for range 100 {
		id := newID("msg_")
		trAssertID(t, id, "msg_")
		if seen[id] {
			t.Fatalf("duplicate id %q", id)
		}
		seen[id] = true
	}
}
