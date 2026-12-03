package main

import (
	"encoding/json"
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
			name: "assistant text and tool_use, tool_use only gives null content",
			in: `{"model":"m","max_tokens":10,"messages":[
				{"role":"user","content":"q"},
				{"role":"assistant","content":[
					{"type":"text","text":"let me"},
					{"type":"text","text":"check"},
					{"type":"tool_use","id":"t1","name":"get","input":{ "a" : 1 }}]},
				{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]},
				{"role":"assistant","content":[{"type":"tool_use","id":"t2","name":"noargs"}]},
				{"role":"user","content":[{"type":"tool_result","tool_use_id":"t2","content":"done"}]},
				{"role":"assistant","content":[{"type":"tool_use","id":"t3","name":"nullargs","input":null}]}]}`,
			want: `{"model":"up","max_tokens":10,"messages":[
				{"role":"user","content":"q"},
				{"role":"assistant","content":"let me\n\ncheck","tool_calls":[
					{"id":"t1","type":"function","function":{"name":"get","arguments":"{\"a\":1}"}}]},
				{"role":"tool","tool_call_id":"t1","content":"ok"},
				{"role":"assistant","content":null,"tool_calls":[
					{"id":"t2","type":"function","function":{"name":"noargs","arguments":"{}"}}]},
				{"role":"tool","tool_call_id":"t2","content":"done"},
				{"role":"assistant","content":null,"tool_calls":[
					{"id":"t3","type":"function","function":{"name":"nullargs","arguments":"{}"}}]}]}`,
		},
		{
			name: "tool results come first in order, then the user text",
			in: `{"model":"m","max_tokens":10,"messages":[{"role":"user","content":[
				{"type":"tool_result","tool_use_id":"t1","content":"r1"},
				{"type":"text","text":"next"},
				{"type":"tool_result","tool_use_id":"t2","is_error":true,"content":[
					{"type":"text","text":"a"},
					{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},
					{"type":"text","text":"b"}]},
				{"type":"tool_result","tool_use_id":"t3"}]}]}`,
			want: `{"model":"up","max_tokens":10,"messages":[
				{"role":"tool","tool_call_id":"t1","content":"r1"},
				{"role":"tool","tool_call_id":"t2","content":"[ERROR] a\nb"},
				{"role":"tool","tool_call_id":"t3","content":""},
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
			name: "thinking-only assistant skipped, tool_choice omitted when every tool is a server tool",
			in: `{"model":"m","max_tokens":10,
				"tools":[{"type":"web_search_20250305","name":"web_search"}],
				"tool_choice":{"type":"any"},
				"messages":[
					{"role":"user","content":"q"},
					{"role":"assistant","content":[{"type":"thinking","thinking":"hmm","signature":"sig"}]},
					{"role":"user","content":"again"}]}`,
			want: `{"model":"up","max_tokens":10,"messages":[
				{"role":"user","content":"q"},
				{"role":"user","content":"again"}]}`,
		},
		{
			name: "client tools kept, server tool dropped",
			in: `{"model":"m","max_tokens":10,"messages":[{"role":"user","content":"q"}],"tools":[
				{"name":"get","description":"Get a thing","input_schema":{"type":"object","properties":{"id":{"type":"string"}}},"cache_control":{"type":"ephemeral"}},
				{"type":"custom","name":"put","input_schema":{"type":"object"}},
				{"type":"bash_20250124","name":"bash"}]}`,
			want: `{"model":"up","max_tokens":10,"messages":[{"role":"user","content":"q"}],"tools":[
				{"type":"function","function":{"name":"get","description":"Get a thing","parameters":{"type":"object","properties":{"id":{"type":"string"}}}}},
				{"type":"function","function":{"name":"put","parameters":{"type":"object"}}}]}`,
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
			got, _, err := anthropicToOpenAIRequest([]byte(c.in), "up", false)
			if err != nil {
				t.Fatal(err)
			}
			trAssertJSON(t, got, c.want)
		})
	}
}

func TestTranslateAnthropicToolChoice(t *testing.T) {
	cases := []struct{ choice, want string }{
		{`{"type":"auto"}`, `"auto"`},
		{`{"type":"any","disable_parallel_tool_use":true}`, `"required"`},
		{`{"type":"none"}`, `"none"`},
		{`{"type":"tool","name":"get"}`, `{"type":"function","function":{"name":"get"}}`},
	}
	for _, c := range cases {
		t.Run(c.choice, func(t *testing.T) {
			in := `{"model":"m","max_tokens":10,"messages":[{"role":"user","content":"q"}],
				"tools":[{"name":"get","input_schema":{"type":"object"}}],"tool_choice":` + c.choice + `}`
			got, _, err := anthropicToOpenAIRequest([]byte(in), "up", false)
			if err != nil {
				t.Fatal(err)
			}
			trAssertJSON(t, got, `{"model":"up","max_tokens":10,"messages":[{"role":"user","content":"q"}],
				"tools":[{"type":"function","function":{"name":"get","parameters":{"type":"object"}}}],
				"tool_choice":`+c.want+`}`)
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
			name: "assistant tool_calls, invalid or non-object arguments become {}",
			in: `{"model":"gpt","messages":[
				{"role":"user","content":"q"},
				{"role":"assistant","content":"calling","tool_calls":[
					{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\": 1}"}},
					{"id":"c2","type":"function","function":{"name":"g","arguments":"not json"}},
					{"id":"c3","type":"function","function":{"name":"h","arguments":""}},
					{"id":"c4","type":"function","function":{"name":"i","arguments":"[1]"}},
					{"id":"c5","type":"function","function":{"name":"j","arguments":"null"}}]}]}`,
			want: `{"model":"up","max_tokens":8192,"messages":[
				{"role":"user","content":[{"type":"text","text":"q"}]},
				{"role":"assistant","content":[
					{"type":"text","text":"calling"},
					{"type":"tool_use","id":"c1","name":"f","input":{"x":1}},
					{"type":"tool_use","id":"c2","name":"g","input":{}},
					{"type":"tool_use","id":"c3","name":"h","input":{}},
					{"type":"tool_use","id":"c4","name":"i","input":{}},
					{"type":"tool_use","id":"c5","name":"j","input":{}}]}]}`,
		},
		{
			name: "consecutive tool messages and a following user text merge into one user message",
			in: `{"model":"gpt","messages":[
				{"role":"user","content":"q"},
				{"role":"assistant","content":null,"tool_calls":[
					{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},
					{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}},
					{"id":"c3","type":"function","function":{"name":"h","arguments":"{}"}}]},
				{"role":"tool","tool_call_id":"c1","content":"r1"},
				{"role":"tool","tool_call_id":"c2","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
				{"role":"tool","tool_call_id":"c3","content":""},
				{"role":"user","content":"thanks"}]}`,
			want: `{"model":"up","max_tokens":8192,"messages":[
				{"role":"user","content":[{"type":"text","text":"q"}]},
				{"role":"assistant","content":[
					{"type":"tool_use","id":"c1","name":"f","input":{}},
					{"type":"tool_use","id":"c2","name":"g","input":{}},
					{"type":"tool_use","id":"c3","name":"h","input":{}}]},
				{"role":"user","content":[
					{"type":"tool_result","tool_use_id":"c1","content":"r1"},
					{"type":"tool_result","tool_use_id":"c2","content":"a\nb"},
					{"type":"tool_result","tool_use_id":"c3"},
					{"type":"text","text":"thanks"}]}]}`,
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
			name: "tools with and without parameters",
			in: `{"model":"gpt","parallel_tool_calls":false,"messages":[{"role":"user","content":"q"}],"tools":[
				{"type":"function","function":{"name":"get","description":"Get","parameters":{"type":"object","properties":{"id":{"type":"string"}}}}},
				{"type":"function","function":{"name":"ping"}},
				{"type":"custom","custom":{"name":"raw"}}]}`,
			want: `{"model":"up","max_tokens":8192,"messages":[{"role":"user","content":[{"type":"text","text":"q"}]}],"tools":[
				{"name":"get","description":"Get","input_schema":{"type":"object","properties":{"id":{"type":"string"}}}},
				{"name":"ping","input_schema":{"type":"object","properties":{}}}]}`,
		},
		{
			name: "audio-only user message skipped, tool_choice omitted without tools",
			in: `{"model":"gpt","tool_choice":"required","messages":[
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

func TestTranslateOpenAIToolChoice(t *testing.T) {
	cases := []struct{ choice, want string }{
		{`"auto"`, `,"tool_choice":{"type":"auto"}`},
		{`"required"`, `,"tool_choice":{"type":"any"}`},
		{`"none"`, `,"tool_choice":{"type":"none"}`},
		{`{"type":"function","function":{"name":"get"}}`, `,"tool_choice":{"type":"tool","name":"get"}`},
		{`{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[]}}`, ``},
	}
	for _, c := range cases {
		t.Run(c.choice, func(t *testing.T) {
			in := `{"model":"gpt","messages":[{"role":"user","content":"q"}],
				"tools":[{"type":"function","function":{"name":"get","parameters":{"type":"object"}}}],"tool_choice":` + c.choice + `}`
			got, err := openAIToAnthropicRequest([]byte(in), "up")
			if err != nil {
				t.Fatal(err)
			}
			trAssertJSON(t, got, `{"model":"up","max_tokens":8192,"messages":[{"role":"user","content":[{"type":"text","text":"q"}]}],
				"tools":[{"name":"get","input_schema":{"type":"object"}}]`+c.want+`}`)
		})
	}
}

func TestTranslateGeneratedToolID(t *testing.T) {
	t.Run("request", func(t *testing.T) {
		in := `{"model":"gpt","messages":[{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"f","arguments":"{}"}}]}]}`
		got, err := openAIToAnthropicRequest([]byte(in), "up")
		if err != nil {
			t.Fatal(err)
		}
		var out struct {
			Messages []struct {
				Content []anthropicBlock `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(got, &out); err != nil || len(out.Messages) != 1 || len(out.Messages[0].Content) != 1 {
			t.Fatalf("unexpected output %s (%v)", got, err)
		}
		trAssertID(t, out.Messages[0].Content[0].ID, "toolu_")
	})
	t.Run("response", func(t *testing.T) {
		in := `{"choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`
		got, err := openAIToAnthropicResponse([]byte(in), "client", nil)
		if err != nil {
			t.Fatal(err)
		}
		var out anthropicResponse
		if err := json.Unmarshal(got, &out); err != nil || len(out.Content) != 1 {
			t.Fatalf("unexpected output %s (%v)", got, err)
		}
		trAssertID(t, out.Content[0].ID, "toolu_")
	})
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
			name: "text and tool calls, empty arguments become {}, missing usage is zero",
			in: `{"choices":[{"index":0,"message":{"role":"assistant","content":"ok","tool_calls":[
					{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}},
					{"id":"c2","type":"function","function":{"name":"g","arguments":""}}]},"finish_reason":"tool_calls"}]}`,
			want: `{"type":"message","role":"assistant","model":"client","content":[
					{"type":"text","text":"ok"},
					{"type":"tool_use","id":"c1","name":"f","input":{"a":1}},
					{"type":"tool_use","id":"c2","name":"g","input":{}}],
				"stop_reason":"tool_use","stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}`,
		},
		{
			name: "stop with tool calls maps to tool_use",
			in: `{"choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[
					{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"stop"}]}`,
			want: `{"type":"message","role":"assistant","model":"client","content":[
					{"type":"tool_use","id":"c1","name":"f","input":{}}],
				"stop_reason":"tool_use","stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}`,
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
			got, err := openAIToAnthropicResponse([]byte(c.in), "client", nil)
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
			name: "tool use, thinking dropped, missing input becomes {}",
			in: `{"id":"msg_up","type":"message","role":"assistant","model":"claude-up","content":[
					{"type":"thinking","thinking":"hmm","signature":"sig"},
					{"type":"text","text":"calling"},
					{"type":"tool_use","id":"t1","name":"f","input":{"a": 1}},
					{"type":"tool_use","id":"t2","name":"g"}],
				"stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":2}}`,
			want: `{"id":"msg_up","object":"chat.completion","model":"client","choices":[{"index":0,
				"message":{"role":"assistant","content":"calling","tool_calls":[
					{"id":"t1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}},
					{"id":"t2","type":"function","function":{"name":"g","arguments":"{}"}}]},
				"finish_reason":"tool_calls"}],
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
	got, _, err := anthropicToOpenAIRequest([]byte(in), "up", true)
	if err != nil {
		t.Fatal(err)
	}
	trAssertJSON(t, got, `{"model":"up","max_completion_tokens":32000,"messages":[{"role":"user","content":"q"}]}`)
}

func TestTranslateLongToolNames(t *testing.T) {
	long := "mcp__plugin_some-long-plugin-name_google-drive__get_shared_drive_metadata"
	short := shortToolName(long)
	if len(long) <= maxOpenAIToolName || len(short) != maxOpenAIToolName {
		t.Fatalf("len(long) = %d, len(short) = %d", len(long), len(short))
	}
	if shortToolName(long) != short || shortToolName(long+"x") == short {
		t.Fatal("short names must be stable and differ for different names")
	}
	if shortToolName("get") != "get" {
		t.Fatal("a name within the limit must stay as is")
	}

	in := `{"model":"m","max_tokens":10,"messages":[
		{"role":"user","content":"q"},
		{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"` + long + `","input":{}}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}],
		"tools":[{"name":"` + long + `","input_schema":{"type":"object"}},{"name":"get","input_schema":{"type":"object"}}],
		"tool_choice":{"type":"tool","name":"` + long + `"}}`
	got, names, err := anthropicToOpenAIRequest([]byte(in), "up", false)
	if err != nil {
		t.Fatal(err)
	}
	trAssertJSON(t, got, `{"model":"up","max_tokens":10,"messages":[
		{"role":"user","content":"q"},
		{"role":"assistant","content":null,"tool_calls":[{"id":"t1","type":"function","function":{"name":"`+short+`","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"t1","content":"ok"}],
		"tools":[{"type":"function","function":{"name":"`+short+`","parameters":{"type":"object"}}},
			{"type":"function","function":{"name":"get","parameters":{"type":"object"}}}],
		"tool_choice":{"type":"function","function":{"name":"`+short+`"}}}`)
	if len(names) != 1 || names[short] != long {
		t.Fatalf("names = %v", names)
	}

	resp := `{"choices":[{"index":0,"message":{"role":"assistant","tool_calls":[
		{"id":"c1","type":"function","function":{"name":"` + short + `","arguments":"{}"}},
		{"id":"c2","type":"function","function":{"name":"get","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`
	out, err := openAIToAnthropicResponse([]byte(resp), "client", names)
	if err != nil {
		t.Fatal(err)
	}
	var msg anthropicResponse
	if err := json.Unmarshal(out, &msg); err != nil || len(msg.Content) != 2 {
		t.Fatalf("unexpected output %s (%v)", out, err)
	}
	if msg.Content[0].Name != long || msg.Content[1].Name != "get" {
		t.Errorf("tool names = %q, %q", msg.Content[0].Name, msg.Content[1].Name)
	}
}

func TestTranslateMalformedInput(t *testing.T) {
	converters := map[string]func([]byte, string) ([]byte, error){
		"anthropicToOpenAIRequest": func(b []byte, m string) ([]byte, error) {
			out, _, err := anthropicToOpenAIRequest(b, m, false)
			return out, err
		},
		"openAIToAnthropicRequest": openAIToAnthropicRequest,
		"openAIToAnthropicResponse": func(b []byte, m string) ([]byte, error) {
			return openAIToAnthropicResponse(b, m, nil)
		},
		"anthropicToOpenAIResponse": anthropicToOpenAIResponse,
	}
	cases := []struct{ name, conv, in string }{
		{"bad JSON", "anthropicToOpenAIRequest", `{"model":`},
		{"bad JSON", "openAIToAnthropicRequest", `{"model":`},
		{"bad JSON", "openAIToAnthropicResponse", `not json`},
		{"bad JSON", "anthropicToOpenAIResponse", `not json`},
		{"numeric content", "anthropicToOpenAIRequest", `{"model":"m","max_tokens":1,"messages":[{"role":"user","content":42}]}`},
		{"object system", "anthropicToOpenAIRequest", `{"model":"m","max_tokens":1,"system":{"a":1},"messages":[]}`},
		{"numeric tool_result content", "anthropicToOpenAIRequest", `{"model":"m","max_tokens":1,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":1}]}]}`},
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
	got, _, err := anthropicToOpenAIRequest([]byte(`{"model":"m","max_tokens":1,"messages":[]}`), "up", false)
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
	toAnthropic := []struct {
		finish     string
		hadToolUse bool
		want       string
	}{
		{"tool_calls", false, "tool_use"},
		{"function_call", false, "tool_use"},
		{"length", false, "max_tokens"},
		{"length", true, "max_tokens"},
		{"content_filter", false, "refusal"},
		{"stop", false, "end_turn"},
		{"stop", true, "tool_use"},
		{"", false, "end_turn"},
		{"", true, "tool_use"},
		{"something_new", false, "end_turn"},
	}
	for _, c := range toAnthropic {
		if got := anthropicStopReason(c.finish, c.hadToolUse); got != c.want {
			t.Errorf("anthropicStopReason(%q, %v) = %q, want %q", c.finish, c.hadToolUse, got, c.want)
		}
	}
	toOpenAI := map[string]string{
		"tool_use":                      "tool_calls",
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
