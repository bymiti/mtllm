package main

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"testing/iotest"
)

// ---- helpers ----

// sseFlushCounter counts flushes on top of a recorder.
type sseFlushCounter struct {
	*httptest.ResponseRecorder
	flushes int
}

func (f *sseFlushCounter) Flush() {
	f.flushes++
	f.ResponseRecorder.Flush()
}

func (f *sseFlushCounter) Unwrap() http.ResponseWriter { return f.ResponseRecorder }

// sseData builds an upstream stream from data payloads, one event each.
func sseData(payloads ...string) string {
	var b strings.Builder
	for _, p := range payloads {
		b.WriteString("data: " + p + "\n\n")
	}
	return b.String()
}

type sseEvent struct {
	name string // the event: line, "" if none
	raw  string // the data payload
	data map[string]any
}

// sseParse splits written SSE into events and decodes JSON payloads.
func sseParse(t *testing.T, body string) []sseEvent {
	t.Helper()
	if !strings.HasSuffix(body, "\n\n") {
		t.Fatalf("output does not end with a blank line: %q", body)
	}
	var evs []sseEvent
	for _, block := range strings.Split(strings.TrimSuffix(body, "\n\n"), "\n\n") {
		var ev sseEvent
		for _, line := range strings.Split(block, "\n") {
			switch {
			case strings.HasPrefix(line, "event: "):
				ev.name = strings.TrimPrefix(line, "event: ")
			case strings.HasPrefix(line, "data: "):
				ev.raw = strings.TrimPrefix(line, "data: ")
			default:
				t.Fatalf("unexpected output line %q", line)
			}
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

// sseJSON decodes a golden JSON literal.
func sseJSON(t *testing.T, s string) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal([]byte(s), &m); err != nil {
		t.Fatalf("bad golden JSON %q: %v", s, err)
	}
	return m
}

func sseRunToAnthropic(t *testing.T, in io.Reader) ([]sseEvent, int, error) {
	t.Helper()
	w := &sseFlushCounter{ResponseRecorder: httptest.NewRecorder()}
	err := streamOpenAIToAnthropic(w, in, "client-model", nil)
	return sseParse(t, w.Body.String()), w.flushes, err
}

func sseRunToOpenAI(t *testing.T, in io.Reader, includeUsage bool) ([]sseEvent, int, error) {
	t.Helper()
	w := &sseFlushCounter{ResponseRecorder: httptest.NewRecorder()}
	err := streamAnthropicToOpenAI(w, in, "client-model", includeUsage)
	return sseParse(t, w.Body.String()), w.flushes, err
}

// sseBlock is one Anthropic content block rebuilt from the events.
type sseBlock struct {
	Type, Text, ID, Name string
	Input                any // the parsed concatenation of partial_json
}

type sseMessage struct {
	blocks        []sseBlock
	stopReason    string
	input, output float64
}

// sseCheckAnthropic checks the event protocol and rebuilds the message:
// event names match the payload type, message_start comes first, block
// indexes run 0, 1, 2..., every delta targets the open block, every block
// is stopped, and the stream ends with message_delta, message_stop.
func sseCheckAnthropic(t *testing.T, evs []sseEvent) sseMessage {
	t.Helper()
	if len(evs) < 3 {
		t.Fatalf("too few events: %d", len(evs))
	}
	for _, ev := range evs {
		if ev.name == "" || ev.data["type"] != ev.name {
			t.Fatalf("event name %q does not match payload %s", ev.name, ev.raw)
		}
	}
	if evs[0].name != "message_start" {
		t.Fatalf("first event is %q", evs[0].name)
	}
	msg := evs[0].data["message"].(map[string]any)
	if id, _ := msg["id"].(string); !strings.HasPrefix(id, "msg_") || len(id) != 28 {
		t.Errorf("message id %q", id)
	}
	if msg["model"] != "client-model" {
		t.Errorf("message model %v", msg["model"])
	}

	var m sseMessage
	var partial []string
	open := -1
	for _, ev := range evs[1 : len(evs)-2] {
		idx := -1
		if f, ok := ev.data["index"].(float64); ok {
			idx = int(f)
		}
		switch ev.name {
		case "content_block_start":
			if open != -1 {
				t.Fatalf("block %d starts while %d is open", idx, open)
			}
			if idx != len(m.blocks) {
				t.Fatalf("block index %d, want %d", idx, len(m.blocks))
			}
			cb := ev.data["content_block"].(map[string]any)
			b := sseBlock{Type: cb["type"].(string)}
			switch b.Type {
			case "text":
				if text, ok := cb["text"]; !ok || text != "" {
					t.Errorf("text block start must carry \"text\":\"\": %s", ev.raw)
				}
			case "tool_use":
				b.ID, b.Name = cb["id"].(string), cb["name"].(string)
				if in, ok := cb["input"].(map[string]any); !ok || len(in) != 0 {
					t.Errorf("tool block start must carry \"input\":{}: %s", ev.raw)
				}
			}
			m.blocks = append(m.blocks, b)
			partial = append(partial, "")
			open = idx
		case "content_block_delta":
			if idx != open {
				t.Fatalf("delta for block %d while %d is open", idx, open)
			}
			d := ev.data["delta"].(map[string]any)
			switch d["type"] {
			case "text_delta":
				m.blocks[idx].Text += d["text"].(string)
			case "input_json_delta":
				partial[idx] += d["partial_json"].(string)
			default:
				t.Fatalf("unexpected delta %s", ev.raw)
			}
		case "content_block_stop":
			if idx != open {
				t.Fatalf("stop for block %d while %d is open", idx, open)
			}
			open = -1
		default:
			t.Fatalf("unexpected event %q mid-stream", ev.name)
		}
	}
	if open != -1 {
		t.Fatalf("block %d never stopped", open)
	}
	for i := range m.blocks {
		if m.blocks[i].Type == "tool_use" {
			if err := json.Unmarshal([]byte(partial[i]), &m.blocks[i].Input); err != nil {
				t.Fatalf("block %d partial_json %q does not parse: %v", i, partial[i], err)
			}
		}
	}

	md, stop := evs[len(evs)-2], evs[len(evs)-1]
	if md.name != "message_delta" || stop.name != "message_stop" {
		t.Fatalf("stream ends with %q, %q", md.name, stop.name)
	}
	d := md.data["delta"].(map[string]any)
	if v, ok := d["stop_sequence"]; !ok || v != nil {
		t.Errorf("message_delta needs stop_sequence null: %s", md.raw)
	}
	m.stopReason, _ = d["stop_reason"].(string)
	u := md.data["usage"].(map[string]any)
	m.input, m.output = u["input_tokens"].(float64), u["output_tokens"].(float64)
	return m
}

// ---- OpenAI chunks -> Anthropic events ----

func TestStreamOpenAITextGolden(t *testing.T) {
	in := sseData(
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"up","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"up","choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"up","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":null}]}`,
		`{"id":"c1","object":"chat.completion.chunk","created":1,"model":"up","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`[DONE]`,
	)
	evs, flushes, err := sseRunToAnthropic(t, strings.NewReader(in))
	if err != nil {
		t.Fatal(err)
	}
	want := []struct{ name, data string }{
		{"message_start", `{"type":"message_start","message":{"id":"ID","type":"message","role":"assistant","model":"client-model","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}}`},
		{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`},
		{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}`},
		{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}`},
		{"content_block_stop", `{"type":"content_block_stop","index":0}`},
		{"message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":0,"output_tokens":0}}`},
		{"message_stop", `{"type":"message_stop"}`},
	}
	if len(evs) != len(want) {
		t.Fatalf("got %d events, want %d: %+v", len(evs), len(want), evs)
	}
	if id, _ := evs[0].data["message"].(map[string]any)["id"].(string); !strings.HasPrefix(id, "msg_") {
		t.Errorf("message id %q", id)
	}
	evs[0].data["message"].(map[string]any)["id"] = "ID"
	for i, w := range want {
		if evs[i].name != w.name || !reflect.DeepEqual(evs[i].data, sseJSON(t, w.data)) {
			t.Errorf("event %d:\n got %s %s\nwant %s %s", i, evs[i].name, evs[i].raw, w.name, w.data)
		}
	}
	if flushes < len(want) {
		t.Errorf("flushes = %d, want >= %d", flushes, len(want))
	}
}

func TestStreamOpenAIToAnthropic(t *testing.T) {
	big := strings.Repeat("x", 150*1024)
	tests := []struct {
		name   string
		in     string
		blocks []sseBlock // ID "*" means a generated toolu_ id
		stop   string
		input  float64
		output float64
	}{
		{
			name: "text then two tool calls with fragmented arguments",
			in: sseData(
				`{"choices":[{"index":0,"delta":{"role":"assistant","content":"Let me check."},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":""}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":"}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a.go\"}"}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_2","type":"function","function":{"name":"grep","arguments":"{\"q\""}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":":\"x\",\"n\":2}"}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
				`[DONE]`,
			),
			blocks: []sseBlock{
				{Type: "text", Text: "Let me check."},
				{Type: "tool_use", ID: "call_1", Name: "read", Input: map[string]any{"path": "a.go"}},
				{Type: "tool_use", ID: "call_2", Name: "grep", Input: map[string]any{"q": "x", "n": 2.0}},
			},
			stop: "tool_use",
		},
		{
			name: "usage chunk after the finish chunk",
			in: sseData(
				`{"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":null}`,
				`{"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}`,
				`[DONE]`,
			),
			blocks: []sseBlock{{Type: "text", Text: "ok"}},
			stop:   "max_tokens", input: 11, output: 7,
		},
		{
			name: "comments, event lines and CRLF are ignored",
			in: ": OPENROUTER PROCESSING\r\n\r\n" +
				"event: chunk\r\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\r\n\r\n" +
				": keep-alive\n\n" +
				"data:{\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: [DONE]\n\n",
			blocks: []sseBlock{{Type: "text", Text: "hi"}},
			stop:   "end_turn",
		},
		{
			name: "data line over 100 KiB",
			in: sseData(
				`{"choices":[{"index":0,"delta":{"content":"`+big+`"},"finish_reason":"stop"}]}`,
				`[DONE]`,
			),
			blocks: []sseBlock{{Type: "text", Text: big}},
			stop:   "end_turn",
		},
		{
			name: "tool calls without index fall back to the position",
			in: sseData(
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_a","type":"function","function":{"name":"a","arguments":"{\"x\":1}"}},{"id":"call_b","type":"function","function":{"name":"b","arguments":"{\"y\":2}"}}]},"finish_reason":"tool_calls"}]}`,
				`[DONE]`,
			),
			blocks: []sseBlock{
				{Type: "tool_use", ID: "call_a", Name: "a", Input: map[string]any{"x": 1.0}},
				{Type: "tool_use", ID: "call_b", Name: "b", Input: map[string]any{"y": 2.0}},
			},
			stop: "tool_use",
		},
		{
			name: "same index with a different id starts a new block",
			in: sseData(
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"a","arguments":"{\"x\":1}"}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_b","function":{"name":"b","arguments":"{\"y\":2}"}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
				`[DONE]`,
			),
			blocks: []sseBlock{
				{Type: "tool_use", ID: "call_a", Name: "a", Input: map[string]any{"x": 1.0}},
				{Type: "tool_use", ID: "call_b", Name: "b", Input: map[string]any{"y": 2.0}},
			},
			stop: "tool_use",
		},
		{
			name: "tool call with no arguments gets {}",
			in: sseData(
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_n","function":{"name":"now","arguments":""}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{"content":"done"},"finish_reason":"tool_calls"}]}`,
				`[DONE]`,
			),
			blocks: []sseBlock{
				{Type: "tool_use", ID: "call_n", Name: "now", Input: map[string]any{}},
				{Type: "text", Text: "done"},
			},
			stop: "tool_use",
		},
		{
			name: "id arriving on a later delta keeps one block",
			in: sseData(
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"{\"a\""}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_late","function":{"name":"f","arguments":":1}"}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
				`[DONE]`,
			),
			blocks: []sseBlock{{Type: "tool_use", ID: "*", Name: "f", Input: map[string]any{"a": 1.0}}},
			stop:   "tool_use",
		},
		{
			name: "finish stop after tool calls gives tool_use",
			in: sseData(
				`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_s","function":{"name":"s","arguments":"{}"}}]},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
				`[DONE]`,
			),
			blocks: []sseBlock{{Type: "tool_use", ID: "call_s", Name: "s", Input: map[string]any{}}},
			stop:   "tool_use",
		},
		{
			name: "EOF without DONE after a finish is a clean end",
			in: sseData(
				`{"choices":[{"index":0,"delta":{"content":"bye"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}`,
			),
			blocks: []sseBlock{{Type: "text", Text: "bye"}},
			stop:   "end_turn", input: 3, output: 1,
		},
		{
			name:   "final data line without a newline",
			in:     "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"z\"},\"finish_reason\":\"stop\"}]}",
			blocks: []sseBlock{{Type: "text", Text: "z"}},
			stop:   "end_turn",
		},
		{
			name:   "DONE with no content and no finish",
			in:     sseData(`[DONE]`),
			blocks: nil,
			stop:   "end_turn",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			evs, flushes, err := sseRunToAnthropic(t, strings.NewReader(tc.in))
			if err != nil {
				t.Fatalf("err = %v", err)
			}
			if flushes < len(evs) {
				t.Errorf("flushes = %d, want >= %d", flushes, len(evs))
			}
			m := sseCheckAnthropic(t, evs)
			for i := range m.blocks {
				if i < len(tc.blocks) && tc.blocks[i].ID == "*" {
					if !strings.HasPrefix(m.blocks[i].ID, "toolu_") {
						t.Errorf("block %d id %q, want a generated toolu_ id", i, m.blocks[i].ID)
					}
					m.blocks[i].ID = "*"
				}
			}
			if !reflect.DeepEqual(m.blocks, tc.blocks) {
				t.Errorf("blocks:\n got %+v\nwant %+v", m.blocks, tc.blocks)
			}
			if m.stopReason != tc.stop {
				t.Errorf("stop_reason = %q, want %q", m.stopReason, tc.stop)
			}
			if m.input != tc.input || m.output != tc.output {
				t.Errorf("usage = %v/%v, want %v/%v", m.input, m.output, tc.input, tc.output)
			}
		})
	}
}

func TestStreamOpenAINoArgsDeltaBeforeStop(t *testing.T) {
	in := sseData(
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_n","function":{"name":"now","arguments":""}}]},"finish_reason":"tool_calls"}]}`,
		`[DONE]`,
	)
	evs, _, err := sseRunToAnthropic(t, strings.NewReader(in))
	if err != nil {
		t.Fatal(err)
	}
	// message_start, block start, one "{}" delta, block stop, message_delta, message_stop.
	got := evs[2].data
	want := sseJSON(t, `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}`)
	if len(evs) != 6 || !reflect.DeepEqual(got, want) || evs[3].name != "content_block_stop" {
		t.Errorf("unexpected events: %+v", evs)
	}
}

func TestStreamOpenAIUpstreamError(t *testing.T) {
	for _, errJSON := range []string{
		`{"code":"server_error","message":"Provider disconnected"}`,
		`"Provider disconnected"`,
	} {
		in := sseData(
			`{"choices":[{"index":0,"delta":{"content":"par"},"finish_reason":null}]}`,
			`{"error":`+errJSON+`,"choices":[{"index":0,"delta":{"content":""},"finish_reason":"error"}]}`,
			`{"choices":[{"index":0,"delta":{"content":"never"},"finish_reason":"stop"}]}`,
		)
		evs, _, err := sseRunToAnthropic(t, strings.NewReader(in))
		if err == nil || !strings.Contains(err.Error(), "Provider disconnected") {
			t.Fatalf("err = %v", err)
		}
		last := evs[len(evs)-1]
		want := sseJSON(t, `{"type":"error","error":{"type":"api_error","message":"upstream: Provider disconnected"}}`)
		if last.name != "error" || !reflect.DeepEqual(last.data, want) {
			t.Errorf("last event %s %s", last.name, last.raw)
		}
	}
}

func TestStreamOpenAIEndedEarly(t *testing.T) {
	in := sseData(`{"choices":[{"index":0,"delta":{"content":"par"},"finish_reason":null}]}`)
	evs, _, err := sseRunToAnthropic(t, strings.NewReader(in))
	if !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("err = %v, want io.ErrUnexpectedEOF", err)
	}
	last := evs[len(evs)-1]
	want := sseJSON(t, `{"type":"error","error":{"type":"api_error","message":"upstream stream ended early"}}`)
	if last.name != "error" || !reflect.DeepEqual(last.data, want) {
		t.Errorf("last event %s %s", last.name, last.raw)
	}
}

func TestStreamOpenAIReadError(t *testing.T) {
	boom := errors.New("connection reset")
	in := io.MultiReader(
		strings.NewReader(sseData(`{"choices":[{"index":0,"delta":{"content":"par"},"finish_reason":null}]}`)),
		iotest.ErrReader(boom),
	)
	evs, _, err := sseRunToAnthropic(t, in)
	if !errors.Is(err, boom) {
		t.Fatalf("err = %v, want %v", err, boom)
	}
	last := evs[len(evs)-1]
	want := sseJSON(t, `{"type":"error","error":{"type":"api_error","message":"upstream stream ended early"}}`)
	if last.name != "error" || !reflect.DeepEqual(last.data, want) {
		t.Errorf("a broken stream must end with an error event, last event %s %s", last.name, last.raw)
	}
}

func TestStreamOpenAIMalformedChunk(t *testing.T) {
	evs, _, err := sseRunToAnthropic(t, strings.NewReader(sseData(`{not json`)))
	if err == nil {
		t.Fatal("want an error for a malformed chunk")
	}
	want := sseJSON(t, `{"type":"error","error":{"type":"api_error","message":"upstream sent a malformed stream event"}}`)
	if len(evs) != 2 || evs[0].name != "message_start" || evs[1].name != "error" || !reflect.DeepEqual(evs[1].data, want) {
		t.Errorf("unexpected events: %+v", evs)
	}
}

func TestStreamOpenAIRestoresLongToolName(t *testing.T) {
	long := "mcp__plugin_some-long-plugin-name_google-drive__get_shared_drive_metadata"
	short := shortToolName(long)
	in := sseData(
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"`+short+`","arguments":"{}"}}]},"finish_reason":null}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		`[DONE]`,
	)
	w := &sseFlushCounter{ResponseRecorder: httptest.NewRecorder()}
	if err := streamOpenAIToAnthropic(w, strings.NewReader(in), "client-model", map[string]string{short: long}); err != nil {
		t.Fatal(err)
	}
	msg := sseCheckAnthropic(t, sseParse(t, w.Body.String()))
	if len(msg.blocks) != 1 || msg.blocks[0].Name != long {
		t.Errorf("blocks = %+v", msg.blocks)
	}
}

// ---- Anthropic events -> OpenAI chunks ----

// sseAnthropicEvents builds an upstream Anthropic stream from payloads,
// with event: lines taken from each payload's type.
func sseAnthropicEvents(t *testing.T, payloads ...string) string {
	t.Helper()
	var b strings.Builder
	for _, p := range payloads {
		var head struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal([]byte(p), &head); err != nil {
			t.Fatalf("bad test payload %q: %v", p, err)
		}
		b.WriteString("event: " + head.Type + "\ndata: " + p + "\n\n")
	}
	return b.String()
}

const (
	sseMsgStart = `{"type":"message_start","message":{"id":"msg_up","type":"message","role":"assistant","model":"claude-x","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":1}}}`
	sseMsgStop  = `{"type":"message_stop"}`
)

func TestStreamAnthropicTextGolden(t *testing.T) {
	in := sseAnthropicEvents(t,
		sseMsgStart,
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		`{"type":"ping"}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" there"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":3}}`,
		sseMsgStop,
	)
	evs, flushes, err := sseRunToOpenAI(t, strings.NewReader(in), false)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{
		`{"id":"msg_up","object":"chat.completion.chunk","created":0,"model":"client-model","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`,
		`{"id":"msg_up","object":"chat.completion.chunk","created":0,"model":"client-model","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}`,
		`{"id":"msg_up","object":"chat.completion.chunk","created":0,"model":"client-model","choices":[{"index":0,"delta":{"content":" there"},"finish_reason":null}]}`,
		`{"id":"msg_up","object":"chat.completion.chunk","created":0,"model":"client-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`[DONE]`,
	}
	if len(evs) != len(want) {
		t.Fatalf("got %d chunks, want %d: %+v", len(evs), len(want), evs)
	}
	created := evs[0].data["created"]
	if c, _ := created.(float64); c <= 0 {
		t.Errorf("created = %v", created)
	}
	for i, w := range want {
		if evs[i].name != "" {
			t.Errorf("chunk %d has an event: line %q", i, evs[i].name)
		}
		if w == "[DONE]" {
			if evs[i].raw != w {
				t.Errorf("chunk %d = %q, want [DONE]", i, evs[i].raw)
			}
			continue
		}
		if evs[i].data["created"] != created {
			t.Errorf("chunk %d created %v changed from %v", i, evs[i].data["created"], created)
		}
		evs[i].data["created"] = 0.0
		if !reflect.DeepEqual(evs[i].data, sseJSON(t, w)) {
			t.Errorf("chunk %d:\n got %s\nwant %s", i, evs[i].raw, w)
		}
	}
	if flushes < len(want) {
		t.Errorf("flushes = %d, want >= %d", flushes, len(want))
	}
}

// sseOpenAIResult is an OpenAI stream rebuilt from its chunks.
type sseOpenAIResult struct {
	content  string
	tools    map[int][3]string // tool index -> id, name, concatenated arguments
	finishes []string
	usage    map[string]any // the choices:[] usage chunk, nil if absent
	done     bool
}

func sseCollectOpenAI(t *testing.T, evs []sseEvent) sseOpenAIResult {
	t.Helper()
	r := sseOpenAIResult{tools: map[int][3]string{}}
	for i, ev := range evs {
		if ev.raw == "[DONE]" {
			if i != len(evs)-1 {
				t.Fatalf("[DONE] is not last")
			}
			r.done = true
			continue
		}
		choices, ok := ev.data["choices"].([]any)
		if !ok {
			t.Fatalf("chunk without choices array: %s", ev.raw)
		}
		if len(choices) == 0 {
			r.usage, _ = ev.data["usage"].(map[string]any)
			continue
		}
		ch := choices[0].(map[string]any)
		if fr, ok := ch["finish_reason"].(string); ok {
			r.finishes = append(r.finishes, fr)
		}
		d := ch["delta"].(map[string]any)
		if s, ok := d["content"].(string); ok {
			r.content += s
		}
		tcs, _ := d["tool_calls"].([]any)
		for _, x := range tcs {
			tc := x.(map[string]any)
			idx := int(tc["index"].(float64))
			cur := r.tools[idx]
			if id, ok := tc["id"].(string); ok {
				cur[0] = id
			}
			fn := tc["function"].(map[string]any)
			if name, ok := fn["name"].(string); ok {
				cur[1] = name
			}
			cur[2] += fn["arguments"].(string)
			r.tools[idx] = cur
		}
	}
	return r
}

func TestStreamAnthropicToOpenAI(t *testing.T) {
	tests := []struct {
		name         string
		events       []string
		includeUsage bool
		content      string
		tools        map[int][3]string
		finish       string
		usage        string // golden usage chunk usage, "" = no usage chunk
	}{
		{
			name: "tool use with input_json_delta fragments",
			events: []string{
				sseMsgStart,
				`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
				`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Checking."}}`,
				`{"type":"content_block_stop","index":0}`,
				`{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"read","input":{}}}`,
				`{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":""}}`,
				`{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}`,
				`{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"a.go\"}"}}`,
				`{"type":"content_block_stop","index":1}`,
				`{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_2","name":"ls","input":{}}}`,
				`{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{}"}}`,
				`{"type":"content_block_stop","index":2}`,
				`{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":9}}`,
				sseMsgStop,
			},
			content: "Checking.",
			tools:   map[int][3]string{0: {"toolu_1", "read", `{"path":"a.go"}`}, 1: {"toolu_2", "ls", `{}`}},
			finish:  "tool_calls",
		},
		{
			name: "tool with only an empty partial_json gets {}",
			events: []string{
				sseMsgStart,
				`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_n","name":"now","input":{}}}`,
				`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":""}}`,
				`{"type":"content_block_stop","index":0}`,
				`{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":2}}`,
				sseMsgStop,
			},
			tools:  map[int][3]string{0: {"toolu_n", "now", `{}`}},
			finish: "tool_calls",
		},
		{
			name: "thinking block before the text is ignored",
			events: []string{
				sseMsgStart,
				`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`,
				`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}`,
				`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}`,
				`{"type":"content_block_stop","index":0}`,
				`{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`,
				`{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Answer"}}`,
				`{"type":"content_block_stop","index":1}`,
				`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":4}}`,
				sseMsgStop,
			},
			content: "Answer",
			tools:   map[int][3]string{},
			finish:  "stop",
		},
		{
			name: "two message_delta events give one finish chunk with recorded usage",
			events: []string{
				sseMsgStart,
				`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"Hi"}}`,
				`{"type":"content_block_stop","index":0}`,
				`{"type":"ping"}`,
				`{"type":"message_delta","delta":{"stop_reason":"max_tokens","stop_sequence":null},"usage":{"output_tokens":6}}`,
				`{"type":"message_delta","delta":{"stop_reason":null,"stop_sequence":null}}`,
				sseMsgStop,
			},
			includeUsage: true,
			content:      "Hi",
			tools:        map[int][3]string{},
			finish:       "length",
			usage:        `{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11}`,
		},
		{
			name: "cache tokens are added to prompt_tokens",
			events: []string{
				`{"type":"message_start","message":{"id":"msg_c","type":"message","role":"assistant","model":"claude-x","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":2,"cache_creation_input_tokens":10,"cache_read_input_tokens":100,"output_tokens":1}}}`,
				`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
				`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}`,
				`{"type":"content_block_stop","index":0}`,
				`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":3}}`,
				sseMsgStop,
			},
			includeUsage: true,
			content:      "ok",
			tools:        map[int][3]string{},
			finish:       "stop",
			usage:        `{"prompt_tokens":112,"completion_tokens":3,"total_tokens":115}`,
		},
		{
			name: "message_delta input usage with cache replaces the prompt count",
			events: []string{
				sseMsgStart,
				`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":7,"cache_read_input_tokens":20,"output_tokens":3}}`,
				sseMsgStop,
			},
			includeUsage: true,
			tools:        map[int][3]string{},
			finish:       "stop",
			usage:        `{"prompt_tokens":27,"completion_tokens":3,"total_tokens":30}`,
		},
		{
			name: "includeUsage false omits the usage chunk",
			events: []string{
				sseMsgStart,
				`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
				`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}`,
				`{"type":"content_block_stop","index":0}`,
				`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":3}}`,
				sseMsgStop,
			},
			content: "ok",
			tools:   map[int][3]string{},
			finish:  "stop",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			in := sseAnthropicEvents(t, tc.events...)
			evs, flushes, err := sseRunToOpenAI(t, strings.NewReader(in), tc.includeUsage)
			if err != nil {
				t.Fatalf("err = %v", err)
			}
			if flushes < len(evs) {
				t.Errorf("flushes = %d, want >= %d", flushes, len(evs))
			}
			r := sseCollectOpenAI(t, evs)
			if !r.done {
				t.Error("missing [DONE]")
			}
			if r.content != tc.content {
				t.Errorf("content = %q, want %q", r.content, tc.content)
			}
			if !reflect.DeepEqual(r.tools, tc.tools) {
				t.Errorf("tools = %v, want %v", r.tools, tc.tools)
			}
			if len(r.finishes) != 1 || r.finishes[0] != tc.finish {
				t.Errorf("finish chunks = %v, want exactly [%s]", r.finishes, tc.finish)
			}
			if tc.usage == "" {
				if r.usage != nil {
					t.Errorf("unexpected usage chunk %v", r.usage)
				}
			} else if !reflect.DeepEqual(r.usage, sseJSON(t, tc.usage)) {
				t.Errorf("usage = %v, want %s", r.usage, tc.usage)
			}
		})
	}
}

func TestStreamAnthropicUsageChunkShape(t *testing.T) {
	in := sseAnthropicEvents(t, sseMsgStart,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":3}}`,
		sseMsgStop,
	)
	evs, _, err := sseRunToOpenAI(t, strings.NewReader(in), true)
	if err != nil {
		t.Fatal(err)
	}
	// role, finish, usage, [DONE]
	if len(evs) != 4 {
		t.Fatalf("got %d chunks: %+v", len(evs), evs)
	}
	got := evs[2].data
	got["created"] = 0.0
	want := sseJSON(t, `{"id":"msg_up","object":"chat.completion.chunk","created":0,"model":"client-model","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}`)
	if !reflect.DeepEqual(got, want) {
		t.Errorf("usage chunk %s", evs[2].raw)
	}
}

func TestStreamAnthropicUpstreamError(t *testing.T) {
	in := sseAnthropicEvents(t,
		sseMsgStart,
		`{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`,
		sseMsgStop,
	)
	evs, _, err := sseRunToOpenAI(t, strings.NewReader(in), false)
	if err == nil || !strings.Contains(err.Error(), "Overloaded") {
		t.Fatalf("err = %v", err)
	}
	last := evs[len(evs)-1]
	want := sseJSON(t, `{"error":{"message":"upstream: Overloaded","type":"api_error","param":null,"code":null}}`)
	if !reflect.DeepEqual(last.data, want) {
		t.Errorf("last chunk %s", last.raw)
	}
}

func TestStreamAnthropicEndedEarly(t *testing.T) {
	in := sseAnthropicEvents(t,
		sseMsgStart,
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"par"}}`,
	)
	evs, _, err := sseRunToOpenAI(t, strings.NewReader(in), true)
	if !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("err = %v, want io.ErrUnexpectedEOF", err)
	}
	last := evs[len(evs)-1]
	want := sseJSON(t, `{"error":{"message":"upstream stream ended early","type":"api_error","param":null,"code":null}}`)
	if !reflect.DeepEqual(last.data, want) {
		t.Errorf("last chunk %s", last.raw)
	}
}

func TestStreamAnthropicReadError(t *testing.T) {
	boom := errors.New("connection reset")
	in := io.MultiReader(strings.NewReader(sseAnthropicEvents(t, sseMsgStart)), iotest.ErrReader(boom))
	evs, _, err := sseRunToOpenAI(t, in, false)
	if !errors.Is(err, boom) {
		t.Fatalf("err = %v, want %v", err, boom)
	}
	last := evs[len(evs)-1]
	want := sseJSON(t, `{"error":{"message":"upstream stream ended early","type":"api_error","param":null,"code":null}}`)
	if !reflect.DeepEqual(last.data, want) {
		t.Errorf("a broken stream must end with an error line, last chunk %s", last.raw)
	}
}
