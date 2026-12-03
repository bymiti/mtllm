package main

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"
)

// ---- Anthropic Messages API ----

type anthropicRequest struct {
	Model         string             `json:"model"`
	System        json.RawMessage    `json:"system,omitempty"` // string or []anthropicBlock
	Messages      []anthropicMessage `json:"messages"`
	MaxTokens     int                `json:"max_tokens"`
	Temperature   *float64           `json:"temperature,omitempty"`
	TopP          *float64           `json:"top_p,omitempty"`
	StopSequences []string           `json:"stop_sequences,omitempty"`
	Stream        bool               `json:"stream,omitempty"`
}

type anthropicMessage struct {
	Role    string          `json:"role"`    // user | assistant
	Content json.RawMessage `json:"content"` // string or []anthropicBlock
}

// anthropicBlock covers text and image blocks. Other block types (thinking,
// redacted_thinking, document, server tools) decode with only Type set and
// are skipped by the converters; tool_use and tool_result are rejected.
type anthropicBlock struct {
	Type   string                `json:"type"`
	Text   string                `json:"text,omitempty"`
	Source *anthropicImageSource `json:"source,omitempty"` // image
}

type anthropicImageSource struct {
	Type      string `json:"type"` // base64 | url
	MediaType string `json:"media_type,omitempty"`
	Data      string `json:"data,omitempty"`
	URL       string `json:"url,omitempty"`
}

type anthropicResponse struct {
	ID           string           `json:"id"`
	Type         string           `json:"type"` // "message"
	Role         string           `json:"role"` // "assistant"
	Model        string           `json:"model"`
	Content      []anthropicBlock `json:"content"` // never nil: [] when empty
	StopReason   string           `json:"stop_reason"`
	StopSequence *string          `json:"stop_sequence"` // always null
	Usage        anthropicUsage   `json:"usage"`
}

type anthropicUsage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens,omitempty"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens,omitempty"`
}

// ---- OpenAI Chat Completions API ----

type openAIRequest struct {
	Model               string               `json:"model"`
	Messages            []openAIMessage      `json:"messages"`
	MaxTokens           *int                 `json:"max_tokens,omitempty"`
	MaxCompletionTokens *int                 `json:"max_completion_tokens,omitempty"`
	Temperature         *float64             `json:"temperature,omitempty"`
	TopP                *float64             `json:"top_p,omitempty"`
	Stop                json.RawMessage      `json:"stop,omitempty"` // string or []string
	Stream              bool                 `json:"stream,omitempty"`
	StreamOptions       *openAIStreamOptions `json:"stream_options,omitempty"`
}

type openAIStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type openAIMessage struct {
	Role    string          `json:"role"`    // system | developer | user | assistant
	Content json.RawMessage `json:"content"` // string, []openAIPart or null; nil marshals as null

	// Read from requests only, to reject tool history; mtllm never sets them,
	// so they are never written.
	ToolCalls    json.RawMessage `json:"tool_calls,omitempty"`
	FunctionCall json.RawMessage `json:"function_call,omitempty"`
}

type openAIPart struct {
	Type     string          `json:"type"` // text | image_url; others are dropped
	Text     string          `json:"text,omitempty"`
	ImageURL *openAIImageURL `json:"image_url,omitempty"`
}

type openAIImageURL struct {
	URL string `json:"url"`
}

type openAIResponse struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"` // "chat.completion"
	Created int64          `json:"created"`
	Model   string         `json:"model"`
	Choices []openAIChoice `json:"choices"`
	Usage   *openAIUsage   `json:"usage,omitempty"`
}

type openAIChoice struct {
	Index        int           `json:"index"`
	Message      openAIMessage `json:"message"`
	FinishReason string        `json:"finish_reason"`
}

type openAIUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// defaultMaxTokens is sent to Anthropic when an OpenAI client gives no limit.
const defaultMaxTokens = 8192

// errToolCalls rejects a request that asks for tools or carries tool calls
// in its history; mtllm serves chat and embeddings only.
var errToolCalls = errors.New("tool calls are not supported")

// Request converters: body is the inbound JSON, model is the UPSTREAM model id.

// anthropicToOpenAIRequest converts an Anthropic Messages request into an
// OpenAI Chat Completions request. maxCompletionTokens sends the limit as
// max_completion_tokens instead of max_tokens.
func anthropicToOpenAIRequest(body []byte, model string, maxCompletionTokens bool) ([]byte, error) {
	var in anthropicRequest
	if err := json.Unmarshal(body, &in); err != nil {
		return nil, err
	}
	out := openAIRequest{
		Model:       model,
		Messages:    []openAIMessage{},
		Temperature: in.Temperature,
		TopP:        in.TopP,
		Stream:      in.Stream,
	}
	if in.MaxTokens > 0 {
		n := in.MaxTokens
		if maxCompletionTokens {
			out.MaxCompletionTokens = &n
		} else {
			out.MaxTokens = &n
		}
	}
	system, err := anthropicText(in.System, "\n\n")
	if err != nil {
		return nil, fmt.Errorf("system: %w", err)
	}
	if system != "" {
		out.Messages = append(out.Messages, openAIMessage{Role: "system", Content: jsonString(system)})
	}
	for i, m := range in.Messages {
		msg, ok, err := anthropicMessageToOpenAI(m)
		if err != nil {
			return nil, fmt.Errorf("messages[%d]: %w", i, err)
		}
		if ok {
			out.Messages = append(out.Messages, msg)
		}
	}
	if len(in.StopSequences) > 0 {
		out.Stop, _ = json.Marshal(in.StopSequences)
	}
	if in.Stream {
		out.StreamOptions = &openAIStreamOptions{IncludeUsage: true}
	}
	return json.Marshal(out)
}

// anthropicMessageToOpenAI converts one Anthropic message. ok is false when
// the message has nothing to send. tool_use and tool_result blocks are
// rejected with errToolCalls.
func anthropicMessageToOpenAI(m anthropicMessage) (msg openAIMessage, ok bool, err error) {
	blocks, err := anthropicBlocks(m.Content)
	if err != nil {
		return openAIMessage{}, false, err
	}
	for _, b := range blocks {
		if b.Type == "tool_use" || b.Type == "tool_result" {
			return openAIMessage{}, false, errToolCalls
		}
	}
	if m.Role == "assistant" {
		var texts []string
		for _, b := range blocks {
			if b.Type == "text" && b.Text != "" {
				texts = append(texts, b.Text)
			}
		}
		if len(texts) == 0 {
			return openAIMessage{}, false, nil
		}
		return openAIMessage{Role: "assistant", Content: jsonString(strings.Join(texts, "\n\n"))}, true, nil
	}

	var parts []openAIPart
	for _, b := range blocks {
		switch b.Type {
		case "text":
			if b.Text != "" {
				parts = append(parts, openAIPart{Type: "text", Text: b.Text})
			}
		case "image":
			if url := imageURL(b.Source); url != "" {
				parts = append(parts, openAIPart{Type: "image_url", ImageURL: &openAIImageURL{URL: url}})
			}
		}
	}
	switch {
	case len(parts) == 0:
		return openAIMessage{}, false, nil
	case len(parts) == 1 && parts[0].Type == "text":
		return openAIMessage{Role: "user", Content: jsonString(parts[0].Text)}, true, nil
	}
	raw, err := json.Marshal(parts)
	if err != nil {
		return openAIMessage{}, false, err
	}
	return openAIMessage{Role: "user", Content: raw}, true, nil
}

// openAIToAnthropicRequest converts an OpenAI Chat Completions request into
// an Anthropic Messages request. tool and function messages, and assistant
// tool_calls or function_call, are rejected with errToolCalls.
func openAIToAnthropicRequest(body []byte, model string) ([]byte, error) {
	var in openAIRequest
	if err := json.Unmarshal(body, &in); err != nil {
		return nil, err
	}
	out := anthropicRequest{
		Model:     model,
		Messages:  []anthropicMessage{},
		MaxTokens: defaultMaxTokens,
		Stream:    in.Stream,
	}
	switch {
	case in.MaxCompletionTokens != nil && *in.MaxCompletionTokens > 0:
		out.MaxTokens = *in.MaxCompletionTokens
	case in.MaxTokens != nil && *in.MaxTokens > 0:
		out.MaxTokens = *in.MaxTokens
	}
	// Current Claude models reject temperature and top_p together.
	if in.Temperature != nil {
		t := min(*in.Temperature, 1)
		out.Temperature = &t
	} else {
		out.TopP = in.TopP
	}

	type turn struct {
		role   string
		blocks []anthropicBlock
	}
	var system []string
	var turns []turn
	for i, m := range in.Messages {
		if m.Role == "tool" || m.Role == "function" || jsonSet(m.ToolCalls) || jsonSet(m.FunctionCall) {
			return nil, fmt.Errorf("messages[%d]: %w", i, errToolCalls)
		}
		var role string
		var blocks []anthropicBlock
		var err error
		switch m.Role {
		case "system", "developer":
			var text string
			if text, err = openAIText(m.Content, "\n\n"); err == nil && text != "" {
				system = append(system, text)
			}
		case "user", "assistant":
			role = m.Role
			blocks, err = openAIContentBlocks(m.Content)
		}
		if err != nil {
			return nil, fmt.Errorf("messages[%d]: %w", i, err)
		}
		if len(blocks) == 0 {
			continue
		}
		if n := len(turns); n > 0 && turns[n-1].role == role {
			turns[n-1].blocks = append(turns[n-1].blocks, blocks...)
		} else {
			turns = append(turns, turn{role, blocks})
		}
	}
	if len(system) > 0 {
		out.System = jsonString(strings.Join(system, "\n\n"))
	}
	for _, t := range turns {
		raw, err := json.Marshal(t.blocks)
		if err != nil {
			return nil, err
		}
		out.Messages = append(out.Messages, anthropicMessage{Role: t.role, Content: raw})
	}

	stop, err := stopSequences(in.Stop)
	if err != nil {
		return nil, err
	}
	out.StopSequences = stop
	return json.Marshal(out)
}

// stopSequences decodes an OpenAI stop field (string or []string), dropping
// empty entries.
func stopSequences(raw json.RawMessage) ([]string, error) {
	var all []string
	switch jsonKind(raw) {
	case 0, 'n':
		return nil, nil
	case '"':
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return nil, err
		}
		all = []string{s}
	case '[':
		if err := json.Unmarshal(raw, &all); err != nil {
			return nil, fmt.Errorf("stop: %w", err)
		}
	default:
		return nil, errors.New("stop: must be a string or an array")
	}
	var out []string
	for _, s := range all {
		if s != "" {
			out = append(out, s)
		}
	}
	return out, nil
}

// Response converters: body is the upstream 2xx JSON, model is the name the CLIENT sent.

// openAIToAnthropicResponse converts an OpenAI chat.completion into an
// Anthropic message.
func openAIToAnthropicResponse(body []byte, model string) ([]byte, error) {
	var in openAIResponse
	if err := json.Unmarshal(body, &in); err != nil {
		return nil, err
	}
	if len(in.Choices) == 0 {
		return nil, errors.New("upstream response has no choices")
	}
	text, err := openAIText(in.Choices[0].Message.Content, "")
	if err != nil {
		return nil, err
	}
	out := anthropicResponse{
		ID:         newID("msg_"),
		Type:       "message",
		Role:       "assistant",
		Model:      model,
		Content:    []anthropicBlock{},
		StopReason: anthropicStopReason(in.Choices[0].FinishReason),
	}
	if text != "" {
		out.Content = append(out.Content, anthropicBlock{Type: "text", Text: text})
	}
	if in.Usage != nil {
		out.Usage = anthropicUsage{InputTokens: in.Usage.PromptTokens, OutputTokens: in.Usage.CompletionTokens}
	}
	return json.Marshal(out)
}

// anthropicToOpenAIResponse converts an Anthropic message into an OpenAI
// chat.completion.
func anthropicToOpenAIResponse(body []byte, model string) ([]byte, error) {
	var in anthropicResponse
	if err := json.Unmarshal(body, &in); err != nil {
		return nil, err
	}
	var text strings.Builder
	for _, b := range in.Content {
		if b.Type == "text" {
			text.WriteString(b.Text)
		}
	}
	msg := openAIMessage{Role: "assistant"}
	if text.Len() > 0 {
		msg.Content = jsonString(text.String())
	}
	u := in.Usage
	prompt := u.InputTokens + u.CacheCreationInputTokens + u.CacheReadInputTokens
	out := openAIResponse{
		ID:      in.ID,
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   model,
		Choices: []openAIChoice{{
			Index:        0,
			Message:      msg,
			FinishReason: openAIFinishReason(in.StopReason),
		}},
		Usage: &openAIUsage{PromptTokens: prompt, CompletionTokens: u.OutputTokens, TotalTokens: prompt + u.OutputTokens},
	}
	return json.Marshal(out)
}

// ---- conversion helpers ----

var errContentKind = errors.New("content must be a string, an array or null")

// jsonKind returns the first non-space byte of raw, or 0 when raw is empty.
func jsonKind(raw json.RawMessage) byte {
	if t := bytes.TrimSpace(raw); len(t) > 0 {
		return t[0]
	}
	return 0
}

// jsonSet reports whether raw holds a value other than null, "", [] or {}.
func jsonSet(raw json.RawMessage) bool {
	t := bytes.TrimSpace(raw)
	if len(t) == 0 || string(t) == "null" || string(t) == `""` {
		return false
	}
	if (t[0] == '[' || t[0] == '{') && len(t) >= 2 {
		return len(bytes.TrimSpace(t[1:len(t)-1])) > 0
	}
	return true
}

// jsonString marshals s as a JSON string.
func jsonString(s string) json.RawMessage {
	b, _ := json.Marshal(s)
	return b
}

// anthropicBlocks decodes an Anthropic string-or-blocks field. A non-empty
// string becomes one text block; null or absent gives no blocks.
func anthropicBlocks(raw json.RawMessage) ([]anthropicBlock, error) {
	switch jsonKind(raw) {
	case 0, 'n':
		return nil, nil
	case '"':
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return nil, err
		}
		if s == "" {
			return nil, nil
		}
		return []anthropicBlock{{Type: "text", Text: s}}, nil
	case '[':
		var blocks []anthropicBlock
		if err := json.Unmarshal(raw, &blocks); err != nil {
			return nil, err
		}
		return blocks, nil
	}
	return nil, errContentKind
}

// anthropicText joins the non-empty text of a string-or-blocks field with sep.
func anthropicText(raw json.RawMessage, sep string) (string, error) {
	blocks, err := anthropicBlocks(raw)
	if err != nil {
		return "", err
	}
	var texts []string
	for _, b := range blocks {
		if b.Type == "text" && b.Text != "" {
			texts = append(texts, b.Text)
		}
	}
	return strings.Join(texts, sep), nil
}

// openAIText returns OpenAI string content, or its non-empty text parts
// joined with sep.
func openAIText(raw json.RawMessage, sep string) (string, error) {
	switch jsonKind(raw) {
	case 0, 'n':
		return "", nil
	case '"':
		var s string
		err := json.Unmarshal(raw, &s)
		return s, err
	case '[':
		var parts []openAIPart
		if err := json.Unmarshal(raw, &parts); err != nil {
			return "", err
		}
		var texts []string
		for _, p := range parts {
			if p.Type == "text" && p.Text != "" {
				texts = append(texts, p.Text)
			}
		}
		return strings.Join(texts, sep), nil
	}
	return "", errContentKind
}

// openAIContentBlocks converts OpenAI message content into Anthropic text
// and image blocks. Empty text and unsupported parts are dropped.
func openAIContentBlocks(raw json.RawMessage) ([]anthropicBlock, error) {
	switch jsonKind(raw) {
	case 0, 'n':
		return nil, nil
	case '"':
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return nil, err
		}
		if s == "" {
			return nil, nil
		}
		return []anthropicBlock{{Type: "text", Text: s}}, nil
	case '[':
		var parts []openAIPart
		if err := json.Unmarshal(raw, &parts); err != nil {
			return nil, err
		}
		var blocks []anthropicBlock
		for _, p := range parts {
			switch p.Type {
			case "text":
				if p.Text != "" {
					blocks = append(blocks, anthropicBlock{Type: "text", Text: p.Text})
				}
			case "image_url":
				if p.ImageURL != nil {
					if src := imageSource(p.ImageURL.URL); src != nil {
						blocks = append(blocks, anthropicBlock{Type: "image", Source: src})
					}
				}
			}
		}
		return blocks, nil
	}
	return nil, errContentKind
}

// imageURL turns an Anthropic image source into an OpenAI image URL, or ""
// for a source type OpenAI cannot take.
func imageURL(s *anthropicImageSource) string {
	if s == nil {
		return ""
	}
	switch s.Type {
	case "base64":
		return "data:" + s.MediaType + ";base64," + s.Data
	case "url":
		return s.URL
	}
	return ""
}

// imageSource turns an OpenAI image URL (a base64 data URL or http(s)) into
// an Anthropic image source, or nil when it is neither.
func imageSource(url string) *anthropicImageSource {
	if rest, ok := strings.CutPrefix(url, "data:"); ok {
		meta, data, ok := strings.Cut(rest, ",")
		mediaType, isBase64 := strings.CutSuffix(meta, ";base64")
		if !ok || !isBase64 || mediaType == "" || data == "" {
			return nil
		}
		return &anthropicImageSource{Type: "base64", MediaType: mediaType, Data: data}
	}
	if strings.HasPrefix(url, "http://") || strings.HasPrefix(url, "https://") {
		return &anthropicImageSource{Type: "url", URL: url}
	}
	return nil
}

// anthropicStopReason maps an OpenAI finish_reason.
func anthropicStopReason(finishReason string) string {
	switch finishReason {
	case "length":
		return "max_tokens"
	case "content_filter":
		return "refusal"
	}
	return "end_turn"
}

// openAIFinishReason maps an Anthropic stop_reason.
func openAIFinishReason(stopReason string) string {
	switch stopReason {
	case "max_tokens", "model_context_window_exceeded":
		return "length"
	case "refusal":
		return "content_filter"
	}
	return "stop"
}

// errorType gives the error type for an HTTP status, used by both shapes.
func errorType(status int) string {
	switch status {
	case 400:
		return "invalid_request_error"
	case 401:
		return "authentication_error"
	case 403:
		return "permission_error"
	case 404:
		return "not_found_error"
	case 413:
		return "request_too_large"
	case 429:
		return "rate_limit_error"
	case 529:
		return "overloaded_error"
	}
	if status >= 500 {
		return "api_error"
	}
	return "invalid_request_error"
}

// openAIError builds an OpenAI-shaped error body.
func openAIError(status int, msg string) []byte {
	b, _ := json.Marshal(map[string]any{"error": map[string]any{
		"message": msg, "type": errorType(status), "param": nil, "code": nil,
	}})
	return b
}

// anthropicError builds an Anthropic-shaped error body.
func anthropicError(status int, msg string) []byte {
	b, _ := json.Marshal(map[string]any{"type": "error", "error": map[string]any{
		"type": errorType(status), "message": msg,
	}})
	return b
}

// upstreamErrorMessage extracts a readable message from an upstream error
// body, prefixed with "upstream: ".
func upstreamErrorMessage(status int, body []byte) string {
	var msg string
	var obj struct {
		Error   json.RawMessage `json:"error"`
		Message string          `json:"message"`
	}
	var arr []struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &obj) == nil {
		var e struct {
			Message string `json:"message"`
		}
		var s string
		switch {
		case json.Unmarshal(obj.Error, &e) == nil && e.Message != "":
			msg = e.Message
		case json.Unmarshal(obj.Error, &s) == nil && s != "":
			msg = s
		default:
			msg = obj.Message
		}
	} else if json.Unmarshal(body, &arr) == nil && len(arr) > 0 {
		msg = arr[0].Error.Message
	}
	if msg == "" {
		if t := strings.TrimSpace(string(body)); utf8.ValidString(t) {
			if len(t) > 500 {
				t = strings.ToValidUTF8(t[:500], "")
			}
			msg = t
		}
	}
	if msg == "" {
		msg = http.StatusText(status)
	}
	return "upstream: " + msg
}

// newID returns prefix plus 24 lowercase hex characters.
func newID(prefix string) string {
	b := make([]byte, 12)
	rand.Read(b) // crypto/rand.Read never fails since Go 1.24
	return prefix + hex.EncodeToString(b)
}
