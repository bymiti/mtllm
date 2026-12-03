package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"
)

// ---- Incoming wire types ----

// openAIChunk is one chat.completion.chunk. It is decoded from OpenAI
// streams and encoded for OpenAI clients.
type openAIChunk struct {
	ID      string              `json:"id"`
	Object  string              `json:"object"`
	Created int64               `json:"created"`
	Model   string              `json:"model"`
	Choices []openAIChunkChoice `json:"choices"`
	Usage   *openAIUsage        `json:"usage,omitempty"`
	Error   json.RawMessage     `json:"error,omitempty"` // mid-stream upstream error (OpenRouter and others)
}

type openAIChunkChoice struct {
	Index        int         `json:"index"`
	Delta        openAIDelta `json:"delta"`
	FinishReason *string     `json:"finish_reason"` // null until the last chunk
}

type openAIDelta struct {
	Role    string  `json:"role,omitempty"`
	Content *string `json:"content,omitempty"` // a pointer so the role chunk can carry ""
}

// anthropicEvent is one Anthropic Messages stream event (decode only).
type anthropicEvent struct {
	Type         string               `json:"type"`
	Message      *anthropicResponse   `json:"message"`       // message_start
	ContentBlock *anthropicBlock      `json:"content_block"` // content_block_start
	Delta        *anthropicEventDelta `json:"delta"`         // content_block_delta, message_delta
	Usage        *anthropicUsage      `json:"usage"`         // message_delta
	Error        *struct {
		Message string `json:"message"`
	} `json:"error"` // error
}

type anthropicEventDelta struct {
	Type       string `json:"type"`        // text_delta | thinking_delta | ...
	Text       string `json:"text"`        // text_delta
	StopReason string `json:"stop_reason"` // message_delta; null decodes to ""
}

// ---- SSE reading and writing ----

// sseReader returns the payload of each "data:" line. Empty lines, ":"
// comments and other fields (event:, id:, retry:) are skipped.
type sseReader struct {
	r *bufio.Reader
}

func sseNewReader(r io.Reader) *sseReader {
	return &sseReader{r: bufio.NewReader(r)}
}

// next returns the next data payload, or io.EOF at the end of the stream.
// bufio.Reader.ReadBytes grows as needed, so long lines are fine, unlike a
// default bufio.Scanner.
func (s *sseReader) next() ([]byte, error) {
	for {
		line, err := s.r.ReadBytes('\n')
		line = bytes.TrimRight(line, "\r\n")
		if data, ok := bytes.CutPrefix(line, []byte("data:")); ok {
			// A final line without a newline comes with io.EOF; return it
			// now, and the next call reports the EOF.
			return bytes.TrimPrefix(data, []byte(" ")), nil
		}
		if err != nil {
			return nil, err
		}
	}
}

// sseWriter writes SSE events and flushes after each one.
type sseWriter struct {
	w  io.Writer
	rc *http.ResponseController
}

func sseNewWriter(w http.ResponseWriter) *sseWriter {
	return &sseWriter{w: w, rc: http.NewResponseController(w)}
}

// send writes one event; an empty name writes only the data line.
func (s *sseWriter) send(name string, data []byte) error {
	var b []byte
	if name != "" {
		b = append(b, "event: "+name+"\n"...)
	}
	b = append(b, "data: "...)
	b = append(b, data...)
	b = append(b, "\n\n"...)
	if _, err := s.w.Write(b); err != nil {
		return err
	}
	if err := s.rc.Flush(); err != nil && !errors.Is(err, http.ErrNotSupported) {
		return err
	}
	return nil
}

// anthropic writes an Anthropic event named after its "type".
func (s *sseWriter) anthropic(ev map[string]any) error {
	b, err := json.Marshal(ev)
	if err != nil {
		return err
	}
	return s.send(ev["type"].(string), b)
}

// openAI writes a data-only OpenAI chunk.
func (s *sseWriter) openAI(v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return s.send("", b)
}

// sseErrorMessage reads the message of an upstream error value, which is
// an object with "message" or a plain string.
func sseErrorMessage(raw json.RawMessage) string {
	var obj struct {
		Message string `json:"message"`
	}
	if json.Unmarshal(raw, &obj) == nil && obj.Message != "" {
		return obj.Message
	}
	var s string
	if json.Unmarshal(raw, &s) == nil && s != "" {
		return s
	}
	return string(raw)
}

// streamEndedEarly is the client-facing message when the upstream stream
// stops before its end marker or breaks.
const streamEndedEarly = "upstream stream ended early"

// streamMalformed is the client-facing message for an upstream stream line
// that is not valid JSON, which is also how a line cut off mid-way arrives.
const streamMalformed = "upstream sent a malformed stream event"

// ---- OpenAI chunks -> Anthropic events ----

// streamOpenAIToAnthropic reads an OpenAI chat.completion.chunk SSE stream
// and writes Anthropic SSE events. model is the name the client sent. The
// reply text becomes one text block.
//
// A stream that breaks or ends before a finish_reason ends with an error
// event, so the client never takes a cut reply for a whole one. That write
// is best effort: when the client has gone it fails, which is fine.
func streamOpenAIToAnthropic(w http.ResponseWriter, upstream io.Reader, model string) error {
	out := sseNewWriter(w)
	in := sseNewReader(upstream)

	var (
		textOpen bool // the text block (index 0) has started
		finish   string
		usage    openAIUsage
	)

	finishMessage := func() error {
		if textOpen {
			if err := out.anthropic(map[string]any{"type": "content_block_stop", "index": 0}); err != nil {
				return err
			}
		}
		if err := out.anthropic(map[string]any{
			"type":  "message_delta",
			"delta": map[string]any{"stop_reason": anthropicStopReason(finish), "stop_sequence": nil},
			"usage": map[string]any{"input_tokens": usage.PromptTokens, "output_tokens": usage.CompletionTokens},
		}); err != nil {
			return err
		}
		return out.anthropic(map[string]any{"type": "message_stop"})
	}

	if err := out.anthropic(map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id": newID("msg_"), "type": "message", "role": "assistant", "model": model,
			"content": []any{}, "stop_reason": nil, "stop_sequence": nil,
			"usage": map[string]any{"input_tokens": 0, "output_tokens": 0},
		},
	}); err != nil {
		return err
	}

	for {
		data, err := in.next()
		if err != nil {
			if err == io.EOF {
				if finish != "" {
					return finishMessage()
				}
				err = io.ErrUnexpectedEOF
			}
			_ = out.send("error", anthropicError(500, streamEndedEarly))
			return err
		}
		if string(data) == "[DONE]" {
			return finishMessage()
		}

		var c openAIChunk
		if err := json.Unmarshal(data, &c); err != nil {
			_ = out.send("error", anthropicError(500, streamMalformed))
			return fmt.Errorf("malformed upstream chunk: %w", err)
		}
		if len(c.Error) > 0 && string(c.Error) != "null" {
			msg := "upstream: " + sseErrorMessage(c.Error)
			if err := out.send("error", anthropicError(500, msg)); err != nil {
				return err
			}
			return errors.New(msg)
		}
		if c.Usage != nil {
			usage = *c.Usage
		}
		if len(c.Choices) == 0 {
			continue // the include_usage chunk after the finish chunk
		}
		ch := c.Choices[0]

		if ch.Delta.Content != nil && *ch.Delta.Content != "" {
			if !textOpen {
				if err := out.anthropic(map[string]any{
					"type": "content_block_start", "index": 0,
					"content_block": map[string]any{"type": "text", "text": ""},
				}); err != nil {
					return err
				}
				textOpen = true
			}
			if err := out.anthropic(map[string]any{
				"type": "content_block_delta", "index": 0,
				"delta": map[string]any{"type": "text_delta", "text": *ch.Delta.Content},
			}); err != nil {
				return err
			}
		}

		if ch.FinishReason != nil && *ch.FinishReason != "" {
			finish = *ch.FinishReason // finish later: a usage chunk may follow
		}
	}
}

// ---- Anthropic events -> OpenAI chunks ----

// streamAnthropicToOpenAI reads an Anthropic Messages SSE stream and writes
// OpenAI chunk SSE. model is the name the client sent; includeUsage mirrors
// the client's stream_options.include_usage. A stream that breaks or ends
// before message_stop ends with a best-effort error data line.
func streamAnthropicToOpenAI(w http.ResponseWriter, upstream io.Reader, model string, includeUsage bool) error {
	out := sseNewWriter(w)
	in := sseNewReader(upstream)

	var (
		id      = newID("chatcmpl-") // replaced by message_start's id
		created = time.Now().Unix()
		stop    string
		usage   openAIUsage
	)

	chunk := func(delta openAIDelta, finish *string) error {
		return out.openAI(openAIChunk{
			ID: id, Object: "chat.completion.chunk", Created: created, Model: model,
			Choices: []openAIChunkChoice{{Index: 0, Delta: delta, FinishReason: finish}},
		})
	}
	content := func(s string) error { return chunk(openAIDelta{Content: &s}, nil) }

	for {
		data, err := in.next()
		if err != nil {
			if err == io.EOF {
				err = io.ErrUnexpectedEOF
			}
			_ = out.send("", openAIError(500, streamEndedEarly))
			return err
		}

		var ev anthropicEvent
		if err := json.Unmarshal(data, &ev); err != nil {
			_ = out.send("", openAIError(500, streamMalformed))
			return fmt.Errorf("malformed upstream event: %w", err)
		}

		switch ev.Type {
		case "message_start":
			if m := ev.Message; m != nil {
				if m.ID != "" {
					id = m.ID
				}
				usage.PromptTokens = m.Usage.InputTokens + m.Usage.CacheCreationInputTokens + m.Usage.CacheReadInputTokens
			}
			role := ""
			if err := chunk(openAIDelta{Role: "assistant", Content: &role}, nil); err != nil {
				return err
			}

		case "content_block_start":
			if cb := ev.ContentBlock; cb != nil && cb.Type == "text" && cb.Text != "" {
				if err := content(cb.Text); err != nil {
					return err
				}
			}

		case "content_block_delta":
			if d := ev.Delta; d != nil && d.Type == "text_delta" && d.Text != "" {
				if err := content(d.Text); err != nil {
					return err
				}
			}

		case "message_delta":
			// There may be several; record only, and finish at message_stop.
			if ev.Delta != nil && ev.Delta.StopReason != "" {
				stop = ev.Delta.StopReason
			}
			if u := ev.Usage; u != nil {
				usage.CompletionTokens = u.OutputTokens
				if n := u.InputTokens + u.CacheCreationInputTokens + u.CacheReadInputTokens; n > 0 {
					usage.PromptTokens = n
				}
			}

		case "message_stop":
			fr := openAIFinishReason(stop)
			if err := chunk(openAIDelta{}, &fr); err != nil {
				return err
			}
			if includeUsage {
				usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
				u := usage
				if err := out.openAI(openAIChunk{
					ID: id, Object: "chat.completion.chunk", Created: created, Model: model,
					Choices: []openAIChunkChoice{}, Usage: &u,
				}); err != nil {
					return err
				}
			}
			return out.send("", []byte("[DONE]"))

		case "error":
			msg := "upstream: "
			if ev.Error != nil {
				msg += ev.Error.Message
			}
			if err := out.send("", openAIError(500, msg)); err != nil {
				return err
			}
			return errors.New(msg)
		}
		// ping and unknown events are ignored.
	}
}
