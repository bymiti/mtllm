# Translation

## Tool calls

mtllm serves chat and embeddings only. A chat request with a non-empty
`tools` or `tool_choice` (on OpenAI routes also the legacy `functions` or
`function_call`) gets a 400 in the client's error format with the message
`tool calls are not supported`, before any upstream call, whether the request
would be passed through or translated. Empty values (`null`, `[]`, `{}`) do
not count. When translating, history that carries tool content is rejected
the same way: Anthropic `tool_use` and `tool_result` blocks, OpenAI `tool` or
`function` messages, and assistant `tool_calls` or `function_call`. On
passthrough the history goes to the provider as sent.

## Passthrough and translation

When the inbound route's format matches the provider's `type`, mtllm passes
the body through and rewrites only `model`; the response and stream are copied
as they come. On Anthropic passthrough the client's `anthropic-*` headers
(`anthropic-version`, `anthropic-beta`) are forwarded too.

When they differ, mtllm translates as below. Fields not listed are dropped.

## Anthropic client to OpenAI provider

Request:

| Anthropic | OpenAI |
| --- | --- |
| `system` (string or text blocks) | first `system` message |
| user `text` and `image` blocks (base64 or URL) | `user` message with text or `image_url` parts |
| assistant `text` blocks | `assistant` message, joined |
| `max_tokens` | `max_completion_tokens` when `base_url` is `api.openai.com`, else `max_tokens` |
| `temperature`, `top_p` | same |
| `stop_sequences` | `stop` |
| `stream: true` | `stream: true` plus `stream_options.include_usage` |

Response: text becomes one `text` block. `finish_reason` maps `length` to
`max_tokens`, `content_filter` to `refusal`, anything else to `end_turn`.
Usage maps `prompt_tokens` and `completion_tokens` to `input_tokens` and
`output_tokens`.

Stream: OpenAI chunks become the Anthropic event sequence (`message_start`,
`content_block_start` / `_delta` / `_stop` for one `text` block,
`message_delta` with stop reason and usage, `message_stop`).

## OpenAI client to Anthropic provider

Request:

| OpenAI | Anthropic |
| --- | --- |
| `system` and `developer` messages | `system`, joined |
| `user` text and `image_url` parts (data URL or http(s)) | `user` text and `image` blocks |
| `assistant` content | `assistant` text blocks |
| consecutive messages of one role | merged into one turn |
| `max_completion_tokens`, else `max_tokens` | `max_tokens`, default 8192 |
| `temperature` | `temperature`, capped at 1 |
| `top_p` | same, but dropped when `temperature` is set too (current Claude models reject both) |
| `stream` | same |
| `stop` (string or array) | `stop_sequences` |

Response: text blocks are joined into `content`. `stop_reason` maps
`max_tokens` and `model_context_window_exceeded` to `length`, `refusal` to
`content_filter`, anything else to `stop`. `prompt_tokens` includes cache read and cache
creation tokens.

Stream: Anthropic events become `chat.completion.chunk` lines ending in
`data: [DONE]`. A usage chunk is sent only when the client asked for
`stream_options.include_usage`.

## Dropped in translation

- Anthropic: `thinking` and `redacted_thinking` blocks, `document` blocks,
  server tool blocks in the history (`server_tool_use`,
  `web_search_tool_result` and the like), `cache_control`, `top_k`,
  `metadata`, `thinking` settings.
- OpenAI: `n` (only the first choice is used), `response_format`, `seed`,
  penalties, `logprobs`, `user`, audio and file parts, `reasoning_content`.

## Errors

Errors use the inbound format's shape: `{"error":{...}}` for OpenAI routes,
`{"type":"error","error":{...}}` for Anthropic routes. A translated upstream
error keeps its status and carries the upstream message prefixed with
`upstream: `; on passthrough the upstream error body is copied as is. An
error in the middle of a translated stream becomes an `error` event (Anthropic)
or an error data line (OpenAI), and the stream ends. A translated stream that
breaks, carries a line that is not valid JSON, or ends early ends with such an
error too: an OpenAI stream that ends after a `finish_reason` but without
`data: [DONE]` is completed normally, and an Anthropic stream must reach
`message_stop`. On passthrough, an upstream body that breaks mid-way aborts the
client connection, so the client sees a cut response rather than a clean end.
