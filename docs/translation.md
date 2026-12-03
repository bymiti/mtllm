# Translation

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
| user `tool_result` block | `tool` message, before the rest of that user turn; `is_error` adds an `[ERROR] ` prefix |
| assistant `text` and `tool_use` blocks | `assistant` message with `content` and `tool_calls` |
| `tools` (client tools) | `tools` of type `function` |
| `tool_choice` `auto` / `any` / `none` / `tool` | `auto` / `required` / `none` / named function |
| `max_tokens` | `max_completion_tokens` when `base_url` is `api.openai.com`, else `max_tokens` |
| `temperature`, `top_p` | same |
| `stop_sequences` | `stop` |
| `stream: true` | `stream: true` plus `stream_options.include_usage` |

OpenAI limits tool names to 64 characters, and Claude Code's MCP tool names
can be longer. A longer name is sent as its first 55 characters, `_` and 8 hex
characters of its SHA-256, in `tools`, `tool_choice` and the tool calls in the
history. The tool calls in the reply get their original names back.

Response: text becomes one `text` block, tool calls become `tool_use` blocks
(arguments that are not a JSON object become `{}`). `finish_reason` maps
`tool_calls` to `tool_use`, `length` to `max_tokens`, `content_filter` to
`refusal`, anything else to `end_turn`; a response with tool calls ends in
`tool_use` even when the provider says `stop`. Usage maps `prompt_tokens` and
`completion_tokens` to `input_tokens` and `output_tokens`.

Stream: OpenAI chunks become the Anthropic event sequence (`message_start`,
`content_block_start` / `_delta` / `_stop` for text and `tool_use` blocks,
`message_delta` with stop reason and usage, `message_stop`). A tool call with
no arguments gets `{}`.

## OpenAI client to Anthropic provider

Request:

| OpenAI | Anthropic |
| --- | --- |
| `system` and `developer` messages | `system`, joined |
| `user` text and `image_url` parts (data URL or http(s)) | `user` text and `image` blocks |
| `assistant` content and `tool_calls` | `assistant` text and `tool_use` blocks |
| `tool` messages | `tool_result` blocks in a `user` turn |
| consecutive messages of one role | merged into one turn |
| `tools` of type `function` | `tools` (a missing schema becomes an empty object) |
| `tool_choice` `auto` / `required` / `none` / named function | `auto` / `any` / `none` / `tool` |
| `max_completion_tokens`, else `max_tokens` | `max_tokens`, default 8192 |
| `temperature` | `temperature`, capped at 1 |
| `top_p` | same, but dropped when `temperature` is set too (current Claude models reject both) |
| `stream` | same |
| `stop` (string or array) | `stop_sequences` |

Response: text blocks are joined into `content`, `tool_use` blocks become
`tool_calls`. `stop_reason` maps `tool_use` to `tool_calls`, `max_tokens` and
`model_context_window_exceeded` to `length`, `refusal` to `content_filter`,
anything else to `stop`. `prompt_tokens` includes cache read and cache
creation tokens.

Stream: Anthropic events become `chat.completion.chunk` lines ending in
`data: [DONE]`. A usage chunk is sent only when the client asked for
`stream_options.include_usage`.

## Dropped in translation

- Anthropic: `thinking` and `redacted_thinking` blocks, `document` blocks,
  server tools (web search and the like), `cache_control`, `top_k`,
  `metadata`, `thinking` settings, images inside `tool_result`.
- OpenAI: `n` (only the first choice is used), `response_format`, `seed`,
  penalties, `logprobs`, `user`, `parallel_tool_calls`, audio and file parts,
  `reasoning_content`.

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
