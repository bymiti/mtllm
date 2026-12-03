# Known issues

- **No tool calls.** mtllm serves chat and embeddings only. A chat request
  that asks for tools, or whose history carries tool calls when translated,
  gets a 400 `tool calls are not supported`; see
  [translation.md](translation.md#tool-calls). Agent clients that always send
  tools, such as Claude Code, cannot use mtllm.
- **No token counting.** `POST /v1/messages/count_tokens` is not served and
  returns 404, even when the provider is Anthropic.
- **Extended thinking is lost across formats.** Thinking blocks and
  `reasoning_content` are dropped when translating, so reasoning models still
  reason upstream but the client never sees it. Passthrough keeps it.
- **Prompt caching is lost across formats.** `cache_control` is dropped when
  an Anthropic client talks to an OpenAI provider; providers that cache on
  their own still do.
- **Usage in Anthropic streams arrives at the end.** Translated streams send
  zero usage in `message_start` and the real counts in `message_delta`.
- **Embeddings are passthrough only.** There is no translation and no
  Anthropic-format embeddings route; see
  [configuration.md](configuration.md#routes).
- **Only the aliases are listed.** `GET /v1/models` lists `models` aliases, not
  every model a provider offers; `provider/model` names work without being
  listed.
- **No retries, fallback, rate limits or timeouts.** A failed upstream call
  returns an error to the client. Upstream calls end only when the provider
  answers or the client disconnects.
- **Config is read once.** Restart to apply changes.
