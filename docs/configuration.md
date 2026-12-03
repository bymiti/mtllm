# Configuration

mtllm reads one YAML file, `config.yml` in the working directory by default.
Pass `-config <path>` to read another. In the Docker image the working
directory is `/app`, so mount the file at `/app/config.yml`.

[config.example.yml](../config.example.yml) is a complete example.

## Fields

| Field | Required | Description |
| --- | --- | --- |
| `listen` | no | Listen address. Default `:8080`. |
| `client_keys` | yes | Keys clients must send. At least one, none empty. |
| `providers` | yes | Map of provider name to provider. At least one. |
| `models` | no | Map of alias to `<provider>/<model>`. |

Unknown fields are an error, so a typo fails at startup instead of being
ignored.

## Environment variables

Secrets stay out of the file: write `${VAR}` (or `$VAR`) and mtllm replaces it
with the environment value at startup. Expansion applies to `listen`,
`client_keys`, and each provider's `base_url` and `api_key`. A variable that
is unset or empty stops startup with an error naming the variable, never its
value.

## Client auth

Every route except `GET /health` needs one of the `client_keys`, sent as
either header:

```text
Authorization: Bearer <key>
x-api-key: <key>
```

mtllm refuses to start with an empty `client_keys`, so it never runs open.
The client's key is never forwarded to a provider.

## Providers

A provider has three fields:

| Field | Description |
| --- | --- |
| `type` | `openai` (Chat Completions) or `anthropic` (Messages). |
| `base_url` | API root including the version path, such as `https://api.openai.com/v1`. mtllm appends `/chat/completions`, `/messages` or `/embeddings`. |
| `api_key` | Sent as `Authorization: Bearer` (openai) or `x-api-key` (anthropic). Optional, for local servers. |

mtllm does not follow redirects from a provider, so the key never goes to
another host. A redirect returns a 502 that names it; fix the `base_url`.

A provider whose name matches a preset gets the preset's `type` and
`base_url`; set either field to override it. Any other name is a custom
provider and must set both. Provider names must not contain `/`.

| Preset | Type | Base URL |
| --- | --- | --- |
| `openai` | openai | `https://api.openai.com/v1` |
| `anthropic` | anthropic | `https://api.anthropic.com/v1` |
| `openrouter` | openai | `https://openrouter.ai/api/v1` |
| `gemini` | openai | `https://generativelanguage.googleapis.com/v1beta/openai` |
| `opencode-zen` | openai | `https://opencode.ai/inference/openai/v1` |
| `opencode-go` | openai | `https://opencode.ai/inference/go/openai/v1` |
| `zai` | openai | `https://api.z.ai/api/paas/v4` |
| `zai-coding` | openai | `https://api.z.ai/api/coding/paas/v4` |

- `opencode-zen` is OpenCode Zen (pay as you go); `opencode-go` is the OpenCode
  Go subscription. OpenCode Go requires an `x-opencode-session` header on every
  request. For any provider whose `base_url` starts with
  `https://opencode.ai/inference/go`, mtllm forwards the client's
  `x-opencode-session` header, or sends a new random ID when the client sent
  none. Without the client header every request counts as a new session, so
  clients that keep a conversation should send a stable ID.
- `zai` is the Z.ai general API and `zai-coding` the GLM Coding Plan. They
  take different API keys, so give each provider the key issued for it.

```yaml
providers:
  zai-coding:
    api_key: ${ZAI_CODING_API_KEY}
  local:
    type: openai
    base_url: http://ollama:11434/v1
```

## Models and aliases

A request's `model` is either:

- `<provider>/<model>`: split at the first `/`, so
  `openrouter/anthropic/claude-sonnet-4.5` sends `anthropic/claude-sonnet-4.5`
  to `openrouter`;
- an alias from `models`, which maps to a `<provider>/<model>` target.

Aliases are checked first. Each alias has exactly one target; there are no
fallback lists. Every target must name a configured provider. A model that
resolves to nothing gets a 404.

```yaml
models:
  claude-sonnet-4-5: openrouter/anthropic/claude-sonnet-4.5
  fast: gemini/gemini-2.5-flash
  embedding: gemini/gemini-embedding-001
```

Translated responses report the model name the client sent; passthrough
responses are copied as is and carry the upstream id (see
[translation.md](translation.md)).

## Routes

| Route | Description |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions, to any provider. Tool calls are rejected. |
| `POST /v1/messages` | Anthropic Messages, to any provider. Tool calls are rejected. |
| `POST /v1/embeddings` | OpenAI Embeddings, to `openai`-type providers only. |
| `GET /v1/models` | The aliases as an OpenAI-style `list`, sorted. |
| `GET /health` | `{"status":"ok"}`, no auth. |

`POST /v1/embeddings` resolves `model` the same way and sends the body to
`<base_url>/embeddings` with only `model` rewritten; the response is copied as
is. The `gemini` preset serves it through Google AI Studio's
OpenAI-compatible API. An alias or `provider/model` that resolves to an
`anthropic`-type provider gets a 400, since Anthropic has no embeddings API.

Any other route or method gets a 404. Request bodies are capped at 32 MiB.
Each request, unknown routes included, writes one `log/slog` text line to stdout with method, path, status, duration, model, provider, upstream
model, stream flag and any error. Prompts and keys are never logged.
