# mtllm

The name reads as "empty LLM": `mt` is the author's initials, and it also
sounds like "empty".

mtllm is a tiny LLM proxy in Go, a much lighter take on LiteLLM. It serves
both the OpenAI Chat Completions API (`/v1/chat/completions`) and the
Anthropic Messages API (`/v1/messages`), and routes each request to an
OpenAI-compatible or Anthropic provider named in one `config.yml`. It also
passes OpenAI Embeddings (`/v1/embeddings`) through to OpenAI-compatible
providers. When the client's format and the provider's differ, it translates
requests, responses and streams, tool use included; when they match, it passes
the body through with only the model rewritten. It is one static binary with
no database, UI, retries or fallbacks.

## Quick start

Write a `config.yml` (full reference in [docs/configuration.md](docs/configuration.md)):

```yaml
client_keys:
  - ${MTLLM_CLIENT_KEY}

providers:
  openrouter:
    api_key: ${OPENROUTER_API_KEY}

models:
  sonnet: openrouter/anthropic/claude-sonnet-4.5
```

Run it with Docker:

```sh
docker build -t mtllm .
docker run --rm -p 8080:8080 \
  -v "$PWD/config.yml:/app/config.yml:ro" \
  -e MTLLM_CLIENT_KEY -e OPENROUTER_API_KEY \
  mtllm
```

Or with Go (1.27 or newer):

```sh
go run . -config config.yml
```

Check it:

```sh
curl -s localhost:8080/health
curl -s localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $MTLLM_CLIENT_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"sonnet","messages":[{"role":"user","content":"Hi"}]}'
```

## Claude Code

Point Claude Code at mtllm and pick an alias (or a `provider/model`):

```sh
export ANTHROPIC_BASE_URL=https://mtllm.example.com
export ANTHROPIC_AUTH_TOKEN="$MTLLM_CLIENT_KEY"
export ANTHROPIC_MODEL=sonnet
export ANTHROPIC_DEFAULT_HAIKU_MODEL=sonnet
claude
```

Naming aliases after Claude model ids (as in
[config.example.yml](config.example.yml)) also works without setting the
model variables.

## Docs

- [Configuration](docs/configuration.md): `config.yml`, presets, aliases, auth
- [Translation](docs/translation.md): what maps between OpenAI and Anthropic
- [Known issues](docs/known-issues.md)

## License

[Apache-2.0](LICENSE)
