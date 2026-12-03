package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// coreLoad writes yml to a temp config file and loads it.
func coreLoad(t *testing.T, yml string) (*config, error) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.yml")
	if err := os.WriteFile(path, []byte(yml), 0o600); err != nil {
		t.Fatal(err)
	}
	return loadConfig(path)
}

func coreMustLoad(t *testing.T, yml string) *config {
	t.Helper()
	cfg, err := coreLoad(t, yml)
	if err != nil {
		t.Fatalf("loadConfig: %v", err)
	}
	return cfg
}

func coreWantErr(t *testing.T, yml, want string) {
	t.Helper()
	_, err := coreLoad(t, yml)
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("err = %v, want it to contain %q", err, want)
	}
}

func TestConfigPresetFillsAndOverrideWins(t *testing.T) {
	cfg := coreMustLoad(t, `
client_keys: [k]
providers:
  openrouter:
    api_key: secret
  anthropic:
    base_url: https://proxy.example.com/v1/
`)
	or := cfg.Providers["openrouter"]
	if or.Type != formatOpenAI || or.BaseURL != "https://openrouter.ai/api/v1" || or.APIKey != "secret" {
		t.Errorf("openrouter = %+v", *or)
	}
	an := cfg.Providers["anthropic"]
	if an.Type != formatAnthropic || an.BaseURL != "https://proxy.example.com/v1" {
		t.Errorf("anthropic = %+v", *an)
	}
	if cfg.Listen != defaultListen {
		t.Errorf("listen = %q, want %q", cfg.Listen, defaultListen)
	}
}

func TestConfigPresetWithoutValue(t *testing.T) {
	cfg := coreMustLoad(t, `
client_keys: [k]
providers:
  groq:
`)
	g := cfg.Providers["groq"]
	if g == nil || g.Type != formatOpenAI || g.BaseURL != "https://api.groq.com/openai/v1" {
		t.Fatalf("groq = %+v", g)
	}
}

func TestConfigCustomProvider(t *testing.T) {
	cfg := coreMustLoad(t, `
listen: "127.0.0.1:9000"
client_keys: [k]
providers:
  local:
    type: openai
    base_url: http://ollama:11434/v1/
`)
	p := cfg.Providers["local"]
	if p.Type != formatOpenAI || p.BaseURL != "http://ollama:11434/v1" || p.APIKey != "" {
		t.Errorf("local = %+v", *p)
	}
	if cfg.Listen != "127.0.0.1:9000" {
		t.Errorf("listen = %q", cfg.Listen)
	}
}

func TestConfigErrors(t *testing.T) {
	tests := []struct {
		name, yml, want string
	}{
		{"custom without type", `
client_keys: [k]
providers:
  local:
    base_url: http://x/v1
`, "type must be"},
		{"unknown type", `
client_keys: [k]
providers:
  local:
    type: gemini
    base_url: http://x/v1
`, "type must be"},
		{"custom without base_url", `
client_keys: [k]
providers:
  local:
    type: openai
`, "base_url"},
		{"base_url not http", `
client_keys: [k]
providers:
  local:
    type: openai
    base_url: ftp://x
`, "base_url"},
		{"slash in provider name", `
client_keys: [k]
providers:
  a/b:
    type: openai
    base_url: http://x/v1
`, "must not contain /"},
		{"empty client_keys", `
client_keys: []
providers:
  groq:
`, "client_keys"},
		{"missing client_keys", `
providers:
  groq:
`, "client_keys"},
		{"empty client key", `
client_keys: [""]
providers:
  groq:
`, "client_keys[0] is empty"},
		{"no providers", `
client_keys: [k]
`, "providers"},
		{"alias to unknown provider", `
client_keys: [k]
providers:
  groq:
models:
  fast: nope/model
`, "models.fast"},
		{"alias without model", `
client_keys: [k]
providers:
  groq:
models:
  fast: groq/
`, "models.fast"},
		{"unknown key", `
client_keys: [k]
providers:
  groq:
    api_kee: x
`, "api_kee"},
		{"empty file", ``, "empty"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) { coreWantErr(t, tt.yml, tt.want) })
	}
}

func TestConfigEnvExpansion(t *testing.T) {
	t.Setenv("MTLLM_TEST_KEY", "client-secret")
	t.Setenv("MTLLM_TEST_API", "api-secret")
	t.Setenv("MTLLM_TEST_HOST", "ollama")
	cfg := coreMustLoad(t, `
client_keys: ["${MTLLM_TEST_KEY}"]
providers:
  local:
    type: openai
    base_url: http://${MTLLM_TEST_HOST}:11434/v1
    api_key: $MTLLM_TEST_API
`)
	if cfg.ClientKeys[0] != "client-secret" {
		t.Errorf("client key not expanded")
	}
	p := cfg.Providers["local"]
	if p.BaseURL != "http://ollama:11434/v1" || p.APIKey != "api-secret" {
		t.Errorf("provider not expanded: base_url=%q", p.BaseURL)
	}
}

func TestConfigEnvUnsetNamesVariable(t *testing.T) {
	t.Setenv("MTLLM_TEST_SET", "visible-value")
	t.Setenv("MTLLM_TEST_EMPTY", "")
	_, err := coreLoad(t, `
client_keys: ["${MTLLM_TEST_SET}", "${MTLLM_TEST_EMPTY}"]
providers:
  groq:
    api_key: ${MTLLM_TEST_UNSET_VAR}
`)
	if err == nil {
		t.Fatal("want error")
	}
	msg := err.Error()
	for _, name := range []string{"MTLLM_TEST_EMPTY", "MTLLM_TEST_UNSET_VAR"} {
		if !strings.Contains(msg, name) {
			t.Errorf("error %q does not name %s", msg, name)
		}
	}
	if strings.Contains(msg, "visible-value") {
		t.Errorf("error leaks a value: %q", msg)
	}
}

func TestConfigResolve(t *testing.T) {
	cfg := coreMustLoad(t, `
client_keys: [k]
providers:
  openrouter:
  groq:
models:
  sonnet: openrouter/anthropic/claude-sonnet-4.5
`)
	tests := []struct {
		model, name, upstream string
		ok                    bool
	}{
		{"sonnet", "openrouter", "anthropic/claude-sonnet-4.5", true},
		{"groq/llama-3.3-70b-versatile", "groq", "llama-3.3-70b-versatile", true},
		{"openrouter/meta/llama/x", "openrouter", "meta/llama/x", true},
		{"nope/model", "", "", false},
		{"noslash", "", "", false},
		{"groq/", "", "", false},
	}
	for _, tt := range tests {
		name, p, upstream, err := cfg.resolve(tt.model)
		if !tt.ok {
			if err == nil || !strings.Contains(err.Error(), "unknown model: "+tt.model) {
				t.Errorf("resolve(%q) err = %v, want unknown model", tt.model, err)
			}
			continue
		}
		if err != nil || name != tt.name || upstream != tt.upstream || p != cfg.Providers[tt.name] {
			t.Errorf("resolve(%q) = %q, %q, %v", tt.model, name, upstream, err)
		}
	}
}
