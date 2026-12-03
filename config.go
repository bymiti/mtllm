package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"go.yaml.in/yaml/v3"
)

// apiFormat is a wire format: the inbound route's format or a provider's type.
type apiFormat string

const (
	formatOpenAI    apiFormat = "openai"
	formatAnthropic apiFormat = "anthropic"
)

// defaultListen is the listen address when the config sets none.
const defaultListen = ":8080"

type provider struct {
	Type    apiFormat `yaml:"type"`
	BaseURL string    `yaml:"base_url"`
	APIKey  string    `yaml:"api_key"`
}

type config struct {
	Listen     string               `yaml:"listen"`
	ClientKeys []string             `yaml:"client_keys"`
	Providers  map[string]*provider `yaml:"providers"`
	Models     map[string]string    `yaml:"models"`
}

// presets fill in type and base_url for providers named after them.
// Each base_url includes the API version path.
var presets = map[string]provider{
	"openai":       {Type: formatOpenAI, BaseURL: "https://api.openai.com/v1"},
	"anthropic":    {Type: formatAnthropic, BaseURL: "https://api.anthropic.com/v1"},
	"openrouter":   {Type: formatOpenAI, BaseURL: "https://openrouter.ai/api/v1"},
	"gemini":       {Type: formatOpenAI, BaseURL: "https://generativelanguage.googleapis.com/v1beta/openai"},
	"opencode-zen": {Type: formatOpenAI, BaseURL: "https://opencode.ai/inference/openai/v1"},
	"opencode-go":  {Type: formatOpenAI, BaseURL: "https://opencode.ai/inference/go/openai/v1"},
	"zai":          {Type: formatOpenAI, BaseURL: "https://api.z.ai/api/paas/v4"},
	"zai-coding":   {Type: formatOpenAI, BaseURL: "https://api.z.ai/api/coding/paas/v4"},
}

// loadConfig reads, expands and validates the config file at path.
func loadConfig(path string) (*config, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()

	var cfg config
	dec := yaml.NewDecoder(f)
	dec.KnownFields(true)
	if err := dec.Decode(&cfg); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, fmt.Errorf("%s: config is empty", path)
		}
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := cfg.expandEnv(); err != nil {
		return nil, err
	}
	if cfg.Listen == "" {
		cfg.Listen = defaultListen
	}
	for name, p := range cfg.Providers {
		if p == nil {
			p = &provider{}
			cfg.Providers[name] = p
		}
		if preset, ok := presets[name]; ok {
			if p.Type == "" {
				p.Type = preset.Type
			}
			if p.BaseURL == "" {
				p.BaseURL = preset.BaseURL
			}
		}
		p.BaseURL = strings.TrimRight(p.BaseURL, "/")
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &cfg, nil
}

// expandEnv replaces ${VAR} in listen, client_keys and each provider's
// base_url and api_key. An unset or empty variable is an error that names
// the variable, never a value.
func (c *config) expandEnv() error {
	var missing []string
	expand := func(s string) string {
		return os.Expand(s, func(name string) string {
			v := os.Getenv(name)
			if v == "" && !slices.Contains(missing, name) {
				missing = append(missing, name)
			}
			return v
		})
	}
	c.Listen = expand(c.Listen)
	for i, k := range c.ClientKeys {
		c.ClientKeys[i] = expand(k)
	}
	for _, p := range c.Providers {
		if p == nil {
			continue
		}
		p.BaseURL = expand(p.BaseURL)
		p.APIKey = expand(p.APIKey)
	}
	if len(missing) > 0 {
		return fmt.Errorf("environment variable not set or empty: %s", strings.Join(missing, ", "))
	}
	return nil
}

func (c *config) validate() error {
	if len(c.ClientKeys) == 0 {
		return errors.New("client_keys: at least one key is required")
	}
	for i, k := range c.ClientKeys {
		if k == "" {
			return fmt.Errorf("client_keys[%d] is empty", i)
		}
	}
	if len(c.Providers) == 0 {
		return errors.New("providers: at least one provider is required")
	}
	for name, p := range c.Providers {
		if strings.Contains(name, "/") {
			return fmt.Errorf("provider %q: name must not contain /", name)
		}
		if p.Type != formatOpenAI && p.Type != formatAnthropic {
			return fmt.Errorf("provider %q: type must be openai or anthropic", name)
		}
		if !strings.HasPrefix(p.BaseURL, "http://") && !strings.HasPrefix(p.BaseURL, "https://") {
			return fmt.Errorf("provider %q: base_url must start with http:// or https://", name)
		}
	}
	for alias, target := range c.Models {
		name, model, ok := strings.Cut(target, "/")
		if !ok || model == "" || c.Providers[name] == nil {
			return fmt.Errorf("models.%s: target %q must be <provider>/<model> with a configured provider", alias, target)
		}
	}
	return nil
}

// resolve maps a client model (an alias or provider/model) to its provider
// name, provider and upstream model id.
func (c *config) resolve(model string) (name string, p *provider, upstreamModel string, err error) {
	target := model
	if t, ok := c.Models[model]; ok {
		target = t
	}
	name, upstreamModel, ok := strings.Cut(target, "/")
	p = c.Providers[name]
	if !ok || upstreamModel == "" || p == nil {
		return "", nil, "", fmt.Errorf("unknown model: %s", model)
	}
	return name, p, upstreamModel, nil
}
