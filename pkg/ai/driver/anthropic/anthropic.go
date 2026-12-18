// Package anthropic implements the Anthropic Messages protocol.
//
//	import _ "github.com/genai-io/sdk-go/pkg/ai/driver/anthropic"
//
// # Where things live
//
//	anthropic.go  construction, HTTP transport, Stream, Models and CountTokens
//	request.go    an ai.Request translated into Messages wire params
//	errors.go     this protocol's failures classified into ai.Error kinds
//	vertex/       the same protocol served through Google Cloud Vertex AI,
//	              kept a separate package so its cloud auth stack is opt-in
package anthropic

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"io"
	"iter"
	"net/http"
	"net/url"
	"strings"

	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/driver/internal/errs"
	eventstream "github.com/genai-io/sdk-go/pkg/ai/driver/internal/sse"
)

const (
	// defaultMaxTokens is what the protocol requires when the caller omits it.
	defaultMaxTokens = 8192
	defaultBaseURL   = "https://api.anthropic.com"
	anthropicVersion = "2023-06-01"
)

func init() { ai.RegisterAPI(ai.APIAnthropicMessages, New) }

// DeploymentOption configures deployment-level defaults for NewDeployment.
type DeploymentOption func(*deploymentConfig)

type deploymentConfig struct {
	defaultBaseURL string
}

// WithDefaultBaseURL supplies the host used when Config.Model.BaseURL is empty.
func WithDefaultBaseURL(rawURL string) DeploymentOption {
	return func(c *deploymentConfig) {
		c.defaultBaseURL = rawURL
	}
}

// driver talks to one Anthropic-protocol endpoint.
type driver struct {
	client  *http.Client
	baseURL string
	apiKey  string
	model   ai.Model
	compat  ai.AnthropicCompat
	api     ai.API
	fail    errs.Classifier
}

// New builds a driver from a Config. It is registered as the factory for
// ai.APIAnthropicMessages, so ai.New reaches it without an explicit call.
func New(cfg ai.Config) (ai.Driver, error) {
	return NewDeployment(cfg, ai.APIAnthropicMessages)
}

// NewDeployment builds a driver for a deployment that reaches this protocol
// some other way (such as Vertex AI). Config.Model.BaseURL always wins over
// any default base URL provided via opts.
func NewDeployment(cfg ai.Config, api ai.API, opts ...DeploymentOption) (ai.Driver, error) {
	dc := deploymentConfig{defaultBaseURL: defaultBaseURL}
	for _, opt := range opts {
		if opt != nil {
			opt(&dc)
		}
	}
	base := strings.TrimRight(cmp.Or(cfg.Model.BaseURL, dc.defaultBaseURL, defaultBaseURL), "/")

	return &driver{
		client:  cmp.Or(cfg.HTTPClient, http.DefaultClient),
		baseURL: base,
		apiKey:  cfg.APIKey,
		model:   cfg.Model,
		compat:  ai.CompatOf[ai.AnthropicCompat](cfg.Model),
		api:     api,
		fail:    errs.For(string(api), details),
	}, nil
}

// Name identifies the driver: the protocol it speaks, from the deployment it
// speaks it to.
func (d *driver) Name() string { return string(d.api) }

func (d *driver) post(ctx context.Context, path string, body any, accept string) (*http.Response, error) {
	raw, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, d.baseURL+"/"+path, bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	return d.do(req, accept)
}

func (d *driver) get(ctx context.Context, path string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, d.baseURL+"/"+path, nil)
	if err != nil {
		return nil, err
	}
	return d.do(req, "application/json")
}

func (d *driver) do(req *http.Request, accept string) (*http.Response, error) {
	req.Header.Set("anthropic-version", anthropicVersion)
	if accept != "" {
		req.Header.Set("Accept", accept)
	}
	if d.apiKey != "" {
		if d.compat.BearerAuth {
			req.Header.Set("Authorization", "Bearer "+d.apiKey)
		} else {
			req.Header.Set("x-api-key", d.apiKey)
		}
	}
	for k, v := range d.model.Headers {
		req.Header.Set(k, v)
	}
	res, err := d.client.Do(req)
	if err != nil {
		return nil, err
	}
	if res.StatusCode >= 400 {
		defer func() { _ = res.Body.Close() }()
		return nil, readAPIError(res)
	}
	return res, nil
}

// Stream runs one Messages call.
func (d *driver) Stream(ctx context.Context, req *ai.Request) iter.Seq2[ai.Delta, error] {
	return func(yield func(ai.Delta, error) bool) {
		params, err := d.buildParams(req)
		if err != nil {
			yield(ai.Delta{}, err)
			return
		}
		params.Stream = true

		res, err := d.post(ctx, "v1/messages", params, "text/event-stream")
		if err != nil {
			yield(ai.Delta{}, d.fail.WrapStream(err))
			return
		}
		defer func() { _ = res.Body.Close() }()

		tools := map[int64]*toolBlock{}
		complete := false

		for ev, err := range eventstream.Events(res.Body) {
			if err != nil {
				yield(ai.Delta{}, d.fail.WrapStream(err))
				return
			}
			var event streamEvent
			if err := json.Unmarshal(ev.Data, &event); err != nil {
				yield(ai.Delta{}, d.fail.WrapStream(err))
				return
			}
			eventType := cmp.Or(event.Type, ev.Type)

			switch eventType {
			case "message_start":
				if !yield(ai.Delta{
					Model: event.Message.Model,
					ID:    event.Message.ID,
					Usage: &ai.Usage{
						Input:          event.Message.Usage.InputTokens,
						CacheWrite:     event.Message.Usage.CacheCreationInputTokens,
						CacheWriteLong: event.Message.Usage.CacheCreation.Ephemeral1hInputTokens,
						CacheRead:      event.Message.Usage.CacheReadInputTokens,
					},
				}, nil) {
					return
				}

			case "content_block_start":
				switch event.ContentBlock.Type {
				case "tool_use":
					tools[event.Index] = &toolBlock{id: event.ContentBlock.ID, name: event.ContentBlock.Name}
				case "redacted_thinking":
					if !yield(ai.Delta{Block: ai.ReasoningBlock(ai.ReasoningItem{
						API:              d.api,
						EncryptedContent: event.ContentBlock.Data,
					})}, nil) {
						return
					}
				}

			case "content_block_delta":
				var out ai.Delta
				switch event.Delta.Type {
				case "text_delta":
					out.Block = ai.TextBlock(event.Delta.Text)
				case "thinking_delta":
					out.Block = ai.ThinkingBlock(event.Delta.Thinking, "")
				case "signature_delta":
					out.Block = ai.ThinkingBlock("", event.Delta.Signature)
				case "input_json_delta":
					if tool := tools[event.Index]; tool != nil && event.Delta.PartialJSON != "" {
						tool.input.WriteString(event.Delta.PartialJSON)
						if !yield(ai.Delta{Progress: &ai.Progress{ToolCallID: tool.id, ToolName: tool.name, InputBytes: tool.input.Len()}}, nil) {
							return
						}
					}
					continue
				default:
					continue
				}
				if !yield(out, nil) {
					return
				}

			case "content_block_stop":
				tool := tools[event.Index]
				delete(tools, event.Index)
				if tool == nil || tool.id == "" || tool.name == "" {
					if !yield(ai.Delta{EndBlock: true}, nil) {
						return
					}
					continue
				}
				call := ai.ToolCall{ID: tool.id, Name: tool.name, Input: tool.input.String()}
				if !yield(ai.Delta{Block: ai.ToolCallBlock(call)}, nil) {
					return
				}

			case "message_delta":
				complete = complete || event.Delta.StopReason != ""
				if !yield(ai.Delta{
					StopReason: mapStopReason(event.Delta.StopReason),
					Usage: &ai.Usage{
						Input:      event.Usage.InputTokens,
						Output:     event.Usage.OutputTokens,
						CacheWrite: event.Usage.CacheCreationInputTokens,
						CacheRead:  event.Usage.CacheReadInputTokens,
					},
				}, nil) {
					return
				}

			case "message_stop":
				complete = true

			case "error":
				msg := strings.TrimSpace(event.Error.Message)
				if msg == "" {
					msg = strings.TrimSpace(string(ev.Data))
				}
				yield(ai.Delta{}, d.fail.WrapStream(&statusError{errs.Details{
					Code:    event.Error.Type,
					Message: msg,
				}}))
				return
			}
		}

		if !complete {
			yield(ai.Delta{}, d.fail.WrapStream(io.ErrUnexpectedEOF))
		}
	}
}

type streamEvent struct {
	Type    string `json:"type"`
	Index   int64  `json:"index"`
	Message struct {
		ID    string `json:"id"`
		Model string `json:"model"`
		Usage struct {
			InputTokens              int `json:"input_tokens"`
			CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
			CacheReadInputTokens     int `json:"cache_read_input_tokens"`
			CacheCreation            struct {
				Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens"`
			} `json:"cache_creation"`
		} `json:"usage"`
	} `json:"message"`
	ContentBlock struct {
		Type string `json:"type"`
		ID   string `json:"id"`
		Name string `json:"name"`
		Data string `json:"data"`
	} `json:"content_block"`
	Delta struct {
		Type        string `json:"type"`
		Text        string `json:"text"`
		Thinking    string `json:"thinking"`
		Signature   string `json:"signature"`
		PartialJSON string `json:"partial_json"`
		StopReason  string `json:"stop_reason"`
	} `json:"delta"`
	Usage struct {
		InputTokens              int `json:"input_tokens"`
		OutputTokens             int `json:"output_tokens"`
		CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
		CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	} `json:"usage"`
	Error struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

type toolBlock struct {
	id, name string
	input    strings.Builder
}

func mapStopReason(reason string) ai.StopReason {
	switch reason {
	case "end_turn":
		return ai.StopEndTurn
	case "tool_use":
		return ai.StopToolUse
	case "max_tokens":
		return ai.StopMaxTokens
	case "stop_sequence":
		return ai.StopSequence
	case "refusal":
		return ai.StopRefusal
	default:
		return ai.StopReason(reason)
	}
}

// CountTokens asks the endpoint how large a prompt is, without generating from it.
func (d *driver) CountTokens(ctx context.Context, req *ai.Request) (int, error) {
	params, err := d.buildParams(req)
	if err != nil {
		return 0, err
	}
	count := countTokensRequest{
		Model:    params.Model,
		Messages: params.Messages,
		System:   params.System,
		Tools:    params.Tools,
		Thinking: params.Thinking,
	}
	res, err := d.post(ctx, "v1/messages/count_tokens", count, "application/json")
	if err != nil {
		return 0, d.fail.Wrap(err)
	}
	defer func() { _ = res.Body.Close() }()

	var out struct {
		InputTokens int `json:"input_tokens"`
	}
	if err := json.NewDecoder(res.Body).Decode(&out); err != nil {
		return 0, d.fail.Wrap(err)
	}
	return out.InputTokens, nil
}

// Models lists the models the endpoint serves.
func (d *driver) Models(ctx context.Context) ([]ai.Model, error) {
	var out []ai.Model
	afterID := ""
	for {
		path := "v1/models"
		if afterID != "" {
			path += "?after_id=" + url.QueryEscape(afterID)
		}
		res, err := d.get(ctx, path)
		if err != nil {
			return nil, d.fail.Wrap(err)
		}
		var page struct {
			Data []struct {
				ID          string `json:"id"`
				DisplayName string `json:"display_name"`
			} `json:"data"`
			HasMore bool   `json:"has_more"`
			LastID  string `json:"last_id"`
		}
		err = json.NewDecoder(res.Body).Decode(&page)
		_ = res.Body.Close()
		if err != nil {
			return nil, d.fail.Wrap(err)
		}
		for _, m := range page.Data {
			out = append(out, ai.Model{
				ID:     m.ID,
				Name:   cmp.Or(m.DisplayName, m.ID),
				API:    d.api,
				Vendor: d.model.Vendor,
			})
		}
		if !page.HasMore || page.LastID == "" || page.LastID == afterID {
			break
		}
		afterID = page.LastID
	}
	return out, nil
}

var (
	_ ai.Driver       = (*driver)(nil)
	_ ai.ModelLister  = (*driver)(nil)
	_ ai.TokenCounter = (*driver)(nil)
)
