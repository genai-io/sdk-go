// Package chat implements the OpenAI Chat Completions protocol.
//
//	import _ "github.com/genai-io/sdk-go/pkg/ai/driver/openai/chat"
//
// # Where things live
//
//	chat.go     construction, Stream and Models
//	request.go  an ai.Request translated into Chat wire params
//	errors.go   this protocol's failures classified into ai.Error kinds
package chat

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"iter"
	"slices"

	"github.com/genai-io/sdk-go/pkg/ai"
	eventstream "github.com/genai-io/sdk-go/pkg/ai/driver/internal/sse"
	"github.com/genai-io/sdk-go/pkg/ai/driver/openai/internal/oai"
)

const name = string(ai.APIOpenAIChat)

func init() { ai.RegisterAPI(ai.APIOpenAIChat, New) }

type driver struct {
	client *oai.Client
	model  ai.Model
	compat ai.OpenAIChatCompat
}

// New builds a driver from a Config. Registered as the factory for
// ai.APIOpenAIChat.
func New(cfg ai.Config) (ai.Driver, error) {
	return &driver{
		client: oai.NewClient(cfg),
		model:  cfg.Model,
		compat: ai.CompatOf[ai.OpenAIChatCompat](cfg.Model),
	}, nil
}

// Name identifies the driver.
func (d *driver) Name() string { return name }

// Stream runs one Chat Completions call.
func (d *driver) Stream(ctx context.Context, req *ai.Request) iter.Seq2[ai.Delta, error] {
	return func(yield func(ai.Delta, error) bool) {
		body := d.buildParams(req)
		body["stream"] = true

		res, err := d.client.PostStream(ctx, "chat/completions", body)
		if err != nil {
			yield(ai.Delta{}, fail.WrapStream(err))
			return
		}
		defer func() { _ = res.Body.Close() }()

		calls := toolCallSet{byIndex: make(map[int64]*ai.ToolCall)}
		refused := false
		complete := false
		hasOutput := false
		done := false
		var reasoningOpaque string

		flush := func() bool {
			if reasoningOpaque != "" {
				if !yield(ai.Delta{Block: ai.ReasoningBlock(ai.ReasoningItem{
					API:              ai.APIOpenAIChat,
					Model:            d.model.ID,
					EncryptedContent: reasoningOpaque,
				})}, nil) {
					return false
				}
			}
			for _, call := range calls.inOrder {
				if !yield(ai.Delta{Block: ai.ToolCallBlock(*call)}, nil) {
					return false
				}
			}
			return true
		}

		for ev, err := range eventstream.Events(res.Body) {
			if err != nil {
				if flush() {
					yield(ai.Delta{}, fail.WrapStream(err))
				}
				return
			}
			data := bytes.TrimSpace(ev.Data)
			if len(data) == 0 {
				continue
			}
			if bytes.Equal(data, []byte("[DONE]")) {
				done = true
				continue
			}

			var chunk chatChunk
			if err := json.Unmarshal(data, &chunk); err != nil {
				if flush() {
					yield(ai.Delta{}, fail.WrapStream(err))
				}
				return
			}

			for _, choice := range chunk.Choices {
				if opaque := decodeJSONString(choice.Delta.ReasoningOpaque); opaque != "" {
					reasoningOpaque = opaque
				}
				if text := reasoningText(choice.Delta.ReasoningContent, choice.Delta.ReasoningText, choice.Delta.Reasoning); text != "" {
					if !yield(ai.Delta{Block: ai.ThinkingBlock(text, "")}, nil) {
						return
					}
				}
				if choice.Delta.Content != "" {
					hasOutput = true
					if !yield(ai.Delta{Block: ai.TextBlock(choice.Delta.Content)}, nil) {
						return
					}
				}
				if choice.Delta.Refusal != "" {
					refused = true
					hasOutput = true
					if !yield(ai.Delta{Block: ai.TextBlock(choice.Delta.Refusal), StopReason: ai.StopRefusal}, nil) {
						return
					}
				}
				var out ai.Delta
				complete = complete || choice.FinishReason != ""
				if choice.FinishReason != "" {
					out.StopReason = mapFinishReason(choice.FinishReason)
					if refused {
						out.StopReason = ai.StopRefusal
					}
				}
				out.Model, out.ID = chunk.Model, chunk.ID

				for _, tc := range choice.Delta.ToolCalls {
					if tc.ID != "" || tc.Function.Name != "" || tc.Function.Arguments != "" {
						hasOutput = true
					}
					sig := toolCallThoughtSignature(tc.ExtraContent)
					if progress := calls.add(tc.Index, tc.ID, tc.Function.Name, tc.Function.Arguments, sig); progress != nil {
						if !yield(ai.Delta{Progress: progress}, nil) {
							return
						}
					}
				}

				if out.StopReason != "" || out.Model != "" || out.ID != "" {
					if !yield(out, nil) {
						return
					}
				}
			}

			if chunk.Usage.PromptTokens > 0 || chunk.Usage.CompletionTokens > 0 {
				fresh, cached := ai.SplitPromptTokens(
					chunk.Usage.PromptTokens,
					chunk.Usage.PromptTokensDetails.CachedTokens,
				)
				if !yield(ai.Delta{Usage: &ai.Usage{
					Input:     fresh,
					Output:    chunk.Usage.CompletionTokens,
					Reasoning: chunk.Usage.CompletionTokensDetails.ReasoningTokens,
					CacheRead: cached,
				}}, nil) {
					return
				}
			}
		}

		if !complete && (!done || !hasOutput) {
			if flush() {
				yield(ai.Delta{}, fail.WrapStream(io.ErrUnexpectedEOF))
			}
			return
		}
		flush()
	}
}

type chatChunk struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Delta        struct {
			Content          string          `json:"content"`
			Refusal          string          `json:"refusal"`
			ReasoningContent json.RawMessage `json:"reasoning_content"`
			ReasoningText    json.RawMessage `json:"reasoning_text"`
			ReasoningOpaque  json.RawMessage `json:"reasoning_opaque"`
			Reasoning        json.RawMessage `json:"reasoning"`
			ToolCalls        []struct {
				Index        int64           `json:"index"`
				ID           string          `json:"id"`
				ExtraContent json.RawMessage `json:"extra_content"`
				Function     struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
	} `json:"choices"`
	Usage struct {
		PromptTokens        int `json:"prompt_tokens"`
		CompletionTokens    int `json:"completion_tokens"`
		PromptTokensDetails struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
		CompletionTokensDetails struct {
			ReasoningTokens int `json:"reasoning_tokens"`
		} `json:"completion_tokens_details"`
	} `json:"usage"`
}

type toolCallSet struct {
	inOrder []*ai.ToolCall
	byIndex map[int64]*ai.ToolCall
}

func (s *toolCallSet) add(index int64, id, name, args string, sig []byte) *ai.Progress {
	call := s.byIndex[index]
	if known := s.byID(id); known != nil {
		call = known
	} else if call == nil || (id != "" && call.ID != "" && call.ID != id) {
		call = &ai.ToolCall{}
		s.inOrder = append(s.inOrder, call)
	}
	s.byIndex[index] = call

	if id != "" {
		call.ID = id
	}
	if name != "" {
		call.Name = name
	}
	if len(sig) > 0 {
		call.Signature = slices.Clone(sig)
	}
	if args == "" || (args == call.Input && json.Valid([]byte(args))) {
		return nil
	}
	call.Input += args
	return &ai.Progress{ToolCallID: call.ID, ToolName: call.Name, InputBytes: len(call.Input)}
}

func (s *toolCallSet) byID(id string) *ai.ToolCall {
	if id == "" {
		return nil
	}
	for _, call := range s.inOrder {
		if call.ID == id {
			return call
		}
	}
	return nil
}

// Models lists what the endpoint serves.
func (d *driver) Models(ctx context.Context) ([]ai.Model, error) {
	var page struct {
		Data []struct {
			ID                 string   `json:"id"`
			ContextLength      int      `json:"context_length"`
			MaxInputTokens     int      `json:"max_input_tokens"`
			SupportedEndpoints []string `json:"supported_endpoints"`
		} `json:"data"`
	}
	if err := d.client.GetJSON(ctx, "models", nil, &page); err != nil {
		return nil, fail.Wrap(err)
	}
	out := make([]ai.Model, 0, len(page.Data))
	for _, m := range page.Data {
		model := ai.Model{ID: m.ID, Name: m.ID, API: ai.APIOpenAIChat, Vendor: d.model.Vendor}
		switch {
		case m.ContextLength > 0:
			model.ContextWindow = m.ContextLength
		case m.MaxInputTokens > 0:
			model.ContextWindow = m.MaxInputTokens
		}
		if responsesOnly(m.SupportedEndpoints) {
			model.API = ai.APIOpenAIResponses
			model.Compat = ai.OpenAIResponsesCompat{NoMaxOutputTokens: true}
		}
		out = append(out, model)
	}
	return out, nil
}

func responsesOnly(endpoints []string) bool {
	return slices.Contains(endpoints, "/responses") && !slices.Contains(endpoints, "/chat/completions")
}

func reasoningText(fields ...json.RawMessage) string {
	for _, raw := range fields {
		if s := decodeJSONString(raw); s != "" {
			return s
		}
	}
	return ""
}

func decodeJSONString(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var text string
	if json.Unmarshal(raw, &text) != nil {
		return ""
	}
	return text
}

func toolCallThoughtSignature(raw json.RawMessage) []byte {
	if len(raw) == 0 {
		return nil
	}
	var extra struct {
		Google struct {
			ThoughtSignature []byte `json:"thought_signature"`
		} `json:"google"`
	}
	if json.Unmarshal(raw, &extra) != nil || len(extra.Google.ThoughtSignature) == 0 {
		return nil
	}
	return extra.Google.ThoughtSignature
}

func mapFinishReason(reason string) ai.StopReason {
	switch reason {
	case "stop":
		return ai.StopEndTurn
	case "tool_calls", "function_call":
		return ai.StopToolUse
	case "length":
		return ai.StopMaxTokens
	case "content_filter":
		return ai.StopRefusal
	default:
		return ai.StopReason(reason)
	}
}

var (
	_ ai.Driver      = (*driver)(nil)
	_ ai.ModelLister = (*driver)(nil)
)
