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
	"math"
	"slices"
	"strconv"
	"strings"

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
		var reasoningDetails reasoningDetailSet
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
			if encoded := reasoningDetails.marshal(); encoded != "" {
				if !yield(ai.Delta{Block: ai.ReasoningBlock(ai.ReasoningItem{
					API:              ai.APIOpenAIChat,
					Model:            d.model.ID,
					ID:               ai.ReasoningDetailsID,
					EncryptedContent: encoded,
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
				detailText := reasoningDetails.add(choice.Delta.ReasoningDetails)
				text := reasoningText(choice.Delta.ReasoningContent, choice.Delta.ReasoningText, choice.Delta.Reasoning)
				if text == "" {
					text = detailText
				}
				if text != "" {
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
			Content          string            `json:"content"`
			Refusal          string            `json:"refusal"`
			ReasoningContent json.RawMessage   `json:"reasoning_content"`
			ReasoningText    json.RawMessage   `json:"reasoning_text"`
			ReasoningOpaque  json.RawMessage   `json:"reasoning_opaque"`
			Reasoning        json.RawMessage   `json:"reasoning"`
			ReasoningDetails []json.RawMessage `json:"reasoning_details"`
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
		Data []listedModel `json:"data"`
	}
	if err := d.client.GetJSON(ctx, "models", nil, &page); err != nil {
		return nil, fail.Wrap(err)
	}
	out := make([]ai.Model, 0, len(page.Data))
	for _, m := range page.Data {
		if m.Architecture != nil && len(m.Architecture.OutputModalities) > 0 &&
			!containsFold(m.Architecture.OutputModalities, "text") {
			continue
		}
		name := strings.TrimSpace(m.Name)
		if name == "" {
			name = m.ID
		}
		model := ai.Model{
			ID:          m.ID,
			Name:        name,
			Description: strings.TrimSpace(m.Description),
			API:         ai.APIOpenAIChat,
			Vendor:      d.model.Vendor,
		}
		switch {
		case m.ContextLength > 0:
			model.ContextWindow = m.ContextLength
		case m.MaxInputTokens > 0:
			model.ContextWindow = m.MaxInputTokens
		case m.TopProvider != nil && m.TopProvider.ContextLength > 0:
			model.ContextWindow = m.TopProvider.ContextLength
		}
		if m.TopProvider != nil && m.TopProvider.MaxCompletionTokens > 0 {
			model.MaxOutput = m.TopProvider.MaxCompletionTokens
		}
		if m.Architecture != nil {
			model.Input = parseModalities(m.Architecture.InputModalities)
		}
		if pricing, ok := parsePerTokenPricing(m.Pricing); ok {
			model.Pricing = pricing
		}
		if responsesOnly(m.SupportedEndpoints) {
			model.API = ai.APIOpenAIResponses
			model.Compat = ai.OpenAIResponsesCompat{NoMaxOutputTokens: true}
		} else if len(m.SupportedParameters) > 0 {
			if !containsFold(m.SupportedParameters, "tools") {
				model.Unsupported.Tools = true
			}
			if !containsFold(m.SupportedParameters, "response_format") &&
				!containsFold(m.SupportedParameters, "structured_outputs") {
				model.Unsupported.Schema = true
			}
			if d.compat.Thinking != ai.ThinkingNone {
				if containsFold(m.SupportedParameters, "reasoning") ||
					containsFold(m.SupportedParameters, "include_reasoning") {
					model.Reasoning = defaultReasoningLadder(model.API, d.compat)
				} else {
					compat := d.compat
					compat.Thinking = ai.ThinkingNone
					model.Compat = compat
				}
			}
		}
		out = append(out, model)
	}
	return out, nil
}

type listedModel struct {
	ID                  string   `json:"id"`
	Name                string   `json:"name"`
	Description         string   `json:"description"`
	ContextLength       int      `json:"context_length"`
	MaxInputTokens      int      `json:"max_input_tokens"`
	SupportedEndpoints  []string `json:"supported_endpoints"`
	SupportedParameters []string `json:"supported_parameters"`
	TopProvider         *struct {
		ContextLength       int `json:"context_length"`
		MaxCompletionTokens int `json:"max_completion_tokens"`
	} `json:"top_provider"`
	Architecture *struct {
		InputModalities  []string `json:"input_modalities"`
		OutputModalities []string `json:"output_modalities"`
	} `json:"architecture"`
	Pricing *listedPricing `json:"pricing"`
}

type listedPricing struct {
	Prompt          json.RawMessage `json:"prompt"`
	Completion      json.RawMessage `json:"completion"`
	InputCacheRead  json.RawMessage `json:"input_cache_read"`
	InputCacheWrite json.RawMessage `json:"input_cache_write"`
}

func containsFold(items []string, target string) bool {
	for _, item := range items {
		if strings.EqualFold(strings.TrimSpace(item), target) {
			return true
		}
	}
	return false
}

func parseModalities(names []string) []ai.Modality {
	var out []ai.Modality
	for _, raw := range names {
		var mod ai.Modality
		switch strings.ToLower(strings.TrimSpace(raw)) {
		case "text":
			mod = ai.ModalityText
		case "image":
			mod = ai.ModalityImage
		case "audio":
			mod = ai.ModalityAudio
		case "video":
			mod = ai.ModalityVideo
		case "file", "pdf":
			mod = ai.ModalityPDF
		default:
			continue
		}
		if !slices.Contains(out, mod) {
			out = append(out, mod)
		}
	}
	return out
}

func parsePerTokenPricing(p *listedPricing) (ai.Pricing, bool) {
	if p == nil {
		return ai.Pricing{}, false
	}
	parse := func(raw json.RawMessage) (float64, bool) {
		trimmed := bytes.TrimSpace(raw)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			return 0, true
		}
		var v float64
		var s string
		if json.Unmarshal(trimmed, &s) == nil {
			s = strings.TrimSpace(s)
			if s == "" {
				return 0, true
			}
			var err error
			v, err = strconv.ParseFloat(s, 64)
			if err != nil {
				return 0, false
			}
		} else if json.Unmarshal(trimmed, &v) != nil {
			return 0, false
		}
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return 0, false
		}
		perMillion := math.Round(v*1e12) / 1e6
		if perMillion > 10_000 {
			return 0, false
		}
		return perMillion, true
	}
	in, ok1 := parse(p.Prompt)
	out, ok2 := parse(p.Completion)
	cacheRead, ok3 := parse(p.InputCacheRead)
	cacheWrite, ok4 := parse(p.InputCacheWrite)
	if !ok1 || !ok2 || !ok3 || !ok4 {
		return ai.Pricing{}, false
	}
	pricing := ai.Pricing{
		Currency:   ai.USD,
		Input:      in,
		Output:     out,
		CacheRead:  cacheRead,
		CacheWrite: cacheWrite,
	}
	if !pricing.Known() {
		return ai.Pricing{}, false
	}
	return pricing, true
}

func defaultReasoningLadder(api ai.API, compat ai.OpenAIChatCompat) []ai.ReasoningLevel {
	efforts := ai.Model{API: api, Compat: compat}.WireEfforts()
	if len(efforts) == 0 {
		return nil
	}
	levels := make([]ai.ReasoningLevel, len(efforts))
	for i, effort := range efforts {
		levels[i] = ai.ReasoningLevel{Effort: effort}
	}
	if idx := slices.Index(efforts, ai.EffortOff); idx >= 0 {
		levels[idx].Default = true
	} else {
		levels[0].Default = true
	}
	return levels
}

type reasoningDetailEntry struct {
	typ      string
	id       string
	index    int
	hasIndex bool
	fields   map[string]any
}

type reasoningDetailSet struct {
	entries []*reasoningDetailEntry
}

func (s *reasoningDetailSet) add(items []json.RawMessage) string {
	if len(items) == 0 {
		return ""
	}
	var textOut strings.Builder
	for _, raw := range items {
		var obj map[string]any
		if err := json.Unmarshal(raw, &obj); err != nil || len(obj) == 0 {
			continue
		}
		typ, _ := obj["type"].(string)
		id, _ := obj["id"].(string)
		idx, hasIdx := jsonInt(obj["index"])

		switch typ {
		case "reasoning.text":
			if t, _ := obj["text"].(string); t != "" {
				textOut.WriteString(t)
			}
		case "reasoning.summary":
			if sum, _ := obj["summary"].(string); sum != "" {
				textOut.WriteString(sum)
			}
		}

		if existing := s.match(typ, id, idx, hasIdx, obj); existing != nil {
			mergeReasoningDetail(existing, typ, obj)
			continue
		}
		s.entries = append(s.entries, &reasoningDetailEntry{
			typ:      typ,
			id:       id,
			index:    idx,
			hasIndex: hasIdx,
			fields:   obj,
		})
	}
	return textOut.String()
}

func (s *reasoningDetailSet) match(typ, id string, idx int, hasIdx bool, obj map[string]any) *reasoningDetailEntry {
	switch typ {
	case "reasoning.text", "reasoning.summary":
		for i := len(s.entries) - 1; i >= 0; i-- {
			e := s.entries[i]
			if e.typ != typ {
				continue
			}
			if id != "" && e.id == id {
				return e
			}
			if hasIdx && e.hasIndex && e.index == idx && (id == "" || e.id == "" || e.id == id) {
				return e
			}
		}
		if id == "" && !hasIdx && len(s.entries) > 0 {
			last := s.entries[len(s.entries)-1]
			if last.typ == typ && last.id == "" && !last.hasIndex {
				return last
			}
		}
		return nil

	case "reasoning.encrypted":
		// Encrypted payloads are atomic; only deduplicate or fill an identical ID.
		if id == "" {
			return nil
		}
		newData, _ := obj["data"].(string)
		for i := len(s.entries) - 1; i >= 0; i-- {
			e := s.entries[i]
			if e.typ == typ && e.id == id {
				oldData, _ := e.fields["data"].(string)
				if oldData == "" || newData == "" || oldData == newData {
					return e
				}
			}
		}
		return nil

	default:
		return nil
	}
}

func mergeReasoningDetail(existing *reasoningDetailEntry, typ string, obj map[string]any) {
	for k, v := range obj {
		if v == nil {
			continue
		}
		switch {
		case typ == "reasoning.text" && k == "text":
			if add, ok := v.(string); ok && add != "" {
				prev, _ := existing.fields["text"].(string)
				existing.fields["text"] = prev + add
			}
		case typ == "reasoning.summary" && k == "summary":
			if add, ok := v.(string); ok && add != "" {
				prev, _ := existing.fields["summary"].(string)
				existing.fields["summary"] = prev + add
			}
		default:
			if s, ok := v.(string); ok && s == "" {
				if _, exists := existing.fields[k]; exists {
					continue
				}
			}
			existing.fields[k] = v
		}
	}
	if id, _ := obj["id"].(string); id != "" {
		existing.id = id
	}
}

func (s *reasoningDetailSet) marshal() string {
	if len(s.entries) == 0 {
		return ""
	}
	out := make([]map[string]any, len(s.entries))
	for i, e := range s.entries {
		out[i] = e.fields
	}
	raw, err := json.Marshal(out)
	if err != nil {
		return ""
	}
	return string(raw)
}

func jsonInt(v any) (int, bool) {
	f, ok := v.(float64)
	if !ok || math.Trunc(f) != f {
		return 0, false
	}
	return int(f), true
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
