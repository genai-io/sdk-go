package responses

import (
	"maps"

	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/driver/openai/internal/oai"
)

type reasoningParamConfig struct {
	Effort  string `json:"effort,omitempty"`
	Summary string `json:"summary,omitempty"`
}

type textConfigParam struct {
	Format jsonSchemaFormatParam `json:"format"`
}

type jsonSchemaFormatParam struct {
	Type        string         `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Schema      map[string]any `json:"schema"`
	Strict      bool           `json:"strict"`
}

type functionToolParam struct {
	Type        string         `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

type toolChoiceFuncParam struct {
	Type string `json:"type"`
	Name string `json:"name"`
}

type inputMessageItem struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

type inputContentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	Detail   string `json:"detail,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
}

type reasoningInputItem struct {
	Type             string                 `json:"type"`
	ID               string                 `json:"id"`
	Summary          []reasoningSummaryPart `json:"summary"`
	EncryptedContent string                 `json:"encrypted_content,omitempty"`
}

type reasoningSummaryPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type functionCallInputItem struct {
	Type      string `json:"type"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type functionCallOutputInputItem struct {
	Type   string `json:"type"`
	CallID string `json:"call_id"`
	Output any    `json:"output"`
}

func (d *driver) buildParams(req *ai.Request) map[string]any {
	body := map[string]any{
		"model": d.model.ID,
		"input": d.convertInput(req),
		"store": false,
	}
	if req.System != "" {
		body["instructions"] = req.System
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.MaxTokens > 0 && !d.compat.NoMaxOutputTokens {
		body["max_output_tokens"] = req.MaxTokens
	}
	if len(d.model.Reasoning) > 0 {
		body["include"] = []string{"reasoning.encrypted_content"}
	}
	if level, ok := d.model.ResolveLevel(req.Effort); ok && level.Value != "" {
		body["reasoning"] = reasoningParamConfig{
			Effort:  level.Value,
			Summary: "auto",
		}
	}
	if choice := toolChoice(req); choice != nil {
		body["tool_choice"] = choice
	}
	if schema := req.Schema; schema != nil {
		if def := schema.DefinitionMap(); def != nil {
			body["text"] = textConfigParam{
				Format: jsonSchemaFormatParam{
					Type:        "json_schema",
					Name:        schema.WireName(),
					Description: schema.Description,
					Schema:      def,
					Strict:      schema.Strict,
				},
			}
		}
	}
	if req.CacheRetention == ai.CacheLong && !d.compat.NoLongCacheRetention {
		body["prompt_cache_retention"] = "24h"
	}
	if len(req.Tools) > 0 {
		tools := make([]functionToolParam, len(req.Tools))
		for i, t := range req.Tools {
			tools[i] = functionToolParam{
				Type:        "function",
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.DefinitionMap(),
			}
		}
		body["tools"] = tools
	}
	if len(req.SamplingParams) > 0 {
		maps.Copy(body, req.SamplingParams)
	}
	return body
}

func toolChoice(req *ai.Request) any {
	switch name, forced := req.ToolChoice.Tool(); {
	case forced:
		return toolChoiceFuncParam{Type: "function", Name: name}
	case req.ToolChoice == ai.ToolChoiceNone:
		return "none"
	case req.ToolChoice == ai.ToolChoiceRequired:
		return "required"
	}
	return nil
}

func (d *driver) convertInput(req *ai.Request) []any {
	items := make([]any, 0, len(req.Messages)+1)

	for _, msg := range req.Messages {
		role := "user"
		if msg.Role == ai.RoleAssistant {
			role = "assistant"
		}

		var message ai.Content
		flushMessage := func() {
			if len(message) == 0 {
				return
			}
			items = append(items, d.messageParam(role, message))
			message = nil
		}
		for _, block := range msg.Content {
			switch block.Type {
			case ai.BlockText, ai.BlockImage:
				message = append(message, block)
			case ai.BlockReasoning:
				flushMessage()
				if block.Reasoning != nil && block.Reasoning.EncryptedContent != "" {
					items = append(items, reasoningParam(*block.Reasoning))
				}
			case ai.BlockToolCall:
				flushMessage()
				if block.ToolCall != nil {
					tc := block.ToolCall
					items = append(items, functionCallInputItem{
						Type:      "function_call",
						CallID:    tc.ID,
						Name:      tc.Name,
						Arguments: tc.Input,
					})
				}
			case ai.BlockToolResult:
				flushMessage()
				if block.ToolResult != nil {
					r := block.ToolResult
					items = append(items, functionCallOutputInputItem{
						Type:   "function_call_output",
						CallID: r.ToolCallID,
						Output: toolOutput(r),
					})
				}
			}
		}
		flushMessage()
	}
	return items
}

func toolOutput(r *ai.ToolResult) any {
	if !r.Content.HasImages() {
		return r.Text()
	}
	items := make([]inputContentPart, 0, len(r.Content))
	for _, block := range r.Content {
		switch block.Type {
		case ai.BlockText:
			if block.Text != "" {
				items = append(items, inputContentPart{Type: "input_text", Text: block.Text})
			}
		case ai.BlockImage:
			if block.Image != nil {
				items = append(items, inputContentPart{
					Type:     "input_image",
					ImageURL: oai.DataURI(block.Image.MediaType, block.Image.Data),
				})
			}
		}
	}
	return items
}

func (d *driver) messageParam(role string, content ai.Content) inputMessageItem {
	textParts := role == "user" && !d.compat.FlattenUserText && oai.HasMultipleTextBlocks(content)
	if !content.HasImages() && !textParts {
		return inputMessageItem{Role: role, Content: content.Text()}
	}
	list := make([]inputContentPart, 0, len(content))
	for _, block := range content {
		switch block.Type {
		case ai.BlockText:
			if block.Text != "" {
				list = append(list, inputContentPart{Type: "input_text", Text: block.Text})
			}
		case ai.BlockImage:
			if block.Image != nil {
				list = append(list, inputContentPart{
					Type:     "input_image",
					Detail:   "auto",
					ImageURL: oai.DataURI(block.Image.MediaType, block.Image.Data),
				})
			}
		}
	}
	return inputMessageItem{Role: role, Content: list}
}

func reasoningParam(r ai.ReasoningItem) reasoningInputItem {
	p := reasoningInputItem{
		Type:             "reasoning",
		ID:               r.ID,
		EncryptedContent: r.EncryptedContent,
		Summary:          []reasoningSummaryPart{},
	}
	if r.Summary != "" {
		p.Summary = []reasoningSummaryPart{{Type: "summary_text", Text: r.Summary}}
	}
	return p
}
