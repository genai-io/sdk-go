package chat

import (
	"encoding/json"
	"fmt"
	"maps"
	"strings"

	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/driver/openai/internal/oai"
)

type chatMessage struct {
	Role             string          `json:"role"`
	Content          any             `json:"content,omitempty"`
	ToolCallID       string          `json:"tool_call_id,omitempty"`
	ToolCalls        []toolCallParam `json:"tool_calls,omitempty"`
	ReasoningContent *string         `json:"reasoning_content,omitempty"`
	ReasoningText    string          `json:"reasoning_text,omitempty"`
	ReasoningOpaque  string          `json:"reasoning_opaque,omitempty"`
	ReasoningDetails json.RawMessage `json:"reasoning_details,omitempty"`
}

type contentPart struct {
	Type     string       `json:"type"`
	Text     string       `json:"text,omitempty"`
	ImageURL *imageURLObj `json:"image_url,omitempty"`
}

type imageURLObj struct {
	URL string `json:"url"`
}

type toolCallParam struct {
	ID           string                `json:"id"`
	Type         string                `json:"type"`
	Function     functionCallParam     `json:"function"`
	ExtraContent *toolCallExtraContent `json:"extra_content,omitempty"`
}

type toolCallExtraContent struct {
	Google *googleToolCallExtra `json:"google,omitempty"`
}

type googleToolCallExtra struct {
	ThoughtSignature []byte `json:"thought_signature,omitempty"`
}

type functionCallParam struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type toolDefParam struct {
	Type     string             `json:"type"`
	Function functionDefPayload `json:"function"`
}

type functionDefPayload struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

type responseFormatParam struct {
	Type       string           `json:"type"`
	JSONSchema jsonSchemaConfig `json:"json_schema"`
}

type jsonSchemaConfig struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Schema      map[string]any `json:"schema"`
	Strict      bool           `json:"strict"`
}

type namedToolChoice struct {
	Type     string              `json:"type"`
	Function namedToolChoiceFunc `json:"function"`
}

type namedToolChoiceFunc struct {
	Name string `json:"name"`
}

func (d *driver) buildParams(req *ai.Request) map[string]any {
	body := map[string]any{
		"model":          d.model.ID,
		"messages":       d.convertMessages(req),
		"stream_options": map[string]any{"include_usage": true},
	}
	if req.MaxTokens > 0 {
		body["max_completion_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if len(req.StopSequences) > 0 {
		body["stop"] = req.StopSequences
	}
	if len(req.Tools) > 0 {
		body["tools"] = convertTools(req.Tools)
		if choice := toolChoice(req); choice != nil {
			body["tool_choice"] = choice
		}
	}
	if schema := req.Schema; schema != nil {
		if def := schema.DefinitionMap(); def != nil {
			body["response_format"] = responseFormatParam{
				Type: "json_schema",
				JSONSchema: jsonSchemaConfig{
					Name:        schema.WireName(),
					Description: schema.Description,
					Schema:      def,
					Strict:      schema.Strict,
				},
			}
		}
	}
	level, _ := d.model.ResolveLevel(req.Effort)
	d.applyReasoning(body, level)
	if len(req.SamplingParams) > 0 {
		maps.Copy(body, req.SamplingParams)
	}
	return body
}

func toolChoice(req *ai.Request) any {
	switch name, forced := req.ToolChoice.Tool(); {
	case forced:
		return namedToolChoice{
			Type:     "function",
			Function: namedToolChoiceFunc{Name: name},
		}
	case req.ToolChoice == ai.ToolChoiceNone:
		return "none"
	case req.ToolChoice == ai.ToolChoiceRequired:
		return "required"
	}
	return nil
}

func (d *driver) applyReasoning(body map[string]any, level ai.ReasoningLevel) {
	if d.compat.Thinking == ai.ThinkingNone || level.Effort == ai.EffortDefault {
		return
	}
	on := level.Value != "" || level.Budget > 0

	switch d.compat.Thinking {
	case ai.ThinkingEffort:
		if on {
			body["reasoning_effort"] = level.Value
		}

	case ai.ThinkingEffortOrDisable:
		if on {
			body["reasoning_effort"] = level.Value
			return
		}
		body["thinking"] = map[string]any{"type": "disabled"}

	case ai.ThinkingType:
		if on {
			body["thinking"] = map[string]any{"type": level.Value}
		}

	case ai.ThinkingEnableFlag:
		if !on {
			return
		}
		body["enable_thinking"] = true
		if level.Budget > 0 {
			body["thinking_budget"] = level.Budget
		}

	case ai.ThinkingReasoningObject:
		if on {
			body["reasoning"] = map[string]any{"effort": level.Value}
		}
	}
}

func (d *driver) convertMessages(req *ai.Request) []chatMessage {
	out := make([]chatMessage, 0, len(req.Messages)+1)

	if req.System != "" {
		out = append(out, chatMessage{Role: "system", Content: req.System})
	}
	for _, msg := range req.Messages {
		if msg.Content.Has(ai.BlockToolResult) {
			for _, r := range msg.ToolResults() {
				out = append(out, chatMessage{
					Role:       "tool",
					ToolCallID: r.ToolCallID,
					Content:    r.Text(),
				})
			}
			if images := toolResultImages(msg.ToolResults()); len(images) > 0 {
				out = append(out, d.userMessage(ai.Message{Role: ai.RoleUser, Content: images}))
			}
			continue
		}
		switch msg.Role {
		case ai.RoleUser:
			out = append(out, d.userMessage(msg))
		case ai.RoleAssistant:
			out = append(out, d.assistantMessage(msg))
		}
	}
	return out
}

func toolResultImages(results []ai.ToolResult) ai.Content {
	var out ai.Content
	for _, r := range results {
		if !r.Content.HasImages() {
			continue
		}
		out = append(out, ai.TextBlock(fmt.Sprintf("Images returned by tool call %s:", r.ToolCallID)))
		for _, block := range r.Content {
			if block.Type == ai.BlockImage {
				out = append(out, block)
			}
		}
	}
	return out
}

func (d *driver) userMessage(msg ai.Message) chatMessage {
	if !msg.Content.HasImages() && (d.compat.FlattenUserText || !oai.HasMultipleTextBlocks(msg.Content)) {
		return chatMessage{Role: "user", Content: msg.Content.Text()}
	}
	parts := make([]contentPart, 0, len(msg.Content))
	for _, block := range msg.Content {
		switch block.Type {
		case ai.BlockText:
			if block.Text == "" {
				continue
			}
			parts = append(parts, contentPart{Type: "text", Text: block.Text})
		case ai.BlockImage:
			if block.Image == nil {
				continue
			}
			parts = append(parts, contentPart{
				Type:     "image_url",
				ImageURL: &imageURLObj{URL: oai.DataURI(block.Image.MediaType, block.Image.Data)},
			})
		}
	}
	return chatMessage{Role: "user", Content: parts}
}

func (d *driver) assistantMessage(msg ai.Message) chatMessage {
	out := chatMessage{Role: "assistant"}
	if text := msg.Content.Text(); text != "" {
		out.Content = text
	}
	if calls := msg.ToolCalls(); len(calls) > 0 {
		out.ToolCalls = d.convertToolCalls(calls)
	}
	if d.compat.ReasoningContent {
		thinking := msg.Content.Thinking()
		out.ReasoningContent = &thinking
	}
	if d.compat.ReasoningOpaque {
		if opaque := d.chatReasoningOpaque(msg.Content); opaque != "" {
			out.ReasoningOpaque = opaque
			if thinking := msg.Content.Thinking(); thinking != "" && !d.compat.ReasoningContent {
				out.ReasoningText = thinking
			}
		}
	}
	if d.compat.ReasoningDetails {
		if details := d.chatReasoningDetails(msg.Content); len(details) > 0 {
			out.ReasoningDetails = details
		}
	}
	return out
}

func (d *driver) chatReasoningOpaque(c ai.Content) string {
	var opaque string
	for _, item := range c.ReasoningItems() {
		if item.API == ai.APIOpenAIChat && item.ID != ai.ReasoningDetailsID && item.EncryptedContent != "" &&
			(item.Model == "" || d.model.ID == "" || strings.EqualFold(item.Model, d.model.ID)) {
			opaque = item.EncryptedContent
		}
	}
	return opaque
}

func (d *driver) chatReasoningDetails(c ai.Content) json.RawMessage {
	var encoded string
	for _, item := range c.ReasoningItems() {
		if item.API == ai.APIOpenAIChat && item.ID == ai.ReasoningDetailsID && item.EncryptedContent != "" &&
			(item.Model == "" || d.model.ID == "" || strings.EqualFold(item.Model, d.model.ID)) {
			encoded = item.EncryptedContent
		}
	}
	if encoded == "" || !json.Valid([]byte(encoded)) {
		return nil
	}
	return json.RawMessage(encoded)
}

func (d *driver) convertToolCalls(calls []ai.ToolCall) []toolCallParam {
	out := make([]toolCallParam, len(calls))
	for i, tc := range calls {
		param := toolCallParam{
			ID:   tc.ID,
			Type: "function",
			Function: functionCallParam{
				Name:      tc.Name,
				Arguments: tc.Input,
			},
		}
		if d.compat.ReasoningOpaque && len(tc.Signature) > 0 &&
			(d.model.ID == "" || strings.Contains(strings.ToLower(d.model.ID), "gemini")) {
			param.ExtraContent = &toolCallExtraContent{
				Google: &googleToolCallExtra{ThoughtSignature: tc.Signature},
			}
		}
		out[i] = param
	}
	return out
}

func convertTools(tools []ai.Schema) []toolDefParam {
	out := make([]toolDefParam, 0, len(tools))
	for _, t := range tools {
		out = append(out, toolDefParam{
			Type: "function",
			Function: functionDefPayload{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.DefinitionMap(),
			},
		})
	}
	return out
}
