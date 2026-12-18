package anthropic

import (
	"encoding/json"
	"fmt"
	"maps"
	"regexp"
	"strings"

	"github.com/genai-io/sdk-go/pkg/ai"
)

var validToolID = regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)

type toolIDs struct {
	m        map[string]string
	n        int
	unnamed  []string
	answered int
}

func (t *toolIDs) call(id string) string {
	if id == "" {
		mapped := t.mint()
		t.unnamed = append(t.unnamed, mapped)
		return mapped
	}
	return t.named(id)
}

func (t *toolIDs) result(id string) string {
	if id == "" {
		if t.answered < len(t.unnamed) {
			mapped := t.unnamed[t.answered]
			t.answered++
			return mapped
		}
		return t.mint()
	}
	return t.named(id)
}

func (t *toolIDs) named(id string) string {
	if validToolID.MatchString(id) {
		return id
	}
	if t.m == nil {
		t.m = make(map[string]string)
	}
	if mapped, ok := t.m[id]; ok {
		return mapped
	}
	mapped := t.mint()
	t.m[id] = mapped
	return mapped
}

func (t *toolIDs) mint() string {
	t.n++
	return fmt.Sprintf("toolu_compat_%d", t.n)
}

type messageRequest struct {
	Model         string           `json:"model"`
	MaxTokens     int64            `json:"max_tokens"`
	Messages      []messageParam   `json:"messages"`
	System        []contentBlock   `json:"system,omitempty"`
	Tools         []toolParam      `json:"tools,omitempty"`
	ToolChoice    *toolChoiceParam `json:"tool_choice,omitempty"`
	Thinking      *thinkingConfig  `json:"thinking,omitempty"`
	OutputConfig  *outputConfig    `json:"output_config,omitempty"`
	Temperature   *float64         `json:"temperature,omitempty"`
	StopSequences []string         `json:"stop_sequences,omitempty"`
	Stream        bool             `json:"stream,omitempty"`
}

type countTokensRequest struct {
	Model    string          `json:"model"`
	Messages []messageParam  `json:"messages"`
	System   []contentBlock  `json:"system,omitempty"`
	Tools    []toolParam     `json:"tools,omitempty"`
	Thinking *thinkingConfig `json:"thinking,omitempty"`
}

type messageParam struct {
	Role    string         `json:"role"`
	Content []contentBlock `json:"content"`
}

type cacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

type imageSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type"`
	Data      string `json:"data"`
}

type contentBlock struct {
	Type         string         `json:"type"`
	Text         string         `json:"text,omitempty"`
	Source       *imageSource   `json:"source,omitempty"`
	Thinking     string         `json:"thinking,omitempty"`
	Signature    string         `json:"signature,omitempty"`
	Data         string         `json:"data,omitempty"`
	ID           string         `json:"id,omitempty"`
	Name         string         `json:"name,omitempty"`
	Input        any            `json:"input,omitempty"`
	ToolUseID    string         `json:"tool_use_id,omitempty"`
	Content      []contentBlock `json:"content,omitempty"`
	IsError      *bool          `json:"is_error,omitempty"`
	CacheControl *cacheControl  `json:"cache_control,omitempty"`
}

func (b contentBlock) cacheable() bool {
	switch b.Type {
	case "text", "image", "tool_use", "tool_result":
		return true
	default:
		return false
	}
}

type thinkingConfig struct {
	Type         string `json:"type"`
	BudgetTokens int64  `json:"budget_tokens,omitempty"`
}

type outputConfig struct {
	Effort string            `json:"effort,omitempty"`
	Format *jsonOutputFormat `json:"format,omitempty"`
}

type jsonOutputFormat struct {
	Type   string         `json:"type"`
	Schema map[string]any `json:"schema"`
}

type toolChoiceParam struct {
	Type string `json:"type"`
	Name string `json:"name,omitempty"`
}

type toolParam struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"input_schema"`
}

func (d *driver) buildParams(req *ai.Request) (*messageRequest, error) {
	var ids toolIDs

	level, hasLevel := d.model.ResolveLevel(req.Effort)
	var budget int64
	if !d.compat.ForceAdaptiveThinking {
		budget = int64(level.Budget)
	}
	thinkingOn := budget > 0 || (d.compat.ForceAdaptiveThinking && level.Value != "")

	msgs := make([]messageParam, 0, len(req.Messages))
	for _, msg := range req.Messages {
		blocks := messageBlocks(msg, thinkingOn, &ids)
		if len(blocks) == 0 {
			continue
		}
		switch msg.Role {
		case ai.RoleUser:
			msgs = append(msgs, messageParam{Role: "user", Content: blocks})
		case ai.RoleAssistant:
			msgs = append(msgs, messageParam{Role: "assistant", Content: blocks})
		}
	}
	msgs = mergeConsecutive(msgs)
	if cc := d.cacheControl(req.CacheRetention); cc != nil && len(msgs) > 0 {
		last := msgs[len(msgs)-1].Content
		for i := len(last) - 1; i >= 0; i-- {
			if last[i].cacheable() {
				cp := *cc
				last[i].CacheControl = &cp
				break
			}
		}
	}

	maxTokens := int64(req.MaxTokens)
	if maxTokens <= 0 {
		maxTokens = defaultMaxTokens
	}
	if budget > 0 && maxTokens <= budget {
		maxTokens = budget + defaultMaxTokens
	}

	params := &messageRequest{
		Model:     d.model.ID,
		MaxTokens: maxTokens,
		Messages:  msgs,
	}
	switch {
	case d.compat.ForceAdaptiveThinking && thinkingOn:
		params.Thinking = &thinkingConfig{Type: "adaptive"}
		params.OutputConfig = &outputConfig{Effort: level.Value}
	case d.compat.ForceAdaptiveThinking && hasLevel:
		params.Thinking = &thinkingConfig{Type: "disabled"}
	case budget > 0:
		params.Thinking = &thinkingConfig{Type: "enabled", BudgetTokens: budget}
	}
	if req.Temperature != nil && !d.compat.NoTemperature {
		t := *req.Temperature
		params.Temperature = &t
	}
	if len(req.StopSequences) > 0 {
		params.StopSequences = req.StopSequences
	}
	if choice := toolChoice(req); choice != nil {
		params.ToolChoice = choice
	}
	if req.System != "" {
		block := contentBlock{Type: "text", Text: req.System}
		if cc := d.cacheControl(req.CacheRetention); cc != nil {
			cp := *cc
			block.CacheControl = &cp
		}
		params.System = []contentBlock{block}
	}
	if len(req.Tools) > 0 {
		params.Tools = convertTools(req.Tools)
	}
	if req.Schema != nil {
		if def := req.Schema.DefinitionMap(); def != nil {
			if params.OutputConfig == nil {
				params.OutputConfig = &outputConfig{}
			}
			params.OutputConfig.Format = &jsonOutputFormat{
				Type:   "json_schema",
				Schema: def,
			}
		}
	}
	return params, nil
}

func (d *driver) cacheControl(retention ai.CacheRetention) *cacheControl {
	if retention == ai.CacheNone {
		return nil
	}
	cc := &cacheControl{Type: "ephemeral"}
	if retention == ai.CacheLong {
		cc.TTL = "1h"
	}
	return cc
}

func toolChoice(req *ai.Request) *toolChoiceParam {
	switch name, forced := req.ToolChoice.Tool(); {
	case forced:
		return &toolChoiceParam{Type: "tool", Name: name}
	case req.ToolChoice == ai.ToolChoiceNone:
		return &toolChoiceParam{Type: "none"}
	case req.ToolChoice == ai.ToolChoiceRequired:
		return &toolChoiceParam{Type: "any"}
	}
	return nil
}

func toolInputValue(input string) any {
	if strings.TrimSpace(input) == "" {
		return map[string]any{}
	}
	dec := json.NewDecoder(strings.NewReader(input))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return input
	}
	return v
}

func messageBlocks(msg ai.Message, thinkingOn bool, ids *toolIDs) []contentBlock {
	blocks := make([]contentBlock, 0, len(msg.Content))
	for _, block := range msg.Content {
		switch block.Type {
		case ai.BlockText:
			if block.Text != "" {
				blocks = append(blocks, contentBlock{Type: "text", Text: block.Text})
			}
		case ai.BlockImage:
			if block.Image != nil {
				blocks = append(blocks, contentBlock{
					Type: "image",
					Source: &imageSource{
						Type:      "base64",
						MediaType: block.Image.MediaType,
						Data:      block.Image.Data,
					},
				})
			}
		case ai.BlockThinking:
			if block.Text != "" && block.Signature != "" && thinkingOn {
				blocks = append(blocks, contentBlock{
					Type:      "thinking",
					Thinking:  block.Text,
					Signature: block.Signature,
				})
			}
		case ai.BlockReasoning:
			if block.Reasoning != nil && block.Reasoning.EncryptedContent != "" && thinkingOn {
				blocks = append(blocks, contentBlock{
					Type: "redacted_thinking",
					Data: block.Reasoning.EncryptedContent,
				})
			}
		case ai.BlockToolCall:
			if block.ToolCall != nil {
				tc := block.ToolCall
				blocks = append(blocks, contentBlock{
					Type:  "tool_use",
					ID:    ids.call(tc.ID),
					Name:  tc.Name,
					Input: toolInputValue(tc.Input),
				})
			}
		case ai.BlockToolResult:
			if block.ToolResult != nil {
				blocks = append(blocks, toolResult(ids, block.ToolResult))
			}
		}
	}
	return blocks
}

func toolResult(ids *toolIDs, r *ai.ToolResult) contentBlock {
	content := make([]contentBlock, 0, len(r.Content))
	for _, block := range r.Content {
		switch block.Type {
		case ai.BlockText:
			if block.Text != "" {
				content = append(content, contentBlock{Type: "text", Text: block.Text})
			}
		case ai.BlockImage:
			if block.Image != nil {
				content = append(content, contentBlock{
					Type: "image",
					Source: &imageSource{
						Type:      "base64",
						MediaType: block.Image.MediaType,
						Data:      block.Image.Data,
					},
				})
			}
		}
	}
	if len(content) == 0 {
		content = append(content, contentBlock{Type: "text", Text: r.Text()})
	}
	isErr := r.IsError
	return contentBlock{
		Type:      "tool_result",
		ToolUseID: ids.result(r.ToolCallID),
		Content:   content,
		IsError:   &isErr,
	}
}

func mergeConsecutive(msgs []messageParam) []messageParam {
	if len(msgs) <= 1 {
		return msgs
	}
	out := make([]messageParam, 0, len(msgs))
	out = append(out, msgs[0])
	for _, msg := range msgs[1:] {
		last := &out[len(out)-1]
		if msg.Role == last.Role {
			last.Content = append(last.Content, msg.Content...)
			continue
		}
		out = append(out, msg)
	}
	return out
}

func convertTools(tools []ai.Schema) []toolParam {
	out := make([]toolParam, 0, len(tools))
	for _, t := range tools {
		schema := map[string]any{"type": "object"}
		if def := t.DefinitionMap(); def != nil {
			schema = maps.Clone(def)
			schema["type"] = "object"
			if req := stringSlice(schema["required"]); len(req) > 0 {
				schema["required"] = req
			}
		}
		out = append(out, toolParam{
			Name:        t.Name,
			Description: t.Description,
			InputSchema: schema,
		})
	}
	return out
}

func stringSlice(v any) []string {
	switch list := v.(type) {
	case []string:
		return list
	case []any:
		out := make([]string, 0, len(list))
		for _, item := range list {
			if s, ok := item.(string); ok {
				out = append(out, s)
			}
		}
		return out
	}
	return nil
}
