package google

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/genai-io/sdk-go/pkg/ai"
)

// buildParams assembles the body of a generate call.
func (d *driver) buildParams(req *ai.Request) (*generateRequest, error) {
	contents, err := d.convertContents(req)
	if err != nil {
		return nil, err
	}
	body := &generateRequest{
		Contents:         contents,
		GenerationConfig: d.generationConfig(req),
		ToolConfig:       toolChoiceConfig(req),
		Tools:            declarations(req.Tools),
	}
	if req.System != "" {
		body.SystemInstruction = &content{Parts: []*part{{Text: req.System}}}
	}
	return body, nil
}

func (d *driver) generationConfig(req *ai.Request) *generationConfig {
	cfg := &generationConfig{}
	if req.MaxTokens > 0 {
		cfg.MaxOutputTokens = int32(req.MaxTokens)
	}
	if req.Temperature != nil {
		cfg.Temperature = new(float32(*req.Temperature))
	}
	if len(req.StopSequences) > 0 {
		cfg.StopSequences = req.StopSequences
	}
	// Gemini 3 replaced the token budget with a level; 2.5 still takes a
	// budget. The rung carries whichever this model's endpoint wants.
	if level, ok := d.model.ResolveLevel(req.Effort); ok {
		switch {
		case d.compat.ThinkingLevel:
			if level.Value != "" {
				cfg.ThinkingConfig = &thinkingConfig{IncludeThoughts: true, ThinkingLevel: level.Value}
			}
		case level.Budget > 0:
			cfg.ThinkingConfig = &thinkingConfig{IncludeThoughts: true, ThinkingBudget: new(int32(level.Budget))}
		case level.Effort == ai.EffortOff:
			// A budget model reasons unless a zero budget says not to, so the
			// off rung has to be said out loud rather than left out — a pointer
			// to zero, which is sent rather than omitted.
			cfg.ThinkingConfig = &thinkingConfig{ThinkingBudget: new(int32(0))}
		}
	}
	// Gemini takes the schema as raw JSON Schema alongside a JSON mime type;
	// the mime type alone would only promise valid JSON, not the shape.
	if req.Schema != nil {
		if definition := req.Schema.DefinitionMap(); definition != nil {
			cfg.ResponseMIMEType = "application/json"
			cfg.ResponseJSONSchema = definition
		}
	}
	return cfg
}

func declarations(tools []ai.Schema) []*tool {
	if len(tools) == 0 {
		return nil
	}
	decls := make([]*functionDeclaration, 0, len(tools))
	for _, t := range tools {
		decl := &functionDeclaration{Name: t.Name, Description: t.Description}
		if schema := t.DefinitionMap(); schema != nil {
			decl.ParametersJSONSchema = schema
		}
		decls = append(decls, decl)
	}
	return []*tool{{FunctionDeclarations: decls}}
}

// toolChoiceConfig maps the neutral constraint onto Gemini's function-calling
// mode. A nil result leaves the field off, which is the API's own default.
func toolChoiceConfig(req *ai.Request) *toolConfig {
	var mode string
	switch name, forced := req.ToolChoice.Tool(); {
	case forced:
		// Forcing one tool is ANY mode narrowed to a single allowed name.
		return &toolConfig{FunctionCallingConfig: &functionCallingConfig{
			Mode:                 modeAny,
			AllowedFunctionNames: []string{name},
		}}
	case req.ToolChoice == ai.ToolChoiceNone:
		mode = modeNone
	case req.ToolChoice == ai.ToolChoiceRequired:
		mode = modeAny
	default:
		return nil
	}
	return &toolConfig{FunctionCallingConfig: &functionCallingConfig{Mode: mode}}
}

func (d *driver) convertContents(req *ai.Request) ([]*content, error) {
	out := make([]*content, 0, len(req.Messages))

	for _, msg := range req.Messages {
		role := "user"
		if msg.Role == ai.RoleAssistant {
			role = "model"
		}

		parts, trailingImages, err := d.contentParts(msg.Content)
		if err != nil {
			return nil, err
		}

		if len(parts) > 0 {
			out = append(out, &content{Role: role, Parts: parts})
		}
		if len(trailingImages) > 0 {
			out = append(out, &content{Role: "user", Parts: trailingImages})
		}
	}
	return out, nil
}

// supportsMultimodalFunctionResponse reports whether the model accepts inline
// image parts directly inside functionResponse.parts (Gemini 3+ and newer).
// Older Gemini 1.x/2.x models expect tool-result images in a following user turn.
func supportsMultimodalFunctionResponse(modelID string) bool {
	id := strings.ToLower(strings.TrimSpace(modelID))
	id = strings.TrimPrefix(id, "models/")
	if strings.HasPrefix(id, "gemini-1") || strings.HasPrefix(id, "gemini-2") {
		return false
	}
	return true
}

func (d *driver) decodeImageBlob(img *ai.Image) (*blob, error) {
	decoded, err := base64.StdEncoding.DecodeString(img.Data)
	if err != nil {
		return nil, &ai.Error{
			Driver:  d.Name(),
			Kind:    ai.KindInvalidRequest,
			Message: fmt.Sprintf("image %q is not valid base64", img.FileName),
			Err:     err,
		}
	}
	return &blob{MIMEType: img.MediaType, Data: decoded}, nil
}

// contentParts converts message content. Gemini takes image bytes rather than
// base64 text, so a corrupt attachment is reported here instead of failing as
// an opaque server-side rejection.
func (d *driver) contentParts(c ai.Content) ([]*part, []*part, error) {
	parts := make([]*part, 0, len(c))
	var trailingImages []*part
	inlineToolImages := supportsMultimodalFunctionResponse(d.model.ID)

	for _, block := range c {
		switch block.Type {
		case ai.BlockText:
			if block.Text != "" {
				parts = append(parts, &part{Text: block.Text})
			}
		case ai.BlockThinking:
			if block.Text != "" {
				parts = append(parts, &part{Text: block.Text, Thought: true})
			}
		case ai.BlockImage:
			if block.Image == nil {
				continue
			}
			b, err := d.decodeImageBlob(block.Image)
			if err != nil {
				return nil, nil, err
			}
			parts = append(parts, &part{InlineData: b})
		case ai.BlockToolCall:
			if block.ToolCall == nil {
				continue
			}
			tc := block.ToolCall
			var args map[string]any
			if tc.Input != "" {
				_ = json.Unmarshal([]byte(tc.Input), &args)
			}
			parts = append(parts, &part{
				FunctionCall:     &functionCall{ID: tc.ID, Name: tc.Name, Args: args},
				ThoughtSignature: tc.Signature,
			})
		case ai.BlockToolResult:
			if block.ToolResult == nil {
				continue
			}
			r := block.ToolResult
			// Gemini requires a JSON object. Wrap plain text so it still
			// round-trips instead of disappearing.
			var response map[string]any
			if err := json.Unmarshal([]byte(r.Text()), &response); err != nil {
				response = map[string]any{"result": r.Text()}
			}
			fr := &functionResponse{
				ID: r.ToolCallID, Name: r.ToolName, Response: response,
			}
			if r.Content.HasImages() {
				var imgBlobs []*blob
				for _, inner := range r.Content {
					if inner.Type != ai.BlockImage || inner.Image == nil {
						continue
					}
					b, err := d.decodeImageBlob(inner.Image)
					if err != nil {
						return nil, nil, err
					}
					imgBlobs = append(imgBlobs, b)
				}
				if inlineToolImages {
					for _, b := range imgBlobs {
						fr.Parts = append(fr.Parts, &functionResponsePart{InlineData: b})
					}
				} else if len(imgBlobs) > 0 {
					trailingImages = append(trailingImages, &part{Text: fmt.Sprintf("Images returned by tool call %s:", r.ToolCallID)})
					for _, b := range imgBlobs {
						trailingImages = append(trailingImages, &part{InlineData: b})
					}
				}
			}
			parts = append(parts, &part{FunctionResponse: fr})
		}
	}
	return parts, trailingImages, nil
}
