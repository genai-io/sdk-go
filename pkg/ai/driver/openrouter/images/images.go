// Package images implements OpenRouter's two image generation protocols:
//
//   - ai.APIOpenRouterImages: POST /api/v1/images
//
//   - ai.APIOpenRouterChatImages: POST /api/v1/chat/completions with modalities
//
//     import _ "github.com/genai-io/sdk-go/pkg/ai/driver/openrouter/images"
package images

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/driver/internal/errs"
)

const defaultBaseURL = "https://openrouter.ai/api/v1"

func init() {
	ai.RegisterImageAPI(ai.APIOpenRouterImages, NewDedicated)
	ai.RegisterImageAPI(ai.APIOpenRouterChatImages, NewChat)
}

type driver struct {
	api     ai.API
	chat    bool
	client  *http.Client
	baseURL string
	apiKey  string
	model   ai.Model
	fail    errs.Classifier
}

// NewDedicated builds a generator for OpenRouter's POST /api/v1/images endpoint.
func NewDedicated(cfg ai.Config) (ai.ImageGenerator, error) {
	return newDriver(cfg, ai.APIOpenRouterImages, false), nil
}

// NewChat builds a generator for OpenRouter's /chat/completions image models.
func NewChat(cfg ai.Config) (ai.ImageGenerator, error) {
	return newDriver(cfg, ai.APIOpenRouterChatImages, true), nil
}

func newDriver(cfg ai.Config, api ai.API, chat bool) *driver {
	base := strings.TrimRight(cmp.Or(cfg.Model.BaseURL, defaultBaseURL), "/")
	return &driver{
		api:     api,
		chat:    chat,
		client:  cmp.Or(cfg.HTTPClient, http.DefaultClient),
		baseURL: base,
		apiKey:  cfg.APIKey,
		model:   cfg.Model,
		fail:    errs.For(string(api), errDetails),
	}
}

func (d *driver) Name() string { return string(d.api) }

func (d *driver) GenerateImage(ctx context.Context, req *ai.ImageRequest) (*ai.ImageResponse, error) {
	if d.chat {
		return d.generateChat(ctx, req)
	}
	return d.generateDedicated(ctx, req)
}

func (d *driver) generateDedicated(ctx context.Context, req *ai.ImageRequest) (*ai.ImageResponse, error) {
	payload := map[string]any{
		"model":           d.model.ID,
		"prompt":          req.Prompt,
		"response_format": "b64_json",
	}
	if ar := strings.TrimSpace(req.AspectRatio); ar != "" {
		payload["aspect_ratio"] = ar
	}
	if sz := strings.TrimSpace(req.Size); sz != "" {
		payload["resolution"] = sz
	}
	if len(req.References) > 0 {
		refs := make([]map[string]any, 0, len(req.References))
		for _, ref := range req.References {
			mt := cmp.Or(strings.TrimSpace(ref.MediaType), "image/png")
			refs = append(refs, map[string]any{
				"type":      "image_url",
				"image_url": map[string]string{"url": "data:" + mt + ";base64," + strings.TrimSpace(ref.Data)},
			})
		}
		payload["input_references"] = refs
	}

	raw, err := d.postJSON(ctx, d.baseURL+"/images", payload)
	if err != nil {
		return nil, err
	}

	var wire struct {
		Error *orError `json:"error,omitempty"`
		Data  []struct {
			B64JSON   string `json:"b64_json,omitempty"`
			MediaType string `json:"media_type,omitempty"`
		} `json:"data"`
		Usage *orUsage `json:"usage,omitempty"`
	}
	if err := json.Unmarshal(raw, &wire); err != nil {
		return nil, d.fail.Wrap(err)
	}
	if wire.Error != nil && wire.Error.Message != "" {
		return nil, &ai.Error{Driver: d.Name(), Kind: ai.KindInvalidRequest, Message: wire.Error.Message}
	}

	out := &ai.ImageResponse{Model: d.model.ID}
	if wire.Usage != nil {
		out.Usage = wire.Usage.toUsage()
	}
	for _, item := range wire.Data {
		if strings.TrimSpace(item.B64JSON) == "" {
			continue
		}
		img, err := ai.DecodeBase64Image(item.B64JSON, item.MediaType)
		if err != nil {
			return nil, &ai.Error{Driver: d.Name(), Kind: ai.KindUnknown, Message: fmt.Sprintf("invalid image data: %v", err)}
		}
		out.Images = append(out.Images, img)
	}
	if len(out.Images) == 0 {
		return nil, &ai.Error{Driver: d.Name(), Kind: ai.KindUnknown, Message: "provider returned no inline image data"}
	}
	return out, nil
}

func (d *driver) generateChat(ctx context.Context, req *ai.ImageRequest) (*ai.ImageResponse, error) {
	content := make([]map[string]any, 0, len(req.References)+1)
	for _, ref := range req.References {
		mt := cmp.Or(strings.TrimSpace(ref.MediaType), "image/png")
		content = append(content, map[string]any{
			"type":      "image_url",
			"image_url": map[string]string{"url": "data:" + mt + ";base64," + strings.TrimSpace(ref.Data)},
		})
	}
	content = append(content, map[string]any{
		"type": "text",
		"text": req.Prompt,
	})

	payload := map[string]any{
		"model":      d.model.ID,
		"messages":   []map[string]any{{"role": "user", "content": content}},
		"stream":     false,
		"modalities": []string{"image", "text"},
	}
	imageCfg := map[string]any{}
	if ar := strings.TrimSpace(req.AspectRatio); ar != "" {
		imageCfg["aspect_ratio"] = ar
	}
	if sz := strings.TrimSpace(req.Size); sz != "" {
		imageCfg["image_size"] = sz
	}
	if len(imageCfg) > 0 {
		payload["image_config"] = imageCfg
	}

	raw, err := d.postJSON(ctx, d.baseURL+"/chat/completions", payload)
	if err != nil {
		return nil, err
	}

	var wire struct {
		ID      string   `json:"id,omitempty"`
		Error   *orError `json:"error,omitempty"`
		Usage   *orUsage `json:"usage,omitempty"`
		Choices []struct {
			FinishReason string   `json:"finish_reason,omitempty"`
			Error        *orError `json:"error,omitempty"`
			Message      *struct {
				Content string `json:"content,omitempty"`
				Images  []struct {
					ImageURL json.RawMessage `json:"image_url,omitempty"`
				} `json:"images,omitempty"`
			} `json:"message,omitempty"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &wire); err != nil {
		return nil, d.fail.Wrap(err)
	}
	if wire.Error != nil && wire.Error.Message != "" {
		return nil, &ai.Error{Driver: d.Name(), Kind: ai.KindInvalidRequest, Message: wire.Error.Message}
	}
	if len(wire.Choices) == 0 {
		return nil, &ai.Error{Driver: d.Name(), Kind: ai.KindUnknown, Message: "provider returned no choices"}
	}
	choice := wire.Choices[0]
	if choice.Error != nil && choice.Error.Message != "" {
		return nil, &ai.Error{Driver: d.Name(), Kind: ai.KindInvalidRequest, Message: choice.Error.Message}
	}
	if choice.FinishReason != "" && choice.FinishReason != "stop" && choice.FinishReason != "end" {
		return nil, &ai.Error{
			Driver:  d.Name(),
			Kind:    ai.KindInvalidRequest,
			Code:    choice.FinishReason,
			Message: "provider finish_reason: " + choice.FinishReason,
		}
	}

	out := &ai.ImageResponse{
		Model: d.model.ID,
		ID:    wire.ID,
	}
	if wire.Usage != nil {
		out.Usage = wire.Usage.toUsage()
	}
	if choice.Message != nil {
		out.Text = strings.TrimSpace(choice.Message.Content)
		for _, item := range choice.Message.Images {
			imgURL := extractImageURL(item.ImageURL)
			if imgURL == "" {
				continue
			}
			img, err := ai.DecodeBase64Image(imgURL, "")
			if err != nil {
				continue
			}
			out.Images = append(out.Images, img)
		}
	}
	if len(out.Images) == 0 {
		msg := "provider returned no inline image data"
		if out.Text != "" {
			msg += ": " + out.Text
		}
		return nil, &ai.Error{Driver: d.Name(), Kind: ai.KindUnknown, Message: msg}
	}
	return out, nil
}

func extractImageURL(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return strings.TrimSpace(s)
	}
	var obj struct {
		URL string `json:"url"`
	}
	if json.Unmarshal(raw, &obj) == nil {
		return strings.TrimSpace(obj.URL)
	}
	return ""
}

func (d *driver) postJSON(ctx context.Context, url string, payload any) ([]byte, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if d.apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+d.apiKey)
	}
	for k, v := range d.model.Headers {
		httpReq.Header.Set(k, v)
	}

	res, err := d.client.Do(httpReq)
	if err != nil {
		return nil, d.fail.Wrap(err)
	}
	defer func() { _ = res.Body.Close() }()

	if res.StatusCode >= 400 {
		return nil, d.fail.Wrap(readAPIError(res))
	}
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		return nil, d.fail.Wrap(err)
	}
	return raw, nil
}

type orError struct {
	Message string `json:"message,omitempty"`
}

type orUsage struct {
	PromptTokens     int `json:"prompt_tokens,omitempty"`
	CompletionTokens int `json:"completion_tokens,omitempty"`
	InputTokens      int `json:"input_tokens,omitempty"`
	OutputTokens     int `json:"output_tokens,omitempty"`
}

func (u *orUsage) toUsage() ai.Usage {
	return ai.Usage{
		Input:  cmp.Or(u.PromptTokens, u.InputTokens),
		Output: cmp.Or(u.CompletionTokens, u.OutputTokens),
	}
}

type statusError struct{ errs.Details }

func (e *statusError) Error() string {
	if e.Code != "" {
		return fmt.Sprintf("%s: %s", e.Code, e.Message)
	}
	return e.Message
}

func errDetails(err error) errs.Details {
	var se *statusError
	if errors.As(err, &se) {
		return se.Details
	}
	return errs.Details{}
}

func readAPIError(res *http.Response) error {
	raw, _ := io.ReadAll(io.LimitReader(res.Body, 1<<20))
	var env struct {
		Error struct {
			Message string `json:"message,omitempty"`
			Code    any    `json:"code,omitempty"`
		} `json:"error"`
	}
	_ = json.Unmarshal(raw, &env)
	msg := strings.TrimSpace(env.Error.Message)
	if msg == "" {
		msg = strings.TrimSpace(string(raw))
	}
	var code string
	if env.Error.Code != nil {
		code = fmt.Sprint(env.Error.Code)
	}
	return &statusError{errs.Details{Status: res.StatusCode, Code: code, Message: msg, Response: res}}
}
