// Package images implements the OpenAI /v1/images/generations and
// /v1/images/edits protocol, also spoken by OpenAI-compatible image gateways.
//
//	import _ "github.com/genai-io/sdk-go/pkg/ai/driver/openai/images"
package images

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"strconv"
	"strings"

	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/driver/internal/errs"
)

const defaultBaseURL = "https://api.openai.com/v1"

func init() { ai.RegisterImageAPI(ai.APIOpenAIImages, New) }

type driver struct {
	client  *http.Client
	baseURL string
	apiKey  string
	model   ai.Model
	fail    errs.Classifier
}

// New builds an OpenAI Images generator from cfg.
func New(cfg ai.Config) (ai.ImageGenerator, error) {
	base := strings.TrimRight(cmp.Or(cfg.Model.BaseURL, defaultBaseURL), "/")
	return &driver{
		client:  cmp.Or(cfg.HTTPClient, http.DefaultClient),
		baseURL: base,
		apiKey:  cfg.APIKey,
		model:   cfg.Model,
		fail:    errs.For(string(ai.APIOpenAIImages), errDetails),
	}, nil
}

func (d *driver) Name() string { return string(ai.APIOpenAIImages) }

func (d *driver) GenerateImage(ctx context.Context, req *ai.ImageRequest) (*ai.ImageResponse, error) {
	if len(req.References) > 0 {
		return d.editImages(ctx, req)
	}
	return d.generateImages(ctx, req)
}

func (d *driver) generateImages(ctx context.Context, req *ai.ImageRequest) (*ai.ImageResponse, error) {
	payload := map[string]any{
		"model":  d.model.ID,
		"prompt": req.Prompt,
		"n":      req.Count,
	}
	if size := resolveSize(d.model.ID, req.Size, req.AspectRatio); size != "" {
		payload["size"] = size
	}
	if q := resolveQuality(d.model.ID, req.Quality); q != "" {
		payload["quality"] = q
	}
	if isGPTImageModel(d.model.ID) {
		// gpt-image-* always returns b64_json and rejects response_format.
		payload["output_format"] = "png"
	} else {
		payload["response_format"] = "b64_json"
	}

	raw, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, d.baseURL+"/images/generations", bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	return d.execute(httpReq)
}

func (d *driver) editImages(ctx context.Context, req *ai.ImageRequest) (*ai.ImageResponse, error) {
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)

	writeField := func(k, v string) error {
		if v == "" {
			return nil
		}
		return mw.WriteField(k, v)
	}
	if err := writeField("model", d.model.ID); err != nil {
		return nil, err
	}
	if err := writeField("prompt", req.Prompt); err != nil {
		return nil, err
	}
	if err := writeField("n", strconv.Itoa(req.Count)); err != nil {
		return nil, err
	}
	if err := writeField("size", resolveSize(d.model.ID, req.Size, req.AspectRatio)); err != nil {
		return nil, err
	}
	if err := writeField("quality", resolveQuality(d.model.ID, req.Quality)); err != nil {
		return nil, err
	}
	if isGPTImageModel(d.model.ID) {
		if err := writeField("output_format", "png"); err != nil {
			return nil, err
		}
	} else {
		if err := writeField("response_format", "b64_json"); err != nil {
			return nil, err
		}
	}

	fieldName := "image"
	if len(req.References) > 1 {
		fieldName = "image[]"
	}
	for i, ref := range req.References {
		raw, err := base64.StdEncoding.DecodeString(strings.TrimSpace(ref.Data))
		if err != nil {
			return nil, &ai.Error{
				Driver:  d.Name(),
				Kind:    ai.KindInvalidRequest,
				Message: fmt.Sprintf("reference image #%d has invalid base64: %v", i+1, err),
			}
		}
		mediaType := ai.DetectImageMediaType(raw)
		if mediaType == "" {
			mediaType = cmp.Or(strings.TrimSpace(ref.MediaType), "image/png")
		}
		fileName := ref.FileName
		if fileName == "" {
			fileName = fmt.Sprintf("reference_%d%s", i+1, extForMIME(mediaType))
		}
		hdr := make(textproto.MIMEHeader)
		hdr.Set("Content-Disposition", fmt.Sprintf(`form-data; name="%s"; filename="%s"`, fieldName, sanitizeFilename(fileName)))
		hdr.Set("Content-Type", mediaType)
		part, err := mw.CreatePart(hdr)
		if err != nil {
			return nil, err
		}
		if _, err := part.Write(raw); err != nil {
			return nil, err
		}
	}
	if err := mw.Close(); err != nil {
		return nil, err
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, d.baseURL+"/images/edits", &body)
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", mw.FormDataContentType())
	return d.execute(httpReq)
}

func (d *driver) execute(httpReq *http.Request) (*ai.ImageResponse, error) {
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

	var wire imagesResponse
	if err := json.NewDecoder(res.Body).Decode(&wire); err != nil {
		return nil, d.fail.Wrap(err)
	}

	out := &ai.ImageResponse{
		Model: d.model.ID,
	}
	if wire.Usage != nil {
		out.Usage = ai.Usage{
			Input:  wire.Usage.InputTokens,
			Output: wire.Usage.OutputTokens,
		}
	}

	var revised []string
	for _, item := range wire.Data {
		if strings.TrimSpace(item.RevisedPrompt) != "" {
			revised = append(revised, strings.TrimSpace(item.RevisedPrompt))
		}
		if strings.TrimSpace(item.B64JSON) == "" {
			continue
		}
		img, err := ai.DecodeBase64Image(item.B64JSON, "image/"+cmp.Or(wire.OutputFormat, "png"))
		if err != nil {
			return nil, &ai.Error{
				Driver:  d.Name(),
				Kind:    ai.KindUnknown,
				Message: fmt.Sprintf("invalid image data in response: %v", err),
			}
		}
		out.Images = append(out.Images, img)
	}
	out.Text = strings.Join(revised, "\n")

	if len(out.Images) == 0 {
		return nil, &ai.Error{
			Driver:  d.Name(),
			Kind:    ai.KindUnknown,
			Message: "provider returned no inline image data",
		}
	}
	return out, nil
}

type imagesResponse struct {
	OutputFormat string `json:"output_format,omitempty"`
	Data         []struct {
		B64JSON       string `json:"b64_json,omitempty"`
		URL           string `json:"url,omitempty"`
		RevisedPrompt string `json:"revised_prompt,omitempty"`
	} `json:"data"`
	Usage *struct {
		InputTokens  int `json:"input_tokens,omitempty"`
		OutputTokens int `json:"output_tokens,omitempty"`
		TotalTokens  int `json:"total_tokens,omitempty"`
	} `json:"usage,omitempty"`
}

func isGPTImageModel(modelID string) bool {
	id := strings.ToLower(strings.TrimSpace(modelID))
	return strings.HasPrefix(id, "gpt-image-") || strings.Contains(id, "/gpt-image-")
}

func isDallE3Model(modelID string) bool {
	id := strings.ToLower(strings.TrimSpace(modelID))
	return id == "dall-e-3" || strings.HasSuffix(id, "/dall-e-3")
}

func resolveSize(modelID, size, aspectRatio string) string {
	s := strings.TrimSpace(size)
	if strings.Contains(strings.ToLower(s), "x") {
		return s
	}
	ar := strings.TrimSpace(aspectRatio)
	if isDallE3Model(modelID) {
		switch ar {
		case "16:9", "3:2", "4:3":
			return "1792x1024"
		case "9:16", "2:3", "3:4":
			return "1024x1792"
		case "1:1":
			return "1024x1024"
		default:
			return ""
		}
	}
	switch ar {
	case "16:9", "3:2", "4:3":
		return "1536x1024"
	case "9:16", "2:3", "3:4":
		return "1024x1536"
	case "1:1":
		return "1024x1024"
	default:
		return ""
	}
}

func resolveQuality(modelID, quality string) string {
	q := strings.ToLower(strings.TrimSpace(quality))
	if q == "" {
		return ""
	}
	if isDallE3Model(modelID) {
		switch q {
		case "high", "hd":
			return "hd"
		case "low", "medium", "standard":
			return "standard"
		default:
			return ""
		}
	}
	return q
}

func extForMIME(mt string) string {
	switch mt {
	case "image/jpeg":
		return ".jpg"
	case "image/webp":
		return ".webp"
	case "image/gif":
		return ".gif"
	default:
		return ".png"
	}
}

func sanitizeFilename(name string) string {
	name = strings.ReplaceAll(name, `"`, "_")
	name = strings.ReplaceAll(name, "\r", "")
	name = strings.ReplaceAll(name, "\n", "")
	return name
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
			Code    string `json:"code,omitempty"`
			Type    string `json:"type,omitempty"`
		} `json:"error"`
	}
	_ = json.Unmarshal(raw, &env)
	msg := strings.TrimSpace(env.Error.Message)
	if msg == "" {
		msg = strings.TrimSpace(string(raw))
	}
	code := cmp.Or(env.Error.Code, env.Error.Type)
	return &statusError{errs.Details{Status: res.StatusCode, Code: code, Message: msg, Response: res}}
}
