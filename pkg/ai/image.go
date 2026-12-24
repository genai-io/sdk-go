package ai

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
)

// ImageGenerator is the capability of a wire driver that generates or edits
// images. Drivers for dedicated image protocols register with RegisterImageAPI;
// drivers for multimodal chat protocols (such as Google Gemini and Vertex) may
// also implement ImageGenerator directly on their ai.Driver.
type ImageGenerator interface {
	// Name identifies this implementation in errors and diagnostics.
	Name() string
	// GenerateImage performs one non-streaming image generation or edit call.
	// Drivers must not silently retry billed image calls by default.
	GenerateImage(ctx context.Context, req *ImageRequest) (*ImageResponse, error)
}

// ImageRequest describes a text-to-image or image-to-image/edit call.
type ImageRequest struct {
	// Prompt is the required text description or editing instruction.
	Prompt string `json:"prompt"`
	// References are optional input images to edit or use as visual references.
	References []Image `json:"references,omitempty"`
	// AspectRatio is a normalized aspect ratio such as "1:1", "16:9", "9:16",
	// "4:3", "3:4", "3:2", or "2:3".
	AspectRatio string `json:"aspect_ratio,omitempty"`
	// Size is a normalized resolution tier ("1K", "2K", "4K") or an explicit
	// pixel dimension ("1024x1024") understood by the target driver.
	Size string `json:"size,omitempty"`
	// Quality is an optional provider hint such as "low", "medium", "high", or "auto".
	Quality string `json:"quality,omitempty"`
	// Count is the number of images to generate. Values <= 0 default to 1.
	Count int `json:"count,omitempty"`
}

// Clone returns a deep copy of the request.
func (r *ImageRequest) Clone() *ImageRequest {
	if r == nil {
		return nil
	}
	cp := *r
	if len(r.References) > 0 {
		cp.References = slices.Clone(r.References)
	}
	return &cp
}

// ImageResponse carries generated images and optional text/usage metadata.
type ImageResponse struct {
	Images []Image `json:"images,omitempty"`
	Text   string  `json:"text,omitempty"`
	Usage  Usage   `json:"usage,omitempty"`
	Model  string  `json:"model,omitempty"`
	ID     string  `json:"id,omitempty"`
}

// ImageFactory builds an ImageGenerator for a dedicated image wire protocol.
type ImageFactory func(Config) (ImageGenerator, error)

var imageRegistry struct {
	mu sync.RWMutex
	m  map[API]ImageFactory
}

// RegisterImageAPI registers the generator factory for an image wire protocol.
// Driver packages call it from init so a blank import makes the protocol
// reachable through NewImageClient. Registering the same API twice panics.
func RegisterImageAPI(api API, f ImageFactory) {
	if f == nil {
		panic("ai: RegisterImageAPI with nil factory for " + string(api))
	}
	imageRegistry.mu.Lock()
	defer imageRegistry.mu.Unlock()
	if imageRegistry.m == nil {
		imageRegistry.m = make(map[API]ImageFactory)
	}
	if _, dup := imageRegistry.m[api]; dup {
		panic("ai: RegisterImageAPI called twice for " + string(api))
	}
	imageRegistry.m[api] = f
}

// RegisteredImageAPIs lists dedicated image protocols with a registered factory, sorted.
func RegisteredImageAPIs() []API {
	imageRegistry.mu.RLock()
	defer imageRegistry.mu.RUnlock()
	return slices.Sorted(maps.Keys(imageRegistry.m))
}

// ImageClient turns an ImageGenerator into a validated handle for one model.
type ImageClient struct {
	generator ImageGenerator
	model     Model
}

// NewImageClient builds an ImageClient for cfg. It first checks dedicated image
// protocols registered with RegisterImageAPI; if none matches, it constructs the
// regular chat Driver for cfg.Model.API and uses it if it implements
// ImageGenerator (for example Google Gemini and Vertex).
func NewImageClient(cfg Config) (*ImageClient, error) {
	if cfg.Model.ID == "" {
		return nil, fmt.Errorf("ai: model ID is required")
	}
	if cfg.Model.API == "" {
		return nil, fmt.Errorf("ai: model %q has no API set", cfg.Model.ID)
	}
	model := cfg.Model.Clone()
	cfg.Model = model

	imageRegistry.mu.RLock()
	f, ok := imageRegistry.m[cfg.Model.API]
	imageRegistry.mu.RUnlock()
	if ok {
		g, err := f(cfg)
		if err != nil {
			return nil, err
		}
		return &ImageClient{generator: g, model: model}, nil
	}

	d, err := newDriver(cfg)
	if err != nil {
		return nil, err
	}
	g, ok := d.(ImageGenerator)
	if !ok {
		return nil, &Error{
			Driver:  d.Name(),
			Kind:    KindUnsupported,
			Message: fmt.Sprintf("ai: driver %q does not support image generation", d.Name()),
		}
	}
	return &ImageClient{generator: g, model: model}, nil
}

// NewImageClientWithGenerator wraps an ImageGenerator and its Model metadata.
func NewImageClientWithGenerator(g ImageGenerator, m Model) *ImageClient {
	return &ImageClient{generator: g, model: m.Clone()}
}

// Model returns a detached copy of the model metadata bound to this client.
func (c *ImageClient) Model() Model { return c.model.Clone() }

// GenerateImage validates req and executes one image generation call.
func (c *ImageClient) GenerateImage(ctx context.Context, req *ImageRequest) (*ImageResponse, error) {
	return runImageGeneration(ctx, c.generator, c.model, req)
}

// GenerateImage runs an image generation call when this chat client's underlying
// driver also implements ImageGenerator (such as Google Gemini or Vertex).
func (c *Client) GenerateImage(ctx context.Context, req *ImageRequest) (*ImageResponse, error) {
	g, ok := c.driver.(ImageGenerator)
	if !ok {
		return nil, &Error{
			Driver:  c.driver.Name(),
			Kind:    KindUnsupported,
			Message: fmt.Sprintf("ai: driver %q does not support image generation", c.driver.Name()),
		}
	}
	return runImageGeneration(ctx, g, c.model, req)
}

func runImageGeneration(ctx context.Context, g ImageGenerator, model Model, req *ImageRequest) (*ImageResponse, error) {
	if req == nil || strings.TrimSpace(req.Prompt) == "" {
		return nil, &Error{
			Driver:  g.Name(),
			Kind:    KindInvalidRequest,
			Message: "image generation requires a non-empty prompt",
		}
	}
	if ctx.Err() != nil {
		return nil, &Error{Driver: g.Name(), Kind: KindCanceled, Err: ctx.Err()}
	}
	cp := req.Clone()
	if cp.Count <= 0 {
		cp.Count = 1
	}
	resp, err := g.GenerateImage(ctx, cp)
	if err != nil {
		return nil, err
	}
	if resp == nil {
		return nil, &Error{
			Driver:  g.Name(),
			Kind:    KindUnknown,
			Message: "provider returned an empty image response",
		}
	}
	if resp.Model == "" {
		resp.Model = model.ID
	}
	return resp, nil
}

// DetectImageMediaType sniffs the MIME type of raster image bytes from their
// file signature. It returns "" for unrecognized or non-raster formats (such as SVG).
func DetectImageMediaType(raw []byte) string {
	switch {
	case len(raw) >= 8 && bytes.Equal(raw[:8], []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}):
		return "image/png"
	case len(raw) >= 3 && raw[0] == 0xff && raw[1] == 0xd8 && raw[2] == 0xff:
		return "image/jpeg"
	case len(raw) >= 6 && (bytes.Equal(raw[:6], []byte("GIF87a")) || bytes.Equal(raw[:6], []byte("GIF89a"))):
		return "image/gif"
	case len(raw) >= 12 && bytes.Equal(raw[:4], []byte("RIFF")) && bytes.Equal(raw[8:12], []byte("WEBP")):
		return "image/webp"
	default:
		return ""
	}
}

// DecodeBase64Image decodes a raw base64 string or a base64 data: URL, verifies
// its raster signature, and returns an ai.Image with the verified MIME type.
func DecodeBase64Image(encoded, declaredMediaType string) (Image, error) {
	s := strings.TrimSpace(encoded)
	if s == "" {
		return Image{}, fmt.Errorf("empty image payload")
	}
	if strings.HasPrefix(s, "data:") {
		header, payload, ok := strings.Cut(s, ",")
		if !ok || !strings.Contains(strings.ToLower(header), ";base64") {
			return Image{}, fmt.Errorf("unsupported image data URL")
		}
		if declaredMediaType == "" {
			media := strings.TrimPrefix(header, "data:")
			media, _, _ = strings.Cut(media, ";")
			declaredMediaType = strings.TrimSpace(media)
		}
		s = strings.TrimSpace(payload)
	}
	raw, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		raw, err = base64.RawStdEncoding.DecodeString(s)
		if err != nil {
			return Image{}, fmt.Errorf("invalid base64 image data: %w", err)
		}
	}
	mediaType := DetectImageMediaType(raw)
	if mediaType == "" {
		declared := strings.ToLower(strings.TrimSpace(declaredMediaType))
		if declared == "image/jpg" {
			declared = "image/jpeg"
		}
		switch declared {
		case "image/png", "image/jpeg", "image/gif", "image/webp":
			mediaType = declared
		default:
			return Image{}, fmt.Errorf("unsupported or unrecognized image media type")
		}
	}
	return Image{
		MediaType: mediaType,
		Data:      base64.StdEncoding.EncodeToString(raw),
	}, nil
}
