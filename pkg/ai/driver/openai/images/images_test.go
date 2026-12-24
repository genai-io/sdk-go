package images_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/genai-io/sdk-go/pkg/ai"
	_ "github.com/genai-io/sdk-go/pkg/ai/driver/openai/images"
)

var pngSample = []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0x00, 0x00, 0x00, 0x0d}

func TestOpenAIGPTImageGeneration(t *testing.T) {
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/images/generations" {
			t.Errorf("path = %q, want /images/generations", r.URL.Path)
		}
		if r.Header.Get("Authorization") != "Bearer sk-test" {
			t.Errorf("auth header = %q", r.Header.Get("Authorization"))
		}
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Fatal(err)
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"output_format": "png",
			"data": []any{
				map[string]any{
					"b64_json":       base64.StdEncoding.EncodeToString(pngSample),
					"revised_prompt": "A watercolor fox in snow",
				},
			},
			"usage": map[string]any{"input_tokens": 18, "output_tokens": 1056},
		})
	}))
	defer srv.Close()

	client, err := ai.NewImageClient(ai.Config{
		Model:      ai.Model{ID: "gpt-image-1", API: ai.APIOpenAIImages, BaseURL: srv.URL},
		APIKey:     "sk-test",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatalf("NewImageClient error = %v", err)
	}

	resp, err := client.GenerateImage(context.Background(), &ai.ImageRequest{
		Prompt:      "watercolor fox",
		AspectRatio: "16:9",
		Quality:     "high",
	})
	if err != nil {
		t.Fatalf("GenerateImage error = %v", err)
	}
	if _, hasRespFmt := gotBody["response_format"]; hasRespFmt {
		t.Fatalf("gpt-image-1 must not send response_format: %+v", gotBody)
	}
	if gotBody["size"] != "1536x1024" || gotBody["quality"] != "high" {
		t.Fatalf("unexpected params: %+v", gotBody)
	}
	if len(resp.Images) != 1 || resp.Images[0].MediaType != "image/png" {
		t.Fatalf("unexpected images: %+v", resp.Images)
	}
	if resp.Text != "A watercolor fox in snow" || resp.Usage.Input != 18 || resp.Usage.Output != 1056 {
		t.Fatalf("unexpected response metadata: %+v", resp)
	}
}

func TestOpenAIImageEditMultipartAndNoRetry(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.URL.Path != "/images/edits" {
			t.Errorf("path = %q, want /images/edits", r.URL.Path)
		}
		if !strings.HasPrefix(r.Header.Get("Content-Type"), "multipart/form-data;") {
			t.Errorf("expected multipart form, got %q", r.Header.Get("Content-Type"))
		}
		if err := r.ParseMultipartForm(4 << 20); err != nil {
			t.Fatal(err)
		}
		if len(r.MultipartForm.File["image[]"]) != 2 {
			t.Errorf("expected 2 image[] parts, got %d", len(r.MultipartForm.File["image[]"]))
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data": []any{map[string]any{"b64_json": base64.StdEncoding.EncodeToString(pngSample)}},
		})
	}))
	defer srv.Close()

	client, err := ai.NewImageClient(ai.Config{
		Model:      ai.Model{ID: "gpt-image-1", API: ai.APIOpenAIImages, BaseURL: srv.URL},
		APIKey:     "sk-test",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	b64 := base64.StdEncoding.EncodeToString(pngSample)
	resp, err := client.GenerateImage(context.Background(), &ai.ImageRequest{
		Prompt: "combine both styles",
		References: []ai.Image{
			{MediaType: "image/png", Data: b64, FileName: "a.png"},
			{MediaType: "image/png", Data: b64, FileName: "b.png"},
		},
	})
	if err != nil {
		t.Fatalf("GenerateImage edit error = %v", err)
	}
	if len(resp.Images) != 1 || calls.Load() != 1 {
		t.Fatalf("images=%d calls=%d", len(resp.Images), calls.Load())
	}
}

func TestOpenAIImagesClassifiesRateLimitWithoutRetry(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusTooManyRequests)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error": map[string]any{"message": "rate limit exceeded", "code": "rate_limit_exceeded"},
		})
	}))
	defer srv.Close()

	client, err := ai.NewImageClient(ai.Config{
		Model:      ai.Model{ID: "dall-e-3", API: ai.APIOpenAIImages, BaseURL: srv.URL},
		APIKey:     "sk-test",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = client.GenerateImage(context.Background(), &ai.ImageRequest{Prompt: "fox"})
	if !ai.IsKind(err, ai.KindRateLimit) || calls.Load() != 1 {
		t.Fatalf("err=%v calls=%d, want KindRateLimit with 1 call", err, calls.Load())
	}
}
