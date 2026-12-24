package images_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/genai-io/sdk-go/pkg/ai"
	_ "github.com/genai-io/sdk-go/pkg/ai/driver/openrouter/images"
)

var pngSample = []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0x00, 0x00, 0x00, 0x0d}

func TestOpenRouterDedicatedImages(t *testing.T) {
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/images" {
			t.Errorf("path = %q, want /images", r.URL.Path)
		}
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Fatal(err)
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data":  []any{map[string]any{"b64_json": base64.StdEncoding.EncodeToString(pngSample), "media_type": "image/png"}},
			"usage": map[string]any{"input_tokens": 12, "output_tokens": 500},
		})
	}))
	defer srv.Close()

	client, err := ai.NewImageClient(ai.Config{
		Model:      ai.Model{ID: "black-forest-labs/flux.2-pro", API: ai.APIOpenRouterImages, BaseURL: srv.URL},
		APIKey:     "or-key",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	resp, err := client.GenerateImage(context.Background(), &ai.ImageRequest{
		Prompt:      "snowy mountain",
		AspectRatio: "16:9",
		Size:        "2K",
	})
	if err != nil {
		t.Fatalf("GenerateImage error = %v", err)
	}
	if gotBody["aspect_ratio"] != "16:9" || gotBody["resolution"] != "2K" {
		t.Fatalf("unexpected body: %+v", gotBody)
	}
	if len(resp.Images) != 1 || resp.Images[0].MediaType != "image/png" || resp.Usage.Output != 500 {
		t.Fatalf("unexpected resp: %+v", resp)
	}
}

func TestOpenRouterChatImages(t *testing.T) {
	b64 := base64.StdEncoding.EncodeToString(pngSample)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("path = %q, want /chat/completions", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "gen-1",
			"choices": []any{
				map[string]any{
					"finish_reason": "stop",
					"message": map[string]any{
						"content": "Done!",
						"images": []any{
							map[string]any{"image_url": map[string]any{"url": "data:image/png;base64," + b64}},
						},
					},
				},
			},
			"usage": map[string]any{"prompt_tokens": 20, "completion_tokens": 300},
		})
	}))
	defer srv.Close()

	client, err := ai.NewImageClient(ai.Config{
		Model:      ai.Model{ID: "google/gemini-2.5-flash-image", API: ai.APIOpenRouterChatImages, BaseURL: srv.URL},
		APIKey:     "or-key",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	resp, err := client.GenerateImage(context.Background(), &ai.ImageRequest{
		Prompt:      "red fox",
		AspectRatio: "1:1",
		Size:        "1K",
	})
	if err != nil {
		t.Fatalf("GenerateImage error = %v", err)
	}
	if resp.ID != "gen-1" || resp.Text != "Done!" || len(resp.Images) != 1 || resp.Usage.Input != 20 {
		t.Fatalf("unexpected resp: %+v", resp)
	}
}
