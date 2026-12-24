package google_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/genai-io/sdk-go/pkg/ai"
	_ "github.com/genai-io/sdk-go/pkg/ai/driver/google"
)

func TestGoogleGenerateImageAndSkipThoughtDrafts(t *testing.T) {
	pngBytes := []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0x00, 0x00, 0x00, 0x0d}
	draftBytes := []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0xde, 0xad, 0xbe, 0xef}

	var gotPath string
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		if r.Header.Get("x-goog-api-key") != "test-key" {
			t.Errorf("missing api key header")
		}
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Fatal(err)
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"responseId": "resp-img-1",
			"candidates": []any{
				map[string]any{
					"finishReason": "STOP",
					"content": map[string]any{
						"role": "model",
						"parts": []any{
							map[string]any{"thought": true, "text": "planning layout"},
							map[string]any{"thought": true, "inlineData": map[string]any{"mimeType": "image/png", "data": base64.StdEncoding.EncodeToString(draftBytes)}},
							map[string]any{"text": "Here is the fox."},
							map[string]any{"inlineData": map[string]any{"mimeType": "image/png", "data": base64.StdEncoding.EncodeToString(pngBytes)}},
						},
					},
				},
			},
			"usageMetadata": map[string]any{
				"promptTokenCount":     42,
				"candidatesTokenCount": 1290,
				"thoughtsTokenCount":   100,
			},
		})
	}))
	defer srv.Close()

	client, err := ai.NewImageClient(ai.Config{
		Model: ai.Model{
			ID:      "gemini-2.5-flash-image",
			API:     ai.APIGoogleGenAI,
			BaseURL: srv.URL,
		},
		APIKey:     "test-key",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatalf("NewImageClient error = %v", err)
	}

	resp, err := client.GenerateImage(context.Background(), &ai.ImageRequest{
		Prompt:      "Add snow to this fox",
		References:  []ai.Image{{MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(pngBytes)}},
		AspectRatio: "16:9",
		Size:        "2K",
	})
	if err != nil {
		t.Fatalf("GenerateImage error = %v", err)
	}
	if gotPath != "/v1beta/models/gemini-2.5-flash-image:generateContent" {
		t.Fatalf("request path = %q", gotPath)
	}
	genCfg := gotBody["generationConfig"].(map[string]any)
	imgCfg := genCfg["imageConfig"].(map[string]any)
	if imgCfg["aspectRatio"] != "16:9" || imgCfg["imageSize"] != "2K" {
		t.Fatalf("unexpected imageConfig: %+v", imgCfg)
	}
	if len(resp.Images) != 1 {
		t.Fatalf("len(Images) = %d, want 1 (thought draft must be skipped)", len(resp.Images))
	}
	if resp.Images[0].Data != base64.StdEncoding.EncodeToString(pngBytes) {
		t.Fatalf("wrong image returned (got thought draft?)")
	}
	if resp.Text != "Here is the fox." {
		t.Fatalf("Text = %q, want %q", resp.Text, "Here is the fox.")
	}
	if resp.Usage.Input != 42 || resp.Usage.Output != 1390 || resp.Usage.Reasoning != 100 {
		t.Fatalf("unexpected usage: %+v", resp.Usage)
	}
}

func TestGoogleGenerateImageBlockedPrompt(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"promptFeedback": map[string]any{
				"blockReason":        "SAFETY",
				"blockReasonMessage": "blocked by policy",
			},
		})
	}))
	defer srv.Close()

	client, err := ai.NewImageClient(ai.Config{
		Model:      ai.Model{ID: "gemini-2.5-flash-image", API: ai.APIGoogleGenAI, BaseURL: srv.URL},
		APIKey:     "k",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = client.GenerateImage(context.Background(), &ai.ImageRequest{Prompt: "blocked"})
	if !ai.IsKind(err, ai.KindInvalidRequest) {
		t.Fatalf("err = %v, want KindInvalidRequest", err)
	}
}
