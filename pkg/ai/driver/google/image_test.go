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

func TestGoogleToolResultImagesWireShape(t *testing.T) {
	pngB64 := base64.StdEncoding.EncodeToString([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})
	history := []ai.Message{
		ai.UserMessage("draw a fox"),
		{Role: ai.RoleAssistant, Content: ai.Content{
			ai.ToolCallBlock(ai.ToolCall{ID: "call_1", Name: "GenerateImage", Input: `{"prompt":"fox"}`}),
		}},
		ai.ToolResultsMessage(ai.ToolResult{
			ToolCallID: "call_1",
			ToolName:   "GenerateImage",
			Content: ai.Content{
				ai.TextBlock("saved to tmp/fox.png"),
				ai.ImageBlock(ai.Image{MediaType: "image/png", Data: pngB64}),
			},
		}),
	}

	run := func(t *testing.T, modelID string) map[string]any {
		t.Helper()
		var got map[string]any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
				t.Fatal(err)
			}
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"nice fox\"}]},\"finishReason\":\"STOP\"}]}\n\n"))
		}))
		defer srv.Close()

		c, err := ai.New(ai.Config{
			Model: ai.Model{
				ID:      modelID,
				API:     ai.APIGoogleGenAI,
				BaseURL: srv.URL,
				Input:   []ai.Modality{ai.ModalityText, ai.ModalityImage},
			},
			APIKey:     "k",
			HTTPClient: srv.Client(),
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := c.Complete(context.Background(), history); err != nil {
			t.Fatalf("Complete(%s) error = %v", modelID, err)
		}
		return got
	}

	// Gemini 4 embeds tool-result images directly in functionResponse.parts.
	body4 := run(t, "gemini-4-neon")
	contents4 := body4["contents"].([]any)
	if len(contents4) != 3 {
		t.Fatalf("gemini-4 contents len = %d, want 3", len(contents4))
	}
	fr4 := contents4[2].(map[string]any)["parts"].([]any)[0].(map[string]any)["functionResponse"].(map[string]any)
	frParts, ok := fr4["parts"].([]any)
	if !ok || len(frParts) != 1 {
		t.Fatalf("gemini-4 functionResponse.parts = %#v, want 1 inlineData part", fr4["parts"])
	}

	// Gemini 2.5 sends tool-result images in a trailing user message.
	body25 := run(t, "gemini-2.5-pro")
	contents25 := body25["contents"].([]any)
	if len(contents25) != 4 {
		t.Fatalf("gemini-2.5 contents len = %d, want 4 (trailing user image turn)", len(contents25))
	}
	fr25 := contents25[2].(map[string]any)["parts"].([]any)[0].(map[string]any)["functionResponse"].(map[string]any)
	if _, hasParts := fr25["parts"]; hasParts {
		t.Fatalf("gemini-2.5 should not send functionResponse.parts: %#v", fr25)
	}
	tailParts := contents25[3].(map[string]any)["parts"].([]any)
	if len(tailParts) != 2 {
		t.Fatalf("gemini-2.5 trailing user parts = %d, want 2 (label + inlineData)", len(tailParts))
	}
}
