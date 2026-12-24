package ai_test

import (
	"context"
	"encoding/base64"
	"testing"

	"github.com/genai-io/sdk-go/pkg/ai"
)

// Minimal valid 1x1 PNG header/bytes for magic-byte detection tests.
var samplePNGBytes = []byte{
	0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n',
	0x00, 0x00, 0x00, 0x0d, 'I', 'H', 'D', 'R',
}

func TestDetectImageMediaType(t *testing.T) {
	cases := []struct {
		name string
		raw  []byte
		want string
	}{
		{"png", samplePNGBytes, "image/png"},
		{"jpeg", []byte{0xff, 0xd8, 0xff, 0xe0}, "image/jpeg"},
		{"gif89", []byte("GIF89a\x01\x00"), "image/gif"},
		{"webp", []byte("RIFF\x00\x00\x00\x00WEBP"), "image/webp"},
		{"svg", []byte("<svg></svg>"), ""},
		{"empty", nil, ""},
	}
	for _, tc := range cases {
		if got := ai.DetectImageMediaType(tc.raw); got != tc.want {
			t.Errorf("%s: DetectImageMediaType = %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestDecodeBase64Image(t *testing.T) {
	b64 := base64.StdEncoding.EncodeToString(samplePNGBytes)

	img, err := ai.DecodeBase64Image("data:image/jpeg;base64,"+b64, "")
	if err != nil {
		t.Fatalf("DecodeBase64Image error = %v", err)
	}
	// Magic bytes win over mislabeled data URL header.
	if img.MediaType != "image/png" || img.Data != b64 {
		t.Fatalf("got %+v, want image/png", img)
	}

	if _, err := ai.DecodeBase64Image(base64.StdEncoding.EncodeToString([]byte("<svg/>")), "image/svg+xml"); err == nil {
		t.Fatal("expected error for SVG payload")
	}
}

type stubImageGenerator struct {
	got *ai.ImageRequest
}

func (s *stubImageGenerator) Name() string { return "stub-image" }
func (s *stubImageGenerator) GenerateImage(_ context.Context, req *ai.ImageRequest) (*ai.ImageResponse, error) {
	s.got = req
	return &ai.ImageResponse{
		Images: []ai.Image{{MediaType: "image/png", Data: base64.StdEncoding.EncodeToString(samplePNGBytes)}},
	}, nil
}

func TestImageClientValidationAndDefaults(t *testing.T) {
	stub := &stubImageGenerator{}
	client := ai.NewImageClientWithGenerator(stub, ai.Model{ID: "img-v1"})

	if _, err := client.GenerateImage(context.Background(), &ai.ImageRequest{Prompt: "   "}); !ai.IsKind(err, ai.KindInvalidRequest) {
		t.Fatalf("empty prompt err = %v, want KindInvalidRequest", err)
	}

	resp, err := client.GenerateImage(context.Background(), &ai.ImageRequest{Prompt: "a fox"})
	if err != nil {
		t.Fatalf("GenerateImage error = %v", err)
	}
	if stub.got.Count != 1 {
		t.Fatalf("default Count = %d, want 1", stub.got.Count)
	}
	if resp.Model != "img-v1" || len(resp.Images) != 1 {
		t.Fatalf("unexpected response: %+v", resp)
	}
}
