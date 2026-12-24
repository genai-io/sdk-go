package google

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/genai-io/sdk-go/pkg/ai"
)

var _ ai.ImageGenerator = (*driver)(nil)

// GenerateImage calls Gemini's non-streaming :generateContent endpoint with
// IMAGE output modality enabled. Works for both Gemini API and Vertex AI.
func (d *driver) GenerateImage(ctx context.Context, req *ai.ImageRequest) (*ai.ImageResponse, error) {
	parts := make([]*part, 0, len(req.References)+1)
	for i, ref := range req.References {
		raw, err := base64.StdEncoding.DecodeString(strings.TrimSpace(ref.Data))
		if err != nil {
			return nil, &ai.Error{
				Driver:  string(d.api),
				Kind:    ai.KindInvalidRequest,
				Message: fmt.Sprintf("reference image #%d has invalid base64: %v", i+1, err),
			}
		}
		mediaType := strings.TrimSpace(ref.MediaType)
		if mediaType == "" {
			mediaType = ai.DetectImageMediaType(raw)
		}
		if mediaType == "" {
			mediaType = "image/png"
		}
		parts = append(parts, &part{
			InlineData: &blob{MIMEType: mediaType, Data: raw},
		})
	}
	parts = append(parts, &part{Text: req.Prompt})

	genCfg := &generationConfig{
		ResponseModalities: []string{"TEXT", "IMAGE"},
	}
	if req.Count > 1 {
		genCfg.CandidateCount = int32(req.Count)
	}
	if req.AspectRatio != "" || req.Size != "" {
		genCfg.ImageConfig = &imageConfig{
			AspectRatio: strings.TrimSpace(req.AspectRatio),
			ImageSize:   strings.TrimSpace(req.Size),
		}
	}

	body := &generateRequest{
		Contents: []*content{{
			Role:  "user",
			Parts: parts,
		}},
		GenerationConfig: genCfg,
	}

	res, err := d.post(ctx, d.methodURL("generateContent", ""), body)
	if err != nil {
		return nil, d.fail.Wrap(err)
	}
	defer func() { _ = res.Body.Close() }()

	var out generateResponse
	if err := json.NewDecoder(res.Body).Decode(&out); err != nil {
		return nil, d.fail.Wrap(err)
	}

	if out.PromptFeedback != nil && out.PromptFeedback.BlockReason != "" {
		msg := out.PromptFeedback.BlockReason
		if detail := strings.TrimSpace(out.PromptFeedback.BlockReasonMessage); detail != "" {
			msg += ": " + detail
		}
		return nil, &ai.Error{
			Driver:  string(d.api),
			Kind:    ai.KindInvalidRequest,
			Code:    out.PromptFeedback.BlockReason,
			Message: "prompt blocked (" + msg + ")",
		}
	}

	resp := &ai.ImageResponse{
		Model: d.model.ID,
		ID:    out.ResponseID,
	}
	if u := out.UsageMetadata; u != nil {
		cached := int(u.CachedContentTokenCount)
		fresh := max(0, int(u.PromptTokenCount)-cached)
		reasoning := int(u.ThoughtsTokenCount)
		resp.Usage = ai.Usage{
			Input:     fresh,
			Output:    int(u.CandidatesTokenCount) + reasoning,
			Reasoning: reasoning,
			CacheRead: cached,
		}
	}

	var texts []string
	var lastBlockReason string
	for _, cand := range out.Candidates {
		if cand == nil {
			continue
		}
		if cand.FinishReason != "" && cand.FinishReason != "STOP" {
			lastBlockReason = cand.FinishReason
		}
		if cand.Content == nil {
			continue
		}
		for _, p := range cand.Content.Parts {
			if p == nil || p.Thought {
				// Skip intermediate reasoning drafts emitted by thinking image models.
				continue
			}
			if p.InlineData != nil && len(p.InlineData.Data) > 0 {
				mt := ai.DetectImageMediaType(p.InlineData.Data)
				if mt == "" {
					mt = strings.TrimSpace(p.InlineData.MIMEType)
				}
				if mt == "" {
					mt = "image/png"
				}
				resp.Images = append(resp.Images, ai.Image{
					MediaType: mt,
					Data:      base64.StdEncoding.EncodeToString(p.InlineData.Data),
				})
			} else if t := strings.TrimSpace(p.Text); t != "" {
				texts = append(texts, t)
			}
		}
	}
	resp.Text = strings.Join(texts, "\n")

	if len(resp.Images) == 0 {
		msg := "provider returned no images"
		if lastBlockReason != "" {
			msg = fmt.Sprintf("provider returned no images (finishReason: %s)", lastBlockReason)
		}
		if resp.Text != "" {
			msg += ": " + resp.Text
		}
		return nil, &ai.Error{
			Driver:  string(d.api),
			Kind:    ai.KindInvalidRequest,
			Code:    lastBlockReason,
			Message: msg,
		}
	}
	return resp, nil
}
