// Package google implements the Google Gemini Live (BidiGenerateContent)
// WebSocket driver for pkg/realtime, supporting both the Gemini API and
// Google Cloud Vertex AI.
//
//	import _ "github.com/genai-io/sdk-go/pkg/realtime/driver/google"
package google

import (
	"cmp"
	"context"
	"fmt"
	"net/http"
	"net/url"
	"strings"

	"golang.org/x/oauth2/google"

	"github.com/genai-io/sdk-go/pkg/realtime"
)

const (
	// DefaultModel is the default Gemini API native-audio Live model.
	DefaultModel = "gemini-2.5-flash-native-audio-preview-12-2025"
	// DefaultVertexModel is the default Vertex AI native-audio Live model.
	DefaultVertexModel = "gemini-live-2.5-flash-native-audio"
	// DefaultVertexRegion is the default Vertex AI region when none is set.
	DefaultVertexRegion = "us-central1"

	defaultGeminiHost  = "wss://generativelanguage.googleapis.com"
	geminiLivePath     = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
	vertexLivePath     = "/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent"
	cloudPlatformScope = "https://www.googleapis.com/auth/cloud-platform"
)

func init() {
	realtime.Register(realtime.ProtocolGoogleLive, func() realtime.Client { return New() })
	realtime.Register(realtime.ProtocolGoogleVertexLive, func() realtime.Client { return NewVertex() })
}

// Client opens Google Gemini Live bidirectional WebSocket sessions.
type Client struct {
	protocol realtime.Protocol
}

// New returns a Client targeting the Google Gemini API Live endpoint.
func New() *Client {
	return &Client{protocol: realtime.ProtocolGoogleLive}
}

// NewVertex returns a Client targeting the Google Cloud Vertex AI Live endpoint.
func NewVertex() *Client {
	return &Client{protocol: realtime.ProtocolGoogleVertexLive}
}

// Connect establishes a Gemini Live WebSocket session and completes the
// initial setup handshake before returning.
func (c *Client) Connect(ctx context.Context, cfg realtime.Config) (realtime.Session, error) {
	proto := cmp.Or(cfg.Protocol, c.protocol, realtime.ProtocolGoogleLive)
	isVertex := proto == realtime.ProtocolGoogleVertexLive || cfg.Vertex != nil
	if isVertex {
		proto = realtime.ProtocolGoogleVertexLive
	}

	endpoint, modelResource, headers, err := resolveEndpoint(ctx, proto, isVertex, cfg)
	if err != nil {
		return nil, err
	}
	setupMsg := buildSetupMessage(modelResource, cfg)
	audioMIME := resolveInputAudioMIME(cfg.InputAudio)
	return dialSession(ctx, proto, endpoint, headers, cfg.HTTPClient, setupMsg, audioMIME, cfg.ManualVAD)
}

func resolveInputAudioMIME(f realtime.AudioFormat) string {
	if m := strings.TrimSpace(f.MIMEType); m != "" {
		return m
	}
	if f.SampleRate > 0 {
		return fmt.Sprintf("audio/pcm;rate=%d", f.SampleRate)
	}
	return realtime.DefaultInputAudioFormat.MIMEType
}

func resolveEndpoint(ctx context.Context, proto realtime.Protocol, isVertex bool, cfg realtime.Config) (endpoint, modelResource string, headers http.Header, err error) {
	headers = http.Header{}
	for k, vals := range cfg.Headers {
		for _, v := range vals {
			headers.Add(k, v)
		}
	}

	if isVertex {
		if cfg.Vertex == nil || strings.TrimSpace(cfg.Vertex.Project) == "" {
			return "", "", nil, &realtime.Error{
				Protocol: proto,
				Code:     "auth",
				Message:  "Vertex AI realtime requires Vertex.Project",
			}
		}
		project := strings.TrimSpace(cfg.Vertex.Project)
		region := cmp.Or(strings.TrimSpace(cfg.Vertex.Region), DefaultVertexRegion)

		if headers.Get("Authorization") == "" {
			var token string
			if cfg.Vertex.TokenFunc != nil {
				var tokErr error
				token, tokErr = cfg.Vertex.TokenFunc(ctx)
				if tokErr != nil {
					return "", "", nil, &realtime.Error{
						Protocol: proto,
						Code:     "auth",
						Message:  "failed to obtain Google OAuth2 access token",
						Err:      tokErr,
					}
				}
			} else {
				creds, credErr := google.FindDefaultCredentials(ctx, cloudPlatformScope)
				if credErr != nil {
					return "", "", nil, &realtime.Error{
						Protocol: proto,
						Code:     "auth",
						Message:  "Google Application Default Credentials unavailable",
						Err:      credErr,
					}
				}
				tok, tokErr := creds.TokenSource.Token()
				if tokErr != nil {
					return "", "", nil, &realtime.Error{
						Protocol: proto,
						Code:     "auth",
						Message:  "failed to mint Google OAuth2 access token",
						Err:      tokErr,
					}
				}
				token = tok.AccessToken
			}
			token = strings.TrimSpace(token)
			if token == "" {
				return "", "", nil, &realtime.Error{
					Protocol: proto,
					Code:     "auth",
					Message:  "Google OAuth2 access token is empty",
				}
			}
			headers.Set("Authorization", "Bearer "+token)
		}

		base := strings.TrimSpace(cfg.BaseURL)
		if base == "" {
			base = vertexWSHost(region)
		}
		endpoint, err = normalizeWSURL(base, vertexLivePath)
		if err != nil {
			return "", "", nil, &realtime.Error{Protocol: proto, Message: "invalid BaseURL", Err: err}
		}

		model := cmp.Or(strings.TrimSpace(cfg.Model), DefaultVertexModel)
		modelResource = formatVertexModel(project, region, model)
		return endpoint, modelResource, headers, nil
	}

	if key := strings.TrimSpace(cfg.APIKey); key != "" {
		headers.Set("x-goog-api-key", key)
	}
	if headers.Get("x-goog-api-key") == "" && headers.Get("Authorization") == "" && strings.TrimSpace(cfg.BaseURL) == "" {
		return "", "", nil, &realtime.Error{
			Protocol: proto,
			Code:     "auth",
			Message:  "Gemini Live requires APIKey or Authorization header",
		}
	}

	base := cmp.Or(strings.TrimSpace(cfg.BaseURL), defaultGeminiHost)
	endpoint, err = normalizeWSURL(base, geminiLivePath)
	if err != nil {
		return "", "", nil, &realtime.Error{Protocol: proto, Message: "invalid BaseURL", Err: err}
	}

	model := cmp.Or(strings.TrimSpace(cfg.Model), DefaultModel)
	if !strings.HasPrefix(model, "models/") {
		model = "models/" + model
	}
	return endpoint, model, headers, nil
}

func vertexWSHost(region string) string {
	if strings.EqualFold(region, "global") {
		return "wss://aiplatform.googleapis.com"
	}
	return fmt.Sprintf("wss://%s-aiplatform.googleapis.com", region)
}

func formatVertexModel(project, region, model string) string {
	if strings.HasPrefix(model, "projects/") {
		return model
	}
	model = strings.TrimPrefix(model, "models/")
	return fmt.Sprintf("projects/%s/locations/%s/publishers/google/models/%s", project, region, model)
}

func normalizeWSURL(base, defaultPath string) (string, error) {
	u, err := url.Parse(base)
	if err != nil {
		return "", err
	}
	u.Scheme = strings.ToLower(u.Scheme)
	switch u.Scheme {
	case "https":
		u.Scheme = "wss"
	case "http":
		u.Scheme = "ws"
	case "wss", "ws":
	default:
		return "", fmt.Errorf("unsupported URL scheme %q", u.Scheme)
	}
	if u.Host == "" {
		return "", fmt.Errorf("missing host in URL %q", base)
	}
	switch {
	case u.Path == "" || u.Path == "/":
		u.Path = defaultPath
	case strings.Contains(u.Path, "/ws/"):
		// Caller already provided an explicit WebSocket service path.
	case strings.HasSuffix(u.Path, "/ws"):
		u.Path = strings.TrimSuffix(u.Path, "/ws") + defaultPath
	default:
		u.Path = strings.TrimSuffix(u.Path, "/") + defaultPath
	}
	return u.String(), nil
}

func buildSetupMessage(modelResource string, cfg realtime.Config) clientMessage {
	modalities := cfg.Modalities
	if len(modalities) == 0 {
		modalities = []string{"AUDIO"}
	}
	genCfg := &bidiGenerationConfig{
		ResponseModalities: append([]string(nil), modalities...),
	}
	if voice := strings.TrimSpace(cfg.Voice); voice != "" {
		genCfg.SpeechConfig = &speechConfig{
			VoiceConfig: &voiceConfig{
				PrebuiltVoiceConfig: &prebuiltVoiceConfig{VoiceName: voice},
			},
		}
	}

	setup := &bidiSetup{
		Model:            modelResource,
		GenerationConfig: genCfg,
	}
	if prompt := strings.TrimSpace(cfg.SystemPrompt); prompt != "" {
		setup.SystemInstruction = &bidiContent{
			Parts: []*bidiPart{{Text: prompt}},
		}
	}
	if len(cfg.Tools) > 0 {
		decls := make([]*bidiFunctionDeclaration, 0, len(cfg.Tools))
		for _, t := range cfg.Tools {
			decls = append(decls, &bidiFunctionDeclaration{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  toGeminiSchema(t.Parameters),
			})
		}
		setup.Tools = []*bidiTool{{FunctionDeclarations: decls}}
	}
	if !cfg.DisableInputTranscription {
		setup.InputAudioTranscription = &audioTranscriptionCfg{}
	}
	if !cfg.DisableOutputTranscription {
		setup.OutputAudioTranscription = &audioTranscriptionCfg{}
	}
	if cfg.ManualVAD {
		setup.RealtimeInputConfig = &realtimeInputConfig{
			AutomaticActivityDetection: &automaticActivityDetection{Disabled: true},
		}
	}
	if cfg.EnableSessionResumption || strings.TrimSpace(cfg.ResumptionHandle) != "" {
		setup.SessionResumption = &sessionResumptionCfg{
			Handle: strings.TrimSpace(cfg.ResumptionHandle),
		}
	}
	return clientMessage{Setup: setup}
}

// toGeminiSchema translates a standard JSON Schema object into the OpenAPI-style
// Schema subset accepted by Gemini Live's BidiGenerateContent FunctionDeclaration.parameters
// (which ignores parametersJsonSchema on v1beta Live endpoints).
func toGeminiSchema(raw map[string]any) map[string]any {
	if len(raw) == 0 {
		return nil
	}
	out := make(map[string]any)

	if typ, ok := raw["type"].(string); ok && typ != "" {
		out["type"] = strings.ToUpper(typ)
	} else if types, ok := raw["type"].([]any); ok {
		for _, entry := range types {
			s, _ := entry.(string)
			if strings.EqualFold(s, "null") {
				out["nullable"] = true
			} else if s != "" && out["type"] == nil {
				out["type"] = strings.ToUpper(s)
			}
		}
	}
	if desc, ok := raw["description"].(string); ok && desc != "" {
		out["description"] = desc
	}
	if format, ok := raw["format"].(string); ok && format != "" {
		out["format"] = format
	}
	if nullable, ok := raw["nullable"].(bool); ok && nullable {
		out["nullable"] = true
	}
	if enumVal, ok := raw["enum"]; ok {
		out["enum"] = enumVal
	}
	if props, ok := raw["properties"].(map[string]any); ok && len(props) > 0 {
		converted := make(map[string]any, len(props))
		for k, v := range props {
			if sub, ok := v.(map[string]any); ok {
				if cs := toGeminiSchema(sub); len(cs) > 0 {
					converted[k] = cs
				}
			}
		}
		if len(converted) > 0 {
			out["properties"] = converted
		}
	}
	if items, ok := raw["items"].(map[string]any); ok {
		if cs := toGeminiSchema(items); len(cs) > 0 {
			out["items"] = cs
		}
	}
	switch req := raw["required"].(type) {
	case []string:
		if len(req) > 0 {
			out["required"] = append([]string(nil), req...)
		}
	case []any:
		var list []string
		for _, v := range req {
			if s, ok := v.(string); ok && s != "" {
				list = append(list, s)
			}
		}
		if len(list) > 0 {
			out["required"] = list
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

var _ realtime.Client = (*Client)(nil)
