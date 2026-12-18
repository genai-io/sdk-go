// Package vertex serves Claude models through Google Cloud Vertex AI.
//
//	import _ "github.com/genai-io/sdk-go/pkg/ai/driver/anthropic/vertex"
package vertex

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"golang.org/x/oauth2"
	"golang.org/x/oauth2/google"

	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/driver/anthropic"
)

const (
	name               = string(ai.APIAnthropicVertex)
	cloudPlatformScope = "https://www.googleapis.com/auth/cloud-platform"
	vertexVersion      = "vertex-2023-10-16"
)

func init() { ai.RegisterAPI(ai.APIAnthropicVertex, New) }

// New builds a driver from a Config. The GCP project and region come from
// Config.Vertex; package ai/auth fills it in from the environment.
func New(cfg ai.Config) (ai.Driver, error) {
	if cfg.Vertex == nil || cfg.Vertex.Project == "" {
		return nil, &ai.Error{
			Driver:  name,
			Kind:    ai.KindAuth,
			Message: "no Google Cloud project: set Config.Vertex, or use auth.Config to read it from the environment",
		}
	}
	project, region := cfg.Vertex.Project, cmp.Or(cfg.Vertex.Region, ai.VertexDefaultRegion)

	creds, err := google.FindDefaultCredentials(context.Background(), cloudPlatformScope)
	if err != nil {
		return nil, &ai.Error{
			Driver:  name,
			Kind:    ai.KindAuth,
			Message: fmt.Sprintf("Google Application Default Credentials are unavailable: %v", err),
		}
	}

	client := cmp.Or(cfg.HTTPClient, http.DefaultClient)
	authed := *client
	authed.Transport = &vertexTransport{
		base: &oauth2.Transport{
			Base:   client.Transport,
			Source: creds.TokenSource,
		},
		project: project,
		region:  region,
	}
	cfg.HTTPClient = &authed
	cfg.APIKey = ""

	return anthropic.NewDeployment(cfg, ai.APIAnthropicVertex, anthropic.WithDefaultBaseURL(baseURL(region)))
}

func baseURL(region string) string {
	switch region {
	case ai.VertexDefaultRegion:
		return "https://aiplatform.googleapis.com"
	case "us":
		return "https://aiplatform.us.rep.googleapis.com"
	case "eu":
		return "https://aiplatform.eu.rep.googleapis.com"
	default:
		return fmt.Sprintf("https://%s-aiplatform.googleapis.com", region)
	}
}

type vertexTransport struct {
	base    http.RoundTripper
	project string
	region  string
}

func (t *vertexTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	req := r.Clone(r.Context())
	if req.Body != nil {
		raw, err := io.ReadAll(req.Body)
		_ = req.Body.Close()
		if err != nil {
			return nil, err
		}
		var payload map[string]any
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.UseNumber()
		if err := dec.Decode(&payload); err == nil && payload != nil {
			if _, ok := payload["anthropic_version"]; !ok {
				payload["anthropic_version"] = vertexVersion
			}
			if req.Method == http.MethodPost {
				switch {
				case strings.HasSuffix(req.URL.Path, "/v1/messages"):
					model, _ := payload["model"].(string)
					stream, _ := payload["stream"].(bool)
					delete(payload, "model")
					specifier := "rawPredict"
					if stream {
						specifier = "streamRawPredict"
					}
					req.URL.Path = fmt.Sprintf("/v1/projects/%s/locations/%s/publishers/anthropic/models/%s:%s",
						t.project, t.region, model, specifier)
				case strings.HasSuffix(req.URL.Path, "/v1/messages/count_tokens"):
					req.URL.Path = fmt.Sprintf("/v1/projects/%s/locations/%s/publishers/anthropic/models/count-tokens:rawPredict",
						t.project, t.region)
				}
			}
			rewritten, err := json.Marshal(payload)
			if err != nil {
				return nil, err
			}
			raw = rewritten
		}
		reader := bytes.NewReader(raw)
		req.Body = io.NopCloser(reader)
		req.ContentLength = int64(len(raw))
		req.GetBody = func() (io.ReadCloser, error) {
			return io.NopCloser(bytes.NewReader(raw)), nil
		}
	}
	return t.base.RoundTrip(req)
}
