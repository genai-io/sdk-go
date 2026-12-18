package vertex

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/driver/anthropic"
)

func TestNewRefusesWhatItCannotDeploy(t *testing.T) {
	model := ai.Model{ID: "claude-test", API: ai.APIAnthropicVertex}

	t.Run("no project", func(t *testing.T) {
		_, err := New(ai.Config{Model: model})
		if !ai.IsAuth(err) {
			t.Fatalf("error = %v, want a credential failure", err)
		}
		if !strings.Contains(err.Error(), "auth.Config") {
			t.Errorf("message = %q, want it to name the function that fills the project in", err)
		}
	})
}

func TestTheDeploymentReportsItsOwnName(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = fmt.Fprint(w, `{"type":"error","error":{"type":"invalid_request_error","message":"no"}}`)
	}))
	defer s.Close()

	cfg := ai.Config{Model: ai.Model{BaseURL: s.URL, ID: "claude-test", API: ai.APIAnthropicVertex}}
	d, err := anthropic.NewDeployment(cfg, ai.APIAnthropicVertex)
	if err != nil {
		t.Fatalf("NewDeployment: %v", err)
	}
	if d.Name() != name {
		t.Errorf("Name = %q, want %q", d.Name(), name)
	}

	var streamErr error
	for _, err := range d.Stream(context.Background(), &ai.Request{Messages: []ai.Message{ai.UserMessage("hi")}}) {
		if err != nil {
			streamErr = err
		}
	}
	var e *ai.Error
	if !errors.As(streamErr, &e) {
		t.Fatalf("error is %T (%v), want *ai.Error", streamErr, streamErr)
	}
	if e.Driver != name {
		t.Errorf("ai.Error.Driver = %q, want %q", e.Driver, name)
	}
}

func TestTheCallersEndpointOutranksTheDeploymentsOwn(t *testing.T) {
	reached := make(chan string, 1)
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case reached <- r.URL.Path:
		default:
		}
		w.Header().Set("Content-Type", "text/event-stream")
	}))
	defer s.Close()

	deployment := anthropic.WithDefaultBaseURL("https://global-aiplatform.googleapis.com/")

	cfg := ai.Config{Model: ai.Model{BaseURL: s.URL, ID: "claude-test", API: ai.APIAnthropicVertex}}
	d, err := anthropic.NewDeployment(cfg, ai.APIAnthropicVertex, deployment)
	if err != nil {
		t.Fatalf("NewDeployment: %v", err)
	}
	for range d.Stream(context.Background(), &ai.Request{Messages: []ai.Message{ai.UserMessage("hi")}}) {
	}

	select {
	case path := <-reached:
		if path != "/v1/messages" {
			t.Errorf("path = %q, want the Messages endpoint", path)
		}
	default:
		t.Fatal("the request went to the deployment's host, not the Config's")
	}
}

func TestVertexTransportRewritesMessagesAndCountTokens(t *testing.T) {
	var gotPath string
	var gotBody map[string]any
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		raw, _ := io.ReadAll(r.Body)
		gotBody = nil
		_ = json.Unmarshal(raw, &gotBody)
		if strings.HasSuffix(r.URL.Path, ":streamRawPredict") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"input_tokens":42}`)
	}))
	defer s.Close()

	client := &http.Client{
		Transport: &vertexTransport{
			base:    s.Client().Transport,
			project: "my-proj",
			region:  "us-east5",
		},
	}
	cfg := ai.Config{
		HTTPClient: client,
		Model:      ai.Model{BaseURL: s.URL, ID: "claude-sonnet-4-5@20250929", API: ai.APIAnthropicVertex},
	}
	d, err := anthropic.NewDeployment(cfg, ai.APIAnthropicVertex)
	if err != nil {
		t.Fatalf("NewDeployment: %v", err)
	}

	for _, err := range d.Stream(context.Background(), &ai.Request{Messages: []ai.Message{ai.UserMessage("hi")}}) {
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
	}
	wantPath := "/v1/projects/my-proj/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-5@20250929:streamRawPredict"
	if gotPath != wantPath {
		t.Errorf("stream path = %q, want %q", gotPath, wantPath)
	}
	if gotBody["anthropic_version"] != vertexVersion {
		t.Errorf("anthropic_version = %v, want %q", gotBody["anthropic_version"], vertexVersion)
	}
	if _, hasModel := gotBody["model"]; hasModel {
		t.Errorf("model should be stripped from Vertex stream body: %v", gotBody)
	}

	tokens, err := d.(ai.TokenCounter).CountTokens(context.Background(), &ai.Request{Messages: []ai.Message{ai.UserMessage("hi")}})
	if err != nil {
		t.Fatalf("CountTokens: %v", err)
	}
	if tokens != 42 {
		t.Errorf("tokens = %d, want 42", tokens)
	}
	wantCountPath := "/v1/projects/my-proj/locations/us-east5/publishers/anthropic/models/count-tokens:rawPredict"
	if gotPath != wantCountPath {
		t.Errorf("count_tokens path = %q, want %q", gotPath, wantCountPath)
	}
	if gotBody["model"] != "claude-sonnet-4-5@20250929" {
		t.Errorf("count_tokens model = %v, want model kept in body", gotBody["model"])
	}
}
