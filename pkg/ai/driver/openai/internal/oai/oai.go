// Package oai holds what the two OpenAI protocols share: the HTTP client they
// are both built on, the shape of an API failure, and the framing an inline
// image takes. It is internal to openai/ so that the compiler, not a
// convention, keeps the other drivers out of it.
package oai

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/driver/internal/errs"
)

const defaultBaseURL = "https://api.openai.com/v1"

// Client is the shared HTTP transport for OpenAI-compatible endpoints.
type Client struct {
	httpClient *http.Client
	baseURL    string
	apiKey     string
	headers    map[string]string
}

// NewClient builds the HTTP client for a Config.
//
// A Config is the whole truth about where a request goes and what it presents,
// so ambient OPENAI_* environment variables are never read.
func NewClient(cfg ai.Config) *Client {
	return &Client{
		httpClient: cmp.Or(cfg.HTTPClient, http.DefaultClient),
		baseURL:    strings.TrimRight(cmp.Or(cfg.Model.BaseURL, defaultBaseURL), "/"),
		apiKey:     cfg.APIKey,
		headers:    cfg.Model.Headers,
	}
}

// PostStream sends a JSON POST request and returns the open response body for
// SSE streaming. Non-2xx/3xx responses are decoded into a classified error.
func (c *Client) PostStream(ctx context.Context, path string, body any) (*http.Response, error) {
	raw, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/"+path, bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	return c.do(req)
}

// GetJSON sends a GET request and decodes the JSON response into dst.
func (c *Client) GetJSON(ctx context.Context, path string, query url.Values, dst any) error {
	endpoint := c.baseURL + "/" + path
	if len(query) > 0 {
		endpoint += "?" + query.Encode()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Accept", "application/json")
	res, err := c.do(req)
	if err != nil {
		return err
	}
	defer func() { _ = res.Body.Close() }()
	return json.NewDecoder(res.Body).Decode(dst)
}

func (c *Client) do(req *http.Request) (*http.Response, error) {
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	for k, v := range c.headers {
		req.Header.Set(k, v)
	}
	res, err := c.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	if res.StatusCode >= 400 {
		defer func() { _ = res.Body.Close() }()
		return nil, readAPIError(res)
	}
	return res, nil
}

type statusError struct{ errs.Details }

func (e *statusError) Error() string {
	if e.Code != "" {
		return fmt.Sprintf("%s: %s", e.Code, e.Message)
	}
	return e.Message
}

type errorEnvelope struct {
	Error struct {
		Message string          `json:"message"`
		Type    string          `json:"type"`
		Code    json.RawMessage `json:"code"`
	} `json:"error"`
}

func readAPIError(res *http.Response) error {
	raw, _ := io.ReadAll(io.LimitReader(res.Body, 1<<20))
	var envelope errorEnvelope
	_ = json.Unmarshal(raw, &envelope)

	message := strings.TrimSpace(envelope.Error.Message)
	if message == "" {
		message = strings.TrimSpace(string(raw))
	}
	code := parseCode(envelope.Error.Code)
	return &statusError{errs.Details{
		Status:   res.StatusCode,
		Code:     code,
		Message:  message,
		Response: res,
	}}
}

func parseCode(raw json.RawMessage) string {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	return trimmed
}

// Details reports what the endpoint said about a failed call.
func Details(err error) errs.Details {
	var se *statusError
	if errors.As(err, &se) {
		return se.Details
	}
	return errs.Details{}
}

// HasMultipleTextBlocks counts only blocks that would be sent as parts.
func HasMultipleTextBlocks(content ai.Content) bool {
	seen := false
	for _, block := range content {
		if block.Type == ai.BlockText && block.Text != "" {
			if seen {
				return true
			}
			seen = true
		}
	}
	return false
}

// DataURI frames an inline image the way both protocols take one.
func DataURI(mediaType, data string) string {
	return "data:" + mediaType + ";base64," + data
}
