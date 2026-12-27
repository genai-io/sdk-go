// Package mcp reaches Model Context Protocol servers, so that what they
// advertise arrives as [agent.Tool].
//
//	c, err := mcp.Connect(ctx, mcp.Server{Name: "fs", Command: "mcp-server-filesystem"})
//	defer c.Close()
//	tools, err := c.Tools(ctx)
//	a, err := agent.New(client, agent.WithTools(tools...))
//
// The protocol is github.com/modelcontextprotocol/go-sdk, wrapped as every
// driver in pkg/ai/driver wraps its vendor's client.
package mcp

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"sync/atomic"

	"github.com/genai-io/sdk-go/pkg/agent"
	"github.com/genai-io/sdk-go/pkg/ai"
	mcpsdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// separator joins a server's name to a tool's.
const separator = "__"

// Server is an MCP server and how to reach it: exactly one of Command (a child
// process, over its stdin and stdout) and URL (over HTTP).
type Server struct {
	// Name namespaces the tools this server advertises — "fs" turns "read"
	// into "fs__read" — and names the server in an error. Empty takes the
	// server's own names, which collides silently across two servers.
	Name string

	// Command runs with Args in Dir. Env adds to this process's environment
	// rather than replacing it.
	Command string
	Args    []string
	Env     map[string]string
	Dir     string

	// Stderr is where the child's stderr goes; nil discards it, and a server
	// that fails to start says why here and nowhere else. Not os.Stderr from a
	// full-screen program — it paints over the interface.
	Stderr io.Writer

	// URL is reached over HTTP with Headers on every request. SSE selects the
	// older 2024-11-05 transport; the default is streamable HTTP.
	URL     string
	Headers map[string]string
	SSE     bool

	// HTTPClient is used for every request when set.
	HTTPClient *http.Client

	// OnToolsChanged is called when the server says its tool list has changed —
	// which servers that load tools lazily, or gate them behind a login, do while
	// connected. Read [Client.Tools] again and hand the result to
	// agent.Agent.SetTools; the next step uses it.
	//
	// The client is an argument because the handler is installed before Connect
	// returns, and a closure over that variable would race. Asking it for the
	// tools is safe. It runs on the notification's goroutine; write `go` yourself
	// if you want otherwise.
	OnToolsChanged func(*Client)
}

type Client struct {
	server  Server
	session *mcpsdk.ClientSession
	done    chan struct{}
	// ready gates the change handler until session is set: it is installed
	// before Connect, which is when the session it would ask does not exist.
	ready atomic.Bool
}

// implementation is how this SDK introduces itself to a server.
var implementation = &mcpsdk.Implementation{Name: "genai-io/sdk-go", Version: "v1"}

// Connect opens a session. The client must be closed; for a command server,
// that is what stops the child process.
func Connect(ctx context.Context, s Server) (*Client, error) {
	transport, err := s.transport()
	if err != nil {
		return nil, err
	}

	c := &Client{server: s, done: make(chan struct{})}
	caps := &mcpsdk.ClientCapabilities{}
	caps.AddExtension(SkillsExtensionID, nil)
	clientOpts := &mcpsdk.ClientOptions{
		Capabilities: caps,
	}
	if s.OnToolsChanged != nil {
		clientOpts.ToolListChangedHandler = func(context.Context, *mcpsdk.ToolListChangedRequest) {
			// A server may announce a change while the handshake is still in
			// flight. There is nothing to ask yet, and whoever just connected
			// is about to read the tools anyway.
			if c.ready.Load() {
				s.OnToolsChanged(c)
			}
		}
	}

	rawClient := mcpsdk.NewClient(implementation, clientOpts)
	if err := registerSkillMethods(rawClient); err != nil {
		return nil, fmt.Errorf("mcp: registering extension methods for %s: %w", s.describe(), err)
	}

	session, err := rawClient.Connect(ctx, transport, nil)
	if err != nil {
		return nil, fmt.Errorf("mcp: connecting to %s: %w", s.describe(), err)
	}
	c.session = session
	c.ready.Store(true)
	go func() {
		defer close(c.done)
		_ = session.Wait()
	}()
	return c, nil
}

// Alive reports whether the session is still up.
func (c *Client) Alive() bool {
	select {
	case <-c.done:
		return false
	default:
		return true
	}
}

func (s Server) transport() (mcpsdk.Transport, error) {
	switch {
	case s.Command != "" && s.URL != "":
		return nil, fmt.Errorf("mcp: server %s gives both a command and a URL; it is reached one way or the other", s.describe())

	case s.Command != "":
		cmd := exec.Command(s.Command, s.Args...)
		cmd.Dir = s.Dir
		cmd.Stderr = s.Stderr
		cmd.Env = os.Environ()
		for k, v := range s.Env {
			cmd.Env = append(cmd.Env, k+"="+v)
		}
		return &mcpsdk.CommandTransport{Command: cmd}, nil

	case s.URL != "":
		httpClient := s.HTTPClient
		if len(s.Headers) > 0 {
			httpClient = withHeaders(httpClient, s.Headers)
		}
		if s.SSE {
			return &mcpsdk.SSEClientTransport{Endpoint: s.URL, HTTPClient: httpClient}, nil
		}
		return &mcpsdk.StreamableClientTransport{Endpoint: s.URL, HTTPClient: httpClient}, nil
	}
	return nil, fmt.Errorf("mcp: server %s gives neither a command to run nor a URL to reach", s.describe())
}

// Tools is what this server advertises, for agent.WithTools. Read every time: a
// server may change what it offers while connected.
func (c *Client) Tools(ctx context.Context) ([]agent.Tool, error) {
	var out []agent.Tool
	for t, err := range c.session.Tools(ctx, nil) {
		if err != nil {
			return nil, fmt.Errorf("mcp: listing tools on %s: %w", c.server.describe(), err)
		}
		out = append(out, &tool{
			client: c,
			name:   t.Name,
			schema: ai.Schema{
				Name:        c.server.qualify(t.Name),
				Description: t.Description,
				Definition:  t.InputSchema,
			},
		})
	}
	return out, nil
}

// Close ends the session, stopping a command server's child process.
func (c *Client) Close() error { return c.session.Close() }

func (s Server) qualify(name string) string {
	if s.Name == "" {
		return name
	}
	return s.Name + separator + name
}

func (s Server) describe() string {
	switch {
	case s.Name != "":
		return s.Name
	case s.Command != "":
		return s.Command
	case s.URL != "":
		return s.URL
	}
	return "(unnamed)"
}

type tool struct {
	client *Client
	name   string
	schema ai.Schema
}

func (t *tool) Schema() ai.Schema { return t.schema }

// Run calls the tool. A failure returns both content and error: the loop shows
// the model the content, where the server put the reason it can correct.
func (t *tool) Run(ctx context.Context, call ai.ToolCall) (agent.Result, error) {
	// The loop has already checked the input against the tool's schema. Empty
	// input is {}, not null: several servers reject a null there.
	args := json.RawMessage(call.Input)
	if input := strings.TrimSpace(call.Input); input == "" || input == "null" {
		args = json.RawMessage("{}")
	}

	res, err := t.client.session.CallTool(ctx, &mcpsdk.CallToolParams{Name: t.name, Arguments: args})
	if err != nil {
		return agent.Result{}, fmt.Errorf("mcp: calling %s on %s: %w", t.name, t.client.server.describe(), err)
	}

	result := agent.Result{Content: content(res.Content)}
	if res.StructuredContent != nil {
		// The interface's half of the answer, never the model's: a server that
		// publishes an output schema answers twice, once as text for the model
		// and once as the value behind it.
		result.Details = res.StructuredContent
	}
	if res.IsError {
		return result, errors.New(errorText(result.Content))
	}
	return result, nil
}

// content is what the model is told. A kind this SDK cannot put in a prompt is
// named rather than dropped.
func content(blocks []mcpsdk.Content) ai.Content {
	var out ai.Content
	for _, block := range blocks {
		switch b := block.(type) {
		case *mcpsdk.TextContent:
			out = append(out, ai.TextBlock(b.Text))
		case *mcpsdk.ImageContent:
			out = append(out, ai.ImageBlock(ai.Image{
				MediaType: b.MIMEType,
				Data:      base64.StdEncoding.EncodeToString(b.Data),
			}))
		case *mcpsdk.EmbeddedResource:
			if b.Resource != nil && b.Resource.Text != "" {
				out = append(out, ai.TextBlock(b.Resource.Text))
			} else if b.Resource != nil {
				out = append(out, ai.TextBlock(fmt.Sprintf("(embedded resource %s, %s)", b.Resource.URI, b.Resource.MIMEType)))
			}
		default:
			out = append(out, ai.TextBlock(fmt.Sprintf("(%T, which this client cannot pass on)", block)))
		}
	}
	return out
}

// errorText is what the failure says, for a log and a session record.
func errorText(c ai.Content) string {
	if text := strings.TrimSpace(c.Text()); text != "" {
		return text
	}
	return "the tool reported an error and said nothing about it"
}

// Resource is something a server offers to read.
type Resource struct {
	URI         string
	Name        string
	Description string
	// MediaType is the IANA type, named as ai.Image names it.
	MediaType string
}

// ResourceTemplate is a URI template a server offers for parameterized resources.
type ResourceTemplate struct {
	URITemplate string
	Name        string
	Description string
	MediaType   string
}

// ResourceContent is one item returned by ReadResource.
type ResourceContent struct {
	URI       string
	MediaType string
	Text      string
	Blob      []byte
	Meta      map[string]any
}

// PromptArgument describes one parameter accepted by a Prompt.
type PromptArgument struct {
	Name        string
	Description string
	Required    bool
}

// Prompt is a prompt template a server offers, for a person or agent to invoke.
type Prompt struct {
	Name        string
	Description string
	Arguments   []PromptArgument
}

// PromptMessage is one rendered message returned by GetPrompt.
type PromptMessage struct {
	Role    ai.Role
	Content ai.Content
}

// PromptResult is the expanded prompt returned by GetPrompt.
type PromptResult struct {
	Description string
	Messages    []PromptMessage
}

// Resources lists the static resources advertised by the server.
func (c *Client) Resources(ctx context.Context) ([]Resource, error) {
	var out []Resource
	for r, err := range c.session.Resources(ctx, nil) {
		if err != nil {
			return nil, fmt.Errorf("mcp: listing resources on %s: %w", c.server.describe(), err)
		}
		out = append(out, Resource{URI: r.URI, Name: r.Name, Description: r.Description, MediaType: r.MIMEType})
	}
	return out, nil
}

// ResourceTemplates lists the URI templates advertised by the server.
func (c *Client) ResourceTemplates(ctx context.Context) ([]ResourceTemplate, error) {
	var out []ResourceTemplate
	for t, err := range c.session.ResourceTemplates(ctx, nil) {
		if err != nil {
			return nil, fmt.Errorf("mcp: listing resource templates on %s: %w", c.server.describe(), err)
		}
		out = append(out, ResourceTemplate{
			URITemplate: t.URITemplate,
			Name:        t.Name,
			Description: t.Description,
			MediaType:   t.MIMEType,
		})
	}
	return out, nil
}

// ReadResource fetches the contents of one resource URI from the server.
func (c *Client) ReadResource(ctx context.Context, uri string) ([]ResourceContent, error) {
	res, err := c.session.ReadResource(ctx, &mcpsdk.ReadResourceParams{URI: uri})
	if err != nil {
		return nil, fmt.Errorf("mcp: reading resource %s on %s: %w", uri, c.server.describe(), err)
	}
	out := make([]ResourceContent, 0, len(res.Contents))
	for _, item := range res.Contents {
		if item == nil {
			continue
		}
		out = append(out, ResourceContent{
			URI:       item.URI,
			MediaType: item.MIMEType,
			Text:      item.Text,
			Blob:      item.Blob,
			Meta:      cloneMeta(item.Meta),
		})
	}
	return out, nil
}

// Prompts lists the prompt templates advertised by the server.
func (c *Client) Prompts(ctx context.Context) ([]Prompt, error) {
	var out []Prompt
	for p, err := range c.session.Prompts(ctx, nil) {
		if err != nil {
			return nil, fmt.Errorf("mcp: listing prompts on %s: %w", c.server.describe(), err)
		}
		args := make([]PromptArgument, 0, len(p.Arguments))
		for _, a := range p.Arguments {
			if a == nil {
				continue
			}
			args = append(args, PromptArgument{
				Name:        a.Name,
				Description: a.Description,
				Required:    a.Required,
			})
		}
		out = append(out, Prompt{Name: p.Name, Description: p.Description, Arguments: args})
	}
	return out, nil
}

// GetPrompt resolves a prompt template on the server with optional string arguments.
func (c *Client) GetPrompt(ctx context.Context, name string, args map[string]string) (*PromptResult, error) {
	res, err := c.session.GetPrompt(ctx, &mcpsdk.GetPromptParams{
		Name:      name,
		Arguments: args,
	})
	if err != nil {
		return nil, fmt.Errorf("mcp: getting prompt %s on %s: %w", name, c.server.describe(), err)
	}
	msgs := make([]PromptMessage, 0, len(res.Messages))
	for _, m := range res.Messages {
		if m == nil {
			continue
		}
		role := ai.RoleUser
		if m.Role == "assistant" {
			role = ai.RoleAssistant
		}
		var blocks []mcpsdk.Content
		if m.Content != nil {
			blocks = []mcpsdk.Content{m.Content}
		}
		msgs = append(msgs, PromptMessage{
			Role:    role,
			Content: content(blocks),
		})
	}
	return &PromptResult{
		Description: res.Description,
		Messages:    msgs,
	}, nil
}
