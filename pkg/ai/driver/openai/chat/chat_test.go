package chat

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/catalog"
	"github.com/genai-io/sdk-go/pkg/ai/endpoint"
)

// stub is a Chat Completions endpoint that replays a scripted stream and
// remembers what reached it. Nothing here touches the network or a credential.
type stub struct {
	*httptest.Server

	mu     sync.Mutex
	header http.Header
	body   string
	path   string
}

// sse replays events and ends the stream cleanly. cut ends it mid-flight, the
// way a dropped connection does.
func sse(t *testing.T, events ...string) *stub { return stream(t, false, events...) }
func cut(t *testing.T, events ...string) *stub { return stream(t, true, events...) }

func stream(t *testing.T, abort bool, events ...string) *stub {
	t.Helper()
	s := &stub{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		s.mu.Lock()
		s.header = r.Header.Clone()
		s.body = string(raw)
		s.path = r.URL.Path
		s.mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range events {
			_, _ = fmt.Fprintf(w, "data: %s\n\n", event)
		}
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		if abort {
			// Closes the connection without a reply the client can finish
			// reading, which is what a cut stream looks like from here.
			panic(http.ErrAbortHandler)
		}
	}))
	t.Cleanup(s.Close)
	return s
}

func replies(t *testing.T, status int, header map[string]string, body string) *stub {
	t.Helper()
	s := &stub{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.mu.Lock()
		s.path = r.URL.Path
		s.mu.Unlock()
		for k, v := range header {
			w.Header().Set(k, v)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = fmt.Fprint(w, body)
	}))
	t.Cleanup(s.Close)
	return s
}

func (s *stub) seen() (http.Header, string, string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.header, s.body, s.path
}

func driverFor(t *testing.T, cfg ai.Config) ai.Driver {
	t.Helper()
	if cfg.Model.ID == "" {
		cfg.Model.ID = "some-model"
	}
	cfg.Model.API = ai.APIOpenAIChat
	d, err := New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return d
}

func collect(t *testing.T, ctx context.Context, d ai.Driver) ([]ai.Delta, error) {
	t.Helper()
	var out []ai.Delta
	for delta, err := range d.Stream(ctx, &ai.Request{Messages: []ai.Message{ai.UserMessage("hi")}}) {
		if err != nil {
			return out, err
		}
		out = append(out, delta)
	}
	return out, nil
}

func toolCalls(deltas []ai.Delta) []ai.ToolCall {
	var out []ai.ToolCall
	for _, d := range deltas {
		if d.Block.Type == ai.BlockToolCall && d.Block.ToolCall != nil {
			out = append(out, *d.Block.ToolCall)
		}
	}
	return out
}

func thinking(deltas []ai.Delta) string {
	var sb strings.Builder
	for _, d := range deltas {
		if d.Block.Type == ai.BlockThinking {
			sb.WriteString(d.Block.Text)
		}
	}
	return sb.String()
}

// One call's arguments arrive as fragments across chunks, keyed by index, and
// the name or ID may turn up later than the first fragment for that index.
func TestToolCallFragmentsAccumulateByIndex(t *testing.T) {
	s := sse(t,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":0,"function":{"arguments":"{\"city\""}},`+
			`{"index":1,"function":{"arguments":"{\"n\""}}]}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":0,"id":"call_a","function":{"name":"weather","arguments":":\"Oslo\"}"}},`+
			`{"index":1,"id":"call_b","function":{"name":"count","arguments":":2}"}}]}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		"[DONE]",
	)
	deltas, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	got := toolCalls(deltas)
	want := []ai.ToolCall{
		{ID: "call_a", Name: "weather", Input: `{"city":"Oslo"}`},
		{ID: "call_b", Name: "count", Input: `{"n":2}`},
	}
	if len(got) != len(want) {
		t.Fatalf("got %d calls, want %d: %+v", len(got), len(want), got)
	}
	for i := range want {
		if got[i].ID != want[i].ID || got[i].Name != want[i].Name || got[i].Input != want[i].Input {
			t.Errorf("call %d = %+v, want %+v", i, got[i], want[i])
		}
	}
}

// wantCalls fails unless the stream produced exactly these calls, in order.
func wantCalls(t *testing.T, deltas []ai.Delta, want ...ai.ToolCall) {
	t.Helper()
	got := toolCalls(deltas)
	if len(got) != len(want) {
		t.Fatalf("got %d calls, want %d: %+v", len(got), len(want), got)
	}
	for i := range want {
		if got[i].ID != want[i].ID || got[i].Name != want[i].Name || got[i].Input != want[i].Input {
			t.Errorf("call %d = %+v, want %+v", i, got[i], want[i])
		}
	}
}

// A gateway that numbers one call's fragments differently still sent one
// call. Two sharing an ID is a request the next turn cannot answer.
func TestAFragmentCarryingAKnownIDJoinsThatCallWhateverItsIndex(t *testing.T) {
	s := sse(t,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":0,"id":"call_a","function":{"name":"weather","arguments":"{\"city\""}}]}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":1,"id":"call_a","function":{"arguments":":\"Oslo\"}"}}]}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		"[DONE]",
	)
	deltas, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	wantCalls(t, deltas, ai.ToolCall{ID: "call_a", Name: "weather", Input: `{"city":"Oslo"}`})
}

// Some gateways put every parallel call at index 0; a new ID is what says a
// new call began.
func TestANewIDAtAUsedIndexStartsAnotherCall(t *testing.T) {
	s := sse(t,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":0,"id":"call_a","function":{"name":"weather","arguments":"{\"city\":\"Oslo\"}"}}]}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":0,"id":"call_b","function":{"name":"count","arguments":"{\"n\""}}]}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":0,"function":{"arguments":":2}"}}]}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		"[DONE]",
	)
	deltas, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	wantCalls(t, deltas,
		ai.ToolCall{ID: "call_a", Name: "weather", Input: `{"city":"Oslo"}`},
		ai.ToolCall{ID: "call_b", Name: "count", Input: `{"n":2}`},
	)
}

// Some gateways resend the whole arguments once they are complete. Appended,
// they would be two JSON objects back to back, which no tool can parse.
func TestArgumentsResentWholeAtTheEndAreNotAppendedTwice(t *testing.T) {
	s := sse(t,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":0,"id":"call_a","function":{"name":"weather","arguments":"{\"city\""}}]}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":0,"function":{"arguments":":\"Oslo\"}"}}]}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":0,"id":"call_a","function":{"arguments":"{\"city\":\"Oslo\"}"}}]}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		"[DONE]",
	)
	deltas, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	wantCalls(t, deltas, ai.ToolCall{ID: "call_a", Name: "weather", Input: `{"city":"Oslo"}`})
}

// A refusal streams under its own key. It is the answer, so it reads as text,
// and the ordinary finish_reason after it must not hide that the model declined.
func TestARefusalIsTextThatStopsAsARefusal(t *testing.T) {
	s := sse(t,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"refusal":"I can't help with that."}}]}`,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		"[DONE]",
	)
	deltas, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	var text strings.Builder
	var stop ai.StopReason
	for _, d := range deltas {
		if d.Block.Type == ai.BlockText {
			text.WriteString(d.Block.Text)
		}
		if d.StopReason != "" {
			stop = d.StopReason
		}
	}
	if text.String() != "I can't help with that." {
		t.Errorf("text = %q, want the refusal", text.String())
	}
	if stop != ai.StopRefusal {
		t.Errorf("stop reason = %q, want %q", stop, ai.StopRefusal)
	}
}

// Reasoning tokens sit inside completion_tokens; they are reported apart only
// so a caller can see what the thinking cost.
func TestReasoningTokensAreReportedBesideTheOutput(t *testing.T) {
	s := sse(t,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}`,
		`{"id":"c1","model":"m","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":50,`+
			`"completion_tokens_details":{"reasoning_tokens":40}}}`,
		"[DONE]",
	)
	deltas, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	var usage *ai.Usage
	for _, d := range deltas {
		if d.Usage != nil {
			usage = d.Usage
		}
	}
	if usage == nil {
		t.Fatal("no usage")
	}
	if usage.Output != 50 || usage.Reasoning != 40 {
		t.Errorf("output = %d, reasoning = %d, want 50 and 40", usage.Output, usage.Reasoning)
	}
}

// A tool message holds only text, so a screenshot a tool returned follows the
// turn's tool messages in a user message naming the call it came from.
func TestImagesAToolReturnedFollowInAUserMessage(t *testing.T) {
	s := sse(t, `{"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`, "[DONE]")
	req := &ai.Request{Messages: []ai.Message{
		ai.UserMessage("look"),
		{Role: ai.RoleAssistant, Content: ai.Content{
			ai.ToolCallBlock(ai.ToolCall{ID: "call_a", Name: "screenshot", Input: `{}`}),
			ai.ToolCallBlock(ai.ToolCall{ID: "call_b", Name: "ls", Input: `{}`}),
		}},
		ai.ToolResultsMessage(
			ai.ToolResult{ToolCallID: "call_a", Content: ai.Content{
				ai.TextBlock("the page"),
				ai.ImageBlock(ai.Image{MediaType: "image/png", Data: "AAAA"}),
			}},
			ai.ToolResult{ToolCallID: "call_b", Content: ai.TextContent("a.go")},
		),
	}}
	for _, err := range driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}).Stream(context.Background(), req) {
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
	}
	_, body, _ := s.seen()
	var sent struct {
		Messages []struct {
			Role       string          `json:"role"`
			ToolCallID string          `json:"tool_call_id"`
			Content    json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal([]byte(body), &sent); err != nil {
		t.Fatalf("body: %v", err)
	}
	var roles []string
	for _, m := range sent.Messages {
		roles = append(roles, m.Role)
	}
	if got, want := strings.Join(roles, ","), "user,assistant,tool,tool,user"; got != want {
		t.Fatalf("roles = %s, want %s", got, want)
	}
	if got := string(sent.Messages[2].Content); got != `"the page"` {
		t.Errorf("tool message content = %s, want the text alone", got)
	}
	images := string(sent.Messages[4].Content)
	for _, want := range []string{"call_a", "data:image/png;base64,AAAA"} {
		if !strings.Contains(images, want) {
			t.Errorf("image message = %s, want it to carry %q", images, want)
		}
	}
	if strings.Contains(images, "call_b") {
		t.Errorf("image message = %s, names a call that returned no image", images)
	}
}

// The Delta contract says everything produced stays on the Response. A stream
// that dies after the arguments have arrived must still hand them over.
func TestToolCallsSurviveACutStream(t *testing.T) {
	s := cut(t,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[`+
			`{"index":0,"id":"call_a","function":{"name":"weather","arguments":"{\"city\":\"Oslo\"}"}}]}}]}`,
	)
	deltas, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
	if err == nil {
		t.Fatal("a cut stream ended without an error")
	}
	if got := toolCalls(deltas); len(got) != 1 || got[0].Name != "weather" {
		t.Errorf("tool calls = %+v, want the one collected before the cut", got)
	}
	if !ai.IsKind(err, ai.KindNetwork) {
		t.Errorf("kind = %v, want %q — a cut stream is worth retrying", err, ai.KindNetwork)
	}
}

// Two spellings carry the same thing, and neither is in the standard schema.
func TestReasoningIsReadUnderEitherKey(t *testing.T) {
	for _, tc := range []struct {
		name  string
		delta string
	}{
		{"reasoning_content", `{"reasoning_content":"weighing it up"}`},
		{"reasoning_text", `{"reasoning_text":"weighing it up"}`},
		{"reasoning", `{"reasoning":"weighing it up"}`},
		{"reasoning object is not text", `{"reasoning":{"effort":"high"},"reasoning_content":"weighing it up"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := sse(t, `{"id":"c1","model":"m","choices":[{"index":0,"delta":`+tc.delta+`,"finish_reason":"stop"}]}`, "[DONE]")
			deltas, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
			if err != nil {
				t.Fatalf("stream: %v", err)
			}
			if got := thinking(deltas); got != "weighing it up" {
				t.Errorf("thinking = %q, want the reasoning the endpoint streamed", got)
			}
		})
	}
}

// A model with no reasoning ladder can still be served by an endpoint that
// reasons anyway. Gating on the rung threw that away.
func TestReasoningIsKeptFromAModelThatDeclaresNoLadder(t *testing.T) {
	s := sse(t, `{"id":"c1","model":"m","choices":[{"index":0,"delta":{"reasoning":"thinking out loud"},"finish_reason":"stop"}]}`, "[DONE]")
	d := driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL, ID: "local-model"}})
	deltas, err := collect(t, context.Background(), d)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if got := thinking(deltas); got != "thinking out loud" {
		t.Errorf("thinking = %q, want it kept: the endpoint sent it", got)
	}
}

func TestCopilotReasoningOpaqueAndThoughtSignatureRoundTrip(t *testing.T) {
	// "c2lnLWdvb2dsZS0x" == base64("sig-google-1"), "c2lnLWdvb2dsZS0y" == base64("sig-google-2")
	const sig1B64 = "c2lnLWdvb2dsZS0x"
	const sig2B64 = "c2lnLWdvb2dsZS0y"
	var (
		mu     sync.Mutex
		bodies []string
		step   int
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(raw))
		cur := step
		step++
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		if cur == 0 {
			_, _ = fmt.Fprint(w, "data: {\"id\":\"c1\",\"model\":\"gemini-4-neon\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_text\":\"checking repo\"}}]}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"id\":\"c1\",\"model\":\"gemini-4-neon\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_opaque\":\"opaque-first\"}}]}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"id\":\"c1\",\"model\":\"gemini-4-neon\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"gh\",\"arguments\":\"{\\\"q\\\":1}\"},\"extra_content\":{\"google\":{\"thought_signature\":\""+sig1B64+"\"}}},{\"index\":1,\"id\":\"call_2\",\"function\":{\"name\":\"ls\",\"arguments\":\"{\" }}]}}]}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"id\":\"c1\",\"model\":\"gemini-4-neon\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"}\"},\"extra_content\":{\"google\":{\"thought_signature\":\""+sig2B64+"\"}}}],\"reasoning_opaque\":\"opaque-final\"},\"finish_reason\":\"tool_calls\"}]}\n\n")
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}
		_, _ = fmt.Fprint(w, "data: {\"id\":\"c2\",\"model\":\"gemini-4-neon\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\n")
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer server.Close()

	model := ai.Model{
		ID:      "gemini-4-neon",
		API:     ai.APIOpenAIChat,
		BaseURL: server.URL,
		Compat:  ai.OpenAIChatCompat{Thinking: ai.ThinkingEffort, ReasoningOpaque: true},
	}
	d := driverFor(t, ai.Config{Model: model})
	client := ai.NewClientWithDriver(d, model)

	first, err := client.Complete(context.Background(), []ai.Message{ai.UserMessage("check")})
	if err != nil {
		t.Fatalf("first turn: %v", err)
	}
	if first.Thinking() != "checking repo" {
		t.Fatalf("thinking = %q, want checking repo", first.Thinking())
	}
	items := first.Content.ReasoningItems()
	if len(items) != 1 || items[0].API != ai.APIOpenAIChat || items[0].Model != "gemini-4-neon" || items[0].EncryptedContent != "opaque-final" {
		t.Fatalf("reasoning items = %+v, want single openai-chat gemini-4-neon opaque-final", items)
	}
	calls := first.ToolCalls()
	if len(calls) != 2 || string(calls[0].Signature) != "sig-google-1" || string(calls[1].Signature) != "sig-google-2" {
		t.Fatalf("tool calls = %+v, want decoded raw bytes sig-google-1 and sig-google-2", calls)
	}

	history := []ai.Message{
		ai.UserMessage("check"),
		first.Message(),
		ai.ToolResultsMessage(
			ai.ToolResult{ToolCallID: "call_1", ToolName: "gh", Content: ai.TextContent("ok")},
			ai.ToolResult{ToolCallID: "call_2", ToolName: "ls", Content: ai.TextContent("ok")},
		),
	}
	second, err := client.Complete(context.Background(), history)
	if err != nil || second.Text() != "done" {
		t.Fatalf("second turn: resp=%+v err=%v", second, err)
	}

	mu.Lock()
	secondBody := bodies[1]
	mu.Unlock()
	for _, want := range []string{
		`"reasoning_opaque":"opaque-final"`,
		`"reasoning_text":"checking repo"`,
		`"thought_signature":"` + sig1B64 + `"`,
		`"thought_signature":"` + sig2B64 + `"`,
	} {
		if !strings.Contains(secondBody, want) {
			t.Errorf("second request body missing %s:\n%s", want, secondBody)
		}
	}

	plainModel := ai.Model{ID: "gpt-4.1", API: ai.APIOpenAIChat, BaseURL: server.URL}
	plainClient := ai.NewClientWithDriver(driverFor(t, ai.Config{Model: plainModel}), plainModel)
	if _, err := plainClient.Complete(context.Background(), history); err != nil {
		t.Fatalf("plain model turn: %v", err)
	}
	mu.Lock()
	plainBody := bodies[2]
	mu.Unlock()
	for _, forbidden := range []string{"reasoning_opaque", "reasoning_text", "thought_signature"} {
		if strings.Contains(plainBody, forbidden) {
			t.Errorf("plain model body leaked %s:\n%s", forbidden, plainBody)
		}
	}

	claudeChat := ai.Model{
		ID:      "claude-sonnet-4.5",
		API:     ai.APIOpenAIChat,
		BaseURL: server.URL,
		Compat:  ai.OpenAIChatCompat{Thinking: ai.ThinkingEffort, ReasoningOpaque: true},
	}
	claudeClient := ai.NewClientWithDriver(driverFor(t, ai.Config{Model: claudeChat}), claudeChat)
	if _, err := claudeClient.Complete(context.Background(), history); err != nil {
		t.Fatalf("claude chat model turn: %v", err)
	}
	mu.Lock()
	claudeBody := bodies[3]
	mu.Unlock()
	for _, forbidden := range []string{"reasoning_opaque", "reasoning_text", "thought_signature"} {
		if strings.Contains(claudeBody, forbidden) {
			t.Errorf("different ReasoningOpaque model leaked %s:\n%s", forbidden, claudeBody)
		}
	}
}

func TestNonStringReasoningExtensionsDoNotBreakReasoningContent(t *testing.T) {
	s := sse(t,
		`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"reasoning_opaque":{"nested":true},"reasoning_text":123,"reasoning_content":"kept"},"finish_reason":"stop"}]}`,
		"[DONE]",
	)
	deltas, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if got := thinking(deltas); got != "kept" {
		t.Fatalf("thinking = %q, want kept", got)
	}
}

func TestEmptyDoneStreamWithoutFinishReasonFailsAsRetryableNetworkError(t *testing.T) {
	for name, events := range map[string][]string{
		"bare done": {
			"[DONE]",
		},
		"usage only without finish_reason": {
			`{"id":"c1","model":"gemini-4-neon","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":42,"completion_tokens_details":{"reasoning_tokens":42}}}`,
			"[DONE]",
		},
		"reasoning only without finish_reason": {
			`{"id":"c1","model":"gemini-4-neon","choices":[{"index":0,"delta":{"reasoning_text":"thinking","reasoning_opaque":"sig"}}]}`,
			"[DONE]",
		},
		"empty tool_calls placeholder without finish_reason": {
			`{"id":"c1","model":"gemini-4-neon","choices":[{"index":0,"delta":{"tool_calls":[{"index":0}]}}]}`,
			"[DONE]",
		},
	} {
		t.Run(name, func(t *testing.T) {
			s := sse(t, events...)
			_, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
			if err == nil {
				t.Fatalf("expected error for empty stream without finish_reason")
			}
			if !ai.IsKind(err, ai.KindNetwork) || !ai.IsRetryable(err) {
				t.Fatalf("err = %v, want retryable network error", err)
			}
		})
	}
}

func TestDoneRemainsTerminalAfterTrailingEvents(t *testing.T) {
	s := sse(t, `{"choices":[{"delta":{"content":"ok"}}]}`, "[DONE]", `{}`)
	d := driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}})
	client := ai.NewClientWithDriver(d, ai.Model{ID: "gateway", API: ai.APIOpenAIChat})
	response, err := client.Complete(t.Context(), []ai.Message{ai.UserMessage("go")})
	if err != nil || response.Text() != "ok" {
		t.Fatalf("completed stream: response=%+v, err=%v", response, err)
	}
}

// A gateway that terminates with [DONE] without ever sending a finish_reason
// or any content/tool fragment dropped the turn silently; surfacing
// ErrUnexpectedEOF lets the agent loop retry instead of treating it as end_turn.
func TestEmptyDoneWithoutFinishReasonIsAnUnexpectedEOF(t *testing.T) {
	for _, tc := range []struct {
		name   string
		events []string
	}{
		{
			name:   "bare done",
			events: []string{"[DONE]"},
		},
		{
			name: "role-only header chunk then done",
			events: []string{
				`{"id":"c1","model":"m","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}`,
				"[DONE]",
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := sse(t, tc.events...)
			_, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
			if !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Fatalf("err = %v, want io.ErrUnexpectedEOF", err)
			}
			if !ai.IsKind(err, ai.KindNetwork) || !ai.IsRetryable(err) {
				t.Fatalf("err = %v, want retryable KindNetwork", err)
			}
		})
	}
}

// A 429 carries the provider's own hint about when to come back.
func TestARateLimitCarriesItsRetryAfter(t *testing.T) {
	s := replies(t, http.StatusTooManyRequests,
		map[string]string{"Retry-After": "30"},
		`{"error":{"message":"slow down","type":"rate_limit_error","code":"rate_limit_exceeded"}}`)

	_, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
	if !ai.IsKind(err, ai.KindRateLimit) {
		t.Fatalf("error = %v, want a rate limit", err)
	}
	if got := ai.RetryAfter(err); got != 30*time.Second {
		t.Errorf("retry after = %v, want 30s", got)
	}
	var e *ai.Error
	if errors.As(err, &e) && e.Driver != name {
		t.Errorf("driver = %q, want %q", e.Driver, name)
	}
}

// A caller who cancels gets told so, and told that retrying is not the answer.
func TestACanceledCallIsNotAFailure(t *testing.T) {
	s := sse(t, `{"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"hi"}}]}`)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := collect(t, ctx, driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}))
	if !ai.IsKind(err, ai.KindCanceled) {
		t.Fatalf("error = %v, want %q", err, ai.KindCanceled)
	}
	if ai.IsRetryable(err) {
		t.Error("a cancelled call is reported as retryable")
	}
}

// The whole truth about a request is its Config. A credential or host sitting
// in the process environment must not reach the wire.
func TestAnAmbientCredentialIsNeverUsed(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "sk-ambient-tenant-key")
	t.Setenv("OPENAI_BASE_URL", "https://ambient.invalid")
	t.Setenv("OPENAI_ORG_ID", "org-ambient")
	t.Setenv("OPENAI_PROJECT_ID", "proj-ambient")

	s := sse(t, `{"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"hi"}}]}`, "[DONE]")
	if _, err := collect(t, context.Background(), driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}})); err != nil {
		t.Fatalf("stream: %v", err)
	}
	header, _, path := s.seen()
	if path == "" {
		t.Fatal("the request never reached the Config's endpoint; OPENAI_BASE_URL won")
	}
	for _, name := range []string{"Authorization", "OpenAI-Organization", "OpenAI-Project"} {
		if got := header.Get(name); got != "" {
			t.Errorf("%s = %q, want nothing: the Config carried no credential", name, got)
		}
	}
}

// A listing's window is read under either spelling gateways use, and a bare
// entry stays unknown rather than guessed.
func TestModelsReadTheWindowUnderEitherSpelling(t *testing.T) {
	s := replies(t, http.StatusOK, nil, `{"object":"list","data":[
		{"id":"openrouter","object":"model","context_length":200000},
		{"id":"gateway","object":"model","max_input_tokens":128000},
		{"id":"bare","object":"model"}]}`)

	models, err := driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}).(*driver).Models(context.Background())
	if err != nil {
		t.Fatalf("Models: %v", err)
	}
	want := map[string]int{"openrouter": 200000, "gateway": 128000, "bare": 0}
	for _, m := range models {
		if m.ContextWindow != want[m.ID] {
			t.Errorf("%s: ContextWindow = %d, want %d", m.ID, m.ContextWindow, want[m.ID])
		}
	}
	if len(models) != len(want) {
		t.Fatalf("got %d models, want %d", len(models), len(want))
	}
}

// Copilot serves its newest GPT models over Responses only. The listing says
// so, and neither the vendor's decoration nor a merge over a Chat baseline may
// put them back on Chat, which refuses them.
func TestModelsRouteResponsesOnlyEntriesToResponses(t *testing.T) {
	s := replies(t, http.StatusOK, nil, `{"object":"list","data":[
		{"id":"gpt-6-luna","object":"model","supported_endpoints":["/responses"]},
		{"id":"gpt-5","object":"model","supported_endpoints":["/chat/completions","/responses"]},
		{"id":"claude","object":"model","supported_endpoints":["/chat/completions"]},
		{"id":"bare","object":"model"}]}`)

	listed, err := driverFor(t, ai.Config{Model: ai.Model{BaseURL: s.URL}}).(*driver).Models(context.Background())
	if err != nil {
		t.Fatalf("Models: %v", err)
	}
	copilot, ok := catalog.Find("copilot")
	if !ok {
		t.Fatal("no copilot vendor")
	}
	want := map[string]ai.API{
		"gpt-6-luna": ai.APIOpenAIResponses,
		"gpt-5":      ai.APIOpenAIChat,
		"claude":     ai.APIOpenAIChat,
		"bare":       ai.APIOpenAIChat,
	}
	for _, live := range listed {
		for path, m := range map[string]ai.Model{
			"decorated": copilot.Resolve(live),
			"merged":    endpoint.MergeListing(copilot.Model(live.ID), live),
		} {
			if m.API != want[m.ID] {
				t.Errorf("%s %s: API = %s, want %s", path, m.ID, m.API, want[m.ID])
			}
		}
	}
}

func TestModelsParsesOpenRouterMetadata(t *testing.T) {
	s := replies(t, http.StatusOK, nil, `{"data":[
		{
			"id":"anthropic/claude-sonnet-4",
			"name":"Anthropic: Claude Sonnet 4",
			"description":"Balanced Claude model",
			"context_length":200000,
			"top_provider":{"context_length":200000,"max_completion_tokens":64000},
			"architecture":{"input_modalities":["text","image","file"],"output_modalities":["text"]},
			"supported_parameters":["tools","structured_outputs","reasoning"],
			"pricing":{"prompt":"0.000003","completion":"0.000015","input_cache_read":"0.0000003","input_cache_write":"0.00000375"}
		},
		{
			"id":"openai/gpt-4o-mini",
			"name":"OpenAI: GPT-4o-mini",
			"top_provider":{"context_length":128000,"max_completion_tokens":16384},
			"architecture":{"input_modalities":["text","image"],"output_modalities":["text"]},
			"supported_parameters":["tools","response_format"],
			"pricing":{"prompt":0.00000015,"completion":0.0000006}
		},
		{
			"id":"openrouter/auto",
			"name":"Auto Router",
			"context_length":2000000,
			"architecture":{"input_modalities":["text"],"output_modalities":["text"]},
			"supported_parameters":["temperature"],
			"pricing":{"prompt":"-1","completion":"-1"}
		},
		{
			"id":"black-forest-labs/flux.2-pro",
			"name":"FLUX.2 Pro",
			"architecture":{"input_modalities":["text","image"],"output_modalities":["image"]}
		}
	]}`)

	openrouter, ok := catalog.Find("openrouter")
	if !ok {
		t.Fatal("no openrouter vendor")
	}
	ep := openrouter.Endpoint(endpoint.Config{BaseURL: s.URL, APIKey: "sk-or"})
	if err := ep.Refresh(t.Context()); err != nil {
		t.Fatalf("Refresh: %v", err)
	}

	listed := ep.Models()
	if len(listed) != 3 {
		t.Fatalf("got %d models, want 3 (image-only filtered): %+v", len(listed), listed)
	}

	byID := make(map[string]ai.Model, len(listed))
	for _, m := range listed {
		byID[m.ID] = m
	}

	claude := byID["anthropic/claude-sonnet-4"]
	if claude.Name != "Anthropic: Claude Sonnet 4" || claude.Description != "Balanced Claude model" {
		t.Errorf("claude name/desc = %q / %q", claude.Name, claude.Description)
	}
	if claude.ContextWindow != 200000 || claude.MaxOutput != 64000 {
		t.Errorf("claude limits = %d / %d, want 200000 / 64000", claude.ContextWindow, claude.MaxOutput)
	}
	if !claude.Accepts(ai.ModalityImage) || !claude.Accepts(ai.ModalityPDF) {
		t.Errorf("claude input = %v, want image and pdf", claude.Input)
	}
	if claude.Pricing.Currency != ai.USD || claude.Pricing.Input != 3 || claude.Pricing.Output != 15 ||
		claude.Pricing.CacheRead != 0.3 || claude.Pricing.CacheWrite != 3.75 {
		t.Errorf("claude pricing = %+v", claude.Pricing)
	}
	if claude.Unsupported.Tools || claude.Unsupported.Schema {
		t.Errorf("claude unsupported = %+v, want none", claude.Unsupported)
	}
	if len(claude.Efforts()) == 0 || ai.CompatOf[ai.OpenAIChatCompat](claude).Thinking != ai.ThinkingReasoningObject {
		t.Errorf("claude reasoning/compat = %v / %+v", claude.Efforts(), claude.Compat)
	}

	mini := byID["openai/gpt-4o-mini"]
	if mini.ContextWindow != 128000 || mini.MaxOutput != 16384 {
		t.Errorf("mini limits = %d / %d, want 128000 / 16384", mini.ContextWindow, mini.MaxOutput)
	}
	if len(mini.Efforts()) != 0 {
		t.Errorf("mini efforts = %v, want none for non-reasoning model", mini.Efforts())
	}
	if c := ai.CompatOf[ai.OpenAIChatCompat](mini); c.Thinking != ai.ThinkingNone || !c.ReasoningDetails {
		t.Errorf("mini compat = %+v, want ThinkingNone + ReasoningDetails", c)
	}

	auto := byID["openrouter/auto"]
	if auto.Pricing.Known() {
		t.Errorf("auto pricing = %+v, want unknown for -1 sentinel", auto.Pricing)
	}
	if !auto.Unsupported.Tools || !auto.Unsupported.Schema {
		t.Errorf("auto unsupported = %+v, want Tools and Schema unsupported", auto.Unsupported)
	}
}

func TestOpenRouterReasoningDetailsRoundTrip(t *testing.T) {
	var (
		mu     sync.Mutex
		bodies []string
		step   int
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(raw))
		cur := step
		step++
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		if cur == 0 {
			_, _ = fmt.Fprint(w, "data: {\"id\":\"c1\",\"model\":\"anthropic/claude-sonnet-4\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"step 1 \",\"reasoning_details\":[{\"type\":\"reasoning.text\",\"id\":\"rt-1\",\"index\":0,\"text\":\"step 1 \"}]}}]}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"id\":\"c1\",\"model\":\"anthropic/claude-sonnet-4\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_details\":[{\"type\":\"reasoning.text\",\"id\":\"rt-1\",\"index\":0,\"text\":\"step 2\",\"signature\":\"sig-abc\"}]}}]}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"id\":\"c1\",\"model\":\"anthropic/claude-sonnet-4\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_details\":[{\"type\":\"reasoning.encrypted\",\"id\":\"re-1\",\"index\":1,\"data\":\"ZW5jcnlwdGVk\"}],\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"p\\\":\\\"a.go\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n")
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}
		_, _ = fmt.Fprint(w, "data: {\"id\":\"c2\",\"model\":\"anthropic/claude-sonnet-4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\n")
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer server.Close()

	model := ai.Model{
		ID:      "anthropic/claude-sonnet-4",
		API:     ai.APIOpenAIChat,
		BaseURL: server.URL,
		Compat:  ai.OpenAIChatCompat{Thinking: ai.ThinkingReasoningObject, ReasoningDetails: true},
	}
	client := ai.NewClientWithDriver(driverFor(t, ai.Config{Model: model}), model)

	first, err := client.Complete(t.Context(), []ai.Message{ai.UserMessage("check")})
	if err != nil {
		t.Fatalf("first turn: %v", err)
	}
	if first.Thinking() != "step 1 step 2" {
		t.Fatalf("thinking = %q, want %q", first.Thinking(), "step 1 step 2")
	}
	items := first.Content.ReasoningItems()
	if len(items) != 1 || items[0].ID != ai.ReasoningDetailsID || items[0].Model != "anthropic/claude-sonnet-4" {
		t.Fatalf("reasoning items = %+v", items)
	}

	history := []ai.Message{
		ai.UserMessage("check"),
		first.Message(),
		ai.ToolResultsMessage(ai.ToolResult{ToolCallID: "call_1", ToolName: "read", Content: ai.TextContent("ok")}),
	}
	second, err := client.Complete(t.Context(), history)
	if err != nil || second.Text() != "done" {
		t.Fatalf("second turn: resp=%+v err=%v", second, err)
	}

	mu.Lock()
	secondBody := bodies[1]
	mu.Unlock()
	for _, want := range []string{
		`"reasoning_details":[`,
		`"text":"step 1 step 2"`,
		`"signature":"sig-abc"`,
		`"type":"reasoning.encrypted"`,
		`"data":"ZW5jcnlwdGVk"`,
	} {
		if !strings.Contains(secondBody, want) {
			t.Errorf("second request body missing %s:\n%s", want, secondBody)
		}
	}

	// Different OpenRouter model must not replay another model's reasoning_details.
	other := ai.Model{
		ID:      "google/gemini-2.5-pro",
		API:     ai.APIOpenAIChat,
		BaseURL: server.URL,
		Compat:  ai.OpenAIChatCompat{Thinking: ai.ThinkingReasoningObject, ReasoningDetails: true},
	}
	otherClient := ai.NewClientWithDriver(driverFor(t, ai.Config{Model: other}), other)
	if _, err := otherClient.Complete(t.Context(), history); err != nil {
		t.Fatalf("other model turn: %v", err)
	}
	mu.Lock()
	otherBody := bodies[2]
	mu.Unlock()
	if strings.Contains(otherBody, "reasoning_details") {
		t.Errorf("different OpenRouter model leaked reasoning_details:\n%s", otherBody)
	}

	// Copilot ReasoningOpaque must not replay OpenRouter reasoning_details.
	copilotModel := ai.Model{
		ID:      "anthropic/claude-sonnet-4",
		API:     ai.APIOpenAIChat,
		BaseURL: server.URL,
		Compat:  ai.OpenAIChatCompat{Thinking: ai.ThinkingEffort, ReasoningOpaque: true},
	}
	copilotClient := ai.NewClientWithDriver(driverFor(t, ai.Config{Model: copilotModel}), copilotModel)
	if _, err := copilotClient.Complete(t.Context(), history); err != nil {
		t.Fatalf("copilot model turn: %v", err)
	}
	mu.Lock()
	copilotBody := bodies[3]
	mu.Unlock()
	for _, forbidden := range []string{"reasoning_details", "reasoning_opaque"} {
		if strings.Contains(copilotBody, forbidden) {
			t.Errorf("copilot model leaked %s:\n%s", forbidden, copilotBody)
		}
	}
}
