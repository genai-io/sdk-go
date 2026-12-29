package agent_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/genai-io/sdk-go/pkg/agent"
	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/aitest"
)

func newAgent(t *testing.T, d ai.Driver, opts ...agent.Option) *agent.Agent {
	t.Helper()
	client := ai.NewClientWithDriver(d, ai.Model{ID: "stub", API: "stub"})
	a, err := agent.New(client, append([]agent.Option{agent.WithSystem("You are a test.")}, opts...)...)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return a
}

// names renders an event sequence the way the design documents it, so a golden
// assertion reads like the diagram it came from.
func names(events []agent.Event) []string {
	out := make([]string, 0, len(events))
	for _, e := range events {
		name := strings.TrimPrefix(fmt.Sprintf("%T", e), "agent.")
		switch v := e.(type) {
		case agent.MessageAdded:
			name += "(" + string(v.Message.Role) + ")"
		case agent.InferenceStart:
			name += fmt.Sprintf("(attempt=%d)", v.Attempt)
		case agent.InferenceEnd:
			if v.Err != nil {
				name += "(err)"
			}
		}
		out = append(out, name)
	}
	return out
}

// collect drives one turn and returns everything the agent reported —
// which is what a golden-sequence assertion compares against. It is also the
// smallest complete use of the package: two channels and a range.
// outcome folds a turn the way a caller with nothing to render would:
// range it, keep the TurnEnd. Four lines, at every such call site — which is
// what a fold in the SDK would have saved.
func outcome(t *testing.T, a *agent.Agent, msgs ...ai.Message) (agent.TurnEnd, error) {
	t.Helper()

	var out agent.TurnEnd
	for e, err := range a.Run(context.Background(), msgs...) {
		if err != nil {
			return out, err
		}
		if v, ok := e.(agent.TurnEnd); ok {
			out = v
		}
	}
	return out, out.Err
}

func collect(t *testing.T, a *agent.Agent, msgs ...ai.Message) ([]agent.Event, error) {
	t.Helper()

	var events []agent.Event
	for e, err := range a.Run(context.Background(), msgs...) {
		if err != nil {
			return events, err
		}
		events = append(events, e)
	}

	// A failed turn is reported on the stream, not returned.
	for _, e := range events {
		if v, ok := e.(agent.TurnEnd); ok && v.Err != nil {
			return events, v.Err
		}
	}
	return events, nil
}

// steps counts what the loop counts: a model call that is not a retry.
// TurnEnd does not carry this — it is on the stream, and this is the fold.
func steps(events []agent.Event) int {
	n := 0
	for _, e := range events {
		if v, ok := e.(agent.InferenceStart); ok && v.Attempt == 1 {
			n++
		}
	}
	return n
}

// attempts counts every model call, retries included, where steps counts only
// the ones that were not.
func attempts(events []agent.Event) int {
	n := 0
	for _, e := range events {
		if _, ok := e.(agent.InferenceStart); ok {
			n++
		}
	}
	return n
}

func assertSequence(t *testing.T, got []agent.Event, want []string) {
	t.Helper()
	if g := names(got); !slices.Equal(g, want) {
		t.Errorf("event sequence\n got: %v\nwant: %v", g, want)
	}
}

// A turn closes nothing, so a caller may take several in a row, and the
// turns are numbered in order.
func TestTurnsRunInSequence(t *testing.T) {
	a := newAgent(t, aitest.New(aitest.Says("first"), aitest.Says("second")))

	for i, want := range []string{"first", "second"} {
		out, err := outcome(t, a, ai.UserMessage("ask"))
		if err != nil {
			t.Fatalf("turn %d: %v", i+1, err)
		}
		if got := out.Message.Text(); got != want {
			t.Errorf("turn %d returned %q, want %q", i+1, got, want)
		}
		if out.Turn != i+1 {
			t.Errorf("turn %d numbered %d", i+1, out.Turn)
		}
	}
}

// A failure ends its own turn and nothing more: the next one runs.
func TestAFailedTurnDoesNotPoisonTheNext(t *testing.T) {
	a := newAgent(t, aitest.New(
		aitest.Fails(&ai.Error{Kind: ai.KindAuth, Message: "no key"}),
		aitest.Says("second time"),
	))

	if _, err := outcome(t, a, ai.UserMessage("first")); err == nil {
		t.Fatal("the failure never reached the caller")
	}

	out, err := outcome(t, a, ai.UserMessage("second"))
	if err != nil {
		t.Fatalf("the second turn failed too: %v", err)
	}
	if out.StopReason != agent.StopEndTurn {
		t.Errorf("stop reason = %q, want the agent to have carried on", out.StopReason)
	}
}

// One conversation advances one turn at a time.
func TestAConcurrentTurnIsRefused(t *testing.T) {
	release := make(chan struct{})
	blocking := agent.ToolFunc("wait", "Wait.",
		func(ctx context.Context, _ struct{}) (agent.Result, error) {
			<-release
			return agent.TextResult("done"), nil
		})

	a := newAgent(t, aitest.New(aitest.Asks(ai.ToolCall{ID: "c1", Name: "wait", Input: `{}`}), aitest.Says("finished")), agent.WithTools(blocking))

	started := make(chan struct{})
	done := make(chan error, 1)
	go func() {
		var once bool
		for e, err := range a.Run(context.Background(), ai.UserMessage("go")) {
			if _, ok := e.(agent.ToolStart); ok && !once {
				once = true
				close(started)
			}
			if err != nil {
				done <- err
				return
			}
		}
		done <- nil
	}()
	<-started

	_, err := outcome(t, a, ai.UserMessage("also"))
	if !errors.Is(err, agent.ErrBusy) {
		t.Errorf("a second turn = %v, want ErrBusy", err)
	}

	close(release)
	if err := <-done; err != nil {
		t.Fatalf("the first turn failed: %v", err)
	}
}

// Repeating a turn is a for loop the caller writes, which is what lets it
// decide the batching and what a failure means.
func TestSeveralTurnsAreACallersLoop(t *testing.T) {
	a := newAgent(t, aitest.New(aitest.Says("first"), aitest.Says("second")))

	var answers []string
	for _, batch := range [][]ai.Message{
		{ai.UserMessage("one")},
		{ai.UserMessage("two"), ai.UserMessage("and this too")},
	} {
		for e, err := range a.Run(context.Background(), batch...) {
			if err != nil {
				t.Fatalf("turn: %v", err)
			}
			if v, ok := e.(agent.TurnEnd); ok {
				answers = append(answers, v.Message.Text())
			}
		}
	}

	if want := []string{"first", "second"}; !slices.Equal(answers, want) {
		t.Errorf("answers = %v, want %v", answers, want)
	}
	// Five: one, then two-and-this-too as one turn, each with its answer.
	if got := len(a.Messages()); got != 5 {
		t.Errorf("the conversation holds %d messages, want 5 — the second batch is one turn", got)
	}
}

// Collect folds a turn for a caller that wants the answer rather than the
// progress — the shape a subagent behind a tool call needs.
func TestCollectFoldsAnTurnIntoItsOutcome(t *testing.T) {
	a := newAgent(t, aitest.New(aitest.Says("the answer")))

	out, err := outcome(t, a, ai.UserMessage("ask"))
	if err != nil {
		t.Fatalf("Collect: %v", err)
	}
	if out.StopReason != agent.StopEndTurn {
		t.Errorf("stop reason = %q, want end_turn", out.StopReason)
	}
	if got := out.Message.Text(); got != "the answer" {
		t.Errorf("Collect returned %q", got)
	}
}

// A message added while a turn is running joins it at the next step
// boundary, and is reported there — so the stream and the conversation agree
// about what the model was shown.
func TestAddedMessagesJoinTheTurnAtAStepBoundary(t *testing.T) {
	echo := agent.ToolFunc("echo", "Echo.",
		func(_ context.Context, _ struct{}) (agent.Result, error) {
			return agent.TextResult("echoed"), nil
		})

	a := newAgent(t, aitest.New(aitest.Asks(ai.ToolCall{ID: "c1", Name: "echo", Input: `{}`}), aitest.Says("done")), agent.WithTools(echo))

	var announced []string
	for e, err := range a.Run(context.Background(), ai.UserMessage("first")) {
		if err != nil {
			t.Fatalf("run: %v", err)
		}
		switch v := e.(type) {
		case agent.ToolEnd:
			// Added while the turn is in flight, from the range body.
			a.AddMessages(ai.UserMessage("and also"), ai.UserMessage("and this"))
		case agent.MessageAdded:
			if v.Message.Role == ai.RoleUser {
				announced = append(announced, v.Message.Text())
			}
		}
	}

	// The tool-results message is a user turn too, hence the blank.
	want := []string{"first", "", "and also", "and this"}
	if !slices.Equal(announced, want) {
		t.Errorf("announced %q, want %q", announced, want)
	}

	// And the stream said everything the conversation holds.
	var folded int
	for _, m := range a.Messages() {
		_ = m
		folded++
	}
	if folded != 6 {
		t.Errorf("the conversation holds %d messages, want 6", folded)
	}
}

// SetTools, SetSystem and AddHook all promise the same thing: the change lands
// on the next inference, not mid-stream. A turn holds several inferences, so
// "next" is a real moment inside one — and nothing pinned it.
func TestTheAgentIsReconfiguredBetweenInferences(t *testing.T) {
	d := aitest.New(aitest.Asks(ai.ToolCall{ID: "1", Name: "before", Input: "{}"}), aitest.Says("done"))
	before := agent.ToolFunc("before", "the tool it starts with",
		func(context.Context, struct{}) (agent.Result, error) { return agent.TextResult("ok"), nil })
	after := agent.ToolFunc("after", "the tool it is given mid-turn",
		func(context.Context, struct{}) (agent.Result, error) { return agent.TextResult("ok"), nil })

	a := newAgent(t, d, agent.WithSystem("first prompt"), agent.WithTools(before))

	for e, err := range a.Run(context.Background(), ai.UserMessage("go")) {
		if err != nil {
			t.Fatal(err)
		}
		// Between the first inference and the second, change everything.
		if _, ok := e.(agent.ToolEnd); ok {
			a.SetTools(after)
			a.SetSystem("second prompt")
		}
	}

	sent := d.Sent()
	if len(sent) != 2 {
		t.Fatalf("the driver saw %d calls, want 2", len(sent))
	}
	if sent[0].System != "first prompt" {
		t.Errorf("call 1 system = %q, want the original", sent[0].System)
	}
	if sent[1].System != "second prompt" {
		t.Errorf("call 2 system = %q, want the replacement", sent[1].System)
	}
	if n := len(sent[0].Tools); n != 1 || sent[0].Tools[0].Name != "before" {
		t.Errorf("call 1 offered %v, want the original toolset", toolNames(sent[0].Tools))
	}
	if n := len(sent[1].Tools); n != 1 || sent[1].Tools[0].Name != "after" {
		t.Errorf("call 2 offered %v, want the replacement", toolNames(sent[1].Tools))
	}
}

func toolNames(tools []ai.Schema) []string {
	out := make([]string, len(tools))
	for i, t := range tools {
		out[i] = t.Name
	}
	return out
}

// The mutex on an Agent is a promise: a caller may read and change the agent
// from another goroutine while a turn is running. Nothing tested that promise,
// so nothing would have caught a setter added without the lock. Run under
// -race, which is where this test does its work.
func TestAnAgentIsSafeToTouchWhileItRuns(t *testing.T) {
	slow := agent.ToolFunc("slow", "takes long enough to be raced",
		func(ctx context.Context, _ struct{}) (agent.Result, error) {
			time.Sleep(30 * time.Millisecond)
			return agent.TextResult("done"), nil
		})
	d := aitest.New(
		aitest.Asks(ai.ToolCall{ID: "1", Name: "slow", Input: "{}"}),
		aitest.Asks(ai.ToolCall{ID: "2", Name: "slow", Input: "{}"}),
		aitest.Says("finished"),
	)
	a := newAgent(t, d, agent.WithTools(slow))

	running := make(chan struct{})
	stop := make(chan struct{})
	var wg sync.WaitGroup

	// Everything a caller is told it may do from elsewhere.
	for _, touch := range []func(){
		func() { a.SetSystem("changed") },
		func() { a.SetTools(slow) },
		func() { a.AddMessages(ai.UserMessage("from outside")) },
		func() { _ = a.Messages() },
	} {
		wg.Add(1)
		go func(f func()) {
			defer wg.Done()
			<-running
			// Paced, not spun: four goroutines hammering the lock starve the
			// turn, and AddMessages in a tight loop grows the conversation
			// that every Messages copies.
			tick := time.NewTicker(100 * time.Microsecond)
			defer tick.Stop()
			for {
				select {
				case <-stop:
					return
				case <-tick.C:
					f()
				}
			}
		}(touch)
	}

	var turnEnded bool
	for e, err := range a.Run(context.Background(), ai.UserMessage("go")) {
		if err != nil {
			t.Fatalf("the turn failed: %v", err)
		}
		if _, ok := e.(agent.TurnStart); ok {
			close(running) // let the other goroutines loose mid-turn
		}
		if _, ok := e.(agent.TurnEnd); ok {
			turnEnded = true
		}
	}
	close(stop)
	wg.Wait()

	if !turnEnded {
		t.Error("the turn never finished")
	}
}

// An agent with no tools offers none, whatever the client was built with. The
// toolset is the agent's, not a suggestion — and until Tools went out
// unconditionally there was no way for it to say so.
func TestAnAgentWithNoToolsOffersNone(t *testing.T) {
	stray := ai.ToolSchema[struct{}]("stray", "configured on the client")
	driver := aitest.New(aitest.Says("ok"))
	client := ai.NewClientWithDriver(driver, ai.Model{ID: "stub", API: "stub"},
		ai.WithTools(stray))

	a, err := agent.New(client)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := collect(t, a, ai.UserMessage("go")); err != nil {
		t.Fatalf("turn failed: %v", err)
	}

	if n := len(driver.Sent()[0].Tools); n != 0 {
		t.Errorf("the endpoint was offered %d tools; the agent has none", n)
	}
}

// Replacing the conversation while a turn runs lands on it at once — that
// is what the lock is for — and is announced at that turn's next step
// boundary. Waiting for the next turn left it unannounced when there was
// no next one, which is a compaction the session never heard about.
func TestAReplacementDuringAnTurnIsAnnouncedAtItsNextStep(t *testing.T) {
	var a *agent.Agent
	swap := agent.ToolFunc("compact", "Replace the conversation.",
		func(context.Context, struct{}) (agent.Result, error) {
			a.SetMessages([]ai.Message{ai.UserMessage("(the summary)")})
			return agent.TextResult("compacted"), nil
		})
	a = newAgent(t, aitest.New(
		aitest.Asks(ai.ToolCall{ID: "c1", Name: "compact", Input: `{}`}),
		aitest.Says("done"),
		aitest.Says("and again"),
	), agent.WithTools(swap))

	during, err := collect(t, a, ai.UserMessage("go"))
	if err != nil {
		t.Fatalf("turn failed: %v", err)
	}

	at := slices.IndexFunc(during, func(e agent.Event) bool {
		_, ok := e.(agent.MessagesReplaced)
		return ok
	})
	if at < 0 {
		t.Fatal("the turn that replaced the conversation never announced it")
	}
	replaced := during[at].(agent.MessagesReplaced)
	if replaced.Turn != 1 {
		t.Errorf("the announcement belongs to turn %d, want the turn that made it", replaced.Turn)
	}
	// It carries the conversation as it stands: the replacement, and the tool
	// results that answering the batch appended to it.
	if len(replaced.Messages) != 2 || replaced.Messages[0].Text() != "(the summary)" {
		t.Fatalf("the announcement carries %d messages starting %q, want the two the agent holds",
			len(replaced.Messages), replaced.Messages[0].Text())
	}
	// Nothing is sent against a conversation whose replacement has not been
	// announced, which is the whole of the rule.
	if !slices.ContainsFunc(during[at:], func(e agent.Event) bool {
		_, ok := e.(agent.InferenceStart)
		return ok
	}) {
		t.Error("the announcement came after the last call of the turn")
	}

	// And the next turn does not announce it a second time.
	next, err := collect(t, a, ai.UserMessage("again"))
	if err != nil {
		t.Fatalf("the next turn failed: %v", err)
	}
	for _, e := range next {
		if _, ok := e.(agent.MessagesReplaced); ok {
			t.Error("the replacement was announced again by the turn after it")
		}
	}
}

// Replacing nothing with nothing happened to nobody: announcing it records a
// snapshot of an empty conversation, which a fold then reads as corrupt.
func TestReplacingAnEmptyConversationWithAnEmptyOneIsNotNews(t *testing.T) {
	a := newAgent(t, aitest.New(aitest.Says("hello"), aitest.Says("still here")))
	a.SetMessages(nil) // what a new session loads as

	events, err := collect(t, a, ai.UserMessage("go"))
	if err != nil {
		t.Fatalf("turn failed: %v", err)
	}
	for _, e := range events {
		if _, ok := e.(agent.MessagesReplaced); ok {
			t.Error("a conversation that was empty and stayed empty was announced as replaced")
		}
	}

	// Clearing one that held something is the opposite: everything announced
	// before it is gone, and a consumer that missed that hands it back.
	a.SetMessages(nil)
	events, err = collect(t, a, ai.UserMessage("go on"))
	if err != nil {
		t.Fatalf("turn failed: %v", err)
	}
	replaced, ok := events[1].(agent.MessagesReplaced)
	if !ok {
		t.Fatalf("clearing a conversation reported %T, want MessagesReplaced", events[1])
	}
	if len(replaced.Messages) != 0 {
		t.Errorf("the announcement carries %d messages, want none", len(replaced.Messages))
	}
}

// A message added while the model gives its final answer is not left for an
// turn nobody may start: this one takes another step to hear it.
func TestAMessageAddedDuringTheLastAnswerExtendsTheTurn(t *testing.T) {
	driver := aitest.New(aitest.Says("waiting on the review"), aitest.Says("got it"))
	a := newAgent(t, driver)

	var ends, starts int
	for e, err := range a.Run(context.Background(), ai.UserMessage("review")) {
		if err != nil {
			t.Fatalf("run: %v", err)
		}
		switch v := e.(type) {
		case agent.InferenceStart:
			if starts++; starts == 1 {
				a.AddMessages(ai.UserMessage("the review finished"))
			}
		case agent.TurnEnd:
			ends++
			if got := v.Message.Text(); got != "got it" {
				t.Errorf("the turn ended on %q, want the answer to the late message", got)
			}
		}
	}
	if ends != 1 || driver.Calls() != 2 {
		t.Fatalf("turns = %d, inferences = %d; want 1 turn of 2 inferences", ends, driver.Calls())
	}
	if msgs := driver.Last().Messages; msgs[len(msgs)-1].Text() != "the review finished" {
		t.Errorf("the second inference did not end on the late message")
	}
	if n := a.Pending(); n != 0 {
		t.Errorf("Pending = %d after the turn, want 0", n)
	}
}

// A message queued after a turn's last step boundary belongs to the
// conversation ahead of the next turn's own input: it was said first, and a
// fold is only the conversation if that order is the truth.
func TestMessagesQueuedBetweenTurnsEnterAheadOfTheNextInput(t *testing.T) {
	a := newAgent(t, aitest.New(aitest.Says("first"), aitest.Says("second")))

	if _, err := outcome(t, a, ai.UserMessage("one")); err != nil {
		t.Fatalf("first turn: %v", err)
	}
	a.AddMessages(ai.UserMessage("said while nothing was running"))

	events, err := collect(t, a, ai.UserMessage("two"))
	if err != nil {
		t.Fatalf("second turn: %v", err)
	}

	var added []string
	for _, e := range events {
		if v, ok := e.(agent.MessageAdded); ok {
			added = append(added, v.Message.Text())
		}
	}
	want := []string{"said while nothing was running", "two", "second"}
	if !slices.Equal(added, want) {
		t.Errorf("the turn announced %v, want %v", added, want)
	}

	var held []string
	for _, m := range a.Messages() {
		held = append(held, m.Text())
	}
	if !slices.Equal(held, append([]string{"one", "first"}, want...)) {
		t.Errorf("the conversation reads %v; the queued message is out of order", held)
	}
}

func TestEmptyPostToolReplyRetriesInPlaceWithoutPollutingHistory(t *testing.T) {
	echo := agent.ToolFunc("echo", "Echo.",
		func(_ context.Context, _ struct{}) (agent.Result, error) {
			return agent.TextResult("tool-output"), nil
		})
	emptyEndTurn := aitest.Streams(ai.Delta{
		Usage:      &ai.Usage{Input: 10, Output: 5, Reasoning: 5},
		StopReason: ai.StopEndTurn,
	})
	d := aitest.New(
		aitest.Asks(ai.ToolCall{ID: "c1", Name: "echo", Input: `{}`}),
		emptyEndTurn,
		aitest.Says("final summary"),
	)
	a := newAgent(t, d, agent.WithTools(echo), agent.WithRetry(2, 0))

	out, err := outcome(t, a, ai.UserMessage("run"))
	if err != nil {
		t.Fatalf("turn failed: %v", err)
	}
	if out.StopReason != agent.StopEndTurn || out.Message.Text() != "final summary" {
		t.Fatalf("outcome = (%q, %q), want (end_turn, final summary)", out.StopReason, out.Message.Text())
	}
	if d.Calls() != 3 {
		t.Fatalf("driver calls = %d, want 3", d.Calls())
	}
	if out.Usage.Reasoning != 5 {
		t.Errorf("usage reasoning = %d, want 5 from retried attempt preserved", out.Usage.Reasoning)
	}
	if got := len(a.Messages()); got != 4 {
		t.Fatalf("messages = %d, want 4: %+v", got, a.Messages())
	}
}

func TestEmptyPostToolReplyEndsGracefullyWhenRetriesExhausted(t *testing.T) {
	echo := agent.ToolFunc("echo", "Echo.",
		func(_ context.Context, _ struct{}) (agent.Result, error) {
			return agent.TextResult("tool-output"), nil
		})
	emptyEndTurn := aitest.Streams(ai.Delta{StopReason: ai.StopEndTurn})
	d := aitest.New(
		aitest.Asks(ai.ToolCall{ID: "c1", Name: "echo", Input: `{}`}),
		emptyEndTurn,
		emptyEndTurn,
	)
	a := newAgent(t, d, agent.WithTools(echo), agent.WithRetry(1, 0))

	out, err := outcome(t, a, ai.UserMessage("run"))
	if err != nil {
		t.Fatalf("turn failed unexpectedly: %v", err)
	}
	if out.StopReason != agent.StopEndTurn || out.Message.Text() != "" {
		t.Fatalf("outcome = (%q, %q), want empty end_turn", out.StopReason, out.Message.Text())
	}
	if d.Calls() != 3 {
		t.Fatalf("driver calls = %d, want 3", d.Calls())
	}
}

func TestMalformedFunctionCallRetriesAndPreservesNonStandardStopReason(t *testing.T) {
	malformed := aitest.Streams(ai.Delta{StopReason: ai.StopReason("MALFORMED_FUNCTION_CALL")})

	t.Run("recovers on retry", func(t *testing.T) {
		d := aitest.New(malformed, aitest.Says("recovered"))
		a := newAgent(t, d, agent.WithRetry(1, 0))
		out, err := outcome(t, a, ai.UserMessage("go"))
		if err != nil || out.StopReason != agent.StopEndTurn || out.Message.Text() != "recovered" {
			t.Fatalf("outcome = (%+v, %v), want recovered end_turn", out, err)
		}
	})

	t.Run("preserves non-standard stop reason when exhausted", func(t *testing.T) {
		d := aitest.New(malformed, malformed)
		a := newAgent(t, d, agent.WithRetry(1, 0))
		out, err := outcome(t, a, ai.UserMessage("go"))
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if out.StopReason != agent.StopReason("MALFORMED_FUNCTION_CALL") {
			t.Fatalf("stop reason = %q, want MALFORMED_FUNCTION_CALL", out.StopReason)
		}
	})
}

func TestEmptyPostToolReplyRetriesWithTrailingRecallMessageAndEmptyStopToolUse(t *testing.T) {
	echo := agent.ToolFunc("echo", "Echo.",
		func(_ context.Context, _ struct{}) (agent.Result, error) {
			return agent.TextResult("tool-output"), nil
		})
	emptyToolUse := aitest.Streams(ai.Delta{StopReason: ai.StopToolUse})
	postInferCalls := 0
	d := aitest.New(
		aitest.Asks(ai.ToolCall{ID: "c1", Name: "echo", Input: `{}`}),
		emptyToolUse,
		aitest.Says("recovered after recall"),
	)
	a := newAgent(t, d,
		agent.WithTools(echo),
		agent.WithRetry(2, 0),
		agent.WithHooks(agent.Hook{
			PreInfer: func(_ context.Context, inf *agent.Inference) error {
				if len(inf.Messages) > 0 && inf.Messages[len(inf.Messages)-1].Content.Has(ai.BlockToolResult) {
					inf.Messages = append(inf.Messages, ai.UserMessage("<memory-recall>fact</memory-recall>"))
				}
				return nil
			},
			PostInfer: func(_ context.Context, _ *ai.Response) error {
				postInferCalls++
				return nil
			},
		}),
	)

	out, err := outcome(t, a, ai.UserMessage("run"))
	if err != nil {
		t.Fatalf("turn failed: %v", err)
	}
	if out.StopReason != agent.StopEndTurn || out.Message.Text() != "recovered after recall" {
		t.Fatalf("outcome = (%q, %q), want recovered reply", out.StopReason, out.Message.Text())
	}
	if postInferCalls != 2 {
		t.Fatalf("postInferCalls = %d, want 2", postInferCalls)
	}
}

func TestEmptyPostToolReplyDoesNotRetryWhenRetriesDisabled(t *testing.T) {
	echo := agent.ToolFunc("echo", "Echo.",
		func(_ context.Context, _ struct{}) (agent.Result, error) {
			return agent.TextResult("tool-output"), nil
		})
	d := aitest.New(
		aitest.Asks(ai.ToolCall{ID: "c1", Name: "echo", Input: `{}`}),
		aitest.Streams(ai.Delta{StopReason: ai.StopEndTurn}),
	)
	a := newAgent(t, d, agent.WithTools(echo))
	out, err := outcome(t, a, ai.UserMessage("run"))
	if err != nil || out.StopReason != agent.StopEndTurn || d.Calls() != 2 {
		t.Fatalf("outcome=(%+v, %v) calls=%d, want empty end_turn with 2 calls", out, err, d.Calls())
	}
}
