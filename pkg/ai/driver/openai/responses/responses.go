// Package responses implements the OpenAI Responses protocol.
//
//	import _ "github.com/genai-io/sdk-go/pkg/ai/driver/openai/responses"
//
// # Where things live
//
//	responses.go  construction and Stream
//	codex.go      subscription model discovery
//	request.go    an ai.Request translated into Responses params
//	errors.go     this protocol's failures, including the ones that arrive
//	              inside a 200
package responses

import (
	"context"
	"io"
	"iter"
	"slices"
	"strings"

	sdk "github.com/openai/openai-go/v3"
	wire "github.com/openai/openai-go/v3/responses"

	"github.com/genai-io/sdk-go/pkg/ai"
	"github.com/genai-io/sdk-go/pkg/ai/driver/openai/internal/oai"
)

// name is the driver's identifier.
const name = string(ai.APIOpenAIResponses)

func init() { ai.RegisterAPI(ai.APIOpenAIResponses, New) }

// driver talks to one Responses endpoint.
type driver struct {
	client   sdk.Client
	model    ai.Model
	compat   ai.OpenAIResponsesCompat
	versions *codexVersionCache
}

// New builds a driver from a Config. Registered as the factory for
// ai.APIOpenAIResponses.
func New(cfg ai.Config) (ai.Driver, error) {
	return &driver{
		client:   oai.NewClient(cfg),
		model:    cfg.Model,
		compat:   ai.CompatOf[ai.OpenAIResponsesCompat](cfg.Model),
		versions: codexVersions,
	}, nil
}

// Name identifies the driver.
func (d *driver) Name() string { return name }

// Stream runs one Responses call.
func (d *driver) Stream(ctx context.Context, req *ai.Request) iter.Seq2[ai.Delta, error] {
	return func(yield func(ai.Delta, error) bool) {
		stream := d.client.Responses.NewStreaming(ctx, d.buildParams(req))
		defer func() { _ = stream.Close() }() // the request is over; a close error changes nothing

		// A call is keyed by its call_id, the one name every event agrees on:
		// argument deltas carry only an output-item ID, which some endpoints
		// re-encode per event, so at maps both to the call and the finished
		// item's arguments are taken whole. Calls not finished are emitted at
		// the end, in the order they began.
		var calls []streamedCall
		at := make(map[string]int)
		track := func(fn wire.ResponseFunctionToolCall) *streamedCall {
			key := callKey(fn)
			i, ok := at[key]
			if !ok {
				i = len(calls)
				at[key] = i
				calls = append(calls, streamedCall{ToolCall: ai.ToolCall{ID: fn.CallID, Name: fn.Name}})
			}
			if fn.ID != "" {
				at[fn.ID] = i
			}
			return &calls[i]
		}
		// A refusal is finished off by an ordinary response.completed, whose
		// stop reason would otherwise overwrite the refusal.
		refused := false
		complete := false
		thought := false
		var terminalErr error

		// Track parts that already emitted non-empty text or refusal so .done /
		// output_item.done / response.completed fallbacks recover non-delta
		// gateways without duplicating streamed text.
		textStreamed := newPartTracker()
		refusalStreamed := newPartTracker()
		emitMessage := func(outputIndex int64, msg wire.ResponseOutputMessage) bool {
			for ci, part := range msg.Content {
				switch part.Type {
				case "output_text":
					if part.Text != "" && !textStreamed.seen(msg.ID, outputIndex, int64(ci)) {
						textStreamed.mark(msg.ID, outputIndex, int64(ci))
						if !yield(ai.Delta{Block: ai.TextBlock(part.Text)}, nil) {
							return false
						}
					}
				case "refusal":
					if part.Refusal != "" && !refusalStreamed.seen(msg.ID, outputIndex, int64(ci)) {
						refusalStreamed.mark(msg.ID, outputIndex, int64(ci))
						refused = true
						if !yield(ai.Delta{Block: ai.TextBlock(part.Refusal), StopReason: ai.StopRefusal}, nil) {
							return false
						}
					}
				}
			}
			return true
		}
		emitCompletedMessages := func(resp wire.Response) bool {
			for oi, item := range resp.Output {
				if item.Type == "message" && !emitMessage(int64(oi), item.AsMessage()) {
					return false
				}
			}
			return true
		}

	events:
		for stream.Next() {
			event := stream.Current()

			switch event.Type {
			case "response.output_text.delta":
				delta := event.AsResponseOutputTextDelta()
				if delta.Delta != "" {
					textStreamed.mark(delta.ItemID, delta.OutputIndex, delta.ContentIndex)
				}
				if !yield(ai.Delta{Block: ai.TextBlock(delta.Delta)}, nil) {
					return
				}

			case "response.output_text.done":
				done := event.AsResponseOutputTextDone()
				if done.Text != "" && !textStreamed.seen(done.ItemID, done.OutputIndex, done.ContentIndex) {
					textStreamed.mark(done.ItemID, done.OutputIndex, done.ContentIndex)
					if !yield(ai.Delta{Block: ai.TextBlock(done.Text)}, nil) {
						return
					}
				}

			case "response.refusal.delta":
				// A refusal is an answer, not a failure: the text is what the
				// model produced, and the stop reason is what says it declined.
				delta := event.AsResponseRefusalDelta()
				refused = true
				if delta.Delta != "" {
					refusalStreamed.mark(delta.ItemID, delta.OutputIndex, delta.ContentIndex)
				}
				if !yield(ai.Delta{
					Block:      ai.TextBlock(delta.Delta),
					StopReason: ai.StopRefusal,
				}, nil) {
					return
				}

			case "response.refusal.done":
				done := event.AsResponseRefusalDone()
				if done.Refusal != "" && !refusalStreamed.seen(done.ItemID, done.OutputIndex, done.ContentIndex) {
					refused = true
					refusalStreamed.mark(done.ItemID, done.OutputIndex, done.ContentIndex)
					if !yield(ai.Delta{
						Block:      ai.TextBlock(done.Refusal),
						StopReason: ai.StopRefusal,
					}, nil) {
						return
					}
				}

			case "response.reasoning_summary_part.added":
				// The summary streams as discrete parts, each a self-contained
				// "**headline**\n\nbody" with no separator between them, and a
				// later reasoning item's parts count from 0 again. Without a
				// break, two bold headlines collide into "…truncation****Updating…".
				if thought {
					if !yield(ai.Delta{Block: ai.ThinkingBlock("\n\n", "")}, nil) {
						return
					}
				}

			case "response.reasoning_summary_text.delta":
				thought = true
				if !yield(ai.Delta{Block: ai.ThinkingBlock(event.AsResponseReasoningSummaryTextDelta().Delta, "")}, nil) {
					return
				}

			case "response.reasoning_text.delta":
				thought = true
				if !yield(ai.Delta{Block: ai.ThinkingBlock(event.AsResponseReasoningTextDelta().Delta, "")}, nil) {
					return
				}

			case "response.output_item.added":
				item := event.AsResponseOutputItemAdded()
				if item.Item.Type != "function_call" {
					continue
				}
				track(item.Item.AsFunctionCall())

			case "response.function_call_arguments.delta":
				delta := event.AsResponseFunctionCallArgumentsDelta()
				if i, ok := at[delta.ItemID]; ok && delta.Delta != "" {
					calls[i].Input += delta.Delta
					call := calls[i]
					if !yield(ai.Delta{Progress: &ai.Progress{ToolCallID: call.ID, ToolName: call.Name, InputBytes: len(call.Input)}}, nil) {
						return
					}
				}

			case "response.output_item.done":
				done := event.AsResponseOutputItemDone()
				item := done.Item
				switch item.Type {
				case "message":
					if !emitMessage(done.OutputIndex, item.AsMessage()) {
						return
					}
				case "reasoning":
					if reasoning, ok := extractReasoningItem(item); ok {
						if !yield(ai.Delta{Block: ai.ReasoningBlock(reasoning)}, nil) {
							return
						}
					}
				case "function_call":
					fn := item.AsFunctionCall()
					call := track(fn)
					if fn.Arguments != "" {
						call.Input = fn.Arguments
					}
					call.emitted = true
					if !yield(ai.Delta{Block: ai.ToolCallBlock(call.ToolCall)}, nil) {
						return
					}
				}

			case "response.completed":
				resp := event.AsResponseCompleted().Response
				complete = true
				if !emitCompletedMessages(resp) {
					return
				}
				// A Responses-compatible endpoint that emits only this event
				// says which outcome it means in the status.
				switch resp.Status {
				case wire.ResponseStatusIncomplete:
					if !yield(finalDelta(resp, incompleteStop(resp)), nil) {
						return
					}
				case wire.ResponseStatusFailed:
					if !yield(finalDelta(resp, ai.StopError), nil) {
						return
					}
					terminalErr = d.responseError(string(resp.Error.Code), resp.Error.Message)
					break events
				case wire.ResponseStatusCompleted, "":
					if !yield(finalDelta(resp, endOfTurn(refused, len(calls) > 0)), nil) {
						return
					}
				default:
					if !yield(finalDelta(resp, ai.StopReason(resp.Status)), nil) {
						return
					}
				}

			case "response.incomplete":
				complete = true
				// Incomplete and failed are event types of their own, not a
				// status inside response.completed.
				resp := event.AsResponseIncomplete().Response
				if !emitCompletedMessages(resp) {
					return
				}
				if !yield(finalDelta(resp, incompleteStop(resp)), nil) {
					return
				}

			case "response.failed":
				resp := event.AsResponseFailed().Response
				if !yield(finalDelta(resp, ai.StopError), nil) {
					return
				}
				terminalErr = d.responseError(string(resp.Error.Code), resp.Error.Message)
				break events

			case "error":
				e := event.AsError()
				terminalErr = d.responseError(e.Code, e.Message)
				break events
			}
		}

		for _, call := range calls {
			if call.emitted {
				continue
			}
			if !yield(ai.Delta{Block: ai.ToolCallBlock(call.ToolCall)}, nil) {
				return
			}
		}
		switch {
		case terminalErr != nil:
			yield(ai.Delta{}, terminalErr)
		case stream.Err() != nil:
			yield(ai.Delta{}, fail.WrapStream(stream.Err()))
		case !complete:
			yield(ai.Delta{}, fail.WrapStream(io.ErrUnexpectedEOF))
		}
	}
}

// partTracker remembers which message parts have already emitted non-empty
// text or refusal. Tracking by item_id (when present) as well as
// (output_index, content_index) prevents duplicate output when a gateway omits
// an earlier reasoning item from response.completed.response.output (shifting
// slice indices) without suppressing distinct messages that share index 0.
type partTracker struct {
	byItem      map[itemPartKey]bool
	byIndex     map[indexPartKey]bool
	byIndexNoID map[indexPartKey]bool
}

type itemPartKey struct {
	itemID  string
	content int64
}

type indexPartKey struct {
	output, content int64
}

func newPartTracker() partTracker {
	return partTracker{
		byItem:      make(map[itemPartKey]bool),
		byIndex:     make(map[indexPartKey]bool),
		byIndexNoID: make(map[indexPartKey]bool),
	}
}

func (p partTracker) seen(itemID string, outputIndex, contentIndex int64) bool {
	idx := indexPartKey{output: outputIndex, content: contentIndex}
	if itemID != "" {
		return p.byItem[itemPartKey{itemID: itemID, content: contentIndex}] || p.byIndexNoID[idx]
	}
	return p.byIndex[idx]
}

func (p partTracker) mark(itemID string, outputIndex, contentIndex int64) {
	idx := indexPartKey{output: outputIndex, content: contentIndex}
	p.byIndex[idx] = true
	if itemID != "" {
		p.byItem[itemPartKey{itemID: itemID, content: contentIndex}] = true
	} else {
		p.byIndexNoID[idx] = true
	}
}

// endOfTurn says why a response that ran to completion stopped.
func endOfTurn(refused, calledTools bool) ai.StopReason {
	switch {
	case refused:
		return ai.StopRefusal
	case calledTools:
		return ai.StopToolUse
	default:
		return ai.StopEndTurn
	}
}

// incompleteStop says why a response stopped short. A reason this driver does
// not know is taken as the cap, the common case.
func incompleteStop(resp wire.Response) ai.StopReason {
	if resp.IncompleteDetails.Reason == "content_filter" {
		return ai.StopRefusal
	}
	return ai.StopMaxTokens
}

// finalDelta reads the token accounting off a terminal response. All three
// terminal events carry the same Response, so the three of them share this.
func finalDelta(resp wire.Response, stop ai.StopReason) ai.Delta {
	// input_tokens is the whole prompt; the cached and newly cached slices
	// sit under input_tokens_details.
	details := resp.Usage.InputTokensDetails
	fresh, cached := ai.SplitPromptTokens(int(resp.Usage.InputTokens), int(details.CachedTokens))
	fresh, written := ai.SplitPromptTokens(fresh, int(details.CacheWriteTokens))
	return ai.Delta{
		Model:      string(resp.Model),
		ID:         resp.ID,
		StopReason: stop,
		Usage: &ai.Usage{
			Input:  fresh,
			Output: int(resp.Usage.OutputTokens),
			// Reasoning is already inside output_tokens; it travels separately
			// only so a caller can see what the thinking cost.
			Reasoning:  int(resp.Usage.OutputTokensDetails.ReasoningTokens),
			CacheRead:  cached,
			CacheWrite: written,
		},
	}
}

// Models lists the models the endpoint serves, filtered to the ones that can
// answer a Responses request — the listing also carries image, audio,
// embedding and moderation models, which would only be noise in a model
// picker.
func (d *driver) Models(ctx context.Context) ([]ai.Model, error) {
	if d.compat.CodexModelListing {
		return d.codexModels(ctx)
	}
	page, err := d.client.Models.List(ctx)
	if err != nil {
		return nil, fail.Wrap(err)
	}
	out := make([]ai.Model, 0, len(page.Data))
	for _, m := range page.Data {
		if !isTextModel(m.ID) {
			continue
		}
		out = append(out, ai.Model{ID: m.ID, Name: m.ID, API: ai.APIOpenAIResponses, Vendor: d.model.Vendor})
	}
	slices.SortFunc(out, func(a, b ai.Model) int { return strings.Compare(a.ID, b.ID) })
	return out, nil
}

// nonTextPrefixes and nonTextFragments name the model families that cannot
// serve a text completion.
var (
	nonTextPrefixes = []string{
		"dall-e", "tts-", "whisper-", "text-embedding", "omni-moderation",
		"davinci", "babbage", "sora", "gpt-image",
	}
	nonTextFragments = []string{"-tts", "-transcribe", "-realtime", "computer-use"}
)

func isTextModel(id string) bool {
	return !slices.ContainsFunc(nonTextPrefixes, func(p string) bool { return strings.HasPrefix(id, p) }) &&
		!slices.ContainsFunc(nonTextFragments, func(f string) bool { return strings.Contains(id, f) }) &&
		!strings.HasSuffix(id, "-instruct")
}

// streamedCall is one function call as its events arrive.
type streamedCall struct {
	ai.ToolCall
	emitted bool
}

// callKey names a function call across its events: its call_id, or the item
// ID for an endpoint that leaves call_id out.
func callKey(fn wire.ResponseFunctionToolCall) string {
	if fn.CallID != "" {
		return fn.CallID
	}
	return fn.ID
}

// extractReasoningItem keeps only replayable state. Without encrypted content
// an item cannot restore anything.
func extractReasoningItem(item wire.ResponseOutputItemUnion) (ai.ReasoningItem, bool) {
	r := item.AsReasoning()
	if r.EncryptedContent == "" {
		return ai.ReasoningItem{}, false
	}
	var summary strings.Builder
	for i, part := range r.Summary {
		if i > 0 {
			summary.WriteString("\n\n")
		}
		summary.WriteString(part.Text)
	}
	return ai.ReasoningItem{
		API: ai.APIOpenAIResponses,
		ID:  r.ID, EncryptedContent: r.EncryptedContent, Summary: summary.String(),
	}, true
}

var (
	_ ai.Driver      = (*driver)(nil)
	_ ai.ModelLister = (*driver)(nil)
)
