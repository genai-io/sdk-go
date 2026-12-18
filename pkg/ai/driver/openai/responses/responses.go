// Package responses implements the OpenAI Responses protocol.
//
//	import _ "github.com/genai-io/sdk-go/pkg/ai/driver/openai/responses"
//
// # Where things live
//
//	responses.go  construction and Stream
//	codex.go      subscription model discovery
//	request.go    an ai.Request translated into Responses wire params
//	errors.go     this protocol's failures, including the ones that arrive
//	              inside a 200
package responses

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"io"
	"iter"
	"slices"
	"strings"

	"github.com/genai-io/sdk-go/pkg/ai"
	eventstream "github.com/genai-io/sdk-go/pkg/ai/driver/internal/sse"
	"github.com/genai-io/sdk-go/pkg/ai/driver/openai/internal/oai"
)

const name = string(ai.APIOpenAIResponses)

func init() { ai.RegisterAPI(ai.APIOpenAIResponses, New) }

type driver struct {
	client   *oai.Client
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
		body := d.buildParams(req)
		body["stream"] = true

		res, err := d.client.PostStream(ctx, "responses", body)
		if err != nil {
			yield(ai.Delta{}, fail.WrapStream(err))
			return
		}
		defer func() { _ = res.Body.Close() }()

		var calls []streamedCall
		at := make(map[string]int)
		track := func(fn outputItem) *streamedCall {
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

		refused := false
		complete := false
		thought := false
		var terminalErr error
		var streamErr error

		textStreamed := newPartTracker()
		refusalStreamed := newPartTracker()
		emitMessage := func(outputIndex int64, msg outputItem) bool {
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
		emitCompletedMessages := func(resp wireResponse) bool {
			for oi, item := range resp.Output {
				if item.Type == "message" && !emitMessage(int64(oi), item) {
					return false
				}
			}
			return true
		}

	events:
		for ev, err := range eventstream.Events(res.Body) {
			if err != nil {
				streamErr = err
				break events
			}
			data := bytes.TrimSpace(ev.Data)
			if len(data) == 0 || bytes.Equal(data, []byte("[DONE]")) {
				continue
			}

			var event streamEvent
			if err := json.Unmarshal(data, &event); err != nil {
				streamErr = err
				break events
			}
			eventType := cmp.Or(event.Type, ev.Type)

			switch eventType {
			case "response.output_text.delta":
				if event.Delta != "" {
					textStreamed.mark(event.ItemID, event.OutputIndex, event.ContentIndex)
				}
				if !yield(ai.Delta{Block: ai.TextBlock(event.Delta)}, nil) {
					return
				}

			case "response.output_text.done":
				if event.Text != "" && !textStreamed.seen(event.ItemID, event.OutputIndex, event.ContentIndex) {
					textStreamed.mark(event.ItemID, event.OutputIndex, event.ContentIndex)
					if !yield(ai.Delta{Block: ai.TextBlock(event.Text)}, nil) {
						return
					}
				}

			case "response.refusal.delta":
				refused = true
				if event.Delta != "" {
					refusalStreamed.mark(event.ItemID, event.OutputIndex, event.ContentIndex)
				}
				if !yield(ai.Delta{
					Block:      ai.TextBlock(event.Delta),
					StopReason: ai.StopRefusal,
				}, nil) {
					return
				}

			case "response.refusal.done":
				if event.Refusal != "" && !refusalStreamed.seen(event.ItemID, event.OutputIndex, event.ContentIndex) {
					refused = true
					refusalStreamed.mark(event.ItemID, event.OutputIndex, event.ContentIndex)
					if !yield(ai.Delta{
						Block:      ai.TextBlock(event.Refusal),
						StopReason: ai.StopRefusal,
					}, nil) {
						return
					}
				}

			case "response.reasoning_summary_part.added":
				if thought {
					if !yield(ai.Delta{Block: ai.ThinkingBlock("\n\n", "")}, nil) {
						return
					}
				}

			case "response.reasoning_summary_text.delta":
				thought = true
				if !yield(ai.Delta{Block: ai.ThinkingBlock(event.Delta, "")}, nil) {
					return
				}

			case "response.reasoning_text.delta":
				thought = true
				if !yield(ai.Delta{Block: ai.ThinkingBlock(event.Delta, "")}, nil) {
					return
				}

			case "response.output_item.added":
				if event.Item.Type != "function_call" {
					continue
				}
				track(event.Item)

			case "response.function_call_arguments.delta":
				if i, ok := at[event.ItemID]; ok && event.Delta != "" {
					calls[i].Input += event.Delta
					call := calls[i]
					if !yield(ai.Delta{Progress: &ai.Progress{ToolCallID: call.ID, ToolName: call.Name, InputBytes: len(call.Input)}}, nil) {
						return
					}
				}

			case "response.output_item.done":
				item := event.Item
				switch item.Type {
				case "message":
					if !emitMessage(event.OutputIndex, item) {
						return
					}
				case "reasoning":
					if reasoning, ok := extractReasoningItem(item); ok {
						if !yield(ai.Delta{Block: ai.ReasoningBlock(reasoning)}, nil) {
							return
						}
					}
				case "function_call":
					call := track(item)
					if item.Arguments != "" {
						call.Input = item.Arguments
					}
					call.emitted = true
					if !yield(ai.Delta{Block: ai.ToolCallBlock(call.ToolCall)}, nil) {
						return
					}
				}

			case "response.completed":
				resp := event.Response
				complete = true
				if !emitCompletedMessages(resp) {
					return
				}
				switch resp.Status {
				case "incomplete":
					if !yield(finalDelta(resp, incompleteStop(resp)), nil) {
						return
					}
				case "failed":
					if !yield(finalDelta(resp, ai.StopError), nil) {
						return
					}
					terminalErr = d.responseError(resp.Error.Code, resp.Error.Message)
					break events
				case "completed", "":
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
				resp := event.Response
				if !emitCompletedMessages(resp) {
					return
				}
				if !yield(finalDelta(resp, incompleteStop(resp)), nil) {
					return
				}

			case "response.failed":
				resp := event.Response
				if !yield(finalDelta(resp, ai.StopError), nil) {
					return
				}
				terminalErr = d.responseError(resp.Error.Code, resp.Error.Message)
				break events

			case "error":
				terminalErr = d.responseError(event.Code, event.Message)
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
		case streamErr != nil:
			yield(ai.Delta{}, fail.WrapStream(streamErr))
		case !complete:
			yield(ai.Delta{}, fail.WrapStream(io.ErrUnexpectedEOF))
		}
	}
}

type streamEvent struct {
	Type         string       `json:"type"`
	ItemID       string       `json:"item_id"`
	OutputIndex  int64        `json:"output_index"`
	ContentIndex int64        `json:"content_index"`
	Delta        string       `json:"delta"`
	Text         string       `json:"text"`
	Refusal      string       `json:"refusal"`
	Code         string       `json:"code"`
	Message      string       `json:"message"`
	Item         outputItem   `json:"item"`
	Response     wireResponse `json:"response"`
}

type outputItem struct {
	Type             string `json:"type"`
	ID               string `json:"id"`
	CallID           string `json:"call_id"`
	Name             string `json:"name"`
	Arguments        string `json:"arguments"`
	EncryptedContent string `json:"encrypted_content"`
	Summary          []struct {
		Text string `json:"text"`
	} `json:"summary"`
	Content []struct {
		Type    string `json:"type"`
		Text    string `json:"text"`
		Refusal string `json:"refusal"`
	} `json:"content"`
}

type wireResponse struct {
	ID                string       `json:"id"`
	Model             string       `json:"model"`
	Status            string       `json:"status"`
	Output            []outputItem `json:"output"`
	IncompleteDetails struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
	Usage struct {
		InputTokens        int `json:"input_tokens"`
		OutputTokens       int `json:"output_tokens"`
		InputTokensDetails struct {
			CachedTokens     int `json:"cached_tokens"`
			CacheWriteTokens int `json:"cache_write_tokens"`
		} `json:"input_tokens_details"`
		OutputTokensDetails struct {
			ReasoningTokens int `json:"reasoning_tokens"`
		} `json:"output_tokens_details"`
	} `json:"usage"`
}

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

func incompleteStop(resp wireResponse) ai.StopReason {
	if resp.IncompleteDetails.Reason == "content_filter" {
		return ai.StopRefusal
	}
	return ai.StopMaxTokens
}

func finalDelta(resp wireResponse, stop ai.StopReason) ai.Delta {
	details := resp.Usage.InputTokensDetails
	fresh, cached := ai.SplitPromptTokens(resp.Usage.InputTokens, details.CachedTokens)
	fresh, written := ai.SplitPromptTokens(fresh, details.CacheWriteTokens)
	return ai.Delta{
		Model:      resp.Model,
		ID:         resp.ID,
		StopReason: stop,
		Usage: &ai.Usage{
			Input:      fresh,
			Output:     resp.Usage.OutputTokens,
			Reasoning:  resp.Usage.OutputTokensDetails.ReasoningTokens,
			CacheRead:  cached,
			CacheWrite: written,
		},
	}
}

// Models lists the models the endpoint serves, filtered to text-capable models.
func (d *driver) Models(ctx context.Context) ([]ai.Model, error) {
	if d.compat.CodexModelListing {
		return d.codexModels(ctx)
	}
	var page struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := d.client.GetJSON(ctx, "models", nil, &page); err != nil {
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

type streamedCall struct {
	ai.ToolCall
	emitted bool
}

func callKey(fn outputItem) string {
	if fn.CallID != "" {
		return fn.CallID
	}
	return fn.ID
}

func extractReasoningItem(item outputItem) (ai.ReasoningItem, bool) {
	if item.EncryptedContent == "" {
		return ai.ReasoningItem{}, false
	}
	var summary strings.Builder
	for i, part := range item.Summary {
		if i > 0 {
			summary.WriteString("\n\n")
		}
		summary.WriteString(part.Text)
	}
	return ai.ReasoningItem{
		API:              ai.APIOpenAIResponses,
		ID:               item.ID,
		EncryptedContent: item.EncryptedContent,
		Summary:          summary.String(),
	}, true
}

var (
	_ ai.Driver      = (*driver)(nil)
	_ ai.ModelLister = (*driver)(nil)
)
