package ai

import (
	"fmt"
	"reflect"
)

// CompatOf returns a model's protocol compatibility flags, or the zero value
// when it carries none or carries a different protocol's.
//
//	compat := ai.CompatOf[ai.AnthropicCompat](model)
//	if compat.ForceAdaptiveThinking { … }
func CompatOf[T any](m Model) T {
	c, _ := m.Compat.(T)
	return c
}

// AnthropicCompat is the behavior an Anthropic Messages endpoint needs, beyond
// what its model ID says. Every field's zero value is the first-party
// Anthropic behavior, so a third-party endpoint states only its differences.
type AnthropicCompat struct {
	// ForceAdaptiveThinking sends thinking: {"type": "adaptive"} with the
	// level in output_config.effort, instead of a budget.
	ForceAdaptiveThinking bool `json:"force_adaptive_thinking,omitempty"`

	// BearerAuth sends the credential as Authorization: Bearer rather than in
	// x-api-key. Volcengine Ark wants this.
	BearerAuth bool `json:"bearer_auth,omitempty"`

	// NoTemperature omits the temperature field. Claude Opus 4.7 and later
	// reject a non-default value.
	NoTemperature bool `json:"no_temperature,omitempty"`
}

// ThinkingFormat is which request field an OpenAI Chat Completions endpoint
// puts its reasoning switch in.
type ThinkingFormat string

const (
	// ThinkingNone means the endpoint has no reasoning switch.
	ThinkingNone ThinkingFormat = ""
	// ThinkingEffort sends reasoning_effort: <value>, omitting it when the
	// rung's value is empty. OpenAI's own spelling.
	ThinkingEffort ThinkingFormat = "effort"
	// ThinkingEffortOrDisable is ThinkingEffort, except that an empty value
	// sends thinking: {"type": "disabled"} — DeepSeek reasons unless told not
	// to, so omitting the field would leave it on.
	ThinkingEffortOrDisable ThinkingFormat = "effort_or_disable"
	// ThinkingType sends thinking: {"type": <value>}. Moonshot and Z.ai.
	ThinkingType ThinkingFormat = "thinking_type"
	// ThinkingEnableFlag sends enable_thinking: true plus thinking_budget from
	// the rung. Alibaba DashScope.
	ThinkingEnableFlag ThinkingFormat = "enable_thinking"
	// ThinkingReasoningObject sends reasoning: {"effort": <value>}, the shape
	// OpenRouter normalizes every upstream onto.
	ThinkingReasoningObject ThinkingFormat = "reasoning_object"
)

// OpenAIChatCompat is the behavior an OpenAI Chat Completions endpoint needs.
// Zero values are OpenAI's own behavior.
type OpenAIChatCompat struct {
	// Thinking is which field carries the reasoning switch.
	Thinking ThinkingFormat `json:"thinking,omitempty"`

	// ReasoningContent sends a reasoning_content field on every assistant
	// message, empty when there is none. Moonshot and Z.ai reject a
	// thinking-enabled request whose history omits it.
	ReasoningContent bool `json:"reasoning_content,omitempty"`

	// ReasoningOpaque replays Copilot-style reasoning_opaque / reasoning_text
	// on assistant messages and extra_content.google.thought_signature on tool
	// calls so reasoning models keep continuity across multi-turn tool loops.
	ReasoningOpaque bool `json:"reasoning_opaque,omitempty"`

	// ReasoningDetails replays OpenRouter-style reasoning_details blocks on
	// assistant messages across multi-turn tool loops.
	ReasoningDetails bool `json:"reasoning_details,omitempty"`

	// FlattenUserText joins text-only user messages into a string for endpoints
	// that require it. Multi-block messages otherwise keep their text parts.
	FlattenUserText bool `json:"flatten_user_text,omitempty"`
}

// ReasoningDetailsID marks an APIOpenAIChat ReasoningItem whose EncryptedContent
// stores a marshaled OpenRouter reasoning_details JSON array.
const ReasoningDetailsID = "reasoning_details"

// OpenAIResponsesCompat is the behavior an OpenAI Responses endpoint needs.
type OpenAIResponsesCompat struct {
	// FlattenUserText joins text-only user messages into a string for endpoints
	// that require it. Multi-block messages otherwise keep their text parts.
	FlattenUserText bool `json:"flatten_user_text,omitempty"`

	// NoLongCacheRetention marks an endpoint that rejects
	// prompt_cache_retention. A request asking for CacheLong falls back to the
	// default lifetime rather than failing.
	NoLongCacheRetention bool `json:"no_long_cache_retention,omitempty"`

	// NoMaxOutputTokens marks a backend that rejects max_output_tokens, such
	// as the ChatGPT/Codex subscription endpoint. The request is sent uncapped.
	NoMaxOutputTokens bool `json:"no_max_output_tokens,omitempty"`

	// CodexModelListing marks a backend that lists its models the way the
	// Codex CLI reads them — under "models", keyed by slug, at
	// /models?client_version= — as the ChatGPT/Codex subscription endpoint
	// does. Its protocol's /models answers 401 there.
	CodexModelListing bool `json:"codex_model_listing,omitempty"`

	// CodexClientVersion pins the subscription catalog's client version.
	// Empty discovers the latest stable Codex CLI version, with an offline fallback.
	CodexClientVersion string `json:"codex_client_version,omitempty"`
}

// GoogleCompat is the behavior a Google GenAI endpoint needs.
type GoogleCompat struct {
	// ThinkingLevel sends thinkingConfig.thinkingLevel — Gemini 3's control —
	// instead of the thinkingBudget that Gemini 2.5 takes.
	ThinkingLevel bool `json:"thinking_level,omitempty"`
}

// compatTypes maps a protocol to the compat type it expects.
var compatTypes = map[API]reflect.Type{
	APIAnthropicMessages: reflect.TypeFor[AnthropicCompat](),
	APIAnthropicVertex:   reflect.TypeFor[AnthropicCompat](),
	APIOpenAIChat:        reflect.TypeFor[OpenAIChatCompat](),
	APIOpenAIResponses:   reflect.TypeFor[OpenAIResponsesCompat](),
	APIGoogleGenAI:       reflect.TypeFor[GoogleCompat](),
	APIGoogleVertex:      reflect.TypeFor[GoogleCompat](),
}

// checkCompat reports a compat value that does not belong to the model's
// protocol.
func (m Model) checkCompat() error {
	if m.Compat == nil {
		return nil
	}
	want, ok := compatTypes[m.API]
	if !ok {
		return nil
	}
	if got := reflect.TypeOf(m.Compat); got != want {
		return &Error{Kind: KindUnsupported, Message: fmt.Sprintf(
			"model %s speaks %s, but carries %s as its compat; %s expects %s, "+
				"and the mismatch would be ignored rather than reported",
			m, m.API, got, m.API, want)}
	}
	return nil
}
