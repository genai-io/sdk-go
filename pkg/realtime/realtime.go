// Package realtime defines vendor-neutral contracts for full-duplex,
// bidirectional speech-to-speech realtime sessions (such as Google Gemini Live
// and OpenAI Realtime).
package realtime

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"sync"
	"time"
)

// Protocol identifies a realtime bidirectional transport wire protocol.
type Protocol string

const (
	ProtocolGoogleLive       Protocol = "google-live"
	ProtocolGoogleVertexLive Protocol = "google-vertex-live"
)

var (
	ErrSessionClosed       = errors.New("realtime: session closed")
	ErrUnsupportedProtocol = errors.New("realtime: unsupported protocol")
)

// Error reports a protocol- or transport-level failure from a realtime driver.
type Error struct {
	Protocol Protocol
	Code     string
	Message  string
	Err      error
}

func (e *Error) Error() string {
	prefix := "realtime"
	if e.Protocol != "" {
		prefix = fmt.Sprintf("realtime (%s)", e.Protocol)
	}
	msg := e.Message
	if e.Code != "" {
		if msg != "" {
			msg = fmt.Sprintf("%s: %s", e.Code, msg)
		} else {
			msg = e.Code
		}
	}
	switch {
	case msg != "" && e.Err != nil:
		return fmt.Sprintf("%s: %s: %v", prefix, msg, e.Err)
	case msg != "":
		return fmt.Sprintf("%s: %s", prefix, msg)
	case e.Err != nil:
		return fmt.Sprintf("%s: %v", prefix, e.Err)
	default:
		return prefix + ": unknown error"
	}
}

func (e *Error) Unwrap() error { return e.Err }

// AudioFormat describes raw PCM audio framing sent to or received from a
// realtime session.
type AudioFormat struct {
	MIMEType   string
	SampleRate int
	Channels   int
}

var (
	DefaultInputAudioFormat  = AudioFormat{MIMEType: "audio/pcm;rate=16000", SampleRate: 16000, Channels: 1}
	DefaultOutputAudioFormat = AudioFormat{MIMEType: "audio/pcm;rate=24000", SampleRate: 24000, Channels: 1}
)

// Tool describes a function tool exposed to the realtime model.
type Tool struct {
	Name        string
	Description string
	Parameters  map[string]any
}

// VertexConfig configures Google Cloud Vertex AI realtime sessions.
type VertexConfig struct {
	Project string
	Region  string
	// TokenFunc optionally returns an OAuth2 bearer access token. When nil,
	// the Vertex driver falls back to Google Application Default Credentials.
	TokenFunc func(ctx context.Context) (string, error)
}

// Config configures a realtime session connection.
type Config struct {
	Protocol Protocol
	Model    string
	APIKey   string
	BaseURL  string
	Headers  http.Header
	// HTTPClient optionally overrides the HTTP client used for the WebSocket handshake.
	HTTPClient *http.Client
	Vertex     *VertexConfig

	SystemPrompt string
	Voice        string
	Modalities   []string
	InputAudio   AudioFormat
	Tools        []Tool

	DisableInputTranscription  bool
	DisableOutputTranscription bool
	ManualVAD                  bool

	EnableSessionResumption bool
	ResumptionHandle        string
}

// EventType identifies normalized server-to-client realtime events.
type EventType string

const (
	EventUserTranscript    EventType = "user_transcript"
	EventAssistantAudio    EventType = "assistant_audio"
	EventAssistantText     EventType = "assistant_text"
	EventToolCall          EventType = "tool_call"
	EventToolCallCancelled EventType = "tool_call_cancelled"
	EventInterrupted       EventType = "interrupted"
	EventTurnComplete      EventType = "turn_complete"
	EventSessionResumption EventType = "session_resumption"
	EventGoAway            EventType = "go_away"
	EventError             EventType = "error"
)

// ToolCall represents one function invocation requested by the realtime model.
type ToolCall struct {
	ID   string
	Name string
	Args map[string]any
}

// Event is one normalized server-to-client message emitted by a Session.
type Event struct {
	Type             EventType
	Audio            []byte
	MIMEType         string
	Text             string
	Final            bool
	ToolCall         *ToolCall
	CancelledToolIDs []string
	ResumptionHandle string
	Resumable        bool
	TimeLeft         time.Duration
	Err              error
}

// Session is an active full-duplex bidirectional realtime connection.
type Session interface {
	SendAudio(ctx context.Context, pcm []byte) error
	SendText(ctx context.Context, text string, endOfTurn bool) error
	SendToolResult(ctx context.Context, callID, name string, result map[string]any) error
	Interrupt(ctx context.Context) error
	Events() <-chan Event
	Close() error
}

// ActivityController is an optional extension implemented by sessions that
// support explicit client-side voice activity markers (ManualVAD).
type ActivityController interface {
	StartActivity(ctx context.Context) error
	EndActivity(ctx context.Context) error
}

// Client opens bidirectional realtime sessions for a specific protocol.
type Client interface {
	Connect(ctx context.Context, cfg Config) (Session, error)
}

var (
	registryMu sync.RWMutex
	registry   = map[Protocol]func() Client{}
)

// Register associates a realtime protocol identifier with a client constructor.
// It panics on empty protocol, nil factory, or duplicate registration so driver
// wiring mistakes surface at startup.
func Register(p Protocol, factory func() Client) {
	if p == "" {
		panic("realtime: empty protocol")
	}
	if factory == nil {
		panic("realtime: nil client factory for protocol " + string(p))
	}
	registryMu.Lock()
	defer registryMu.Unlock()
	if _, dup := registry[p]; dup {
		panic("realtime: duplicate driver for protocol " + string(p))
	}
	registry[p] = factory
}

// Connect opens a realtime session using the registered driver for cfg.Protocol.
func Connect(ctx context.Context, cfg Config) (Session, error) {
	registryMu.RLock()
	factory := registry[cfg.Protocol]
	registryMu.RUnlock()
	if factory == nil {
		return nil, &Error{
			Protocol: cfg.Protocol,
			Message:  fmt.Sprintf("no driver registered for protocol %q", cfg.Protocol),
			Err:      ErrUnsupportedProtocol,
		}
	}
	return factory().Connect(ctx, cfg)
}

// Protocols returns the sorted list of registered realtime protocols.
func Protocols() []Protocol {
	registryMu.RLock()
	defer registryMu.RUnlock()
	out := make([]Protocol, 0, len(registry))
	for p := range registry {
		out = append(out, p)
	}
	slices.Sort(out)
	return out
}
