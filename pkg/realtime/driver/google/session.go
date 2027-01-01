package google

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/coder/websocket"

	"github.com/genai-io/sdk-go/pkg/realtime"
)

const (
	// maxMessageBytes raises coder/websocket's 32 KiB default read limit so
	// base64-encoded PCM audio chunks and tool payloads are never truncated.
	maxMessageBytes  = 16 << 20
	eventChannelSize = 64
	maxDialErrBytes  = 4096
)

type session struct {
	protocol  realtime.Protocol
	conn      *websocket.Conn
	audioMIME string
	manualVAD bool

	ctx    context.Context
	cancel context.CancelFunc

	closed    atomic.Bool
	closeOnce sync.Once
	closing   chan struct{}
	events    chan realtime.Event
	done      chan struct{}
}

func dialSession(
	ctx context.Context,
	proto realtime.Protocol,
	endpoint string,
	headers http.Header,
	httpClient *http.Client,
	setupMsg clientMessage,
	audioMIME string,
	manualVAD bool,
) (*session, error) {
	dialOpts := &websocket.DialOptions{
		HTTPHeader: headers,
		HTTPClient: httpClient,
	}
	conn, resp, err := websocket.Dial(ctx, endpoint, dialOpts)
	if err != nil {
		return nil, formatDialError(proto, resp, err)
	}
	conn.SetReadLimit(maxMessageBytes)

	if err := writeJSONConn(ctx, conn, setupMsg); err != nil {
		_ = conn.CloseNow() // handshake failed; tear down immediately
		return nil, &realtime.Error{
			Protocol: proto,
			Message:  "failed to send setup message",
			Err:      err,
		}
	}

	if err := waitSetupComplete(ctx, proto, conn); err != nil {
		_ = conn.CloseNow() // handshake failed; tear down immediately
		return nil, err
	}

	// Session lifetime is independent of the dial/handshake ctx.
	sessionCtx, cancel := context.WithCancel(context.Background())
	s := &session{
		protocol:  proto,
		conn:      conn,
		audioMIME: audioMIME,
		manualVAD: manualVAD,
		ctx:       sessionCtx,
		cancel:    cancel,
		closing:   make(chan struct{}),
		events:    make(chan realtime.Event, eventChannelSize),
		done:      make(chan struct{}),
	}
	go s.readLoop()
	return s, nil
}

func formatDialError(proto realtime.Protocol, resp *http.Response, err error) error {
	code := ""
	msg := "websocket dial failed"
	if resp != nil {
		code = strconv.Itoa(resp.StatusCode)
		if resp.Body != nil {
			raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxDialErrBytes))
			_ = resp.Body.Close() // dial already failed; surface parsed error instead
			var env struct {
				Error *bidiError `json:"error"`
			}
			if json.Unmarshal(raw, &env) == nil && env.Error != nil {
				if env.Error.Status != "" {
					code = env.Error.Status
				}
				if m := strings.TrimSpace(env.Error.Message); m != "" {
					msg = m
				}
			} else if bodyText := strings.TrimSpace(string(raw)); bodyText != "" {
				msg = bodyText
			}
		}
	}
	return &realtime.Error{
		Protocol: proto,
		Code:     code,
		Message:  msg,
		Err:      err,
	}
}

func waitSetupComplete(ctx context.Context, proto realtime.Protocol, conn *websocket.Conn) error {
	for {
		_, data, err := conn.Read(ctx)
		if err != nil {
			return wrapReadError(proto, "setup handshake failed", err)
		}
		var msg serverMessage
		if err := json.Unmarshal(data, &msg); err != nil {
			return &realtime.Error{
				Protocol: proto,
				Message:  "undecodable setup response",
				Err:      err,
			}
		}
		if msg.Error != nil {
			return &realtime.Error{
				Protocol: proto,
				Code:     formatErrorCode(msg.Error),
				Message:  msg.Error.Message,
			}
		}
		if msg.SetupComplete != nil {
			return nil
		}
	}
}

func (s *session) SendAudio(ctx context.Context, pcm []byte) error {
	if len(pcm) == 0 {
		return nil
	}
	return s.sendJSON(ctx, clientMessage{
		RealtimeInput: &bidiRealtimeInput{
			Audio: &bidiBlob{
				MIMEType: s.audioMIME,
				Data:     pcm,
			},
		},
	})
}

func (s *session) SendText(ctx context.Context, text string, endOfTurn bool) error {
	if text == "" {
		if !endOfTurn {
			return nil
		}
		return s.sendJSON(ctx, clientMessage{
			ClientContent: &bidiClientContent{
				TurnComplete: true,
			},
		})
	}
	return s.sendJSON(ctx, clientMessage{
		ClientContent: &bidiClientContent{
			Turns: []*bidiContent{{
				Role:  "user",
				Parts: []*bidiPart{{Text: text}},
			}},
			TurnComplete: endOfTurn,
		},
	})
}

func (s *session) SendToolResult(ctx context.Context, callID, name string, result map[string]any) error {
	if result == nil {
		result = map[string]any{}
	}
	return s.sendJSON(ctx, clientMessage{
		ToolResponse: &bidiToolResponse{
			FunctionResponses: []*bidiFunctionResponse{{
				ID:       callID,
				Name:     name,
				Response: result,
			}},
		},
	})
}

func (s *session) StartActivity(ctx context.Context) error {
	return s.sendJSON(ctx, clientMessage{
		RealtimeInput: &bidiRealtimeInput{
			ActivityStart: &emptyMessage{},
		},
	})
}

func (s *session) EndActivity(ctx context.Context) error {
	return s.sendJSON(ctx, clientMessage{
		RealtimeInput: &bidiRealtimeInput{
			ActivityEnd: &emptyMessage{},
		},
	})
}

func (s *session) Interrupt(ctx context.Context) error {
	if s.manualVAD {
		return s.StartActivity(ctx)
	}
	return s.sendJSON(ctx, clientMessage{
		ClientContent: &bidiClientContent{
			TurnComplete: false,
		},
	})
}

func (s *session) Events() <-chan realtime.Event {
	return s.events
}

func (s *session) Close() error {
	var closeErr error
	s.closeOnce.Do(func() {
		s.closed.Store(true)
		// Unblock any emit() stuck on a full Events() channel while keeping
		// readLoop alive to consume the peer's close handshake frame.
		close(s.closing)

		select {
		case <-s.done:
			// Peer already closed the connection; ensure socket teardown without
			// initiating a redundant close handshake.
			_ = s.conn.CloseNow()
		default:
			// Send RFC 6455 normal closure frame (bounded internally by
			// coder/websocket's 5s handshake timeout) so Gemini persists
			// session resumption state cleanly.
			closeErr = s.conn.Close(websocket.StatusNormalClosure, "client closed")
			if closeErr != nil {
				if errors.Is(closeErr, net.ErrClosed) || errors.Is(closeErr, context.Canceled) || isExpectedCloseErr(closeErr) {
					closeErr = nil
				}
			}
		}
		s.cancel()
		<-s.done
	})
	return closeErr
}

func (s *session) sendJSON(ctx context.Context, msg clientMessage) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if s.closed.Load() {
		return realtime.ErrSessionClosed
	}
	// coder/websocket.Conn.Write serializes concurrent writers internally, so
	// holding no mutex here ensures Close() can immediately tear down a stalled
	// connection without deadlocking on a blocked write.
	if err := writeJSONConn(ctx, s.conn, msg); err != nil {
		if s.closed.Load() {
			return realtime.ErrSessionClosed
		}
		return &realtime.Error{
			Protocol: s.protocol,
			Message:  "websocket write failed",
			Err:      err,
		}
	}
	return nil
}

func (s *session) readLoop() {
	defer func() {
		s.closed.Store(true)
		s.cancel()
		close(s.events)
		close(s.done)
	}()

	for {
		_, data, err := s.conn.Read(s.ctx)
		if err != nil {
			if s.closed.Load() || errors.Is(err, context.Canceled) || websocket.CloseStatus(err) == websocket.StatusNormalClosure {
				return
			}
			s.emit(realtime.Event{
				Type: realtime.EventError,
				Err:  wrapReadError(s.protocol, "websocket read failed", err),
			})
			return
		}
		if s.closed.Load() {
			continue
		}
		var msg serverMessage
		if err := json.Unmarshal(data, &msg); err != nil {
			s.emit(realtime.Event{
				Type: realtime.EventError,
				Err: &realtime.Error{
					Protocol: s.protocol,
					Message:  "undecodable server message",
					Err:      err,
				},
			})
			continue
		}
		s.dispatch(&msg)
	}
}

func (s *session) dispatch(msg *serverMessage) bool {
	if msg.Error != nil {
		return s.emit(realtime.Event{
			Type: realtime.EventError,
			Err: &realtime.Error{
				Protocol: s.protocol,
				Code:     formatErrorCode(msg.Error),
				Message:  msg.Error.Message,
			},
		})
	}

	if sc := msg.ServerContent; sc != nil {
		if sc.Interrupted {
			if !s.emit(realtime.Event{Type: realtime.EventInterrupted}) {
				return false
			}
		}
		if sc.InputTranscription != nil && (sc.InputTranscription.Text != "" || sc.InputTranscription.Finished) {
			if !s.emit(realtime.Event{
				Type:  realtime.EventUserTranscript,
				Text:  sc.InputTranscription.Text,
				Final: sc.InputTranscription.Finished,
			}) {
				return false
			}
		}
		if sc.ModelTurn != nil {
			for _, p := range sc.ModelTurn.Parts {
				if p == nil {
					continue
				}
				if p.InlineData != nil && len(p.InlineData.Data) > 0 && isAudioMIME(p.InlineData.MIMEType) {
					if !s.emit(realtime.Event{
						Type:     realtime.EventAssistantAudio,
						Audio:    p.InlineData.Data,
						MIMEType: p.InlineData.MIMEType,
					}) {
						return false
					}
				}
				if p.Text != "" && !p.Thought {
					if !s.emit(realtime.Event{
						Type: realtime.EventAssistantText,
						Text: p.Text,
					}) {
						return false
					}
				}
			}
		}
		if sc.OutputTranscription != nil && (sc.OutputTranscription.Text != "" || sc.OutputTranscription.Finished) {
			if !s.emit(realtime.Event{
				Type:  realtime.EventAssistantText,
				Text:  sc.OutputTranscription.Text,
				Final: sc.OutputTranscription.Finished,
			}) {
				return false
			}
		}
		if sc.TurnComplete {
			if !s.emit(realtime.Event{Type: realtime.EventTurnComplete}) {
				return false
			}
		}
	}

	if msg.ToolCall != nil {
		for _, fc := range msg.ToolCall.FunctionCalls {
			if fc == nil {
				continue
			}
			if !s.emit(realtime.Event{
				Type: realtime.EventToolCall,
				ToolCall: &realtime.ToolCall{
					ID:   fc.ID,
					Name: fc.Name,
					Args: fc.Args,
				},
			}) {
				return false
			}
		}
	}

	if msg.ToolCallCancellation != nil && len(msg.ToolCallCancellation.IDs) > 0 {
		if !s.emit(realtime.Event{
			Type:             realtime.EventToolCallCancelled,
			CancelledToolIDs: append([]string(nil), msg.ToolCallCancellation.IDs...),
		}) {
			return false
		}
	}

	if upd := msg.SessionResumptionUpdate; upd != nil {
		if !s.emit(realtime.Event{
			Type:             realtime.EventSessionResumption,
			ResumptionHandle: upd.NewHandle,
			Resumable:        upd.Resumable,
		}) {
			return false
		}
	}

	if msg.GoAway != nil {
		if !s.emit(realtime.Event{
			Type:     realtime.EventGoAway,
			TimeLeft: parseProtoDuration(msg.GoAway.TimeLeft),
		}) {
			return false
		}
	}

	return true
}

func (s *session) emit(ev realtime.Event) bool {
	select {
	case s.events <- ev:
		return true
	case <-s.closing:
		return false
	case <-s.ctx.Done():
		return false
	}
}

func writeJSONConn(ctx context.Context, conn *websocket.Conn, v any) error {
	raw, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return conn.Write(ctx, websocket.MessageText, raw)
}

func isAudioMIME(mime string) bool {
	mime = strings.ToLower(strings.TrimSpace(mime))
	return mime == "" || strings.HasPrefix(mime, "audio/")
}

func formatErrorCode(e *bidiError) string {
	if e.Status != "" {
		return e.Status
	}
	if e.Code != 0 {
		return strconv.Itoa(e.Code)
	}
	return ""
}

func wrapReadError(proto realtime.Protocol, msg string, err error) error {
	if status := websocket.CloseStatus(err); status != -1 {
		var ce websocket.CloseError
		reason := ""
		if errors.As(err, &ce) {
			reason = ce.Reason
		}
		fullMsg := msg
		if reason != "" {
			fullMsg = fmt.Sprintf("%s: %s", msg, reason)
		}
		return &realtime.Error{
			Protocol: proto,
			Code:     strconv.Itoa(int(status)),
			Message:  fullMsg,
			Err:      err,
		}
	}
	return &realtime.Error{
		Protocol: proto,
		Message:  msg,
		Err:      err,
	}
}

func isExpectedCloseErr(err error) bool {
	status := websocket.CloseStatus(err)
	return status == websocket.StatusNormalClosure || status == websocket.StatusGoingAway
}

var (
	_ realtime.Session            = (*session)(nil)
	_ realtime.ActivityController = (*session)(nil)
)
