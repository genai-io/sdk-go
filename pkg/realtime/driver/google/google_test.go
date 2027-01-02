package google

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/genai-io/sdk-go/pkg/realtime"
)

func TestResolveEndpoint(t *testing.T) {
	t.Run("gemini api defaults and key header", func(t *testing.T) {
		ep, model, hdrs, err := resolveEndpoint(context.Background(), realtime.ProtocolGoogleLive, false, realtime.Config{
			APIKey: "test-key",
		})
		if err != nil {
			t.Fatalf("resolveEndpoint: %v", err)
		}
		if ep != defaultGeminiHost+geminiLivePath {
			t.Fatalf("endpoint = %q", ep)
		}
		if model != "models/"+DefaultModel {
			t.Fatalf("model = %q", model)
		}
		if hdrs.Get("x-goog-api-key") != "test-key" {
			t.Fatalf("x-goog-api-key = %q", hdrs.Get("x-goog-api-key"))
		}
	})

	t.Run("non-canonical headers are canonicalized for auth checks", func(t *testing.T) {
		rawHdrs := http.Header{
			"x-goog-api-key": []string{"hdr-key"},
		}
		_, _, hdrs, err := resolveEndpoint(context.Background(), realtime.ProtocolGoogleLive, false, realtime.Config{
			Headers: rawHdrs,
		})
		if err != nil {
			t.Fatalf("resolveEndpoint with lowercase header: %v", err)
		}
		if hdrs.Get("x-goog-api-key") != "hdr-key" {
			t.Fatalf("x-goog-api-key = %q", hdrs.Get("x-goog-api-key"))
		}
	})

	t.Run("gemini api requires key when no base url or auth header", func(t *testing.T) {
		_, _, _, err := resolveEndpoint(context.Background(), realtime.ProtocolGoogleLive, false, realtime.Config{})
		if err == nil {
			t.Fatal("expected auth error without APIKey")
		}
	})

	t.Run("vertex global case-insensitive and token func", func(t *testing.T) {
		ep, model, hdrs, err := resolveEndpoint(context.Background(), realtime.ProtocolGoogleVertexLive, true, realtime.Config{
			Model: "models/gemini-live-2.5-flash-native-audio",
			Vertex: &realtime.VertexConfig{
				Project: "demo-proj",
				Region:  "GLOBAL",
				TokenFunc: func(context.Context) (string, error) {
					return "tok-123", nil
				},
			},
		})
		if err != nil {
			t.Fatalf("resolveEndpoint vertex: %v", err)
		}
		if ep != "wss://aiplatform.googleapis.com"+vertexLivePath {
			t.Fatalf("endpoint = %q", ep)
		}
		wantModel := "projects/demo-proj/locations/GLOBAL/publishers/google/models/gemini-live-2.5-flash-native-audio"
		if model != wantModel {
			t.Fatalf("model = %q, want %q", model, wantModel)
		}
		if hdrs.Get("Authorization") != "Bearer tok-123" {
			t.Fatalf("Authorization = %q", hdrs.Get("Authorization"))
		}
	})

	t.Run("vertex rejects empty token and missing project", func(t *testing.T) {
		_, _, _, err := resolveEndpoint(context.Background(), realtime.ProtocolGoogleVertexLive, true, realtime.Config{
			Vertex: &realtime.VertexConfig{},
		})
		if err == nil {
			t.Fatal("expected error when Vertex.Project is empty")
		}

		_, _, _, err = resolveEndpoint(context.Background(), realtime.ProtocolGoogleVertexLive, true, realtime.Config{
			Vertex: &realtime.VertexConfig{
				Project:   "demo-proj",
				TokenFunc: func(context.Context) (string, error) { return "   ", nil },
			},
		})
		if err == nil {
			t.Fatal("expected error when token is empty")
		}
	})

	t.Run("normalizeWSURL handles uppercase scheme and /ws suffix", func(t *testing.T) {
		got, err := normalizeWSURL("HTTPS://proxy.example.com", geminiLivePath)
		if err != nil || got != "wss://proxy.example.com"+geminiLivePath {
			t.Fatalf("got=%q err=%v", got, err)
		}
		got, err = normalizeWSURL("WSS://proxy.example.com/ws", geminiLivePath)
		if err != nil || got != "wss://proxy.example.com"+geminiLivePath {
			t.Fatalf("got=%q err=%v", got, err)
		}
		got, err = normalizeWSURL("WS://127.0.0.1:9999/ws/custom", geminiLivePath)
		if err != nil || got != "ws://127.0.0.1:9999/ws/custom" {
			t.Fatalf("got=%q err=%v", got, err)
		}
	})

	t.Run("resolveInputAudioMIME synthesizes sample rate", func(t *testing.T) {
		if got := resolveInputAudioMIME(realtime.AudioFormat{SampleRate: 24000}); got != "audio/pcm;rate=24000" {
			t.Fatalf("resolveInputAudioMIME = %q", got)
		}
		if got := resolveInputAudioMIME(realtime.AudioFormat{}); got != realtime.DefaultInputAudioFormat.MIMEType {
			t.Fatalf("default resolveInputAudioMIME = %q", got)
		}
	})

	t.Run("toGeminiSchema uppercases types and strips unsupported JSON Schema keys", func(t *testing.T) {
		got := toGeminiSchema(map[string]any{
			"$schema":              "https://json-schema.org/draft/2020-12/schema",
			"type":                 "object",
			"additionalProperties": false,
			"properties": map[string]any{
				"instruction": map[string]any{
					"type":        "string",
					"description": "What to do",
				},
				"tags": map[string]any{
					"type":  "array",
					"items": map[string]any{"type": "string"},
				},
			},
			"required": []string{"instruction"},
		})
		if got["type"] != "OBJECT" {
			t.Fatalf("type = %v, want OBJECT", got["type"])
		}
		if _, exists := got["additionalProperties"]; exists {
			t.Fatalf("expected additionalProperties stripped: %+v", got)
		}
		props, _ := got["properties"].(map[string]any)
		inst, _ := props["instruction"].(map[string]any)
		if inst["type"] != "STRING" || inst["description"] != "What to do" {
			t.Fatalf("unexpected instruction prop: %+v", inst)
		}
		tags, _ := props["tags"].(map[string]any)
		items, _ := tags["items"].(map[string]any)
		if tags["type"] != "ARRAY" || items["type"] != "STRING" {
			t.Fatalf("unexpected tags prop: %+v", tags)
		}
	})
}

func TestGeminiLiveSessionLifecycle(t *testing.T) {
	received := make(chan clientMessage, 16)
	serverErr := make(chan error, 1)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != geminiLivePath {
			serverErr <- errors.New("unexpected path: " + r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if r.Header.Get("x-goog-api-key") != "secret-key" {
			serverErr <- errors.New("missing x-goog-api-key header")
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			serverErr <- err
			return
		}
		defer func() { _ = conn.CloseNow() }()

		// 1. Read setup and reply setupComplete as a binary frame (real Gemini Live wire format).
		var setup clientMessage
		if err := readJSON(r.Context(), conn, &setup); err != nil {
			serverErr <- err
			return
		}
		received <- setup
		if err := writeBinaryJSON(r.Context(), conn, serverMessage{SetupComplete: &emptyMessage{}}); err != nil {
			serverErr <- err
			return
		}

		// 2. Push rich server events including binary frames, thought filtering,
		// transcription.Finished, Resumable: false, mid-session Error, and goAway.
		outbound := []serverMessage{
			{
				ServerContent: &bidiServerContent{
					InputTranscription: &transcription{Text: "check the build", Finished: true},
				},
			},
			{
				ServerContent: &bidiServerContent{
					ModelTurn: &bidiContent{
						Role: "model",
						Parts: []*bidiPart{
							{Text: "internal thinking", Thought: true},
							{InlineData: &bidiBlob{MIMEType: "audio/pcm;rate=24000", Data: []byte{1, 2, 3, 4}}},
						},
					},
					OutputTranscription: &transcription{Text: "Checking now.", Finished: true},
					TurnComplete:        true,
				},
			},
			{
				ToolCall: &bidiToolCall{
					FunctionCalls: []*bidiFunctionCall{{
						ID:   "call-1",
						Name: "get_live_snapshot",
						Args: map[string]any{"scope": "full"},
					}},
				},
			},
			{
				ToolCallCancellation: &bidiToolCallCancel{IDs: []string{"call-1"}},
			},
			{
				ServerContent: &bidiServerContent{Interrupted: true},
			},
			{
				SessionResumptionUpdate: &sessionResumptionUpdate{
					NewHandle: "",
					Resumable: false,
				},
			},
			{
				SessionResumptionUpdate: &sessionResumptionUpdate{
					NewHandle: "handle-v2",
					Resumable: true,
				},
			},
			{
				GoAway: &bidiGoAway{TimeLeft: "45s"},
			},
			{
				Error: &bidiError{Code: 429, Status: "RESOURCE_EXHAUSTED", Message: "slow down"},
			},
		}
		for i, msg := range outbound {
			var sendErr error
			if i%2 == 0 {
				sendErr = writeBinaryJSON(r.Context(), conn, msg)
			} else {
				sendErr = writeJSONConn(r.Context(), conn, msg)
			}
			if sendErr != nil {
				serverErr <- sendErr
				return
			}
		}
		// Send one malformed frame mid-session and confirm readLoop emits EventError and keeps going.
		if err := conn.Write(r.Context(), websocket.MessageText, []byte("{bad-json")); err != nil {
			serverErr <- err
			return
		}
		if err := writeJSONConn(r.Context(), conn, serverMessage{
			ServerContent: &bidiServerContent{TurnComplete: true},
		}); err != nil {
			serverErr <- err
			return
		}

		// 3. Read remaining client messages until clean close.
		for {
			var cm clientMessage
			if err := readJSON(r.Context(), conn, &cm); err != nil {
				return
			}
			received <- cm
		}
	}))
	defer srv.Close()

	dialCtx, cancelDial := context.WithTimeout(context.Background(), 5*time.Second)
	sess, err := realtime.Connect(dialCtx, realtime.Config{
		Protocol:                realtime.ProtocolGoogleLive,
		APIKey:                  "secret-key",
		BaseURL:                 srv.URL,
		Voice:                   "Puck",
		SystemPrompt:            "Be concise.",
		EnableSessionResumption: true,
		ResumptionHandle:        "handle-v1",
		Tools: []realtime.Tool{{
			Name:        "get_live_snapshot",
			Description: "Inspect workspace",
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		}},
	})
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	// Cancelling the dial context must not close the active session.
	cancelDial()

	// Verify setup payload.
	setup := <-received
	if setup.Setup == nil {
		t.Fatal("expected Setup message first")
	}
	if setup.Setup.Model != "models/"+DefaultModel {
		t.Fatalf("setup.Model = %q", setup.Setup.Model)
	}
	if setup.Setup.GenerationConfig == nil || setup.Setup.GenerationConfig.SpeechConfig == nil ||
		setup.Setup.GenerationConfig.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName != "Puck" {
		t.Fatalf("unexpected generationConfig: %+v", setup.Setup.GenerationConfig)
	}
	if setup.Setup.InputAudioTranscription == nil || setup.Setup.OutputAudioTranscription == nil {
		t.Fatal("expected input/output audio transcription enabled by default")
	}
	if setup.Setup.SessionResumption == nil || setup.Setup.SessionResumption.Handle != "handle-v1" {
		t.Fatalf("unexpected sessionResumption: %+v", setup.Setup.SessionResumption)
	}
	if len(setup.Setup.Tools) != 1 || len(setup.Setup.Tools[0].FunctionDeclarations) != 1 {
		t.Fatalf("unexpected tools: %+v", setup.Setup.Tools)
	}

	// Verify uplink methods, including edge cases (empty audio, empty text, nil tool result).
	if err := sess.SendAudio(context.Background(), nil); err != nil {
		t.Fatalf("empty SendAudio: %v", err)
	}
	if err := sess.SendText(context.Background(), "", false); err != nil {
		t.Fatalf("empty non-final SendText: %v", err)
	}
	pcm := []byte{0x10, 0x20, 0x30, 0x40}
	if err := sess.SendAudio(context.Background(), pcm); err != nil {
		t.Fatalf("SendAudio: %v", err)
	}
	if err := sess.SendText(context.Background(), "system update", true); err != nil {
		t.Fatalf("SendText: %v", err)
	}
	if err := sess.SendText(context.Background(), "", true); err != nil {
		t.Fatalf("empty final SendText: %v", err)
	}
	if err := sess.SendToolResult(context.Background(), "call-1", "get_live_snapshot", nil); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if err := sess.Interrupt(context.Background()); err != nil {
		t.Fatalf("Interrupt: %v", err)
	}

	// Collect all 13 expected normalized events.
	var events []realtime.Event
	for len(events) < 13 {
		select {
		case ev, ok := <-sess.Events():
			if !ok {
				t.Fatalf("Events channel closed early after %d events: %+v", len(events), events)
			}
			events = append(events, ev)
		case <-time.After(3 * time.Second):
			t.Fatalf("timed out waiting for events, got %d: %+v", len(events), events)
		}
	}

	wantTypes := []realtime.EventType{
		realtime.EventUserTranscript,
		realtime.EventAssistantAudio,
		realtime.EventAssistantText,
		realtime.EventTurnComplete,
		realtime.EventToolCall,
		realtime.EventToolCallCancelled,
		realtime.EventInterrupted,
		realtime.EventSessionResumption,
		realtime.EventSessionResumption,
		realtime.EventGoAway,
		realtime.EventError,
		realtime.EventError,
		realtime.EventTurnComplete,
	}
	gotTypes := make([]realtime.EventType, 0, len(events))
	for _, ev := range events {
		gotTypes = append(gotTypes, ev.Type)
	}
	if !slices.Equal(gotTypes, wantTypes) {
		t.Fatalf("event types = %v, want %v", gotTypes, wantTypes)
	}
	if !events[0].Final || events[0].Text != "check the build" {
		t.Fatalf("user transcript = %+v", events[0])
	}
	if !bytes.Equal(events[1].Audio, []byte{1, 2, 3, 4}) {
		t.Fatalf("audio = %v", events[1].Audio)
	}
	if !events[2].Final || events[2].Text != "Checking now." {
		t.Fatalf("assistant text = %+v (thought should be filtered)", events[2])
	}
	if events[4].ToolCall == nil || events[4].ToolCall.Name != "get_live_snapshot" {
		t.Fatalf("tool call = %+v", events[4].ToolCall)
	}
	if !slices.Equal(events[5].CancelledToolIDs, []string{"call-1"}) {
		t.Fatalf("cancelled = %v", events[5].CancelledToolIDs)
	}
	if events[7].Resumable || events[7].ResumptionHandle != "" {
		t.Fatalf("expected non-resumable update, got %+v", events[7])
	}
	if events[8].ResumptionHandle != "handle-v2" || !events[8].Resumable {
		t.Fatalf("resumption = %+v", events[8])
	}
	if events[9].TimeLeft != 45*time.Second {
		t.Fatalf("goAway TimeLeft = %v, want 45s", events[9].TimeLeft)
	}
	if events[10].Err == nil || !strings.Contains(events[10].Err.Error(), "RESOURCE_EXHAUSTED") {
		t.Fatalf("mid-session server error = %+v", events[10])
	}
	if events[11].Err == nil || !strings.Contains(events[11].Err.Error(), "undecodable server message") {
		t.Fatalf("malformed json error = %+v", events[11])
	}

	// Verify server received audio, text, empty turnComplete, toolResponse, and interrupt frames.
	audioMsg := <-received
	if audioMsg.RealtimeInput == nil || audioMsg.RealtimeInput.Audio == nil || !bytes.Equal(audioMsg.RealtimeInput.Audio.Data, pcm) {
		t.Fatalf("unexpected audio msg: %+v", audioMsg)
	}
	textMsg := <-received
	if textMsg.ClientContent == nil || !textMsg.ClientContent.TurnComplete || textMsg.ClientContent.Turns[0].Parts[0].Text != "system update" {
		t.Fatalf("unexpected text msg: %+v", textMsg)
	}
	emptyTurnMsg := <-received
	if emptyTurnMsg.ClientContent == nil || !emptyTurnMsg.ClientContent.TurnComplete || len(emptyTurnMsg.ClientContent.Turns) != 0 {
		t.Fatalf("unexpected empty final turn msg: %+v", emptyTurnMsg)
	}
	toolMsg := <-received
	if toolMsg.ToolResponse == nil || len(toolMsg.ToolResponse.FunctionResponses) != 1 ||
		toolMsg.ToolResponse.FunctionResponses[0].ID != "call-1" ||
		toolMsg.ToolResponse.FunctionResponses[0].Response == nil {
		t.Fatalf("unexpected toolResponse msg: %+v", toolMsg)
	}
	interruptMsg := <-received
	if interruptMsg.ClientContent == nil || interruptMsg.ClientContent.TurnComplete {
		t.Fatalf("unexpected interrupt msg: %+v", interruptMsg)
	}

	// Close is idempotent and subsequent sends return ErrSessionClosed.
	if err := sess.Close(); err != nil {
		t.Fatalf("Close 1: %v", err)
	}
	if err := sess.Close(); err != nil {
		t.Fatalf("Close 2: %v", err)
	}
	if err := sess.SendAudio(context.Background(), pcm); !errors.Is(err, realtime.ErrSessionClosed) {
		t.Fatalf("SendAudio after Close = %v, want ErrSessionClosed", err)
	}

	select {
	case err := <-serverErr:
		t.Fatalf("mock server error: %v", err)
	default:
	}
}

func TestVertexLiveConnectAndManualVAD(t *testing.T) {
	received := make(chan clientMessage, 4)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != vertexLivePath {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if r.Header.Get("Authorization") != "Bearer vertex-token" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()

		var setup clientMessage
		if err := readJSON(r.Context(), conn, &setup); err != nil {
			return
		}
		received <- setup
		_ = writeJSONConn(r.Context(), conn, serverMessage{SetupComplete: &emptyMessage{}})

		for {
			var cm clientMessage
			if err := readJSON(r.Context(), conn, &cm); err != nil {
				return
			}
			received <- cm
		}
	}))
	defer srv.Close()

	sess, err := realtime.Connect(context.Background(), realtime.Config{
		Protocol:                   realtime.ProtocolGoogleVertexLive,
		BaseURL:                    srv.URL,
		ManualVAD:                  true,
		DisableInputTranscription:  true,
		DisableOutputTranscription: true,
		Vertex: &realtime.VertexConfig{
			Project: "proj-1",
			Region:  "us-central1",
			TokenFunc: func(context.Context) (string, error) {
				return "vertex-token", nil
			},
		},
	})
	if err != nil {
		t.Fatalf("Vertex Connect: %v", err)
	}
	defer func() { _ = sess.Close() }()

	setup := <-received
	wantModel := "projects/proj-1/locations/us-central1/publishers/google/models/" + DefaultVertexModel
	if setup.Setup.Model != wantModel {
		t.Fatalf("model = %q, want %q", setup.Setup.Model, wantModel)
	}
	if setup.Setup.RealtimeInputConfig == nil || setup.Setup.RealtimeInputConfig.AutomaticActivityDetection == nil ||
		!setup.Setup.RealtimeInputConfig.AutomaticActivityDetection.Disabled {
		t.Fatalf("expected manual VAD disabled flag: %+v", setup.Setup.RealtimeInputConfig)
	}
	if setup.Setup.InputAudioTranscription != nil || setup.Setup.OutputAudioTranscription != nil {
		t.Fatal("expected transcriptions omitted when disabled")
	}

	if err := sess.Interrupt(context.Background()); err != nil {
		t.Fatalf("Interrupt: %v", err)
	}
	intMsg := <-received
	if intMsg.RealtimeInput == nil || intMsg.RealtimeInput.ActivityStart == nil {
		t.Fatalf("expected activityStart in manual VAD mode, got %+v", intMsg)
	}

	ac, ok := sess.(realtime.ActivityController)
	if !ok {
		t.Fatal("expected session to implement realtime.ActivityController")
	}
	if err := ac.EndActivity(context.Background()); err != nil {
		t.Fatalf("EndActivity: %v", err)
	}
	endMsg := <-received
	if endMsg.RealtimeInput == nil || endMsg.RealtimeInput.ActivityEnd == nil {
		t.Fatalf("expected activityEnd, got %+v", endMsg)
	}
}

func TestConnectErrorsAndPeerCloses(t *testing.T) {
	t.Run("http upgrade rejection surfaces JSON error body", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":{"code":401,"status":"UNAUTHENTICATED","message":"API key not valid"}}`))
		}))
		defer srv.Close()

		_, err := New().Connect(context.Background(), realtime.Config{
			APIKey:  "bad-key",
			BaseURL: srv.URL,
		})
		if err == nil || !strings.Contains(err.Error(), "UNAUTHENTICATED") || !strings.Contains(err.Error(), "API key not valid") {
			t.Fatalf("expected parsed JSON upgrade error, got %v", err)
		}
	})

	t.Run("setup error and malformed setup JSON fail Connect", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := websocket.Accept(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.CloseNow() }()
			var setup clientMessage
			_ = readJSON(r.Context(), conn, &setup)
			if r.Header.Get("X-Mode") == "malformed" {
				_ = conn.Write(r.Context(), websocket.MessageText, []byte("not-json"))
				return
			}
			_ = writeJSONConn(r.Context(), conn, serverMessage{
				Error: &bidiError{Code: 400, Status: "INVALID_ARGUMENT", Message: "bad model"},
			})
		}))
		defer srv.Close()

		_, err := New().Connect(context.Background(), realtime.Config{
			APIKey:  "k",
			BaseURL: srv.URL,
		})
		if err == nil || !strings.Contains(err.Error(), "INVALID_ARGUMENT") || !strings.Contains(err.Error(), "bad model") {
			t.Fatalf("unexpected Connect error: %v", err)
		}

		_, err = New().Connect(context.Background(), realtime.Config{
			APIKey:  "k",
			BaseURL: srv.URL,
			Headers: http.Header{"X-Mode": []string{"malformed"}},
		})
		if err == nil || !strings.Contains(err.Error(), "undecodable setup response") {
			t.Fatalf("unexpected malformed Connect error: %v", err)
		}
	})

	t.Run("connect context cancellation aborts setup wait", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := websocket.Accept(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.CloseNow() }()
			var setup clientMessage
			_ = readJSON(r.Context(), conn, &setup)
			<-r.Context().Done()
		}))
		defer srv.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
		defer cancel()
		_, err := New().Connect(ctx, realtime.Config{
			APIKey:  "k",
			BaseURL: srv.URL,
		})
		if err == nil || !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("expected deadline exceeded, got %v", err)
		}
	})

	t.Run("close with full event buffer and concurrent writers never deadlocks", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := websocket.Accept(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.CloseNow() }()
			var setup clientMessage
			if err := readJSON(r.Context(), conn, &setup); err != nil {
				return
			}
			_ = writeJSONConn(r.Context(), conn, serverMessage{SetupComplete: &emptyMessage{}})

			go func() {
				for range eventChannelSize + 32 {
					if err := writeJSONConn(r.Context(), conn, serverMessage{
						ServerContent: &bidiServerContent{
							OutputTranscription: &transcription{Text: "flood"},
						},
					}); err != nil {
						return
					}
				}
			}()
			for {
				if _, _, err := conn.Read(r.Context()); err != nil {
					return
				}
			}
		}))
		defer srv.Close()

		sess, err := New().Connect(context.Background(), realtime.Config{
			APIKey:  "k",
			BaseURL: srv.URL,
		})
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}

		var wg sync.WaitGroup
		for range 4 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for range 20 {
					_ = sess.SendAudio(context.Background(), []byte{1, 2, 3, 4})
				}
			}()
		}

		time.Sleep(50 * time.Millisecond)

		start := time.Now()
		if err := sess.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
		if elapsed := time.Since(start); elapsed > 2*time.Second {
			t.Fatalf("Close took too long (%v); likely blocked on full Events channel", elapsed)
		}
		wg.Wait()
	})

	t.Run("peer normal close emits no EventError and Close returns nil", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := websocket.Accept(w, r, nil)
			if err != nil {
				return
			}
			var setup clientMessage
			_ = readJSON(r.Context(), conn, &setup)
			_ = writeJSONConn(r.Context(), conn, serverMessage{SetupComplete: &emptyMessage{}})
			_ = conn.Close(websocket.StatusNormalClosure, "done")
		}))
		defer srv.Close()

		sess, err := New().Connect(context.Background(), realtime.Config{
			APIKey:  "k",
			BaseURL: srv.URL,
		})
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}

		for ev := range sess.Events() {
			if ev.Type == realtime.EventError {
				t.Fatalf("unexpected EventError on normal server close: %+v", ev)
			}
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("Close after peer normal close returned error: %v", err)
		}
	})

	t.Run("unexpected server close emits EventError and Close returns nil", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := websocket.Accept(w, r, nil)
			if err != nil {
				return
			}
			var setup clientMessage
			_ = readJSON(r.Context(), conn, &setup)
			_ = writeJSONConn(r.Context(), conn, serverMessage{SetupComplete: &emptyMessage{}})
			_ = conn.Close(websocket.StatusPolicyViolation, "quota exceeded")
		}))
		defer srv.Close()

		sess, err := New().Connect(context.Background(), realtime.Config{
			APIKey:  "k",
			BaseURL: srv.URL,
		})
		if err != nil {
			t.Fatalf("Connect: %v", err)
		}

		var gotErr realtime.Event
		for ev := range sess.Events() {
			if ev.Type == realtime.EventError {
				gotErr = ev
			}
		}
		if gotErr.Err == nil || !strings.Contains(gotErr.Err.Error(), "quota exceeded") {
			t.Fatalf("expected quota exceeded EventError, got %+v", gotErr)
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("Close after peer policy close returned error: %v", err)
		}
	})
}

func readJSON(ctx context.Context, conn *websocket.Conn, dst any) error {
	_, data, err := conn.Read(ctx)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, dst)
}

func writeBinaryJSON(ctx context.Context, conn *websocket.Conn, v any) error {
	raw, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return conn.Write(ctx, websocket.MessageBinary, raw)
}
