package sse

import (
	"errors"
	"io"
	"strings"
	"testing"
)

func TestEvents(t *testing.T) {
	raw := strings.Join([]string{
		": keep-alive",
		"event: message_start",
		"data: {\"a\":1}",
		"",
		"data: line1\r",
		"data: line2\r",
		"\r",
		"data:trailing-without-newline",
	}, "\n")

	var got []Event
	for ev, err := range Events(strings.NewReader(raw)) {
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		got = append(got, ev)
	}
	if len(got) != 3 {
		t.Fatalf("got %d events, want 3: %+v", len(got), got)
	}
	if got[0].Type != "message_start" || string(got[0].Data) != `{"a":1}` {
		t.Errorf("event 0 = %+v", got[0])
	}
	if got[1].Type != "" || string(got[1].Data) != "line1\nline2" {
		t.Errorf("event 1 = %+v", got[1])
	}
	if string(got[2].Data) != "trailing-without-newline" {
		t.Errorf("event 2 = %+v", got[2])
	}
}

type errReader struct {
	data string
	err  error
}

func (e *errReader) Read(p []byte) (int, error) {
	if len(e.data) > 0 {
		n := copy(p, e.data)
		e.data = e.data[n:]
		return n, nil
	}
	return 0, e.err
}

func TestEventsSurfacesReadError(t *testing.T) {
	r := &errReader{data: "data: partial\n\n", err: io.ErrUnexpectedEOF}
	var count int
	var gotErr error
	for _, err := range Events(r) {
		if err != nil {
			gotErr = err
			break
		}
		count++
	}
	if count != 1 || !errors.Is(gotErr, io.ErrUnexpectedEOF) {
		t.Fatalf("count=%d err=%v, want 1 and io.ErrUnexpectedEOF", count, gotErr)
	}
}
