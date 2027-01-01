package realtime

import (
	"context"
	"errors"
	"slices"
	"testing"
)

type stubClient struct {
	called bool
}

func (c *stubClient) Connect(context.Context, Config) (Session, error) {
	c.called = true
	return nil, ErrSessionClosed
}

func TestRegistryAndConnect(t *testing.T) {
	const testProto Protocol = "test-realtime-proto"
	sc := &stubClient{}
	Register(testProto, func() Client { return sc })
	t.Cleanup(func() {
		registryMu.Lock()
		delete(registry, testProto)
		registryMu.Unlock()
	})

	if !slices.Contains(Protocols(), testProto) {
		t.Fatalf("expected %q in Protocols()", testProto)
	}

	_, err := Connect(context.Background(), Config{Protocol: testProto})
	if !sc.called || !errors.Is(err, ErrSessionClosed) {
		t.Fatalf("called=%v err=%v", sc.called, err)
	}

	_, err = Connect(context.Background(), Config{Protocol: "nonexistent"})
	if !errors.Is(err, ErrUnsupportedProtocol) {
		t.Fatalf("expected ErrUnsupportedProtocol, got %v", err)
	}
}

func TestRegisterPanicsOnInvalidInput(t *testing.T) {
	assertPanic := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s: expected panic", name)
			}
		}()
		fn()
	}

	assertPanic("empty protocol", func() {
		Register("", func() Client { return &stubClient{} })
	})
	assertPanic("nil factory", func() {
		Register("test-nil-factory", nil)
	})

	const dupProto Protocol = "test-dup-proto"
	Register(dupProto, func() Client { return &stubClient{} })
	t.Cleanup(func() {
		registryMu.Lock()
		delete(registry, dupProto)
		registryMu.Unlock()
	})
	assertPanic("duplicate protocol", func() {
		Register(dupProto, func() Client { return &stubClient{} })
	})
}

func TestErrorFormattingAndUnwrap(t *testing.T) {
	inner := errors.New("boom")
	e := &Error{Protocol: ProtocolGoogleLive, Code: "1008", Message: "policy violation", Err: inner}
	if !errors.Is(e, inner) {
		t.Fatal("expected errors.Is to match wrapped error")
	}
	want := "realtime (google-live): 1008: policy violation: boom"
	if got := e.Error(); got != want {
		t.Fatalf("Error() = %q, want %q", got, want)
	}
}
