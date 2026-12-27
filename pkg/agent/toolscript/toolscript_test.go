package toolscript

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/genai-io/sdk-go/pkg/ai"
)

type mockHandler struct {
	searchFn func(ctx context.Context, query string) (any, error)
	callFn   func(ctx context.Context, name string, args json.RawMessage) (string, error)
}

func (m mockHandler) Search(ctx context.Context, query string) (any, error) {
	if m.searchFn != nil {
		return m.searchFn(ctx, query)
	}
	return []string{}, nil
}

func (m mockHandler) Call(ctx context.Context, name string, args json.RawMessage) (string, error) {
	if m.callFn != nil {
		return m.callFn(ctx, name, args)
	}
	return "", fmt.Errorf("unknown tool %s", name)
}

func TestRunSearchCallAndFilter(t *testing.T) {
	h := mockHandler{
		searchFn: func(_ context.Context, query string) (any, error) {
			return []map[string]string{{"name": "mcp__github__list_prs", "query": query}}, nil
		},
		callFn: func(_ context.Context, name string, args json.RawMessage) (string, error) {
			switch name {
			case "mcp__github__list_prs":
				return `[{"number":1,"labels":["bug"]},{"number":2,"labels":["docs"]},{"number":3,"labels":["bug"]}]`, nil
			case "plain_tool":
				return "plain text output", nil
			default:
				return "", fmt.Errorf("unexpected tool %s", name)
			}
		},
	}

	rr, err := Run(context.Background(), `
		const found = tools.search("github");
		const prs = await tools.call(found[0].name, { state: "open" });
		const plain = await tools.call("plain_tool");
		console.log("count", prs.length);
		return { bugs: prs.filter(p => p.labels.includes("bug")).map(p => p.number), plain };
	`, h, Options{})
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if rr.Value != `{"bugs":[1,3],"plain":"plain text output"}` {
		t.Fatalf("Value = %q", rr.Value)
	}
	if rr.Logs != "count 3" {
		t.Fatalf("Logs = %q", rr.Logs)
	}
	if len(rr.Calls) != 2 || rr.Calls[0].Name != "mcp__github__list_prs" || rr.Calls[1].Name != "plain_tool" {
		t.Fatalf("Calls = %+v", rr.Calls)
	}
}

func TestRunPromiseAllConcurrencyAndLimit(t *testing.T) {
	var inFlight, maxInFlight atomic.Int32
	h := mockHandler{
		callFn: func(_ context.Context, name string, args json.RawMessage) (string, error) {
			cur := inFlight.Add(1)
			for {
				prev := maxInFlight.Load()
				if cur <= prev || maxInFlight.CompareAndSwap(prev, cur) {
					break
				}
			}
			defer inFlight.Add(-1)
			time.Sleep(60 * time.Millisecond)
			return string(args), nil
		},
	}

	start := time.Now()
	rr, err := Run(context.Background(), `
		const res = await Promise.all([1, 2, 3, 4].map(n => tools.call("slow", { n })));
		return res.map(r => r.n);
	`, h, Options{MaxConcurrency: 2})
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if rr.Value != "[1,2,3,4]" {
		t.Fatalf("Value = %q", rr.Value)
	}
	if got := maxInFlight.Load(); got != 2 {
		t.Fatalf("maxInFlight = %d, want 2 (concurrent and capped)", got)
	}
	if elapsed := time.Since(start); elapsed > 220*time.Millisecond {
		t.Fatalf("Promise.all took %s, expected parallel batches", elapsed)
	}
}

func TestRunMaxCallsEnforced(t *testing.T) {
	h := mockHandler{
		callFn: func(_ context.Context, _ string, _ json.RawMessage) (string, error) {
			return `"ok"`, nil
		},
	}
	_, err := Run(context.Background(), `
		for (let i = 0; i < 5; i++) {
			await tools.call("ping", { i });
		}
		return "done";
	`, h, Options{MaxCalls: 3})
	if err == nil || !strings.Contains(err.Error(), "exceeded max tool calls (3)") {
		t.Fatalf("err = %v, want max calls error", err)
	}
}

func TestRunToolErrorCatchableAndPropagated(t *testing.T) {
	h := mockHandler{
		callFn: func(_ context.Context, name string, _ json.RawMessage) (string, error) {
			if name == "boom" {
				return "", errors.New("permission denied")
			}
			return `"ok"`, nil
		},
	}

	rr, err := Run(context.Background(), `
		let caught = "";
		try {
			await tools.call("boom");
		} catch (e) {
			caught = e.message;
		}
		return caught;
	`, h, Options{})
	if err != nil {
		t.Fatalf("caught error should succeed: %v", err)
	}
	if rr.Value != "permission denied" {
		t.Fatalf("Value = %q, want permission denied", rr.Value)
	}

	rr2, err := Run(context.Background(), `
		console.log("before boom");
		await tools.call("boom");
	`, h, Options{})
	if err == nil || !strings.Contains(err.Error(), "permission denied") {
		t.Fatalf("uncaught err = %v, want permission denied", err)
	}
	if rr2 == nil || rr2.Logs != "before boom" || len(rr2.Calls) != 1 || rr2.Calls[0].Error == "" {
		t.Fatalf("partial RunResult = %+v", rr2)
	}

	// Repeated rapid rejection + immediate return must never panic on runtime teardown.
	for range 25 {
		if _, err := Run(context.Background(), `
			try { await tools.call("boom"); } catch (e) { return e.message; }
		`, h, Options{}); err != nil {
			t.Fatalf("rapid caught error failed: %v", err)
		}
	}

	// Repeated rapid resolution + Promise.all early rejection must never panic on teardown.
	for range 25 {
		if rr, err := Run(context.Background(), `return await tools.call("ok");`, h, Options{}); err != nil || rr.Value != "ok" {
			t.Fatalf("rapid resolution failed: rr=%+v err=%v", rr, err)
		}
		if _, err := Run(context.Background(), `
			try {
				await Promise.all([tools.call("boom"), tools.call("ok"), tools.call("ok")]);
			} catch (e) {
				return e.message;
			}
		`, h, Options{}); err != nil {
			t.Fatalf("Promise.all early rejection failed: %v", err)
		}
	}
}

func TestRunTimeoutKillsInfiniteLoop(t *testing.T) {
	start := time.Now()
	_, err := Run(context.Background(), `while (true) {}`, mockHandler{}, Options{
		Timeout: 150 * time.Millisecond,
	})
	if err == nil {
		t.Fatal("expected timeout error on infinite loop")
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("infinite loop took too long to abort: %s", elapsed)
	}
}

func TestRunContextCancelStopsInFlightCall(t *testing.T) {
	started := make(chan struct{})
	callCanceled := make(chan struct{})
	h := mockHandler{
		callFn: func(ctx context.Context, _ string, _ json.RawMessage) (string, error) {
			close(started)
			<-ctx.Done()
			close(callCanceled)
			return "", ctx.Err()
		},
	}

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-started
		cancel()
	}()

	_, err := Run(ctx, `await tools.call("block")`, h, Options{Timeout: 5 * time.Second})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	select {
	case <-callCanceled:
	case <-time.After(time.Second):
		t.Fatal("in-flight tool call was not canceled")
	}
}

func TestRunSandboxLimitsAndNoFilesystem(t *testing.T) {
	// Memory limit
	_, err := Run(context.Background(), `
		const chunks = [];
		while (true) chunks.push(new Uint8Array(1024 * 1024));
	`, mockHandler{}, Options{MemoryLimit: 8 << 20, Timeout: 2 * time.Second})
	if err == nil {
		t.Fatal("expected memory limit error")
	}

	// Stack limit
	_, err = Run(context.Background(), `function f() { return f(); } f();`, mockHandler{}, Options{
		MaxStackSize: 128 << 10,
		Timeout:      2 * time.Second,
	})
	if err == nil {
		t.Fatal("expected stack overflow error")
	}

	// Internal bridge globals deleted, no host filesystem access, and no host env leakage
	t.Setenv("TOOLSCRIPT_SECRET_TEST", "topsecret")
	rr, err := Run(context.Background(), `
		const leaked = typeof __ts_call !== "undefined" || typeof __ts_search !== "undefined";
		let fsBlocked = false;
		let envBlocked = false;
		try {
			const std = await import("qjs:std");
			const f = std.open("/etc/hosts", "r");
			fsBlocked = (f === null);
			envBlocked = (typeof std.getenv("TOOLSCRIPT_SECRET_TEST") === "undefined");
		} catch (_) {
			fsBlocked = true;
			envBlocked = true;
		}
		return { leaked, fsBlocked, envBlocked };
	`, mockHandler{}, Options{})
	if err != nil {
		t.Fatalf("sandbox check failed: %v", err)
	}
	if rr.Value != `{"leaked":false,"fsBlocked":true,"envBlocked":true}` {
		t.Fatalf("sandbox check Value = %q, want leaked=false fsBlocked=true envBlocked=true", rr.Value)
	}
}

func TestRunUnawaitedCallAndLogTruncation(t *testing.T) {
	started := make(chan struct{})
	canceled := make(chan struct{})
	h := mockHandler{
		callFn: func(ctx context.Context, _ string, _ json.RawMessage) (string, error) {
			close(started)
			<-ctx.Done()
			close(canceled)
			return "", ctx.Err()
		},
	}

	rr, err := Run(context.Background(), `
		tools.call("orphan");
		console.log("0123456789abcdef0123456789abcdef");
		return "done";
	`, h, Options{MaxLogBytes: 12})
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if rr.Value != "done" || !strings.Contains(rr.Logs, "logs truncated") {
		t.Fatalf("unexpected result: %+v", rr)
	}
	// If orphan goroutine was scheduled, it must have been canceled cleanly before Run returned.
	select {
	case <-started:
		select {
		case <-canceled:
		default:
			t.Fatal("orphan goroutine still running after Run returned")
		}
	default:
	}
}

func TestNewToolSchemaAndDetails(t *testing.T) {
	h := mockHandler{
		callFn: func(_ context.Context, name string, _ json.RawMessage) (string, error) {
			return `{"ok":true}`, nil
		},
	}
	tool := NewTool(h, Options{})
	if tool.Schema().Name != ToolName {
		t.Fatalf("Name = %q, want %q", tool.Schema().Name, ToolName)
	}

	res, err := tool.Run(context.Background(), ai.ToolCall{
		Name:  ToolName,
		Input: `{"code":"const r = await tools.call('ping'); return r.ok;"}`,
	})
	if err != nil {
		t.Fatalf("Tool.Run failed: %v", err)
	}
	if res.Text() != "true" {
		t.Fatalf("res.Text() = %q, want true", res.Text())
	}
	rr, ok := res.Details.(*RunResult)
	if !ok || len(rr.Calls) != 1 || rr.Calls[0].Name != "ping" {
		t.Fatalf("res.Details = %#v", res.Details)
	}
}
