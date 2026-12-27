package toolscript

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/fastschema/qjs"
	"github.com/genai-io/sdk-go/pkg/agent"
)

const (
	ToolName = "ToolScript"

	defaultTimeout        = 60 * time.Second
	defaultMaxTimeout     = 5 * time.Minute
	defaultMemoryLimit    = 32 << 20 // 32 MiB
	defaultMaxStackSize   = 512 << 10
	defaultMaxCalls       = 30
	defaultMaxConcurrency = 8
	defaultMaxLogBytes    = 16 << 10
)

// Handler bridges sandboxed JS tools.search and tools.call to host tools.
// Host implementations enforce their own permissions, hooks, and visibility.
type Handler interface {
	Search(ctx context.Context, query string) (any, error)
	Call(ctx context.Context, name string, args json.RawMessage) (string, error)
}

// Options configures sandbox limits and optional execution hooks.
type Options struct {
	Timeout        time.Duration
	MaxTimeout     time.Duration
	MemoryLimit    int
	MaxStackSize   int
	MaxCalls       int
	MaxConcurrency int
	MaxLogBytes    int
	OnCallStart    func(CallEvent)
	OnCallEnd      func(CallEvent)
}

// CallEvent reports a single tools.call lifecycle event inside a script.
type CallEvent struct {
	Index    int
	Name     string
	Duration time.Duration
	Err      error
}

// CallSummary records a completed tools.call invocation for UI display.
type CallSummary struct {
	Name       string `json:"name"`
	DurationMs int64  `json:"duration_ms"`
	Error      string `json:"error,omitempty"`
}

// RunResult is the structured result of executing one script.
type RunResult struct {
	Value   string        `json:"value,omitempty"`
	Logs    string        `json:"logs,omitempty"`
	Calls   []CallSummary `json:"calls,omitempty"`
	Elapsed time.Duration `json:"elapsed"`
}

// Progress is sent through agent.Report while ToolScript is running so UIs can
// render live child-call progress.
type Progress struct {
	Calls   []CallSummary
	Running []string
	Elapsed time.Duration
}

type scriptArgs struct {
	Code      string `json:"code" description:"Async JavaScript body (ES2023). Use tools.search(query?), await tools.call(name, args), Promise.all(...), and return the final value."`
	TimeoutMs int    `json:"timeout_ms,omitempty" description:"Optional timeout override in milliseconds (capped by host limit)."`
}

func (o Options) withDefaults() Options {
	if o.Timeout <= 0 {
		o.Timeout = defaultTimeout
	}
	if o.MaxTimeout <= 0 {
		o.MaxTimeout = defaultMaxTimeout
	}
	if o.Timeout > o.MaxTimeout {
		o.Timeout = o.MaxTimeout
	}
	if o.MemoryLimit <= 0 {
		o.MemoryLimit = defaultMemoryLimit
	}
	if o.MaxStackSize <= 0 {
		o.MaxStackSize = defaultMaxStackSize
	}
	if o.MaxCalls <= 0 {
		o.MaxCalls = defaultMaxCalls
	}
	if o.MaxConcurrency <= 0 {
		o.MaxConcurrency = defaultMaxConcurrency
	}
	if o.MaxLogBytes <= 0 {
		o.MaxLogBytes = defaultMaxLogBytes
	}
	return o
}

// Run executes an async JavaScript body in a fresh QuickJS Wasm sandbox.
func Run(ctx context.Context, code string, handler Handler, opts Options) (res *RunResult, retErr error) {
	if handler == nil {
		return nil, errors.New("toolscript: handler is required")
	}
	code = strings.TrimSpace(code)
	if code == "" {
		return nil, errors.New("toolscript: code is required")
	}

	opts = opts.withDefaults()
	start := time.Now()

	runCtx, cancel := context.WithTimeout(ctx, opts.Timeout)
	defer cancel()

	logs := &boundedBuffer{max: opts.MaxLogBytes}
	rt, err := qjs.New(qjs.Option{
		DisableFilesystem:  true,
		Context:            runCtx,
		CloseOnContextDone: true,
		MemoryLimit:        opts.MemoryLimit,
		MaxStackSize:       opts.MaxStackSize,
		MaxExecutionTime:   int(opts.Timeout.Milliseconds()),
		Stdout:             logs,
		Stderr:             logs,
	})
	if err != nil {
		return nil, fmt.Errorf("toolscript: init sandbox: %w", err)
	}

	var (
		callCount atomic.Int64
		sem       = make(chan struct{}, opts.MaxConcurrency)
		wg        sync.WaitGroup
		callsMu   sync.Mutex
		calls     []CallSummary
	)

	// Always cancel in-flight Go calls and drain goroutines before closing Wasm.
	defer func() {
		cancel()
		wg.Wait()
		rt.Close()
	}()
	// Recover qjs.ErrRuntimeUnusable if runCtx expires while formatting or freeing val.
	defer func() {
		if r := recover(); r != nil {
			if rerr, ok := r.(error); ok && errors.Is(rerr, qjs.ErrRuntimeUnusable) {
				res = buildResult("", logs, &callsMu, &calls, start)
				retErr = formatEvalError(runCtx, opts.Timeout, rerr)
				return
			}
			panic(r)
		}
	}()

	qctx := rt.Context()
	if err := bindSandboxGlobals(qctx, runCtx, rt, handler, opts, logs, &callCount, sem, &wg, &callsMu, &calls); err != nil {
		return nil, fmt.Errorf("toolscript: bind globals: %w", err)
	}

	wrapped := "(async () => {\n\"use strict\";\n" + code + "\n})()"
	val, evalErr := qctx.Eval("toolscript.js", qjs.Code(wrapped))
	if evalErr != nil {
		return buildResult("", logs, &callsMu, &calls, start), formatEvalError(runCtx, opts.Timeout, evalErr)
	}
	if val.IsPromise() {
		var awaitErr error
		val, awaitErr = val.Await()
		if awaitErr != nil {
			return buildResult("", logs, &callsMu, &calls, start), formatEvalError(runCtx, opts.Timeout, awaitErr)
		}
	}
	defer val.Free()

	valueText, err := formatJSReturn(val)
	if err != nil {
		return buildResult("", logs, &callsMu, &calls, start), err
	}
	return buildResult(valueText, logs, &callsMu, &calls, start), nil
}

// NewTool builds a ready-to-register agent.Tool named ToolScript (San's Code Mode).
func NewTool(handler Handler, opts Options) agent.Tool {
	base := opts.withDefaults()
	desc := "Execute an async JavaScript (ES2023) script in an isolated Wasm sandbox (Code Mode) to orchestrate multiple tool calls, filter large outputs locally, and run concurrent calls with Promise.all. " +
		"Available globals: tools.search(query?), await tools.call(name, args), console.log(...). " +
		"Return the concise final value; intermediate data stays inside the sandbox."

	return agent.ToolFunc(ToolName, desc, func(ctx context.Context, args scriptArgs) (agent.Result, error) {
		runOpts := base
		if args.TimeoutMs > 0 {
			d := time.Duration(args.TimeoutMs) * time.Millisecond
			if d > runOpts.MaxTimeout {
				d = runOpts.MaxTimeout
			}
			runOpts.Timeout = d
		}

		start := time.Now()
		var (
			mu      sync.Mutex
			running = map[int]string{}
			done    []CallSummary
		)
		reportProgress := func() {
			mu.Lock()
			names := make([]string, 0, len(running))
			for _, n := range running {
				names = append(names, n)
			}
			doneCopy := append([]CallSummary(nil), done...)
			mu.Unlock()

			var summary string
			if len(names) > 0 {
				summary = fmt.Sprintf("running %d call(s): %s (%d done)", len(names), strings.Join(names, ", "), len(doneCopy))
			} else {
				summary = fmt.Sprintf("%d call(s) completed", len(doneCopy))
			}
			res := agent.TextResult(summary)
			res.Details = &Progress{
				Calls:   doneCopy,
				Running: names,
				Elapsed: time.Since(start),
			}
			agent.Report(ctx, res)
		}

		prevStart, prevEnd := runOpts.OnCallStart, runOpts.OnCallEnd
		runOpts.OnCallStart = func(ev CallEvent) {
			mu.Lock()
			running[ev.Index] = ev.Name
			mu.Unlock()
			reportProgress()
			if prevStart != nil {
				prevStart(ev)
			}
		}
		runOpts.OnCallEnd = func(ev CallEvent) {
			mu.Lock()
			delete(running, ev.Index)
			cs := CallSummary{Name: ev.Name, DurationMs: ev.Duration.Milliseconds()}
			if ev.Err != nil {
				cs.Error = ev.Err.Error()
			}
			done = append(done, cs)
			mu.Unlock()
			reportProgress()
			if prevEnd != nil {
				prevEnd(ev)
			}
		}

		rr, err := Run(ctx, args.Code, handler, runOpts)
		if err != nil {
			text := formatToolText(rr, err)
			res := agent.TextResult(text)
			res.Details = rr
			return res, err
		}
		res := agent.TextResult(formatToolText(rr, nil))
		res.Details = rr
		return res, nil
	})
}

func bindSandboxGlobals(
	qctx *qjs.Context,
	runCtx context.Context,
	rt *qjs.Runtime,
	handler Handler,
	opts Options,
	logs *boundedBuffer,
	callCount *atomic.Int64,
	sem chan struct{},
	wg *sync.WaitGroup,
	callsMu *sync.Mutex,
	calls *[]CallSummary,
) error {
	qctx.SetFunc("__ts_search", func(this *qjs.This) (*qjs.Value, error) {
		var query string
		if len(this.Args()) > 0 && !this.Args()[0].IsUndefined() && !this.Args()[0].IsNull() {
			query = this.Args()[0].String()
		}
		res, err := handler.Search(runCtx, query)
		if err != nil {
			return nil, err
		}
		raw, err := json.Marshal(res)
		if err != nil {
			return nil, err
		}
		return this.Context().ParseJSON(string(raw)), nil
	})

	qctx.SetAsyncFunc("__ts_call", func(this *qjs.This) {
		args := this.Args()
		if len(args) == 0 || args[0].IsUndefined() || args[0].IsNull() {
			rejectWithError(this, errors.New("tools.call requires a tool name"))
			return
		}
		name := strings.TrimSpace(args[0].String())
		if name == "" {
			rejectWithError(this, errors.New("tools.call requires a non-empty tool name"))
			return
		}

		rawArgs := json.RawMessage("{}")
		if len(args) > 1 && !args[1].IsUndefined() && !args[1].IsNull() {
			encoded, err := args[1].JSONStringify()
			if err != nil {
				rejectWithError(this, fmt.Errorf("tools.call(%s): invalid arguments: %w", name, err))
				return
			}
			if strings.TrimSpace(encoded) != "" {
				rawArgs = json.RawMessage(encoded)
			}
		}

		idx := int(callCount.Add(1))
		if idx > opts.MaxCalls {
			rejectWithError(this, fmt.Errorf("toolscript: exceeded max tool calls (%d)", opts.MaxCalls))
			return
		}

		wg.Add(1)
		go func() {
			defer wg.Done()

			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-runCtx.Done():
				return
			}

			if opts.OnCallStart != nil {
				opts.OnCallStart(CallEvent{Index: idx, Name: name})
			}

			callStart := time.Now()
			out, callErr := handler.Call(runCtx, name, rawArgs)
			dur := time.Since(callStart)

			cs := CallSummary{Name: name, DurationMs: dur.Milliseconds()}
			if callErr != nil {
				cs.Error = callErr.Error()
			}
			callsMu.Lock()
			*calls = append(*calls, cs)
			callsMu.Unlock()

			if opts.OnCallEnd != nil {
				opts.OnCallEnd(CallEvent{Index: idx, Name: name, Duration: dur, Err: callErr})
			}

			settleIfUsable(runCtx, rt, this, out, callErr)
		}()
	})

	qctx.SetFunc("__ts_log", func(this *qjs.This) (*qjs.Value, error) {
		parts := make([]string, 0, len(this.Args()))
		for _, a := range this.Args() {
			if a.IsObject() && !a.IsNull() {
				if s, err := a.JSONStringify(); err == nil {
					parts = append(parts, s)
					continue
				}
			}
			parts = append(parts, a.String())
		}
		_, _ = logs.Write([]byte(strings.Join(parts, " ") + "\n"))
		return this.Context().NewUndefined(), nil
	})

	prelude := `(() => {
		const _search = globalThis.__ts_search;
		const _call = globalThis.__ts_call;
		const _log = globalThis.__ts_log;
		delete globalThis.__ts_search;
		delete globalThis.__ts_call;
		delete globalThis.__ts_log;
		globalThis.tools = Object.freeze({
			search: (query = "") => _search(String(query ?? "")),
			call: (name, args = {}) => _call(name, args),
		});
		globalThis.console = Object.freeze({
			log: (...a) => _log(...a),
			info: (...a) => _log(...a),
			warn: (...a) => _log(...a),
			error: (...a) => _log(...a),
		});
	})();`
	val, err := qctx.Eval("prelude.js", qjs.Code(prelude))
	if err != nil {
		return err
	}
	val.Free()
	return nil
}

func rejectWithError(this *qjs.This, err error) {
	jsErr := this.Context().NewError(err)
	defer jsErr.Free()
	_ = this.Promise().Reject(jsErr)
}

func settleIfUsable(runCtx context.Context, rt *qjs.Runtime, this *qjs.This, out string, err error) {
	if runCtx.Err() != nil || !rt.IsUsable() {
		return
	}
	// QuickJS panics with qjs.ErrRuntimeUnusable if runCtx cancels between
	// Resolve/Reject waking Eval and deferred Free() releasing the temp handle.
	defer func() {
		if r := recover(); r != nil {
			if rerr, ok := r.(error); !ok || !errors.Is(rerr, qjs.ErrRuntimeUnusable) {
				panic(r)
			}
		}
	}()
	if err != nil {
		jsErr := this.Context().NewError(err)
		defer jsErr.Free()
		_ = this.Promise().Reject(jsErr)
		return
	}
	trimmed := strings.TrimSpace(out)
	var jsVal *qjs.Value
	if trimmed != "" && json.Valid([]byte(trimmed)) {
		jsVal = this.Context().ParseJSON(trimmed)
	} else {
		jsVal = this.Context().NewString(out)
	}
	defer jsVal.Free()
	_ = this.Promise().Resolve(jsVal)
}

func formatJSReturn(val *qjs.Value) (string, error) {
	if val == nil || val.IsUndefined() {
		return "", nil
	}
	if val.IsNull() {
		return "null", nil
	}
	if val.IsString() {
		return val.String(), nil
	}
	if s, err := val.JSONStringify(); err == nil && s != "" {
		return s, nil
	}
	return val.String(), nil
}

func formatEvalError(runCtx context.Context, timeout time.Duration, err error) error {
	if errors.Is(runCtx.Err(), context.DeadlineExceeded) {
		return fmt.Errorf("toolscript: timed out after %s", timeout)
	}
	if errors.Is(runCtx.Err(), context.Canceled) {
		return context.Canceled
	}
	return fmt.Errorf("toolscript: %w", err)
}

func buildResult(value string, logs *boundedBuffer, callsMu *sync.Mutex, calls *[]CallSummary, start time.Time) *RunResult {
	callsMu.Lock()
	cp := append([]CallSummary(nil), (*calls)...)
	callsMu.Unlock()
	return &RunResult{
		Value:   value,
		Logs:    strings.TrimRight(logs.String(), "\n"),
		Calls:   cp,
		Elapsed: time.Since(start),
	}
}

func formatToolText(rr *RunResult, err error) string {
	var b strings.Builder
	if rr != nil && rr.Logs != "" {
		b.WriteString("Logs:\n")
		b.WriteString(rr.Logs)
		if rr.Value != "" || err != nil {
			b.WriteString("\n\n")
		}
	}
	if err != nil {
		b.WriteString("Error: ")
		b.WriteString(err.Error())
		return b.String()
	}
	if rr != nil && rr.Value != "" {
		b.WriteString(rr.Value)
	} else if b.Len() == 0 {
		b.WriteString("(no output)")
	}
	return b.String()
}

type boundedBuffer struct {
	mu        sync.Mutex
	buf       bytes.Buffer
	max       int
	truncated bool
}

func (b *boundedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.max <= 0 {
		return len(p), nil
	}
	rem := b.max - b.buf.Len()
	if rem <= 0 {
		b.truncated = true
		return len(p), nil
	}
	if len(p) > rem {
		b.buf.Write(p[:rem])
		b.truncated = true
	} else {
		b.buf.Write(p)
	}
	return len(p), nil
}

func (b *boundedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.truncated {
		return b.buf.String() + "\n... (logs truncated)"
	}
	return b.buf.String()
}
