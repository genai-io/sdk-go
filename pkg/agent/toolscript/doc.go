// Package toolscript runs sandboxed JavaScript (QuickJS-NG on wazero Wasm)
// that orchestrates multiple tool calls with async/await and Promise.all.
//
// Scripts execute with no filesystem, network, or host environment access.
// The only bridge to the host is the tools object (tools.search and
// tools.call), which delegates to a caller-supplied Handler so permissions,
// hooks, and tool visibility remain enforced in Go.
package toolscript
