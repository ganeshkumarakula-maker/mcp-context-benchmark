#!/usr/bin/env python3
"""
Deterministic MCP `tools/list` context-window benchmark over pinned raw captures.

Reads committed raw JSON-RPC `tools/list` payloads from `data/<server>.json` and
computes exact BPE token counts using `tiktoken` (`cl100k_base` and `o200k_base`).
Running with `--capture` refreshes those captures over stdio from the pinned npm
package versions (requires Node.js / npx).

No linear extrapolation is performed: all counts and percentages apply strictly
to the 5 measured servers (44 tools total).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

import tiktoken

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_MD = ROOT_DIR / "RESULTS.md"

PINNED_SERVERS = [
    {
        "id": "server-everything",
        "package": "@modelcontextprotocol/server-everything@2.4.0",
        "role": "MCP reference test server",
        "npm_url": "https://www.npmjs.com/package/@modelcontextprotocol/server-everything",
        "command": ["npx", "-y", "@modelcontextprotocol/server-everything@2.4.0"],
    },
    {
        "id": "server-filesystem",
        "package": "@modelcontextprotocol/server-filesystem@2.4.1",
        "role": "MCP reference filesystem server",
        "npm_url": "https://www.npmjs.com/package/@modelcontextprotocol/server-filesystem",
        "command": ["npx", "-y", "@modelcontextprotocol/server-filesystem@2.4.1", "__TMPDIR__"],
    },
    {
        "id": "server-memory",
        "package": "@modelcontextprotocol/server-memory@2.2.2",
        "role": "MCP reference knowledge-graph memory server",
        "npm_url": "https://www.npmjs.com/package/@modelcontextprotocol/server-memory",
        "command": ["npx", "-y", "@modelcontextprotocol/server-memory@2.2.2"],
    },
    {
        "id": "context7-mcp",
        "package": "@upstash/context7-mcp@4.9.1",
        "role": "Third-party docs server (not an MCP reference server)",
        "npm_url": "https://www.npmjs.com/package/@upstash/context7-mcp",
        "command": ["npx", "-y", "@upstash/context7-mcp@4.9.1"],
    },
    {
        "id": "server-sequential-thinking",
        "package": "@modelcontextprotocol/server-sequential-thinking@2.2.0",
        "role": "MCP reference sequential-thinking server",
        "npm_url": "https://www.npmjs.com/package/@modelcontextprotocol/server-sequential-thinking",
        "command": ["npx", "-y", "@modelcontextprotocol/server-sequential-thinking@2.2.0"],
    },
]

CONTEXT_WINDOWS = {
    "8k": 8192,
    "16k": 16384,
    "32k": 32768,
}

_CL100K = tiktoken.get_encoding("cl100k_base")
_O200K = tiktoken.get_encoding("o200k_base")


def _tiktoken_version() -> str:
    try:
        return importlib.metadata.version("tiktoken")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def capture_stdio_tools_list(command: list[str], timeout_sec: int = 30) -> str:
    """Spawn pinned MCP server over stdio and return exact `tools/list` JSON-RPC line."""
    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("Node.js is required in PATH to run --capture")
    with tempfile.TemporaryDirectory(prefix="mcp-bench-") as tmpdir:
        resolved_cmd = [tmpdir if part == "__TMPDIR__" else part for part in command]
        node_script = r"""
const { spawn } = require('node:child_process');
const cmd = JSON.parse(process.argv[1]);
const timeoutMs = Number(process.argv[2] || 30000);
const child = spawn(cmd[0], cmd.slice(1), { stdio: ['pipe', 'pipe', 'pipe'] });
let buf = '';
let stderr = '';
let gotInit = false;
const timer = setTimeout(() => {
  child.kill('SIGKILL');
  process.stderr.write(`Timeout querying ${cmd.join(' ')}: ${stderr.slice(0, 400)}\n`);
  process.exit(1);
}, timeoutMs);
child.stderr.on('data', d => { stderr += d.toString('utf8'); });
child.stdout.on('data', chunk => {
  buf += chunk.toString('utf8');
  const lines = buf.split('\n');
  buf = lines.pop();
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    let msg;
    try { msg = JSON.parse(trimmed); } catch { continue; }
    if (msg.id === 1 && !gotInit) {
      gotInit = true;
      child.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');
      child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} }) + '\n');
    } else if (msg.id === 2) {
      clearTimeout(timer);
      child.kill('SIGKILL');
      process.stdout.write(trimmed);
      process.exit(0);
    }
  }
});
child.stdin.write(JSON.stringify({
  jsonrpc: '2.0',
  id: 1,
  method: 'initialize',
  params: {
    protocolVersion: '2024-11-05',
    capabilities: {},
    clientInfo: { name: 'mcp-context-benchmark', version: '1.0.0' }
  }
}) + '\n');
"""
        raw = subprocess.check_output(
            [node_bin, "-e", node_script, json.dumps(resolved_cmd), str(int(timeout_sec * 1000))],
            env=os.environ.copy(),
            text=True,
            timeout=timeout_sec + 5,
        )
        return raw.strip()


def refresh_captures(data_dir: Path = DATA_DIR, timeout_sec: int = 30) -> None:
    """Refresh committed raw JSON-RPC `tools/list` captures in `data/`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for spec in PINNED_SERVERS:
        raw_line = capture_stdio_tools_list(spec["command"], timeout_sec=timeout_sec)
        parsed = json.loads(raw_line)
        if "result" not in parsed or not isinstance(parsed["result"].get("tools"), list):
            raise ValueError(f"Unexpected tools/list payload for {spec['id']}")
        out_path = data_dir / f"{spec['id']}.json"
        out_path.write_text(raw_line + "\n", encoding="utf-8")


def _count_bpe(text: str) -> dict[str, int]:
    return {
        "cl100k_base": len(_CL100K.encode(text)),
        "o200k_base": len(_O200K.encode(text)),
    }


def _window_pcts(token_count: int) -> dict[str, float]:
    return {
        label: round((token_count / size) * 100, 1)
        for label, size in CONTEXT_WINDOWS.items()
    }


def analyze_tools(tools: list[dict], raw_rpc_line: str) -> dict:
    """Compute exact total and per-tool token distribution metrics."""
    compact_array = json.dumps(tools, separators=(",", ":"))
    array_tokens = _count_bpe(compact_array)
    wire_tokens = _count_bpe(raw_rpc_line)

    per_tool_rows = []
    for tool in tools:
        tool_json = json.dumps(tool, separators=(",", ":"))
        tok = _count_bpe(tool_json)
        per_tool_rows.append({
            "name": str(tool.get("name", "")),
            "bytes": len(tool_json.encode("utf-8")),
            "cl100k_base": tok["cl100k_base"],
            "o200k_base": tok["o200k_base"],
        })

    cl_vals = [r["cl100k_base"] for r in per_tool_rows]
    o2_vals = [r["o200k_base"] for r in per_tool_rows]
    max_cl_row = max(per_tool_rows, key=lambda r: (r["cl100k_base"], r["name"]))
    min_cl_row = min(per_tool_rows, key=lambda r: (r["cl100k_base"], r["name"]))
    max_o2_row = max(per_tool_rows, key=lambda r: (r["o200k_base"], r["name"]))

    return {
        "tool_count": len(tools),
        "tools_json_bytes": len(compact_array.encode("utf-8")),
        "rpc_wire_bytes": len(raw_rpc_line.encode("utf-8")),
        "total_tokens_cl100k_base": array_tokens["cl100k_base"],
        "total_tokens_o200k_base": array_tokens["o200k_base"],
        "rpc_wire_tokens_cl100k_base": wire_tokens["cl100k_base"],
        "rpc_wire_tokens_o200k_base": wire_tokens["o200k_base"],
        "per_tool_cl100k_base": {
            "sum_individual": sum(cl_vals),
            "array_amortized_mean": round(array_tokens["cl100k_base"] / len(tools), 1),
            "mean": round(statistics.mean(cl_vals), 1),
            "median": round(statistics.median(cl_vals), 1),
            "min": min_cl_row["cl100k_base"],
            "min_tool": min_cl_row["name"],
            "max": max_cl_row["cl100k_base"],
            "max_tool": max_cl_row["name"],
        },
        "per_tool_o200k_base": {
            "sum_individual": sum(o2_vals),
            "array_amortized_mean": round(array_tokens["o200k_base"] / len(tools), 1),
            "mean": round(statistics.mean(o2_vals), 1),
            "median": round(statistics.median(o2_vals), 1),
            "max": max_o2_row["o200k_base"],
            "max_tool": max_o2_row["name"],
        },
        "pct_of_context_windows_cl100k_base": _window_pcts(array_tokens["cl100k_base"]),
        "pct_of_context_windows_o200k_base": _window_pcts(array_tokens["o200k_base"]),
        "tools": per_tool_rows,
    }


def run_benchmark(data_dir: Path = DATA_DIR, include_tools: bool = False) -> dict:
    """Deterministically analyze pinned raw `tools/list` captures on disk."""
    servers_out = []
    combined_tools: list[dict] = []
    all_tool_rows: list[dict] = []

    for spec in PINNED_SERVERS:
        capture_path = data_dir / f"{spec['id']}.json"
        if not capture_path.exists():
            raise FileNotFoundError(
                f"Missing raw capture {capture_path}. Run with --capture to fetch pinned tools/list payloads."
            )
        raw_text = capture_path.read_text(encoding="utf-8").strip()
        sha256 = hashlib.sha256(capture_path.read_bytes()).hexdigest()
        payload = json.loads(raw_text)
        tools = payload.get("result", {}).get("tools") or []
        stats = analyze_tools(tools, raw_text)
        combined_tools.extend(tools)
        for row in stats["tools"]:
            all_tool_rows.append({"server": spec["id"], **row})

        server_entry = {
            "id": spec["id"],
            "package": spec["package"],
            "role": spec["role"],
            "npm_url": spec["npm_url"],
            "capture_file": str(capture_path.relative_to(ROOT_DIR)) if capture_path.is_relative_to(ROOT_DIR) else capture_path.name,
            "capture_sha256": sha256,
            **{k: v for k, v in stats.items() if k != "tools"},
            "tool_names": [t.get("name") for t in tools],
        }
        if include_tools:
            server_entry["tools"] = stats["tools"]
        servers_out.append(server_entry)

    combined_compact = json.dumps(combined_tools, separators=(",", ":"))
    combined_cl = _count_bpe(combined_compact)["cl100k_base"]
    combined_o2 = _count_bpe(combined_compact)["o200k_base"]
    all_cl = [r["cl100k_base"] for r in all_tool_rows]
    all_o2 = [r["o200k_base"] for r in all_tool_rows]
    max_cl_all = max(all_tool_rows, key=lambda r: (r["cl100k_base"], r["server"], r["name"]))
    min_cl_all = min(all_tool_rows, key=lambda r: (r["cl100k_base"], r["server"], r["name"]))
    max_o2_all = max(all_tool_rows, key=lambda r: (r["o200k_base"], r["server"], r["name"]))

    return {
        "benchmark_version": "3.0",
        "deterministic": True,
        "tokenizer": {
            "library": f"tiktoken=={_tiktoken_version()}",
            "encodings": ["cl100k_base", "o200k_base"],
            "limits": (
                "tiktoken cl100k_base and o200k_base are OpenAI BPE encodings. Local/open-weight models "
                "(Qwen, Llama, Gemma, Mistral) and Anthropic/Google models use different tokenizers and "
                "chat/tool templates, so exact token counts differ on non-OpenAI runtimes."
            ),
        },
        "method": (
            "Pinned MCP JSON-RPC 2.0 stdio handshake (initialize -> notifications/initialized -> tools/list) "
            "saved verbatim to data/<server>.json, then serialized as compact JSON "
            "(json.dumps(tools, separators=(',', ':'))) and tokenized per server, combined array, and "
            "per-individual-tool schema."
        ),
        "limitations": [
            "Small sample: only 5 public MCP servers (44 tools total) are measured; results do not generalize to all MCP servers.",
            "Proxy measurement: raw tools/list JSON is only a proxy for what an MCP host/client injects into a model prompt.",
            "Server selection note: context7-mcp (@upstash/context7-mcp) is a third-party documentation MCP server, not an official @modelcontextprotocol reference server.",
            "No extrapolation: no linear scaling to 50 or 100 tools is assumed or reported.",
        ],
        "context_windows": CONTEXT_WINDOWS,
        "servers": servers_out,
        "aggregate_5_servers": {
            "server_count": len(servers_out),
            "tool_count": len(combined_tools),
            "tools_json_bytes": len(combined_compact.encode("utf-8")),
            "total_tokens_cl100k_base": combined_cl,
            "total_tokens_o200k_base": combined_o2,
            "sum_server_tokens_cl100k_base": sum(s["total_tokens_cl100k_base"] for s in servers_out),
            "sum_server_tokens_o200k_base": sum(s["total_tokens_o200k_base"] for s in servers_out),
            "per_tool_cl100k_base": {
                "sum_individual": sum(all_cl),
                "array_amortized_mean": round(combined_cl / len(combined_tools), 1),
                "mean": round(statistics.mean(all_cl), 1),
                "median": round(statistics.median(all_cl), 1),
                "min": min_cl_all["cl100k_base"],
                "min_tool": f"{min_cl_all['server']}/{min_cl_all['name']}",
                "max": max_cl_all["cl100k_base"],
                "max_tool": f"{max_cl_all['server']}/{max_cl_all['name']}",
            },
            "per_tool_o200k_base": {
                "sum_individual": sum(all_o2),
                "array_amortized_mean": round(combined_o2 / len(combined_tools), 1),
                "mean": round(statistics.mean(all_o2), 1),
                "median": round(statistics.median(all_o2), 1),
                "max": max_o2_all["o200k_base"],
                "max_tool": f"{max_o2_all['server']}/{max_o2_all['name']}",
            },
            "pct_of_context_windows_cl100k_base": _window_pcts(combined_cl),
            "pct_of_context_windows_o200k_base": _window_pcts(combined_o2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic MCP tools/list context benchmark.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory holding <server>.json captures")
    parser.add_argument("--capture", action="store_true", help="Re-capture live tools/list JSON from pinned npm servers")
    parser.add_argument("--include-tools", action="store_true", help="Include per-tool byte/BPE breakdown per server")
    parser.add_argument("--out", type=Path, help="Optional JSON output file path")
    args = parser.parse_args()

    if args.capture:
        refresh_captures(args.data_dir)
    payload = run_benchmark(args.data_dir, include_tools=args.include_tools)
    out_text = json.dumps(payload, indent=2) + "\n"
    if args.out:
        args.out.write_text(out_text, encoding="utf-8")
    print(out_text, end="")


if __name__ == "__main__":
    main()
