# MCP Context Benchmark

Deterministic reproduction of Model Context Protocol (`MCP`) `tools/list` schema overhead measured with `tiktoken==0.14.0` (`cl100k_base` and `o200k_base`) across five pinned public npm MCP servers (44 tools total).

## Reproducing the Numbers Offline

Uses the committed raw JSON-RPC 2.0 `tools/list` captures in `data/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python mcp_context_benchmark.py
```

Include every individual tool's byte and BPE token counts:

```bash
python mcp_context_benchmark.py --include-tools --out benchmark_report.json
```

Compare printed totals against [RESULTS.md](RESULTS.md).

## Re-Capturing Over Stdio (Requires Node.js + `npx`)

```bash
python mcp_context_benchmark.py --capture
```

Each pinned server package is spawned over stdio (`initialize` -> `notifications/initialized` -> `tools/list`, MCP protocol `2024-11-05`), and the exact single-line JSON-RPC response is saved verbatim to `data/<server>.json`.

## Summary Findings

| Metric | Value (`cl100k_base` / `o200k_base`) |
|---|---:|
| Servers / Tools | `5` servers / `44` tools |
| Compact combined `tools` JSON | `68,340` bytes |
| Combined 5-server JSON array tokens | **`21,156` / `20,541`** |
| Sum of 5 individual server arrays | `21,164` / `20,549` (`+8` array-boundary overhead) |
| Combined payload vs. `8K` (`8,192`) / `16K` (`16,384`) / `32K` (`32,768`) | **`258.3%` / `129.1%` / `64.6%`** (`cl100k_base`) |
| Individual tool mean / median / max (`cl100k_base`) | `480.8` / `453.5` / `898` (`server-everything/get-header-params`) |

See [RESULTS.md](RESULTS.md) for the per-server table, SHA-256 capture checksums, methodology, and scope limits.

## Scope & Caveats

- **Small sample:** 5 public npm packages (44 tools); no extrapolation to broader ecosystems.
- **Proxy measurement:** Compact `tools/list` JSON is a proxy for client prompt injection; real hosts reformat schemas, filter fields, or load tools dynamically.
- **Tokenizer limits:** Non-OpenAI models (Claude, Gemini, Llama, Qwen) use different tokenizers and tool-calling formats.

## License

[MIT](LICENSE)
