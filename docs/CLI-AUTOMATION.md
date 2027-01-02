# Headless Automation CLI (JSON)

Pure-stdlib, zero-popup command-line interface for driving **RDNA-Boosts Launcher** from automated A/B testing scripts, CI harnesses, and headless Windows workflows.

All subcommands under `python -m rdna_launcher` satisfy the following guarantees:

- **Pure stdlib**: no `PySide6` or third-party dependencies required.
- **Zero popup windows**: every Windows child process uses `CREATE_NO_WINDOW` (`0x08000000`).
- **Proxy-safe loopback**: all HTTP probes and inference requests use `urllib.request.build_opener(urllib.request.ProxyHandler({}))` with bracketed IPv6 literals.
- **Strict RFC 8259 JSON**: all numeric metrics are sanitized via `math.isfinite()` (non-finite values become `null`) and serialized with `allow_nan=False`. When `--json` is passed (at the top level or subcommand level), both runtime errors and argument-parsing errors emit valid JSON (`schema_version: 1`, `ok: false`, `error: "..."`) to `stdout` and exit non-zero (no tracebacks on `stdout`).
- **Backward compatible**: all legacy flags (`--data-dir`, `--selftest`, `--info`, `--check-toolchain`, `--stop-server`, `--cli`, `--console`) and default GUI launch remain unchanged.

---

## Global Options & Flag Placement

`--data-dir <path>` and `--json` work either **before** or **after** the subcommand:

```powershell
$env:PYTHONPATH = "src"
python -m rdna_launcher --data-dir .local-data --json auto-fit --model D:\models\model.gguf
python -m rdna_launcher auto-fit --data-dir .local-data --json --model D:\models\model.gguf
```

### Engine Resolution Precedence

Commands that accept an engine (`auto-fit`, `server start`, `smoke` managed mode) resolve the executable in this order:

1. `--server-bin <exe>`
2. `--engine-dir <dir>` (looks for `llama-server.exe`, then `llama-server`)
3. Active build snapshot from `<data_dir>\config\settings.json` + `<data_dir>\config\builds.json`

### Repeating `--env`, `--unset-env`, and `--extra-arg`

- `--env KEY=VAL` (repeatable): merged on top of derived env vars (case-insensitive replacement on Windows).
- `--unset-env KEY` (repeatable): strictly removed from the launched process environment after merging (case-insensitive on Windows).
- `--extra-arg ARG` (repeatable): appended to the final `launch_argv`. Use `=` syntax when passing flag-like tokens (e.g., `--extra-arg=-ngl --extra-arg 99`).

---

## Subcommands

### 1. `auto-fit` (pure CPU, zero VRAM allocation)

Runs the bundled `config-oracle` recommender and overlays explicit `--env`, `--unset-env`, and `--extra-arg` overrides.

#### Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--model <path>` | — | Primary GGUF model path. |
| `--model-json <path>` | — | Pre-probed model JSON (alternative/supplement to `--model`). |
| `--engine-dir <dir>` | — | Directory containing `llama-server.exe`. |
| `--server-bin <exe>` | — | Explicit path to `llama-server` executable. |
| `--devices <list>` | auto | Comma-separated GPU indices, e.g. `0,1`. |
| `--ctx <int>` | `32768` | Context size per slot. |
| `--slots <int>` | `1` | Parallel slots (`-np`). |
| `--goal` | `balanced` | `balanced` \| `throughput` \| `low-mem` \| `latency`. |
| `--kv-quant` | `auto` | KV cache quant token (e.g. `auto`, `k8v4`, `q8_0`, `f16`). |
| `--kv-unified` | `auto` | `auto` \| `on` \| `off`. |
| `--mmproj <path>` | — | Optional vision projector GGUF path. |
| `--mtp <path>` | — | Optional MTP draft GGUF path. |
| `--dflash2 <path>` | — | Optional DFlash2 draft GGUF path. |
| `--heatmap-dir <dir>` | — | Optional MoE heatmap directory. |
| `--kv-attendance-pool` | `false` | Emit sparse KV attendance host paging flags (`--kv-attendance-pool on`). |
| `--host <addr>` | `127.0.0.1` | Server bind host. |
| `--port <int>` | `8080` | Server bind port. |
| `--hardware-json <path>` | — | Offline hardware facts JSON (skips `--list-devices` and DXGI). |
| `--env KEY=VAL` | `[]` | Override environment variable (repeatable). |
| `--unset-env KEY` | `[]` | Remove environment variable (repeatable). |
| `--extra-arg ARG` | `[]` | Append extra server argv token (repeatable). |
| `--fail-on-oom-risk` | `false` | Return `ok: false` and exit non-zero when verdict is `OOM_RISK`. |

#### JSON Output Schema

```json
{
  "schema_version": 1,
  "command": "auto-fit",
  "ok": true,
  "verdict": "OK",
  "oracle_exit_code": 0,
  "executable": "D:\\engine\\llama-server.exe",
  "bin_dir": "D:\\engine",
  "preset_config": {},
  "launch_argv": ["D:\\engine\\llama-server.exe", "-m", "..."],
  "launch_env": {},
  "unset_env": [],
  "commands": {"bash": "", "pwsh": "", "cmd": ""},
  "budget": {},
  "resolved_config": {"active_gpu_count": 1, "excluded_gpus": []},
  "decisions": [],
  "warnings": [],
  "error": null
}
```

> Note: on mixed discrete + unvalidated integrated-GPU systems (any UMA arch other than `gfx1151`), `resolved_config.active_gpu_count` and `resolved_config.excluded_gpus` report the active vs excluded devices, `decisions` includes an entry with `"flag": "active_gpus"`, `warnings` explains the exclusion, and `preset_config.selected_devices` omits the excluded indices.
>
> Note: for multi-slot server latency (`--goal latency --slots >= 2`), `config-oracle` (r746+) emits `-ctxcp 0`, `LLAMA_SERVER_PREFILL_DUTY=0`, and `LLAMA_SERVER_PREFILL_SRTF=1` (opt-in completion-first prefill scheduler; never emits `LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL`), reflected in `launch_argv`, `launch_env`, `decisions`, and all three shell `commands`. It is omitted for `--slots 1` and for `balanced`, `throughput`, and `low-mem`.

---

### 2. `server start | status | stop`

Manages detached background server instances that **survive after the CLI exits**.

- Default state file: `<data_dir>\runtime\cli_server_<port>.json` (override with `--state-file`).
- Default log file: `<data_dir>\logs\cli-server-<port>-<UTC_YYYYMMDD_HHMMSS>.log` (override with `--log-file`).
- Windows spawn flags: `CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW` (zero popup window, hidden console isolated in its own process group so it survives CLI exit and can receive graceful `CTRL_BREAK_EVENT` on `server stop`).

#### `server start`

| Flag | Default | Description |
| --- | --- | --- |
| `--engine-dir` / `--server-bin` | active snapshot | Engine path override. |
| `--model` / `--model-json` | — | Run `config-oracle` auto-fit and launch. |
| `--auto-fit` | `false` | Explicitly request `config-oracle` derivation. |
| `--preset <id-or-name>` | — | Launch a saved preset from `<data_dir>\config\presets.json`. |
| `--raw-args <str>` | — | Raw argument string passed directly to the server executable. |
| `--host` / `--port` | `127.0.0.1` / `8080` | Endpoint (`--preset` keeps saved values unless explicitly passed). |
| `--ready-timeout <sec>` | `180` | Seconds to poll `/health` for HTTP 200. |
| `--no-wait` | `false` | Return immediately after spawning. |
| `--log-file <path>` | auto | Override log file path. |
| `--state-file <path>` | auto | Override state JSON path. |
| `--allow-existing` | `false` | Skip conflict guard when matching processes already exist. |
| `--process-image-name <name>` | `llama-server.exe` | Process image tracked for conflict checks & listing. |

Also accepts all `auto-fit` derivation flags (`--ctx`, `--slots`, `--goal`, `--kv-quant`, `--kv-unified`, `--devices`, `--mmproj`, `--mtp`, `--dflash2`, `--heatmap-dir`, `--kv-attendance-pool`, `--hardware-json`, `--env`, `--unset-env`, `--extra-arg`).

Behavior guarantees:

- Refuses to start if matching processes exist unless `--allow-existing` is passed (returns `active_processes` and `process_count`).
- Refuses to start if the target `host:port` is already listening/bound (returns `port_in_use: true` and `listening_pids`).
- Validates `--state-file` / `--log-file` before spawn, and if readiness probing, port-owner verification, or state persistence fails after spawn, terminates the newly spawned child cleanly before returning error JSON with `shutdown`.
- Detects premature process exits while polling `/health`, removes the state file, and returns `exit_code`, `log_tail`, and `diagnostics`.
- On Windows, verifies via `GetExtendedTcpTable(TCP_TABLE_OWNER_PID_LISTENER)` that the responding port listener belongs to the spawned PID (or its descendant tree) so an external server never causes a false `ready: true`.
- On `/health` timeout, terminates the spawned process cleanly, verifies shutdown, removes the state file, and returns `shutdown`, `log_tail`, and `diagnostics`.
- On readiness, probes actually loaded DLLs via Toolhelp32 (`probe_loaded_dlls`) with disk path, size, SHA-256, and `in_engine_dir`, and writes the state file atomically.
- With `--preset`, `--ctx`, `--slots`, `--goal`, `--kv-quant`, `--kv-unified`, `--host`, and `--port` preserve the saved preset values unless explicitly passed on the CLI; `--extra-arg` tokens are appended verbatim after `derive_launch_plan`.

#### `server status`

Flags: `--state-file`, `--host`, `--port`, `--tail` (default `40`), `--process-image-name`.

Returns `pid`, `pid_alive`, `ready`, `health`, `log_path`, `log_tail`, `diagnostics`, `active_processes`, `process_count`, `loaded_dlls`, `loaded_dlls_probe_ok`, `loaded_dlls_total_count`, `loaded_dlls_error`.

#### `server stop`

Flags: `--state-file`, `--port`, `--pid`, `--all`, `--timeout` (default `10`), `--process-image-name`.

When `--pid` is passed **alone** (without `--state-file`, `--port`, or `--all`), only that PID is stopped — the default port state file is never read or deleted.

On Windows, termination first sends `CTRL_BREAK_EVENT` via an isolated helper child (`AttachConsole(pid)` + `SetConsoleCtrlHandler(None, True)` + `GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid)`) so services can run signal/`atexit` cleanup, then falls back to `taskkill /T /PID` and `taskkill /F /T /PID` after the graceful timeout (`SIGTERM` -> `SIGKILL` on POSIX). Verifies target PIDs are gone, reports `stopped_pids`, `failed_pids`, `remaining_processes`, and `remaining_process_count`, and removes the matched state file only when its tracked PID is no longer running.

---

### 3. `smoke`

One-shot automated verification: launch (or attach), run `1..N` concurrent inference requests, capture hardware/DLL/log evidence, and (in managed mode) shut down cleanly with **0 residue** via `LlamaServerManager` (Windows JobObject guarded).

#### Modes

1. **Managed mode**: pass `--model` / `--model-json`, `--preset`, or `--raw-args`.
2. **Attached mode**: pass `--attach-url http://127.0.0.1:8080` or `--attach-port 8080` (never stops the external server).

#### Inference Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--concurrency <int>` | `1` | Parallel request count (`>= 1`). |
| `--endpoint` | `chat` | `chat` (`/v1/chat/completions`) or `completion` (`/completion`). |
| `--prompt <text>` | default prompt | Repeatable; cycles across slots `i % len(prompts)`. |
| `--prompt-file <path>` | — | Read UTF-8 prompt text from file. |
| `--max-tokens <int>` | `64` | `max_tokens` (`chat`) or `n_predict` (`completion`). |
| `--temperature <float>` | `0.0` | Sampling temperature. |
| `--seed <int>` | `42` | Sampling seed. |
| `--request-timeout <sec>` | `180` | Per-request HTTP timeout. |
| `--stream` / `--no-stream` | `--stream` | SSE streaming (records exact TTFT on first non-empty content/reasoning delta). |
| `--include-text` | `false` | Include full generated `text` in each request item (hashes & preview are always returned). |

#### Output Structure

- `requests[]`: sorted by `slot_index` with `ok`, `http_status`, `error`, `ttft_ms`, `total_ms`, `prompt_tokens`, `completion_tokens`, `prompt_ms`, `predicted_ms`, `prompt_per_second`, `decode_tok_s`, `timings_source` (`"server"` | `"client_estimate"` | `"none"`), `finish_reason`, `text_chars`, `text_sha256`, `token_stream_source` (`"token_ids"` | `"sse_deltas"`), `token_stream_sha256`, `text_preview` (plus `text` if `--include-text`).
  - SSE events are framed by blank lines and multi-line `data:` payloads are joined with `\n` per the EventSource specification.
  - Any JSON response or SSE event carrying a non-empty `"error"` field fails that request (`ok: false`) even when HTTP status is `200`.
  - When real token IDs are present (`tokens`, `token_ids`, or `choices[0].logprobs.content[].id`), `token_stream_sha256` hashes the JSON-encoded token-ID list (`token_stream_source: "token_ids"`); otherwise it hashes the structured delta list preserving **both** `content` and `reasoning` keys when present in the same event (`token_stream_source: "sse_deltas"`).
- `summary`: `concurrency`, `succeeded`, `failed`, `all_requests_ok`, `ttft_ms_min`, `ttft_ms_median`, `ttft_ms_max`, `prompt_ms_median`, `decode_tok_s_min`, `decode_tok_s_median`, `decode_tok_s_max`, `decode_tok_s_aggregate`, `all_text_sha256_identical`.
- `evidence`: `mode`, `executable`, `bin_dir`, `pid`, `url`, `ready_ms`, `log_path`, `command`, `env_applied`, `env_unset`, `loaded_dlls`, `loaded_dlls_probe_ok`, `active_processes_during_run`, `process_count_during_run`, `diagnostics`, `shutdown` (`stopped_ok`, `remaining_process_count`, `remaining_processes`).

---

## Loaded DLL Probing Details

On Windows, `rdna_launcher.core.process_probe.probe_loaded_dlls` enumerates live loaded modules via `CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid)` + `Module32FirstW` / `Module32NextW`.

It keeps:

- Any `.dll` / `.exe` residing inside `engine_dir` (marked `in_engine_dir: true`).
- Any module matching key engine/ROCm prefixes (`ggml`, `llama`, `mtmd`, `amdhip`, `hiprtc`, `rocblas`, `hipblas`, `rocm`, `amd_comgr`, `hsa-runtime`, `libomp`, etc.).

For each kept module it reports `name`, resolved `path`, `size_bytes`, lowercase `sha256`, and `in_engine_dir`.

---

## PowerShell A/B Acceptance Examples

### Example 1: Pure-CPU `auto-fit` dry run

```powershell
$env:PYTHONPATH = "src"
$fit = python -m rdna_launcher auto-fit `
  --model D:\Models\MyModel-Q4_K_M.gguf `
  --engine-dir D:\Engines\rdna-boosts\bin `
  --devices 0,1 --ctx 32768 --slots 1 --goal balanced `
  --fail-on-oom-risk --json | ConvertFrom-Json
$fit.verdict
$fit.launch_argv
```

### Example 2: Managed A/B `smoke` comparison (toggle env var)

```powershell
$env:PYTHONPATH = "src"
$base = python -m rdna_launcher smoke `
  --engine-dir D:\Engines\rdna-boosts\bin `
  --model D:\Models\MyModel-Q4_K_M.gguf `
  --concurrency 2 --max-tokens 64 --seed 42 --stream `
  --env GGML_SCHED_PIPE_WDDM_CAP=1 `
  --json | ConvertFrom-Json

$alt = python -m rdna_launcher smoke `
  --engine-dir D:\Engines\rdna-boosts\bin `
  --model D:\Models\MyModel-Q4_K_M.gguf `
  --concurrency 2 --max-tokens 64 --seed 42 --stream `
  --env GGML_SCHED_PIPE_WDDM_CAP=0 `
  --extra-arg=-ngl --extra-arg 99 `
  --json | ConvertFrom-Json

[pscustomobject]@{
  VariantA_TTFT = $base.summary.ttft_ms_median
  VariantB_TTFT = $alt.summary.ttft_ms_median
  VariantA_TokS = $base.summary.decode_tok_s_aggregate
  VariantB_TokS = $alt.summary.decode_tok_s_aggregate
  SameOutput    = ($base.requests[0].text_sha256 -eq $alt.requests[0].text_sha256)
}
```

### Example 3: Detached `server start` -> `status` -> attached `smoke` -> `stop`

```powershell
$env:PYTHONPATH = "src"
$srv = python -m rdna_launcher server start `
  --data-dir .local-data `
  --engine-dir D:\Engines\rdna-boosts\bin `
  --model D:\Models\MyModel-Q4_K_M.gguf `
  --port 8080 --ready-timeout 180 --json | ConvertFrom-Json

python -m rdna_launcher server status --data-dir .local-data --port 8080 --tail 40 --json
python -m rdna_launcher smoke --attach-port 8080 --concurrency 1 --max-tokens 32 --json
python -m rdna_launcher server stop --data-dir .local-data --port 8080 --timeout 10 --json
```
