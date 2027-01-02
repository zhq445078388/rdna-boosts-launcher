"""Headless, pure-stdlib JSON automation CLI for RDNA-Boosts Launcher.

Subcommands:
- `auto-fit`: pure-CPU config recommendation (zero VRAM allocation) via config-oracle.
- `server start|status|stop`: detached background llama-server lifecycle with
  process/port conflict guard, loaded-DLL SHA-256 probing, graceful console
  shutdown (CTRL_BREAK_EVENT on Windows), log tailing, and diagnostics.
- `smoke`: managed (JobObject-guarded) or attached concurrent inference smoke test
  with exact SSE TTFT, real token-ID/delta hashing, strict RFC 8259 JSON metrics,
  and 0-residue shutdown.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import ipaddress
import json
import math
import os
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .builder.snapshots import BuildSnapshotManager
from .core.diagnose import diagnose_logs
from .core.presets import PresetManager, normalize_preset_config, preset_to_launch_config
from .core.process_probe import (
    get_listening_pids_for_port,
    get_process_tree_pids,
    is_pid_running,
    list_running_processes,
    probe_loaded_dlls,
)
from .core.procman import LlamaServerManager, _format_url_host, _tree_kill_pid
from .core.settings import load_settings
from .derive.oracle_bridge import load_oracle_module, run_config_oracle
from .derive.rdna_derive import derive_launch_plan
from .hardware.devices import HipDevice, discover_hip_devices
from .hardware.gpu_detect import DetectedAmdGpu, detect_amd_gpus
from .hardware.sensors import read_host_memory
from .models.gguf import read_gguf_info
from .paths import LauncherPaths

SCHEMA_VERSION = 1

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_CREATE_NEW_PROCESS_GROUP = 0x00000200

_WIN_CTRL_BREAK_HELPER = (
    "import ctypes, sys\n"
    "pid = int(sys.argv[1])\n"
    "k32 = ctypes.WinDLL('kernel32.dll', use_last_error=True)\n"
    "k32.FreeConsole()\n"
    "if not k32.AttachConsole(pid):\n"
    "    sys.exit(2)\n"
    "k32.SetConsoleCtrlHandler(None, True)\n"
    "ok = k32.GenerateConsoleCtrlEvent(1, pid)\n"
    "k32.FreeConsole()\n"
    "sys.exit(0 if ok else 3)\n"
)


class CliAutomationError(Exception):
    """Structured CLI error mapped to JSON output and a non-zero exit code."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = 1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = str(message)
        self.exit_code = int(exit_code)
        self.extra = dict(extra or {})


def _build_no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _base_url(host: str, port: int) -> str:
    return f"http://{_format_url_host(host)}:{int(port)}"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _default_state_file(paths: LauncherPaths, port: int) -> Path:
    return paths.runtime_dir / f"cli_server_{int(port)}.json"


def _default_log_file(paths: LauncherPaths, port: int, prefix: str = "cli-server") -> Path:
    candidate = paths.logs_dir / f"{prefix}-{int(port)}-{_utc_stamp()}.log"
    if candidate.exists():
        candidate = paths.logs_dir / f"{prefix}-{int(port)}-{_utc_stamp()}-{uuid.uuid4().hex[:6]}.log"
    return candidate


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for RFC 8259 compliance."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_json_value(v) for v in value]
    return value


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def _safe_round(value: Any, ndigits: int = 2) -> float | None:
    num = _safe_float(value)
    if num is None:
        return None
    rounded = round(num, ndigits)
    return rounded if math.isfinite(rounded) else None


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json_value(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".cli-", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _validate_output_file_path(path: Path, label: str) -> None:
    if path.exists() and path.is_dir():
        raise CliAutomationError(f"{label} points to an existing directory: {path}", exit_code=2)
    if path.parent.exists() and not path.parent.is_dir():
        raise CliAutomationError(f"{label} parent path is not a directory: {path.parent}", exit_code=2)


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CliAutomationError(f"Failed to read JSON file '{path}': {exc}", exit_code=2) from exc
    except json.JSONDecodeError as exc:
        raise CliAutomationError(f"Invalid JSON in '{path}': {exc}", exit_code=2) from exc
    if not isinstance(raw, dict):
        raise CliAutomationError(f"Expected a JSON object in '{path}'.", exit_code=2)
    return raw


def _read_log_tail(path: Path | None, tail: int = 40) -> list[str]:
    if path is None or tail <= 0 or not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return lines[-int(tail):]


def _serialize_diagnostics(lines: list[str], *, launch_argv: list[str] | None = None) -> list[dict[str, Any]]:
    try:
        items = diagnose_logs(lines, launch_argv=launch_argv)
        return [item.to_dict() for item in items]
    except Exception:
        return []


def _parse_env_pairs(pairs: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in pairs or []:
        if "=" not in raw:
            raise CliAutomationError(f"Invalid --env entry {raw!r}; expected KEY=VALUE.", exit_code=2)
        key, val = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise CliAutomationError(f"Invalid --env entry {raw!r}; key cannot be empty.", exit_code=2)
        if os.name == "nt":
            key_up = key.upper()
            for existing in list(out.keys()):
                if existing != key and existing.upper() == key_up:
                    out.pop(existing, None)
        out[key] = val
    return out


def _normalize_unset_keys(keys: list[str] | None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in keys or []:
        key = str(raw or "").strip()
        if not key:
            continue
        dedup = key.upper() if os.name == "nt" else key
        if dedup not in seen:
            seen.add(dedup)
            out.append(key)
    return out


def _pop_env_key(env: dict[str, str], key: str) -> None:
    if os.name == "nt":
        target = key.upper()
        for existing in list(env.keys()):
            if existing.upper() == target:
                env.pop(existing, None)
    else:
        env.pop(key, None)


def _set_env_key(env: dict[str, str], key: str, value: str) -> None:
    _pop_env_key(env, key)
    env[key] = str(value)


def _compute_launch_env(
    derived_env: dict[str, str],
    explicit_env: dict[str, str],
    unset_keys: list[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(override_env, full_process_env)` after merging and unsetting keys."""
    override_env: dict[str, str] = {}
    for k, v in (derived_env or {}).items():
        if v is not None:
            _set_env_key(override_env, str(k), str(v))
    for k, v in (explicit_env or {}).items():
        _set_env_key(override_env, str(k), str(v))
    for key in unset_keys:
        _pop_env_key(override_env, key)

    full_env = os.environ.copy()
    for k, v in override_env.items():
        _set_env_key(full_env, k, v)
    for key in unset_keys:
        _pop_env_key(full_env, key)

    return override_env, full_env


def _build_procman_env(
    override_env: dict[str, str],
    unset_keys: list[str],
) -> dict[str, str | None]:
    """Build env dict compatible with `LlamaServerManager.start` (case-insensitive unset on Windows)."""
    out: dict[str, str | None] = {}
    base_keys = list(os.environ.keys())

    if os.name == "nt":
        override_ups = {k.upper() for k in override_env}
        unset_ups = {k.upper() for k in unset_keys}
        for existing in base_keys:
            eu = existing.upper()
            if eu in unset_ups:
                out[existing] = None
            elif eu in override_ups and existing not in override_env:
                out[existing] = None
    else:
        for key in unset_keys:
            out[key] = None

    for key in unset_keys:
        out[key] = None
    for k, v in override_env.items():
        out[k] = v
    return out


def _parse_devices_arg(raw: str | None) -> list[int] | None:
    if raw is None or not str(raw).strip():
        return None
    out: list[int] = []
    for part in str(raw).split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            idx = int(tok)
        except ValueError as exc:
            raise CliAutomationError(f"Invalid --devices index {tok!r}; expected comma-separated integers.", exit_code=2) from exc
        if idx < 0:
            raise CliAutomationError(f"Invalid --devices index {idx}; must be >= 0.", exit_code=2)
        if idx not in out:
            out.append(idx)
    return out or None


def _split_raw_args(raw: str) -> list[str]:
    text = str(raw or "").strip()
    if not text:
        return []
    tokens = shlex.split(text, posix=(os.name != "nt"))
    if os.name == "nt":
        cleaned: list[str] = []
        for tok in tokens:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                cleaned.append(tok[1:-1])
            else:
                cleaned.append(tok)
        return cleaned
    return tokens


def _probe_port_in_use(host: str, port: int, timeout: float = 0.35) -> tuple[bool, list[int]]:
    """Check whether TCP `host:port` is already listening before launching a new process."""
    owners = get_listening_pids_for_port(port, host)
    if owners:
        return True, owners

    raw_host = (host or "").strip()
    bare = raw_host[1:-1] if (raw_host.startswith("[") and raw_host.endswith("]")) else raw_host
    targets: list[tuple[int, str]] = []
    if bare in ("", "0.0.0.0"):
        targets = [(socket.AF_INET, "127.0.0.1")]
    elif bare == "::":
        targets = [(socket.AF_INET6, "::1")]
    else:
        try:
            ip = ipaddress.ip_address(bare)
            if isinstance(ip, ipaddress.IPv6Address):
                targets = [(socket.AF_INET6, "::1" if ip.is_unspecified else ip.compressed)]
            else:
                targets = [(socket.AF_INET, "127.0.0.1" if ip.is_unspecified else ip.compressed)]
        except ValueError:
            targets = [(socket.AF_INET, bare)]

    for af, addr in targets:
        sock = socket.socket(af, socket.SOCK_STREAM)
        try:
            sock.settimeout(max(0.1, float(timeout)))
            if sock.connect_ex((addr, int(port))) == 0:
                return True, list(owners or [])
        except OSError:
            continue
        finally:
            try:
                sock.close()
            except OSError:
                pass
    return False, list(owners or [])


def _verify_port_owner(host: str, port: int, expected_pid: int) -> tuple[bool, list[int]]:
    """Verify via OS TCP table that `expected_pid` (or its child) owns the listening port."""
    owners = get_listening_pids_for_port(port, host)
    if not owners:
        return True, []
    tree = get_process_tree_pids(expected_pid)
    if any(pid in tree for pid in owners):
        return True, owners
    return False, owners


def _resolve_engine_bin(
    paths: LauncherPaths,
    *,
    server_bin: str | None = None,
    engine_dir: str | None = None,
    required: bool = True,
) -> tuple[Path | None, Path | None]:
    """Resolve engine executable and bin_dir by precedence: server_bin > engine_dir > active snapshot."""
    if server_bin:
        exe = Path(server_bin).expanduser()
        if not exe.is_file():
            raise CliAutomationError(f"--server-bin not found: {exe}", exit_code=2)
        resolved = exe.resolve()
        return resolved, resolved.parent

    if engine_dir:
        root = Path(engine_dir).expanduser()
        if not root.is_dir():
            raise CliAutomationError(f"--engine-dir does not exist: {root}", exit_code=2)
        for name in ("llama-server.exe", "llama-server"):
            cand = root / name
            if cand.is_file():
                resolved = cand.resolve()
                return resolved, resolved.parent
        raise CliAutomationError(f"No llama-server executable found in --engine-dir: {root}", exit_code=2)

    try:
        settings = load_settings(paths.settings_file)
        if settings.active_build_id:
            snap_mgr = BuildSnapshotManager(paths, settings)
            snap = snap_mgr.get_active_snapshot(settings.active_build_id)
            if snap and snap.bin_dir:
                snap_root = Path(snap.bin_dir)
                for name in ("llama-server.exe", "llama-server"):
                    cand = snap_root / name
                    if cand.is_file():
                        resolved = cand.resolve()
                        return resolved, resolved.parent
    except Exception:
        if required:
            raise

    if required:
        raise CliAutomationError(
            "No engine executable resolved. Provide --server-bin, --engine-dir, or activate a build snapshot.",
            exit_code=2,
        )
    return None, None


def _is_real_llama_server_binary(exe_path: Path | None) -> bool:
    if exe_path is None or not exe_path.is_file():
        return False
    return exe_path.name.lower() in ("llama-server.exe", "llama-server")


def _collect_hardware_inputs(
    exe_path: Path | None,
    *,
    hardware_json: str | None = None,
    selected_devices: list[int] | None = None,
) -> tuple[dict[str, Any] | None, list[HipDevice] | None, list[DetectedAmdGpu] | None]:
    if hardware_json:
        hw_facts = _read_json_file(Path(hardware_json).expanduser())
        return hw_facts, None, None

    devices: list[HipDevice] | None = None
    detected: list[DetectedAmdGpu] | None = None
    if _is_real_llama_server_binary(exe_path):
        devices = discover_hip_devices(exe_path)  # type: ignore[arg-type]
    if not devices:
        detected = detect_amd_gpus()
    return None, devices, detected


def _emit_json(payload: dict[str, Any]) -> None:
    print(json.dumps(_sanitize_json_value(payload), indent=2, ensure_ascii=False, allow_nan=False))


def _ensure_kv_attendance_pool_flags(argv: list[str], *, slots: int, kv_unified_req: str) -> list[str]:
    if "--kv-attendance-pool" in argv:
        return argv
    out = list(argv)
    if slots > 1 and "-kvu" not in out and "--kv-unified" not in out and str(kv_unified_req).lower() != "on":
        out.append("-kvu")
        if "-c" in out:
            try:
                c_idx = out.index("-c")
                total_c = int(out[c_idx + 1])
                per_slot = max(512, total_c // max(1, int(slots)))
                out += ["--kv-unified-per-slot", str(per_slot)]
            except (IndexError, ValueError):
                pass
    out += ["--kv-attendance-pool", "on"]
    return out


def _run_auto_fit_core(args: argparse.Namespace, paths: LauncherPaths, *, require_engine: bool = False) -> dict[str, Any]:
    exe_path, bin_dir = _resolve_engine_bin(
        paths,
        server_bin=getattr(args, "server_bin", None),
        engine_dir=getattr(args, "engine_dir", None),
        required=require_engine,
    )
    exe_str = str(exe_path) if exe_path is not None else "llama-server.exe"

    model_path = getattr(args, "model", None)
    model_json = getattr(args, "model_json", None)
    if not model_path and not model_json:
        raise CliAutomationError("Provide either --model <gguf> or --model-json <json>.", exit_code=2)

    model_facts: dict[str, Any] | None = None
    if model_json:
        model_facts = _read_json_file(Path(model_json).expanduser())
        if not model_path:
            model_path = str(model_facts.get("path") or model_facts.get("input_path") or "")

    selected_devices = _parse_devices_arg(getattr(args, "devices", None))
    hw_facts, devices, detected = _collect_hardware_inputs(
        exe_path,
        hardware_json=getattr(args, "hardware_json", None),
        selected_devices=selected_devices,
    )

    explicit_env = _parse_env_pairs(getattr(args, "env", None))
    unset_keys = _normalize_unset_keys(getattr(args, "unset_env", None))
    extra_args = [str(a) for a in (getattr(args, "extra_arg", None) or [])]

    mmproj_path = str(getattr(args, "mmproj", None) or "").strip()
    mtp_path = str(getattr(args, "mtp", None) or "").strip()
    dflash2_path = str(getattr(args, "dflash2", None) or "").strip()
    heatmap_dir = str(getattr(args, "heatmap_dir", None) or "").strip()
    kv_attendance_pool = bool(getattr(args, "kv_attendance_pool", False))
    host = str(getattr(args, "host", None) or "127.0.0.1").strip() or "127.0.0.1"
    port = int(getattr(args, "port", None) if getattr(args, "port", None) is not None else 8080)
    ctx = int(getattr(args, "ctx", None) if getattr(args, "ctx", None) is not None else 32768)
    slots = int(getattr(args, "slots", None) if getattr(args, "slots", None) is not None else 1)
    goal = str(getattr(args, "goal", None) or "balanced").strip().lower()
    kv_quant = str(getattr(args, "kv_quant", None) or "auto").strip().lower()
    kv_unified = str(getattr(args, "kv_unified", None) or "auto").strip().lower()

    result = run_config_oracle(
        model_path=model_path or None,
        model_facts=model_facts,
        hardware_facts=hw_facts,
        devices=devices,
        detected_gpus=detected,
        selected_devices=selected_devices,
        ctx=ctx,
        slots=slots,
        goal=goal,
        kv_quant=kv_quant,
        kv_unified=kv_unified,
        use_mmproj=bool(mmproj_path),
        mmproj_path=mmproj_path,
        use_mtp=bool(mtp_path),
        mtp_path=mtp_path,
        use_dflash2=bool(dflash2_path),
        dflash2_path=dflash2_path,
        heatmap_dir=heatmap_dir,
        host=host,
        port=port,
        executable=exe_str,
        kv_attendance_pool=kv_attendance_pool,
    )

    warnings = list(result.warnings)
    launch_argv = list(result.argv)
    if launch_argv:
        if launch_argv[0] != exe_str:
            launch_argv[0] = exe_str
        if kv_attendance_pool:
            launch_argv = _ensure_kv_attendance_pool_flags(launch_argv, slots=slots, kv_unified_req=kv_unified)
        if extra_args:
            launch_argv.extend(extra_args)

    derived_env = dict(result.env)
    active_indices: list[int] = []
    for raw_idx in (result.preset_config.get("selected_devices") or []):
        try:
            active_indices.append(int(raw_idx))
        except (TypeError, ValueError):
            continue
    orig_gpu_indices: set[int] = set()
    if isinstance(hw_facts, dict):
        hw_root = hw_facts.get("hardware") if isinstance(hw_facts.get("hardware"), dict) else hw_facts
        for idx_pos, g in enumerate(hw_root.get("gpus") or []):
            if isinstance(g, dict):
                try:
                    orig_gpu_indices.add(int(g.get("index", idx_pos)))
                except (TypeError, ValueError):
                    continue
    elif devices:
        orig_gpu_indices = {int(d.index) for d in devices}
    elif detected:
        orig_gpu_indices = {int(g.index) for g in detected}
    is_subset = bool(orig_gpu_indices) and bool(active_indices) and (set(active_indices) < orig_gpu_indices)
    if result.is_ok and active_indices and (bool(result.excluded_gpus) or is_subset):
        if not any(k.upper() == "HIP_VISIBLE_DEVICES" for k in derived_env):
            derived_env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in active_indices)

    launch_env, _full_env = _compute_launch_env(derived_env, explicit_env, unset_keys)

    # P3-2 + P3-1: rebuild shell commands from final launch_env, launch_argv, and unset_env.
    commands = dict(result.commands or {"bash": "", "pwsh": "", "cmd": ""})
    if launch_argv:
        try:
            oracle = load_oracle_module()
            rebuilt, cmd_problem = oracle._build_shell_commands(launch_env, launch_argv)
            if isinstance(rebuilt, dict):
                if unset_keys:
                    bash_unset = " ".join(f"-u {oracle._quote_bash(k)}" for k in unset_keys)
                    bash_base = str(rebuilt.get("bash") or "").strip()
                    rebuilt["bash"] = f"env {bash_unset} {bash_base}".strip() if bash_base else f"env {bash_unset}"

                    pwsh_parts: list[str] = []
                    for k in unset_keys:
                        safe_k = k.replace("'", "''")
                        if k.isidentifier():
                            pwsh_parts.append(f"Remove-Item Env:{k} -ErrorAction SilentlyContinue;")
                        else:
                            pwsh_parts.append(f"Remove-Item 'Env:{safe_k}' -ErrorAction SilentlyContinue;")
                    pwsh_base = str(rebuilt.get("pwsh") or "").strip()
                    rebuilt["pwsh"] = f"{' '.join(pwsh_parts)} {pwsh_base}".strip()

                    if cmd_problem is None:
                        for k in unset_keys:
                            reason = oracle._cmd_unsafe_reason(k)
                            if reason is not None:
                                cmd_problem = f"unset_env {k!r} {reason}"
                                break
                    if cmd_problem is None:
                        cmd_unset = " ".join(f'set "{k}=" &&' for k in unset_keys)
                        cmd_base = str(rebuilt.get("cmd") or "").strip()
                        rebuilt["cmd"] = f"{cmd_unset} {cmd_base}".strip()
                    else:
                        rebuilt["cmd"] = ""
                commands = rebuilt
            if cmd_problem:
                warnings.append(f"cmd.exe command omitted: {cmd_problem}")
        except Exception:
            pass

    fail_on_oom = bool(getattr(args, "fail_on_oom_risk", False))
    oom_blocked = fail_on_oom and result.verdict.upper() == "OOM_RISK"
    ok = bool(result.is_ok and not oom_blocked)

    error_msg: str | None = None
    if result.error:
        error_msg = result.error
    elif oom_blocked:
        error_msg = "config-oracle verdict is OOM_RISK (--fail-on-oom-risk set)."

    return {
        "schema_version": SCHEMA_VERSION,
        "command": "auto-fit",
        "ok": ok,
        "verdict": result.verdict,
        "oracle_exit_code": int(result.exit_code),
        "executable": exe_str,
        "bin_dir": str(bin_dir) if bin_dir is not None else None,
        "preset_config": result.preset_config,
        "launch_argv": launch_argv,
        "launch_env": launch_env,
        "unset_env": unset_keys,
        "commands": commands,
        "budget": result.budget,
        "resolved_config": result.resolved_config,
        "decisions": result.decisions,
        "warnings": warnings,
        "error": error_msg,
        "_host": host,
        "_port": port,
        "_exe_path": exe_path,
        "_bin_dir": bin_dir,
    }


def _build_launch_spec(args: argparse.Namespace, paths: LauncherPaths) -> dict[str, Any]:
    """Build `(executable, bin_dir, launch_argv, launch_env, unset_env, host, port, oracle_meta)`."""
    exe_path, bin_dir = _resolve_engine_bin(
        paths,
        server_bin=getattr(args, "server_bin", None),
        engine_dir=getattr(args, "engine_dir", None),
        required=True,
    )
    assert exe_path is not None and bin_dir is not None

    explicit_env = _parse_env_pairs(getattr(args, "env", None))
    unset_keys = _normalize_unset_keys(getattr(args, "unset_env", None))
    extra_args = [str(a) for a in (getattr(args, "extra_arg", None) or [])]
    host_arg = getattr(args, "host", None)
    port_arg = getattr(args, "port", None)
    host = str(host_arg).strip() if host_arg else "127.0.0.1"
    port = int(port_arg) if port_arg is not None else 8080

    raw_args = getattr(args, "raw_args", None)
    preset_ref = getattr(args, "preset", None)
    model_path = getattr(args, "model", None)
    model_json = getattr(args, "model_json", None)

    if raw_args is not None and str(raw_args).strip():
        argv = [str(exe_path), *_split_raw_args(str(raw_args)), *extra_args]
        launch_env, full_env = _compute_launch_env({}, explicit_env, unset_keys)
        return {
            "mode": "raw_args",
            "executable": str(exe_path),
            "bin_dir": str(bin_dir),
            "exe_path": exe_path,
            "bin_dir_path": bin_dir,
            "launch_argv": argv,
            "launch_env": launch_env,
            "full_env": full_env,
            "unset_env": unset_keys,
            "host": host,
            "port": port,
            "warnings": [],
            "oracle": None,
        }

    if preset_ref:
        pm = PresetManager(paths.presets_file)
        presets = pm.load()
        target = None
        for p in presets:
            if p.id == preset_ref or p.name == preset_ref:
                target = p
                break
        if target is None:
            raise CliAutomationError(f"Preset not found: {preset_ref!r} (in {paths.presets_file})", exit_code=2)

        cfg_dict = normalize_preset_config(target.config)
        if host_arg:
            cfg_dict["host"] = host
        else:
            host = str(cfg_dict["host"])
        if port_arg is not None:
            cfg_dict["port"] = port
        else:
            port = int(cfg_dict["port"])
        if model_path:
            cfg_dict["model_path"] = str(model_path)
        dev_override = _parse_devices_arg(getattr(args, "devices", None))
        if dev_override is not None:
            cfg_dict["selected_devices"] = dev_override
        # P2-5: only override preset fields when the user explicitly passed the flag.
        if getattr(args, "ctx", None) is not None:
            cfg_dict["context_size"] = int(args.ctx)
        if getattr(args, "slots", None) is not None:
            cfg_dict["n_parallel"] = int(args.slots)
        if getattr(args, "goal", None) is not None:
            cfg_dict["oracle_goal"] = str(args.goal).strip().lower()
        if getattr(args, "kv_quant", None) is not None:
            cfg_dict["kv_quant"] = str(args.kv_quant).strip().lower()
        if getattr(args, "kv_unified", None) is not None:
            kvu = str(args.kv_unified).strip().lower()
            if kvu in ("on", "off"):
                cfg_dict["kv_unified"] = (kvu == "on")
        if bool(getattr(args, "kv_attendance_pool", False)):
            cfg_dict["kv_attendance_pool"] = True
        target.config = cfg_dict

        launch_cfg = preset_to_launch_config(target, default_heatmap_dir=str(paths.heatmaps_dir))
        hw_facts, devices, detected = _collect_hardware_inputs(
            exe_path,
            hardware_json=getattr(args, "hardware_json", None),
            selected_devices=None,
        )
        hip_devices = list(devices or [])
        if not hip_devices and hw_facts and isinstance(hw_facts.get("gpus"), list):
            hip_devices = [
                HipDevice(
                    id=f"ROCm{int(g.get('index', i))}",
                    index=int(g.get("index", i)),
                    name=str(g.get("name") or g.get("arch") or f"GPU {i}"),
                    arch=str(g.get("arch") or ""),
                    vram_total_mib=int(g.get("vram_mib") or 0),
                    vram_free_mib=int(g.get("vram_mib") or 0),
                )
                for i, g in enumerate(hw_facts["gpus"])
                if isinstance(g, dict)
            ]
        elif not hip_devices and detected:
            hip_devices = [
                HipDevice(
                    id=f"ROCm{g.index}",
                    index=g.index,
                    name=g.name,
                    arch=g.gfx_arch or "",
                    vram_total_mib=max(1024, int(g.vram_bytes // (1024 * 1024))),
                    vram_free_mib=max(1024, int(g.vram_bytes // (1024 * 1024))),
                )
                for g in detected
            ]

        model_info = None
        mp = Path(launch_cfg.model_path) if launch_cfg.model_path else None
        if mp and mp.is_file():
            try:
                model_info = read_gguf_info(mp)
            except Exception:
                model_info = None
        mem = read_host_memory()
        ram_avail_mib = int(mem.available_bytes // (1024 * 1024)) if mem else 0
        plan = derive_launch_plan(
            launch_cfg,
            hip_devices,
            model_info,
            executable=str(exe_path),
            host_ram_available_mib=ram_avail_mib,
        )
        # P2-5: append CLI --extra-arg verbatim after derive_launch_plan so nothing is filtered out.
        final_argv = list(plan.argv)
        if extra_args:
            final_argv.extend(extra_args)
        launch_env, full_env = _compute_launch_env(plan.env, explicit_env, unset_keys)
        return {
            "mode": "preset",
            "executable": str(exe_path),
            "bin_dir": str(bin_dir),
            "exe_path": exe_path,
            "bin_dir_path": bin_dir,
            "launch_argv": final_argv,
            "launch_env": launch_env,
            "full_env": full_env,
            "unset_env": unset_keys,
            "host": host,
            "port": port,
            "warnings": list(plan.warnings),
            "oracle": None,
        }

    if model_path or model_json or bool(getattr(args, "auto_fit", False)):
        fit = _run_auto_fit_core(args, paths, require_engine=True)
        if not fit["ok"]:
            raise CliAutomationError(
                fit.get("error") or f"auto-fit failed (verdict={fit['verdict']})",
                exit_code=int(fit.get("oracle_exit_code") or 1) or 1,
                extra={"oracle": {k: v for k, v in fit.items() if not k.startswith("_")}},
            )
        launch_env, full_env = _compute_launch_env(fit["launch_env"], explicit_env, unset_keys)
        return {
            "mode": "auto_fit",
            "executable": str(exe_path),
            "bin_dir": str(bin_dir),
            "exe_path": exe_path,
            "bin_dir_path": bin_dir,
            "launch_argv": list(fit["launch_argv"]),
            "launch_env": launch_env,
            "full_env": full_env,
            "unset_env": unset_keys,
            "host": fit["_host"],
            "port": fit["_port"],
            "warnings": list(fit.get("warnings") or []),
            "oracle": {k: v for k, v in fit.items() if not k.startswith("_")},
        }

    raise CliAutomationError(
        "Provide --model / --model-json, --preset, or --raw-args to start the server.",
        exit_code=2,
    )


def _send_windows_ctrl_break(pid: int) -> bool:
    """Send CTRL_BREAK_EVENT to `pid`'s process group via an isolated helper child."""
    if os.name != "nt":
        return False
    try:
        res = subprocess.run(
            [sys.executable, "-c", _WIN_CTRL_BREAK_HELPER, str(int(pid))],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            creationflags=_CREATE_NO_WINDOW,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _terminate_pid_graceful(pid: int, timeout: float = 10.0) -> bool:
    """Gracefully terminate `pid`, falling back to force tree-kill. Returns True if exited."""
    pid_int = int(pid)
    if pid_int <= 0 or not is_pid_running(pid_int):
        return True

    max_wait = max(0.5, float(timeout))
    deadline = time.monotonic() + max_wait

    if os.name == "nt":
        # P2-1: try isolated CTRL_BREAK_EVENT first so console services run signal/atexit handlers.
        if _send_windows_ctrl_break(pid_int):
            ctrl_end = min(deadline, time.monotonic() + min(5.0, max_wait * 0.7))
            while time.monotonic() < ctrl_end:
                if not is_pid_running(pid_int):
                    return True
                time.sleep(0.08)

        # Secondary graceful attempt via taskkill without /F.
        if is_pid_running(pid_int) and time.monotonic() < deadline:
            graceful_rc = 1
            try:
                res = subprocess.run(
                    ["taskkill", "/T", "/PID", str(pid_int)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=min(4.0, max(0.5, deadline - time.monotonic())),
                    creationflags=_CREATE_NO_WINDOW,
                )
                graceful_rc = int(res.returncode)
            except (OSError, subprocess.SubprocessError):
                graceful_rc = 1

            if graceful_rc == 0:
                grace_end = min(deadline, time.monotonic() + min(2.0, max_wait * 0.3))
                while time.monotonic() < grace_end:
                    if not is_pid_running(pid_int):
                        return True
                    time.sleep(0.1)

        if is_pid_running(pid_int):
            _tree_kill_pid(pid_int)
    else:
        try:
            os.kill(pid_int, signal.SIGTERM)
        except ProcessLookupError:
            return True
        except OSError:
            pass
        grace_end = min(deadline, time.monotonic() + min(5.0, max_wait * 0.7))
        while time.monotonic() < grace_end:
            if not is_pid_running(pid_int):
                return True
            time.sleep(0.08)
        if is_pid_running(pid_int):
            try:
                os.kill(pid_int, signal.SIGKILL)
            except OSError:
                pass

    force_deadline = max(deadline, time.monotonic() + 2.0)
    while time.monotonic() < force_deadline:
        if not is_pid_running(pid_int):
            return True
        time.sleep(0.08)
    return not is_pid_running(pid_int)


def _cmd_auto_fit(args: argparse.Namespace, paths: LauncherPaths, *, as_json: bool) -> int:
    result = _run_auto_fit_core(args, paths, require_engine=False)
    payload = {k: v for k, v in result.items() if not k.startswith("_")}
    if as_json:
        _emit_json(payload)
    else:
        print(f"verdict: {payload['verdict']} (ok={payload['ok']}, oracle_exit_code={payload['oracle_exit_code']})")
        if payload.get("error"):
            print(f"error: {payload['error']}")
        print(f"argv: {' '.join(payload['launch_argv'])}")
        for w in payload.get("warnings") or []:
            print(f"warning: {w}")
    if payload["ok"]:
        return 0
    exit_code = int(payload.get("oracle_exit_code") or 1)
    return exit_code if exit_code != 0 else 1


def _cmd_server_start(args: argparse.Namespace, paths: LauncherPaths, *, as_json: bool) -> int:
    process_image = str(getattr(args, "process_image_name", None) or "llama-server.exe").strip() or "llama-server.exe"
    active_before = list_running_processes(process_image)
    if active_before and not bool(getattr(args, "allow_existing", False)):
        raise CliAutomationError(
            f"Refusing to start: {len(active_before)} existing {process_image} process(es) detected. "
            "Stop them first or pass --allow-existing.",
            exit_code=1,
            extra={
                "command": "server start",
                "process_image_name": process_image,
                "active_processes": active_before,
                "process_count": len(active_before),
            },
        )

    spec = _build_launch_spec(args, paths)
    host = str(spec["host"])
    port = int(spec["port"])
    url = _base_url(host, port)

    # P1-2: refuse to start if target port is already listening/bound by another process.
    port_busy, listening_pids = _probe_port_in_use(host, port)
    if port_busy:
        raise CliAutomationError(
            f"Port {host}:{port} is already in use"
            + (f" (listening PID(s): {listening_pids})." if listening_pids else "."),
            exit_code=1,
            extra={
                "command": "server start",
                "host": host,
                "port": port,
                "url": url,
                "port_in_use": True,
                "listening_pids": listening_pids,
            },
        )

    state_file = Path(args.state_file).expanduser().resolve() if args.state_file else _default_state_file(paths, port)
    log_file = Path(args.log_file).expanduser().resolve() if args.log_file else _default_log_file(paths, port)
    # P1-3: preflight validate output file paths before spawning a child process.
    _validate_output_file_path(state_file, "--state-file")
    _validate_output_file_path(log_file, "--log-file")
    state_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stderr": subprocess.STDOUT,
        "env": spec["full_env"],
        "cwd": spec["bin_dir"],
        "close_fds": True,
    }
    if os.name == "nt":
        # P2-1: keep a hidden console in a new process group (zero popup, survives CLI exit, receives CTRL_BREAK_EVENT).
        popen_kwargs["creationflags"] = _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW
    else:
        popen_kwargs["start_new_session"] = True

    t0 = time.monotonic()
    with log_file.open("w", encoding="utf-8", errors="replace", buffering=1) as log_fh:
        popen_kwargs["stdout"] = log_fh
        try:
            proc = subprocess.Popen(spec["launch_argv"], **popen_kwargs)
        except OSError as exc:
            raise CliAutomationError(
                f"Failed to spawn server executable {spec['executable']!r}: {exc}",
                exit_code=1,
                extra={"command": "server start", "executable": spec["executable"]},
            ) from exc

    pid = int(proc.pid)
    ready = False
    ready_ms: float | None = None
    wrote_state = False
    no_wait = bool(getattr(args, "no_wait", False))
    ready_timeout = max(0.5, float(getattr(args, "ready_timeout", 180.0)))

    try:
        if not no_wait:
            deadline = time.monotonic() + ready_timeout
            while True:
                rc = proc.poll()
                if rc is not None:
                    log_tail = _read_log_tail(log_file, tail=40)
                    diagnostics = _serialize_diagnostics(log_tail, launch_argv=spec["launch_argv"])
                    if wrote_state and state_file.is_file():
                        state_file.unlink(missing_ok=True)
                    payload = {
                        "schema_version": SCHEMA_VERSION,
                        "command": "server start",
                        "ok": False,
                        "pid": pid,
                        "exit_code": int(rc),
                        "ready": False,
                        "ready_ms": None,
                        "url": url,
                        "host": host,
                        "port": port,
                        "executable": spec["executable"],
                        "bin_dir": spec["bin_dir"],
                        "launch_argv": spec["launch_argv"],
                        "env_applied": spec["launch_env"],
                        "env_unset": spec["unset_env"],
                        "log_path": str(log_file),
                        "log_tail": log_tail,
                        "diagnostics": diagnostics,
                        "state_file": str(state_file),
                        "process_image_name": process_image,
                        "active_processes": list_running_processes(process_image),
                        "error": f"Server process exited prematurely with code {rc}.",
                    }
                    payload["process_count"] = len(payload["active_processes"])
                    if as_json:
                        _emit_json(payload)
                    else:
                        print(f"[server start] Exited prematurely (code={rc}). Log: {log_file}")
                    return 1

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    stopped_ok = _terminate_pid_graceful(pid, timeout=8.0)
                    try:
                        proc.wait(timeout=1.0)
                    except (OSError, subprocess.SubprocessError):
                        pass
                    remaining_procs = list_running_processes(process_image)
                    log_tail = _read_log_tail(log_file, tail=40)
                    diagnostics = _serialize_diagnostics(log_tail, launch_argv=spec["launch_argv"])
                    if wrote_state and state_file.is_file():
                        state_file.unlink(missing_ok=True)
                    payload = {
                        "schema_version": SCHEMA_VERSION,
                        "command": "server start",
                        "ok": False,
                        "pid": pid,
                        "ready": False,
                        "ready_ms": None,
                        "url": url,
                        "host": host,
                        "port": port,
                        "executable": spec["executable"],
                        "bin_dir": spec["bin_dir"],
                        "launch_argv": spec["launch_argv"],
                        "env_applied": spec["launch_env"],
                        "env_unset": spec["unset_env"],
                        "log_path": str(log_file),
                        "log_tail": log_tail,
                        "diagnostics": diagnostics,
                        "state_file": str(state_file),
                        "process_image_name": process_image,
                        "active_processes": remaining_procs,
                        "process_count": len(remaining_procs),
                        "shutdown": {
                            "stopped_ok": bool(stopped_ok and not is_pid_running(pid)),
                            "remaining_process_count": len(remaining_procs),
                            "remaining_processes": remaining_procs,
                        },
                        "error": f"Timed out waiting for {url}/health after {ready_timeout:.1f}s.",
                    }
                    if as_json:
                        _emit_json(payload)
                    else:
                        print(f"[server start] Timed out waiting for {url}/health. Log: {log_file}")
                    return 1

                probe = LlamaServerManager.probe_health(host, port, timeout=min(1.5, max(0.2, remaining)))
                if probe.get("ok"):
                    # P1-2: verify the responding listener actually belongs to our spawned process tree.
                    owner_ok, owner_pids = _verify_port_owner(host, port, pid)
                    if not owner_ok:
                        stopped_ok = _terminate_pid_graceful(pid, timeout=8.0)
                        try:
                            proc.wait(timeout=1.0)
                        except (OSError, subprocess.SubprocessError):
                            pass
                        remaining_procs = list_running_processes(process_image)
                        if wrote_state and state_file.is_file():
                            state_file.unlink(missing_ok=True)
                        raise CliAutomationError(
                            f"Port {host}:{port} is served by another process PID(s) {owner_pids}, not spawned PID {pid}.",
                            exit_code=1,
                            extra={
                                "command": "server start",
                                "pid": pid,
                                "listening_pids": owner_pids,
                                "url": url,
                                "log_path": str(log_file),
                                "state_file": str(state_file),
                                "shutdown": {
                                    "stopped_ok": bool(stopped_ok and not is_pid_running(pid)),
                                    "remaining_process_count": len(remaining_procs),
                                    "remaining_processes": remaining_procs,
                                },
                            },
                        )
                    ready = True
                    ready_ms = _safe_round((time.monotonic() - t0) * 1000.0, 2)
                    break
                time.sleep(min(0.25, max(0.05, deadline - time.monotonic())))

        dll_probe = (
            probe_loaded_dlls(pid, engine_dir=spec["bin_dir_path"])
            if is_pid_running(pid)
            else {
                "pid": pid,
                "probe_ok": False,
                "error": "Process is not running.",
                "total_module_count": 0,
                "engine_dir": spec["bin_dir"],
                "modules": [],
            }
        )
        active_after = list_running_processes(process_image)

        state_payload = {
            "schema_version": SCHEMA_VERSION,
            "pid": pid,
            "host": host,
            "port": port,
            "url": url,
            "executable": spec["executable"],
            "bin_dir": spec["bin_dir"],
            "launch_argv": spec["launch_argv"],
            "env_applied": spec["launch_env"],
            "env_unset": spec["unset_env"],
            "log_path": str(log_file),
            "state_file": str(state_file),
            "process_image_name": process_image,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "ready": ready,
            "ready_ms": ready_ms,
            "mode": spec["mode"],
        }
        _atomic_write_json(state_file, state_payload)
        wrote_state = True
    except CliAutomationError:
        if is_pid_running(pid):
            _terminate_pid_graceful(pid, timeout=8.0)
        try:
            proc.wait(timeout=1.0)
        except (OSError, subprocess.SubprocessError):
            pass
        raise
    except Exception as exc:
        # P1-3: never leak a newly spawned server if readiness probing or state persistence fails.
        stopped_ok = _terminate_pid_graceful(pid, timeout=8.0)
        try:
            proc.wait(timeout=1.0)
        except (OSError, subprocess.SubprocessError):
            pass
        remaining_procs = list_running_processes(process_image)
        # P1-1: only remove state_file if this invocation actually wrote it; never delete another live server's file.
        if wrote_state and state_file.is_file():
            try:
                state_file.unlink(missing_ok=True)
            except OSError:
                pass
        raise CliAutomationError(
            f"Failed during server startup after spawn ({type(exc).__name__}: {exc}); terminated PID {pid}.",
            exit_code=1,
            extra={
                "command": "server start",
                "pid": pid,
                "url": url,
                "log_path": str(log_file),
                "state_file": str(state_file),
                "shutdown": {
                    "stopped_ok": bool(stopped_ok and not is_pid_running(pid)),
                    "remaining_process_count": len(remaining_procs),
                    "remaining_processes": remaining_procs,
                },
            },
        ) from exc

    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "server start",
        "ok": True,
        "pid": pid,
        "url": url,
        "host": host,
        "port": port,
        "ready": ready,
        "ready_ms": ready_ms,
        "executable": spec["executable"],
        "bin_dir": spec["bin_dir"],
        "launch_argv": spec["launch_argv"],
        "env_applied": spec["launch_env"],
        "env_unset": spec["unset_env"],
        "warnings": spec["warnings"],
        "log_path": str(log_file),
        "state_file": str(state_file),
        "process_image_name": process_image,
        "active_processes": active_after,
        "process_count": len(active_after),
        "loaded_dlls": dll_probe.get("modules", []),
        "loaded_dlls_probe_ok": bool(dll_probe.get("probe_ok")),
        "loaded_dlls_total_count": int(dll_probe.get("total_module_count") or 0),
        "loaded_dlls_error": dll_probe.get("error"),
        "error": None,
    }
    if as_json:
        _emit_json(payload)
    else:
        print(f"[server start] PID={pid} url={url} ready={ready} log={log_file}")
    return 0


def _cmd_server_status(args: argparse.Namespace, paths: LauncherPaths, *, as_json: bool) -> int:
    port_arg = getattr(args, "port", None)
    host_arg = getattr(args, "host", None)
    state_file = (
        Path(args.state_file).expanduser().resolve()
        if args.state_file
        else _default_state_file(paths, int(port_arg if port_arg is not None else 8080))
    )

    state: dict[str, Any] = {}
    state_exists = state_file.is_file()
    if state_exists:
        try:
            state = _read_json_file(state_file)
        except CliAutomationError:
            state = {}

    host = str(host_arg or state.get("host") or "127.0.0.1").strip() or "127.0.0.1"
    port = int(port_arg if port_arg is not None else (state.get("port") or 8080))
    url = _base_url(host, port)
    pid = int(state["pid"]) if state.get("pid") is not None else None
    bin_dir_str = str(state["bin_dir"]) if state.get("bin_dir") else None
    log_path = Path(state["log_path"]) if state.get("log_path") else None
    process_image = (
        str(getattr(args, "process_image_name", None) or state.get("process_image_name") or "llama-server.exe").strip()
        or "llama-server.exe"
    )

    pid_alive = is_pid_running(pid) if pid is not None else False
    health = LlamaServerManager.probe_health(host, port, timeout=1.5)
    dll_probe: dict[str, Any]
    if pid is not None and pid_alive:
        dll_probe = probe_loaded_dlls(pid, engine_dir=Path(bin_dir_str) if bin_dir_str else None)
    else:
        dll_probe = {
            "pid": pid,
            "probe_ok": False,
            "error": "No running server PID." if not pid_alive else None,
            "total_module_count": 0,
            "modules": [],
        }

    tail_count = max(0, int(getattr(args, "tail", 40)))
    log_tail = _read_log_tail(log_path, tail=tail_count)
    diagnostics = _serialize_diagnostics(log_tail, launch_argv=state.get("launch_argv"))
    active_procs = list_running_processes(process_image)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "server status",
        "ok": True,
        "state_file": str(state_file),
        "state_exists": state_exists,
        "pid": pid,
        "pid_alive": pid_alive,
        "ready": bool(health.get("ok")),
        "health": health,
        "host": host,
        "port": port,
        "url": url,
        "executable": state.get("executable"),
        "bin_dir": bin_dir_str,
        "log_path": str(log_path) if log_path else None,
        "log_tail": log_tail,
        "diagnostics": diagnostics,
        "process_image_name": process_image,
        "active_processes": active_procs,
        "process_count": len(active_procs),
        "loaded_dlls": dll_probe.get("modules", []),
        "loaded_dlls_probe_ok": bool(dll_probe.get("probe_ok")),
        "loaded_dlls_total_count": int(dll_probe.get("total_module_count") or 0),
        "loaded_dlls_error": dll_probe.get("error"),
        "error": None,
    }
    if as_json:
        _emit_json(payload)
    else:
        print(f"[server status] url={url} pid={pid} alive={pid_alive} ready={payload['ready']} procs={len(active_procs)}")
    return 0


def _cmd_server_stop(args: argparse.Namespace, paths: LauncherPaths, *, as_json: bool) -> int:
    explicit_state_file = bool(getattr(args, "state_file", None))
    explicit_port = getattr(args, "port", None) is not None
    explicit_pid = getattr(args, "pid", None) is not None
    stop_all = bool(getattr(args, "all", False))

    # P1-1: when --pid is given alone (without --state-file/--port/--all), never read or delete default state file.
    use_state_file = explicit_state_file or explicit_port or (not explicit_pid and not stop_all)

    state_file: Path | None = None
    state: dict[str, Any] = {}
    state_exists = False
    state_pid: int | None = None

    if use_state_file:
        state_file = (
            Path(args.state_file).expanduser().resolve()
            if explicit_state_file
            else _default_state_file(paths, int(args.port if explicit_port else 8080))
        )
        state_exists = state_file.is_file()
        if state_exists:
            try:
                state = _read_json_file(state_file)
            except CliAutomationError:
                state = {}
            if state.get("pid") is not None:
                try:
                    parsed_pid = int(state["pid"])
                    if parsed_pid > 0:
                        state_pid = parsed_pid
                except (TypeError, ValueError):
                    state_pid = None

    process_image = (
        str(getattr(args, "process_image_name", None) or state.get("process_image_name") or "llama-server.exe").strip()
        or "llama-server.exe"
    )
    timeout = max(0.5, float(getattr(args, "timeout", 10.0)))

    target_pids: list[int] = []
    if explicit_pid:
        pid_val = int(args.pid)
        if pid_val > 0:
            target_pids.append(pid_val)
    if state_pid is not None and state_pid not in target_pids:
        target_pids.append(state_pid)
    if stop_all:
        for item in list_running_processes(process_image):
            p = int(item["pid"])
            if p not in target_pids:
                target_pids.append(p)

    stopped_pids: list[int] = []
    failed_pids: list[int] = []
    for pid in target_pids:
        if _terminate_pid_graceful(pid, timeout=timeout):
            stopped_pids.append(pid)
        else:
            failed_pids.append(pid)

    if stop_all:
        for item in list_running_processes(process_image):
            p = int(item["pid"])
            if _terminate_pid_graceful(p, timeout=min(5.0, timeout)):
                if p not in stopped_pids:
                    stopped_pids.append(p)
            elif p not in failed_pids:
                failed_pids.append(p)

    remaining_procs = list_running_processes(process_image)
    all_targets_dead = len(failed_pids) == 0 and all(not is_pid_running(p) for p in target_pids)
    ok = bool(all_targets_dead and (not stop_all or len(remaining_procs) == 0))

    state_removed = False
    if state_file is not None and state_exists:
        can_remove = (state_pid is None) or (state_pid in stopped_pids) or (not is_pid_running(state_pid))
        if can_remove:
            try:
                state_file.unlink(missing_ok=True)
                state_removed = True
            except OSError:
                state_removed = False

    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "server stop",
        "ok": ok,
        "state_file": str(state_file) if state_file is not None else None,
        "state_removed": state_removed,
        "stopped_pids": stopped_pids,
        "failed_pids": failed_pids,
        "process_image_name": process_image,
        "remaining_processes": remaining_procs,
        "remaining_process_count": len(remaining_procs),
        "error": None if ok else f"Failed to stop all target process(es); failed_pids={failed_pids}, remaining={len(remaining_procs)}.",
    }
    if as_json:
        _emit_json(payload)
    else:
        print(f"[server stop] stopped={stopped_pids} failed={failed_pids} remaining={len(remaining_procs)}")
    return 0 if ok else 1


def _num_stats(values: list[float | None]) -> tuple[float | None, float | None, float | None]:
    clean: list[float] = []
    for v in values:
        num = _safe_float(v)
        if num is not None:
            clean.append(num)
    if not clean:
        return None, None, None
    return _safe_round(min(clean), 2), _safe_round(statistics.median(clean), 2), _safe_round(max(clean), 2)


def _iter_sse_data_events(lines: Iterable[bytes]) -> Iterable[str]:
    """Yield complete SSE event `data` payloads per EventSource framing (multi-line `data:` joined with `\\n`)."""
    data_lines: list[str] = []
    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            if data_lines:
                yield "\n".join(data_lines)
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)
    if data_lines:
        yield "\n".join(data_lines)


def _extract_error_message(obj: dict[str, Any]) -> str | None:
    if "error" not in obj:
        return None
    err_val = obj.get("error")
    if err_val in (None, False, "", {}, []):
        return None
    if isinstance(err_val, dict):
        if err_val.get("message"):
            return str(err_val["message"])
        try:
            return json.dumps(_sanitize_json_value(err_val), ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return str(err_val)
    return str(err_val)


def _extract_token_ids(event: dict[str, Any], choice: dict[str, Any] | None = None) -> list[int | str]:
    extracted: list[int | str] = []
    for key in ("tokens", "token_ids"):
        raw = event.get(key)
        if isinstance(raw, list):
            for tok in raw:
                if isinstance(tok, bool):
                    continue
                if isinstance(tok, int):
                    extracted.append(tok)
                elif isinstance(tok, dict) and isinstance(tok.get("id"), int) and not isinstance(tok.get("id"), bool):
                    extracted.append(int(tok["id"]))
    if isinstance(choice, dict):
        logprobs = choice.get("logprobs")
        if isinstance(logprobs, dict):
            lp_content = logprobs.get("content")
            if isinstance(lp_content, list):
                for item in lp_content:
                    if not isinstance(item, dict):
                        continue
                    tok_id = item.get("id") if "id" in item else item.get("token_id")
                    if isinstance(tok_id, int) and not isinstance(tok_id, bool):
                        extracted.append(tok_id)
    return extracted


def _execute_single_request(
    *,
    slot_index: int,
    base_url: str,
    endpoint: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    stream: bool,
    request_timeout: float,
    include_text: bool,
) -> dict[str, Any]:
    path = "/v1/chat/completions" if endpoint == "chat" else "/completion"
    url = f"{base_url}{path}"
    if endpoint == "chat":
        body_obj: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "stream": bool(stream),
        }
        if stream:
            body_obj["stream_options"] = {"include_usage": True}
    else:
        body_obj = {
            "prompt": prompt,
            "n_predict": int(max_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "stream": bool(stream),
        }

    req = urllib.request.Request(
        url,
        data=json.dumps(body_obj).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"},
        method="POST",
    )
    opener = _build_no_proxy_opener()

    t0 = time.perf_counter()
    http_status: int | None = None
    ttft_ms: float | None = None
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    sse_deltas: list[dict[str, str]] = []
    token_ids: list[int | str] = []
    finish_reason: str | None = None
    timings: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    error_msg: str | None = None
    parse_errors = 0
    saw_event = False
    has_payload = False
    ok = False

    try:
        with opener.open(req, timeout=max(1.0, float(request_timeout))) as resp:
            http_status = int(getattr(resp, "status", 200))
            if stream:
                for data_str in _iter_sse_data_events(resp):
                    if not data_str.strip():
                        continue
                    if data_str.strip() == "[DONE]":
                        saw_event = True
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        parse_errors += 1
                        continue
                    if not isinstance(event, dict):
                        parse_errors += 1
                        continue
                    saw_event = True

                    # P2-2: SSE error frame must fail the request even on HTTP 200.
                    frame_err = _extract_error_message(event)
                    if frame_err:
                        error_msg = frame_err
                        break

                    if isinstance(event.get("timings"), dict) and event["timings"]:
                        timings = event["timings"]
                        has_payload = True
                    if isinstance(event.get("usage"), dict) and event["usage"]:
                        usage = event["usage"]
                        has_payload = True

                    if endpoint == "chat":
                        choices = event.get("choices") or []
                        choice = choices[0] if (choices and isinstance(choices[0], dict)) else None
                        tids = _extract_token_ids(event, choice)
                        if tids:
                            token_ids.extend(tids)
                            has_payload = True
                        if choice is not None:
                            delta = choice.get("delta") or {}
                            if isinstance(delta, dict):
                                c_txt = str(delta.get("content") or "")
                                r_txt = str(delta.get("reasoning_content") or delta.get("reasoning") or "")
                                if (c_txt or r_txt) and ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                                # P2-3: preserve BOTH content and reasoning when emitted in the same event.
                                delta_entry: dict[str, str] = {}
                                if c_txt:
                                    text_parts.append(c_txt)
                                    delta_entry["content"] = c_txt
                                if r_txt:
                                    reasoning_parts.append(r_txt)
                                    delta_entry["reasoning"] = r_txt
                                if delta_entry:
                                    sse_deltas.append(delta_entry)
                                    has_payload = True
                            fr = choice.get("finish_reason")
                            if fr is not None:
                                finish_reason = str(fr)
                                has_payload = True
                    else:
                        tids = _extract_token_ids(event)
                        if tids:
                            token_ids.extend(tids)
                            has_payload = True
                        piece = str(event.get("content") or "")
                        if piece:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            text_parts.append(piece)
                            sse_deltas.append({"content": piece})
                            has_payload = True
                        if event.get("stop_type"):
                            finish_reason = str(event["stop_type"])
                            has_payload = True
                        elif event.get("stopped_eos"):
                            finish_reason = "stop"
                            has_payload = True
                        elif event.get("stopped_limit"):
                            finish_reason = "length"
                            has_payload = True
            else:
                raw_body = resp.read().decode("utf-8", errors="replace")
                if not raw_body.strip():
                    error_msg = "Empty non-streaming HTTP response body."
                else:
                    data = json.loads(raw_body)
                    if not isinstance(data, dict):
                        parse_errors += 1
                        error_msg = "Response JSON root is not an object."
                    else:
                        saw_event = True
                        frame_err = _extract_error_message(data)
                        if frame_err:
                            error_msg = frame_err
                        if isinstance(data.get("timings"), dict) and data["timings"]:
                            timings = data["timings"]
                            has_payload = True
                        if isinstance(data.get("usage"), dict) and data["usage"]:
                            usage = data["usage"]
                            has_payload = True
                        if endpoint == "chat":
                            choices = data.get("choices")
                            if error_msg is None and (not isinstance(choices, list) or len(choices) == 0):
                                error_msg = "Invalid chat response: missing non-empty 'choices' list."
                            choice = choices[0] if (isinstance(choices, list) and choices and isinstance(choices[0], dict)) else None
                            tids = _extract_token_ids(data, choice)
                            if tids:
                                token_ids.extend(tids)
                                has_payload = True
                            if choice is not None:
                                msg = choice.get("message") or {}
                                if isinstance(msg, dict):
                                    c_txt = str(msg.get("content") or "")
                                    r_txt = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                                    delta_entry = {}
                                    if c_txt:
                                        text_parts.append(c_txt)
                                        delta_entry["content"] = c_txt
                                    if r_txt:
                                        reasoning_parts.append(r_txt)
                                        delta_entry["reasoning"] = r_txt
                                    if delta_entry:
                                        sse_deltas.append(delta_entry)
                                        has_payload = True
                                fr = choice.get("finish_reason")
                                if fr is not None:
                                    finish_reason = str(fr)
                                    has_payload = True
                        else:
                            if error_msg is None and ("content" not in data or not isinstance(data.get("content"), str)):
                                error_msg = "Invalid completion response: missing string 'content' field."
                            tids = _extract_token_ids(data)
                            if tids:
                                token_ids.extend(tids)
                                has_payload = True
                            c_txt = str(data.get("content") or "")
                            if c_txt:
                                text_parts.append(c_txt)
                                sse_deltas.append({"content": c_txt})
                                has_payload = True
                            if data.get("stop_type"):
                                finish_reason = str(data["stop_type"])
                                has_payload = True
                            elif data.get("stopped_eos"):
                                finish_reason = "stop"
                                has_payload = True
                            elif data.get("stopped_limit"):
                                finish_reason = "length"
                                has_payload = True

            if stream and error_msg is None and not has_payload:
                if parse_errors > 0:
                    error_msg = f"Failed to parse {parse_errors} SSE/JSON event(s) and received no valid output."
                elif not saw_event:
                    error_msg = "Empty response with no valid events."
                else:
                    error_msg = "Empty SSE stream without completion payload."
            elif not stream and error_msg is None and not saw_event:
                error_msg = "Empty non-streaming HTTP response body."

            ok = (200 <= http_status < 300) and (error_msg is None)
    except urllib.error.HTTPError as exc:
        http_status = int(exc.code)
        detail = ""
        try:
            detail = exc.read(1024).decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        error_msg = f"HTTP {http_status}: {detail or exc.reason}"
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    total_ms = (time.perf_counter() - t0) * 1000.0
    if not stream and ok and ttft_ms is None:
        ttft_ms = total_ms

    final_text = "".join(text_parts) if text_parts else "".join(reasoning_parts)
    text_sha256 = hashlib.sha256(final_text.encode("utf-8")).hexdigest()
    if token_ids:
        token_stream_source = "token_ids"
        token_stream_sha256 = hashlib.sha256(json.dumps(token_ids, ensure_ascii=False).encode("utf-8")).hexdigest()
    else:
        token_stream_source = "sse_deltas"
        token_stream_sha256 = hashlib.sha256(json.dumps(sse_deltas, ensure_ascii=False).encode("utf-8")).hexdigest()

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    prompt_per_second: float | None = None
    decode_tok_s: float | None = None
    timings_source = "none"

    if isinstance(timings, dict) and timings:
        prompt_tokens = _safe_int(timings.get("prompt_n"))
        completion_tokens = _safe_int(timings.get("predicted_n"))
        prompt_ms = _safe_round(timings.get("prompt_ms"), 2)
        predicted_ms = _safe_round(timings.get("predicted_ms"), 2)
        prompt_per_second = _safe_round(timings.get("prompt_per_second"), 2)
        if prompt_per_second is None and prompt_tokens is not None and prompt_ms and prompt_ms > 0:
            prompt_per_second = _safe_round(prompt_tokens / (prompt_ms / 1000.0), 2)
        decode_tok_s = _safe_round(timings.get("predicted_per_second"), 2)
        if decode_tok_s is None and completion_tokens is not None and predicted_ms and predicted_ms > 0:
            decode_tok_s = _safe_round(completion_tokens / (predicted_ms / 1000.0), 2)
        if any(x is not None for x in (prompt_tokens, completion_tokens, prompt_ms, predicted_ms, prompt_per_second, decode_tok_s)):
            timings_source = "server"

    if isinstance(usage, dict):
        if prompt_tokens is None:
            prompt_tokens = _safe_int(usage.get("prompt_tokens"))
        if completion_tokens is None:
            completion_tokens = _safe_int(usage.get("completion_tokens"))

    if timings_source == "none" and ok:
        est_tokens = completion_tokens if completion_tokens is not None else (len(token_ids) if token_ids else len(sse_deltas))
        decode_window_ms = (total_ms - ttft_ms) if (ttft_ms is not None and total_ms > ttft_ms + 0.5) else total_ms
        if est_tokens > 0 and decode_window_ms > 0:
            decode_tok_s = _safe_round(est_tokens / (decode_window_ms / 1000.0), 2)
            if decode_tok_s is not None:
                timings_source = "client_estimate"

    item: dict[str, Any] = {
        "slot_index": int(slot_index),
        "ok": ok,
        "http_status": http_status,
        "error": error_msg,
        "ttft_ms": _safe_round(ttft_ms, 2),
        "total_ms": _safe_round(total_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_ms": prompt_ms,
        "predicted_ms": predicted_ms,
        "prompt_per_second": prompt_per_second,
        "decode_tok_s": decode_tok_s,
        "timings_source": timings_source,
        "finish_reason": finish_reason,
        "text_chars": len(final_text),
        "text_sha256": text_sha256,
        "token_stream_source": token_stream_source,
        "token_stream_sha256": token_stream_sha256,
        "text_preview": final_text[:160],
    }
    if include_text:
        item["text"] = final_text
    return item


def _parse_attach_url(attach_url: str | None, attach_port: int | None) -> tuple[str, int, str]:
    if attach_url:
        raw = str(attach_url).strip()
        if "://" not in raw:
            raw = f"http://{raw}"
        parsed = urllib.parse.urlsplit(raw)
        if not parsed.hostname:
            raise CliAutomationError(f"Invalid --attach-url: {attach_url!r}", exit_code=2)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        host = parsed.hostname
        url = f"{parsed.scheme}://{_format_url_host(host)}:{port}"
        return host, int(port), url
    port = int(attach_port or 8080)
    host = "127.0.0.1"
    return host, port, _base_url(host, port)


def _resolve_prompts(args: argparse.Namespace) -> list[str]:
    prompts = [str(p) for p in (getattr(args, "prompt", None) or [])]
    prompt_file = getattr(args, "prompt_file", None)
    if prompt_file:
        pf = Path(prompt_file).expanduser()
        if not pf.is_file():
            raise CliAutomationError(f"--prompt-file not found: {pf}", exit_code=2)
        try:
            content = pf.read_text(encoding="utf-8")
        except OSError as exc:
            raise CliAutomationError(f"Failed to read --prompt-file '{pf}': {exc}", exit_code=2) from exc
        if not prompts:
            prompts.append(content)
    if not prompts:
        prompts = ["Reply with a short confirmation message."]
    return prompts


def _cmd_smoke(args: argparse.Namespace, paths: LauncherPaths, *, as_json: bool) -> int:
    concurrency = int(getattr(args, "concurrency", 1))
    if concurrency < 1:
        raise CliAutomationError("--concurrency must be >= 1.", exit_code=2)
    endpoint = str(getattr(args, "endpoint", "chat")).strip().lower()
    if endpoint not in ("chat", "completion"):
        raise CliAutomationError(f"Invalid --endpoint {endpoint!r}; expected 'chat' or 'completion'.", exit_code=2)
    stream = bool(getattr(args, "stream", True))
    max_tokens = max(1, int(getattr(args, "max_tokens", 64)))
    temperature = float(getattr(args, "temperature", 0.0))
    seed = int(getattr(args, "seed", 42))
    request_timeout = max(1.0, float(getattr(args, "request_timeout", 180.0)))
    include_text = bool(getattr(args, "include_text", False))
    prompts = _resolve_prompts(args)
    process_image = str(getattr(args, "process_image_name", None) or "llama-server.exe").strip() or "llama-server.exe"

    is_attached = bool(getattr(args, "attach_url", None) or getattr(args, "attach_port", None))
    results: list[dict[str, Any]] = []
    evidence: dict[str, Any] = {}
    error_msg: str | None = None

    if is_attached:
        host, port, base_url = _parse_attach_url(getattr(args, "attach_url", None), getattr(args, "attach_port", None))
        state_file = (
            Path(args.state_file).expanduser().resolve()
            if getattr(args, "state_file", None)
            else _default_state_file(paths, port)
        )
        state: dict[str, Any] = {}
        if state_file.is_file():
            try:
                state = _read_json_file(state_file)
            except CliAutomationError:
                state = {}

        pid = int(state["pid"]) if state.get("pid") is not None else None
        bin_dir_str = str(state["bin_dir"]) if state.get("bin_dir") else None
        log_path = Path(state["log_path"]) if state.get("log_path") else None
        health = LlamaServerManager.probe_health(host, port, timeout=2.0)
        if not health.get("ok"):
            raise CliAutomationError(
                f"Attached server is not healthy at {base_url}/health: {health.get('error') or health.get('status')}",
                exit_code=1,
                extra={"command": "smoke", "url": base_url, "health": health},
            )

        dll_probe = (
            probe_loaded_dlls(pid, engine_dir=Path(bin_dir_str) if bin_dir_str else None)
            if (pid is not None and is_pid_running(pid))
            else {"probe_ok": False, "modules": [], "error": "No tracked PID in state file."}
        )
        active_during = list_running_processes(process_image)

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [
                pool.submit(
                    _execute_single_request,
                    slot_index=i,
                    base_url=base_url,
                    endpoint=endpoint,
                    prompt=prompts[i % len(prompts)],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
                    stream=stream,
                    request_timeout=request_timeout,
                    include_text=include_text,
                )
                for i in range(concurrency)
            ]
            results = sorted((f.result() for f in futs), key=lambda r: int(r["slot_index"]))

        log_tail = _read_log_tail(log_path, tail=40)
        evidence = {
            "mode": "attached",
            "executable": state.get("executable"),
            "bin_dir": bin_dir_str,
            "pid": pid,
            "url": base_url,
            "ready_ms": state.get("ready_ms"),
            "log_path": str(log_path) if log_path else None,
            "command": state.get("launch_argv"),
            "env_applied": state.get("env_applied"),
            "env_unset": state.get("env_unset"),
            "loaded_dlls": dll_probe.get("modules", []),
            "loaded_dlls_probe_ok": bool(dll_probe.get("probe_ok")),
            "loaded_dlls_error": dll_probe.get("error"),
            "active_processes_during_run": active_during,
            "process_count_during_run": len(active_during),
            "diagnostics": _serialize_diagnostics(log_tail, launch_argv=state.get("launch_argv")),
            "shutdown": {
                "stopped_ok": True,
                "skipped": True,
                "reason": "attached",
                "remaining_process_count": len(active_during),
                "remaining_processes": active_during,
            },
        }
    else:
        active_before = list_running_processes(process_image)
        if active_before and not bool(getattr(args, "allow_existing", False)):
            raise CliAutomationError(
                f"Refusing to start managed smoke server: {len(active_before)} existing {process_image} process(es) detected. "
                "Stop them first or pass --allow-existing.",
                exit_code=1,
                extra={
                    "command": "smoke",
                    "process_image_name": process_image,
                    "active_processes": active_before,
                    "process_count": len(active_before),
                },
            )

        spec = _build_launch_spec(args, paths)
        host = str(spec["host"])
        port = int(spec["port"])
        base_url = _base_url(host, port)

        # P1-2: refuse to start managed smoke server if port is already bound.
        port_busy, listening_pids = _probe_port_in_use(host, port)
        if port_busy:
            raise CliAutomationError(
                f"Port {host}:{port} is already in use"
                + (f" (listening PID(s): {listening_pids})." if listening_pids else "."),
                exit_code=1,
                extra={
                    "command": "smoke",
                    "host": host,
                    "port": port,
                    "url": base_url,
                    "port_in_use": True,
                    "listening_pids": listening_pids,
                },
            )

        log_file = Path(args.log_file).expanduser().resolve() if args.log_file else _default_log_file(paths, port, prefix="cli-smoke")
        _validate_output_file_path(log_file, "--log-file")
        log_file.parent.mkdir(parents=True, exist_ok=True)
        ready_timeout = max(0.5, float(getattr(args, "ready_timeout", 180.0)))

        mgr = LlamaServerManager(log_capacity=4000)
        log_lock = threading.Lock()
        log_fh = log_file.open("w", encoding="utf-8", errors="replace", buffering=1)

        def _mirror_log(line: str) -> None:
            with log_lock:
                try:
                    log_fh.write(line + "\n")
                    log_fh.flush()
                except Exception:
                    pass

        mgr.add_log_listener(_mirror_log)
        pid: int | None = None
        ready_ms: float | None = None
        dll_probe: dict[str, Any] = {"probe_ok": False, "modules": [], "error": None}
        active_during: list[dict[str, Any]] = []
        remaining_procs: list[dict[str, Any]] = []
        pid_alive_after = False
        stopped_ok = False

        try:
            env_for_mgr = _build_procman_env(spec["launch_env"], spec["unset_env"])
            t0 = time.monotonic()
            st = mgr.start(
                spec["launch_argv"],
                env=env_for_mgr,
                cwd=spec["bin_dir"],
                new_process_group=True,
            )
            pid = st.pid

            deadline = time.monotonic() + ready_timeout
            ready = False
            while True:
                cur_st = mgr.status()
                if cur_st.pid is None:
                    error_msg = f"Managed server exited prematurely with code {cur_st.exit_code}."
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    error_msg = f"Timed out waiting for {base_url}/health after {ready_timeout:.1f}s."
                    break
                probe = LlamaServerManager.probe_health(host, port, timeout=min(1.5, max(0.2, remaining)))
                if probe.get("ok"):
                    owner_ok, owner_pids = _verify_port_owner(host, port, int(cur_st.pid))
                    if not owner_ok:
                        error_msg = f"Port {host}:{port} is served by another process PID(s) {owner_pids}, not spawned PID {cur_st.pid}."
                        break
                    ready = True
                    ready_ms = _safe_round((time.monotonic() - t0) * 1000.0, 2)
                    break
                time.sleep(min(0.25, max(0.05, deadline - time.monotonic())))

            if ready:
                if pid is not None and is_pid_running(pid):
                    dll_probe = probe_loaded_dlls(pid, engine_dir=spec["bin_dir_path"])
                active_during = list_running_processes(process_image)

                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futs = [
                        pool.submit(
                            _execute_single_request,
                            slot_index=i,
                            base_url=base_url,
                            endpoint=endpoint,
                            prompt=prompts[i % len(prompts)],
                            max_tokens=max_tokens,
                            temperature=temperature,
                            seed=seed,
                            stream=stream,
                            request_timeout=request_timeout,
                            include_text=include_text,
                        )
                        for i in range(concurrency)
                    ]
                    results = sorted((f.result() for f in futs), key=lambda r: int(r["slot_index"]))
        finally:
            try:
                # P2-1: send graceful CTRL_BREAK_EVENT before mgr.close() terminates the JobObject.
                if os.name == "nt" and pid is not None and is_pid_running(int(pid)):
                    if _send_windows_ctrl_break(int(pid)):
                        grace_deadline = time.monotonic() + 3.0
                        while time.monotonic() < grace_deadline:
                            if not is_pid_running(int(pid)):
                                break
                            time.sleep(0.08)
                mgr.close()
            finally:
                mgr.remove_log_listener(_mirror_log)
                with log_lock:
                    try:
                        log_fh.flush()
                        log_fh.close()
                    except OSError:
                        pass
            pid_alive_after = is_pid_running(pid) if pid is not None else False
            remaining_procs = list_running_processes(process_image)
            stopped_ok = (not pid_alive_after) and (len(remaining_procs) == 0)

        log_lines = mgr.get_logs(tail=400)
        evidence = {
            "mode": "managed",
            "executable": spec["executable"],
            "bin_dir": spec["bin_dir"],
            "pid": pid,
            "url": base_url,
            "ready_ms": ready_ms,
            "log_path": str(log_file),
            "command": spec["launch_argv"],
            "env_applied": spec["launch_env"],
            "env_unset": spec["unset_env"],
            "loaded_dlls": dll_probe.get("modules", []),
            "loaded_dlls_probe_ok": bool(dll_probe.get("probe_ok")),
            "loaded_dlls_error": dll_probe.get("error"),
            "active_processes_during_run": active_during,
            "process_count_during_run": len(active_during),
            "diagnostics": _serialize_diagnostics(log_lines, launch_argv=spec["launch_argv"]),
            "shutdown": {
                "stopped_ok": stopped_ok,
                "remaining_process_count": len(remaining_procs),
                "remaining_processes": remaining_procs,
            },
        }

    ok_reqs = [r for r in results if r.get("ok")]
    succeeded = len(ok_reqs)
    failed = len(results) - succeeded
    all_requests_ok = (len(results) == concurrency and succeeded == concurrency and failed == 0)

    ttft_vals = [_safe_float(r.get("ttft_ms")) for r in ok_reqs]
    prompt_ms_vals = [_safe_float(r.get("prompt_ms")) for r in ok_reqs]
    decode_vals_raw = [_safe_float(r.get("decode_tok_s")) for r in ok_reqs]
    decode_vals = [v for v in decode_vals_raw if v is not None]

    ttft_min, ttft_med, ttft_max = _num_stats(ttft_vals)
    _pm_min, pm_med, _pm_max = _num_stats(prompt_ms_vals)
    dec_min, dec_med, dec_max = _num_stats(decode_vals_raw)
    dec_agg = _safe_round(sum(decode_vals), 2) if decode_vals else None
    all_sha_identical = (len({r["text_sha256"] for r in ok_reqs}) == 1) if succeeded >= 1 else False

    summary = {
        "concurrency": concurrency,
        "succeeded": succeeded,
        "failed": failed,
        "all_requests_ok": all_requests_ok,
        "ttft_ms_min": ttft_min,
        "ttft_ms_median": ttft_med,
        "ttft_ms_max": ttft_max,
        "prompt_ms_median": pm_med,
        "decode_tok_s_min": dec_min,
        "decode_tok_s_median": dec_med,
        "decode_tok_s_max": dec_max,
        "decode_tok_s_aggregate": dec_agg,
        "all_text_sha256_identical": all_sha_identical,
    }

    shutdown_ok = bool((evidence.get("shutdown") or {}).get("stopped_ok", True))
    ok = bool(error_msg is None and all_requests_ok and shutdown_ok)
    if error_msg is None and not all_requests_ok:
        error_msg = f"{failed}/{concurrency} smoke request(s) failed."
    elif error_msg is None and not shutdown_ok:
        error_msg = "Managed server failed clean 0-residue shutdown verification."

    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "smoke",
        "ok": ok,
        "requests": results,
        "summary": summary,
        "evidence": evidence,
        "error": error_msg,
    }
    if as_json:
        _emit_json(payload)
    else:
        print(
            f"[smoke] mode={evidence.get('mode')} ok={ok} succeeded={succeeded}/{concurrency} "
            f"ttft_med={ttft_med}ms decode_agg={dec_agg} tok/s shutdown_ok={shutdown_ok}"
        )
    return 0 if ok else 1


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", dest="data_dir", type=str, default=argparse.SUPPRESS, help="Override mutable data directory.")
    parser.add_argument("--json", dest="json", action="store_true", default=argparse.SUPPRESS, help="Emit structured JSON output to stdout.")


def _add_derive_flags(
    parser: argparse.ArgumentParser,
    *,
    port_default: int | None = 8080,
    host_default: str | None = "127.0.0.1",
    preserve_defaults_for_preset: bool = False,
) -> None:
    parser.add_argument("--model", type=str, default=None, help="Path to primary GGUF model file.")
    parser.add_argument("--model-json", type=str, default=None, help="Path to pre-probed config-probe model JSON.")
    parser.add_argument("--engine-dir", type=str, default=None, help="Directory containing llama-server.exe.")
    parser.add_argument("--server-bin", type=str, default=None, help="Explicit path to llama-server executable.")
    parser.add_argument("--devices", type=str, default=None, help="Comma-separated GPU indices (e.g. 0,1).")
    parser.add_argument(
        "--ctx",
        type=int,
        default=None if preserve_defaults_for_preset else 32768,
        help="Context size per slot (default: 32768; keeps preset value when omitted with --preset).",
    )
    parser.add_argument(
        "--slots",
        type=int,
        default=None if preserve_defaults_for_preset else 1,
        help="Parallel slots -np (default: 1; keeps preset value when omitted with --preset).",
    )
    parser.add_argument(
        "--goal",
        choices=("balanced", "throughput", "low-mem", "latency"),
        default=None if preserve_defaults_for_preset else "balanced",
        help="Oracle optimization goal.",
    )
    parser.add_argument(
        "--kv-quant",
        type=str,
        default=None if preserve_defaults_for_preset else "auto",
        help="KV cache quantization (default: auto).",
    )
    parser.add_argument(
        "--kv-unified",
        choices=("auto", "on", "off"),
        default=None if preserve_defaults_for_preset else "auto",
        help="Unified KV cache mode.",
    )
    parser.add_argument("--mmproj", type=str, default=None, help="Optional mmproj vision projector GGUF path.")
    parser.add_argument("--mtp", type=str, default=None, help="Optional MTP draft GGUF path.")
    parser.add_argument("--dflash2", type=str, default=None, help="Optional DFlash2 draft GGUF path.")
    parser.add_argument("--heatmap-dir", type=str, default=None, help="Optional MoE heatmap directory.")
    parser.add_argument("--kv-attendance-pool", action="store_true", help="Enable sparse KV attendance host paging.")
    parser.add_argument("--host", type=str, default=host_default, help="Server bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=port_default, help="Server bind port (default: 8080).")
    parser.add_argument("--hardware-json", type=str, default=None, help="Path to pre-probed hardware JSON (offline mode).")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VAL", help="Override environment variable (repeatable).")
    parser.add_argument("--unset-env", action="append", default=[], metavar="KEY", help="Remove environment variable (repeatable, case-insensitive on Windows).")
    parser.add_argument("--extra-arg", action="append", default=[], metavar="ARG", help="Append extra server argv token (repeatable; use --extra-arg=-flag).")


def register_automation_subparsers(subparsers: Any) -> None:
    """Attach `auto-fit`, `server`, and `smoke` subcommands to the root argparse parser."""
    p_fit = subparsers.add_parser(
        "auto-fit",
        help="Pure-CPU configuration recommendation via config-oracle (zero VRAM allocation).",
    )
    _add_derive_flags(p_fit)
    p_fit.add_argument("--fail-on-oom-risk", action="store_true", help="Exit non-zero if oracle verdict is OOM_RISK.")
    _add_common_flags(p_fit)

    p_server = subparsers.add_parser(
        "server",
        help="Manage detached background llama-server instances.",
    )
    _add_common_flags(p_server)
    srv_sub = p_server.add_subparsers(dest="server_action", required=True)

    p_start = srv_sub.add_parser("start", help="Start a detached llama-server and wait for /health.")
    _add_derive_flags(p_start, port_default=None, host_default=None, preserve_defaults_for_preset=True)
    p_start.add_argument("--auto-fit", action="store_true", help="Derive launch flags via config-oracle.")
    p_start.add_argument("--preset", type=str, default=None, help="Launch preset ID or exact name from presets.json.")
    p_start.add_argument("--raw-args", type=str, default=None, help="Raw argument string passed directly to the server executable.")
    p_start.add_argument("--ready-timeout", type=float, default=180.0, help="Seconds to wait for /health HTTP 200.")
    p_start.add_argument("--no-wait", action="store_true", help="Return immediately after spawn without waiting for /health.")
    p_start.add_argument("--log-file", type=str, default=None, help="Override server log file path.")
    p_start.add_argument("--state-file", type=str, default=None, help="Override runtime state JSON file path.")
    p_start.add_argument("--allow-existing", action="store_true", help="Allow starting even if matching server processes already exist.")
    p_start.add_argument("--process-image-name", type=str, default="llama-server.exe", help="Image name tracked for conflict detection.")
    _add_common_flags(p_start)

    p_status = srv_sub.add_parser("status", help="Inspect server liveness, /health, loaded DLLs, logs, and diagnostics.")
    p_status.add_argument("--state-file", type=str, default=None, help="Runtime state JSON file path.")
    p_status.add_argument("--host", type=str, default=None, help="Override host for /health probe.")
    p_status.add_argument("--port", type=int, default=None, help="Override port / default state file port.")
    p_status.add_argument("--tail", type=int, default=40, help="Number of trailing log lines to return.")
    p_status.add_argument("--process-image-name", type=str, default=None, help="Image name tracked for process listing.")
    _add_common_flags(p_status)

    p_stop = srv_sub.add_parser("stop", help="Stop a tracked server PID (or all matching stray processes) and remove state file.")
    p_stop.add_argument("--state-file", type=str, default=None, help="Runtime state JSON file path.")
    p_stop.add_argument("--port", type=int, default=None, help="Port identifying default state file.")
    p_stop.add_argument("--pid", type=int, default=None, help="Explicit PID to terminate.")
    p_stop.add_argument("--all", action="store_true", help="Stop all matching server processes by image name.")
    p_stop.add_argument("--timeout", type=float, default=10.0, help="Graceful shutdown timeout in seconds.")
    p_stop.add_argument("--process-image-name", type=str, default=None, help="Image name tracked for --all and residual checks.")
    _add_common_flags(p_stop)

    p_smoke = subparsers.add_parser(
        "smoke",
        help="Run concurrent inference smoke test with evidence collection and clean shutdown.",
    )
    _add_derive_flags(p_smoke, port_default=None, host_default=None, preserve_defaults_for_preset=True)
    p_smoke.add_argument("--auto-fit", action="store_true", help="Derive launch flags via config-oracle in managed mode.")
    p_smoke.add_argument("--preset", type=str, default=None, help="Launch preset ID or exact name in managed mode.")
    p_smoke.add_argument("--raw-args", type=str, default=None, help="Raw argument string in managed mode.")
    p_smoke.add_argument("--ready-timeout", type=float, default=180.0, help="Seconds to wait for /health in managed mode.")
    p_smoke.add_argument("--log-file", type=str, default=None, help="Override persistent server log file path.")
    p_smoke.add_argument("--state-file", type=str, default=None, help="Override state file path used for evidence in attached mode.")
    p_smoke.add_argument("--allow-existing", action="store_true", help="Allow managed launch even if matching processes exist.")
    p_smoke.add_argument("--process-image-name", type=str, default="llama-server.exe", help="Image name tracked for conflicts and residual checks.")
    p_smoke.add_argument("--attach-url", type=str, default=None, help="Attach to an already running server URL (never stopped).")
    p_smoke.add_argument("--attach-port", type=int, default=None, help="Attach to http://127.0.0.1:<port> (never stopped).")
    p_smoke.add_argument("--concurrency", type=int, default=1, help="Number of concurrent inference requests (default: 1).")
    p_smoke.add_argument("--endpoint", choices=("chat", "completion"), default="chat", help="Endpoint to test (default: chat).")
    p_smoke.add_argument("--prompt", action="append", default=[], help="Prompt text (repeatable; cycles across slots).")
    p_smoke.add_argument("--prompt-file", type=str, default=None, help="Read prompt text from a UTF-8 file.")
    p_smoke.add_argument("--max-tokens", type=int, default=64, help="Maximum tokens to generate per request.")
    p_smoke.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    p_smoke.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42).")
    p_smoke.add_argument("--request-timeout", type=float, default=180.0, help="Per-request HTTP timeout in seconds.")
    stream_group = p_smoke.add_mutually_exclusive_group()
    stream_group.add_argument("--stream", dest="stream", action="store_true", default=True, help="Use SSE streaming (default).")
    stream_group.add_argument("--no-stream", dest="stream", action="store_false", help="Disable SSE streaming.")
    p_smoke.add_argument("--include-text", action="store_true", help="Include full generated text in each request entry.")
    _add_common_flags(p_smoke)


def dispatch_automation_command(args: argparse.Namespace, paths: LauncherPaths, *, as_json: bool) -> int:
    """Dispatch parsed automation subcommand with strict JSON error encapsulation."""
    cmd = str(getattr(args, "command", "") or "")
    label = cmd
    if cmd == "server":
        label = f"server {getattr(args, 'server_action', '')}".strip()

    try:
        if cmd == "auto-fit":
            return _cmd_auto_fit(args, paths, as_json=as_json)
        if cmd == "server":
            action = str(getattr(args, "server_action", "") or "")
            if action == "start":
                return _cmd_server_start(args, paths, as_json=as_json)
            if action == "status":
                return _cmd_server_status(args, paths, as_json=as_json)
            if action == "stop":
                return _cmd_server_stop(args, paths, as_json=as_json)
            raise CliAutomationError(f"Unknown server action: {action!r}", exit_code=2)
        if cmd == "smoke":
            return _cmd_smoke(args, paths, as_json=as_json)
        raise CliAutomationError(f"Unknown automation command: {cmd!r}", exit_code=2)
    except CliAutomationError as exc:
        if as_json:
            payload: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "command": label,
                "ok": False,
                "error": exc.message,
            }
            payload.update(exc.extra)
            _emit_json(payload)
        else:
            print(f"[{label}] ERROR: {exc.message}")
        return exc.exit_code if exc.exit_code != 0 else 1
    except Exception as exc:
        if as_json:
            _emit_json(
                {
                    "schema_version": SCHEMA_VERSION,
                    "command": label,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        else:
            print(f"[{label}] UNEXPECTED ERROR: {type(exc).__name__}: {exc}")
        return 1


__all__ = [
    "CliAutomationError",
    "SCHEMA_VERSION",
    "dispatch_automation_command",
    "register_automation_subparsers",
]
