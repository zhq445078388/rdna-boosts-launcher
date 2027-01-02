"""CLI entrypoint for RDNA-Boosts Launcher."""
from __future__ import annotations

import argparse
import contextvars
import json
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

from .builder.toolchain import detect_toolchain
from .cli_automation import (
    SCHEMA_VERSION,
    dispatch_automation_command,
    register_automation_subparsers,
)
from .core.procman import LlamaServerManager
from .core.settings import LauncherSettings, load_settings, save_settings
from .derive.rdna_derive import derive_launch_plan
from .derive.types import LaunchConfig
from .hardware.devices import HipDevice
from .hardware.hw_info import collect_host_info
from .hardware.pe_probe import pe_imports
from .hardware.sensors import read_telemetry
from .models.gguf import read_gguf_info
from .paths import LauncherPaths, resolve_paths
from .version import APP_ID, APP_NAME, APP_VERSION


def _build_synthetic_gguf_v3(path: Path) -> None:
    """Create a tiny valid GGUF v3 header file in memory/disk for CPU self-tests."""
    def _s(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    def _kv_str(k: str, v: str) -> bytes:
        return _s(k) + struct.pack("<I", 8) + _s(v)

    def _kv_u32(k: str, v: int) -> bytes:
        return _s(k) + struct.pack("<II", 4, int(v))

    entries = [
        _kv_str("general.architecture", "qwen3moe"),
        _kv_str("general.name", "Selftest-MoE"),
        _kv_u32("general.file_type", 15),  # Q4_K_M
        _kv_u32("qwen3moe.block_count", 32),
        _kv_u32("qwen3moe.context_length", 65536),
        _kv_u32("qwen3moe.embedding_length", 4096),
        _kv_u32("qwen3moe.attention.head_count", 32),
        _kv_u32("qwen3moe.attention.head_count_kv", 4),
        _kv_u32("qwen3moe.expert_count", 128),
        _kv_u32("qwen3moe.expert_used_count", 8),
        _kv_u32("qwen3moe.nextn_predict_layers", 1),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries)
    path.write_bytes(header)


def run_selftest(paths: LauncherPaths) -> tuple[bool, dict[str, Any]]:
    """Run comprehensive pure-CPU self-checks with ZERO GPU allocation."""
    checks: dict[str, dict[str, Any]] = {}

    # 1. Paths
    try:
        paths.ensure_dirs()
        ok = all(d.is_dir() for d in (paths.config_dir, paths.logs_dir, paths.builds_dir))
        checks["paths"] = {"ok": ok, "data_dir": str(paths.data_dir)}
    except Exception as exc:
        checks["paths"] = {"ok": False, "error": str(exc)}

    # 2. Settings round-trip (inside temp dir to avoid mutating real user settings)
    try:
        with tempfile.TemporaryDirectory(prefix="rdna_selftest_") as tmp:
            cfg_path = Path(tmp) / "settings.json"
            orig = LauncherSettings(language="en", theme="dark", server_port=8091, proxy_enabled=False)
            save_settings(cfg_path, orig)
            loaded = load_settings(cfg_path)
            ok = (
                loaded.language == "en"
                and loaded.server_port == 8091
                and loaded.proxy_enabled is False
                and loaded.effective_proxy() == ""
            )
            checks["settings_roundtrip"] = {"ok": ok}
    except Exception as exc:
        checks["settings_roundtrip"] = {"ok": False, "error": str(exc)}

    # 3. Synthetic GGUF v3 header parse + derive engine sanity
    try:
        with tempfile.TemporaryDirectory(prefix="rdna_selftest_gguf_") as tmp:
            gp = Path(tmp) / "selftest-Q4_K_M.gguf"
            _build_synthetic_gguf_v3(gp)
            info = read_gguf_info(gp)
            info.total_size_bytes = 40 * 1024 * 1024 * 1024  # 40 GiB simulated MoE
            devices = [
                HipDevice(id="ROCm0", index=0, name="Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=31000),
            ]
            cfg = LaunchConfig(
                model_path=str(gp),
                preset="single_gpu_spill",
                context_size=32768,
                kv_quant="q8_0",
                use_mtp=True,
                mtp_adaptive=True,
                mtp_draft_path=str(Path(tmp) / "mtp.gguf"),
                moe_heatmap_mode="load",
                moe_heatmap_dir=tmp,
                moe_expert_seed="lazy",
            )
            plan = derive_launch_plan(cfg, devices, info, host_ram_available_mib=65536)
            ok = (
                info.is_moe
                and info.nextn_predict_layers == 1
                and "-cmoe" in plan.argv
                and "-lme" in plan.argv
                and "--host-experts" not in plan.argv
                and "draft-mtp-adaptive" in plan.argv
                and plan.env.get("MOE_EXPERT_HEATMAP") == "load"
                and plan.env.get("MOE_EXPERT_HEATMAP_DIR") == tmp
                and plan.env.get("MOE_EXPERT_SEED") == "lazy"
                and plan.budget.fit_mode == "moe_spill"
                and plan.budget.recommended_lme_gib is not None
            )
            checks["gguf_and_derive"] = {"ok": ok, "fit_mode": plan.budget.fit_mode, "argv_len": len(plan.argv)}
    except Exception as exc:
        checks["gguf_and_derive"] = {"ok": False, "error": str(exc)}

    # 4. Read-only D3DKMTQueryStatistics & host memory probe (zero VRAM alloc)
    try:
        snap = read_telemetry()
        mem_ok = snap.host_memory is not None and snap.host_memory.total_bytes > 0
        checks["telemetry_d3dkmt"] = {
            "ok": True if snap.ok else mem_ok,
            "d3dkmt_ok": snap.ok,
            "adapter_count": len(snap.adapters),
            "elapsed_ms": snap.elapsed_ms,
            "host_ram_total_bytes": snap.host_memory.total_bytes if snap.host_memory else 0,
            "error": snap.error,
        }
    except Exception as exc:
        checks["telemetry_d3dkmt"] = {"ok": False, "error": str(exc)}

    # 5. Static PE import probe on current Python executable (never executes target)
    try:
        pe = pe_imports(sys.executable)
        ok = pe["error"] is None and len(pe["dlls"]) > 0
        checks["pe_probe"] = {
            "ok": ok,
            "machine": pe["machine"],
            "is_pe64": pe["is_pe64"],
            "dll_count": len(pe["dlls"]),
            "error": pe["error"],
        }
    except Exception as exc:
        checks["pe_probe"] = {"ok": False, "error": str(exc)}

    all_ok = all(bool(item.get("ok")) for item in checks.values())
    return all_ok, {
        "app": APP_NAME,
        "app_id": APP_ID,
        "version": APP_VERSION,
        "ok": all_ok,
        "checks": checks,
    }


def _preferred_rocm_python(settings: LauncherSettings) -> str | None:
    if isinstance(settings.last_run_config, dict):
        val = str(settings.last_run_config.get("preferred_rocm_python") or "").strip()
        if val:
            return val
    return None


def _print_info(paths: LauncherPaths) -> int:
    settings = load_settings(paths.settings_file)
    preferred = _preferred_rocm_python(settings)
    host = collect_host_info(probe_paths=[paths.data_dir, paths.repo_root])
    try:
        tc = detect_toolchain(preferred_rocm_python=preferred, data_dir=paths.data_dir)
        toolchain_summary: dict[str, Any] = {
            "ready": tc.ready,
            "rocm_python": tc.rocm_python,
            "cmake": tc.cmake,
            "ninja": tc.ninja,
            "git": tc.git,
            "mt_exe": tc.mt_exe,
            "rc_exe": tc.rc_exe,
            "missing_items": [item.name for item in tc.items if item.status == "missing"],
        }
    except Exception as exc:
        toolchain_summary = {"ready": False, "error": str(exc)}
    payload = {
        "app": APP_NAME,
        "app_id": APP_ID,
        "version": APP_VERSION,
        "paths": paths.to_dict(),
        "settings": settings.to_dict(),
        "host": host.to_dict(),
        "toolchain": toolchain_summary,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _check_toolchain(paths: LauncherPaths | None = None) -> int:
    resolved = paths if paths is not None else resolve_paths()
    settings = load_settings(resolved.settings_file)
    preferred = _preferred_rocm_python(settings)
    report = detect_toolchain(preferred_rocm_python=preferred, data_dir=resolved.data_dir)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _stop_server() -> int:
    mgr = LlamaServerManager()
    strays = mgr.find_stray_servers()
    if not strays:
        print("[rdna-launcher] No running llama-server.exe found.")
        return 0
    killed = mgr.terminate_strays()
    print(f"[rdna-launcher] Terminated {killed}/{len(strays)} llama-server.exe process(es).")
    return 0 if killed == len(strays) else 1


def _try_launch_gui(paths: LauncherPaths) -> int:
    try:
        from .gui.app import run_gui  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            f"[{APP_NAME} v{APP_VERSION}] Native GUI module is not installed yet ({exc}). "
            "Use --selftest, --info, --check-toolchain, or --stop-server in core mode."
        )
        return 0
    return int(run_gui(paths) or 0)


_JSON_ERROR_MODE: contextvars.ContextVar[bool] = contextvars.ContextVar("rdna_cli_json_error_mode", default=False)


class _JsonAwareArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that emits structured JSON errors to stdout when `--json` is active."""

    def error(self, message: str) -> None:  # type: ignore[override]
        if _JSON_ERROR_MODE.get():
            print(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "command": None,
                        "ok": False,
                        "error": message,
                    },
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
            raise SystemExit(2)
        super().error(message)


def _argv_requests_json(argv: list[str] | None) -> bool:
    tokens = sys.argv[1:] if argv is None else list(argv)
    for tok in tokens:
        if tok == "--":
            break
        if tok == "--json":
            return True
    return False


def build_parser() -> argparse.ArgumentParser:
    parser = _JsonAwareArgumentParser(
        prog="rdna-launcher",
        description=f"{APP_NAME} v{APP_VERSION} — RDNA-Boosts ROCm/HIP llama.cpp launcher",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Override mutable data directory.")
    parser.add_argument("--json", action="store_true", default=False, help="Emit structured JSON output for automation subcommands.")
    parser.add_argument("--selftest", action="store_true", help="Run pure-CPU self-checks and exit.")
    parser.add_argument("--info", action="store_true", help="Print resolved paths, settings, and host info as JSON.")
    parser.add_argument("--check-toolchain", action="store_true", help="Probe Windows ROCm/HIP build toolchain and print JSON.")
    parser.add_argument("--stop-server", action="store_true", help="Stop any stray llama-server.exe processes.")
    parser.add_argument("--cli", action="store_true", help="Force CLI mode without launching GUI.")
    parser.add_argument("--console", action="store_true", help="Keep console attached when invoked via start.bat.")
    subparsers = parser.add_subparsers(dest="command", required=False)
    register_automation_subparsers(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    want_json = _argv_requests_json(argv)
    token = _JSON_ERROR_MODE.set(want_json)
    try:
        args = parser.parse_args(argv)
    finally:
        _JSON_ERROR_MODE.reset(token)
    paths = resolve_paths(cli_data_dir=getattr(args, "data_dir", None))
    as_json = bool(getattr(args, "json", False))

    if getattr(args, "command", None):
        return dispatch_automation_command(args, paths, as_json=as_json)

    if args.selftest:
        ok, report = run_selftest(paths)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    if args.info:
        return _print_info(paths)

    if args.check_toolchain:
        return _check_toolchain(paths)

    if args.stop_server:
        return _stop_server()

    if args.cli:
        return _print_info(paths)

    return _try_launch_gui(paths)


if __name__ == "__main__":
    raise SystemExit(main())
