"""Pure-stdlib adapter bridging RDNA-Boosts Launcher and vendored config-probe / config-oracle."""
from __future__ import annotations

import copy
import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..hardware.devices import HipDevice
from ..hardware.gpu_detect import DetectedAmdGpu, is_uma_gpu
from ..hardware.sensors import read_host_memory
from ..models.gguf import GgufInfo
from ..models.library import ModelEntry

ORACLE_SCRIPTS_DIR = Path(__file__).resolve().parent / "oracle_scripts"
_VALID_GOALS = frozenset({"balanced", "throughput", "low-mem", "latency"})
_VALID_KV_QUANTS = frozenset({
    "auto", "f16", "fp16", "q8_0", "k8v8", "k8v4",
    "q4_0", "k4v4", "bf16", "q5_1", "iq4_nl", "f8_e4m3",
})
_LAUNCHER_KV_QUANTS = frozenset({
    "fp16", "k8v8", "k8v4", "k4v4", "f16", "q8_0",
    "q4_0", "q5_1", "bf16", "iq4_nl", "f8_e4m3",
})
_KV_TO_LAUNCHER: dict[str, str] = {
    "f16": "fp16",
    "fp16": "fp16",
    "q8_0": "k8v8",
    "k8v8": "k8v8",
    "k8v4": "k8v4",
    "q4_0": "k4v4",
    "k4v4": "k4v4",
    "bf16": "bf16",
    "q5_1": "q5_1",
    "iq4_nl": "iq4_nl",
    "f8_e4m3": "f8_e4m3",
}


class _NoCacheLoader(importlib.machinery.SourceFileLoader):
    """Load extensionless scripts without writing .pyc cache files."""

    def set_data(self, path: str, data: bytes, *, _mode: int = 0o666) -> None:  # type: ignore[override]
        return None


_PROBE_MODULE: Any = None
_ORACLE_MODULE: Any = None
_CPU_CACHE: dict[str, Any] | None = None
_MODEL_FACTS_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def oracle_scripts_dir() -> Path:
    """Return directory containing vendored ``config-probe`` and ``config-oracle``."""
    return ORACLE_SCRIPTS_DIR


def _load_script(script_name: str, module_name: str) -> Any:
    path = ORACLE_SCRIPTS_DIR / script_name
    if not path.is_file():
        raise FileNotFoundError(f"Bundled oracle script not found: {path}")
    loader = _NoCacheLoader(module_name, str(path))
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None:
        raise ImportError(f"Could not create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def load_probe_module() -> Any:
    """Lazily load and cache the vendored ``config-probe`` module."""
    global _PROBE_MODULE
    if _PROBE_MODULE is None:
        _PROBE_MODULE = _load_script("config-probe", "rdna_config_probe_mod")
    return _PROBE_MODULE


def load_oracle_module() -> Any:
    """Lazily load and cache the vendored ``config-oracle`` module."""
    global _ORACLE_MODULE
    if _ORACLE_MODULE is None:
        _ORACLE_MODULE = _load_script("config-oracle", "rdna_config_oracle_mod")
    return _ORACLE_MODULE


def clear_oracle_caches() -> None:
    """Clear in-memory CPU and GGUF model facts caches (useful for tests)."""
    global _CPU_CACHE
    _CPU_CACHE = None
    _MODEL_FACTS_CACHE.clear()


def _detect_cpu_cached() -> dict[str, Any]:
    global _CPU_CACHE
    if _CPU_CACHE is not None:
        return dict(_CPU_CACHE)
    probe = load_probe_module()
    try:
        if os.name == "nt":
            cpu = probe._detect_windows_cpu()
        else:
            cpu = probe._detect_linux_cpu()
    except Exception:
        logical = max(1, int(os.cpu_count() or 1))
        cpu = {"physical_cores": logical, "logical_threads": logical, "isa": "scalar"}
    phys = max(1, int(cpu.get("physical_cores") or os.cpu_count() or 1))
    threads = max(phys, int(cpu.get("logical_threads") or phys))
    isa = str(cpu.get("isa") or "scalar").strip().lower()
    if isa not in ("avx512", "avx2_fma", "avx2", "scalar"):
        isa = "scalar"
    _CPU_CACHE = {"physical_cores": phys, "logical_threads": threads, "isa": isa}
    return dict(_CPU_CACHE)


def _read_ram_mib(
    *,
    host_ram_total_mib: int = 0,
    host_ram_available_mib: int = 0,
) -> dict[str, int]:
    total = max(0, int(host_ram_total_mib or 0))
    avail = max(0, int(host_ram_available_mib or 0))
    if total <= 0 or avail <= 0:
        mem = read_host_memory()
        if mem is not None:
            if total <= 0 and mem.total_bytes > 0:
                total = int(mem.total_bytes // (1024 * 1024))
            if avail <= 0 and mem.available_bytes > 0:
                avail = int(mem.available_bytes // (1024 * 1024))
    if total <= 0 or avail <= 0:
        probe = load_probe_module()
        try:
            probed = probe._detect_windows_ram() if os.name == "nt" else probe._detect_linux_ram()
            if total <= 0:
                total = max(0, int(probed.get("total_mib") or 0))
            if avail <= 0 and probed.get("available_mib") is not None:
                avail = max(0, int(probed.get("available_mib") or 0))
        except Exception:
            pass
    if total <= 0 and avail > 0:
        total = avail
    if total > 0 and avail > total:
        total = avail
    return {"total_mib": total, "available_mib": min(avail, total) if total > 0 else avail}


def _map_arch(name: str, explicit_arch: str = "", device_id: int = 0) -> tuple[str, bool]:
    probe = load_probe_module()
    apu_archs = set(getattr(probe, "_RDNA_APU_ARCHS", ("gfx1151",)))
    arch = str(explicit_arch or "").strip().lower()
    if arch.startswith("gfx"):
        return arch, (arch in apu_archs)
    mapped, is_uma = probe._map_rdna_name(name or "")
    if mapped:
        return mapped, bool(is_uma or mapped in apu_archs)
    if device_id:
        did = int(device_id) & 0xFFFF
        disc_map = getattr(probe, "_WINDOWS_DISCRETE_DEVICE_IDS", {})
        if did in disc_map:
            return str(disc_map[did]), False
        id_map = getattr(probe, "_WINDOWS_APU_DEVICE_IDS", {})
        if did in id_map:
            return str(id_map[did]), True
    return "", False


def _filter_gpu_entries(
    items: list[dict[str, Any]],
    selected_indices: list[int] | None,
) -> list[dict[str, Any]]:
    if not selected_indices:
        return items
    wanted: list[int] = []
    seen: set[int] = set()
    for raw in selected_indices:
        try:
            idx = int(raw)
        except (TypeError, ValueError):
            continue
        if idx >= 0 and idx not in seen:
            seen.add(idx)
            wanted.append(idx)
    if not wanted:
        return items
    by_idx = {int(g["index"]): g for g in items}
    chosen = [by_idx[i] for i in wanted if i in by_idx]
    return chosen if chosen else items


def build_oracle_hardware_facts(
    *,
    devices: list[HipDevice] | None = None,
    detected_gpus: list[DetectedAmdGpu] | None = None,
    selected_devices: list[int] | None = None,
    host_ram_available_mib: int = 0,
    host_ram_total_mib: int = 0,
    os_name: str | None = None,
    cpu_cores: int | None = None,
    cpu_threads: int | None = None,
    cpu_isa: str | None = None,
) -> dict[str, Any]:
    """Convert Launcher GPU/RAM facts + cached CPU probe into schema v1 ``hardware`` JSON."""
    if os_name:
        target_os = str(os_name).strip().lower()
    else:
        target_os = "windows" if os.name == "nt" else "linux"

    cpu = _detect_cpu_cached()
    if cpu_cores is not None and int(cpu_cores) > 0:
        cpu["physical_cores"] = int(cpu_cores)
    if cpu_threads is not None and int(cpu_threads) > 0:
        cpu["logical_threads"] = max(int(cpu_threads), int(cpu["physical_cores"]))
    elif int(cpu["logical_threads"]) < int(cpu["physical_cores"]):
        cpu["logical_threads"] = int(cpu["physical_cores"])
    if cpu_isa is not None:
        isa_norm = str(cpu_isa).strip().lower()
        if isa_norm in ("avx512", "avx2_fma", "avx2", "scalar"):
            cpu["isa"] = isa_norm

    ram = _read_ram_mib(
        host_ram_total_mib=host_ram_total_mib,
        host_ram_available_mib=host_ram_available_mib,
    )

    gpus: list[dict[str, Any]] = []
    if devices:
        for dev in sorted(devices, key=lambda d: int(d.index)):
            arch, uma = _map_arch(dev.name, dev.arch)
            vram_mib = max(0, int(dev.vram_total_mib or 0))
            if not arch:
                uma = bool(uma or is_uma_gpu("", dev.name, vram_mib * 1024 * 1024))
            gpus.append({
                "index": int(dev.index),
                "arch": arch,
                "vram_mib": vram_mib,
                "uma": uma,
                "name": str(dev.name or arch),
            })
    elif detected_gpus:
        for g in sorted(detected_gpus, key=lambda d: int(d.index)):
            dev_id = int(getattr(g, "device_id", 0) or 0)
            vram_bytes = max(0, int(g.vram_bytes or 0))
            arch, uma = _map_arch(g.name, g.gfx_arch or "", device_id=dev_id)
            if not arch:
                uma = bool(uma or getattr(g, "is_uma", False) or is_uma_gpu("", g.name, vram_bytes))
            vram_mib = max(0, int(vram_bytes // (1024 * 1024)))
            gpus.append({
                "index": int(g.index),
                "arch": arch,
                "vram_mib": vram_mib,
                "uma": uma,
                "name": str(g.name or arch),
            })

    gpus = _filter_gpu_entries(gpus, selected_devices)
    return {
        "os": target_os,
        "cpu": cpu,
        "ram": ram,
        "gpus": gpus,
    }


def _stat_file_mib(path_str: str) -> float | None:
    if not path_str:
        return None
    try:
        p = Path(path_str)
        if p.is_file():
            return round(p.stat().st_size / (1024.0 * 1024.0), 4)
    except OSError:
        return None
    return None


def _synthesize_model_facts(
    model: ModelEntry | None,
    info: GgufInfo | None,
    model_path: str,
) -> dict[str, Any]:
    path_str = model_path or (str(model.primary_path) if model is not None else "")
    if not path_str and info is not None:
        path_str = str(info.path)
    shards = [str(s) for s in model.shards] if (model is not None and model.shards) else ([path_str] if path_str else [])
    primary = shards[0] if shards else path_str
    name = (info.name if (info and info.name) else (model.display_name if model else Path(primary).name)) or primary

    if info is None:
        return {
            "path": primary,
            "input_path": path_str or primary,
            "name": name,
            "shards": shards,
            "shard_count": max(1, len(shards)),
            "architecture": "",
            "is_moe": False,
            "block_count": 0,
            "embedding_length": 0,
            "head_count": 0,
            "head_count_kv": 0,
            "key_length": 0,
            "value_length": 0,
            "dense_and_emb_bytes": 0,
            "expert_bytes": 0,
            "ple_bytes": 0,
            "per_layer_expert_bytes": {},
            "routed_quant_bytes": {},
            "dominant_routed_quant": None,
        }

    arch = str(info.architecture or "").strip()
    block_count = max(0, int(info.block_count or 0))
    embedding_length = max(0, int(info.embedding_length or 0))
    head_count = max(0, int(info.head_count or 0))
    hkv_list = list(info.head_count_kv_per_layer) if info.head_count_kv_per_layer else None
    head_count_kv = int(info.head_count_kv or (max(hkv_list) if hkv_list else head_count) or 0)
    default_dim = (embedding_length // head_count) if (embedding_length > 0 and head_count > 0) else 128
    key_length = max(0, int(info.key_length or default_dim))
    value_length = max(0, int(info.value_length or key_length))

    is_moe = bool(info.is_moe or (info.expert_count and int(info.expert_count) > 0) or int(info.expert_bytes or 0) > 0)
    dense_b = max(0, int(info.dense_and_emb_bytes or 0))
    expert_b = max(0, int(info.expert_bytes or 0))
    ple_b = max(0, int(info.ple_bytes or 0))
    if dense_b == 0 and expert_b == 0 and ple_b == 0:
        fallback_total = max(
            0,
            int(model.total_size_bytes if model is not None else (info.total_size_bytes or 0)),
        )
        if is_moe:
            dense_b = int(round(fallback_total * 0.25))
            expert_b = max(0, fallback_total - dense_b)
        else:
            dense_b = fallback_total

    quant_hint = str(
        (info.quant_label if (info.quant_label and info.quant_label.upper() != "UNKNOWN") else "")
        or (model.quant_label if (model and model.quant_label and model.quant_label.upper() != "UNKNOWN") else "")
    ).strip().upper()
    dom_quant: str | None = None
    routed_quant_bytes: dict[str, int] = {}
    if is_moe and expert_b > 0 and quant_hint:
        # Normalize common composite names (e.g. Q4_K_M -> Q4_K, GSQ-RCO-IQ3_S -> IQ3_S)
        for token in ("IQ3_S", "IQ2_S", "Q4_K", "Q6_K", "Q8_0", "IQ4_NL", "IQ4_XS", "Q5_K", "Q3_K", "Q2_K"):
            if token in quant_hint:
                dom_quant = token
                break
        if dom_quant is None:
            dom_quant = quant_hint
        routed_quant_bytes[dom_quant] = expert_b

    sw_pat = list(info.sliding_window_pattern) if info.sliding_window_pattern else None
    compress = list(info.compress_ratios) if info.compress_ratios else None
    ssm_group_count = int(getattr(info, "ssm_group_count", 0) or 0)

    return {
        "path": primary,
        "input_path": path_str or primary,
        "name": name,
        "shards": shards,
        "shard_count": max(1, int(info.shard_count or len(shards))),
        "gguf_version": int(info.version or 3) if int(info.version or 0) in (2, 3) else 3,
        "architecture": arch,
        "is_moe": is_moe,
        "block_count": block_count,
        "embedding_length": embedding_length,
        "head_count": head_count,
        "head_count_kv": head_count_kv,
        "head_count_kv_per_layer": hkv_list,
        "key_length": key_length,
        "value_length": value_length,
        "sliding_window": max(0, int(info.sliding_window or 0)),
        "sliding_window_pattern": sw_pat,
        "full_attention_interval": max(0, int(info.full_attention_interval or 0)),
        "expert_count": max(0, int(info.expert_count or 0)),
        "expert_used_count": max(0, int(info.expert_used_count or 0)),
        "ssm_inner_size": max(0, int(info.ssm_inner_size or 0)),
        "ssm_state_size": max(0, int(info.ssm_state_size or 0)),
        "ssm_conv_kernel": max(0, int(info.ssm_conv_kernel or 0)),
        "ssm_group_count": max(0, ssm_group_count),
        "nextn_predict_layers": max(0, int(info.nextn_predict_layers or 0)),
        "compress_ratios": compress,
        "indexer_top_k": max(0, int(info.indexer_top_k or 0)),
        "tensor_count": max(0, int(info.tensor_count or 0)),
        "ple_bytes": ple_b,
        "expert_bytes": expert_b,
        "dense_and_emb_bytes": dense_b,
        "total_bytes": dense_b + expert_b + ple_b,
        "per_layer_expert_bytes": {},
        "routed_quant_bytes": routed_quant_bytes,
        "dominant_routed_quant": dom_quant,
    }


_SHARD_NAME_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _collect_shard_paths(primary_path: Path, model: ModelEntry | None = None) -> list[Path]:
    if model is not None and model.shards:
        return [Path(s) for s in model.shards]
    m = _SHARD_NAME_RE.match(primary_path.name)
    if m:
        prefix, _idx_s, total_s = m.group(1), m.group(2), m.group(3)
        total = int(total_s)
        if 1 <= total <= 256:
            return [primary_path.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    return [primary_path]


def _model_cache_key(primary_path: Path, model: ModelEntry | None = None) -> tuple[Any, ...] | None:
    shard_paths = _collect_shard_paths(primary_path, model=model)
    entries: list[tuple[str, int, int]] = []
    for sp in shard_paths:
        try:
            resolved = str(sp.resolve())
            st = sp.stat()
        except OSError:
            return None
        entries.append((resolved, int(st.st_size), int(st.st_mtime_ns)))
    return tuple(sorted(entries))


def build_oracle_model_facts(
    model: ModelEntry | None = None,
    model_info: GgufInfo | None = None,
    *,
    model_path: str | None = None,
    use_probe_file: bool = True,
) -> dict[str, Any] | None:
    """Build schema v1 ``model`` facts, using cached ``config-probe.parse_gguf_model`` on real GGUFs."""
    info = model_info if model_info is not None else (model.info if model is not None else None)
    path_str = str(
        model_path
        or (str(model.primary_path) if model is not None else "")
        or (str(info.path) if info is not None else "")
    ).strip()

    if model is None and info is None and not path_str:
        return None

    if use_probe_file and path_str:
        p = Path(path_str)
        if p.is_file():
            cache_key = _model_cache_key(p, model=model)
            if cache_key is not None and cache_key in _MODEL_FACTS_CACHE:
                cached = copy.deepcopy(_MODEL_FACTS_CACHE[cache_key])
                cached["input_path"] = str(p)
                return cached
            probe = load_probe_module()
            try:
                probed = probe.parse_gguf_model(str(p))
            except Exception:
                probed = None
            if isinstance(probed, dict):
                if cache_key is not None:
                    _MODEL_FACTS_CACHE[cache_key] = copy.deepcopy(probed)
                out = copy.deepcopy(probed)
                out["input_path"] = str(p)
                return out

    return _synthesize_model_facts(model, info, path_str)


def map_oracle_kv_quant(code: str | None) -> str:
    """Map an oracle KV quant token to a Launcher-supported ``KvQuant`` code."""
    raw = str(code or "k8v4").strip().lower()
    if raw in _KV_TO_LAUNCHER:
        return _KV_TO_LAUNCHER[raw]
    if raw in _LAUNCHER_KV_QUANTS:
        return raw
    return "k8v4"


@dataclass
class OracleResult:
    """Normalized output of a ``config-oracle`` recommendation run."""

    verdict: str
    exit_code: int
    report: dict[str, Any] = field(default_factory=dict)
    preset_config: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    argv: list[str] = field(default_factory=list)
    commands: dict[str, str] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)
    resolved_config: dict[str, Any] = field(default_factory=dict)
    decisions: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str = ""
    excluded_gpu_indices: list[int] = field(default_factory=list)

    @property
    def is_ok(self) -> bool:
        return self.verdict != "UNKNOWN" and self.exit_code == 0

    @property
    def active_gpu_count(self) -> int:
        val = self.resolved_config.get("active_gpu_count")
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        return len(self.preset_config.get("selected_devices") or [])

    @property
    def excluded_gpus(self) -> list[dict[str, Any]]:
        raw = self.resolved_config.get("excluded_gpus")
        if not isinstance(raw, list):
            return []
        return [dict(g) for g in raw if isinstance(g, dict)]


def _unknown_result(error: str, exit_code: int = 3) -> OracleResult:
    return OracleResult(
        verdict="UNKNOWN",
        exit_code=exit_code,
        report={
            "schema_version": 1,
            "tool": "config-oracle",
            "verdict": "UNKNOWN",
            "exit_code": exit_code,
            "hardware": None,
            "model": None,
            "request": None,
            "budget": None,
            "resolved_config": None,
            "env": {},
            "argv": [],
            "commands": {"bash": "", "pwsh": "", "cmd": ""},
            "decisions": [],
            "warnings": [error],
        },
        warnings=[error],
        error=error,
    )


def _map_report_to_preset_config(
    report: dict[str, Any],
    *,
    selected_devices: list[int],
    goal: str,
    mmproj_path: str,
    use_mmproj: bool,
    mtp_path: str,
    use_mtp: bool,
    dflash2_path: str,
    use_dflash2: bool,
    default_heatmap_dir: str,
    host: str,
    port: int,
    kv_attendance_pool: bool,
) -> dict[str, Any]:
    rc = dict(report.get("resolved_config") or {})
    budget = dict(report.get("budget") or {})
    env = dict(report.get("env") or {})
    argv = list(report.get("argv") or [])

    fit_mode = str(budget.get("fit_mode") or "full_vram")
    moe_mode = str(rc.get("moe_offload_mode") or "none").lower()
    if moe_mode not in ("auto", "cmoe", "ncmoe", "none"):
        moe_mode = "none"

    n_devs = len(selected_devices)
    if fit_mode == "full_vram":
        preset_hint = "full_vram_fast"
    elif fit_mode == "moe_spill":
        preset_hint = "dual_gpu_moe" if n_devs >= 2 else "single_gpu_spill"
    else:
        preset_hint = "rdna_auto"

    lme_mode = str(rc.get("lme_mode") or "off").lower()
    if lme_mode not in ("auto", "mirror", "manual", "off"):
        lme_mode = "off"
    raw_lme = rc.get("lme_gib")
    lme_gib = int(raw_lme) if (raw_lme is not None and int(raw_lme) > 0) else 16

    hm_env = str(env.pop("MOE_EXPERT_HEATMAP", "") or "").strip().lower()
    if hm_env == "load":
        hm_mode = "load"
    elif hm_env == "1":
        hm_mode = "on"
    elif hm_env == "0":
        hm_mode = "off"
    else:
        hm_mode = "on" if moe_mode in ("cmoe", "ncmoe") else "off"

    hm_dir = str(env.pop("MOE_EXPERT_HEATMAP_DIR", "") or "").strip()
    if not hm_dir and hm_mode != "off" and default_heatmap_dir:
        hm_dir = default_heatmap_dir

    extra_args: list[str] = []
    if "-ctxcp" in argv:
        idx = argv.index("-ctxcp")
        if idx + 1 < len(argv):
            extra_args += ["-ctxcp", str(argv[idx + 1])]
    env_ci = {str(k).strip().upper(): str(v).strip() for k, v in env.items()}
    managed_multislot_keys: list[str] = []
    if extra_args == ["-ctxcp", "0"]:
        managed_multislot_keys.append("-ctxcp")
    if env_ci.get("LLAMA_SERVER_PREFILL_DUTY") == "0":
        managed_multislot_keys.append("LLAMA_SERVER_PREFILL_DUTY")
    if env_ci.get("LLAMA_SERVER_PREFILL_SRTF") == "1":
        managed_multislot_keys.append("LLAMA_SERVER_PREFILL_SRTF")

    raw_ts = rc.get("tensor_split")
    ts_str = str(raw_ts).strip() if raw_ts else ""
    raw_cache = rc.get("moe_cache_mib")
    moe_cache_mib = int(raw_cache) if (raw_cache is not None and int(raw_cache) > 0) else None
    raw_ncmoe = rc.get("n_cpu_moe")
    n_cpu_moe = int(raw_ncmoe) if (raw_ncmoe is not None and int(raw_ncmoe) > 0) else 0
    raw_threads = rc.get("threads")
    threads = int(raw_threads) if (raw_threads is not None and int(raw_threads) > 0) else 0
    raw_lazy = str(rc.get("lazy_mode") or "").strip().lower()
    lazy_mode = raw_lazy if raw_lazy in ("on", "off") else ""

    eff_dflash2 = bool(use_dflash2 and dflash2_path)
    eff_mtp = bool(use_mtp and not eff_dflash2)
    eff_mmproj = bool(use_mmproj and mmproj_path)
    mm_host_weights = bool(eff_mmproj and rc.get("mmproj_host_weights", "--mmproj-host-weights" in argv))

    spec_type_token = str(rc.get("draft_type") or "").strip().lower()
    if "--spec-type" in argv:
        st_idx = argv.index("--spec-type")
        if st_idx + 1 < len(argv):
            spec_type_token = str(argv[st_idx + 1]).strip().lower()
    if spec_type_token == "draft-mtp-adaptive":
        mtp_adaptive = True
    elif spec_type_token == "draft-mtp":
        mtp_adaptive = False
    else:
        mtp_adaptive = not (eff_mtp and bool(mtp_path))

    return {
        "model_path": str(rc.get("model_path") or ""),
        "preset": preset_hint,
        "selected_devices": list(selected_devices) or [0],
        "split_mode": str(rc.get("split_mode") or "none"),
        "tensor_split": ts_str,
        "moe_offload_mode": moe_mode,
        "lme_mode": lme_mode,
        "lme_gib": lme_gib,
        "moe_heatmap_mode": hm_mode,
        "moe_heatmap_dir": hm_dir,
        "moe_expert_seed": "auto",
        "n_cpu_moe": n_cpu_moe,
        "moe_cache_mib": moe_cache_mib,
        "batch_size": int(rc.get("batch_size") or 2048),
        "ubatch_size": int(rc.get("ubatch_size") or 512),
        "threads": threads,
        "lazy_mode": lazy_mode,
        "oracle_goal": goal,
        "oracle_managed_multislot_keys": managed_multislot_keys,
        "use_mtp": eff_mtp,
        "mtp_adaptive": mtp_adaptive,
        "mtp_draft_path": mtp_path if eff_mtp else "",
        "use_dflash2": eff_dflash2,
        "dflash2_draft_path": dflash2_path if eff_dflash2 else "",
        "dflash2_n_max": 0,
        "auto_dflash2": eff_dflash2,
        "use_mmproj": eff_mmproj,
        "mmproj_path": mmproj_path if eff_mmproj else "",
        "mmproj_host_weights": mm_host_weights,
        "auto_mtp": bool(eff_mtp and mtp_path),
        "context_size": int(rc.get("context_size") or 32768),
        "kv_quant": map_oracle_kv_quant(rc.get("kv_quant")),
        "flash_attn": bool(rc.get("flash_attn", True)),
        "n_parallel": max(1, int(rc.get("n_parallel") or 1)),
        "kv_unified": bool(rc.get("kv_unified", False)),
        "kv_attendance_pool": bool(kv_attendance_pool),
        "kv_window": "",
        "host": str(host or "127.0.0.1").strip() or "127.0.0.1",
        "port": max(1, min(65535, int(port or 8080))),
        "extra_args": extra_args,
        "extra_env": {str(k): str(v) for k, v in env.items()},
    }


def run_config_oracle(
    *,
    model: ModelEntry | None = None,
    model_info: GgufInfo | None = None,
    model_path: str | None = None,
    devices: list[HipDevice] | None = None,
    detected_gpus: list[DetectedAmdGpu] | None = None,
    selected_devices: list[int] | None = None,
    host_ram_available_mib: int = 0,
    host_ram_total_mib: int = 0,
    os_name: str | None = None,
    cpu_cores: int | None = None,
    cpu_threads: int | None = None,
    cpu_isa: str | None = None,
    ctx: int = 32768,
    slots: int = 1,
    goal: str = "balanced",
    kv_quant: str = "auto",
    kv_unified: str | bool = "auto",
    use_mmproj: bool = False,
    mmproj_path: str = "",
    mmproj_mib: float | None = None,
    use_mtp: bool = False,
    mtp_path: str = "",
    mtp_mib: float | None = None,
    use_dflash2: bool = False,
    dflash2_path: str = "",
    dflash2_mib: float | None = None,
    heatmap_dir: str = "",
    host: str = "127.0.0.1",
    port: int = 8080,
    executable: str = "llama-server.exe",
    hardware_facts: dict[str, Any] | None = None,
    model_facts: dict[str, Any] | None = None,
    use_probe_file: bool = True,
    kv_attendance_pool: bool = False,
) -> OracleResult:
    """Run vendored ``config-oracle`` in-process using Launcher facts and return an ``OracleResult``."""
    try:
        oracle = load_oracle_module()
    except Exception as exc:
        return _unknown_result(f"Failed to load config-oracle: {exc}", exit_code=2)

    goal_norm = str(goal or "balanced").strip().lower()
    if goal_norm not in _VALID_GOALS:
        goal_norm = "balanced"

    kv_req = str(kv_quant or "auto").strip().lower()
    if kv_req not in _VALID_KV_QUANTS:
        kv_req = "auto"

    if isinstance(kv_unified, bool):
        kvu_req = "on" if kv_unified else "off"
    else:
        raw_kvu = str(kv_unified or "auto").strip().lower()
        kvu_req = raw_kvu if raw_kvu in ("auto", "on", "off") else "auto"

    try:
        if hardware_facts is not None:
            hw_raw = copy.deepcopy(hardware_facts)
            if selected_devices and isinstance(hw_raw, dict) and isinstance(hw_raw.get("gpus"), list):
                hw_raw["gpus"] = _filter_gpu_entries(list(hw_raw["gpus"]), selected_devices)
        else:
            hw_raw = build_oracle_hardware_facts(
                devices=devices,
                detected_gpus=detected_gpus,
                selected_devices=selected_devices,
                host_ram_available_mib=host_ram_available_mib,
                host_ram_total_mib=host_ram_total_mib,
                os_name=os_name,
                cpu_cores=cpu_cores,
                cpu_threads=cpu_threads,
                cpu_isa=cpu_isa,
            )
        mod_raw = (
            copy.deepcopy(model_facts)
            if model_facts is not None
            else build_oracle_model_facts(
                model=model,
                model_info=model_info,
                model_path=model_path,
                use_probe_file=use_probe_file,
            )
        )
    except Exception as exc:
        return _unknown_result(f"Failed to collect oracle facts: {exc}", exit_code=3)
    if mod_raw is None:
        return _unknown_result("No model selected for config-oracle recommendation.", exit_code=3)

    eff_mm_path = str(mmproj_path or (str(model.mmproj_path) if (use_mmproj and model and model.mmproj_path) else "")).strip()
    eff_df2_path = str(dflash2_path or (str(model.dflash2_draft_path) if (use_dflash2 and model and getattr(model, "dflash2_draft_path", None)) else "")).strip()
    eff_mtp_path = str(mtp_path or (str(model.mtp_draft_path) if (use_mtp and model and model.mtp_draft_path) else "")).strip()

    if use_dflash2 and eff_df2_path:
        req_df2: str | None = eff_df2_path
        req_mtp: str | None = None
    elif use_mtp and eff_mtp_path:
        req_df2 = None
        req_mtp = eff_mtp_path
    else:
        req_df2 = None
        req_mtp = None
    req_mm: str | None = eff_mm_path if (use_mmproj and eff_mm_path) else None

    eff_mm_mib = mmproj_mib if mmproj_mib is not None else (_stat_file_mib(req_mm) if req_mm else None)
    eff_mtp_mib = mtp_mib if mtp_mib is not None else (_stat_file_mib(req_mtp) if req_mtp else None)
    eff_df2_mib = dflash2_mib if dflash2_mib is not None else (_stat_file_mib(req_df2) if req_df2 else None)

    try:
        hw_norm, mod_norm = oracle.validate_facts(hw_raw, mod_raw)
        request = {
            "ctx": max(512, int(ctx)),
            "slots": max(1, int(slots)),
            "kv_quant": kv_req,
            "kv_unified": kvu_req,
            "goal": goal_norm,
            "target": "server",
            "shell": "pwsh" if os.name == "nt" else "bash",
            "bin": executable or "llama-server.exe",
            "mmproj": req_mm,
            "mmproj_mib": eff_mm_mib,
            "mtp": req_mtp,
            "mtp_mib": eff_mtp_mib,
            "dflash2": req_df2,
            "dflash2_mib": eff_df2_mib,
            "heatmap_dir": heatmap_dir or None,
            "host": str(host or "127.0.0.1"),
            "port": max(1, min(65535, int(port or 8080))),
        }
        report = oracle.recommend_config(mod_norm, hw_norm, request)
        inv_errors = oracle.verify_invariants(report)
        if inv_errors:
            return _unknown_result("; ".join(inv_errors), exit_code=1)
    except Exception as exc:
        ename = exc.__class__.__name__
        if ename == "OracleUnknownError":
            return _unknown_result(str(exc), exit_code=3)
        if ename == "OracleUsageError":
            return _unknown_result(str(exc), exit_code=2)
        if ename == "OracleInvariantError":
            return _unknown_result(str(exc), exit_code=1)
        return _unknown_result(f"config-oracle error: {exc}", exit_code=2)

    all_hw_gpus = list(hw_norm.get("gpus", []))
    if hasattr(oracle, "_active_gpus"):
        active_hw_gpus, oracle_excluded_gpus = oracle._active_gpus(all_hw_gpus)
    else:
        active_hw_gpus, oracle_excluded_gpus = all_hw_gpus, []
    chosen_devs = sorted({int(g["index"]) for g in active_hw_gpus})
    excluded_indices = sorted({int(g["index"]) for g in oracle_excluded_gpus if "index" in g})

    preset_cfg = _map_report_to_preset_config(
        report,
        selected_devices=chosen_devs,
        goal=goal_norm,
        mmproj_path=req_mm or "",
        use_mmproj=bool(req_mm),
        mtp_path=eff_mtp_path,
        use_mtp=bool(use_mtp and not req_df2),
        dflash2_path=req_df2 or "",
        use_dflash2=bool(req_df2),
        default_heatmap_dir=heatmap_dir,
        host=host,
        port=port,
        kv_attendance_pool=kv_attendance_pool,
    )
    return OracleResult(
        verdict=str(report.get("verdict") or "UNKNOWN"),
        exit_code=int(report.get("exit_code") or 0),
        report=report,
        preset_config=preset_cfg,
        env=dict(report.get("env") or {}),
        argv=list(report.get("argv") or []),
        commands=dict(report.get("commands") or {}),
        budget=dict(report.get("budget") or {}),
        resolved_config=dict(report.get("resolved_config") or {}),
        decisions=list(report.get("decisions") or []),
        warnings=list(report.get("warnings") or []),
        excluded_gpu_indices=excluded_indices,
    )


def run_config_oracle_subprocess(
    hardware_facts: dict[str, Any],
    model_facts: dict[str, Any],
    *,
    ctx: int = 32768,
    slots: int = 1,
    goal: str = "balanced",
    kv_quant: str = "auto",
    kv_unified: str = "auto",
    mmproj: str | None = None,
    mmproj_mib: float | None = None,
    mtp: str | None = None,
    mtp_mib: float | None = None,
    dflash2: str | None = None,
    dflash2_mib: float | None = None,
    heatmap_dir: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    executable: str | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any], str]:
    """Execute vendored ``config-oracle`` via ``--hw-json`` + ``--model-json`` + ``--json``."""
    script = ORACLE_SCRIPTS_DIR / "config-oracle"
    with tempfile.TemporaryDirectory(prefix="rdna-oracle-") as tmpdir:
        hw_path = Path(tmpdir) / "hw.json"
        mod_path = Path(tmpdir) / "model.json"
        hw_path.write_text(json.dumps(hardware_facts), encoding="utf-8")
        mod_path.write_text(json.dumps(model_facts), encoding="utf-8")
        cmd = [
            sys.executable, "-B", str(script),
            "--hw-json", str(hw_path),
            "--model-json", str(mod_path),
            "--ctx", str(int(ctx)),
            "--slots", str(int(slots)),
            "--goal", str(goal),
            "--kv-quant", str(kv_quant),
            "--kv-unified", str(kv_unified),
            "--host", str(host),
            "--port", str(int(port)),
            "--json",
        ]
        if executable:
            cmd += ["--bin", str(executable)]
        if mmproj:
            cmd += ["--mmproj", str(mmproj)]
        if mmproj_mib is not None:
            cmd += ["--mmproj-mib", str(float(mmproj_mib))]
        if mtp:
            cmd += ["--mtp", str(mtp)]
        if mtp_mib is not None:
            cmd += ["--mtp-mib", str(float(mtp_mib))]
        if dflash2:
            cmd += ["--dflash2", str(dflash2)]
        if dflash2_mib is not None:
            cmd += ["--dflash2-mib", str(float(dflash2_mib))]
        if heatmap_dir:
            cmd += ["--heatmap-dir", str(heatmap_dir)]
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            check=False,
        )
        payload: dict[str, Any] = {}
        if proc.stdout.strip():
            try:
                payload = json.loads(proc.stdout)
            except json.JSONDecodeError:
                payload = {}
        return int(proc.returncode), payload, proc.stderr


__all__ = [
    "ORACLE_SCRIPTS_DIR",
    "OracleResult",
    "build_oracle_hardware_facts",
    "build_oracle_model_facts",
    "clear_oracle_caches",
    "load_oracle_module",
    "load_probe_module",
    "map_oracle_kv_quant",
    "oracle_scripts_dir",
    "run_config_oracle",
    "run_config_oracle_subprocess",
]
