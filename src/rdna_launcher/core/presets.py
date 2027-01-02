"""Persistent launch presets manager and summary formatter (pure stdlib)."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..derive.budget import (
    validate_dflash2_draft_path,
    validate_mmproj_path_if_present,
    validate_mtp_draft_path,
)
from ..derive.calibration import normalize_kv_tier_code
from ..derive.resolve import apply_preset, normalize_devices
from ..derive.types import LaunchConfig
from ..hardware.devices import HipDevice
from ..hardware.gpu_detect import DetectedAmdGpu
from ..models.library import ModelEntry

logger = logging.getLogger(__name__)

VALID_PRESET_IDS = frozenset({"rdna_auto", "dual_gpu_moe", "single_gpu_spill", "full_vram_fast"})
VALID_SPLIT_MODES = frozenset({"none", "layer", "tensor"})
VALID_MOE_MODES = frozenset({"auto", "cmoe", "ncmoe", "none"})
VALID_LME_MODES = frozenset({"auto", "mirror", "manual", "off"})
VALID_HEATMAP_MODES = frozenset({"off", "on", "load"})
VALID_SEEDS = frozenset({"auto", "lazy", "eager", ""})
VALID_LAZY_MODES = frozenset({"", "on", "off"})
VALID_ORACLE_GOALS = frozenset({"balanced", "throughput", "low-mem", "latency"})
VALID_ORACLE_MANAGED_MULTISLOT_KEYS: tuple[str, ...] = (
    "-ctxcp",
    "LLAMA_SERVER_PREFILL_DUTY",
    "LLAMA_SERVER_PREFILL_SRTF",
)
VALID_KV_QUANTS = frozenset({
    "fp16",
    "k8v8",
    "k8v4",
    "k4v4",
    "f16",
    "q8_0",
    "q4_0",
    "q5_1",
    "bf16",
    "iq4_nl",
    "f8_e4m3",
})
_MAX_KV_WINDOW = 2147483647
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$", re.ASCII)


def _safe_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("0", "false", "no", "off", ""):
            return False
        if low in ("1", "true", "yes", "on"):
            return True
        return default
    return bool(val)


def default_preset_config(
    *,
    model_path: str = "",
    host: str = "127.0.0.1",
    port: int = 8080,
) -> dict[str, Any]:
    return {
        "model_path": str(model_path or "").strip(),
        "preset": "rdna_auto",
        "selected_devices": [0],
        "split_mode": "none",
        "tensor_split": "",
        "moe_offload_mode": "auto",
        "lme_mode": "auto",
        "lme_gib": 16,
        "moe_heatmap_mode": "on",
        "moe_heatmap_dir": "",
        "moe_expert_seed": "auto",
        "n_cpu_moe": 0,
        "moe_cache_mib": None,
        "batch_size": 2048,
        "ubatch_size": 512,
        "threads": 0,
        "lazy_mode": "",
        "oracle_goal": "balanced",
        "oracle_managed_multislot_keys": [],
        "use_mtp": False,
        "mtp_adaptive": True,
        "mtp_draft_path": "",
        "mtp_vocab_limit": 0,
        "mtp_vocab_balanced": True,
        "mtp_vocab_fallback": True,
        "use_dflash2": False,
        "dflash2_draft_path": "",
        "dflash2_n_max": 0,
        "auto_dflash2": False,
        "use_mmproj": False,
        "mmproj_path": "",
        "mmproj_host_weights": False,
        "auto_mtp": False,
        "context_size": 32768,
        "kv_quant": "k8v4",
        "flash_attn": True,
        "n_parallel": 1,
        "kv_unified": False,
        "kv_attendance_pool": False,
        "kv_window": "",
        "host": str(host or "127.0.0.1").strip() or "127.0.0.1",
        "port": int(port) if 1 <= int(port) <= 65535 else 8080,
        "extra_args": [],
        "extra_env": {},
    }


def normalize_preset_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    base = default_preset_config()
    if not isinstance(raw, dict):
        return base

    def _safe_int(val: Any, default: int, lo: int, hi: int) -> int:
        if isinstance(val, bool) or val is None:
            return default
        if isinstance(val, float) and not math.isfinite(val):
            return default
        try:
            f = float(val) if isinstance(val, str) and ("e" in val.lower() or "." in val) else None
            if f is not None and not math.isfinite(f):
                return default
            n = int(f) if f is not None else int(val)
        except (TypeError, ValueError, OverflowError):
            return default
        return max(lo, min(hi, n))

    base["model_path"] = str(raw.get("model_path") or "").strip()
    pid = str(raw.get("preset") or "rdna_auto").strip()
    base["preset"] = pid if pid in VALID_PRESET_IDS else "rdna_auto"

    devs_raw = raw.get("selected_devices")
    devs: list[int] = []
    if isinstance(devs_raw, list):
        for item in devs_raw:
            if isinstance(item, bool):
                continue
            try:
                idx = int(item)
            except (TypeError, ValueError):
                continue
            if idx >= 0 and idx not in devs:
                devs.append(idx)
    base["selected_devices"] = sorted(devs) if devs else [0]

    sm = str(raw.get("split_mode") or "none").strip().lower()
    base["split_mode"] = sm if sm in VALID_SPLIT_MODES else "none"

    ts = raw.get("tensor_split")
    if isinstance(ts, list):
        base["tensor_split"] = ",".join(str(x).strip() for x in ts if str(x).strip())
    elif isinstance(ts, str):
        base["tensor_split"] = ts.strip()
    else:
        base["tensor_split"] = ""

    mm = str(raw.get("moe_offload_mode") or "auto").strip().lower()
    base["moe_offload_mode"] = mm if mm in VALID_MOE_MODES else "auto"

    lm = str(raw.get("lme_mode") or "auto").strip().lower()
    base["lme_mode"] = lm if lm in VALID_LME_MODES else "auto"
    base["lme_gib"] = _safe_int(raw.get("lme_gib"), 16, 1, 1024)

    hm = str(raw.get("moe_heatmap_mode") or "on").strip().lower()
    base["moe_heatmap_mode"] = hm if hm in VALID_HEATMAP_MODES else "on"
    base["moe_heatmap_dir"] = str(raw.get("moe_heatmap_dir") or "").strip()

    seed = str(raw.get("moe_expert_seed") or "auto").strip().lower()
    base["moe_expert_seed"] = seed if seed in VALID_SEEDS else "auto"

    base["n_cpu_moe"] = _safe_int(raw.get("n_cpu_moe"), 0, 0, 256)
    raw_mcm = raw.get("moe_cache_mib")
    if raw_mcm is None or isinstance(raw_mcm, bool) or (isinstance(raw_mcm, str) and not raw_mcm.strip()):
        base["moe_cache_mib"] = None
    elif isinstance(raw_mcm, float) and not math.isfinite(raw_mcm):
        base["moe_cache_mib"] = None
    else:
        try:
            f_mcm = float(raw_mcm) if isinstance(raw_mcm, str) and ("e" in raw_mcm.lower() or "." in raw_mcm) else None
            if f_mcm is not None and not math.isfinite(f_mcm):
                mcm_val = None
            else:
                mcm_val = int(f_mcm) if f_mcm is not None else int(raw_mcm)
        except (TypeError, ValueError, OverflowError):
            mcm_val = None
        base["moe_cache_mib"] = max(1, min(1048576, mcm_val)) if (mcm_val is not None and mcm_val >= 1) else None

    base["batch_size"] = _safe_int(raw.get("batch_size"), 2048, 64, 16384)
    base["ubatch_size"] = _safe_int(raw.get("ubatch_size"), 512, 32, 4096)
    base["threads"] = _safe_int(raw.get("threads"), 0, 0, 256)
    lazy_val = str(raw.get("lazy_mode") or "").strip().lower()
    base["lazy_mode"] = lazy_val if lazy_val in VALID_LAZY_MODES else ""
    goal_val = str(raw.get("oracle_goal") or "balanced").strip().lower()
    base["oracle_goal"] = goal_val if goal_val in VALID_ORACLE_GOALS else "balanced"
    raw_mk = raw.get("oracle_managed_multislot_keys")
    clean_mk: list[str] = []
    if isinstance(raw_mk, (list, tuple)):
        seen_mk: set[str] = set()
        for item in raw_mk:
            if not isinstance(item, str):
                continue
            tok = item.strip()
            canon = "-ctxcp" if tok.lower() == "-ctxcp" else tok.upper()
            if canon in VALID_ORACLE_MANAGED_MULTISLOT_KEYS and canon not in seen_mk:
                seen_mk.add(canon)
                clean_mk.append(canon)
    base["oracle_managed_multislot_keys"] = [
        k for k in VALID_ORACLE_MANAGED_MULTISLOT_KEYS if k in clean_mk
    ]

    base["use_mtp"] = _safe_bool(raw.get("use_mtp"), False)
    base["mtp_adaptive"] = _safe_bool(raw.get("mtp_adaptive"), True)
    base["mtp_draft_path"] = str(raw.get("mtp_draft_path") or "").strip()
    base["mtp_vocab_limit"] = _safe_int(raw.get("mtp_vocab_limit"), 0, 0, 1000000)
    base["mtp_vocab_balanced"] = _safe_bool(raw.get("mtp_vocab_balanced"), True)
    base["mtp_vocab_fallback"] = _safe_bool(raw.get("mtp_vocab_fallback"), True)
    base["use_dflash2"] = _safe_bool(raw.get("use_dflash2"), False)
    base["dflash2_draft_path"] = str(raw.get("dflash2_draft_path") or "").strip()
    base["dflash2_n_max"] = _safe_int(raw.get("dflash2_n_max"), 0, 0, 15)
    base["auto_dflash2"] = _safe_bool(raw.get("auto_dflash2"), False)
    base["use_mmproj"] = _safe_bool(raw.get("use_mmproj"), False)
    base["mmproj_path"] = str(raw.get("mmproj_path") or "").strip()
    base["mmproj_host_weights"] = _safe_bool(raw.get("mmproj_host_weights"), False)
    base["auto_mtp"] = _safe_bool(raw.get("auto_mtp"), False)

    base["context_size"] = _safe_int(raw.get("context_size"), 32768, 512, 1048576)
    kvq = str(raw.get("kv_quant") or "k8v4").strip().lower()
    base["kv_quant"] = kvq if kvq in VALID_KV_QUANTS else "k8v4"
    base["flash_attn"] = _safe_bool(raw.get("flash_attn"), True)
    base["n_parallel"] = _safe_int(raw.get("n_parallel"), 1, 1, 32)
    base["kv_unified"] = _safe_bool(raw.get("kv_unified"), False)
    base["kv_attendance_pool"] = _safe_bool(raw.get("kv_attendance_pool"), False)
    raw_kvw = raw.get("kv_window")
    if isinstance(raw_kvw, bool) or raw_kvw is None:
        base["kv_window"] = ""
    else:
        kvw = str(raw_kvw).strip().lower()
        if kvw == "auto":
            base["kv_window"] = "auto"
        elif kvw.isascii() and kvw.isdigit():
            n_kvw = int(kvw)
            base["kv_window"] = str(n_kvw) if (0 < n_kvw <= _MAX_KV_WINDOW) else ""
        else:
            base["kv_window"] = ""
    base["host"] = str(raw.get("host") or "127.0.0.1").strip() or "127.0.0.1"
    base["port"] = _safe_int(raw.get("port"), 8080, 1, 65535)

    raw_args = raw.get("extra_args")
    clean_args: list[str] = []
    if isinstance(raw_args, list):
        for item in raw_args:
            if not isinstance(item, str):
                continue
            s = item.strip()
            if s and "\x00" not in s:
                clean_args.append(s)
    base["extra_args"] = clean_args

    raw_env = raw.get("extra_env")
    clean_env: dict[str, str] = {}
    if isinstance(raw_env, dict):
        for k, v in raw_env.items():
            key = str(k).strip()
            if not key or not _ENV_KEY_RE.fullmatch(key):
                continue
            val = "" if v is None else str(v).strip()
            if "\x00" in val:
                continue
            if os.name == "nt":
                key_upper = key.upper()
                for existing in list(clean_env.keys()):
                    if existing != key and existing.upper() == key_upper:
                        clean_env.pop(existing, None)
            clean_env[key] = val
    base["extra_env"] = clean_env
    return base


@dataclass
class LauncherPreset:
    """A named, user-editable one-click server launch preset."""

    id: str
    name: str
    config: dict[str, Any] = field(default_factory=default_preset_config)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def normalized(self) -> "LauncherPreset":
        self.id = str(self.id or uuid.uuid4().hex[:12]).strip() or uuid.uuid4().hex[:12]
        self.name = str(self.name or "Preset").strip() or "Preset"
        self.config = normalize_preset_config(self.config)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "config": normalize_preset_config(self.config),
            "created_at": float(self.created_at),
            "updated_at": float(self.updated_at),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LauncherPreset":
        now = time.time()
        pid = str(data.get("id") or uuid.uuid4().hex[:12]).strip() or uuid.uuid4().hex[:12]
        name = str(data.get("name") or "Preset").strip() or "Preset"
        raw_cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
        try:
            created = float(data.get("created_at") or now)
        except (TypeError, ValueError):
            created = now
        try:
            updated = float(data.get("updated_at") or created)
        except (TypeError, ValueError):
            updated = created
        return cls(
            id=pid,
            name=name,
            config=normalize_preset_config(raw_cfg),
            created_at=created,
            updated_at=updated,
        )


def resolve_preset_attachments(
    raw_cfg: dict[str, Any],
    model: ModelEntry | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate & resolve mmproj / DFlash2 / MTP attachments for a preset safely.

    - Never returns dead/missing/corrupt paths or stale enabled flags.
    - In ``auto_dflash2`` mode, refreshes a missing/deleted draft to the model's matched draft.
    - For explicit manual DFlash2 selection, preserves valid choices and never cross-pairs on delete.
    """
    cfg = normalize_preset_config(raw_cfg)
    warnings: list[str] = []

    # ---- mmproj ----
    saved_mm = str(cfg.get("mmproj_path") or "").strip()
    want_mm = bool(cfg.get("use_mmproj", False))
    resolved_mm = ""
    if saved_mm:
        mm_ok, mm_err = validate_mmproj_path_if_present(saved_mm)
        if mm_ok:
            resolved_mm = saved_mm
        else:
            if model is not None and model.mmproj_path:
                cand_mm = str(model.mmproj_path)
                cand_ok, _ = validate_mmproj_path_if_present(cand_mm)
                if cand_ok:
                    resolved_mm = cand_mm
                    warnings.append(
                        f"Saved mmproj was unavailable ({mm_err}); refreshed to matched file {Path(cand_mm).name}."
                    )
                else:
                    warnings.append(f"mmproj disabled (falling back to text-only): {mm_err}")
            else:
                warnings.append(f"mmproj disabled (falling back to text-only): {mm_err}")
    elif want_mm and model is not None and model.mmproj_path:
        cand_mm = str(model.mmproj_path)
        cand_ok, cand_err = validate_mmproj_path_if_present(cand_mm)
        if cand_ok:
            resolved_mm = cand_mm
        else:
            warnings.append(f"mmproj disabled (falling back to text-only): {cand_err}")

    cfg["mmproj_path"] = resolved_mm if want_mm else ""
    cfg["use_mmproj"] = bool(want_mm and resolved_mm)
    if not cfg["use_mmproj"]:
        cfg["mmproj_host_weights"] = False

    # ---- DFlash2 ----
    saved_df = str(cfg.get("dflash2_draft_path") or "").strip()
    want_df = bool(cfg.get("use_dflash2", False))
    auto_df = bool(cfg.get("auto_dflash2", False))
    resolved_df = ""
    if saved_df:
        df_ok, df_err = validate_dflash2_draft_path(saved_df)
        if df_ok:
            resolved_df = saved_df
        elif auto_df and model is not None and getattr(model, "dflash2_draft_path", None):
            cand_df = str(model.dflash2_draft_path)
            cand_ok, _ = validate_dflash2_draft_path(cand_df)
            if cand_ok:
                resolved_df = cand_df
                warnings.append(
                    f"Saved DFlash2 draft was unavailable ({df_err}); refreshed to matched file {Path(cand_df).name}."
                )
            else:
                warnings.append(f"DFlash2 disabled (falling back cleanly): {df_err}")
        else:
            warnings.append(f"DFlash2 disabled (falling back cleanly): {df_err}")
    elif (want_df or auto_df) and model is not None and getattr(model, "dflash2_draft_path", None):
        cand_df = str(model.dflash2_draft_path)
        cand_ok, cand_err = validate_dflash2_draft_path(cand_df)
        if cand_ok:
            resolved_df = cand_df
        else:
            warnings.append(f"DFlash2 disabled (falling back cleanly): {cand_err}")

    cfg["dflash2_draft_path"] = resolved_df
    cfg["use_dflash2"] = bool(want_df and resolved_df)
    if not cfg["use_dflash2"]:
        cfg["dflash2_n_max"] = 0

    # ---- MTP ----
    saved_mtp = str(cfg.get("mtp_draft_path") or "").strip()
    if saved_mtp:
        mtp_ok, mtp_err = validate_mtp_draft_path(saved_mtp)
        if not mtp_ok:
            cfg["mtp_draft_path"] = ""
            cfg["use_mtp"] = False
            warnings.append(f"MTP disabled (falling back cleanly without draft model): {mtp_err}")

    return cfg, warnings


def preset_to_launch_config(
    preset: LauncherPreset,
    model: ModelEntry | None = None,
    *,
    default_heatmap_dir: str = "",
) -> LaunchConfig:
    """Convert a ``LauncherPreset`` into a typed ``LaunchConfig`` for derivation."""
    cfg, attach_warnings = resolve_preset_attachments(preset.config, model)
    for w in attach_warnings:
        logger.warning("Preset %r: %s", preset.name, w)
    model_path = str(model.primary_path) if model is not None else (cfg["model_path"] or "model.gguf")
    ts_raw = str(cfg.get("tensor_split") or "").strip()
    tensor_split: list[float] | None = None
    if ts_raw:
        try:
            vals = [float(p.strip()) for p in ts_raw.split(",") if p.strip()]
            tensor_split = vals if vals else None
        except ValueError:
            tensor_split = None

    moe_mode = str(cfg["moe_offload_mode"])
    lme_mode = str(cfg["lme_mode"])
    heatmap_mode = str(cfg["moe_heatmap_mode"])
    hdir = str(cfg["moe_heatmap_dir"] or "").strip()
    if heatmap_mode != "off" and not hdir and default_heatmap_dir:
        hdir = default_heatmap_dir

    mmproj_path = str(cfg.get("mmproj_path") or "").strip()
    use_mmproj = bool(cfg.get("use_mmproj", False)) and bool(mmproj_path)

    mtp_draft_path = str(cfg.get("mtp_draft_path") or "").strip()
    if not mtp_draft_path and model is not None and model.mtp_draft_path:
        mtp_draft_path = str(model.mtp_draft_path)
    use_mtp = bool(cfg.get("use_mtp", False))

    dflash2_draft_path = str(cfg.get("dflash2_draft_path") or "").strip()
    use_dflash2 = bool(cfg.get("use_dflash2", False)) and bool(dflash2_draft_path)
    dflash2_n_max = int(cfg.get("dflash2_n_max", 0)) if use_dflash2 else 0

    dflash2_size_bytes = 0
    if dflash2_draft_path:
        try:
            sz = int(Path(dflash2_draft_path).stat().st_size)
            if sz >= 1024 * 1024:
                dflash2_size_bytes = sz
        except OSError:
            dflash2_size_bytes = 0
    mmproj_size_bytes = 0
    if use_mmproj and mmproj_path:
        try:
            sz = int(Path(mmproj_path).stat().st_size)
            if sz >= 1024 * 1024:
                mmproj_size_bytes = sz
        except OSError:
            mmproj_size_bytes = 0

    if model is not None and model.info is not None and not model.info.is_moe:
        moe_mode = "none"
        lme_mode = "off"
        heatmap_mode = "off"
        hdir = ""

    return LaunchConfig(
        model_path=model_path,
        preset=cfg["preset"],  # type: ignore[arg-type]
        selected_devices=list(cfg["selected_devices"]),
        split_mode=cfg["split_mode"],  # type: ignore[arg-type]
        tensor_split=tensor_split,
        moe_offload_mode=moe_mode,  # type: ignore[arg-type]
        cmoe_enabled=(moe_mode == "cmoe"),
        lme_mode=lme_mode,  # type: ignore[arg-type]
        lme_gib=int(cfg["lme_gib"]) if lme_mode == "manual" else None,
        moe_heatmap_mode=heatmap_mode,  # type: ignore[arg-type]
        moe_heatmap_dir=hdir if heatmap_mode != "off" else "",
        moe_expert_seed=cfg["moe_expert_seed"],  # type: ignore[arg-type]
        n_cpu_moe=int(cfg["n_cpu_moe"]) if moe_mode == "ncmoe" else None,
        moe_cache_mib=int(cfg["moe_cache_mib"]) if cfg.get("moe_cache_mib") is not None else None,
        use_mtp=use_mtp,
        mtp_adaptive=bool(cfg.get("mtp_adaptive", True)),
        mtp_draft_path=mtp_draft_path,
        mtp_vocab_limit=int(cfg.get("mtp_vocab_limit", 0)),
        mtp_vocab_balanced=bool(cfg.get("mtp_vocab_balanced", True)),
        mtp_vocab_fallback=bool(cfg.get("mtp_vocab_fallback", True)),
        use_dflash2=use_dflash2,
        dflash2_draft_path=dflash2_draft_path,
        dflash2_n_max=dflash2_n_max,
        dflash2_size_bytes=dflash2_size_bytes,
        use_mmproj=use_mmproj,
        mmproj_path=mmproj_path if use_mmproj else "",
        mmproj_size_bytes=mmproj_size_bytes,
        mmproj_host_weights=bool(cfg.get("mmproj_host_weights", False)),
        context_size=int(cfg["context_size"]),
        kv_quant=cfg["kv_quant"],  # type: ignore[arg-type]
        flash_attn=bool(cfg["flash_attn"]),
        batch_size=int(cfg["batch_size"]),
        ubatch_size=int(cfg["ubatch_size"]),
        threads=int(cfg.get("threads") or 0),
        lazy_mode=str(cfg.get("lazy_mode") or ""),  # type: ignore[arg-type]
        oracle_goal=str(cfg.get("oracle_goal") or "balanced"),  # type: ignore[arg-type]
        n_parallel=int(cfg["n_parallel"]),
        kv_unified=bool(cfg.get("kv_unified", False)),
        kv_attendance_pool=bool(cfg.get("kv_attendance_pool", False)),
        kv_window=str(cfg.get("kv_window") or ""),
        host=str(cfg["host"]),
        port=int(cfg["port"]),
        extra_args=list(cfg.get("extra_args") or []),
        extra_env=dict(cfg.get("extra_env") or {}),
    )


def _format_ctx_k(ctx: int) -> str:
    if ctx >= 1048576 and ctx % 1048576 == 0:
        return f"{ctx // 1048576}M"
    if ctx >= 1024 and ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    if ctx >= 1024:
        return f"{ctx / 1024:.1f}K"
    return str(ctx)


def _short_gpu_name(name: str) -> str:
    text = str(name or "").strip()
    for prefix in ("AMD ", "Radeon AI PRO ", "Radeon "):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text.strip() or str(name or "GPU")


def _match_model(preset: LauncherPreset, models: list[ModelEntry] | None) -> ModelEntry | None:
    cfg = normalize_preset_config(preset.config)
    mp = cfg["model_path"]
    if models and mp:
        for m in models:
            if str(m.primary_path) == mp or Path(str(m.primary_path)).name == Path(mp).name:
                return m
    return None


def _model_name_and_quant(preset: LauncherPreset, models: list[ModelEntry] | None) -> tuple[str, str]:
    cfg = normalize_preset_config(preset.config)
    mp = cfg["model_path"]
    matched = _match_model(preset, models)
    if matched is not None:
        quant = matched.quant_label or (matched.info.quant_label if (matched.info and matched.info.quant_label) else "")
        if not quant or quant.upper() == "UNKNOWN":
            quant = _guess_quant_from_name(Path(str(matched.primary_path)).name)
        name = matched.family_name or matched.display_name
        return name, quant
    if mp:
        stem = Path(mp).stem
        return stem, _guess_quant_from_name(Path(mp).name)
    return preset.name, ""


def _guess_quant_from_name(filename: str) -> str:
    import re

    m = re.search(
        r"(?:^|[-_.])(UD-IQ[1-4]_[A-Z0-9]+|UD-Q[2-8]_[A-Z0-9_]+|IQ[1-4]_[A-Z0-9]+|Q[2-8]_K_[SML]|Q[2-8]_[01]|Q[2-8]_K|BF16|F16|F32)(?:$|[-_.])",
        filename,
        re.IGNORECASE,
    )
    return m.group(1).upper() if m else ""


def _format_gpu_line(
    selected_indices: list[int],
    devices: list[HipDevice] | None,
    detected_gpus: list[DetectedAmdGpu] | None,
) -> str:
    indices = selected_indices or [0]
    gpu_labels = " + ".join(f"GPU {i}" for i in indices)

    names: list[str] = []
    if devices:
        by_idx = {d.index: d for d in devices}
        for i in indices:
            if i in by_idx:
                names.append(_short_gpu_name(by_idx[i].name))
    elif detected_gpus:
        by_idx_d = {g.index: g for g in detected_gpus}
        for i in indices:
            if i in by_idx_d:
                names.append(_short_gpu_name(by_idx_d[i].name))

    if not names:
        return gpu_labels
    counts: dict[str, int] = {}
    order: list[str] = []
    for n in names:
        if n not in counts:
            counts[n] = 0
            order.append(n)
        counts[n] += 1
    parts = [f"{counts[n]}× {n}" if counts[n] > 1 else n for n in order]
    return f"{gpu_labels} ({' + '.join(parts)})"


def format_preset_summary(
    preset: LauncherPreset,
    models: list[ModelEntry] | None = None,
    devices: list[HipDevice] | None = None,
    detected_gpus: list[DetectedAmdGpu] | None = None,
    *,
    lang: str = "zh",
) -> dict[str, Any]:
    """Format only the glanceable home-page card facts for a preset."""
    cfg = normalize_preset_config(preset.config)
    is_zh = str(lang or "zh").lower() != "en"

    matched = _match_model(preset, models)
    model_name, quant = _model_name_and_quant(preset, models)
    edition_suffix = ""
    if matched is not None and matched.edition == "uncensored":
        edition_suffix = " · 无审查版" if is_zh else " · Uncensored"
    model_line = (f"{model_name} ({quant})" if quant else model_name) + edition_suffix
    gpu_line = _format_gpu_line(list(cfg["selected_devices"]), devices, detected_gpus)

    sm = str(cfg["split_mode"])
    if sm == "tensor":
        parallel_line = "张量并行 (-sm tensor)" if is_zh else "Tensor Parallel (-sm tensor)"
    elif sm == "layer":
        parallel_line = "层拆分 (-sm layer)" if is_zh else "Layer Split (-sm layer)"
    else:
        parallel_line = "单卡" if is_zh else "Single GPU"

    ctx_val = int(cfg["context_size"])
    ctx_txt = _format_ctx_k(ctx_val)
    kv_txt = normalize_kv_tier_code(str(cfg["kv_quant"]))
    np_val = int(cfg["n_parallel"])
    slot_txt = f"{np_val} 个对话" if is_zh else (f"{np_val} chat" if np_val == 1 else f"{np_val} chats")
    native_ctx = int(matched.info.context_length) if (matched and matched.info and matched.info.context_length) else 0
    if native_ctx > 0 and ctx_val > native_ctx:
        factor_str = f"{ctx_val / float(native_ctx):g}"
        ext_txt = f"扩展{factor_str}倍 · " if is_zh else f"{factor_str}x ext · "
        ctx_line = f"{ctx_txt} ({ext_txt}{kv_txt}) × {slot_txt}"
    else:
        ctx_line = f"{ctx_txt} ({kv_txt}) × {slot_txt}"

    tags: list[str] = []
    if cfg.get("kv_attendance_pool"):
        tags.append("上下文在内存" if is_zh else "Context in RAM")
    if cfg.get("kv_unified") and np_val > 1:
        tags.append("共享上下文内存" if is_zh else "Shared Context Memory")
    if cfg["moe_offload_mode"] == "cmoe":
        tags.append("部分模型在内存" if is_zh else "Partial RAM Offload")
    elif cfg["moe_offload_mode"] == "ncmoe" and int(cfg["n_cpu_moe"]) > 0:
        tags.append(f"部分模型在内存({cfg['n_cpu_moe']}层)" if is_zh else f"Partial RAM Offload ({cfg['n_cpu_moe']})")
    if cfg.get("use_dflash2") and cfg.get("dflash2_draft_path"):
        tags.append("加速生成 (DFlash2)" if is_zh else "Fast Gen (DFlash2)")
    elif cfg.get("use_mtp"):
        tags.append("加速生成" if is_zh else "Fast Gen (MTP)")
    if cfg.get("use_mmproj"):
        tags.append("识图" if is_zh else "Vision")

    return {
        "model_line": model_line,
        "gpu_line": gpu_line,
        "parallel_line": parallel_line,
        "ctx_line": ctx_line,
        "tags": tags,
        "endpoint": f"{cfg['host']}:{cfg['port']}",
    }


def generate_recommended_presets(
    models: list[ModelEntry],
    devices: list[HipDevice] | None = None,
    detected_gpus: list[DetectedAmdGpu] | None = None,
    *,
    default_heatmap_dir: str = "",
    host: str = "127.0.0.1",
    port: int = 8080,
) -> list[LauncherPreset]:
    """Generate sensible one-click starter presets for installed complete models."""
    complete_models = [m for m in models if m.complete]
    if not complete_models:
        return []

    hip_devices = list(devices or [])
    if not hip_devices and detected_gpus:
        hip_devices = [
            HipDevice(
                id=f"ROCm{g.index}",
                index=g.index,
                name=g.name,
                arch=g.gfx_arch or "",
                vram_total_mib=max(1024, int(g.vram_bytes // (1024 * 1024))),
                vram_free_mib=max(1024, int(g.vram_bytes // (1024 * 1024))),
            )
            for g in detected_gpus
        ]

    total_vram_gib = sum(d.vram_total_mib for d in hip_devices) / 1024.0 if hip_devices else 32.0
    all_dev_indices = [d.index for d in hip_devices] if hip_devices else [0]
    now = time.time()
    presets: list[LauncherPreset] = []

    for m in complete_models:
        if m.info and (m.info.dense_and_emb_bytes > 0 or m.info.expert_bytes > 0):
            gpu_bytes = m.info.dense_and_emb_bytes + m.info.expert_bytes
        else:
            gpu_bytes = m.total_size_bytes
        size_gib = gpu_bytes / (1024.0 ** 3)
        quant = (m.info.quant_label if (m.info and m.info.quant_label) else "") or _guess_quant_from_name(
            Path(str(m.primary_path)).name
        )
        is_moe = bool(m.info and m.info.is_moe) or ("moe" in m.tags)
        has_dflash2 = bool(getattr(m, "dflash2_draft_path", None))
        has_mtp = bool(m.mtp_draft_path) and not has_dflash2
        attach_bytes = 0
        if has_dflash2 and m.dflash2_draft_path:
            try:
                attach_bytes += int(Path(m.dflash2_draft_path).stat().st_size) + 512 * 1024 * 1024
            except OSError:
                pass
        if m.mmproj_path:
            try:
                attach_bytes += int(Path(m.mmproj_path).stat().st_size)
            except OSError:
                pass
        need_gib = size_gib + (attach_bytes / (1024.0 ** 3))

        # Decide GPU selection & parallel strategy
        if len(all_dev_indices) >= 2 and (need_gib >= 20.0 or is_moe):
            chosen_devs = list(all_dev_indices)
            if total_vram_gib >= need_gib * 1.35:
                split_mode = "tensor"
                preset_id_hint = "dual_gpu_moe" if is_moe else "full_vram_fast"
            else:
                split_mode = "layer"
                preset_id_hint = "dual_gpu_moe" if is_moe else "rdna_auto"
        else:
            chosen_devs = [all_dev_indices[0]]
            split_mode = "none"
            preset_id_hint = "single_gpu_spill" if (is_moe and size_gib >= 24.0) else "full_vram_fast"

        # Context size target based on headroom (never default to model's max context e.g. 1M).
        chosen_vram_gib = (
            sum(d.vram_total_mib for d in hip_devices if d.index in chosen_devs) / 1024.0
            if hip_devices
            else 32.0
        )
        headroom_gib = chosen_vram_gib - need_gib
        if headroom_gib >= 20.0:
            ctx = 131072
        elif headroom_gib >= 8.0:
            ctx = 65536
        else:
            ctx = 32768

        active_devs, _hip_vis = normalize_devices(hip_devices, chosen_devs) if hip_devices else ([], None)
        base_cfg = LaunchConfig(
            model_path=str(m.primary_path),
            preset=preset_id_hint,  # type: ignore[arg-type]
            selected_devices=chosen_devs,
            split_mode=split_mode,  # type: ignore[arg-type]
            context_size=ctx,
            kv_quant="k8v4",
            flash_attn=True,
            n_parallel=1,
            moe_offload_mode=("auto" if is_moe else "none"),
            lme_mode=("auto" if is_moe else "off"),
            use_mtp=has_mtp,
            mtp_adaptive=True,
            mtp_draft_path=str(m.mtp_draft_path) if has_mtp else "",
            use_dflash2=has_dflash2,
            dflash2_draft_path=str(m.dflash2_draft_path) if has_dflash2 else "",
            dflash2_n_max=0,
            use_mmproj=bool(m.mmproj_path),
            mmproj_path=str(m.mmproj_path) if m.mmproj_path else "",
            moe_heatmap_mode="on" if is_moe else "off",
            moe_heatmap_dir=default_heatmap_dir if is_moe else "",
            host=host,
            port=port,
        )
        resolved = apply_preset(base_cfg, active_devs, m.info) if active_devs else base_cfg

        gpu_tag = f"{len(chosen_devs)}卡" if len(chosen_devs) > 1 else "单卡"
        name = f"{m.display_name} ({quant}) · {gpu_tag}" if quant else f"{m.display_name} · {gpu_tag}"
        cfg_dict = normalize_preset_config({
            "model_path": str(m.primary_path),
            "preset": preset_id_hint,
            "selected_devices": chosen_devs,
            "split_mode": split_mode,
            "tensor_split": "",
            "moe_offload_mode": resolved.moe_offload_mode if is_moe else "none",
            "lme_mode": resolved.lme_mode if is_moe else "off",
            "lme_gib": int(resolved.lme_gib) if resolved.lme_gib else 16,
            "moe_heatmap_mode": "on" if is_moe else "off",
            "moe_heatmap_dir": default_heatmap_dir if is_moe else "",
            "moe_expert_seed": "auto",
            "n_cpu_moe": int(resolved.n_cpu_moe or 0),
            "batch_size": resolved.batch_size,
            "ubatch_size": resolved.ubatch_size,
            "use_mtp": has_mtp,
            "mtp_adaptive": True,
            "mtp_draft_path": str(m.mtp_draft_path) if has_mtp else "",
            "use_dflash2": has_dflash2,
            "dflash2_draft_path": str(m.dflash2_draft_path) if has_dflash2 else "",
            "dflash2_n_max": 0,
            "auto_dflash2": has_dflash2,
            "use_mmproj": bool(m.mmproj_path),
            "mmproj_path": str(m.mmproj_path) if m.mmproj_path else "",
            "auto_mtp": has_mtp,
            "context_size": ctx,
            "kv_quant": "k8v4",
            "flash_attn": True,
            "n_parallel": 1,
            "host": host,
            "port": port,
        })
        presets.append(
            LauncherPreset(
                id=f"auto-{uuid.uuid4().hex[:8]}",
                name=name,
                config=cfg_dict,
                created_at=now,
                updated_at=now,
            )
        )
    return presets


class PresetManager:
    """Atomic JSON persistence & CRUD manager for launch presets."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._presets: list[LauncherPreset] = []

    def load(self) -> list[LauncherPreset]:
        try:
            if not self.path.is_file():
                self._presets = []
                return []
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                items = raw.get("presets", [])
            elif isinstance(raw, list):
                items = raw
            else:
                items = []
            loaded: list[LauncherPreset] = []
            for item in items:
                if isinstance(item, dict):
                    loaded.append(LauncherPreset.from_dict(item))
            self._presets = loaded
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            self._presets = []
        return list(self._presets)

    def save(self, presets: list[LauncherPreset] | None = None) -> Path:
        if presets is not None:
            self._presets = [p.normalized() for p in presets]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1,
            "presets": [p.to_dict() for p in self._presets],
        }
        payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".presets-", suffix=".tmp", dir=str(self.path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return self.path

    def list_presets(self) -> list[LauncherPreset]:
        return list(self._presets)

    def get(self, preset_id: str) -> LauncherPreset | None:
        for p in self._presets:
            if p.id == preset_id:
                return p
        return None

    def add(self, preset: LauncherPreset) -> LauncherPreset:
        now = time.time()
        preset.created_at = preset.created_at or now
        preset.updated_at = now
        preset.normalized()
        self._presets.append(preset)
        self.save()
        return preset

    def update(self, preset: LauncherPreset) -> LauncherPreset:
        preset.updated_at = time.time()
        preset.normalized()
        for idx, existing in enumerate(self._presets):
            if existing.id == preset.id:
                preset.created_at = existing.created_at
                self._presets[idx] = preset
                self.save()
                return preset
        return self.add(preset)

    def delete(self, preset_id: str) -> bool:
        before = len(self._presets)
        self._presets = [p for p in self._presets if p.id != preset_id]
        if len(self._presets) != before:
            self.save()
            return True
        return False


__all__ = [
    "LauncherPreset",
    "PresetManager",
    "default_preset_config",
    "format_preset_summary",
    "generate_recommended_presets",
    "normalize_preset_config",
    "preset_to_launch_config",
]
