"""Calibration constants and KV quantization byte widths (no hardcoded files)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# Block-exact bytes per KV element matching ggml layouts
KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "f8_e4m3": 1.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}

# Canonical KV cache tiers -> (-ctk, -ctv) ggml types
KV_TIER_MAP: dict[str, tuple[str, str]] = {
    "fp16": ("f16", "f16"),
    "f16": ("f16", "f16"),
    "k8v8": ("q8_0", "q8_0"),
    "q8_0": ("q8_0", "q8_0"),
    "k8v4": ("q8_0", "q4_0"),
    "k4v4": ("q4_0", "q4_0"),
    "q4_0": ("q4_0", "q4_0"),
    "bf16": ("bf16", "bf16"),
    "q5_1": ("q5_1", "q5_1"),
    "iq4_nl": ("iq4_nl", "iq4_nl"),
    "f8_e4m3": ("f8_e4m3", "f8_e4m3"),
}

_KV_TIER_CANONICAL: dict[str, str] = {
    "f16": "fp16",
    "fp16": "fp16",
    "q8_0": "k8v8",
    "k8v8": "k8v8",
    "k8v4": "k8v4",
    "q4_0": "k4v4",
    "k4v4": "k4v4",
}


def resolve_kv_pair(kv_quant: str) -> tuple[str, str]:
    """Map a user/preset KV tier or raw ggml KV type to ``(ctk, ctv)``."""
    raw = str(kv_quant or "f16").strip().lower()
    if raw in KV_TIER_MAP:
        return KV_TIER_MAP[raw]
    return (raw, raw)


def normalize_kv_tier_code(kv_quant: str) -> str:
    """Return canonical tier label (fp16/k8v8/k8v4/k4v4) or raw legacy type."""
    raw = str(kv_quant or "k8v8").strip().lower()
    return _KV_TIER_CANONICAL.get(raw, raw)


@dataclass(frozen=True)
class CalibrationConstants:
    """Memory reserve & overhead constants for RDNA-Boosts VRAM and host-RAM budgeting."""

    per_card_reserve_mib: int = 1024
    compute_scratch_base_mib: int = 768
    compute_scratch_per_1k_batch_mib: int = 256
    mtp_draft_default_mib: int = 1024
    mmproj_default_mib: int = 900
    # Measured GPU staging/norm/bias/workspace VRAM reserve when --mmproj-host-weights keeps vision weights
    # in host RAM (PR #647 / r641: Qwen4-35B 301 MiB, Qwen3.8-27B 326 MiB, Glimmer 1.5 329 MiB).
    mmproj_host_weights_vram_mib: int = 320
    moe_dense_fraction_estimate: float = 0.16
    # Mirrors upstream MOE_HOST_LIMIT_FRAC default (80% of available host RAM).
    host_limit_frac: float = 0.80
    # Mirrors upstream warning threshold (85%..100% of available host RAM).
    host_warn_frac: float = 0.85


def kv_bytes_per_element(kv_quant: str) -> float:
    raw = str(kv_quant or "f16").strip().lower()
    if raw in KV_BYTES_PER_ELEMENT:
        return KV_BYTES_PER_ELEMENT[raw]
    ctk, ctv = resolve_kv_pair(raw)
    bpe_k = KV_BYTES_PER_ELEMENT.get(ctk, 2.0)
    bpe_v = KV_BYTES_PER_ELEMENT.get(ctv, 2.0)
    return 0.5 * (bpe_k + bpe_v)


def load_calibration(path: str | Path | None = None) -> CalibrationConstants:
    """Load optional JSON calibration overrides; returns defaults when absent."""
    if path is None:
        return CalibrationConstants()
    p = Path(path)
    if not p.is_file():
        return CalibrationConstants()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return CalibrationConstants()
        defaults = CalibrationConstants()
        return CalibrationConstants(
            per_card_reserve_mib=int(raw.get("per_card_reserve_mib", defaults.per_card_reserve_mib)),
            compute_scratch_base_mib=int(raw.get("compute_scratch_base_mib", defaults.compute_scratch_base_mib)),
            compute_scratch_per_1k_batch_mib=int(
                raw.get("compute_scratch_per_1k_batch_mib", defaults.compute_scratch_per_1k_batch_mib)
            ),
            mtp_draft_default_mib=int(raw.get("mtp_draft_default_mib", defaults.mtp_draft_default_mib)),
            mmproj_default_mib=int(raw.get("mmproj_default_mib", defaults.mmproj_default_mib)),
            mmproj_host_weights_vram_mib=int(
                raw.get("mmproj_host_weights_vram_mib", defaults.mmproj_host_weights_vram_mib)
            ),
            moe_dense_fraction_estimate=float(
                raw.get("moe_dense_fraction_estimate", defaults.moe_dense_fraction_estimate)
            ),
            host_limit_frac=float(raw.get("host_limit_frac", defaults.host_limit_frac)),
            host_warn_frac=float(raw.get("host_warn_frac", defaults.host_warn_frac)),
        )
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return CalibrationConstants()
