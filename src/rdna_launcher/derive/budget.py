"""VRAM and host RAM budget estimator for RDNA-Boosts (zero legacy backends)."""
from __future__ import annotations

import math

from ..hardware.devices import HipDevice
from ..models.gguf import GgufInfo
from .calibration import CalibrationConstants, kv_bytes_per_element
from .types import LaunchConfig, VramBudget


def _estimate_kv_cache_mib(config: LaunchConfig, model: GgufInfo | None) -> int:
    if model is None:
        return 0
    layers = model.block_count or 32
    embd = model.embedding_length or 4096
    n_head = model.head_count or 32
    n_head_kv = model.head_count_kv or n_head
    fallback_dim = max(1, embd // max(1, n_head))
    # Prefer explicit attention.key_length / attention.value_length when present in GGUF.
    key_dim = int(model.key_length) if (model.key_length and model.key_length > 0) else fallback_dim
    val_dim = int(model.value_length) if (model.value_length and model.value_length > 0) else fallback_dim
    bpe = kv_bytes_per_element(config.kv_quant)
    total_bytes = (
        float(layers)
        * max(256, int(config.context_size))
        * max(1, int(config.n_parallel))
        * float(n_head_kv)
        * float(key_dim + val_dim)
        * bpe
    )
    return int(math.ceil(total_bytes / (1024 * 1024)))


def _estimate_compute_scratch_mib(config: LaunchConfig, cal: CalibrationConstants) -> int:
    batch_k = max(1.0, float(config.batch_size) / 1024.0)
    return int(round(cal.compute_scratch_base_mib + batch_k * cal.compute_scratch_per_1k_batch_mib))


def estimate_vram_budget(
    config: LaunchConfig,
    active_devices: list[HipDevice],
    model: GgufInfo | None = None,
    *,
    host_ram_available_mib: int = 0,
    cal: CalibrationConstants | None = None,
) -> VramBudget:
    """Estimate VRAM usage, host RAM spill, and recommended `-lme <GiB>` pinned host budget."""
    c = cal or CalibrationConstants()
    num_gpus = max(1, len(active_devices))
    total_vram_mib = sum(max(0, int(d.vram_total_mib or 0)) for d in active_devices)
    reserve_total_mib = c.per_card_reserve_mib * num_gpus
    usable_vram_mib = max(0, total_vram_mib - reserve_total_mib)

    model_weights_mib = int(math.ceil((model.total_size_bytes or 0) / (1024 * 1024))) if model else 0
    kv_cache_mib = _estimate_kv_cache_mib(config, model)
    scratch_mib = _estimate_compute_scratch_mib(config, c)
    mtp_mib = c.mtp_draft_default_mib if (config.use_mtp and config.mtp_draft_path) else 0
    mmproj_mib = c.mmproj_default_mib if (config.use_mmproj and config.mmproj_path) else 0

    estimated_total = model_weights_mib + kv_cache_mib + scratch_mib + mtp_mib + mmproj_mib
    headroom = usable_vram_mib - estimated_total

    is_moe = bool(model and model.is_moe)
    fixed_non_expert = (
        int(round(model_weights_mib * c.moe_dense_fraction_estimate))
        + kv_cache_mib
        + scratch_mib
        + mtp_mib
        + mmproj_mib
    ) if is_moe else estimated_total

    wddm_shared_risk = False
    host_spill_mib = 0
    rec_lme_gib: int | None = None

    if total_vram_mib > 0 and estimated_total <= usable_vram_mib:
        fit_mode = "full_vram"
    elif is_moe and total_vram_mib > 0 and fixed_non_expert < usable_vram_mib:
        fit_mode = "moe_spill"
        host_spill_mib = max(0, estimated_total - usable_vram_mib)
        if host_ram_available_mib > 0:
            host_cap_gib = int(math.floor((host_ram_available_mib / 1024.0) * c.host_limit_frac))
            spill_gib = int(math.ceil(host_spill_mib / 1024.0))
            if host_cap_gib >= 1:
                rec_lme_gib = min(spill_gib, host_cap_gib)
            if host_spill_mib > host_ram_available_mib * c.host_warn_frac:
                wddm_shared_risk = True
    else:
        fit_mode = "oom_risk" if total_vram_mib > 0 else "full_vram"
        if total_vram_mib > 0:
            host_spill_mib = max(0, estimated_total - usable_vram_mib)
            wddm_shared_risk = True

    return VramBudget(
        total_vram_mib=total_vram_mib,
        per_card_reserve_mib=c.per_card_reserve_mib,
        usable_vram_mib=usable_vram_mib,
        model_weights_mib=model_weights_mib,
        kv_cache_mib=kv_cache_mib,
        compute_scratch_mib=scratch_mib,
        mtp_overhead_mib=mtp_mib,
        mmproj_overhead_mib=mmproj_mib,
        estimated_total_mib=estimated_total,
        headroom_mib=headroom,
        host_ram_available_mib=max(0, int(host_ram_available_mib)),
        estimated_host_spill_mib=host_spill_mib,
        fit_mode=fit_mode,
        recommended_lme_gib=rec_lme_gib,
        wddm_shared_risk=wddm_shared_risk,
    )
