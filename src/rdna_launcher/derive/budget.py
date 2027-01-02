"""VRAM and host RAM budget estimator for RDNA-Boosts (zero legacy backends)."""
from __future__ import annotations

import math
from pathlib import Path

from ..hardware.devices import HipDevice
from ..models.gguf import GgufError, GgufInfo, read_gguf_info
from .calibration import CalibrationConstants, kv_bytes_per_element, resolve_kv_pair
from .types import LaunchConfig, VramBudget

DFLASH2_RUNTIME_RESERVE_MIB = 512
_DFLASH_PREFIXES = ("dflash-", "dflash_", "dflash2-", "dflash2_")
_DFLASH_ARCHES = frozenset({"dflash", "dflash2"})


def validate_mtp_draft_path(path_str: str) -> tuple[bool, str]:
    """Reject DFlash2 draft GGUFs (by prefix or header, including renamed files) as MTP drafts.

    Allows valid Qwen MTP GGUFs and non-existent non-DFlash placeholder paths used in
    offline planning/tests.
    """
    raw = str(path_str or "").strip()
    if not raw:
        return False, "MTP draft path is empty."
    p = Path(raw)
    low_name = p.name.lower()
    if low_name.startswith(_DFLASH_PREFIXES):
        return False, f"DFlash2 draft cannot be used as MTP: {p.name}"
    if p.is_file():
        try:
            info = read_gguf_info(p, keep_kv_preview=True)
        except (OSError, GgufError):
            return True, ""
        arch_low = str(info.architecture or "").strip().lower()
        has_dflash_kv = any(k.startswith("dflash.") for k in info.kv_preview)
        if info.is_dflash2_draft or arch_low in _DFLASH_ARCHES or has_dflash_kv:
            return False, f"DFlash2 draft cannot be used as MTP (GGUF header indicates DFlash2): {p.name}"
    return True, ""


def validate_dflash2_draft_path(path_str: str) -> tuple[bool, str]:
    """Validate that ``path_str`` points to a real, readable DFlash2 draft GGUF."""
    raw = str(path_str or "").strip()
    if not raw:
        return False, "DFlash2 draft path is empty."
    p = Path(raw)
    if not p.is_file():
        return False, f"DFlash2 draft file not found: {raw}"
    try:
        info = read_gguf_info(p)
    except (OSError, GgufError) as exc:
        return False, f"DFlash2 draft GGUF unreadable ({p.name}): {exc}"
    if info.is_mmproj or info.is_lora_adapter or not info.is_dflash2_draft:
        return False, f"File is not a valid DFlash2 draft GGUF: {p.name}"
    return True, ""


def validate_mmproj_path_if_present(path_str: str) -> tuple[bool, str]:
    """Validate that ``path_str`` points to a real, readable mmproj GGUF (rejects missing/corrupt/non-clip)."""
    raw = str(path_str or "").strip()
    if not raw:
        return False, "mmproj path is empty."
    p = Path(raw)
    if not p.is_file():
        return False, f"mmproj file not found: {raw}"
    try:
        info = read_gguf_info(p)
    except (OSError, GgufError) as exc:
        return False, f"mmproj GGUF unreadable ({p.name}): {exc}"
    if not info.is_mmproj:
        return False, f"File is not a valid mmproj GGUF: {p.name}"
    return True, ""


def _resolve_attachment_mib(path_str: str, size_bytes_hint: int, fallback_mib: int) -> int:
    if size_bytes_hint and size_bytes_hint > 0:
        return max(1, int(math.ceil(size_bytes_hint / (1024 * 1024))))
    if path_str:
        try:
            st = Path(path_str).stat()
            if st.st_size >= 1024 * 1024:
                return max(1, int(math.ceil(st.st_size / (1024 * 1024))))
        except OSError:
            pass
    return fallback_mib


def _effective_kv_layer_count(model: GgufInfo) -> int:
    if model.kv_layer_count and model.kv_layer_count > 0:
        return int(model.kv_layer_count)
    total_blocks = int(model.block_count or 0)
    interval = int(model.full_attention_interval or 0)
    if interval > 1 and total_blocks > 0:
        return sum(1 for i in range(total_blocks) if (i + 1) % interval == 0)
    return total_blocks if total_blocks > 0 else 32


def _estimate_kv_cache_mib(config: LaunchConfig, model: GgufInfo | None) -> int:
    if model is None:
        return 0
    kv_layers = _effective_kv_layer_count(model)
    embd = model.embedding_length or 4096
    n_head = model.head_count or 32
    n_head_kv = model.head_count_kv or n_head
    fallback_dim = max(1, embd // max(1, n_head))
    # Prefer explicit attention.key_length / attention.value_length when present in GGUF.
    key_dim = int(model.key_length) if (model.key_length and model.key_length > 0) else fallback_dim
    val_dim = int(model.value_length) if (model.value_length and model.value_length > 0) else fallback_dim
    ctk, ctv = resolve_kv_pair(config.kv_quant)
    bpe_k = kv_bytes_per_element(ctk)
    bpe_v = kv_bytes_per_element(ctv)
    n_slots = max(1, int(config.n_parallel))
    slot_mult = 1 if (n_slots <= 1 or bool(config.kv_unified)) else n_slots
    ctx_per_slot = max(256, int(config.context_size))
    per_tok_per_layer = float(n_head_kv) * (float(key_dim) * bpe_k + float(val_dim) * bpe_v)

    # SWA-aware estimate (e.g. muse-glimmer 52L with 39 local SWA-2048 + 13 global layers).
    swa_win = int(getattr(model, "sliding_window", 0) or 0)
    swa_pat = list(getattr(model, "sliding_window_pattern", None) or [])
    arch_low = str(model.architecture or "").strip().lower()
    if swa_win > 0 and ctx_per_slot > swa_win:
        if swa_pat and len(swa_pat) >= kv_layers:
            pat = swa_pat[:kv_layers]
            n_swa = sum(1 for v in pat if v)
            n_full = kv_layers - n_swa
        elif arch_low.startswith("muse-glimmer") and kv_layers >= 4:
            # Matches muse-glimmer.cpp load_swa_pattern(ml, 4): [Local, Local, Local, Global] repeating.
            n_swa = sum(1 for il in range(kv_layers) if (il % 4) < 3)
            n_full = kv_layers - n_swa
        else:
            n_swa = 0
            n_full = kv_layers
        if n_swa > 0:
            total_tokens = float(n_full) * float(ctx_per_slot) + float(n_swa) * float(min(ctx_per_slot, swa_win))
            return int(math.ceil(total_tokens * float(slot_mult) * per_tok_per_layer / (1024 * 1024)))

    total_bytes = float(kv_layers) * float(ctx_per_slot) * float(slot_mult) * per_tok_per_layer
    return int(math.ceil(total_bytes / (1024 * 1024)))


def _estimate_recurrent_state_mib(config: LaunchConfig, model: GgufInfo | None) -> int:
    if model is None:
        return 0
    inner = int(model.ssm_inner_size or 0)
    state = int(model.ssm_state_size or 0)
    if inner <= 0 or state <= 0:
        return 0
    kv_layers = _effective_kv_layer_count(model)
    ssm_layers = max(0, int(model.block_count or 0) - kv_layers)
    if ssm_layers <= 0:
        return 0
    conv_k = int(model.ssm_conv_kernel or 4)
    per_slot_bytes = ssm_layers * (inner * state * 4 + inner * max(1, conv_k - 1) * 4)
    total_bytes = per_slot_bytes * max(1, int(config.n_parallel))
    return int(math.ceil(total_bytes / (1024 * 1024)))


def evaluate_kv_attendance_pool(
    config: LaunchConfig,
    active_devices: list[HipDevice],
    model: GgufInfo | None,
) -> tuple[bool, int, str, str]:
    """Check ``--kv-attendance-pool on`` eligibility and compute hot pool VRAM MiB.

    Mirrors ``llama-kv-region.cpp`` / ``_qsa_kv_pool_vram_bytes`` exactly:
    returns ``(eligible, pool_vram_mib, reason_zh, reason_en)``.
    """
    if model is None:
        return False, 0, "未选择模型", "No model selected"
    arch = str(model.architecture or "").strip().lower()
    if not arch.startswith("qwen4exp"):
        return (
            False,
            0,
            "当前模型非 Qwen4 稀疏注意力架构（qwen4exp），不支持 KV 内存分页",
            "Only qwen4exp (QSA sparse attention) models support KV host paging",
        )
    if len(active_devices) >= 2 and str(config.split_mode or "none").lower() == "tensor":
        return (
            False,
            0,
            "张量并行 (-sm tensor) 不支持 KV 内存分页，请改用层拆分或单卡",
            "Tensor parallel (-sm tensor) does not support KV host paging; use layer split or single GPU",
        )
    kv_layers = _effective_kv_layer_count(model)
    if kv_layers <= 0:
        return False, 0, "模型无全注意力层", "Model has no full-attention layers"
    pos_ratios = [int(r) for r in (model.compress_ratios or []) if int(r) > 0]
    if len(pos_ratios) != kv_layers or len(set(pos_ratios)) != 1:
        return (
            False,
            0,
            "各全注意力层的压缩比 (compress_ratios) 不一致或缺失",
            "Full-attention compress_ratios are missing or non-uniform",
        )

    page = pos_ratios[0]
    n_slots = max(1, int(config.n_parallel))
    ctx_per_slot = max(256, int(config.context_size))
    total_ctx = ctx_per_slot if (n_slots <= 1 or bool(config.kv_unified)) else (ctx_per_slot * n_slots)
    top_k = int(model.indexer_top_k or 0) or 2048
    width = min(total_ctx, top_k + page - 1)
    blocks_row = (width + page - 1) // page
    band = 8  # QSA_DECODE_BAND in qwen4exp.cpp
    cells = ((band * blocks_row * page + page - 1) // page) * page
    cells = min(total_ctx, cells)
    if total_ctx <= cells:
        return (
            False,
            0,
            f"当前总上下文 ({total_ctx}) 可全部装入热页池 ({cells})，无需启用分页",
            f"Total context ({total_ctx}) already fits in the hot pool ({cells}); paging not needed",
        )

    embd = model.embedding_length or 4096
    n_head = model.head_count or 32
    n_head_kv = model.head_count_kv or n_head
    fallback_dim = max(1, embd // max(1, n_head))
    key_dim = int(model.key_length) if (model.key_length and model.key_length > 0) else fallback_dim
    val_dim = int(model.value_length) if (model.value_length and model.value_length > 0) else fallback_dim
    ctk, ctv = resolve_kv_pair(config.kv_quant)
    bpe_k = kv_bytes_per_element(ctk)
    bpe_v = kv_bytes_per_element(ctv)

    n_pages = (cells + page - 1) // page
    n_blocks = (total_ctx + page - 1) // page
    pool_data = float(cells) * float(kv_layers) * float(n_head_kv) * (float(key_dim) * bpe_k + float(val_dim) * bpe_v)
    page_tbl = float(kv_layers) * (n_blocks * 4 + n_pages * 8 + 4096)
    pool_vram_mib = int(math.ceil((pool_data + page_tbl) / (1024 * 1024)))
    return True, pool_vram_mib, "", ""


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

    is_moe = bool(model and model.is_moe)
    if model is not None and (model.dense_and_emb_bytes > 0 or model.expert_bytes > 0):
        gpu_weights_bytes = max(0, int(model.dense_and_emb_bytes)) + max(0, int(model.expert_bytes))
        model_weights_mib = int(math.ceil(gpu_weights_bytes / (1024 * 1024)))
        ple_host_mib = int(math.ceil(max(0, int(model.ple_bytes)) / (1024 * 1024))) if model.ple_bytes > 0 else 0
        dense_mib = int(math.ceil(max(0, int(model.dense_and_emb_bytes)) / (1024 * 1024)))
    else:
        model_weights_mib = int(math.ceil((model.total_size_bytes or 0) / (1024 * 1024))) if model else 0
        ple_host_mib = 0
        dense_mib = int(round(model_weights_mib * c.moe_dense_fraction_estimate)) if is_moe else model_weights_mib

    kv_cache_mib = _estimate_kv_cache_mib(config, model)
    kv_pool_eligible, kv_pool_vram_mib, kv_pool_reason_zh, kv_pool_reason_en = evaluate_kv_attendance_pool(
        config,
        active_devices,
        model,
    )
    kv_pool_active = bool(config.kv_attendance_pool and kv_pool_eligible)
    kv_vram_mib = kv_pool_vram_mib if kv_pool_active else kv_cache_mib
    kv_ram_mib = kv_cache_mib if kv_pool_active else 0

    recurrent_state_mib = _estimate_recurrent_state_mib(config, model)
    scratch_mib = _estimate_compute_scratch_mib(config, c)

    dflash2_active = False
    dflash2_mib = 0
    if config.use_dflash2 and config.dflash2_draft_path:
        df_ok, _ = validate_dflash2_draft_path(config.dflash2_draft_path)
        if df_ok:
            dflash2_active = True
            weight_mib = _resolve_attachment_mib(
                config.dflash2_draft_path,
                int(config.dflash2_size_bytes or 0),
                c.mtp_draft_default_mib,
            )
            dflash2_mib = weight_mib + DFLASH2_RUNTIME_RESERVE_MIB

    mtp_mib = 0
    if not dflash2_active and config.use_mtp and config.mtp_draft_path:
        mtp_ok, _ = validate_mtp_draft_path(config.mtp_draft_path)
        if mtp_ok:
            mtp_mib = c.mtp_draft_default_mib

    mmproj_host_mib = 0
    mmproj_mib = 0
    if config.use_mmproj and config.mmproj_path:
        mm_ok, _ = validate_mmproj_path_if_present(config.mmproj_path)
        if mm_ok:
            mmproj_full_mib = _resolve_attachment_mib(
                config.mmproj_path,
                int(config.mmproj_size_bytes or 0),
                c.mmproj_default_mib,
            )
            if config.mmproj_host_weights:
                mmproj_mib = min(mmproj_full_mib, c.mmproj_host_weights_vram_mib) if mmproj_full_mib > 0 else 0
                mmproj_host_mib = max(0, mmproj_full_mib - mmproj_mib)
            else:
                mmproj_mib = mmproj_full_mib

    estimated_total = (
        model_weights_mib + kv_vram_mib + recurrent_state_mib + scratch_mib + mtp_mib + dflash2_mib + mmproj_mib
    )
    headroom = usable_vram_mib - estimated_total

    fixed_non_expert = (
        dense_mib + kv_vram_mib + recurrent_state_mib + scratch_mib + mtp_mib + dflash2_mib + mmproj_mib
    ) if is_moe else estimated_total

    wddm_shared_risk = False
    moe_spill_active = False
    host_spill_mib = 0
    rec_lme_gib: int | None = None
    ram_for_moe_mib = max(0, int(host_ram_available_mib) - kv_ram_mib - mmproj_host_mib)

    if total_vram_mib > 0 and estimated_total <= usable_vram_mib:
        fit_mode = "full_vram"
    elif is_moe and total_vram_mib > 0 and fixed_non_expert < usable_vram_mib:
        fit_mode = "moe_spill"
        moe_spill_active = True
        host_spill_mib = max(0, estimated_total - usable_vram_mib)
        if host_ram_available_mib > 0:
            host_cap_gib = int(math.floor((ram_for_moe_mib / 1024.0) * c.host_limit_frac))
            spill_gib = int(math.ceil(host_spill_mib / 1024.0))
            if host_cap_gib >= 1:
                rec_lme_gib = min(spill_gib, host_cap_gib)
    else:
        fit_mode = "oom_risk" if total_vram_mib > 0 else "full_vram"
        if total_vram_mib > 0:
            host_spill_mib = max(0, estimated_total - usable_vram_mib)
            wddm_shared_risk = True

    total_pinned_mib = host_spill_mib + kv_ram_mib + mmproj_host_mib
    host_ram_overflow = bool(host_ram_available_mib > 0 and total_pinned_mib > host_ram_available_mib)
    if host_ram_overflow:
        wddm_shared_risk = True
        fit_mode = "oom_risk"
    elif host_ram_available_mib > 0 and total_pinned_mib > host_ram_available_mib * c.host_warn_frac:
        wddm_shared_risk = True

    return VramBudget(
        total_vram_mib=total_vram_mib,
        per_card_reserve_mib=c.per_card_reserve_mib,
        usable_vram_mib=usable_vram_mib,
        model_weights_mib=model_weights_mib,
        kv_cache_mib=kv_cache_mib,
        compute_scratch_mib=scratch_mib,
        mtp_overhead_mib=mtp_mib,
        dflash2_overhead_mib=dflash2_mib,
        mmproj_overhead_mib=mmproj_mib,
        estimated_total_mib=estimated_total,
        headroom_mib=headroom,
        host_ram_available_mib=max(0, int(host_ram_available_mib)),
        estimated_host_spill_mib=host_spill_mib,
        fit_mode=fit_mode,
        recommended_lme_gib=rec_lme_gib,
        wddm_shared_risk=wddm_shared_risk,
        host_ram_overflow=host_ram_overflow,
        moe_spill_active=moe_spill_active,
        recurrent_state_mib=recurrent_state_mib,
        ple_host_mib=ple_host_mib,
        mmproj_host_mib=mmproj_host_mib,
        kv_unified=bool(config.kv_unified and max(1, int(config.n_parallel)) > 1),
        kv_vram_mib=kv_vram_mib,
        kv_ram_mib=kv_ram_mib,
        kv_pool_active=kv_pool_active,
        kv_pool_eligible=kv_pool_eligible,
        kv_pool_reason_zh=kv_pool_reason_zh,
        kv_pool_reason_en=kv_pool_reason_en,
    )


AUTO_KV_POOL_WEIGHT_RATIO = 0.60


def should_auto_enable_kv_pool(
    budget: VramBudget,
    *,
    weight_ratio_threshold: float = AUTO_KV_POOL_WEIGHT_RATIO,
) -> tuple[bool, int]:
    """Recommend auto-enabling `--kv-attendance-pool on` when GPU weights occupy a high VRAM share.

    Returns ``(should_enable, weight_pct)`` where ``weight_pct`` is the rounded integer
    percentage ``model_weights_mib / usable_vram_mib * 100``.
    """
    if budget.usable_vram_mib <= 0 or budget.model_weights_mib <= 0:
        return False, 0
    ratio = budget.model_weights_mib / float(budget.usable_vram_mib)
    pct = int(round(ratio * 100.0))
    if not budget.kv_pool_eligible:
        return False, pct
    return (ratio >= weight_ratio_threshold), pct
