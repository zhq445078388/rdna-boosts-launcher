"""Device normalization, split-mode recommendations, and preset expansion."""
from __future__ import annotations

from dataclasses import replace

from ..hardware.devices import HipDevice
from ..models.gguf import GgufInfo
from .types import LaunchConfig, SplitMode


def normalize_devices(
    devices: list[HipDevice],
    selected_indices: list[int] | None,
) -> tuple[list[HipDevice], str | None]:
    """Resolve deduplicated GPU subset and optional `HIP_VISIBLE_DEVICES` string.

    Returns (active_devices, hip_visible_devices_or_None).
    Deduplicates `selected_indices` while preserving order so duplicate indices
    never double-count VRAM or emit repeated entries like `0,0`.
    """
    if not devices:
        return [], None
    all_ordered = sorted(devices, key=lambda d: d.index)
    if not selected_indices:
        return all_ordered, None
    by_idx = {d.index: d for d in all_ordered}
    chosen: list[HipDevice] = []
    seen: set[int] = set()
    for raw in selected_indices:
        idx = int(raw)
        if idx in by_idx and idx not in seen:
            seen.add(idx)
            chosen.append(by_idx[idx])
    if not chosen:
        return all_ordered, None
    full_order = [d.index for d in all_ordered]
    chosen_order = [d.index for d in chosen]
    if chosen_order == full_order:
        return chosen, None
    return chosen, ",".join(str(i) for i in chosen_order)


def is_heterogeneous_vram(active_devices: list[HipDevice]) -> bool:
    """Return True when multi-GPU VRAM capacities differ meaningfully (> max(256 MiB, 2%))."""
    if len(active_devices) < 2:
        return False
    vrams = [max(0, int(d.vram_total_mib or 0)) for d in active_devices]
    max_v = max(vrams)
    min_v = min(vrams)
    return max_v > 0 and (max_v - min_v) > max(256, 0.02 * max_v)


def compute_tensor_split_weights(active_devices: list[HipDevice]) -> list[float] | None:
    """Compute normalized proportional `-ts` weights based on total VRAM."""
    if len(active_devices) < 2:
        return None
    vrams = [max(1, int(d.vram_total_mib or 0)) for d in active_devices]
    if all(v == vrams[0] for v in vrams):
        return [round(1.0 / len(active_devices), 2) for _ in active_devices]
    total = float(sum(vrams))
    return [round(v / total, 3) for v in vrams]


def recommended_split_mode(
    active_devices: list[HipDevice],
    model: GgufInfo | None = None,
) -> tuple[SplitMode, str, str]:
    """Recommend split mode (`none`, `layer`, or `tensor`) with bilingual rationale."""
    if len(active_devices) <= 1:
        return (
            "none",
            "单 GPU 运行，无需跨卡拆分。",
            "Single GPU active; no multi-GPU splitting needed.",
        )
    if model is not None and model.is_moe:
        return (
            "layer",
            "多卡 MoE 推荐层拆分（-sm layer），降低跨卡 PCIe 同步开销并兼顾动态专家缓存。",
            "Layer split (-sm layer) is recommended for multi-GPU MoE to reduce cross-GPU PCIe sync overhead.",
        )
    return (
        "tensor",
        "多卡稠密模型推荐张量并行（-sm tensor），以提升解码带宽利用率。",
        "Tensor split (-sm tensor) is recommended for multi-GPU dense models to improve memory bandwidth utilization.",
    )


def apply_preset(
    config: LaunchConfig,
    active_devices: list[HipDevice],
    model: GgufInfo | None = None,
) -> LaunchConfig:
    """Expand preset defaults only for fields left unset/'auto' (honoring manual overrides)."""
    cfg = replace(config)
    num_gpus = len(active_devices)
    is_moe = bool(model.is_moe) if model is not None else False
    has_mtp = bool(model and model.nextn_predict_layers > 0)

    if cfg.preset == "full_vram_fast":
        if cfg.moe_offload_mode == "auto":
            cfg.moe_offload_mode = "none"
            cfg.cmoe_enabled = False
        if cfg.lme_mode == "auto":
            cfg.lme_mode = "off"
        if num_gpus >= 2 and cfg.split_mode == "none":
            cfg.split_mode = "tensor" if not is_moe else "layer"
    elif cfg.preset == "single_gpu_spill":
        if cfg.moe_offload_mode == "auto":
            cfg.moe_offload_mode = "cmoe"
            cfg.cmoe_enabled = True
    elif cfg.preset == "dual_gpu_moe":
        if num_gpus >= 2 and cfg.split_mode == "none":
            cfg.split_mode = "layer"
        if (
            cfg.tensor_split is None
            and num_gpus >= 2
            and cfg.split_mode in ("layer", "tensor")
            and is_heterogeneous_vram(active_devices)
        ):
            cfg.tensor_split = compute_tensor_split_weights(active_devices)
        if cfg.moe_offload_mode == "auto":
            cfg.moe_offload_mode = "cmoe"
            cfg.cmoe_enabled = True
    else:  # rdna_auto
        if num_gpus >= 2 and cfg.split_mode == "none":
            mode, _, _ = recommended_split_mode(active_devices, model)
            cfg.split_mode = mode
        elif num_gpus <= 1:
            cfg.split_mode = "none"
        if (
            cfg.tensor_split is None
            and num_gpus >= 2
            and cfg.split_mode in ("layer", "tensor")
            and is_heterogeneous_vram(active_devices)
        ):
            cfg.tensor_split = compute_tensor_split_weights(active_devices)
        if has_mtp and cfg.mtp_draft_path and not cfg.use_mtp:
            cfg.use_mtp = True

    return cfg
