"""Final argv/env generator for RDNA-Boosts `llama-server.exe`."""
from __future__ import annotations

import math
import os
import re

from ..hardware.devices import HipDevice
from ..models.gguf import GgufInfo
from .budget import (
    estimate_vram_budget,
    validate_dflash2_draft_path,
    validate_mmproj_path_if_present,
    validate_mtp_draft_path,
)
from .calibration import CalibrationConstants, resolve_kv_pair
from .resolve import (
    apply_preset,
    compute_tensor_split_weights,
    is_heterogeneous_vram,
    normalize_devices,
    recommended_split_mode,
)
from .types import DerivedPlan, FlagExplanation, LaunchConfig

_MAX_KV_WINDOW = 2147483647
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$", re.ASCII)
MOE_CACHE_MIN_MIB_PER_DEVICE = 64


def moe_cache_min_total_mib(
    active_devices: list[HipDevice],
    tensor_split: list[float] | None = None,
) -> int:
    """Smallest `--moe-cache-mib` TOTAL that still gives every device >= 64 MiB.

    Upstream divides the TOTAL proportionally to the split weights, so the
    lightest device sets the floor: ceil(64 * sum(w) / min(w)). Falls back to
    64 * n_devices when weights are missing, mismatched, or non-positive.
    """
    n_devs = max(1, len(active_devices))
    floor_mib = MOE_CACHE_MIN_MIB_PER_DEVICE * n_devs
    if len(active_devices) < 2:
        return floor_mib
    weights = tensor_split if tensor_split is not None else compute_tensor_split_weights(active_devices)
    if not weights or len(weights) != len(active_devices):
        weights = compute_tensor_split_weights(active_devices)
    if not weights or len(weights) != len(active_devices):
        return floor_mib
    try:
        vals = [float(w) for w in weights]
    except (TypeError, ValueError):
        return floor_mib
    if any(not math.isfinite(w) or w <= 0.0 for w in vals):
        return floor_mib
    # Small epsilon so rounded equal weights (e.g. 0.33 x 3) do not ceil up by one MiB.
    split_aware = math.ceil(MOE_CACHE_MIN_MIB_PER_DEVICE * sum(vals) / min(vals) - 1e-6)
    return max(floor_mib, int(split_aware))


def derive_launch_plan(
    config: LaunchConfig,
    devices: list[HipDevice],
    model: GgufInfo | None = None,
    *,
    executable: str = "llama-server.exe",
    host_ram_available_mib: int = 0,
    cal: CalibrationConstants | None = None,
) -> DerivedPlan:
    """Derive complete CLI argv, environment overrides, VRAM budget, and explanations."""
    c = cal or CalibrationConstants()
    active_devices, hip_visible = normalize_devices(devices, config.selected_devices)
    resolved = apply_preset(config, active_devices, model)
    budget = estimate_vram_budget(
        resolved,
        active_devices,
        model,
        host_ram_available_mib=host_ram_available_mib,
        cal=c,
    )

    argv: list[str] = [executable]
    env: dict[str, str] = {}
    notes: list[FlagExplanation] = []
    warnings: list[str] = []

    def _note(flag: str, value: str, zh: str, en: str) -> None:
        notes.append(FlagExplanation(flag=flag, value=value, reason_zh=zh, reason_en=en))

    if hip_visible is not None:
        env["HIP_VISIBLE_DEVICES"] = hip_visible
        _note(
            "HIP_VISIBLE_DEVICES",
            hip_visible,
            f"仅向 ROCm/HIP 暴露选中的 GPU 序号：{hip_visible}。",
            f"Restrict visible ROCm/HIP GPUs to: {hip_visible}.",
        )

    argv += ["-m", resolved.model_path]
    _note("-m", resolved.model_path, "主 GGUF 模型路径。", "Primary GGUF model path.")

    argv += ["--host", resolved.host, "--port", str(int(resolved.port))]
    _note(
        "--host/--port",
        f"{resolved.host}:{resolved.port}",
        "llama-server OpenAI 兼容 API 监听地址。",
        "Listening endpoint for llama-server API.",
    )

    n_slots = max(1, int(resolved.n_parallel))
    ctx_per_slot = int(resolved.context_size)
    use_kvu = n_slots > 1 and bool(resolved.kv_unified)
    cli_ctx = ctx_per_slot if (n_slots <= 1 or use_kvu) else (ctx_per_slot * n_slots)

    argv += ["-c", str(cli_ctx)]
    if n_slots > 1 and not use_kvu:
        _note(
            "-c",
            str(cli_ctx),
            f"每槽独享上下文 {ctx_per_slot} × {n_slots} 槽 = 总池 {cli_ctx}（估算 KV 占用约 {budget.kv_cache_mib} MiB）。",
            f"Dedicated context {ctx_per_slot} × {n_slots} slots = {cli_ctx} total (estimated KV ~{budget.kv_cache_mib} MiB).",
        )
    elif use_kvu:
        _note(
            "-c",
            str(cli_ctx),
            f"多槽共享统一上下文池 {cli_ctx}（估算 KV 占用约 {budget.kv_cache_mib} MiB）。",
            f"Unified shared context pool {cli_ctx} across {n_slots} slots (estimated KV ~{budget.kv_cache_mib} MiB).",
        )
    else:
        _note(
            "-c",
            str(cli_ctx),
            f"上下文窗口长度（估算 KV 占用约 {budget.kv_cache_mib} MiB）。",
            f"Context length (estimated KV cache ~{budget.kv_cache_mib} MiB).",
        )

    argv += [
        "-b", str(int(resolved.batch_size)),
        "-ub", str(int(resolved.ubatch_size)),
        "-np", str(n_slots),
    ]
    _note(
        "-b/-ub/-np",
        f"{resolved.batch_size}/{resolved.ubatch_size}/{n_slots}",
        "批处理大小、微批处理与并发槽位数。",
        "Logical batch size, physical ubatch size, and parallel slots.",
    )

    n_threads = int(getattr(resolved, "threads", 0) or 0)
    if n_threads > 0:
        argv += ["-t", str(n_threads)]
        _note(
            "-t",
            str(n_threads),
            f"限制 CPU 推理线程数为 {n_threads}（为 GPU 中断预留物理核心）。",
            f"Set CPU inference thread count to {n_threads} (reserves cores for GPU IRQs).",
        )

    lazy_mode_val = str(getattr(resolved, "lazy_mode", "") or "").strip().lower()
    if lazy_mode_val in ("on", "off"):
        argv += ["--lazy-mode", lazy_mode_val]
        _note(
            "--lazy-mode",
            lazy_mode_val,
            (
                "关闭 mmap 懒加载以避免 PLE/专家冷缺页抖动。"
                if lazy_mode_val == "off"
                else "启用 mmap 懒加载以降低初始内存提交压力。"
            ),
            (
                "Disable mmap lazy loading to avoid cold page faults on PLE/experts."
                if lazy_mode_val == "off"
                else "Enable mmap lazy loading to reduce initial memory commit."
            ),
        )

    if use_kvu or (n_slots > 1 and budget.kv_pool_active):
        argv.append("-kvu")
        if budget.kv_pool_active and not use_kvu:
            argv += ["--kv-unified-per-slot", str(ctx_per_slot)]
            _note(
                "-kvu/--kv-unified-per-slot",
                str(ctx_per_slot),
                f"KV 内存分页需要单流统一池：已自动附加 -kvu，并通过 --kv-unified-per-slot {ctx_per_slot} 限制每槽上限（完整多槽 KV 驻留锁页内存）。",
                f"KV host paging requires a single unified stream: emitted -kvu with --kv-unified-per-slot {ctx_per_slot} (full per-slot KV stays in host RAM).",
            )
        else:
            _note(
                "-kvu",
                "enabled",
                "复用一个槽位：启用统一共享 KV 池，多槽共用 1 份 KV 显存以最小化显存占用。",
                "Unified shared KV pool (-kvu): all slots share 1× KV cache VRAM.",
            )

    if budget.kv_pool_active:
        argv += ["--kv-attendance-pool", "on"]
        _note(
            "--kv-attendance-pool",
            "on",
            f"KV 内存分页（稀疏页池）：显存仅留热页池约 {budget.kv_vram_mib} MiB，完整 KV（约 {budget.kv_ram_mib / 1024.0:.2f} GiB）驻留锁页系统内存。",
            f"KV host paging (attendance pool): keeps ~{budget.kv_vram_mib} MiB hot pool in VRAM and ~{budget.kv_ram_mib / 1024.0:.2f} GiB full KV in pinned host RAM.",
        )
    elif resolved.kv_attendance_pool and not budget.kv_pool_eligible:
        reason = budget.kv_pool_reason_zh or budget.kv_pool_reason_en or "not eligible"
        warnings.append(f"--kv-attendance-pool on skipped: {reason}")

    # Universal sliding-window KV offload (--kv-window auto|<N>); do NOT emit Linux-only LLAMA_KV_STAGE_HSA.
    raw_kv_window = str(resolved.kv_window or "").strip()
    if raw_kv_window:
        kvw_lower = raw_kv_window.lower()
        kvw_val: str | None = None
        if kvw_lower == "auto":
            kvw_val = "auto"
        elif raw_kv_window.isascii() and raw_kv_window.isdigit():
            n_kvw = int(raw_kv_window)
            if 0 < n_kvw <= _MAX_KV_WINDOW:
                kvw_val = str(n_kvw)
            else:
                warnings.append(
                    f"Invalid kv_window={resolved.kv_window!r} ignored; expected 'auto' or an integer in 1..{_MAX_KV_WINDOW}."
                )
        else:
            warnings.append(
                f"Invalid kv_window={resolved.kv_window!r} ignored; expected 'auto' or an integer in 1..{_MAX_KV_WINDOW}."
            )
        if kvw_val is not None:
            argv += ["--kv-window", kvw_val]
            _note(
                "--kv-window",
                kvw_val,
                f"启用通用滑动窗口 KV 卸载（--kv-window {kvw_val}）。",
                f"Enable universal sliding-window KV offload (--kv-window {kvw_val}).",
            )
            if kvw_val == "auto":
                warnings.append(
                    "--kv-window auto requires upstream --fit (which this launcher does not emit), "
                    "so llama-server will decline 'auto' and keep KV fully resident; specify an explicit positive integer instead."
                )
            if budget.kv_pool_active:
                warnings.append(
                    "Both --kv-attendance-pool on and --kv-window are set: upstream treats them as alternatives "
                    "and will decline one (use --kv-attendance-pool for qwen4exp sparse attention or --kv-window for universal sliding-window offload)."
                )

    # YaRN RoPE extension when requested context exceeds model native context_length
    native_ctx = int(model.context_length) if (model and model.context_length and model.context_length > 0) else 0
    if native_ctx > 0 and ctx_per_slot > native_ctx:
        factor = ctx_per_slot / float(native_ctx)
        factor_str = f"{factor:g}"
        argv += [
            "--rope-scaling", "yarn",
            "--rope-scale", factor_str,
            "--yarn-orig-ctx", str(native_ctx),
        ]
        _note(
            "--rope-scaling/--rope-scale/--yarn-orig-ctx",
            f"yarn/{factor_str}/{native_ctx}",
            f"请求上下文超出模型原生 {native_ctx}，已启用 YaRN 扩展 {factor_str} 倍。",
            f"Requested context exceeds native {native_ctx}; enabled YaRN {factor_str}x scaling.",
        )
        warnings.append(
            f"Context ({ctx_per_slot}) exceeds native context ({native_ctx}); "
            f"已启用 YaRN 扩展 {factor_str} 倍 (YaRN {factor_str}x)."
        )

    # Multi-GPU topology
    if len(active_devices) >= 2 and resolved.split_mode in ("layer", "tensor"):
        _, rec_zh, rec_en = recommended_split_mode(active_devices, model)
        argv += ["-sm", resolved.split_mode]
        _note("-sm", resolved.split_mode, rec_zh, rec_en)
        if resolved.tensor_split is not None and len(resolved.tensor_split) != len(active_devices):
            warnings.append(
                f"Custom tensor_split length ({len(resolved.tensor_split)}) does not match "
                f"active GPU count ({len(active_devices)}); falling back to proportional weights."
            )
            ts = compute_tensor_split_weights(active_devices)
        elif resolved.tensor_split is not None:
            ts = resolved.tensor_split
        else:
            # Equal-VRAM homogeneous multi-GPU: omit -ts (avoid r732 common_fit_params abort
            # "tensor_split already set by user"), matching config-oracle policy.
            ts = compute_tensor_split_weights(active_devices) if is_heterogeneous_vram(active_devices) else None
        if ts and len(ts) == len(active_devices):
            ts_str = ",".join(f"{w:g}" for w in ts)
            argv += ["-ts", ts_str]
            _note(
                "-ts",
                ts_str,
                "按各卡显存比例分配权重/层负载。",
                "Proportional per-GPU tensor/layer split weights.",
            )

    # KV cache quantization & Flash Attention
    ctk, ctv = resolve_kv_pair(resolved.kv_quant)
    argv += ["-ctk", ctk, "-ctv", ctv]
    kv_desc = ctk if ctk == ctv else f"K={ctk}, V={ctv}"
    _note(
        "-ctk/-ctv",
        f"{ctk}/{ctv}" if ctk != ctv else ctk,
        f"KV 缓存量化档位（{kv_desc}）。",
        f"KV cache quantization ({kv_desc}).",
    )

    # Flash Attention is always enabled on RDNA-Boosts.
    argv += ["-fa", "on"]
    _note(
        "-fa",
        "on",
        "RDNA-Boosts 始终启用 Flash Attention（降低长上下文显存并支持量化 KV）。",
        "Flash Attention is always enabled on RDNA-Boosts.",
    )

    # MoE offload strategy — explicit moe_offload_mode takes strict precedence over legacy cmoe_enabled
    use_cmoe = False
    use_ncmoe = False
    if resolved.moe_offload_mode == "none":
        pass
    elif resolved.moe_offload_mode == "ncmoe":
        if resolved.n_cpu_moe is not None:
            use_ncmoe = True
        else:
            warnings.append("moe_offload_mode='ncmoe' requested without n_cpu_moe; no -ncmoe flag emitted.")
    elif resolved.moe_offload_mode == "cmoe":
        use_cmoe = True
    else:  # "auto"
        if resolved.cmoe_enabled or (
            model is not None and model.is_moe and (budget.fit_mode == "moe_spill" or budget.moe_spill_active)
        ):
            use_cmoe = True

    if (use_cmoe or use_ncmoe) and model is not None and not model.is_moe:
        warnings.append(
            f"MoE offload mode ({'cmoe' if use_cmoe else 'ncmoe'}) ignored for dense model ({model.architecture or model.name})."
        )
        use_cmoe = False
        use_ncmoe = False

    if use_ncmoe and resolved.n_cpu_moe is not None:
        argv += ["-ncmoe", str(int(resolved.n_cpu_moe))]
        _note(
            "-ncmoe",
            str(int(resolved.n_cpu_moe)),
            f"经典模式：将 {int(resolved.n_cpu_moe)} 层 MoE 专家固定卸载到 CPU 内存。",
            f"Classic mode: pin {int(resolved.n_cpu_moe)} MoE layer(s) of experts to CPU RAM.",
        )
    elif use_cmoe:
        argv.append("-cmoe")
        _note(
            "-cmoe",
            "enabled",
            "启用 RDNA-Boosts 动态 MoE 专家卸载缓存，避免显存爆掉。",
            "Enable RDNA-Boosts dynamic MoE expert offloading cache to avoid VRAM OOM.",
        )

    # Host-resident pinned MoE expert limit (-lme auto|mirror|<integer GiB>)
    # NOTE: Never emit deprecated `--host-experts pool` alongside `-lme`, as upstream
    # `common/arg.cpp` resets `host_experts_limit_gib = 0` (auto) when `--host-experts pool` runs!
    if use_cmoe or use_ncmoe:
        if resolved.host_experts_pool:
            warnings.append(
                "Deprecated option host_experts_pool=True ignored: `--host-experts pool` clobbers "
                "`-lme <N>` back to `auto` in upstream llama.cpp; use `-lme auto|mirror|<GiB>` exclusively."
            )

        lme_mode = resolved.lme_mode
        host_ram_gib = (host_ram_available_mib / 1024.0) if host_ram_available_mib > 0 else 0.0

        if lme_mode == "manual":
            if resolved.lme_gib is None or resolved.lme_gib <= 0:
                warnings.append(
                    "lme_mode='manual' requires a positive integer lme_gib; falling back to '-lme auto'."
                )
                lme_mode = "auto"
            else:
                requested_raw = float(resolved.lme_gib)
                if not requested_raw.is_integer():
                    warnings.append(
                        f"lme_gib={resolved.lme_gib} is not an integer; upstream `-lme` requires integer GiB "
                        f"(truncating to {int(math.floor(requested_raw))} GiB)."
                    )
                req_gib = int(math.floor(requested_raw))
                kv_ram_gib = budget.kv_ram_mib / 1024.0
                mmproj_host_gib = budget.mmproj_host_mib / 1024.0
                pinned_other_gib = kv_ram_gib + mmproj_host_gib
                avail_for_lme_gib = max(0.0, host_ram_gib - pinned_other_gib) if host_ram_gib > 0 else 0.0
                if req_gib <= 0:
                    warnings.append("Truncated lme_gib is 0; falling back to '-lme auto'.")
                    lme_mode = "auto"
                elif host_ram_gib > 0 and req_gib >= avail_for_lme_gib:
                    if pinned_other_gib > 0:
                        pinned_label = (
                            "pinned KV/mmproj RAM"
                            if (kv_ram_gib > 0 and mmproj_host_gib > 0)
                            else ("pinned mmproj RAM" if mmproj_host_gib > 0 else "pinned KV RAM")
                        )
                        warnings.append(
                            f"Requested -lme {req_gib} GiB + {pinned_label} ({pinned_other_gib:.1f} GiB) >= "
                            f"available host RAM ({host_ram_gib:.1f} GiB); remaining RAM for -lme is "
                            f"{avail_for_lme_gib:.1f} GiB. Falling back to '-lme auto'."
                        )
                    else:
                        warnings.append(
                            f"Requested -lme {req_gib} GiB >= available host RAM ({host_ram_gib:.1f} GiB). "
                            "Upstream llama-server refuses non-swappable pinned expert limits >= 100% of available RAM; "
                            "falling back to '-lme auto'."
                        )
                    lme_mode = "auto"
                else:
                    if host_ram_gib > 0 and (req_gib + pinned_other_gib) >= host_ram_gib * c.host_warn_frac:
                        if pinned_other_gib > 0:
                            pinned_label = (
                                "pinned KV/mmproj RAM"
                                if (kv_ram_gib > 0 and mmproj_host_gib > 0)
                                else ("pinned mmproj RAM" if mmproj_host_gib > 0 else "pinned KV RAM")
                            )
                            warnings.append(
                                f"Requested -lme {req_gib} GiB + {pinned_label} ({pinned_other_gib:.1f} GiB) is >= "
                                f"{int(c.host_warn_frac * 100)}% of available host RAM ({host_ram_gib:.1f} GiB); "
                                "upstream accepts this with a warning."
                            )
                        else:
                            warnings.append(
                                f"Requested -lme {req_gib} GiB is >= {int(c.host_warn_frac * 100)}% of available host RAM "
                                f"({host_ram_gib:.1f} GiB); upstream accepts this with a warning."
                            )
                    argv += ["-lme", str(req_gib)]
                    _note(
                        "-lme",
                        str(req_gib),
                        f"将非显存 MoE 专家的不可换出锁定宿主内存上限设为 {req_gib} GiB。",
                        f"Cap non-swappable pinned host RAM for off-VRAM MoE experts to {req_gib} GiB.",
                    )

        if lme_mode == "mirror":
            argv += ["-lme", "mirror"]
            _note(
                "-lme",
                "mirror",
                "强制将全部非显存 MoE 专家镜像锁定在宿主内存（若超出可用内存由操作者自担风险）。",
                "Explicitly pin the entire off-VRAM MoE expert set in host RAM (covering mirror pool).",
            )
        elif lme_mode == "auto":
            argv += ["-lme", "auto"]
            rec_hint = f"（估算推荐上限约 {budget.recommended_lme_gib} GiB）" if budget.recommended_lme_gib else ""
            _note(
                "-lme",
                "auto",
                f"自动决策非显存 MoE 专家的不可换出锁定宿主内存上限{rec_hint}（默认可用内存 80%）。",
                "Automatically decide non-swappable pinned host RAM budget for off-VRAM MoE experts (~80% free RAM).",
            )

        # Expert heatmap environment variables:
        # MOE_EXPERT_HEATMAP accepts integer/mode switch ("1", "0", "load"), NOT a file path!
        # MOE_EXPERT_HEATMAP_DIR specifies an optional custom sidecar directory.
        if resolved.moe_heatmap_mode == "load":
            env["MOE_EXPERT_HEATMAP"] = "load"
            _note(
                "MOE_EXPERT_HEATMAP",
                "load",
                "只读加载既有专家热度图（不回写更新）。",
                "Load existing MoE expert heatmap read-only (frozen).",
            )
        elif resolved.moe_heatmap_mode == "on":
            env["MOE_EXPERT_HEATMAP"] = "1"
            _note(
                "MOE_EXPERT_HEATMAP",
                "1",
                "启用专家热度图读写以加速热专家预热命中。",
                "Enable MoE expert heatmap persistence (mode=1).",
            )
        elif resolved.moe_heatmap_mode == "off":
            env["MOE_EXPERT_HEATMAP"] = "0"
            _note(
                "MOE_EXPERT_HEATMAP",
                "0",
                "禁用专家热度图。",
                "Disable MoE expert heatmap.",
            )

        if resolved.moe_heatmap_dir:
            env["MOE_EXPERT_HEATMAP_DIR"] = resolved.moe_heatmap_dir
            _note(
                "MOE_EXPERT_HEATMAP_DIR",
                resolved.moe_heatmap_dir,
                "指定专家热度图侧车文件目录。",
                "Custom directory for MoE expert heatmap sidecar files.",
            )

        if resolved.moe_expert_seed in ("auto", "lazy", "eager"):
            env["MOE_EXPERT_SEED"] = resolved.moe_expert_seed
            _note(
                "MOE_EXPERT_SEED",
                resolved.moe_expert_seed,
                f"设置热专家预填充策略：{resolved.moe_expert_seed}。",
                f"Set MoE expert cache seeding strategy to '{resolved.moe_expert_seed}'.",
            )

    # Explicit TOTAL MoE expert cache budget (--moe-cache-mib, #640 / r634-r642:
    # sets MOE_EXPERT_CACHE_MIB_TOTAL divided proportionally across host-expert devices; >= 64 MiB/device or abort)
    if resolved.moe_cache_mib is not None:
        cache_mib = int(resolved.moe_cache_mib)
        if not (use_cmoe or use_ncmoe):
            warnings.append(
                f"moe_cache_mib={cache_mib} ignored: --moe-cache-mib is inert when MoE host-expert offload "
                "(-cmoe / -ncmoe) is inactive."
            )
        else:
            n_devs = max(1, len(active_devices))
            min_total_mib = moe_cache_min_total_mib(active_devices, resolved.tensor_split)
            if cache_mib < min_total_mib:
                per_dev_mib = cache_mib / float(n_devs)
                split_note = (
                    " split-aware: the lightest split share must still get 64 MiB"
                    if min_total_mib > 64 * n_devs
                    else ""
                )
                warnings.append(
                    f"moe_cache_mib={cache_mib} is a TOTAL across {n_devs} active device(s) "
                    f"(~{per_dev_mib:.1f} MiB/device avg), below the upstream minimum of 64 MiB/device "
                    f"(minimum total {min_total_mib} MiB for {n_devs} GPU(s){';' if split_note else ''}{split_note}; "
                    "upstream r634+ #640 aborts instead of clamping); --moe-cache-mib not emitted."
                )
            else:
                argv += ["--moe-cache-mib", str(cache_mib)]
                per_dev_avg = cache_mib / float(n_devs)
                if cache_mib < 2048 * n_devs:
                    _note(
                        "--moe-cache-mib",
                        str(cache_mib),
                        f"显式设置跨 {n_devs} 张宿主专家设备共享的 MoE 专家缓存总预算为 {cache_mib} MiB（按各设备宿主专家比例分配，均约 {per_dev_avg:.0f} MiB/卡，每卡须 ≥ 64 MiB；上游 r634+ #640 会优先按显式小份额调整 Slab 下限，仅当 Slab 路径仍无法承载时才回退至无 Slab 普通路径）。",
                        f"Explicitly set TOTAL MoE expert cache budget to {cache_mib} MiB across {n_devs} active device(s) (divided proportionally across host-expert devices, ~{per_dev_avg:.0f} MiB/device; each device requires >= 64 MiB). Upstream r634+ #640 follows explicit small shares and falls back to the plain (no-slab) path only if the slab path still cannot host it.",
                    )
                else:
                    _note(
                        "--moe-cache-mib",
                        str(cache_mib),
                        f"显式设置跨 {n_devs} 张宿主专家设备共享的 MoE 专家缓存总预算为 {cache_mib} MiB（按各设备宿主专家比例分配，每卡须 ≥ 64 MiB）。",
                        f"Explicitly set TOTAL MoE expert cache budget to {cache_mib} MiB across {n_devs} active device(s) (divided proportionally across host-expert devices; each device requires >= 64 MiB).",
                    )

    # Speculative decoding: DFlash2 (explicit, validated) or MTP (mutually exclusive)
    dflash2_emitted = False
    if resolved.use_dflash2:
        df_ok, df_err = validate_dflash2_draft_path(resolved.dflash2_draft_path)
        if df_ok:
            dflash2_emitted = True
            argv += ["--spec-type", "draft-dflash2", "-md", resolved.dflash2_draft_path]
            _note(
                "--spec-type/-md",
                "draft-dflash2",
                "启用 DFlash2 投机解码（draft-dflash2）并挂载已校验的草稿模型。",
                "Enable DFlash2 speculative decoding (draft-dflash2) with validated draft model.",
            )
            n_max_raw = int(resolved.dflash2_n_max or 0)
            if n_max_raw > 0:
                if n_max_raw > 15:
                    warnings.append(
                        f"dflash2_n_max={n_max_raw} exceeds upstream maximum of 15; clamping --spec-draft-n-max to 15."
                    )
                    n_max_raw = 15
                argv += ["--spec-draft-n-max", str(n_max_raw)]
                _note(
                    "--spec-draft-n-max",
                    str(n_max_raw),
                    f"设置 DFlash2 最大草稿步数为 {n_max_raw}（不使用已移除的 --draft-max）。",
                    f"Set DFlash2 max draft tokens to {n_max_raw} (never emits removed --draft-max).",
                )
            if resolved.use_mtp:
                warnings.append(
                    "Both DFlash2 and MTP were enabled; DFlash2 takes precedence and MTP flags were skipped to avoid duplicate --spec-type/-md."
                )
        else:
            warnings.append(
                f"DFlash2 disabled (falling back cleanly without draft model): {df_err}"
            )

    if not dflash2_emitted and resolved.use_mtp and resolved.mtp_draft_path:
        mtp_ok, mtp_err = validate_mtp_draft_path(resolved.mtp_draft_path)
        if not mtp_ok:
            warnings.append(
                f"MTP disabled (falling back cleanly without draft model): {mtp_err}"
            )
        else:
            spec_type = "draft-mtp-adaptive" if resolved.mtp_adaptive else "draft-mtp"
            argv += ["--spec-type", spec_type, "-md", resolved.mtp_draft_path]
            _note(
                "--spec-type/-md",
                spec_type,
                f"启用 MTP 投机解码（{spec_type}）并挂载独立草稿模型。",
                f"Enable MTP speculative decoding ({spec_type}) with standalone draft model.",
            )
            vocab_limit = int(resolved.mtp_vocab_limit or 0)
            if vocab_limit > 0:
                argv += ["--spec-draft-mtp-vocab", str(vocab_limit)]
                _note(
                    "--spec-draft-mtp-vocab",
                    str(vocab_limit),
                    f"限制 MTP 草稿头词表至多 {vocab_limit} 行（默认启用均衡子集；仅当 LLAMA_MTP_VOCAB_BALANCED=0 时退回旧版 id < {vocab_limit} 前缀规则，上游 r623+ #624）。",
                    f"Limit MTP draft head vocabulary to up to {vocab_limit} rows (script-balanced subset by default; legacy id < {vocab_limit} prefix only when LLAMA_MTP_VOCAB_BALANCED=0; upstream r623+ #624).",
                )
            if resolved.mtp_vocab_balanced is False:
                env["LLAMA_MTP_VOCAB_BALANCED"] = "0"
                _note(
                    "LLAMA_MTP_VOCAB_BALANCED",
                    "0",
                    "关闭 MTP 词表均衡分配（上游默认 1）。",
                    "Disable balanced MTP draft vocabulary partitioning (upstream default 1).",
                )
            if resolved.mtp_vocab_fallback is False:
                env["LLAMA_MTP_VOCAB_FALLBACK"] = "0"
                _note(
                    "LLAMA_MTP_VOCAB_FALLBACK",
                    "0",
                    "关闭 MTP 词表截断未命中时的完整词表回退（上游默认 1）。",
                    "Disable full-vocab fallback on MTP truncated-vocab miss (upstream default 1).",
                )

    # Vision projector
    if resolved.use_mmproj and resolved.mmproj_path:
        mm_ok, mm_err = validate_mmproj_path_if_present(resolved.mmproj_path)
        if not mm_ok:
            warnings.append(
                f"Vision projector (--mmproj) skipped (falling back to text-only): {mm_err}"
            )
        else:
            argv += ["--mmproj", resolved.mmproj_path]
            _note(
                "--mmproj",
                resolved.mmproj_path,
                "挂载视觉投影权重（mmproj）以启用多模态输入。",
                "Attach vision projector (mmproj) for multimodal input.",
            )
            if resolved.mmproj_host_weights:
                argv.append("--mmproj-host-weights")
                if budget.mmproj_overhead_mib > 0:
                    _note(
                        "--mmproj-host-weights",
                        "enabled",
                        f"将视觉投影权重驻留系统内存，显存仅保留约 {budget.mmproj_overhead_mib} MiB 用于暂存/归一化与工作区（PR #647 / 上游 r641+）。",
                        f"Keep vision projector weights in host RAM, reserving ~{budget.mmproj_overhead_mib} MiB VRAM for staging/norm/bias/workspace (PR #647 / upstream r641+).",
                    )
                else:
                    _note(
                        "--mmproj-host-weights",
                        "enabled",
                        "将视觉投影权重驻留系统内存，以降低显存占用（PR #647 / 上游 r641+）。",
                        "Keep vision projector weights in host RAM to reduce VRAM usage (PR #647 / upstream r641+).",
                    )

    # Extra raw arguments (filter invalid items & conflicting flags already set structurally)
    if resolved.extra_args:
        has_threads = n_threads > 0
        has_lazy = lazy_mode_val in ("on", "off")
        raw_list = list(resolved.extra_args)
        i = 0
        while i < len(raw_list):
            raw_arg = raw_list[i]
            i += 1
            if not isinstance(raw_arg, str):
                continue
            tok = raw_arg.strip()
            if not tok or "\x00" in tok:
                continue
            if has_threads and tok in ("-t", "--threads"):
                warnings.append(
                    f"Skipped conflicting extra_args flag {tok!r} because structured threads={n_threads} is set."
                )
                if i < len(raw_list) and isinstance(raw_list[i], str):
                    nxt = raw_list[i].strip()
                    if nxt and not nxt.startswith("-"):
                        i += 1
                continue
            if has_threads and (tok.startswith("--threads=") or (tok.startswith("-t=") and len(tok) > 3)):
                warnings.append(
                    f"Skipped conflicting extra_args flag {tok!r} because structured threads={n_threads} is set."
                )
                continue
            if has_lazy and tok == "--lazy-mode":
                warnings.append(
                    f"Skipped conflicting extra_args flag {tok!r} because structured lazy_mode={lazy_mode_val!r} is set."
                )
                if i < len(raw_list) and isinstance(raw_list[i], str):
                    nxt = raw_list[i].strip()
                    if nxt and not nxt.startswith("-"):
                        i += 1
                continue
            if has_lazy and tok.startswith("--lazy-mode="):
                warnings.append(
                    f"Skipped conflicting extra_args flag {tok!r} because structured lazy_mode={lazy_mode_val!r} is set."
                )
                continue
            argv.append(tok)

    # Generic extra environment variable passthrough (applied after derived env vars so user overrides win)
    if resolved.extra_env:
        if not isinstance(resolved.extra_env, dict):
            warnings.append(
                f"Invalid extra_env of type {type(resolved.extra_env).__name__} ignored; expected dict[str, str]."
            )
        else:
            for raw_key, raw_val in resolved.extra_env.items():
                key = str(raw_key).strip()
                if not key:
                    continue
                if not _ENV_KEY_RE.fullmatch(key):
                    warnings.append(
                        f"Invalid extra_env key {key!r} ignored; must match ^[A-Za-z_][A-Za-z0-9_]*$."
                    )
                    continue
                val = "" if raw_val is None else str(raw_val).strip()
                if not val:
                    continue
                if "\x00" in val:
                    warnings.append(
                        f"Invalid extra_env value for {key!r} containing NUL byte ignored."
                    )
                    continue

                existing_key: str | None = None
                if key in env:
                    existing_key = key
                elif os.name == "nt":
                    key_upper = key.upper()
                    for ek in list(env.keys()):
                        if ek.upper() == key_upper:
                            existing_key = ek
                            break

                overridden = existing_key is not None
                target_key = existing_key if existing_key is not None else key
                env[target_key] = val

                if overridden:
                    notes = [
                        FlagExplanation(
                            flag=n.flag,
                            value=n.value,
                            reason_zh=f"[已被 extra_env 覆盖] {n.reason_zh}",
                            reason_en=f"[Superseded by extra_env] {n.reason_en}",
                        )
                        if (n.flag == target_key or (os.name == "nt" and n.flag.upper() == target_key.upper()))
                        else n
                        for n in notes
                    ]
                    _note(
                        target_key,
                        val,
                        f"用户自定义环境变量覆盖（extra_env）：将 {target_key} 设为 {val}。",
                        f"User custom environment override (extra_env): set {target_key}={val}.",
                    )
                else:
                    _note(
                        target_key,
                        val,
                        f"用户自定义环境变量透传（extra_env）：设置 {target_key}={val}。",
                        f"User custom environment passthrough (extra_env): set {target_key}={val}.",
                    )

                if target_key.upper() == "HIP_VISIBLE_DEVICES":
                    warnings.append(
                        f"extra_env sets HIP_VISIBLE_DEVICES={val!r}, overriding launcher GPU device selection."
                    )

    # Budget warnings
    total_pinned_mib = budget.estimated_host_spill_mib + budget.kv_ram_mib + budget.mmproj_host_mib
    if budget.fit_mode == "oom_risk" and budget.estimated_total_mib > budget.usable_vram_mib:
        warnings.append(
            f"Estimated VRAM requirement ({budget.estimated_total_mib} MiB) exceeds usable VRAM "
            f"({budget.usable_vram_mib} MiB). Consider enabling -cmoe + -lme auto or lowering -c."
        )
    if budget.wddm_shared_risk or (
        budget.host_ram_available_mib > 0 and total_pinned_mib > budget.host_ram_available_mib * c.host_warn_frac
    ):
        ram_parts = [
            f"MoE spill {budget.estimated_host_spill_mib} MiB",
            f"KV RAM {budget.kv_ram_mib} MiB",
        ]
        if budget.mmproj_host_mib > 0:
            ram_parts.append(f"mmproj host {budget.mmproj_host_mib} MiB")
        warnings.append(
            f"Estimated pinned host RAM ({total_pinned_mib} MiB: {' + '.join(ram_parts)}) "
            f"approaches/exceeds available host RAM ({budget.host_ram_available_mib} MiB); "
            "WDDM shared memory thrashing may occur."
        )

    return DerivedPlan(
        argv=argv,
        env=env,
        budget=budget,
        notes=notes,
        warnings=warnings,
        resolved_config=resolved,
    )
