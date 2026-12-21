"""Final argv/env generator for RDNA-Boosts `llama-server.exe`."""
from __future__ import annotations

import math

from ..hardware.devices import HipDevice
from ..models.gguf import GgufInfo
from .budget import estimate_vram_budget
from .calibration import CalibrationConstants, resolve_kv_pair
from .resolve import apply_preset, compute_tensor_split_weights, normalize_devices, recommended_split_mode
from .types import DerivedPlan, FlagExplanation, LaunchConfig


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
        else:
            ts = resolved.tensor_split or compute_tensor_split_weights(active_devices)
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
                avail_for_lme_gib = max(0.0, host_ram_gib - kv_ram_gib) if host_ram_gib > 0 else 0.0
                if req_gib <= 0:
                    warnings.append("Truncated lme_gib is 0; falling back to '-lme auto'.")
                    lme_mode = "auto"
                elif host_ram_gib > 0 and req_gib >= avail_for_lme_gib:
                    if kv_ram_gib > 0:
                        warnings.append(
                            f"Requested -lme {req_gib} GiB + pinned KV RAM ({kv_ram_gib:.1f} GiB) >= "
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
                    if host_ram_gib > 0 and (req_gib + kv_ram_gib) >= host_ram_gib * c.host_warn_frac:
                        if kv_ram_gib > 0:
                            warnings.append(
                                f"Requested -lme {req_gib} GiB + pinned KV RAM ({kv_ram_gib:.1f} GiB) is >= "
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

    # MTP speculative decoding
    if resolved.use_mtp and resolved.mtp_draft_path:
        spec_type = "draft-mtp-adaptive" if resolved.mtp_adaptive else "draft-mtp"
        argv += ["--spec-type", spec_type, "-md", resolved.mtp_draft_path]
        _note(
            "--spec-type/-md",
            spec_type,
            f"启用 MTP 投机解码（{spec_type}）并挂载独立草稿模型。",
            f"Enable MTP speculative decoding ({spec_type}) with standalone draft model.",
        )

    # Vision projector
    if resolved.use_mmproj and resolved.mmproj_path:
        argv += ["--mmproj", resolved.mmproj_path]
        _note(
            "--mmproj",
            resolved.mmproj_path,
            "挂载视觉投影权重（mmproj）以启用多模态输入。",
            "Attach vision projector (mmproj) for multimodal input.",
        )

    # Extra raw arguments
    if resolved.extra_args:
        argv.extend(str(a) for a in resolved.extra_args if str(a).strip())

    # Budget warnings
    total_pinned_mib = budget.estimated_host_spill_mib + budget.kv_ram_mib
    if budget.fit_mode == "oom_risk" and budget.estimated_total_mib > budget.usable_vram_mib:
        warnings.append(
            f"Estimated VRAM requirement ({budget.estimated_total_mib} MiB) exceeds usable VRAM "
            f"({budget.usable_vram_mib} MiB). Consider enabling -cmoe + -lme auto or lowering -c."
        )
    if budget.wddm_shared_risk or (
        budget.host_ram_available_mib > 0 and budget.kv_ram_mib > budget.host_ram_available_mib * c.host_warn_frac
    ):
        warnings.append(
            f"Estimated pinned host RAM ({total_pinned_mib} MiB: "
            f"MoE spill {budget.estimated_host_spill_mib} MiB + KV RAM {budget.kv_ram_mib} MiB) "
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
