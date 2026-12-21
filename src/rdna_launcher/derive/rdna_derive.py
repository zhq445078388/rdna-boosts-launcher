"""Final argv/env generator for RDNA-Boosts `llama-server.exe`."""
from __future__ import annotations

import math

from ..hardware.devices import HipDevice
from ..models.gguf import GgufInfo
from .budget import estimate_vram_budget
from .calibration import CalibrationConstants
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

    argv += ["-c", str(int(resolved.context_size))]
    _note(
        "-c",
        str(int(resolved.context_size)),
        f"上下文窗口长度（估算 KV 占用约 {budget.kv_cache_mib} MiB）。",
        f"Context length (estimated KV cache ~{budget.kv_cache_mib} MiB).",
    )

    argv += [
        "-b", str(int(resolved.batch_size)),
        "-ub", str(int(resolved.ubatch_size)),
        "-np", str(int(resolved.n_parallel)),
    ]
    _note(
        "-b/-ub/-np",
        f"{resolved.batch_size}/{resolved.ubatch_size}/{resolved.n_parallel}",
        "批处理大小、微批处理与并发槽位数。",
        "Logical batch size, physical ubatch size, and parallel slots.",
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

    # Diagonal KV quantization & Flash Attention
    kv_q = str(resolved.kv_quant or "f16").strip().lower()
    argv += ["-ctk", kv_q, "-ctv", kv_q]
    _note(
        "-ctk/-ctv",
        kv_q,
        f"对角 KV 缓存量化档位（K/V 均使用 {kv_q}）。",
        f"Diagonal KV cache quantization ({kv_q} for both K and V).",
    )

    if resolved.flash_attn or kv_q not in ("f16", "bf16"):
        argv += ["-fa", "on"]
        _note(
            "-fa",
            "on",
            "开启 Flash Attention 以降低长上下文显存并支持量化 KV。",
            "Enable Flash Attention for lower VRAM overhead and quantized KV support.",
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
        if resolved.cmoe_enabled or (model is not None and model.is_moe and budget.fit_mode == "moe_spill"):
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
                if req_gib <= 0:
                    warnings.append("Truncated lme_gib is 0; falling back to '-lme auto'.")
                    lme_mode = "auto"
                elif host_ram_gib > 0 and req_gib >= host_ram_gib:
                    warnings.append(
                        f"Requested -lme {req_gib} GiB >= available host RAM ({host_ram_gib:.1f} GiB). "
                        "Upstream llama-server refuses non-swappable pinned expert limits >= 100% of available RAM; "
                        "falling back to '-lme auto'."
                    )
                    lme_mode = "auto"
                else:
                    if host_ram_gib > 0 and req_gib >= host_ram_gib * c.host_warn_frac:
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
    if budget.fit_mode == "oom_risk":
        warnings.append(
            f"Estimated VRAM requirement ({budget.estimated_total_mib} MiB) exceeds usable VRAM "
            f"({budget.usable_vram_mib} MiB). Consider enabling -cmoe + -lme auto or lowering -c."
        )
    elif budget.wddm_shared_risk:
        warnings.append(
            f"Estimated host spill ({budget.estimated_host_spill_mib} MiB) approaches/exceeds available host RAM "
            f"({budget.host_ram_available_mib} MiB); WDDM shared memory thrashing may occur."
        )

    return DerivedPlan(
        argv=argv,
        env=env,
        budget=budget,
        notes=notes,
        warnings=warnings,
        resolved_config=resolved,
    )
