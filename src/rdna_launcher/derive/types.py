"""Typed dataclasses for RDNA-Boosts parameter derivation (zero legacy backends)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

PresetId = Literal["rdna_auto", "dual_gpu_moe", "single_gpu_spill", "full_vram_fast"]
SplitMode = Literal["none", "layer", "tensor"]
MoeOffloadMode = Literal["auto", "cmoe", "ncmoe", "none"]
LmeMode = Literal["auto", "mirror", "manual", "off"]
MoeExpertSeed = Literal["auto", "lazy", "eager", ""]
MoeHeatmapMode = Literal["off", "on", "load"]
LazyMode = Literal["", "on", "off"]
OracleGoal = Literal["balanced", "throughput", "low-mem", "latency"]
KvQuant = Literal[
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
]


@dataclass
class LaunchConfig:
    """User/preset configuration for a single RDNA-Boosts llama-server launch."""

    model_path: str
    preset: PresetId = "rdna_auto"

    # GPU selection & topology
    selected_devices: list[int] = field(default_factory=list)
    split_mode: SplitMode = "none"
    tensor_split: list[float] | None = None

    # MoE expert cache & host-resident pinned memory cap (-lme auto|mirror|<GiB>)
    moe_offload_mode: MoeOffloadMode = "auto"
    cmoe_enabled: bool = False
    lme_mode: LmeMode = "auto"
    # Integer GiB of non-swappable pinned host RAM spent on MoE experts not in VRAM.
    lme_gib: int | float | None = None
    # Deprecated legacy flag; never emitted alongside -lme (kept for schema compat).
    host_experts_pool: bool = False
    # Heatmap mode switch mapped to MOE_EXPERT_HEATMAP ("1" | "load" | "0").
    moe_heatmap_mode: MoeHeatmapMode = "on"
    # Optional custom heatmap sidecar directory mapped to MOE_EXPERT_HEATMAP_DIR.
    moe_heatmap_dir: str = ""
    moe_expert_seed: MoeExpertSeed = ""
    n_cpu_moe: int | None = None
    # Explicit TOTAL MoE expert cache budget in MiB across host-expert devices (--moe-cache-mib, min 64 MiB/device on r634+).
    moe_cache_mib: int | None = None

    # MTP / DFlash2 Speculative decoding & multimodal
    use_mtp: bool = False
    mtp_adaptive: bool = True
    mtp_draft_path: str = ""
    mtp_vocab_limit: int = 0
    mtp_vocab_balanced: bool = True
    mtp_vocab_fallback: bool = True
    use_dflash2: bool = False
    dflash2_draft_path: str = ""
    # 0 = unset (upstream default); 1..15 emits --spec-draft-n-max N (never --draft-max).
    dflash2_n_max: int = 0
    dflash2_size_bytes: int = 0
    use_mmproj: bool = False
    mmproj_path: str = ""
    mmproj_size_bytes: int = 0
    mmproj_host_weights: bool = False

    # KV cache & attention
    context_size: int = 32768
    kv_quant: KvQuant = "k8v4"
    flash_attn: bool = True
    batch_size: int = 2048
    ubatch_size: int = 512
    threads: int = 0
    lazy_mode: LazyMode = ""
    oracle_goal: OracleGoal = "balanced"
    n_parallel: int = 1
    kv_unified: bool = False
    kv_attendance_pool: bool = False
    # Universal sliding-window KV offload (--kv-window auto|<N>; "" = disabled).
    kv_window: str = ""

    # Server endpoint, extra args & extra env overrides
    host: str = "127.0.0.1"
    port: int = 8080
    extra_args: list[str] = field(default_factory=list)
    extra_env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FlagExplanation:
    flag: str
    value: str
    reason_zh: str
    reason_en: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VramBudget:
    total_vram_mib: int
    per_card_reserve_mib: int
    usable_vram_mib: int
    model_weights_mib: int
    kv_cache_mib: int
    compute_scratch_mib: int
    mtp_overhead_mib: int
    mmproj_overhead_mib: int
    estimated_total_mib: int
    headroom_mib: int
    host_ram_available_mib: int
    estimated_host_spill_mib: int
    fit_mode: Literal["full_vram", "moe_spill", "oom_risk"]
    dflash2_overhead_mib: int = 0
    # Recommended integer GiB for `-lme <N>` (non-swappable pinned host RAM).
    recommended_lme_gib: int | None = None
    wddm_shared_risk: bool = False
    host_ram_overflow: bool = False
    moe_spill_active: bool = False
    recurrent_state_mib: int = 0
    ple_host_mib: int = 0
    mmproj_host_mib: int = 0
    kv_unified: bool = False
    kv_vram_mib: int = 0
    kv_ram_mib: int = 0
    kv_pool_active: bool = False
    kv_pool_eligible: bool = False
    kv_pool_reason_zh: str = ""
    kv_pool_reason_en: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DerivedPlan:
    argv: list[str]
    env: dict[str, str]
    budget: VramBudget
    notes: list[FlagExplanation]
    warnings: list[str]
    resolved_config: LaunchConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "argv": list(self.argv),
            "env": dict(self.env),
            "budget": self.budget.to_dict(),
            "notes": [n.to_dict() for n in self.notes],
            "warnings": list(self.warnings),
            "resolved_config": self.resolved_config.to_dict(),
        }
