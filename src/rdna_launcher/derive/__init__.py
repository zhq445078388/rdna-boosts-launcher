"""Pure-function RDNA-Boosts launch parameter derivation engine."""

from .budget import estimate_vram_budget
from .calibration import CalibrationConstants, KV_BYTES_PER_ELEMENT, load_calibration
from .oracle_bridge import (
    OracleResult,
    build_oracle_hardware_facts,
    build_oracle_model_facts,
    run_config_oracle,
)
from .rdna_derive import derive_launch_plan
from .resolve import apply_preset, normalize_devices, recommended_split_mode
from .types import (
    DerivedPlan,
    FlagExplanation,
    KvQuant,
    LaunchConfig,
    LazyMode,
    LmeMode,
    MoeExpertSeed,
    MoeHeatmapMode,
    MoeOffloadMode,
    OracleGoal,
    PresetId,
    SplitMode,
    VramBudget,
)

__all__ = [
    "CalibrationConstants",
    "DerivedPlan",
    "FlagExplanation",
    "KV_BYTES_PER_ELEMENT",
    "KvQuant",
    "LaunchConfig",
    "LazyMode",
    "LmeMode",
    "MoeExpertSeed",
    "MoeHeatmapMode",
    "MoeOffloadMode",
    "OracleGoal",
    "OracleResult",
    "PresetId",
    "SplitMode",
    "VramBudget",
    "apply_preset",
    "build_oracle_hardware_facts",
    "build_oracle_model_facts",
    "derive_launch_plan",
    "estimate_vram_budget",
    "load_calibration",
    "normalize_devices",
    "recommended_split_mode",
    "run_config_oracle",
]
