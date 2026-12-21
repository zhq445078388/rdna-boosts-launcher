from __future__ import annotations

import unittest
from pathlib import Path

from rdna_launcher.derive.rdna_derive import derive_launch_plan
from rdna_launcher.derive.types import LaunchConfig
from rdna_launcher.hardware.devices import HipDevice
from rdna_launcher.models.gguf import GgufInfo


def _r9700(index: int = 0) -> HipDevice:
    return HipDevice(
        id=f"ROCm{index}",
        index=index,
        name="AMD Radeon AI PRO R9700",
        arch="gfx1201",
        vram_total_mib=32768,
        vram_free_mib=31500,
    )


def _moe_model(
    size_gib: float = 48.0,
    nextn: int = 1,
    key_length: int | None = None,
    value_length: int | None = None,
) -> GgufInfo:
    return GgufInfo(
        path=Path("model-Q4_K_M.gguf"),
        architecture="qwen3moe",
        name="TestMoE",
        quant_label="Q4_K_M",
        block_count=48,
        context_length=131072,
        embedding_length=4096,
        head_count=32,
        head_count_kv=4,
        key_length=key_length,
        value_length=value_length,
        expert_count=128,
        expert_used_count=8,
        is_moe=True,
        nextn_predict_layers=nextn,
        total_size_bytes=int(size_gib * (1024 ** 3)),
    )


def _dense_model(size_gib: float = 16.0) -> GgufInfo:
    return GgufInfo(
        path=Path("dense-Q4_K_M.gguf"),
        architecture="qwen2",
        name="TestDense",
        quant_label="Q4_K_M",
        block_count=40,
        context_length=65536,
        embedding_length=5120,
        head_count=40,
        head_count_kv=8,
        is_moe=False,
        total_size_bytes=int(size_gib * (1024 ** 3)),
    )


class TestDeriveEngine(unittest.TestCase):
    def test_single_gpu_spill_lme_auto_no_host_experts_pool_and_heatmap_env(self) -> None:
        # P0-1, P0-2, P0-3 regression test
        cfg = LaunchConfig(
            model_path="moe.gguf",
            preset="single_gpu_spill",
            context_size=32768,
            kv_quant="q8_0",
            use_mtp=True,
            mtp_adaptive=True,
            mtp_draft_path="mtp.gguf",
            use_mmproj=True,
            mmproj_path="mmproj.gguf",
            host_experts_pool=True,  # legacy deprecated flag must NOT emit --host-experts pool
            moe_heatmap_mode="on",
            moe_heatmap_dir="C:/heatmaps",
            moe_expert_seed="lazy",
        )
        plan = derive_launch_plan(cfg, [_r9700(0)], _moe_model(48.0), host_ram_available_mib=65536)
        self.assertNotIn("-sm", plan.argv)
        self.assertIn("-cmoe", plan.argv)
        self.assertIn("-lme", plan.argv)
        self.assertEqual(plan.argv[plan.argv.index("-lme") + 1], "auto")
        # P0-2: never emit deprecated --host-experts pool
        self.assertNotIn("--host-experts", plan.argv)
        self.assertTrue(any("deprecated" in w.lower() for w in plan.warnings))
        # P0-3: MOE_EXPERT_HEATMAP is mode switch ("1"), dir goes to MOE_EXPERT_HEATMAP_DIR
        self.assertEqual(plan.env.get("MOE_EXPERT_HEATMAP"), "1")
        self.assertEqual(plan.env.get("MOE_EXPERT_HEATMAP_DIR"), "C:/heatmaps")
        self.assertEqual(plan.env.get("MOE_EXPERT_SEED"), "lazy")
        self.assertEqual(plan.budget.fit_mode, "moe_spill")
        self.assertIsNotNone(plan.budget.recommended_lme_gib)
        self.assertLess(plan.budget.recommended_lme_gib or 0, 64)

    def test_lme_manual_gib_and_mirror_and_ram_guardrails(self) -> None:
        # P0-1: manual GiB accepted when < host RAM
        cfg = LaunchConfig(
            model_path="moe.gguf",
            preset="dual_gpu_moe",
            lme_mode="manual",
            lme_gib=24,
            moe_heatmap_mode="load",
            moe_expert_seed="auto",  # P2-6
        )
        plan = derive_launch_plan(cfg, [_r9700(0), _r9700(1)], _moe_model(80.0), host_ram_available_mib=128 * 1024)
        self.assertEqual(plan.argv[plan.argv.index("-sm") + 1], "layer")
        self.assertIn("-ts", plan.argv)
        self.assertEqual(plan.argv[plan.argv.index("-lme") + 1], "24")
        self.assertNotIn("--host-experts", plan.argv)
        self.assertEqual(plan.env.get("MOE_EXPERT_HEATMAP"), "load")
        self.assertEqual(plan.env.get("MOE_EXPERT_SEED"), "auto")

        # P0-1: refuse numeric -lme >= 100% of host RAM -> fallback to auto + warning
        cfg_over = LaunchConfig(
            model_path="moe.gguf",
            preset="single_gpu_spill",
            lme_mode="manual",
            lme_gib=64,
        )
        plan_over = derive_launch_plan(cfg_over, [_r9700(0)], _moe_model(48.0), host_ram_available_mib=64 * 1024)
        self.assertEqual(plan_over.argv[plan_over.argv.index("-lme") + 1], "auto")
        self.assertTrue(any("100%" in w or ">= available host ram" in w.lower() for w in plan_over.warnings))

        # P0-1: float GiB truncated to integer with warning
        cfg_float = LaunchConfig(
            model_path="moe.gguf",
            preset="single_gpu_spill",
            lme_mode="manual",
            lme_gib=18.7,
        )
        plan_float = derive_launch_plan(cfg_float, [_r9700(0)], _moe_model(48.0), host_ram_available_mib=64 * 1024)
        self.assertEqual(plan_float.argv[plan_float.argv.index("-lme") + 1], "18")
        self.assertTrue(any("integer" in w.lower() for w in plan_float.warnings))

        # P0-1: mirror mode
        cfg_mirror = LaunchConfig(
            model_path="moe.gguf",
            preset="single_gpu_spill",
            lme_mode="mirror",
            moe_heatmap_mode="off",
        )
        plan_mirror = derive_launch_plan(cfg_mirror, [_r9700(0)], _moe_model(48.0), host_ram_available_mib=64 * 1024)
        self.assertEqual(plan_mirror.argv[plan_mirror.argv.index("-lme") + 1], "mirror")
        self.assertEqual(plan_mirror.env.get("MOE_EXPERT_HEATMAP"), "0")

    def test_override_precedence_dedup_and_warnings(self) -> None:
        # P1-3: explicit moe_offload_mode='ncmoe' beats legacy cmoe_enabled=True
        cfg_ncmoe = LaunchConfig(
            model_path="moe.gguf",
            preset="single_gpu_spill",
            moe_offload_mode="ncmoe",
            n_cpu_moe=12,
            cmoe_enabled=True,
            lme_mode="manual",
            lme_gib=None,  # should warn & fallback to auto
        )
        plan_ncmoe = derive_launch_plan(cfg_ncmoe, [_r9700(0)], _moe_model(48.0), host_ram_available_mib=64 * 1024)
        self.assertIn("-ncmoe", plan_ncmoe.argv)
        self.assertNotIn("-cmoe", plan_ncmoe.argv)
        self.assertEqual(plan_ncmoe.argv[plan_ncmoe.argv.index("-lme") + 1], "auto")
        self.assertTrue(any("lme_mode='manual'" in w for w in plan_ncmoe.warnings))

        # P1-3: explicit moe_offload_mode='none' beats cmoe_enabled=True
        cfg_none = LaunchConfig(
            model_path="moe.gguf",
            preset="single_gpu_spill",
            moe_offload_mode="none",
            cmoe_enabled=True,
        )
        plan_none = derive_launch_plan(cfg_none, [_r9700(0)], _moe_model(48.0))
        self.assertNotIn("-cmoe", plan_none.argv)
        self.assertNotIn("-ncmoe", plan_none.argv)

        # P1-3: duplicate selected_devices deduplicated; mismatched -ts warns
        cfg_dup = LaunchConfig(
            model_path="dense.gguf",
            preset="rdna_auto",
            selected_devices=[0, 0, 2, 2],
            tensor_split=[0.2, 0.3, 0.5],  # wrong len for 2 unique GPUs
        )
        plan_dup = derive_launch_plan(cfg_dup, [_r9700(0), _r9700(1), _r9700(2)], _dense_model(24.0))
        self.assertEqual(plan_dup.env.get("HIP_VISIBLE_DEVICES"), "0,2")
        self.assertEqual(plan_dup.budget.total_vram_mib, 65536)
        self.assertTrue(any("tensor_split length" in w for w in plan_dup.warnings))

    def test_explicit_kv_key_value_lengths_in_budget(self) -> None:
        # P2-6: explicit key_length/value_length differ from embd // head_count (128)
        m_default = _moe_model(20.0, key_length=None, value_length=None)
        m_custom = _moe_model(20.0, key_length=256, value_length=256)
        cfg = LaunchConfig(model_path="moe.gguf", context_size=16384, kv_quant="f16")
        b_def = derive_launch_plan(cfg, [_r9700(0)], m_default).budget
        b_cus = derive_launch_plan(cfg, [_r9700(0)], m_custom).budget
        self.assertEqual(b_cus.kv_cache_mib, b_def.kv_cache_mib * 2)

    def test_full_vram_fast_preset_and_oom_warning(self) -> None:
        cfg = LaunchConfig(model_path="dense.gguf", preset="full_vram_fast")
        ok_plan = derive_launch_plan(cfg, [_r9700(0)], _dense_model(12.0))
        self.assertEqual(ok_plan.budget.fit_mode, "full_vram")
        self.assertNotIn("-cmoe", ok_plan.argv)

        oom_plan = derive_launch_plan(cfg, [_r9700(0)], _dense_model(48.0))
        self.assertEqual(oom_plan.budget.fit_mode, "oom_risk")
        self.assertTrue(len(oom_plan.warnings) >= 1)


if __name__ == "__main__":
    unittest.main()
