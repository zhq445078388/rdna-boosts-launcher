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

    def test_kv_tiers_yarn_unified_kv_and_ple_exclusion(self) -> None:
        from rdna_launcher.derive.calibration import normalize_kv_tier_code, resolve_kv_pair

        self.assertEqual(resolve_kv_pair("fp16"), ("f16", "f16"))
        self.assertEqual(resolve_kv_pair("k8v8"), ("q8_0", "q8_0"))
        self.assertEqual(resolve_kv_pair("q8_0"), ("q8_0", "q8_0"))
        self.assertEqual(resolve_kv_pair("k8v4"), ("q8_0", "q4_0"))
        self.assertEqual(resolve_kv_pair("k4v4"), ("q4_0", "q4_0"))
        self.assertEqual(resolve_kv_pair("q4_0"), ("q4_0", "q4_0"))
        self.assertEqual(resolve_kv_pair("q5_1"), ("q5_1", "q5_1"))
        self.assertEqual(normalize_kv_tier_code("q8_0"), "k8v8")
        self.assertEqual(normalize_kv_tier_code("q4_0"), "k4v4")
        self.assertEqual(normalize_kv_tier_code("f16"), "fp16")

        # Model like Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S (51.04 GiB GPU + 26.82 GiB PLE, native 256K)
        flash = GgufInfo(
            path=Path("flash.gguf"),
            architecture="qwen4exp",
            block_count=48,
            full_attention_interval=4,
            kv_layer_count=12,
            context_length=262144,
            embedding_length=2560,
            head_count=24,
            head_count_kv=2,
            key_length=256,
            value_length=256,
            expert_count=512,
            expert_used_count=10,
            is_moe=True,
            ssm_inner_size=6144,
            ssm_state_size=128,
            ssm_conv_kernel=4,
            dense_and_emb_bytes=int(4.20 * 1024 ** 3),
            expert_bytes=int(46.84 * 1024 ** 3),
            ple_bytes=int(26.82 * 1024 ** 3),
            total_size_bytes=int(77.86 * 1024 ** 3),
        )
        # Default kv_unified=False -> no -kvu, -c = ctx * np, KV scaled by np
        cfg_ded = LaunchConfig(model_path="flash.gguf", context_size=262144, kv_quant="k8v4", n_parallel=4)
        self.assertFalse(cfg_ded.kv_unified)
        plan_ded = derive_launch_plan(cfg_ded, [_r9700(0), _r9700(1)], flash, host_ram_available_mib=128 * 1024)
        self.assertNotIn("-kvu", plan_ded.argv)
        self.assertEqual(plan_ded.argv[plan_ded.argv.index("-c") + 1], str(262144 * 4))
        self.assertEqual(plan_ded.argv[plan_ded.argv.index("-ctk") + 1], "q8_0")
        self.assertEqual(plan_ded.argv[plan_ded.argv.index("-ctv") + 1], "q4_0")
        self.assertNotIn("--rope-scaling", plan_ded.argv)
        self.assertGreater(plan_ded.budget.ple_host_mib, 27000)
        self.assertGreater(plan_ded.budget.recurrent_state_mib, 0)
        self.assertEqual(plan_ded.budget.model_weights_mib, 52265)

        # kv_unified=True + 1M on 256K native -> -kvu, -c 1048576, 1x KV, YaRN 4x flags!
        cfg_uni = LaunchConfig(
            model_path="flash.gguf",
            context_size=1048576,
            kv_quant="k8v4",
            n_parallel=16,
            kv_unified=True,
        )
        plan_uni = derive_launch_plan(cfg_uni, [_r9700(0), _r9700(1)], flash, host_ram_available_mib=128 * 1024)
        self.assertIn("-kvu", plan_uni.argv)
        self.assertEqual(plan_uni.argv[plan_uni.argv.index("-c") + 1], "1048576")
        self.assertEqual(plan_uni.argv[plan_uni.argv.index("-np") + 1], "16")
        self.assertEqual(plan_uni.argv[plan_uni.argv.index("--rope-scaling") + 1], "yarn")
        self.assertEqual(plan_uni.argv[plan_uni.argv.index("--rope-scale") + 1], "4")
        self.assertEqual(plan_uni.argv[plan_uni.argv.index("--yarn-orig-ctx") + 1], "262144")
        self.assertTrue(plan_uni.budget.kv_unified)
        # 16 slots unified @ 1M has exact same KV VRAM as 4 slots dedicated @ 256K!
        self.assertEqual(plan_uni.budget.kv_cache_mib, plan_ded.budget.kv_cache_mib)

        # Native 1M model (Qwen4-35B-A3B) @ 1M -> NO YaRN flags!
        q4 = GgufInfo(
            path=Path("q4.gguf"),
            architecture="qwen4exp",
            block_count=40,
            full_attention_interval=4,
            kv_layer_count=10,
            context_length=1048576,
            embedding_length=2048,
            head_count=16,
            head_count_kv=2,
            key_length=256,
            value_length=256,
            is_moe=True,
            dense_and_emb_bytes=int(3.02 * 1024 ** 3),
            expert_bytes=int(16.88 * 1024 ** 3),
            ple_bytes=int(10.73 * 1024 ** 3),
            total_size_bytes=int(30.63 * 1024 ** 3),
        )
        plan_q4 = derive_launch_plan(
            LaunchConfig(model_path="q4.gguf", context_size=1048576, kv_quant="k8v8", n_parallel=1),
            [_r9700(0), _r9700(1)],
            q4,
        )
        self.assertNotIn("--rope-scaling", plan_q4.argv)
        self.assertEqual(plan_q4.budget.fit_mode, "full_vram")
        self.assertIsNone(plan_q4.budget.recommended_lme_gib)

    def test_kv_attendance_pool_eligibility_budget_and_cli(self) -> None:
        q4 = GgufInfo(
            path=Path("q4.gguf"),
            architecture="qwen4exp",
            block_count=40,
            full_attention_interval=4,
            kv_layer_count=10,
            context_length=1048576,
            embedding_length=2048,
            head_count=16,
            head_count_kv=2,
            key_length=256,
            value_length=256,
            is_moe=True,
            compress_ratios=[4 if (i + 1) % 4 == 0 else 0 for i in range(40)],
            indexer_top_k=2048,
            dense_and_emb_bytes=int(3.02 * 1024 ** 3),
            expert_bytes=int(16.88 * 1024 ** 3),
            ple_bytes=int(10.73 * 1024 ** 3),
            total_size_bytes=int(30.63 * 1024 ** 3),
        )
        # 1) 1M single-slot on single R9700 -> eligible, kv_vram_mib < 250 MiB, kv_ram_mib == full KV
        p_pool = derive_launch_plan(
            LaunchConfig(
                model_path="q4.gguf",
                context_size=1048576,
                kv_quant="k8v4",
                n_parallel=1,
                kv_attendance_pool=True,
            ),
            [_r9700(0)],
            q4,
            host_ram_available_mib=64 * 1024,
        )
        self.assertTrue(p_pool.budget.kv_pool_eligible)
        self.assertTrue(p_pool.budget.kv_pool_active)
        self.assertLess(p_pool.budget.kv_vram_mib, 250)
        self.assertEqual(p_pool.budget.kv_ram_mib, p_pool.budget.kv_cache_mib)
        self.assertGreater(p_pool.budget.kv_ram_mib, 7500)
        self.assertIn("--kv-attendance-pool", p_pool.argv)
        self.assertEqual(p_pool.argv[p_pool.argv.index("--kv-attendance-pool") + 1], "on")
        self.assertIn("-fa", p_pool.argv)
        self.assertNotIn("-kvu", p_pool.argv)

        # 2) Multi-slot with kv_unified=False + kv_attendance_pool=True -> auto -kvu + --kv-unified-per-slot <ctx>
        p_multi_ded = derive_launch_plan(
            LaunchConfig(
                model_path="q4.gguf",
                context_size=262144,
                kv_quant="k8v4",
                n_parallel=4,
                split_mode="layer",
                kv_unified=False,
                kv_attendance_pool=True,
            ),
            [_r9700(0), _r9700(1)],
            q4,
            host_ram_available_mib=64 * 1024,
        )
        self.assertTrue(p_multi_ded.budget.kv_pool_active)
        self.assertIn("-kvu", p_multi_ded.argv)
        self.assertEqual(p_multi_ded.argv[p_multi_ded.argv.index("--kv-unified-per-slot") + 1], "262144")
        self.assertEqual(p_multi_ded.argv[p_multi_ded.argv.index("-c") + 1], str(262144 * 4))

        # 3) Multi-slot with kv_unified=True + kv_attendance_pool=True -> -kvu, NO --kv-unified-per-slot
        p_multi_uni = derive_launch_plan(
            LaunchConfig(
                model_path="q4.gguf",
                context_size=1048576,
                kv_quant="k8v4",
                n_parallel=8,
                split_mode="layer",
                kv_unified=True,
                kv_attendance_pool=True,
            ),
            [_r9700(0), _r9700(1)],
            q4,
            host_ram_available_mib=64 * 1024,
        )
        self.assertIn("-kvu", p_multi_uni.argv)
        self.assertNotIn("--kv-unified-per-slot", p_multi_uni.argv)
        self.assertEqual(p_multi_uni.argv[p_multi_uni.argv.index("-c") + 1], "1048576")

        # 4) Tensor parallel on dual-GPU -> declined with clear warning
        p_tp = derive_launch_plan(
            LaunchConfig(
                model_path="q4.gguf",
                context_size=1048576,
                kv_quant="k8v4",
                split_mode="tensor",
                kv_attendance_pool=True,
            ),
            [_r9700(0), _r9700(1)],
            q4,
        )
        self.assertFalse(p_tp.budget.kv_pool_eligible)
        self.assertFalse(p_tp.budget.kv_pool_active)
        self.assertNotIn("--kv-attendance-pool", p_tp.argv)
        self.assertTrue(any("--kv-attendance-pool" in w for w in p_tp.warnings))

        # 5) Non-qwen4exp (qwen35) -> declined with clear warning
        q35 = GgufInfo(
            path=Path("q35.gguf"),
            architecture="qwen35",
            block_count=65,
            full_attention_interval=4,
            kv_layer_count=16,
            context_length=262144,
            embedding_length=5120,
            head_count=24,
            head_count_kv=4,
            key_length=256,
            value_length=256,
            total_size_bytes=int(27.04 * 1024 ** 3),
        )
        p_q35 = derive_launch_plan(
            LaunchConfig(model_path="q35.gguf", context_size=262144, kv_quant="k8v4", kv_attendance_pool=True),
            [_r9700(0)],
            q35,
        )
        self.assertFalse(p_q35.budget.kv_pool_eligible)
        self.assertNotIn("--kv-attendance-pool", p_q35.argv)
        self.assertTrue(any("--kv-attendance-pool" in w for w in p_q35.warnings))

    def test_review1_p1_host_ram_and_manual_lme_with_kv_pool(self) -> None:
        q4 = GgufInfo(
            path=Path("q4.gguf"),
            architecture="qwen4exp",
            block_count=40,
            full_attention_interval=4,
            kv_layer_count=10,
            context_length=1048576,
            embedding_length=2048,
            head_count=16,
            head_count_kv=2,
            key_length=256,
            value_length=256,
            is_moe=True,
            compress_ratios=[4 if (i + 1) % 4 == 0 else 0 for i in range(40)],
            indexer_top_k=2048,
            dense_and_emb_bytes=int(3.02 * 1024 ** 3),
            expert_bytes=int(16.88 * 1024 ** 3),
            ple_bytes=int(10.73 * 1024 ** 3),
            total_size_bytes=int(30.63 * 1024 ** 3),
        )
        # P1-1: full_vram fit, but kv_ram_mib (~8.1 GiB) > 85% of 9 GiB host RAM -> wddm_shared_risk + warning
        p_full_warn = derive_launch_plan(
            LaunchConfig(
                model_path="q4.gguf",
                context_size=1048576,
                kv_quant="k8v4",
                n_parallel=1,
                kv_attendance_pool=True,
            ),
            [_r9700(0)],
            q4,
            host_ram_available_mib=9 * 1024,
        )
        self.assertEqual(p_full_warn.budget.fit_mode, "full_vram")
        self.assertTrue(p_full_warn.budget.wddm_shared_risk)
        self.assertTrue(any("KV RAM" in w and "MoE spill" in w for w in p_full_warn.warnings))

        # P1-2: Manual -lme 120 on 128 GiB host with ~9.8 GiB KV RAM -> falls back to -lme auto
        flash = GgufInfo(
            path=Path("flash.gguf"),
            architecture="qwen4exp",
            block_count=48,
            full_attention_interval=4,
            kv_layer_count=12,
            context_length=262144,
            embedding_length=2560,
            head_count=24,
            head_count_kv=2,
            key_length=256,
            value_length=256,
            is_moe=True,
            compress_ratios=[4 if (i + 1) % 4 == 0 else 0 for i in range(48)],
            indexer_top_k=2048,
            dense_and_emb_bytes=int(3.17 * 1024 ** 3),
            expert_bytes=int(75.00 * 1024 ** 3),
            ple_bytes=int(32.78 * 1024 ** 3),
            total_size_bytes=int(110.96 * 1024 ** 3),
        )
        p_lme = derive_launch_plan(
            LaunchConfig(
                model_path="flash.gguf",
                context_size=1048576,
                kv_quant="k8v4",
                n_parallel=1,
                moe_offload_mode="cmoe",
                lme_mode="manual",
                lme_gib=120,
                kv_attendance_pool=True,
            ),
            [_r9700(0), _r9700(1)],
            flash,
            host_ram_available_mib=128 * 1024,
        )
        self.assertEqual(p_lme.argv[p_lme.argv.index("-lme") + 1], "auto")
        self.assertTrue(any("pinned KV RAM" in w and "remaining RAM for -lme" in w for w in p_lme.warnings))

        # P1-2: WDDM warning combines MoE spill + KV RAM
        p_wddm = derive_launch_plan(
            LaunchConfig(
                model_path="flash.gguf",
                context_size=1048576,
                kv_quant="k8v4",
                n_parallel=1,
                split_mode="layer",
                moe_offload_mode="cmoe",
                kv_attendance_pool=True,
            ),
            [_r9700(0), _r9700(1)],
            flash,
            host_ram_available_mib=30 * 1024,
        )
        self.assertTrue(p_wddm.budget.wddm_shared_risk)
        self.assertTrue(any("MoE spill" in w and "KV RAM" in w for w in p_wddm.warnings))

    def test_host_ram_overflow_sets_oom_risk_never_full_vram(self) -> None:
        q4 = GgufInfo(
            path=Path("q4.gguf"),
            architecture="qwen4exp",
            block_count=40,
            full_attention_interval=4,
            kv_layer_count=10,
            context_length=262144,
            embedding_length=2048,
            head_count=16,
            head_count_kv=2,
            key_length=256,
            value_length=256,
            is_moe=True,
            compress_ratios=[4 if (i + 1) % 4 == 0 else 0 for i in range(40)],
            indexer_top_k=2048,
            ssm_inner_size=2048,
            ssm_state_size=128,
            ssm_conv_kernel=4,
            dense_and_emb_bytes=int(2.90 * 1024 ** 3),
            expert_bytes=int(17.00 * 1024 ** 3),
            ple_bytes=int(10.73 * 1024 ** 3),
            total_size_bytes=int(30.63 * 1024 ** 3),
        )
        # 16 slots × 1M unshared with KV paging on 64 GiB host RAM -> VRAM fits, RAM overflows!
        p_over = derive_launch_plan(
            LaunchConfig(
                model_path="q4.gguf",
                context_size=1048576,
                kv_quant="k8v4",
                n_parallel=16,
                kv_unified=False,
                kv_attendance_pool=True,
                split_mode="layer",
            ),
            [_r9700(0), _r9700(1)],
            q4,
            host_ram_available_mib=64 * 1024,
        )
        self.assertLessEqual(p_over.budget.estimated_total_mib, p_over.budget.usable_vram_mib)
        self.assertTrue(p_over.budget.host_ram_overflow)
        self.assertTrue(p_over.budget.wddm_shared_risk)
        self.assertEqual(p_over.budget.fit_mode, "oom_risk")
        self.assertFalse(any("exceeds usable VRAM" in w for w in p_over.warnings))
        self.assertTrue(any("MoE spill" in w and "KV RAM" in w for w in p_over.warnings))

        # Checking kv_unified=True drops KV RAM to 1× (~8.12 GiB) -> fits cleanly!
        p_shared = derive_launch_plan(
            LaunchConfig(
                model_path="q4.gguf",
                context_size=1048576,
                kv_quant="k8v4",
                n_parallel=16,
                kv_unified=True,
                kv_attendance_pool=True,
                split_mode="layer",
            ),
            [_r9700(0), _r9700(1)],
            q4,
            host_ram_available_mib=64 * 1024,
        )
        self.assertFalse(p_shared.budget.host_ram_overflow)
        self.assertFalse(p_shared.budget.wddm_shared_risk)
        self.assertEqual(p_shared.budget.fit_mode, "full_vram")

    def test_moe_spill_plus_host_ram_overflow_keeps_cmoe_and_lme(self) -> None:
        big_moe = GgufInfo(
            path=Path("big_moe.gguf"),
            architecture="qwen4exp",
            block_count=40,
            full_attention_interval=4,
            kv_layer_count=10,
            context_length=262144,
            embedding_length=2048,
            head_count=16,
            head_count_kv=2,
            key_length=256,
            value_length=256,
            is_moe=True,
            compress_ratios=[4 if (i + 1) % 4 == 0 else 0 for i in range(40)],
            indexer_top_k=2048,
            dense_and_emb_bytes=int(4.0 * 1024 ** 3),
            expert_bytes=int(80.0 * 1024 ** 3),
            ple_bytes=0,
            total_size_bytes=int(84.0 * 1024 ** 3),
        )
        p = derive_launch_plan(
            LaunchConfig(
                model_path="big_moe.gguf",
                context_size=1048576,
                kv_quant="k8v4",
                n_parallel=4,
                kv_unified=False,
                kv_attendance_pool=True,
                split_mode="layer",
                moe_offload_mode="auto",
            ),
            [_r9700(0), _r9700(1)],
            big_moe,
            host_ram_available_mib=50 * 1024,
        )
        self.assertGreater(p.budget.estimated_total_mib, p.budget.usable_vram_mib)
        self.assertTrue(p.budget.host_ram_overflow)
        self.assertTrue(p.budget.moe_spill_active)
        self.assertEqual(p.budget.fit_mode, "oom_risk")
        self.assertIn("-cmoe", p.argv)
        self.assertIn("-lme", p.argv)
        self.assertIsNotNone(p.budget.recommended_lme_gib)

        # Pure VRAM OOM (fixed_non_expert >= usable_vram) must NOT set moe_spill_active.
        huge_dense_moe = GgufInfo(
            path=Path("huge_dense_moe.gguf"),
            architecture="qwen4exp",
            block_count=40,
            full_attention_interval=4,
            kv_layer_count=10,
            context_length=262144,
            embedding_length=2048,
            head_count=16,
            head_count_kv=2,
            key_length=256,
            value_length=256,
            is_moe=True,
            dense_and_emb_bytes=int(70.0 * 1024 ** 3),
            expert_bytes=int(20.0 * 1024 ** 3),
            total_size_bytes=int(90.0 * 1024 ** 3),
        )
        p_pure_oom = derive_launch_plan(
            LaunchConfig(model_path="huge_dense_moe.gguf", moe_offload_mode="auto"),
            [_r9700(0), _r9700(1)],
            huge_dense_moe,
            host_ram_available_mib=64 * 1024,
        )
        self.assertEqual(p_pure_oom.budget.fit_mode, "oom_risk")
        self.assertFalse(p_pure_oom.budget.moe_spill_active)

    def test_flash_attn_always_emitted_even_when_false(self) -> None:
        p = derive_launch_plan(
            LaunchConfig(
                model_path="dense.gguf",
                context_size=32768,
                kv_quant="fp16",
                flash_attn=False,
                kv_attendance_pool=False,
            ),
            [_r9700(0)],
            None,
        )
        self.assertIn("-fa", p.argv)
        self.assertEqual(p.argv[p.argv.index("-fa") + 1], "on")
        self.assertTrue(any(n.flag == "-fa" and n.value == "on" for n in p.notes))

    def test_should_auto_enable_kv_pool_weight_threshold(self) -> None:
        from rdna_launcher.derive.budget import estimate_vram_budget, should_auto_enable_kv_pool

        q4 = GgufInfo(
            path=Path("q4.gguf"),
            architecture="qwen4exp",
            block_count=40,
            full_attention_interval=4,
            kv_layer_count=10,
            context_length=1048576,
            embedding_length=2048,
            head_count=16,
            head_count_kv=2,
            key_length=256,
            value_length=256,
            is_moe=True,
            compress_ratios=[4 if (i + 1) % 4 == 0 else 0 for i in range(40)],
            indexer_top_k=2048,
            dense_and_emb_bytes=int(3.02 * 1024 ** 3),
            expert_bytes=int(16.88 * 1024 ** 3),
            ple_bytes=int(10.73 * 1024 ** 3),
            total_size_bytes=int(30.63 * 1024 ** 3),
        )
        # On 2x 32 GiB (62 GiB usable): 19.9 / 62 = 32% < 60% -> do NOT auto-enable
        b_dual = estimate_vram_budget(
            LaunchConfig(model_path="q4.gguf", context_size=262144, kv_quant="k8v4", split_mode="layer"),
            [_r9700(0), _r9700(1)],
            q4,
        )
        auto_dual, pct_dual = should_auto_enable_kv_pool(b_dual)
        self.assertFalse(auto_dual)
        self.assertLess(pct_dual, 60)

        # On 1x 32 GiB (31 GiB usable): 19.9 / 31 = 64% >= 60% -> auto-enable!
        b_single = estimate_vram_budget(
            LaunchConfig(model_path="q4.gguf", context_size=262144, kv_quant="k8v4", split_mode="none"),
            [_r9700(0)],
            q4,
        )
        auto_single, pct_single = should_auto_enable_kv_pool(b_single)
        self.assertTrue(auto_single)
        self.assertGreaterEqual(pct_single, 60)

        # Tensor split on 2x GPU makes pool ineligible -> never auto-enable
        b_tensor = estimate_vram_budget(
            LaunchConfig(model_path="q4.gguf", context_size=262144, kv_quant="k8v4", split_mode="tensor"),
            [_r9700(0), _r9700(1)],
            q4,
        )
        auto_tensor, _ = should_auto_enable_kv_pool(b_tensor)
        self.assertFalse(auto_tensor)


if __name__ == "__main__":
    unittest.main()
