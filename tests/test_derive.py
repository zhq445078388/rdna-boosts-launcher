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


def _write_clip_stub(path: Path) -> Path:
    import struct

    key = b"general.architecture"
    val = b"clip"
    kv = struct.pack("<Q", len(key)) + key + struct.pack("<I", 8) + struct.pack("<Q", len(val)) + val
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + kv)
    return path


class TestDeriveEngine(unittest.TestCase):
    def test_single_gpu_spill_lme_auto_no_host_experts_pool_and_heatmap_env(self) -> None:
        # P0-1, P0-2, P0-3 regression test
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            mm_stub = _write_clip_stub(Path(td) / "mmproj.gguf")
            cfg = LaunchConfig(
                model_path="moe.gguf",
                preset="single_gpu_spill",
                context_size=32768,
                kv_quant="q8_0",
                use_mtp=True,
                mtp_adaptive=True,
                mtp_draft_path="mtp.gguf",
                use_mmproj=True,
                mmproj_path=str(mm_stub),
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
        # Equal-VRAM multi-GPU omits -ts 0.5,0.5 (avoid r732 common_fit_params abort)
        self.assertNotIn("-ts", plan.argv)
        self.assertEqual(plan.argv[plan.argv.index("-lme") + 1], "24")
        # Heterogeneous multi-GPU still emits proportional -ts automatically
        small_gpu = _r9700(1)
        small_gpu = type(small_gpu)(
            id=small_gpu.id, index=small_gpu.index, name=small_gpu.name,
            arch=small_gpu.arch, vram_total_mib=16384, vram_free_mib=16384,
        )
        plan_het = derive_launch_plan(cfg, [_r9700(0), small_gpu], _moe_model(80.0), host_ram_available_mib=128 * 1024)
        self.assertIn("-ts", plan_het.argv)
        # Explicit user tensor_split is still emitted verbatim even on equal-VRAM GPUs
        cfg_ts = LaunchConfig(model_path="moe.gguf", preset="dual_gpu_moe", tensor_split=[0.4, 0.6])
        plan_ts = derive_launch_plan(cfg_ts, [_r9700(0), _r9700(1)], _moe_model(80.0), host_ram_available_mib=128 * 1024)
        self.assertEqual(plan_ts.argv[plan_ts.argv.index("-ts") + 1], "0.4,0.6")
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

    def test_extra_env_passthrough_override_order_and_blank_key_skip(self) -> None:
        cfg = LaunchConfig(
            model_path="moe.gguf",
            preset="single_gpu_spill",
            moe_heatmap_mode="on",
            use_mtp=True,
            mtp_draft_path="mtp.gguf",
            mtp_vocab_balanced=False,
            extra_env={
                "  ": "ignored",
                "": "ignored_too",
                "EMPTY_VAL": "   ",
                "A=B": "bad_eq",
                "BAD\x00KEY": "bad_nul_key",
                "GOOD_KEY_NUL_VAL": "bad\x00val",
                "MOE_EXPERT_HEATMAP": "0",
                "LLAMA_MTP_VOCAB_BALANCED": "1",
                "GGML_SCHED_PIPE_WDDM_CAP": "0",
                "MOE_CPU_MISS_POOL": "1",
            },
        )
        plan = derive_launch_plan(cfg, [_r9700(0)], _moe_model(48.0), host_ram_available_mib=64 * 1024)
        self.assertNotIn("", plan.env)
        self.assertNotIn("  ", plan.env)
        self.assertNotIn("EMPTY_VAL", plan.env)
        self.assertNotIn("A=B", plan.env)
        self.assertNotIn("BAD\x00KEY", plan.env)
        self.assertNotIn("GOOD_KEY_NUL_VAL", plan.env)
        self.assertTrue(any("A=B" in w for w in plan.warnings))
        self.assertTrue(any("NUL" in w for w in plan.warnings))
        # extra_env runs AFTER derived env vars and overrides them
        self.assertEqual(plan.env.get("MOE_EXPERT_HEATMAP"), "0")
        self.assertEqual(plan.env.get("LLAMA_MTP_VOCAB_BALANCED"), "1")
        self.assertEqual(plan.env.get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
        self.assertEqual(plan.env.get("MOE_CPU_MISS_POOL"), "1")
        note_flags = {n.flag for n in plan.notes}
        self.assertIn("GGML_SCHED_PIPE_WDDM_CAP", note_flags)
        self.assertIn("MOE_CPU_MISS_POOL", note_flags)
        # Earlier derived note for overridden var must be marked superseded
        hm_notes = [n for n in plan.notes if n.flag == "MOE_EXPERT_HEATMAP"]
        self.assertEqual(len(hm_notes), 2)
        self.assertIn("Superseded by extra_env", hm_notes[0].reason_en)
        self.assertEqual(hm_notes[1].value, "0")

        # Non-dict extra_env degrades gracefully with warning instead of AttributeError
        p_nondict = derive_launch_plan(
            LaunchConfig(model_path="dense.gguf", extra_env=["A=1"]),  # type: ignore[arg-type]
            [_r9700(0)],
            _dense_model(12.0),
        )
        self.assertTrue(any("extra_env" in w for w in p_nondict.warnings))

        # HIP_VISIBLE_DEVICES override emits explicit warning
        p_hip = derive_launch_plan(
            LaunchConfig(model_path="dense.gguf", selected_devices=[0], extra_env={"HIP_VISIBLE_DEVICES": "1"}),
            [_r9700(0), _r9700(1)],
            _dense_model(12.0),
        )
        self.assertEqual(p_hip.env.get("HIP_VISIBLE_DEVICES"), "1")
        self.assertTrue(any("HIP_VISIBLE_DEVICES" in w for w in p_hip.warnings))

        # Windows case-insensitive override replaces existing casing without duplicate keys
        import os

        if os.name == "nt":
            p_ci = derive_launch_plan(
                LaunchConfig(
                    model_path="moe.gguf",
                    preset="single_gpu_spill",
                    moe_heatmap_mode="on",
                    extra_env={"moe_expert_heatmap": "0"},
                ),
                [_r9700(0)],
                _moe_model(48.0),
                host_ram_available_mib=64 * 1024,
            )
            self.assertEqual(p_ci.env.get("MOE_EXPERT_HEATMAP"), "0")
            self.assertNotIn("moe_expert_heatmap", p_ci.env)

    def test_mmproj_host_weights_argv_and_vram_reduction(self) -> None:
        import tempfile
        from rdna_launcher.derive.calibration import CalibrationConstants

        with tempfile.TemporaryDirectory() as td:
            mm_stub = str(_write_clip_stub(Path(td) / "mmproj.gguf"))
            # Model sized right near usable VRAM (~31744 MiB on single R9700) so 900 MiB mmproj
            # triggers oom_risk when on GPU, but PR #647 measured 320 MiB VRAM reserve fits in full_vram!
            near_full = _dense_model(29.0)  # ~29696 MiB + ~1280 MiB scratch + ~104 MiB KV
            cfg_gpu = LaunchConfig(
                model_path="dense.gguf",
                preset="full_vram_fast",
                context_size=2048,
                kv_quant="k8v4",
                use_mmproj=True,
                mmproj_path=mm_stub,
                mmproj_host_weights=False,
            )
            plan_gpu = derive_launch_plan(cfg_gpu, [_r9700(0)], near_full)
            self.assertIn("--mmproj", plan_gpu.argv)
            self.assertNotIn("--mmproj-host-weights", plan_gpu.argv)
            self.assertEqual(plan_gpu.budget.mmproj_overhead_mib, 900)
            self.assertEqual(plan_gpu.budget.mmproj_host_mib, 0)
            self.assertEqual(plan_gpu.budget.fit_mode, "oom_risk")

            cfg_host = LaunchConfig(
                model_path="dense.gguf",
                preset="full_vram_fast",
                context_size=2048,
                kv_quant="k8v4",
                use_mmproj=True,
                mmproj_path=mm_stub,
                mmproj_host_weights=True,
            )
            plan_host = derive_launch_plan(cfg_host, [_r9700(0)], near_full, host_ram_available_mib=16 * 1024)
            self.assertIn("--mmproj", plan_host.argv)
            self.assertIn("--mmproj-host-weights", plan_host.argv)
            self.assertEqual(plan_host.budget.mmproj_overhead_mib, 320)
            self.assertEqual(plan_host.budget.mmproj_host_mib, 580)
            self.assertEqual(plan_host.budget.fit_mode, "full_vram")
            self.assertFalse(plan_host.budget.host_ram_overflow)
            self.assertTrue(any(n.flag == "--mmproj-host-weights" for n in plan_host.notes))

            # Tight host RAM (< mmproj_host_mib=580 MiB) flips host_ram_overflow & fit_mode="oom_risk"
            plan_tight_ram = derive_launch_plan(
                LaunchConfig(
                    model_path="dense.gguf",
                    preset="full_vram_fast",
                    context_size=2048,
                    kv_quant="k8v4",
                    use_mmproj=True,
                    mmproj_path=mm_stub,
                    mmproj_host_weights=True,
                ),
                [_r9700(0)],
                _dense_model(12.0),
                host_ram_available_mib=500,
            )
            self.assertEqual(plan_tight_ram.budget.mmproj_host_mib, 580)
            self.assertTrue(plan_tight_ram.budget.host_ram_overflow)
            self.assertTrue(plan_tight_ram.budget.wddm_shared_risk)
            self.assertEqual(plan_tight_ram.budget.fit_mode, "oom_risk")
            self.assertTrue(any("mmproj host 580 MiB" in w for w in plan_tight_ram.warnings))

            # Tiny projector never inflates above mmproj_default_mib; zero calibration never says "~0 MiB VRAM"
            plan_tiny = derive_launch_plan(
                cfg_host,
                [_r9700(0)],
                _dense_model(12.0),
                cal=CalibrationConstants(mmproj_default_mib=128),
            )
            self.assertEqual(plan_tiny.budget.mmproj_overhead_mib, 128)
            self.assertEqual(plan_tiny.budget.mmproj_host_mib, 0)

            plan_zero = derive_launch_plan(
                cfg_host,
                [_r9700(0)],
                _dense_model(12.0),
                cal=CalibrationConstants(mmproj_default_mib=0),
            )
            mm_note = next(n for n in plan_zero.notes if n.flag == "--mmproj-host-weights")
            self.assertNotIn("~0 MiB", mm_note.reason_en)
            self.assertNotIn("0 MiB", mm_note.reason_zh)

    def test_kv_window_valid_auto_invalid_and_attendance_pool_warning(self) -> None:
        # Valid integer
        p_num = derive_launch_plan(
            LaunchConfig(model_path="dense.gguf", kv_window="32768"),
            [_r9700(0)],
            _dense_model(12.0),
        )
        self.assertIn("--kv-window", p_num.argv)
        self.assertEqual(p_num.argv[p_num.argv.index("--kv-window") + 1], "32768")
        self.assertNotIn("LLAMA_KV_STAGE_HSA", p_num.env)

        # Valid "auto" emits flag + warns that --fit is required by upstream
        p_auto = derive_launch_plan(
            LaunchConfig(model_path="dense.gguf", kv_window="AUTO"),
            [_r9700(0)],
            _dense_model(12.0),
        )
        self.assertEqual(p_auto.argv[p_auto.argv.index("--kv-window") + 1], "auto")
        self.assertNotIn("LLAMA_KV_STAGE_HSA", p_auto.env)
        self.assertTrue(any("--fit" in w for w in p_auto.warnings))

        # Invalid values (including unicode digits & > INT32_MAX) -> warn & skip with no ValueError
        for bad in ("0", "-1024", "abc", "12.5", "\u00b2", "2147483648"):
            p_bad = derive_launch_plan(
                LaunchConfig(model_path="dense.gguf", kv_window=bad),
                [_r9700(0)],
                _dense_model(12.0),
            )
            self.assertNotIn("--kv-window", p_bad.argv)
            self.assertTrue(any("kv_window" in w for w in p_bad.warnings), f"expected warning for {bad!r}")

        # Combined with active --kv-attendance-pool on -> emit alternatives warning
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
        p_both = derive_launch_plan(
            LaunchConfig(
                model_path="q4.gguf",
                context_size=1048576,
                kv_quant="k8v4",
                kv_attendance_pool=True,
                kv_window="32768",
            ),
            [_r9700(0)],
            q4,
            host_ram_available_mib=64 * 1024,
        )
        self.assertIn("--kv-attendance-pool", p_both.argv)
        self.assertIn("--kv-window", p_both.argv)
        self.assertTrue(
            any("--kv-attendance-pool" in w and "--kv-window" in w and "alternatives" in w.lower() for w in p_both.warnings)
        )

    def test_mtp_vocab_limit_and_kill_switches(self) -> None:
        # Default balanced=True, fallback=True, limit=0 -> no vocab flag and no env pollution
        p_def = derive_launch_plan(
            LaunchConfig(model_path="moe.gguf", use_mtp=True, mtp_draft_path="mtp.gguf"),
            [_r9700(0)],
            _moe_model(20.0),
        )
        self.assertNotIn("--spec-draft-mtp-vocab", p_def.argv)
        self.assertNotIn("LLAMA_MTP_VOCAB_BALANCED", p_def.env)
        self.assertNotIn("LLAMA_MTP_VOCAB_FALLBACK", p_def.env)

        # Active limit + both kill-switches disabled
        p_custom = derive_launch_plan(
            LaunchConfig(
                model_path="moe.gguf",
                use_mtp=True,
                mtp_draft_path="mtp.gguf",
                mtp_vocab_limit=16384,
                mtp_vocab_balanced=False,
                mtp_vocab_fallback=False,
            ),
            [_r9700(0)],
            _moe_model(20.0),
        )
        self.assertEqual(p_custom.argv[p_custom.argv.index("--spec-draft-mtp-vocab") + 1], "16384")
        self.assertEqual(p_custom.env.get("LLAMA_MTP_VOCAB_BALANCED"), "0")
        self.assertEqual(p_custom.env.get("LLAMA_MTP_VOCAB_FALLBACK"), "0")
        vocab_note = next(n for n in p_custom.notes if n.flag == "--spec-draft-mtp-vocab")
        self.assertIn("rows", vocab_note.reason_en.lower())
        self.assertIn("script-balanced", vocab_note.reason_en.lower())
        self.assertIn("LLAMA_MTP_VOCAB_BALANCED=0", vocab_note.reason_en)

    def test_moe_cache_mib_small_budget_and_validation(self) -> None:
        # Single GPU: below 64 MiB -> warning and NOT emitted
        p_low = derive_launch_plan(
            LaunchConfig(model_path="moe.gguf", moe_cache_mib=32),
            [_r9700(0)],
            _moe_model(48.0),
        )
        self.assertNotIn("--moe-cache-mib", p_low.argv)
        self.assertTrue(any("64 MiB" in w and "TOTAL" in w for w in p_low.warnings))

        # Single GPU: 64 MiB (sub-2048 MiB) -> emitted with TOTAL & plain (no-slab) conditional fallback note
        p_64 = derive_launch_plan(
            LaunchConfig(model_path="moe.gguf", moe_cache_mib=64),
            [_r9700(0)],
            _moe_model(48.0),
        )
        self.assertEqual(p_64.argv[p_64.argv.index("--moe-cache-mib") + 1], "64")
        mcm_notes = [n for n in p_64.notes if n.flag == "--moe-cache-mib"]
        self.assertEqual(len(mcm_notes), 1)
        self.assertIn("TOTAL", mcm_notes[0].reason_en)
        self.assertIn("no-slab", mcm_notes[0].reason_en.lower())
        self.assertIn("only if", mcm_notes[0].reason_en.lower())

        # Single GPU: >= 2048 MiB -> emitted without no-slab fallback note
        p_4096 = derive_launch_plan(
            LaunchConfig(model_path="moe.gguf", moe_cache_mib=4096),
            [_r9700(0)],
            _moe_model(48.0),
        )
        self.assertEqual(p_4096.argv[p_4096.argv.index("--moe-cache-mib") + 1], "4096")
        mcm_notes_big = [n for n in p_4096.notes if n.flag == "--moe-cache-mib"]
        self.assertEqual(len(mcm_notes_big), 1)
        self.assertIn("TOTAL", mcm_notes_big[0].reason_en)
        self.assertNotIn("no-slab", mcm_notes_big[0].reason_en.lower())

        # 2-GPU: 64 MiB TOTAL gives 32 MiB/device (< 64) -> warns & skips; 128 MiB TOTAL emits
        p_2gpu_low = derive_launch_plan(
            LaunchConfig(model_path="moe.gguf", preset="dual_gpu_moe", moe_offload_mode="cmoe", moe_cache_mib=64),
            [_r9700(0), _r9700(1)],
            _moe_model(48.0),
            host_ram_available_mib=96 * 1024,
        )
        self.assertNotIn("--moe-cache-mib", p_2gpu_low.argv)
        self.assertTrue(any("128 MiB" in w and "2 GPU" in w for w in p_2gpu_low.warnings))

        p_2gpu_ok = derive_launch_plan(
            LaunchConfig(model_path="moe.gguf", preset="dual_gpu_moe", moe_offload_mode="cmoe", moe_cache_mib=128),
            [_r9700(0), _r9700(1)],
            _moe_model(48.0),
            host_ram_available_mib=96 * 1024,
        )
        self.assertEqual(p_2gpu_ok.argv[p_2gpu_ok.argv.index("--moe-cache-mib") + 1], "128")
        mcm_2gpu = next(n for n in p_2gpu_ok.notes if n.flag == "--moe-cache-mib")
        self.assertIn("TOTAL", mcm_2gpu.reason_en)
        self.assertIn("2 active device", mcm_2gpu.reason_en)

        # Dense / moe_offload_mode="none" -> flag is inert, must warn & skip emitting
        p_dense_inert = derive_launch_plan(
            LaunchConfig(model_path="dense.gguf", moe_offload_mode="none", moe_cache_mib=256),
            [_r9700(0)],
            _dense_model(12.0),
        )
        self.assertNotIn("--moe-cache-mib", p_dense_inert.argv)
        self.assertTrue(any("inert" in w for w in p_dense_inert.warnings))

    def test_moe_cache_mib_split_aware_minimum_heterogeneous_gpus(self) -> None:
        from rdna_launcher.derive.rdna_derive import moe_cache_min_total_mib

        gpu_24 = HipDevice(
            id="ROCm1", index=1, name="AMD Radeon RX 7900 XTX", arch="gfx1100",
            vram_total_mib=24576, vram_free_mib=24000,
        )
        hetero = [_r9700(0), gpu_24]
        # 32 GiB + 24 GiB -> weights ~[0.571, 0.429] -> ceil(64 / 0.429) = 150 MiB TOTAL
        self.assertEqual(moe_cache_min_total_mib(hetero), 150)
        # Equal cards keep the simple 64 * n floor (incl. rounded 0.33 x 3 weights)
        self.assertEqual(moe_cache_min_total_mib([_r9700(0), _r9700(1)]), 128)
        self.assertEqual(moe_cache_min_total_mib([_r9700(0), _r9700(1), _r9700(2)]), 192)
        self.assertEqual(moe_cache_min_total_mib([_r9700(0)]), 64)
        # Explicit custom split is honoured; invalid / zero weights fall back to 64 * n
        self.assertEqual(moe_cache_min_total_mib(hetero, [3.0, 1.0]), 256)
        self.assertEqual(moe_cache_min_total_mib(hetero, [1.0, 0.0]), 128)

        cfg_kwargs = dict(model_path="moe.gguf", preset="dual_gpu_moe", moe_offload_mode="cmoe")
        p_low = derive_launch_plan(
            LaunchConfig(**cfg_kwargs, moe_cache_mib=140),
            hetero,
            _moe_model(48.0),
            host_ram_available_mib=96 * 1024,
        )
        self.assertNotIn("--moe-cache-mib", p_low.argv)
        warn = next(w for w in p_low.warnings if "moe_cache_mib=140" in w)
        self.assertIn("150 MiB", warn)
        self.assertIn("split-aware", warn)

        p_ok = derive_launch_plan(
            LaunchConfig(**cfg_kwargs, moe_cache_mib=150),
            hetero,
            _moe_model(48.0),
            host_ram_available_mib=96 * 1024,
        )
        self.assertEqual(p_ok.argv[p_ok.argv.index("--moe-cache-mib") + 1], "150")

    def test_backward_compat_defaults_emit_no_new_flags_or_env(self) -> None:
        p = derive_launch_plan(LaunchConfig(model_path="dense.gguf"), [_r9700(0)], _dense_model(12.0))
        self.assertNotIn("--mmproj-host-weights", p.argv)
        self.assertNotIn("--kv-window", p.argv)
        self.assertNotIn("--spec-draft-mtp-vocab", p.argv)
        self.assertNotIn("--moe-cache-mib", p.argv)
        self.assertEqual(p.env, {})


if __name__ == "__main__":
    unittest.main()
