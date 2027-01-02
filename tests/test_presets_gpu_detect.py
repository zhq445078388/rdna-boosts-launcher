"""Pure-stdlib tests for presets manager, AMD GPU auto-detection, and MTP GGUF classification."""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rdna_launcher.core.presets import (
    LauncherPreset,
    PresetManager,
    format_preset_summary,
    generate_recommended_presets,
)
from rdna_launcher.hardware.devices import HipDevice
from rdna_launcher.hardware.gpu_detect import (
    AMD_VENDOR_ID,
    DetectedAmdGpu,
    detect_amd_gpus,
    infer_gfx_arch,
    is_uma_gpu,
    recommend_build_targets,
)
from rdna_launcher.models.catalog import list_catalog_families
from rdna_launcher.models.gguf import GgufInfo, read_gguf_info
from rdna_launcher.models.library import ModelEntry, ModelLibraryScanner


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_str(key: str, val: str) -> bytes:
    return _pack_str(key) + struct.pack("<I", 8) + _pack_str(val)


def _kv_u32(key: str, val: int) -> bytes:
    return _pack_str(key) + struct.pack("<II", 4, int(val))


def _write_gguf(path: Path, kvs: list[bytes], *, tensor_count: int = 0) -> None:
    header = b"GGUF" + struct.pack("<IQQ", 3, tensor_count, len(kvs)) + b"".join(kvs)
    path.write_bytes(header)


class TestPresetsGpuDetectAndMtp(unittest.TestCase):
    def test_preset_manager_crud_atomic_roundtrip_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "config" / "presets.json"
            mgr = PresetManager(pfile)
            self.assertEqual(mgr.load(), [])

            p1 = LauncherPreset(
                id="p1",
                name="Qwen4 Dual",
                config={
                    "model_path": str(Path(td) / "Qwen4-35B-A3B-Q4_K_M.gguf"),
                    "selected_devices": [0, 1],
                    "split_mode": "tensor",
                    "moe_offload_mode": "cmoe",
                    "use_mtp": True,
                    "use_mmproj": True,
                    "context_size": 262144,
                    "kv_quant": "q8_0",
                    "n_parallel": 1,
                },
            )
            mgr.add(p1)
            self.assertTrue(pfile.is_file())

            # Reload from disk
            mgr2 = PresetManager(pfile)
            loaded = mgr2.load()
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].name, "Qwen4 Dual")

            # Update
            p1.name = "Qwen4 Dual Fast"
            mgr2.update(p1)
            self.assertEqual(mgr2.get("p1").name, "Qwen4 Dual Fast")

            # Summary formatting (ZH & EN)
            model = ModelEntry(
                model_id="q4",
                display_name="Qwen4-35B-A3B",
                primary_path=Path(td) / "Qwen4-35B-A3B-Q4_K_M.gguf",
                directory=Path(td),
                shards=[Path(td) / "Qwen4-35B-A3B-Q4_K_M.gguf"],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=20 * 1024 ** 3,
                info=GgufInfo(
                    path=Path(td) / "Qwen4-35B-A3B-Q4_K_M.gguf",
                    version=3,
                    tensor_count=100,
                    architecture="qwen4exp",
                    name="Qwen4-35B-A3B",
                    quant_label="Q4_K_M",
                    block_count=40,
                    is_moe=True,
                ),
            )
            devs = [
                HipDevice(id="ROCm0", index=0, name="AMD Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32768),
                HipDevice(id="ROCm1", index=1, name="AMD Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32768),
            ]
            s_zh = format_preset_summary(p1, [model], devs, lang="zh")
            self.assertEqual(s_zh["model_line"], "Qwen4-35B-A3B (Q4_K_M)")
            self.assertIn("GPU 0 + GPU 1", s_zh["gpu_line"])
            self.assertIn("2× R9700", s_zh["gpu_line"])
            self.assertIn("-sm tensor", s_zh["parallel_line"])
            self.assertIn("256K (k8v8) × 1 个对话", s_zh["ctx_line"])
            self.assertEqual(set(s_zh["tags"]), {"部分模型在内存", "加速生成", "识图"})

            s_en = format_preset_summary(p1, [model], devs, lang="en")
            self.assertIn("256K (k8v8) × 1 chat", s_en["ctx_line"])
            self.assertEqual(set(s_en["tags"]), {"Partial RAM Offload", "Fast Gen (MTP)", "Vision"})

            # Verify default kv_unified=False and 1M YaRN extension + uncensored label formatting
            self.assertFalse(p1.config["kv_unified"])
            m_256 = ModelEntry(
                model_id="m256",
                display_name="Qwen3.8-27B",
                family_name="Qwen3.8-27B",
                edition="uncensored",
                quant_label="Q8_0",
                primary_path=Path("/models/Qwen3.8-27B-Heretic/RVN-Q8_0.gguf"),
                directory=Path("/models/Qwen3.8-27B-Heretic"),
                shards=[Path("/models/Qwen3.8-27B-Heretic/RVN-Q8_0.gguf")],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=27 * 1024 ** 3,
                info=GgufInfo(
                    path=Path("/models/Qwen3.8-27B-Heretic/RVN-Q8_0.gguf"),
                    quant_label="Q8_0",
                    block_count=65,
                    context_length=262144,
                    is_moe=False,
                ),
            )
            p_ext = LauncherPreset(
                id="pext",
                name="Ext",
                config={
                    "model_path": str(m_256.primary_path),
                    "context_size": 1048576,
                    "kv_quant": "k8v4",
                    "n_parallel": 16,
                    "kv_unified": True,
                },
            ).normalized()
            sx_zh = format_preset_summary(p_ext, [m_256], devs, lang="zh")
            self.assertIn("无审查版", sx_zh["model_line"])
            self.assertIn("1M (扩展4倍 · k8v4) × 16 个对话", sx_zh["ctx_line"])
            self.assertIn("共享上下文内存", sx_zh["tags"])
            self.assertNotIn("-kvu", sx_zh["tags"])
            sx_en = format_preset_summary(p_ext, [m_256], devs, lang="en")
            self.assertIn("Uncensored", sx_en["model_line"])
            self.assertIn("1M (4x ext · k8v4) × 16 chats", sx_en["ctx_line"])
            self.assertIn("Shared Context Memory", sx_en["tags"])

            # Auto-generate starter presets
            gen = generate_recommended_presets([model], devices=devs)
            self.assertEqual(len(gen), 1)
            self.assertEqual(gen[0].config["selected_devices"], [0, 1])

            # Delete
            self.assertTrue(mgr2.delete("p1"))
            self.assertFalse(mgr2.delete("missing"))
            self.assertEqual(mgr2.list_presets(), [])

    def test_gpu_detect_arch_mapping_and_recommendations(self) -> None:
        self.assertEqual(infer_gfx_arch(0x7551, "AMD Radeon AI PRO R9700")[0], "gfx1201")
        self.assertEqual(infer_gfx_arch(0x7590, "AMD Radeon RX 9060 XT")[0], "gfx1200")
        self.assertEqual(infer_gfx_arch(0x744C, "AMD Radeon RX 7900 XTX")[0], "gfx1100")
        self.assertEqual(infer_gfx_arch(0x747E, "AMD Radeon RX 7800 XT")[0], "gfx1101")
        self.assertEqual(infer_gfx_arch(0x7480, "AMD Radeon RX 7600")[0], "gfx1102")
        self.assertEqual(infer_gfx_arch(0x1586, "AMD Radeon 8060S")[0], "gfx1151")
        self.assertEqual(infer_gfx_arch(0x150E, "AMD Radeon 890M")[0], "gfx1150")
        self.assertEqual(infer_gfx_arch(0x150F, "AMD Radeon(TM) Graphics")[0], "gfx1150")
        self.assertEqual(infer_gfx_arch(0x164E, "AMD Radeon(TM) Graphics")[0], "gfx1036")
        self.assertEqual(infer_gfx_arch(0x15BF, "AMD Radeon(TM) Graphics")[0], "gfx1103")
        self.assertEqual(infer_gfx_arch(0x15C8, "AMD Radeon(TM) Graphics")[0], "gfx1103")
        self.assertEqual(infer_gfx_arch(0x1114, "AMD Radeon(TM) Graphics")[0], "gfx1152")
        self.assertEqual(infer_gfx_arch(0x1681, "AMD Radeon(TM) Graphics")[0], "gfx1035")
        self.assertEqual(infer_gfx_arch(0x164D, "AMD Radeon(TM) Graphics")[0], "gfx1035")
        self.assertEqual(infer_gfx_arch(0x9999, "AMD Radeon(TM) 780M Graphics")[0], "gfx1103")
        self.assertEqual(infer_gfx_arch(0x9999, "AMD Radeon 860M")[0], "gfx1152")
        self.assertEqual(infer_gfx_arch(0x9999, "AMD Radeon 680M")[0], "gfx1035")
        self.assertIsNone(infer_gfx_arch(0x9999, "Unknown Experimental GPU")[0])

        # UMA classification and default field backward compatibility
        self.assertFalse(DetectedAmdGpu(0, "R9700", AMD_VENDOR_ID, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4").is_uma)
        self.assertTrue(is_uma_gpu("gfx1036", "AMD Radeon(TM) Graphics", 512 * 1024 ** 2))
        self.assertTrue(is_uma_gpu("gfx1150", "AMD Radeon 890M", 16 * 1024 ** 3))
        self.assertTrue(is_uma_gpu("gfx1151", "AMD Radeon 8060S", 64 * 1024 ** 3))
        self.assertTrue(is_uma_gpu("gfx1103", "AMD Radeon 780M", 2 * 1024 ** 3))
        self.assertTrue(is_uma_gpu("gfx1152", "AMD Radeon 860M", 2 * 1024 ** 3))
        self.assertTrue(is_uma_gpu("gfx1035", "AMD Radeon 680M", 2 * 1024 ** 3))
        self.assertTrue(is_uma_gpu(None, "AMD Radeon(TM) Graphics", 512 * 1024 ** 2))
        self.assertFalse(is_uma_gpu(None, "AMD Radeon(TM) Graphics", 8 * 1024 ** 3))
        self.assertFalse(is_uma_gpu("gfx1201", "AMD Radeon AI PRO R9700", 32 * 1024 ** 3))
        # P1-1: resolved discrete arch must NEVER be overridden by generic name + <= 2 GiB heuristic
        self.assertFalse(is_uma_gpu("gfx1102", "AMD Radeon(TM) Graphics", 2048 * 1024 ** 2))
        self.assertFalse(is_uma_gpu("gfx1201", "AMD Radeon(TM) Graphics", 2048 * 1024 ** 2))
        dxgi_7480 = DetectedAmdGpu(0, "AMD Radeon(TM) Graphics", AMD_VENDOR_ID, 0x7480, 0, 2048 * 1024 ** 2, "gfx1102", "RDNA 3", is_uma=False)
        dxgi_r9700 = DetectedAmdGpu(1, "AMD Radeon AI PRO R9700", AMD_VENDOR_ID, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4", is_uma=False)
        rec_7480_mix = recommend_build_targets([dxgi_7480, dxgi_r9700], platform="win32")
        self.assertEqual(rec_7480_mix.recommended_arches, ["gfx1102", "gfx1201"])
        self.assertTrue(rec_7480_mix.is_mixed_arch)

        # Mixed discrete + desktop iGPU (0x164E / gfx1036) excludes unvalidated iGPU from build targets
        r9700 = DetectedAmdGpu(0, "AMD Radeon AI PRO R9700", AMD_VENDOR_ID, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4")
        igpu_1036 = DetectedAmdGpu(1, "AMD Radeon(TM) Graphics", AMD_VENDOR_ID, 0x164E, 0, 512 * 1024 ** 2, "gfx1036", "RDNA 2", is_uma=True)
        rec_dgpu_igpu = recommend_build_targets([r9700, igpu_1036], platform="win32")
        self.assertEqual(rec_dgpu_igpu.recommended_arches, ["gfx1201"])
        self.assertEqual(rec_dgpu_igpu.recommended_shape, "shape_a")
        self.assertFalse(rec_dgpu_igpu.is_mixed_arch)

        # Validated gfx1151 stays in mixed recommendations, and solo gfx1036 box keeps gfx1036
        halo_1151 = DetectedAmdGpu(1, "AMD Radeon 8060S", AMD_VENDOR_ID, 0x1586, 0, 64 * 1024 ** 3, "gfx1151", "RDNA 3.5", is_uma=True)
        rec_with_1151 = recommend_build_targets([r9700, halo_1151], platform="win32")
        self.assertEqual(rec_with_1151.recommended_arches, ["gfx1201", "gfx1151"])
        self.assertTrue(rec_with_1151.is_mixed_arch)
        rec_solo_1036 = recommend_build_targets([igpu_1036], platform="win32")
        self.assertEqual(rec_solo_1036.recommended_arches, ["gfx1036"])
        self.assertFalse(rec_solo_1036.is_mixed_arch)

        # Mixed-arch Windows (R9700 + RX 7800 XT) -> Shape A combined single library
        rx7800 = DetectedAmdGpu(1, "AMD Radeon RX 7800 XT", AMD_VENDOR_ID, 0x747E, 0, 16 * 1024 ** 3, "gfx1101", "RDNA 3")
        rec_mix_win = recommend_build_targets([r9700, rx7800], platform="win32")
        self.assertEqual(rec_mix_win.recommended_arches, ["gfx1201", "gfx1101"])
        self.assertEqual(rec_mix_win.recommended_shape, "shape_a")
        self.assertTrue(rec_mix_win.is_mixed_arch)
        self.assertIn("ggml-multi-ar.dll", rec_mix_win.reason_zh)
        self.assertIn("2 GiB", rec_mix_win.reason_en)

        # Non-Windows 2+ arches -> Shape B
        rec_mix_lin = recommend_build_targets([r9700, rx7800], platform="linux")
        self.assertEqual(rec_mix_lin.recommended_shape, "shape_b")

        # 4 mixed arches on Windows -> Shape B
        rx9060 = DetectedAmdGpu(2, "AMD Radeon RX 9060 XT", AMD_VENDOR_ID, 0x7590, 0, 16 * 1024 ** 3, "gfx1200", "RDNA 4")
        rx7900 = DetectedAmdGpu(3, "AMD Radeon RX 7900 XTX", AMD_VENDOR_ID, 0x744C, 0, 24 * 1024 ** 3, "gfx1100", "RDNA 3")
        rec_four = recommend_build_targets([r9700, rx9060, rx7900, rx7800], platform="win32")
        self.assertEqual(rec_four.recommended_shape, "shape_b")
        self.assertEqual(len(rec_four.recommended_arches), 4)

        # Empty / unknown fallback
        rec_empty = recommend_build_targets([], platform="win32")
        self.assertEqual(rec_empty.recommended_arches, ["gfx1201"])
        self.assertEqual(rec_empty.recommended_shape, "shape_a")
        self.assertFalse(rec_empty.is_mixed_arch)

        # Live zero-VRAM DXGI probe on Windows host
        if os.name == "nt":
            live_gpus = detect_amd_gpus()
            if live_gpus:
                rec_live = recommend_build_targets(live_gpus, platform="win32")
                self.assertTrue(len(rec_live.recommended_arches) >= 1)
                if all(g.gfx_arch == "gfx1201" for g in live_gpus):
                    self.assertEqual(rec_live.recommended_arches, ["gfx1201"])
                    self.assertEqual(rec_live.recommended_shape, "shape_a")

    def test_bundled_attachments_never_skip_available_mtp_or_mmproj(self) -> None:
        for fam in list_catalog_families():
            for ed in fam.editions:
                bundled = ed.bundled_attachments()
                kinds = {a.kind for a in bundled}
                if ed.mtp_attachments():
                    self.assertIn("mtp", kinds)
                if ed.mmproj_attachments():
                    self.assertIn("mmproj", kinds)

    def test_gguf_full_model_with_mtp_suffix_not_misclassified(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "Qwen3.8-27B-Heretic"
            mdir.mkdir()
            main_model = mdir / "RVN-Q8_0-multilingual-mtp.gguf"
            _write_gguf(
                main_model,
                [
                    _kv_str("general.architecture", "qwen35"),
                    _kv_str("general.name", "Qwen38 Ara v5"),
                    _kv_u32("qwen35.block_count", 65),
                    _kv_u32("qwen35.nextn_predict_layers", 1),
                ],
                tensor_count=866,
            )
            mmproj = mdir / "mmproj-Qwen3.8-27B-Q8_0.gguf"
            _write_gguf(
                mmproj,
                [_kv_str("general.architecture", "clip"), _kv_u32("clip.vision.block_count", 27)],
                tensor_count=120,
            )
            info = read_gguf_info(main_model)
            self.assertFalse(info.is_mtp_draft)
            self.assertEqual(info.block_count, 65)

            # Real standalone MTP head (carries base model block_count=41, only 32 tensors)
            q4_dir = root / "Qwen4-35B-A3B"
            q4_dir.mkdir()
            q4_main = q4_dir / "Qwen4-35B-A3B-Q4_K_M.gguf"
            _write_gguf(
                q4_main,
                [_kv_str("general.architecture", "qwen4exp"), _kv_u32("qwen4exp.block_count", 40)],
                tensor_count=600,
            )
            q4_mtp = q4_dir / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
            _write_gguf(
                q4_mtp,
                [_kv_str("general.architecture", "qwen4exp"), _kv_u32("qwen4exp.block_count", 41)],
                tensor_count=32,
            )
            mtp_info = read_gguf_info(q4_mtp)
            self.assertTrue(mtp_info.is_mtp_draft)

            # Legacy subfolder named *-mtp must be ignored
            legacy_sub = q4_dir / "legacy-mtp"
            legacy_sub.mkdir()
            _write_gguf(legacy_sub / "stale-copy.gguf", [_kv_str("general.architecture", "qwen4exp")], tensor_count=10)

            entries = ModelLibraryScanner().scan([root])
            names = {e.primary_path.name for e in entries}
            self.assertEqual(names, {"RVN-Q8_0-multilingual-mtp.gguf", "Qwen4-35B-A3B-Q4_K_M.gguf"})
            by_name = {e.primary_path.name: e for e in entries}
            self.assertIsNotNone(by_name["RVN-Q8_0-multilingual-mtp.gguf"].mmproj_path)
            self.assertIsNotNone(by_name["Qwen4-35B-A3B-Q4_K_M.gguf"].mtp_draft_path)

    def test_preset_p0_p1_fields_roundtrip_and_legacy_compat(self) -> None:
        import json
        from rdna_launcher.core.presets import preset_to_launch_config

        with tempfile.TemporaryDirectory() as td:
            mm_stub = Path(td) / "mmproj.gguf"
            _write_gguf(mm_stub, [_kv_str("general.architecture", "clip")], tensor_count=1)
            pfile = Path(td) / "presets.json"
            mgr = PresetManager(pfile)
            p_new = LauncherPreset(
                id="p-r642",
                name="Upstream r642 Full",
                config={
                    "model_path": "model.gguf",
                    "use_mmproj": True,
                    "mmproj_path": str(mm_stub),
                    "mmproj_host_weights": True,
                    "kv_window": "32768",
                    "use_mtp": True,
                    "mtp_draft_path": "mtp.gguf",
                    "mtp_vocab_limit": 8192,
                    "mtp_vocab_balanced": False,
                    "mtp_vocab_fallback": False,
                    "moe_cache_mib": 128,
                    "extra_env": {
                        " GGML_SCHED_PIPE_WDDM_CAP ": " 0 ",
                        "   ": "should_drop",
                        "MOE_CPU_MISS_POOL": "1",
                    },
                },
            )
            mgr.add(p_new)

            mgr2 = PresetManager(pfile)
            loaded = mgr2.load()
            self.assertEqual(len(loaded), 1)
            cfg = loaded[0].config
            self.assertTrue(cfg["mmproj_host_weights"])
            self.assertEqual(cfg["kv_window"], "32768")
            self.assertEqual(cfg["mtp_vocab_limit"], 8192)
            self.assertFalse(cfg["mtp_vocab_balanced"])
            self.assertFalse(cfg["mtp_vocab_fallback"])
            self.assertEqual(cfg["moe_cache_mib"], 128)
            self.assertEqual(
                cfg["extra_env"],
                {"GGML_SCHED_PIPE_WDDM_CAP": "0", "MOE_CPU_MISS_POOL": "1"},
            )

            lc = preset_to_launch_config(loaded[0])
            self.assertTrue(lc.mmproj_host_weights)
            self.assertEqual(lc.kv_window, "32768")
            self.assertEqual(lc.mtp_vocab_limit, 8192)
            self.assertFalse(lc.mtp_vocab_balanced)
            self.assertFalse(lc.mtp_vocab_fallback)
            self.assertEqual(lc.moe_cache_mib, 128)
            self.assertEqual(
                lc.extra_env,
                {"GGML_SCHED_PIPE_WDDM_CAP": "0", "MOE_CPU_MISS_POOL": "1"},
            )

            # Legacy preset JSON missing all new P0/P1 fields must load cleanly with defaults
            legacy_file = Path(td) / "legacy_presets.json"
            legacy_payload = {
                "version": 1,
                "presets": [
                    {
                        "id": "legacy-1",
                        "name": "Legacy Preset",
                        "config": {
                            "model_path": "old.gguf",
                            "context_size": 32768,
                            "kv_quant": "k8v4",
                        },
                    }
                ],
            }
            legacy_file.write_text(json.dumps(legacy_payload), encoding="utf-8")
            mgr_legacy = PresetManager(legacy_file)
            leg_loaded = mgr_legacy.load()
            self.assertEqual(len(leg_loaded), 1)
            leg_lc = preset_to_launch_config(leg_loaded[0])
            self.assertEqual(leg_lc.extra_env, {})
            self.assertFalse(leg_lc.mmproj_host_weights)
            self.assertEqual(leg_lc.kv_window, "")
            self.assertEqual(leg_lc.mtp_vocab_limit, 0)
            self.assertTrue(leg_lc.mtp_vocab_balanced)
            self.assertTrue(leg_lc.mtp_vocab_fallback)
            self.assertIsNone(leg_lc.moe_cache_mib)

            # Hardening: _safe_bool (null preserves default, string "false"/"0"/"no"/"off" -> False),
            # kv_window unicode digits & > INT32_MAX, and illegal extra_env keys/NUL values
            from rdna_launcher.core.presets import normalize_preset_config

            norm_edge = normalize_preset_config({
                "mtp_vocab_balanced": None,
                "mtp_vocab_fallback": "false",
                "mmproj_host_weights": "true",
                "use_mtp": "0",
                "kv_window": "\u00b2",
                "extra_env": {
                    "VALID_KEY": "1",
                    "A=B": "drop_eq",
                    "A\x00B": "drop_nul_key",
                    "BAD KEY": "drop_space",
                    "NUL_VAL": "x\x00y",
                },
            })
            self.assertTrue(norm_edge["mtp_vocab_balanced"])
            self.assertFalse(norm_edge["mtp_vocab_fallback"])
            self.assertTrue(norm_edge["mmproj_host_weights"])
            self.assertFalse(norm_edge["use_mtp"])
            self.assertEqual(norm_edge["kv_window"], "")
            self.assertEqual(norm_edge["extra_env"], {"VALID_KEY": "1"})

            self.assertEqual(normalize_preset_config({"kv_window": "2147483647"})["kv_window"], "2147483647")
            self.assertEqual(normalize_preset_config({"kv_window": "2147483648"})["kv_window"], "")

            # Hand-edited preset with unicode digit in kv_window must NOT wipe PresetManager.load()
            unicode_file = Path(td) / "unicode_presets.json"
            unicode_file.write_text(
                json.dumps({"version": 1, "presets": [{"id": "u1", "name": "U1", "config": {"kv_window": "\u00b2"}}]}),
                encoding="utf-8",
            )
            u_loaded = PresetManager(unicode_file).load()
            self.assertEqual(len(u_loaded), 1)
            self.assertEqual(u_loaded[0].config["kv_window"], "")


if __name__ == "__main__":
    unittest.main()
