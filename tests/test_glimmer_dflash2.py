"""Regression tests for Muse-Glimmer 1.5 30B (dual edition) and DFlash2 speculative decoding."""
from __future__ import annotations

import json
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
    preset_to_launch_config,
)
from rdna_launcher.derive.budget import DFLASH2_RUNTIME_RESERVE_MIB, estimate_vram_budget
from rdna_launcher.derive.rdna_derive import derive_launch_plan
from rdna_launcher.derive.types import LaunchConfig
from rdna_launcher.hardware.devices import HipDevice
from rdna_launcher.models.catalog import (
    build_hf_download_url,
    get_family,
    list_catalog_families,
    parse_hf_tree_edition,
)
from rdna_launcher.models.gguf import GgufInfo, read_gguf_info
from rdna_launcher.models.library import ModelLibraryScanner
from rdna_launcher.models.output_limits import get_output_limits


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_str(key: str, val: str) -> bytes:
    return _pack_str(key) + struct.pack("<I", 8) + _pack_str(val)


def _kv_u32(key: str, val: int) -> bytes:
    return _pack_str(key) + struct.pack("<II", 4, int(val))


def _kv_bool_array(key: str, vals: list[bool]) -> bytes:
    return (
        _pack_str(key)
        + struct.pack("<IIQ", 9, 7, len(vals))
        + bytes(1 if v else 0 for v in vals)
    )


def _write_gguf(path: Path, kvs: list[bytes], *, tensor_count: int = 0, pad_bytes: int = 0) -> None:
    header = b"GGUF" + struct.pack("<IQQ", 3, tensor_count, len(kvs)) + b"".join(kvs)
    path.write_bytes(header + (b"\x00" * pad_bytes))


def _r9700(idx: int = 0) -> HipDevice:
    return HipDevice(
        id=f"ROCm{idx}",
        index=idx,
        name="AMD Radeon AI PRO R9700",
        arch="gfx1201",
        vram_total_mib=32768,
        vram_free_mib=31744,
    )


def _glimmer_kvs(name: str, *, context_length: int = 1048576) -> list[bytes]:
    pattern = [(i % 4) < 3 for i in range(52)]
    return [
        _kv_str("general.architecture", "muse-glimmer"),
        _kv_str("general.name", name),
        _kv_u32("muse-glimmer.block_count", 52),
        _kv_u32("muse-glimmer.context_length", context_length),
        _kv_u32("muse-glimmer.embedding_length", 6656),
        _kv_u32("muse-glimmer.attention.head_count", 32),
        _kv_u32("muse-glimmer.attention.head_count_kv", 2),
        _kv_u32("muse-glimmer.attention.key_length", 128),
        _kv_u32("muse-glimmer.attention.value_length", 128),
        _kv_u32("muse-glimmer.attention.sliding_window", 2048),
        _kv_bool_array("muse-glimmer.attention.sliding_window_pattern", pattern),
    ]


class TestGlimmerCatalogAndScanner(unittest.TestCase):
    def test_catalog_adds_only_one_glimmer_family_with_two_editions(self) -> None:
        families = list_catalog_families()
        fam_ids = [f.id for f in families]
        for qwen_id in ("qwen4-35b-a3b", "qwen3.8-27b", "qwen3.8-flash-next"):
            self.assertIn(qwen_id, fam_ids)
        glimmer_fams = [f for f in families if "glimmer" in f.id.lower()]
        self.assertEqual(len(glimmer_fams), 1)
        fam = get_family("muse-glimmer-1.5-30b")
        self.assertIsNotNone(fam)
        assert fam is not None
        self.assertFalse(fam.is_moe)
        self.assertEqual(fam.arch_hint, "muse-glimmer")
        self.assertEqual(len(fam.editions), 2)

        off = next(e for e in fam.editions if e.edition_kind == "official")
        unc = next(e for e in fam.editions if e.edition_kind == "uncensored")
        self.assertEqual(off.repo_id, "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(unc.repo_id, "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF")
        self.assertNotEqual(off.subdir_name, unc.subdir_name)

        # Official INT4-Q4_K exact HF blob sizes
        self.assertEqual(len(off.quants), 1)
        self.assertEqual(off.quants[0].quant, "INT4-Q4_K")
        self.assertEqual(off.quants[0].files[0].filename, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertEqual(off.quants[0].total_bytes, 15_686_273_440)
        self.assertEqual(off.mtp_attachments(), [])
        self.assertEqual(len(off.dflash2_attachments()), 1)
        self.assertEqual(off.dflash2_attachments()[0].file.size_bytes, 1_883_980_192)
        self.assertEqual(len(off.mmproj_attachments()), 1)
        self.assertEqual(off.mmproj_attachments()[0].file.size_bytes, 1_664_293_760)

        # Community multi-tier IQ2..Q8 including Q4_K_M, no dflash/LoRA in quants
        unc_files = [cf.filename for q in unc.quants for cf in q.files]
        self.assertIn("Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", unc_files)
        self.assertTrue(any("IQ2_" in fn for fn in unc_files))
        self.assertTrue(any("Q8_0" in fn for fn in unc_files))
        for fn in unc_files:
            self.assertFalse(fn.lower().startswith("dflash-"), fn)
            self.assertNotIn("lora", fn.lower(), fn)
        q4km = next(q for q in unc.quants if q.quant == "Q4_K_M")
        self.assertTrue(q4km.recommended)
        self.assertEqual(q4km.total_bytes, 16_935_316_192)

        self.assertEqual(unc.mtp_attachments(), [])
        df_sizes = {a.file.filename: a.file.size_bytes for a in unc.dflash2_attachments()}
        self.assertEqual(
            df_sizes,
            {
                "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf": 1_573_620_736,
                "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf": 2_959_526_912,
            },
        )
        mm_sizes = {a.file.filename: a.file.size_bytes for a in unc.mmproj_attachments()}
        self.assertEqual(
            mm_sizes,
            {
                "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf": 3_852_786_720,
                "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf": 3_849_174_048,
            },
        )

        # Bundled selection picks exactly one dflash2 and one mmproj
        picked = unc.bundled_attachments(
            dflash2_filename="dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
            mmproj_filename="mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf",
        )
        self.assertEqual([a.kind for a in picked], ["dflash2", "mmproj"])
        self.assertEqual(
            [a.file.filename for a in picked],
            ["dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf"],
        )

        # Custom configurable HTTP source works without hardcoding official HTTPS
        url = build_hf_download_url(off.repo_id, off.quants[0].files[0].remote_path, "http://127.0.0.1:9999")
        self.assertEqual(
            url,
            "http://127.0.0.1:9999/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf?download=true",
        )

    def test_parse_hf_tree_separates_dflash2_and_excludes_lora(self) -> None:
        tree = [
            {"type": "file", "path": "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", "size": 16_935_316_192},
            {"type": "file", "path": "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf", "size": 8_624_800},
            {"type": "file", "path": "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", "size": 1_573_620_736},
            {"type": "file", "path": "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", "size": 2_959_526_912},
            {"type": "file", "path": "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf", "size": 3_852_786_720},
        ]
        ed = parse_hf_tree_edition("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", tree)
        self.assertEqual([q.quant for q in ed.quants], ["Q4_K_M"])
        self.assertEqual(ed.mtp_attachments(), [])
        self.assertEqual(len(ed.dflash2_attachments()), 2)
        self.assertEqual(len(ed.mmproj_attachments()), 1)

    def test_same_dir_dual_edition_and_unrelated_model_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "Shared"
            d.mkdir()
            _write_gguf(d / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", _glimmer_kvs("Glimmer-INT4"), tensor_count=400)
            _write_gguf(d / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", _glimmer_kvs("Glimmer-Uncensored"), tensor_count=400)
            _write_gguf(d / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", [_kv_str("general.architecture", "dflash"), _kv_u32("dflash.block_size", 16)], tensor_count=60)
            _write_gguf(d / "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", [_kv_str("general.architecture", "dflash"), _kv_u32("dflash.block_size", 16)], tensor_count=60)
            _write_gguf(d / "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", [_kv_str("general.architecture", "dflash"), _kv_u32("dflash.block_size", 16)], tensor_count=60)
            _write_gguf(d / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", [_kv_str("general.architecture", "clip"), _kv_u32("clip.vision.block_count", 50)], tensor_count=200)
            _write_gguf(d / "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf", [_kv_str("general.architecture", "clip"), _kv_u32("clip.vision.block_count", 50)], tensor_count=200)
            _write_gguf(d / "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf", [_kv_str("general.type", "adapter"), _kv_str("adapter.type", "lora")], tensor_count=40)
            _write_gguf(d / "Qwen3.8-27B-Q4_K_M.gguf", [_kv_str("general.architecture", "qwen35"), _kv_str("general.name", "Qwen3.8-27B")], tensor_count=500)

            entries = {e.primary_path.name: e for e in ModelLibraryScanner().scan([d])}
            # LoRA and dflash and mmproj must NEVER appear as main models
            self.assertEqual(
                set(entries.keys()),
                {
                    "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                    "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf",
                    "Qwen3.8-27B-Q4_K_M.gguf",
                },
            )
            off = entries["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"]
            unc = entries["Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"]
            qwen = entries["Qwen3.8-27B-Q4_K_M.gguf"]

            self.assertIsNone(off.mtp_draft_path)
            self.assertIsNone(unc.mtp_draft_path)
            self.assertEqual(off.dflash2_draft_path.name, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
            self.assertEqual(off.mmproj_path.name, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
            self.assertEqual(unc.dflash2_draft_path.name, "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf")
            self.assertEqual(unc.mmproj_path.name, "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf")
            self.assertIsNone(qwen.dflash2_draft_path)
            self.assertIsNone(qwen.mmproj_path)
            self.assertIn("dflash2", off.tags)
            self.assertNotIn("mtp", off.tags)

    def test_missing_or_corrupt_attachments_fallback_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "GlimmerMissing"
            d.mkdir()
            _write_gguf(d / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", _glimmer_kvs("Glimmer-INT4"), tensor_count=400)
            # Only community dflash (non-INT4) + corrupt mmproj present
            _write_gguf(d / "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", [_kv_str("general.architecture", "dflash")], tensor_count=50)
            (d / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf").write_bytes(b"CORRUPT_NOT_GGUF")

            entries = ModelLibraryScanner().scan([d])
            self.assertEqual(len(entries), 1)
            e = entries[0]
            self.assertIsNone(e.dflash2_draft_path)
            self.assertIsNone(e.mmproj_path)

            # Corrupt dflash file in same dir as uncensored model is ignored
            d2 = Path(td) / "GlimmerCorruptDraft"
            d2.mkdir()
            _write_gguf(d2 / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", _glimmer_kvs("Glimmer-Unc"), tensor_count=400)
            (d2 / "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf").write_bytes(b"BAD!" + b"\x00" * 64)
            e2 = ModelLibraryScanner().scan([d2])[0]
            self.assertIsNone(e2.dflash2_draft_path)

    def test_separate_catalog_subdirs_group_under_same_family(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d_off = root / "Muse-Glimmer-1.5-30B-Official"
            d_unc = root / "Muse-Glimmer-1.5-30B-Uncensored"
            d_off.mkdir()
            d_unc.mkdir()
            _write_gguf(d_off / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", _glimmer_kvs("Glimmer-Off"), tensor_count=400)
            _write_gguf(d_unc / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", _glimmer_kvs("Glimmer-Unc"), tensor_count=400)

            entries = ModelLibraryScanner().scan([root])
            self.assertEqual({e.family_name for e in entries}, {"Muse-Glimmer-1.5-30B"})
            self.assertEqual({e.edition for e in entries}, {"official", "uncensored"})

    def test_output_limits_for_muse_glimmer_not_max_default(self) -> None:
        lim = get_output_limits("muse-glimmer", model_context_length=1048576)
        self.assertEqual(lim.family, "muse-glimmer")
        self.assertEqual(lim.default_context, 32768)
        self.assertLess(lim.default_context, lim.max_context_hint)


class TestDFlash2DeriveBudgetAndPresets(unittest.TestCase):
    def test_dflash2_argv_exclusive_with_mtp_and_no_draft_max_or_moe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_p = root / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
            df_p = root / "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
            mm_p = root / "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"
            mtp_p = root / "mtp-fake.gguf"
            _write_gguf(model_p, _glimmer_kvs("Glimmer-Unc"), tensor_count=400)
            _write_gguf(df_p, [_kv_str("general.architecture", "dflash"), _kv_u32("dflash.block_size", 16)], tensor_count=60, pad_bytes=4 * 1024 * 1024)
            _write_gguf(mm_p, [_kv_str("general.architecture", "clip"), _kv_u32("clip.vision.block_count", 50)], tensor_count=100, pad_bytes=3 * 1024 * 1024)
            _write_gguf(mtp_p, [_kv_str("general.architecture", "qwen35"), _kv_str("general.type", "draft")], tensor_count=30)

            info = read_gguf_info(model_p)
            info.total_size_bytes = 16_935_316_192

            # Legacy default: disabled, no new flags
            p_off = derive_launch_plan(LaunchConfig(model_path=str(model_p)), [_r9700(0)], info)
            self.assertNotIn("--spec-type", p_off.argv)
            self.assertNotIn("-md", p_off.argv)
            self.assertNotIn("--draft-max", p_off.argv)
            self.assertEqual(p_off.budget.dflash2_overhead_mib, 0)

            # Explicit DFlash2 + n_max=15 + accidental use_mtp=True + accidental cmoe
            cfg = LaunchConfig(
                model_path=str(model_p),
                moe_offload_mode="cmoe",
                cmoe_enabled=True,
                use_dflash2=True,
                dflash2_draft_path=str(df_p),
                dflash2_n_max=15,
                use_mtp=True,
                mtp_draft_path=str(mtp_p),
                use_mmproj=True,
                mmproj_path=str(mm_p),
                context_size=32768,
            )
            p_on = derive_launch_plan(cfg, [_r9700(0)], info)
            self.assertEqual(p_on.argv.count("--spec-type"), 1)
            self.assertEqual(p_on.argv.count("-md"), 1)
            self.assertEqual(p_on.argv[p_on.argv.index("--spec-type") + 1], "draft-dflash2")
            self.assertEqual(p_on.argv[p_on.argv.index("-md") + 1], str(df_p))
            self.assertEqual(p_on.argv[p_on.argv.index("--spec-draft-n-max") + 1], "15")
            self.assertNotIn("--draft-max", p_on.argv)
            self.assertNotIn("--spec-draft-mtp-vocab", p_on.argv)
            self.assertIn("--mmproj", p_on.argv)
            self.assertNotIn("-cmoe", p_on.argv)
            self.assertNotIn("-lme", p_on.argv)
            self.assertNotIn("MOE_EXPERT_HEATMAP", p_on.env)
            self.assertGreater(p_on.budget.dflash2_overhead_mib, DFLASH2_RUNTIME_RESERVE_MIB)
            self.assertEqual(p_on.budget.mtp_overhead_mib, 0)

            # Clamp >15 to 15 with warning
            cfg_clamp = LaunchConfig(
                model_path=str(model_p),
                use_dflash2=True,
                dflash2_draft_path=str(df_p),
                dflash2_n_max=25,
            )
            p_clamp = derive_launch_plan(cfg_clamp, [_r9700(0)], info)
            self.assertEqual(p_clamp.argv[p_clamp.argv.index("--spec-draft-n-max") + 1], "15")
            self.assertTrue(any("15" in w for w in p_clamp.warnings))

            # Invalid DFlash2 attachments (missing, 0-byte, corrupt, mtp file, main model, LoRA)
            bad_zero = root / "dflash-zero.gguf"
            bad_zero.write_bytes(b"")
            bad_corrupt = root / "dflash-bad.gguf"
            bad_corrupt.write_bytes(b"NOPE")
            lora_p = root / "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"
            _write_gguf(lora_p, [_kv_str("general.type", "adapter")], tensor_count=20)
            for bad_path in (root / "missing-dflash.gguf", bad_zero, bad_corrupt, mtp_p, model_p, lora_p):
                p_bad = derive_launch_plan(
                    LaunchConfig(model_path=str(model_p), use_dflash2=True, dflash2_draft_path=str(bad_path)),
                    [_r9700(0)],
                    info,
                )
                self.assertNotIn("--spec-type", p_bad.argv, f"should skip {bad_path}")
                self.assertNotIn("-md", p_bad.argv, f"should skip {bad_path}")
                self.assertNotIn("--spec-draft-n-max", p_bad.argv, f"should skip {bad_path}")
                self.assertEqual(p_bad.budget.dflash2_overhead_mib, 0)
                self.assertTrue(any("DFlash2 disabled" in w for w in p_bad.warnings))

            # 0-byte or corrupt mmproj skipped cleanly
            zero_mm = root / "mmproj-zero.gguf"
            zero_mm.write_bytes(b"")
            bad_mm = root / "mmproj-bad.gguf"
            bad_mm.write_bytes(b"NOPE")
            for mm_bad in (zero_mm, bad_mm):
                p_bad_mm = derive_launch_plan(
                    LaunchConfig(model_path=str(model_p), use_mmproj=True, mmproj_path=str(mm_bad)),
                    [_r9700(0)],
                    info,
                )
                self.assertNotIn("--mmproj", p_bad_mm.argv)
                self.assertEqual(p_bad_mm.budget.mmproj_overhead_mib, 0)

    def test_swa_kv_estimate_and_recommended_preset_and_legacy_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m_dir = root / "Muse-Glimmer-1.5-30B-Uncensored"
            m_dir.mkdir()
            mp = m_dir / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
            df = m_dir / "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
            mm = m_dir / "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"
            _write_gguf(mp, _glimmer_kvs("Glimmer-Unc"), tensor_count=400)
            _write_gguf(df, [_kv_str("general.architecture", "dflash")], tensor_count=60)
            _write_gguf(mm, [_kv_str("general.architecture", "clip")], tensor_count=100)

            model = ModelLibraryScanner().scan([root])[0]
            assert model.info is not None
            model.info.total_size_bytes = 16_935_316_192

            # SWA 52L (39 local 2048 + 13 global) @ 128K k8v4 must be well under 1024 MiB (vs >2600 MiB if all global)
            b_swa = estimate_vram_budget(
                LaunchConfig(model_path=str(mp), context_size=131072, kv_quant="k8v4"),
                [_r9700(0)],
                model.info,
            )
            self.assertLess(b_swa.kv_cache_mib, 900)
            self.assertGreater(b_swa.kv_cache_mib, 600)

            # Real attachment sizes via size_bytes hint (including mmproj_host_weights)
            b_real = estimate_vram_budget(
                LaunchConfig(
                    model_path=str(mp),
                    context_size=32768,
                    kv_quant="k8v4",
                    use_dflash2=True,
                    dflash2_draft_path=str(df),
                    dflash2_size_bytes=1_573_620_736,
                    use_mmproj=True,
                    mmproj_path=str(mm),
                    mmproj_size_bytes=3_852_786_720,
                    mmproj_host_weights=True,
                ),
                [_r9700(0)],
                model.info,
                host_ram_available_mib=32768,
            )
            self.assertGreater(b_real.dflash2_overhead_mib, 1900)
            self.assertEqual(b_real.mmproj_overhead_mib, 320)
            self.assertGreater(b_real.mmproj_host_mib, 3300)

            # Starter preset uses DFlash2 (not MTP), no MoE, and reasonable context (never 1M)
            starters = generate_recommended_presets([model], devices=[_r9700(0)])
            self.assertEqual(len(starters), 1)
            sp = starters[0]
            self.assertTrue(sp.config["use_dflash2"])
            self.assertFalse(sp.config["use_mtp"])
            self.assertEqual(sp.config["moe_offload_mode"], "none")
            self.assertEqual(sp.config["moe_heatmap_mode"], "off")
            self.assertLessEqual(sp.config["context_size"], 131072)
            lc = preset_to_launch_config(sp, model)
            self.assertTrue(lc.use_dflash2)
            self.assertFalse(lc.use_mtp)
            self.assertEqual(lc.moe_offload_mode, "none")

            s_zh = format_preset_summary(sp, [model], [_r9700(0)], lang="zh")
            self.assertIn("加速生成 (DFlash2)", s_zh["tags"])
            s_en = format_preset_summary(sp, [model], [_r9700(0)], lang="en")
            self.assertIn("Fast Gen (DFlash2)", s_en["tags"])

            # Legacy preset JSON roundtrip keeps DFlash2 disabled safely
            pfile = root / "presets.json"
            pfile.write_text(
                json.dumps({"version": 1, "presets": [{"id": "old", "name": "Old", "config": {"model_path": str(mp)}}]}),
                encoding="utf-8",
            )
            mgr = PresetManager(pfile)
            loaded = mgr.load()
            self.assertFalse(loaded[0].config["use_dflash2"])
            self.assertEqual(loaded[0].config["dflash2_n_max"], 0)


class TestGlimmerGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_view_models_and_wizard_dflash2_and_total_size(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.view_models import ModelLibraryView
        from rdna_launcher.gui.wizard import FirstRunWizard

        i18n = I18n("zh")
        view = ModelLibraryView(i18n)
        idx_fam = view.combo_family.findData("muse-glimmer-1.5-30b")
        self.assertGreaterEqual(idx_fam, 0)
        view.combo_family.setCurrentIndex(idx_fam)
        view.set_edition_kind("official")
        self.assertFalse(view.combo_mtp.isVisibleTo(view))
        self.assertTrue(view.lbl_dflash2_bundle.isVisibleTo(view))
        self.assertIn("DFlash2", view.lbl_dflash2_bundle.text())

        view.set_edition_kind("uncensored")
        self.assertTrue(view.combo_dflash2.isVisibleTo(view))
        self.assertTrue(view.combo_mmproj.isVisibleTo(view))
        total_before = view.lbl_dl_total.text()
        idx_q8 = next(
            i for i in range(view.combo_dflash2.count())
            if "Q8_0" in view.combo_dflash2.itemText(i)
        )
        view.combo_dflash2.setCurrentIndex(idx_q8)
        total_after = view.lbl_dl_total.text()
        self.assertNotEqual(total_before, total_after)
        self.assertEqual(len(view._selected_attachments()), 2)
        self.assertEqual({a.kind for a in view._selected_attachments()}, {"dflash2", "mmproj"})

        # Custom repo parsing preview
        ed = parse_hf_tree_edition(
            "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
            [
                {"type": "file", "path": "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", "size": 16_935_316_192},
                {"type": "file", "path": "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf", "size": 8_624_800},
                {"type": "file", "path": "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", "size": 1_573_620_736},
                {"type": "file", "path": "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", "size": 2_959_526_912},
                {"type": "file", "path": "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf", "size": 3_852_786_720},
            ],
        )
        view._custom_edition = ed
        view._populate_custom_attachments(ed)
        self.assertEqual(view.combo_custom_dflash2.count(), 2)
        self.assertEqual(view.combo_custom_mtp.count(), 0)
        view.close()
        view.deleteLater()

        # FirstRunWizard links DFlash2 selection & total size
        wiz = FirstRunWizard(i18n)
        widx = wiz.combo_family.findData("muse-glimmer-1.5-30b")
        self.assertGreaterEqual(widx, 0)
        wiz.combo_family.setCurrentIndex(widx)
        wiz.set_edition_kind("uncensored")
        self.assertEqual(wiz.combo_dflash2.count(), 2)
        self.assertEqual(wiz.combo_mmproj.count(), 2)
        spec = wiz._collect_download_spec()
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(len(spec["files"]), 3)
        wiz.close()
        wiz.deleteLater()

    def test_preset_wizard_and_editor_hide_moe_and_drive_dflash2(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d_off = root / "Muse-Glimmer-1.5-30B-Official"
            d_unc = root / "Muse-Glimmer-1.5-30B-Uncensored"
            d_off.mkdir()
            d_unc.mkdir()
            _write_gguf(d_off / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", _glimmer_kvs("Glimmer-Off"), tensor_count=400)
            _write_gguf(d_off / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", [_kv_str("general.architecture", "dflash")], tensor_count=60)
            _write_gguf(d_off / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", [_kv_str("general.architecture", "clip")], tensor_count=100)
            _write_gguf(d_unc / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", _glimmer_kvs("Glimmer-Unc"), tensor_count=400)
            _write_gguf(d_unc / "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", [_kv_str("general.architecture", "dflash")], tensor_count=60)
            _write_gguf(d_unc / "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf", [_kv_str("general.architecture", "clip")], tensor_count=100)

            models = ModelLibraryScanner().scan([root])
            i18n = I18n("zh")

            pw = PresetWizardDialog(i18n, models=models, devices=[_r9700(0)])
            self.assertEqual(pw._family_order, ["Muse-Glimmer-1.5-30B"])
            self.assertTrue(pw.chk_dflash2.isChecked())
            self.assertFalse(pw.chk_mtp.isChecked())
            self.assertFalse(pw.row_mtp.isVisibleTo(pw))
            cfg = pw.export_config()
            self.assertTrue(cfg["use_dflash2"])
            self.assertFalse(cfg["use_mtp"])
            self.assertEqual(cfg["moe_offload_mode"], "none")
            pw.close()
            pw.deleteLater()

            ed = PresetEditorDialog(
                i18n,
                models=models,
                devices=[_r9700(0)],
                preset=LauncherPreset(id="g1", name="Glimmer Test", config=cfg),
            )
            self.assertFalse(ed.combo_moe_mode.isVisibleTo(ed))
            self.assertFalse(ed.preset_buttons["dual_gpu_moe"].isVisibleTo(ed))
            self.assertFalse(ed.preset_buttons["single_gpu_spill"].isVisibleTo(ed))
            self.assertTrue(ed.spin_batch.isVisibleTo(ed))
            self.assertTrue(ed.row_dflash2_top.isVisibleTo(ed))
            self.assertFalse(ed.row_mtp_top.isVisibleTo(ed))
            self.assertFalse(ed.lbl_mtp_vocab.isVisibleTo(ed))
            self.assertFalse(ed.combo_mtp_vocab.isVisibleTo(ed))
            idx_15 = ed.combo_dflash2_n_max.findData(15)
            self.assertGreaterEqual(idx_15, 0)
            ed.combo_dflash2_n_max.setCurrentIndex(idx_15)
            plan = ed.current_plan
            self.assertIsNotNone(plan)
            assert plan is not None
            self.assertIn("draft-dflash2", plan.argv)
            self.assertIn("--spec-draft-n-max", plan.argv)
            self.assertNotIn("--draft-max", plan.argv)
            self.assertNotIn("-cmoe", plan.argv)
            ed.close()
            ed.deleteLater()

    def test_round2_deleted_attachments_and_auto_vs_manual_dflash2(self) -> None:
        from rdna_launcher.core.presets import normalize_preset_config, resolve_preset_attachments
        from rdna_launcher.derive.budget import validate_dflash2_draft_path, validate_mmproj_path_if_present
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertFalse(validate_mmproj_path_if_present(str(root / "missing-mmproj.gguf"))[0])
            self.assertFalse(validate_dflash2_draft_path(str(root / "missing-dflash.gguf"))[0])

            mdir = root / "Muse-Glimmer-1.5-30B-Official"
            mdir.mkdir()
            mp = mdir / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            df = mdir / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            mm = mdir / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
            _write_gguf(mp, _glimmer_kvs("Glimmer-Off"), tensor_count=400)
            _write_gguf(df, [_kv_str("general.architecture", "dflash")], tensor_count=60, pad_bytes=2 * 1024 * 1024)
            _write_gguf(mm, [_kv_str("general.architecture", "clip")], tensor_count=100, pad_bytes=2 * 1024 * 1024)

            saved = LauncherPreset(
                id="p-del",
                name="Saved",
                config=normalize_preset_config({
                    "model_path": str(mp),
                    "use_dflash2": True,
                    "dflash2_draft_path": str(df),
                    "dflash2_n_max": 7,
                    "auto_dflash2": False,
                    "use_mmproj": True,
                    "mmproj_path": str(mm),
                    "mmproj_host_weights": True,
                    "moe_offload_mode": "none",
                    "lme_mode": "off",
                }),
            )

            # Delete both attachments after preset was saved
            df.unlink()
            mm.unlink()
            m_after = ModelLibraryScanner().scan([root])[0]

            # model=None and model=m_after both sanitize cleanly with warnings
            for mdl in (None, m_after):
                _, warns = resolve_preset_attachments(saved.config, mdl)
                self.assertTrue(len(warns) >= 2)
                lc = preset_to_launch_config(saved, model=mdl)
                self.assertFalse(lc.use_mmproj)
                self.assertEqual(lc.mmproj_path, "")
                self.assertFalse(lc.mmproj_host_weights)
                self.assertFalse(lc.use_dflash2)
                self.assertEqual(lc.dflash2_draft_path, "")
                self.assertEqual(lc.dflash2_n_max, 0)
                plan = derive_launch_plan(lc, [_r9700(0)], mdl.info if mdl else None)
                self.assertNotIn("--mmproj", plan.argv)
                self.assertNotIn("--mmproj-host-weights", plan.argv)
                self.assertNotIn("--spec-type", plan.argv)
                self.assertEqual(plan.budget.mmproj_overhead_mib, 0)
                self.assertEqual(plan.budget.mmproj_host_mib, 0)
                self.assertEqual(plan.budget.dflash2_overhead_mib, 0)

            # Direct derive_launch_plan with deleted mmproj + host_weights=True
            p_dir = derive_launch_plan(
                LaunchConfig(model_path=str(mp), use_mmproj=True, mmproj_path=str(mm), mmproj_host_weights=True),
                [_r9700(0)],
                m_after.info,
            )
            self.assertNotIn("--mmproj", p_dir.argv)
            self.assertNotIn("--mmproj-host-weights", p_dir.argv)
            self.assertEqual(p_dir.budget.mmproj_overhead_mib, 0)
            self.assertEqual(p_dir.budget.mmproj_host_mib, 0)
            self.assertTrue(any("mmproj" in w for w in p_dir.warnings))

            # Editor with deleted attachments (model present AND model missing)
            i18n = I18n("zh")
            for models_list in ([m_after], []):
                ed = PresetEditorDialog(i18n, models=models_list, devices=[_r9700(0)], preset=saved)
                self.assertFalse(ed.chk_mmproj.isChecked())
                self.assertFalse(ed.chk_mmproj_host.isChecked())
                self.assertFalse(ed.chk_dflash2.isChecked())
                self.assertEqual(ed.edit_dflash2_path.text(), "")
                exp = ed.export_config()
                self.assertFalse(exp["use_mmproj"])
                self.assertEqual(exp["mmproj_path"], "")
                self.assertFalse(exp["use_dflash2"])
                self.assertEqual(exp["dflash2_draft_path"], "")
                self.assertNotIn("--mmproj", ed.current_plan.argv)
                self.assertNotIn("--spec-type", ed.current_plan.argv)
                self.assertEqual(ed.current_plan.budget.mmproj_overhead_mib, 0)
                self.assertEqual(ed.current_plan.budget.dflash2_overhead_mib, 0)
                self.assertIn("⚠", ed.txt_reasons.toPlainText())
                ed.close()
                ed.deleteLater()

            # Auto vs explicit manual DFlash2 on deletion/replacement
            df_q4 = mdir / "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
            df_q8 = mdir / "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
            df_int4 = mdir / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            _write_gguf(df_q4, [_kv_str("general.architecture", "dflash")], tensor_count=60)
            _write_gguf(df_q8, [_kv_str("general.architecture", "dflash")], tensor_count=60)
            _write_gguf(df_int4, [_kv_str("general.architecture", "dflash")], tensor_count=60)
            m_repl = ModelLibraryScanner().scan([root])[0]

            # auto_dflash2=True refreshes missing draft to matched replacement
            cfg_auto, w_auto = resolve_preset_attachments(
                {"model_path": str(mp), "use_dflash2": True, "auto_dflash2": True, "dflash2_draft_path": str(root / "gone.gguf")},
                m_repl,
            )
            self.assertTrue(cfg_auto["use_dflash2"])
            self.assertEqual(Path(cfg_auto["dflash2_draft_path"]).name, df_int4.name)
            self.assertTrue(any("refreshed" in w for w in w_auto))

            # auto_dflash2=False with deleted draft NEVER cross-pairs to another draft
            cfg_man_del, _ = resolve_preset_attachments(
                {"model_path": str(mp), "use_dflash2": True, "auto_dflash2": False, "dflash2_draft_path": str(root / "gone.gguf")},
                m_repl,
            )
            self.assertFalse(cfg_man_del["use_dflash2"])
            self.assertEqual(cfg_man_del["dflash2_draft_path"], "")

            # auto_dflash2=False with VALID explicit draft (Q8_0) preserves it
            cfg_man_ok, w_man_ok = resolve_preset_attachments(
                {"model_path": str(mp), "use_dflash2": True, "auto_dflash2": False, "dflash2_draft_path": str(df_q8)},
                m_repl,
            )
            self.assertTrue(cfg_man_ok["use_dflash2"])
            self.assertEqual(Path(cfg_man_ok["dflash2_draft_path"]).name, df_q8.name)
            self.assertEqual(w_man_ok, [])

    def test_round2_disguised_arch_conflicts_and_lora_boundaries(self) -> None:
        from rdna_launcher.derive.budget import validate_dflash2_draft_path, validate_mmproj_path_if_present

        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "Disguised"
            d.mkdir()
            main_m = d / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
            _write_gguf(main_m, _glimmer_kvs("Glimmer"), tensor_count=400)

            bad_cases = {
                "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf": [_kv_str("general.architecture", "llama")],
                "dflash-Muse-Glimmer-1.5-30B-wrong-qwen.gguf": [_kv_str("general.architecture", "qwen35")],
                "dflash-Muse-Glimmer-1.5-30B-wrong-glimmer.gguf": [_kv_str("general.architecture", "muse-glimmer")],
                "dflash-fake-clip.gguf": [_kv_str("general.architecture", "clip")],
                "dflash-fake-adapter.gguf": [_kv_str("general.type", "adapter"), _kv_str("adapter.type", "lora")],
                "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf": [_kv_str("general.architecture", "llama")],
                "mmproj-Muse-Glimmer-1.5-30B-Uncensored-wrong-dflash.gguf": [_kv_str("general.architecture", "dflash")],
                "mtp-fake-dflash-arch.gguf": [_kv_str("general.architecture", "dflash")],
            }
            for fn, kvs in bad_cases.items():
                fp = d / fn
                _write_gguf(fp, kvs, tensor_count=40)
                info_bad = read_gguf_info(fp)
                self.assertFalse(info_bad.is_dflash2_draft, f"is_dflash2_draft should be False for {fn}")
                self.assertFalse(info_bad.is_mmproj, f"is_mmproj should be False for {fn}")
                self.assertFalse(info_bad.is_mtp_draft, f"is_mtp_draft should be False for {fn}")
                self.assertFalse(validate_dflash2_draft_path(str(fp))[0], f"dflash2 should reject {fn}")
                self.assertFalse(validate_mmproj_path_if_present(str(fp))[0], f"mmproj should reject {fn}")

            # Disguised files must neither pair nor masquerade as main models
            entries = ModelLibraryScanner().scan([d])
            self.assertEqual([e.primary_path.name for e in entries], [main_m.name])
            self.assertIsNone(entries[0].dflash2_draft_path)
            self.assertIsNone(entries[0].mmproj_path)
            self.assertIsNone(entries[0].mtp_draft_path)

            # LoRA edge cases in both HF parser and local scanner, without false positives
            ed_lora = parse_hf_tree_edition(
                "AtomicChat/Test-GGUF",
                [
                    {"type": "file", "path": "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", "size": 1000},
                    {"type": "file", "path": "Flora-Q4_K_M.gguf", "size": 1000},
                    {"type": "file", "path": "Explorer-Q4_K_M.gguf", "size": 1000},
                    {"type": "file", "path": "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf", "size": 100},
                    {"type": "file", "path": "LoRA-Muse-Glimmer-1.5-30B.gguf", "size": 100},
                    {"type": "file", "path": "Muse-Glimmer-1.5-30B-LoRA-Q4_K_M.gguf", "size": 100},
                    {"type": "file", "path": "Muse-Glimmer-1.5-30B.lora.gguf", "size": 100},
                    {"type": "file", "path": "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", "size": 1_573_620_736},
                    {"type": "file", "path": "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf", "size": 3_852_786_720},
                ],
            )
            self.assertEqual(
                {q.files[0].filename for q in ed_lora.quants},
                {"Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", "Flora-Q4_K_M.gguf", "Explorer-Q4_K_M.gguf"},
            )
            # Short labels + full filenames retained
            df_att = ed_lora.dflash2_attachments()[0]
            self.assertEqual(df_att.label, "DFlash2 Q4_0 (1.47 GiB)")
            self.assertEqual(df_att.file.filename, "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf")

    def test_round2_editor_model_switching_resets_state_and_ui_polish(self) -> None:
        from rdna_launcher.gui.i18n import I18n, STRINGS
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.view_models import ModelLibraryView

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d_off = root / "Muse-Glimmer-1.5-30B-Official"
            d_unc = root / "Muse-Glimmer-1.5-30B-Uncensored"
            d_q_bare = root / "Qwen4-NoAttach"
            d_q_mtp = root / "Qwen4-WithMtp"
            for p in (d_off, d_unc, d_q_bare, d_q_mtp):
                p.mkdir()
            _write_gguf(d_off / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", _glimmer_kvs("Glimmer-Off"), tensor_count=400)
            _write_gguf(d_off / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", [_kv_str("general.architecture", "dflash")], tensor_count=60, pad_bytes=2 * 1024 * 1024)
            _write_gguf(d_off / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", [_kv_str("general.architecture", "clip")], tensor_count=100, pad_bytes=2 * 1024 * 1024)
            _write_gguf(d_unc / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", _glimmer_kvs("Glimmer-Unc"), tensor_count=400)
            _write_gguf(d_unc / "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", [_kv_str("general.architecture", "dflash")], tensor_count=60, pad_bytes=2 * 1024 * 1024)
            _write_gguf(d_unc / "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf", [_kv_str("general.architecture", "clip")], tensor_count=100, pad_bytes=2 * 1024 * 1024)
            q_kvs = [
                _kv_str("general.architecture", "qwen35moe"),
                _kv_u32("qwen35moe.block_count", 40),
                _kv_u32("qwen35moe.expert_count", 128),
                _kv_u32("qwen35moe.expert_used_count", 8),
            ]
            _write_gguf(d_q_bare / "Qwen4-Bare-Q4_K_M.gguf", q_kvs + [_kv_str("general.name", "Qwen4-Bare")], tensor_count=500)
            _write_gguf(d_q_mtp / "Qwen4-Mtp-Q4_K_M.gguf", q_kvs + [_kv_str("general.name", "Qwen4-Mtp"), _kv_u32("qwen35moe.nextn_predict_layers", 1)], tensor_count=500)
            _write_gguf(d_q_mtp / "mtp-Qwen4-Mtp-Q8_0.gguf", [_kv_str("general.architecture", "qwen35moe"), _kv_str("general.type", "draft")], tensor_count=30)

            models = ModelLibraryScanner().scan([root])
            by_name = {m.primary_path.name: m for m in models}
            i18n = I18n("zh")

            ed = PresetEditorDialog(
                i18n,
                models=models,
                devices=[_r9700(0)],
                preset=LauncherPreset(
                    id="sw1",
                    name="Switch Test",
                    config={
                        "model_path": str(by_name["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"].primary_path),
                        "use_dflash2": True,
                        "dflash2_draft_path": str(by_name["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"].dflash2_draft_path),
                        "dflash2_n_max": 15,
                        "auto_dflash2": True,
                        "use_mmproj": True,
                        "mmproj_path": str(by_name["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"].mmproj_path),
                        "mmproj_host_weights": True,
                        "moe_offload_mode": "none",
                        "lme_mode": "off",
                    },
                ),
            )
            # Loaded preset preserves valid choices
            self.assertTrue(ed.chk_dflash2.isChecked())
            self.assertTrue(ed.chk_mmproj.isChecked())
            self.assertTrue(ed.chk_mmproj_host.isChecked())

            # 1) Official Glimmer -> Uncensored Glimmer updates paths cleanly
            idx_unc = ed.combo_model.findData(str(by_name["Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"].primary_path))
            ed.combo_model.setCurrentIndex(idx_unc)
            self.assertIn("Q4_0", ed.edit_dflash2_path.text())
            self.assertNotIn("INT4", ed.edit_dflash2_path.text())
            self.assertIn("Uncensored-BF16", ed.export_config()["mmproj_path"])

            # 2) Glimmer -> bare Qwen4 (no attachments) clears DFlash2 & mmproj completely
            idx_bare = ed.combo_model.findData(str(by_name["Qwen4-Bare-Q4_K_M.gguf"].primary_path))
            ed.combo_model.setCurrentIndex(idx_bare)
            self.assertFalse(ed.chk_dflash2.isChecked())
            self.assertEqual(ed.edit_dflash2_path.text(), "")
            self.assertFalse(ed.chk_mmproj.isChecked())
            self.assertFalse(ed.chk_mmproj_host.isChecked())
            exp_bare = ed.export_config()
            self.assertFalse(exp_bare["use_dflash2"])
            self.assertEqual(exp_bare["dflash2_draft_path"], "")
            self.assertFalse(exp_bare["use_mmproj"])
            self.assertEqual(exp_bare["mmproj_path"], "")
            self.assertNotIn("--spec-type", ed.current_plan.argv)
            self.assertNotIn("--mmproj", ed.current_plan.argv)
            self.assertEqual(ed.current_plan.budget.dflash2_overhead_mib, 0)
            self.assertEqual(ed.current_plan.budget.mmproj_overhead_mib, 0)

            # 3) Bare Qwen4 -> Qwen4 with MTP enables MTP & MoE auto cleanly
            idx_mtp = ed.combo_model.findData(str(by_name["Qwen4-Mtp-Q4_K_M.gguf"].primary_path))
            ed.combo_model.setCurrentIndex(idx_mtp)
            self.assertFalse(ed.chk_dflash2.isChecked())
            self.assertTrue(ed.chk_mtp.isChecked())
            self.assertIn("mtp-Qwen4-Mtp-Q8_0.gguf", ed.edit_mtp_path.text())
            self.assertEqual(ed.combo_moe_mode.currentData(), "auto")
            self.assertIn("draft-mtp-adaptive", ed.current_plan.argv)
            ed.close()
            ed.deleteLater()

            # UI copy & tooltip checks
            self.assertEqual(STRINGS["zh"]["models.dl.col.size"], "主模型大小")
            self.assertEqual(STRINGS["en"]["models.dl.col.size"], "Model Size")
            for lang in ("zh", "en"):
                self.assertIn("dflash2", STRINGS[lang]["models.ext.guide_rules"].lower())
                self.assertIn("dflash-", STRINGS[lang]["models.ext.guide_tree"].lower())
            vm = ModelLibraryView(i18n)
            ed_c = parse_hf_tree_edition(
                "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
                [
                    {"type": "file", "path": "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", "size": 16_935_316_192},
                    {"type": "file", "path": "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", "size": 1_573_620_736},
                    {"type": "file", "path": "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", "size": 2_959_526_912},
                    {"type": "file", "path": "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf", "size": 3_852_786_720},
                ],
            )
            vm._custom_edition = ed_c
            vm._populate_custom_attachments(ed_c)
            self.assertEqual(vm.combo_custom_dflash2.itemText(0), "DFlash2 Q4_0 (1.47 GiB)")
            self.assertEqual(vm.combo_custom_dflash2.toolTip(), "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf")
            vm.close()
            vm.deleteLater()

    def test_round3_all_catalog_editions_pairing_and_non_glimmer_int4(self) -> None:
        from rdna_launcher.models.catalog import CURATED_CATALOG

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Test every built-in edition with its real catalog filenames and attachments.
            for fam in CURATED_CATALOG:
                for ed in fam.editions:
                    ed_root = root / ed.id
                    ed_dir = ed_root / ed.subdir_name
                    ed_dir.mkdir(parents=True)
                    qv = ed.default_quant()
                    self.assertIsNotNone(qv, f"missing default quant for {ed.id}")
                    assert qv is not None
                    for cf in qv.files:
                        _write_gguf(
                            ed_dir / cf.filename,
                            [
                                _kv_str("general.architecture", fam.arch_hint),
                                _kv_str("general.name", f"{fam.name}-{ed.id}"),
                            ],
                            tensor_count=400,
                        )
                    for att in ed.attachments:
                        if att.kind == "mmproj":
                            akvs = [_kv_str("general.architecture", "clip"), _kv_u32("clip.vision.block_count", 27)]
                        elif att.kind == "dflash2":
                            akvs = [_kv_str("general.architecture", "dflash"), _kv_u32("dflash.block_size", 16)]
                        else:
                            akvs = [_kv_str("general.architecture", fam.arch_hint), _kv_str("general.type", "draft")]
                        _write_gguf(ed_dir / att.file.filename, akvs, tensor_count=40)

                    for scan_target in (ed_root, ed_dir):
                        entries = ModelLibraryScanner().scan([scan_target])
                        self.assertEqual(len(entries), 1, f"{ed.id} ({scan_target.name}) should scan to 1 main entry")
                        entry = entries[0]
                        expected_mm = {a.file.filename for a in ed.mmproj_attachments()}
                        expected_mtp = {a.file.filename for a in ed.mtp_attachments()}
                        expected_df = {a.file.filename for a in ed.dflash2_attachments()}
                        if expected_mm:
                            self.assertIsNotNone(entry.mmproj_path, f"{ed.id} ({scan_target.name}) lost mmproj")
                            assert entry.mmproj_path is not None
                            self.assertIn(entry.mmproj_path.name, expected_mm, f"{ed.id} wrong mmproj")
                        if expected_mtp:
                            self.assertIsNotNone(entry.mtp_draft_path, f"{ed.id} ({scan_target.name}) lost mtp")
                            assert entry.mtp_draft_path is not None
                            self.assertIn(entry.mtp_draft_path.name, expected_mtp, f"{ed.id} wrong mtp")
                        if expected_df:
                            self.assertIsNotNone(entry.dflash2_draft_path, f"{ed.id} ({scan_target.name}) lost dflash2")
                            assert entry.dflash2_draft_path is not None
                            self.assertIn(entry.dflash2_draft_path.name, expected_df, f"{ed.id} wrong dflash2")

            # Non-Glimmer family with INT4 quant must NOT be blocked from pairing standard BF16 mmproj.
            other_dir = root / "OtherInt4"
            other_dir.mkdir()
            _write_gguf(
                other_dir / "CustomLlama-8B-INT4-Q4_K_M.gguf",
                [_kv_str("general.architecture", "llama"), _kv_str("general.name", "CustomLlama-8B")],
                tensor_count=300,
            )
            _write_gguf(
                other_dir / "mmproj-CustomLlama-8B-BF16.gguf",
                [_kv_str("general.architecture", "clip"), _kv_u32("clip.vision.block_count", 24)],
                tensor_count=80,
            )
            other_entry = ModelLibraryScanner().scan([other_dir])[0]
            self.assertIsNotNone(other_entry.mmproj_path)
            assert other_entry.mmproj_path is not None
            self.assertEqual(other_entry.mmproj_path.name, "mmproj-CustomLlama-8B-BF16.gguf")

            # Glimmer uncensored must still reject official INT4 attachments.
            gl_unc_dir = root / "GlimmerUncWithInt4Only"
            gl_unc_dir.mkdir()
            _write_gguf(
                gl_unc_dir / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf",
                _glimmer_kvs("Glimmer-Unc"),
                tensor_count=400,
            )
            _write_gguf(
                gl_unc_dir / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                [_kv_str("general.architecture", "dflash")],
                tensor_count=50,
            )
            _write_gguf(
                gl_unc_dir / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
                [_kv_str("general.architecture", "clip")],
                tensor_count=80,
            )
            gl_unc_entry = ModelLibraryScanner().scan([gl_unc_dir])[0]
            self.assertIsNone(gl_unc_entry.dflash2_draft_path)
            self.assertIsNone(gl_unc_entry.mmproj_path)

    def test_round3_cross_family_mismatch_blocked_flat_and_single(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Flat directory mixing AtomicChat Uncensored and Qwen4 Heretic (missing Qwen mmproj)
            flat = root / "FlatMixed"
            flat.mkdir()
            _write_gguf(flat / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", _glimmer_kvs("Glimmer-Unc"), tensor_count=400)
            _write_gguf(flat / "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", [_kv_str("general.architecture", "dflash")], tensor_count=50)
            _write_gguf(flat / "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf", [_kv_str("general.architecture", "clip")], tensor_count=80)
            _write_gguf(
                flat / "Qwen4-35B-A3B-Heretic-Q4_K_M.gguf",
                [_kv_str("general.architecture", "qwen4exp"), _kv_str("general.name", "Qwen4-Heretic")],
                tensor_count=400,
            )
            _write_gguf(
                flat / "mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf",
                [_kv_str("general.architecture", "qwen4exp"), _kv_str("general.type", "draft")],
                tensor_count=40,
            )
            by_name = {e.primary_path.name: e for e in ModelLibraryScanner().scan([flat])}
            gl = by_name["Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"]
            qw = by_name["Qwen4-35B-A3B-Heretic-Q4_K_M.gguf"]
            self.assertIsNone(qw.mmproj_path)
            self.assertIsNone(qw.dflash2_draft_path)
            self.assertIsNotNone(qw.mtp_draft_path)
            self.assertEqual(qw.mtp_draft_path.name, "mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf")
            self.assertIsNone(gl.mtp_draft_path)
            self.assertIsNotNone(gl.dflash2_draft_path)
            self.assertEqual(gl.dflash2_draft_path.name, "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf")
            self.assertIsNotNone(gl.mmproj_path)
            self.assertEqual(gl.mmproj_path.name, "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf")

            # 2) Single-model + single wrong-family candidate (both directions)
            s_qw = root / "SingleQwenWrongMmproj"
            s_qw.mkdir()
            _write_gguf(s_qw / "Qwen4-35B-A3B-Heretic-Q4_K_M.gguf", [_kv_str("general.architecture", "qwen4exp")], tensor_count=400)
            _write_gguf(s_qw / "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf", [_kv_str("general.architecture", "clip")], tensor_count=80)
            self.assertIsNone(ModelLibraryScanner().scan([s_qw])[0].mmproj_path)

            s_gl = root / "SingleGlimmerWrongMtp"
            s_gl.mkdir()
            _write_gguf(s_gl / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", _glimmer_kvs("Glimmer-Unc"), tensor_count=400)
            _write_gguf(s_gl / "mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf", [_kv_str("general.architecture", "qwen4exp"), _kv_str("general.type", "draft")], tensor_count=40)
            self.assertIsNone(ModelLibraryScanner().scan([s_gl])[0].mtp_draft_path)

            # 3) Shared size/version/edition/quant tokens alone must NOT pair different families
            s_ver = root / "SameVerDiffFamily"
            s_ver.mkdir()
            _write_gguf(s_ver / "ModelAlpha-1.5-30B-Uncensored-Q4_K_M.gguf", [_kv_str("general.architecture", "llama")], tensor_count=400)
            _write_gguf(s_ver / "mmproj-ModelBeta-1.5-30B-Uncensored-F16.gguf", [_kv_str("general.architecture", "clip")], tensor_count=80)
            self.assertIsNone(ModelLibraryScanner().scan([s_ver])[0].mmproj_path)

            # 4) Same brand prefix but different sub-model (Qwen3.8-27B vs Qwen3.8-Flash-Next)
            s_sub = root / "SameBrandDiffModel"
            s_sub.mkdir()
            _write_gguf(s_sub / "Qwen3.8-27B-Q4_K_M.gguf", [_kv_str("general.architecture", "qwen35")], tensor_count=400)
            _write_gguf(s_sub / "mmproj-Qwen3.8-Flash-Next-BF16.gguf", [_kv_str("general.architecture", "clip")], tensor_count=80)
            self.assertIsNone(ModelLibraryScanner().scan([s_sub])[0].mmproj_path)

            # 5) Positive: legal single generic mmproj-F16.gguf in a single-model directory still pairs
            s_gen = root / "SingleGenericMmproj"
            s_gen.mkdir()
            _write_gguf(s_gen / "Alpha-Q4_K_M.gguf", [_kv_str("general.architecture", "llama")], tensor_count=400)
            _write_gguf(s_gen / "mmproj-F16.gguf", [_kv_str("general.architecture", "clip")], tensor_count=80)
            gen_entry = ModelLibraryScanner().scan([s_gen])[0]
            self.assertIsNotNone(gen_entry.mmproj_path)
            self.assertEqual(gen_entry.mmproj_path.name, "mmproj-F16.gguf")

            # 6) Positive: same-dir dual edition Qwen4 pairs official <-> official and heretic <-> heretic
            s_qdual = root / "Qwen4Dual"
            s_qdual.mkdir()
            _write_gguf(s_qdual / "Qwen4-35B-A3B-Q4_K_M.gguf", [_kv_str("general.architecture", "qwen4exp")], tensor_count=400)
            _write_gguf(s_qdual / "Qwen4-35B-A3B-Heretic-Q4_K_M.gguf", [_kv_str("general.architecture", "qwen4exp")], tensor_count=400)
            _write_gguf(s_qdual / "mmproj-Qwen4-35B-A3B-Q8_0.gguf", [_kv_str("general.architecture", "clip")], tensor_count=80)
            _write_gguf(s_qdual / "mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf", [_kv_str("general.architecture", "clip")], tensor_count=80)
            _write_gguf(s_qdual / "mtp-Qwen4-35B-A3B-Q8_0.gguf", [_kv_str("general.architecture", "qwen4exp"), _kv_str("general.type", "draft")], tensor_count=40)
            _write_gguf(s_qdual / "mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf", [_kv_str("general.architecture", "qwen4exp"), _kv_str("general.type", "draft")], tensor_count=40)
            qdual = {e.primary_path.name: e for e in ModelLibraryScanner().scan([s_qdual])}
            self.assertEqual(qdual["Qwen4-35B-A3B-Q4_K_M.gguf"].mmproj_path.name, "mmproj-Qwen4-35B-A3B-Q8_0.gguf")
            self.assertEqual(qdual["Qwen4-35B-A3B-Q4_K_M.gguf"].mtp_draft_path.name, "mtp-Qwen4-35B-A3B-Q8_0.gguf")
            self.assertEqual(qdual["Qwen4-35B-A3B-Heretic-Q4_K_M.gguf"].mmproj_path.name, "mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf")
            self.assertEqual(qdual["Qwen4-35B-A3B-Heretic-Q4_K_M.gguf"].mtp_draft_path.name, "mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf")

    def test_round3_bare_glimmer_dflash2_browse_and_block_dflash_as_mtp(self) -> None:
        from rdna_launcher.core.presets import resolve_preset_attachments
        from rdna_launcher.derive.budget import validate_mtp_draft_path
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bare_dir = root / "Muse-Glimmer-1.5-30B-Uncensored"
            bare_dir.mkdir()
            other_dir = root / "ExternalDrafts"
            other_dir.mkdir()
            qwen_dir = root / "Qwen4-35B-A3B-Official"
            qwen_dir.mkdir()

            gl_main = bare_dir / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
            ext_df = other_dir / "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
            renamed_df = other_dir / "custom-renamed-draft.gguf"
            mtp_named_df = other_dir / "mtp-disguised-kv.gguf"
            qwen_main = qwen_dir / "Qwen4-35B-A3B-Q4_K_M.gguf"
            qwen_mtp = qwen_dir / "mtp-Qwen4-35B-A3B-Q8_0.gguf"

            _write_gguf(gl_main, _glimmer_kvs("Glimmer-Bare"), tensor_count=400)
            _write_gguf(ext_df, [_kv_str("general.architecture", "dflash"), _kv_u32("dflash.block_size", 16)], tensor_count=60, pad_bytes=2 * 1024 * 1024)
            _write_gguf(renamed_df, [_kv_str("general.architecture", "dflash2"), _kv_u32("dflash.block_size", 16)], tensor_count=60, pad_bytes=2 * 1024 * 1024)
            _write_gguf(mtp_named_df, [_kv_u32("dflash.block_size", 16)], tensor_count=60, pad_bytes=2 * 1024 * 1024)
            _write_gguf(
                qwen_main,
                [_kv_str("general.architecture", "qwen4exp"), _kv_str("general.name", "Qwen4-35B-A3B"), _kv_u32("qwen4exp.block_count", 40)],
                tensor_count=500,
            )
            _write_gguf(
                qwen_mtp,
                [_kv_str("general.architecture", "qwen4exp"), _kv_str("general.type", "draft")],
                tensor_count=32,
                pad_bytes=2 * 1024 * 1024,
            )

            # 1) Direct LaunchConfig blocks DFlash by filename (even non-existent) and by GGUF header (renamed)
            gl_info = read_gguf_info(gl_main)
            for bad_mtp in (
                "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
                str(ext_df),
                str(renamed_df),
                str(mtp_named_df),
            ):
                ok, reason = validate_mtp_draft_path(bad_mtp)
                self.assertFalse(ok, f"should reject {bad_mtp} as MTP")
                self.assertIn("DFlash2", reason)
                plan = derive_launch_plan(
                    LaunchConfig(model_path=str(gl_main), use_mtp=True, mtp_draft_path=bad_mtp),
                    [_r9700(0)],
                    gl_info,
                )
                self.assertNotIn("--spec-type", plan.argv, bad_mtp)
                self.assertNotIn("-md", plan.argv, bad_mtp)
                self.assertEqual(plan.budget.mtp_overhead_mib, 0, bad_mtp)
                self.assertTrue(any("MTP disabled" in w for w in plan.warnings), bad_mtp)

            # 2) Valid Qwen MTP still works
            qw_info = read_gguf_info(qwen_main)
            p_qw = derive_launch_plan(
                LaunchConfig(model_path=str(qwen_main), use_mtp=True, mtp_draft_path=str(qwen_mtp)),
                [_r9700(0)],
                qw_info,
            )
            self.assertIn("--spec-type", p_qw.argv)
            self.assertIn("draft-mtp-adaptive", p_qw.argv)
            self.assertIn(str(qwen_mtp), p_qw.argv)
            self.assertGreater(p_qw.budget.mtp_overhead_mib, 0)

            # 3) Bad preset reload sanitizes DFlash-as-MTP cleanly
            bad_preset = LauncherPreset(
                id="bad-mtp",
                name="Bad MTP Preset",
                config={
                    "model_path": str(gl_main),
                    "use_mtp": True,
                    "mtp_draft_path": str(renamed_df),
                    "moe_offload_mode": "none",
                    "lme_mode": "off",
                },
            )
            san_cfg, san_warns = resolve_preset_attachments(bad_preset.config, ModelLibraryScanner().scan([root])[0])
            self.assertFalse(san_cfg["use_mtp"])
            self.assertEqual(san_cfg["mtp_draft_path"], "")
            self.assertTrue(any("DFlash2" in w for w in san_warns))

            # 4) Bare Glimmer editor shows DFlash2 controls + browse button, hides MTP, allows cross-dir selection
            models = ModelLibraryScanner().scan([root])
            i18n = I18n("zh")
            ed_bare = PresetEditorDialog(
                i18n,
                models=models,
                devices=[_r9700(0)],
                preset=LauncherPreset(
                    id="bare-gl",
                    name="Bare Glimmer",
                    config={"model_path": str(gl_main), "moe_offload_mode": "none", "lme_mode": "off"},
                ),
            )
            self.assertTrue(ed_bare.row_dflash2_top.isVisibleTo(ed_bare))
            self.assertTrue(ed_bare.edit_dflash2_path.isVisibleTo(ed_bare))
            self.assertTrue(ed_bare.btn_browse_dflash2.isVisibleTo(ed_bare))
            self.assertFalse(ed_bare.chk_auto_dflash2.isVisibleTo(ed_bare))
            self.assertFalse(ed_bare.row_mtp_top.isVisibleTo(ed_bare))

            # Manually pick cross-directory DFlash2 file
            ed_bare.chk_dflash2.setChecked(True)
            ed_bare.edit_dflash2_path.setText(str(ext_df))
            self.assertIn("draft-dflash2", ed_bare.current_plan.argv)
            self.assertIn(str(ext_df), ed_bare.current_plan.argv)
            self.assertGreater(ed_bare.current_plan.budget.dflash2_overhead_mib, DFLASH2_RUNTIME_RESERVE_MIB)
            ed_bare.close()
            ed_bare.deleteLater()

            # 5) Editor reload of bad DFlash-as-MTP preset + manual entry in Qwen editor both intercept
            ed_bad = PresetEditorDialog(i18n, models=models, devices=[_r9700(0)], preset=bad_preset)
            self.assertFalse(ed_bad.chk_mtp.isChecked())
            self.assertEqual(ed_bad.edit_mtp_path.text(), "")
            self.assertNotIn("--spec-type", ed_bad.current_plan.argv)
            self.assertEqual(ed_bad.current_plan.budget.mtp_overhead_mib, 0)
            self.assertIn("⚠", ed_bad.txt_reasons.toPlainText())
            ed_bad.close()
            ed_bad.deleteLater()

            ed_qw = PresetEditorDialog(
                i18n,
                models=models,
                devices=[_r9700(0)],
                preset=LauncherPreset(
                    id="qw-man",
                    name="Qwen Manual",
                    config={"model_path": str(qwen_main), "use_mtp": True, "mtp_draft_path": str(qwen_mtp)},
                ),
            )
            self.assertIn("draft-mtp-adaptive", ed_qw.current_plan.argv)
            self.assertGreater(ed_qw.current_plan.budget.mtp_overhead_mib, 0)
            # Switch manual MTP path to renamed DFlash2 -> immediately intercepted
            ed_qw.edit_mtp_path.setText(str(renamed_df))
            self.assertNotIn("--spec-type", ed_qw.current_plan.argv)
            self.assertNotIn("-md", ed_qw.current_plan.argv)
            self.assertEqual(ed_qw.current_plan.budget.mtp_overhead_mib, 0)
            self.assertIn("⚠", ed_qw.txt_reasons.toPlainText())
            ed_qw.close()
            ed_qw.deleteLater()

    def test_round3_saved_atomicchat_f16_mmproj_preserved_when_bf16_added(self) -> None:
        from rdna_launcher.core.presets import resolve_preset_attachments
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "Muse-Glimmer-1.5-30B-Uncensored"
            mdir.mkdir()
            other_dir = root / "Qwen4-Bare"
            other_dir.mkdir()

            mp = mdir / "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
            mm_f16 = mdir / "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf"
            mm_bf16 = mdir / "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"
            q_bare = other_dir / "Qwen4-35B-A3B-Q4_K_M.gguf"

            _write_gguf(mp, _glimmer_kvs("Glimmer-Unc"), tensor_count=400)
            # Distinct sizes so budget proves which mmproj file was actually used.
            _write_gguf(mm_f16, [_kv_str("general.architecture", "clip"), _kv_u32("clip.vision.block_count", 50)], tensor_count=100, pad_bytes=3 * 1024 * 1024)
            _write_gguf(mm_bf16, [_kv_str("general.architecture", "clip"), _kv_u32("clip.vision.block_count", 50)], tensor_count=100, pad_bytes=9 * 1024 * 1024)
            _write_gguf(q_bare, [_kv_str("general.architecture", "qwen4exp"), _kv_str("general.name", "Qwen4-Bare")], tensor_count=400)

            pfile = root / "presets.json"
            saved_preset = LauncherPreset(
                id="p-f16",
                name="AtomicChat F16",
                config={
                    "model_path": str(mp),
                    "use_mmproj": True,
                    "mmproj_path": str(mm_f16),
                    "moe_offload_mode": "none",
                    "lme_mode": "off",
                },
            )
            mgr = PresetManager(pfile)
            mgr.add(saved_preset)

            # Scanner picks BF16 alphabetically as default when both exist.
            models = ModelLibraryScanner().scan([root])
            by_name = {m.primary_path.name: m for m in models}
            gl_model = by_name[mp.name]
            self.assertEqual(gl_model.mmproj_path.name, mm_bf16.name)

            # resolve_preset_attachments keeps valid explicit F16.
            resolved_cfg, warns = resolve_preset_attachments(saved_preset.config, gl_model)
            self.assertEqual(resolved_cfg["mmproj_path"], str(mm_f16))
            self.assertEqual(warns, [])

            # Editor preview, command, budget, and re-export ALL keep F16.
            i18n = I18n("zh")
            ed = PresetEditorDialog(i18n, models=models, devices=[_r9700(0)], preset=saved_preset)
            self.assertTrue(ed.chk_mmproj.isChecked())
            self.assertIn(str(mm_f16), ed.current_plan.argv)
            self.assertNotIn(str(mm_bf16), ed.current_plan.argv)
            self.assertIn(mm_f16.name, ed.txt_cmd.toPlainText())
            self.assertNotIn(mm_bf16.name, ed.txt_cmd.toPlainText())
            self.assertEqual(ed.current_plan.budget.mmproj_overhead_mib, 4)

            exp = ed.export_config()
            self.assertTrue(exp["use_mmproj"])
            self.assertEqual(exp["mmproj_path"], str(mm_f16))

            # Re-save through PresetManager -> reload -> derive_launch_plan matches editor exactly
            mgr.update(LauncherPreset(id="p-f16", name="AtomicChat F16", config=exp))
            reloaded = PresetManager(pfile).load()[0]
            self.assertEqual(reloaded.config["mmproj_path"], str(mm_f16))
            lc = preset_to_launch_config(reloaded, gl_model)
            real_plan = derive_launch_plan(lc, [_r9700(0)], gl_model.info)
            self.assertEqual(real_plan.argv, ed.current_plan.argv)
            self.assertEqual(real_plan.budget.mmproj_overhead_mib, ed.current_plan.budget.mmproj_overhead_mib)

            # Switching to bare Qwen clears saved F16 completely (no leak)
            idx_q = ed.combo_model.findData(str(q_bare))
            ed.combo_model.setCurrentIndex(idx_q)
            self.assertFalse(ed.chk_mmproj.isChecked())
            self.assertEqual(ed.export_config()["mmproj_path"], "")
            self.assertNotIn("--mmproj", ed.current_plan.argv)
            self.assertEqual(ed.current_plan.budget.mmproj_overhead_mib, 0)
            ed.close()
            ed.deleteLater()

            # Deleting F16 while BF16 exists degrades/refreshes to BF16 with warning
            mm_f16.unlink()
            models_after = ModelLibraryScanner().scan([root])
            ed2 = PresetEditorDialog(i18n, models=models_after, devices=[_r9700(0)], preset=reloaded)
            self.assertTrue(ed2.chk_mmproj.isChecked())
            self.assertIn(str(mm_bf16), ed2.current_plan.argv)
            self.assertEqual(ed2.export_config()["mmproj_path"], str(mm_bf16))
            self.assertEqual(ed2.current_plan.budget.mmproj_overhead_mib, 10)
            self.assertIn("⚠", ed2.txt_reasons.toPlainText())
            ed2.close()
            ed2.deleteLater()

    def test_round4_hf_owner_repo_dir_and_direct_root_scan_rvn_mmproj(self) -> None:
        ed = parse_hf_tree_edition(
            "0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
            [
                {"type": "file", "path": "RVN-Q4_K_M-multilingual-mtp.gguf", "size": 16_998_720_992},
                {"type": "file", "path": "mmproj-Qwen3.8-27B-Q8_0.gguf", "size": 629_247_008},
            ],
        )
        self.assertEqual(ed.subdir_name, "0bserverx--Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Both HF-generated owner--repo dir and curated subdir_name, scanned via parent root AND direct root.
            for label, subdir in (
                ("hf_owner_repo", ed.subdir_name),
                ("curated_subdir", "Qwen3.8-27B-Heretic"),
            ):
                parent = root / label
                mdir = parent / subdir
                mdir.mkdir(parents=True)
                main_p = mdir / "RVN-Q4_K_M-multilingual-mtp.gguf"
                mm_p = mdir / "mmproj-Qwen3.8-27B-Q8_0.gguf"
                _write_gguf(
                    main_p,
                    [
                        _kv_str("general.architecture", "qwen35"),
                        _kv_str("general.name", "RVN-Q4_K_M"),
                        _kv_u32("qwen35.block_count", 65),
                        _kv_u32("qwen35.nextn_predict_layers", 1),
                    ],
                    tensor_count=800,
                )
                _write_gguf(
                    mm_p,
                    [_kv_str("general.architecture", "clip"), _kv_u32("clip.vision.block_count", 27)],
                    tensor_count=120,
                    pad_bytes=2 * 1024 * 1024,
                )

                for scan_target in (parent, mdir):
                    entries = ModelLibraryScanner().scan([scan_target])
                    self.assertEqual(len(entries), 1, f"{label}/{scan_target.name}")
                    entry = entries[0]
                    self.assertEqual(entry.primary_path.name, main_p.name)
                    self.assertIsNotNone(entry.mmproj_path, f"{label}/{scan_target.name} lost mmproj")
                    assert entry.mmproj_path is not None
                    self.assertEqual(entry.mmproj_path.name, mm_p.name)
                    self.assertIn("vision", entry.tags)

                    starters = generate_recommended_presets([entry], devices=[_r9700(0)])
                    self.assertEqual(len(starters), 1)
                    self.assertTrue(starters[0].config["use_mmproj"])
                    self.assertEqual(Path(starters[0].config["mmproj_path"]).name, mm_p.name)

            # Negative controls: owner--repo dir must STILL reject wrong-family / wrong-submodel / wrong-size.
            for idx, bad_mm_name in enumerate((
                "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf",
                "mmproj-Qwen3.8-Flash-Next-BF16.gguf",
                "mmproj-Qwen3.8-72B-F16.gguf",
                "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
            )):
                neg_parent = root / f"neg_{idx}"
                neg_dir = neg_parent / ed.subdir_name
                neg_dir.mkdir(parents=True)
                _write_gguf(
                    neg_dir / "RVN-Q4_K_M-multilingual-mtp.gguf",
                    [
                        _kv_str("general.architecture", "qwen35"),
                        _kv_str("general.name", "RVN-Q4_K_M"),
                        _kv_u32("qwen35.block_count", 65),
                    ],
                    tensor_count=800,
                )
                _write_gguf(
                    neg_dir / bad_mm_name,
                    [_kv_str("general.architecture", "clip"), _kv_u32("clip.vision.block_count", 27)],
                    tensor_count=120,
                )
                for scan_target in (neg_parent, neg_dir):
                    neg_entry = ModelLibraryScanner().scan([scan_target])[0]
                    self.assertIsNone(neg_entry.mmproj_path, f"must reject {bad_mm_name} under {scan_target.name}")

            # Arbitrary single unrelated candidate inside a direct external root must NOT blind-pair.
            arb_root = root / "ArbitraryRoot"
            arb_root.mkdir()
            _write_gguf(arb_root / "Alpha-Q4_K_M.gguf", [_kv_str("general.architecture", "llama")], tensor_count=400)
            _write_gguf(arb_root / "mmproj-Beta-F16.gguf", [_kv_str("general.architecture", "clip")], tensor_count=80)
            self.assertIsNone(ModelLibraryScanner().scan([arb_root])[0].mmproj_path)


if __name__ == "__main__":
    unittest.main()
