from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from rdna_launcher.models.gguf import GgufError, group_shards, parse_shard_name, read_gguf_info
from rdna_launcher.models.library import ModelLibraryScanner
from rdna_launcher.models.output_limits import get_output_limits


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_str(key: str, val: str) -> bytes:
    return _pack_str(key) + struct.pack("<I", 8) + _pack_str(val)


def _kv_u32(key: str, val: int) -> bytes:
    return _pack_str(key) + struct.pack("<II", 4, int(val))


def _kv_u32_array(key: str, items: list[int]) -> bytes:
    return _pack_str(key) + struct.pack("<IIQ", 9, 4, len(items)) + struct.pack(f"<{len(items)}I", *items)


def _kv_str_array(key: str, items: list[str]) -> bytes:
    return _pack_str(key) + struct.pack("<IIQ", 9, 8, len(items)) + b"".join(_pack_str(s) for s in items)


def _kv_f32_array(key: str, items: list[float]) -> bytes:
    return _pack_str(key) + struct.pack("<IIQ", 9, 6, len(items)) + struct.pack(f"<{len(items)}f", *items)


def _write_gguf(path: Path, kvs: list[bytes], *, version: int = 3) -> None:
    header = b"GGUF" + struct.pack("<IQQ", version, 0, len(kvs)) + b"".join(kvs)
    path.write_bytes(header)


class TestGgufAndLibrary(unittest.TestCase):
    def test_parse_moe_mtp_kv_lengths_and_per_layer_head_count_kv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "demo-moe-Q4_K_M.gguf"
            vocab = [f"tok_{i}" for i in range(120)]
            scores = [float(i) * 0.1 for i in range(80)]
            _write_gguf(
                gp,
                [
                    _kv_str("general.architecture", "qwen3moe"),
                    _kv_str("general.name", "Demo-MoE-80B"),
                    _kv_u32("general.file_type", 15),
                    _kv_u32("qwen3moe.block_count", 48),
                    _kv_u32("qwen3moe.context_length", 131072),
                    _kv_u32("qwen3moe.embedding_length", 4096),
                    _kv_u32("qwen3moe.attention.head_count", 32),
                    _kv_u32_array("qwen3moe.attention.head_count_kv", [0, 4, 8, 4]),  # P2-4 per-layer list
                    _kv_u32("qwen3moe.attention.key_length", 128),                      # P2-6 explicit key_length
                    _kv_u32("qwen3moe.attention.value_length", 256),                    # P2-6 explicit value_length
                    _kv_u32("qwen3moe.expert_count", 128),
                    _kv_u32("qwen3moe.expert_used_count", 8),
                    _kv_u32("qwen3moe.nextn_predict_layers", 2),
                    _kv_str_array("tokenizer.ggml.tokens", vocab),
                    _kv_f32_array("tokenizer.ggml.scores", scores),
                ],
            )
            info = read_gguf_info(gp)
            self.assertEqual(info.head_count_kv, 8)
            self.assertEqual(info.head_count_kv_per_layer, [0, 4, 8, 4])
            self.assertEqual(info.key_length, 128)
            self.assertEqual(info.value_length, 256)
            self.assertTrue(info.is_moe)
            self.assertEqual(info.nextn_predict_layers, 2)

    def test_parse_shard_rejects_idx_gt_total_and_trunc_eof_raises(self) -> None:
        # P2-4 regression tests
        self.assertIsNone(parse_shard_name("foo-00005-of-00003.gguf"))
        self.assertIsNotNone(parse_shard_name("foo-00002-of-00003.gguf"))

        with tempfile.TemporaryDirectory() as td:
            # Truncated final string inside large (>64) string array must raise GgufError
            bad = Path(td) / "trunc.gguf"
            body = _pack_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 70)
            body += b"".join(_pack_str("a") for _ in range(69))
            body += struct.pack("<Q", 5000) + b"short"
            bad.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + body)
            with self.assertRaises(GgufError):
                read_gguf_info(bad)

            # Excessive nested array depth must raise GgufError
            deep = Path(td) / "deep.gguf"
            nested = _pack_str("nested") + struct.pack("<I", 9)
            for _ in range(12):
                nested += struct.pack("<IQ", 9, 1)
            nested += struct.pack("<I", 4) + struct.pack("<I", 1)
            deep.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + nested)
            with self.assertRaises(GgufError):
                read_gguf_info(deep)

    def test_invalid_magic_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.gguf"
            bad.write_bytes(b"NOPE" + b"\x00" * 32)
            with self.assertRaises(GgufError):
                read_gguf_info(bad)

    def test_stem_matched_companion_pairing_in_shared_dir(self) -> None:
        # P2-4 regression test: multiple models + multiple mmproj/mtp in one directory
        with tempfile.TemporaryDirectory() as td:
            shared = Path(td) / "Shared"
            shared.mkdir()
            _write_gguf(shared / "Alpha-Q4_K_M.gguf", [_kv_str("general.architecture", "qwen2"), _kv_str("general.name", "Alpha")])
            _write_gguf(shared / "Beta-Q4_K_M.gguf", [_kv_str("general.architecture", "llama"), _kv_str("general.name", "Beta")])
            _write_gguf(shared / "mmproj-Alpha-f16.gguf", [_kv_str("general.architecture", "clip")])
            _write_gguf(shared / "mmproj-Beta-f16.gguf", [_kv_str("general.architecture", "clip")])
            _write_gguf(shared / "mtp-Beta-q8_0.gguf", [_kv_str("general.architecture", "llama"), _kv_str("general.type", "draft")])

            entries = {e.display_name: e for e in ModelLibraryScanner().scan([shared])}
            self.assertEqual(entries["Alpha"].mmproj_path.name, "mmproj-Alpha-f16.gguf")
            self.assertIsNone(entries["Alpha"].mtp_draft_path)
            self.assertEqual(entries["Beta"].mmproj_path.name, "mmproj-Beta-f16.gguf")
            self.assertEqual(entries["Beta"].mtp_draft_path.name, "mtp-Beta-q8_0.gguf")

    def test_shard_grouping_and_incomplete_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc_dir = root / "IncompleteModel"
            inc_dir.mkdir()
            inc1 = inc_dir / "Half-Q8_0-00001-of-00003.gguf"
            inc3 = inc_dir / "Half-Q8_0-00003-of-00003.gguf"
            _write_gguf(inc1, [_kv_str("general.architecture", "llama"), _kv_str("general.name", "Half")])
            _write_gguf(inc3, [_kv_str("general.architecture", "llama")])

            groups = group_shards([inc1, inc3])
            self.assertEqual(len(groups), 1)
            self.assertFalse(groups[0].complete)
            self.assertEqual(groups[0].missing_indices, [2])

    def test_output_limits_lookup(self) -> None:
        lim = get_output_limits("qwen3moe", model_context_length=65536)
        self.assertEqual(lim.family, "qwen")
        self.assertLessEqual(lim.max_context_hint, 65536)
        generic = get_output_limits("custom_arch")
        self.assertEqual(generic.family, "generic")


if __name__ == "__main__":
    unittest.main()
