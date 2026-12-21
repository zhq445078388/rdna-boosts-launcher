from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

from rdna_launcher.hardware.devices import parse_list_devices_output
from rdna_launcher.hardware.hw_info import collect_host_info
from rdna_launcher.hardware.pe_probe import _rva_to_offset, pe_imports
from rdna_launcher.hardware.rocm_runtime import (
    CORE_BINARIES,
    CORE_ROCM_DLLS,
    MANDATORY_LIBRARY_DIRS,
    copy_rocm_runtime,
    sha256_file,
    validate_bin_dir,
)
from rdna_launcher.hardware.sensors import read_telemetry


class TestHardwareProbes(unittest.TestCase):
    def test_parse_list_devices_output_hip_only_and_trailing_gfx(self) -> None:
        sample = """
ggml_cuda_init: found 0 devices
Available devices:
  ROCm0: AMD Radeon AI PRO R9700 (gfx1201) (32768 MiB, 31200 MiB free)
  ROCm1: AMD Radeon RX 7900 XTX (24576 MiB, 24000 MiB free) (gfx1100)
  Vulkan0: Ignored Non-HIP Device (16384 MiB, 16000 MiB free)
"""
        devs = parse_list_devices_output(sample)
        self.assertEqual(len(devs), 2)
        self.assertEqual(devs[0].id, "ROCm0")
        self.assertEqual(devs[0].arch, "gfx1201")
        self.assertEqual(devs[0].vram_total_mib, 32768)
        self.assertEqual(devs[0].vram_free_mib, 31200)
        # P2-5: trailing (gfx1100) must not hide (24576 MiB, 24000 MiB free)
        self.assertEqual(devs[1].arch, "gfx1100")
        self.assertEqual(devs[1].vram_total_mib, 24576)
        self.assertEqual(devs[1].vram_free_mib, 24000)

        none_devs = parse_list_devices_output("Available devices:\n  (none)\n")
        self.assertEqual(none_devs, [])

    def test_pe_rva_to_offset_rejects_unbacked_virtual_tail(self) -> None:
        # P1-4 regression test
        sections = [
            (0x1000, 0x2000, 0x400, 0x800),  # raw-backed only for [0x1000, 0x1800)
            (0x3000, 0x1000, 0, 0),          # pure BSS
        ]
        self.assertEqual(_rva_to_offset(0x1100, sections, file_len=0x1000), 0x500)
        self.assertIsNone(_rva_to_offset(0x1900, sections, file_len=0x1000))  # virtual tail
        self.assertIsNone(_rva_to_offset(0x3100, sections, file_len=0x1000))  # BSS
        self.assertIsNone(_rva_to_offset(0x1700, sections, file_len=0x600))   # past EOF

    def test_d3dkmt_telemetry_smoke(self) -> None:
        snap = read_telemetry()
        if os.name == "nt":
            self.assertTrue(snap.ok, f"D3DKMT failed: {snap.error}")
            self.assertIsNotNone(snap.host_memory)
            assert snap.host_memory is not None
            self.assertGreater(snap.host_memory.total_bytes, 0)
            for ad in snap.adapters:
                self.assertGreaterEqual(ad.total_bytes, 0)
                self.assertGreaterEqual(ad.shared_limit_bytes, 0)
                self.assertGreaterEqual(ad.shared_used_bytes, 0)
        else:
            self.assertFalse(snap.ok)

    def test_pe_probe_on_python_executable(self) -> None:
        res = pe_imports(sys.executable)
        if os.name == "nt":
            self.assertIsNone(res["error"])
            self.assertTrue(res["is_pe64"])
            self.assertGreater(len(res["dlls"]), 0)
        else:
            self.assertIsNotNone(res["error"])

    def test_rocm_runtime_validation_and_copy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "mock_bin"
            src.mkdir()
            for name in (*CORE_BINARIES, *CORE_ROCM_DLLS):
                (src / name).write_bytes(f"mock-{name}".encode("utf-8"))

            rep_missing = validate_bin_dir(src)
            self.assertFalse(rep_missing.ok)
            self.assertEqual(set(rep_missing.missing_library_dirs), set(MANDATORY_LIBRARY_DIRS))

            for rel in MANDATORY_LIBRARY_DIRS:
                d = src / Path(rel)
                d.mkdir(parents=True, exist_ok=True)
                (d / "TensileLibrary.dat").write_bytes(b"kernel-data")

            rep_ok = validate_bin_dir(src)
            self.assertTrue(rep_ok.ok, f"unexpected failure: {rep_ok}")
            self.assertEqual(len(rep_ok.dll_sha256), len(CORE_ROCM_DLLS))

            bad_sha = validate_bin_dir(src, expected_sha256={"amdhip64_7.dll": "0" * 64})
            self.assertFalse(bad_sha.ok)
            self.assertIn("amdhip64_7.dll", bad_sha.dll_sha_mismatch)

            dst = Path(td) / "dest_bin"
            copied = copy_rocm_runtime(src, dst)
            self.assertEqual(copied["missing"], [])
            self.assertEqual(sha256_file(dst / "amdhip64_7.dll"), sha256_file(src / "amdhip64_7.dll"))
            self.assertTrue((dst / "hipblaslt" / "library" / "TensileLibrary.dat").is_file())

    def test_collect_host_info(self) -> None:
        info = collect_host_info(probe_paths=[Path.cwd()])
        self.assertGreaterEqual(info.cpu_count, 1)
        self.assertTrue(info.python_version)
        self.assertIn(str(Path.cwd()), info.disk_free_bytes)


if __name__ == "__main__":
    unittest.main()
