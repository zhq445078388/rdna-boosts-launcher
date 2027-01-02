"""Tests for vendored config-probe/config-oracle bridge, r732 round-trip, and single-page wizard."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rdna_launcher.core.presets import (
    LauncherPreset,
    normalize_preset_config,
    preset_to_launch_config,
)
from rdna_launcher.derive.oracle_bridge import (
    build_oracle_hardware_facts,
    build_oracle_model_facts,
    clear_oracle_caches,
    oracle_scripts_dir,
    run_config_oracle,
    run_config_oracle_subprocess,
)
from rdna_launcher.derive.rdna_derive import derive_launch_plan
from rdna_launcher.derive.types import LaunchConfig
from rdna_launcher.hardware.devices import HipDevice
from rdna_launcher.models.gguf import GgufInfo
from rdna_launcher.models.library import ModelEntry


def _two_r9700() -> list[HipDevice]:
    return [
        HipDevice(id="ROCm0", index=0, name="AMD Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32624, vram_free_mib=31000),
        HipDevice(id="ROCm1", index=1, name="AMD Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32624, vram_free_mib=31000),
    ]


def _synth_moe_info(
    path: Path,
    *,
    arch: str = "qwen4exp",
    layers: int = 48,
    dense_gib: float = 3.2,
    expert_gib: float = 75.0,
    ple_gib: float = 32.8,
    quant: str = "Q4_K_M",
) -> GgufInfo:
    dense_b = int(dense_gib * 1024 ** 3)
    exp_b = int(expert_gib * 1024 ** 3)
    ple_b = int(ple_gib * 1024 ** 3)
    return GgufInfo(
        path=path,
        version=3,
        architecture=arch,
        name=path.stem,
        quant_label=quant,
        block_count=layers,
        context_length=262144,
        embedding_length=2560,
        head_count=32,
        head_count_kv=4,
        key_length=256,
        value_length=256,
        expert_count=256,
        expert_used_count=8,
        is_moe=True,
        full_attention_interval=4,
        ssm_inner_size=4096,
        ssm_state_size=128,
        ssm_conv_kernel=4,
        dense_and_emb_bytes=dense_b,
        expert_bytes=exp_b,
        ple_bytes=ple_b,
        total_size_bytes=dense_b + exp_b + ple_b,
    )


def _synth_dense_info(path: Path, *, size_gib: float = 16.0, quant: str = "Q4_K_M") -> GgufInfo:
    b = int(size_gib * 1024 ** 3)
    return GgufInfo(
        path=path,
        version=3,
        architecture="qwen35",
        name=path.stem,
        quant_label=quant,
        block_count=64,
        context_length=262144,
        embedding_length=5120,
        head_count=32,
        head_count_kv=4,
        key_length=128,
        value_length=128,
        is_moe=False,
        dense_and_emb_bytes=b,
        expert_bytes=0,
        ple_bytes=0,
        total_size_bytes=b,
    )


class TestOracleBridge(unittest.TestCase):
    def setUp(self) -> None:
        clear_oracle_caches()

    def test_vendored_scripts_present(self) -> None:
        d = oracle_scripts_dir()
        self.assertTrue((d / "config-probe").is_file())
        self.assertTrue((d / "config-oracle").is_file())

    def test_hardware_facts_subset_and_empty(self) -> None:
        devs = _two_r9700()
        hw_all = build_oracle_hardware_facts(
            devices=devs,
            host_ram_available_mib=96 * 1024,
            host_ram_total_mib=128 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
        )
        self.assertEqual(len(hw_all["gpus"]), 2)
        self.assertEqual(hw_all["ram"]["total_mib"], 128 * 1024)
        self.assertEqual(hw_all["ram"]["available_mib"], 96 * 1024)

        hw_one = build_oracle_hardware_facts(
            devices=devs,
            selected_devices=[1],
            host_ram_available_mib=96 * 1024,
            host_ram_total_mib=128 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
        )
        self.assertEqual([g["index"] for g in hw_one["gpus"]], [1])

        hw_none = build_oracle_hardware_facts(
            devices=[],
            detected_gpus=[],
            host_ram_available_mib=32 * 1024,
            host_ram_total_mib=64 * 1024,
            os_name="windows",
            cpu_cores=8,
            cpu_isa="avx2_fma",
        )
        self.assertEqual(hw_none["gpus"], [])

    def test_unknown_degrades_safely(self) -> None:
        p = Path("nonexistent-model.gguf")
        info = _synth_dense_info(p)
        # No GPUs -> UNKNOWN exit 3
        res_nogpu = run_config_oracle(
            model_info=info,
            devices=[],
            detected_gpus=[],
            host_ram_available_mib=32 * 1024,
            host_ram_total_mib=64 * 1024,
            cpu_cores=8,
            cpu_isa="avx2_fma",
            ctx=32768,
            slots=1,
            use_probe_file=False,
        )
        self.assertEqual(res_nogpu.verdict, "UNKNOWN")
        self.assertEqual(res_nogpu.exit_code, 3)
        self.assertFalse(res_nogpu.is_ok)

        # Missing model -> UNKNOWN exit 3
        res_nomod = run_config_oracle(
            model=None,
            model_info=None,
            devices=_two_r9700(),
            host_ram_available_mib=64 * 1024,
            host_ram_total_mib=128 * 1024,
            ctx=32768,
            slots=1,
        )
        self.assertEqual(res_nomod.verdict, "UNKNOWN")
        self.assertEqual(res_nomod.exit_code, 3)

    def test_library_vs_subprocess_contract_parity(self) -> None:
        hw = build_oracle_hardware_facts(
            devices=_two_r9700(),
            host_ram_available_mib=96 * 1024,
            host_ram_total_mib=128 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
        )
        info = _synth_moe_info(Path("/virtual/Qwen4-Flash-Q4_K_M-00001-of-00003.gguf"))
        mod = build_oracle_model_facts(model_info=info, use_probe_file=False)
        assert mod is not None
        # Add realistic per-layer routed expert bytes for ncmoe parity
        per_layer = {str(i): int(mod["expert_bytes"] // 48) for i in range(48)}
        mod["per_layer_expert_bytes"] = per_layer

        lib_res = run_config_oracle(
            hardware_facts=hw,
            model_facts=mod,
            ctx=65536,
            slots=2,
            goal="balanced",
            mmproj_path="/virtual/mmproj.gguf",
            use_mmproj=True,
            mmproj_mib=865.5,
            executable="llama-server.exe",
        )
        rc, sub_rep, stderr = run_config_oracle_subprocess(
            hw,
            mod,
            ctx=65536,
            slots=2,
            goal="balanced",
            mmproj="/virtual/mmproj.gguf",
            mmproj_mib=865.5,
            executable="llama-server.exe",
        )
        self.assertEqual(rc, 0, msg=stderr)
        self.assertTrue(lib_res.is_ok)
        self.assertEqual(lib_res.verdict, sub_rep["verdict"])
        self.assertEqual(lib_res.resolved_config, sub_rep["resolved_config"])
        self.assertEqual(lib_res.budget, sub_rep["budget"])
        self.assertEqual(lib_res.env, sub_rep["env"])
        self.assertEqual(lib_res.argv, sub_rep["argv"])

    def test_r732_round_trip_ncmoe_cmoe_threads_lazy_env(self) -> None:
        devs = _two_r9700()
        info = _synth_moe_info(Path("Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf"))
        # Test ncmoe round-trip
        preset_nc = LauncherPreset(
            id="p-nc",
            name="Flash-Next ncmoe",
            config=normalize_preset_config({
                "model_path": str(info.path),
                "selected_devices": [0, 1],
                "split_mode": "layer",
                "moe_offload_mode": "ncmoe",
                "n_cpu_moe": 23,
                "moe_cache_mib": 11562,
                "lme_mode": "manual",
                "lme_gib": 24,
                "batch_size": 4096,
                "ubatch_size": 2048,
                "threads": 8,
                "lazy_mode": "off",
                "oracle_goal": "balanced",
                "context_size": 65536,
                "kv_quant": "k8v8",
                "n_parallel": 2,
                "kv_unified": True,
                "extra_env": {"MOE_CPU_MISS_POOL": "auto"},
            }),
        )
        lc_nc = preset_to_launch_config(preset_nc)
        self.assertEqual(lc_nc.threads, 8)
        self.assertEqual(lc_nc.lazy_mode, "off")
        self.assertEqual(lc_nc.oracle_goal, "balanced")
        self.assertEqual(lc_nc.extra_env.get("MOE_CPU_MISS_POOL"), "auto")
        plan_nc = derive_launch_plan(lc_nc, devs, info, host_ram_available_mib=96 * 1024)
        self.assertIn("-ncmoe", plan_nc.argv)
        self.assertEqual(plan_nc.argv[plan_nc.argv.index("-ncmoe") + 1], "23")
        self.assertIn("--moe-cache-mib", plan_nc.argv)
        self.assertEqual(plan_nc.argv[plan_nc.argv.index("--moe-cache-mib") + 1], "11562")
        self.assertIn("-lme", plan_nc.argv)
        self.assertEqual(plan_nc.argv[plan_nc.argv.index("-lme") + 1], "24")
        self.assertIn("-t", plan_nc.argv)
        self.assertEqual(plan_nc.argv[plan_nc.argv.index("-t") + 1], "8")
        self.assertIn("--lazy-mode", plan_nc.argv)
        self.assertEqual(plan_nc.argv[plan_nc.argv.index("--lazy-mode") + 1], "off")
        self.assertEqual(plan_nc.env.get("MOE_CPU_MISS_POOL"), "auto")

        # Test cmoe round-trip + multi-slot latency extra_args (-ctxcp 0) & SRTF env
        lc_cm = LaunchConfig(
            model_path=str(info.path),
            selected_devices=[0, 1],
            split_mode="layer",
            moe_offload_mode="cmoe",
            moe_cache_mib=10240,
            lme_mode="manual",
            lme_gib=20,
            threads=6,
            lazy_mode="on",
            oracle_goal="latency",
            extra_args=["-ctxcp", "0"],
            extra_env={
                "MOE_CPU_MISS_POOL": "auto",
                "LLAMA_SERVER_PREFILL_DUTY": "0",
                "LLAMA_SERVER_PREFILL_SRTF": "1",
            },
        )
        plan_cm = derive_launch_plan(lc_cm, devs, info, host_ram_available_mib=96 * 1024)
        self.assertIn("-cmoe", plan_cm.argv)
        self.assertIn("--moe-cache-mib", plan_cm.argv)
        self.assertIn("-lme", plan_cm.argv)
        self.assertEqual(plan_cm.argv[plan_cm.argv.index("-t") + 1], "6")
        self.assertEqual(plan_cm.argv[plan_cm.argv.index("--lazy-mode") + 1], "on")
        self.assertIn("-ctxcp", plan_cm.argv)
        self.assertEqual(plan_cm.env.get("LLAMA_SERVER_PREFILL_DUTY"), "0")
        self.assertEqual(plan_cm.env.get("LLAMA_SERVER_PREFILL_SRTF"), "1")
        self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL", plan_cm.env)

    def test_real_local_models_smoke(self) -> None:
        models_dir = Path(__file__).resolve().parents[1] / ".local-data" / "models"
        if not models_dir.is_dir():
            self.skipTest("No .local-data/models directory present")

        candidates = [
            models_dir / "Qwen3.8-27B" / "Qwen3.8-27B-Q4_K_M.gguf",
            models_dir / "Qwen3.8-Flash-Next" / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            models_dir / "Qwen3.8-Flash-Next" / "Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf",
            models_dir / "Qwen4-35B-A3B" / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        ]
        found = [p for p in candidates if p.is_file()]
        if not found:
            self.skipTest("No expected real GGUF models present")

        devs = _two_r9700()
        for gguf_path in found:
            # First call parses header + tensor table, second call hits cache
            f1 = build_oracle_model_facts(model_path=str(gguf_path), use_probe_file=True)
            assert f1 is not None
            with mock.patch("rdna_launcher.derive.oracle_bridge.load_probe_module") as m_probe:
                f2 = build_oracle_model_facts(model_path=str(gguf_path), use_probe_file=True)
                m_probe.assert_not_called()
            self.assertEqual(f1["architecture"], f2["architecture"])

            res = run_config_oracle(
                model_path=str(gguf_path),
                devices=devs,
                host_ram_available_mib=48 * 1024,
                host_ram_total_mib=64 * 1024,
                os_name="windows",
                cpu_cores=16,
                cpu_isa="avx2_fma",
                ctx=65536,
                slots=1,
            )
            self.assertTrue(res.is_ok, msg=f"{gguf_path.name}: {res.error} {res.warnings}")
            if "Q4_K_M-00001-of-00003" in gguf_path.name and "Flash-Next" in gguf_path.name:
                # Strict r735 RAM gate: 64 GiB RAM (48 GiB avail) cannot hold spill + PLE (~65 GiB)
                self.assertEqual(res.verdict, "OOM_RISK")
                self.assertEqual(res.budget["fit_mode"], "oom_risk")
                self.assertTrue(res.budget["host_ram_overflow"])
                self.assertNotIn("MOE_CPU_MISS_POOL", res.env)
                # With 128 GiB RAM (96 GiB avail), Flash-Next Q4_K_M enters -sm layer -cmoe cleanly
                res_128 = run_config_oracle(
                    model_path=str(gguf_path),
                    devices=devs,
                    host_ram_available_mib=96 * 1024,
                    host_ram_total_mib=128 * 1024,
                    os_name="windows",
                    cpu_cores=16,
                    cpu_isa="avx2_fma",
                    ctx=65536,
                    slots=1,
                )
                self.assertTrue(res_128.is_ok, msg=f"{gguf_path.name} 128G: {res_128.error} {res_128.warnings}")
                self.assertEqual(res_128.budget["fit_mode"], "moe_spill")
                self.assertEqual(res_128.resolved_config["split_mode"], "layer")
                self.assertIn(res_128.resolved_config["moe_offload_mode"], ("cmoe", "ncmoe"))
                self.assertEqual(res_128.env.get("MOE_CPU_MISS_POOL"), "auto")


class TestSinglePageWizardAndEditorAutoFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_wizard_auto_fit_override_reset_and_save_edit(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog

        devs = _two_r9700()
        info = _synth_moe_info(
            Path("Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf"),
            dense_gib=3.2,
            expert_gib=75.0,
            ple_gib=32.8,
        )
        entry = ModelEntry(
            model_id="fn-q4",
            display_name="Qwen3.8-Flash-Next",
            primary_path=info.path,
            directory=info.path.parent,
            shards=[info.path],
            shard_count=1,
            complete=True,
            missing_indices=[],
            total_size_bytes=info.total_size_bytes,
            info=info,
            tags=["moe"],
            family_name="Qwen3.8-Flash-Next",
            edition="official",
            quant_label="Q4_K_M",
        )

        wiz = PresetWizardDialog(
            I18n("zh"),
            models=[entry],
            devices=devs,
            host_ram_available_mib=96 * 1024,
            allow_dxgi_fallback=False,
        )
        try:
            # Opens with auto-fit complete and Advanced drawer collapsed
            self.assertIsNotNone(wiz.current_oracle_result)
            assert wiz.current_oracle_result is not None
            self.assertTrue(wiz.current_oracle_result.is_ok)
            self.assertFalse(wiz.advanced_body.isVisibleTo(wiz))
            self.assertFalse(wiz.manual_override_active)

            # Switching goal re-runs oracle automatically
            wiz._goal_buttons["low-mem"].click()
            self.assertEqual(wiz.export_config()["oracle_goal"], "low-mem")
            self.assertEqual(wiz.export_config()["batch_size"], 2048)

            # Manual override in Advanced drawer flips flag and shows hint
            wiz.set_advanced_expanded(True)
            wiz.spin_threads.setValue(12)
            self.assertTrue(wiz.manual_override_active)
            self.assertTrue(wiz.lbl_manual_override.isVisibleTo(wiz))
            self.assertEqual(wiz.export_config()["threads"], 12)

            # Clicking Auto-Fit clears manual override and restores oracle recommendation
            wiz.btn_auto_fit.click()
            self.assertFalse(wiz.manual_override_active)
            self.assertFalse(wiz.lbl_manual_override.isVisibleTo(wiz))
            self.assertNotEqual(wiz.export_config()["threads"], 12)

            # Save & open editor flag
            wiz._on_save(open_editor=True)
            self.assertTrue(wiz.open_in_editor)
            self.assertIsNotNone(wiz.result_preset)
        finally:
            wiz.close()

        # PresetEditorDialog Auto-Fit button works cleanly
        ed = PresetEditorDialog(
            I18n("zh"),
            models=[entry],
            devices=devs,
            host_ram_available_mib=96 * 1024,
        )
        try:
            self.assertTrue(ed.btn_auto_fit.isEnabled())
            ed.spin_threads.setValue(1)
            ok = ed.apply_auto_fit()
            self.assertTrue(ok)
            self.assertGreater(ed.spin_threads.value(), 1)
            self.assertTrue(ed.lbl_oracle_status.isVisibleTo(ed))
        finally:
            ed.close()

    def test_round2_spec_type_parity_dense_oom_status_and_mtp_uncheck(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog

        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1) External MTP --spec-type contract parity (draft-mtp vs draft-mtp-adaptive)
            p_moe = tmp / "Qwen4-35B-A3B-Q4_K_M.gguf"
            p_moe.write_bytes(b"")
            p_mtp = tmp / "mtp-Qwen4-35B-A3B.gguf"
            p_mtp.write_bytes(b"\x00" * 1024)
            info_moe = _synth_moe_info(p_moe, dense_gib=3.0, expert_gib=16.9, ple_gib=10.7)
            entry_moe = ModelEntry(
                model_id="m-moe",
                display_name="Qwen4-35B-A3B",
                family_name="Qwen4-35B-A3B",
                edition="official",
                quant_label="Q4_K_M",
                primary_path=p_moe,
                directory=tmp,
                shards=[p_moe],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=info_moe.total_size_bytes,
                info=info_moe,
                mtp_draft_path=p_mtp,
                tags=["moe"],
            )
            devs_2 = _two_r9700()
            res_mtp = run_config_oracle(
                model=entry_moe,
                devices=devs_2,
                host_ram_available_mib=96 * 1024,
                ctx=32768,
                slots=1,
                use_mtp=True,
                mtp_path=str(p_mtp),
                mtp_mib=1024.0,
                use_probe_file=False,
            )
            self.assertTrue(res_mtp.is_ok)
            self.assertIn("--spec-type", res_mtp.argv)
            oracle_spec = res_mtp.argv[res_mtp.argv.index("--spec-type") + 1]
            self.assertEqual(oracle_spec, "draft-mtp")
            self.assertFalse(res_mtp.preset_config["mtp_adaptive"])
            self.assertTrue(res_mtp.preset_config["auto_mtp"])
            lc_mtp = preset_to_launch_config(LauncherPreset(id="p-mtp", name="MTP", config=res_mtp.preset_config))
            plan_mtp = derive_launch_plan(lc_mtp, devs_2, info_moe, host_ram_available_mib=96 * 1024)
            self.assertIn("--spec-type", plan_mtp.argv)
            launcher_spec = plan_mtp.argv[plan_mtp.argv.index("--spec-type") + 1]
            self.assertEqual(launcher_spec, oracle_spec)

            # Wizard decision summary matches command preview and localizes in Chinese
            wiz_moe = PresetWizardDialog(
                I18n("zh"), models=[entry_moe], devices=devs_2,
                host_ram_available_mib=96 * 1024, allow_dxgi_fallback=False,
            )
            try:
                self.assertFalse(wiz_moe.export_config()["mtp_adaptive"])
                self.assertIn("--spec-type draft-mtp", wiz_moe.txt_cmd.toPlainText())
                self.assertNotIn("draft-mtp-adaptive", wiz_moe.txt_cmd.toPlainText())
                self.assertIn("draft-mtp", wiz_moe.txt_decisions.toPlainText())
                self.assertNotIn("draft-mtp-adaptive", wiz_moe.txt_decisions.toPlainText())
                self.assertIn("挂载外部 MTP 草稿模型", wiz_moe.txt_decisions.toPlainText())
                self.assertNotIn("OK ·", wiz_moe.lbl_oracle_status.text())
                self.assertIn("适配正常", wiz_moe.lbl_oracle_status.text())
            finally:
                wiz_moe.close()

            # 2) PresetEditorDialog: auto_fit keeps chk_auto_mtp & chk_mtp synced; unchecking drops MTP VRAM
            ed = PresetEditorDialog(
                I18n("zh"), models=[entry_moe], devices=devs_2,
                host_ram_available_mib=96 * 1024,
            )
            try:
                ed.chk_auto_mtp.setChecked(True)
                self.assertTrue(ed.apply_auto_fit())
                self.assertTrue(ed.chk_auto_mtp.isChecked())
                self.assertTrue(ed.chk_mtp.isChecked())
                self.assertIn("MTP 1.00 GiB", ed.lbl_b_vram_breakdown.text())
                ed.chk_auto_mtp.setChecked(False)
                self.assertFalse(ed.chk_mtp.isChecked())
                self.assertFalse(ed.export_config()["use_mtp"])
                self.assertNotIn("MTP ", ed.lbl_b_vram_breakdown.text())
                # Re-running Auto-Fit respects user's choice to keep MTP off
                self.assertTrue(ed.apply_auto_fit())
                self.assertFalse(ed.chk_auto_mtp.isChecked())
                self.assertFalse(ed.chk_mtp.isChecked())
                self.assertNotIn("MTP ", ed.lbl_b_vram_breakdown.text())
            finally:
                ed.close()

            # 3) Dense model OOM: no MoE spill wording, hides MoE rows, localized error status aligned w/ banner
            p_dense = tmp / "Dense-Huge-40G-Q8_0.gguf"
            p_dense.write_bytes(b"")
            info_dense = _synth_dense_info(p_dense, size_gib=40.0, quant="Q8_0")
            entry_dense = ModelEntry(
                model_id="m-dense-oom",
                display_name="Dense-Huge-40G",
                family_name="Dense-Huge-40G",
                edition="official",
                quant_label="Q8_0",
                primary_path=p_dense,
                directory=tmp,
                shards=[p_dense],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=info_dense.total_size_bytes,
                info=info_dense,
                tags=[],
            )
            one_gpu = [devs_2[0]]
            wiz_dense = PresetWizardDialog(
                I18n("zh"), models=[entry_dense], devices=one_gpu,
                host_ram_available_mib=64 * 1024, allow_dxgi_fallback=False,
            )
            try:
                self.assertEqual(wiz_dense.verdict_banner.property("verdictBanner"), "error")
                self.assertEqual(wiz_dense.lbl_oracle_status.objectName(), "errorLabel")
                self.assertNotIn("OOM_RISK", wiz_dense.lbl_oracle_status.text())
                self.assertNotIn("WARN_TIGHT", wiz_dense.lbl_oracle_status.text())
                self.assertIn("显存或内存风险", wiz_dense.lbl_oracle_status.text())
                self.assertNotIn("MoE 专家溢出", wiz_dense.lbl_b_ram_breakdown.text())
                self.assertNotIn("-lme", wiz_dense.lbl_b_ram_breakdown.text())
                self.assertNotIn("-lme", wiz_dense.lbl_b_ram_val.text())
                wiz_dense.set_advanced_expanded(True)
                self.assertFalse(wiz_dense.combo_moe_mode.isVisibleTo(wiz_dense))
                self.assertFalse(wiz_dense.spin_moe_cache.isVisibleTo(wiz_dense))
                self.assertFalse(wiz_dense.combo_lme_mode.isVisibleTo(wiz_dense))
                self.assertTrue(wiz_dense.spin_batch.isVisibleTo(wiz_dense))
                self.assertEqual(wiz_dense.export_config()["moe_offload_mode"], "none")
                self.assertEqual(wiz_dense.export_config()["lme_mode"], "off")
            finally:
                wiz_dense.close()

    def test_round3_cache_invalidation_probe_failure_overflow_extra_args_and_preserve(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog

        _app = QApplication.instance() or QApplication([])
        clear_oracle_caches()

        # 3) Multi-shard cache key invalidation + deepcopy isolation
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            s1 = tmp / "FakeModel-00001-of-00002.gguf"
            s2 = tmp / "FakeModel-00002-of-00002.gguf"
            s1.write_bytes(b"a" * 64)
            s2.write_bytes(b"b" * 64)
            call_count = {"n": 0}

            def _fake_parse(path: str) -> dict:
                call_count["n"] += 1
                return {"path": path, "shards": [str(s1), str(s2)], "per_layer_expert_bytes": {"0": 123}}

            fake_probe = mock.MagicMock()
            fake_probe.parse_gguf_model.side_effect = _fake_parse
            with mock.patch("rdna_launcher.derive.oracle_bridge.load_probe_module", return_value=fake_probe):
                r1 = build_oracle_model_facts(model_path=str(s1), use_probe_file=True)
                self.assertEqual(call_count["n"], 1)
                assert r1 is not None
                # Mutate returned nested structures -> cache must remain unpolluted!
                r1["shards"].clear()
                r1["per_layer_expert_bytes"]["0"] = 999999
                # Cache hit when neither shard changed; querying shard 2 keeps path=shard1 and updates input_path=shard2
                r2 = build_oracle_model_facts(model_path=str(s1), use_probe_file=True)
                self.assertEqual(call_count["n"], 1)
                assert r2 is not None
                self.assertEqual(len(r2["shards"]), 2)
                self.assertEqual(r2["per_layer_expert_bytes"]["0"], 123)
                self.assertEqual(r2["path"], str(s1))
                self.assertEqual(r2["input_path"], str(s1))
                r2_s2 = build_oracle_model_facts(model_path=str(s2), use_probe_file=True)
                self.assertEqual(call_count["n"], 1)
                assert r2_s2 is not None
                self.assertEqual(r2_s2["path"], str(s1))
                self.assertEqual(r2_s2["input_path"], str(s2))
                # Mutating shard 2 size invalidates cache
                s2.write_bytes(b"b" * 128)
                _r3 = build_oracle_model_facts(model_path=str(s1), use_probe_file=True)
                self.assertEqual(call_count["n"], 2)
                # Deleting shard 2 misses cache and re-parses
                s2.unlink()
                _r4 = build_oracle_model_facts(model_path=str(s1), use_probe_file=True)
                self.assertEqual(call_count["n"], 3)

        # 4) load_probe_module raising ImportError degrades safely to UNKNOWN (no uncaught exception)
        clear_oracle_caches()
        info_p = _synth_dense_info(Path("virtual-probe-fail.gguf"))
        with mock.patch("rdna_launcher.derive.oracle_bridge.load_probe_module", side_effect=ImportError("no probe")):
            res_fail = run_config_oracle(
                model_info=info_p,
                devices=_two_r9700(),
                host_ram_available_mib=64 * 1024,
                host_ram_total_mib=128 * 1024,
                ctx=32768,
                slots=1,
                use_probe_file=False,
            )
        self.assertEqual(res_fail.verdict, "UNKNOWN")
        self.assertEqual(res_fail.exit_code, 3)
        self.assertIn("no probe", res_fail.error)

        # 5) JSON integer overflow & extra_args sanitization + conflict filtering
        cfg_ovf = normalize_preset_config({
            "threads": float("1e309"),
            "batch_size": float("inf"),
            "moe_cache_mib": float("nan"),
            "lme_gib": "1e309",
            "extra_args": ["-t", "2", "--lazy-mode", "on", None, {}, [], True, "-ctxcp", "0"],
        })
        self.assertEqual(cfg_ovf["threads"], 0)
        self.assertEqual(cfg_ovf["batch_size"], 2048)
        self.assertIsNone(cfg_ovf["moe_cache_mib"])
        self.assertEqual(cfg_ovf["lme_gib"], 16)
        self.assertEqual(cfg_ovf["extra_args"], ["-t", "2", "--lazy-mode", "on", "-ctxcp", "0"])

        lc_conflict = LaunchConfig(
            model_path="model.gguf",
            selected_devices=[0, 1],
            split_mode="layer",
            threads=8,
            lazy_mode="off",
            extra_args=["-t", "2", "--threads=4", "--lazy-mode", "on", "--lazy-mode=on", "-ctxcp", "0"],
        )
        plan_c = derive_launch_plan(lc_conflict, _two_r9700(), info_p, host_ram_available_mib=64 * 1024)
        self.assertEqual(plan_c.argv.count("-t"), 1)
        self.assertEqual(plan_c.argv[plan_c.argv.index("-t") + 1], "8")
        self.assertEqual(plan_c.argv.count("--lazy-mode"), 1)
        self.assertEqual(plan_c.argv[plan_c.argv.index("--lazy-mode") + 1], "off")
        self.assertNotIn("--threads=4", plan_c.argv)
        self.assertNotIn("--lazy-mode=on", plan_c.argv)
        self.assertIn("-ctxcp", plan_c.argv)
        self.assertEqual(plan_c.argv[plan_c.argv.index("-ctxcp") + 1], "0")
        self.assertTrue(any("-t" in w for w in plan_c.warnings))
        self.assertTrue(any("--lazy-mode" in w for w in plan_c.warnings))

        # Bare conflicting flags immediately before another flag must NOT swallow the next flag
        for bad_args in (["-t", "-ctxcp", "0"], ["--lazy-mode", "-ctxcp", "0"]):
            lc_bare = LaunchConfig(
                model_path="model.gguf",
                selected_devices=[0, 1],
                split_mode="layer",
                threads=8,
                lazy_mode="off",
                extra_args=bad_args,
            )
            plan_bare = derive_launch_plan(lc_bare, _two_r9700(), info_p, host_ram_available_mib=64 * 1024)
            self.assertIn("-ctxcp", plan_bare.argv, msg=f"bad_args={bad_args}")
            self.assertEqual(plan_bare.argv[plan_bare.argv.index("-ctxcp") + 1], "0")
            self.assertEqual(plan_bare.argv.count("-t"), 1)
            self.assertEqual(plan_bare.argv[plan_bare.argv.index("-t") + 1], "8")
            self.assertEqual(plan_bare.argv.count("--lazy-mode"), 1)
            self.assertEqual(plan_bare.argv[plan_bare.argv.index("--lazy-mode") + 1], "off")

        # 6) PresetEditorDialog.apply_auto_fit() preserves user non-Oracle settings
        # 7) Wizard & Editor Oracle status labels re-render live on EN <-> ZH toggle
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_m = tmp / "Qwen4-35B-A3B-Q4_K_M.gguf"
            p_m.write_bytes(b"")
            info_m = _synth_moe_info(p_m, dense_gib=3.0, expert_gib=16.9, ple_gib=10.7)
            entry_m = ModelEntry(
                model_id="m-pres",
                display_name="Qwen4-35B-A3B",
                family_name="Qwen4-35B-A3B",
                edition="official",
                quant_label="Q4_K_M",
                primary_path=p_m,
                directory=tmp,
                shards=[p_m],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=info_m.total_size_bytes,
                info=info_m,
                tags=["moe"],
            )
            saved = LauncherPreset(
                id="p-user",
                name="Custom",
                config=normalize_preset_config({
                    "model_path": str(p_m),
                    "selected_devices": [0, 1],
                    "kv_window": "4096",
                    "extra_env": {"GGML_SCHED_PIPE_WDDM_CAP": "0"},
                    "extra_args": ["--jinja"],
                }),
            )
            i18n = I18n("zh")
            ed = PresetEditorDialog(
                i18n, preset=saved, models=[entry_m], devices=_two_r9700(),
                host_ram_available_mib=96 * 1024,
            )
            try:
                self.assertTrue(ed.apply_auto_fit())
                exp = ed.export_config()
                self.assertEqual(exp["kv_window"], "4096")
                self.assertEqual(exp["extra_env"].get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
                self.assertIn("--jinja", exp["extra_args"])
                # Latency + 2 slots adds Oracle -ctxcp 0, DUTY=0 & SRTF=1; switching back to 1 slot or other goals revokes all while keeping --jinja and custom env
                ed._oracle_goal = "latency"
                ed.spin_np.setValue(2)
                self.assertTrue(ed.apply_auto_fit())
                exp_lat2 = ed.export_config()
                self.assertEqual(exp_lat2["extra_args"], ["--jinja", "-ctxcp", "0"])
                self.assertEqual(exp_lat2["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
                self.assertEqual(exp_lat2["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL", exp_lat2["extra_env"])
                self.assertEqual(exp_lat2["extra_env"].get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
                ed.spin_np.setValue(1)
                self.assertTrue(ed.apply_auto_fit())
                exp_lat1 = ed.export_config()
                self.assertEqual(exp_lat1["extra_args"], ["--jinja"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", exp_lat1["extra_env"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", exp_lat1["extra_env"])
                self.assertEqual(exp_lat1["extra_env"].get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
                # Re-enable latency + 2 slots, then switch goal to balanced/throughput/low-mem and verify revocation
                for alt_goal in ("balanced", "throughput", "low-mem"):
                    ed._oracle_goal = "latency"
                    ed.spin_np.setValue(2)
                    self.assertTrue(ed.apply_auto_fit())
                    self.assertEqual(ed.export_config()["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
                    ed._oracle_goal = alt_goal
                    self.assertTrue(ed.apply_auto_fit())
                    exp_alt = ed.export_config()
                    self.assertEqual(exp_alt["extra_args"], ["--jinja"], msg=alt_goal)
                    self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", exp_alt["extra_env"], msg=alt_goal)
                    self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", exp_alt["extra_env"], msg=alt_goal)
                    self.assertEqual(exp_alt["extra_env"].get("GGML_SCHED_PIPE_WDDM_CAP"), "0", msg=alt_goal)
                # Status label live toggle in autofit state
                self.assertIn("已应用自动适配推荐", ed.lbl_oracle_status.text())
                i18n.set_language("en")
                self.assertIn("Applied auto-fit recommendation", ed.lbl_oracle_status.text())
                i18n.set_language("zh")
                # Status label live toggle in UNKNOWN state
                clear_oracle_caches()
                with mock.patch("rdna_launcher.derive.oracle_bridge.load_probe_module", side_effect=ImportError("boom")):
                    self.assertFalse(ed.apply_auto_fit())
                self.assertIn("信息不足", ed.lbl_oracle_status.text())
                i18n.set_language("en")
                self.assertIn("Unknown", ed.lbl_oracle_status.text())
            finally:
                ed.close()

            i18n_w = I18n("zh")
            wiz = PresetWizardDialog(
                i18n_w, models=[entry_m], devices=_two_r9700(),
                host_ram_available_mib=96 * 1024, allow_dxgi_fallback=False,
            )
            try:
                # Autofit OK state ZH <-> EN
                self.assertIn("已自动适配", wiz.lbl_oracle_status.text())
                i18n_w.set_language("en")
                self.assertIn("Auto-fitted", wiz.lbl_oracle_status.text())
                # Manual override state EN <-> ZH
                wiz.set_advanced_expanded(True)
                wiz.spin_threads.setValue(12)
                self.assertIn("Manual tweaks active", wiz.lbl_oracle_status.text())
                i18n_w.set_language("zh")
                self.assertIn("已保留手动微调", wiz.lbl_oracle_status.text())
                # UNKNOWN state ZH <-> EN
                clear_oracle_caches()
                with mock.patch("rdna_launcher.derive.oracle_bridge.load_probe_module", side_effect=ImportError("boom")):
                    wiz.apply_auto_fit(clear_overrides=True)
                self.assertIn("信息不足", wiz.lbl_oracle_status.text())
                i18n_w.set_language("en")
                self.assertIn("Unknown", wiz.lbl_oracle_status.text())
            finally:
                wiz.close()

    def test_r741_windows_igpu_uma_exclusion_bridge_and_gui(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog
        from rdna_launcher.hardware.gpu_detect import AMD_VENDOR_ID, DetectedAmdGpu

        p_fit = Path("virtual-dense-fit.gguf")
        info_fit = _synth_dense_info(p_fit, size_gib=12.0, quant="Q4_K_M")
        p_moe = Path("virtual-moe-spill.gguf")
        info_moe = _synth_moe_info(p_moe, dense_gib=3.2, expert_gib=75.0, ple_gib=32.8)

        # 1) HipDevice path: 2x R9700 + gfx1036 & gfx1150 iGPUs
        hip_mix = [
            *_two_r9700(),
            HipDevice(id="ROCm2", index=2, name="AMD Radeon(TM) Graphics", arch="gfx1036", vram_total_mib=2048, vram_free_mib=2048),
            HipDevice(id="ROCm3", index=3, name="AMD Radeon 890M", arch="gfx1150", vram_total_mib=2048, vram_free_mib=2048),
        ]
        hw_hip = build_oracle_hardware_facts(
            devices=hip_mix,
            host_ram_available_mib=96 * 1024,
            host_ram_total_mib=128 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
        )
        self.assertTrue(hw_hip["gpus"][2]["uma"])
        self.assertTrue(hw_hip["gpus"][3]["uma"])
        self.assertFalse(hw_hip["gpus"][0]["uma"])

        res_hip = run_config_oracle(
            model_info=info_moe,
            devices=hip_mix,
            host_ram_available_mib=96 * 1024,
            host_ram_total_mib=128 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
            ctx=32768,
            slots=1,
            use_probe_file=False,
        )
        self.assertTrue(res_hip.is_ok)
        self.assertEqual(res_hip.resolved_config["active_gpu_count"], 2)
        self.assertEqual(res_hip.active_gpu_count, 2)
        self.assertEqual([g["arch"] for g in res_hip.resolved_config["excluded_gpus"]], ["gfx1036", "gfx1150"])
        self.assertEqual([g["arch"] for g in res_hip.excluded_gpus], ["gfx1036", "gfx1150"])
        self.assertEqual(res_hip.preset_config["selected_devices"], [0, 1])
        self.assertEqual(res_hip.preset_config["preset"], "dual_gpu_moe")
        self.assertEqual(res_hip.budget["fit_mode"], "moe_spill")
        self.assertIn("-cmoe", res_hip.argv)
        self.assertNotIn("-ts", res_hip.argv)
        self.assertTrue(any(d.get("flag") == "active_gpus" for d in res_hip.decisions))
        self.assertTrue(any("excluded from the active" in w for w in res_hip.warnings))

        # 2) DetectedAmdGpu path: 1x R9700 + 0x164E generic name (gfx_arch=None) -> resolves to gfx1036 UMA & excludes
        det_mix = [
            DetectedAmdGpu(0, "AMD Radeon AI PRO R9700", AMD_VENDOR_ID, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4", is_uma=False),
            DetectedAmdGpu(1, "AMD Radeon(TM) Graphics", AMD_VENDOR_ID, 0x164E, 0, 512 * 1024 ** 2, None, "", is_uma=True),
        ]
        hw_det = build_oracle_hardware_facts(
            detected_gpus=det_mix,
            host_ram_available_mib=64 * 1024,
            host_ram_total_mib=96 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
        )
        self.assertEqual(hw_det["gpus"][1]["arch"], "gfx1036")
        self.assertTrue(hw_det["gpus"][1]["uma"])
        res_det = run_config_oracle(
            model_info=info_fit,
            detected_gpus=det_mix,
            host_ram_available_mib=64 * 1024,
            host_ram_total_mib=96 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
            ctx=32768,
            slots=1,
            use_probe_file=False,
        )
        self.assertTrue(res_det.is_ok)
        self.assertEqual(res_det.active_gpu_count, 1)
        self.assertEqual([g["arch"] for g in res_det.excluded_gpus], ["gfx1036"])
        self.assertEqual(res_det.preset_config["selected_devices"], [0])
        self.assertNotIn("-ts", res_det.argv)
        self.assertNotIn("-sm", res_det.argv)

        # 3) P2-1 single-source-of-truth: Unmapped generic iGPU (idx 0, arch=None, device_id=0xFFFF, 2048 MiB)
        #    + idx 2 R9700 stays in build_oracle_hardware_facts and is excluded natively by config-oracle.
        det_unmapped = [
            DetectedAmdGpu(0, "AMD Radeon(TM) Graphics", AMD_VENDOR_ID, 0xFFFF, 0, 2048 * 1024 ** 2, None, "", is_uma=True),
            DetectedAmdGpu(2, "AMD Radeon AI PRO R9700", AMD_VENDOR_ID, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4", is_uma=False),
        ]
        hw_unmapped = build_oracle_hardware_facts(
            detected_gpus=det_unmapped,
            host_ram_available_mib=64 * 1024,
            host_ram_total_mib=96 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
        )
        self.assertEqual([g["index"] for g in hw_unmapped["gpus"]], [0, 2])
        self.assertEqual(hw_unmapped["gpus"][0]["arch"], "")
        self.assertTrue(hw_unmapped["gpus"][0]["uma"])
        res_unmapped = run_config_oracle(
            model_info=info_fit,
            detected_gpus=det_unmapped,
            host_ram_available_mib=64 * 1024,
            host_ram_total_mib=96 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
            ctx=32768,
            slots=1,
            use_probe_file=False,
        )
        self.assertTrue(res_unmapped.is_ok)
        self.assertEqual(res_unmapped.preset_config["selected_devices"], [2])
        self.assertEqual(res_unmapped.active_gpu_count, 1)
        self.assertEqual(res_unmapped.excluded_gpu_indices, [0])
        self.assertEqual(len(res_unmapped.excluded_gpus), 1)
        self.assertEqual(res_unmapped.excluded_gpus[0]["arch"], "unknown")
        self.assertTrue(res_unmapped.excluded_gpus[0]["uma"])
        self.assertEqual([g["index"] for g in res_unmapped.report["hardware"]["gpus"]], [0, 2])
        self.assertEqual(res_unmapped.report["hardware"]["gpus"][0]["name"], "AMD Radeon(TM) Graphics")
        self.assertTrue(any(d.get("flag") == "active_gpus" and d.get("value") == "1 of 2" for d in res_unmapped.decisions))
        self.assertTrue(any("excluded from the active" in w for w in res_unmapped.warnings))

        # 3b) P1-1: Known discrete GPU with generic name "AMD Radeon(TM) Graphics" and <= 2048 MiB
        #     must stay uma=False and MUST NOT be excluded.
        hip_disc_gen = [
            HipDevice(id="ROCm0", index=0, name="AMD Radeon(TM) Graphics", arch="gfx1102", vram_total_mib=2048, vram_free_mib=2048),
            HipDevice(id="ROCm1", index=1, name="AMD Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32624, vram_free_mib=31000),
        ]
        hw_disc_gen = build_oracle_hardware_facts(
            devices=hip_disc_gen,
            host_ram_available_mib=64 * 1024,
            host_ram_total_mib=96 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
        )
        self.assertFalse(hw_disc_gen["gpus"][0]["uma"])
        self.assertFalse(hw_disc_gen["gpus"][1]["uma"])
        res_disc_gen = run_config_oracle(
            model_info=info_fit,
            devices=hip_disc_gen,
            host_ram_available_mib=64 * 1024,
            host_ram_total_mib=96 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
            ctx=8192,
            slots=1,
            use_probe_file=False,
        )
        self.assertTrue(res_disc_gen.is_ok)
        self.assertEqual(res_disc_gen.active_gpu_count, 2)
        self.assertEqual(res_disc_gen.excluded_gpus, [])
        self.assertEqual(res_disc_gen.preset_config["selected_devices"], [0, 1])

        det_disc_7551 = [
            DetectedAmdGpu(0, "AMD Radeon(TM) Graphics", AMD_VENDOR_ID, 0x7551, 0, 2048 * 1024 ** 2, None, "", is_uma=False),
            DetectedAmdGpu(1, "AMD Radeon AI PRO R9700", AMD_VENDOR_ID, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4", is_uma=False),
        ]
        hw_det_7551 = build_oracle_hardware_facts(
            detected_gpus=det_disc_7551,
            host_ram_available_mib=64 * 1024,
            host_ram_total_mib=96 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
        )
        self.assertEqual(hw_det_7551["gpus"][0]["arch"], "gfx1201")
        self.assertFalse(hw_det_7551["gpus"][0]["uma"])

        # 4) Mixed 2x R9700 + validated gfx1151 keeps gfx1151 and UMA refusal
        hip_1151 = [
            *_two_r9700(),
            HipDevice(id="ROCm2", index=2, name="AMD Radeon 8060S", arch="gfx1151", vram_total_mib=2048, vram_free_mib=2048),
        ]
        res_1151 = run_config_oracle(
            model_info=info_moe,
            devices=hip_1151,
            host_ram_available_mib=96 * 1024,
            host_ram_total_mib=128 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
            ctx=8192,
            slots=1,
            use_probe_file=False,
        )
        self.assertTrue(res_1151.is_ok)
        self.assertEqual(res_1151.active_gpu_count, 3)
        self.assertEqual(res_1151.excluded_gpus, [])
        self.assertEqual(res_1151.preset_config["selected_devices"], [0, 1, 2])
        self.assertNotIn("-cmoe", res_1151.argv)
        self.assertNotIn("-ncmoe", res_1151.argv)

        # 5) All-integrated boxes keep their single device
        for apu_arch, apu_name in (("gfx1036", "AMD Radeon(TM) Graphics"), ("gfx1151", "AMD Radeon 8060S")):
            solo = [HipDevice(id="ROCm0", index=0, name=apu_name, arch=apu_arch, vram_total_mib=16384, vram_free_mib=16384)]
            res_solo = run_config_oracle(
                model_info=info_fit,
                devices=solo,
                host_ram_available_mib=32 * 1024,
                host_ram_total_mib=64 * 1024,
                os_name="windows",
                cpu_cores=8,
                cpu_isa="avx2_fma",
                ctx=8192,
                slots=1,
                use_probe_file=False,
            )
            self.assertTrue(res_solo.is_ok)
            self.assertEqual(res_solo.active_gpu_count, 1)
            self.assertEqual(res_solo.excluded_gpus, [])
            self.assertEqual(res_solo.preset_config["selected_devices"], [0])

        # 6) GUI PresetWizardDialog & PresetEditorDialog uncheck excluded gfx1036 and exclude its VRAM
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_m = tmp / "Dense-12G-Q4_K_M.gguf"
            p_m.write_bytes(b"")
            info_m = _synth_dense_info(p_m, size_gib=12.0, quant="Q4_K_M")
            entry_m = ModelEntry(
                model_id="m-igpu",
                display_name="Dense-12G",
                family_name="Dense-12G",
                edition="official",
                quant_label="Q4_K_M",
                primary_path=p_m,
                directory=tmp,
                shards=[p_m],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=info_m.total_size_bytes,
                info=info_m,
                tags=[],
            )
            mix_gui = [
                HipDevice(id="ROCm0", index=0, name="AMD Radeon(TM) Graphics", arch="gfx1036", vram_total_mib=2048, vram_free_mib=2048),
                HipDevice(id="ROCm2", index=2, name="AMD Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32624, vram_free_mib=31000),
            ]
            i18n_w = I18n("zh")
            wiz = PresetWizardDialog(
                i18n_w,
                models=[entry_m],
                devices=mix_gui,
                host_ram_available_mib=64 * 1024,
                allow_dxgi_fallback=False,
            )
            try:
                self.assertEqual(wiz.selected_device_indices(), [2])
                self.assertEqual(wiz.export_config()["selected_devices"], [2])
                self.assertEqual(wiz.build_config().selected_devices, [2])
                assert wiz.current_plan is not None
                self.assertEqual(wiz.current_plan.budget.total_vram_mib, 32624)
                self.assertEqual(wiz.current_plan.env.get("HIP_VISIBLE_DEVICES"), "2")
                self.assertIn("已自动排除", wiz.lbl_oracle_status.text())
                self.assertIn("已自动排除", wiz.lbl_tile_gpu_val.text())
                self.assertIn("已自动排除未验证的集成核显", wiz.txt_decisions.toPlainText())
                i18n_w.set_language("en")
                self.assertIn("auto-excluded 1 unvalidated iGPU", wiz.lbl_oracle_status.text())
                self.assertIn("1 iGPU excluded", wiz.lbl_tile_gpu_val.text())
                # P3-1: Manually re-checking idx 0 clears excluded badge & stale active_gpus/warning
                wiz._gpu_checks[0][1].setChecked(True)
                self.assertEqual(wiz.selected_device_indices(), [0, 2])
                assert wiz.current_plan is not None
                self.assertEqual(wiz.current_plan.budget.total_vram_mib, 34672)
                self.assertNotIn("iGPU excluded", wiz.lbl_tile_gpu_val.text())
                self.assertNotIn("auto-excluded", wiz.lbl_oracle_status.text())
                self.assertNotIn("active_gpus", wiz.txt_decisions.toPlainText())
                self.assertNotIn("excluded from the active", wiz.txt_decisions.toPlainText())
            finally:
                wiz.close()

            # P2-1: Wizard with unmapped generic iGPU (idx 0, arch="", 2048 MiB) + idx 2 R9700
            mix_unmapped_gui = [
                HipDevice(id="ROCm0", index=0, name="AMD Radeon(TM) Graphics", arch="", vram_total_mib=2048, vram_free_mib=2048),
                HipDevice(id="ROCm2", index=2, name="AMD Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32624, vram_free_mib=31000),
            ]
            wiz_u = PresetWizardDialog(
                I18n("zh"),
                models=[entry_m],
                devices=mix_unmapped_gui,
                host_ram_available_mib=64 * 1024,
                allow_dxgi_fallback=False,
            )
            try:
                self.assertEqual(wiz_u.selected_device_indices(), [2])
                assert wiz_u.current_plan is not None
                self.assertEqual(wiz_u.current_plan.budget.total_vram_mib, 32624)
                self.assertEqual(wiz_u.current_plan.env.get("HIP_VISIBLE_DEVICES"), "2")
                self.assertIn("已自动排除", wiz_u.lbl_oracle_status.text())
                self.assertIn("active_gpus", wiz_u.txt_decisions.toPlainText())
            finally:
                wiz_u.close()

            i18n_e = I18n("zh")
            preset_both = LauncherPreset(
                id="p-mix-both",
                name="Mix Both",
                config=normalize_preset_config({
                    "model_path": str(p_m),
                    "selected_devices": [0, 2],
                }),
            )
            ed = PresetEditorDialog(
                i18n_e,
                preset=preset_both,
                models=[entry_m],
                devices=mix_gui,
                host_ram_available_mib=64 * 1024,
            )
            try:
                self.assertEqual(ed._selected_device_indices(), [0, 2])
                self.assertTrue(ed.apply_auto_fit())
                self.assertEqual(ed._selected_device_indices(), [2])
                self.assertEqual(ed.export_config()["selected_devices"], [2])
                assert ed.current_plan is not None
                self.assertEqual(ed.current_plan.budget.total_vram_mib, 32624)
                self.assertEqual(ed.current_plan.env.get("HIP_VISIBLE_DEVICES"), "2")
                self.assertIn("已自动排除", ed.lbl_oracle_status.text())
                self.assertIn("active_gpus", ed.txt_reasons.toPlainText())
                self.assertIn("已自动排除未验证的集成核显", ed.txt_reasons.toPlainText())
                # P3-1: Manually re-checking idx 0 clears excluded badge & stale active_gpus/warning
                ed._device_checks[0].setChecked(True)
                self.assertEqual(ed._selected_device_indices(), [0, 2])
                assert ed.current_plan is not None
                self.assertEqual(ed.current_plan.budget.total_vram_mib, 34672)
                self.assertNotIn("已自动排除", ed.lbl_oracle_status.text())
                self.assertNotIn("active_gpus", ed.txt_reasons.toPlainText())
                self.assertNotIn("已自动排除未验证的集成核显", ed.txt_reasons.toPlainText())
            finally:
                ed.close()

    def test_r746_srtf_bridge_and_wizard_gating(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog

        devs = _two_r9700()
        p_m = Path("virtual-r746-dense.gguf")
        info_m = _synth_dense_info(p_m, size_gib=12.0, quant="Q4_K_M")

        # Bridge: eligible multi-slot server latency emits SRTF=1 + DUTY=0 + -ctxcp 0, no SKIP_TAIL
        res_on = run_config_oracle(
            model_info=info_m,
            devices=devs,
            host_ram_available_mib=64 * 1024,
            host_ram_total_mib=96 * 1024,
            os_name="windows",
            cpu_cores=16,
            cpu_isa="avx2_fma",
            ctx=8192,
            slots=2,
            goal="latency",
            use_probe_file=False,
        )
        self.assertTrue(res_on.is_ok)
        self.assertEqual(res_on.env.get("LLAMA_SERVER_PREFILL_SRTF"), "1")
        self.assertEqual(res_on.env.get("LLAMA_SERVER_PREFILL_DUTY"), "0")
        self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL", res_on.env)
        self.assertIn("-ctxcp", res_on.argv)
        self.assertEqual(res_on.argv[res_on.argv.index("-ctxcp") + 1], "0")
        self.assertEqual(res_on.preset_config["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
        self.assertEqual(res_on.preset_config["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
        self.assertEqual(res_on.preset_config["extra_args"], ["-ctxcp", "0"])
        self.assertTrue(any("LLAMA_SERVER_PREFILL_SRTF" in d.get("flag", "") for d in res_on.decisions))
        self.assertIn("LLAMA_SERVER_PREFILL_SRTF=1", res_on.commands["bash"])
        self.assertIn("$env:LLAMA_SERVER_PREFILL_SRTF = '1'", res_on.commands["pwsh"])
        self.assertIn('set "LLAMA_SERVER_PREFILL_SRTF=1"', res_on.commands["cmd"])

        # Bridge: non-eligible combinations omit SRTF, DUTY, and -ctxcp
        for slots, goal in ((1, "latency"), (2, "balanced"), (2, "throughput"), (2, "low-mem")):
            res_off = run_config_oracle(
                model_info=info_m,
                devices=devs,
                host_ram_available_mib=64 * 1024,
                host_ram_total_mib=96 * 1024,
                os_name="windows",
                cpu_cores=16,
                cpu_isa="avx2_fma",
                ctx=8192,
                slots=slots,
                goal=goal,
                use_probe_file=False,
            )
            self.assertTrue(res_off.is_ok, msg=f"slots={slots} goal={goal}")
            self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", res_off.env, msg=f"slots={slots} goal={goal}")
            self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", res_off.env, msg=f"slots={slots} goal={goal}")
            self.assertNotIn("-ctxcp", res_off.argv, msg=f"slots={slots} goal={goal}")
            self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", res_off.preset_config["extra_env"])

        # Wizard: latency + 2 slots passes SRTF=1 through export_config, command preview & localized Chinese decision
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_file = tmp / "Dense-12G-Q4_K_M.gguf"
            p_file.write_bytes(b"")
            info_f = _synth_dense_info(p_file, size_gib=12.0, quant="Q4_K_M")
            entry_f = ModelEntry(
                model_id="m-r746",
                display_name="Dense-12G",
                family_name="Dense-12G",
                edition="official",
                quant_label="Q4_K_M",
                primary_path=p_file,
                directory=tmp,
                shards=[p_file],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=info_f.total_size_bytes,
                info=info_f,
                tags=[],
            )
            wiz = PresetWizardDialog(
                I18n("zh"),
                models=[entry_f],
                devices=devs,
                host_ram_available_mib=64 * 1024,
                allow_dxgi_fallback=False,
            )
            try:
                wiz._goal_buttons["latency"].click()
                wiz._slot_buttons[2].click()
                exp = wiz.export_config()
                self.assertEqual(exp["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
                self.assertEqual(exp["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
                self.assertEqual(exp["extra_args"], ["-ctxcp", "0"])
                self.assertIn("LLAMA_SERVER_PREFILL_SRTF", wiz.txt_cmd.toPlainText())
                self.assertIn("SRTF=1", wiz.txt_decisions.toPlainText())
                self.assertIn("短任务优先预填充调度", wiz.txt_decisions.toPlainText())

                wiz._slot_buttons[1].click()
                exp1 = wiz.export_config()
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", exp1["extra_env"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", exp1["extra_env"])
                self.assertEqual(exp1["extra_args"], [])
            finally:
                wiz.close()

    def test_r746_editor_review_fixes_zh_en(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog

        devs = _two_r9700()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_file = tmp / "Dense-12G-Q4_K_M.gguf"
            p_file.write_bytes(b"")
            info_f = _synth_dense_info(p_file, size_gib=12.0, quant="Q4_K_M")
            entry_f = ModelEntry(
                model_id="m-r746-rev",
                display_name="Dense-12G",
                family_name="Dense-12G",
                edition="official",
                quant_label="Q4_K_M",
                primary_path=p_file,
                directory=tmp,
                shards=[p_file],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=info_f.total_size_bytes,
                info=info_f,
                tags=[],
            )

            # P2-1: Auto-Fit on never-auto-fitted balanced + 1 slot keeps user-entered SRTF=0, DUTY=1 & custom env
            p_user = LauncherPreset(
                id="p-srtf-user",
                name="User SRTF 0",
                config=normalize_preset_config({
                    "model_path": str(p_file),
                    "selected_devices": [0, 1],
                    "oracle_goal": "balanced",
                    "n_parallel": 1,
                    "extra_env": {
                        "LLAMA_SERVER_PREFILL_SRTF": "0",
                        "LLAMA_SERVER_PREFILL_DUTY": "1",
                        "MY_CUSTOM_ENV": "keep_me",
                    },
                    "extra_args": ["--jinja"],
                }),
            )
            ed_p21 = PresetEditorDialog(
                I18n("zh"), preset=p_user, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                self.assertTrue(ed_p21.apply_auto_fit())
                exp_p21 = ed_p21.export_config()
                self.assertEqual(exp_p21["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "0")
                self.assertEqual(exp_p21["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "1")
                self.assertEqual(exp_p21["extra_env"].get("MY_CUSTOM_ENV"), "keep_me")
                self.assertEqual(exp_p21["extra_args"], ["--jinja"])
            finally:
                ed_p21.close()

            # P2-2 (path A): Wizard-generated latency + 2 slots preset opened in editor -> spin_np=1 revokes trio immediately
            wiz = PresetWizardDialog(
                I18n("zh"), models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024, allow_dxgi_fallback=False
            )
            try:
                wiz._goal_buttons["latency"].click()
                wiz._slot_buttons[2].click()
                wiz._on_save(open_editor=True)
                assert wiz.result_preset is not None
                wiz_cfg = dict(wiz.result_preset.config)
            finally:
                wiz.close()

            wiz_cfg["extra_args"] = ["--jinja", *list(wiz_cfg.get("extra_args") or [])]
            wiz_cfg["extra_env"] = {
                **dict(wiz_cfg.get("extra_env") or {}),
                "GGML_SCHED_PIPE_WDDM_CAP": "0",
            }
            p_from_wiz = LauncherPreset(id="p-wiz-lat2", name="Wiz Lat2", config=normalize_preset_config(wiz_cfg))
            ed_wiz = PresetEditorDialog(
                I18n("zh"), preset=p_from_wiz, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                self.assertEqual(ed_wiz.export_config()["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
                self.assertIn("-ctxcp", ed_wiz.export_config()["extra_args"])
                ed_wiz.spin_np.setValue(1)
                exp_wiz1 = ed_wiz.export_config()
                self.assertEqual(exp_wiz1["extra_args"], ["--jinja"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", exp_wiz1["extra_env"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", exp_wiz1["extra_env"])
                self.assertEqual(exp_wiz1["extra_env"].get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
                cmd_wiz1 = ed_wiz.txt_cmd.toPlainText()
                self.assertNotIn("-ctxcp", cmd_wiz1)
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", cmd_wiz1)
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", cmd_wiz1)
            finally:
                ed_wiz.close()

            # P2-2 (path B) + P3-1 (ZH & EN decision rendering & cleanup on spin_np=1)
            i18n_e = I18n("zh")
            p_lat_base = LauncherPreset(
                id="p-ed-lat2",
                name="Ed Lat2",
                config=normalize_preset_config({
                    "model_path": str(p_file),
                    "selected_devices": [0, 1],
                    "oracle_goal": "latency",
                    "n_parallel": 2,
                    "extra_args": ["--jinja"],
                    "extra_env": {"GGML_SCHED_PIPE_WDDM_CAP": "0"},
                }),
            )
            ed = PresetEditorDialog(
                i18n_e, preset=p_lat_base, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                self.assertTrue(ed.apply_auto_fit())
                reasons_zh = ed.txt_reasons.toPlainText()
                self.assertIn("LLAMA_SERVER_PREFILL_SRTF", reasons_zh)
                self.assertIn("短任务优先预填充调度", reasons_zh)
                self.assertIn("禁用服务端上下文检查点", reasons_zh)
                self.assertNotIn("用户自定义环境变量透传（extra_env）：设置 LLAMA_SERVER_PREFILL_SRTF", reasons_zh)
                self.assertNotIn("用户自定义环境变量透传（extra_env）：设置 LLAMA_SERVER_PREFILL_DUTY", reasons_zh)

                i18n_e.set_language("en")
                reasons_en = ed.txt_reasons.toPlainText()
                self.assertIn("LLAMA_SERVER_PREFILL_SRTF", reasons_en)
                self.assertIn("completion-first SRTF prefill scheduling", reasons_en)
                self.assertIn("trade-off: disables server context checkpoints", reasons_en)
                self.assertNotIn("User custom environment passthrough (extra_env): set LLAMA_SERVER_PREFILL_SRTF", reasons_en)
                self.assertNotIn("User custom environment passthrough (extra_env): set LLAMA_SERVER_PREFILL_DUTY", reasons_en)

                # Switch spin_np straight to 1 without clicking Auto-Fit again
                ed.spin_np.setValue(1)
                exp1 = ed.export_config()
                self.assertEqual(exp1["extra_args"], ["--jinja"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", exp1["extra_env"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", exp1["extra_env"])
                self.assertEqual(exp1["extra_env"].get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
                cmd1 = ed.txt_cmd.toPlainText()
                self.assertNotIn("-ctxcp", cmd1)
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", cmd1)
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", cmd1)
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", ed.txt_reasons.toPlainText())
                i18n_e.set_language("zh")
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", ed.txt_reasons.toPlainText())

                # User editing managed SRTF from "1" to "0" before spin_np=1 preserves their "0"
                ed._oracle_goal = "latency"
                ed.spin_np.setValue(2)
                self.assertTrue(ed.apply_auto_fit())
                for row in ed._env_rows:
                    if row.key_edit.text().strip().upper() == "LLAMA_SERVER_PREFILL_SRTF":
                        row.val_edit.setText("0")
                ed.spin_np.setValue(1)
                exp_edited = ed.export_config()
                self.assertEqual(exp_edited["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "0")
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", exp_edited["extra_env"])
                self.assertEqual(exp_edited["extra_args"], ["--jinja"])
                self.assertEqual(exp_edited["extra_env"].get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
                self.assertNotIn("短任务优先预填充调度", ed.txt_reasons.toPlainText())
            finally:
                ed.close()

    def test_r746_round2_review_fixes(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog

        devs = _two_r9700()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_file = tmp / "Dense-12G-Q4_K_M.gguf"
            p_file.write_bytes(b"")
            info_f = _synth_dense_info(p_file, size_gib=12.0, quant="Q4_K_M")
            entry_f = ModelEntry(
                model_id="m-r746-r2",
                display_name="Dense-12G",
                family_name="Dense-12G",
                edition="official",
                quant_label="Q4_K_M",
                primary_path=p_file,
                directory=tmp,
                shards=[p_file],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=info_f.total_size_bytes,
                info=info_f,
                tags=[],
            )

            # P2-1a: Unmanaged 2-slot latency preset with manual SRTF=1 (no DUTY/ctxcp) survives spin_np=1
            p_unman_lat = LauncherPreset(
                id="p-unman-lat",
                name="Unmanaged Lat",
                config=normalize_preset_config({
                    "model_path": str(p_file),
                    "selected_devices": [0, 1],
                    "oracle_goal": "latency",
                    "n_parallel": 2,
                    "extra_env": {"LLAMA_SERVER_PREFILL_SRTF": "1"},
                }),
            )
            self.assertEqual(p_unman_lat.config["oracle_managed_multislot_keys"], [])
            ed_ul = PresetEditorDialog(
                I18n("zh"), preset=p_unman_lat, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                ed_ul.spin_np.setValue(1)
                self.assertEqual(ed_ul.export_config()["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
                self.assertEqual(ed_ul.export_config()["oracle_managed_multislot_keys"], [])
            finally:
                ed_ul.close()

            # P2-1b: Unmanaged 2-slot balanced preset with manual full trio survives spin_np=1 & Auto-Fit
            p_unman_bal = LauncherPreset(
                id="p-unman-bal",
                name="Unmanaged Bal",
                config=normalize_preset_config({
                    "model_path": str(p_file),
                    "selected_devices": [0, 1],
                    "oracle_goal": "balanced",
                    "n_parallel": 2,
                    "extra_args": ["-ctxcp", "0"],
                    "extra_env": {
                        "LLAMA_SERVER_PREFILL_DUTY": "0",
                        "LLAMA_SERVER_PREFILL_SRTF": "1",
                    },
                }),
            )
            self.assertEqual(p_unman_bal.config["oracle_managed_multislot_keys"], [])
            ed_ub = PresetEditorDialog(
                I18n("zh"), preset=p_unman_bal, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                ed_ub.spin_np.setValue(1)
                exp_ub = ed_ub.export_config()
                self.assertEqual(exp_ub["extra_args"], ["-ctxcp", "0"])
                self.assertEqual(exp_ub["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
                self.assertEqual(exp_ub["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
                self.assertTrue(ed_ub.apply_auto_fit())
                exp_ub_af = ed_ub.export_config()
                self.assertEqual(exp_ub_af["extra_args"], ["-ctxcp", "0"])
                self.assertEqual(exp_ub_af["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
                self.assertEqual(exp_ub_af["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
            finally:
                ed_ub.close()

            # P2-2: Option-aware -ctxcp stripping keeps --alias --ctx-checkpoints=0 intact on drop & Auto-Fit
            wiz = PresetWizardDialog(
                I18n("zh"), models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024, allow_dxgi_fallback=False
            )
            try:
                wiz._goal_buttons["latency"].click()
                wiz._slot_buttons[2].click()
                wiz._on_save(open_editor=True)
                assert wiz.result_preset is not None
                self.assertEqual(
                    wiz.result_preset.config["oracle_managed_multislot_keys"],
                    ["-ctxcp", "LLAMA_SERVER_PREFILL_DUTY", "LLAMA_SERVER_PREFILL_SRTF"],
                )
                w_cfg = dict(wiz.result_preset.config)
            finally:
                wiz.close()

            w_cfg["extra_args"] = ["--alias", "--ctx-checkpoints=0", *list(w_cfg.get("extra_args") or [])]
            p_alias = LauncherPreset(id="p-alias", name="Alias", config=normalize_preset_config(w_cfg))
            self.assertEqual(
                p_alias.config["oracle_managed_multislot_keys"],
                ["-ctxcp", "LLAMA_SERVER_PREFILL_DUTY", "LLAMA_SERVER_PREFILL_SRTF"],
            )
            # Path A: direct spin_np=1
            ed_a = PresetEditorDialog(
                I18n("zh"), preset=p_alias, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                ed_a.spin_np.setValue(1)
                self.assertEqual(ed_a.export_config()["extra_args"], ["--alias", "--ctx-checkpoints=0"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", ed_a.export_config()["extra_env"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", ed_a.export_config()["extra_env"])
                self.assertEqual(ed_a.export_config()["oracle_managed_multislot_keys"], [])
            finally:
                ed_a.close()
            # Path B: Auto-Fit switched to 1 slot
            ed_b = PresetEditorDialog(
                I18n("zh"), preset=p_alias, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                ed_b._oracle_goal = "balanced"
                self.assertTrue(ed_b.apply_auto_fit())
                self.assertEqual(ed_b.export_config()["extra_args"], ["--alias", "--ctx-checkpoints=0"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", ed_b.export_config()["extra_env"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", ed_b.export_config()["extra_env"])
                self.assertEqual(ed_b.export_config()["oracle_managed_multislot_keys"], [])
            finally:
                ed_b.close()

            # P3-1a: Editing DUTY to "1" drops combined decision (which says DUTY=0) and displays real DUTY=1
            # P3-1b: Lowercase llama_server_prefill_srtf=1 still matches combined decision in ZH & EN without passthrough dup
            i18n_r = I18n("zh")
            ed_r = PresetEditorDialog(
                i18n_r, preset=p_alias, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                self.assertTrue(ed_r.apply_auto_fit())
                for row in ed_r._env_rows:
                    if row.key_edit.text().strip().upper() == "LLAMA_SERVER_PREFILL_DUTY":
                        row.val_edit.setText("1")
                reasons_duty1 = ed_r.txt_reasons.toPlainText()
                self.assertNotIn("0 / 0 / 1", reasons_duty1)
                self.assertNotIn("DUTY=0", reasons_duty1)
                self.assertIn("LLAMA_SERVER_PREFILL_DUTY 1", reasons_duty1)
                self.assertIn("LLAMA_SERVER_PREFILL_SRTF 1", reasons_duty1)

                # Restore DUTY=0 and rename SRTF key to lowercase
                for row in ed_r._env_rows:
                    k_up = row.key_edit.text().strip().upper()
                    if k_up == "LLAMA_SERVER_PREFILL_DUTY":
                        row.val_edit.setText("0")
                    elif k_up == "LLAMA_SERVER_PREFILL_SRTF":
                        row.key_edit.setText("llama_server_prefill_srtf")
                reasons_lc_zh = ed_r.txt_reasons.toPlainText()
                self.assertIn("LLAMA_SERVER_PREFILL_SRTF 0 / 0 / 1", reasons_lc_zh)
                self.assertIn("短任务优先预填充调度", reasons_lc_zh)
                self.assertNotIn("用户自定义环境变量透传（extra_env）：设置 llama_server_prefill_srtf", reasons_lc_zh)
                self.assertNotIn("用户自定义环境变量透传（extra_env）：设置 LLAMA_SERVER_PREFILL_DUTY", reasons_lc_zh)

                i18n_r.set_language("en")
                reasons_lc_en = ed_r.txt_reasons.toPlainText()
                self.assertIn("LLAMA_SERVER_PREFILL_SRTF 0 / 0 / 1", reasons_lc_en)
                self.assertIn("completion-first SRTF prefill scheduling", reasons_lc_en)
                self.assertNotIn("User custom environment passthrough (extra_env): set llama_server_prefill_srtf", reasons_lc_en)
                self.assertNotIn("User custom environment passthrough (extra_env): set LLAMA_SERVER_PREFILL_DUTY", reasons_lc_en)
            finally:
                ed_r.close()

    def test_r746_round3_final_review_fixes(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog

        devs = _two_r9700()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_file = tmp / "Dense-12G-Q4_K_M.gguf"
            p_file.write_bytes(b"")
            info_f = _synth_dense_info(p_file, size_gib=12.0, quant="Q4_K_M")
            entry_f = ModelEntry(
                model_id="m-r746-r3",
                display_name="Dense-12G",
                family_name="Dense-12G",
                edition="official",
                quant_label="Q4_K_M",
                primary_path=p_file,
                directory=tmp,
                shards=[p_file],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=info_f.total_size_bytes,
                info=info_f,
                tags=[],
            )

            # P2-1: Auto-Fit must not steal ownership of user's unmanaged -ctxcp 0
            p_user_ctxcp = LauncherPreset(
                id="p-user-ctxcp0",
                name="User ctxcp 0",
                config=normalize_preset_config({
                    "model_path": str(p_file),
                    "selected_devices": [0, 1],
                    "oracle_goal": "latency",
                    "n_parallel": 2,
                    "oracle_managed_multislot_keys": [],
                    "extra_args": ["--jinja", "-ctxcp", "0"],
                }),
            )
            ed_uc = PresetEditorDialog(
                I18n("zh"), preset=p_user_ctxcp, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                self.assertTrue(ed_uc.apply_auto_fit())
                exp_uc2 = ed_uc.export_config()
                self.assertEqual(exp_uc2["extra_args"], ["--jinja", "-ctxcp", "0"])
                self.assertEqual(exp_uc2["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
                self.assertEqual(exp_uc2["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
                self.assertEqual(
                    exp_uc2["oracle_managed_multislot_keys"],
                    ["LLAMA_SERVER_PREFILL_DUTY", "LLAMA_SERVER_PREFILL_SRTF"],
                )
                self.assertFalse(ed_uc._oracle_managed_ctxcp_zero)
                # Dropping to 1 slot revokes Oracle DUTY/SRTF while preserving user's --jinja -ctxcp 0
                ed_uc.spin_np.setValue(1)
                exp_uc1 = ed_uc.export_config()
                self.assertEqual(exp_uc1["extra_args"], ["--jinja", "-ctxcp", "0"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", exp_uc1["extra_env"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", exp_uc1["extra_env"])
                self.assertEqual(exp_uc1["oracle_managed_multislot_keys"], [])
            finally:
                ed_uc.close()

            # P2-2: last-win semantics with --swa-checkpoints 1 overriding earlier -ctxcp 0
            p_swa = LauncherPreset(
                id="p-swa-ovr",
                name="SWA Override",
                config=normalize_preset_config({
                    "model_path": str(p_file),
                    "selected_devices": [0, 1],
                    "oracle_goal": "latency",
                    "n_parallel": 2,
                    "oracle_managed_multislot_keys": [],
                    "extra_args": ["-ctxcp", "0", "--swa-checkpoints", "1"],
                }),
            )
            ed_swa = PresetEditorDialog(
                I18n("zh"), preset=p_swa, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                self.assertTrue(ed_swa.apply_auto_fit())
                exp_swa2 = ed_swa.export_config()
                self.assertEqual(
                    exp_swa2["extra_args"],
                    ["-ctxcp", "0", "--swa-checkpoints", "1", "-ctxcp", "0"],
                )
                self.assertEqual(exp_swa2["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
                self.assertEqual(exp_swa2["extra_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
                self.assertTrue(ed_swa._oracle_managed_ctxcp_zero)
                self.assertIn("LLAMA_SERVER_PREFILL_SRTF 0 / 0 / 1", ed_swa.txt_reasons.toPlainText())

                # Directly appending --swa-checkpoints 1 (so effective value is 1) hides combined decision
                ed_swa._extra_args = ["-ctxcp", "0", "--swa-checkpoints", "1"]
                ed_swa.recompute_plan()
                self.assertNotIn("0 / 0 / 1", ed_swa.txt_reasons.toPlainText())
                self.assertNotIn("短任务优先预填充调度", ed_swa.txt_reasons.toPlainText())

                # Restore appended -ctxcp 0 and drop to 1 slot: strips ONLY trailing Oracle -ctxcp 0
                ed_swa._extra_args = ["-ctxcp", "0", "--swa-checkpoints", "1", "-ctxcp", "0"]
                ed_swa._oracle_managed_ctxcp_zero = True
                ed_swa.spin_np.setValue(1)
                exp_swa1 = ed_swa.export_config()
                self.assertEqual(exp_swa1["extra_args"], ["-ctxcp", "0", "--swa-checkpoints", "1"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", exp_swa1["extra_env"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", exp_swa1["extra_env"])
                self.assertEqual(exp_swa1["oracle_managed_multislot_keys"], [])
            finally:
                ed_swa.close()

            # Lossless per-item ownership across real PresetManager JSON save & reload
            from rdna_launcher.core.presets import PresetManager

            presets_file = tmp / "presets.json"
            pm = PresetManager(presets_file)
            p_mixed_user = LauncherPreset(
                id="p-mixed-persist",
                name="Mixed Persist",
                config=normalize_preset_config({
                    "model_path": str(p_file),
                    "selected_devices": [0, 1],
                    "oracle_goal": "latency",
                    "n_parallel": 2,
                    "oracle_managed_multislot_keys": [],
                    "extra_args": ["--jinja", "-ctxcp", "0"],
                    "extra_env": {"LLAMA_SERVER_PREFILL_DUTY": "0"},
                }),
            )
            ed_save = PresetEditorDialog(
                I18n("zh"), preset=p_mixed_user, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                self.assertTrue(ed_save.apply_auto_fit())
                exp_saved = ed_save.export_config()
                self.assertEqual(exp_saved["oracle_managed_multislot_keys"], ["LLAMA_SERVER_PREFILL_SRTF"])
                pm.add(LauncherPreset(id="p-mixed-persist", name="Mixed Persist", config=exp_saved))
            finally:
                ed_save.close()

            reloaded_list = pm.load()
            self.assertEqual(len(reloaded_list), 1)
            reloaded = reloaded_list[0]
            self.assertEqual(reloaded.config["oracle_managed_multislot_keys"], ["LLAMA_SERVER_PREFILL_SRTF"])

            # Reloaded -> direct spin_np=1 revokes ONLY Oracle SRTF=1; preserves user -ctxcp 0 & DUTY=0
            ed_r1 = PresetEditorDialog(
                I18n("zh"), preset=reloaded, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                ed_r1.spin_np.setValue(1)
                exp_r1 = ed_r1.export_config()
                self.assertEqual(exp_r1["extra_args"], ["--jinja", "-ctxcp", "0"])
                self.assertEqual(exp_r1["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", exp_r1["extra_env"])
                self.assertEqual(exp_r1["oracle_managed_multislot_keys"], [])
            finally:
                ed_r1.close()

            # Reloaded -> switch to balanced & Auto-Fit revokes ONLY Oracle SRTF=1; preserves user -ctxcp 0 & DUTY=0
            ed_r2 = PresetEditorDialog(
                I18n("zh"), preset=reloaded, models=[entry_f], devices=devs, host_ram_available_mib=64 * 1024
            )
            try:
                ed_r2._oracle_goal = "balanced"
                self.assertTrue(ed_r2.apply_auto_fit())
                exp_r2 = ed_r2.export_config()
                self.assertEqual(exp_r2["extra_args"], ["--jinja", "-ctxcp", "0"])
                self.assertEqual(exp_r2["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", exp_r2["extra_env"])
                self.assertEqual(exp_r2["oracle_managed_multislot_keys"], [])
            finally:
                ed_r2.close()


if __name__ == "__main__":
    unittest.main()
