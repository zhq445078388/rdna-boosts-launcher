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

        # Test cmoe round-trip + multi-slot latency extra_args (-ctxcp 0)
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
            extra_env={"MOE_CPU_MISS_POOL": "auto", "LLAMA_SERVER_PREFILL_DUTY": "0"},
        )
        plan_cm = derive_launch_plan(lc_cm, devs, info, host_ram_available_mib=96 * 1024)
        self.assertIn("-cmoe", plan_cm.argv)
        self.assertIn("--moe-cache-mib", plan_cm.argv)
        self.assertIn("-lme", plan_cm.argv)
        self.assertEqual(plan_cm.argv[plan_cm.argv.index("-t") + 1], "6")
        self.assertEqual(plan_cm.argv[plan_cm.argv.index("--lazy-mode") + 1], "on")
        self.assertIn("-ctxcp", plan_cm.argv)
        self.assertEqual(plan_cm.env.get("LLAMA_SERVER_PREFILL_DUTY"), "0")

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
                # Latency + 2 slots adds Oracle -ctxcp 0 & LLAMA_SERVER_PREFILL_DUTY=0; switching back to 1 slot revokes both while keeping --jinja
                ed._oracle_goal = "latency"
                ed.spin_np.setValue(2)
                self.assertTrue(ed.apply_auto_fit())
                exp_lat2 = ed.export_config()
                self.assertEqual(exp_lat2["extra_args"], ["--jinja", "-ctxcp", "0"])
                self.assertEqual(exp_lat2["extra_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
                self.assertEqual(exp_lat2["extra_env"].get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
                ed.spin_np.setValue(1)
                self.assertTrue(ed.apply_auto_fit())
                exp_lat1 = ed.export_config()
                self.assertEqual(exp_lat1["extra_args"], ["--jinja"])
                self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", exp_lat1["extra_env"])
                self.assertEqual(exp_lat1["extra_env"].get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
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


if __name__ == "__main__":
    unittest.main()
