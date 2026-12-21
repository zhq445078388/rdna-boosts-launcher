"""Headless offscreen tests for the native PySide6 desktop GUI."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    import PySide6  # noqa: F401
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QApplication

    HAS_PYSIDE6 = True
except ImportError:
    HAS_PYSIDE6 = False

from rdna_launcher.core.settings import LauncherSettings
from rdna_launcher.hardware.devices import HipDevice
from rdna_launcher.models.gguf import GgufInfo
from rdna_launcher.models.library import ModelEntry
from rdna_launcher.paths import LauncherPaths


def _make_sample_model(tmp_dir: Path) -> ModelEntry:
    model_path = tmp_dir / "Qwen3-235B-A22B-Q4_K_M.gguf"
    model_path.write_bytes(b"")
    mtp_path = tmp_dir / "mtp-qwen3.gguf"
    mtp_path.write_bytes(b"")
    info = GgufInfo(
        path=model_path,
        version=3,
        tensor_count=0,
        architecture="qwen3moe",
        name="Qwen3-235B-A22B",
        quant_label="Q4_K_M",
        block_count=94,
        context_length=131072,
        embedding_length=4096,
        head_count=64,
        head_count_kv=4,
        expert_count=128,
        expert_used_count=8,
        is_moe=True,
        nextn_predict_layers=1,
        total_size_bytes=52 * 1024 * 1024 * 1024,
    )
    return ModelEntry(
        model_id="qwen3-235b-a22b-q4km",
        display_name="Qwen3-235B-A22B",
        primary_path=str(model_path),
        directory=str(tmp_dir),
        shards=[str(model_path)],
        shard_count=1,
        complete=True,
        missing_indices=[],
        total_size_bytes=52 * 1024 * 1024 * 1024,
        info=info,
        mtp_draft_path=str(mtp_path),
        recommended_preset="single_gpu_spill",
        tags=["moe", "mtp"],
    )


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed in this Python interpreter")
class TestNativeGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _make_window(self, tmp: Path):
        from rdna_launcher.gui.main_window import MainWindow

        paths = LauncherPaths(repo_root=SRC_ROOT.parent, data_dir=tmp / "data")
        settings = LauncherSettings(language="zh", theme="dark", minimize_to_tray=True)
        win = MainWindow(paths, settings, enable_background_services=False)
        return win, paths

    def test_icons_multires_all_statuses(self) -> None:
        from rdna_launcher.gui.icon import create_app_icon

        for status in ("idle", "running", "building", "error"):
            ic = create_app_icon(status)  # type: ignore[arg-type]
            self.assertFalse(ic.isNull())
            pm = ic.pixmap(32, 32)
            self.assertEqual(pm.width(), 32)
            self.assertEqual(pm.height(), 32)

    def test_pages_i18n_and_theme_switching(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            win, _ = self._make_window(Path(td))
            try:
                for idx in range(5):
                    win.set_page(idx)
                    self.assertEqual(win.stack.currentIndex(), idx)

                win.toggle_language()
                self.assertEqual(win.i18n.language, "en")
                self.assertEqual(win.nav_buttons[0].text(), "Run Console")

                win.toggle_language()
                self.assertEqual(win.i18n.language, "zh")
                self.assertEqual(win.nav_buttons[0].text(), "运行控制台")

                win.toggle_theme()
                self.assertEqual(win.settings.theme, "light")
                self.assertIn("#F4F6F9", win.styleSheet())

                win.toggle_theme()
                self.assertEqual(win.settings.theme, "dark")
                self.assertIn("#12151A", win.styleSheet())
            finally:
                win.quit_application()

    def test_derive_cli_preview_cmoe_lme_heatmap_mtp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, paths = self._make_window(tmp)
            try:
                devices = [
                    HipDevice(id="ROCm0", index=0, name="Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=31500),
                    HipDevice(id="ROCm1", index=1, name="Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=31500),
                ]
                model = _make_sample_model(tmp)
                win.view_run.set_devices(devices)
                win.view_run.set_models([model])
                win.view_run.set_host_ram_available_mib(98304)

                # Configure Dynamic -cmoe, manual -lme 16 GiB, Heatmap on + dir, MTP adaptive inside PresetEditorDialog
                win.view_run.set_devices(devices)
                win.view_run.set_models([model])
                win.view_run.set_host_ram_available_mib(98304)
                dlg = win.view_run.create_editor_dialog(None)
                try:
                    dlg.combo_moe_mode.setCurrentIndex(dlg.combo_moe_mode.findData("cmoe"))
                    dlg.combo_lme_mode.setCurrentIndex(dlg.combo_lme_mode.findData("manual"))
                    dlg.spin_lme_gib.setValue(16)
                    dlg.combo_heatmap.setCurrentIndex(dlg.combo_heatmap.findData("on"))
                    hdir = str(paths.heatmaps_dir)
                    dlg.edit_heatmap_dir.setText(hdir)
                    dlg.chk_mtp.setChecked(True)
                    dlg.chk_mtp_adaptive.setChecked(True)
                    dlg.edit_mtp_path.setText(model.mtp_draft_path)

                    plan = dlg.current_plan
                    self.assertIsNotNone(plan)
                    assert plan is not None
                    self.assertIn("-cmoe", plan.argv)
                    self.assertIn("-lme", plan.argv)
                    lme_idx = plan.argv.index("-lme")
                    self.assertEqual(plan.argv[lme_idx + 1], "16")
                    self.assertEqual(plan.env.get("MOE_EXPERT_HEATMAP"), "1")
                    self.assertEqual(plan.env.get("MOE_EXPERT_HEATMAP_DIR"), hdir)
                    self.assertNotIn(os.sep, plan.env.get("MOE_EXPERT_HEATMAP", ""))
                    self.assertIn("draft-mtp-adaptive", plan.argv)

                    preview = dlg.txt_cmd.toPlainText()
                    self.assertIn("-cmoe", preview)
                    self.assertIn("-lme 16", preview)
                    self.assertIn("MOE_EXPERT_HEATMAP=1", preview)
                    self.assertIn(f"MOE_EXPERT_HEATMAP_DIR={hdir}", preview)
                finally:
                    dlg.close()
            finally:
                win.quit_application()

    def test_tray_menu_and_minimize_to_tray_close_event(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            win, _ = self._make_window(Path(td))
            try:
                tc = win.tray_controller
                texts = [a.text() for a in tc.menu.actions() if not a.isSeparator()]
                self.assertEqual(len(texts), 6)

                tc.set_status("running", "127.0.0.1:8080")
                self.assertFalse(tc.act_start.isEnabled())
                self.assertTrue(tc.act_stop.isEnabled())
                self.assertIn("127.0.0.1:8080", tc.tray.toolTip())

                tc.set_status("idle")
                self.assertTrue(tc.act_start.isEnabled())
                self.assertFalse(tc.act_stop.isEnabled())

                # Simulate closeEvent minimizing to tray when tray is visible
                win.show()
                tc.tray.isVisible = lambda: True  # type: ignore[method-assign]
                ev = QCloseEvent()
                win.closeEvent(ev)
                self.assertFalse(ev.isAccepted())
                self.assertFalse(win.isVisible())

                # Explicit quit accepts close event
                ev2 = QCloseEvent()
                win._explicit_quit = True
                win.closeEvent(ev2)
                self.assertTrue(ev2.isAccepted())
            finally:
                win.telemetry_poller.stop()

    def test_first_run_wizard_navigation(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.wizard import FirstRunWizard

        i18n = I18n("zh")
        wiz = FirstRunWizard(i18n, initial_language="zh", initial_theme="dark", probe_toolchain=False)
        try:
            self.assertEqual(wiz.stack.currentIndex(), 0)
            # Step 1 MUST default to Self-Build (not import bin/)
            self.assertTrue(wiz.radio_self_build.isChecked())
            self.assertFalse(wiz.radio_import.isChecked())
            self.assertEqual(wiz.selected_engine_mode, "self_build")
            self.assertFalse(wiz.import_panel.isVisible())

            # Step 1 auto-detect recommendation pre-checks mixed-arch GPUs (R9700 + RX 7800 XT)
            from rdna_launcher.hardware.gpu_detect import DetectedAmdGpu, recommend_build_targets

            rec = recommend_build_targets(
                [
                    DetectedAmdGpu(0, "AMD Radeon AI PRO R9700", 0x1002, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4"),
                    DetectedAmdGpu(1, "AMD Radeon RX 7800 XT", 0x1002, 0x747E, 0, 16 * 1024 ** 3, "gfx1101", "RDNA 3"),
                ],
                platform="win32",
            )
            wiz.apply_gpu_recommendation(rec, preselect=True)
            self.assertTrue(wiz.arch_checks["gfx1201"].isChecked())
            self.assertTrue(wiz.arch_checks["gfx1101"].isChecked())
            self.assertFalse(wiz.arch_checks["gfx1100"].isChecked())
            self.assertIn("gfx1201", wiz.lbl_gpu_detect_reason.text())
            self.assertIn("gfx1101", wiz.lbl_gpu_detect_reason.text())

            wiz._next_step()
            self.assertEqual(wiz.stack.currentIndex(), 1)
            # Step 2 MUST default to Download Model with Official vs Uncensored toggle + mandatory MTP/mmproj
            self.assertTrue(wiz.radio_download.isChecked())
            self.assertFalse(wiz.radio_external.isChecked())
            self.assertIn("Qwen4-35B-A3B", wiz.combo_family.currentText())
            self.assertFalse(hasattr(wiz, "chk_mtp"))
            self.assertFalse(hasattr(wiz, "chk_mmproj"))
            wiz.set_edition_kind("uncensored")
            self.assertIn("Heretic", wiz.combo_variant.currentText())
            self.assertIn("Qwen4-35B-A3B-Official", wiz.ext_guide.txt_tree.toPlainText())
            # Heretic has 2 MTP options -> dropdown MUST be visible with no skip option
            self.assertFalse(wiz.combo_mtp.isHidden())
            self.assertEqual(wiz.combo_mtp.count(), 2)
            spec = wiz._collect_download_spec()
            self.assertIsNotNone(spec)
            assert spec is not None
            self.assertEqual(spec["repo_id"], "synthetic0x/Qwen4-35B-A3B-Heretic-GGUF")
            filenames = {f["filename"] for f in spec["files"]}
            self.assertTrue(any(fn.startswith("mtp-") for fn in filenames))
            self.assertTrue(any(fn.startswith("mmproj-") for fn in filenames))

            wiz._next_step()
            self.assertEqual(wiz.stack.currentIndex(), 2)
            wiz._prev_step()
            self.assertEqual(wiz.stack.currentIndex(), 1)
        finally:
            wiz.close()

    def test_i18n_zh_en_key_parity(self) -> None:
        from rdna_launcher.gui.i18n import STRINGS

        zh_keys = set(STRINGS["zh"].keys())
        en_keys = set(STRINGS["en"].keys())
        self.assertEqual(zh_keys - en_keys, set(), "Keys present in zh but missing in en")
        self.assertEqual(en_keys - zh_keys, set(), "Keys present in en but missing in zh")

    def test_model_library_editions_queue_and_guide(self) -> None:
        from rdna_launcher.models.downloader import DownloadJobStatus

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, paths = self._make_window(tmp)
            try:
                vm = win.view_models
                # Default active tab is Download Models (Primary)
                self.assertEqual(vm.tabs.currentIndex(), 0)
                self.assertEqual(vm.current_family().name, "Qwen4-35B-A3B")
                self.assertEqual(vm.current_edition().repo_id, "ggml-org/Qwen4-35B-A3B-GGUF")

                vm.set_edition_kind("uncensored")
                self.assertEqual(vm.current_edition().repo_id, "synthetic0x/Qwen4-35B-A3B-Heretic-GGUF")
                self.assertGreaterEqual(vm.quant_table.rowCount(), 4)

                # Emit download spec check (mock start_job so unit test never touches network)
                from unittest import mock

                with mock.patch.object(win.download_mgr, "start_job") as mock_start:
                    captured = []
                    vm.download_requested.connect(lambda s: captured.append(s))
                    vm._emit_catalog_download()
                    self.assertEqual(len(captured), 1)
                    self.assertEqual(captured[0]["subdir_name"], "Qwen4-35B-A3B-Heretic")
                    self.assertEqual(mock_start.call_count, 1)

                    # Queue job updates
                    st = DownloadJobStatus(
                        job_id="j1",
                        label="Qwen4-35B-A3B-Heretic · Q4_K_M",
                        repo_id="synthetic0x/Qwen4-35B-A3B-Heretic-GGUF",
                        target_dir=paths.models_dir / "Qwen4-35B-A3B-Heretic",
                        state="downloading",
                        files_total=2,
                        files_done=0,
                        current_file="Qwen4-35B-A3B-Heretic-Q4_K_M.gguf",
                        bytes_downloaded=512 * 1024 * 1024,
                        bytes_total=1024 * 1024 * 1024,
                        speed_bps=50.0 * 1024 * 1024,
                        error="",
                        created_at="2026-01-01T00:00:00Z",
                    )
                    vm.upsert_download_job(st)
                    self.assertFalse(vm.lbl_queue_empty.isVisible())
                    self.assertIn("j1", vm._job_widgets)

                    # Tab 2 shows external directory guide + default models_dir note
                    vm.tabs.setCurrentIndex(1)
                    self.assertIn("Qwen4-35B-A3B-Official", vm.ext_guide.txt_tree.toPlainText())
                    self.assertIn(str(paths.models_dir), vm.lbl_ext_default_note.text())

                    # Build Center prioritizes Self-Build banner over secondary import button
                    vb = win.view_builder
                    self.assertTrue(vb.badge_primary_build.text())
                    self.assertTrue(vb.lbl_c_imp.text())

                    # Mandatory bundled MTP & mmproj: NO skip checkbox, dropdown when multiple MTPs exist
                    self.assertFalse(hasattr(vm, "chk_mtp"))
                    self.assertFalse(hasattr(vm, "chk_mmproj"))
                    vm.tabs.setCurrentIndex(0)
                    vm.set_edition_kind("uncensored")
                    vm.quant_table.selectRow(2)
                    selected_quant_before = vm._selected_quant().quant
                    self.assertEqual(vm.combo_mtp.count(), 2)
                    vm.combo_mtp.setCurrentIndex(1)
                    mtp_choice_before = vm.combo_mtp.currentData().file.filename
                    win.i18n.set_language("en")
                    self.assertEqual(vm._selected_quant().quant, selected_quant_before)
                    self.assertEqual(vm.combo_mtp.currentData().file.filename, mtp_choice_before)

                    # Custom HF repo ALWAYS bundles mmproj & MTP automatically
                    from rdna_launcher.models.catalog import parse_hf_tree_edition

                    custom_ed = parse_hf_tree_edition(
                        "someone/Demo-GGUF",
                        [
                            {"type": "file", "path": "Demo-Q4_K_M.gguf", "size": 2000},
                            {"type": "file", "path": "mtp-Demo-Q8_0.gguf", "size": 300},
                            {"type": "file", "path": "mtp-Demo-Q4_0.gguf", "size": 200},
                            {"type": "file", "path": "mmproj-Demo-BF16.gguf", "size": 400},
                        ],
                    )
                    vm._custom_edition = custom_ed
                    vm.combo_custom_quant.clear()
                    for q in custom_ed.quants:
                        vm.combo_custom_quant.addItem(q.label, q)
                    vm._populate_custom_attachments(custom_ed)
                    self.assertEqual(vm.combo_custom_mtp.count(), 2)
                    captured.clear()
                    vm._emit_custom_download()
                    self.assertEqual(len(captured), 1)
                    self.assertEqual(
                        {f["filename"] for f in captured[0]["files"]},
                        {"Demo-Q4_K_M.gguf", "mtp-Demo-Q8_0.gguf", "mmproj-Demo-BF16.gguf"},
                    )
                    vm.combo_custom_mtp.setCurrentIndex(0)
                    win.i18n.set_language("zh")
                    captured.clear()
                    vm._emit_custom_download()
                    self.assertEqual(
                        {f["filename"] for f in captured[0]["files"]},
                        {"Demo-Q4_K_M.gguf", "mtp-Demo-Q4_0.gguf", "mmproj-Demo-BF16.gguf"},
                    )

                    # P2-3: MainWindow.start_model_download rejects path traversal subdir_name
                    before_calls = mock_start.call_count
                    with mock.patch("PySide6.QtWidgets.QMessageBox.critical") as mock_crit:
                        win.start_model_download({
                            "subdir_name": "../escape",
                            "repo_id": "org/evil",
                            "files": [{"url": "http://127.0.0.1:9/x.gguf", "filename": "x.gguf", "expected_bytes": 10}],
                        })
                        self.assertTrue(mock_crit.called)
                        self.assertEqual(mock_start.call_count, before_calls)
            finally:
                win.quit_application()

    def test_wizard_default_mirror_matches_settings(self) -> None:
        # P2-5 regression test
        from rdna_launcher.core.settings import LauncherSettings
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.wizard import FirstRunWizard
        from rdna_launcher.models.catalog import DEFAULT_HF_MIRROR

        wiz = FirstRunWizard(I18n("zh"), probe_toolchain=False)
        try:
            self.assertEqual(wiz.selected_mirror, DEFAULT_HF_MIRROR)
            self.assertEqual(wiz.selected_mirror, LauncherSettings().download_mirror)
        finally:
            wiz.close()

    def test_wip_patches_dict_contract_preserve_and_remove_local(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QListWidgetItem

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, _ = self._make_window(tmp)
            try:
                vb = win.view_builder
                p1 = tmp / "wip" / "0001-a.patch"
                p2 = tmp / "wip" / "sub" / "0002-b.patch"
                p1.parent.mkdir(parents=True, exist_ok=True)
                p2.parent.mkdir(parents=True, exist_ok=True)
                p1.write_text("diff\n", encoding="utf-8")
                p2.write_text("diff\n", encoding="utf-8")
                entries = [
                    {"name": "0001-a.patch", "rel_path": "0001-a.patch", "path": str(p1), "size_bytes": 5, "is_series": False},
                    {"name": "0002-b.patch", "rel_path": "sub/0002-b.patch", "path": str(p2), "size_bytes": 5, "is_series": False},
                ]
                vb.set_wip_patches(entries)
                self.assertEqual(vb.patch_list.item(0).text(), "0001-a.patch")
                self.assertEqual(vb.patch_list.item(1).text(), "sub/0002-b.patch")
                self.assertNotIn("{", vb.patch_list.item(0).text())
                vb.patch_list.item(0).setCheckState(Qt.CheckState.Checked)
                self.assertEqual(vb._checked_extra_patches(), [str(p1)])

                # Refresh preserves checked state
                vb.set_wip_patches(entries)
                self.assertEqual(vb.patch_list.item(0).checkState(), Qt.CheckState.Checked)
                self.assertEqual(vb._checked_extra_patches(), [str(p1)])

                # Local patch add & remove
                local_p = str(tmp / "custom.patch")
                vb._local_patches.append(local_p)
                local_it = QListWidgetItem(Path(local_p).name)
                local_it.setData(Qt.ItemDataRole.UserRole, local_p)
                local_it.setData(Qt.ItemDataRole.UserRole + 1, "local")
                local_it.setFlags(local_it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                local_it.setCheckState(Qt.CheckState.Checked)
                vb.patch_list.addItem(local_it)
                vb.patch_list.setCurrentRow(vb.patch_list.count() - 1)
                vb._remove_selected_patch()
                self.assertNotIn(local_p, vb._local_patches)
                self.assertEqual(vb._checked_extra_patches(), [str(p1)])
                # Default hip_no_vmm aligns with BuildOptions.hip_no_vmm=True
                self.assertTrue(vb.chk_novmm.isChecked())
            finally:
                win.quit_application()

    def test_run_config_export_apply_roundtrip_and_malformed_resilience(self) -> None:
        from rdna_launcher.core.presets import LauncherPreset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, _ = self._make_window(tmp)
            try:
                win.settings.last_run_config = {"preferred_rocm_python": r"C:\rocm\python.exe"}
                devices = [
                    HipDevice(id="ROCm0", index=0, name="R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=31000),
                    HipDevice(id="ROCm1", index=1, name="R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=31000),
                ]
                model = _make_sample_model(tmp)
                vr = win.view_run
                vr.set_devices(devices)
                vr.set_models([model])

                # Editor dialog roundtrip + malformed resilience
                dlg = vr.create_editor_dialog(None)
                try:
                    dlg.combo_moe_mode.setCurrentIndex(dlg.combo_moe_mode.findData("cmoe"))
                    dlg.combo_lme_mode.setCurrentIndex(dlg.combo_lme_mode.findData("manual"))
                    dlg.spin_lme_gib.setValue(24)
                    dlg.combo_heatmap.setCurrentIndex(dlg.combo_heatmap.findData("load"))
                    dlg.combo_seed.setCurrentIndex(dlg.combo_seed.findData("lazy"))
                    dlg.spin_ctx.setValue(65536)
                    dlg.spin_port.setValue(8099)
                    dlg._device_checks[0].setChecked(False)
                    dlg._device_checks[1].setChecked(True)
                    dlg.set_devices(devices)
                    self.assertFalse(dlg._device_checks[0].isChecked())
                    self.assertTrue(dlg._device_checks[1].isChecked())
                    exported_cfg = dlg.export_config()
                finally:
                    dlg.close()

                p1 = LauncherPreset(id="p1", name="Preset A", config=exported_cfg)
                p2 = LauncherPreset(
                    id="p2",
                    name="Preset B",
                    config={
                        **exported_cfg,
                        "unknown_legacy_key": 123,
                        "port": 999999,
                        "kv_quant": "bogus_quant",
                        "lme_gib": "not-an-int",
                    },
                )
                vr.set_presets([p1, p2])
                self.assertEqual(len(vr._row_widgets), 2)
                self.assertIn("Q4_K_M", vr._row_widgets["p1"].lbl_model.text())
                self.assertIn("GPU 1", vr._row_widgets["p1"].lbl_gpus.text())
                self.assertIn("64K", vr._row_widgets["p1"].lbl_ctx.text())

                # Running preset locks its Edit button and keeps other preset editable
                vr.set_active_preset_id("p1")
                vr.set_server_state("running")
                self.assertFalse(vr._row_widgets["p1"].btn_edit.isEnabled())
                self.assertTrue(vr._row_widgets["p2"].btn_edit.isEnabled())

                # Switching from A -> B: cancel keeps A, confirm emits switch_requested
                switched: list[str] = []
                vr.switch_requested.connect(lambda pid, _plan: switched.append(pid))
                self.assertFalse(vr.request_start_or_stop("p2", confirm_fn=lambda _cur, _tgt: False))
                self.assertEqual(switched, [])
                self.assertTrue(vr.request_start_or_stop("p2", confirm_fn=lambda _cur, _tgt: True))
                self.assertEqual(switched, ["p2"])

                win._persist_run_config_now()
                self.assertEqual(win.settings.last_run_config.get("preferred_rocm_python"), r"C:\rocm\python.exe")

                dlg2 = vr.create_editor_dialog(p2)
                try:
                    self.assertEqual(dlg2.combo_moe_mode.currentData(), "cmoe")
                    self.assertEqual(dlg2.combo_lme_mode.currentData(), "manual")
                    self.assertEqual(dlg2.combo_heatmap.currentData(), "load")
                    self.assertEqual(dlg2.combo_seed.currentData(), "lazy")
                    self.assertEqual(dlg2.spin_ctx.value(), 65536)
                    self.assertEqual(dlg2.spin_port.value(), 65535)
                    self.assertFalse(dlg2._device_checks[0].isChecked())
                    self.assertTrue(dlg2._device_checks[1].isChecked())
                finally:
                    dlg2.close()
            finally:
                win.quit_application()

    def test_geometry_zero_clipping_1440x900_and_1100x720_zh_and_en(self) -> None:
        from PySide6.QtWidgets import QSplitter

        with tempfile.TemporaryDirectory() as td:
            win, _ = self._make_window(Path(td))
            try:
                win.show()
                for w, h in ((1440, 900), (1100, 720)):
                    win.resize(w, h)
                    for lang in ("zh", "en"):
                        win.i18n.set_language(lang)
                        for page_idx in range(5):
                            win.set_page(page_idx)
                            tab_indices = (0, 1) if page_idx == 1 else (None,)
                            for ti in tab_indices:
                                if ti is not None:
                                    win.view_models.tabs.setCurrentIndex(ti)
                                for _ in range(3):
                                    self.app.processEvents()
                                for sp in win.stack.widget(page_idx).findChildren(QSplitter):
                                    for i in range(sp.count()):
                                        child = sp.widget(i)
                                        right_edge = child.geometry().x() + child.geometry().width()
                                        self.assertLessEqual(
                                            right_edge,
                                            sp.width() + 1,
                                            f"Clipped child in QSplitter on page {page_idx} ({w}x{h}, {lang}): "
                                            f"{child.geometry()} vs splitter {sp.width()}x{sp.height()}",
                                        )
                self.assertLessEqual(win.mini_bar_ded.height(), 12)
                self.assertLessEqual(win.mini_bar_shared.height(), 12)
            finally:
                win.quit_application()

    def test_round2_regressions_state_sync_editor_fidelity_and_ui_nits(self) -> None:
        from unittest import mock

        from rdna_launcher.core.presets import LauncherPreset
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.wizard import FirstRunWizard
        from rdna_launcher.hardware.gpu_detect import DetectedAmdGpu, recommend_build_targets
        from rdna_launcher.models.catalog import parse_hf_tree_edition

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, _ = self._make_window(tmp)
            try:
                model = _make_sample_model(tmp)
                vr = win.view_run
                vr.set_models([model])

                # P2-1: unnormalized preset missing "port" must not crash api_url()
                raw_p = LauncherPreset(id="raw1", name="Raw", config={"model_path": str(model.primary_path)})
                raw_p.config.pop("port", None)
                vr.set_presets([raw_p])
                self.assertEqual(vr.api_url(), "http://127.0.0.1:8080/v1")

                # P1-1: stopping guard, failed start does not commit _active_preset_id, tray start commits it on success
                vr.set_server_state("stopping")
                self.assertFalse(vr.request_start_or_stop("raw1"))
                vr.set_server_state("stopped")
                with mock.patch("rdna_launcher.gui.main_window.QMessageBox.warning"):
                    vr.request_start_or_stop("raw1")
                self.assertEqual(vr.active_preset_id, "")
                # Simulate successful start from tray
                snap = mock.Mock(bin_dir=str(tmp))
                fake_exe = tmp / "llama-server.exe"
                fake_exe.write_bytes(b"")
                with (
                    mock.patch.object(win.snapshots_mgr, "get_active_snapshot", return_value=snap),
                    mock.patch.object(win.server_mgr, "start") as mock_srv_start,
                ):
                    win._tray_start_server()
                    self.assertEqual(mock_srv_start.call_count, 1)
                    self.assertEqual(vr.active_preset_id, "raw1")

                # P2-2: auto_generate_presets blocks while busy and confirms before replacing existing presets
                vr.set_server_state("running")
                self.assertEqual(vr.auto_generate_presets(confirm_fn=lambda _n: True), [])
                vr.set_server_state("stopped")
                self.assertEqual(vr.auto_generate_presets(confirm_fn=lambda _n: False), [])
                self.assertEqual(len(vr.presets), 1)
                self.assertEqual(vr.presets[0].id, "raw1")
                self.assertTrue(len(vr.auto_generate_presets(confirm_fn=lambda _n: True)) >= 1)

                # P1-2: PresetEditorDialog preserves auto_mtp=True w/ use_mtp=False & custom draft,
                # unmatched model_path, and saved custom mmproj_path
                custom_mm = str(tmp / "custom-mmproj.gguf")
                custom_mtp = str(tmp / "custom-mtp.gguf")
                unmatched = str(tmp / "missing-model.gguf")
                ed_preset = LauncherPreset(
                    id="fid1",
                    name="Fidelity",
                    config={
                        "model_path": str(model.primary_path),
                        "auto_mtp": True,
                        "use_mtp": False,
                        "mtp_draft_path": custom_mtp,
                        "use_mmproj": True,
                        "mmproj_path": custom_mm,
                    },
                )
                dlg = vr.create_editor_dialog(ed_preset)
                try:
                    out = dlg.export_config()
                    self.assertFalse(out["use_mtp"])
                    self.assertTrue(out["auto_mtp"])
                    self.assertEqual(out["mtp_draft_path"], custom_mtp)
                    self.assertTrue(out["use_mmproj"])
                    self.assertEqual(out["mmproj_path"], custom_mm)
                finally:
                    dlg.close()

                missing_preset = LauncherPreset(id="miss1", name="Missing", config={"model_path": unmatched})
                dlg_miss = vr.create_editor_dialog(missing_preset)
                try:
                    self.assertEqual(dlg_miss.export_config()["model_path"], unmatched)
                finally:
                    dlg_miss.close()

                # P2-3: Custom HF repo card shows live combined total download size
                vm = win.view_models
                custom_ed = parse_hf_tree_edition(
                    "someone/Demo-GGUF",
                    [
                        {"type": "file", "path": "Demo-Q4_K_M.gguf", "size": 2 * 1024 ** 3},
                        {"type": "file", "path": "mtp-Demo-Q8_0.gguf", "size": 1 * 1024 ** 3},
                        {"type": "file", "path": "mmproj-Demo-BF16.gguf", "size": 1 * 1024 ** 3},
                    ],
                )
                vm._custom_edition = custom_ed
                vm.combo_custom_quant.clear()
                for q in custom_ed.quants:
                    vm.combo_custom_quant.addItem(q.label, q)
                vm._populate_custom_attachments(custom_ed)
                self.assertFalse(vm.lbl_custom_dl_total.isHidden())
                self.assertIn("4.00 GiB", vm.lbl_custom_dl_total.text())

                # P2-4 & P2-5: Wizard retranslate updates mandatory attachment labels AND preserves gfx1150
                i18n = I18n("zh")
                wiz = FirstRunWizard(i18n, initial_language="zh", initial_theme="dark", probe_toolchain=False)
                try:
                    self.assertIn("必带", wiz.lbl_mtp_bundle.text())
                    i18n.set_language("en")
                    wiz._apply_texts()
                    self.assertIn("Required", wiz.lbl_mtp_bundle.text())
                    self.assertIn("Required", wiz.lbl_mmproj_bundle.text())

                    rec_1150 = recommend_build_targets(
                        [DetectedAmdGpu(0, "AMD Radeon 890M", 0x1002, 0x150E, 0, 512 * 1024 ** 2, "gfx1150", "RDNA 3.5")],
                        platform="win32",
                    )
                    wiz.apply_gpu_recommendation(rec_1150, preselect=True)
                    wiz._step = 2
                    with mock.patch.object(wiz, "accept"):
                        wiz._next_step()
                    self.assertEqual(wiz.selected_gpu_archs, ["gfx1150"])
                finally:
                    wiz.close()
            finally:
                win.quit_application()

    def test_build_runner_listener_detach_and_clean_shutdown(self) -> None:
        import time

        from rdna_launcher.builder.compiler import RdnaBuildRunner

        runner = RdnaBuildRunner()
        log_cb = lambda _s: None
        st_cb = lambda _s: None
        pr_cb = lambda _i, _t, _f, _m: None
        runner.add_log_listener(log_cb)
        runner.add_state_listener(st_cb)
        runner.add_progress_listener(pr_cb)
        runner.remove_log_listener(log_cb)
        runner.remove_state_listener(st_cb)
        runner.remove_progress_listener(pr_cb)
        self.assertEqual(runner._log_listeners, [])
        self.assertEqual(runner._state_listeners, [])
        self.assertEqual(runner._progress_listeners, [])

        with tempfile.TemporaryDirectory() as td:
            win, _ = self._make_window(Path(td))
            win.build_bridge.detach(win.build_runner)
            self.assertEqual(win.build_runner._log_listeners, [])
            # Start a short background task and verify closeEvent joins it cleanly
            task = win._run_async(lambda: (time.sleep(0.08), "ok")[1])
            win._explicit_quit = True
            ev = QCloseEvent()
            win.closeEvent(ev)
            self.assertTrue(ev.isAccepted())
            self.assertFalse(task.isRunning())
            self.assertEqual(win._tasks, [])


if __name__ == "__main__":
    unittest.main()
