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


def _write_clip_stub(path: Path) -> None:
    import struct

    key = b"general.architecture"
    val = b"clip"
    kv = struct.pack("<Q", len(key)) + key + struct.pack("<I", 8) + struct.pack("<Q", len(val)) + val
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + kv)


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
                self.assertEqual(len(texts), 7)
                self.assertFalse(tc.act_open_chat.isEnabled())

                tc.set_status("starting", "127.0.0.1:8080")
                self.assertFalse(tc.act_start.isEnabled())
                self.assertTrue(tc.act_stop.isEnabled())
                self.assertFalse(tc.act_open_chat.isEnabled())

                tc.set_status("running", "127.0.0.1:8080")
                self.assertFalse(tc.act_start.isEnabled())
                self.assertTrue(tc.act_stop.isEnabled())
                self.assertTrue(tc.act_open_chat.isEnabled())
                self.assertIn("127.0.0.1:8080", tc.tray.toolTip())

                tc.set_status("idle")
                self.assertTrue(tc.act_start.isEnabled())
                self.assertFalse(tc.act_stop.isEnabled())
                self.assertFalse(tc.act_open_chat.isEnabled())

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
            # Step 0 is Language & Appearance
            self.assertEqual(wiz.stack.currentIndex(), 0)
            self.assertEqual(wiz.combo_theme.itemText(0), "深色")
            self.assertEqual(wiz.combo_theme.itemText(1), "浅色")

            # Step 1 is Prepare Engine (zero-jargon One-Click Auto-Build, default checked)
            wiz._next_step()
            self.assertEqual(wiz.stack.currentIndex(), 1)
            self.assertTrue(wiz.radio_self_build.isChecked())
            self.assertFalse(wiz.radio_import.isChecked())
            self.assertEqual(wiz.selected_engine_mode, "self_build")
            self.assertTrue(wiz.chk_auto_start_build.isChecked())
            self.assertFalse(hasattr(wiz, "arch_checks"))
            self.assertTrue(wiz.box_import.isHidden())
            self.assertFalse(wiz.import_panel.isVisible())

            # Quiet toggle reveals optional local import box; toggling off restores self-build
            wiz.btn_toggle_import.setChecked(True)
            self.assertFalse(wiz.box_import.isHidden())
            self.assertTrue(wiz.radio_import.isChecked())
            wiz.btn_toggle_import.setChecked(False)
            self.assertTrue(wiz.box_import.isHidden())
            self.assertTrue(wiz.radio_self_build.isChecked())

            # Engine step auto-detect populates selected_gpu_archs silently while showing plain-language summary
            from rdna_launcher.hardware.gpu_detect import DetectedAmdGpu, recommend_build_targets

            rec = recommend_build_targets(
                [
                    DetectedAmdGpu(0, "AMD Radeon AI PRO R9700", 0x1002, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4"),
                    DetectedAmdGpu(1, "AMD Radeon RX 7800 XT", 0x1002, 0x747E, 0, 16 * 1024 ** 3, "gfx1101", "RDNA 3"),
                ],
                platform="win32",
            )
            wiz.apply_gpu_recommendation(rec, preselect=True)
            self.assertEqual(wiz.selected_gpu_archs, ["gfx1201", "gfx1101"])
            self.assertIn("R9700", wiz.lbl_gpu_summary.text())
            self.assertIn("7800 XT", wiz.lbl_gpu_summary.text())
            self.assertNotIn("gfx1201", wiz.lbl_gpu_summary.text())
            self.assertNotIn("gfx1101", wiz.lbl_gpu_summary.text())

            # Step 2 is Prepare Models
            wiz._next_step()
            self.assertEqual(wiz.stack.currentIndex(), 2)
            self.assertTrue(wiz.banner_existing_models.isHidden())
            self.assertTrue(wiz.chk_start_now.isChecked())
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

            wiz._prev_step()
            self.assertEqual(wiz.stack.currentIndex(), 1)
            wiz._prev_step()
            self.assertEqual(wiz.stack.currentIndex(), 0)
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

                    # Build Center prioritizes 1-click Hero card with Advanced panel collapsed by default
                    vb = win.view_builder
                    self.assertTrue(vb.badge_primary_build.text())
                    self.assertTrue(vb.btn_import_bin.text())
                    self.assertFalse(vb.btn_toggle_advanced.isChecked())
                    self.assertTrue(vb.advanced_panel.isHidden())
                    self.assertTrue(vb.txt_build_log.isHidden())
                    # Expanding Advanced reveals all expert controls (gfx*, CMake flags, patches, toolchain table)
                    vb.btn_toggle_advanced.setChecked(True)
                    self.assertFalse(vb.advanced_panel.isHidden())
                    self.assertIn("gfx1201", vb.arch_checks)
                    self.assertTrue(vb.chk_novmm.isChecked())
                    self.assertIsNotNone(vb.tc_table)
                    self.assertIsNotNone(vb.patch_list)
                    vb.btn_toggle_advanced.setChecked(False)
                    self.assertTrue(vb.advanced_panel.isHidden())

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
                            if page_idx == 2:
                                modes = (False, True)
                            else:
                                modes = (None,)
                            tab_indices = (0, 1) if page_idx == 1 else (None,)
                            for adv_mode in modes:
                                if adv_mode is not None:
                                    win.view_builder.btn_toggle_advanced.setChecked(adv_mode)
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
                            if page_idx == 2:
                                win.view_builder.btn_toggle_advanced.setChecked(False)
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
                _write_clip_stub(Path(custom_mm))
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
                    self.assertIn("附带", wiz.lbl_mtp_bundle.text())
                    i18n.set_language("en")
                    wiz._apply_texts()
                    self.assertIn("Includes", wiz.lbl_mtp_bundle.text())
                    self.assertIn("Includes", wiz.lbl_mmproj_bundle.text())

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

    def test_wizard_existing_models_and_builder_simple_defaults(self) -> None:
        from rdna_launcher.builder.toolchain import ToolStatus, ToolchainReport
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.wizard import FirstRunWizard
        from rdna_launcher.hardware.gpu_detect import DetectedAmdGpu, recommend_build_targets

        # Wizard Step 3 (index 2) detects already-present local models, hides download form, and does NOT queue download
        wiz = FirstRunWizard(I18n("zh"), existing_model_count=4, probe_toolchain=False)
        try:
            wiz._next_step()
            wiz._next_step()
            self.assertEqual(wiz.stack.currentIndex(), 2)
            self.assertFalse(wiz.banner_existing_models.isHidden())
            self.assertFalse(wiz.btn_toggle_step2_more.isHidden())
            self.assertTrue(wiz.step2_actions_container.isHidden())
            self.assertIn("4", wiz.lbl_existing_models.text())
            self.assertFalse(wiz.chk_start_now.isChecked())
            self.assertIsNone(wiz._collect_download_spec())
            wiz.btn_toggle_step2_more.setChecked(True)
            self.assertFalse(wiz.step2_actions_container.isHidden())
        finally:
            wiz.close()

        # Build Center plain-language status, missing callout, hero Cancel toggle & log auto-expand
        with tempfile.TemporaryDirectory() as td:
            win, _ = self._make_window(Path(td))
            try:
                vb = win.view_builder
                rec = recommend_build_targets(
                    [
                        DetectedAmdGpu(0, "AMD Radeon AI PRO R9700", 0x1002, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4"),
                        DetectedAmdGpu(1, "AMD Radeon AI PRO R9700", 0x1002, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4"),
                    ],
                    platform="win32",
                )
                vb.apply_gpu_recommendation(rec, preselect=True)
                self.assertIn("2×", vb.lbl_hero_gpu.text())
                self.assertIn("R9700", vb.lbl_hero_gpu.text())
                self.assertNotIn("gfx1201", vb.lbl_hero_gpu.text())

                tc_ready = ToolchainReport(ready=True, items=[ToolStatus("cmake", "ok", "cmake.exe", "3.30")])
                vb.set_toolchain(tc_ready)
                self.assertTrue(vb.callout_missing_env.isHidden())
                self.assertIn("就绪", vb.lbl_hero_env.text())

                tc_miss = ToolchainReport(
                    ready=False,
                    items=[
                        ToolStatus("cmake", "ok", "cmake.exe", "3.30"),
                        ToolStatus("mt.exe", "missing", None, None, fix_zh="安装 Windows 11 SDK"),
                        ToolStatus("rc.exe", "missing", None, None, fix_zh="安装 Windows 11 SDK"),
                    ],
                )
                vb.set_toolchain(tc_miss)
                self.assertFalse(vb.callout_missing_env.isHidden())
                self.assertIn("Windows SDK", vb.lbl_hero_env.text())
                # Deduplicated missing item appears once in callout
                self.assertEqual(vb.callout_missing_env.text().count("Windows SDK"), 1)

                # Hero button switches to Cancel & log drawer auto-expands during build / failure
                self.assertTrue(vb.txt_build_log.isHidden())
                vb.set_build_state("running")
                self.assertEqual(vb.btn_start_build.property("variant"), "danger")
                self.assertFalse(vb.txt_build_log.isHidden())
                vb.set_build_stage(2, 30.0)
                self.assertIn("2/4", vb.lbl_build_step.text())
                vb.set_build_state("idle")
                self.assertEqual(vb.btn_start_build.property("variant"), "primary")
            finally:
                win.quit_application()

    def test_round2_review_regressions(self) -> None:
        from unittest import mock

        from PySide6.QtGui import QFont, QFontDatabase
        from PySide6.QtWidgets import QScrollArea
        from rdna_launcher.gui.i18n import I18n, STRINGS
        from rdna_launcher.gui.wizard import FirstRunWizard
        from rdna_launcher.models.library import ModelEntry

        # Nit #1: ZH mixed-GPU wording uses 混合多卡 (not 混合双卡)
        self.assertIn("混合多卡", STRINGS["zh"]["wizard.step1.gpu_mixed"])

        # P1-1: Stage 3 "succeeded" while _build_packaging=True stays busy at Stage 4
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, paths = self._make_window(tmp)
            try:
                vb = win.view_builder
                vb.set_build_state("running")
                win._build_packaging = True
                win._on_build_state_changed("succeeded")
                self.assertTrue(win._building)
                self.assertEqual(vb.btn_start_build.property("variant"), "danger")
                self.assertIn("4/4", vb.lbl_build_step.text())
                self.assertEqual(vb.bar_build.value(), 92)
                # Once packaging finishes, state transitions cleanly
                win._build_packaging = False
                win._on_build_state_changed("succeeded")
                self.assertFalse(win._building)
                self.assertEqual(vb.btn_start_build.property("variant"), "primary")
                self.assertEqual(vb.bar_build.value(), 100)

                # Nit #2: public checked_extra_patches() method matches alias
                self.assertEqual(vb.checked_extra_patches(), vb._checked_extra_patches())

                # P2-2: Wizard opened before async rescan_models() still counts existing models
                fake_models = [
                    ModelEntry(
                        model_id="m1",
                        display_name="Demo",
                        primary_path=paths.models_dir / "Demo" / "Demo-Q4_K_M.gguf",
                        directory=paths.models_dir / "Demo",
                        shards=[paths.models_dir / "Demo" / "Demo-Q4_K_M.gguf"],
                        shard_count=1,
                        complete=True,
                        missing_indices=[],
                        total_size_bytes=1024,
                    ),
                ]
                win._cached_models = []
                with mock.patch.object(win.scanner, "scan", return_value=fake_models):
                    self.assertEqual(win._count_existing_models_sync(), 1)

                # Live update via set_existing_model_count respects user click
                wiz = FirstRunWizard(I18n("zh"), existing_model_count=0, probe_toolchain=False)
                try:
                    self.assertTrue(wiz.banner_existing_models.isHidden())
                    self.assertTrue(wiz.chk_start_now.isChecked())
                    wiz.set_existing_model_count(2)
                    self.assertFalse(wiz.banner_existing_models.isHidden())
                    self.assertIn("2", wiz.lbl_existing_models.text())
                    self.assertFalse(wiz.chk_start_now.isChecked())
                    wiz.chk_start_now.click()
                    self.assertTrue(wiz.chk_start_now.isChecked())
                    wiz.set_existing_model_count(3)
                    self.assertTrue(wiz.chk_start_now.isChecked())
                finally:
                    wiz.close()

                # P2-3: Zero horizontal overflow in BuildCenterView (collapsed & expanded) at 1100x720 zh/en
                for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"):
                    if Path(fp).exists():
                        QFontDatabase.addApplicationFont(fp)
                fams = QFontDatabase.families()
                if fams:
                    self.app.setFont(QFont("Microsoft YaHei UI" if "Microsoft YaHei UI" in fams else fams[0], 9))
                win.set_page(2)
                win.resize(1100, 720)
                win.show()
                sa = vb.findChild(QScrollArea)
                self.assertIsNotNone(sa)
                assert sa is not None
                for lang in ("zh", "en"):
                    win.i18n.set_language(lang)
                    for adv in (False, True):
                        vb.btn_toggle_advanced.setChecked(adv)
                        for _ in range(5):
                            self.app.processEvents()
                        sw = sa.widget()
                        assert sw is not None
                        self.assertLessEqual(
                            sw.width(),
                            sa.viewport().width() + 2,
                            f"Horizontal overflow in BuildCenterView ({lang}, adv={adv}): "
                            f"content={sw.width()} > viewport={sa.viewport().width()}",
                        )
                vb.btn_toggle_advanced.setChecked(False)
            finally:
                win.quit_application()

    def test_single_instance_wakes_existing_window_and_modal_backdrop(self) -> None:
        import subprocess
        import time

        from PySide6.QtCore import QTimer

        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.single_instance import SingleInstanceGuard
        from rdna_launcher.gui.wizard import FirstRunWizard

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            win, _ = self._make_window(data_dir)
            guard = SingleInstanceGuard(data_dir)
            other_guard = SingleInstanceGuard(data_dir / "other")
            woke: list[bool] = []
            try:
                self.assertTrue(guard.try_acquire_or_wake())
                self.assertTrue(guard.is_primary)
                # Different data_dir acquires independently
                self.assertTrue(other_guard.try_acquire_or_wake())

                guard.wake_requested.connect(lambda: (woke.append(True), win.bring_to_front()))
                # Simulate main window hidden in system tray
                win.hide()
                self.assertFalse(win.isVisible())

                # Launch a real second process trying to open the same data_dir
                probe_code = (
                    "import sys; from pathlib import Path; "
                    "from PySide6.QtWidgets import QApplication; "
                    "from rdna_launcher.gui.single_instance import SingleInstanceGuard; "
                    "app = QApplication([]); "
                    "g = SingleInstanceGuard(Path(sys.argv[1])); "
                    "sys.exit(0 if not g.try_acquire_or_wake(timeout_ms=1500) else 2)"
                )
                env = os.environ.copy()
                env["QT_QPA_PLATFORM"] = "offscreen"
                env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
                proc = subprocess.Popen(
                    [sys.executable, "-c", probe_code, str(data_dir)],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                deadline = time.monotonic() + 8.0
                while proc.poll() is None and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.02)
                for _ in range(10):
                    self.app.processEvents()
                    time.sleep(0.01)
                rc = proc.wait(timeout=5.0)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                self.assertEqual(rc, 0)
                self.assertEqual(woke, [True])
                self.assertTrue(win.isVisible())

                # Verify elevated modal dialog styling & backdrop overlay lifecycle
                wiz = FirstRunWizard(I18n("zh"), existing_model_count=3, probe_toolchain=False, parent=win)
                self.assertEqual(wiz.objectName(), "setupWizardDialog")
                self.assertEqual(wiz.header_frame.objectName(), "wizardHeader")
                self.assertEqual(wiz.footer_frame.objectName(), "wizardFooter")
                self.assertTrue(bool(wiz.lbl_modal_badge.text().strip()))
                backdrop_seen: list[bool] = []

                close_timer = QTimer(wiz)
                close_timer.setInterval(50)

                def _check_and_close() -> None:
                    if not wiz.isVisible():
                        return
                    backdrop_seen.append(win._modal_backdrop.isVisible())
                    close_timer.stop()
                    wiz.reject()

                close_timer.timeout.connect(_check_and_close)
                close_timer.start()
                win.exec_modal_dialog(wiz)
                self.assertEqual(backdrop_seen, [True])
                self.assertFalse(win._modal_backdrop.isVisible())
            finally:
                guard.release()
                other_guard.release()
                win.quit_application()

    def test_radio_qss_zero_default_presets_and_preset_wizard(self) -> None:
        from unittest import mock

        from PySide6.QtCore import QTimer

        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog
        from rdna_launcher.gui.theme import DARK_PALETTE, LIGHT_PALETTE, get_stylesheet
        from rdna_launcher.hardware.gpu_detect import DetectedAmdGpu

        # 1. Both dark and light QSS paint solid accent + crisp white dot via qradialgradient
        for name, pal in (("dark", DARK_PALETTE), ("light", LIGHT_PALETTE)):
            qss = get_stylesheet(name)
            self.assertIn("QDialog#presetWizardDialog", qss)
            self.assertIn("qradialgradient(", qss)
            self.assertIn("width: 16px;", qss)
            self.assertIn("height: 16px;", qss)
            self.assertIn("border-radius: 10px;", qss)
            self.assertIn("stop:0.0 #FFFFFF", qss)
            self.assertIn("stop:0.38 #FFFFFF", qss)
            self.assertIn(f"stop:0.44 {pal['accent']}", qss)
            self.assertIn("QCheckBox::indicator:checked", qss)
            self.assertIn(f"border: 2px solid {pal['accent']}", qss)

        # 2. Zero default presets on startup even after rescan_models() finds local complete models
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, _ = self._make_window(tmp)
            try:
                model = _make_sample_model(tmp)
                mm_path = tmp / "mmproj-sample.gguf"
                mm_path.write_bytes(b"")
                model.mmproj_path = str(mm_path)

                vr = win.view_run
                self.assertFalse(hasattr(vr, "btn_auto_gen"))
                # The onboarding checklist (step 3) replaces the duplicate empty-state card.
                self.assertTrue(vr.onboarding_card.isVisibleTo(vr))
                self.assertTrue(vr._onboarding_rows[2].btn_action.isVisibleTo(vr))
                self.assertEqual(len(vr.presets), 0)

                with mock.patch.object(win.scanner, "scan", return_value=[model]):
                    win.rescan_models()
                    for _ in range(10):
                        self.app.processEvents()
                # Still 0 presets after discovering local models!
                self.assertEqual(len(vr.presets), 0)
                # The onboarding checklist (step 3) replaces the duplicate empty-state card.
                self.assertTrue(vr.onboarding_card.isVisibleTo(vr))
                self.assertTrue(vr._onboarding_rows[2].btn_action.isVisibleTo(vr))

                # 3. Empty model list disables Next and shows clear guidance
                empty_wiz = PresetWizardDialog(
                    I18n("zh"),
                    models=[],
                    devices=[],
                    detected_gpus=[],
                    allow_dxgi_fallback=False,
                    parent=win,
                )
                self.assertTrue(empty_wiz.box_no_models.isVisibleTo(empty_wiz))
                self.assertFalse(empty_wiz.btn_next.isEnabled())
                empty_wiz.close()

                # 4. DXGI fallback & full 4-step walkthrough -> LauncherPreset + backdrop check
                dxgi_gpus = [
                    DetectedAmdGpu(
                        index=0,
                        name="AMD Radeon AI PRO R9700",
                        vendor_id=0x1002,
                        device_id=0x7551,
                        subsys_id=0,
                        vram_bytes=32 * 1024 ** 3,
                        gfx_arch="gfx1201",
                        family="RDNA 4",
                    ),
                    DetectedAmdGpu(
                        index=1,
                        name="AMD Radeon AI PRO R9700",
                        vendor_id=0x1002,
                        device_id=0x7551,
                        subsys_id=0,
                        vram_bytes=32 * 1024 ** 3,
                        gfx_arch="gfx1201",
                        family="RDNA 4",
                    ),
                ]
                wiz = PresetWizardDialog(
                    I18n("zh"),
                    models=[model],
                    devices=[],
                    detected_gpus=dxgi_gpus,
                    host_ram_available_mib=128 * 1024,
                    parent=win,
                )
                self.assertEqual(wiz.objectName(), "presetWizardDialog")
                self.assertEqual(wiz.header_frame.objectName(), "wizardHeader")
                self.assertEqual(wiz.footer_frame.objectName(), "wizardFooter")
                self.assertTrue(wiz.btn_next.isEnabled())
                self.assertIn("Qwen3-235B-A22B", wiz.edit_name.text())
                self.assertTrue(wiz.chk_mtp.isChecked())
                self.assertTrue(wiz.chk_mmproj.isChecked())
                self.assertTrue(wiz._using_dxgi_fallback)

                # Step 1 -> Step 2 (2 GPUs selected -> tensor/layer radio cards shown)
                wiz._next_step()
                self.assertEqual(wiz.current_step(), 1)
                self.assertTrue(wiz.card_sm_tensor.isVisibleTo(wiz))
                self.assertTrue(wiz.card_sm_layer.isVisibleTo(wiz))
                wiz.radio_sm_layer.setChecked(True)
                self.assertEqual(wiz._selected_split_mode(), "layer")
                # 52 GiB MoE fits in 64 GiB dual-GPU -> no notice; switch to 1 GPU -> notice shown
                self.assertFalse(wiz.box_moe_notice.isVisibleTo(wiz))
                wiz._gpu_checks[1][1].setChecked(False)
                self.assertTrue(wiz.card_single_gpu.isVisibleTo(wiz))
                self.assertEqual(wiz._selected_split_mode(), "none")
                self.assertTrue(wiz.box_moe_notice.isVisibleTo(wiz))
                # Re-enable 2nd GPU and pick tensor parallel
                wiz._gpu_checks[1][1].setChecked(True)
                wiz.radio_sm_tensor.setChecked(True)

                # Step 2 -> Step 3 (Context, KV Quant, Slots, MTP, mmproj)
                wiz._next_step()
                self.assertEqual(wiz.current_step(), 2)
                wiz._ctx_buttons[131072].click()
                self.assertEqual(wiz.spin_ctx.value(), 131072)
                idx_q4 = wiz.combo_kv.findData("k4v4")
                self.assertGreaterEqual(idx_q4, 0)
                wiz.combo_kv.setCurrentIndex(idx_q4)
                wiz._slot_buttons[2].click()
                self.assertEqual(wiz.spin_np.value(), 2)
                self.assertFalse(wiz.chk_kv_unified.isChecked())

                # Step 3 -> Step 4 (Summary, VRAM estimate, CLI preview, Finish)
                wiz._next_step()
                self.assertEqual(wiz.current_step(), 3)
                wiz.edit_name.setText("My Dual Tensor Preset")
                wiz.spin_port.setValue(8088)
                self.assertFalse(wiz.txt_cmd.isVisibleTo(wiz))
                wiz.btn_toggle_cmd.setChecked(True)
                self.assertTrue(wiz.txt_cmd.isVisibleTo(wiz))
                self.assertIn("-sm", wiz.txt_cmd.toPlainText())
                self.assertIn("tensor", wiz.txt_cmd.toPlainText())

                backdrop_seen: list[bool] = []
                close_timer = QTimer(wiz)
                close_timer.setInterval(40)

                def _accept_with_backdrop() -> None:
                    if not wiz.isVisible():
                        return
                    backdrop_seen.append(win._modal_backdrop.isVisible())
                    close_timer.stop()
                    wiz._next_step()

                close_timer.timeout.connect(_accept_with_backdrop)
                close_timer.start()
                win.show()
                rc = win.exec_modal_dialog(wiz)
                self.assertEqual(rc, PresetWizardDialog.DialogCode.Accepted)
                self.assertEqual(backdrop_seen, [True])
                self.assertFalse(win._modal_backdrop.isVisible())

                res = wiz.result_preset
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res.name, "My Dual Tensor Preset")
                self.assertEqual(res.config["model_path"], str(model.primary_path))
                self.assertEqual(res.config["selected_devices"], [0, 1])
                self.assertEqual(res.config["split_mode"], "tensor")
                self.assertEqual(res.config["context_size"], 131072)
                self.assertEqual(res.config["kv_quant"], "k4v4")
                self.assertEqual(res.config["n_parallel"], 2)
                self.assertFalse(res.config["kv_unified"])
                self.assertTrue(res.config["flash_attn"])
                self.assertTrue(res.config["use_mtp"])
                self.assertTrue(res.config["use_mmproj"])
                self.assertEqual(res.config["port"], 8088)
            finally:
                win.quit_application()

    def test_preset_wizard_round2_regressions(self) -> None:
        from unittest import mock

        from PySide6.QtWidgets import QCheckBox, QPushButton, QRadioButton, QScrollArea, QVBoxLayout, QWidget

        from rdna_launcher.derive.rdna_derive import derive_launch_plan
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog
        from rdna_launcher.gui.theme import DARK_PALETTE, LIGHT_PALETTE, get_stylesheet
        from rdna_launcher.hardware.devices import HipDevice
        from rdna_launcher.hardware.gpu_detect import DetectedAmdGpu

        # P2-5, P2-6, P2-7: :disabled styles, tone="info", non-circular fallback & pixel-distinct disabled checked
        for theme_name, pal in (("dark", DARK_PALETTE), ("light", LIGHT_PALETTE)):
            qss = get_stylesheet(theme_name)
            self.assertIn("QCheckBox::indicator:disabled", qss)
            self.assertIn("QCheckBox::indicator:checked:disabled", qss)
            self.assertIn("QRadioButton::indicator:disabled", qss)
            self.assertIn("QRadioButton::indicator:checked:disabled", qss)
            self.assertIn('QProgressBar[tone="info"]::chunk', qss)
            self.assertIn(pal["info"], qss)

            # Fallback CSS must not use circular qradialgradient for checkboxes
            with mock.patch("rdna_launcher.gui.theme._ensure_checkmark_icon_url", return_value=""):
                fb_qss = get_stylesheet(theme_name)
                cb_block = fb_qss.split("QCheckBox::indicator:checked {", 1)[1].split("}", 1)[0]
                self.assertNotIn("qradialgradient", cb_block)

            # Pixel comparison: enabled checked vs disabled checked for both checkbox & radio
            box = QWidget()
            box.setStyleSheet(qss)
            box.resize(260, 120)
            bl = QVBoxLayout(box)
            cb_en = QCheckBox("Enabled Check")
            cb_en.setChecked(True)
            cb_dis = QCheckBox("Disabled Check")
            cb_dis.setChecked(True)
            cb_dis.setEnabled(False)
            rb_en = QRadioButton("Enabled Radio")
            rb_en.setChecked(True)
            rb_dis = QRadioButton("Disabled Radio")
            rb_dis.setChecked(True)
            rb_dis.setEnabled(False)
            for w in (cb_en, cb_dis, rb_en, rb_dis):
                bl.addWidget(w)
            box.show()
            for _ in range(6):
                self.app.processEvents()
            img = box.grab().toImage()

            def _patch_rgb(w: QWidget) -> list[tuple[int, int, int]]:
                pt = w.mapTo(box, w.rect().topLeft())
                cx, cy = pt.x() + 10, pt.y() + w.height() // 2
                return [
                    img.pixelColor(cx + dx, cy + dy).getRgb()[:3]
                    for dy in range(-8, 9)
                    for dx in range(-8, 9)
                ]

            self.assertNotEqual(_patch_rgb(cb_en), _patch_rgb(cb_dis), f"checkbox disabled == enabled in {theme_name}")
            self.assertNotEqual(_patch_rgb(rb_en), _patch_rgb(rb_dis), f"radio disabled == enabled in {theme_name}")
            box.close()

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, _ = self._make_window(tmp)
            try:
                model_52g = _make_sample_model(tmp)
                # 120 GiB MoE model that exceeds 2x32 GiB
                p_120 = tmp / "Qwen3-Huge-120G-Q4_K_M.gguf"
                p_120.write_bytes(b"")
                info_120 = GgufInfo(
                    path=p_120,
                    version=3,
                    tensor_count=0,
                    architecture="qwen3moe",
                    name="Qwen3-Huge-120G",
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
                    total_size_bytes=120 * 1024 ** 3,
                )
                model_120g = ModelEntry(
                    model_id="qwen3-huge-120g",
                    display_name="Qwen3-Huge-120G",
                    primary_path=str(p_120),
                    directory=str(tmp),
                    shards=[str(p_120)],
                    shard_count=1,
                    complete=True,
                    missing_indices=[],
                    total_size_bytes=120 * 1024 ** 3,
                    info=info_120,
                    recommended_preset="dual_gpu_moe",
                    tags=["moe"],
                )
                devs_2 = [
                    HipDevice("ROCm0", 0, "AMD Radeon AI PRO R9700", "gfx1201", 32768, 32768),
                    HipDevice("ROCm1", 1, "AMD Radeon AI PRO R9700", "gfx1201", 32768, 32768),
                ]
                devs_4 = [
                    HipDevice(f"ROCm{i}", i, "AMD Radeon AI PRO R9700", "gfx1201", 32768, 32768)
                    for i in range(4)
                ]

                # P1-1: Zero vertical crushing across Steps 1-4 at default (900x740) and min (820x620) in zh & en, including 4 GPUs
                i18n = I18n("zh")
                wiz = PresetWizardDialog(
                    i18n,
                    models=[model_52g, model_120g],
                    devices=devs_4,
                    host_ram_available_mib=128 * 1024,
                    allow_dxgi_fallback=False,
                    parent=win,
                )
                wiz.setStyleSheet(get_stylesheet("dark"))
                wiz.show()
                for size in ((900, 740), (820, 620)):
                    wiz.resize(*size)
                    for lang in ("zh", "en"):
                        i18n.set_language(lang)
                        for step in range(4):
                            wiz.set_step(step)
                            for _ in range(6):
                                self.app.processEvents()
                            page = wiz.stack.widget(step)
                            if step in (1, 2, 3):
                                scrolls = page.findChildren(QScrollArea)
                                self.assertEqual(len(scrolls), 1, f"step {step} missing QScrollArea")
                                content = scrolls[0].widget()
                                assert content is not None
                                widgets = (
                                    content.findChildren(QPushButton)
                                    + content.findChildren(QCheckBox)
                                    + content.findChildren(QRadioButton)
                                )
                                for w in widgets:
                                    if not w.isVisibleTo(content):
                                        continue
                                    sh_h = w.sizeHint().height()
                                    self.assertGreaterEqual(
                                        w.height(),
                                        max(1, sh_h - 1),
                                        f"Crushed widget {w.text()!r} on step {step} ({size}, {lang}): "
                                        f"h={w.height()} < sizeHint={sh_h}",
                                    )
                wiz.close()

                # P2-3 & P2-8: live language_changed updates open wizard and formats "1 slot" (not "1 slots")
                i18n_live = I18n("zh")
                wiz_live = PresetWizardDialog(
                    i18n_live,
                    models=[model_52g],
                    devices=devs_2,
                    host_ram_available_mib=128 * 1024,
                    allow_dxgi_fallback=False,
                    parent=win,
                )
                i18n_live.set_language("en")
                self.assertEqual(wiz_live.windowTitle(), "Preset Creation Wizard")
                self.assertEqual(wiz_live._slot_buttons[1].text(), "1 chat")
                self.assertEqual(wiz_live._slot_buttons[2].text(), "2 chats")
                self.assertEqual(wiz_live._slot_buttons[4].text(), "4 chats")
                wiz_live.close()

                # P1-2: 52 GiB dual-GPU MoE fits in 64 GiB -> NO -cmoe, NO -lme; 120 GiB -> notice + -cmoe + -lme
                wiz_fit = PresetWizardDialog(
                    I18n("zh"),
                    models=[model_52g, model_120g],
                    devices=devs_2,
                    host_ram_available_mib=256 * 1024,
                    allow_dxgi_fallback=False,
                    parent=win,
                )
                wiz_fit.set_step(1)
                self.assertFalse(wiz_fit.box_moe_notice.isVisibleTo(wiz_fit))
                cfg_fit = wiz_fit.export_config()
                self.assertEqual(cfg_fit["preset"], "full_vram_fast")
                self.assertEqual(cfg_fit["moe_offload_mode"], "none")
                self.assertEqual(cfg_fit["lme_mode"], "off")
                plan_fit = derive_launch_plan(wiz_fit.build_config(), devs_2, model_52g.info, host_ram_available_mib=256 * 1024)
                self.assertNotIn("-cmoe", plan_fit.argv)
                self.assertNotIn("-lme", plan_fit.argv)

                # Switch to 120 GiB MoE -> exceeds 64 GiB -> notice visible + -cmoe + -lme auto
                wiz_fit.set_step(0)
                self.assertTrue(wiz_fit.select_model(1))
                wiz_fit.set_step(1)
                self.assertTrue(wiz_fit.box_moe_notice.isVisibleTo(wiz_fit))
                cfg_spill = wiz_fit.export_config()
                self.assertEqual(cfg_spill["preset"], "dual_gpu_moe")
                self.assertEqual(cfg_spill["moe_offload_mode"], "cmoe")
                self.assertEqual(cfg_spill["lme_mode"], "auto")
                plan_spill = derive_launch_plan(wiz_fit.build_config(), devs_2, model_120g.info, host_ram_available_mib=256 * 1024)
                self.assertIn("-cmoe", plan_spill.argv)
                self.assertIn("-lme", plan_spill.argv)
                wiz_fit.close()

                # P2-4: set_detected_gpus() refreshes Step 4 summary when on Step 4
                wiz_dxgi = PresetWizardDialog(
                    I18n("zh"),
                    models=[model_52g],
                    devices=[],
                    detected_gpus=[],
                    host_ram_available_mib=128 * 1024,
                    allow_dxgi_fallback=False,
                    parent=win,
                )
                wiz_dxgi.set_step(3)
                before_gpu = wiz_dxgi.lbl_sum_gpus_val.text()
                wiz_dxgi.set_detected_gpus([
                    DetectedAmdGpu(0, "AMD Radeon AI PRO R9700", 0x1002, 0x7551, 0, 32 * 1024 ** 3, "gfx1201", "RDNA 4"),
                ])
                after_gpu = wiz_dxgi.lbl_sum_gpus_val.text()
                self.assertNotEqual(before_gpu, after_gpu)
                self.assertIn("R9700", after_gpu)
                wiz_dxgi.close()

                # P2-8: RunConsoleView.create_preset_wizard_dialog() avoids sync detect_amd_gpus()
                with mock.patch("rdna_launcher.gui.preset_wizard.detect_amd_gpus") as mock_det:
                    dlg = win.view_run.create_preset_wizard_dialog()
                    mock_det.assert_not_called()
                    dlg.close()
            finally:
                win.quit_application()

    def test_ux_budget_hierarchy_yarn_slots_kvu_and_editor(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog
        from rdna_launcher.gui.theme import DARK_PALETTE, get_stylesheet
        from rdna_launcher.hardware.devices import HipDevice
        from rdna_launcher.models.gguf import GgufInfo
        from rdna_launcher.models.library import ModelEntry

        def _mk_entry(
            fam: str,
            quant: str,
            ed: str,
            native_ctx: int,
            gpu_gib: float,
            ple_gib: float,
            moe: bool,
        ) -> ModelEntry:
            dense_gib = 3.5 if moe else gpu_gib
            exp_gib = max(0.0, gpu_gib - dense_gib) if moe else 0.0
            p = Path(f"/models/{fam}-{ed}/{fam}-{quant}.gguf")
            return ModelEntry(
                model_id=f"{fam}-{quant}-{ed}",
                display_name=fam,
                family_name=fam,
                edition=ed,
                quant_label=quant,
                primary_path=p,
                directory=p.parent,
                shards=[p],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=int((gpu_gib + ple_gib) * 1024 ** 3),
                info=GgufInfo(
                    path=p,
                    architecture="qwen4exp" if moe else "qwen35",
                    quant_label=quant,
                    block_count=48 if moe else 65,
                    full_attention_interval=4,
                    kv_layer_count=12 if moe else 16,
                    context_length=native_ctx,
                    embedding_length=2560,
                    head_count=24,
                    head_count_kv=2,
                    key_length=256,
                    value_length=256,
                    is_moe=moe,
                    ssm_inner_size=6144,
                    ssm_state_size=128,
                    ssm_conv_kernel=4,
                    compress_ratios=[4 if (i + 1) % 4 == 0 else 0 for i in range(48 if moe else 65)] if moe else [],
                    indexer_top_k=2048 if moe else 0,
                    dense_and_emb_bytes=int(dense_gib * 1024 ** 3),
                    expert_bytes=int(exp_gib * 1024 ** 3),
                    ple_bytes=int(ple_gib * 1024 ** 3),
                    total_size_bytes=int((gpu_gib + ple_gib) * 1024 ** 3),
                ),
            )

        models = [
            _mk_entry("Qwen4-35B-A3B", "Q4_K_M", "official", 1048576, 19.90, 10.73, True),
            _mk_entry("Qwen4-35B-A3B", "Q4_K_M", "uncensored", 1048576, 20.41, 13.11, True),
            _mk_entry("Qwen3.8-Flash-Next", "GSQ-RCO-IQ3_S", "official", 262144, 51.04, 26.82, True),
        ]
        devs = [
            HipDevice("ROCm0", 0, "AMD Radeon AI PRO R9700", "gfx1201", 32768, 32768),
            HipDevice("ROCm1", 1, "AMD Radeon AI PRO R9700", "gfx1201", 32768, 32768),
        ]
        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(get_stylesheet(DARK_PALETTE))

        for lang in ("zh", "en"):
            i18n = I18n(lang)
            wiz = PresetWizardDialog(
                i18n,
                models=models,
                devices=devs,
                host_ram_available_mib=128 * 1024,
                allow_dxgi_fallback=False,
            )
            try:
                # Step 1: 3-level hierarchy
                self.assertEqual(list(wiz._family_buttons.keys()), ["Qwen4-35B-A3B", "Qwen3.8-Flash-Next"])
                self.assertTrue(wiz.radio_edition_official.isEnabled())
                self.assertTrue(wiz.radio_edition_uncensored.isEnabled())
                self.assertTrue(wiz.lbl_selected_model_ple.isVisibleTo(wiz))

                # Switch to native 1M model -> 1M button has NO extension badge
                wiz.set_step(2)
                btn_1m = wiz._ctx_buttons[1048576]
                self.assertEqual(btn_1m.text(), "1M")
                btn_1m.click()
                self.assertFalse(wiz.box_yarn_notice.isVisibleTo(wiz))

                # Switch to Flash-Next (native 256K, 51.04 GiB GPU + 26.82 GiB PLE; 82% VRAM -> KV paging auto-checked!)
                wiz.set_step(0)
                wiz._family_buttons["Qwen3.8-Flash-Next"].setChecked(True)
                self.assertFalse(wiz.radio_edition_uncensored.isEnabled())
                self.assertTrue(wiz.chk_kv_pool.isChecked())
                # With auto-checked KV paging, 51.04 + ~0.2 GiB hot pool <= 62 GiB usable -> fits without MoE spill!
                wiz.set_step(1)
                self.assertFalse(wiz.box_moe_notice.isVisibleTo(wiz))
                # Uncheck KV paging manually -> 51.04 + 1M KV (~12.75) > 62 GiB usable -> notice ON
                wiz.set_step(2)
                wiz.chk_kv_pool.setChecked(False)
                wiz.set_step(1)
                self.assertTrue(wiz.box_moe_notice.isVisibleTo(wiz))
                # At 256K (k8v8), GPU weights (51.04) + 256K KV (~3.19) <= 62 GiB usable -> fits!
                wiz.set_step(2)
                wiz._ctx_buttons[262144].click()
                wiz.set_step(1)
                self.assertFalse(wiz.box_moe_notice.isVisibleTo(wiz))
                # Restore 1M for YaRN extension assertion below
                wiz.set_step(2)
                wiz._ctx_buttons[1048576].click()

                # Step 3: 1M shows extension 4x badge, 4 plain KV labels, 16 slots, chk_kv_unified default False
                wiz.set_step(2)
                if lang == "zh":
                    self.assertIn("扩展4倍", wiz._ctx_buttons[1048576].text())
                else:
                    self.assertIn("4x ext", wiz._ctx_buttons[1048576].text())
                self.assertTrue(wiz.box_yarn_notice.isVisibleTo(wiz))

                kv_texts = [wiz.combo_kv.itemText(i) for i in range(wiz.combo_kv.count())]
                self.assertEqual(len(kv_texts), 4)
                self.assertIn("fp16", kv_texts[0])
                self.assertIn("k8v8", kv_texts[1])
                self.assertIn("k8v4", kv_texts[2])
                self.assertIn("k4v4", kv_texts[3])

                self.assertEqual(set(wiz._slot_buttons.keys()), {1, 2, 4, 8, 16})
                self.assertFalse(wiz.chk_kv_unified.isChecked())
                self.assertFalse(wiz.chk_kv_unified.isEnabled())

                wiz._slot_buttons[16].click()
                self.assertEqual(wiz.spin_np.value(), 16)
                self.assertTrue(wiz.chk_kv_unified.isEnabled())
                self.assertFalse(wiz.chk_kv_unified.isChecked())
                wiz.set_step(3)
                self.assertNotIn("-kvu", wiz.txt_cmd.toPlainText())
                self.assertIn("--rope-scaling", wiz.txt_cmd.toPlainText())
                self.assertTrue(wiz.lbl_b_ple_note.isVisibleTo(wiz))

                # Check '复用一个槽位' -> emits -kvu & -c 1048576
                wiz.set_step(2)
                wiz.chk_kv_unified.setChecked(True)
                # Multi-GPU MoE defaults to layer split -> KV host paging checkbox is enabled by default
                wiz.set_step(1)
                self.assertTrue(wiz.radio_sm_layer.isChecked())
                wiz.set_step(2)
                self.assertTrue(wiz.chk_kv_pool.isEnabled())
                self.assertFalse(wiz.chk_kv_pool.isChecked())
                vram_before = wiz.lbl_s3_kv_vram_val.text()
                wiz.chk_kv_pool.setChecked(True)
                vram_after = wiz.lbl_s3_kv_vram_val.text()
                self.assertNotEqual(vram_before, vram_after)
                self.assertIn("MiB", vram_after)
                self.assertIn("GiB", wiz.lbl_s3_kv_ram_val.text())
                wiz.set_step(3)
                self.assertIn("-kvu", wiz.txt_cmd.toPlainText())
                self.assertIn("--kv-attendance-pool", wiz.txt_cmd.toPlainText())
                self.assertIn("1048576", wiz.txt_cmd.toPlainText())

                # Zero crushing at 900x740 and 820x620
                for w, h in ((900, 740), (820, 620)):
                    wiz.resize(w, h)
                    for step in range(4):
                        wiz.set_step(step)
                        app.processEvents()
                        self.assertGreater(wiz.height(), 500)
            finally:
                wiz.close()

        # PresetEditorDialog backward compat ("q8_0" -> "k8v8", missing kv_unified -> False)
        editor = PresetEditorDialog(
            I18n("zh"),
            models=models,
            devices=devs,
            host_ram_available_mib=128 * 1024,
        )
        try:
            editor.apply_config({
                "model_path": str(models[2].primary_path),
                "context_size": 1048576,
                "kv_quant": "q8_0",
                "n_parallel": 8,
            })
            self.assertEqual(editor.combo_kv.currentData(), "k8v8")
            self.assertFalse(editor.chk_kv_unified.isChecked())
            self.assertTrue(editor.chk_kv_unified.isEnabled())
            self.assertTrue(editor.lbl_ctx_yarn_hint.isVisibleTo(editor))
            editor.recompute_plan()
            assert editor.current_plan is not None
            self.assertNotIn("-kvu", editor.current_plan.argv)
            editor.chk_kv_unified.setChecked(True)
            editor.recompute_plan()
            assert editor.current_plan is not None
            self.assertIn("-kvu", editor.current_plan.argv)
        finally:
            editor.close()

    def test_review1_round2_editor_sync_geometry_fp16_and_collision(self) -> None:
        from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QSpinBox

        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog
        from rdna_launcher.gui.theme import DARK_PALETTE, get_stylesheet
        from rdna_launcher.hardware.devices import HipDevice
        from rdna_launcher.models.gguf import GgufInfo
        from rdna_launcher.models.library import ModelEntry

        q4 = ModelEntry(
            model_id="q4",
            display_name="Qwen4-35B-A3B",
            family_name="Qwen4-35B-A3B",
            edition="official",
            quant_label="Q4_K_M",
            primary_path=Path("/models/q4/Qwen4-35B-A3B-Q4_K_M.gguf"),
            directory=Path("/models/q4"),
            shards=[Path("/models/q4/Qwen4-35B-A3B-Q4_K_M.gguf")],
            shard_count=1,
            complete=True,
            missing_indices=[],
            total_size_bytes=int(30.63 * 1024 ** 3),
            info=GgufInfo(
                path=Path("/models/q4/Qwen4-35B-A3B-Q4_K_M.gguf"),
                architecture="qwen4exp",
                quant_label="Q4_K_M",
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
            ),
        )
        m27 = ModelEntry(
            model_id="m27",
            display_name="Qwen3.8-27B",
            family_name="Qwen3.8-27B",
            edition="official",
            quant_label="Q4_K_M",
            primary_path=Path("/models/27b/Qwen3.8-27B-Q4_K_M.gguf"),
            directory=Path("/models/27b"),
            shards=[Path("/models/27b/Qwen3.8-27B-Q4_K_M.gguf")],
            shard_count=1,
            complete=True,
            missing_indices=[],
            total_size_bytes=int(15.65 * 1024 ** 3),
            info=GgufInfo(
                path=Path("/models/27b/Qwen3.8-27B-Q4_K_M.gguf"),
                architecture="qwen35",
                quant_label="Q4_K_M",
                block_count=65,
                full_attention_interval=4,
                kv_layer_count=16,
                context_length=262144,
                embedding_length=5120,
                head_count=24,
                head_count_kv=4,
                key_length=256,
                value_length=256,
                total_size_bytes=int(15.65 * 1024 ** 3),
            ),
        )
        devs = [
            HipDevice("ROCm0", 0, "AMD Radeon AI PRO R9700", "gfx1201", 32768, 32768),
            HipDevice("ROCm1", 1, "AMD Radeon AI PRO R9700", "gfx1201", 32768, 32768),
        ]
        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(get_stylesheet(DARK_PALETTE))

        # P1-3 + P2-2 + P2-3
        for lang in ("zh", "en"):
            ed = PresetEditorDialog(I18n(lang), models=[q4, m27], devices=devs, host_ram_available_mib=128 * 1024)
            try:
                ed.apply_config({
                    "model_path": str(q4.primary_path),
                    "selected_devices": [0, 1],
                    "split_mode": "layer",
                    "context_size": 1048576,
                    "kv_quant": "fp16",
                    "n_parallel": 1,
                    "kv_attendance_pool": True,
                })
                # P2-3: fp16 round-trips cleanly without mutating to f16
                self.assertEqual(ed.combo_kv.currentData(), "fp16")
                self.assertEqual(ed.export_config()["kv_quant"], "fp16")
                assert ed.current_plan is not None
                self.assertTrue(ed.current_plan.budget.kv_pool_active)
                self.assertTrue(ed.chk_kv_pool.isEnabled())

                # P1-3: Q4 -> 27B -> Q4 immediately restores pool_flag=True on first step!
                ed.combo_model.setCurrentIndex(1)
                self.assertFalse(ed.chk_kv_pool.isEnabled())
                assert ed.current_plan is not None
                self.assertFalse(ed.current_plan.budget.kv_pool_active)
                ed.combo_model.setCurrentIndex(0)
                self.assertTrue(ed.chk_kv_pool.isEnabled())
                self.assertTrue(ed.chk_kv_pool.isChecked())
                assert ed.current_plan is not None
                self.assertTrue(ed.current_plan.budget.kv_pool_active)
                self.assertIn("MiB", ed.lbl_kv_live_vram_val.text())

                # P1-3: layer -> tensor -> layer immediately restores pool_flag=True!
                ed.combo_split_mode.setCurrentIndex(ed.combo_split_mode.findData("tensor"))
                self.assertFalse(ed.chk_kv_pool.isEnabled())
                self.assertFalse(ed.current_plan.budget.kv_pool_active)
                ed.combo_split_mode.setCurrentIndex(ed.combo_split_mode.findData("layer"))
                self.assertTrue(ed.chk_kv_pool.isEnabled())
                self.assertTrue(ed.current_plan.budget.kv_pool_active)

                # P2-2: zero crushed controls (<22px) at default size
                ed.show()
                app.processEvents()
                crushed = []
                for cls in (QComboBox, QLineEdit, QSpinBox, QCheckBox):
                    for w in ed.findChildren(cls):
                        if w.isVisible() and w.height() < 22:
                            crushed.append((cls.__name__, w.height()))
                self.assertEqual(crushed, [], f"Crushed controls in {lang}: {crushed}")
            finally:
                ed.close()

        # P2-1 (usable_vram denominator match) + P2-4 (colliding family/quant/edition preserved)
        q4_dup = ModelEntry(
            model_id="q4_dup",
            display_name="Qwen4-35B-A3B",
            family_name="Qwen4-35B-A3B",
            edition="official",
            quant_label="Q4_K_M",
            primary_path=Path("/models/q4/Qwen4-35B-A3B-Q4_K_M-alt.gguf"),
            directory=Path("/models/q4"),
            shards=[Path("/models/q4/Qwen4-35B-A3B-Q4_K_M-alt.gguf")],
            shard_count=1,
            complete=True,
            missing_indices=[],
            total_size_bytes=int(30.63 * 1024 ** 3),
            info=q4.info,
        )
        wiz = PresetWizardDialog(I18n("zh"), models=[q4, q4_dup], devices=devs, host_ram_available_mib=128 * 1024, allow_dxgi_fallback=False)
        try:
            self.assertEqual(len(wiz._quant_buttons), 2)
            wiz.set_step(2)
            s3_denom = wiz.lbl_s3_tot_vram_val.text().split("/")[1].strip()
            wiz.set_step(3)
            s4_denom = wiz.lbl_b_vram_val.text().split("/")[1].strip()
            self.assertEqual(s3_denom, s4_denom)
        finally:
            wiz.close()

    def test_ux_polish_hierarchy_no_shards_fa_kv_breakdown_and_moe_default(self) -> None:
        from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QSpinBox

        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog
        from rdna_launcher.gui.theme import DARK_PALETTE, get_stylesheet
        from rdna_launcher.gui.view_models import ModelLibraryView
        from rdna_launcher.hardware.devices import HipDevice
        from rdna_launcher.models.gguf import GgufInfo
        from rdna_launcher.models.library import ModelEntry

        def _q4_info(path: Path, quant: str) -> GgufInfo:
            return GgufInfo(
                path=path,
                architecture="qwen4exp",
                quant_label=quant,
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

        def _dense_info(path: Path, quant: str, size_gib: float) -> GgufInfo:
            return GgufInfo(
                path=path,
                architecture="qwen35",
                quant_label=quant,
                block_count=65,
                full_attention_interval=4,
                kv_layer_count=16,
                context_length=262144,
                embedding_length=5120,
                head_count=24,
                head_count_kv=4,
                key_length=256,
                value_length=256,
                total_size_bytes=int(size_gib * 1024 ** 3),
            )

        q4_dir = Path("/models/Qwen4-35B-A3B")
        q4_p1 = q4_dir / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
        q4_entry = ModelEntry(
            model_id="q4-off-q4km",
            display_name="Qwen4-35B-A3B",
            family_name="Qwen4-35B-A3B",
            edition="official",
            quant_label="Q4_K_M",
            primary_path=q4_p1,
            directory=q4_dir,
            shards=[
                q4_p1,
                q4_dir / "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
                q4_dir / "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
            ],
            shard_count=3,
            complete=True,
            missing_indices=[],
            total_size_bytes=int(30.63 * 1024 ** 3),
            info=_q4_info(q4_p1, "Q4_K_M"),
        )

        def _mk_27b(edition: str, quant: str, size_gib: float) -> ModelEntry:
            p = Path(f"/models/27b-{edition}/Qwen3.8-27B-{quant}.gguf")
            return ModelEntry(
                model_id=f"27b-{edition}-{quant}",
                display_name="Qwen3.8-27B",
                family_name="Qwen3.8-27B",
                edition=edition,
                quant_label=quant,
                primary_path=p,
                directory=p.parent,
                shards=[p],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=int(size_gib * 1024 ** 3),
                info=_dense_info(p, quant, size_gib),
            )

        models = [
            q4_entry,
            _mk_27b("official", "Q4_K_M", 15.65),
            _mk_27b("official", "Q6_K", 21.10),
            _mk_27b("official", "Q8_0", 27.04),
            _mk_27b("uncensored", "Q8_0", 27.04),
        ]
        devs = [
            HipDevice("ROCm0", 0, "AMD Radeon AI PRO R9700", "gfx1201", 32768, 32768),
            HipDevice("ROCm1", 1, "AMD Radeon AI PRO R9700", "gfx1201", 32768, 32768),
        ]
        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(get_stylesheet(DARK_PALETTE))

        for lang in ("zh", "en"):
            i18n = I18n(lang)
            # 1) Model Library table: Status column (no Shards / 3/3) and Download Contents (no .gguf)
            vm = ModelLibraryView(i18n, models_dir=Path("/models"))
            try:
                vm.set_models(models)
                headers = [vm.table.horizontalHeaderItem(c).text() for c in range(vm.table.columnCount())]
                expected_status_hdr = "状态" if lang == "zh" else "Status"
                self.assertEqual(headers[4], expected_status_hdr)
                self.assertNotIn("分片", headers[4])
                self.assertNotIn("Shard", headers[4])
                cell_status = vm.table.item(0, 4).text()
                self.assertEqual(cell_status, "完整" if lang == "zh" else "Complete")
                self.assertNotIn("/", cell_status)

                dl_headers = [vm.quant_table.horizontalHeaderItem(c).text() for c in range(vm.quant_table.columnCount())]
                self.assertNotIn("分片", dl_headers[1])
                self.assertNotIn("Shard", dl_headers[1])
                for r in range(vm.quant_table.rowCount()):
                    txt = vm.quant_table.item(r, 1).text()
                    self.assertNotIn(".gguf", txt)
                    self.assertNotIn("shards", txt.lower())
            finally:
                vm.close()

            # 2) PresetWizardDialog: Family -> Edition -> Quant, no shard name, no chk_fa, MoE default -sm layer, KV breakdown
            wiz = PresetWizardDialog(
                i18n,
                models=models,
                devices=devs,
                host_ram_available_mib=128 * 1024,
                allow_dxgi_fallback=False,
            )
            try:
                self.assertFalse(hasattr(wiz, "chk_fa"))
                summary_title = wiz.lbl_selected_model_file.text()
                ed_lbl = "官方版" if lang == "zh" else "Official"
                self.assertEqual(summary_title, f"Qwen4-35B-A3B · {ed_lbl} · Q4_K_M")
                self.assertNotIn(".gguf", summary_title)
                self.assertNotIn("00001", summary_title)

                # MoE defaults to -sm layer on 2 GPUs
                self.assertTrue(wiz.radio_sm_layer.isChecked())
                self.assertEqual(wiz._selected_split_mode(), "layer")

                # Switch to dense 27B: Official has 3 quants, Uncensored has 1 quant (Q8_0); defaults to -sm tensor
                wiz._family_buttons["Qwen3.8-27B"].setChecked(True)
                self.assertTrue(wiz.radio_sm_tensor.isChecked())
                self.assertTrue(wiz.radio_edition_official.isEnabled())
                self.assertTrue(wiz.radio_edition_uncensored.isEnabled())
                self.assertEqual(list(wiz._quant_buttons.keys()), ["Q4_K_M", "Q6_K", "Q8_0"])
                wiz.radio_edition_uncensored.setChecked(True)
                self.assertEqual(list(wiz._quant_buttons.keys()), ["Q8_0"])

                # Switch back to MoE 35B -> defaults back to -sm layer
                wiz._family_buttons["Qwen4-35B-A3B"].setChecked(True)
                self.assertTrue(wiz.radio_sm_layer.isChecked())

                # Step 3: 35B · 1M · 8 slots · k8v4 breakdown & savings tip
                wiz.set_step(2)
                self.assertTrue(wiz.chk_kv_pool.isEnabled())
                wiz._ctx_buttons[1048576].click()
                wiz._slot_buttons[8].click()
                wiz.combo_kv.setCurrentIndex(wiz.combo_kv.findData("k8v4"))
                wiz.chk_kv_unified.setChecked(False)
                wiz.chk_kv_pool.setChecked(False)
                vram_ded = wiz.lbl_s3_kv_vram_val.text()
                self.assertIn("8.12 GiB", vram_ded)
                self.assertIn("8 槽独享" if lang == "zh" else "8 slots", vram_ded)
                self.assertTrue(wiz.lbl_s3_kv_tip.isVisibleTo(wiz))
                self.assertIn("8.12 GiB", wiz.lbl_s3_kv_tip.text())
                self.assertIn("MiB", wiz.lbl_s3_kv_tip.text())

                # Share one KV pool -> drops to 8.12 GiB, tip hidden
                wiz.chk_kv_unified.setChecked(True)
                vram_uni = wiz.lbl_s3_kv_vram_val.text()
                self.assertTrue(vram_uni.startswith("8.12 GiB"))
                self.assertFalse(wiz.lbl_s3_kv_tip.isVisibleTo(wiz))

                # Uncheck unified, enable KV host paging -> VRAM < 250 MiB, RAM shows full 8 dedicated
                wiz.chk_kv_unified.setChecked(False)
                wiz.chk_kv_pool.setChecked(True)
                vram_pool = wiz.lbl_s3_kv_vram_val.text()
                self.assertIn("MiB", vram_pool)
                pool_mib = int(vram_pool.split("MiB")[0].strip())
                self.assertLess(pool_mib, 250)
                self.assertIn("8 槽独享 × 8.12 GiB" if lang == "zh" else "8 slots × 8.12 GiB", wiz.lbl_s3_kv_ram_val.text())
                self.assertTrue(wiz.lbl_s3_kv_tip.isVisibleTo(wiz))
                self.assertIn("8.12 GiB", wiz.lbl_s3_kv_tip.text())

                # Step 4 always emits -fa on
                self.assertTrue(wiz.export_config()["flash_attn"])
                wiz.set_step(3)
                self.assertIn("-fa on", wiz.txt_cmd.toPlainText())

                # Offscreen geometry check at default & min sizes across Steps 1-4
                wiz.show()
                for w, h in ((900, 740), (820, 620)):
                    wiz.resize(w, h)
                    for step in range(4):
                        wiz.set_step(step)
                        app.processEvents()
                        crushed = []
                        for cls in (QComboBox, QLineEdit, QSpinBox, QCheckBox):
                            min_h = 20 if cls is QCheckBox else 22
                            for ctrl in wiz.findChildren(cls):
                                if ctrl.isVisible() and ctrl.height() < min_h:
                                    crushed.append((step, w, h, cls.__name__, ctrl.height()))
                        self.assertEqual(crushed, [], f"Crushed wizard controls ({lang}): {crushed}")
            finally:
                wiz.close()

            # 3) PresetEditorDialog: Family · Edition · Quant dropdown, no chk_fa, KV breakdown, geometry
            ed = PresetEditorDialog(i18n, models=models, devices=devs, host_ram_available_mib=128 * 1024)
            try:
                self.assertFalse(hasattr(ed, "chk_fa"))
                ed_off = "官方版" if lang == "zh" else "Official"
                ed_unc = "无审查版" if lang == "zh" else "Uncensored"
                self.assertTrue(ed.combo_model.itemText(0).startswith(f"Qwen4-35B-A3B · {ed_off} · Q4_K_M"))
                self.assertTrue(ed.combo_model.itemText(4).startswith(f"Qwen3.8-27B · {ed_unc} · Q8_0"))
                ed.apply_config({
                    "model_path": str(q4_p1),
                    "selected_devices": [0, 1],
                    "split_mode": "layer",
                    "context_size": 1048576,
                    "kv_quant": "k8v4",
                    "n_parallel": 8,
                    "kv_unified": False,
                    "kv_attendance_pool": False,
                })
                assert ed.current_plan is not None
                self.assertIn("-fa", ed.current_plan.argv)
                self.assertEqual(ed.current_plan.argv[ed.current_plan.argv.index("-fa") + 1], "on")
                self.assertIn("8 槽独享" if lang == "zh" else "8 slots", ed.lbl_kv_live_vram_val.text())
                self.assertTrue(ed.lbl_kv_live_tip.isVisibleTo(ed))
                ed.show()
                for w, h in ((1180, 760), (960, 640)):
                    ed.resize(w, h)
                    app.processEvents()
                    crushed = []
                    for cls in (QComboBox, QLineEdit, QSpinBox, QCheckBox):
                        for ctrl in ed.findChildren(cls):
                            if ctrl.isVisible() and ctrl.height() < 22:
                                crushed.append((w, h, cls.__name__, ctrl.height()))
                    self.assertEqual(crushed, [], f"Crushed editor controls ({lang}): {crushed}")
            finally:
                ed.close()

    def test_host_ram_overflow_badges_bars_tip_and_split_breakdowns(self) -> None:
        import re
        from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QSpinBox
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog
        from rdna_launcher.gui.theme import DARK_PALETTE, get_stylesheet
        from rdna_launcher.hardware.devices import HipDevice
        from rdna_launcher.models.gguf import GgufInfo
        from rdna_launcher.models.library import ModelEntry

        app = self.app
        app.setStyleSheet(get_stylesheet(DARK_PALETTE))
        q4_info = GgufInfo(
            path=Path("qwen4-35b-a3b-q4.gguf"),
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
            quant_label="Q4_K_M",
            dense_and_emb_bytes=int(2.90 * 1024 ** 3),
            expert_bytes=int(17.00 * 1024 ** 3),
            ple_bytes=int(10.73 * 1024 ** 3),
            total_size_bytes=int(30.63 * 1024 ** 3),
        )
        m_q4 = ModelEntry(
            model_id="m_q4",
            display_name="Qwen4-35B-A3B",
            family_name="Qwen4-35B-A3B",
            edition="official",
            quant_label="Q4_K_M",
            primary_path=q4_info.path,
            directory=Path("/models/q4"),
            shards=[q4_info.path],
            shard_count=1,
            complete=True,
            missing_indices=[],
            total_size_bytes=q4_info.total_size_bytes,
            info=q4_info,
            tags=["moe", "qwen4exp"],
        )
        devs = [
            HipDevice(id="ROCm0", index=0, name="AMD Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=31500),
            HipDevice(id="ROCm1", index=1, name="AMD Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=31500),
        ]

        for lang in ("zh", "en"):
            i18n = I18n(lang)
            wiz = PresetWizardDialog(
                i18n,
                models=[m_q4],
                devices=devs,
                host_ram_available_mib=64 * 1024,
            )
            try:
                wiz._family_buttons["Qwen4-35B-A3B"].setChecked(True)
                for _, chk in wiz._gpu_checks:
                    chk.setChecked(True)
                wiz.set_step(2)
                wiz._ctx_buttons[1048576].click()
                wiz._slot_buttons[16].click()
                wiz.combo_kv.setCurrentIndex(wiz.combo_kv.findData("k8v4"))
                wiz.chk_kv_unified.setChecked(False)
                wiz.chk_kv_pool.setChecked(True)
                app.processEvents()

                # Pure host RAM overflow: VRAM fits, NO bogus -cmoe!
                cfg_exp = wiz.export_config()
                self.assertEqual(cfg_exp["moe_offload_mode"], "none")
                self.assertEqual(cfg_exp["lme_mode"], "off")
                self.assertEqual(cfg_exp["preset"], "full_vram_fast")

                # Step 3 badge, multi-slot RAM breakdown & red tip
                self.assertEqual(wiz.badge_s3_fit.property("pill"), "error")
                self.assertEqual(
                    wiz.badge_s3_fit.text(),
                    "内存不足（超物理内存）" if lang == "zh" else "Host RAM OOM Risk",
                )
                self.assertIn(
                    "16 槽独享 × 8.12 GiB" if lang == "zh" else "16 slots × 8.12 GiB",
                    wiz.lbl_s3_kv_ram_val.text(),
                )
                self.assertTrue(wiz.lbl_s3_kv_tip.isVisibleTo(wiz))
                self.assertEqual(wiz.lbl_s3_kv_tip.objectName(), "errorLabel")
                self.assertIn(
                    "多个对话共享同一份上下文内存" if lang == "zh" else "Share one context memory pool",
                    wiz.lbl_s3_kv_tip.text(),
                )
                self.assertIn("8.12 GiB", wiz.lbl_s3_kv_tip.text())

                # Step 4: badge, unclamped bar tones, and STRICTLY separated breakdowns
                wiz.set_step(3)
                app.processEvents()
                assert wiz._current_plan is not None
                b_over = wiz._current_plan.budget
                self.assertTrue(b_over.host_ram_overflow)
                self.assertEqual(b_over.fit_mode, "oom_risk")
                self.assertEqual(wiz.badge_fit.property("pill"), "error")
                self.assertEqual(wiz.bar_b_ram.property("tone"), "error")
                self.assertEqual(wiz.bar_b_ram.value(), 100)
                self.assertEqual(wiz.bar_b_vram.property("tone"), "ok")

                ram_gib_str = f"{b_over.kv_ram_mib / 1024.0:.2f} GiB"
                vram_bd = wiz.lbl_b_vram_breakdown.text()
                ram_bd = wiz.lbl_b_ram_breakdown.text()
                self.assertIsNone(re.search(r"\bRAM\b", vram_bd))
                self.assertNotIn("锁页内存", vram_bd)
                self.assertNotIn("pinned", vram_bd.lower())
                self.assertNotIn(ram_gib_str, vram_bd)
                self.assertIn(ram_gib_str, ram_bd)
                self.assertNotIn("-lme", ram_bd)  # P2-1: hide zero MoE spill when only KV RAM is pinned
                for forbidden in ("计算缓冲", "SSM", "权重", "Compute scratch", "weights"):
                    self.assertNotIn(forbidden, ram_bd)
                self.assertTrue(wiz.lbl_b_ple_note.isVisibleTo(wiz))
                self.assertIn("PLE", wiz.lbl_b_ple_note.text())

                # Checking "Share one KV pool" drops RAM back to fit cleanly
                wiz.set_step(2)
                wiz.chk_kv_unified.setChecked(True)
                app.processEvents()
                self.assertEqual(wiz.badge_s3_fit.property("pill"), "ok")
                self.assertFalse(wiz.lbl_s3_kv_tip.isVisibleTo(wiz))
                wiz.set_step(3)
                app.processEvents()
                assert wiz._current_plan is not None
                self.assertFalse(wiz._current_plan.budget.host_ram_overflow)
                self.assertEqual(wiz._current_plan.budget.fit_mode, "full_vram")
                self.assertEqual(wiz.badge_fit.property("pill"), "ok")
                self.assertEqual(wiz.bar_b_ram.property("tone"), "info")

                # Unclamped VRAM > 100% turns bar_b_vram red ("error")!
                wiz.set_step(2)
                wiz.chk_kv_unified.setChecked(False)
                wiz.chk_kv_pool.setChecked(False)
                wiz.set_step(3)
                app.processEvents()
                self.assertEqual(wiz.bar_b_vram.value(), 100)
                self.assertEqual(wiz.bar_b_vram.property("tone"), "error")

                # Geometry check on Step 3 & Step 4 at 900x740 and 820x620
                wiz.show()
                for w, h in ((900, 740), (820, 620)):
                    wiz.resize(w, h)
                    for step in (2, 3):
                        wiz.set_step(step)
                        app.processEvents()
                        crushed = []
                        for cls in (QComboBox, QLineEdit, QSpinBox, QCheckBox):
                            min_h = 20 if cls is QCheckBox else 22
                            for ctrl in wiz.findChildren(cls):
                                if ctrl.isVisible() and ctrl.height() < min_h:
                                    crushed.append((step, w, h, cls.__name__, ctrl.height()))
                        self.assertEqual(crushed, [], f"Crushed wizard controls ({lang}): {crushed}")
            finally:
                wiz.close()

            # PresetEditorDialog: separate breakdowns + unclamped bars + RAM OOM pill + geometry
            ed = PresetEditorDialog(i18n, models=[m_q4], devices=devs, host_ram_available_mib=64 * 1024)
            try:
                ed.apply_config({
                    "model_path": str(q4_info.path),
                    "selected_devices": [0, 1],
                    "split_mode": "layer",
                    "context_size": 1048576,
                    "kv_quant": "k8v4",
                    "n_parallel": 16,
                    "kv_unified": False,
                    "kv_attendance_pool": True,
                })
                assert ed.current_plan is not None
                b_ed = ed.current_plan.budget
                self.assertTrue(b_ed.host_ram_overflow)
                self.assertEqual(ed.badge_fit.property("pill"), "error")
                self.assertEqual(ed.bar_b_ram.property("tone"), "error")
                self.assertEqual(ed.bar_b_vram.property("tone"), "ok")
                ed_ram_gib = f"{b_ed.kv_ram_mib / 1024.0:.2f} GiB"
                self.assertIsNone(re.search(r"\bRAM\b", ed.lbl_b_vram_breakdown.text()))
                self.assertNotIn("锁页内存", ed.lbl_b_vram_breakdown.text())
                self.assertNotIn(ed_ram_gib, ed.lbl_b_vram_breakdown.text())
                self.assertIn(ed_ram_gib, ed.lbl_b_ram_breakdown.text())
                self.assertNotIn("-lme", ed.lbl_b_ram_breakdown.text())  # P2-1: hide zero MoE spill
                for forbidden in ("计算缓冲", "SSM", "权重", "Compute scratch", "weights"):
                    self.assertNotIn(forbidden, ed.lbl_b_ram_breakdown.text())
                self.assertTrue(ed.lbl_b_ple_note.isVisibleTo(ed))

                # Live PresetEditorDialog.retranslate() switching zh <-> en
                alt_lang = "en" if lang == "zh" else "zh"
                i18n.set_language(alt_lang)
                ed.retranslate()
                app.processEvents()
                self.assertEqual(
                    ed.badge_fit.text(),
                    "Host RAM OOM Risk" if alt_lang == "en" else "内存不足（超物理内存）",
                )
                self.assertIn("VRAM breakdown:" if alt_lang == "en" else "显存明细：", ed.lbl_b_vram_breakdown.text())
                self.assertIn("RAM breakdown:" if alt_lang == "en" else "内存明细：", ed.lbl_b_ram_breakdown.text())
                i18n.set_language(lang)
                ed.retranslate()
                app.processEvents()

                ed.show()
                min_sz = ed.minimumSize()
                for w, h in ((1120, 740), (min_sz.width(), min_sz.height())):
                    ed.resize(w, h)
                    app.processEvents()
                    crushed = []
                    for cls in (QComboBox, QLineEdit, QSpinBox, QCheckBox):
                        for ctrl in ed.findChildren(cls):
                            if ctrl.isVisible() and ctrl.height() < 22:
                                crushed.append((w, h, cls.__name__, ctrl.height()))
                    self.assertEqual(crushed, [], f"Crushed editor controls ({lang}): {crushed}")
            finally:
                ed.close()

            # P2-3: ram_tight (85%-100%, full_vram) and both_oom (BigMoE on 50 GiB RAM)
            ed_tight = PresetEditorDialog(i18n, models=[m_q4], devices=devs, host_ram_available_mib=140 * 1024)
            try:
                ed_tight.apply_config({
                    "model_path": str(q4_info.path),
                    "selected_devices": [0, 1],
                    "split_mode": "layer",
                    "context_size": 1048576,
                    "kv_quant": "k8v4",
                    "n_parallel": 16,
                    "kv_unified": False,
                    "kv_attendance_pool": True,
                })
                assert ed_tight.current_plan is not None
                self.assertFalse(ed_tight.current_plan.budget.host_ram_overflow)
                self.assertTrue(ed_tight.current_plan.budget.wddm_shared_risk)
                self.assertEqual(ed_tight.current_plan.budget.fit_mode, "full_vram")
                self.assertEqual(ed_tight.badge_fit.property("pill"), "warn")
                self.assertEqual(
                    ed_tight.badge_fit.text(),
                    "内存偏紧（>85%）" if lang == "zh" else "Host RAM Tight (>85%)",
                )
                self.assertEqual(ed_tight.bar_b_ram.property("tone"), "warn")
            finally:
                ed_tight.close()

            big_info = GgufInfo(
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
                quant_label="Q4_K_M",
                dense_and_emb_bytes=int(4.0 * 1024 ** 3),
                expert_bytes=int(80.0 * 1024 ** 3),
                ple_bytes=0,
                total_size_bytes=int(84.0 * 1024 ** 3),
            )
            m_big = ModelEntry(
                model_id="m_big",
                display_name="BigMoE",
                family_name="BigMoE",
                edition="official",
                quant_label="Q4_K_M",
                primary_path=big_info.path,
                directory=Path("/models/big"),
                shards=[big_info.path],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=big_info.total_size_bytes,
                info=big_info,
                tags=["moe", "qwen4exp"],
            )
            ed_both = PresetEditorDialog(i18n, models=[m_big], devices=devs, host_ram_available_mib=50 * 1024)
            try:
                ed_both.apply_config({
                    "model_path": str(big_info.path),
                    "selected_devices": [0, 1],
                    "split_mode": "layer",
                    "context_size": 1048576,
                    "kv_quant": "k8v4",
                    "n_parallel": 4,
                    "kv_unified": False,
                    "kv_attendance_pool": True,
                    "moe_offload_mode": "auto",
                })
                assert ed_both.current_plan is not None
                b_both = ed_both.current_plan.budget
                self.assertTrue(b_both.host_ram_overflow)
                self.assertTrue(b_both.moe_spill_active)
                self.assertEqual(b_both.fit_mode, "oom_risk")
                self.assertIn("-cmoe", ed_both.current_plan.argv)
                self.assertIn("-lme", ed_both.current_plan.argv)
                self.assertEqual(ed_both.badge_fit.property("pill"), "error")
                self.assertEqual(
                    ed_both.badge_fit.text(),
                    "显存与内存均超限" if lang == "zh" else "VRAM & RAM OOM Risk",
                )
                self.assertEqual(ed_both.bar_b_vram.property("tone"), "error")
                self.assertEqual(ed_both.bar_b_ram.property("tone"), "error")
                self.assertIn("-lme", ed_both.lbl_b_ram_breakdown.text())
            finally:
                ed_both.close()

    def test_preset_wizard_auto_kv_pool_on_high_weight_ratio(self) -> None:
        from PySide6.QtWidgets import QApplication
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog
        from rdna_launcher.hardware.devices import HipDevice
        from rdna_launcher.models.gguf import GgufInfo
        from rdna_launcher.models.library import ModelEntry

        app = QApplication.instance() or QApplication([])
        devs = [
            HipDevice(id="ROCm0", index=0, name="Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=32768),
            HipDevice(id="ROCm1", index=1, name="Radeon AI PRO R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=32768),
        ]
        q4_info = GgufInfo(
            path=Path("/models/Qwen4-35B-A3B/Qwen4-35B-A3B-Q4_K_M.gguf"),
            architecture="qwen4exp",
            name="Qwen4-35B-A3B",
            quant_label="Q4_K_M",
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
            expert_count=256,
            expert_used_count=8,
            compress_ratios=[4 if (i + 1) % 4 == 0 else 0 for i in range(40)],
            indexer_top_k=2048,
            dense_and_emb_bytes=int(3.02 * 1024 ** 3),
            expert_bytes=int(16.88 * 1024 ** 3),
            ple_bytes=int(10.73 * 1024 ** 3),
            total_size_bytes=int(30.63 * 1024 ** 3),
        )
        flash_info = GgufInfo(
            path=Path("/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.gguf"),
            architecture="qwen4exp",
            name="Qwen3.8-Flash-Next",
            quant_label="GSQ-RCO-IQ3_S",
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
            expert_count=512,
            expert_used_count=10,
            compress_ratios=[4 if (i + 1) % 4 == 0 else 0 for i in range(48)],
            indexer_top_k=2048,
            dense_and_emb_bytes=int(4.20 * 1024 ** 3),
            expert_bytes=int(46.84 * 1024 ** 3),
            ple_bytes=int(26.82 * 1024 ** 3),
            total_size_bytes=int(77.86 * 1024 ** 3),
        )
        m_q4 = ModelEntry(
            model_id="m_q4",
            display_name="Qwen4-35B-A3B",
            family_name="Qwen4-35B-A3B",
            edition="official",
            quant_label="Q4_K_M",
            primary_path=q4_info.path,
            directory=q4_info.path.parent,
            shards=[q4_info.path],
            shard_count=1,
            complete=True,
            missing_indices=[],
            total_size_bytes=q4_info.total_size_bytes,
            info=q4_info,
            tags=["moe"],
        )
        m_flash = ModelEntry(
            model_id="m_flash",
            display_name="Qwen3.8-Flash-Next",
            family_name="Qwen3.8-Flash-Next",
            edition="official",
            quant_label="GSQ-RCO-IQ3_S",
            primary_path=flash_info.path,
            directory=flash_info.path.parent,
            shards=[flash_info.path],
            shard_count=1,
            complete=True,
            missing_indices=[],
            total_size_bytes=flash_info.total_size_bytes,
            info=flash_info,
            tags=["moe"],
        )
        i18n = I18n("zh")
        wiz = PresetWizardDialog(
            i18n,
            models=[m_q4, m_flash],
            devices=devs,
            host_ram_available_mib=64 * 1024,
            allow_dxgi_fallback=False,
        )
        try:
            # 1) Qwen4-35B-A3B on 2x R9700 (32% VRAM) -> NOT auto-checked
            wiz.select_model(m_q4)
            wiz.set_step(2)
            app.processEvents()
            self.assertFalse(wiz.chk_kv_pool.isChecked())

            # 2) Switch to 1x R9700 (64% VRAM >= 60%) -> auto-checked with auto hint!
            wiz.set_step(1)
            wiz._gpu_checks[1][1].setChecked(False)
            wiz.set_step(2)
            app.processEvents()
            self.assertTrue(wiz.chk_kv_pool.isChecked())
            self.assertIn("已自动勾选", wiz.lbl_kv_pool_hint.text())

            # 3) Manual uncheck is respected when changing context
            wiz.chk_kv_pool.setChecked(False)
            wiz._ctx_buttons[262144].click()
            app.processEvents()
            self.assertFalse(wiz.chk_kv_pool.isChecked())

            # 4) Switching back to 2x R9700 + Flash-Next IQ3_S (82% VRAM >= 60%) -> auto-checked!
            wiz.set_step(1)
            wiz._gpu_checks[1][1].setChecked(True)
            wiz.select_model(m_flash)
            wiz.set_step(2)
            app.processEvents()
            self.assertTrue(wiz.chk_kv_pool.isChecked())
            self.assertIn("已自动勾选", wiz.lbl_kv_pool_hint.text())

            # 5) Single-line inline MTP / Vision (no parentheses) & KV slot sharing inline status
            self.assertNotIn("（", wiz.chk_mmproj.text())
            self.assertNotIn("(", wiz.chk_mmproj.text())
            self.assertFalse(wiz.lbl_mtp_hint.wordWrap())
            self.assertFalse(wiz.lbl_mmproj_hint.wordWrap())
            self.assertFalse(wiz.lbl_kv_unified_hint.wordWrap())
            wiz._slot_buttons[4].click()
            wiz.chk_kv_unified.setChecked(False)
            self.assertEqual(wiz.lbl_kv_unified_hint.text(), "每个对话独享完整上下文空间")
            wiz.chk_kv_unified.setChecked(True)
            self.assertEqual(wiz.lbl_kv_unified_hint.text(), "所有对话共用一份上下文空间，省显存但总长度按对话分摊")
        finally:
            wiz.close()

    def test_preset_editor_preserves_p0_p1_fields_and_diagnostics_argv_wiring(self) -> None:
        from rdna_launcher.core.presets import LauncherPreset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, _ = self._make_window(tmp)
            try:
                devices = [
                    HipDevice(id="ROCm0", index=0, name="R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=31000),
                ]
                model = _make_sample_model(tmp)
                mm_path = str(tmp / "mmproj.gguf")
                _write_clip_stub(Path(mm_path))
                vr = win.view_run
                vr.set_devices(devices)
                vr.set_models([model])
                vr.set_host_ram_available_mib(64 * 1024)

                preset = LauncherPreset(
                    id="p-preserve",
                    name="Preserve All 7 Fields",
                    config={
                        "model_path": str(model.primary_path),
                        "moe_offload_mode": "cmoe",
                        "use_mtp": True,
                        "mtp_draft_path": str(model.mtp_draft_path),
                        "use_mmproj": True,
                        "mmproj_path": mm_path,
                        "extra_env": {"GGML_SCHED_PIPE_WDDM_CAP": "0", "MOE_CPU_MISS_POOL": "1"},
                        "kv_window": "32768",
                        "moe_cache_mib": 512,
                        "mtp_vocab_limit": 16384,
                        "mtp_vocab_balanced": False,
                        "mtp_vocab_fallback": False,
                        "mmproj_host_weights": True,
                    },
                )
                dlg = vr.create_editor_dialog(preset)
                try:
                    exported = dlg.export_config()
                    self.assertEqual(exported["extra_env"], {"GGML_SCHED_PIPE_WDDM_CAP": "0", "MOE_CPU_MISS_POOL": "1"})
                    self.assertEqual(exported["kv_window"], "32768")
                    self.assertEqual(exported["moe_cache_mib"], 512)
                    self.assertEqual(exported["mtp_vocab_limit"], 16384)
                    self.assertFalse(exported["mtp_vocab_balanced"])
                    self.assertFalse(exported["mtp_vocab_fallback"])
                    self.assertTrue(exported["mmproj_host_weights"])

                    # Live preview build_config() / current_plan also preserves all 7 fields
                    plan = dlg.current_plan
                    self.assertIsNotNone(plan)
                    assert plan is not None
                    self.assertIn("--kv-window", plan.argv)
                    self.assertIn("--moe-cache-mib", plan.argv)
                    self.assertIn("--spec-draft-mtp-vocab", plan.argv)
                    self.assertIn("--mmproj-host-weights", plan.argv)
                    self.assertEqual(plan.env.get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
                    self.assertEqual(plan.env.get("LLAMA_MTP_VOCAB_BALANCED"), "0")
                    self.assertEqual(plan.env.get("LLAMA_MTP_VOCAB_FALLBACK"), "0")
                finally:
                    dlg.close()

                # P2-1 wiring: MainWindow passes current launch_argv into diagnose_logs
                win.server_mgr._command = ["llama-server.exe", "-m", "m.gguf", "--load-mode", "dio"]
                self.assertEqual(win._current_launch_argv(), ["llama-server.exe", "-m", "m.gguf", "--load-mode", "dio"])
                captured_items = []
                orig_set = win.view_diagnostics.set_diagnosis_items
                win.view_diagnostics.set_diagnosis_items = lambda items: (captured_items.extend(items), orig_set(items))  # type: ignore[method-assign]
                win._diagnose_text_and_jump("")
                self.assertIn("dio_unbounded_ple", {it.code for it in captured_items})
            finally:
                win.quit_application()

    @staticmethod
    def _hetero_devices() -> list[HipDevice]:
        return [
            HipDevice(id="ROCm0", index=0, name="R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=31000),
            HipDevice(id="ROCm1", index=1, name="RX 7900 XTX", arch="gfx1100", vram_total_mib=24576, vram_free_mib=23800),
        ]

    @staticmethod
    def _vision_model(tmp: Path) -> ModelEntry:
        model = _make_sample_model(tmp)
        mm = tmp / "mmproj-Qwen3-235B-f16.gguf"
        _write_clip_stub(mm)
        model.mmproj_path = mm  # type: ignore[assignment]
        return model

    def test_preset_editor_p0_p1_controls_live_widgets_validation_and_chips(self) -> None:
        from unittest import mock

        from rdna_launcher.core.presets import LauncherPreset
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model = self._vision_model(tmp)
            i18n = I18n("zh")
            # Legacy JSON without any of the 7 new keys loads cleanly with defaults
            legacy = LauncherPreset(
                id="p-legacy",
                name="Legacy",
                config={
                    "model_path": str(model.primary_path),
                    "selected_devices": [0, 1],
                    "split_mode": "layer",
                    "moe_offload_mode": "cmoe",
                    "use_mtp": True,
                    "mtp_draft_path": str(model.mtp_draft_path),
                },
            )
            dlg = PresetEditorDialog(
                i18n, preset=legacy, models=[model], devices=self._hetero_devices(),
                host_ram_available_mib=96 * 1024,
            )
            try:
                exp = dlg.export_config()
                self.assertIsNone(exp["moe_cache_mib"])
                self.assertEqual(exp["mtp_vocab_limit"], 0)
                self.assertTrue(exp["mtp_vocab_balanced"])
                self.assertTrue(exp["mtp_vocab_fallback"])
                self.assertFalse(exp["mmproj_host_weights"])
                self.assertEqual(exp["kv_window"], "")
                self.assertEqual(exp["extra_env"], {})
                # Calm defaults: env section collapsed, vocab sub-options and KV-window hint hidden
                self.assertFalse(dlg.env_body.isVisibleTo(dlg))
                self.assertFalse(dlg._form_mtp.isRowVisible(dlg.row_mtp_vocab_opts))
                self.assertFalse(dlg._form_mtp.isRowVisible(dlg.lbl_kv_window_hint))
                self.assertIn("未设置", dlg.lbl_env_count.text())

                # 1) Vision host weights: gated by Vision, feeds live budget + RAM breakdown
                dlg.chk_mmproj.setChecked(False)
                self.assertFalse(dlg.chk_mmproj_host.isEnabled())
                dlg.chk_mmproj.setChecked(True)
                self.assertTrue(dlg.chk_mmproj_host.isEnabled())
                vram_before = dlg.current_plan.budget.estimated_total_mib
                dlg.chk_mmproj_host.setChecked(True)
                plan = dlg.current_plan
                self.assertIn("--mmproj-host-weights", plan.argv)
                self.assertGreater(plan.budget.mmproj_host_mib, 0)
                self.assertLess(plan.budget.estimated_total_mib, vram_before)
                self.assertIn("视觉权重", dlg.lbl_b_ram_breakdown.text())
                self.assertTrue(dlg.export_config()["mmproj_host_weights"])

                # 2) MTP vocab presets, custom value and balanced/fallback switches
                dlg.combo_mtp_vocab.setCurrentIndex(dlg.combo_mtp_vocab.findData(65536))
                self.assertTrue(dlg._form_mtp.isRowVisible(dlg.row_mtp_vocab_opts))
                self.assertFalse(dlg.spin_mtp_vocab.isVisibleTo(dlg))
                self.assertEqual(dlg.export_config()["mtp_vocab_limit"], 65536)
                dlg.combo_mtp_vocab.setCurrentIndex(dlg.combo_mtp_vocab.findData(-1))
                self.assertTrue(dlg.spin_mtp_vocab.isVisibleTo(dlg))
                dlg.spin_mtp_vocab.setValue(12345)
                dlg.chk_mtp_vocab_balanced.setChecked(False)
                dlg.chk_mtp_vocab_fallback.setChecked(False)
                plan = dlg.current_plan
                self.assertEqual(plan.argv[plan.argv.index("--spec-draft-mtp-vocab") + 1], "12345")
                self.assertEqual(plan.env.get("LLAMA_MTP_VOCAB_BALANCED"), "0")
                self.assertEqual(plan.env.get("LLAMA_MTP_VOCAB_FALLBACK"), "0")
                exp = dlg.export_config()
                self.assertEqual(exp["mtp_vocab_limit"], 12345)
                self.assertFalse(exp["mtp_vocab_balanced"])
                self.assertFalse(exp["mtp_vocab_fallback"])

                # 3) KV window: auto shows the --fit hint; custom integer round-trips
                dlg.combo_kv_window.setCurrentIndex(dlg.combo_kv_window.findData("auto"))
                self.assertTrue(dlg._form_mtp.isRowVisible(dlg.lbl_kv_window_hint))
                self.assertIn("--fit", dlg.lbl_kv_window_hint.text())
                plan = dlg.current_plan
                self.assertEqual(plan.argv[plan.argv.index("--kv-window") + 1], "auto")
                dlg.combo_kv_window.setCurrentIndex(dlg.combo_kv_window.findData("custom"))
                dlg.spin_kv_window.setValue(40000)
                self.assertFalse(dlg._form_mtp.isRowVisible(dlg.lbl_kv_window_hint))
                self.assertEqual(dlg.export_config()["kv_window"], "40000")
                plan = dlg.current_plan
                self.assertEqual(plan.argv[plan.argv.index("--kv-window") + 1], "40000")

                # 4) MoE cache TOTAL: split-aware minimum (32 + 24 GiB -> 150 MiB), blank = auto
                self.assertEqual(dlg.moe_cache_min_total(), 150)
                self.assertIn("150", dlg.lbl_moe_cache_hint.text())
                dlg.spin_moe_cache.setValue(100)
                self.assertEqual(dlg.lbl_moe_cache_hint.objectName(), "errorLabel")
                self.assertNotIn("--moe-cache-mib", dlg.current_plan.argv)
                dlg.spin_moe_cache.setValue(4096)
                self.assertEqual(dlg.lbl_moe_cache_hint.objectName(), "mutedLabel")
                self.assertIn("--moe-cache-mib", dlg.current_plan.argv)
                self.assertEqual(dlg.export_config()["moe_cache_mib"], 4096)
                dlg.spin_moe_cache.setValue(0)
                self.assertIsNone(dlg.export_config()["moe_cache_mib"])
                self.assertEqual(dlg.spin_moe_cache.text(), "自动")
                dlg.spin_moe_cache.setValue(4096)

                # 5) Quick-pick chip inserts a row (expanding the section) and never duplicates
                dlg._on_env_chip_clicked("GGML_SCHED_PIPE_WDDM_CAP", "0")
                self.assertTrue(dlg.env_body.isVisibleTo(dlg))
                self.assertEqual(len(dlg._env_rows), 1)
                dlg._on_env_chip_clicked("GGML_SCHED_PIPE_WDDM_CAP", "0")
                self.assertEqual(len(dlg._env_rows), 1)
                chip_btn = next(b for b, k, _v, _p in dlg._env_chip_buttons if k == "MOE_CPU_MISS_POOL")
                chip_btn.click()
                self.assertEqual(len(dlg._env_rows), 2)
                self.assertEqual(chip_btn.property("active"), "true")
                self.assertEqual(dlg.current_plan.env.get("GGML_SCHED_PIPE_WDDM_CAP"), "0")
                self.assertEqual(dlg.current_plan.env.get("MOE_CPU_MISS_POOL"), "1")
                self.assertIn("2", dlg.lbl_env_count.text())

                # 6) Invalid key: inline error, excluded from export, save blocked without crashing
                bad = dlg._add_env_row("1BAD-KEY", "x")
                self.assertEqual(bad.key_edit.property("invalid"), "true")
                self.assertTrue(dlg.lbl_env_error.isVisibleTo(dlg))
                self.assertEqual(dlg.lbl_env_error.objectName(), "errorLabel")
                self.assertNotIn("1BAD-KEY", dlg.export_config()["extra_env"])
                with mock.patch("rdna_launcher.gui.preset_editor.QMessageBox.warning") as warn:
                    dlg._on_save_clicked()
                    warn.assert_called_once()
                self.assertIsNone(dlg.result_preset)
                bad.key_edit.setText("LLAMA_FIT_DRAFT_BALANCE")
                bad.val_edit.setText("0")
                self.assertEqual(bad.key_edit.property("invalid"), "false")
                self.assertFalse(dlg.lbl_env_error.isVisibleTo(dlg))
                dlg._remove_env_row(dlg._env_rows[1])
                self.assertEqual(len(dlg._env_rows), 2)

                dlg._on_save_clicked()
                saved = dlg.result_preset
                self.assertIsNotNone(saved)
                assert saved is not None
                self.assertEqual(
                    saved.config["extra_env"],
                    {"GGML_SCHED_PIPE_WDDM_CAP": "0", "LLAMA_FIT_DRAFT_BALANCE": "0"},
                )
                expect_saved = {
                    "kv_window": "40000",
                    "moe_cache_mib": 4096,
                    "mtp_vocab_limit": 12345,
                    "mtp_vocab_balanced": False,
                    "mtp_vocab_fallback": False,
                    "mmproj_host_weights": True,
                }
                for k, v in expect_saved.items():
                    self.assertEqual(saved.config[k], v, k)
            finally:
                dlg.close()

            # Round-trip: reopening the saved preset restores every live widget
            dlg2 = PresetEditorDialog(
                i18n, preset=saved, models=[model], devices=self._hetero_devices(),
                host_ram_available_mib=96 * 1024,
            )
            try:
                exp2 = dlg2.export_config()
                for k in ("extra_env", *expect_saved.keys()):
                    self.assertEqual(exp2[k], saved.config[k], k)
                self.assertEqual(dlg2.combo_mtp_vocab.currentData(), -1)
                self.assertEqual(dlg2.combo_kv_window.currentData(), "custom")
                self.assertFalse(dlg2.env_body.isVisibleTo(dlg2))
                i18n.set_language("en")
                self.assertIn("Advanced Env Overrides", dlg2.btn_env_toggle.text())
                self.assertIn("2 set", dlg2.lbl_env_count.text())
                self.assertIn("TOTAL", dlg2.lbl_moe_cache.text())
                self.assertEqual(dlg2.combo_mtp_vocab.itemText(0), "No limit")
            finally:
                dlg2.close()

    def test_preset_wizard_mmproj_host_weights_updates_locked_ram_and_export(self) -> None:
        from rdna_launcher.derive.budget import estimate_vram_budget
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_wizard import PresetWizardDialog

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model = self._vision_model(tmp)
            wiz = PresetWizardDialog(
                I18n("zh"), models=[model], devices=self._hetero_devices(),
                host_ram_available_mib=96 * 1024, allow_dxgi_fallback=False,
            )
            try:
                wiz.select_model(model)
                wiz.set_step(2)
                wiz.chk_mmproj.setChecked(True)
                self.assertTrue(wiz.row_mmproj_host.isVisibleTo(wiz))
                self.assertFalse(wiz.chk_mmproj_host.isChecked())
                ram_before = wiz.lbl_s3_tot_ram_val.text()
                vram_before = wiz.lbl_s3_tot_vram_val.text()
                wiz.chk_mmproj_host.setChecked(True)
                self.assertNotEqual(wiz.lbl_s3_tot_ram_val.text(), ram_before)
                self.assertNotEqual(wiz.lbl_s3_tot_vram_val.text(), vram_before)
                self.assertTrue(wiz.export_config()["mmproj_host_weights"])
                self.assertTrue(wiz.build_config().mmproj_host_weights)
                devs, cfg = wiz._build_step3_budget_config()
                assert cfg is not None
                self.assertTrue(cfg.mmproj_host_weights)
                # P2-R3: Step 3 locked RAM readout = KV RAM + MoE spill + mmproj host weights
                b = estimate_vram_budget(cfg, devs, model.info, host_ram_available_mib=96 * 1024)
                self.assertGreater(b.mmproj_host_mib, 0)
                locked = b.kv_ram_mib + b.estimated_host_spill_mib + b.mmproj_host_mib
                self.assertTrue(wiz.lbl_s3_tot_ram_val.text().startswith(f"{locked / 1024.0:.1f} / 96.0 GiB"))

                # Unchecking Vision hides the option and drops it from export
                wiz.chk_mmproj.setChecked(False)
                self.assertFalse(wiz.row_mmproj_host.isVisibleTo(wiz))
                self.assertFalse(wiz.export_config()["mmproj_host_weights"])
                # Wizard stays beginner-focused: no extra_env / moe-cache override controls
                self.assertFalse(hasattr(wiz, "spin_moe_cache"))
                self.assertFalse(hasattr(wiz, "btn_env_toggle"))
            finally:
                wiz.close()

    def test_p0_p1_i18n_keys_translated_in_both_languages(self) -> None:
        import re as _re

        from rdna_launcher.gui.i18n import STRINGS

        prefixes = ("opt.", "editor.env.", "editor.mtp.vocab", "editor.kv.window", "editor.moe.cache", "pwiz.step4.ram_mmproj")
        zh_new = {k for k in STRINGS["zh"] if k.startswith(prefixes)}
        en_new = {k for k in STRINGS["en"] if k.startswith(prefixes)}
        self.assertGreaterEqual(len(zh_new), 35)
        self.assertEqual(zh_new, en_new)
        cjk = _re.compile(r"[一-鿿]")
        for k in sorted(en_new):
            self.assertTrue(STRINGS["en"][k].strip(), k)
            self.assertIsNone(cjk.search(STRINGS["en"][k]), f"untranslated EN text for {k}")
            self.assertNotEqual(STRINGS["zh"][k], STRINGS["en"][k], f"zh not localized for {k}")

    def test_batch_a_onboarding_checklist_and_no_models_guard(self) -> None:
        from unittest import mock

        from rdna_launcher.core.presets import LauncherPreset
        from rdna_launcher.models.downloader import DownloadJobStatus

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, paths = self._make_window(tmp)
            try:
                vr = win.view_run
                # Initial state: no engine, no models, no presets -> checklist visible, step 1 highlighted
                self.assertFalse(vr.onboarding_card.isHidden())
                self.assertEqual(vr._onboarding_rows[0].frame.property("onboardingRow"), "current")
                self.assertEqual(vr._onboarding_rows[0].lbl_icon.text(), "●")
                self.assertEqual(vr._onboarding_rows[0].btn_action.property("variant"), "primary")
                self.assertEqual(vr._onboarding_rows[1].lbl_icon.text(), "○")
                self.assertEqual(vr._onboarding_rows[2].lbl_icon.text(), "○")
                self.assertTrue(vr._onboarding_rows[3].btn_action.isHidden())
                # Old orange warning label stays hidden
                self.assertTrue(vr.lbl_build_warn.isHidden())

                # Build progress & download progress update checklist status text
                win._on_build_runner_progress(1, 4, 45.0, "[stage]")
                self.assertIn("45%", vr._onboarding_rows[0].lbl_status.text())
                st_dl = DownloadJobStatus(
                    job_id="dl1",
                    label="Model",
                    repo_id="org/model",
                    target_dir=paths.models_dir / "m",
                    state="downloading",
                    files_total=1,
                    files_done=0,
                    current_file="m.gguf",
                    bytes_downloaded=370,
                    bytes_total=1000,
                    speed_bps=100.0,
                    error="",
                    created_at="2026-01-01T00:00:00Z",
                )
                win._on_download_job_updated(st_dl)
                self.assertIn("37%", vr._onboarding_rows[1].lbl_status.text())

                # navigate_requested switches pages cleanly
                vr._onboarding_rows[0].btn_action.click()
                self.assertEqual(win.stack.currentIndex(), 2)
                vr._onboarding_rows[1].btn_action.click()
                self.assertEqual(win.stack.currentIndex(), 1)
                win.set_page(0)

                # Clicking New Preset when no complete models exist must NOT open wizard
                with (
                    mock.patch.object(vr, "create_preset_wizard_dialog") as mock_wiz,
                    mock.patch("rdna_launcher.gui.view_run.QMessageBox") as mock_mb_cls,
                ):
                    fake_box = mock_mb_cls.return_value
                    go_btn = object()
                    cancel_btn = object()
                    fake_box.addButton.side_effect = [go_btn, cancel_btn]
                    fake_box.clickedButton.return_value = go_btn
                    res = vr.open_new_preset_wizard()
                    self.assertIsNone(res)
                    mock_wiz.assert_not_called()
                    self.assertEqual(win.stack.currentIndex(), 1)

                # Satisfy engine -> step 2 becomes current
                vr.set_executable_state("llama-server.exe", True, "v1.0-gfx1201")
                self.assertEqual(vr._onboarding_rows[0].lbl_icon.text(), "✓")
                self.assertIn("v1.0-gfx1201", vr._onboarding_rows[0].lbl_status.text())
                self.assertEqual(vr._onboarding_rows[1].frame.property("onboardingRow"), "current")

                # Satisfy model -> step 3 becomes current
                model = _make_sample_model(tmp)
                vr.set_models([model])
                self.assertEqual(vr._onboarding_rows[1].lbl_icon.text(), "✓")
                self.assertEqual(vr._onboarding_rows[2].frame.property("onboardingRow"), "current")

                # Satisfy preset -> all 3 prerequisite steps done -> checklist auto-hides
                preset = LauncherPreset(id="p1", name="P1", config={"model_path": str(model.primary_path)})
                vr.set_presets([preset])
                self.assertTrue(vr.onboarding_card.isHidden())

                # Deleting all presets makes checklist reappear immediately
                vr.set_presets([])
                self.assertFalse(vr.onboarding_card.isHidden())
                self.assertEqual(vr._onboarding_rows[2].frame.property("onboardingRow"), "current")
            finally:
                win.quit_application()

    def test_batch_a_health_probe_ready_banner_and_tray(self) -> None:
        import time
        from unittest import mock

        from rdna_launcher.core.presets import LauncherPreset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, _ = self._make_window(tmp)
            try:
                model = _make_sample_model(tmp)
                preset = LauncherPreset(
                    id="p1",
                    name="P1",
                    config={"model_path": str(model.primary_path), "host": "0.0.0.0", "port": 8091},
                )
                vr = win.view_run
                vr.set_models([model])
                vr.set_presets([preset])
                vr.set_active_preset_id("p1")

                # Verify 0.0.0.0 normalizes to 127.0.0.1 for probing and chat URL
                self.assertEqual(win._current_probe_host_port(), ("127.0.0.1", 8091))
                self.assertTrue(vr.chat_url().endswith("127.0.0.1:8091/"))

                # 1) Server transitions to running, health probe not yet ok -> loading state
                with mock.patch(
                    "rdna_launcher.gui.main_window.LlamaServerManager.probe_health",
                    return_value={"ok": False, "status": 503},
                ) as mock_probe:
                    win._on_server_state_changed("running")
                    deadline = time.monotonic() + 3.0
                    while win._health_probe_in_flight and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.01)
                    self.app.processEvents()
                    self.assertGreaterEqual(mock_probe.call_count, 1)
                    self.assertFalse(win._server_ready)
                    self.assertEqual(win.badge_server.property("pill"), "warn")
                    self.assertIn("加载模型中", win.badge_server.text())
                    self.assertEqual(win._tray_status(), "starting")
                    self.assertFalse(win.tray_controller.act_open_chat.isEnabled())
                    self.assertTrue(vr.ready_banner.isHidden())
                    self.assertTrue(win._health_probe_timer.isActive())

                # 2) Next health probe succeeds -> ready state, timer stops, banner shown, tray enabled
                with mock.patch(
                    "rdna_launcher.gui.main_window.LlamaServerManager.probe_health",
                    return_value={"ok": True, "status": 200},
                ):
                    win._poll_server_health()
                    deadline = time.monotonic() + 3.0
                    while not win._server_ready and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.01)
                    self.app.processEvents()
                    self.assertTrue(win._server_ready)
                    self.assertFalse(win._health_probe_timer.isActive())
                    self.assertEqual(win.badge_server.property("pill"), "ok")
                    self.assertIn("已就绪", win.badge_server.text())
                    self.assertEqual(win._tray_status(), "running")
                    self.assertTrue(win.tray_controller.act_open_chat.isEnabled())
                    self.assertFalse(vr.ready_banner.isHidden())
                    self.assertIn("127.0.0.1:8091/v1", vr.lbl_ready_hint.text())
                    self.assertFalse(vr._onboarding_rows[3].btn_action.isHidden())

                # 3) Server stops -> ready cleared, banner hidden, tray open_chat disabled
                win._on_server_state_changed("stopped")
                self.assertFalse(win._server_ready)
                self.assertFalse(win._health_probe_timer.isActive())
                self.assertTrue(vr.ready_banner.isHidden())
                self.assertFalse(win.tray_controller.act_open_chat.isEnabled())
            finally:
                win.quit_application()

    def test_batch_a_clickable_badges_and_collapsible_logs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            win, _ = self._make_window(Path(td))
            try:
                # Top badges are clickable and navigate cleanly
                self.assertIn("引擎：未安装", win.badge_build.text())
                self.assertTrue(bool(win.badge_build.toolTip().strip()))
                self.assertTrue(bool(win.badge_server.toolTip().strip()))

                win.badge_build.click()
                self.assertEqual(win.stack.currentIndex(), 2)
                win.badge_server.click()
                self.assertEqual(win.stack.currentIndex(), 0)

                # English wording check
                win.i18n.set_language("en")
                self.assertEqual(win.badge_build.text(), "Engine: not installed")
                win.i18n.set_language("zh")

                # Logs placeholder & collapsible drawer
                vr = win.view_run
                self.assertTrue(bool(vr.txt_logs.placeholderText().strip()))
                self.assertIn("运行日志", vr.txt_logs.placeholderText())
                # Collapsed by default when stopped and empty
                self.assertTrue(vr.txt_logs.isHidden())
                self.assertFalse(vr.btn_toggle_logs.isChecked())

                # Manual toggle expands & collapses
                vr.btn_toggle_logs.click()
                self.assertFalse(vr.txt_logs.isHidden())
                vr.btn_toggle_logs.click()
                self.assertTrue(vr.txt_logs.isHidden())

                # Starting server auto-expands logs
                vr.set_server_state("starting")
                self.assertFalse(vr.txt_logs.isHidden())
                self.assertTrue(vr.btn_toggle_logs.isChecked())
            finally:
                win.quit_application()

    def test_wizard_batch_b_order_i18n_autobuild_and_disk_check(self) -> None:
        from unittest import mock

        from PySide6.QtWidgets import QMessageBox

        from rdna_launcher.builder.toolchain import ToolStatus, ToolchainReport
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.view_models import ModelLibraryView
        from rdna_launcher.gui.wizard import FirstRunWizard
        from rdna_launcher.models.downloader import query_free_disk_bytes

        # 1. Step 0 is language/theme; switching language translates wizard immediately without mutating main I18n
        main_i18n = I18n("zh")
        wiz = FirstRunWizard(main_i18n, initial_language="zh", initial_theme="dark", probe_toolchain=False)
        try:
            self.assertEqual(wiz.stack.currentIndex(), 0)
            self.assertEqual(wiz.step_pills[0].text(), "1 · 语言与外观")
            self.assertEqual(wiz.combo_theme.itemText(0), "深色")
            self.assertEqual(wiz.combo_theme.itemText(1), "浅色")
            self.assertEqual(wiz.btn_ed_official.text(), "官方版")
            self.assertEqual(wiz.btn_ed_uncensored.text(), "无审查版")
            self.assertIn("Heretic", wiz.btn_ed_uncensored.toolTip())
            self.assertTrue(wiz.ext_body.isHidden())
            self.assertTrue(wiz.ext_guide.isHidden())

            # Switch language to English inside wizard
            wiz.combo_lang.setCurrentIndex(wiz.combo_lang.findData("en"))
            self.assertEqual(wiz.selected_language, "en")
            self.assertEqual(wiz.step_pills[0].text(), "1 · Language & Theme")
            self.assertEqual(wiz.combo_theme.itemText(0), "Dark")
            self.assertEqual(wiz.combo_theme.itemText(1), "Light")
            self.assertEqual(wiz.btn_ed_official.text(), "Official")
            self.assertEqual(wiz.btn_ed_uncensored.text(), "Uncensored")
            # Cancel must NOT leak language change to main I18n
            wiz.reject()
            self.assertEqual(main_i18n.language, "zh")
        finally:
            wiz.close()

        # 2. Initial external model roots auto-expands external folder block
        wiz_ext = FirstRunWizard(
            I18n("zh"),
            initial_model_roots=[r"D:\MyModels"],
            probe_toolchain=False,
        )
        try:
            self.assertFalse(wiz_ext.ext_body.isHidden())
            self.assertTrue(wiz_ext.ext_guide.isHidden())
        finally:
            wiz_ext.close()

        # 3. Auto-build defaults to True; incomplete toolchain keeps it checked & enabled (U2 one-click setup)
        wiz_tc = FirstRunWizard(I18n("zh"), probe_toolchain=False)
        try:
            self.assertTrue(wiz_tc.chk_auto_start_build.isChecked())
            self.assertTrue(wiz_tc.chk_auto_start_build.isEnabled())
            tc_incomplete = ToolchainReport(
                ready=False,
                items=[
                    ToolStatus("cmake", "missing", fix_zh="pip install cmake"),
                    ToolStatus("windows_sdk_mt_rc", "missing", fix_zh="安装 Windows SDK"),
                ],
            )
            wiz_tc.apply_toolchain_report(tc_incomplete)
            self.assertTrue(wiz_tc.chk_auto_start_build.isChecked())
            self.assertTrue(wiz_tc.chk_auto_start_build.isEnabled())
            self.assertIn("管理员确认", wiz_tc.lbl_auto_build_hint.text())
            self.assertIn("自动下载安装", wiz_tc.lbl_tc_status.text())

            # When toolchain becomes ready (and user hasn't manually unchecked), it stays checked
            tc_ready = ToolchainReport(ready=True, items=[ToolStatus("cmake", "ok")])
            wiz_tc.apply_toolchain_report(tc_ready)
            self.assertTrue(wiz_tc.chk_auto_start_build.isEnabled())
            self.assertTrue(wiz_tc.chk_auto_start_build.isChecked())

            # If user manually unchecks, a subsequent ready report preserves user choice
            wiz_tc.chk_auto_start_build.click()
            self.assertFalse(wiz_tc.chk_auto_start_build.isChecked())
            wiz_tc.apply_toolchain_report(tc_ready)
            self.assertFalse(wiz_tc.chk_auto_start_build.isChecked())
        finally:
            wiz_tc.close()

        # 4. Disk space check in wizard: insufficient space shows red warning and blocks finish
        with tempfile.TemporaryDirectory() as td:
            nonexistent_sub = Path(td) / "a" / "b" / "models"
            self.assertIsNotNone(query_free_disk_bytes(nonexistent_sub))
            wiz_disk = FirstRunWizard(I18n("zh"), models_dir=None, probe_toolchain=False)
            try:
                wiz_disk._next_step()
                wiz_disk._next_step()
                self.assertEqual(wiz_disk.stack.currentIndex(), 2)
                self.assertEqual(wiz_disk.btn_next.text(), "开始准备")
                self.assertIn("完成后将会", wiz_disk.lbl_summary_title.text())

                # Simulate only 5 GiB free for a ~30+ GiB model
                wiz_disk.apply_free_disk_bytes(5 * 1024 ** 3)
                self.assertFalse(wiz_disk.lbl_disk_free.isHidden())
                self.assertFalse(wiz_disk.lbl_disk_warn.isHidden())
                self.assertIn("磁盘空间不足", wiz_disk.lbl_disk_warn.text())
                self.assertFalse(wiz_disk.btn_next.isEnabled())
                with mock.patch.object(wiz_disk, "accept") as mock_acc:
                    wiz_disk._next_step()
                    self.assertEqual(mock_acc.call_count, 0)

                # Unchecking start_now unblocks finish
                wiz_disk.chk_start_now.setChecked(False)
                self.assertTrue(wiz_disk.btn_next.isEnabled())
                with mock.patch.object(wiz_disk, "accept") as mock_acc:
                    wiz_disk._next_step()
                    self.assertEqual(mock_acc.call_count, 1)
            finally:
                wiz_disk.close()

            # 5. ModelLibraryView disk space warning confirmation (No cancels, Yes proceeds)
            vm = ModelLibraryView(I18n("zh"), models_dir=nonexistent_sub)
            try:
                emitted: list[object] = []
                vm.download_requested.connect(emitted.append)
                with (
                    mock.patch("rdna_launcher.gui.view_models.query_free_disk_bytes", return_value=2 * 1024 ** 3),
                    mock.patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.No) as m_no,
                ):
                    vm._emit_catalog_download()
                    self.assertEqual(m_no.call_count, 1)
                    self.assertEqual(len(emitted), 0)

                with (
                    mock.patch("rdna_launcher.gui.view_models.query_free_disk_bytes", return_value=2 * 1024 ** 3),
                    mock.patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Yes) as m_yes,
                ):
                    vm._emit_catalog_download()
                    self.assertEqual(m_yes.call_count, 1)
                    self.assertEqual(len(emitted), 1)
            finally:
                vm.close()

    def test_builder_batch_b_friendly_names_guide_cards_and_disable_button(self) -> None:
        from rdna_launcher.builder.toolchain import ToolStatus, ToolchainReport
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.view_builder import BuildCenterView, format_missing_toolchain_items

        # 1. Real toolchain.py check item names map to friendly ZH & EN names
        real_items = [
            ToolStatus("rocm_sdk", "missing", fix_zh="安装 ROCm SDK", fix_en="Install ROCm SDK"),
            ToolStatus("rocm_sdk_libraries", "missing", fix_zh="安装 libraries", fix_en="Install libraries"),
            ToolStatus("clang", "missing", fix_zh="检查 clang", fix_en="Check clang"),
            ToolStatus("cmake", "missing", fix_zh="pip install cmake", fix_en="pip install cmake"),
            ToolStatus("ninja", "missing", fix_zh="pip install ninja", fix_en="pip install ninja"),
            ToolStatus("git", "missing", fix_zh="安装 Git", fix_en="Install Git"),
            ToolStatus("vs_buildtools", "missing", fix_zh="安装 VS", fix_en="Install VS"),
            ToolStatus("windows_sdk_mt_rc", "missing", fix_zh="安装 Windows SDK", fix_en="Install Windows SDK"),
        ]
        rep = ToolchainReport(ready=False, items=real_items)
        zh_names = [n for n, _ in format_missing_toolchain_items(rep, is_zh=True)]
        en_names = [n for n, _ in format_missing_toolchain_items(rep, is_zh=False)]
        for raw_key in ("rocm_sdk", "rocm_sdk_libraries", "vs_buildtools", "windows_sdk_mt_rc"):
            self.assertNotIn(raw_key, zh_names)
            self.assertNotIn(raw_key, en_names)
        self.assertIn("ROCm（TheRock）Python SDK", zh_names)
        self.assertIn("Windows SDK", zh_names)
        self.assertIn("CMake", en_names)
        self.assertIn("Visual Studio Build Tools", en_names)

        # 2. BuildCenterView keeps hero button enabled when incomplete (U2 one-click prepare & build)
        repo_root = Path(__file__).resolve().parents[1]
        vb = BuildCenterView(I18n("zh"), repo_root=repo_root)
        try:
            # Before toolchain report arrives, button remains clickable
            self.assertTrue(vb.btn_start_build.isEnabled())
            self.assertTrue(vb.lbl_build_blocked_hint.isHidden())

            tc_miss = ToolchainReport(
                ready=False,
                items=[
                    ToolStatus("cmake", "missing", fix_zh="pip install cmake"),
                    ToolStatus("windows_sdk_mt_rc", "missing", fix_zh="安装 Windows SDK"),
                ],
            )
            vb.set_toolchain(tc_miss)
            self.assertTrue(vb.btn_start_build.isEnabled())
            self.assertEqual(vb.btn_start_build.text(), vb._i18n.tr("builder.prepare_and_build"))
            self.assertTrue(vb.lbl_build_blocked_hint.isHidden())
            self.assertFalse(vb.btn_toggle_manual_install.isHidden())
            self.assertTrue(vb.manual_install_panel.isHidden())
            self.assertEqual(len(vb._missing_item_rows), 2)
            self.assertFalse(vb.btn_open_build_docs.isHidden())

            # Ready switches button back to builder.start and hides manual install toggle
            vb.set_toolchain(ToolchainReport(ready=True, items=[ToolStatus("cmake", "ok")]))
            self.assertTrue(vb.btn_start_build.isEnabled())
            self.assertEqual(vb.btn_start_build.text(), vb._i18n.tr("builder.start"))
            self.assertTrue(vb.lbl_build_blocked_hint.isHidden())
            self.assertTrue(vb.btn_toggle_manual_install.isHidden())
            self.assertTrue(vb.callout_missing_env.isHidden())
        finally:
            vb.close()

    def test_batch_c_budget_verdict_banner_and_quant_badges(self) -> None:
        from rdna_launcher.derive.types import VramBudget
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.preset_wizard import (
            BudgetVerdictBanner,
            PresetWizardDialog,
            compute_quant_recommendations,
            resolve_budget_verdict,
        )
        from rdna_launcher.hardware.devices import HipDevice
        from rdna_launcher.models.gguf import GgufInfo
        from rdna_launcher.models.library import ModelEntry

        def _mk_budget(**kw: object) -> VramBudget:
            defaults: dict[str, object] = dict(
                total_vram_mib=32768,
                usable_vram_mib=30000,
                per_card_reserve_mib=1024,
                model_weights_mib=18000,
                kv_cache_mib=2000,
                compute_scratch_mib=1000,
                mtp_overhead_mib=0,
                mmproj_overhead_mib=0,
                estimated_total_mib=21000,
                headroom_mib=9000,
                host_ram_available_mib=65536,
                estimated_host_spill_mib=0,
                fit_mode="full_vram",
            )
            defaults.update(kw)
            return VramBudget(**defaults)  # type: ignore[arg-type]

        # 1. Pure resolve_budget_verdict across all 4 states (zh & en)
        for lang in ("zh", "en"):
            i18n = I18n(lang)
            t = i18n.tr
            title_ok, advice_ok, tone_ok = resolve_budget_verdict(
                _mk_budget(fit_mode="full_vram"),
                t,
            )
            self.assertEqual(tone_ok, "ok")
            self.assertTrue(title_ok.strip())
            self.assertTrue(advice_ok.strip())

            title_spill, advice_spill, tone_spill = resolve_budget_verdict(
                _mk_budget(
                    fit_mode="moe_spill",
                    moe_spill_active=True,
                    estimated_host_spill_mib=12 * 1024,
                ),
                t,
            )
            self.assertEqual(tone_spill, "warn")
            self.assertTrue(title_spill.strip())
            self.assertTrue(advice_spill.strip())

            title_tight, advice_tight, tone_tight = resolve_budget_verdict(
                _mk_budget(fit_mode="full_vram", wddm_shared_risk=True),
                t,
            )
            self.assertEqual(tone_tight, "warn")
            self.assertTrue(title_tight.strip())
            self.assertTrue(advice_tight.strip())

            title_oom, advice_oom, tone_oom = resolve_budget_verdict(
                _mk_budget(fit_mode="oom_risk", host_ram_overflow=True),
                t,
            )
            self.assertEqual(tone_oom, "error")
            self.assertTrue(title_oom.strip())
            self.assertTrue(advice_oom.strip())

            banner = BudgetVerdictBanner()
            try:
                banner.update_verdict(_mk_budget(fit_mode="oom_risk"), t)
                self.assertEqual(banner.property("verdictBanner"), "error")
                self.assertFalse(banner.lbl_advice.isHidden())
                banner.update_verdict(_mk_budget(fit_mode="full_vram"), t)
                self.assertEqual(banner.property("verdictBanner"), "ok")
                self.assertFalse(banner.lbl_advice.isHidden())
            finally:
                banner.close()

        # 2. Pure compute_quant_recommendations
        # 32 GiB VRAM (~27.2 GiB 85% threshold): Q4 (18 GiB) & Q6 (24 GiB) fit, Q8 (35 GiB) spills -> Q6 recommended
        recs = compute_quant_recommendations(
            {
                "Q4_K_M": int(18 * 1024 ** 3),
                "Q6_K": int(24 * 1024 ** 3),
                "Q8_0": int(35 * 1024 ** 3),
            },
            32768,
        )
        self.assertEqual(recs["Q4_K_M"], ("fast", False))
        self.assertEqual(recs["Q6_K"], ("fast", True))
        self.assertEqual(recs["Q8_0"], ("ram", False))

        # None fit -> smallest gets recommended
        recs_none = compute_quant_recommendations(
            {"Q4_K_M": int(20 * 1024 ** 3), "Q8_0": int(36 * 1024 ** 3)},
            16384,
        )
        self.assertEqual(recs_none["Q4_K_M"], ("ram", True))
        self.assertEqual(recs_none["Q8_0"], ("ram", False))

        # Unavailable / 0 VRAM -> empty dict
        self.assertEqual(compute_quant_recommendations({"Q4_K_M": 10 * 1024 ** 3}, 0), {})

        # 3. Step 1 quant badges + Step 3/4 & PresetEditor shared BudgetVerdictBanner
        def _mk_entry(quant: str, gb: float) -> ModelEntry:
            p = Path(f"/models/Fam/Fam-{quant}.gguf")
            b = int(gb * 1024 ** 3)
            info = GgufInfo(
                path=p,
                architecture="qwen3moe",
                block_count=40,
                context_length=262144,
                embedding_length=2048,
                head_count=16,
                head_count_kv=2,
                key_length=128,
                value_length=128,
                is_moe=True,
                quant_label=quant,
                dense_and_emb_bytes=int(gb * 0.2 * 1024 ** 3),
                expert_bytes=int(gb * 0.8 * 1024 ** 3),
                total_size_bytes=b,
            )
            return ModelEntry(
                model_id=f"m-{quant}",
                display_name="TestFam",
                family_name="TestFam",
                edition="official",
                quant_label=quant,
                primary_path=p,
                directory=p.parent,
                shards=[p],
                shard_count=1,
                complete=True,
                missing_indices=[],
                total_size_bytes=b,
                info=info,
                tags=["moe"],
            )

        models = [_mk_entry("Q4_K_M", 18.0), _mk_entry("Q6_K", 24.0), _mk_entry("Q8_0", 35.0)]
        devs = [HipDevice(id="ROCm0", index=0, name="R9700", arch="gfx1201", vram_total_mib=32768, vram_free_mib=31000)]

        wiz = PresetWizardDialog(
            I18n("zh"), models=models, devices=devs, host_ram_available_mib=128 * 1024, allow_dxgi_fallback=False,
        )
        try:
            self.assertIn("速度最快", wiz._quant_buttons["Q4_K_M"].text())
            self.assertIn("推荐", wiz._quant_buttons["Q6_K"].text())
            self.assertIn("速度最快", wiz._quant_buttons["Q6_K"].text())
            self.assertIn("需借用内存", wiz._quant_buttons["Q8_0"].text())
            self.assertNotIn("推荐", wiz._quant_buttons["Q8_0"].text())

            wiz.set_step(2)
            self.assertIsInstance(wiz.s3_verdict_banner, BudgetVerdictBanner)
            self.assertTrue(wiz.s3_verdict_banner.lbl_title.text().strip())
            wiz.set_step(3)
            self.assertIsInstance(wiz.s4_verdict_banner, BudgetVerdictBanner)
            self.assertTrue(wiz.s4_verdict_banner.lbl_title.text().strip())
        finally:
            wiz.close()

        # Placeholder/no devices -> no quant badges shown
        wiz_no_gpu = PresetWizardDialog(
            I18n("zh"), models=models, devices=[], host_ram_available_mib=128 * 1024, allow_dxgi_fallback=False,
        )
        try:
            for btn in wiz_no_gpu._quant_buttons.values():
                self.assertNotIn("速度最快", btn.text())
                self.assertNotIn("需借用内存", btn.text())
                self.assertNotIn("推荐", btn.text())
        finally:
            wiz_no_gpu.close()

        ed = PresetEditorDialog(I18n("zh"), models=models, devices=devs, host_ram_available_mib=128 * 1024)
        try:
            self.assertIsInstance(ed.verdict_banner, BudgetVerdictBanner)
            self.assertTrue(ed.verdict_banner.lbl_title.text().strip())
        finally:
            ed.close()

    def test_batch_c_diagnostics_initial_state_and_loading(self) -> None:
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.view_diagnostics import DiagnosticsView

        i18n = I18n("zh")
        vd = DiagnosticsView(i18n)
        try:
            # Before diagnostics run: must show diag.not_run, NOT diag.no_issues
            self.assertEqual(vd.txt_diag.toPlainText(), i18n.tr("diag.not_run"))
            self.assertNotEqual(vd.txt_diag.toPlainText(), i18n.tr("diag.no_issues"))
            self.assertEqual(vd.lbl_ram_val.text(), i18n.tr("diag.loading"))
            self.assertEqual(vd.lbl_host_info.text(), i18n.tr("diag.loading"))

            # Switching language updates initial placeholders cleanly
            i18n.set_language("en")
            self.assertEqual(vd.txt_diag.toPlainText(), i18n.tr("diag.not_run"))
            self.assertEqual(vd.lbl_ram_val.text(), i18n.tr("diag.loading"))
            self.assertEqual(vd.lbl_host_info.text(), i18n.tr("diag.loading"))

            # After explicitly running diagnostics with empty items -> diag.no_issues
            vd.set_diagnosis_items([])
            self.assertEqual(vd.txt_diag.toPlainText(), i18n.tr("diag.no_issues"))
            i18n.set_language("zh")
            self.assertEqual(vd.txt_diag.toPlainText(), i18n.tr("diag.no_issues"))
        finally:
            vd.close()

    def test_batch_c_tooltips_and_settings_advanced_card(self) -> None:
        from rdna_launcher.core.presets import LauncherPreset
        from rdna_launcher.gui.i18n import STRINGS, I18n
        from rdna_launcher.gui.preset_editor import PresetEditorDialog
        from rdna_launcher.gui.wizard import FirstRunWizard

        # No leftover '构建快照' in i18n
        for k, v in STRINGS["zh"].items():
            self.assertNotIn("构建快照", v, f"Leftover 构建快照 in {k}")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            win, _ = self._make_window(tmp)
            try:
                # MainWindow nav & top bar tooltips
                for btn in win.nav_buttons:
                    self.assertTrue(btn.toolTip().strip())
                self.assertTrue(win.btn_lang.toolTip().strip())
                self.assertTrue(win.btn_theme.toolTip().strip())
                self.assertIn("专用显存", win.mini_bar_ded.toolTip())
                self.assertIn("专用显存", win.mini_bar_shared.toolTip())

                # RunConsole tooltips
                vr = win.view_run
                model = _make_sample_model(tmp)
                vr.set_models([model])
                p1 = LauncherPreset(id="p1", name="P1", config={"model_path": str(model.primary_path)})
                vr.set_presets([p1])
                for w in (vr.btn_new_preset, vr.btn_copy_api, vr.btn_diag_logs, vr.btn_clear_logs):
                    self.assertTrue(w.toolTip().strip())
                rw = vr._row_widgets["p1"]
                self.assertTrue(rw.btn_start_stop.toolTip().strip())
                self.assertTrue(rw.btn_edit.toolTip().strip())

                # ModelLibrary tooltips
                vm = win.view_models
                for w in (
                    vm.btn_ed_official, vm.btn_ed_uncensored, vm.combo_mirror,
                    vm.btn_start_dl, vm.btn_fetch_repo, vm.btn_add_root,
                    vm.btn_remove_root, vm.btn_rescan, vm.btn_load,
                ):
                    self.assertTrue(w.toolTip().strip())
                self.assertIn("Heretic", vm.btn_ed_uncensored.toolTip())

                # Diagnostics tooltips
                vd = win.view_diagnostics
                self.assertTrue(vd.btn_diag.toolTip().strip())
                self.assertIn("llama-server.exe", vd.btn_sweep.toolTip())

                # Settings tooltips + bottom Advanced card with muted note
                vs = win.view_settings
                self.assertEqual(vs.lbl_c_tc.text(), "高级")
                self.assertEqual(vs.lbl_tc_note.text(), "一般不需要修改")
                for w in (
                    vs.btn_open_data, vs.combo_theme, vs.combo_lang,
                    vs.chk_min_tray, vs.chk_start_min, vs.chk_proxy,
                    vs.edit_proxy_url, vs.edit_rocm_py, vs.btn_reopen_wiz,
                ):
                    self.assertTrue(w.toolTip().strip())

                # Language switch zh -> en refreshes tooltips across views
                zh_nav0 = win.nav_buttons[0].toolTip()
                zh_diag_tip = vd.btn_diag.toolTip()
                zh_settings_note = vs.lbl_tc_note.text()
                win.i18n.set_language("en")
                self.assertNotEqual(win.nav_buttons[0].toolTip(), zh_nav0)
                self.assertNotEqual(vd.btn_diag.toolTip(), zh_diag_tip)
                self.assertNotEqual(vs.lbl_tc_note.text(), zh_settings_note)
                self.assertEqual(vs.lbl_c_tc.text(), "Advanced")
                self.assertIn("VRAM", win.mini_bar_ded.toolTip())
            finally:
                win.quit_application()

            # FirstRunWizard & PresetEditor tooltips
            wiz = FirstRunWizard(I18n("zh"), probe_toolchain=False)
            try:
                for w in (
                    wiz.combo_lang, wiz.combo_theme, wiz.chk_tray,
                    wiz.radio_self_build, wiz.chk_auto_start_build,
                    wiz.btn_toggle_import, wiz.btn_browse_bin,
                    wiz.radio_download, wiz.combo_family, wiz.combo_variant,
                    wiz.combo_quant, wiz.combo_mirror, wiz.chk_start_now,
                    wiz.radio_external,
                ):
                    self.assertTrue(w.toolTip().strip())
            finally:
                wiz.close()

            ed = PresetEditorDialog(I18n("zh"), models=[], devices=[])
            try:
                for w in (
                    ed.edit_name, ed.combo_model, ed.chk_mmproj, ed.btn_refresh_gpu,
                    ed.combo_split_mode, ed.edit_tensor_split, ed.combo_moe_mode,
                    ed.combo_lme_mode, ed.spin_lme_gib, ed.combo_heatmap,
                    ed.combo_seed, ed.spin_ncmoe, ed.spin_batch, ed.spin_ubatch,
                    ed.chk_mtp, ed.chk_mtp_adaptive, ed.combo_kv, ed.spin_ctx,
                    ed.spin_np, ed.chk_kv_unified, ed.chk_kv_pool, ed.edit_host, ed.spin_port,
                ):
                    self.assertTrue(w.toolTip().strip())
            finally:
                ed.close()

    def test_revise1_p1_1_stale_health_probe_does_not_mark_new_server_ready(self) -> None:
        import threading
        import time
        from unittest import mock

        from rdna_launcher.core.presets import LauncherPreset
        from rdna_launcher.derive.types import LaunchConfig

        with tempfile.TemporaryDirectory() as td:
            win, _ = self._make_window(Path(td))
            try:
                p_a = LauncherPreset(
                    id="p-a",
                    name="Preset A",
                    config={"model_path": r"D:\m\a.gguf", "host": "127.0.0.1", "port": 8091},
                )
                p_b = LauncherPreset(
                    id="p-b",
                    name="Preset B",
                    config={"model_path": r"D:\m\b.gguf", "host": "127.0.0.1", "port": 8092},
                )
                win.view_run.set_presets([p_a, p_b], selected_id="p-a")
                win.view_run.set_active_preset_id("p-a")

                # 1) A's probe hangs -> A stopped -> B running -> single in-flight probe enforced,
                #    then A's stale OK arrives -> does NOT mark B ready and immediately schedules B
                entered_a = threading.Event()
                release_a = threading.Event()
                entered_b = threading.Event()
                release_b = threading.Event()
                lock_1 = threading.Lock()
                call_idx = 0
                active_1 = 0
                max_concurrent_1 = 0

                def _fake_probe(host: str, port: int) -> dict[str, object]:
                    nonlocal call_idx, active_1, max_concurrent_1
                    with lock_1:
                        call_idx += 1
                        idx = call_idx
                        active_1 += 1
                        if active_1 > max_concurrent_1:
                            max_concurrent_1 = active_1
                    try:
                        if idx == 1:
                            entered_a.set()
                            release_a.wait(timeout=3.0)
                            return {"ok": True, "status": 200}
                        entered_b.set()
                        release_b.wait(timeout=3.0)
                        return {"ok": True, "status": 200}
                    finally:
                        with lock_1:
                            active_1 -= 1

                with mock.patch(
                    "rdna_launcher.gui.main_window.LlamaServerManager.probe_health",
                    side_effect=_fake_probe,
                ):
                    try:
                        win._on_server_state_changed("running")
                        self.assertTrue(entered_a.wait(timeout=2.0))
                        # Server A stops, Server B starts and enters running while Probe A is still blocked
                        win._on_server_state_changed("stopped")
                        win._on_server_state_changed("running")
                        win._health_probe_timer.setInterval(60_000)
                        for _ in range(10):
                            self.app.processEvents()
                            time.sleep(0.01)
                        # Physical single-flight: Probe B must not start until Probe A returns
                        self.assertFalse(entered_b.is_set())
                        self.assertEqual(max_concurrent_1, 1)

                        # Release stale Probe A -> must NOT mark B ready, and must immediately schedule Probe B
                        release_a.set()
                        deadline = time.monotonic() + 2.0
                        while not entered_b.is_set() and time.monotonic() < deadline:
                            self.app.processEvents()
                            time.sleep(0.01)
                        self.assertTrue(entered_b.is_set())
                        self.assertFalse(win._server_ready)
                        self.assertTrue(win._health_probe_timer.isActive())
                        self.assertTrue(win._health_probe_in_flight)
                        self.assertEqual(max_concurrent_1, 1)

                        # Release Probe B -> now B becomes ready
                        release_b.set()
                        deadline = time.monotonic() + 3.0
                        while not win._server_ready and time.monotonic() < deadline:
                            self.app.processEvents()
                            time.sleep(0.01)
                        self.assertTrue(win._server_ready)
                        self.assertFalse(win._health_probe_timer.isActive())
                        self.assertEqual(max_concurrent_1, 1)
                    finally:
                        release_a.set()
                        release_b.set()

                # 2) Preset switch changes port 8091 -> 8092 while 8091 probe is blocked:
                #    no 2nd concurrent probe, then releasing 8091 immediately probes 8092 and 8092 marks ready
                win._on_server_state_changed("stopped")
                win.view_run.set_active_preset_id("p-a")
                entered_8091 = threading.Event()
                release_8091 = threading.Event()
                entered_8092 = threading.Event()
                release_8092 = threading.Event()
                lock_2 = threading.Lock()
                calls_2: list[tuple[str, int]] = []
                active_2 = 0
                max_concurrent_2 = 0

                def _fake_probe_port(host: str, port: int) -> dict[str, object]:
                    nonlocal active_2, max_concurrent_2
                    with lock_2:
                        calls_2.append((host, port))
                        active_2 += 1
                        if active_2 > max_concurrent_2:
                            max_concurrent_2 = active_2
                    try:
                        if port == 8091:
                            entered_8091.set()
                            release_8091.wait(timeout=3.0)
                            return {"ok": True, "status": 200}
                        if port == 8092:
                            entered_8092.set()
                            release_8092.wait(timeout=3.0)
                            return {"ok": True, "status": 200}
                        return {"ok": False, "status": 503}
                    finally:
                        with lock_2:
                            active_2 -= 1

                with mock.patch(
                    "rdna_launcher.gui.main_window.LlamaServerManager.probe_health",
                    side_effect=_fake_probe_port,
                ):
                    try:
                        win._on_server_state_changed("running")
                        win._health_probe_timer.setInterval(60_000)
                        self.assertTrue(entered_8091.wait(timeout=2.0))

                        # Switch active preset to port 8092 and explicitly poll while 8091 is blocked
                        win.view_run.set_active_preset_id("p-b")
                        win._poll_server_health()
                        for _ in range(10):
                            self.app.processEvents()
                            time.sleep(0.01)
                        self.assertFalse(entered_8092.is_set())
                        self.assertEqual(max_concurrent_2, 1)
                        self.assertEqual(calls_2, [("127.0.0.1", 8091)])

                        # Release 8091 -> its OK result must NOT mark ready; 8092 must be probed immediately
                        release_8091.set()
                        deadline = time.monotonic() + 2.0
                        while not entered_8092.is_set() and time.monotonic() < deadline:
                            self.app.processEvents()
                            time.sleep(0.01)
                        self.assertTrue(entered_8092.is_set())
                        self.assertIn(("127.0.0.1", 8092), calls_2)
                        self.assertFalse(win._server_ready)
                        self.assertTrue(win._health_probe_timer.isActive())
                        self.assertEqual(max_concurrent_2, 1)

                        # Release 8092 -> now new port marks server ready
                        release_8092.set()
                        deadline = time.monotonic() + 3.0
                        while not win._server_ready and time.monotonic() < deadline:
                            self.app.processEvents()
                            time.sleep(0.01)
                        self.assertTrue(win._server_ready)
                        self.assertFalse(win._health_probe_timer.isActive())
                        self.assertEqual(max_concurrent_2, 1)
                        self.assertEqual(calls_2, [("127.0.0.1", 8091), ("127.0.0.1", 8092)])
                    finally:
                        release_8091.set()
                        release_8092.set()
            finally:
                win.quit_application()

    def test_revise1_p1_2_budget_verdict_distinguishes_vram_ram_and_both_oom(self) -> None:
        from rdna_launcher.derive.budget import estimate_vram_budget
        from rdna_launcher.derive.types import LaunchConfig, VramBudget
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.preset_wizard import BudgetVerdictBanner, resolve_budget_verdict
        from rdna_launcher.hardware.devices import HipDevice
        from rdna_launcher.models.gguf import GgufInfo

        # Dense 36 GiB model on a single 24 GiB GPU -> VRAM overflow, no host RAM overflow
        dense_info = GgufInfo(
            path=Path("/models/dense-36g.gguf"),
            architecture="llama",
            block_count=64,
            context_length=131072,
            embedding_length=5120,
            head_count=40,
            head_count_kv=8,
            key_length=128,
            value_length=128,
            is_moe=False,
            quant_label="Q6_K",
            dense_and_emb_bytes=int(36 * 1024 ** 3),
            expert_bytes=0,
            total_size_bytes=int(36 * 1024 ** 3),
        )
        cfg = LaunchConfig(model_path=str(dense_info.path), context_size=32768, n_parallel=1)
        devs = [HipDevice(id="ROCm0", index=0, name="RX 7900 XTX", arch="gfx1100", vram_total_mib=24576, vram_free_mib=23000)]

        # Both host_ram_available_mib=0 (unknown) and ample RAM (128 GiB) must NOT say "RAM also insufficient"
        for host_ram in (0, 128 * 1024):
            b_dense = estimate_vram_budget(cfg, devs, dense_info, host_ram_available_mib=host_ram)
            self.assertEqual(b_dense.fit_mode, "oom_risk")
            self.assertFalse(b_dense.host_ram_overflow)

            title_zh, advice_zh, tone_zh = resolve_budget_verdict(b_dense, I18n("zh").tr)
            self.assertEqual(tone_zh, "error")
            self.assertIn("显存放不下", title_zh)
            self.assertNotIn("显存和内存都不够", title_zh)
            self.assertIn("不支持把一部分放到内存", advice_zh)

            title_en, advice_en, tone_en = resolve_budget_verdict(b_dense, I18n("en").tr)
            self.assertEqual(tone_en, "error")
            self.assertIn("does not fit in VRAM", title_en)
            self.assertNotIn("VRAM and system RAM", title_en)
            self.assertIn("cannot spill", advice_en)

            banner = BudgetVerdictBanner()
            try:
                banner.update_verdict(b_dense, I18n("zh").tr)
                self.assertEqual(banner.property("verdictBanner"), "error")
                self.assertEqual(banner.lbl_title.text(), title_zh)
                self.assertEqual(banner.lbl_advice.text(), advice_zh)
            finally:
                banner.close()

        # RAM-only overflow (fits in VRAM, but host_ram_overflow=True)
        b_ram_only = VramBudget(
            total_vram_mib=32768,
            usable_vram_mib=30000,
            per_card_reserve_mib=1024,
            model_weights_mib=18000,
            kv_cache_mib=2000,
            compute_scratch_mib=1000,
            mtp_overhead_mib=0,
            mmproj_overhead_mib=0,
            estimated_total_mib=21000,
            headroom_mib=9000,
            host_ram_available_mib=8192,
            estimated_host_spill_mib=0,
            fit_mode="oom_risk",
            host_ram_overflow=True,
            wddm_shared_risk=True,
        )
        t_ram_zh, a_ram_zh, tone_ram = resolve_budget_verdict(b_ram_only, I18n("zh").tr)
        self.assertEqual(tone_ram, "error")
        self.assertIn("内存不够", t_ram_zh)
        self.assertNotIn("显存和内存", t_ram_zh)
        self.assertTrue(a_ram_zh.strip())

        t_ram_en, _, _ = resolve_budget_verdict(b_ram_only, I18n("en").tr)
        self.assertIn("Not enough system RAM", t_ram_en)

        # Both VRAM and RAM overflow
        b_both = estimate_vram_budget(cfg, devs, dense_info, host_ram_available_mib=4096)
        self.assertTrue(b_both.host_ram_overflow)
        self.assertGreater(b_both.estimated_total_mib, b_both.usable_vram_mib)
        t_both_zh, _, tone_both = resolve_budget_verdict(b_both, I18n("zh").tr)
        self.assertEqual(tone_both, "error")
        self.assertIn("显存和内存都不够", t_both_zh)
        t_both_en, _, _ = resolve_budget_verdict(b_both, I18n("en").tr)
        self.assertIn("VRAM and system RAM", t_both_en)

    def test_revise1_p2_1_onboarding_respects_engine_runtime_ok(self) -> None:
        import time
        from unittest import mock

        from rdna_launcher.builder.snapshots import BuildSnapshot
        from rdna_launcher.hardware.rocm_runtime import RuntimeValidationReport

        with tempfile.TemporaryDirectory() as td:
            win, _ = self._make_window(Path(td))
            try:
                bad_snap = BuildSnapshot(
                    id="snap-bad",
                    label="Broken Import",
                    source="imported",
                    bin_dir=str(Path(td) / "bin"),
                    runtime_ok=False,
                )
                with mock.patch.object(win.snapshots_mgr, "get_active_snapshot", return_value=bad_snap):
                    win._sync_build_badge()
                self.assertEqual(win.badge_build.property("pill"), "warn")
                row0 = win.view_run._onboarding_rows[0]
                self.assertNotEqual(row0.lbl_icon.text(), "✓")
                self.assertIn("运行库不完整", row0.lbl_status.text())
                self.assertEqual(row0.frame.property("onboardingRow"), "current")
                self.assertFalse(win.view_run.onboarding_card.isHidden())

                # Runtime validation completing with ok=False also marks step 1 incomplete
                good_meta_snap = BuildSnapshot(
                    id="snap-stale",
                    label="Stale Snap",
                    source="imported",
                    bin_dir=str(Path(td) / "bin"),
                    runtime_ok=True,
                )
                win.settings.active_build_id = "snap-stale"
                fail_report = RuntimeValidationReport(
                    bin_dir=Path(td) / "bin",
                    ok=False,
                    missing_binaries=["llama-server.exe"],
                    missing_rocm_dlls=["amdhip64_7.dll"],
                    missing_library_dirs=[],
                    library_file_counts={},
                )
                with (
                    mock.patch.object(win.snapshots_mgr, "get_active_snapshot", return_value=good_meta_snap),
                    mock.patch("rdna_launcher.gui.main_window.validate_bin_dir", return_value=fail_report),
                ):
                    win._sync_build_badge()
                    self.assertEqual(win.view_run._onboarding_rows[0].lbl_icon.text(), "✓")
                    win._refresh_runtime_validation()
                    deadline = time.monotonic() + 3.0
                    while win.view_run._onboarding_rows[0].lbl_icon.text() == "✓" and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.01)
                self.assertEqual(win.badge_build.property("pill"), "warn")
                self.assertNotEqual(win.view_run._onboarding_rows[0].lbl_icon.text(), "✓")
                self.assertEqual(win.view_run._onboarding_rows[0].frame.property("onboardingRow"), "current")
                self.assertIn("运行库不完整", win.view_run._onboarding_rows[0].lbl_status.text())
            finally:
                win.quit_application()

    def test_revise1_p2_2_wizard_disk_probe_pending_and_unavailable(self) -> None:
        import threading
        import time
        from unittest import mock

        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.wizard import FirstRunWizard

        with tempfile.TemporaryDirectory() as td:
            entered = threading.Event()
            release = threading.Event()

            def _slow_unavailable(_path: Path) -> int | None:
                entered.set()
                release.wait(timeout=3.0)
                return None

            with mock.patch("rdna_launcher.gui.wizard.query_free_disk_bytes", side_effect=_slow_unavailable):
                wiz = FirstRunWizard(I18n("zh"), models_dir=Path(td), probe_toolchain=False)
                try:
                    wiz._next_step()
                    wiz._next_step()
                    self.assertEqual(wiz.stack.currentIndex(), 2)
                    # While pending with "start download now" checked -> Finish disabled & checking text shown
                    self.assertEqual(wiz._disk_probe_state, "pending")
                    self.assertFalse(wiz.lbl_disk_free.isHidden())
                    self.assertIn("正在检查磁盘空间", wiz.lbl_disk_free.text())
                    self.assertFalse(wiz.btn_next.isEnabled())
                    with mock.patch.object(wiz, "accept") as mock_acc:
                        wiz._next_step()
                        self.assertEqual(mock_acc.call_count, 0)

                    # Unchecking start_now unblocks even while pending
                    wiz.chk_start_now.setChecked(False)
                    self.assertTrue(wiz.btn_next.isEnabled())
                    wiz.chk_start_now.setChecked(True)
                    self.assertFalse(wiz.btn_next.isEnabled())

                    # Let async probe finish returning None -> unavailable: Finish enabled with warning
                    deadline = time.monotonic() + 3.0
                    while not entered.is_set() and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.01)
                    release.set()
                    deadline = time.monotonic() + 3.0
                    while wiz._disk_probe_state == "pending" and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.01)
                    self.app.processEvents()

                    self.assertEqual(wiz._disk_probe_state, "unavailable")
                    self.assertTrue(wiz.btn_next.isEnabled())
                    self.assertFalse(wiz.lbl_disk_warn.isHidden())
                    self.assertIn("无法检查剩余空间", wiz.lbl_disk_warn.text())
                    with mock.patch.object(wiz, "accept") as mock_acc:
                        wiz._next_step()
                        self.assertEqual(mock_acc.call_count, 1)
                finally:
                    release.set()
                    wiz.close()

    def test_revise1_p2_3_copy_install_command_resets_text_normally(self) -> None:
        import sys
        import time

        from PySide6.QtWidgets import QPushButton

        from rdna_launcher.builder.toolchain import ToolStatus, ToolchainReport
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.view_builder import BuildCenterView

        i18n = I18n("zh")
        view = BuildCenterView(i18n)
        view._COPY_RESET_MS = 10
        uncaught: list[BaseException] = []
        prev_excepthook = sys.excepthook

        def _capture_exc(exc_type: type[BaseException], exc_val: BaseException, exc_tb: object) -> None:
            uncaught.append(exc_val)

        sys.excepthook = _capture_exc
        try:
            report = ToolchainReport(
                ready=False,
                items=[
                    ToolStatus("cmake", "missing", fix_zh="pip install cmake", fix_en="pip install cmake"),
                ],
            )
            view.set_toolchain(report)
            self.assertGreaterEqual(len(view._missing_item_rows), 1)
            row = view._missing_item_rows[0]
            copy_btns = [b for b in row.findChildren(QPushButton) if "复制" in b.text()]
            self.assertEqual(len(copy_btns), 1)
            btn = copy_btns[0]

            btn.click()
            self.assertEqual(btn.text(), i18n.tr("common.copied"))
            deadline = time.monotonic() + 0.5
            while btn.text() != i18n.tr("builder.guide.copy_cmd") and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.005)
            self.assertEqual(btn.text(), i18n.tr("builder.guide.copy_cmd"))
            self.assertEqual(uncaught, [])
        finally:
            sys.excepthook = prev_excepthook
            view.close()

    def test_revise1_p2_3_copy_install_command_safe_after_card_rebuild(self) -> None:
        import sys

        import shiboken6
        from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer
        from PySide6.QtWidgets import QPushButton

        from rdna_launcher.builder.toolchain import ToolStatus, ToolchainReport
        from rdna_launcher.gui.i18n import I18n
        from rdna_launcher.gui.view_builder import BuildCenterView

        i18n = I18n("zh")
        view = BuildCenterView(i18n)
        uncaught: list[BaseException] = []
        prev_excepthook = sys.excepthook

        def _capture_exc(exc_type: type[BaseException], exc_val: BaseException, exc_tb: object) -> None:
            uncaught.append(exc_val)

        sys.excepthook = _capture_exc
        try:
            report = ToolchainReport(
                ready=False,
                items=[
                    ToolStatus("cmake", "missing", fix_zh="pip install cmake", fix_en="pip install cmake"),
                ],
            )
            view.set_toolchain(report)
            self.assertGreaterEqual(len(view._missing_item_rows), 1)
            row = view._missing_item_rows[0]
            copy_btns = [b for b in row.findChildren(QPushButton) if "复制" in b.text()]
            self.assertEqual(len(copy_btns), 1)
            old_btn = copy_btns[0]

            # Click copy -> rebuild guide cards before reset timer fires -> force DeferredDelete
            old_btn.click()
            self.assertEqual(old_btn.text(), i18n.tr("common.copied"))
            view.set_toolchain(report)
            i18n.set_language("en")
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.app.processEvents()
            self.assertFalse(shiboken6.isValid(old_btn))

            # Pump the real Qt event loop past the 1500ms reset window without relying on _COPY_RESET_MS
            loop = QEventLoop()
            QTimer.singleShot(1700, loop.quit)
            loop.exec()
            self.app.processEvents()
            self.assertEqual(uncaught, [])
        finally:
            sys.excepthook = prev_excepthook
            view.close()

    def test_revise3_poll_server_health_sync_run_async_error_resets_flags(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            win, _ = self._make_window(Path(td))
            try:
                win._server_state = "running"
                win._server_ready = False
                win._health_probe_active = False
                win._health_probe_in_flight_gen = None
                win._health_probe_in_flight_target = None

                call_count = 0

                def _flaky_run_async(*args: object, **kwargs: object) -> object:
                    nonlocal call_count
                    call_count += 1
                    if call_count == 1:
                        raise RuntimeError("thread start failed")
                    return object()

                with mock.patch.object(win, "_run_async", side_effect=_flaky_run_async) as mock_run:
                    # 1st call raises synchronously -> must not propagate and must clear in-flight flags
                    win._poll_server_health()
                    self.assertEqual(mock_run.call_count, 1)
                    self.assertFalse(win._health_probe_active)
                    self.assertIsNone(win._health_probe_in_flight_gen)
                    self.assertIsNone(win._health_probe_in_flight_target)

                    # 2nd call must actually initiate a new probe
                    win._poll_server_health()
                    self.assertEqual(mock_run.call_count, 2)
                    self.assertTrue(win._health_probe_active)
            finally:
                win.quit_application()


if __name__ == "__main__":
    unittest.main()
