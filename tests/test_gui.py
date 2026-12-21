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

                # Configure Dynamic -cmoe, manual -lme 16 GiB, Heatmap on + dir, MTP adaptive
                vr = win.view_run
                vr.combo_moe_mode.setCurrentIndex(vr.combo_moe_mode.findData("cmoe"))
                vr.combo_lme_mode.setCurrentIndex(vr.combo_lme_mode.findData("manual"))
                vr.spin_lme_gib.setValue(16)
                vr.combo_heatmap.setCurrentIndex(vr.combo_heatmap.findData("on"))
                hdir = str(paths.heatmaps_dir)
                vr.edit_heatmap_dir.setText(hdir)
                vr.chk_mtp.setChecked(True)
                vr.chk_mtp_adaptive.setChecked(True)
                vr.edit_mtp_path.setText(model.mtp_draft_path)

                plan = vr.current_plan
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

                preview = vr.txt_cmd.toPlainText()
                self.assertIn("-cmoe", preview)
                self.assertIn("-lme 16", preview)
                self.assertIn("MOE_EXPERT_HEATMAP=1", preview)
                self.assertIn(f"MOE_EXPERT_HEATMAP_DIR={hdir}", preview)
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
        wiz = FirstRunWizard(i18n, initial_language="zh", initial_theme="dark")
        self.assertEqual(wiz.stack.currentIndex(), 0)
        wiz._next_step()
        self.assertEqual(wiz.stack.currentIndex(), 1)
        wiz._next_step()
        self.assertEqual(wiz.stack.currentIndex(), 2)
        wiz._prev_step()
        self.assertEqual(wiz.stack.currentIndex(), 1)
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
                vr.combo_moe_mode.setCurrentIndex(vr.combo_moe_mode.findData("cmoe"))
                vr.combo_lme_mode.setCurrentIndex(vr.combo_lme_mode.findData("manual"))
                vr.spin_lme_gib.setValue(24)
                vr.combo_heatmap.setCurrentIndex(vr.combo_heatmap.findData("load"))
                vr.combo_seed.setCurrentIndex(vr.combo_seed.findData("lazy"))
                vr.spin_ctx.setValue(65536)
                vr.spin_port.setValue(8099)
                vr._device_checks[0].setChecked(False)
                vr._device_checks[1].setChecked(True)

                # Device refresh preserves checked state
                vr.set_devices(devices)
                self.assertFalse(vr._device_checks[0].isChecked())
                self.assertTrue(vr._device_checks[1].isChecked())

                exported = vr.export_run_config()
                win._persist_run_config_now()
                self.assertEqual(win.settings.last_run_config.get("preferred_rocm_python"), r"C:\rocm\python.exe")

                # Restore on a fresh window + test malformed keys resilience
                win2, _ = self._make_window(tmp)
                try:
                    win2.view_run.apply_run_config({
                        **exported,
                        "unknown_legacy_key": 123,
                        "port": 999999,
                        "kv_quant": "bogus_quant",
                        "lme_gib": "not-an-int",
                    })
                    win2.view_run.set_devices(devices)
                    win2.view_run.set_models([model])
                    self.assertEqual(win2.view_run.combo_moe_mode.currentData(), "cmoe")
                    self.assertEqual(win2.view_run.combo_lme_mode.currentData(), "manual")
                    self.assertEqual(win2.view_run.combo_heatmap.currentData(), "load")
                    self.assertEqual(win2.view_run.combo_seed.currentData(), "lazy")
                    self.assertEqual(win2.view_run.spin_ctx.value(), 65536)
                    self.assertEqual(win2.view_run.spin_port.value(), 65535)
                    self.assertFalse(win2.view_run._device_checks[0].isChecked())
                    self.assertTrue(win2.view_run._device_checks[1].isChecked())
                finally:
                    win2.quit_application()
            finally:
                win.quit_application()

    def test_geometry_zero_clipping_1100x720_zh_and_en(self) -> None:
        from PySide6.QtWidgets import QSplitter

        with tempfile.TemporaryDirectory() as td:
            win, _ = self._make_window(Path(td))
            try:
                win.resize(1100, 720)
                win.show()
                for lang in ("zh", "en"):
                    win.i18n.set_language(lang)
                    for page_idx in range(5):
                        win.set_page(page_idx)
                        for _ in range(3):
                            self.app.processEvents()
                        for sp in win.stack.widget(page_idx).findChildren(QSplitter):
                            for i in range(sp.count()):
                                child = sp.widget(i)
                                right_edge = child.geometry().x() + child.geometry().width()
                                self.assertLessEqual(
                                    right_edge,
                                    sp.width() + 1,
                                    f"Clipped child in QSplitter on page {page_idx} ({lang}): "
                                    f"{child.geometry()} vs splitter {sp.width()}x{sp.height()}",
                                )
                self.assertLessEqual(win.mini_bar_ded.height(), 12)
                self.assertLessEqual(win.mini_bar_shared.height(), 12)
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
