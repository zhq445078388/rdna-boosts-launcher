"""Offscreen GUI tests for Batch U2 one-click toolchain setup, ROCm card, Settings sources, and Wizard."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox

from rdna_launcher.builder.compiler import BuildOptions
from rdna_launcher.builder.toolchain import ToolStatus, ToolchainReport
from rdna_launcher.builder.toolchain_installer import (
    InstallComponentPlan,
    InstallPlan,
    InstallProgress,
    InstallResult,
    InstallerConfig,
    RocmVersionChangeResult,
)
from rdna_launcher.core.settings import LauncherSettings, load_settings
from rdna_launcher.gui.i18n import STRINGS, I18n
from rdna_launcher.gui.main_window import MainWindow
from rdna_launcher.gui.view_builder import BuildCenterView
from rdna_launcher.gui.view_settings import SettingsView
from rdna_launcher.gui.wizard import FirstRunWizard
from rdna_launcher.paths import LauncherPaths


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _pump(ms: int = 120) -> None:
    app = _app()
    deadline = time.monotonic() + ms / 1000.0
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def _make_tc_report(*, ready: bool) -> ToolchainReport:
    if ready:
        items = [
            ToolStatus("cmake", "ok", "C:/cmake.exe", "3.30.0"),
            ToolStatus("ninja", "ok", "C:/ninja.exe", "1.12.0"),
            ToolStatus("git", "ok", "C:/git.exe", "2.45.0"),
        ]
    else:
        items = [
            ToolStatus("git", "missing", "", "", "缺 Git", "Missing git", "安装 Git", "Install Git"),
            ToolStatus("vs_buildtools", "missing", "", "", "缺 VS", "Missing VS", "安装 VS", "Install VS"),
        ]
    return ToolchainReport(ready=ready, items=items)


def _make_install_plan(data_dir: Path, *, disk_space_ok: bool = True, requires_admin: bool = True) -> InstallPlan:
    return InstallPlan(
        data_dir=data_dir,
        toolchain_dir=data_dir / "toolchain",
        gpu_archs=["gfx1201"],
        rocm_version="10.0.0",
        components=[
            InstallComponentPlan(
                id="mingit",
                already_installed=False,
                skip_reason="",
                estimated_download_bytes=50 * 1024 * 1024,
                estimated_disk_bytes=120 * 1024 * 1024,
                estimated_minutes=1.0,
                requires_admin=False,
                stage_key="toolchain.stage.mingit.download",
            ),
            InstallComponentPlan(
                id="vs_buildtools",
                already_installed=False,
                skip_reason="",
                estimated_download_bytes=2 * 1024 * 1024 * 1024,
                estimated_disk_bytes=8 * 1024 * 1024 * 1024,
                estimated_minutes=15.0,
                requires_admin=requires_admin,
                stage_key="toolchain.stage.vs_buildtools.install",
            ),
        ],
        total_download_bytes=2 * 1024 * 1024 * 1024 + 50 * 1024 * 1024,
        total_disk_bytes=8 * 1024 * 1024 * 1024 + 120 * 1024 * 1024,
        estimated_minutes=16.0,
        requires_admin=requires_admin,
        free_disk_bytes=(100 * 1024**3) if disk_space_ok else (1 * 1024**3),
        disk_space_ok=disk_space_ok,
    )


class TestI18nAndSettingsSources(unittest.TestCase):
    def test_i18n_zh_en_key_parity(self) -> None:
        zh_keys = set(STRINGS["zh"].keys())
        en_keys = set(STRINGS["en"].keys())
        self.assertEqual(zh_keys - en_keys, set(), f"Missing in en: {sorted(zh_keys - en_keys)}")
        self.assertEqual(en_keys - zh_keys, set(), f"Missing in zh: {sorted(en_keys - zh_keys)}")

    def test_settings_legacy_json_without_toolchain_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.json"
            p.write_text(json.dumps({"language": "en", "theme": "light"}), encoding="utf-8")
            loaded = load_settings(p)
            self.assertEqual(loaded.language, "en")
            self.assertEqual(loaded.theme, "light")
            self.assertEqual(loaded.toolchain_sources, {})

    def test_settings_custom_sources_roundtrip_and_reset(self) -> None:
        _app()
        scheme = "http"
        py_url = f"{scheme}://mirror.example/py.zip"
        git_url = f"{scheme}://mirror.example/mingit.zip"
        with tempfile.TemporaryDirectory() as tmp:
            i18n = I18n("zh")
            view = SettingsView(i18n, Path(tmp))
            emitted: list[dict] = []
            view.settings_changed.connect(emitted.append)

            s = LauncherSettings(
                toolchain_sources={
                    "python_embed_url": py_url,
                    "try_sidecar_digest": True,
                }
            )
            view.load_settings(s)
            self.assertEqual(view.source_edits["python_embed_url"].text(), py_url)
            self.assertTrue(view.chk_try_sidecar.isChecked())
            self.assertEqual(view.source_edits["get_pip_url"].text(), "")

            view.source_edits["mingit_zip_url"].setText(git_url)
            collected = view._collect_toolchain_sources()
            self.assertEqual(collected["python_embed_url"], py_url)
            self.assertEqual(collected["mingit_zip_url"], git_url)
            self.assertTrue(collected["try_sidecar_digest"])
            self.assertNotIn("get_pip_url", collected)

            # Verify InstallerConfig parses custom HTTP URLs cleanly
            cfg = InstallerConfig.from_mapping(collected)
            self.assertEqual(cfg.python_embed_url, py_url)
            self.assertEqual(cfg.mingit_zip_url, git_url)
            self.assertTrue(cfg.try_sidecar_digest)

            # Reset restores defaults (empty dict)
            view._reset_sources_to_default()
            self.assertEqual(view._collect_toolchain_sources(), {})
            self.assertEqual(view.source_edits["python_embed_url"].text(), "")
            self.assertFalse(view.chk_try_sidecar.isChecked())


class TestBuildCenterToolchainAndRocm(unittest.TestCase):
    def test_hero_button_ready_vs_incomplete_and_manual_panel_collapsed(self) -> None:
        _app()
        i18n = I18n("zh")
        view = BuildCenterView(i18n)

        # Incomplete: button stays enabled, label switches to prepare_and_build, manual guide collapsed
        view.set_toolchain(_make_tc_report(ready=False))
        self.assertTrue(view.btn_start_build.isEnabled())
        self.assertEqual(view.btn_start_build.text(), i18n.tr("builder.prepare_and_build"))
        self.assertFalse(view.btn_toggle_manual_install.isChecked())
        self.assertFalse(view.manual_install_panel.isVisible())

        clicked_prepare: list[object] = []
        view.prepare_and_build_requested.connect(lambda opts, patches: clicked_prepare.append((opts, patches)))
        view._on_hero_button_clicked()
        self.assertEqual(len(clicked_prepare), 1)

        # Ready: button switches back to builder.start, manual toggle hidden
        view.set_toolchain(_make_tc_report(ready=True))
        self.assertTrue(view.btn_start_build.isEnabled())
        self.assertEqual(view.btn_start_build.text(), i18n.tr("builder.start"))
        self.assertFalse(view.btn_toggle_manual_install.isVisible())

    def test_progress_callback_updates_ui(self) -> None:
        _app()
        i18n = I18n("zh")
        view = BuildCenterView(i18n)
        view.set_toolchain_installing(True)
        self.assertEqual(view.btn_start_build.text(), i18n.tr("builder.cancel_install"))

        prog = InstallProgress(
            step_index=2,
            total_steps=5,
            component_id="mingit",
            stage_key="toolchain.stage.mingit.download",
            bytes_downloaded=25 * 1024 * 1024,
            bytes_total=50 * 1024 * 1024,
            fraction=0.5,
        )
        view.set_toolchain_progress(prog)
        self.assertEqual(view.bar_build.value(), 50)
        self.assertIn("2/5", view.lbl_build_step.text())
        self.assertIn("25.0 MB", view.lbl_build_step.text())
        self.assertIn("50.0 MB", view.lbl_build_step.text())

    def test_rocm_card_states_versions_and_rollback(self) -> None:
        _app()
        i18n = I18n("zh")
        view = BuildCenterView(i18n)

        # Unready: disabled & shows need_prepare hint
        view.set_rocm_state(current_version=None, previous_version=None, has_toolchain_python=False)
        self.assertFalse(view.btn_rocm_check.isEnabled())
        self.assertFalse(view.btn_rocm_install.isEnabled())
        self.assertFalse(view.btn_rocm_rollback.isEnabled())
        self.assertFalse(view.lbl_rocm_need_prepare.isHidden())

        # Ready with previous version
        view.set_rocm_state(current_version="10.0.0", previous_version="9.2.0", has_toolchain_python=True)
        self.assertTrue(view.lbl_rocm_need_prepare.isHidden())
        self.assertTrue(view.btn_rocm_check.isEnabled())
        self.assertTrue(view.btn_rocm_rollback.isEnabled())
        self.assertIn("9.2.0", view.btn_rocm_rollback.text())

        # Populate versions -> defaults to 10.0.0
        view.set_rocm_versions(["9.2.0", "10.0.0", "10.1.0"], channel="stable")
        self.assertEqual(view.combo_rocm_versions.currentData(), "10.0.0")
        self.assertTrue(view.btn_rocm_install.isEnabled())

        # Nightly warning visibility
        idx_nightly = view.combo_rocm_channel.findData("nightly")
        view.combo_rocm_channel.setCurrentIndex(idx_nightly)
        self.assertFalse(view.lbl_rocm_nightly_warn.isHidden())


class TestMainWindowToolchainFlows(unittest.TestCase):
    def _make_window(self, tmp: str) -> MainWindow:
        paths = LauncherPaths(repo_root=Path(tmp), data_dir=Path(tmp) / "data")
        settings = LauncherSettings(language="zh", theme="dark", minimize_to_tray=False)
        win = MainWindow(paths, settings, enable_background_services=False)
        return win

    def test_confirm_dialog_blocks_on_low_disk(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            win = self._make_window(tmp)
            try:
                plan_ok = _make_install_plan(win.paths.data_dir, disk_space_ok=True)
                dlg_ok, btn_ok = win._build_toolchain_plan_dialog(plan_ok)
                self.assertTrue(btn_ok.isEnabled())
                dlg_ok.close()

                plan_low = _make_install_plan(win.paths.data_dir, disk_space_ok=False)
                dlg_low, btn_low = win._build_toolchain_plan_dialog(plan_low)
                self.assertFalse(btn_low.isEnabled())
                dlg_low.close()
            finally:
                win.close()

    def test_admin_prompt_worker_thread_continue_and_cancel(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            win = self._make_window(tmp)
            try:
                results: list[bool] = []

                def _worker() -> None:
                    results.append(win._admin_prompt_cb_worker("UAC test"))

                # Continue branch
                with mock.patch.object(win, "_show_admin_prompt_dialog", return_value=True):
                    th = threading.Thread(target=_worker)
                    th.start()
                    _pump(200)
                    th.join(timeout=2.0)
                    self.assertFalse(th.is_alive())
                    self.assertEqual(results, [True])

                # Cancel branch
                results.clear()
                with mock.patch.object(win, "_show_admin_prompt_dialog", return_value=False):
                    th = threading.Thread(target=_worker)
                    th.start()
                    _pump(200)
                    th.join(timeout=2.0)
                    self.assertFalse(th.is_alive())
                    self.assertEqual(results, [False])
            finally:
                win.close()

    def test_all_five_install_result_statuses(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            win = self._make_window(tmp)
            try:
                opts = BuildOptions(gpu_targets=["gfx1201"])
                ready_tc = _make_tc_report(ready=True)

                # 1. succeeded -> refreshes toolchain and starts build
                with (
                    mock.patch.object(win, "refresh_toolchain", side_effect=lambda on_done=None: on_done(ready_tc) if on_done else None),
                    mock.patch.object(win, "start_self_build") as m_build,
                ):
                    win._handle_toolchain_install_result(InstallResult(status="succeeded"), opts, [])
                    m_build.assert_called_once()

                # 2. succeeded_reboot_required -> info dialog + continues if ready
                with (
                    mock.patch.object(QMessageBox, "information") as m_info,
                    mock.patch.object(win, "refresh_toolchain", side_effect=lambda on_done=None: on_done(ready_tc) if on_done else None),
                    mock.patch.object(win, "start_self_build") as m_build,
                ):
                    win._handle_toolchain_install_result(
                        InstallResult(status="succeeded_reboot_required", reboot_required=True),
                        opts,
                        [],
                    )
                    m_info.assert_called_once()
                    m_build.assert_called_once()

                # 3. uac_cancelled -> warning dialog
                with (
                    mock.patch.object(QMessageBox, "warning") as m_warn,
                    mock.patch.object(win, "refresh_toolchain"),
                ):
                    win._handle_toolchain_install_result(
                        InstallResult(status="uac_cancelled", uac_cancelled=True),
                        opts,
                        [],
                    )
                    m_warn.assert_called_once()

                # 4. cancelled -> resume message
                with mock.patch.object(win, "refresh_toolchain"):
                    win._handle_toolchain_install_result(
                        InstallResult(status="cancelled", cancelled=True),
                        opts,
                        [],
                    )
                    self.assertEqual(
                        win.view_builder.lbl_build_step.text(),
                        win.i18n.tr("builder.install.result.cancelled"),
                    )

                # 5. failed -> failed dialog
                with (
                    mock.patch.object(win, "_show_toolchain_failed_dialog") as m_fail,
                    mock.patch.object(win, "refresh_toolchain"),
                ):
                    win._handle_toolchain_install_result(
                        InstallResult(status="failed", failed_component="mingit", error="boom"),
                        opts,
                        [],
                    )
                    m_fail.assert_called_once_with("mingit", "boom")
            finally:
                win.close()

    def test_duplicate_start_blocked_and_status_indicators(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            win = self._make_window(tmp)
            try:
                win._installing_toolchain = True
                win._sync_build_badge()
                self.assertEqual(win.badge_build.text(), win.i18n.tr("top.build_installing"))
                self.assertEqual(win._tray_status(), "building")

                with mock.patch.object(win, "_run_async") as m_async:
                    win.start_toolchain_prepare_and_build(BuildOptions(gpu_targets=["gfx1201"]), [])
                    win.start_self_build(BuildOptions(gpu_targets=["gfx1201"]), [])
                    m_async.assert_not_called()

                win.view_run.set_build_progress("installing_env", 45.0)
                self.assertIn("45%", win.view_run._onboarding_rows[0].lbl_status.text())
            finally:
                win.close()

    def test_rocm_install_confirms_non_default_version(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            win = self._make_window(tmp)
            try:
                with (
                    mock.patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.No) as m_warn,
                    mock.patch.object(win, "_run_async") as m_async,
                ):
                    win.install_selected_rocm_version("stable", "10.1.0")
                    m_warn.assert_called_once()
                    m_async.assert_not_called()
            finally:
                win.close()

    def test_rocm_install_success_failure_and_cancel_paths(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            win = self._make_window(tmp)
            try:
                def _run_sync(fn, on_ok=None, on_err=None):
                    res = fn()
                    if on_ok is not None:
                        on_ok(res)

                # 1. Install success (real RocmVersionChangeResult instance)
                res_ok = RocmVersionChangeResult(
                    ok=True,
                    previous_version="10.0.0",
                    target_version="10.1.0",
                    channel="stable",
                )
                with (
                    mock.patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Yes),
                    mock.patch("rdna_launcher.gui.main_window.install_rocm_version", return_value=res_ok),
                    mock.patch.object(win, "_run_async", side_effect=_run_sync),
                    mock.patch.object(win, "refresh_rocm_card_status") as m_ref_rocm,
                    mock.patch.object(win, "refresh_toolchain") as m_ref_tc,
                    mock.patch.object(win, "_show_rocm_switched_dialog") as m_switched,
                ):
                    win.install_selected_rocm_version("stable", "10.1.0")
                    self.assertFalse(win._rocm_busy)
                    m_ref_rocm.assert_called_once()
                    m_ref_tc.assert_called_once()
                    m_switched.assert_called_once_with("10.1.0")

                # 2. Install failure with message and empty-error fallback
                for err_text, expected in (("pip failed", "pip failed"), ("", "unknown")):
                    res_fail = RocmVersionChangeResult(
                        ok=False,
                        previous_version="10.0.0",
                        target_version="10.1.0",
                        channel="stable",
                        error=err_text,
                    )
                    with (
                        mock.patch("rdna_launcher.gui.main_window.install_rocm_version", return_value=res_fail),
                        mock.patch.object(win, "_run_async", side_effect=_run_sync),
                        mock.patch.object(win, "refresh_rocm_card_status"),
                        mock.patch.object(win, "refresh_toolchain"),
                        mock.patch.object(win, "_show_rocm_switched_dialog") as m_switched,
                        mock.patch.object(QMessageBox, "warning") as m_warn,
                    ):
                        win.install_selected_rocm_version("stable", "10.0.0")
                        self.assertFalse(win._rocm_busy)
                        m_switched.assert_not_called()
                        m_warn.assert_called_once()
                        self.assertIn(expected, m_warn.call_args.args[2])

                # 3. Install cancelled
                res_cancel = RocmVersionChangeResult(
                    ok=False,
                    previous_version="10.0.0",
                    target_version="10.1.0",
                    channel="stable",
                    cancelled=True,
                )
                with (
                    mock.patch("rdna_launcher.gui.main_window.install_rocm_version", return_value=res_cancel),
                    mock.patch.object(win, "_run_async", side_effect=_run_sync),
                    mock.patch.object(win, "refresh_rocm_card_status"),
                    mock.patch.object(win, "refresh_toolchain"),
                    mock.patch.object(win, "_show_rocm_switched_dialog") as m_switched,
                    mock.patch.object(QMessageBox, "warning") as m_warn,
                ):
                    win.install_selected_rocm_version("stable", "10.0.0")
                    self.assertFalse(win._rocm_busy)
                    m_switched.assert_not_called()
                    m_warn.assert_not_called()
            finally:
                win.close()

    def test_rocm_rollback_success_failure_and_cancel_paths(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            win = self._make_window(tmp)
            try:
                def _run_sync(fn, on_ok=None, on_err=None):
                    res = fn()
                    if on_ok is not None:
                        on_ok(res)

                # 1. Rollback success
                res_ok = RocmVersionChangeResult(
                    ok=True,
                    previous_version="10.1.0",
                    target_version="10.0.0",
                    channel="stable",
                )
                with (
                    mock.patch("rdna_launcher.gui.main_window.rollback_rocm_version", return_value=res_ok),
                    mock.patch.object(win, "_run_async", side_effect=_run_sync),
                    mock.patch.object(win, "refresh_rocm_card_status") as m_ref_rocm,
                    mock.patch.object(win, "refresh_toolchain") as m_ref_tc,
                    mock.patch.object(win, "_show_rocm_switched_dialog") as m_switched,
                ):
                    win.rollback_selected_rocm_version()
                    self.assertFalse(win._rocm_busy)
                    m_ref_rocm.assert_called_once()
                    m_ref_tc.assert_called_once()
                    m_switched.assert_called_once_with("10.0.0")

                # 2. Rollback failure (empty error falls back cleanly without AttributeError)
                res_fail = RocmVersionChangeResult(
                    ok=False,
                    previous_version="10.1.0",
                    target_version="10.0.0",
                    channel="stable",
                    error="",
                )
                with (
                    mock.patch("rdna_launcher.gui.main_window.rollback_rocm_version", return_value=res_fail),
                    mock.patch.object(win, "_run_async", side_effect=_run_sync),
                    mock.patch.object(win, "refresh_rocm_card_status"),
                    mock.patch.object(win, "refresh_toolchain"),
                    mock.patch.object(win, "_show_rocm_switched_dialog") as m_switched,
                    mock.patch.object(QMessageBox, "warning") as m_warn,
                ):
                    win.rollback_selected_rocm_version()
                    self.assertFalse(win._rocm_busy)
                    m_switched.assert_not_called()
                    m_warn.assert_called_once()
                    self.assertIn("unknown", m_warn.call_args.args[2])

                # 3. Rollback cancelled
                res_cancel = RocmVersionChangeResult(
                    ok=False,
                    previous_version="10.1.0",
                    target_version="10.0.0",
                    channel="stable",
                    cancelled=True,
                )
                with (
                    mock.patch("rdna_launcher.gui.main_window.rollback_rocm_version", return_value=res_cancel),
                    mock.patch.object(win, "_run_async", side_effect=_run_sync),
                    mock.patch.object(win, "refresh_rocm_card_status"),
                    mock.patch.object(win, "refresh_toolchain"),
                    mock.patch.object(win, "_show_rocm_switched_dialog") as m_switched,
                    mock.patch.object(QMessageBox, "warning") as m_warn,
                ):
                    win.rollback_selected_rocm_version()
                    self.assertFalse(win._rocm_busy)
                    m_switched.assert_not_called()
                    m_warn.assert_not_called()
            finally:
                win.close()

    def test_rocm_switched_dialog_rebuild_now_triggers_build(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            win = self._make_window(tmp)
            try:
                def _click_rebuild(box: QMessageBox) -> int:
                    for btn in box.buttons():
                        if btn.text() == win.i18n.tr("builder.rocm.rebuild_now"):
                            btn.click()
                            return 0
                    return 0

                with (
                    mock.patch.object(QMessageBox, "exec", _click_rebuild),
                    mock.patch.object(win, "start_self_build") as m_build,
                ):
                    win._show_rocm_switched_dialog("10.1.0")
                    m_build.assert_called_once()
            finally:
                win.close()


class TestFirstRunWizardToolchain(unittest.TestCase):
    def test_wizard_keeps_auto_build_checked_when_incomplete(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            i18n = I18n("zh")
            wiz = FirstRunWizard(
                i18n,
                data_dir=Path(tmp),
                probe_toolchain=False,
            )
            try:
                with mock.patch.object(wiz, "_run_install_plan_async"):
                    wiz.apply_toolchain_report(_make_tc_report(ready=False))
                self.assertTrue(wiz.chk_auto_start_build.isEnabled())
                self.assertTrue(wiz.chk_auto_start_build.isChecked())
                self.assertIn("正在估算", wiz.lbl_auto_build_hint.text())

                plan = _make_install_plan(Path(tmp))
                wiz.apply_install_plan(plan)
                self.assertIn("GB", wiz.lbl_auto_build_hint.text())
                self.assertIn("管理员确认", wiz.lbl_auto_build_hint.text())
            finally:
                wiz.close()


class TestRocmIsolationGui(unittest.TestCase):
    def test_settings_view_custom_rocm_copy_and_tooltip_zh_and_en(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            i18n = I18n("zh")
            view = SettingsView(i18n, Path(tmp))
            try:
                self.assertIn("使用我自己的 ROCm", view.lbl_rocm_py.text())
                self.assertIn("开发者选项", view.lbl_rocm_py.text())
                self.assertIn("留空则使用启动器自带的 ROCm（推荐）", view.lbl_rocm_py_hint.text())
                self.assertIn("ROCm 版本管理", view.edit_rocm_py.toolTip())

                i18n.set_language("en")
                self.assertIn("Use my own ROCm", view.lbl_rocm_py.text())
                self.assertIn("Developer Option", view.lbl_rocm_py.text())
                self.assertIn("Leave blank to use the launcher's built-in ROCm", view.lbl_rocm_py_hint.text())
                self.assertIn("ROCm Version Management", view.edit_rocm_py.toolTip())
            finally:
                view.close()

    def test_rocm_card_disables_controls_and_shows_notice_when_preferred_set(self) -> None:
        _app()
        i18n = I18n("zh")
        view = BuildCenterView(i18n)
        try:
            custom_path = r"C:\dev\my-rocm\python.exe"
            view.set_rocm_versions(["10.0.0", "10.1.0"], channel="stable")
            view.set_rocm_state(
                current_version="10.0.0",
                previous_version="9.0.0",
                has_toolchain_python=True,
                custom_rocm_python=custom_path,
            )
            self.assertFalse(view.lbl_rocm_custom_override.isHidden())
            self.assertIn(custom_path, view.lbl_rocm_custom_override.text())
            self.assertIn("版本管理不可用", view.lbl_rocm_custom_override.text())
            self.assertFalse(view.btn_rocm_install.isEnabled())
            self.assertFalse(view.btn_rocm_rollback.isEnabled())
            self.assertFalse(view.btn_rocm_check.isEnabled())
            self.assertFalse(view.combo_rocm_channel.isEnabled())

            # English retranslation updates the override notice cleanly
            i18n.set_language("en")
            self.assertIn(custom_path, view.lbl_rocm_custom_override.text())
            self.assertIn("Version management is unavailable", view.lbl_rocm_custom_override.text())

            # Clearing custom override restores normal button states
            view.set_rocm_state(
                current_version="10.0.0",
                previous_version="9.0.0",
                has_toolchain_python=True,
                custom_rocm_python=None,
            )
            self.assertTrue(view.lbl_rocm_custom_override.isHidden())
            self.assertTrue(view.btn_rocm_install.isEnabled())
            self.assertTrue(view.btn_rocm_rollback.isEnabled())
        finally:
            view.close()

    def test_main_window_refresh_rocm_card_applies_preferred_override(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            paths = LauncherPaths(repo_root=Path(tmp), data_dir=Path(tmp) / "data")
            paths.ensure_dirs()
            settings = LauncherSettings(language="zh", theme="dark", minimize_to_tray=False)
            win = MainWindow(paths, settings, enable_background_services=False)
            try:
                custom_py = Path(tmp) / "custom_python.exe"
                custom_py.write_bytes(b"py")
                win.settings.last_run_config = {"preferred_rocm_python": str(custom_py)}
                win.view_builder.set_rocm_versions(["10.0.0"], channel="stable")

                def _run_sync(fn, on_ok=None, on_err=None):
                    res = fn()
                    if on_ok is not None:
                        on_ok(res)

                with (
                    mock.patch.object(win, "_run_async", side_effect=_run_sync),
                    mock.patch("rdna_launcher.gui.main_window.current_rocm_version", return_value="10.0.0"),
                ):
                    win.refresh_rocm_card_status()

                self.assertFalse(win.view_builder.lbl_rocm_custom_override.isHidden())
                self.assertIn(str(custom_py), win.view_builder.lbl_rocm_custom_override.text())
                self.assertFalse(win.view_builder.btn_rocm_install.isEnabled())
                self.assertFalse(win.view_builder.btn_rocm_rollback.isEnabled())
            finally:
                win.close()

    def test_builder_view_override_blocked_disables_hero_and_opens_settings(self) -> None:
        _app()
        i18n = I18n("zh")
        view = BuildCenterView(i18n)
        try:
            bad_path = r"C:\missing\rocm\python.exe"
            blocked_report = ToolchainReport(
                ready=False,
                rocm_override_path=bad_path,
                rocm_override_error_zh=f"你指定的 ROCm Python 不可用：{bad_path}（文件不存在）",
                rocm_override_error_en=f"Your specified ROCm Python is unavailable: {bad_path} (file does not exist)",
                items=[
                    ToolStatus(
                        name="rocm_sdk_override",
                        status="missing",
                        path=bad_path,
                        detail_zh=f"你指定的 ROCm Python 不可用：{bad_path}（文件不存在）",
                        detail_en=f"Your specified ROCm Python is unavailable: {bad_path} (file does not exist)",
                        fix_zh="检查路径，或在设置里清空此项以使用启动器自带的 ROCm。",
                        fix_en="Check the path, or clear this setting to use the launcher's built-in ROCm.",
                    ),
                    ToolStatus(
                        name="rocm_sdk",
                        status="missing",
                        path=bad_path,
                        detail_zh=f"你指定的 ROCm Python 不可用：{bad_path}（文件不存在）",
                        detail_en=f"Your specified ROCm Python is unavailable: {bad_path} (file does not exist)",
                    ),
                ],
            )
            view.set_toolchain(blocked_report)

            # Hero button disabled, plain-language blocked hint + Open Settings button shown
            self.assertFalse(view.btn_start_build.isEnabled())
            self.assertFalse(view.lbl_build_blocked_hint.isHidden())
            self.assertIn(bad_path, view.lbl_build_blocked_hint.text())
            self.assertIn("不可用", view.lbl_build_blocked_hint.text())
            self.assertIn(bad_path, view.lbl_hero_env.text())
            self.assertFalse(view.btn_open_settings_env.isHidden())
            self.assertEqual(view.btn_open_settings_env.text(), i18n.tr("builder.open_settings"))

            opened: list[bool] = []
            view.open_settings_requested.connect(lambda: opened.append(True))
            view.btn_open_settings_env.click()
            self.assertEqual(opened, [True])

            # Hero click must not emit prepare or build signals while blocked
            emitted_prepare: list[object] = []
            emitted_start: list[object] = []
            view.prepare_and_build_requested.connect(lambda o, p: emitted_prepare.append((o, p)))
            view.start_build_requested.connect(lambda o, p: emitted_start.append((o, p)))
            view._on_hero_button_clicked()
            self.assertEqual(emitted_prepare, [])
            self.assertEqual(emitted_start, [])

            # ROCm card reports path unavailable and keeps controls disabled
            view.set_rocm_versions(["10.0.0"], channel="stable")
            view.set_rocm_state(
                current_version=None,
                previous_version="9.2.0",
                has_toolchain_python=False,
                custom_rocm_python=bad_path,
                custom_rocm_unavailable=True,
            )
            self.assertFalse(view.lbl_rocm_custom_override.isHidden())
            self.assertIn(bad_path, view.lbl_rocm_custom_override.text())
            self.assertIn("不可用", view.lbl_rocm_custom_override.text())
            self.assertFalse(view.btn_rocm_install.isEnabled())
            self.assertFalse(view.btn_rocm_rollback.isEnabled())

            # English retranslation preserves blocked hint, Open Settings label, and ROCm card notice
            i18n.set_language("en")
            self.assertIn(bad_path, view.lbl_build_blocked_hint.text())
            self.assertIn("unavailable", view.lbl_build_blocked_hint.text().lower())
            self.assertEqual(view.btn_open_settings_env.text(), "Open Settings")
            self.assertIn("unavailable", view.lbl_rocm_custom_override.text().lower())
        finally:
            view.close()

    def test_confirm_dialog_and_main_window_block_prepare_and_build_on_bad_override(self) -> None:
        _app()
        with tempfile.TemporaryDirectory() as tmp:
            paths = LauncherPaths(repo_root=Path(tmp), data_dir=Path(tmp) / "data")
            paths.ensure_dirs()
            settings = LauncherSettings(language="zh", theme="dark", minimize_to_tray=False)
            win = MainWindow(paths, settings, enable_background_services=False)
            try:
                bad_path = str(Path(tmp) / "missing_rocm" / "python.exe")
                win.settings.last_run_config = {"preferred_rocm_python": bad_path}
                blocked_plan = InstallPlan(
                    data_dir=str(win.paths.data_dir),
                    toolchain_dir=str(win.paths.data_dir / "toolchain"),
                    gpu_archs=["gfx1201"],
                    rocm_version="10.0.0",
                    components=[
                        InstallComponentPlan(
                            id="rocm_sdk",
                            already_installed=False,
                            skip_reason="blocked_by_preferred_rocm_python",
                            stage_key="toolchain.component.rocm_sdk",
                            blocked=True,
                            blocked_reason=f"你指定的 ROCm Python 不可用：{bad_path}（文件不存在）",
                        ),
                    ],
                    total_download_bytes=0,
                    total_disk_bytes=0,
                    estimated_minutes=0.0,
                    requires_admin=False,
                    free_disk_bytes=100 * 1024**3,
                    disk_space_ok=True,
                    blocked_reason=f"你指定的 ROCm Python 不可用：{bad_path}（文件不存在）",
                    blocked_reason_en=f"Your specified ROCm Python is unavailable: {bad_path} (file does not exist)",
                    blocked_reason_key="builder.rocm.override_blocked",
                    blocked_path=bad_path,
                )

                # Confirm dialog shows blocked reason, disables start button, and Open Settings navigates to settings
                dlg, btn_start = win._build_toolchain_plan_dialog(blocked_plan)
                try:
                    self.assertFalse(btn_start.isEnabled())
                    self.assertTrue(hasattr(dlg, "lbl_blocked"))
                    self.assertIn(bad_path, dlg.lbl_blocked.text())
                    self.assertTrue(hasattr(dlg, "btn_open_settings"))
                    win.set_page(win.stack.indexOf(win.view_builder))
                    self.assertIs(win.stack.currentWidget(), win.view_builder)
                    dlg.btn_open_settings.click()
                    self.assertIs(win.stack.currentWidget(), win.view_settings)
                finally:
                    dlg.close()

                # start_toolchain_prepare_and_build must show confirm dialog and never invoke install_toolchain
                def _run_sync(fn, on_ok=None, on_err=None):
                    res = fn()
                    if on_ok is not None:
                        on_ok(res)

                with (
                    mock.patch("rdna_launcher.gui.main_window.plan_toolchain_install", return_value=blocked_plan),
                    mock.patch.object(win, "_run_async", side_effect=_run_sync),
                    mock.patch.object(win, "_show_toolchain_plan_confirm", return_value=False) as m_confirm,
                    mock.patch("rdna_launcher.gui.main_window.install_toolchain") as m_install,
                    mock.patch.object(win, "start_self_build") as m_build,
                ):
                    win.start_toolchain_prepare_and_build(BuildOptions(gpu_targets=["gfx1201"]), [])
                    m_confirm.assert_called_once_with(blocked_plan)
                    m_install.assert_not_called()
                    m_build.assert_not_called()

                # start_self_build must also refuse when last toolchain report is override-blocked
                win._last_toolchain = ToolchainReport(
                    ready=False,
                    rocm_override_path=bad_path,
                    rocm_override_error_zh=f"你指定的 ROCm Python 不可用：{bad_path}（文件不存在）",
                    items=[ToolStatus(name="rocm_sdk_override", status="missing", path=bad_path)],
                )
                with mock.patch.object(win, "_run_async") as m_async:
                    win.start_self_build(BuildOptions(gpu_targets=["gfx1201"]), [])
                    m_async.assert_not_called()

                # refresh_rocm_card_status marks both missing file and existing-without-ROCm as unavailable
                existing_no_rocm = Path(tmp) / "plain_python.exe"
                existing_no_rocm.write_bytes(b"py")
                for test_path in (bad_path, str(existing_no_rocm)):
                    win.settings.last_run_config = {"preferred_rocm_python": test_path}
                    with (
                        mock.patch.object(win, "_run_async", side_effect=_run_sync),
                        mock.patch("rdna_launcher.gui.main_window.current_rocm_version", return_value=None),
                    ):
                        win.refresh_rocm_card_status()
                    self.assertFalse(win.view_builder.lbl_rocm_custom_override.isHidden())
                    self.assertIn(test_path, win.view_builder.lbl_rocm_custom_override.text())
                    self.assertIn("不可用", win.view_builder.lbl_rocm_custom_override.text())
                    self.assertFalse(win.view_builder.btn_rocm_install.isEnabled())
                    self.assertFalse(win.view_builder.btn_rocm_rollback.isEnabled())
            finally:
                win.close()


if __name__ == "__main__":
    unittest.main()
