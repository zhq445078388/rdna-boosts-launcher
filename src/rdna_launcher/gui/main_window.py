"""Main desktop window shell with sidebar navigation, top bar, tray, and orchestration."""
from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QResizeEvent
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..builder.compiler import BuildOptions, RdnaBuildRunner, generate_build_plan, package_build_output
from ..builder.patches import (
    list_wip_patches,
    load_release_manifest,
    prepare_patched_worktree,
    sync_repositories,
)
from ..builder.snapshots import BuildSnapshotManager
from ..builder.toolchain import ToolchainReport, build_clean_cmake_env, detect_toolchain
from ..builder.toolchain_installer import (
    DEFAULT_ROCM_VERSION,
    InstallPlan,
    InstallProgress,
    InstallResult,
    InstallerConfig,
    RocmVersionChangeResult,
    current_rocm_version,
    install_rocm_version,
    install_toolchain,
    list_rocm_versions,
    load_install_state,
    plan_toolchain_install,
    rollback_rocm_version,
    toolchain_python_exe,
)
from ..core.diagnose import diagnose_logs
from ..core.presets import LauncherPreset, PresetManager
from ..core.procman import LlamaServerManager
from ..core.settings import LauncherSettings, load_settings, save_settings
from ..derive.types import DerivedPlan
from ..hardware.devices import discover_hip_devices
from ..hardware.gpu_detect import ArchRecommendation, detect_amd_gpus, recommend_build_targets
from ..hardware.hw_info import collect_host_info
from ..hardware.rocm_runtime import validate_bin_dir
from ..hardware.sensors import TelemetrySnapshot
from ..models.downloader import DownloadFileSpec, DownloadJobStatus, ModelDownloadManager
from ..models.library import ModelLibraryScanner, dedupe_model_roots
from ..paths import LauncherPaths
from ..version import APP_VERSION
from .i18n import I18n
from .icon import IconStatus, create_app_icon
from .theme import apply_win11_titlebar_theme, get_stylesheet
from .tray import LauncherTrayController
from .view_builder import BuildCenterView, _fmt_bytes_short
from .view_diagnostics import DiagnosticsView
from .view_models import ModelLibraryView
from .view_run import RunConsoleView
from .view_settings import SettingsView
from .wizard import FirstRunWizard
from .workers import (
    BuildSignalBridge,
    DownloadSignalBridge,
    GenericAsyncTask,
    ServerSignalBridge,
    TelemetryPoller,
    ToolchainSignalBridge,
)


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class MainWindow(QMainWindow):
    """Primary native Windows desktop window for RDNA-Boosts Launcher."""

    _PAGE_META = (
        ("nav.run", "run.title", "run.subtitle"),
        ("nav.models", "models.title", "models.subtitle"),
        ("nav.builder", "builder.title", "builder.subtitle"),
        ("nav.diagnostics", "diag.title", "diag.subtitle"),
        ("nav.settings", "settings.title", "settings.subtitle"),
    )

    def __init__(
        self,
        paths: LauncherPaths,
        settings: LauncherSettings | None = None,
        *,
        enable_background_services: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.paths = paths
        self.paths.ensure_dirs()
        self.settings = settings if settings is not None else load_settings(paths.settings_file)
        self._explicit_quit = False
        self._server_state = "stopped"
        self._server_ready = False
        self._health_probe_gen = 0
        self._health_probe_in_flight_gen: int | None = None
        self._health_probe_in_flight_target: tuple[str, int] | None = None
        self._health_probe_active = False
        self._building = False
        self._build_preparing = False
        self._build_packaging = False
        self._installing_toolchain = False
        self._rocm_busy = False
        self._closing = False
        self._pending_admin_req: dict[str, Any] | None = None
        self._last_toolchain: ToolchainReport | None = None
        self._open_wizard: FirstRunWizard | None = None
        self._tasks: list[GenericAsyncTask] = []
        self._cached_models: list[Any] = []
        self._download_jobs: dict[str, DownloadJobStatus] = {}
        self._build_cancel_event = threading.Event()
        self._toolchain_cancel_event = threading.Event()
        self._save_run_timer = QTimer(self)
        self._save_run_timer.setSingleShot(True)
        self._save_run_timer.setInterval(400)
        self._save_run_timer.timeout.connect(self._persist_run_config_now)
        self._health_probe_timer = QTimer(self)
        self._health_probe_timer.setInterval(1000)
        self._health_probe_timer.timeout.connect(self._poll_server_health)

        self.i18n = I18n(self.settings.language, self)
        self.preset_mgr = PresetManager(self.paths.presets_file)
        self.snapshots_mgr = BuildSnapshotManager(self.paths, self.settings)
        self.server_mgr = LlamaServerManager()
        self.build_runner = RdnaBuildRunner()
        self.download_mgr = ModelDownloadManager()
        self.scanner = ModelLibraryScanner()

        self.server_bridge = ServerSignalBridge(self)
        self.server_bridge.attach(self.server_mgr)
        self.build_bridge = BuildSignalBridge(self)
        self.build_bridge.attach(self.build_runner)
        self.download_bridge = DownloadSignalBridge(self)
        self.download_bridge.attach(self.download_mgr)
        self.toolchain_bridge = ToolchainSignalBridge(self)

        self.telemetry_poller = TelemetryPoller(interval_ms=2000, parent=self)
        self.telemetry_poller.snapshot_ready.connect(self._on_telemetry)

        self.setWindowIcon(create_app_icon("idle"))
        self.resize(1440, 900)
        self.setMinimumSize(1100, 720)

        self._build_ui()
        self._modal_backdrop = QWidget(self)
        self._modal_backdrop.setObjectName("modalBackdrop")
        self._modal_backdrop.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._modal_backdrop.hide()
        self._build_tray()
        self._connect_signals()

        self.apply_theme(self.settings.theme)
        self.retranslate()
        self.set_page(0)
        self._sync_snapshots_ui()
        self.view_models.set_roots(self.settings.model_roots)
        self.view_settings.load_settings(self.settings)
        self.view_run.set_presets(self.preset_mgr.load())
        if isinstance(self.settings.last_run_config, dict):
            self.view_run.apply_run_config(self.settings.last_run_config.get("run"))

        if enable_background_services:
            self.telemetry_poller.start()
            QTimer.singleShot(120, self._initial_async_load)

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralRoot")
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Sidebar
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(236)
        sb = QVBoxLayout(self.sidebar)
        sb.setContentsMargins(14, 18, 14, 14)
        sb.setSpacing(6)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(create_app_icon("idle").pixmap(34, 34))
        brand_row.addWidget(logo)
        bt = QVBoxLayout()
        bt.setSpacing(0)
        self.lbl_brand_title = QLabel("RDNA-Boosts")
        self.lbl_brand_title.setObjectName("brandTitle")
        self.lbl_brand_sub = QLabel()
        self.lbl_brand_sub.setObjectName("brandSubtitle")
        bt.addWidget(self.lbl_brand_title)
        bt.addWidget(self.lbl_brand_sub)
        brand_row.addLayout(bt, 1)
        sb.addLayout(brand_row)
        sb.addSpacing(14)

        self.nav_buttons: list[QPushButton] = []
        for idx, (_nav_k, _t_k, _s_k) in enumerate(self._PAGE_META):
            btn = QPushButton()
            btn.setObjectName("navButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self.set_page(i))
            self.nav_buttons.append(btn)
            sb.addWidget(btn)

        sb.addStretch(1)
        self.lbl_version = QLabel(f"v{APP_VERSION} · PySide6 Native")
        self.lbl_version.setObjectName("brandSubtitle")
        sb.addWidget(self.lbl_version)
        root.addWidget(self.sidebar)

        # Main right column
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)
        root.addLayout(right_col, 1)

        # Top Bar
        self.top_bar = QFrame()
        self.top_bar.setObjectName("topBar")
        self.top_bar.setFixedHeight(66)
        tb = QHBoxLayout(self.top_bar)
        tb.setContentsMargins(20, 10, 20, 10)
        tb.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        self.lbl_page_title = QLabel()
        self.lbl_page_title.setObjectName("pageTitle")
        self.lbl_page_sub = QLabel()
        self.lbl_page_sub.setObjectName("pageSubtitle")
        self.lbl_page_sub.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_page_sub.setMinimumWidth(0)
        title_col.addWidget(self.lbl_page_title)
        title_col.addWidget(self.lbl_page_sub)
        tb.addLayout(title_col, 1)

        # Compact mini-bars for Dedicated/Shared VRAM
        mini_box = QVBoxLayout()
        mini_box.setSpacing(3)
        self.lbl_mini_gpu = QLabel("VRAM --")
        self.lbl_mini_gpu.setObjectName("brandSubtitle")
        bars_row = QHBoxLayout()
        bars_row.setSpacing(4)
        self.mini_bar_ded = QProgressBar()
        self.mini_bar_ded.setRange(0, 100)
        self.mini_bar_ded.setFixedSize(72, 10)
        self.mini_bar_ded.setTextVisible(False)
        self.mini_bar_ded.setProperty("mini", "true")
        self.mini_bar_ded.setProperty("tone", "ok")
        self.mini_bar_shared = QProgressBar()
        self.mini_bar_shared.setRange(0, 100)
        self.mini_bar_shared.setFixedSize(54, 10)
        self.mini_bar_shared.setTextVisible(False)
        self.mini_bar_shared.setProperty("mini", "true")
        self.mini_bar_shared.setProperty("tone", "info")
        bars_row.addWidget(self.mini_bar_ded)
        bars_row.addWidget(self.mini_bar_shared)
        mini_box.addWidget(self.lbl_mini_gpu)
        mini_box.addLayout(bars_row)
        tb.addLayout(mini_box)

        self.badge_build = QPushButton()
        self.badge_build.setFlat(True)
        self.badge_build.setCursor(Qt.CursorShape.PointingHandCursor)
        self.badge_build.setProperty("pill", "true")
        self.badge_build.clicked.connect(lambda: self.set_page(2))
        tb.addWidget(self.badge_build)

        self.badge_server = QPushButton()
        self.badge_server.setFlat(True)
        self.badge_server.setCursor(Qt.CursorShape.PointingHandCursor)
        self.badge_server.setProperty("pill", "true")
        self.badge_server.clicked.connect(lambda: self.set_page(0))
        tb.addWidget(self.badge_server)

        self.btn_lang = QPushButton()
        self.btn_lang.setMinimumWidth(52)
        self.btn_lang.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.btn_lang.clicked.connect(self.toggle_language)
        tb.addWidget(self.btn_lang)

        self.btn_theme = QPushButton()
        self.btn_theme.setMinimumWidth(68)
        self.btn_theme.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.btn_theme.clicked.connect(self.toggle_theme)
        tb.addWidget(self.btn_theme)
        right_col.addWidget(self.top_bar)

        # Page Stack
        content_wrap = QWidget()
        cw = QVBoxLayout(content_wrap)
        cw.setContentsMargins(18, 14, 18, 14)
        self.stack = QStackedWidget()
        cw.addWidget(self.stack, 1)
        right_col.addWidget(content_wrap, 1)

        self.view_run = RunConsoleView(
            self.i18n,
            default_heatmap_dir=str(self.paths.heatmaps_dir),
        )
        self.view_models = ModelLibraryView(
            self.i18n,
            models_dir=self.paths.models_dir,
            initial_mirror=self.settings.download_mirror,
        )
        self.view_models.set_proxy_url(self.settings.effective_proxy())
        self.view_builder = BuildCenterView(self.i18n, repo_root=self.paths.repo_root)
        self.view_diagnostics = DiagnosticsView(self.i18n)
        self.view_settings = SettingsView(self.i18n, self.paths.data_dir)

        for v in (
            self.view_run,
            self.view_models,
            self.view_builder,
            self.view_diagnostics,
            self.view_settings,
        ):
            self.stack.addWidget(v)

    def _build_tray(self) -> None:
        self.tray_controller = LauncherTrayController(
            self.i18n,
            self.paths.logs_dir,
            on_toggle_window=self.toggle_visibility,
            on_start_server=self._tray_start_server,
            on_stop_server=self.stop_server,
            on_open_chat=self.open_chat_in_browser,
            on_copy_api_url=lambda: self.copy_api_url(self.view_run.api_url()),
            on_quit=self.quit_application,
            is_window_visible=lambda: self.isVisible() and not self.isMinimized(),
            parent=self,
        )

    def _connect_signals(self) -> None:
        self.i18n.language_changed.connect(lambda _: self.retranslate())

        self.server_bridge.log_line.connect(self.view_run.append_log)
        self.server_bridge.state_changed.connect(self._on_server_state_changed)

        self.build_bridge.log_line.connect(self.view_builder.append_build_log)
        self.build_bridge.state_changed.connect(self._on_build_state_changed)
        self.build_bridge.progress.connect(self._on_build_runner_progress)
        self.toolchain_bridge.progress.connect(self._on_toolchain_progress)
        self.toolchain_bridge.log_line.connect(self.view_builder.append_build_log)
        self.toolchain_bridge.admin_prompt.connect(self._on_toolchain_admin_prompt)
        self.download_bridge.job_updated.connect(self._on_download_job_updated)

        self.view_run.start_requested.connect(self._on_view_start_requested)
        self.view_run.stop_requested.connect(self.stop_server)
        self.view_run.switch_requested.connect(self.switch_server_preset)
        self.view_run.presets_changed.connect(self._on_presets_changed)
        self.view_run.refresh_devices_requested.connect(self.refresh_hip_devices)
        self.view_run.diagnose_requested.connect(self._diagnose_text_and_jump)
        self.view_run.copy_api_requested.connect(self.copy_api_url)
        self.view_run.run_config_changed.connect(self._schedule_save_run_config)
        self.view_run.navigate_requested.connect(self.set_page)

        self.view_models.roots_changed.connect(self._on_model_roots_changed)
        self.view_models.rescan_requested.connect(self.rescan_models)
        self.view_models.load_model_requested.connect(self._load_model_into_run)
        self.view_models.download_requested.connect(self.start_model_download)
        self.view_models.pause_download_requested.connect(self.download_mgr.pause_job)
        self.view_models.resume_download_requested.connect(self.download_mgr.resume_job)
        self.view_models.cancel_download_requested.connect(self.download_mgr.cancel_job)
        self.view_models.mirror_changed.connect(self._on_download_mirror_changed)

        self.view_builder.recheck_toolchain_requested.connect(self.refresh_toolchain)
        self.view_builder.redetect_gpu_requested.connect(self.detect_gpu_targets_async)
        self.view_builder.sync_repos_requested.connect(self.sync_upstream_repos)
        self.view_builder.start_build_requested.connect(self.start_self_build)
        self.view_builder.prepare_and_build_requested.connect(self.start_toolchain_prepare_and_build)
        self.view_builder.cancel_build_requested.connect(self.cancel_self_build)
        self.view_builder.cancel_toolchain_install_requested.connect(self.cancel_toolchain_install)
        self.view_builder.rocm_check_requested.connect(self.check_rocm_versions)
        self.view_builder.rocm_install_requested.connect(self.install_selected_rocm_version)
        self.view_builder.rocm_rollback_requested.connect(self.rollback_selected_rocm_version)
        self.view_builder.open_settings_requested.connect(self._open_settings_page)
        self.view_builder.import_bin_requested.connect(self.import_local_bin)
        self.view_builder.activate_snapshot_requested.connect(self.activate_snapshot)
        self.view_builder.delete_snapshot_requested.connect(self.delete_snapshot)

        self.view_diagnostics.run_diagnostics_requested.connect(self.run_diagnostics)
        self.view_diagnostics.sweep_strays_requested.connect(self.sweep_stray_servers)

        self.view_settings.settings_changed.connect(self._on_settings_edited)
        self.view_settings.reopen_wizard_requested.connect(self.open_setup_wizard)

    def _run_async(self, fn: Any, on_ok: Any = None, on_err: Any = None) -> GenericAsyncTask:
        task = GenericAsyncTask(fn, parent=self)
        self._tasks.append(task)

        def _cleanup() -> None:
            if task in self._tasks:
                self._tasks.remove(task)

        if on_ok is not None:
            task.succeeded.connect(on_ok)
        if on_err is not None:
            task.failed.connect(on_err)
        task.finished.connect(_cleanup)
        task.finished.connect(task.deleteLater)
        task.start()
        return task

    def _initial_async_load(self) -> None:
        self.refresh_host_info()
        self.detect_gpu_targets_async()
        self.refresh_toolchain()
        self.rescan_models()
        self._refresh_manifest_and_patches()
        self.refresh_hip_devices()
        self._refresh_runtime_validation()

    def set_page(self, index: int) -> None:
        idx = max(0, min(self.stack.count() - 1, int(index)))
        self.stack.setCurrentIndex(idx)
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", "true" if i == idx else "false")
            _repolish(btn)
        self._update_page_header()

    def _open_settings_page(self) -> None:
        idx = self.stack.indexOf(self.view_settings)
        if idx >= 0:
            self.set_page(idx)

    def _update_page_header(self) -> None:
        idx = self.stack.currentIndex()
        if 0 <= idx < len(self._PAGE_META):
            _nav_k, title_k, sub_k = self._PAGE_META[idx]
            self.lbl_page_title.setText(self.i18n.tr(title_k))
            self.lbl_page_sub.setText(self.i18n.tr(sub_k))

    def apply_theme(self, theme: str) -> None:
        norm = "light" if str(theme).lower() == "light" else "dark"
        self.settings.theme = norm
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(get_stylesheet(norm))
        self.setStyleSheet(get_stylesheet(norm))
        self.view_run.set_dark_theme(norm != "light")
        apply_win11_titlebar_theme(self, dark=(norm != "light"))
        self.btn_theme.setText(
            self.i18n.tr("top.theme_to_light" if norm == "dark" else "top.theme_to_dark")
        )

    def toggle_theme(self) -> None:
        next_theme = "light" if self.settings.theme != "light" else "dark"
        self.apply_theme(next_theme)
        self._save_settings()
        self.view_settings.load_settings(self.settings)

    def toggle_language(self) -> None:
        next_lang = "en" if self.i18n.language == "zh" else "zh"
        self.settings.language = next_lang
        self.i18n.set_language(next_lang)
        self._save_settings()
        self.view_settings.load_settings(self.settings)

    def _schedule_save_run_config(self, _cfg: object = None) -> None:
        self._save_run_timer.start()

    def _persist_run_config_now(self) -> None:
        if not isinstance(self.settings.last_run_config, dict):
            self.settings.last_run_config = {}
        self.settings.last_run_config["run"] = self.view_run.export_run_config()
        self._save_settings()

    def _save_settings(self) -> None:
        try:
            save_settings(self.paths.settings_file, self.settings)
        except OSError:
            pass

    def retranslate(self) -> None:
        t = self.i18n.tr
        self.setWindowTitle(f"{t('app.title')} v{APP_VERSION}")
        self.lbl_brand_sub.setText(t("app.subtitle"))
        for btn, (nav_k, _tk, _sk) in zip(self.nav_buttons, self._PAGE_META):
            btn.setText(t(nav_k))
            btn.setToolTip(t(f"{nav_k}.tip"))
        self.btn_lang.setText(t("top.lang_toggle"))
        self.btn_lang.setToolTip(t("top.lang.tip"))
        self.btn_theme.setText(
            t("top.theme_to_light" if self.settings.theme != "light" else "top.theme_to_dark")
        )
        self.btn_theme.setToolTip(t("top.theme.tip"))
        vram_tip = t("top.vram_bar.tip")
        self.lbl_mini_gpu.setToolTip(vram_tip)
        self.mini_bar_ded.setToolTip(vram_tip)
        self.mini_bar_shared.setToolTip(vram_tip)
        self.badge_build.setToolTip(t("top.build_tooltip"))
        self.badge_server.setToolTip(t("top.server_tooltip"))
        self._update_page_header()
        self._sync_build_badge()
        self._update_server_badge()

    def _sync_build_badge(self) -> None:
        if self._installing_toolchain:
            self.badge_build.setText(self.i18n.tr("top.build_installing"))
            self.badge_build.setProperty("pill", "accent")
            _repolish(self.badge_build)
            return
        active = self.snapshots_mgr.get_active_snapshot(self.settings.active_build_id)
        if active is None:
            self.badge_build.setText(self.i18n.tr("top.build_none"))
            self.badge_build.setProperty("pill", "warn")
            self.view_run.set_executable_state("llama-server.exe", False, "", runtime_ok=False)
        else:
            label = active.label or active.id
            self.badge_build.setText(self.i18n.tr("top.build_label", label=label))
            self.badge_build.setProperty("pill", "ok" if active.runtime_ok else "warn")
            exe = str(Path(active.bin_dir) / "llama-server.exe")
            self.view_run.set_executable_state(exe, True, label, runtime_ok=active.runtime_ok)
        _repolish(self.badge_build)

    def _sync_snapshots_ui(self) -> None:
        snaps = self.snapshots_mgr.list_snapshots()
        self.view_builder.set_snapshots(snaps, self.settings.active_build_id)
        self._sync_build_badge()

    def _tray_status(self) -> IconStatus:
        if self._building or self._installing_toolchain:
            return "building"
        if self._server_state == "running" and self._server_ready:
            return "running"
        if self._server_state in {"starting", "running"}:
            return "starting"
        if self._server_state == "crashed":
            return "error"
        return "idle"

    def _update_server_badge(self) -> None:
        if self._server_state == "running":
            if self._server_ready:
                key = "top.server.ready"
                tone = "ok"
            else:
                key = "top.server.loading"
                tone = "warn"
        else:
            key = f"top.server.{self._server_state}"
            tone = (
                "warn"
                if self._server_state in {"starting", "stopping"}
                else ("error" if self._server_state == "crashed" else "true")
            )
        self.badge_server.setText(self.i18n.tr(key))
        self.badge_server.setProperty("pill", tone)
        _repolish(self.badge_server)
        st = self._tray_status()
        self.setWindowIcon(create_app_icon(st))
        self.tray_controller.set_status(st, self.view_run.endpoint)

    def _current_probe_host_port(self) -> tuple[str, int]:
        host, port = self.view_run._resolve_host_port()
        if host.strip() in ("", "0.0.0.0", "::", "[::]"):
            host = "127.0.0.1"
        return host, port

    @property
    def _health_probe_in_flight(self) -> bool:
        return self._health_probe_in_flight_gen == self._health_probe_gen

    @_health_probe_in_flight.setter
    def _health_probe_in_flight(self, value: bool) -> None:
        if value:
            self._health_probe_in_flight_gen = self._health_probe_gen
        else:
            self._health_probe_in_flight_gen = None
            self._health_probe_in_flight_target = None

    def _poll_server_health(self) -> None:
        if self._server_state != "running" or self._server_ready:
            return
        if self._health_probe_active:
            return
        host, port = self._current_probe_host_port()
        target = (host, port)
        if (
            self._health_probe_in_flight_gen == self._health_probe_gen
            and self._health_probe_in_flight_target == target
        ):
            return
        gen = self._health_probe_gen
        try:
            self._health_probe_in_flight_gen = gen
            self._health_probe_in_flight_target = target
            self._health_probe_active = True
            self._run_async(
                lambda h=host, p=port: LlamaServerManager.probe_health(h, p),
                on_ok=lambda res, g=gen, tgt=target: self._on_health_probe_result(res, g, tgt),
                on_err=lambda err, g=gen, tgt=target: self._on_health_probe_error(err, g, tgt),
            )
        except Exception as exc:
            self._health_probe_active = False
            if (
                self._health_probe_in_flight_gen == gen
                and self._health_probe_in_flight_target == target
            ):
                self._health_probe_in_flight_gen = None
                self._health_probe_in_flight_target = None
            print(f"[health-probe] failed to start async probe: {exc}", file=sys.stderr)

    def _on_health_probe_result(
        self,
        res: object,
        probe_gen: int | None = None,
        probe_target: tuple[str, int] | None = None,
    ) -> None:
        self._health_probe_active = False
        if probe_gen is None or (
            probe_gen == self._health_probe_in_flight_gen
            and (probe_target is None or probe_target == self._health_probe_in_flight_target)
        ):
            self._health_probe_in_flight_gen = None
            self._health_probe_in_flight_target = None
        if self._server_state != "running":
            return
        is_stale_gen = probe_gen is not None and probe_gen != self._health_probe_gen
        is_stale_target = probe_target is not None and probe_target != self._current_probe_host_port()
        if is_stale_gen or is_stale_target:
            if not self._server_ready:
                self._poll_server_health()
            return
        if isinstance(res, dict) and res.get("ok"):
            self._server_ready = True
            self._health_probe_timer.stop()
            self.view_run.set_server_ready(True)
            self._update_server_badge()

    def _on_health_probe_error(
        self,
        _err: str,
        probe_gen: int | None = None,
        probe_target: tuple[str, int] | None = None,
    ) -> None:
        self._health_probe_active = False
        if probe_gen is None or (
            probe_gen == self._health_probe_in_flight_gen
            and (probe_target is None or probe_target == self._health_probe_in_flight_target)
        ):
            self._health_probe_in_flight_gen = None
            self._health_probe_in_flight_target = None
        if self._server_state != "running" or self._server_ready:
            return
        is_stale_gen = probe_gen is not None and probe_gen != self._health_probe_gen
        is_stale_target = probe_target is not None and probe_target != self._current_probe_host_port()
        if is_stale_gen or is_stale_target:
            self._poll_server_health()

    def open_chat_in_browser(self) -> None:
        self.view_run.open_chat_in_browser()

    def _on_server_state_changed(self, state: str) -> None:
        self._server_state = state
        self._health_probe_gen += 1
        self._health_probe_in_flight_gen = None
        self._health_probe_in_flight_target = None
        if state == "running":
            self._server_ready = False
            self.view_run.set_server_ready(False)
            self.view_run.set_server_state(state)
            self._health_probe_timer.start()
            self._poll_server_health()
        else:
            self._health_probe_timer.stop()
            self._server_ready = False
            self.view_run.set_server_ready(False)
            self.view_run.set_server_state(state)
        self._update_server_badge()
        st = self.server_mgr.status()
        self.telemetry_poller.set_target_pid(st.pid if state == "running" else None)

    def _on_build_state_changed(self, state: str) -> None:
        if state == "succeeded" and self._build_packaging:
            # Keep UI busy at Stage 4 until packaging, registration & activation finish!
            self._building = True
            self.view_builder.set_build_stage(4, 92.0)
            self.view_run.set_build_progress("running", 92.0)
            self._update_server_badge()
            return
        self._building = state == "running"
        if state in {"failed", "cancelled"} and self._build_packaging:
            self._build_packaging = False
        self.view_builder.set_build_state(state)
        self.view_run.set_build_progress(state, 100.0 if state == "succeeded" else 0.0)
        self._update_server_badge()

    def _on_build_runner_progress(self, step_idx: int, total_steps: int, pct: float, label: str) -> None:
        if total_steps == 4 and label.startswith("[stage]"):
            self.view_builder.set_build_stage(step_idx, pct, label[len("[stage]"):].strip())
            self.view_run.set_build_progress("running", pct)
            return
        # Map CMake runner progress (0..1 or 0..100) into overall Stage 3 range (40..90%)
        raw = pct * 100.0 if 0.0 <= pct <= 1.0 else pct
        overall = 40.0 + max(0.0, min(100.0, raw)) * 0.50
        detail = f"({step_idx}/{total_steps})" if total_steps > 0 else ""
        self.view_builder.set_build_stage(3, overall, detail)
        self.view_run.set_build_progress("running", overall)

    def _on_telemetry(self, snap: TelemetrySnapshot) -> None:
        self.view_diagnostics.update_telemetry(snap)
        if snap.host_memory and snap.host_memory.available_bytes > 0:
            self.view_run.set_host_ram_available_mib(snap.host_memory.available_bytes // (1024 * 1024))
        if snap.adapters:
            ded_used = sum(a.used_bytes for a in snap.adapters)
            ded_total = max(1, sum(a.total_bytes for a in snap.adapters))
            sh_used = sum(a.shared_used_bytes for a in snap.adapters)
            sh_lim = max(1, sum(a.shared_limit_bytes for a in snap.adapters))
            self.mini_bar_ded.setValue(min(100, int(round(ded_used * 100.0 / ded_total))))
            self.mini_bar_shared.setValue(min(100, int(round(sh_used * 100.0 / sh_lim))))
            self.lbl_mini_gpu.setText(
                f"VRAM {ded_used / (1024**3):.1f}/{ded_total / (1024**3):.0f}G · Sh {sh_used / (1024**3):.1f}G"
            )

    def refresh_host_info(self) -> None:
        self._run_async(
            lambda: collect_host_info(probe_paths=[self.paths.data_dir, self.paths.repo_root]),
            on_ok=self.view_diagnostics.set_host_info,
        )

    def _preferred_rocm_python(self) -> str:
        if isinstance(self.settings.last_run_config, dict):
            return str(self.settings.last_run_config.get("preferred_rocm_python") or "").strip()
        return ""

    def refresh_toolchain(self, on_done: Any = None) -> None:
        preferred = self._preferred_rocm_python()

        def _done(report: object) -> None:
            if isinstance(report, ToolchainReport):
                self._last_toolchain = report
                self.view_builder.set_toolchain(report)
                self.refresh_rocm_card_status()
                if callable(on_done):
                    on_done(report)

        self._run_async(
            lambda: detect_toolchain(preferred_rocm_python=preferred or None, data_dir=self.paths.data_dir),
            on_ok=_done,
        )

    def _refresh_manifest_and_patches(self) -> None:
        rdna_repo = self.paths.repos_dir / "llama-cpp-rdna-boosts"
        if not rdna_repo.is_dir():
            self.view_builder.set_manifest(None)
            return

        def _load() -> tuple[Any, list[Path]]:
            return load_release_manifest(rdna_repo), list_wip_patches(rdna_repo)

        self._run_async(
            _load,
            on_ok=lambda res: (self.view_builder.set_manifest(res[0]), self.view_builder.set_wip_patches(res[1])),
            on_err=lambda _err: self.view_builder.set_manifest(None),
        )

    def _refresh_runtime_validation(self) -> None:
        active = self.snapshots_mgr.get_active_snapshot(self.settings.active_build_id)
        if active is None:
            self.view_diagnostics.set_runtime_report(None)
            return
        active_id = active.id
        active_bin_dir = active.bin_dir
        active_label = active.label or active.id
        expected_sha = active.rocm_dll_sha256 or None

        def _on_ok(report: object) -> None:
            self.view_diagnostics.set_runtime_report(report)
            cur = self.snapshots_mgr.get_active_snapshot(self.settings.active_build_id)
            if cur is not None and cur.id == active_id and hasattr(report, "ok"):
                ok = bool(getattr(report, "ok"))
                self.badge_build.setProperty("pill", "ok" if ok else "warn")
                _repolish(self.badge_build)
                exe = str(Path(active_bin_dir) / "llama-server.exe")
                self.view_run.set_executable_state(exe, True, active_label, runtime_ok=ok)

        self._run_async(
            lambda: validate_bin_dir(Path(active_bin_dir), expected_sha256=expected_sha),
            on_ok=_on_ok,
        )

    def refresh_hip_devices(self) -> None:
        active = self.snapshots_mgr.get_active_snapshot(self.settings.active_build_id)
        if active is None:
            return
        exe = Path(active.bin_dir) / "llama-server.exe"
        if not exe.is_file():
            return
        self._run_async(
            lambda: discover_hip_devices(exe),
            on_ok=self.view_run.set_devices,
        )

    def detect_gpu_targets_async(self) -> None:
        def _on_rec(rec: object) -> None:
            if isinstance(rec, ArchRecommendation):
                self.view_builder.apply_gpu_recommendation(rec, preselect=True)
                self.view_run.set_detected_gpus(rec.detected_gpus)

        self._run_async(
            lambda: recommend_build_targets(detect_amd_gpus()),
            on_ok=_on_rec,
        )

    def _on_presets_changed(self, presets: object) -> None:
        if isinstance(presets, list):
            try:
                self.preset_mgr.save([p for p in presets if isinstance(p, LauncherPreset)])
            except OSError:
                pass

    def rescan_models(self) -> None:
        roots = dedupe_model_roots([self.paths.models_dir, *self.settings.model_roots])

        def _done(entries: object) -> None:
            if not isinstance(entries, list):
                return
            self._cached_models = list(entries)
            if self._open_wizard is not None:
                self._open_wizard.set_existing_model_count(
                    sum(1 for m in self._cached_models if getattr(m, "complete", False))
                )
            self.view_models.set_models(entries)
            self.view_run.set_models(entries)

        self._run_async(
            lambda: self.scanner.scan(roots),
            on_ok=_done,
        )

    def _on_download_mirror_changed(self, mirror: str) -> None:
        self.settings.download_mirror = str(mirror)
        self._save_settings()

    def start_model_download(self, spec: dict[str, Any]) -> None:
        subdir = str(spec.get("subdir_name") or "model").strip()
        models_root = self.paths.models_dir.resolve()
        target_dir = (models_root / subdir).resolve()
        try:
            target_dir.relative_to(models_root)
            if target_dir == models_root:
                raise ValueError("subdir_name must name a subdirectory under models_dir")
        except ValueError:
            QMessageBox.critical(
                self,
                self.i18n.tr("app.title"),
                f"Invalid model destination subdirectory: {subdir!r}",
            )
            return
        raw_files = spec.get("files") or []
        file_specs: list[DownloadFileSpec] = []
        for rf in raw_files:
            if not isinstance(rf, dict):
                continue
            url = str(rf.get("url") or "").strip()
            filename = str(rf.get("filename") or "").strip()
            if not url or not filename:
                continue
            file_specs.append(
                DownloadFileSpec(
                    url=url,
                    dest_path=target_dir / filename,
                    expected_bytes=int(rf.get("expected_bytes") or 0),
                )
            )
        if not file_specs:
            return
        try:
            self.download_mgr.start_job(
                label=str(spec.get("label") or subdir),
                repo_id=str(spec.get("repo_id") or subdir),
                target_dir=target_dir,
                files=file_specs,
                proxy_url=self.settings.effective_proxy(),
            )
        except Exception as exc:
            QMessageBox.critical(self, self.i18n.tr("app.title"), str(exc))

    def _on_download_job_updated(self, status: DownloadJobStatus) -> None:
        self.view_models.upsert_download_job(status)
        self._download_jobs[status.job_id] = status
        active_jobs = [j for j in self._download_jobs.values() if j.state in {"queued", "downloading"}]
        if active_jobs:
            total_bytes = sum(max(0, int(j.bytes_total)) for j in active_jobs)
            if total_bytes > 0:
                done_bytes = sum(max(0, int(j.bytes_downloaded)) for j in active_jobs)
                pct = max(0.0, min(100.0, done_bytes * 100.0 / total_bytes))
            else:
                pct = 0.0
            self.view_run.set_download_progress(True, pct)
        else:
            self.view_run.set_download_progress(False, 0.0)
        if status.state == "completed":
            self.rescan_models()

    def _on_model_roots_changed(self, roots: list[str]) -> None:
        self.settings.model_roots = list(roots)
        self._save_settings()
        self.rescan_models()

    def _load_model_into_run(self, primary_path: str) -> None:
        self.view_run.select_model_by_path(primary_path)
        self.set_page(0)

    def _on_view_start_requested(self, plan: DerivedPlan) -> None:
        pid = self.view_run.consume_pending_start_preset_id()
        self.start_server(plan, preset_id=pid or None)

    def _tray_start_server(self) -> None:
        pid = (
            self.view_run.active_preset_id
            or self.view_run.selected_preset_id
            or (self.view_run.presets[0].id if self.view_run.presets else "")
        )
        plan = self.view_run.current_plan
        if plan is not None:
            self.start_server(plan, preset_id=pid or None)

    def start_server(self, plan: DerivedPlan, *, preset_id: str | None = None) -> bool:
        if self._explicit_quit:
            return False
        self._persist_run_config_now()
        active = self.snapshots_mgr.get_active_snapshot(self.settings.active_build_id)
        if active is None:
            QMessageBox.warning(self, self.i18n.tr("app.title"), self.i18n.tr("run.action.no_build"))
            self.set_page(2)
            return False
        exe = Path(active.bin_dir) / "llama-server.exe"
        if not exe.is_file():
            QMessageBox.warning(self, self.i18n.tr("app.title"), f"Missing executable: {exe}")
            return False
        argv = [str(exe)] + list(plan.argv[1:])
        self._health_probe_gen += 1
        self._health_probe_in_flight_gen = None
        self._health_probe_in_flight_target = None
        try:
            self.server_mgr.start(argv, env=plan.env, cwd=active.bin_dir)
        except Exception as exc:
            QMessageBox.critical(self, self.i18n.tr("app.title"), str(exc))
            return False
        if preset_id:
            self.view_run.set_active_preset_id(preset_id)
        return True

    def stop_server(self) -> None:
        self._run_async(lambda: self.server_mgr.stop(timeout=8.0))

    def switch_server_preset(self, target_preset_id: str, plan: DerivedPlan) -> None:
        """Stop the currently running preset cleanly, then start the target preset."""
        def _stop() -> None:
            self.server_mgr.stop(timeout=8.0)

        def _after_stop(_res: object = None) -> None:
            if self._explicit_quit:
                return
            if not self.start_server(plan, preset_id=target_preset_id):
                self.view_run.set_active_preset_id("")

        self._run_async(_stop, on_ok=_after_stop)

    def copy_api_url(self, url: str) -> None:
        QApplication.clipboard().setText(url)

    def sync_upstream_repos(self) -> None:
        proxy = self.settings.effective_proxy()
        self.view_builder.append_build_log("[sync] Syncing upstream repositories...")

        def _do() -> Any:
            tc_git = self.paths.data_dir / "toolchain" / "git" / "cmd" / "git.exe"
            return sync_repositories(
                self.paths.repos_dir,
                proxy_url=proxy,
                log_cb=self.build_bridge.log_line.emit,
                git_exe=str(tc_git) if tc_git.is_file() else None,
            )

        self._run_async(
            _do,
            on_ok=lambda _res: (
                self.view_builder.append_build_log("[sync] Repositories synced successfully."),
                self._refresh_manifest_and_patches(),
            ),
            on_err=lambda err: self.view_builder.append_build_log(f"[sync] ERROR: {err}"),
        )

    def _installer_config(self) -> InstallerConfig:
        raw = self.settings.toolchain_sources if isinstance(self.settings.toolchain_sources, dict) else {}
        return InstallerConfig.from_mapping(raw)

    def _on_toolchain_progress(self, progress: object) -> None:
        if isinstance(progress, InstallProgress):
            self.view_builder.set_toolchain_progress(progress)
            pct = max(0.0, min(100.0, float(progress.fraction) * 100.0))
            self.view_run.set_build_progress("installing_env", pct)

    def cancel_toolchain_install(self) -> None:
        self._toolchain_cancel_event.set()
        pending_req = self._pending_admin_req
        if isinstance(pending_req, dict):
            pending_req["result"] = False
            ev = pending_req.get("event")
            if isinstance(ev, threading.Event):
                ev.set()
        self.view_builder.append_build_log("[toolchain] Cancellation requested...")

    def _admin_prompt_cb_worker(self, message: str) -> bool:
        if self._closing or self._toolchain_cancel_event.is_set():
            return False
        ev = threading.Event()
        req: dict[str, Any] = {"message": message, "event": ev, "result": False}
        self._pending_admin_req = req
        self.toolchain_bridge.admin_prompt.emit(req)
        ev.wait()
        if self._pending_admin_req is req:
            self._pending_admin_req = None
        if self._closing or self._toolchain_cancel_event.is_set():
            return False
        return bool(req.get("result", False))

    def _on_toolchain_admin_prompt(self, req: object) -> None:
        if not isinstance(req, dict):
            return
        ev = req.get("event")
        if self._closing or self._toolchain_cancel_event.is_set():
            req["result"] = False
            if isinstance(ev, threading.Event):
                ev.set()
            return
        ok = self._show_admin_prompt_dialog(str(req.get("message") or ""))
        req["result"] = bool(ok)
        if isinstance(ev, threading.Event):
            ev.set()

    def _show_admin_prompt_dialog(self, message: str = "") -> bool:
        t = self.i18n.tr
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(t("builder.install.uac_prompt.title"))
        box.setText(t("builder.install.uac_prompt.body"))
        btn_cont = box.addButton(t("builder.install.uac_prompt.continue"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(t("builder.install.uac_prompt.cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_cont)
        box.exec()
        return box.clickedButton() is btn_cont

    def _build_toolchain_plan_dialog(self, plan: InstallPlan) -> tuple[QDialog, QPushButton]:
        t = self.i18n.tr
        dlg = QDialog(self)
        dlg.setWindowTitle(t("builder.install.confirm.title"))
        dlg.setMinimumWidth(500)
        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)

        if plan.is_blocked:
            if self.i18n.language == "en":
                reason_txt = (
                    plan.blocked_reason_en
                    or (t(plan.blocked_reason_key, path=plan.blocked_path) if plan.blocked_reason_key else "")
                    or plan.blocked_reason
                )
            else:
                reason_txt = (
                    plan.blocked_reason
                    or (t(plan.blocked_reason_key, path=plan.blocked_path) if plan.blocked_reason_key else "")
                )
            fix_txt = t("builder.rocm.override_blocked_fix")
            if reason_txt and fix_txt and fix_txt not in reason_txt:
                sep = "" if reason_txt.endswith(("。", ".", "!", "！")) else ("。" if self.i18n.language == "zh" else ". ")
                blocked_msg = f"{reason_txt}{sep}{fix_txt}"
            else:
                blocked_msg = reason_txt or t(
                    "builder.install.confirm.rocm_override_blocked",
                    path=plan.blocked_path or "-",
                )
            lbl_blocked = QLabel(blocked_msg)
            lbl_blocked.setObjectName("errorLabel")
            lbl_blocked.setWordWrap(True)
            lay.addWidget(lbl_blocked)
            dlg.lbl_blocked = lbl_blocked  # type: ignore[attr-defined]

        if plan.pending_components:
            lbl_intro = QLabel(t("builder.install.confirm.intro"))
            lbl_intro.setWordWrap(True)
            lay.addWidget(lbl_intro)

            card = QFrame()
            card.setProperty("subcard", "true")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(12, 10, 12, 10)
            cl.setSpacing(4)
            for comp in plan.pending_components:
                comp_name = t(f"toolchain.component.{comp.id}")
                extra = f" (~{_fmt_bytes_short(comp.estimated_download_bytes)})" if comp.estimated_download_bytes > 0 else ""
                lbl_c = QLabel(f"• {comp_name}{extra}")
                lbl_c.setWordWrap(True)
                cl.addWidget(lbl_c)
            lay.addWidget(card)

            lbl_stats = QLabel(
                t(
                    "builder.install.confirm.stats",
                    dl=_fmt_bytes_short(plan.total_download_bytes),
                    disk=_fmt_bytes_short(plan.total_disk_bytes),
                    mins=max(1, int(round(plan.estimated_minutes))),
                )
            )
            lbl_stats.setObjectName("mutedLabel")
            lbl_stats.setWordWrap(True)
            lay.addWidget(lbl_stats)

            lbl_admin = QLabel(
                t("builder.install.confirm.admin_yes" if plan.requires_admin else "builder.install.confirm.admin_no")
            )
            lbl_admin.setObjectName("warningLabel" if plan.requires_admin else "okLabel")
            lbl_admin.setWordWrap(True)
            lay.addWidget(lbl_admin)

        if not plan.disk_space_ok:
            free_str = _fmt_bytes_short(plan.free_disk_bytes) if plan.free_disk_bytes is not None else "?"
            lbl_disk = QLabel(
                t(
                    "builder.install.confirm.disk_low",
                    free=free_str,
                    needed=_fmt_bytes_short(plan.total_disk_bytes),
                )
            )
            lbl_disk.setObjectName("errorLabel")
            lbl_disk.setWordWrap(True)
            lay.addWidget(lbl_disk)
        elif plan.free_disk_bytes is not None:
            lbl_disk = QLabel(
                t("builder.install.confirm.disk_ok", free=_fmt_bytes_short(plan.free_disk_bytes))
            )
            lbl_disk.setObjectName("okLabel")
            lbl_disk.setWordWrap(True)
            lay.addWidget(lbl_disk)
        else:
            lbl_disk = QLabel(t("builder.install.confirm.disk_unknown"))
            lbl_disk.setObjectName("mutedLabel")
            lbl_disk.setWordWrap(True)
            lay.addWidget(lbl_disk)

        btn_row = QHBoxLayout()
        if plan.is_blocked:
            btn_open_settings = QPushButton(t("builder.open_settings"))
            btn_open_settings.setProperty("variant", "secondary")

            def _go_settings() -> None:
                dlg.reject()
                self._open_settings_page()

            btn_open_settings.clicked.connect(_go_settings)
            btn_row.addWidget(btn_open_settings)
            dlg.btn_open_settings = btn_open_settings  # type: ignore[attr-defined]
        btn_row.addStretch(1)
        btn_cancel = QPushButton(t("builder.install.confirm.cancel"))
        btn_cancel.setProperty("variant", "secondary")
        btn_cancel.clicked.connect(dlg.reject)
        btn_start = QPushButton(t("builder.install.confirm.start"))
        btn_start.setProperty("variant", "primary")
        btn_start.setEnabled(bool(plan.disk_space_ok) and not plan.is_blocked)
        btn_start.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_start)
        lay.addLayout(btn_row)
        return dlg, btn_start

    def _show_toolchain_plan_confirm(self, plan: InstallPlan) -> bool:
        dlg, _btn_start = self._build_toolchain_plan_dialog(plan)
        return dlg.exec() == QDialog.DialogCode.Accepted

    def _show_toolchain_failed_dialog(self, component_id: str | None, reason: str) -> None:
        t = self.i18n.tr
        comp_name = t(f"toolchain.component.{component_id}") if component_id else "-"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle(t("builder.install.result.failed_title"))
        box.setText(t("builder.install.result.failed_body", component=comp_name, reason=reason or "unknown"))
        btn_log = box.addButton(t("builder.install.result.view_log"), QMessageBox.ButtonRole.ActionRole)
        box.addButton(t("common.ok"), QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        if box.clickedButton() is btn_log:
            self.view_builder.btn_toggle_log.setChecked(True)

    def _handle_toolchain_install_result(
        self,
        res: InstallResult,
        options: BuildOptions,
        extra_patches: list[str],
    ) -> None:
        t = self.i18n.tr
        self._installing_toolchain = False
        self.view_builder.set_toolchain_installing(False)
        self._sync_build_badge()
        self._update_server_badge()

        def _continue_if_ready(report: ToolchainReport) -> None:
            if report.ready:
                self.start_self_build(options, extra_patches)
            else:
                self.view_builder.append_build_log(f"[toolchain] {t('builder.install.result.still_missing')}")
                self.view_builder.lbl_build_step.setText(t("builder.install.result.still_missing"))

        if res.status == "succeeded":
            self.view_run.set_build_progress("idle", 0.0)
            self.view_builder.append_build_log("[toolchain] Environment setup completed.")
            self.refresh_toolchain(on_done=_continue_if_ready)
        elif res.status == "succeeded_reboot_required":
            self.view_run.set_build_progress("idle", 0.0)
            QMessageBox.information(
                self,
                t("builder.install.result.reboot_title"),
                t("builder.install.result.reboot_body"),
            )
            self.refresh_toolchain(on_done=_continue_if_ready)
        elif res.status == "uac_cancelled":
            self.view_run.set_build_progress("idle", 0.0)
            self.view_builder.append_build_log("[toolchain] UAC confirmation cancelled by user.")
            QMessageBox.warning(
                self,
                t("builder.install.result.uac_cancelled_title"),
                t("builder.install.result.uac_cancelled_body"),
            )
            self.refresh_toolchain()
        elif res.status == "cancelled":
            self.view_run.set_build_progress("cancelled", 0.0)
            msg = t("builder.install.result.cancelled")
            self.view_builder.lbl_build_step.setText(msg)
            self.view_builder.append_build_log(f"[toolchain] {msg}")
            self.refresh_toolchain()
        else:
            self.view_run.set_build_progress("failed", 0.0)
            self.view_builder.lbl_build_step.setText(t("builder.install.result.failed_title"))
            self.view_builder.append_build_log(
                f"[toolchain] FAILED ({res.failed_component or 'unknown'}): {res.error}"
            )
            self._show_toolchain_failed_dialog(res.failed_component, res.error)
            self.refresh_toolchain()

    def start_toolchain_prepare_and_build(self, options: BuildOptions, extra_patches: list[str]) -> None:
        if self._installing_toolchain or self._building or self._build_preparing or self._build_packaging:
            return
        self.view_builder.lbl_build_step.setText(self.i18n.tr("builder.install.planning"))
        self.view_builder.btn_toggle_log.setChecked(True)
        self.view_builder.append_build_log("[toolchain] Planning required components...")

        preferred = self._preferred_rocm_python()

        def _plan() -> InstallPlan:
            return plan_toolchain_install(
                self.paths.data_dir,
                report=self._last_toolchain,
                gpu_archs=list(options.gpu_targets),
                preferred_rocm_python=preferred or None,
            )

        def _on_plan(plan: object) -> None:
            if not isinstance(plan, InstallPlan):
                return
            if not plan.pending_components and not plan.is_blocked:
                self.refresh_toolchain(
                    on_done=lambda rep: self.start_self_build(options, extra_patches) if rep.ready else None
                )
                return
            if not self._show_toolchain_plan_confirm(plan):
                self.view_builder.lbl_build_step.setText(self.i18n.tr("builder.stage.idle"))
                return
            if plan.is_blocked:
                self.view_builder.lbl_build_step.setText(self.i18n.tr("builder.stage.idle"))
                return
            if self._installing_toolchain or self._building or self._build_preparing or self._build_packaging:
                return

            self._installing_toolchain = True
            self._toolchain_cancel_event = threading.Event()
            cancel_ev = self._toolchain_cancel_event
            proxy = self.settings.effective_proxy()
            cfg = self._installer_config()
            self.view_builder.set_toolchain_installing(True)
            self.view_run.set_build_progress("installing_env", 0.0)
            self._sync_build_badge()
            self._update_server_badge()

            def _do_install() -> InstallResult:
                return install_toolchain(
                    plan,
                    proxy_url=proxy,
                    progress_cb=self.toolchain_bridge.progress.emit,
                    log_cb=self.toolchain_bridge.log_line.emit,
                    admin_prompt_cb=self._admin_prompt_cb_worker,
                    cancel_event=cancel_ev,
                    config=cfg,
                )

            def _on_install_ok(res: object) -> None:
                if isinstance(res, InstallResult):
                    self._handle_toolchain_install_result(res, options, extra_patches)
                else:
                    self._installing_toolchain = False
                    self.view_builder.set_toolchain_installing(False)
                    self._sync_build_badge()
                    self._update_server_badge()

            def _on_install_err(err: str) -> None:
                self._handle_toolchain_install_result(
                    InstallResult(status="failed", error=str(err)),
                    options,
                    extra_patches,
                )

            self._run_async(_do_install, on_ok=_on_install_ok, on_err=_on_install_err)

        def _on_plan_err(err: str) -> None:
            self.view_builder.append_build_log(f"[toolchain] Planning ERROR: {err}")
            self.view_builder.lbl_build_step.setText(self.i18n.tr("builder.install.result.failed_title"))

        self._run_async(_plan, on_ok=_on_plan, on_err=_on_plan_err)

    def refresh_rocm_card_status(self) -> None:
        preferred = self._preferred_rocm_python()
        tc_override_blocked = bool(
            self._last_toolchain is not None and self._last_toolchain.rocm_override_blocked
        )

        def _probe() -> dict[str, Any]:
            state = load_install_state(self.paths.data_dir)
            prev = str(state.get("previous_rocm_version") or "").strip() or None
            if preferred:
                custom_py = Path(preferred)
                has_py = custom_py.is_file()
                cur = current_rocm_version(custom_py) if has_py else None
                custom_unavail = (not has_py) or tc_override_blocked or (cur is None)
                return {
                    "has_py": has_py,
                    "current": cur,
                    "previous": prev,
                    "custom": preferred,
                    "custom_unavailable": custom_unavail,
                }
            py = toolchain_python_exe(self.paths.data_dir)
            has_py = py.is_file()
            cur = current_rocm_version(py) if has_py else None
            return {
                "has_py": has_py,
                "current": cur,
                "previous": prev,
                "custom": "",
                "custom_unavailable": False,
            }

        def _done(info: object) -> None:
            if not isinstance(info, dict):
                return
            self.view_builder.set_rocm_state(
                current_version=info.get("current"),
                previous_version=info.get("previous"),
                has_toolchain_python=bool(info.get("has_py")),
                custom_rocm_python=str(info.get("custom") or "") or None,
                custom_rocm_unavailable=bool(info.get("custom_unavailable", False)),
            )

        self._run_async(_probe, on_ok=_done)

    def check_rocm_versions(self, channel: str) -> None:
        if self._rocm_busy or self._installing_toolchain or self._building:
            return
        self._rocm_busy = True
        self.view_builder.set_rocm_busy(True)
        self.view_builder.append_build_log(f"[rocm] Checking available versions ({channel})...")
        proxy = self.settings.effective_proxy()
        cfg = self._installer_config()

        def _done(versions: object) -> None:
            self._rocm_busy = False
            self.view_builder.set_rocm_busy(False)
            if isinstance(versions, list):
                self.view_builder.set_rocm_versions([str(v) for v in versions], channel=channel)
                self.view_builder.append_build_log(f"[rocm] Found {len(versions)} version(s) for {channel}.")

        def _err(err: str) -> None:
            self._rocm_busy = False
            self.view_builder.set_rocm_busy(False)
            self.view_builder.append_build_log(f"[rocm] Check ERROR: {err}")
            QMessageBox.warning(
                self,
                self.i18n.tr("builder.rocm.title"),
                self.i18n.tr("builder.rocm.check_failed", error=err),
            )

        self._run_async(
            lambda: list_rocm_versions(channel=channel, proxy_url=proxy, config=cfg),
            on_ok=_done,
            on_err=_err,
        )

    def _show_rocm_switched_dialog(self, version: str) -> None:
        t = self.i18n.tr
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(t("builder.rocm.switched_title"))
        box.setText(t("builder.rocm.switched_body", version=version))
        btn_rebuild = box.addButton(t("builder.rocm.rebuild_now"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(t("builder.rocm.later"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_rebuild)
        box.exec()
        if box.clickedButton() is btn_rebuild:
            self.start_self_build(
                self.view_builder.build_options(),
                self.view_builder.checked_extra_patches(),
            )

    def install_selected_rocm_version(self, channel: str, version: str) -> None:
        if self._rocm_busy or self._installing_toolchain or self._building:
            return
        if version != DEFAULT_ROCM_VERSION:
            ans = QMessageBox.warning(
                self,
                self.i18n.tr("builder.rocm.unverified_title"),
                self.i18n.tr("builder.rocm.unverified_body"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        self._rocm_busy = True
        self.view_builder.set_rocm_busy(True)
        self.view_builder.btn_toggle_log.setChecked(True)
        self.view_builder.append_build_log(f"[rocm] Switching to ROCm {version} ({channel})...")
        proxy = self.settings.effective_proxy()
        cfg = self._installer_config()
        gpu_archs = list(self.view_builder.build_options().gpu_targets)

        def _done(res: object) -> None:
            self._rocm_busy = False
            self.view_builder.set_rocm_busy(False)
            self.refresh_rocm_card_status()
            self.refresh_toolchain()
            if isinstance(res, RocmVersionChangeResult) and res.ok:
                self._show_rocm_switched_dialog(res.target_version or version)
            elif isinstance(res, RocmVersionChangeResult) and res.cancelled:
                self.view_builder.append_build_log("[rocm] Switch cancelled.")
            elif isinstance(res, RocmVersionChangeResult):
                QMessageBox.warning(
                    self,
                    self.i18n.tr("builder.rocm.title"),
                    self.i18n.tr("builder.rocm.switch_failed", error=res.error or "unknown"),
                )

        def _err(err: str) -> None:
            self._rocm_busy = False
            self.view_builder.set_rocm_busy(False)
            self.view_builder.append_build_log(f"[rocm] Switch ERROR: {err}")
            QMessageBox.warning(
                self,
                self.i18n.tr("builder.rocm.title"),
                self.i18n.tr("builder.rocm.switch_failed", error=err),
            )

        self._run_async(
            lambda: install_rocm_version(
                self.paths.data_dir,
                version,
                channel=channel,
                gpu_archs=gpu_archs,
                proxy_url=proxy,
                config=cfg,
                log_cb=self.toolchain_bridge.log_line.emit,
                progress_cb=self.toolchain_bridge.progress.emit,
            ),
            on_ok=_done,
            on_err=_err,
        )

    def rollback_selected_rocm_version(self) -> None:
        if self._rocm_busy or self._installing_toolchain or self._building:
            return
        self._rocm_busy = True
        self.view_builder.set_rocm_busy(True)
        self.view_builder.btn_toggle_log.setChecked(True)
        self.view_builder.append_build_log("[rocm] Rolling back to previous ROCm version...")
        proxy = self.settings.effective_proxy()
        cfg = self._installer_config()
        gpu_archs = list(self.view_builder.build_options().gpu_targets)

        def _done(res: object) -> None:
            self._rocm_busy = False
            self.view_builder.set_rocm_busy(False)
            self.refresh_rocm_card_status()
            self.refresh_toolchain()
            if isinstance(res, RocmVersionChangeResult) and res.ok:
                self._show_rocm_switched_dialog(res.target_version or "")
            elif isinstance(res, RocmVersionChangeResult) and res.cancelled:
                self.view_builder.append_build_log("[rocm] Rollback cancelled.")
            elif isinstance(res, RocmVersionChangeResult):
                QMessageBox.warning(
                    self,
                    self.i18n.tr("builder.rocm.title"),
                    self.i18n.tr("builder.rocm.switch_failed", error=res.error or "unknown"),
                )

        def _err(err: str) -> None:
            self._rocm_busy = False
            self.view_builder.set_rocm_busy(False)
            self.view_builder.append_build_log(f"[rocm] Rollback ERROR: {err}")
            QMessageBox.warning(
                self,
                self.i18n.tr("builder.rocm.title"),
                self.i18n.tr("builder.rocm.switch_failed", error=err),
            )

        self._run_async(
            lambda: rollback_rocm_version(
                self.paths.data_dir,
                gpu_archs=gpu_archs,
                proxy_url=proxy,
                config=cfg,
                log_cb=self.toolchain_bridge.log_line.emit,
                progress_cb=self.toolchain_bridge.progress.emit,
            ),
            on_ok=_done,
            on_err=_err,
        )

    def cancel_self_build(self) -> None:
        self._build_cancel_event.set()
        self.build_runner.cancel()
        if self._build_preparing:
            self.view_builder.append_build_log("[build] Cancellation requested during preparation...")

    def start_self_build(self, options: BuildOptions, extra_patches: list[str]) -> None:
        if self._installing_toolchain or self._building or self._build_preparing or self._build_packaging:
            return
        if self._last_toolchain is not None and self._last_toolchain.rocm_override_blocked:
            msg = self._last_toolchain.rocm_override_error_zh or self._last_toolchain.rocm_override_error_en
            self.view_builder.append_build_log(f"[build] Blocked: {msg}")
            return
        if self._last_toolchain is not None and not self._last_toolchain.ready:
            self.start_toolchain_prepare_and_build(options, extra_patches)
            return
        self._build_preparing = True
        self._build_packaging = False
        self._build_cancel_event = threading.Event()
        cancel_ev = self._build_cancel_event
        self.view_builder.set_build_state("preparing")
        self.view_builder.set_build_stage(1, 5.0)
        self.view_run.set_build_progress("preparing", 5.0)

        preferred = ""
        if isinstance(self.settings.last_run_config, dict):
            preferred = str(self.settings.last_run_config.get("preferred_rocm_python") or "")
        proxy = self.settings.effective_proxy()
        llama_repo = self.paths.repos_dir / "llama.cpp"
        rdna_repo = self.paths.repos_dir / "llama-cpp-rdna-boosts"
        worktree = self.paths.builds_dir / "_worktree"
        build_root = self.paths.builds_dir / "_cmake"

        self.view_builder.append_build_log("[build] Starting 1-click pipeline: Sync → Patch → Compile → Package & Activate...")

        def _prepare_and_start() -> dict[str, Any]:
            tc = detect_toolchain(preferred_rocm_python=preferred or None, data_dir=self.paths.data_dir)
            if not tc.ready:
                raise RuntimeError("Build environment is incomplete. Check missing components on the build card or expand Advanced Options.")
            if cancel_ev.is_set():
                return {"cancelled": True}

            # Stage 1/4: Sync upstream source repos automatically
            self.build_bridge.progress.emit(1, 4, 10.0, "[stage]")
            self.build_bridge.log_line.emit("[build] Step 1/4: Syncing upstream repositories...")
            sync_repositories(
                self.paths.repos_dir,
                proxy_url=proxy,
                log_cb=self.build_bridge.log_line.emit,
                cancel_event=cancel_ev,
                git_exe=tc.git,
            )
            if cancel_ev.is_set():
                return {"cancelled": True}

            # Stage 2/4: Apply official release.json blocks + optional extra patches
            self.build_bridge.progress.emit(2, 4, 30.0, "[stage]")
            self.build_bridge.log_line.emit("[build] Step 2/4: Preparing patched worktree...")
            manifest = load_release_manifest(rdna_repo)
            prep = prepare_patched_worktree(
                llama_repo,
                rdna_repo,
                worktree,
                mode="blocks",
                extra_patches=[Path(p) for p in extra_patches if p],
                log_cb=self.build_bridge.log_line.emit,
                cancel_event=cancel_ev,
                git_exe=tc.git,
            )
            if cancel_ev.is_set():
                return {"cancelled": True}

            plan = generate_build_plan(worktree, build_root, tc, options)
            env = build_clean_cmake_env(tc)
            log_path = self.paths.logs_dir / "build.log"
            safe_rel = re.sub(r"[^A-Za-z0-9._-]+", "-", str(manifest.release or "dev")).strip("-") or "dev"
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            snapshot_id = f"build-{safe_rel}-{stamp}"
            dest_bin = self.paths.builds_dir / snapshot_id / "bin"
            return {
                "cancelled": False,
                "tc": tc,
                "manifest": manifest,
                "prep": prep,
                "plan": plan,
                "env": env,
                "log_path": log_path,
                "snapshot_id": snapshot_id,
                "dest_bin": dest_bin,
            }

        def _on_prepare_err(err: str) -> None:
            self._build_preparing = False
            if cancel_ev.is_set():
                self.view_builder.set_build_state("cancelled")
                self.view_run.set_build_progress("cancelled", 0.0)
                self.view_builder.append_build_log("[build] Cancelled.")
                return
            self.view_builder.set_build_state("failed")
            self.view_run.set_build_progress("failed", 0.0)
            self.view_builder.append_build_log(f"[build] ERROR: {err}")

        def _on_ready(ctx: dict[str, Any]) -> None:
            if ctx.get("cancelled") or cancel_ev.is_set():
                self._build_preparing = False
                self.view_builder.set_build_state("cancelled")
                self.view_run.set_build_progress("cancelled", 0.0)
                self.view_builder.append_build_log("[build] Cancelled.")
                return

            self._refresh_manifest_and_patches()
            plan = ctx["plan"]
            steps = plan["steps"]
            snapshot_id = ctx["snapshot_id"]
            dest_bin = ctx["dest_bin"]
            self.view_builder.set_build_stage(3, 40.0)
            self._build_packaging = True
            try:
                self.build_runner.start_async(steps, env=ctx["env"], log_path=ctx["log_path"], cwd=worktree)
            except Exception as exc:
                self._build_packaging = False
                _on_prepare_err(str(exc))
                return
            self._build_preparing = False
            self.view_builder.append_build_log(
                f"[build] Step 3/4: Started {len(steps)} CMake step(s) ({plan['shape']}) -> {snapshot_id}."
            )

            def _watch_finish() -> Any:
                self.build_runner.wait()
                res = self.build_runner.last_result
                if cancel_ev.is_set() or (res is not None and res.state == "cancelled"):
                    return "cancelled"
                if not res or res.state != "succeeded":
                    return None
                self.build_bridge.progress.emit(4, 4, 92.0, "[stage]")
                self.build_bridge.log_line.emit("[build] Step 4/4: Packaging and activating build...")
                package_build_output(
                    plan["primary_bin_dir"],
                    dest_bin,
                    ctx["tc"],
                    extra_bin_dirs=plan.get("extra_bin_dirs"),
                    arch_bin_dirs=plan.get("arch_bin_dirs"),
                    collective_bin_dir=plan.get("collective_bin_dir"),
                )
                if cancel_ev.is_set():
                    return "cancelled"
                return self.snapshots_mgr.register_self_build(
                    dest_bin,
                    snapshot_id=snapshot_id,
                    label=f"{ctx['manifest'].release} ({','.join(options.gpu_targets)})",
                    release_tag=ctx["manifest"].release,
                    base_commit=ctx["manifest"].base,
                    gpu_targets=options.gpu_targets,
                    shape=plan["shape"],
                    cmake_flags=options.to_cmake_flags_dict(),
                    applied_patches=list(ctx["prep"].get("applied_patches", [])),
                )

            def _on_finish_ok(snap: Any) -> None:
                self._build_packaging = False
                self._building = False
                if snap == "cancelled" or cancel_ev.is_set():
                    self.view_builder.set_build_state("cancelled")
                    self._update_server_badge()
                    self.view_builder.append_build_log("[build] Cancelled before packaging/activation.")
                    return
                if snap is None:
                    self._update_server_badge()
                    return
                self.snapshots_mgr.set_active(snap.id, self.settings)
                self._sync_snapshots_ui()
                self._refresh_runtime_validation()
                self.refresh_hip_devices()
                self.view_builder.set_build_state("succeeded")
                self._update_server_badge()
                self.view_builder.append_build_log(f"[build] Packaged & activated snapshot: {snap.id}")

            def _on_finish_err(err: str) -> None:
                self._build_packaging = False
                self._building = False
                self.view_builder.set_build_state("failed")
                self._update_server_badge()
                self.view_builder.append_build_log(f"[build] Packaging/register ERROR: {err}")
                self._sync_snapshots_ui()

            self._run_async(_watch_finish, on_ok=_on_finish_ok, on_err=_on_finish_err)

        self._run_async(
            _prepare_and_start,
            on_ok=_on_ready,
            on_err=_on_prepare_err,
        )

    def import_local_bin(self, bin_dir: str) -> None:
        p = Path(bin_dir)
        try:
            snap = self.snapshots_mgr.import_local_bin(p, label=p.name or "imported-bin")
            self.snapshots_mgr.set_active(snap.id, self.settings)
            self._sync_snapshots_ui()
            self._refresh_runtime_validation()
            self.refresh_hip_devices()
        except Exception as exc:
            QMessageBox.critical(self, self.i18n.tr("app.title"), str(exc))

    def activate_snapshot(self, snapshot_id: str) -> None:
        try:
            self.snapshots_mgr.set_active(snapshot_id, self.settings)
            self._sync_snapshots_ui()
            self._refresh_runtime_validation()
            self.refresh_hip_devices()
        except Exception as exc:
            QMessageBox.critical(self, self.i18n.tr("app.title"), str(exc))

    def delete_snapshot(self, snapshot_id: str, delete_files: bool) -> None:
        try:
            self.snapshots_mgr.delete_snapshot(snapshot_id, delete_files=delete_files, settings=self.settings)
            self._sync_snapshots_ui()
            self._refresh_runtime_validation()
        except Exception as exc:
            QMessageBox.critical(self, self.i18n.tr("app.title"), str(exc))

    def _current_launch_argv(self) -> list[str] | None:
        cmd = self.server_mgr.status().command
        if cmd:
            return list(cmd)
        plan = self.view_run.current_plan
        if plan is not None and plan.argv:
            return list(plan.argv)
        return None

    def _diagnose_text_and_jump(self, text: str) -> None:
        items = diagnose_logs(text, launch_argv=self._current_launch_argv())
        self.view_diagnostics.set_diagnosis_items(items)
        self.set_page(3)

    def run_diagnostics(self) -> None:
        logs = self.server_mgr.get_logs()
        if not logs:
            logs = self.view_run.txt_logs.toPlainText().splitlines()
        launch_argv = self._current_launch_argv()
        active = self.snapshots_mgr.get_active_snapshot(self.settings.active_build_id)
        bin_dir_str = str(active.bin_dir) if active is not None else ""

        def _collect() -> Any:
            rt_issues = None
            if bin_dir_str:
                rt = validate_bin_dir(Path(bin_dir_str), compute_hashes=False)
                if not rt.ok:
                    rt_issues = rt.to_dict()
            strays = self.server_mgr.find_stray_servers()
            stray_pids = [int(d["pid"]) for d in strays if isinstance(d, dict) and d.get("pid")]
            return diagnose_logs(
                logs,
                runtime_issues=rt_issues,
                stray_pids=stray_pids or None,
                launch_argv=launch_argv,
            )

        self._run_async(_collect, on_ok=self.view_diagnostics.set_diagnosis_items)

    def sweep_stray_servers(self) -> None:
        def _do() -> tuple[int, int]:
            strays = self.server_mgr.find_stray_servers()
            if not strays:
                return 0, 0
            killed = self.server_mgr.terminate_strays()
            return killed, len(strays)

        def _done(res: tuple[int, int]) -> None:
            killed, total = res
            if total == 0:
                self.view_diagnostics.set_sweep_status(self.i18n.tr("diag.sweep_none"))
            else:
                self.view_diagnostics.set_sweep_status(
                    self.i18n.tr("diag.sweep_done", killed=killed, total=total)
                )

        self._run_async(_do, on_ok=_done)

    def _on_settings_edited(self, payload: dict[str, Any]) -> None:
        if "theme" in payload:
            new_theme = "light" if str(payload["theme"]).lower() == "light" else "dark"
            if new_theme != self.settings.theme:
                self.apply_theme(new_theme)
        if "language" in payload:
            lang = "en" if str(payload["language"]).lower() == "en" else "zh"
            if lang != self.settings.language or lang != self.i18n.language:
                self.settings.language = lang
                self.i18n.set_language(lang)
        if "minimize_to_tray" in payload:
            self.settings.minimize_to_tray = bool(payload["minimize_to_tray"])
        if "start_minimized" in payload:
            self.settings.start_minimized = bool(payload["start_minimized"])
        if "proxy_enabled" in payload:
            self.settings.proxy_enabled = bool(payload["proxy_enabled"])
        if "proxy_url" in payload:
            self.settings.proxy_url = str(payload["proxy_url"])
        if "proxy_enabled" in payload or "proxy_url" in payload:
            self.view_models.set_proxy_url(self.settings.effective_proxy())
        rocm_py_changed = False
        if "preferred_rocm_python" in payload:
            if not isinstance(self.settings.last_run_config, dict):
                self.settings.last_run_config = {}
            self.settings.last_run_config["preferred_rocm_python"] = str(payload["preferred_rocm_python"]).strip()
            rocm_py_changed = True
        if "toolchain_sources" in payload and isinstance(payload["toolchain_sources"], dict):
            self.settings.toolchain_sources = dict(payload["toolchain_sources"])
        self._save_settings()
        if rocm_py_changed:
            self.refresh_toolchain()

    def _count_existing_models_sync(self) -> int:
        if self._cached_models:
            return sum(1 for m in self._cached_models if getattr(m, "complete", False))
        roots = dedupe_model_roots([self.paths.models_dir, *self.settings.model_roots])
        try:
            entries = self.scanner.scan(roots)
            self._cached_models = list(entries)
            return sum(1 for m in entries if getattr(m, "complete", False))
        except Exception:
            return 0

    def exec_modal_dialog(self, dlg: QDialog) -> int:
        """Execute a modal dialog over a dimmed backdrop for clear visual separation."""
        use_backdrop = self.isVisible()
        if use_backdrop and self._modal_backdrop is not None:
            self._modal_backdrop.setGeometry(self.rect())
            self._modal_backdrop.show()
            self._modal_backdrop.raise_()
        try:
            if self.isVisible():
                center = self.frameGeometry().center()
                dlg.move(
                    max(0, center.x() - dlg.width() // 2),
                    max(0, center.y() - dlg.height() // 2),
                )
            return int(dlg.exec())
        finally:
            if self._modal_backdrop is not None:
                self._modal_backdrop.hide()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        if getattr(self, "_modal_backdrop", None) is not None and self._modal_backdrop.isVisible():
            self._modal_backdrop.setGeometry(self.rect())

    def open_setup_wizard(self) -> None:
        existing_models = self._count_existing_models_sync()
        dlg = FirstRunWizard(
            self.i18n,
            initial_model_roots=self.settings.model_roots,
            initial_language=self.i18n.language,
            initial_theme=self.settings.theme,
            initial_minimize_to_tray=self.settings.minimize_to_tray,
            initial_mirror=self.settings.download_mirror,
            existing_model_count=existing_models,
            models_dir=self.paths.models_dir,
            data_dir=self.paths.data_dir,
            parent=self,
        )
        self._open_wizard = dlg
        try:
            accepted = self.exec_modal_dialog(dlg) == FirstRunWizard.DialogCode.Accepted
        finally:
            self._open_wizard = None
        if accepted:
            self.settings.language = dlg.selected_language
            self.settings.theme = dlg.selected_theme
            self.settings.minimize_to_tray = dlg.selected_minimize_to_tray
            self.settings.download_mirror = dlg.selected_mirror
            self.settings.model_roots = list(dlg.selected_model_roots)
            self.i18n.set_language(dlg.selected_language)
            self.apply_theme(dlg.selected_theme)
            self._save_settings()
            self.view_models.set_mirror(self.settings.download_mirror)
            self.view_models.set_roots(self.settings.model_roots)
            self.view_settings.load_settings(self.settings)
            if dlg.selected_engine_mode == "import" and dlg.selected_bin_dir:
                self.import_local_bin(dlg.selected_bin_dir)
            else:
                self.view_builder.set_selected_archs(dlg.selected_gpu_archs)
                self.set_page(2)
                if dlg.selected_auto_start_build:
                    opts = self.view_builder.build_options()
                    patches = self.view_builder.checked_extra_patches()
                    if self._last_toolchain is not None and not self._last_toolchain.ready:
                        self.start_toolchain_prepare_and_build(opts, patches)
                    else:
                        self.start_self_build(opts, patches)
            if dlg.selected_download_spec is not None:
                self.start_model_download(dlg.selected_download_spec)
            self.rescan_models()

    def bring_to_front(self) -> None:
        """Restore window from tray/minimized state and bring it to the foreground."""
        was_minimized = bool(self.windowState() & Qt.WindowState.WindowMinimized)
        self.setWindowState(
            (self.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive
        )
        self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()
        if sys.platform == "win32" and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            try:
                user32 = ctypes.windll.user32
                hwnd = ctypes.c_void_p(int(self.winId()))
                if was_minimized:
                    user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
                    user32.ShowWindow.restype = ctypes.c_int
                    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
                user32.SetForegroundWindow.restype = ctypes.c_int
                user32.SetForegroundWindow(hwnd)
            except Exception:
                pass
        if self._open_wizard is not None:
            self._open_wizard.raise_()
            self._open_wizard.activateWindow()
        self.tray_controller.refresh_texts()

    def toggle_visibility(self) -> None:
        if self.isVisible() and not self.isMinimized():
            self.hide()
        else:
            self.bring_to_front()
            return
        self.tray_controller.refresh_texts()

    def quit_application(self) -> None:
        self._explicit_quit = True
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if (
            not self._explicit_quit
            and self.settings.minimize_to_tray
            and self.tray_controller.tray.isVisible()
        ):
            event.ignore()
            self.hide()
            self.tray_controller.refresh_texts()
            self.tray_controller.notify_minimized_once()
            return

        # Graceful shutdown of background workers, processes, signal bridges, and tray icon
        self._closing = True
        self._toolchain_cancel_event.set()
        pending_req = self._pending_admin_req
        if isinstance(pending_req, dict):
            pending_req["result"] = False
            ev = pending_req.get("event")
            if isinstance(ev, threading.Event):
                ev.set()
        self._pending_admin_req = None
        self._save_run_timer.stop()
        self._health_probe_timer.stop()
        try:
            self._persist_run_config_now()
        except Exception:
            pass
        self.telemetry_poller.stop()
        self.server_bridge.detach(self.server_mgr)
        self.build_bridge.detach(self.build_runner)
        self.download_bridge.detach(self.download_mgr)
        try:
            self.download_mgr.close()
        except Exception:
            pass
        try:
            self.view_models.shutdown_tasks()
        except Exception:
            pass
        try:
            self.build_runner.cancel()
        except Exception:
            pass
        try:
            self.server_mgr.close()
        except Exception:
            pass
        for task in list(self._tasks):
            try:
                task.blockSignals(True)
            except Exception:
                pass
            if task.isRunning():
                task.wait(2000)
        self._tasks.clear()
        self.tray_controller.hide()
        event.accept()
        if self._explicit_quit:
            app = QApplication.instance()
            if app is not None:
                app.quit()
