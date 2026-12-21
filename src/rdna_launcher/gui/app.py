"""QApplication entrypoint for the native Windows PySide6 desktop client."""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ..core.settings import load_settings
from ..paths import LauncherPaths, resolve_paths
from ..version import APP_ID, APP_NAME, APP_VERSION
from .icon import create_app_icon
from .main_window import MainWindow
from .single_instance import SingleInstanceGuard
from .theme import get_stylesheet


def run_gui(paths: LauncherPaths | None = None) -> int:
    """Launch the RDNA-Boosts native desktop GUI and system tray."""
    resolved = paths if paths is not None else resolve_paths()
    resolved.ensure_dirs()
    settings = load_settings(resolved.settings_file)

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName(APP_ID)
    app.setApplicationVersion(APP_VERSION)
    app.setWindowIcon(create_app_icon("idle"))
    app.setQuitOnLastWindowClosed(False)
    app.setStyleSheet(get_stylesheet(settings.theme))

    guard = SingleInstanceGuard(resolved.data_dir, parent=app)
    if not guard.try_acquire_or_wake():
        # An existing instance is already running and has been signaled to come to front.
        return 0

    window = MainWindow(resolved, settings, enable_background_services=True)
    guard.wake_requested.connect(window.bring_to_front)
    app.aboutToQuit.connect(guard.release)
    window.tray_controller.show()

    should_wizard = not settings.active_build_id and not settings.model_roots
    if settings.start_minimized and window.tray_controller.tray.isVisible():
        window.hide()
    else:
        window.show()
        if should_wizard:
            window.open_setup_wizard()

    if owns_app:
        try:
            return int(app.exec())
        finally:
            guard.release()
    return 0
