"""Native Windows system tray controller (QSystemTrayIcon + QMenu)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, QUrl
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from .i18n import I18n
from .icon import IconStatus, create_app_icon


class LauncherTrayController(QObject):
    """Wraps QSystemTrayIcon with live state badge, native menu, and graceful quit."""

    def __init__(
        self,
        i18n: I18n,
        logs_dir: Path,
        *,
        on_toggle_window: Callable[[], None],
        on_start_server: Callable[[], None],
        on_stop_server: Callable[[], None],
        on_copy_api_url: Callable[[], None],
        on_quit: Callable[[], None],
        on_open_chat: Callable[[], None] | None = None,
        is_window_visible: Callable[[], bool] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._logs_dir = logs_dir
        self._on_toggle_window = on_toggle_window
        self._on_start_server = on_start_server
        self._on_stop_server = on_stop_server
        self._on_open_chat = on_open_chat or (lambda: None)
        self._on_copy_api_url = on_copy_api_url
        self._on_quit = on_quit
        self._is_window_visible = is_window_visible or (lambda: True)

        self._status: IconStatus = "idle"
        self._endpoint = "127.0.0.1:8080"
        self._notified_once = False

        self.tray = QSystemTrayIcon(create_app_icon("idle"), self)
        self.menu = QMenu()

        self.act_toggle = QAction(self)
        self.act_start = QAction(self)
        self.act_stop = QAction(self)
        self.act_open_chat = QAction(self)
        self.act_copy_url = QAction(self)
        self.act_open_logs = QAction(self)
        self.act_quit = QAction(self)

        self.act_toggle.triggered.connect(self._on_toggle_window)
        self.act_start.triggered.connect(self._on_start_server)
        self.act_stop.triggered.connect(self._on_stop_server)
        self.act_open_chat.triggered.connect(self._on_open_chat)
        self.act_copy_url.triggered.connect(self._on_copy_api_url)
        self.act_open_logs.triggered.connect(self._open_logs_folder)
        self.act_quit.triggered.connect(self._on_quit)

        self.menu.addAction(self.act_toggle)
        self.menu.addSeparator()
        self.menu.addAction(self.act_start)
        self.menu.addAction(self.act_stop)
        self.menu.addAction(self.act_open_chat)
        self.menu.addAction(self.act_copy_url)
        self.menu.addAction(self.act_open_logs)
        self.menu.addSeparator()
        self.menu.addAction(self.act_quit)
        self.menu.aboutToShow.connect(self.refresh_texts)

        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(self._on_activated)

        self._i18n.language_changed.connect(lambda _: self.refresh_texts())
        self.refresh_texts()
        self.set_status("idle", self._endpoint)

    def show(self) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show()

    def hide(self) -> None:
        self.tray.hide()

    def _open_logs_folder(self) -> None:
        try:
            self._logs_dir.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._logs_dir)))
        except Exception:
            pass

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._on_toggle_window()

    def notify_minimized_once(self) -> None:
        if self._notified_once:
            return
        self._notified_once = True
        if self.tray.isVisible() and QSystemTrayIcon.supportsMessages():
            self.tray.showMessage(
                self._i18n.tr("tray.minimized_title"),
                self._i18n.tr("tray.minimized_body"),
                create_app_icon(self._status),
                4000,
            )

    def set_status(self, status: IconStatus, endpoint: str | None = None) -> None:
        self._status = status
        if endpoint:
            self._endpoint = endpoint
        self.tray.setIcon(create_app_icon(status))
        self.act_start.setEnabled(status not in {"running", "starting"})
        self.act_stop.setEnabled(status in {"running", "starting"})
        self.act_open_chat.setEnabled(status == "running")
        self._update_tooltip()

    def _update_tooltip(self) -> None:
        if self._status == "running":
            tip = self._i18n.tr("tray.tooltip.running", endpoint=self._endpoint)
        elif self._status == "starting":
            tip = self._i18n.tr("tray.tooltip.loading")
        elif self._status == "building":
            tip = self._i18n.tr("tray.tooltip.building")
        elif self._status == "error":
            tip = self._i18n.tr("tray.tooltip.error")
        else:
            tip = self._i18n.tr("tray.tooltip.idle")
        self.tray.setToolTip(tip)

    def refresh_texts(self) -> None:
        visible = self._is_window_visible()
        self.act_toggle.setText(self._i18n.tr("tray.hide" if visible else "tray.show"))
        self.act_start.setText(self._i18n.tr("tray.start_server"))
        self.act_stop.setText(self._i18n.tr("tray.stop_server"))
        self.act_open_chat.setText(self._i18n.tr("tray.open_chat"))
        self.act_copy_url.setText(self._i18n.tr("tray.copy_url"))
        self.act_open_logs.setText(self._i18n.tr("tray.open_logs"))
        self.act_quit.setText(self._i18n.tr("tray.quit"))
        self._update_tooltip()
        # Keep app window icon synchronized when idle
        app = QApplication.instance()
        if app is not None and not app.windowIcon().isNull():
            pass
