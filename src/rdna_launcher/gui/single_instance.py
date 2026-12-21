"""Single-instance guard using Qt QLocalServer/QLocalSocket to wake an already-running window."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket


def build_instance_key(data_dir: Path) -> str:
    """Return a deterministic per-data-dir local IPC server name."""
    norm = os.path.normcase(str(Path(data_dir).resolve()))
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"rdna-boosts-launcher-{digest}"


class SingleInstanceGuard(QObject):
    """Ensures at most one GUI instance runs per data directory and wakes the existing one."""

    wake_requested = Signal()

    def __init__(self, data_dir: Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.server_name = build_instance_key(data_dir)
        self._server: QLocalServer | None = None
        self._active = False

    @property
    def is_primary(self) -> bool:
        return self._active

    def try_acquire_or_wake(self, timeout_ms: int = 500) -> bool:
        """Acquire primary instance lock, or wake an already-running instance.

        Returns True if this process is the primary instance, or False if an
        existing instance is running and has been signaled to come to front.
        """
        if self._ping_existing(timeout_ms=timeout_ms):
            return False

        # Clean up any stale socket left behind after a crash and start listening.
        QLocalServer.removeServer(self.server_name)
        server = QLocalServer(self)
        server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        if not server.listen(self.server_name):
            # Another instance may have won the race between ping and listen.
            if self._ping_existing(timeout_ms=timeout_ms):
                server.deleteLater()
                return False
            # Last-chance retry after explicit cleanup.
            QLocalServer.removeServer(self.server_name)
            if not server.listen(self.server_name):
                server.deleteLater()
                return True  # Degrade gracefully rather than blocking launch.

        server.newConnection.connect(self._on_new_connection)
        self._server = server
        self._active = True
        return True

    def _ping_existing(self, timeout_ms: int = 500) -> bool:
        sock = QLocalSocket(self)
        try:
            sock.connectToServer(self.server_name)
            if not sock.waitForConnected(max(100, int(timeout_ms))):
                return False
            sock.write(b"WAKE\n")
            sock.flush()
            sock.waitForBytesWritten(max(100, int(timeout_ms)))
            sock.waitForReadyRead(max(100, int(timeout_ms)))
            sock.disconnectFromServer()
            return True
        except Exception:
            return False
        finally:
            sock.deleteLater()

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            conn = self._server.nextPendingConnection()
            if conn is None:
                continue
            try:
                conn.waitForReadyRead(250)
                payload = bytes(conn.readAll()).decode("utf-8", errors="ignore").strip()
                conn.write(b"OK\n")
                conn.flush()
                conn.waitForBytesWritten(250)
                conn.disconnectFromServer()
                if not payload or payload.upper().startswith("WAKE"):
                    self.wake_requested.emit()
            finally:
                conn.deleteLater()

    def release(self) -> None:
        """Close and remove the local server cleanly on application exit."""
        self._active = False
        if self._server is not None:
            try:
                self._server.close()
            except Exception:
                pass
            try:
                QLocalServer.removeServer(self.server_name)
            except Exception:
                pass
            self._server.deleteLater()
            self._server = None
