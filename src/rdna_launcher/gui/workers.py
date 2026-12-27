"""Background QThread workers and thread-safe Qt signal bridges."""
from __future__ import annotations

import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from ..hardware.sensors import read_telemetry


class GenericAsyncTask(QThread):
    """Run any blocking pure-stdlib callable off the GUI thread."""

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: Any,
        parent: QObject | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(parent)
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        try:
            result = self._fn(*self._args, **self._kwargs)
        except Exception as exc:
            self.failed.emit(f"{exc}\n{traceback.format_exc(limit=3)}")
            return
        self.succeeded.emit(result)


class _TelemetryWorker(QObject):
    snapshot_ready = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._busy = False
        self._target_pid: int | None = None

    def set_target_pid(self, pid: int | None) -> None:
        self._target_pid = pid

    def poll(self) -> None:
        if self._busy:
            return
        self._busy = True
        try:
            snap = read_telemetry(self._target_pid)
            self.snapshot_ready.emit(snap)
        except Exception:
            pass
        finally:
            self._busy = False


class TelemetryPoller(QObject):
    """Polls D3DKMTQueryStatistics & host memory every interval_ms off the UI thread."""

    snapshot_ready = Signal(object)

    def __init__(self, interval_ms: int = 2000, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread = QThread(self)
        self._worker = _TelemetryWorker()
        self._worker.moveToThread(self._thread)
        self._worker.snapshot_ready.connect(self.snapshot_ready)
        self._thread.finished.connect(self._worker.deleteLater)

        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._worker.poll)

    def set_target_pid(self, pid: int | None) -> None:
        self._worker.set_target_pid(pid)

    def start(self) -> None:
        if not self._thread.isRunning():
            self._thread.start()
        if not self._timer.isActive():
            self._timer.start()
            QTimer.singleShot(50, self._worker.poll)

    def poll_now(self) -> None:
        if self._thread.isRunning():
            QTimer.singleShot(0, self._worker.poll)

    def stop(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
        if self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(2500)


class ServerSignalBridge(QObject):
    """Thread-safe Qt signal adapter for LlamaServerManager callbacks."""

    log_line = Signal(str)
    state_changed = Signal(str)

    def attach(self, manager: Any) -> None:
        manager.add_log_listener(self._on_log)
        manager.add_state_listener(self._on_state)

    def detach(self, manager: Any) -> None:
        try:
            manager.remove_log_listener(self._on_log)
        except Exception:
            pass
        try:
            manager.remove_state_listener(self._on_state)
        except Exception:
            pass

    def _on_log(self, line: str) -> None:
        self.log_line.emit(line)

    def _on_state(self, state: str) -> None:
        self.state_changed.emit(str(state))


class BuildSignalBridge(QObject):
    """Thread-safe Qt signal adapter for RdnaBuildRunner callbacks."""

    log_line = Signal(str)
    state_changed = Signal(str)
    progress = Signal(int, int, float, str)

    def attach(self, runner: Any) -> None:
        runner.add_log_listener(self._on_log)
        runner.add_state_listener(self._on_state)
        runner.add_progress_listener(self._on_progress)

    def detach(self, runner: Any) -> None:
        for fn_name, cb in (
            ("remove_log_listener", self._on_log),
            ("remove_state_listener", self._on_state),
            ("remove_progress_listener", self._on_progress),
        ):
            try:
                fn = getattr(runner, fn_name, None)
                if callable(fn):
                    fn(cb)
            except Exception:
                pass

    def _on_log(self, line: str) -> None:
        self.log_line.emit(line)

    def _on_state(self, state: str) -> None:
        self.state_changed.emit(str(state))

    def _on_progress(self, step_idx: int, total_steps: int, pct: float, label: str) -> None:
        self.progress.emit(int(step_idx), int(total_steps), float(pct), str(label))


class DownloadSignalBridge(QObject):
    """Thread-safe Qt signal adapter for ModelDownloadManager callbacks."""

    job_updated = Signal(object)  # DownloadJobStatus

    def attach(self, manager: Any) -> None:
        manager.add_listener(self._on_job_updated)

    def detach(self, manager: Any) -> None:
        try:
            manager.remove_listener(self._on_job_updated)
        except Exception:
            pass

    def _on_job_updated(self, status: Any) -> None:
        self.job_updated.emit(status)


class ToolchainSignalBridge(QObject):
    """Thread-safe Qt signal adapter for toolchain_installer callbacks."""

    progress = Signal(object)  # InstallProgress
    log_line = Signal(str)
    admin_prompt = Signal(object)  # dict {event, approved, key}
