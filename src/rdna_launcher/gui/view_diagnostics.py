"""Page 4 — Telemetry & Diagnostics: live D3DKMT VRAM + WDDM shared memory, runtime check & sweep."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..core.diagnose import DiagnosisItem
from ..hardware.hw_info import HostInfo
from ..hardware.rocm_runtime import RuntimeValidationReport
from ..hardware.sensors import GpuVramReading, TelemetrySnapshot
from .i18n import I18n


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def _gib(b: int) -> str:
    return f"{b / (1024.0 ** 3):.2f} GiB"


def _card(title: str = "") -> tuple[QFrame, QVBoxLayout, QLabel]:
    frame = QFrame()
    frame.setProperty("card", "true")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(10)
    lbl = QLabel(title)
    lbl.setObjectName("cardTitle")
    lay.addWidget(lbl)
    return frame, lay, lbl


class DiagnosticsView(QWidget):
    """Per-GPU D3DKMT VRAM / Non Local Usage cards, host info, runtime validation, diagnostics."""

    run_diagnostics_requested = Signal()
    sweep_strays_requested = Signal()

    def __init__(self, i18n: I18n, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._last_snapshot: TelemetrySnapshot | None = None
        self._host_info: HostInfo | None = None
        self._runtime_report: RuntimeValidationReport | None = None
        self._last_items: list[DiagnosisItem] = []
        self._diagnosis_ran: bool = False

        self._build_ui()
        self._i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(0, 0, 8, 14)
        lay.setSpacing(12)
        scroll.setWidget(root)
        outer.addWidget(scroll, 1)

        # GPU Telemetry Cards container (dynamic grid)
        self.gpu_grid_widget = QWidget()
        self.gpu_grid = QGridLayout(self.gpu_grid_widget)
        self.gpu_grid.setContentsMargins(0, 0, 0, 0)
        self.gpu_grid.setHorizontalSpacing(12)
        self.gpu_grid.setVerticalSpacing(12)
        lay.addWidget(self.gpu_grid_widget)

        # Host RAM Card
        c_ram, l_ram, self.lbl_c_ram = _card()
        ram_hdr = QHBoxLayout()
        ram_hdr.addWidget(self.lbl_c_ram)
        ram_hdr.addStretch(1)
        self.lbl_ram_val = QLabel("--")
        self.lbl_ram_val.setObjectName("mutedLabel")
        ram_hdr.addWidget(self.lbl_ram_val)
        l_ram.removeWidget(self.lbl_c_ram)
        l_ram.insertLayout(0, ram_hdr)
        self.bar_ram = QProgressBar()
        self.bar_ram.setRange(0, 100)
        l_ram.addWidget(self.bar_ram)
        lay.addWidget(c_ram)

        # Middle two-column: Host Info | Active Runtime Check
        mid = QHBoxLayout()
        mid.setSpacing(12)

        c_host, l_host, self.lbl_c_host = _card()
        self.lbl_host_info = QLabel("--")
        self.lbl_host_info.setWordWrap(True)
        self.lbl_host_info.setObjectName("mutedLabel")
        l_host.addWidget(self.lbl_host_info)
        l_host.addStretch(1)
        mid.addWidget(c_host, 1)

        c_rt, l_rt, self.lbl_c_rt = _card()
        rt_hdr = QHBoxLayout()
        rt_hdr.addWidget(self.lbl_c_rt)
        rt_hdr.addStretch(1)
        self.badge_rt = QLabel("--")
        self.badge_rt.setProperty("pill", "true")
        rt_hdr.addWidget(self.badge_rt)
        l_rt.removeWidget(self.lbl_c_rt)
        l_rt.insertLayout(0, rt_hdr)
        self.txt_runtime = QPlainTextEdit()
        self.txt_runtime.setReadOnly(True)
        self.txt_runtime.setFixedHeight(112)
        l_rt.addWidget(self.txt_runtime)
        mid.addWidget(c_rt, 1)
        lay.addLayout(mid)

        # Diagnostics & Cleanup Card
        c_act, l_act, self.lbl_c_act = _card()
        act_row = QHBoxLayout()
        self.btn_diag = QPushButton()
        self.btn_diag.setProperty("variant", "primary")
        self.btn_diag.clicked.connect(self.run_diagnostics_requested.emit)
        self.btn_sweep = QPushButton()
        self.btn_sweep.setProperty("variant", "danger")
        self.btn_sweep.clicked.connect(self.sweep_strays_requested.emit)
        act_row.addWidget(self.btn_diag)
        act_row.addWidget(self.btn_sweep)
        act_row.addStretch(1)
        self.lbl_sweep_status = QLabel("")
        self.lbl_sweep_status.setObjectName("mutedLabel")
        act_row.addWidget(self.lbl_sweep_status)
        l_act.addLayout(act_row)

        self.txt_diag = QPlainTextEdit()
        self.txt_diag.setReadOnly(True)
        self.txt_diag.setMinimumHeight(140)
        l_act.addWidget(self.txt_diag, 1)
        lay.addWidget(c_act, 1)

    def update_telemetry(self, snap: TelemetrySnapshot) -> None:
        self._last_snapshot = snap
        self._render_telemetry()

    def _render_telemetry(self) -> None:
        t = self._i18n.tr
        snap = self._last_snapshot
        if snap is None:
            self.lbl_ram_val.setText(t("diag.loading"))
            return

        # Clear GPU cards
        while self.gpu_grid.count():
            item = self.gpu_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        adapters: list[GpuVramReading] = list(snap.adapters)
        if not adapters:
            empty_c, empty_l, _ = _card(t("diag.vram_dedicated"))
            msg = QLabel(snap.error or "No D3DKMT GPU adapters reported.")
            msg.setObjectName("mutedLabel")
            empty_l.addWidget(msg)
            self.gpu_grid.addWidget(empty_c, 0, 0)
        else:
            for idx, gpu in enumerate(adapters):
                card, cl, title_lbl = _card(gpu.name or f"GPU {idx}")
                hdr = QHBoxLayout()
                hdr.addWidget(title_lbl)
                hdr.addStretch(1)
                tag = QLabel(f"LUID {gpu.luid}" if gpu.luid else gpu.hw_key)
                tag.setProperty("pill", "info")
                hdr.addWidget(tag)
                cl.removeWidget(title_lbl)
                cl.insertLayout(0, hdr)

                # Dedicated VRAM bar
                ded_total = max(1, gpu.total_bytes)
                ded_pct = min(100, int(round((gpu.used_bytes / ded_total) * 100.0)))
                d_row = QHBoxLayout()
                d_row.addWidget(QLabel(t("diag.vram_dedicated")))
                d_val = QLabel(f"{_gib(gpu.used_bytes)} / {_gib(gpu.total_bytes)} ({ded_pct}%)")
                d_val.setObjectName("mutedLabel")
                d_row.addWidget(d_val, 0, Qt.AlignmentFlag.AlignRight)
                cl.addLayout(d_row)
                d_bar = QProgressBar()
                d_bar.setRange(0, 100)
                d_bar.setValue(ded_pct)
                d_bar.setProperty("tone", "ok" if ded_pct < 80 else ("warn" if ded_pct < 95 else "error"))
                _repolish(d_bar)
                cl.addWidget(d_bar)

                # WDDM Shared Memory (Non Local Usage) bar
                sh_limit = max(1, gpu.shared_limit_bytes) if gpu.shared_limit_bytes else max(1, gpu.total_bytes)
                sh_pct = min(100, int(round((gpu.shared_used_bytes / sh_limit) * 100.0)))
                s_row = QHBoxLayout()
                s_row.addWidget(QLabel(t("diag.vram_shared")))
                s_val = QLabel(f"{_gib(gpu.shared_used_bytes)} / {_gib(gpu.shared_limit_bytes)}")
                s_val.setObjectName("mutedLabel")
                s_row.addWidget(s_val, 0, Qt.AlignmentFlag.AlignRight)
                cl.addLayout(s_row)
                s_bar = QProgressBar()
                s_bar.setRange(0, 100)
                s_bar.setValue(sh_pct)
                s_bar.setProperty("tone", "accent" if gpu.shared_used_bytes > 512 * 1024 * 1024 else "info")
                _repolish(s_bar)
                cl.addWidget(s_bar)

                self.gpu_grid.addWidget(card, idx // 2, idx % 2)

        # Host RAM
        hm = snap.host_memory
        if hm is not None and hm.total_bytes > 0:
            pct = min(100, int(round((hm.used_bytes / hm.total_bytes) * 100.0)))
            self.bar_ram.setValue(pct)
            self.bar_ram.setProperty("tone", "ok" if pct < 75 else ("warn" if pct < 90 else "error"))
            _repolish(self.bar_ram)
            self.lbl_ram_val.setText(f"{_gib(hm.used_bytes)} / {_gib(hm.total_bytes)} ({pct}%)")

    def set_host_info(self, info: HostInfo) -> None:
        self._host_info = info
        self._render_host_info()

    def _render_host_info(self) -> None:
        info = self._host_info
        if info is None:
            self.lbl_host_info.setText(self._i18n.tr("diag.loading"))
            return
        lines = [
            f"OS: {info.os_name} {info.os_release} ({info.os_version})",
            f"CPU: {info.machine} · {info.cpu_count} logical cores",
            f"RAM Total: {_gib(info.ram_total_bytes)} (Avail: {_gib(info.ram_available_bytes)})",
            f"Python: {info.python_version}",
        ]
        for k, v in (info.disk_free_bytes or {}).items():
            lines.append(f"Disk Free ({k}): {_gib(v)}")
        self.lbl_host_info.setText("\n".join(lines))

    def set_runtime_report(self, report: RuntimeValidationReport | None) -> None:
        self._runtime_report = report
        self._render_runtime_report()

    def _render_runtime_report(self) -> None:
        t = self._i18n.tr
        r = self._runtime_report
        if r is None:
            self.badge_rt.setText(t("common.not_set"))
            self.badge_rt.setProperty("pill", "true")
            _repolish(self.badge_rt)
            self.txt_runtime.setPlainText(t("diag.runtime.none"))
            return
        self.badge_rt.setText(t("common.ready") if r.ok else t("common.warn"))
        self.badge_rt.setProperty("pill", "ok" if r.ok else "warn")
        _repolish(self.badge_rt)
        lines = [f"bin_dir: {r.bin_dir}"]
        if r.library_file_counts:
            libs = ", ".join(f"{k}={v}" for k, v in r.library_file_counts.items())
            lines.append(f"libraries: {libs}")
        if r.missing_binaries:
            lines.append(f"missing_binaries: {', '.join(r.missing_binaries)}")
        if r.missing_rocm_dlls:
            lines.append(f"missing_rocm_dlls: {', '.join(r.missing_rocm_dlls)}")
        if r.missing_library_dirs:
            lines.append(f"missing_library_dirs: {', '.join(r.missing_library_dirs)}")
        for k, v in (r.dll_sha256 or {}).items():
            lines.append(f"SHA256 {k}: {v[:16]}…")
        for w in r.warnings:
            lines.append(f"WARN: {w}")
        self.txt_runtime.setPlainText("\n".join(lines))

    def set_diagnosis_items(self, items: list[DiagnosisItem]) -> None:
        self._diagnosis_ran = True
        self._last_items = list(items)
        self._render_diagnosis()

    def _render_diagnosis(self) -> None:
        is_zh = self._i18n.language == "zh"
        if not self._diagnosis_ran:
            self.txt_diag.setPlainText(self._i18n.tr("diag.not_run"))
            return
        if not self._last_items:
            self.txt_diag.setPlainText(self._i18n.tr("diag.no_issues"))
            return
        blocks = []
        for it in self._last_items:
            title = it.title_zh if is_zh else it.title_en
            cause = it.cause_zh if is_zh else it.cause_en
            fix = it.fix_zh if is_zh else it.fix_en
            blocks.append(f"[{it.severity.upper()}] {title} ({it.code})\n  Cause: {cause}\n  Fix: {fix}")
        self.txt_diag.setPlainText("\n\n".join(blocks))

    def set_sweep_status(self, message: str) -> None:
        self.lbl_sweep_status.setText(message)

    def retranslate(self) -> None:
        t = self._i18n.tr
        self.lbl_c_ram.setText(t("diag.host_ram"))
        self.lbl_c_host.setText(t("diag.card.host"))
        self.lbl_c_rt.setText(t("diag.card.runtime"))
        self.lbl_c_act.setText(t("diag.card.actions"))
        self.btn_diag.setText(t("diag.run_btn"))
        self.btn_diag.setToolTip(t("diag.run.tip"))
        self.btn_sweep.setText(t("diag.sweep_btn"))
        self.btn_sweep.setToolTip(t("diag.sweep.tip"))
        self._render_telemetry()
        self._render_host_info()
        self._render_runtime_report()
        self._render_diagnosis()
