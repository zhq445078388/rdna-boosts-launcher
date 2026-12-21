"""Page 1 — Run Console: native configuration, VRAM/RAM budget, CLI preview, and live logs."""
from __future__ import annotations

import os
import shlex
import subprocess
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..derive.rdna_derive import derive_launch_plan
from ..derive.resolve import apply_preset, normalize_devices
from ..derive.types import DerivedPlan, LaunchConfig, PresetId
from ..hardware.devices import HipDevice
from ..models.library import ModelEntry
from .i18n import I18n

_KV_QUANTS = ("q8_0", "f16", "q4_0", "q5_1", "bf16", "iq4_nl", "f8_e4m3")
_PRESETS: list[tuple[PresetId, str]] = [
    ("rdna_auto", "run.preset.auto"),
    ("dual_gpu_moe", "run.preset.dual_gpu_moe"),
    ("single_gpu_spill", "run.preset.single_gpu_spill"),
    ("full_vram_fast", "run.preset.full_vram_fast"),
]


def _make_card(title_text: str = "") -> tuple[QFrame, QVBoxLayout, QLabel | None]:
    frame = QFrame()
    frame.setProperty("card", "true")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(10)
    lbl = None
    if title_text:
        lbl = QLabel(title_text)
        lbl.setObjectName("cardTitle")
        lay.addWidget(lbl)
    return frame, lay, lbl


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class RunConsoleView(QWidget):
    """Two-column desktop run console with live derivation and server log streaming."""

    start_requested = Signal(object)  # DerivedPlan
    stop_requested = Signal()
    refresh_devices_requested = Signal()
    diagnose_requested = Signal(str)
    copy_api_requested = Signal(str)
    run_config_changed = Signal(object)  # dict[str, Any]

    def __init__(
        self,
        i18n: I18n,
        *,
        default_heatmap_dir: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._default_heatmap_dir = default_heatmap_dir
        self._models: list[ModelEntry] = []
        self._devices: list[HipDevice] = []
        self._device_checks: list[QCheckBox] = []
        self._host_ram_available_mib: int = 0
        self._executable: str = "llama-server.exe"
        self._active_preset: PresetId = "rdna_auto"
        self._server_state: str = "stopped"
        self._has_active_build: bool = False
        self._current_plan: DerivedPlan | None = None
        self._suppress_update = False
        self._pending_model_path: str = ""
        self._pending_selected_devices: list[int] | None = None

        self._build_ui()
        self._i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()
        self.recompute_plan()

    @property
    def current_plan(self) -> DerivedPlan | None:
        return self._current_plan

    @property
    def endpoint(self) -> str:
        host = self.edit_host.text().strip() or "127.0.0.1"
        port = self.spin_port.value()
        return f"{host}:{port}"

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        # LEFT: Scrollable configuration panel
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(360)
        left_container = QWidget()
        left_lay = QVBoxLayout(left_container)
        left_lay.setContentsMargins(0, 0, 8, 8)
        left_lay.setSpacing(12)
        left_scroll.setWidget(left_container)
        splitter.addWidget(left_scroll)

        # Card 1: Model & Quick Presets
        card_model, lay_model, self.lbl_card_model = _make_card("Model")
        self.form_model = QFormLayout()
        self.form_model.setHorizontalSpacing(14)
        self.form_model.setVerticalSpacing(8)
        self.combo_model = QComboBox()
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        self.lbl_model_select = QLabel()
        self.form_model.addRow(self.lbl_model_select, self.combo_model)
        lay_model.addLayout(self.form_model)

        self.model_meta_lbl = QLabel()
        self.model_meta_lbl.setObjectName("mutedLabel")
        self.model_meta_lbl.setWordWrap(True)
        lay_model.addWidget(self.model_meta_lbl)

        attach_row = QHBoxLayout()
        self.chk_mmproj = QCheckBox()
        self.chk_mmproj.toggled.connect(self.recompute_plan)
        self.chk_auto_mtp = QCheckBox()
        self.chk_auto_mtp.toggled.connect(self._on_auto_mtp_toggled)
        attach_row.addWidget(self.chk_mmproj)
        attach_row.addWidget(self.chk_auto_mtp)
        attach_row.addStretch(1)
        lay_model.addLayout(attach_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        self.preset_buttons: dict[PresetId, QPushButton] = {}
        for pid, _key in _PRESETS:
            btn = QPushButton()
            btn.setProperty("variant", "preset")
            btn.clicked.connect(lambda _=False, p=pid: self.apply_preset_by_id(p))
            self.preset_buttons[pid] = btn
            preset_row.addWidget(btn, 1)
        lay_model.addLayout(preset_row)
        left_lay.addWidget(card_model)

        # Card 2: GPU Topology
        card_gpu, lay_gpu, self.lbl_card_gpu = _make_card("GPU")
        gpu_top = QHBoxLayout()
        self.btn_refresh_gpu = QPushButton()
        self.btn_refresh_gpu.setProperty("variant", "secondary")
        self.btn_refresh_gpu.clicked.connect(self.refresh_devices_requested.emit)
        self.lbl_gpu_hint = QLabel()
        self.lbl_gpu_hint.setObjectName("mutedLabel")
        gpu_top.addWidget(self.btn_refresh_gpu)
        gpu_top.addWidget(self.lbl_gpu_hint, 1)
        lay_gpu.addLayout(gpu_top)

        self.gpu_list_container = QWidget()
        self.gpu_list_layout = QVBoxLayout(self.gpu_list_container)
        self.gpu_list_layout.setContentsMargins(2, 2, 2, 2)
        self.gpu_list_layout.setSpacing(4)
        lay_gpu.addWidget(self.gpu_list_container)

        form_gpu = QFormLayout()
        form_gpu.setHorizontalSpacing(14)
        form_gpu.setVerticalSpacing(8)
        self.lbl_split_mode = QLabel()
        self.combo_split_mode = QComboBox()
        self.combo_split_mode.addItem("None", "none")
        self.combo_split_mode.addItem("Layer", "layer")
        self.combo_split_mode.addItem("Tensor", "tensor")
        self.combo_split_mode.currentIndexChanged.connect(self.recompute_plan)
        form_gpu.addRow(self.lbl_split_mode, self.combo_split_mode)

        self.lbl_tensor_split = QLabel()
        self.edit_tensor_split = QLineEdit()
        self.edit_tensor_split.textChanged.connect(self.recompute_plan)
        form_gpu.addRow(self.lbl_tensor_split, self.edit_tensor_split)
        lay_gpu.addLayout(form_gpu)

        self.lbl_sm_help = QLabel()
        self.lbl_sm_help.setObjectName("mutedLabel")
        self.lbl_sm_help.setWordWrap(True)
        lay_gpu.addWidget(self.lbl_sm_help)
        left_lay.addWidget(card_gpu)

        # Card 3: MoE Expert Cache (First-Class RDNA-Boosts)
        card_moe, lay_moe, self.lbl_card_moe = _make_card("MoE")
        form_moe = QFormLayout()
        form_moe.setHorizontalSpacing(14)
        form_moe.setVerticalSpacing(8)

        self.lbl_moe_mode = QLabel()
        self.combo_moe_mode = QComboBox()
        self.combo_moe_mode.addItem("Auto", "auto")
        self.combo_moe_mode.addItem("Dynamic (-cmoe)", "cmoe")
        self.combo_moe_mode.addItem("Classic (-ncmoe)", "ncmoe")
        self.combo_moe_mode.addItem("Off", "none")
        self.combo_moe_mode.currentIndexChanged.connect(self._on_moe_mode_changed)
        form_moe.addRow(self.lbl_moe_mode, self.combo_moe_mode)

        self.lbl_lme_mode = QLabel()
        lme_row = QHBoxLayout()
        self.combo_lme_mode = QComboBox()
        self.combo_lme_mode.addItem("Auto", "auto")
        self.combo_lme_mode.addItem("Mirror", "mirror")
        self.combo_lme_mode.addItem("Manual GiB", "manual")
        self.combo_lme_mode.addItem("Off", "off")
        self.combo_lme_mode.currentIndexChanged.connect(self._on_lme_mode_changed)
        self.spin_lme_gib = QSpinBox()
        self.spin_lme_gib.setRange(1, 1024)
        self.spin_lme_gib.setValue(16)
        self.spin_lme_gib.setSuffix(" GiB")
        self.spin_lme_gib.valueChanged.connect(self.recompute_plan)
        lme_row.addWidget(self.combo_lme_mode, 1)
        lme_row.addWidget(self.spin_lme_gib)
        form_moe.addRow(self.lbl_lme_mode, lme_row)

        self.lbl_lme_hint = QLabel()
        self.lbl_lme_hint.setObjectName("accentLabel")
        self.lbl_lme_hint.setWordWrap(True)
        form_moe.addRow("", self.lbl_lme_hint)

        self.lbl_heatmap = QLabel()
        self.combo_heatmap = QComboBox()
        self.combo_heatmap.addItem("Off (0)", "off")
        self.combo_heatmap.addItem("On (1)", "on")
        self.combo_heatmap.addItem("Read-Only (load)", "load")
        self.combo_heatmap.setCurrentIndex(1)
        self.combo_heatmap.currentIndexChanged.connect(self.recompute_plan)
        form_moe.addRow(self.lbl_heatmap, self.combo_heatmap)

        self.lbl_heatmap_dir = QLabel()
        hdir_row = QHBoxLayout()
        self.edit_heatmap_dir = QLineEdit()
        self.edit_heatmap_dir.textChanged.connect(self.recompute_plan)
        self.btn_browse_heatmap = QPushButton()
        self.btn_browse_heatmap.clicked.connect(self._browse_heatmap_dir)
        hdir_row.addWidget(self.edit_heatmap_dir, 1)
        hdir_row.addWidget(self.btn_browse_heatmap)
        form_moe.addRow(self.lbl_heatmap_dir, hdir_row)

        self.lbl_seed = QLabel()
        self.combo_seed = QComboBox()
        self.combo_seed.addItem("auto", "auto")
        self.combo_seed.addItem("lazy", "lazy")
        self.combo_seed.addItem("eager", "eager")
        self.combo_seed.currentIndexChanged.connect(self.recompute_plan)
        form_moe.addRow(self.lbl_seed, self.combo_seed)

        self.lbl_ncmoe = QLabel()
        self.spin_ncmoe = QSpinBox()
        self.spin_ncmoe.setRange(0, 256)
        self.spin_ncmoe.setValue(0)
        self.spin_ncmoe.valueChanged.connect(self.recompute_plan)
        form_moe.addRow(self.lbl_ncmoe, self.spin_ncmoe)

        bu_row = QHBoxLayout()
        self.lbl_batch = QLabel()
        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(64, 16384)
        self.spin_batch.setSingleStep(256)
        self.spin_batch.setValue(2048)
        self.spin_batch.valueChanged.connect(self.recompute_plan)
        self.lbl_ubatch = QLabel()
        self.spin_ubatch = QSpinBox()
        self.spin_ubatch.setRange(32, 4096)
        self.spin_ubatch.setSingleStep(64)
        self.spin_ubatch.setValue(512)
        self.spin_ubatch.valueChanged.connect(self.recompute_plan)
        bu_row.addWidget(self.spin_batch, 1)
        bu_row.addSpacing(8)
        bu_row.addWidget(self.lbl_ubatch)
        bu_row.addWidget(self.spin_ubatch, 1)
        form_moe.addRow(self.lbl_batch, bu_row)

        lay_moe.addLayout(form_moe)
        left_lay.addWidget(card_moe)

        # Card 4: MTP Speculative & KV Cache
        card_mtp, lay_mtp, self.lbl_card_mtp = _make_card("MTP")
        mtp_top = QHBoxLayout()
        self.chk_mtp = QCheckBox()
        self.chk_mtp.toggled.connect(self._on_mtp_toggled)
        self.chk_mtp_adaptive = QCheckBox()
        self.chk_mtp_adaptive.setChecked(True)
        self.chk_mtp_adaptive.toggled.connect(self.recompute_plan)
        mtp_top.addWidget(self.chk_mtp)
        mtp_top.addWidget(self.chk_mtp_adaptive)
        mtp_top.addStretch(1)
        lay_mtp.addLayout(mtp_top)

        form_mtp = QFormLayout()
        form_mtp.setHorizontalSpacing(14)
        form_mtp.setVerticalSpacing(8)

        self.lbl_mtp_path = QLabel()
        mtp_row = QHBoxLayout()
        self.edit_mtp_path = QLineEdit()
        self.edit_mtp_path.textChanged.connect(self.recompute_plan)
        self.btn_browse_mtp = QPushButton()
        self.btn_browse_mtp.clicked.connect(self._browse_mtp)
        mtp_row.addWidget(self.edit_mtp_path, 1)
        mtp_row.addWidget(self.btn_browse_mtp)
        form_mtp.addRow(self.lbl_mtp_path, mtp_row)

        self.lbl_kv_quant = QLabel()
        kv_row = QHBoxLayout()
        self.combo_kv = QComboBox()
        for q in _KV_QUANTS:
            self.combo_kv.addItem(q, q)
        self.combo_kv.currentIndexChanged.connect(self.recompute_plan)
        self.chk_fa = QCheckBox()
        self.chk_fa.setChecked(True)
        self.chk_fa.toggled.connect(self.recompute_plan)
        kv_row.addWidget(self.combo_kv, 1)
        kv_row.addWidget(self.chk_fa)
        form_mtp.addRow(self.lbl_kv_quant, kv_row)

        self.lbl_ctx = QLabel()
        ctx_row = QHBoxLayout()
        self.spin_ctx = QSpinBox()
        self.spin_ctx.setRange(512, 1048576)
        self.spin_ctx.setSingleStep(4096)
        self.spin_ctx.setValue(32768)
        self.spin_ctx.valueChanged.connect(self.recompute_plan)
        self.lbl_np = QLabel()
        self.spin_np = QSpinBox()
        self.spin_np.setRange(1, 32)
        self.spin_np.setValue(1)
        self.spin_np.valueChanged.connect(self.recompute_plan)
        ctx_row.addWidget(self.spin_ctx, 1)
        ctx_row.addSpacing(8)
        ctx_row.addWidget(self.lbl_np)
        ctx_row.addWidget(self.spin_np)
        form_mtp.addRow(self.lbl_ctx, ctx_row)

        self.lbl_host = QLabel()
        hp_row = QHBoxLayout()
        self.edit_host = QLineEdit("127.0.0.1")
        self.edit_host.textChanged.connect(self.recompute_plan)
        self.lbl_port = QLabel()
        self.spin_port = QSpinBox()
        self.spin_port.setRange(1, 65535)
        self.spin_port.setValue(8080)
        self.spin_port.valueChanged.connect(self.recompute_plan)
        hp_row.addWidget(self.edit_host, 1)
        hp_row.addSpacing(8)
        hp_row.addWidget(self.lbl_port)
        hp_row.addWidget(self.spin_port)
        form_mtp.addRow(self.lbl_host, hp_row)

        lay_mtp.addLayout(form_mtp)
        left_lay.addWidget(card_mtp)
        left_lay.addStretch(1)

        # RIGHT: Live Budget, Command Preview, Primary Action Bar, Live Logs
        right_widget = QWidget()
        right_widget.setMinimumWidth(360)
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(8, 0, 0, 0)
        right_lay.setSpacing(12)
        splitter.addWidget(right_widget)

        # Budget Card
        card_budget, lay_budget, self.lbl_card_budget = _make_card("Budget")
        bhdr = QHBoxLayout()
        bhdr.addWidget(self.lbl_card_budget)
        bhdr.addStretch(1)
        self.badge_fit = QLabel()
        self.badge_fit.setProperty("pill", "ok")
        bhdr.addWidget(self.badge_fit)
        # Re-parent header nicely
        lay_budget.removeWidget(self.lbl_card_budget)
        lay_budget.insertLayout(0, bhdr)

        grid_b = QGridLayout()
        grid_b.setHorizontalSpacing(12)
        grid_b.setVerticalSpacing(6)
        self.lbl_b_vram = QLabel()
        self.lbl_b_vram_val = QLabel("--")
        self.lbl_b_vram_val.setObjectName("mutedLabel")
        self.bar_b_vram = QProgressBar()
        self.bar_b_vram.setRange(0, 100)
        grid_b.addWidget(self.lbl_b_vram, 0, 0)
        grid_b.addWidget(self.lbl_b_vram_val, 0, 1, Qt.AlignmentFlag.AlignRight)
        grid_b.addWidget(self.bar_b_vram, 1, 0, 1, 2)

        self.lbl_b_ram = QLabel()
        self.lbl_b_ram_val = QLabel("--")
        self.lbl_b_ram_val.setObjectName("mutedLabel")
        self.bar_b_ram = QProgressBar()
        self.bar_b_ram.setRange(0, 100)
        grid_b.addWidget(self.lbl_b_ram, 2, 0)
        grid_b.addWidget(self.lbl_b_ram_val, 2, 1, Qt.AlignmentFlag.AlignRight)
        grid_b.addWidget(self.bar_b_ram, 3, 0, 1, 2)
        lay_budget.addLayout(grid_b)

        self.lbl_reasons_title = QLabel()
        self.lbl_reasons_title.setObjectName("mutedLabel")
        lay_budget.addWidget(self.lbl_reasons_title)
        self.txt_reasons = QPlainTextEdit()
        self.txt_reasons.setReadOnly(True)
        self.txt_reasons.setFixedHeight(84)
        lay_budget.addWidget(self.txt_reasons)
        right_lay.addWidget(card_budget)

        # Command & Env Preview Card
        card_cmd, lay_cmd, self.lbl_card_cmd = _make_card("Command")
        chdr = QHBoxLayout()
        chdr.addWidget(self.lbl_card_cmd)
        chdr.addStretch(1)
        self.btn_copy_cmd = QPushButton()
        self.btn_copy_cmd.clicked.connect(self._copy_cmd)
        chdr.addWidget(self.btn_copy_cmd)
        lay_cmd.removeWidget(self.lbl_card_cmd)
        lay_cmd.insertLayout(0, chdr)

        self.txt_cmd = QPlainTextEdit()
        self.txt_cmd.setReadOnly(True)
        self.txt_cmd.setFixedHeight(106)
        self.txt_cmd.setFont(QFont("Consolas", 10))
        lay_cmd.addWidget(self.txt_cmd)
        right_lay.addWidget(card_cmd)

        # Primary Action Bar
        act_card = QFrame()
        act_card.setProperty("subcard", "true")
        act_lay = QHBoxLayout(act_card)
        act_lay.setContentsMargins(14, 10, 14, 10)
        act_lay.setSpacing(10)
        self.btn_start_stop = QPushButton()
        self.btn_start_stop.setProperty("variant", "primary")
        self.btn_start_stop.setMinimumHeight(40)
        self.btn_start_stop.clicked.connect(self._on_start_stop_clicked)
        self.btn_copy_api = QPushButton()
        self.btn_copy_api.setMinimumHeight(40)
        self.btn_copy_api.clicked.connect(lambda: self.copy_api_requested.emit(self.api_url()))
        act_lay.addWidget(self.btn_start_stop, 2)
        act_lay.addWidget(self.btn_copy_api, 1)
        right_lay.addWidget(act_card)

        self.lbl_build_warn = QLabel()
        self.lbl_build_warn.setObjectName("warningLabel")
        self.lbl_build_warn.setWordWrap(True)
        self.lbl_build_warn.setVisible(False)
        right_lay.addWidget(self.lbl_build_warn)

        # Live Server Log Console
        card_logs, lay_logs, self.lbl_card_logs = _make_card("Logs")
        lhdr = QHBoxLayout()
        lhdr.addWidget(self.lbl_card_logs)
        lhdr.addStretch(1)
        self.btn_diag_logs = QPushButton()
        self.btn_diag_logs.setProperty("variant", "secondary")
        self.btn_diag_logs.clicked.connect(lambda: self.diagnose_requested.emit(self.txt_logs.toPlainText()))
        self.btn_clear_logs = QPushButton()
        self.btn_clear_logs.clicked.connect(self.txt_logs_clear)
        lhdr.addWidget(self.btn_diag_logs)
        lhdr.addWidget(self.btn_clear_logs)
        lay_logs.removeWidget(self.lbl_card_logs)
        lay_logs.insertLayout(0, lhdr)

        self.txt_logs = QPlainTextEdit()
        self.txt_logs.setReadOnly(True)
        self.txt_logs.setMaximumBlockCount(4000)
        lay_logs.addWidget(self.txt_logs, 1)
        right_lay.addWidget(card_logs, 1)

        splitter.setSizes([600, 600])
        self._sync_moe_enabled()
        self._sync_mtp_enabled()

    def api_url(self) -> str:
        host = self.edit_host.text().strip() or "127.0.0.1"
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self.spin_port.value()}/v1"

    def txt_logs_clear(self) -> None:
        self.txt_logs.clear()

    def append_log(self, line: str) -> None:
        self.txt_logs.appendPlainText(line.rstrip("\r\n"))

    def set_executable_state(self, executable: str, has_active_build: bool) -> None:
        self._executable = executable or "llama-server.exe"
        self._has_active_build = bool(has_active_build)
        self.lbl_build_warn.setVisible(not self._has_active_build)
        self._update_server_buttons()
        self.recompute_plan()

    def set_server_state(self, state: str) -> None:
        self._server_state = state
        self._update_server_buttons()

    def _update_server_buttons(self) -> None:
        t = self._i18n.tr
        if self._server_state == "running":
            self.btn_start_stop.setText(t("run.action.stop"))
            self.btn_start_stop.setProperty("variant", "danger")
            self.btn_start_stop.setEnabled(True)
        elif self._server_state == "starting":
            self.btn_start_stop.setText(t("top.server.starting"))
            self.btn_start_stop.setProperty("variant", "secondary")
            self.btn_start_stop.setEnabled(False)
        elif self._server_state == "stopping":
            self.btn_start_stop.setText(t("top.server.stopping"))
            self.btn_start_stop.setProperty("variant", "secondary")
            self.btn_start_stop.setEnabled(False)
        else:
            self.btn_start_stop.setText(t("run.action.start"))
            self.btn_start_stop.setProperty("variant", "primary")
            self.btn_start_stop.setEnabled(True)
        _repolish(self.btn_start_stop)

    def set_host_ram_available_mib(self, mib: int) -> None:
        if mib > 0 and abs(mib - self._host_ram_available_mib) > 256:
            self._host_ram_available_mib = int(mib)
            self.recompute_plan()

    def set_devices(self, devices: list[HipDevice]) -> None:
        # Preserve prior checked indices (or pending restored indices) across refreshes (P2-5)
        prev_checked: set[int] | None = None
        if self._device_checks and self._devices:
            prev_checked = {
                dev.index for dev, chk in zip(self._devices, self._device_checks) if chk.isChecked()
            }
        elif self._pending_selected_devices is not None:
            prev_checked = set(self._pending_selected_devices)

        self._devices = list(devices)
        while self.gpu_list_layout.count():
            item = self.gpu_list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._device_checks.clear()

        if not self._devices:
            lbl = QLabel(self._i18n.tr("common.none"))
            lbl.setObjectName("mutedLabel")
            self.gpu_list_layout.addWidget(lbl)
        else:
            any_matched = False
            for dev in self._devices:
                vram_gib = dev.vram_total_mib / 1024.0
                free_gib = dev.vram_free_mib / 1024.0 if dev.vram_free_mib else vram_gib
                chk = QCheckBox(
                    f"[{dev.index}] {dev.id} · {dev.name} ({dev.arch or 'hip'}) — {free_gib:.1f}/{vram_gib:.1f} GiB"
                )
                checked = True if prev_checked is None else (dev.index in prev_checked)
                if checked:
                    any_matched = True
                chk.setChecked(checked)
                chk.toggled.connect(self.recompute_plan)
                self._device_checks.append(chk)
                self.gpu_list_layout.addWidget(chk)
            if not any_matched and self._device_checks:
                self._device_checks[0].setChecked(True)
            self._pending_selected_devices = None
        self.recompute_plan()

    def set_models(self, models: list[ModelEntry], select_path: str | None = None) -> None:
        prev = (
            select_path
            or self._pending_model_path
            or (self.selected_model().primary_path if self.selected_model() else "")
        )
        self._suppress_update = True
        self._models = list(models)
        self.combo_model.clear()
        if not self._models:
            self.combo_model.addItem(self._i18n.tr("run.model.empty"), "")
        else:
            select_idx = 0
            for idx, m in enumerate(self._models):
                size_gib = m.total_size_bytes / (1024.0 ** 3)
                q = m.info.quant_label if m.info else "?"
                self.combo_model.addItem(f"{m.display_name} [{q} · {size_gib:.1f} GiB]", m.primary_path)
                if prev and m.primary_path == prev:
                    select_idx = idx
            self.combo_model.setCurrentIndex(select_idx)
            if prev and self.combo_model.itemData(select_idx) == prev:
                self._pending_model_path = ""
        self._suppress_update = False
        self._on_model_changed()

    def select_model_by_path(self, path: str) -> None:
        for i in range(self.combo_model.count()):
            if self.combo_model.itemData(i) == path:
                self.combo_model.setCurrentIndex(i)
                return

    def selected_model(self) -> ModelEntry | None:
        path = str(self.combo_model.currentData() or "")
        if not path:
            return None
        for m in self._models:
            if m.primary_path == path:
                return m
        return None

    def _on_model_changed(self) -> None:
        m = self.selected_model()
        if m is None:
            self.model_meta_lbl.setText("")
            self.chk_mmproj.setEnabled(False)
            self.chk_auto_mtp.setEnabled(False)
            self.recompute_plan()
            return
        info = m.info
        parts = [f"{m.total_size_bytes / (1024.0 ** 3):.2f} GiB"]
        if info:
            if info.architecture:
                parts.append(info.architecture)
            if info.is_moe:
                parts.append(f"MoE {info.expert_count}/{info.expert_used_count}")
            if info.nextn_predict_layers > 0:
                parts.append(f"NextN={info.nextn_predict_layers}")
        if not m.complete:
            parts.append(f"INCOMPLETE SHARDS {m.missing_indices}")
        self.model_meta_lbl.setText("  ·  ".join(parts))
        self.chk_mmproj.setEnabled(bool(m.mmproj_path))
        if not m.mmproj_path:
            self.chk_mmproj.setChecked(False)
        self.chk_auto_mtp.setEnabled(bool(m.mtp_draft_path))
        if m.mtp_draft_path and self.chk_auto_mtp.isChecked():
            self.edit_mtp_path.setText(m.mtp_draft_path)
        self.recompute_plan()

    def _on_auto_mtp_toggled(self, checked: bool) -> None:
        m = self.selected_model()
        if checked and m and m.mtp_draft_path:
            self.edit_mtp_path.setText(m.mtp_draft_path)
            self.chk_mtp.setChecked(True)
        self.recompute_plan()

    def _on_moe_mode_changed(self) -> None:
        self._sync_moe_enabled()
        self.recompute_plan()

    def _on_lme_mode_changed(self) -> None:
        self._sync_moe_enabled()
        self.recompute_plan()

    def _on_mtp_toggled(self) -> None:
        self._sync_mtp_enabled()
        self.recompute_plan()

    def _sync_moe_enabled(self) -> None:
        mode = str(self.combo_moe_mode.currentData() or "auto")
        self.spin_ncmoe.setEnabled(mode == "ncmoe")
        lme_mode = str(self.combo_lme_mode.currentData() or "auto")
        self.spin_lme_gib.setEnabled(lme_mode == "manual")

    def _sync_mtp_enabled(self) -> None:
        on = self.chk_mtp.isChecked()
        self.chk_mtp_adaptive.setEnabled(on)
        self.edit_mtp_path.setEnabled(on)
        self.btn_browse_mtp.setEnabled(on)

    def _browse_heatmap_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, self._i18n.tr("run.moe.heatmap_dir"))
        if d:
            self.edit_heatmap_dir.setText(d)

    def _browse_mtp(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, self._i18n.tr("run.mtp.path"), "", "GGUF (*.gguf);;All (*.*)")
        if f:
            self.edit_mtp_path.setText(f)

    def _selected_device_indices(self) -> list[int]:
        if not self._devices:
            return []
        out = []
        for dev, chk in zip(self._devices, self._device_checks):
            if chk.isChecked():
                out.append(dev.index)
        return out or [self._devices[0].index]

    def _parse_tensor_split(self) -> list[float] | None:
        raw = self.edit_tensor_split.text().strip()
        if not raw:
            return None
        try:
            vals = [float(p.strip()) for p in raw.split(",") if p.strip()]
            return vals if vals else None
        except ValueError:
            return None

    def build_config(self) -> LaunchConfig:
        m = self.selected_model()
        model_path = m.primary_path if m else "model.gguf"
        moe_mode = str(self.combo_moe_mode.currentData() or "auto")
        lme_mode = str(self.combo_lme_mode.currentData() or "auto")
        heatmap_mode = str(self.combo_heatmap.currentData() or "on")
        seed = str(self.combo_seed.currentData() or "auto")
        hdir = self.edit_heatmap_dir.text().strip()
        if heatmap_mode != "off" and not hdir and self._default_heatmap_dir:
            hdir = self._default_heatmap_dir

        return LaunchConfig(
            model_path=model_path,
            preset=self._active_preset,
            selected_devices=self._selected_device_indices(),
            split_mode=str(self.combo_split_mode.currentData() or "none"),  # type: ignore[arg-type]
            tensor_split=self._parse_tensor_split(),
            moe_offload_mode=moe_mode,  # type: ignore[arg-type]
            cmoe_enabled=(moe_mode == "cmoe"),
            lme_mode=lme_mode,  # type: ignore[arg-type]
            lme_gib=int(self.spin_lme_gib.value()) if lme_mode == "manual" else None,
            moe_heatmap_mode=heatmap_mode,  # type: ignore[arg-type]
            moe_heatmap_dir=hdir if heatmap_mode != "off" else "",
            moe_expert_seed=seed,  # type: ignore[arg-type]
            n_cpu_moe=int(self.spin_ncmoe.value()) if moe_mode == "ncmoe" else None,
            use_mtp=self.chk_mtp.isChecked(),
            mtp_adaptive=self.chk_mtp_adaptive.isChecked(),
            mtp_draft_path=self.edit_mtp_path.text().strip(),
            use_mmproj=self.chk_mmproj.isChecked() and bool(m and m.mmproj_path),
            mmproj_path=(m.mmproj_path if (m and self.chk_mmproj.isChecked()) else ""),
            context_size=int(self.spin_ctx.value()),
            kv_quant=str(self.combo_kv.currentData() or "q8_0"),  # type: ignore[arg-type]
            flash_attn=self.chk_fa.isChecked(),
            batch_size=int(self.spin_batch.value()),
            ubatch_size=int(self.spin_ubatch.value()),
            n_parallel=int(self.spin_np.value()),
            host=self.edit_host.text().strip() or "127.0.0.1",
            port=int(self.spin_port.value()),
        )

    def apply_preset_by_id(self, preset: PresetId) -> None:
        self._active_preset = preset
        self._update_preset_buttons()
        cfg = self.build_config()
        cfg.preset = preset
        m = self.selected_model()
        active_devs = normalize_devices(self._devices, cfg.selected_devices)
        resolved = apply_preset(cfg, active_devs, m.info if m else None)

        self._suppress_update = True
        idx_sm = self.combo_split_mode.findData(resolved.split_mode)
        if idx_sm >= 0:
            self.combo_split_mode.setCurrentIndex(idx_sm)
        idx_moe = self.combo_moe_mode.findData(resolved.moe_offload_mode)
        if idx_moe >= 0:
            self.combo_moe_mode.setCurrentIndex(idx_moe)
        idx_lme = self.combo_lme_mode.findData(resolved.lme_mode)
        if idx_lme >= 0:
            self.combo_lme_mode.setCurrentIndex(idx_lme)
        if resolved.lme_gib:
            self.spin_lme_gib.setValue(int(resolved.lme_gib))
        self.chk_fa.setChecked(resolved.flash_attn)
        self._suppress_update = False
        self._sync_moe_enabled()
        self.recompute_plan()

    def _update_preset_buttons(self) -> None:
        for pid, btn in self.preset_buttons.items():
            btn.setProperty("active", "true" if pid == self._active_preset else "false")
            _repolish(btn)

    def recompute_plan(self) -> None:
        if self._suppress_update:
            return
        cfg = self.build_config()
        m = self.selected_model()
        plan = derive_launch_plan(
            cfg,
            self._devices,
            m.info if m else None,
            executable=self._executable,
            host_ram_available_mib=self._host_ram_available_mib,
        )
        self._current_plan = plan
        self._render_plan(plan)
        self.run_config_changed.emit(self.export_run_config())

    def export_run_config(self) -> dict[str, Any]:
        """Serialize current Run Console selections for persistence in settings.json."""
        m = self.selected_model()
        return {
            "model_path": m.primary_path if m else self._pending_model_path,
            "preset": str(self._active_preset),
            "selected_devices": self._selected_device_indices(),
            "split_mode": str(self.combo_split_mode.currentData() or "none"),
            "tensor_split": self.edit_tensor_split.text().strip(),
            "moe_offload_mode": str(self.combo_moe_mode.currentData() or "auto"),
            "lme_mode": str(self.combo_lme_mode.currentData() or "auto"),
            "lme_gib": int(self.spin_lme_gib.value()),
            "moe_heatmap_mode": str(self.combo_heatmap.currentData() or "on"),
            "moe_heatmap_dir": self.edit_heatmap_dir.text().strip(),
            "moe_expert_seed": str(self.combo_seed.currentData() or "auto"),
            "n_cpu_moe": int(self.spin_ncmoe.value()),
            "batch_size": int(self.spin_batch.value()),
            "ubatch_size": int(self.spin_ubatch.value()),
            "use_mtp": bool(self.chk_mtp.isChecked()),
            "mtp_adaptive": bool(self.chk_mtp_adaptive.isChecked()),
            "mtp_draft_path": self.edit_mtp_path.text().strip(),
            "use_mmproj": bool(self.chk_mmproj.isChecked()),
            "auto_mtp": bool(self.chk_auto_mtp.isChecked()),
            "context_size": int(self.spin_ctx.value()),
            "kv_quant": str(self.combo_kv.currentData() or "q8_0"),
            "flash_attn": bool(self.chk_fa.isChecked()),
            "n_parallel": int(self.spin_np.value()),
            "host": self.edit_host.text().strip() or "127.0.0.1",
            "port": int(self.spin_port.value()),
        }

    def apply_run_config(self, cfg: dict[str, Any] | None) -> None:
        """Defensively restore Run Console fields from a persisted dict."""
        if not isinstance(cfg, dict) or not cfg:
            return
        self._suppress_update = True
        try:
            mp = str(cfg.get("model_path") or "").strip()
            if mp:
                idx_m = self.combo_model.findData(mp)
                if idx_m >= 0:
                    self.combo_model.setCurrentIndex(idx_m)
                    self._pending_model_path = ""
                else:
                    self._pending_model_path = mp

            preset = str(cfg.get("preset") or "")
            valid_presets = {pid for pid, _ in _PRESETS}
            if preset in valid_presets:
                self._active_preset = preset  # type: ignore[assignment]
                self._update_preset_buttons()

            raw_devs = cfg.get("selected_devices")
            if isinstance(raw_devs, list):
                parsed_devs: list[int] = []
                for x in raw_devs:
                    try:
                        parsed_devs.append(int(x))
                    except (TypeError, ValueError):
                        pass
                if parsed_devs:
                    if self._device_checks and self._devices:
                        dev_set = set(parsed_devs)
                        matched = False
                        for dev, chk in zip(self._devices, self._device_checks):
                            on = dev.index in dev_set
                            chk.setChecked(on)
                            matched = matched or on
                        if not matched:
                            self._device_checks[0].setChecked(True)
                    else:
                        self._pending_selected_devices = parsed_devs

            def _set_combo(combo: QComboBox, key: str) -> None:
                val = cfg.get(key)
                if val is not None:
                    i = combo.findData(str(val))
                    if i >= 0:
                        combo.setCurrentIndex(i)

            def _set_spin(spin: QSpinBox, key: str) -> None:
                val = cfg.get(key)
                if val is None or isinstance(val, bool):
                    return
                try:
                    n = int(val)
                except (TypeError, ValueError):
                    return
                spin.setValue(max(spin.minimum(), min(spin.maximum(), n)))

            _set_combo(self.combo_split_mode, "split_mode")
            if "tensor_split" in cfg and cfg["tensor_split"] is not None:
                ts = cfg["tensor_split"]
                if isinstance(ts, list):
                    self.edit_tensor_split.setText(",".join(str(x) for x in ts))
                elif isinstance(ts, str):
                    self.edit_tensor_split.setText(ts.strip())
            _set_combo(self.combo_moe_mode, "moe_offload_mode")
            _set_combo(self.combo_lme_mode, "lme_mode")
            _set_spin(self.spin_lme_gib, "lme_gib")
            _set_combo(self.combo_heatmap, "moe_heatmap_mode")
            if isinstance(cfg.get("moe_heatmap_dir"), str):
                self.edit_heatmap_dir.setText(cfg["moe_heatmap_dir"].strip())
            _set_combo(self.combo_seed, "moe_expert_seed")
            _set_spin(self.spin_ncmoe, "n_cpu_moe")
            _set_spin(self.spin_batch, "batch_size")
            _set_spin(self.spin_ubatch, "ubatch_size")
            if isinstance(cfg.get("use_mtp"), bool):
                self.chk_mtp.setChecked(cfg["use_mtp"])
            if isinstance(cfg.get("mtp_adaptive"), bool):
                self.chk_mtp_adaptive.setChecked(cfg["mtp_adaptive"])
            if isinstance(cfg.get("mtp_draft_path"), str):
                self.edit_mtp_path.setText(cfg["mtp_draft_path"].strip())
            if isinstance(cfg.get("use_mmproj"), bool):
                self.chk_mmproj.setChecked(cfg["use_mmproj"])
            if isinstance(cfg.get("auto_mtp"), bool):
                self.chk_auto_mtp.setChecked(cfg["auto_mtp"])
            _set_spin(self.spin_ctx, "context_size")
            _set_combo(self.combo_kv, "kv_quant")
            if isinstance(cfg.get("flash_attn"), bool):
                self.chk_fa.setChecked(cfg["flash_attn"])
            _set_spin(self.spin_np, "n_parallel")
            if isinstance(cfg.get("host"), str) and cfg["host"].strip():
                self.edit_host.setText(cfg["host"].strip())
            _set_spin(self.spin_port, "port")
        finally:
            self._suppress_update = False
        self._sync_moe_enabled()
        self._sync_mtp_enabled()
        self.recompute_plan()

    def _render_plan(self, plan: DerivedPlan) -> None:
        t = self._i18n.tr
        b = plan.budget

        # Fit badge
        fit_key = f"run.budget.fit.{b.fit_mode}"
        self.badge_fit.setText(t(fit_key))
        tone = "ok" if b.fit_mode == "full_vram" else ("warn" if b.fit_mode == "moe_spill" else "error")
        self.badge_fit.setProperty("pill", tone)
        _repolish(self.badge_fit)

        # VRAM bar
        total_v = max(1, b.total_vram_mib)
        vram_pct = min(100, int(round((b.estimated_total_mib / total_v) * 100.0)))
        self.bar_b_vram.setValue(vram_pct)
        self.bar_b_vram.setProperty("tone", "ok" if vram_pct <= 85 else ("warn" if vram_pct <= 100 else "error"))
        _repolish(self.bar_b_vram)
        self.lbl_b_vram_val.setText(
            f"{b.estimated_total_mib / 1024.0:.1f} / {b.total_vram_mib / 1024.0:.1f} GiB"
        )

        # Host RAM pinned spill bar
        ram_avail = max(1, b.host_ram_available_mib) if b.host_ram_available_mib > 0 else 65536
        spill_gib = b.estimated_host_spill_mib / 1024.0
        lme_rec = f" · -lme {b.recommended_lme_gib} GiB" if b.recommended_lme_gib else ""
        ram_pct = min(100, int(round((b.estimated_host_spill_mib / ram_avail) * 100.0)))
        self.bar_b_ram.setValue(ram_pct)
        self.bar_b_ram.setProperty("tone", "accent" if ram_pct > 75 else "info")
        _repolish(self.bar_b_ram)
        self.lbl_b_ram_val.setText(f"{spill_gib:.1f} / {ram_avail / 1024.0:.1f} GiB{lme_rec}")

        # Reasons & warnings
        is_zh = self._i18n.language == "zh"
        lines: list[str] = []
        for n in plan.notes:
            reason = n.reason_zh if is_zh else n.reason_en
            val = f" {n.value}" if n.value else ""
            lines.append(f"• {n.flag}{val} — {reason}")
        for w in plan.warnings:
            lines.append(f"⚠ {w}")
        self.txt_reasons.setPlainText("\n".join(lines) if lines else "-")

        # Command & Env Preview
        env_lines = [f"{k}={v}" for k, v in plan.env.items()]
        if os.name == "nt":
            cmd_str = subprocess.list2cmdline(plan.argv)
        else:
            cmd_str = " ".join(shlex.quote(a) if (" " in a or "\t" in a) else a for a in plan.argv)
        preview = ("\n".join(env_lines) + "\n\n" if env_lines else "") + cmd_str
        self.txt_cmd.setPlainText(preview)

    def _copy_cmd(self) -> None:
        QApplication.clipboard().setText(self.txt_cmd.toPlainText())
        self.btn_copy_cmd.setText(self._i18n.tr("common.copied"))
        QTimer.singleShot(1500, lambda: self.btn_copy_cmd.setText(self._i18n.tr("common.copy")))

    def _on_start_stop_clicked(self) -> None:
        if self._server_state in {"running", "starting"}:
            self.stop_requested.emit()
        elif self._current_plan is not None:
            self.start_requested.emit(self._current_plan)

    def retranslate(self) -> None:
        t = self._i18n.tr
        self.lbl_card_model.setText(t("run.card.model"))
        self.lbl_model_select.setText(t("run.model.label"))
        self.chk_mmproj.setText(t("run.attach.mmproj"))
        self.chk_auto_mtp.setText(t("run.attach.mtp"))
        for pid, key in _PRESETS:
            self.preset_buttons[pid].setText(t(key))
        self._update_preset_buttons()

        self.lbl_card_gpu.setText(t("run.card.gpu"))
        self.btn_refresh_gpu.setText(t("run.gpu.refresh"))
        self.lbl_gpu_hint.setText(t("run.gpu.refresh_hint"))
        self.lbl_split_mode.setText(t("run.gpu.split_mode"))
        self.combo_split_mode.setItemText(0, t("run.gpu.sm.none"))
        self.combo_split_mode.setItemText(1, t("run.gpu.sm.layer"))
        self.combo_split_mode.setItemText(2, t("run.gpu.sm.tensor"))
        self.lbl_sm_help.setText(t("run.gpu.sm_help"))
        self.lbl_tensor_split.setText(t("run.gpu.tensor_split"))
        self.edit_tensor_split.setPlaceholderText(t("run.gpu.tensor_split_ph"))

        self.lbl_card_moe.setText(t("run.card.moe"))
        self.lbl_moe_mode.setText(t("run.moe.mode"))
        self.combo_moe_mode.setItemText(0, t("run.moe.mode.auto"))
        self.combo_moe_mode.setItemText(1, t("run.moe.mode.cmoe"))
        self.combo_moe_mode.setItemText(2, t("run.moe.mode.ncmoe"))
        self.combo_moe_mode.setItemText(3, t("run.moe.mode.none"))
        self.lbl_lme_mode.setText(t("run.moe.lme_mode"))
        self.combo_lme_mode.setItemText(0, t("run.moe.lme.auto"))
        self.combo_lme_mode.setItemText(1, t("run.moe.lme.mirror"))
        self.combo_lme_mode.setItemText(2, t("run.moe.lme.manual"))
        self.combo_lme_mode.setItemText(3, t("run.moe.lme.off"))
        self.lbl_lme_hint.setText(t("run.moe.lme_hint"))
        self.lbl_heatmap.setText(t("run.moe.heatmap"))
        self.combo_heatmap.setItemText(0, t("run.moe.heatmap.off"))
        self.combo_heatmap.setItemText(1, t("run.moe.heatmap.on"))
        self.combo_heatmap.setItemText(2, t("run.moe.heatmap.load"))
        self.lbl_heatmap_dir.setText(t("run.moe.heatmap_dir"))
        self.edit_heatmap_dir.setPlaceholderText(t("run.moe.heatmap_dir_ph"))
        self.btn_browse_heatmap.setText(t("common.browse"))
        self.lbl_seed.setText(t("run.moe.seed"))
        self.lbl_ncmoe.setText(t("run.moe.ncmoe"))
        self.lbl_batch.setText(t("run.moe.batch"))
        self.lbl_ubatch.setText(t("run.moe.ubatch"))

        self.lbl_card_mtp.setText(t("run.card.mtp"))
        self.chk_mtp.setText(t("run.mtp.enable"))
        self.chk_mtp_adaptive.setText(t("run.mtp.adaptive"))
        self.lbl_mtp_path.setText(t("run.mtp.path"))
        self.edit_mtp_path.setPlaceholderText(t("run.mtp.path_ph"))
        self.btn_browse_mtp.setText(t("common.browse"))
        self.lbl_kv_quant.setText(t("run.kv.quant"))
        self.chk_fa.setText(t("run.kv.fa"))
        self.lbl_ctx.setText(t("run.kv.ctx"))
        self.lbl_np.setText(t("run.kv.parallel"))
        self.lbl_host.setText(t("run.server.host"))
        self.lbl_port.setText(t("run.server.port"))

        self.lbl_card_budget.setText(t("run.card.budget"))
        self.lbl_b_vram.setText(t("run.budget.vram"))
        self.lbl_b_ram.setText(t("run.budget.ram"))
        self.lbl_reasons_title.setText(t("run.budget.reasons"))
        self.lbl_card_cmd.setText(t("run.card.cmd"))
        self.btn_copy_cmd.setText(t("common.copy"))
        self.btn_copy_api.setText(t("run.action.copy_api"))
        self.lbl_build_warn.setText(t("run.action.no_build"))
        self.lbl_card_logs.setText(t("run.card.logs"))
        self.btn_clear_logs.setText(t("run.logs.clear"))
        self.btn_diag_logs.setText(t("run.logs.diagnose"))

        self._update_server_buttons()
        if self._current_plan is not None:
            self._render_plan(self._current_plan)
