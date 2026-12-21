"""Dedicated PresetEditorDialog containing all RDNA-Boosts launch parameters."""
from __future__ import annotations

import os
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..core.presets import LauncherPreset, default_preset_config, normalize_preset_config
from ..derive.budget import evaluate_kv_attendance_pool
from ..derive.calibration import normalize_kv_tier_code
from ..derive.rdna_derive import derive_launch_plan
from ..derive.resolve import apply_preset, normalize_devices
from ..derive.types import DerivedPlan, LaunchConfig, PresetId
from ..hardware.devices import HipDevice
from ..models.library import ModelEntry
from .i18n import I18n
from .icon import create_app_icon
from .preset_wizard import (
    compute_bar_pct_and_tone,
    format_budget_breakdowns,
    format_kv_live_readout,
    resolve_fit_badge,
)
from .theme import apply_win11_titlebar_theme

_KV_QUANTS = ("fp16", "k8v8", "k8v4", "k4v4")
_QUICK_PRESETS: list[tuple[PresetId, str]] = [
    ("rdna_auto", "run.preset.auto"),
    ("dual_gpu_moe", "run.preset.dual_gpu_moe"),
    ("single_gpu_spill", "run.preset.single_gpu_spill"),
    ("full_vram_fast", "run.preset.full_vram_fast"),
]


def _make_card(title_text: str = "") -> tuple[QFrame, QVBoxLayout, QLabel | None]:
    frame = QFrame()
    frame.setProperty("card", "true")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(8)
    lbl = None
    if title_text:
        lbl = QLabel(title_text)
        lbl.setObjectName("cardTitle")
        lay.addWidget(lbl)
    return frame, lay, lbl


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class PresetEditorDialog(QDialog):
    """Modal editor dialog for creating, tweaking, or deleting a launch preset."""

    refresh_devices_requested = Signal()

    def __init__(
        self,
        i18n: I18n,
        *,
        preset: LauncherPreset | None = None,
        models: list[ModelEntry] | None = None,
        devices: list[HipDevice] | None = None,
        executable: str = "llama-server.exe",
        host_ram_available_mib: int = 0,
        default_heatmap_dir: str = "",
        dark_theme: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("presetEditorDialog")
        self._i18n = i18n
        self._is_new = preset is None
        self._preset_id = preset.id if preset is not None else f"p-{uuid.uuid4().hex[:8]}"
        self._created_at = preset.created_at if preset is not None else time.time()
        self._default_heatmap_dir = default_heatmap_dir
        self._models: list[ModelEntry] = list(models or [])
        self._devices: list[HipDevice] = list(devices or [])
        self._device_checks: list[QCheckBox] = []
        self._executable = executable or "llama-server.exe"
        self._host_ram_available_mib = int(host_ram_available_mib or 0)
        self._active_quick_preset: PresetId = "rdna_auto"
        self._current_plan: DerivedPlan | None = None
        self._suppress_update = False
        self._pending_model_path = ""
        self._saved_mmproj_path = ""
        self._pending_selected_devices: list[int] | None = None

        self.result_preset: LauncherPreset | None = None
        self.deleted: bool = False

        self.setWindowIcon(create_app_icon("idle"))
        self.resize(1140, 780)
        self.setMinimumSize(940, 660)
        self.setModal(True)

        self._build_ui()
        self._i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()
        self.set_models(self._models)
        self.set_devices(self._devices)
        if preset is not None:
            self.edit_name.setText(preset.name)
            self.apply_config(preset.config)
        else:
            self.edit_name.setText(self._suggest_default_name())
            self.apply_config(default_preset_config())
        apply_win11_titlebar_theme(self, dark=dark_theme)
        self.recompute_plan()

    @property
    def current_plan(self) -> DerivedPlan | None:
        return self._current_plan

    def _suggest_default_name(self) -> str:
        m = self.selected_model()
        if m is not None:
            q = m.info.quant_label if (m.info and m.info.quant_label) else ""
            return f"{m.display_name} ({q})" if q else m.display_name
        return self._i18n.tr("preset.default_name")

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(12)

        # Top preset name bar
        name_card = QFrame()
        name_card.setProperty("subcard", "true")
        name_lay = QHBoxLayout(name_card)
        name_lay.setContentsMargins(14, 10, 14, 10)
        name_lay.setSpacing(10)
        self.lbl_name = QLabel()
        self.lbl_name.setObjectName("cardTitle")
        self.edit_name = QLineEdit()
        name_lay.addWidget(self.lbl_name)
        name_lay.addWidget(self.edit_name, 1)
        outer.addWidget(name_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        # LEFT: Scrollable detailed knobs
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setMinimumWidth(440)
        left_container = QWidget()
        left_lay = QVBoxLayout(left_container)
        left_lay.setContentsMargins(0, 0, 8, 8)
        left_lay.setSpacing(10)
        left_scroll.setWidget(left_container)
        self._left_container = left_container
        splitter.addWidget(left_scroll)

        # Card 1: Model & Quick Templates
        card_model, lay_model, self.lbl_card_model = _make_card("Model")
        self.form_model = QFormLayout()
        self.form_model.setHorizontalSpacing(12)
        self.form_model.setVerticalSpacing(7)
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

        self.lbl_quick = QLabel()
        self.lbl_quick.setObjectName("mutedLabel")
        lay_model.addWidget(self.lbl_quick)
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        self.preset_buttons: dict[PresetId, QPushButton] = {}
        for pid, _key in _QUICK_PRESETS:
            btn = QPushButton()
            btn.setProperty("variant", "preset")
            btn.clicked.connect(lambda _=False, p=pid: self.apply_quick_template(p))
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
        form_gpu.setHorizontalSpacing(12)
        form_gpu.setVerticalSpacing(7)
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

        # Card 3: MoE Expert Cache
        card_moe, lay_moe, self.lbl_card_moe = _make_card("MoE")
        form_moe = QFormLayout()
        form_moe.setHorizontalSpacing(12)
        form_moe.setVerticalSpacing(7)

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

        # Card 4: MTP, KV Cache & Server Endpoint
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
        form_mtp.setHorizontalSpacing(12)
        form_mtp.setVerticalSpacing(7)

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
        idx_def_kv = self.combo_kv.findData("k8v4")
        if idx_def_kv >= 0:
            self.combo_kv.setCurrentIndex(idx_def_kv)
        self.combo_kv.currentIndexChanged.connect(self.recompute_plan)
        kv_row.addWidget(self.combo_kv, 1)
        form_mtp.addRow(self.lbl_kv_quant, kv_row)

        self.lbl_ctx = QLabel()
        ctx_row = QHBoxLayout()
        self.spin_ctx = QSpinBox()
        self.spin_ctx.setRange(512, 1048576)
        self.spin_ctx.setSingleStep(4096)
        self.spin_ctx.setValue(32768)
        self.spin_ctx.valueChanged.connect(self._on_ctx_or_np_changed)
        self.lbl_np = QLabel()
        self.spin_np = QSpinBox()
        self.spin_np.setRange(1, 32)
        self.spin_np.setValue(1)
        self.spin_np.valueChanged.connect(self._on_ctx_or_np_changed)
        ctx_row.addWidget(self.spin_ctx, 1)
        ctx_row.addSpacing(8)
        ctx_row.addWidget(self.lbl_np)
        ctx_row.addWidget(self.spin_np)
        form_mtp.addRow(self.lbl_ctx, ctx_row)

        self.lbl_ctx_yarn_hint = QLabel("")
        self.lbl_ctx_yarn_hint.setObjectName("mutedLabel")
        self.lbl_ctx_yarn_hint.setWordWrap(True)
        self.lbl_ctx_yarn_hint.setVisible(False)
        form_mtp.addRow("", self.lbl_ctx_yarn_hint)

        self.chk_kv_unified = QCheckBox()
        self.chk_kv_unified.setChecked(False)
        self.chk_kv_unified.setEnabled(False)
        self.chk_kv_unified.toggled.connect(self._on_ctx_or_np_changed)
        self.lbl_kv_unified_hint = QLabel("")
        self.lbl_kv_unified_hint.setObjectName("mutedLabel")
        self.lbl_kv_unified_hint.setWordWrap(False)
        kvu_row = QHBoxLayout()
        kvu_row.setSpacing(10)
        kvu_row.addWidget(self.chk_kv_unified)
        kvu_row.addWidget(self.lbl_kv_unified_hint)
        kvu_row.addStretch(1)
        form_mtp.addRow("", kvu_row)

        self.chk_kv_pool = QCheckBox()
        self.chk_kv_pool.setChecked(False)
        self.chk_kv_pool.toggled.connect(self._on_ctx_or_np_changed)
        self.lbl_kv_pool_hint = QLabel("")
        self.lbl_kv_pool_hint.setObjectName("mutedLabel")
        self.lbl_kv_pool_hint.setWordWrap(True)
        kvp_col = QVBoxLayout()
        kvp_col.setSpacing(2)
        kvp_col.addWidget(self.chk_kv_pool)
        kvp_col.addWidget(self.lbl_kv_pool_hint)
        form_mtp.addRow("", kvp_col)

        self.box_kv_live = QFrame()
        self.box_kv_live.setProperty("banner", "true")
        kl_outer = QVBoxLayout(self.box_kv_live)
        kl_outer.setContentsMargins(10, 6, 10, 6)
        kl_outer.setSpacing(4)
        kl_grid = QGridLayout()
        kl_grid.setContentsMargins(0, 0, 0, 0)
        kl_grid.setHorizontalSpacing(14)
        kl_grid.setVerticalSpacing(2)
        self.lbl_kv_live_vram_cap = QLabel()
        self.lbl_kv_live_vram_cap.setObjectName("mutedLabel")
        self.lbl_kv_live_vram_val = QLabel("—")
        self.lbl_kv_live_vram_val.setWordWrap(True)
        self.lbl_kv_live_ram_cap = QLabel()
        self.lbl_kv_live_ram_cap.setObjectName("mutedLabel")
        self.lbl_kv_live_ram_val = QLabel("—")
        self.lbl_kv_live_ram_val.setWordWrap(True)
        self.lbl_kv_live_totv_cap = QLabel()
        self.lbl_kv_live_totv_cap.setObjectName("mutedLabel")
        self.lbl_kv_live_totv_val = QLabel("—")
        self.lbl_kv_live_totr_cap = QLabel()
        self.lbl_kv_live_totr_cap.setObjectName("mutedLabel")
        self.lbl_kv_live_totr_val = QLabel("—")
        for col, (cap, val) in enumerate((
            (self.lbl_kv_live_vram_cap, self.lbl_kv_live_vram_val),
            (self.lbl_kv_live_ram_cap, self.lbl_kv_live_ram_val),
            (self.lbl_kv_live_totv_cap, self.lbl_kv_live_totv_val),
            (self.lbl_kv_live_totr_cap, self.lbl_kv_live_totr_val),
        )):
            kl_grid.addWidget(cap, 0, col)
            kl_grid.addWidget(val, 1, col)
            kl_grid.setColumnStretch(col, 1)
        kl_outer.addLayout(kl_grid)
        self.lbl_kv_live_tip = QLabel("")
        self.lbl_kv_live_tip.setObjectName("warningLabel")
        self.lbl_kv_live_tip.setWordWrap(True)
        self.lbl_kv_live_tip.setVisible(False)
        kl_outer.addWidget(self.lbl_kv_live_tip)
        form_mtp.addRow("", self.box_kv_live)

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

        # RIGHT: Live Budget, Reasoning, and CLI Command Preview
        right_widget = QWidget()
        right_widget.setMinimumWidth(380)
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(8, 0, 0, 0)
        right_lay.setSpacing(10)
        splitter.addWidget(right_widget)

        card_budget, lay_budget, self.lbl_card_budget = _make_card("Budget")
        bhdr = QHBoxLayout()
        bhdr.addWidget(self.lbl_card_budget)
        bhdr.addStretch(1)
        self.badge_fit = QLabel()
        self.badge_fit.setProperty("pill", "ok")
        bhdr.addWidget(self.badge_fit)
        lay_budget.removeWidget(self.lbl_card_budget)
        lay_budget.insertLayout(0, bhdr)

        grid_b = QGridLayout()
        grid_b.setHorizontalSpacing(10)
        grid_b.setVerticalSpacing(5)
        self.lbl_b_vram = QLabel()
        self.lbl_b_vram_val = QLabel("--")
        self.lbl_b_vram_val.setObjectName("mutedLabel")
        self.bar_b_vram = QProgressBar()
        self.bar_b_vram.setRange(0, 100)
        self.lbl_b_vram_breakdown = QLabel("")
        self.lbl_b_vram_breakdown.setObjectName("mutedLabel")
        self.lbl_b_vram_breakdown.setWordWrap(True)
        grid_b.addWidget(self.lbl_b_vram, 0, 0)
        grid_b.addWidget(self.lbl_b_vram_val, 0, 1, Qt.AlignmentFlag.AlignRight)
        grid_b.addWidget(self.bar_b_vram, 1, 0, 1, 2)
        grid_b.addWidget(self.lbl_b_vram_breakdown, 2, 0, 1, 2)

        bud_sep = QFrame()
        bud_sep.setFrameShape(QFrame.Shape.HLine)
        bud_sep.setFrameShadow(QFrame.Shadow.Plain)
        bud_sep.setFixedHeight(1)
        bud_sep.setStyleSheet("background-color: rgba(148, 163, 184, 0.22); border: none; margin: 2px 0;")
        grid_b.addWidget(bud_sep, 3, 0, 1, 2)

        self.lbl_b_ram = QLabel()
        self.lbl_b_ram_val = QLabel("--")
        self.lbl_b_ram_val.setObjectName("mutedLabel")
        self.bar_b_ram = QProgressBar()
        self.bar_b_ram.setRange(0, 100)
        self.lbl_b_ram_breakdown = QLabel("")
        self.lbl_b_ram_breakdown.setObjectName("mutedLabel")
        self.lbl_b_ram_breakdown.setWordWrap(True)
        self.lbl_b_ple_note = QLabel("")
        self.lbl_b_ple_note.setObjectName("mutedLabel")
        self.lbl_b_ple_note.setWordWrap(True)
        self.lbl_b_ple_note.setVisible(False)
        grid_b.addWidget(self.lbl_b_ram, 4, 0)
        grid_b.addWidget(self.lbl_b_ram_val, 4, 1, Qt.AlignmentFlag.AlignRight)
        grid_b.addWidget(self.bar_b_ram, 5, 0, 1, 2)
        grid_b.addWidget(self.lbl_b_ram_breakdown, 6, 0, 1, 2)
        grid_b.addWidget(self.lbl_b_ple_note, 7, 0, 1, 2)
        lay_budget.addLayout(grid_b)

        self.lbl_reasons_title = QLabel()
        self.lbl_reasons_title.setObjectName("mutedLabel")
        lay_budget.addWidget(self.lbl_reasons_title)
        self.txt_reasons = QPlainTextEdit()
        self.txt_reasons.setReadOnly(True)
        lay_budget.addWidget(self.txt_reasons, 1)
        right_lay.addWidget(card_budget, 2)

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
        self.txt_cmd.setFont(QFont("Consolas", 10))
        lay_cmd.addWidget(self.txt_cmd, 1)
        right_lay.addWidget(card_cmd, 2)

        splitter.setSizes([600, 490])

        # Guard against vertical compression of form controls in compact/English layouts
        for ctrl_cls in (QComboBox, QLineEdit, QSpinBox, QCheckBox):
            for ctrl in self._left_container.findChildren(ctrl_cls):
                if ctrl.minimumHeight() < 24:
                    ctrl.setMinimumHeight(24)

        # Footer action bar
        footer = QHBoxLayout()
        footer.setSpacing(10)
        self.btn_delete = QPushButton()
        self.btn_delete.setProperty("variant", "danger")
        self.btn_delete.setVisible(not self._is_new)
        self.btn_delete.clicked.connect(self._on_delete_clicked)
        self.btn_cancel = QPushButton()
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_save = QPushButton()
        self.btn_save.setProperty("variant", "primary")
        self.btn_save.clicked.connect(self._on_save_clicked)
        footer.addWidget(self.btn_delete)
        footer.addStretch(1)
        footer.addWidget(self.btn_cancel)
        footer.addWidget(self.btn_save)
        outer.addLayout(footer)

        self._sync_moe_enabled()
        self._sync_mtp_enabled()

    def set_devices(self, devices: list[HipDevice]) -> None:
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
                chk.setMinimumHeight(24)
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

    def set_models(self, models: list[ModelEntry]) -> None:
        prev = self._pending_model_path or (
            str(self.selected_model().primary_path) if self.selected_model() else ""
        )
        self._suppress_update = True
        self._models = list(models)
        self.combo_model.clear()
        if not self._models:
            self.combo_model.addItem(self._i18n.tr("run.model.empty"), "")
        else:
            t = self._i18n.tr
            select_idx = 0
            for idx, m in enumerate(self._models):
                if m.info is not None and (m.info.dense_and_emb_bytes > 0 or m.info.expert_bytes > 0):
                    gpu_b = int(m.info.dense_and_emb_bytes) + int(m.info.expert_bytes)
                else:
                    gpu_b = int(m.total_size_bytes)
                size_gib = gpu_b / (1024.0 ** 3)
                fam = (m.family_name or m.display_name).strip()
                q = (m.quant_label or (m.info.quant_label if m.info else "") or "?").strip()
                ed_key = "pwiz.step1.edition_uncensored" if m.edition == "uncensored" else "pwiz.step1.edition_official"
                ed = t(ed_key)
                self.combo_model.addItem(f"{fam} · {ed} · {q} ({size_gib:.1f} GiB)", str(m.primary_path))
                if prev and str(m.primary_path) == prev:
                    select_idx = idx
            self.combo_model.setCurrentIndex(select_idx)
            if prev and self.combo_model.itemData(select_idx) == prev:
                self._pending_model_path = ""
        self._suppress_update = False
        self._on_model_changed()

    def selected_model(self) -> ModelEntry | None:
        path = str(self.combo_model.currentData() or "")
        if not path:
            return None
        for m in self._models:
            if str(m.primary_path) == path:
                return m
        return None

    def _on_model_changed(self) -> None:
        cur_data = str(self.combo_model.currentData() or "")
        m = self.selected_model()
        if m is None:
            if cur_data:
                self._pending_model_path = cur_data
            self.model_meta_lbl.setText(cur_data)
            self.chk_mmproj.setEnabled(bool(self._saved_mmproj_path))
            self.chk_auto_mtp.setEnabled(False)
            self.recompute_plan()
            return
        self._pending_model_path = ""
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
            parts.append(self._i18n.tr("models.status.incomplete"))
        self.model_meta_lbl.setText("  ·  ".join(parts))
        has_mm = bool(m.mmproj_path or self._saved_mmproj_path)
        self.chk_mmproj.setEnabled(has_mm)
        if not has_mm:
            self.chk_mmproj.setChecked(False)
        self.chk_auto_mtp.setEnabled(bool(m.mtp_draft_path))
        if m.mtp_draft_path and self.chk_auto_mtp.isChecked() and not self._suppress_update:
            self.edit_mtp_path.setText(str(m.mtp_draft_path))
        self._sync_ctx_and_kvu_hints()
        self.recompute_plan()

    def _on_ctx_or_np_changed(self) -> None:
        self._sync_ctx_and_kvu_hints()
        self.recompute_plan()

    def _sync_ctx_and_kvu_hints(self) -> None:
        t = self._i18n.tr
        multi = int(self.spin_np.value()) > 1
        self.chk_kv_unified.setEnabled(multi)
        shared = multi and self.chk_kv_unified.isChecked()
        self.lbl_kv_unified_hint.setText(
            t("pwiz.step3.kv_unified_shared_inline" if shared else "pwiz.step3.kv_unified_dedicated_inline")
        )
        m = self.selected_model()
        nctx = int(m.info.context_length) if (m and m.info and m.info.context_length) else 0
        cur_ctx = int(self.spin_ctx.value())
        if nctx > 0 and cur_ctx > nctx:
            native_lbl = f"{nctx // 1048576}M" if (nctx >= 1048576 and nctx % 1048576 == 0) else f"{nctx // 1024}K"
            factor_str = f"{cur_ctx / float(nctx):g}"
            self.lbl_ctx_yarn_hint.setText(t("pwiz.step3.yarn_notice", native=native_lbl, factor=factor_str))
            self.lbl_ctx_yarn_hint.setVisible(True)
        else:
            self.lbl_ctx_yarn_hint.setVisible(False)

    def _on_auto_mtp_toggled(self, checked: bool) -> None:
        if self._suppress_update:
            return
        m = self.selected_model()
        if checked and m and m.mtp_draft_path:
            self.edit_mtp_path.setText(str(m.mtp_draft_path))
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
            return list(self._pending_selected_devices or [0])
        out = [dev.index for dev, chk in zip(self._devices, self._device_checks) if chk.isChecked()]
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
        model_path = str(m.primary_path) if m else (self._pending_model_path or "model.gguf")
        moe_mode = str(self.combo_moe_mode.currentData() or "auto")
        lme_mode = str(self.combo_lme_mode.currentData() or "auto")
        heatmap_mode = str(self.combo_heatmap.currentData() or "on")
        seed = str(self.combo_seed.currentData() or "auto")
        hdir = self.edit_heatmap_dir.text().strip()
        if heatmap_mode != "off" and not hdir and self._default_heatmap_dir:
            hdir = self._default_heatmap_dir

        return LaunchConfig(
            model_path=model_path,
            preset=self._active_quick_preset,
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
            use_mmproj=self.chk_mmproj.isChecked() and bool((m and m.mmproj_path) or self._saved_mmproj_path),
            mmproj_path=(
                (str(m.mmproj_path) if (m and m.mmproj_path) else self._saved_mmproj_path)
                if self.chk_mmproj.isChecked()
                else ""
            ),
            context_size=int(self.spin_ctx.value()),
            kv_quant=str(self.combo_kv.currentData() or "k8v4"),  # type: ignore[arg-type]
            flash_attn=True,
            batch_size=int(self.spin_batch.value()),
            ubatch_size=int(self.spin_ubatch.value()),
            n_parallel=int(self.spin_np.value()),
            kv_unified=bool(self.chk_kv_unified.isChecked() and int(self.spin_np.value()) > 1),
            kv_attendance_pool=bool(self.chk_kv_pool.isChecked()),
            host=self.edit_host.text().strip() or "127.0.0.1",
            port=int(self.spin_port.value()),
        )

    def export_config(self) -> dict[str, Any]:
        m = self.selected_model()
        cur_data = str(self.combo_model.currentData() or "")
        effective_model_path = (
            str(m.primary_path) if m is not None else (cur_data or self._pending_model_path)
        )
        effective_mmproj_path = ""
        if self.chk_mmproj.isChecked():
            if m is not None and m.mmproj_path:
                effective_mmproj_path = str(m.mmproj_path)
            else:
                effective_mmproj_path = self._saved_mmproj_path
        return normalize_preset_config({
            "model_path": effective_model_path,
            "preset": str(self._active_quick_preset),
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
            "mmproj_path": effective_mmproj_path,
            "auto_mtp": bool(self.chk_auto_mtp.isChecked()),
            "context_size": int(self.spin_ctx.value()),
            "kv_quant": str(self.combo_kv.currentData() or "k8v4"),
            "flash_attn": True,
            "n_parallel": int(self.spin_np.value()),
            "kv_unified": bool(self.chk_kv_unified.isChecked() and int(self.spin_np.value()) > 1),
            "kv_attendance_pool": bool(self.chk_kv_pool.isChecked() and self.chk_kv_pool.isEnabled()),
            "host": self.edit_host.text().strip() or "127.0.0.1",
            "port": int(self.spin_port.value()),
        })

    def apply_config(self, cfg: dict[str, Any] | None) -> None:
        if not isinstance(cfg, dict):
            return
        norm = normalize_preset_config(cfg)
        self._suppress_update = True
        try:
            self._saved_mmproj_path = str(norm.get("mmproj_path") or "").strip()
            mp = norm["model_path"]
            if mp:
                idx_m = self.combo_model.findData(mp)
                if idx_m >= 0:
                    self.combo_model.setCurrentIndex(idx_m)
                    self._pending_model_path = ""
                else:
                    self._pending_model_path = mp
                    label = f"[Missing] {Path(mp).name}"
                    self.combo_model.addItem(label, mp)
                    self.combo_model.setCurrentIndex(self.combo_model.count() - 1)
            self._active_quick_preset = norm["preset"]  # type: ignore[assignment]
            self._update_preset_buttons()

            devs = norm["selected_devices"]
            if self._device_checks and self._devices:
                dev_set = set(devs)
                matched = False
                for dev, chk in zip(self._devices, self._device_checks):
                    on = dev.index in dev_set
                    chk.setChecked(on)
                    matched = matched or on
                if not matched:
                    self._device_checks[0].setChecked(True)
            else:
                self._pending_selected_devices = list(devs)

            def _set_combo(combo: QComboBox, key: str) -> None:
                i = combo.findData(str(norm[key]))
                if i >= 0:
                    combo.setCurrentIndex(i)

            def _set_spin(spin: QSpinBox, key: str) -> None:
                val = int(norm[key])
                spin.setValue(max(spin.minimum(), min(spin.maximum(), val)))

            _set_combo(self.combo_split_mode, "split_mode")
            self.edit_tensor_split.setText(norm["tensor_split"])
            _set_combo(self.combo_moe_mode, "moe_offload_mode")
            _set_combo(self.combo_lme_mode, "lme_mode")
            _set_spin(self.spin_lme_gib, "lme_gib")
            _set_combo(self.combo_heatmap, "moe_heatmap_mode")
            self.edit_heatmap_dir.setText(norm["moe_heatmap_dir"])
            _set_combo(self.combo_seed, "moe_expert_seed")
            _set_spin(self.spin_ncmoe, "n_cpu_moe")
            _set_spin(self.spin_batch, "batch_size")
            _set_spin(self.spin_ubatch, "ubatch_size")
            self.chk_mtp.setChecked(norm["use_mtp"])
            self.chk_mtp_adaptive.setChecked(norm["mtp_adaptive"])
            self.edit_mtp_path.setText(norm["mtp_draft_path"])
            self.chk_mmproj.setChecked(norm["use_mmproj"])
            self.chk_auto_mtp.setChecked(norm["auto_mtp"])
            _set_spin(self.spin_ctx, "context_size")
            raw_kv = str(norm["kv_quant"]).strip().lower()
            canon_kv = normalize_kv_tier_code(raw_kv)
            idx_kv = self.combo_kv.findData(canon_kv)
            if idx_kv >= 0:
                self.combo_kv.setCurrentIndex(idx_kv)
            else:
                self.combo_kv.addItem(raw_kv, raw_kv)
                self.combo_kv.setCurrentIndex(self.combo_kv.count() - 1)
            _set_spin(self.spin_np, "n_parallel")
            self.chk_kv_unified.setChecked(bool(norm.get("kv_unified", False)))
            self.chk_kv_pool.setChecked(bool(norm.get("kv_attendance_pool", False)))
            self.edit_host.setText(norm["host"])
            _set_spin(self.spin_port, "port")
        finally:
            self._suppress_update = False
        self._sync_moe_enabled()
        self._sync_mtp_enabled()
        self._sync_ctx_and_kvu_hints()
        self.recompute_plan()

    def apply_quick_template(self, preset: PresetId) -> None:
        self._active_quick_preset = preset
        self._update_preset_buttons()
        cfg = self.build_config()
        cfg.preset = preset
        m = self.selected_model()
        active_devs, _hip_vis = normalize_devices(self._devices, cfg.selected_devices)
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
        self._suppress_update = False
        self._sync_moe_enabled()
        self.recompute_plan()

    def _update_preset_buttons(self) -> None:
        for pid, btn in self.preset_buttons.items():
            btn.setProperty("active", "true" if pid == self._active_quick_preset else "false")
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

    def _render_plan(self, plan: DerivedPlan) -> None:
        t = self._i18n.tr
        b = plan.budget
        is_zh = self._i18n.language != "en"
        fit_txt, fit_tone = resolve_fit_badge(b, t)
        self.badge_fit.setText(fit_txt)
        self.badge_fit.setProperty("pill", fit_tone)
        _repolish(self.badge_fit)

        usable_v = max(1, b.usable_vram_mib if b.usable_vram_mib > 0 else b.total_vram_mib)
        vram_pct, vram_tone = compute_bar_pct_and_tone(b.estimated_total_mib, usable_v, normal_tone="ok")
        self.bar_b_vram.setValue(vram_pct)
        self.bar_b_vram.setProperty("tone", vram_tone)
        _repolish(self.bar_b_vram)
        self.lbl_b_vram_val.setText(
            f"{b.estimated_total_mib / 1024.0:.1f} / {usable_v / 1024.0:.1f} GiB"
        )
        if b.total_vram_mib > 0:
            self.lbl_b_vram_val.setToolTip(
                f"Usable: {b.usable_vram_mib / 1024.0:.1f} GiB / Total: {b.total_vram_mib / 1024.0:.1f} GiB "
                f"(reserve {b.per_card_reserve_mib} MiB/card)"
            )

        ram_avail = max(1, b.host_ram_available_mib) if b.host_ram_available_mib > 0 else 65536
        locked_mib = b.kv_ram_mib + b.estimated_host_spill_mib
        spill_gib = locked_mib / 1024.0
        lme_rec = f" · -lme {b.recommended_lme_gib} GiB" if b.recommended_lme_gib else ""
        ram_pct, ram_tone = compute_bar_pct_and_tone(locked_mib, ram_avail, normal_tone="info")
        self.bar_b_ram.setValue(ram_pct)
        self.bar_b_ram.setProperty("tone", ram_tone)
        _repolish(self.bar_b_ram)
        if locked_mib <= 0:
            self.lbl_b_ram_val.setText(t("pwiz.step4.lme_zero"))
        else:
            self.lbl_b_ram_val.setText(f"{spill_gib:.1f} / {ram_avail / 1024.0:.1f} GiB{lme_rec}")

        vram_bd, ram_bd = format_budget_breakdowns(
            b,
            n_slots=plan.resolved_config.n_parallel,
            ctx_size=plan.resolved_config.context_size,
            tr=t,
            is_zh=is_zh,
        )
        self.lbl_b_vram_breakdown.setText(vram_bd)
        self.lbl_b_ram_breakdown.setText(ram_bd)
        if b.ple_host_mib > 0:
            self.lbl_b_ple_note.setText(t("pwiz.step4.ple_note", gib=f"{b.ple_host_mib / 1024.0:.2f}"))
            self.lbl_b_ple_note.setVisible(True)
        else:
            self.lbl_b_ple_note.setVisible(False)

        self.chk_kv_pool.setEnabled(b.kv_pool_eligible)
        if b.kv_pool_eligible:
            self.lbl_kv_pool_hint.setText(t("pwiz.step3.kv_pool_hint"))
        else:
            reason = b.kv_pool_reason_zh if is_zh else b.kv_pool_reason_en
            self.lbl_kv_pool_hint.setText(reason or t("pwiz.step3.kv_pool_hint"))

        pool_hot_vram_mib = 0
        if b.kv_pool_eligible and not b.kv_pool_active:
            m_sel = self.selected_model()
            active_devs, _ = normalize_devices(self._devices, self._selected_device_indices())
            _, pool_hot_vram_mib, _, _ = evaluate_kv_attendance_pool(
                plan.resolved_config,
                active_devs,
                m_sel.info if m_sel else None,
            )
        kv_vram_txt, kv_ram_txt, kv_tip = format_kv_live_readout(
            b,
            n_slots=plan.resolved_config.n_parallel,
            ctx_size=plan.resolved_config.context_size,
            is_zh=is_zh,
            pool_hot_vram_mib=pool_hot_vram_mib,
        )
        self.lbl_kv_live_vram_val.setText(kv_vram_txt)
        self.lbl_kv_live_ram_val.setText(kv_ram_txt)
        self.lbl_kv_live_tip.setObjectName("errorLabel" if b.host_ram_overflow else "warningLabel")
        _repolish(self.lbl_kv_live_tip)
        self.lbl_kv_live_tip.setText(kv_tip)
        self.lbl_kv_live_tip.setVisible(bool(kv_tip))
        self.lbl_kv_live_totv_val.setText(f"{b.estimated_total_mib / 1024.0:.1f} / {b.usable_vram_mib / 1024.0:.1f} GiB")
        self.lbl_kv_live_totr_val.setText(f"{locked_mib / 1024.0:.1f} / {ram_avail / 1024.0:.1f} GiB{lme_rec}")

        is_zh = self._i18n.language == "zh"
        lines: list[str] = []
        for n in plan.notes:
            reason = n.reason_zh if is_zh else n.reason_en
            val = f" {n.value}" if n.value else ""
            lines.append(f"• {n.flag}{val} — {reason}")
        for w in plan.warnings:
            lines.append(f"⚠ {w}")
        self.txt_reasons.setPlainText("\n".join(lines) if lines else "-")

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

    def _on_save_clicked(self) -> None:
        name = self.edit_name.text().strip()
        if not name:
            QMessageBox.warning(self, self.windowTitle(), self._i18n.tr("editor.error.no_name"))
            self.edit_name.setFocus()
            return
        self.result_preset = LauncherPreset(
            id=self._preset_id,
            name=name,
            config=self.export_config(),
            created_at=self._created_at,
            updated_at=time.time(),
        ).normalized()
        self.accept()

    def _on_delete_clicked(self) -> None:
        reply = QMessageBox.question(
            self,
            self._i18n.tr("preset.delete.confirm_title"),
            self._i18n.tr("preset.delete.confirm_body", name=self.edit_name.text().strip() or self._preset_id),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.deleted = True
            self.accept()

    def retranslate(self) -> None:
        t = self._i18n.tr
        self.setWindowTitle(t("editor.title.new" if self._is_new else "editor.title.edit"))
        self.lbl_name.setText(t("editor.name.label"))
        self.edit_name.setPlaceholderText(t("editor.name.ph"))
        self.lbl_card_model.setText(t("run.card.model"))
        self.lbl_model_select.setText(t("run.model.label"))
        for idx, m in enumerate(self._models):
            if idx >= self.combo_model.count():
                break
            if str(self.combo_model.itemData(idx) or "") != str(m.primary_path):
                continue
            if m.info is not None and (m.info.dense_and_emb_bytes > 0 or m.info.expert_bytes > 0):
                gpu_b = int(m.info.dense_and_emb_bytes) + int(m.info.expert_bytes)
            else:
                gpu_b = int(m.total_size_bytes)
            size_gib = gpu_b / (1024.0 ** 3)
            fam = (m.family_name or m.display_name).strip()
            q = (m.quant_label or (m.info.quant_label if m.info else "") or "?").strip()
            ed_key = "pwiz.step1.edition_uncensored" if m.edition == "uncensored" else "pwiz.step1.edition_official"
            self.combo_model.setItemText(idx, f"{fam} · {t(ed_key)} · {q} ({size_gib:.1f} GiB)")
        self.chk_mmproj.setText(t("run.attach.mmproj"))
        self.chk_auto_mtp.setText(t("run.attach.mtp"))
        self.lbl_quick.setText(t("editor.quick.label"))
        for pid, key in _QUICK_PRESETS:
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
        kv_labels = {
            "fp16": t("pwiz.step3.kv_fp16"),
            "k8v8": t("pwiz.step3.kv_k8v8"),
            "k8v4": t("pwiz.step3.kv_k8v4"),
            "k4v4": t("pwiz.step3.kv_k4v4"),
        }
        for i in range(self.combo_kv.count()):
            code = str(self.combo_kv.itemData(i) or "")
            if code in kv_labels:
                self.combo_kv.setItemText(i, kv_labels[code])
        self.lbl_ctx.setText(t("run.kv.ctx"))
        self.lbl_np.setText(t("run.kv.parallel"))
        self.chk_kv_unified.setText(t("pwiz.step3.kv_unified_label"))
        self.chk_kv_pool.setText(t("pwiz.step3.kv_pool_label"))
        self.lbl_kv_live_vram_cap.setText(t("pwiz.step3.live_kv_vram"))
        self.lbl_kv_live_ram_cap.setText(t("pwiz.step3.live_kv_ram"))
        self.lbl_kv_live_totv_cap.setText(t("pwiz.step3.live_total_vram"))
        self.lbl_kv_live_totr_cap.setText(t("pwiz.step3.live_total_ram"))
        self._sync_ctx_and_kvu_hints()
        self.lbl_host.setText(t("run.server.host"))
        self.lbl_port.setText(t("run.server.port"))

        self.lbl_card_budget.setText(t("run.card.budget"))
        self.lbl_b_vram.setText(t("run.budget.vram"))
        self.lbl_b_ram.setText(t("run.budget.ram"))
        self.lbl_reasons_title.setText(t("run.budget.reasons"))
        self.lbl_card_cmd.setText(t("run.card.cmd"))
        self.btn_copy_cmd.setText(t("common.copy"))
        self.btn_delete.setText(t("editor.btn.delete"))
        self.btn_cancel.setText(t("editor.btn.cancel"))
        self.btn_save.setText(t("editor.btn.save"))

        if self._current_plan is not None:
            self._render_plan(self._current_plan)
