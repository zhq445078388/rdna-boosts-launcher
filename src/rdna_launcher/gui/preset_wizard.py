"""4-step Guided Preset Creation Wizard (Model -> GPUs & Parallel -> Context/KV/Slots -> Confirm)."""
from __future__ import annotations

import os
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QMouseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.presets import (
    LauncherPreset,
    format_preset_summary,
    normalize_preset_config,
)
from ..derive.rdna_derive import derive_launch_plan
from ..derive.types import DerivedPlan, LaunchConfig
from ..hardware.devices import HipDevice
from ..hardware.gpu_detect import DetectedAmdGpu, detect_amd_gpus
from ..models.library import ModelEntry
from .i18n import I18n
from .icon import create_app_icon
from .theme import apply_win11_titlebar_theme

_CTX_PRESETS: tuple[tuple[int, str], ...] = (
    (32768, "32K"),
    (65536, "64K"),
    (131072, "128K"),
    (262144, "256K"),
)
_SLOT_PRESETS: tuple[int, ...] = (1, 2, 4)
_KV_QUANTS: tuple[str, ...] = ("q8_0", "f16", "q4_0", "q5_1", "bf16", "iq4_nl", "f8_e4m3")


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def _fmt_gib(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "—"
    gib = num_bytes / (1024.0 ** 3)
    return f"{gib:.1f} GiB" if gib >= 0.1 else f"{num_bytes / (1024.0 ** 2):.1f} MiB"


def _detected_to_hip_devices(gpus: list[DetectedAmdGpu]) -> list[HipDevice]:
    return [
        HipDevice(
            id=f"ROCm{g.index}",
            index=g.index,
            name=g.name,
            arch=g.gfx_arch or "",
            vram_total_mib=max(1024, int(g.vram_bytes // (1024 * 1024))),
            vram_free_mib=max(1024, int(g.vram_bytes // (1024 * 1024))),
        )
        for g in gpus
    ]


class _RadioOptionCard(QFrame):
    """Clickable card frame that checks its embedded QRadioButton on click."""

    def __init__(self, radio: QRadioButton, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._radio = radio
        self.setProperty("subcard", "true")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._radio.isEnabled():
            self._radio.setChecked(True)
        super().mousePressEvent(event)


class PresetWizardDialog(QDialog):
    """4-step modal wizard guiding users from model selection to confirmed launch preset."""

    refresh_devices_requested = Signal()

    def __init__(
        self,
        i18n: I18n,
        *,
        models: list[ModelEntry] | None = None,
        devices: list[HipDevice] | None = None,
        detected_gpus: list[DetectedAmdGpu] | None = None,
        executable: str = "llama-server.exe",
        host_ram_available_mib: int = 0,
        default_heatmap_dir: str = "",
        dark_theme: bool = True,
        allow_dxgi_fallback: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._dark_theme = bool(dark_theme)
        self._executable = executable or "llama-server.exe"
        self._host_ram_available_mib = int(host_ram_available_mib)
        self._default_heatmap_dir = default_heatmap_dir
        self._allow_dxgi_fallback = bool(allow_dxgi_fallback)
        self._step = 0
        self._name_edited_by_user = False
        self._suppress_sync = False

        self._all_models: list[ModelEntry] = list(models or [])
        self._filtered_models: list[ModelEntry] = []
        self._selected_model: ModelEntry | None = None

        self._hip_devices: list[HipDevice] = list(devices or [])
        self._detected_gpus: list[DetectedAmdGpu] = list(detected_gpus or [])
        self._using_dxgi_fallback = False
        self._using_placeholder_gpu = False

        if not self._hip_devices:
            if not self._detected_gpus and detected_gpus is None and self._allow_dxgi_fallback:
                try:
                    self._detected_gpus = detect_amd_gpus()
                except Exception:
                    self._detected_gpus = []
            if self._detected_gpus:
                self._hip_devices = _detected_to_hip_devices(self._detected_gpus)
                self._using_dxgi_fallback = True
            else:
                self._hip_devices = [
                    HipDevice(
                        id="ROCm0",
                        index=0,
                        name="GPU 0",
                        arch="",
                        vram_total_mib=16384,
                        vram_free_mib=16384,
                    )
                ]
                self._using_placeholder_gpu = True

        self._gpu_checks: list[tuple[HipDevice, QCheckBox]] = []
        self._ctx_buttons: dict[int, QPushButton] = {}
        self._slot_buttons: dict[int, QPushButton] = {}
        self._current_plan: DerivedPlan | None = None
        self.result_preset: LauncherPreset | None = None

        self.setObjectName("presetWizardDialog")
        self.setWindowIcon(create_app_icon("idle"))
        self.resize(900, 740)
        self.setMinimumSize(820, 620)
        self.setModal(True)

        self._build_ui()
        self._populate_model_table()
        self._rebuild_gpu_checkboxes()
        self._sync_model_dependent_defaults(force_name=True)
        self._sync_parallel_mode_ui()
        self._sync_ctx_buttons()
        self._sync_slot_buttons()
        self.retranslate()
        self._update_step_ui()
        self._lang_conn = self._i18n.language_changed.connect(self._on_language_changed)
        apply_win11_titlebar_theme(self, dark=self._dark_theme)

    def _on_language_changed(self, _lang: str) -> None:
        self.retranslate()

    def _disconnect_i18n(self) -> None:
        if getattr(self, "_lang_conn", None) is not None:
            try:
                self._i18n.language_changed.disconnect(self._on_language_changed)
            except (RuntimeError, TypeError):
                pass
            self._lang_conn = None

    def done(self, result: int) -> None:
        self._disconnect_i18n()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._disconnect_i18n()
        super().closeEvent(event)

    # ---- Public helpers ----
    def current_step(self) -> int:
        return self._step

    def set_step(self, step: int) -> None:
        self._step = max(0, min(3, int(step)))
        self._update_step_ui()

    def selected_model(self) -> ModelEntry | None:
        return self._selected_model

    def selected_device_indices(self) -> list[int]:
        chosen = [dev.index for dev, chk in self._gpu_checks if chk.isChecked()]
        return sorted(chosen)

    def set_devices(self, devices: list[HipDevice]) -> None:
        prev = set(self.selected_device_indices())
        if devices:
            self._hip_devices = list(devices)
            self._using_dxgi_fallback = False
            self._using_placeholder_gpu = False
        elif self._detected_gpus:
            self._hip_devices = _detected_to_hip_devices(self._detected_gpus)
            self._using_dxgi_fallback = True
            self._using_placeholder_gpu = False
        self._rebuild_gpu_checkboxes(preselect=prev or None)
        self._sync_parallel_mode_ui()
        self._refresh_moe_notice()
        if self._step == 3:
            self._refresh_summary_step()

    def set_detected_gpus(self, gpus: list[DetectedAmdGpu]) -> None:
        self._detected_gpus = list(gpus)
        if (self._using_dxgi_fallback or self._using_placeholder_gpu) and self._detected_gpus:
            prev = set(self.selected_device_indices())
            self._hip_devices = _detected_to_hip_devices(self._detected_gpus)
            self._using_dxgi_fallback = True
            self._using_placeholder_gpu = False
            self._rebuild_gpu_checkboxes(preselect=prev or None)
            self._sync_parallel_mode_ui()
            self._refresh_moe_notice()
        if self._step == 3:
            self._refresh_summary_step()

    # ---- UI construction ----
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Elevated header banner (matches FirstRunWizard)
        self.header_frame = QFrame()
        self.header_frame.setObjectName("wizardHeader")
        hdr = QHBoxLayout(self.header_frame)
        hdr.setContentsMargins(22, 12, 22, 12)
        hdr.setSpacing(12)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(create_app_icon("running").pixmap(38, 38))
        hdr.addWidget(icon_lbl)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("pageTitle")
        self.lbl_subtitle = QLabel()
        self.lbl_subtitle.setObjectName("pageSubtitle")
        title_box.addWidget(self.lbl_title)
        title_box.addWidget(self.lbl_subtitle)
        hdr.addLayout(title_box, 1)
        self.lbl_modal_badge = QLabel()
        self.lbl_modal_badge.setProperty("pill", "accent")
        hdr.addWidget(self.lbl_modal_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addWidget(self.header_frame)

        # Content area
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(20, 10, 20, 10)
        root.setSpacing(10)
        outer.addWidget(content, 1)

        # 4 step indicator pills
        pills_row = QHBoxLayout()
        pills_row.setSpacing(8)
        self.step_pills: list[QLabel] = []
        for idx in range(4):
            pill = QLabel(f"{idx + 1}")
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill.setProperty("pill", "true")
            self.step_pills.append(pill)
            pills_row.addWidget(pill, 1)
        root.addLayout(pills_row)

        # Main card stack
        self.body_card = QFrame()
        self.body_card.setProperty("card", "true")
        body_lay = QVBoxLayout(self.body_card)
        body_lay.setContentsMargins(14, 12, 14, 12)
        self.stack = QStackedWidget()
        body_lay.addWidget(self.stack)
        root.addWidget(self.body_card, 1)

        self.stack.addWidget(self._build_step1_model())
        self.stack.addWidget(self._build_step2_gpu())
        self.stack.addWidget(self._build_step3_context())
        self.stack.addWidget(self._build_step4_confirm())

        # Elevated footer bar
        self.footer_frame = QFrame()
        self.footer_frame.setObjectName("wizardFooter")
        nav = QHBoxLayout(self.footer_frame)
        nav.setContentsMargins(24, 12, 24, 12)
        nav.setSpacing(10)
        self.btn_cancel = QPushButton()
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_back = QPushButton()
        self.btn_back.clicked.connect(self._prev_step)
        self.btn_next = QPushButton()
        self.btn_next.setProperty("variant", "primary")
        self.btn_next.clicked.connect(self._next_step)
        nav.addWidget(self.btn_cancel)
        nav.addStretch(1)
        nav.addWidget(self.btn_back)
        nav.addWidget(self.btn_next)
        outer.addWidget(self.footer_frame)

    def _build_step1_model(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setSpacing(12)

        self.s1_title = QLabel()
        self.s1_title.setObjectName("cardTitle")
        self.s1_desc = QLabel()
        self.s1_desc.setObjectName("mutedLabel")
        self.s1_desc.setWordWrap(True)
        lay.addWidget(self.s1_title)
        lay.addWidget(self.s1_desc)

        search_row = QHBoxLayout()
        self.edit_model_search = QLineEdit()
        self.edit_model_search.setClearButtonEnabled(True)
        self.edit_model_search.textChanged.connect(self._on_model_search_changed)
        search_row.addWidget(self.edit_model_search, 1)
        lay.addLayout(search_row)

        self.tbl_models = QTableWidget(0, 5)
        self.tbl_models.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_models.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tbl_models.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_models.verticalHeader().setVisible(False)
        self.tbl_models.setAlternatingRowColors(False)
        self.tbl_models.setShowGrid(False)
        hdr = self.tbl_models.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_models.itemSelectionChanged.connect(self._on_model_selection_changed)
        self.tbl_models.cellDoubleClicked.connect(lambda _r, _c: self._next_step() if self._selected_model else None)
        lay.addWidget(self.tbl_models, 1)

        self.box_no_models = QFrame()
        self.box_no_models.setProperty("subcard", "guide")
        nml = QVBoxLayout(self.box_no_models)
        nml.setContentsMargins(20, 28, 20, 28)
        nml.setSpacing(6)
        self.lbl_no_models_title = QLabel()
        self.lbl_no_models_title.setObjectName("cardTitle")
        self.lbl_no_models_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_no_models_desc = QLabel()
        self.lbl_no_models_desc.setObjectName("mutedLabel")
        self.lbl_no_models_desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_no_models_desc.setWordWrap(True)
        nml.addWidget(self.lbl_no_models_title)
        nml.addWidget(self.lbl_no_models_desc)
        self.box_no_models.setVisible(False)
        lay.addWidget(self.box_no_models, 1)

        return page

    def _build_step2_gpu(self) -> QWidget:
        page = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(10)

        top_row = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.s2_title = QLabel()
        self.s2_title.setObjectName("cardTitle")
        self.s2_desc = QLabel()
        self.s2_desc.setObjectName("mutedLabel")
        self.s2_desc.setWordWrap(True)
        title_col.addWidget(self.s2_title)
        title_col.addWidget(self.s2_desc)
        top_row.addLayout(title_col, 1)

        self.btn_refresh_gpu = QPushButton()
        self.btn_refresh_gpu.setProperty("variant", "secondary")
        self.btn_refresh_gpu.clicked.connect(self.refresh_devices_requested.emit)
        top_row.addWidget(self.btn_refresh_gpu, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(top_row)

        self.lbl_gpu_fallback_note = QLabel()
        self.lbl_gpu_fallback_note.setObjectName("mutedLabel")
        self.lbl_gpu_fallback_note.setWordWrap(True)
        self.lbl_gpu_fallback_note.setVisible(False)
        lay.addWidget(self.lbl_gpu_fallback_note)

        # GPU checkboxes card
        gpu_card = QFrame()
        gpu_card.setProperty("subcard", "true")
        gcl = QVBoxLayout(gpu_card)
        gcl.setContentsMargins(14, 10, 14, 10)
        gcl.setSpacing(8)
        self.lbl_gpu_group = QLabel()
        self.lbl_gpu_group.setObjectName("accentLabel")
        gcl.addWidget(self.lbl_gpu_group)

        self.gpu_list_container = QWidget()
        self.gpu_list_layout = QVBoxLayout(self.gpu_list_container)
        self.gpu_list_layout.setContentsMargins(0, 0, 0, 0)
        self.gpu_list_layout.setSpacing(6)
        gcl.addWidget(self.gpu_list_container)
        lay.addWidget(gpu_card)

        self.lbl_no_gpu_warn = QLabel()
        self.lbl_no_gpu_warn.setObjectName("errorLabel")
        self.lbl_no_gpu_warn.setVisible(False)
        lay.addWidget(self.lbl_no_gpu_warn)

        # Parallel mode section
        self.lbl_parallel_group = QLabel()
        self.lbl_parallel_group.setObjectName("accentLabel")
        lay.addWidget(self.lbl_parallel_group)

        # Single-GPU notice card (shown when 1 GPU selected)
        self.card_single_gpu = QFrame()
        self.card_single_gpu.setProperty("banner", "true")
        sgl = QVBoxLayout(self.card_single_gpu)
        sgl.setContentsMargins(14, 12, 14, 12)
        sgl.setSpacing(4)
        self.radio_sm_none = QRadioButton()
        self.radio_sm_none.setChecked(True)
        self.lbl_sm_none_desc = QLabel()
        self.lbl_sm_none_desc.setObjectName("mutedLabel")
        self.lbl_sm_none_desc.setWordWrap(True)
        sgl.addWidget(self.radio_sm_none)
        sgl.addWidget(self.lbl_sm_none_desc)
        lay.addWidget(self.card_single_gpu)

        # Multi-GPU radio cards (shown when 2+ GPUs selected)
        self.parallel_group = QButtonGroup(self)
        self.radio_sm_tensor = QRadioButton()
        self.radio_sm_layer = QRadioButton()
        self.radio_sm_tensor.setChecked(True)
        self.parallel_group.addButton(self.radio_sm_tensor, 1)
        self.parallel_group.addButton(self.radio_sm_layer, 2)
        self.radio_sm_tensor.toggled.connect(self._update_parallel_card_styles)
        self.radio_sm_layer.toggled.connect(self._update_parallel_card_styles)

        self.card_sm_tensor = _RadioOptionCard(self.radio_sm_tensor)
        tl = QVBoxLayout(self.card_sm_tensor)
        tl.setContentsMargins(14, 12, 14, 12)
        tl.setSpacing(4)
        self.lbl_sm_tensor_desc = QLabel()
        self.lbl_sm_tensor_desc.setObjectName("mutedLabel")
        self.lbl_sm_tensor_desc.setWordWrap(True)
        tl.addWidget(self.radio_sm_tensor)
        tl.addWidget(self.lbl_sm_tensor_desc)

        self.card_sm_layer = _RadioOptionCard(self.radio_sm_layer)
        ll = QVBoxLayout(self.card_sm_layer)
        ll.setContentsMargins(14, 12, 14, 12)
        ll.setSpacing(4)
        self.lbl_sm_layer_desc = QLabel()
        self.lbl_sm_layer_desc.setObjectName("mutedLabel")
        self.lbl_sm_layer_desc.setWordWrap(True)
        ll.addWidget(self.radio_sm_layer)
        ll.addWidget(self.lbl_sm_layer_desc)

        lay.addWidget(self.card_sm_tensor)
        lay.addWidget(self.card_sm_layer)

        # Live MoE dynamic cache notice
        self.box_moe_notice = QFrame()
        self.box_moe_notice.setProperty("subcard", "true")
        mnl = QHBoxLayout(self.box_moe_notice)
        mnl.setContentsMargins(14, 10, 14, 10)
        mnl.setSpacing(10)
        self.badge_moe_auto = QLabel("-cmoe + -lme")
        self.badge_moe_auto.setProperty("pill", "warn")
        self.lbl_moe_auto_notice = QLabel()
        self.lbl_moe_auto_notice.setObjectName("warningLabel")
        self.lbl_moe_auto_notice.setWordWrap(True)
        mnl.addWidget(self.badge_moe_auto, 0, Qt.AlignmentFlag.AlignTop)
        mnl.addWidget(self.lbl_moe_auto_notice, 1)
        self.box_moe_notice.setVisible(False)
        lay.addWidget(self.box_moe_notice)

        lay.addStretch(1)
        scroll.setWidget(inner)
        self.step2_scroll = scroll
        page_lay = QVBoxLayout(page)
        page_lay.setContentsMargins(0, 0, 0, 0)
        page_lay.addWidget(scroll)
        return page

    def _build_step3_context(self) -> QWidget:
        page = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(10)

        self.s3_title = QLabel()
        self.s3_title.setObjectName("cardTitle")
        self.s3_desc = QLabel()
        self.s3_desc.setObjectName("mutedLabel")
        self.s3_desc.setWordWrap(True)
        lay.addWidget(self.s3_title)
        lay.addWidget(self.s3_desc)

        # Context + KV Quant card
        ctx_card = QFrame()
        ctx_card.setProperty("subcard", "true")
        cl = QVBoxLayout(ctx_card)
        cl.setContentsMargins(14, 12, 14, 12)
        cl.setSpacing(10)

        self.lbl_ctx_group = QLabel()
        self.lbl_ctx_group.setObjectName("accentLabel")
        cl.addWidget(self.lbl_ctx_group)

        ctx_row = QHBoxLayout()
        ctx_row.setSpacing(8)
        for val, label in _CTX_PRESETS:
            btn = QPushButton(label)
            btn.setProperty("variant", "segment")
            btn.setMinimumWidth(70)
            btn.clicked.connect(lambda _=False, v=val: self._set_ctx_value(v))
            self._ctx_buttons[val] = btn
            ctx_row.addWidget(btn)
        ctx_row.addSpacing(8)
        self.spin_ctx = QSpinBox()
        self.spin_ctx.setRange(4096, 1048576)
        self.spin_ctx.setSingleStep(4096)
        self.spin_ctx.setValue(32768)
        self.spin_ctx.setSuffix(" tokens")
        self.spin_ctx.valueChanged.connect(lambda _: self._sync_ctx_buttons())
        ctx_row.addWidget(self.spin_ctx, 1)
        cl.addLayout(ctx_row)

        kv_row = QHBoxLayout()
        kv_row.setSpacing(14)
        self.lbl_kv_quant = QLabel()
        self.combo_kv = QComboBox()
        for q in _KV_QUANTS:
            self.combo_kv.addItem(q, q)
        self.combo_kv.setMinimumWidth(210)
        self.chk_fa = QCheckBox()
        self.chk_fa.setChecked(True)
        kv_row.addWidget(self.lbl_kv_quant)
        kv_row.addWidget(self.combo_kv)
        kv_row.addSpacing(12)
        kv_row.addWidget(self.chk_fa)
        kv_row.addStretch(1)
        cl.addLayout(kv_row)
        lay.addWidget(ctx_card)

        # Concurrent slots card
        slot_card = QFrame()
        slot_card.setProperty("subcard", "true")
        sl = QVBoxLayout(slot_card)
        sl.setContentsMargins(14, 12, 14, 12)
        sl.setSpacing(8)

        self.lbl_slot_group = QLabel()
        self.lbl_slot_group.setObjectName("accentLabel")
        sl.addWidget(self.lbl_slot_group)

        slot_row = QHBoxLayout()
        slot_row.setSpacing(8)
        for n in _SLOT_PRESETS:
            btn = QPushButton(str(n))
            btn.setProperty("variant", "segment")
            btn.setMinimumWidth(76)
            btn.clicked.connect(lambda _=False, v=n: self._set_slot_value(v))
            self._slot_buttons[n] = btn
            slot_row.addWidget(btn)
        slot_row.addSpacing(8)
        self.spin_np = QSpinBox()
        self.spin_np.setRange(1, 16)
        self.spin_np.setValue(1)
        self.spin_np.valueChanged.connect(lambda _: self._sync_slot_buttons())
        slot_row.addWidget(self.spin_np, 0)
        slot_row.addStretch(1)
        sl.addLayout(slot_row)

        self.lbl_slot_hint = QLabel()
        self.lbl_slot_hint.setObjectName("mutedLabel")
        self.lbl_slot_hint.setWordWrap(True)
        sl.addWidget(self.lbl_slot_hint)
        lay.addWidget(slot_card)

        # MTP / Vision card
        feat_card = QFrame()
        feat_card.setProperty("subcard", "true")
        fl = QVBoxLayout(feat_card)
        fl.setContentsMargins(14, 12, 14, 12)
        fl.setSpacing(8)

        self.lbl_feat_group = QLabel()
        self.lbl_feat_group.setObjectName("accentLabel")
        fl.addWidget(self.lbl_feat_group)

        self.chk_mtp = QCheckBox()
        self.lbl_mtp_hint = QLabel()
        self.lbl_mtp_hint.setObjectName("mutedLabel")
        self.lbl_mtp_hint.setWordWrap(True)
        fl.addWidget(self.chk_mtp)
        fl.addWidget(self.lbl_mtp_hint)

        self.chk_mmproj = QCheckBox()
        self.lbl_mmproj_hint = QLabel()
        self.lbl_mmproj_hint.setObjectName("mutedLabel")
        self.lbl_mmproj_hint.setWordWrap(True)
        fl.addWidget(self.chk_mmproj)
        fl.addWidget(self.lbl_mmproj_hint)
        lay.addWidget(feat_card)

        lay.addStretch(1)
        scroll.setWidget(inner)
        self.step3_scroll = scroll
        page_lay = QVBoxLayout(page)
        page_lay.setContentsMargins(0, 0, 0, 0)
        page_lay.addWidget(scroll)
        return page

    def _build_step4_confirm(self) -> QWidget:
        page = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.step4_scroll = scroll
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(10)

        self.s4_title = QLabel()
        self.s4_title.setObjectName("cardTitle")
        self.s4_desc = QLabel()
        self.s4_desc.setObjectName("mutedLabel")
        self.s4_desc.setWordWrap(True)
        lay.addWidget(self.s4_title)
        lay.addWidget(self.s4_desc)

        # Name & Port row
        name_card = QFrame()
        name_card.setProperty("subcard", "true")
        nl = QHBoxLayout(name_card)
        nl.setContentsMargins(14, 12, 14, 12)
        nl.setSpacing(12)
        self.lbl_preset_name = QLabel()
        self.edit_name = QLineEdit()
        self.edit_name.textEdited.connect(lambda _: setattr(self, "_name_edited_by_user", True))
        self.lbl_port = QLabel()
        self.spin_port = QSpinBox()
        self.spin_port.setRange(1, 65535)
        self.spin_port.setValue(8080)
        self.spin_port.setMinimumWidth(96)
        self.spin_port.valueChanged.connect(lambda _: self._refresh_summary_step() if self._step == 3 else None)
        nl.addWidget(self.lbl_preset_name)
        nl.addWidget(self.edit_name, 1)
        nl.addWidget(self.lbl_port)
        nl.addWidget(self.spin_port)
        lay.addWidget(name_card)

        # 4-fact Summary Card (matches Home Page card layout!)
        sum_card = QFrame()
        sum_card.setProperty("subcard", "true")
        sml = QVBoxLayout(sum_card)
        sml.setContentsMargins(14, 12, 14, 12)
        sml.setSpacing(8)

        sum_hdr = QHBoxLayout()
        self.lbl_sum_title = QLabel()
        self.lbl_sum_title.setObjectName("accentLabel")
        sum_hdr.addWidget(self.lbl_sum_title)
        sum_hdr.addStretch(1)
        self.sum_tags_box = QWidget()
        self.sum_tags_layout = QHBoxLayout(self.sum_tags_box)
        self.sum_tags_layout.setContentsMargins(0, 0, 0, 0)
        self.sum_tags_layout.setSpacing(6)
        sum_hdr.addWidget(self.sum_tags_box)
        sml.addLayout(sum_hdr)

        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        self.lbl_sum_model_cap = QLabel()
        self.lbl_sum_model_cap.setObjectName("mutedLabel")
        self.lbl_sum_model_val = QLabel("—")
        self.lbl_sum_gpus_cap = QLabel()
        self.lbl_sum_gpus_cap.setObjectName("mutedLabel")
        self.lbl_sum_gpus_val = QLabel("—")
        self.lbl_sum_parallel_cap = QLabel()
        self.lbl_sum_parallel_cap.setObjectName("mutedLabel")
        self.lbl_sum_parallel_val = QLabel("—")
        self.lbl_sum_ctx_cap = QLabel()
        self.lbl_sum_ctx_cap.setObjectName("mutedLabel")
        self.lbl_sum_ctx_val = QLabel("—")
        grid.addWidget(self.lbl_sum_model_cap, 0, 0)
        grid.addWidget(self.lbl_sum_model_val, 1, 0)
        grid.addWidget(self.lbl_sum_gpus_cap, 0, 1)
        grid.addWidget(self.lbl_sum_gpus_val, 1, 1)
        grid.addWidget(self.lbl_sum_parallel_cap, 2, 0)
        grid.addWidget(self.lbl_sum_parallel_val, 3, 0)
        grid.addWidget(self.lbl_sum_ctx_cap, 2, 1)
        grid.addWidget(self.lbl_sum_ctx_val, 3, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        sml.addLayout(grid)
        lay.addWidget(sum_card)

        # VRAM & Host RAM Estimation Card
        bud_card = QFrame()
        bud_card.setProperty("subcard", "true")
        bl = QVBoxLayout(bud_card)
        bl.setContentsMargins(14, 12, 14, 12)
        bl.setSpacing(8)
        bhdr = QHBoxLayout()
        self.lbl_budget_title = QLabel()
        self.lbl_budget_title.setObjectName("accentLabel")
        self.badge_fit = QLabel("—")
        self.badge_fit.setProperty("pill", "ok")
        bhdr.addWidget(self.lbl_budget_title)
        bhdr.addStretch(1)
        bhdr.addWidget(self.badge_fit)
        bl.addLayout(bhdr)

        vrow = QHBoxLayout()
        self.lbl_b_vram = QLabel()
        self.lbl_b_vram.setMinimumWidth(92)
        self.bar_b_vram = QProgressBar()
        self.bar_b_vram.setRange(0, 100)
        self.bar_b_vram.setTextVisible(True)
        self.lbl_b_vram_val = QLabel("—")
        self.lbl_b_vram_val.setMinimumWidth(140)
        self.lbl_b_vram_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        vrow.addWidget(self.lbl_b_vram)
        vrow.addWidget(self.bar_b_vram, 1)
        vrow.addWidget(self.lbl_b_vram_val)
        bl.addLayout(vrow)

        rrow = QHBoxLayout()
        self.lbl_b_ram = QLabel()
        self.lbl_b_ram.setMinimumWidth(92)
        self.bar_b_ram = QProgressBar()
        self.bar_b_ram.setRange(0, 100)
        self.bar_b_ram.setTextVisible(True)
        self.lbl_b_ram_val = QLabel("—")
        self.lbl_b_ram_val.setMinimumWidth(140)
        self.lbl_b_ram_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        rrow.addWidget(self.lbl_b_ram)
        rrow.addWidget(self.bar_b_ram, 1)
        rrow.addWidget(self.lbl_b_ram_val)
        bl.addLayout(rrow)
        lay.addWidget(bud_card)

        # Collapsible CLI command preview
        self.btn_toggle_cmd = QPushButton()
        self.btn_toggle_cmd.setCheckable(True)
        self.btn_toggle_cmd.setProperty("variant", "secondary")
        self.btn_toggle_cmd.toggled.connect(self._on_toggle_cmd_preview)
        lay.addWidget(self.btn_toggle_cmd, 0, Qt.AlignmentFlag.AlignLeft)

        self.txt_cmd = QPlainTextEdit()
        self.txt_cmd.setReadOnly(True)
        self.txt_cmd.setMinimumHeight(96)
        self.txt_cmd.setMaximumHeight(160)
        self.txt_cmd.setFont(QFont("Consolas", 10))
        self.txt_cmd.setVisible(False)
        lay.addWidget(self.txt_cmd)

        lay.addStretch(1)
        scroll.setWidget(inner)

        page_lay = QVBoxLayout(page)
        page_lay.setContentsMargins(0, 0, 0, 0)
        page_lay.addWidget(scroll)
        return page

    # ---- Step 1 logic ----
    def _populate_model_table(self) -> None:
        query = self.edit_model_search.text().strip().lower()
        complete = [m for m in self._all_models if m.complete]
        if query:
            filtered = []
            for m in complete:
                quant = (m.info.quant_label if m.info else "") or ""
                hay = " ".join([m.display_name, Path(str(m.primary_path)).name, quant, " ".join(m.tags)]).lower()
                if query in hay:
                    filtered.append(m)
        else:
            filtered = complete
        self._filtered_models = filtered

        has_any_complete = bool(complete)
        self.tbl_models.setVisible(has_any_complete)
        self.edit_model_search.setVisible(has_any_complete)
        self.box_no_models.setVisible(not has_any_complete)

        self._suppress_sync = True
        try:
            self.tbl_models.setRowCount(len(filtered))
            prev_path = str(self._selected_model.primary_path) if self._selected_model else ""
            select_row = 0 if filtered else -1
            for row, m in enumerate(filtered):
                quant = (m.info.quant_label if (m.info and m.info.quant_label) else "—")
                is_moe = bool(m.info and m.info.is_moe) or ("moe" in m.tags)
                arch = "MoE" if is_moe else "Dense"
                badges = []
                if m.mmproj_path:
                    badges.append("mmproj")
                if m.mtp_draft_path or (m.info and m.info.nextn_predict_layers > 0):
                    badges.append("MTP")
                badge_txt = " · ".join(badges) if badges else "—"

                self.tbl_models.setItem(row, 0, QTableWidgetItem(m.display_name))
                self.tbl_models.setItem(row, 1, QTableWidgetItem(quant))
                self.tbl_models.setItem(row, 2, QTableWidgetItem(_fmt_gib(m.total_size_bytes)))
                self.tbl_models.setItem(row, 3, QTableWidgetItem(arch))
                self.tbl_models.setItem(row, 4, QTableWidgetItem(badge_txt))
                if str(m.primary_path) == prev_path:
                    select_row = row
            if select_row >= 0:
                self.tbl_models.selectRow(select_row)
                self._selected_model = filtered[select_row]
            else:
                self._selected_model = None
        finally:
            self._suppress_sync = False
        self._update_next_enabled()

    def _on_model_search_changed(self, _text: str) -> None:
        self._populate_model_table()
        self._sync_model_dependent_defaults(force_name=False)

    def _on_model_selection_changed(self) -> None:
        if self._suppress_sync:
            return
        rows = self.tbl_models.selectionModel().selectedRows() if self.tbl_models.selectionModel() else []
        if rows:
            idx = rows[0].row()
            if 0 <= idx < len(self._filtered_models):
                self._selected_model = self._filtered_models[idx]
                self._sync_model_dependent_defaults(force_name=False)
                self._refresh_moe_notice()
        else:
            self._selected_model = None
        self._update_next_enabled()

    def _default_name_for_model(self, m: ModelEntry | None) -> str:
        if m is None:
            return self._i18n.tr("preset.default_name")
        quant = (m.info.quant_label if (m.info and m.info.quant_label and m.info.quant_label != "UNKNOWN") else "")
        if quant:
            return f"{m.display_name} · {quant}"
        return m.display_name

    def _sync_model_dependent_defaults(self, *, force_name: bool = False) -> None:
        m = self._selected_model
        if m is not None and (force_name or not self._name_edited_by_user):
            self.edit_name.setText(self._default_name_for_model(m))

        has_mtp_draft = bool(m and m.mtp_draft_path)
        has_nextn = bool(m and m.info and m.info.nextn_predict_layers > 0)
        has_mmproj = bool(m and m.mmproj_path)

        self.chk_mtp.setChecked(has_mtp_draft or has_nextn)
        self.chk_mmproj.setChecked(has_mmproj)
        self.chk_mmproj.setEnabled(has_mmproj)
        self._update_feature_hints()

    def _update_feature_hints(self) -> None:
        t = self._i18n.tr
        m = self._selected_model
        if m and m.mtp_draft_path:
            self.lbl_mtp_hint.setText(t("pwiz.step3.mtp_hint_draft", name=Path(str(m.mtp_draft_path)).name))
        elif m and m.info and m.info.nextn_predict_layers > 0:
            self.lbl_mtp_hint.setText(t("pwiz.step3.mtp_hint_builtin"))
        else:
            self.lbl_mtp_hint.setText(t("pwiz.step3.mtp_hint_none"))

        if m and m.mmproj_path:
            self.lbl_mmproj_hint.setText(t("pwiz.step3.mmproj_hint_found", name=Path(str(m.mmproj_path)).name))
        else:
            self.lbl_mmproj_hint.setText(t("pwiz.step3.mmproj_hint_none"))

    # ---- Step 2 logic ----
    def _rebuild_gpu_checkboxes(self, *, preselect: set[int] | None = None) -> None:
        while self.gpu_list_layout.count():
            item = self.gpu_list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._gpu_checks.clear()

        for i, dev in enumerate(self._hip_devices):
            vram_txt = f"{dev.vram_total_mib / 1024.0:.1f} GiB" if dev.vram_total_mib > 0 else "—"
            parts = [vram_txt]
            if dev.arch:
                parts.append(dev.arch)
            chk = QCheckBox(f"GPU {dev.index} · {dev.name} ({' · '.join(parts)})")
            if preselect is not None:
                chk.setChecked(dev.index in preselect)
            else:
                # Default: select all detected cards when 2+ cards fit nicely, else GPU 0
                chk.setChecked(True if len(self._hip_devices) <= 2 else i == 0)
            chk.toggled.connect(self._on_gpu_selection_changed)
            self.gpu_list_layout.addWidget(chk)
            self._gpu_checks.append((dev, chk))

        if not any(c.isChecked() for _, c in self._gpu_checks) and self._gpu_checks:
            self._gpu_checks[0][1].setChecked(True)

        self._update_gpu_fallback_note()

    def _update_gpu_fallback_note(self) -> None:
        t = self._i18n.tr
        if self._using_dxgi_fallback:
            self.lbl_gpu_fallback_note.setText(t("pwiz.step2.dxgi_fallback"))
            self.lbl_gpu_fallback_note.setVisible(True)
        elif self._using_placeholder_gpu:
            self.lbl_gpu_fallback_note.setText(t("pwiz.step2.placeholder_gpu"))
            self.lbl_gpu_fallback_note.setVisible(True)
        else:
            self.lbl_gpu_fallback_note.setVisible(False)

    def _on_gpu_selection_changed(self, _checked: bool) -> None:
        self._sync_parallel_mode_ui()
        self._refresh_moe_notice()
        self._update_next_enabled()

    def _sync_parallel_mode_ui(self) -> None:
        chosen = self.selected_device_indices()
        has_gpu = len(chosen) >= 1
        multi = len(chosen) >= 2
        self.lbl_no_gpu_warn.setVisible(not has_gpu)
        self.card_single_gpu.setVisible(not multi and has_gpu)
        self.card_sm_tensor.setVisible(multi)
        self.card_sm_layer.setVisible(multi)
        if not multi:
            self.radio_sm_none.setChecked(True)
        elif not self.radio_sm_tensor.isChecked() and not self.radio_sm_layer.isChecked():
            self.radio_sm_tensor.setChecked(True)
        self._update_parallel_card_styles()

    def _update_parallel_card_styles(self) -> None:
        is_tensor = self.radio_sm_tensor.isChecked()
        self.card_sm_tensor.setProperty("banner", "true" if is_tensor else "false")
        self.card_sm_tensor.setProperty("subcard", "false" if is_tensor else "true")
        self.card_sm_layer.setProperty("banner", "true" if not is_tensor else "false")
        self.card_sm_layer.setProperty("subcard", "false" if not is_tensor else "true")
        _repolish(self.card_sm_tensor)
        _repolish(self.card_sm_layer)

    def _model_exceeds_selected_vram(self) -> bool:
        m = self._selected_model
        if m is None:
            return False
        chosen = set(self.selected_device_indices())
        if not chosen:
            return False
        total_mib = sum(d.vram_total_mib for d in self._hip_devices if d.index in chosen)
        model_mib = m.total_size_bytes / (1024.0 * 1024.0)
        return total_mib > 0 and model_mib > total_mib

    def _is_selected_moe(self) -> bool:
        m = self._selected_model
        return bool(m and ((m.info and m.info.is_moe) or ("moe" in m.tags)))

    def _refresh_moe_notice(self) -> None:
        show = self._is_selected_moe() and self._model_exceeds_selected_vram()
        self.box_moe_notice.setVisible(show)

    # ---- Step 3 logic ----
    def _set_ctx_value(self, value: int) -> None:
        self.spin_ctx.setValue(int(value))
        self._sync_ctx_buttons()

    def _sync_ctx_buttons(self) -> None:
        cur = int(self.spin_ctx.value())
        for val, btn in self._ctx_buttons.items():
            btn.setProperty("active", "true" if cur == val else "false")
            _repolish(btn)

    def _set_slot_value(self, value: int) -> None:
        self.spin_np.setValue(int(value))
        self._sync_slot_buttons()

    def _sync_slot_buttons(self) -> None:
        cur = int(self.spin_np.value())
        for val, btn in self._slot_buttons.items():
            btn.setProperty("active", "true" if cur == val else "false")
            _repolish(btn)

    # ---- Config & Derivation ----
    def _selected_split_mode(self) -> str:
        if len(self.selected_device_indices()) < 2:
            return "none"
        return "tensor" if self.radio_sm_tensor.isChecked() else "layer"

    def export_config(self) -> dict[str, Any]:
        m = self._selected_model
        chosen = self.selected_device_indices() or [0]
        split_mode = self._selected_split_mode()
        is_moe = self._is_selected_moe()
        exceeds = self._model_exceeds_selected_vram()

        if is_moe and exceeds:
            moe_offload_mode = "cmoe"
            lme_mode = "auto"
            preset_hint = "dual_gpu_moe" if len(chosen) >= 2 else "single_gpu_spill"
        elif exceeds:
            moe_offload_mode = "auto"
            lme_mode = "auto"
            preset_hint = "rdna_auto"
        else:
            # Fits cleanly in selected VRAM (including multi-GPU MoE):
            # use full_vram_fast + none/off so resolve.py never silently injects -cmoe -lme auto.
            moe_offload_mode = "none"
            lme_mode = "off"
            preset_hint = "full_vram_fast"

        heatmap_mode = "on" if is_moe else "off"
        heatmap_dir = self._default_heatmap_dir if is_moe else ""
        use_mtp = bool(self.chk_mtp.isChecked())
        mtp_path = str(m.mtp_draft_path) if (m and m.mtp_draft_path) else ""
        use_mmproj = bool(self.chk_mmproj.isChecked() and m and m.mmproj_path)
        mmproj_path = str(m.mmproj_path) if (use_mmproj and m and m.mmproj_path) else ""

        return normalize_preset_config({
            "model_path": str(m.primary_path) if m else "",
            "preset": preset_hint,
            "selected_devices": chosen,
            "split_mode": split_mode,
            "tensor_split": "",
            "moe_offload_mode": moe_offload_mode,
            "lme_mode": lme_mode,
            "lme_gib": 16,
            "moe_heatmap_mode": heatmap_mode,
            "moe_heatmap_dir": heatmap_dir,
            "moe_expert_seed": "auto",
            "n_cpu_moe": 0,
            "batch_size": 2048,
            "ubatch_size": 512,
            "use_mtp": use_mtp,
            "mtp_adaptive": True,
            "mtp_draft_path": mtp_path,
            "use_mmproj": use_mmproj,
            "mmproj_path": mmproj_path,
            "auto_mtp": False,
            "context_size": int(self.spin_ctx.value()),
            "kv_quant": str(self.combo_kv.currentData() or "q8_0"),
            "flash_attn": bool(self.chk_fa.isChecked()),
            "n_parallel": int(self.spin_np.value()),
            "host": "127.0.0.1",
            "port": int(self.spin_port.value()),
        })

    def build_config(self) -> LaunchConfig:
        cfg = self.export_config()
        return LaunchConfig(
            model_path=cfg["model_path"] or "model.gguf",
            preset=cfg["preset"],  # type: ignore[arg-type]
            selected_devices=list(cfg["selected_devices"]),
            split_mode=cfg["split_mode"],  # type: ignore[arg-type]
            moe_offload_mode=cfg["moe_offload_mode"],  # type: ignore[arg-type]
            cmoe_enabled=(cfg["moe_offload_mode"] == "cmoe"),
            lme_mode=cfg["lme_mode"],  # type: ignore[arg-type]
            moe_heatmap_mode=cfg["moe_heatmap_mode"],  # type: ignore[arg-type]
            moe_heatmap_dir=cfg["moe_heatmap_dir"],
            moe_expert_seed=cfg["moe_expert_seed"],  # type: ignore[arg-type]
            use_mtp=bool(cfg["use_mtp"]),
            mtp_adaptive=bool(cfg["mtp_adaptive"]),
            mtp_draft_path=cfg["mtp_draft_path"],
            use_mmproj=bool(cfg["use_mmproj"]),
            mmproj_path=cfg["mmproj_path"],
            context_size=int(cfg["context_size"]),
            kv_quant=cfg["kv_quant"],  # type: ignore[arg-type]
            flash_attn=bool(cfg["flash_attn"]),
            batch_size=int(cfg["batch_size"]),
            ubatch_size=int(cfg["ubatch_size"]),
            n_parallel=int(cfg["n_parallel"]),
            host=str(cfg["host"]),
            port=int(cfg["port"]),
        )

    def _build_temp_preset(self) -> LauncherPreset:
        name = self.edit_name.text().strip() or self._default_name_for_model(self._selected_model)
        return LauncherPreset(
            id=uuid.uuid4().hex[:12],
            name=name,
            config=self.export_config(),
            created_at=time.time(),
            updated_at=time.time(),
        ).normalized()

    def _refresh_summary_step(self) -> None:
        t = self._i18n.tr
        temp_p = self._build_temp_preset()
        summary = format_preset_summary(
            temp_p,
            models=self._all_models,
            devices=self._hip_devices,
            detected_gpus=self._detected_gpus,
            lang=self._i18n.language,
        )
        self.lbl_sum_model_val.setText(summary["model_line"])
        self.lbl_sum_gpus_val.setText(summary["gpu_line"])
        self.lbl_sum_parallel_val.setText(summary["parallel_line"])
        self.lbl_sum_ctx_val.setText(summary["ctx_line"])

        while self.sum_tags_layout.count():
            item = self.sum_tags_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for tag in summary["tags"]:
            pill = QLabel(tag)
            pill.setProperty("pill", "info")
            self.sum_tags_layout.addWidget(pill)

        m = self._selected_model
        plan = derive_launch_plan(
            self.build_config(),
            self._hip_devices,
            m.info if m else None,
            executable=self._executable,
            host_ram_available_mib=self._host_ram_available_mib,
        )
        self._current_plan = plan
        b = plan.budget
        self.badge_fit.setText(t(f"run.budget.fit.{b.fit_mode}"))
        tone = "ok" if b.fit_mode == "full_vram" else ("warn" if b.fit_mode == "moe_spill" else "error")
        self.badge_fit.setProperty("pill", tone)
        _repolish(self.badge_fit)

        total_v = max(1, b.total_vram_mib)
        vram_pct = min(100, int(round((b.estimated_total_mib / total_v) * 100.0)))
        self.bar_b_vram.setValue(vram_pct)
        self.bar_b_vram.setProperty("tone", "ok" if vram_pct <= 85 else ("warn" if vram_pct <= 100 else "error"))
        _repolish(self.bar_b_vram)
        self.lbl_b_vram_val.setText(
            f"{b.estimated_total_mib / 1024.0:.1f} / {b.total_vram_mib / 1024.0:.1f} GiB"
        )

        ram_avail = max(1, b.host_ram_available_mib) if b.host_ram_available_mib > 0 else 65536
        spill_gib = b.estimated_host_spill_mib / 1024.0
        lme_rec = f" · -lme {b.recommended_lme_gib} GiB" if b.recommended_lme_gib else ""
        ram_pct = min(100, int(round((b.estimated_host_spill_mib / ram_avail) * 100.0)))
        self.bar_b_ram.setValue(ram_pct)
        self.bar_b_ram.setProperty("tone", "accent" if ram_pct > 75 else "info")
        _repolish(self.bar_b_ram)
        self.lbl_b_ram_val.setText(f"{spill_gib:.1f} / {ram_avail / 1024.0:.1f} GiB{lme_rec}")

        env_lines = [f"{k}={v}" for k, v in plan.env.items()]
        if os.name == "nt":
            cmd_str = subprocess.list2cmdline(plan.argv)
        else:
            cmd_str = " ".join(shlex.quote(a) if (" " in a or "\t" in a) else a for a in plan.argv)
        self.txt_cmd.setPlainText(("\n".join(env_lines) + "\n\n" if env_lines else "") + cmd_str)

    def _on_toggle_cmd_preview(self, checked: bool) -> None:
        self.txt_cmd.setVisible(bool(checked))
        self.btn_toggle_cmd.setText(
            self._i18n.tr("pwiz.step4.cmd_hide" if checked else "pwiz.step4.cmd_show")
        )

    # ---- Navigation ----
    def _update_next_enabled(self) -> None:
        if self._step == 0:
            self.btn_next.setEnabled(self._selected_model is not None)
        elif self._step == 1:
            self.btn_next.setEnabled(len(self.selected_device_indices()) >= 1)
        else:
            self.btn_next.setEnabled(True)

    def _update_step_ui(self) -> None:
        self.stack.setCurrentIndex(self._step)
        for idx, pill in enumerate(self.step_pills):
            state = "accent" if idx == self._step else ("ok" if idx < self._step else "true")
            pill.setProperty("pill", state)
            _repolish(pill)
        self.btn_back.setEnabled(self._step > 0)
        self.btn_next.setText(self._i18n.tr("pwiz.finish" if self._step == 3 else "wizard.next"))
        if self._step == 1:
            self._sync_parallel_mode_ui()
            self._refresh_moe_notice()
        elif self._step == 3:
            self._refresh_summary_step()
        self._update_next_enabled()

    def _prev_step(self) -> None:
        if self._step > 0:
            self._step -= 1
            self._update_step_ui()

    def _next_step(self) -> None:
        if self._step == 0 and self._selected_model is None:
            return
        if self._step == 1 and not self.selected_device_indices():
            return
        if self._step < 3:
            self._step += 1
            self._update_step_ui()
            return
        # Finish & Save
        name = self.edit_name.text().strip()
        if not name:
            QMessageBox.warning(self, self.windowTitle(), self._i18n.tr("editor.error.no_name"))
            self.edit_name.setFocus()
            return
        if self._selected_model is None:
            QMessageBox.warning(self, self.windowTitle(), self._i18n.tr("editor.error.no_model"))
            return
        self.result_preset = self._build_temp_preset()
        self.result_preset.name = name
        self.accept()

    # ---- i18n ----
    def retranslate(self) -> None:
        t = self._i18n.tr
        self.setWindowTitle(t("pwiz.title"))
        self.lbl_title.setText(t("pwiz.title"))
        self.lbl_subtitle.setText(t("pwiz.subtitle"))
        self.lbl_modal_badge.setText(t("pwiz.modal_badge"))

        step_keys = ("pwiz.pill.1", "pwiz.pill.2", "pwiz.pill.3", "pwiz.pill.4")
        for pill, key in zip(self.step_pills, step_keys):
            pill.setText(t(key))

        # Step 1
        self.s1_title.setText(t("pwiz.step1.title"))
        self.s1_desc.setText(t("pwiz.step1.desc"))
        self.edit_model_search.setPlaceholderText(t("pwiz.step1.search_ph"))
        self.tbl_models.setHorizontalHeaderLabels([
            t("pwiz.step1.col_name"),
            t("pwiz.step1.col_quant"),
            t("pwiz.step1.col_size"),
            t("pwiz.step1.col_arch"),
            t("pwiz.step1.col_badges"),
        ])
        self.lbl_no_models_title.setText(t("pwiz.step1.empty_title"))
        self.lbl_no_models_desc.setText(t("pwiz.step1.empty_desc"))

        # Step 2
        self.s2_title.setText(t("pwiz.step2.title"))
        self.s2_desc.setText(t("pwiz.step2.desc"))
        self.btn_refresh_gpu.setText(t("run.gpu.refresh"))
        self.lbl_gpu_group.setText(t("pwiz.step2.gpu_group"))
        self.lbl_no_gpu_warn.setText(t("pwiz.step2.no_gpu_warn"))
        self.lbl_parallel_group.setText(t("pwiz.step2.parallel_group"))
        self.radio_sm_none.setText(t("pwiz.step2.sm_none_title"))
        self.lbl_sm_none_desc.setText(t("pwiz.step2.sm_none_desc"))
        self.radio_sm_tensor.setText(t("pwiz.step2.sm_tensor_title"))
        self.lbl_sm_tensor_desc.setText(t("pwiz.step2.sm_tensor_desc"))
        self.radio_sm_layer.setText(t("pwiz.step2.sm_layer_title"))
        self.lbl_sm_layer_desc.setText(t("pwiz.step2.sm_layer_desc"))
        self.lbl_moe_auto_notice.setText(t("pwiz.step2.moe_auto_notice"))
        self._update_gpu_fallback_note()

        # Step 3
        self.s3_title.setText(t("pwiz.step3.title"))
        self.s3_desc.setText(t("pwiz.step3.desc"))
        self.lbl_ctx_group.setText(t("pwiz.step3.ctx_group"))
        self.lbl_kv_quant.setText(t("run.kv.quant"))
        kv_labels = {
            "q8_0": t("pwiz.step3.kv_q8_0"),
            "f16": t("pwiz.step3.kv_f16"),
            "q4_0": t("pwiz.step3.kv_q4_0"),
        }
        for idx, q in enumerate(_KV_QUANTS):
            self.combo_kv.setItemText(idx, kv_labels.get(q, q))
        self.chk_fa.setText(t("pwiz.step3.fa_label"))
        self.lbl_slot_group.setText(t("pwiz.step3.slot_group"))
        for n, btn in self._slot_buttons.items():
            key = "pwiz.step3.slot_btn_1" if n == 1 else "pwiz.step3.slot_btn"
            btn.setText(t(key, n=n))
        self.lbl_slot_hint.setText(t("pwiz.step3.slot_hint"))
        self.lbl_feat_group.setText(t("pwiz.step3.feat_group"))
        self.chk_mtp.setText(t("pwiz.step3.mtp_label"))
        self.chk_mmproj.setText(t("pwiz.step3.mmproj_label"))
        self._update_feature_hints()

        # Step 4
        self.s4_title.setText(t("pwiz.step4.title"))
        self.s4_desc.setText(t("pwiz.step4.desc"))
        self.lbl_preset_name.setText(t("editor.name.label"))
        self.edit_name.setPlaceholderText(t("editor.name.ph"))
        self.lbl_port.setText(t("run.server.port"))
        self.lbl_sum_title.setText(t("pwiz.step4.summary_title"))
        self.lbl_sum_model_cap.setText(t("preset.col.model"))
        self.lbl_sum_gpus_cap.setText(t("preset.col.gpus"))
        self.lbl_sum_parallel_cap.setText(t("preset.col.parallel"))
        self.lbl_sum_ctx_cap.setText(t("preset.col.ctx"))
        self.lbl_budget_title.setText(t("run.card.budget"))
        self.lbl_b_vram.setText(t("run.budget.vram"))
        self.lbl_b_ram.setText(t("run.budget.ram"))
        self.btn_toggle_cmd.setText(
            t("pwiz.step4.cmd_hide" if self.btn_toggle_cmd.isChecked() else "pwiz.step4.cmd_show")
        )

        # Footer
        self.btn_cancel.setText(t("common.cancel"))
        self.btn_back.setText(t("wizard.back"))
        self.btn_next.setText(t("pwiz.finish" if self._step == 3 else "wizard.next"))

        if self._step == 3:
            self._refresh_summary_step()
