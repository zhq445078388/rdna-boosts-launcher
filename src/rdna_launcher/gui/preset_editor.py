"""Dedicated PresetEditorDialog containing all RDNA-Boosts launch parameters."""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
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
    QLayout,
    QLayoutItem,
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

from ..core.presets import (
    LauncherPreset,
    default_preset_config,
    normalize_preset_config,
    resolve_preset_attachments,
)
from ..derive.budget import (
    evaluate_kv_attendance_pool,
    validate_dflash2_draft_path,
    validate_mmproj_path_if_present,
)
from ..derive.calibration import CalibrationConstants, normalize_kv_tier_code
from ..derive.oracle_bridge import run_config_oracle
from ..derive.rdna_derive import derive_launch_plan, moe_cache_min_total_mib
from ..derive.resolve import apply_preset, normalize_devices
from ..derive.types import DerivedPlan, LaunchConfig, PresetId
from ..hardware.devices import HipDevice
from ..models.library import ModelEntry
from .i18n import I18n
from .icon import create_app_icon
from .preset_wizard import (
    BudgetVerdictBanner,
    _localize_oracle_decision,
    _localize_oracle_warning,
    compute_bar_pct_and_tone,
    format_budget_breakdowns,
    format_kv_live_readout,
    format_oracle_verdict,
    oracle_status_object_name,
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
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$", re.ASCII)
_MAX_KV_WINDOW = 2147483647
_MAX_MTP_VOCAB = 1000000
_MAX_MOE_CACHE_MIB = 1048576
_MTP_VOCAB_PRESETS: tuple[int, ...] = (32768, 65536)
_DFLASH2_N_MAX_PRESETS: tuple[int, ...] = (7, 15)
_KV_WINDOW_PRESETS: tuple[str, ...] = ("16384", "32768", "65536")
_CUSTOM = "custom"
# Always-Oracle-owned MoE/heatmap env keys vs value-gated multi-slot latency keys
_ORACLE_ALWAYS_MANAGED_ENV: frozenset[str] = frozenset({
    "MOE_CPU_MISS_POOL",
    "MOE_HOST_POOL_PIN",
    "MOE_EXPERT_HEATMAP",
    "MOE_EXPERT_HEATMAP_DIR",
})
_ORACLE_VALUE_MANAGED_ENV: dict[str, str] = {
    "LLAMA_SERVER_PREFILL_DUTY": "0",
    "LLAMA_SERVER_PREFILL_SRTF": "1",
}
_SINGLE_VALUE_SERVER_FLAGS: frozenset[str] = frozenset({
    "-a", "--alias",
    "-m", "--model",
    "-c", "--ctx-size",
    "-np", "--parallel",
    "-ngl", "--gpu-layers", "--n-gpu-layers",
    "-fa", "--flash-attn",
    "-sm", "--split-mode",
    "-ts", "--tensor-split",
    "-ncmoe", "--n-cpu-moe",
    "--moe-cache-mib",
    "-lme", "--limit-moe-experts",
    "-ctk", "--cache-type-k",
    "-ctv", "--cache-type-v",
    "-b", "--batch-size",
    "-ub", "--ubatch-size",
    "-t", "--threads",
    "-tb", "--threads-batch",
    "--lazy-mode",
    "-mm", "--mmproj",
    "-md", "--model-draft", "--spec-draft-model",
    "--spec-type",
    "--host", "--port",
    "--api-key", "--api-key-file",
    "--chat-template", "--chat-template-file",
    "--lora", "--lora-scaled",
    "--path", "--public-path",
    "--kv-unified-per-slot", "--kv-attendance-pool", "--kv-window",
    "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints",
    "-p", "-n", "--n-predict", "--seed", "-s",
})


_CTX_CHECKPOINT_FLAGS: frozenset[str] = frozenset({
    "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints",
})
_INT32_RE = re.compile(r"^[+-]?[0-9]+$")


def _parse_strict_int32(raw: str) -> int | None:
    if not _INT32_RE.fullmatch(raw):
        return None
    sign = "-" if raw.startswith("-") else ""
    digits = raw.lstrip("+-").lstrip("0")
    if not digits:
        return 0
    if len(digits) > 10:
        return None
    val = int(sign + digits)
    return val if -2147483648 <= val <= 2147483647 else None


def _scan_ctx_checkpoints(args: list[str]) -> tuple[int | None, int | None]:
    """Option-aware last-win scan matching r746 ``common/arg.cpp:1834`` semantics.

    Respects ``_SINGLE_VALUE_SERVER_FLAGS`` so option values such as
    ``--alias --ctx-checkpoints=0`` or ``--alias -ctxcp`` are never misread.
    Returns ``(effective_last_int32_or_None, last_standalone_ctxcp_zero_index_or_None)``.
    """
    last_val: int | None = None
    last_zero_idx: int | None = None
    i = 0
    n = len(args)
    while i < n:
        tok = str(args[i]).strip()
        norm = tok.replace("_", "-") if tok.startswith("--") else tok
        if norm in _CTX_CHECKPOINT_FLAGS:
            if i + 1 < n:
                raw_val = str(args[i + 1]).strip()
                parsed = _parse_strict_int32(raw_val)
                if parsed is not None:
                    last_val = parsed
                    if norm == "-ctxcp" and raw_val == "0":
                        last_zero_idx = i
                i += 2
                continue
            i += 1
            continue
        if norm in _SINGLE_VALUE_SERVER_FLAGS:
            i += 2 if (i + 1 < n) else 1
            continue
        i += 1
    return last_val, last_zero_idx


def _effective_ctx_checkpoints(args: list[str]) -> int | None:
    last_val, _ = _scan_ctx_checkpoints(args)
    return last_val


def _args_has_ctxcp_zero(args: list[str]) -> bool:
    return _effective_ctx_checkpoints(args) == 0


def _strip_ctxcp_zero(args: list[str]) -> list[str]:
    """Remove only the last standalone Oracle ``['-ctxcp', '0']`` option pair."""
    _, last_zero_idx = _scan_ctx_checkpoints(args)
    out = [str(a) for a in args]
    if last_zero_idx is not None:
        del out[last_zero_idx:last_zero_idx + 2]
    return out


# Merged upstream kill-switches: (key, value)
_ENV_CHIPS_MERGED: tuple[tuple[str, str], ...] = (
    ("GGML_SCHED_PIPE_WDDM_CAP", "0"),
    ("GGML_SCHED_PREFILL_MOE_MERGE", "0"),
    ("GGML_CUDA_MOE_NONID_GLU", "0"),
    ("MOE_EXPERT_CACHE_SIZING_PROMOTE_ID", "0"),
    ("LLAMA_FIT_DRAFT_BALANCE", "0"),
    ("LLAMA_DFLASH2_ADAPTIVE", "0"),
    ("GGML_CUDA_DISABLE_VERIFY_GRAPHS", "1"),
    ("GGML_HIP_GRAPH_FORCE_UPDATE", "1"),
)
# Reserved hooks for open upstream PRs: (key, value, pr)
_ENV_CHIPS_PR: tuple[tuple[str, str, str], ...] = (
    ("MOE_CPU_MISS_POOL", "1", "645"),
    ("LLAMA_KQ_MASK_DERIVED_MULTISTREAM", "0", "648"),
    ("GGML_CUDA_MOE_KQ_I8_Q50_Q80", "0", "649"),
    ("GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT", "0", "651"),
)


def _env_key_norm(key: str) -> str:
    # Windows env names are case-insensitive; mirror normalize_preset_config().
    return key.upper() if os.name == "nt" else key


class _FlowLayout(QLayout):
    """Left-to-right wrapping layout for compact chip rows."""

    def __init__(self, parent: QWidget | None = None, h_spacing: int = 6, v_spacing: int = 6) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h = h_spacing
        self._v = v_spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _do_layout(self, rect: QRect, *, test_only: bool) -> int:
        m = self.contentsMargins()
        eff = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = eff.x(), eff.y(), 0
        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width() + self._h
            if next_x - self._h > eff.right() + 1 and line_h > 0:
                x = eff.x()
                y += line_h + self._v
                next_x = x + hint.width() + self._h
                line_h = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y() + m.bottom()


class _EnvRow:
    __slots__ = ("widget", "key_edit", "val_edit", "btn_remove")

    def __init__(self, widget: QWidget, key_edit: QLineEdit, val_edit: QLineEdit, btn_remove: QPushButton) -> None:
        self.widget = widget
        self.key_edit = key_edit
        self.val_edit = val_edit
        self.btn_remove = btn_remove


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


def _is_dflash2_model(model: ModelEntry | None) -> bool:
    if model is None:
        return False
    arch = str(model.info.architecture if model.info else "").strip().lower()
    if arch.startswith("muse-glimmer"):
        return True
    fam = str(getattr(model, "family_name", "") or "").lower()
    name = str(model.display_name or "").lower()
    return ("muse-glimmer" in fam) or ("muse_glimmer" in fam) or ("muse-glimmer" in name)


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
        self._current_model_path = ""
        self._saved_mmproj_path = ""
        self._attach_warnings: list[str] = []
        self._pending_selected_devices: list[int] | None = None
        self._env_rows: list[_EnvRow] = []
        self._env_chip_buttons: list[tuple[QPushButton, str, str, str]] = []
        self._env_blocking_errors: list[str] = []
        self._oracle_goal: str = "balanced"
        self._extra_args: list[str] = []
        self._oracle_status_state: tuple[str, dict[str, Any]] | None = None
        self._oracle_warnings: list[str] = []
        self._oracle_decisions: list[dict[str, str]] = []
        self._oracle_excluded_indices: set[int] = set()
        self._oracle_managed_env_values: dict[str, str] = {}
        self._oracle_managed_ctxcp_zero: bool = False
        self._mmproj_host_vram_mib = CalibrationConstants().mmproj_host_weights_vram_mib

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
        self.btn_auto_fit = QPushButton()
        self.btn_auto_fit.setProperty("variant", "primary")
        self.btn_auto_fit.clicked.connect(self.apply_auto_fit)
        name_lay.addWidget(self.lbl_name)
        name_lay.addWidget(self.edit_name, 1)
        name_lay.addWidget(self.btn_auto_fit)
        outer.addWidget(name_card)

        self.lbl_oracle_status = QLabel("")
        self.lbl_oracle_status.setObjectName("mutedLabel")
        self.lbl_oracle_status.setWordWrap(True)
        self.lbl_oracle_status.setVisible(False)
        outer.addWidget(self.lbl_oracle_status)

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
        self._left_scroll = left_scroll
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
        self.chk_mmproj.toggled.connect(self._on_mmproj_toggled)
        self.chk_auto_mtp = QCheckBox()
        self.chk_auto_mtp.toggled.connect(self._on_auto_mtp_toggled)
        self.chk_auto_dflash2 = QCheckBox()
        self.chk_auto_dflash2.toggled.connect(self._on_auto_dflash2_toggled)
        self.chk_auto_dflash2.setVisible(False)
        attach_row.addWidget(self.chk_mmproj)
        attach_row.addWidget(self.chk_auto_mtp)
        attach_row.addWidget(self.chk_auto_dflash2)
        attach_row.addStretch(1)
        lay_model.addLayout(attach_row)

        # Vision host weights (--mmproj-host-weights), indented under the Vision toggle
        self.row_mmproj_host = QWidget()
        mmh_row = QHBoxLayout(self.row_mmproj_host)
        mmh_row.setContentsMargins(26, 0, 0, 0)
        mmh_row.setSpacing(10)
        self.chk_mmproj_host = QCheckBox()
        self.chk_mmproj_host.setChecked(False)
        self.chk_mmproj_host.toggled.connect(self.recompute_plan)
        self.lbl_mmproj_host_hint = QLabel()
        self.lbl_mmproj_host_hint.setObjectName("mutedLabel")
        self.lbl_mmproj_host_hint.setWordWrap(True)
        mmh_row.addWidget(self.chk_mmproj_host)
        mmh_row.addWidget(self.lbl_mmproj_host_hint, 1)
        lay_model.addWidget(self.row_mmproj_host)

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

        # Card 3: MoE Expert Cache (or Batching only for dense models)
        card_moe, lay_moe, self.lbl_card_moe = _make_card("MoE")
        form_moe = QFormLayout()
        form_moe.setHorizontalSpacing(12)
        form_moe.setVerticalSpacing(7)
        self._form_moe = form_moe

        self.lbl_moe_mode = QLabel()
        self.combo_moe_mode = QComboBox()
        self.combo_moe_mode.addItem("Auto", "auto")
        self.combo_moe_mode.addItem("Dynamic (-cmoe)", "cmoe")
        self.combo_moe_mode.addItem("Classic (-ncmoe)", "ncmoe")
        self.combo_moe_mode.addItem("Off", "none")
        self.combo_moe_mode.currentIndexChanged.connect(self._on_moe_mode_changed)
        form_moe.addRow(self.lbl_moe_mode, self.combo_moe_mode)
        self._moe_only_fields: list[QWidget] = [self.combo_moe_mode]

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

        self.lbl_moe_cache = QLabel()
        self.spin_moe_cache = QSpinBox()
        self.spin_moe_cache.setRange(0, _MAX_MOE_CACHE_MIB)
        self.spin_moe_cache.setSingleStep(64)
        self.spin_moe_cache.setSuffix(" MiB")
        self.spin_moe_cache.setValue(0)
        self.spin_moe_cache.valueChanged.connect(self.recompute_plan)
        form_moe.addRow(self.lbl_moe_cache, self.spin_moe_cache)
        # Hint on its own row so the TOTAL / minimum reads on one line
        self.lbl_moe_cache_hint = QLabel()
        self.lbl_moe_cache_hint.setObjectName("mutedLabel")
        self.lbl_moe_cache_hint.setWordWrap(True)
        form_moe.addRow("", self.lbl_moe_cache_hint)
        self._moe_only_fields.extend([
            self.lbl_lme_mode,
            self.lbl_lme_hint,
            self.combo_heatmap,
            self.lbl_heatmap_dir,
            self.combo_seed,
            self.spin_ncmoe,
            self.spin_moe_cache,
            self.lbl_moe_cache_hint,
        ])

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

        self.lbl_threads = QLabel()
        self.spin_threads = QSpinBox()
        self.spin_threads.setRange(0, 256)
        self.spin_threads.setValue(0)
        self.spin_threads.valueChanged.connect(self.recompute_plan)
        form_moe.addRow(self.lbl_threads, self.spin_threads)
        self.lbl_lazy_mode = QLabel()
        self.combo_lazy_mode = QComboBox()
        self.combo_lazy_mode.addItem("Default", "")
        self.combo_lazy_mode.addItem("off", "off")
        self.combo_lazy_mode.addItem("on", "on")
        self.combo_lazy_mode.currentIndexChanged.connect(self.recompute_plan)
        form_moe.addRow(self.lbl_lazy_mode, self.combo_lazy_mode)

        lay_moe.addLayout(form_moe)
        left_lay.addWidget(card_moe)

        # Card 4: Speculative (MTP / DFlash2), KV Cache & Server Endpoint
        card_mtp, lay_mtp, self.lbl_card_mtp = _make_card("MTP")
        self.row_mtp_top = QWidget()
        mtp_top = QHBoxLayout(self.row_mtp_top)
        mtp_top.setContentsMargins(0, 0, 0, 0)
        self.chk_mtp = QCheckBox()
        self.chk_mtp.toggled.connect(self._on_mtp_toggled)
        self.chk_mtp_adaptive = QCheckBox()
        self.chk_mtp_adaptive.setChecked(True)
        self.chk_mtp_adaptive.toggled.connect(self.recompute_plan)
        mtp_top.addWidget(self.chk_mtp)
        mtp_top.addWidget(self.chk_mtp_adaptive)
        mtp_top.addStretch(1)
        lay_mtp.addWidget(self.row_mtp_top)

        self.row_dflash2_top = QWidget()
        df_top = QHBoxLayout(self.row_dflash2_top)
        df_top.setContentsMargins(0, 0, 0, 0)
        self.chk_dflash2 = QCheckBox()
        self.chk_dflash2.toggled.connect(self._on_dflash2_toggled)
        df_top.addWidget(self.chk_dflash2)
        df_top.addStretch(1)
        self.row_dflash2_top.setVisible(False)
        lay_mtp.addWidget(self.row_dflash2_top)

        form_mtp = QFormLayout()
        form_mtp.setHorizontalSpacing(12)
        form_mtp.setVerticalSpacing(7)

        self.lbl_dflash2_path = QLabel()
        df_row = QHBoxLayout()
        self.edit_dflash2_path = QLineEdit()
        self.edit_dflash2_path.textChanged.connect(self.recompute_plan)
        self.btn_browse_dflash2 = QPushButton()
        self.btn_browse_dflash2.clicked.connect(self._browse_dflash2)
        df_row.addWidget(self.edit_dflash2_path, 1)
        df_row.addWidget(self.btn_browse_dflash2)
        self._row_dflash2_path_w = QWidget()
        self._row_dflash2_path_w.setLayout(df_row)
        df_row.setContentsMargins(0, 0, 0, 0)
        form_mtp.addRow(self.lbl_dflash2_path, self._row_dflash2_path_w)

        self.lbl_dflash2_n_max = QLabel()
        dfn_row = QHBoxLayout()
        dfn_row.setContentsMargins(0, 0, 0, 0)
        dfn_row.setSpacing(8)
        self.combo_dflash2_n_max = QComboBox()
        self.combo_dflash2_n_max.addItem("Default", 0)
        for v in _DFLASH2_N_MAX_PRESETS:
            self.combo_dflash2_n_max.addItem(str(v), v)
        self.combo_dflash2_n_max.addItem("Custom", -1)
        self.combo_dflash2_n_max.currentIndexChanged.connect(self._on_dflash2_n_max_changed)
        self.spin_dflash2_n_max = QSpinBox()
        self.spin_dflash2_n_max.setRange(1, 15)
        self.spin_dflash2_n_max.setValue(15)
        self.spin_dflash2_n_max.setVisible(False)
        self.spin_dflash2_n_max.valueChanged.connect(self.recompute_plan)
        dfn_row.addWidget(self.combo_dflash2_n_max, 1)
        dfn_row.addWidget(self.spin_dflash2_n_max, 1)
        self._row_dflash2_n_max_w = QWidget()
        self._row_dflash2_n_max_w.setLayout(dfn_row)
        form_mtp.addRow(self.lbl_dflash2_n_max, self._row_dflash2_n_max_w)

        self.lbl_mtp_path = QLabel()
        mtp_row = QHBoxLayout()
        mtp_row.setContentsMargins(0, 0, 0, 0)
        self.edit_mtp_path = QLineEdit()
        self.edit_mtp_path.textChanged.connect(self.recompute_plan)
        self.btn_browse_mtp = QPushButton()
        self.btn_browse_mtp.clicked.connect(self._browse_mtp)
        mtp_row.addWidget(self.edit_mtp_path, 1)
        mtp_row.addWidget(self.btn_browse_mtp)
        self._row_mtp_path_w = QWidget()
        self._row_mtp_path_w.setLayout(mtp_row)
        form_mtp.addRow(self.lbl_mtp_path, self._row_mtp_path_w)
        self._form_mtp = form_mtp

        self.lbl_mtp_vocab = QLabel()
        vocab_row = QHBoxLayout()
        vocab_row.setSpacing(8)
        self.combo_mtp_vocab = QComboBox()
        self.combo_mtp_vocab.addItem("No limit", 0)
        for v in _MTP_VOCAB_PRESETS:
            self.combo_mtp_vocab.addItem(str(v), v)
        self.combo_mtp_vocab.addItem("Custom", -1)
        self.combo_mtp_vocab.currentIndexChanged.connect(self._on_mtp_vocab_changed)
        self.spin_mtp_vocab = QSpinBox()
        self.spin_mtp_vocab.setRange(1, _MAX_MTP_VOCAB)
        self.spin_mtp_vocab.setSingleStep(1024)
        self.spin_mtp_vocab.setValue(16384)
        self.spin_mtp_vocab.setVisible(False)
        self.spin_mtp_vocab.valueChanged.connect(self.recompute_plan)
        vocab_row.addWidget(self.combo_mtp_vocab, 1)
        vocab_row.addWidget(self.spin_mtp_vocab, 1)
        form_mtp.addRow(self.lbl_mtp_vocab, vocab_row)

        self.row_mtp_vocab_opts = QWidget()
        vopt = QHBoxLayout(self.row_mtp_vocab_opts)
        vopt.setContentsMargins(0, 0, 0, 0)
        vopt.setSpacing(16)
        self.chk_mtp_vocab_balanced = QCheckBox()
        self.chk_mtp_vocab_balanced.setChecked(True)
        self.chk_mtp_vocab_balanced.toggled.connect(self.recompute_plan)
        self.chk_mtp_vocab_fallback = QCheckBox()
        self.chk_mtp_vocab_fallback.setChecked(True)
        self.chk_mtp_vocab_fallback.toggled.connect(self.recompute_plan)
        vopt.addWidget(self.chk_mtp_vocab_balanced)
        vopt.addWidget(self.chk_mtp_vocab_fallback)
        vopt.addStretch(1)
        form_mtp.addRow("", self.row_mtp_vocab_opts)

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

        self.lbl_kv_window = QLabel()
        kvw_row = QHBoxLayout()
        kvw_row.setSpacing(8)
        self.combo_kv_window = QComboBox()
        self.combo_kv_window.addItem("Off", "")
        self.combo_kv_window.addItem("Auto", "auto")
        for v in _KV_WINDOW_PRESETS:
            self.combo_kv_window.addItem(v, v)
        self.combo_kv_window.addItem("Custom", _CUSTOM)
        self.combo_kv_window.currentIndexChanged.connect(self._on_kv_window_changed)
        self.spin_kv_window = QSpinBox()
        self.spin_kv_window.setRange(1, _MAX_KV_WINDOW)
        self.spin_kv_window.setSingleStep(4096)
        self.spin_kv_window.setValue(16384)
        self.spin_kv_window.setVisible(False)
        self.spin_kv_window.valueChanged.connect(self.recompute_plan)
        kvw_row.addWidget(self.combo_kv_window, 1)
        kvw_row.addWidget(self.spin_kv_window, 1)
        form_mtp.addRow(self.lbl_kv_window, kvw_row)

        self.lbl_kv_window_hint = QLabel("")
        self.lbl_kv_window_hint.setObjectName("warningLabel")
        self.lbl_kv_window_hint.setWordWrap(True)
        form_mtp.addRow("", self.lbl_kv_window_hint)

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

        # Card 5: Advanced env overrides (extra_env), collapsed by default
        card_env = QFrame()
        card_env.setProperty("card", "true")
        env_lay = QVBoxLayout(card_env)
        env_lay.setContentsMargins(14, 10, 14, 10)
        env_lay.setSpacing(8)
        env_hdr = QHBoxLayout()
        env_hdr.setSpacing(8)
        self.btn_env_toggle = QPushButton()
        self.btn_env_toggle.setProperty("variant", "disclosure")
        self.btn_env_toggle.setCheckable(True)
        self.btn_env_toggle.setChecked(False)
        self.btn_env_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_env_toggle.toggled.connect(self._set_env_expanded)
        self.lbl_env_count = QLabel()
        self.lbl_env_count.setObjectName("mutedLabel")
        env_hdr.addWidget(self.btn_env_toggle, 1)
        env_hdr.addWidget(self.lbl_env_count)
        env_lay.addLayout(env_hdr)

        self.env_body = QWidget()
        env_body_lay = QVBoxLayout(self.env_body)
        env_body_lay.setContentsMargins(0, 0, 0, 2)
        env_body_lay.setSpacing(8)
        self.lbl_env_desc = QLabel()
        self.lbl_env_desc.setObjectName("mutedLabel")
        self.lbl_env_desc.setWordWrap(True)
        env_body_lay.addWidget(self.lbl_env_desc)

        self.env_rows_container = QWidget()
        self.env_rows_layout = QVBoxLayout(self.env_rows_container)
        self.env_rows_layout.setContentsMargins(0, 0, 0, 0)
        self.env_rows_layout.setSpacing(6)
        env_body_lay.addWidget(self.env_rows_container)

        self.lbl_env_error = QLabel("")
        self.lbl_env_error.setObjectName("errorLabel")
        self.lbl_env_error.setWordWrap(True)
        self.lbl_env_error.setVisible(False)
        env_body_lay.addWidget(self.lbl_env_error)

        env_add_row = QHBoxLayout()
        self.btn_env_add = QPushButton()
        self.btn_env_add.clicked.connect(self._on_env_add_clicked)
        env_add_row.addWidget(self.btn_env_add)
        env_add_row.addStretch(1)
        env_body_lay.addLayout(env_add_row)

        self.lbl_env_chips_merged = QLabel()
        self.lbl_env_chips_merged.setObjectName("mutedLabel")
        env_body_lay.addWidget(self.lbl_env_chips_merged)
        chips_merged = QWidget()
        flow_merged = _FlowLayout(chips_merged, 6, 6)
        for key, val in _ENV_CHIPS_MERGED:
            flow_merged.addWidget(self._make_env_chip(key, val, ""))
        env_body_lay.addWidget(chips_merged)

        self.lbl_env_chips_pr = QLabel()
        self.lbl_env_chips_pr.setObjectName("mutedLabel")
        env_body_lay.addWidget(self.lbl_env_chips_pr)
        chips_pr = QWidget()
        flow_pr = _FlowLayout(chips_pr, 6, 6)
        for key, val, pr in _ENV_CHIPS_PR:
            flow_pr.addWidget(self._make_env_chip(key, val, pr))
        env_body_lay.addWidget(chips_pr)

        self.env_body.setVisible(False)
        env_lay.addWidget(self.env_body)
        left_lay.addWidget(card_env)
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
        self.verdict_banner = BudgetVerdictBanner()
        lay_budget.insertWidget(1, self.verdict_banner)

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
        self._sync_dflash2_enabled()
        self._sync_mmproj_host_row()
        self._sync_mtp_vocab_ui()
        self._sync_dflash2_n_max_ui()
        self._sync_kv_window_ui()
        self._sync_model_specific_sections()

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
                chk.setToolTip(self._i18n.tr("editor.tip.gpu_check"))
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
        model_switched = (
            not self._suppress_update
            and bool(self._current_model_path)
            and cur_data != self._current_model_path
        )
        self._current_model_path = cur_data

        if m is None:
            if cur_data:
                self._pending_model_path = cur_data
            self.model_meta_lbl.setText(cur_data)
            if model_switched:
                self._reset_model_attachments(None)
            self.chk_mmproj.setEnabled(bool(self._saved_mmproj_path))
            self.chk_auto_mtp.setEnabled(False)
            self.chk_auto_dflash2.setEnabled(False)
            self._sync_mmproj_host_row()
            self._sync_model_specific_sections()
            self.recompute_plan()
            return

        self._pending_model_path = ""
        if model_switched:
            self._reset_model_attachments(m)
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
            self.chk_mmproj_host.setChecked(False)
        self._sync_mmproj_host_row()
        self.chk_auto_mtp.setEnabled(bool(m.mtp_draft_path))
        if m.mtp_draft_path and self.chk_auto_mtp.isChecked() and not self._suppress_update:
            self.edit_mtp_path.setText(str(m.mtp_draft_path))
        has_df = bool(getattr(m, "dflash2_draft_path", None))
        self.chk_auto_dflash2.setEnabled(has_df)
        if has_df and self.chk_auto_dflash2.isChecked() and not self._suppress_update:
            self.edit_dflash2_path.setText(str(m.dflash2_draft_path))
        self._sync_model_specific_sections()
        self._sync_ctx_and_kvu_hints()
        self.recompute_plan()

    def _reset_model_attachments(self, new_model: ModelEntry | None) -> None:
        """Clear previous model's attachments & incompatible MoE settings on real model switch."""
        prev_sup = self._suppress_update
        self._suppress_update = True
        try:
            self._saved_mmproj_path = ""
            self._attach_warnings = []

            self.chk_mmproj.setChecked(False)
            self.chk_mmproj_host.setChecked(False)

            self.chk_dflash2.setChecked(False)
            self.edit_dflash2_path.setText("")
            self._set_dflash2_n_max_value(0)
            self.chk_auto_dflash2.setChecked(False)

            self.chk_mtp.setChecked(False)
            self.edit_mtp_path.setText("")
            self._set_mtp_vocab_value(0)
            self.chk_auto_mtp.setChecked(False)

            if new_model is not None:
                if new_model.mmproj_path:
                    mm_ok, _ = validate_mmproj_path_if_present(str(new_model.mmproj_path))
                    if mm_ok:
                        self.chk_mmproj.setChecked(True)
                df_p = getattr(new_model, "dflash2_draft_path", None)
                if df_p:
                    df_ok, _ = validate_dflash2_draft_path(str(df_p))
                    if df_ok:
                        self.chk_auto_dflash2.setChecked(True)
                        self.edit_dflash2_path.setText(str(df_p))
                        self.chk_dflash2.setChecked(True)
                elif new_model.mtp_draft_path:
                    self.chk_auto_mtp.setChecked(True)
                    self.edit_mtp_path.setText(str(new_model.mtp_draft_path))
                    self.chk_mtp.setChecked(True)

                if new_model.info is not None:
                    if not new_model.info.is_moe:
                        idx_none = self.combo_moe_mode.findData("none")
                        if idx_none >= 0:
                            self.combo_moe_mode.setCurrentIndex(idx_none)
                        idx_lme_off = self.combo_lme_mode.findData("off")
                        if idx_lme_off >= 0:
                            self.combo_lme_mode.setCurrentIndex(idx_lme_off)
                        idx_hm_off = self.combo_heatmap.findData("off")
                        if idx_hm_off >= 0:
                            self.combo_heatmap.setCurrentIndex(idx_hm_off)
                        self.edit_heatmap_dir.setText("")
                        self.spin_moe_cache.setValue(0)
                    elif str(self.combo_moe_mode.currentData() or "") == "none":
                        idx_auto = self.combo_moe_mode.findData("auto")
                        if idx_auto >= 0:
                            self.combo_moe_mode.setCurrentIndex(idx_auto)
                        idx_lme_auto = self.combo_lme_mode.findData("auto")
                        if idx_lme_auto >= 0:
                            self.combo_lme_mode.setCurrentIndex(idx_lme_auto)
                        idx_hm_on = self.combo_heatmap.findData("on")
                        if idx_hm_on >= 0:
                            self.combo_heatmap.setCurrentIndex(idx_hm_on)
        finally:
            self._suppress_update = prev_sup
        self._sync_moe_enabled()
        self._sync_mtp_enabled()
        self._sync_dflash2_enabled()
        self._sync_mmproj_host_row()

    def _revoke_stale_multislot_latency_overrides(self) -> bool:
        """Remove Oracle-managed multi-slot latency trio when slots drops to <= 1."""
        if not self._oracle_managed_ctxcp_zero and not self._oracle_managed_env_values:
            return False
        changed = False
        if self._oracle_managed_ctxcp_zero:
            new_args = _strip_ctxcp_zero(self._extra_args)
            if new_args != self._extra_args:
                self._extra_args = new_args
                changed = True
            self._oracle_managed_ctxcp_zero = False

        if self._oracle_managed_env_values:
            rows_to_remove: list[_EnvRow] = []
            for row in self._env_rows:
                k_up = row.key_edit.text().strip().upper()
                managed_val = self._oracle_managed_env_values.get(k_up)
                if managed_val is not None and row.val_edit.text().strip() == managed_val:
                    rows_to_remove.append(row)
            if rows_to_remove:
                prev_sup = self._suppress_update
                self._suppress_update = True
                try:
                    for row in rows_to_remove:
                        if row in self._env_rows:
                            self._env_rows.remove(row)
                            self.env_rows_layout.removeWidget(row.widget)
                            row.widget.setParent(None)
                            row.widget.deleteLater()
                finally:
                    self._suppress_update = prev_sup
                changed = True
            self._oracle_managed_env_values.clear()

        filtered_decisions = [
            d for d in self._oracle_decisions
            if "LLAMA_SERVER_PREFILL_SRTF" not in str(d.get("flag") or "")
            and "LLAMA_SERVER_PREFILL_DUTY" not in str(d.get("flag") or "")
        ]
        if len(filtered_decisions) != len(self._oracle_decisions):
            self._oracle_decisions = filtered_decisions
            changed = True

        if changed:
            self._refresh_env_status()
        return changed

    def _on_ctx_or_np_changed(self) -> None:
        if not self._suppress_update and int(self.spin_np.value()) <= 1:
            self._revoke_stale_multislot_latency_overrides()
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
        elif not checked:
            cur_path = self.edit_mtp_path.text().strip()
            sibling = str(m.mtp_draft_path).strip() if (m and m.mtp_draft_path) else ""
            if not cur_path or (sibling and cur_path == sibling):
                self._suppress_update = True
                self.chk_mtp.setChecked(False)
                self._suppress_update = False
                self._sync_mtp_enabled()
        self.recompute_plan()

    def _on_auto_dflash2_toggled(self, checked: bool) -> None:
        if self._suppress_update:
            return
        m = self.selected_model()
        if checked and m and getattr(m, "dflash2_draft_path", None):
            self.edit_dflash2_path.setText(str(m.dflash2_draft_path))
            self.chk_dflash2.setChecked(True)
        self.recompute_plan()

    def _on_moe_mode_changed(self) -> None:
        self._sync_moe_enabled()
        self.recompute_plan()

    def _on_lme_mode_changed(self) -> None:
        self._sync_moe_enabled()
        self.recompute_plan()

    def _on_mtp_toggled(self) -> None:
        if not self._suppress_update and self.chk_mtp.isChecked() and self.chk_dflash2.isChecked():
            self._suppress_update = True
            self.chk_dflash2.setChecked(False)
            self._suppress_update = False
            self._sync_dflash2_enabled()
        self._sync_mtp_enabled()
        self.recompute_plan()

    def _on_dflash2_toggled(self) -> None:
        if not self._suppress_update and self.chk_dflash2.isChecked() and self.chk_mtp.isChecked():
            self._suppress_update = True
            self.chk_mtp.setChecked(False)
            self._suppress_update = False
            self._sync_mtp_enabled()
        self._sync_dflash2_enabled()
        self._sync_model_specific_sections()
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
        self.combo_mtp_vocab.setEnabled(on)
        self.spin_mtp_vocab.setEnabled(on)
        self.chk_mtp_vocab_balanced.setEnabled(on)
        self.chk_mtp_vocab_fallback.setEnabled(on)

    def _sync_dflash2_enabled(self) -> None:
        on = self.chk_dflash2.isChecked()
        self.edit_dflash2_path.setEnabled(on)
        self.btn_browse_dflash2.setEnabled(on)
        self.combo_dflash2_n_max.setEnabled(on)
        self.spin_dflash2_n_max.setEnabled(on)

    def _dflash2_n_max_value(self) -> int:
        data = self.combo_dflash2_n_max.currentData()
        if data == -1:
            return int(self.spin_dflash2_n_max.value())
        try:
            return max(0, min(15, int(data or 0)))
        except (TypeError, ValueError):
            return 0

    def _set_dflash2_n_max_value(self, value: int) -> None:
        value = max(0, min(15, int(value or 0)))
        idx = self.combo_dflash2_n_max.findData(value) if (value == 0 or value in _DFLASH2_N_MAX_PRESETS) else -1
        if idx < 0:
            idx = self.combo_dflash2_n_max.findData(-1)
            self.spin_dflash2_n_max.setValue(max(1, value))
        self.combo_dflash2_n_max.setCurrentIndex(idx)
        self._sync_dflash2_n_max_ui()

    def _sync_dflash2_n_max_ui(self) -> None:
        self.spin_dflash2_n_max.setVisible(self.combo_dflash2_n_max.currentData() == -1)

    def _on_dflash2_n_max_changed(self) -> None:
        self._sync_dflash2_n_max_ui()
        self.recompute_plan()

    def _sync_model_specific_sections(self) -> None:
        t = self._i18n.tr
        m = self.selected_model()
        is_dense = bool(m is not None and m.info is not None and not m.info.is_moe)
        show_moe = not is_dense
        for w in self._moe_only_fields:
            self._form_moe.setRowVisible(w, show_moe)
        self.lbl_card_moe.setText(t("run.card.moe" if show_moe else "editor.card.batch"))
        for pid in ("dual_gpu_moe", "single_gpu_spill"):
            if pid in self.preset_buttons:
                self.preset_buttons[pid].setVisible(show_moe)

        is_df_arch = _is_dflash2_model(m)
        has_df_model = bool(m is not None and getattr(m, "dflash2_draft_path", None))
        has_mtp_model = bool(
            m is not None and (m.mtp_draft_path or (m.info is not None and m.info.nextn_predict_layers > 0))
        )
        show_df = (
            is_df_arch
            or has_df_model
            or self.chk_dflash2.isChecked()
            or bool(self.edit_dflash2_path.text().strip())
        )
        show_mtp = (not show_df) or has_mtp_model or self.chk_mtp.isChecked()

        self.chk_auto_dflash2.setVisible(has_df_model)
        self.chk_auto_mtp.setVisible(show_mtp)
        self.row_dflash2_top.setVisible(show_df)
        self._form_mtp.setRowVisible(self._row_dflash2_path_w, show_df)
        self._form_mtp.setRowVisible(self._row_dflash2_n_max_w, show_df)
        self.row_mtp_top.setVisible(show_mtp)
        self._form_mtp.setRowVisible(self._row_mtp_path_w, show_mtp)
        self._form_mtp.setRowVisible(self.lbl_mtp_vocab, show_mtp)
        self._form_mtp.setRowVisible(self.row_mtp_vocab_opts, show_mtp and self._mtp_vocab_value() > 0)
        if show_df and not show_mtp:
            self.lbl_card_mtp.setText(t("run.card.dflash2_kv"))
        elif show_df and show_mtp:
            self.lbl_card_mtp.setText(t("run.card.spec_kv"))
        else:
            self.lbl_card_mtp.setText(t("run.card.mtp"))

    def _on_mmproj_toggled(self) -> None:
        self._sync_mmproj_host_row()
        self.recompute_plan()

    def _sync_mmproj_host_row(self) -> None:
        # Only meaningful when the model ships a vision projector; enabled once Vision is checked.
        has_mm = self.chk_mmproj.isEnabled()
        self.row_mmproj_host.setVisible(has_mm)
        self.chk_mmproj_host.setEnabled(has_mm and self.chk_mmproj.isChecked())

    # ---- MTP draft vocabulary ----
    def _mtp_vocab_value(self) -> int:
        data = self.combo_mtp_vocab.currentData()
        if data == -1:
            return int(self.spin_mtp_vocab.value())
        try:
            return max(0, int(data or 0))
        except (TypeError, ValueError):
            return 0

    def _set_mtp_vocab_value(self, value: int) -> None:
        value = max(0, min(_MAX_MTP_VOCAB, int(value or 0)))
        idx = self.combo_mtp_vocab.findData(value) if (value == 0 or value in _MTP_VOCAB_PRESETS) else -1
        if idx < 0:
            idx = self.combo_mtp_vocab.findData(-1)
            self.spin_mtp_vocab.setValue(max(1, value))
        self.combo_mtp_vocab.setCurrentIndex(idx)
        self._sync_mtp_vocab_ui()

    def _sync_mtp_vocab_ui(self) -> None:
        custom = self.combo_mtp_vocab.currentData() == -1
        self.spin_mtp_vocab.setVisible(custom)
        show_mtp = not self.row_mtp_top.isHidden()
        self._form_mtp.setRowVisible(self.row_mtp_vocab_opts, show_mtp and self._mtp_vocab_value() > 0)

    def _on_mtp_vocab_changed(self) -> None:
        self._sync_mtp_vocab_ui()
        self.recompute_plan()

    # ---- KV sliding window ----
    def _kv_window_value(self) -> str:
        data = str(self.combo_kv_window.currentData() or "")
        if data == _CUSTOM:
            return str(int(self.spin_kv_window.value()))
        return data

    def _set_kv_window_value(self, value: str) -> None:
        raw = str(value or "").strip().lower()
        idx = self.combo_kv_window.findData(raw) if raw in ("", "auto", *_KV_WINDOW_PRESETS) else -1
        if idx < 0:
            idx = self.combo_kv_window.findData(_CUSTOM)
            try:
                n = int(raw)
            except ValueError:
                n = 0
            if 0 < n <= _MAX_KV_WINDOW:
                self.spin_kv_window.setValue(n)
            else:
                idx = self.combo_kv_window.findData("")
        self.combo_kv_window.setCurrentIndex(idx)
        self._sync_kv_window_ui()

    def _sync_kv_window_ui(self) -> None:
        self.spin_kv_window.setVisible(self.combo_kv_window.currentData() == _CUSTOM)

    def _on_kv_window_changed(self) -> None:
        self._sync_kv_window_ui()
        self.recompute_plan()

    # ---- Advanced env overrides (extra_env) ----
    def _make_env_chip(self, key: str, val: str, pr: str) -> QPushButton:
        text = f"{key}={val}" + (f" · #{pr}" if pr else "")
        btn = QPushButton(text)
        btn.setProperty("variant", "chip")
        btn.setProperty("active", "false")
        if pr:
            btn.setProperty("tone", "pr")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda _=False, k=key, v=val: self._on_env_chip_clicked(k, v))
        self._env_chip_buttons.append((btn, key, val, pr))
        return btn

    def _set_env_expanded(self, expanded: bool) -> None:
        self.env_body.setVisible(bool(expanded))
        arrow = "▼" if expanded else "►"
        self.btn_env_toggle.setText(f"{arrow} {self._i18n.tr('editor.env.title')}")

    def _add_env_row(self, key: str = "", val: str = "", *, focus: bool = False) -> _EnvRow:
        t = self._i18n.tr
        row_w = QWidget()
        h = QHBoxLayout(row_w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        key_edit = QLineEdit(key)
        key_edit.setProperty("mono", "true")
        key_edit.setPlaceholderText(t("editor.env.key_ph"))
        key_edit.setMinimumHeight(26)
        eq = QLabel("=")
        eq.setObjectName("mutedLabel")
        val_edit = QLineEdit(val)
        val_edit.setProperty("mono", "true")
        val_edit.setPlaceholderText(t("editor.env.val_ph"))
        val_edit.setMinimumHeight(26)
        btn_rm = QPushButton("✕")
        btn_rm.setProperty("variant", "ghost")
        btn_rm.setFixedWidth(30)
        btn_rm.setToolTip(t("editor.env.remove_tip"))
        h.addWidget(key_edit, 3)
        h.addWidget(eq)
        h.addWidget(val_edit, 2)
        h.addWidget(btn_rm)
        row = _EnvRow(row_w, key_edit, val_edit, btn_rm)
        key_edit.textChanged.connect(self._on_env_changed)
        val_edit.textChanged.connect(self._on_env_changed)
        btn_rm.clicked.connect(lambda _=False, r=row: self._remove_env_row(r))
        self._env_rows.append(row)
        self.env_rows_layout.addWidget(row_w)
        if focus:
            (val_edit if key else key_edit).setFocus()
        self._on_env_changed()
        return row

    def _remove_env_row(self, row: _EnvRow) -> None:
        if row not in self._env_rows:
            return
        self._env_rows.remove(row)
        self.env_rows_layout.removeWidget(row.widget)
        row.widget.setParent(None)
        row.widget.deleteLater()
        self._on_env_changed()

    def _clear_env_rows(self) -> None:
        for row in list(self._env_rows):
            self.env_rows_layout.removeWidget(row.widget)
            row.widget.setParent(None)
            row.widget.deleteLater()
        self._env_rows.clear()

    def _set_env_rows(self, env: dict[str, str]) -> None:
        prev = self._suppress_update
        self._suppress_update = True
        try:
            self._clear_env_rows()
            for k, v in (env or {}).items():
                self._add_env_row(str(k), "" if v is None else str(v))
        finally:
            self._suppress_update = prev
        self._refresh_env_status()

    def _collect_extra_env(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for row in self._env_rows:
            key = row.key_edit.text().strip()
            if not key or not _ENV_KEY_RE.fullmatch(key):
                continue
            val = row.val_edit.text().strip()
            if "\x00" in val:
                continue
            norm = _env_key_norm(key)
            for existing in list(out.keys()):
                if existing != key and _env_key_norm(existing) == norm:
                    out.pop(existing, None)
            out[key] = val
        return out

    def _refresh_env_status(self) -> None:
        t = self._i18n.tr
        blocking: list[str] = []
        notices: list[str] = []
        seen: dict[str, int] = {}
        for i, row in enumerate(self._env_rows, start=1):
            key = row.key_edit.text().strip()
            val = row.val_edit.text()
            bad_key = bool(key) and not _ENV_KEY_RE.fullmatch(key)
            bad_val = "\x00" in val
            if bad_key:
                blocking.append(t("editor.env.err_key", row=i))
            if bad_val:
                blocking.append(t("editor.env.err_nul", row=i))
            if key and not bad_key:
                norm = _env_key_norm(key)
                if norm in seen:
                    notices.append(t("editor.env.err_dup", row=seen[norm]))
                seen[norm] = i
            for edit, invalid in ((row.key_edit, bad_key), (row.val_edit, bad_val)):
                want = "true" if invalid else "false"
                if edit.property("invalid") != want:
                    edit.setProperty("invalid", want)
                    _repolish(edit)
        self._env_blocking_errors = blocking
        msgs = blocking + notices
        self.lbl_env_error.setObjectName("errorLabel" if blocking else "warningLabel")
        _repolish(self.lbl_env_error)
        self.lbl_env_error.setText("\n".join(msgs))
        self.lbl_env_error.setVisible(bool(msgs))

        env = self._collect_extra_env()
        n_set = len(env)
        if n_set > 0:
            self.lbl_env_count.setObjectName("")
            self.lbl_env_count.setProperty("pill", "info")
            self.lbl_env_count.setText(t("editor.env.count", n=n_set))
        else:
            self.lbl_env_count.setObjectName("mutedLabel")
            self.lbl_env_count.setProperty("pill", "")
            self.lbl_env_count.setText(t("editor.env.none"))
        _repolish(self.lbl_env_count)
        present = {_env_key_norm(k) for k in env}
        for btn, key, _val, _pr in self._env_chip_buttons:
            want = "true" if _env_key_norm(key) in present else "false"
            if btn.property("active") != want:
                btn.setProperty("active", want)
                _repolish(btn)

    def _on_env_changed(self) -> None:
        self._refresh_env_status()
        self.recompute_plan()

    def _on_env_add_clicked(self) -> None:
        if not self.btn_env_toggle.isChecked():
            self.btn_env_toggle.setChecked(True)
        row = self._add_env_row(focus=True)
        QTimer.singleShot(0, lambda: self._left_scroll.ensureWidgetVisible(row.widget))

    def _on_env_chip_clicked(self, key: str, val: str) -> _EnvRow:
        if not self.btn_env_toggle.isChecked():
            self.btn_env_toggle.setChecked(True)
        norm = _env_key_norm(key)
        target: _EnvRow | None = None
        for row in self._env_rows:
            if _env_key_norm(row.key_edit.text().strip()) == norm:
                target = row
                row.val_edit.setFocus()
                row.val_edit.selectAll()
                break
        if target is None:
            for row in self._env_rows:
                if not row.key_edit.text().strip() and not row.val_edit.text().strip():
                    row.key_edit.setText(key)
                    row.val_edit.setText(val)
                    target = row
                    break
        if target is None:
            target = self._add_env_row(key, val, focus=True)
        row_widget = target.widget
        QTimer.singleShot(0, lambda: self._left_scroll.ensureWidgetVisible(row_widget))
        return target

    def _browse_heatmap_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, self._i18n.tr("run.moe.heatmap_dir"))
        if d:
            self.edit_heatmap_dir.setText(d)

    def _browse_mtp(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, self._i18n.tr("run.mtp.path"), "", "GGUF (*.gguf);;All (*.*)")
        if f:
            self.edit_mtp_path.setText(f)

    def _browse_dflash2(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, self._i18n.tr("run.dflash2.path"), "", "GGUF (*.gguf);;All (*.*)")
        if f:
            self.edit_dflash2_path.setText(f)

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

    def _effective_mmproj_path(self, m: ModelEntry | None) -> str:
        if not self.chk_mmproj.isChecked():
            return ""
        if self._saved_mmproj_path:
            return self._saved_mmproj_path
        if m is not None and m.mmproj_path:
            return str(m.mmproj_path)
        return ""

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
        moe_cache = int(self.spin_moe_cache.value())
        effective_mmproj_path = self._effective_mmproj_path(m)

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
            moe_cache_mib=moe_cache if moe_cache > 0 else None,
            use_mtp=self.chk_mtp.isChecked(),
            mtp_adaptive=self.chk_mtp_adaptive.isChecked(),
            mtp_draft_path=self.edit_mtp_path.text().strip(),
            mtp_vocab_limit=self._mtp_vocab_value(),
            mtp_vocab_balanced=self.chk_mtp_vocab_balanced.isChecked(),
            mtp_vocab_fallback=self.chk_mtp_vocab_fallback.isChecked(),
            use_dflash2=self.chk_dflash2.isChecked(),
            dflash2_draft_path=self.edit_dflash2_path.text().strip(),
            dflash2_n_max=self._dflash2_n_max_value(),
            use_mmproj=bool(effective_mmproj_path),
            mmproj_path=effective_mmproj_path,
            mmproj_host_weights=self.chk_mmproj_host.isChecked(),
            context_size=int(self.spin_ctx.value()),
            kv_quant=str(self.combo_kv.currentData() or "k8v4"),  # type: ignore[arg-type]
            flash_attn=True,
            batch_size=int(self.spin_batch.value()),
            ubatch_size=int(self.spin_ubatch.value()),
            threads=int(self.spin_threads.value()),
            lazy_mode=str(self.combo_lazy_mode.currentData() or ""),  # type: ignore[arg-type]
            oracle_goal=str(self._oracle_goal or "balanced"),  # type: ignore[arg-type]
            n_parallel=int(self.spin_np.value()),
            kv_unified=bool(self.chk_kv_unified.isChecked() and int(self.spin_np.value()) > 1),
            kv_attendance_pool=bool(self.chk_kv_pool.isChecked()),
            kv_window=self._kv_window_value(),
            host=self.edit_host.text().strip() or "127.0.0.1",
            port=int(self.spin_port.value()),
            extra_args=list(self._extra_args),
            extra_env=self._collect_extra_env(),
        )

    def export_config(self) -> dict[str, Any]:
        m = self.selected_model()
        cur_data = str(self.combo_model.currentData() or "")
        effective_model_path = (
            str(m.primary_path) if m is not None else (cur_data or self._pending_model_path)
        )
        effective_mmproj_path = self._effective_mmproj_path(m)
        moe_cache = int(self.spin_moe_cache.value())
        managed_keys_export: list[str] = []
        if self._oracle_managed_ctxcp_zero:
            managed_keys_export.append("-ctxcp")
        for key_up in ("LLAMA_SERVER_PREFILL_DUTY", "LLAMA_SERVER_PREFILL_SRTF"):
            if key_up in self._oracle_managed_env_values:
                managed_keys_export.append(key_up)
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
            "moe_cache_mib": moe_cache if moe_cache > 0 else None,
            "batch_size": int(self.spin_batch.value()),
            "ubatch_size": int(self.spin_ubatch.value()),
            "threads": int(self.spin_threads.value()),
            "lazy_mode": str(self.combo_lazy_mode.currentData() or ""),
            "oracle_goal": str(self._oracle_goal or "balanced"),
            "oracle_managed_multislot_keys": managed_keys_export,
            "use_mtp": bool(self.chk_mtp.isChecked()),
            "mtp_adaptive": bool(self.chk_mtp_adaptive.isChecked()),
            "mtp_draft_path": self.edit_mtp_path.text().strip(),
            "mtp_vocab_limit": self._mtp_vocab_value(),
            "mtp_vocab_balanced": bool(self.chk_mtp_vocab_balanced.isChecked()),
            "mtp_vocab_fallback": bool(self.chk_mtp_vocab_fallback.isChecked()),
            "use_dflash2": bool(self.chk_dflash2.isChecked()),
            "dflash2_draft_path": self.edit_dflash2_path.text().strip(),
            "dflash2_n_max": self._dflash2_n_max_value(),
            "auto_dflash2": bool(self.chk_auto_dflash2.isChecked()),
            "use_mmproj": bool(effective_mmproj_path),
            "mmproj_path": effective_mmproj_path,
            "mmproj_host_weights": bool(self.chk_mmproj_host.isChecked()),
            "auto_mtp": bool(self.chk_auto_mtp.isChecked()),
            "context_size": int(self.spin_ctx.value()),
            "kv_quant": str(self.combo_kv.currentData() or "k8v4"),
            "flash_attn": True,
            "n_parallel": int(self.spin_np.value()),
            "kv_unified": bool(self.chk_kv_unified.isChecked() and int(self.spin_np.value()) > 1),
            "kv_attendance_pool": bool(self.chk_kv_pool.isChecked() and self.chk_kv_pool.isEnabled()),
            "kv_window": self._kv_window_value(),
            "host": self.edit_host.text().strip() or "127.0.0.1",
            "port": int(self.spin_port.value()),
            "extra_args": list(self._extra_args),
            "extra_env": self._collect_extra_env(),
        })

    def apply_config(
        self,
        cfg: dict[str, Any] | None,
        *,
        _managed_env_override: dict[str, str] | None = None,
        _managed_ctxcp_override: bool | None = None,
    ) -> None:
        if not isinstance(cfg, dict):
            return
        raw_norm = normalize_preset_config(cfg)
        self._suppress_update = True
        try:
            mp = raw_norm["model_path"]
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
                self._current_model_path = mp
            else:
                self._current_model_path = str(self.combo_model.currentData() or "")

            matched_model = self.selected_model()
            norm, attach_warnings = resolve_preset_attachments(raw_norm, matched_model)
            self._attach_warnings = list(attach_warnings)
            self._saved_mmproj_path = str(norm.get("mmproj_path") or "").strip()
            has_mm = bool(self._saved_mmproj_path or (matched_model and matched_model.mmproj_path))
            self.chk_mmproj.setEnabled(has_mm)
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
            _set_spin(self.spin_threads, "threads")
            _set_combo(self.combo_lazy_mode, "lazy_mode")
            self._oracle_goal = str(norm.get("oracle_goal") or "balanced")
            self._extra_args = list(norm.get("extra_args") or [])
            self.chk_mtp.setChecked(norm["use_mtp"])
            self.chk_mtp_adaptive.setChecked(norm["mtp_adaptive"])
            self.edit_mtp_path.setText(norm["mtp_draft_path"])
            self.chk_dflash2.setChecked(bool(norm.get("use_dflash2", False)))
            self.edit_dflash2_path.setText(str(norm.get("dflash2_draft_path") or ""))
            self._set_dflash2_n_max_value(int(norm.get("dflash2_n_max") or 0))
            self.chk_auto_dflash2.setChecked(bool(norm.get("auto_dflash2", False)))
            self.chk_mmproj.setChecked(norm["use_mmproj"])
            self.chk_mmproj_host.setChecked(bool(norm.get("mmproj_host_weights", False)))
            self._set_mtp_vocab_value(int(norm.get("mtp_vocab_limit") or 0))
            self.chk_mtp_vocab_balanced.setChecked(bool(norm.get("mtp_vocab_balanced", True)))
            self.chk_mtp_vocab_fallback.setChecked(bool(norm.get("mtp_vocab_fallback", True)))
            mcm = norm.get("moe_cache_mib")
            self.spin_moe_cache.setValue(int(mcm) if mcm is not None else 0)
            self._set_kv_window_value(str(norm.get("kv_window") or ""))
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
        norm_env = dict(norm.get("extra_env") or {})
        self._set_env_rows(norm_env)
        managed_keys_set = set(norm.get("oracle_managed_multislot_keys") or [])
        multi_slot = int(norm.get("n_parallel") or 1) >= 2
        if _managed_env_override is not None:
            self._oracle_managed_env_values = dict(_managed_env_override)
        else:
            env_up = {str(k).strip().upper(): str(v).strip() for k, v in norm_env.items()}
            managed_env: dict[str, str] = {}
            if multi_slot:
                for key_up, expected_val in _ORACLE_VALUE_MANAGED_ENV.items():
                    if key_up in managed_keys_set and env_up.get(key_up) == expected_val:
                        managed_env[key_up] = expected_val
            self._oracle_managed_env_values = managed_env
        if _managed_ctxcp_override is not None:
            self._oracle_managed_ctxcp_zero = bool(_managed_ctxcp_override)
        else:
            self._oracle_managed_ctxcp_zero = bool(
                multi_slot
                and "-ctxcp" in managed_keys_set
                and _args_has_ctxcp_zero(self._extra_args)
            )
        self._sync_moe_enabled()
        self._sync_mtp_enabled()
        self._sync_dflash2_enabled()
        self._sync_mmproj_host_row()
        self._sync_mtp_vocab_ui()
        self._sync_dflash2_n_max_ui()
        self._sync_kv_window_ui()
        self._sync_model_specific_sections()
        self._sync_ctx_and_kvu_hints()
        self.recompute_plan()

    def _active_excluded_count(self) -> int:
        if not self._oracle_excluded_indices:
            return 0
        return len(self._oracle_excluded_indices - set(self._selected_device_indices()))

    def _render_oracle_status(self) -> None:
        state = self._oracle_status_state
        if state is None:
            self.lbl_oracle_status.setVisible(False)
            return
        t = self._i18n.tr
        kind, payload = state
        if kind == "error_no_model":
            self.lbl_oracle_status.setObjectName("warningLabel")
            self.lbl_oracle_status.setText(t("editor.error.no_model"))
        elif kind == "unknown":
            self.lbl_oracle_status.setObjectName("warningLabel")
            self.lbl_oracle_status.setText(t("oracle.status.unknown", reason=str(payload.get("reason") or "UNKNOWN")))
        elif kind == "autofit":
            verdict = str(payload.get("verdict") or "UNKNOWN")
            n_dec = int(payload.get("n") or 0)
            banner_tone = str(self.verdict_banner.property("verdictBanner") or "ok")
            self.lbl_oracle_status.setObjectName(oracle_status_object_name(verdict, banner_tone))
            msg = t("editor.autofit.done", verdict=format_oracle_verdict(verdict, t), n=n_dec)
            n_excl = self._active_excluded_count()
            if n_excl > 0:
                msg = f"{msg} ({t('oracle.status.excluded_part', n=n_excl)})"
            self.lbl_oracle_status.setText(msg)
        else:
            self.lbl_oracle_status.setVisible(False)
            return
        _repolish(self.lbl_oracle_status)
        self.lbl_oracle_status.setVisible(True)

    def apply_auto_fit(self) -> bool:
        """Run config-oracle on the current model/GPUs/context/slots and apply its recommendation."""
        m = self.selected_model()
        if m is None:
            self._oracle_status_state = ("error_no_model", {})
            self._render_oracle_status()
            return False
        prev_cfg = self.export_config()
        chosen = self._selected_device_indices()
        effective_mm = self._effective_mmproj_path(m)
        res = run_config_oracle(
            model=m,
            devices=self._devices,
            selected_devices=chosen,
            host_ram_available_mib=self._host_ram_available_mib,
            ctx=int(self.spin_ctx.value()),
            slots=int(self.spin_np.value()),
            goal=str(self._oracle_goal or "balanced"),
            kv_quant="auto",
            kv_unified="on" if (int(self.spin_np.value()) > 1 and self.chk_kv_unified.isChecked()) else "auto",
            use_mmproj=bool(effective_mm),
            mmproj_path=effective_mm,
            use_mtp=bool(self.chk_mtp.isChecked()),
            mtp_path=self.edit_mtp_path.text().strip(),
            use_dflash2=bool(self.chk_dflash2.isChecked()),
            dflash2_path=self.edit_dflash2_path.text().strip(),
            heatmap_dir=self.edit_heatmap_dir.text().strip() or self._default_heatmap_dir,
            host=self.edit_host.text().strip() or "127.0.0.1",
            port=int(self.spin_port.value()),
            executable=self._executable,
            kv_attendance_pool=bool(self.chk_kv_pool.isChecked() and self.chk_kv_pool.isEnabled()),
        )
        if not res.is_ok:
            msg = res.error or "; ".join(res.warnings) or "UNKNOWN"
            self._oracle_warnings = []
            self._oracle_decisions = []
            self._oracle_excluded_indices = set()
            self._oracle_status_state = ("unknown", {"reason": msg})
            self._render_oracle_status()
            return False

        # Preserve non-Oracle user customizations (kv_window, custom extra_env keys,
        # extra_args, MTP vocab tuning, dflash2_n_max, host/port, custom heatmap dir).
        merged_cfg = dict(res.preset_config)
        merged_cfg["kv_window"] = prev_cfg.get("kv_window", "")
        merged_cfg["mtp_vocab_limit"] = prev_cfg.get("mtp_vocab_limit", 0)
        merged_cfg["mtp_vocab_balanced"] = prev_cfg.get("mtp_vocab_balanced", True)
        merged_cfg["mtp_vocab_fallback"] = prev_cfg.get("mtp_vocab_fallback", True)
        merged_cfg["dflash2_n_max"] = prev_cfg.get("dflash2_n_max", 0)
        merged_cfg["host"] = prev_cfg.get("host", "127.0.0.1")
        merged_cfg["port"] = prev_cfg.get("port", 8080)
        prev_hdir = str(prev_cfg.get("moe_heatmap_dir") or "").strip()
        if prev_hdir:
            merged_cfg["moe_heatmap_dir"] = prev_hdir

        oracle_env = dict(res.preset_config.get("extra_env") or {})
        oracle_env_up = {str(k).strip().upper(): str(v).strip() for k, v in oracle_env.items()}
        merged_env: dict[str, str] = {}
        for k, v in dict(prev_cfg.get("extra_env") or {}).items():
            k_str = str(k)
            k_up = k_str.strip().upper()
            v_str = str(v)
            if k_up in oracle_env_up:
                continue
            if k_up in _ORACLE_ALWAYS_MANAGED_ENV:
                continue
            if k_up in _ORACLE_VALUE_MANAGED_ENV:
                expected_val = _ORACLE_VALUE_MANAGED_ENV[k_up]
                if (
                    v_str.strip() == expected_val
                    and self._oracle_managed_env_values.get(k_up) == expected_val
                ):
                    continue
            merged_env[k_str] = v_str
        for k, v in oracle_env.items():
            merged_env[str(k)] = str(v)
        merged_cfg["extra_env"] = merged_env

        prev_env_raw = dict(prev_cfg.get("extra_env") or {})
        prev_env_up = {str(k).strip().upper(): str(v).strip() for k, v in prev_env_raw.items()}
        new_managed_env: dict[str, str] = {}
        for k_up, expected_val in _ORACLE_VALUE_MANAGED_ENV.items():
            if oracle_env_up.get(k_up) == expected_val:
                was_managed_env = self._oracle_managed_env_values.get(k_up) == expected_val
                had_same_user_val = (k_up in prev_env_up and prev_env_up[k_up] == expected_val)
                if was_managed_env or not had_same_user_val:
                    new_managed_env[k_up] = expected_val

        prev_args = [str(a) for a in (prev_cfg.get("extra_args") or []) if isinstance(a, str) and a.strip()]
        oracle_args = [str(a) for a in (res.preset_config.get("extra_args") or []) if isinstance(a, str) and a.strip()]
        was_managed_ctxcp = self._oracle_managed_ctxcp_zero
        merged_args = _strip_ctxcp_zero(prev_args) if was_managed_ctxcp else list(prev_args)
        oracle_has_ctxcp_zero = _effective_ctx_checkpoints(oracle_args) == 0
        appended_ctxcp = False
        if oracle_has_ctxcp_zero and _effective_ctx_checkpoints(merged_args) != 0:
            merged_args += ["-ctxcp", "0"]
            appended_ctxcp = True
        next_managed_ctxcp = bool(oracle_has_ctxcp_zero and (appended_ctxcp or was_managed_ctxcp))
        merged_cfg["extra_args"] = merged_args
        next_managed_keys: list[str] = []
        if next_managed_ctxcp:
            next_managed_keys.append("-ctxcp")
        for key_up in ("LLAMA_SERVER_PREFILL_DUTY", "LLAMA_SERVER_PREFILL_SRTF"):
            if key_up in new_managed_env:
                next_managed_keys.append(key_up)
        merged_cfg["oracle_managed_multislot_keys"] = next_managed_keys

        self._oracle_warnings = [str(w) for w in (res.warnings or []) if w]
        self._oracle_decisions = [dict(d) for d in (res.decisions or []) if isinstance(d, dict)]
        self._oracle_excluded_indices = set(res.excluded_gpu_indices)
        self.apply_config(
            merged_cfg,
            _managed_env_override=new_managed_env,
            _managed_ctxcp_override=next_managed_ctxcp,
        )
        self._oracle_status_state = ("autofit", {"verdict": res.verdict, "n": len(res.decisions)})
        self._render_oracle_status()
        return True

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
        self.verdict_banner.update_verdict(b, t)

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
        spill_for_ram = b.estimated_host_spill_mib if b.moe_spill_active else 0
        locked_mib = b.kv_ram_mib + spill_for_ram + b.mmproj_host_mib
        spill_gib = locked_mib / 1024.0
        lme_rec = f" · -lme {b.recommended_lme_gib} GiB" if (b.moe_spill_active and b.recommended_lme_gib) else ""
        ram_pct, ram_tone = compute_bar_pct_and_tone(locked_mib, ram_avail, normal_tone="info")
        self.bar_b_ram.setValue(ram_pct)
        self.bar_b_ram.setProperty("tone", ram_tone)
        _repolish(self.bar_b_ram)
        if locked_mib <= 0:
            self.lbl_b_ram_val.setText(t("pwiz.step4.lme_zero_oom" if b.fit_mode == "oom_risk" else "pwiz.step4.lme_zero"))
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
        self._render_kv_window_hint(b.kv_pool_active)
        self._render_moe_cache_hint(plan)

        is_zh = self._i18n.language == "zh"
        n_excl = self._active_excluded_count()
        env_ci = {str(k).strip().upper(): str(v).strip() for k, v in plan.env.items()}
        has_ctxcp_zero = _args_has_ctxcp_zero(plan.argv)
        srtf_env_on = env_ci.get("LLAMA_SERVER_PREFILL_SRTF") == "1"
        duty_env_on = env_ci.get("LLAMA_SERVER_PREFILL_DUTY") == "0"
        explained_flags_upper: set[str] = set()
        lines: list[str] = []
        for d in self._oracle_decisions:
            d_flag = str(d.get("flag") or "")
            d_val = str(d.get("value") or "")
            if d_flag == "active_gpus" and n_excl > 0:
                reason_txt = _localize_oracle_decision(
                    d_flag,
                    d_val,
                    str(d.get("reason") or ""),
                    is_zh=is_zh,
                )
                lines.append(f"• {d_flag} {d_val} — {reason_txt}")
            elif "LLAMA_SERVER_PREFILL_SRTF" in d_flag:
                if has_ctxcp_zero and duty_env_on and srtf_env_on:
                    reason_txt = _localize_oracle_decision(
                        d_flag,
                        d_val,
                        str(d.get("reason") or ""),
                        is_zh=is_zh,
                    )
                    lines.append(f"• {d_flag} {d_val} — {reason_txt}")
                    explained_flags_upper.update({
                        "LLAMA_SERVER_PREFILL_SRTF",
                        "LLAMA_SERVER_PREFILL_DUTY",
                        "-CTXCP",
                    })
            elif "LLAMA_SERVER_PREFILL_DUTY" in d_flag:
                if has_ctxcp_zero and duty_env_on:
                    reason_txt = _localize_oracle_decision(
                        d_flag,
                        d_val,
                        str(d.get("reason") or ""),
                        is_zh=is_zh,
                    )
                    lines.append(f"• {d_flag} {d_val} — {reason_txt}")
                    explained_flags_upper.update({
                        "LLAMA_SERVER_PREFILL_DUTY",
                        "-CTXCP",
                    })
        for n in plan.notes:
            if str(n.flag).strip().upper() in explained_flags_upper:
                continue
            reason = n.reason_zh if is_zh else n.reason_en
            val = f" {n.value}" if n.value else ""
            lines.append(f"• {n.flag}{val} — {reason}")
        seen_warns: set[str] = set()
        for w in [*self._attach_warnings, *self._oracle_warnings, *plan.warnings]:
            if n_excl == 0 and "excluded from the active" in str(w).lower():
                continue
            if w and w not in seen_warns:
                seen_warns.add(w)
                lines.append(f"⚠ {_localize_oracle_warning(w, is_zh=is_zh)}")
        self.txt_reasons.setPlainText("\n".join(lines) if lines else "-")
        if self._oracle_status_state is not None and self._oracle_status_state[0] == "autofit":
            self._render_oracle_status()

        env_lines = [f"{k}={v}" for k, v in plan.env.items()]
        if os.name == "nt":
            cmd_str = subprocess.list2cmdline(plan.argv)
        else:
            cmd_str = " ".join(shlex.quote(a) if (" " in a or "\t" in a) else a for a in plan.argv)
        preview = ("\n".join(env_lines) + "\n\n" if env_lines else "") + cmd_str
        self.txt_cmd.setPlainText(preview)

    def _render_kv_window_hint(self, pool_active: bool) -> None:
        t = self._i18n.tr
        kvw = self._kv_window_value()
        msgs: list[str] = []
        if kvw == "auto":
            msgs.append(t("editor.kv.window_auto_warn"))
        if kvw and pool_active:
            msgs.append(t("editor.kv.window_pool_warn"))
        self.lbl_kv_window_hint.setText("\n".join(msgs))
        self._form_mtp.setRowVisible(self.lbl_kv_window_hint, bool(msgs))

    def moe_cache_min_total(self) -> int:
        active_devs, _ = normalize_devices(self._devices, self._selected_device_indices())
        ts = self._current_plan.resolved_config.tensor_split if self._current_plan is not None else None
        return moe_cache_min_total_mib(active_devs, ts)

    def _render_moe_cache_hint(self, plan: DerivedPlan) -> None:
        t = self._i18n.tr
        active_devs, _ = normalize_devices(self._devices, self._selected_device_indices())
        n_devs = max(1, len(active_devs))
        min_total = moe_cache_min_total_mib(active_devs, plan.resolved_config.tensor_split)
        val = int(self.spin_moe_cache.value())
        moe_active = "-cmoe" in plan.argv or "-ncmoe" in plan.argv
        if val > 0 and not moe_active:
            obj, text = "warningLabel", t("editor.moe.cache_inert")
        elif 0 < val < min_total:
            obj, text = "errorLabel", t("editor.moe.cache_low", min=min_total)
        else:
            obj, text = "mutedLabel", t("editor.moe.cache_hint", n=n_devs, min=min_total)
        if self.lbl_moe_cache_hint.objectName() != obj:
            self.lbl_moe_cache_hint.setObjectName(obj)
            _repolish(self.lbl_moe_cache_hint)
        self.lbl_moe_cache_hint.setText(text)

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
        self._refresh_env_status()
        if self._env_blocking_errors:
            if not self.btn_env_toggle.isChecked():
                self.btn_env_toggle.setChecked(True)
            QMessageBox.warning(self, self.windowTitle(), self._i18n.tr("editor.env.error_save"))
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
        self.btn_auto_fit.setText(t("oracle.autofit_btn"))
        self.btn_auto_fit.setToolTip(t("editor.autofit.tip"))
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
        self.chk_mmproj_host.setText(t("opt.mmproj_host.label"))
        self.chk_mmproj_host.setToolTip(t("opt.mmproj_host.tip", mib=self._mmproj_host_vram_mib))
        self.lbl_mmproj_host_hint.setText(t("opt.mmproj_host.hint", mib=self._mmproj_host_vram_mib))
        self.chk_auto_mtp.setText(t("run.attach.mtp"))
        self.chk_auto_dflash2.setText(t("run.attach.dflash2"))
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
        self.lbl_threads.setText(t("editor.threads.label"))
        self.spin_threads.setSpecialValueText(t("editor.threads.auto"))
        self.spin_threads.setToolTip(t("editor.threads.tip"))
        self.lbl_lazy_mode.setText(t("editor.lazy_mode.label"))
        self.combo_lazy_mode.setItemText(0, t("editor.lazy_mode.default"))
        self.combo_lazy_mode.setItemText(1, t("editor.lazy_mode.off"))
        self.combo_lazy_mode.setItemText(2, t("editor.lazy_mode.on"))
        self.combo_lazy_mode.setToolTip(t("editor.lazy_mode.tip"))
        self.lbl_moe_cache.setText(t("editor.moe.cache"))
        self.spin_moe_cache.setSpecialValueText(t("editor.moe.cache.auto"))
        self.spin_moe_cache.setToolTip(t("editor.moe.cache_tip"))
        self.lbl_moe_cache.setToolTip(t("editor.moe.cache_tip"))

        self.lbl_card_mtp.setText(t("run.card.mtp"))
        self.chk_mtp.setText(t("run.mtp.enable"))
        self.chk_mtp_adaptive.setText(t("run.mtp.adaptive"))
        self.lbl_mtp_path.setText(t("run.mtp.path"))
        self.edit_mtp_path.setPlaceholderText(t("run.mtp.path_ph"))
        self.btn_browse_mtp.setText(t("common.browse"))
        self.chk_dflash2.setText(t("run.dflash2.enable"))
        self.lbl_dflash2_path.setText(t("run.dflash2.path"))
        self.edit_dflash2_path.setPlaceholderText(t("run.dflash2.path_ph"))
        self.btn_browse_dflash2.setText(t("common.browse"))
        self.lbl_dflash2_n_max.setText(t("run.dflash2.n_max"))
        self.lbl_dflash2_n_max.setToolTip(t("run.dflash2.n_max_tip"))
        self.combo_dflash2_n_max.setToolTip(t("run.dflash2.n_max_tip"))
        self.combo_dflash2_n_max.setItemText(0, t("run.dflash2.n_max.default"))
        self.combo_dflash2_n_max.setItemText(self.combo_dflash2_n_max.count() - 1, t("opt.custom"))
        self._sync_model_specific_sections()
        self.lbl_mtp_vocab.setText(t("editor.mtp.vocab"))
        self.lbl_mtp_vocab.setToolTip(t("editor.mtp.vocab_tip"))
        self.combo_mtp_vocab.setToolTip(t("editor.mtp.vocab_tip"))
        self.combo_mtp_vocab.setItemText(0, t("editor.mtp.vocab.off"))
        self.combo_mtp_vocab.setItemText(self.combo_mtp_vocab.count() - 1, t("opt.custom"))
        self.chk_mtp_vocab_balanced.setText(t("editor.mtp.vocab_balanced"))
        self.chk_mtp_vocab_balanced.setToolTip(t("editor.mtp.vocab_balanced_tip"))
        self.chk_mtp_vocab_fallback.setText(t("editor.mtp.vocab_fallback"))
        self.chk_mtp_vocab_fallback.setToolTip(t("editor.mtp.vocab_fallback_tip"))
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
        self.lbl_kv_window.setText(t("editor.kv.window"))
        self.lbl_kv_window.setToolTip(t("editor.kv.window_tip"))
        self.combo_kv_window.setToolTip(t("editor.kv.window_tip"))
        self.combo_kv_window.setItemText(0, t("editor.kv.window.off"))
        self.combo_kv_window.setItemText(1, t("editor.kv.window.auto"))
        self.combo_kv_window.setItemText(self.combo_kv_window.count() - 1, t("opt.custom"))
        self.lbl_kv_live_vram_cap.setText(t("pwiz.step3.live_kv_vram"))
        self.lbl_kv_live_ram_cap.setText(t("pwiz.step3.live_kv_ram"))
        self.lbl_kv_live_totv_cap.setText(t("pwiz.step3.live_total_vram"))
        self.lbl_kv_live_totr_cap.setText(t("pwiz.step3.live_total_ram"))
        self._sync_ctx_and_kvu_hints()
        self.lbl_host.setText(t("run.server.host"))
        self.lbl_port.setText(t("run.server.port"))

        self._set_env_expanded(self.btn_env_toggle.isChecked())
        self.lbl_env_desc.setText(t("editor.env.desc"))
        self.btn_env_add.setText(t("editor.env.add"))
        self.lbl_env_chips_merged.setText(t("editor.env.chips_merged"))
        self.lbl_env_chips_pr.setText(t("editor.env.chips_pr"))
        for btn, key, val, pr in self._env_chip_buttons:
            if pr:
                btn.setToolTip(t("editor.env.chip_tip_pr", name=key, val=val, pr=pr))
            else:
                btn.setToolTip(t("editor.env.chip_tip_merged", name=key, val=val))
        for row in self._env_rows:
            row.key_edit.setPlaceholderText(t("editor.env.key_ph"))
            row.val_edit.setPlaceholderText(t("editor.env.val_ph"))
            row.btn_remove.setToolTip(t("editor.env.remove_tip"))
        self._refresh_env_status()

        self.lbl_card_budget.setText(t("run.card.budget"))
        self.lbl_b_vram.setText(t("run.budget.vram"))
        self.lbl_b_ram.setText(t("run.budget.ram"))
        self.lbl_reasons_title.setText(t("run.budget.reasons"))
        self.lbl_card_cmd.setText(t("run.card.cmd"))
        self.btn_copy_cmd.setText(t("common.copy"))
        self.btn_delete.setText(t("editor.btn.delete"))
        self.btn_cancel.setText(t("editor.btn.cancel"))
        self.btn_save.setText(t("editor.btn.save"))

        # Bilingual parameter tooltips
        self.edit_name.setToolTip(t("editor.tip.name"))
        for btn in self.preset_buttons.values():
            btn.setToolTip(t("editor.tip.preset"))
        self.combo_model.setToolTip(t("editor.tip.model"))
        self.chk_mmproj.setToolTip(t("editor.tip.mmproj"))
        self.chk_auto_mtp.setToolTip(t("editor.tip.auto_mtp"))
        self.btn_refresh_gpu.setToolTip(t("editor.tip.refresh_gpu"))
        for chk in self._device_checks:
            chk.setToolTip(t("editor.tip.gpu_check"))
        self.combo_split_mode.setToolTip(t("editor.tip.split_mode"))
        self.edit_tensor_split.setToolTip(t("editor.tip.tensor_split"))
        self.combo_moe_mode.setToolTip(t("editor.tip.moe_mode"))
        self.combo_lme_mode.setToolTip(t("editor.tip.lme_mode"))
        self.spin_lme_gib.setToolTip(t("editor.tip.lme_gib"))
        self.combo_heatmap.setToolTip(t("editor.tip.heatmap"))
        self.edit_heatmap_dir.setToolTip(t("editor.tip.heatmap_dir"))
        self.combo_seed.setToolTip(t("editor.tip.seed"))
        self.spin_ncmoe.setToolTip(t("editor.tip.ncmoe"))
        self.spin_batch.setToolTip(t("editor.tip.batch"))
        self.spin_ubatch.setToolTip(t("editor.tip.ubatch"))
        self.chk_mtp.setToolTip(t("editor.tip.mtp_enable"))
        self.chk_mtp_adaptive.setToolTip(t("editor.tip.mtp_adaptive"))
        self.edit_mtp_path.setToolTip(t("editor.tip.mtp_path"))
        self.combo_kv.setToolTip(t("editor.tip.kv_quant"))
        self.spin_ctx.setToolTip(t("editor.tip.ctx"))
        self.spin_np.setToolTip(t("editor.tip.np"))
        self.chk_kv_unified.setToolTip(t("editor.tip.kv_unified"))
        self.chk_kv_pool.setToolTip(t("editor.tip.kv_pool"))
        self.edit_host.setToolTip(t("editor.tip.host"))
        self.spin_port.setToolTip(t("editor.tip.port"))

        if self._current_plan is not None:
            self._render_plan(self._current_plan)
        self._render_oracle_status()
