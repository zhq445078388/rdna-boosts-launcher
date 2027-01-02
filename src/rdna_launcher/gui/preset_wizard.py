"""4-step Guided Preset Creation Wizard (Model -> GPUs & Parallel -> Context/KV/Slots -> Confirm)."""
from __future__ import annotations

import os
import shlex
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QMouseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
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
    QVBoxLayout,
    QWidget,
)

from ..core.presets import (
    LauncherPreset,
    format_preset_summary,
    normalize_preset_config,
)
from ..derive.budget import (
    estimate_vram_budget,
    evaluate_kv_attendance_pool,
    should_auto_enable_kv_pool,
)
from ..derive.calibration import CalibrationConstants
from ..derive.rdna_derive import derive_launch_plan
from ..derive.resolve import recommended_split_mode
from ..derive.types import DerivedPlan, LaunchConfig, VramBudget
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
    (524288, "512K"),
    (1048576, "1M"),
)
_SLOT_PRESETS: tuple[int, ...] = (1, 2, 4, 8, 16)
_KV_QUANTS: tuple[str, ...] = ("fp16", "k8v8", "k8v4", "k4v4")


def _fmt_mib(mib: int) -> str:
    val = max(0, int(mib))
    if val >= 1024:
        return f"{val / 1024.0:.2f} GiB"
    return f"{val} MiB"


def _fmt_ctx_short(ctx: int) -> str:
    if ctx >= 1048576 and ctx % 1048576 == 0:
        return f"{ctx // 1048576}M"
    if ctx >= 1024 and ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    return str(ctx)


def resolve_fit_badge(budget: VramBudget, tr: Callable[[str], str]) -> tuple[str, str]:
    """Return ``(badge_text, pill_tone)`` distinguishing VRAM OOM vs Host RAM OOM."""
    vram_over = bool(budget.total_vram_mib > 0 and budget.estimated_total_mib > budget.usable_vram_mib)
    ram_over = bool(budget.host_ram_overflow)
    if ram_over and vram_over:
        return tr("run.budget.fit.both_oom"), "error"
    if ram_over:
        return tr("run.budget.fit.ram_oom"), "error"
    if not ram_over and budget.wddm_shared_risk and budget.fit_mode == "full_vram":
        return tr("run.budget.fit.ram_tight"), "warn"
    tone = "ok" if budget.fit_mode == "full_vram" else ("warn" if budget.fit_mode == "moe_spill" else "error")
    return tr(f"run.budget.fit.{budget.fit_mode}"), tone


def resolve_budget_verdict(budget: VramBudget, tr: Callable[[str], str]) -> tuple[str, str, str]:
    """Return plain-language ``(title, advice, tone)`` consistent with ``resolve_fit_badge``."""
    vram_over = bool(budget.total_vram_mib > 0 and budget.estimated_total_mib > budget.usable_vram_mib)
    ram_over = bool(budget.host_ram_overflow)
    if ram_over and vram_over:
        return tr("budget.verdict.oom.title"), tr("budget.verdict.oom.advice"), "error"
    if ram_over:
        return tr("budget.verdict.ram_oom.title"), tr("budget.verdict.ram_oom.advice"), "error"
    if budget.fit_mode == "oom_risk":
        return tr("budget.verdict.vram_oom.title"), tr("budget.verdict.vram_oom.advice"), "error"
    if budget.wddm_shared_risk:
        return tr("budget.verdict.ram_tight.title"), tr("budget.verdict.ram_tight.advice"), "warn"
    if budget.fit_mode == "moe_spill" or budget.moe_spill_active or budget.estimated_host_spill_mib > 0:
        return tr("budget.verdict.moe_spill.title"), tr("budget.verdict.moe_spill.advice"), "warn"
    return tr("budget.verdict.full_vram.title"), tr("budget.verdict.full_vram.advice"), "ok"


def compute_quant_recommendations(
    quant_gpu_bytes: dict[str, int],
    total_vram_mib: int,
) -> dict[str, tuple[str, bool]]:
    """Roughly classify quant options against available GPU VRAM.

    This is an intentional rough estimate (GPU weight size * 1.15 + 1 GiB headroom
    for KV cache, compute scratch, and per-card reserve) used only for Step 1 quick
    badges. Detailed per-layer / KV / RAM budgeting happens in Steps 3 and 4.

    Returns ``{quant_key: (speed_tag, is_recommended)}`` where ``speed_tag`` is
    ``"fast"`` (fits in VRAM) or ``"ram"`` (needs host RAM spill). Returns ``{}``
    when ``total_vram_mib <= 0`` (GPU VRAM unavailable).
    """
    if total_vram_mib <= 0 or not quant_gpu_bytes:
        return {}
    fitting: list[tuple[str, int]] = []
    all_items: list[tuple[str, int]] = []
    status: dict[str, str] = {}
    for q, gbytes in quant_gpu_bytes.items():
        size_bytes = max(0, int(gbytes))
        est_mib = (size_bytes / (1024.0 ** 2)) * 1.15 + 1024.0
        fits = est_mib <= float(total_vram_mib)
        status[q] = "fast" if fits else "ram"
        all_items.append((q, size_bytes))
        if fits:
            fitting.append((q, size_bytes))
    if fitting:
        rec_key = max(fitting, key=lambda kv: kv[1])[0]
    else:
        rec_key = min(all_items, key=lambda kv: kv[1])[0]
    return {q: (status[q], q == rec_key) for q in quant_gpu_bytes}


class BudgetVerdictBanner(QFrame):
    """Reusable plain-language conclusion banner shared by PresetWizard & PresetEditor."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("verdictBanner", "ok")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(2)
        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("verdictTitle")
        self.lbl_title.setWordWrap(True)
        self.lbl_advice = QLabel()
        self.lbl_advice.setObjectName("verdictAdvice")
        self.lbl_advice.setWordWrap(True)
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_advice)

    def update_verdict(self, budget: VramBudget, tr: Callable[[str], str]) -> tuple[str, str, str]:
        title, advice, tone = resolve_budget_verdict(budget, tr)
        self.lbl_title.setText(title)
        self.lbl_advice.setText(advice)
        self.lbl_advice.setVisible(bool(advice))
        self.setProperty("verdictBanner", tone)
        _repolish(self)
        return title, advice, tone


def compute_bar_pct_and_tone(used_mib: int, avail_mib: int, *, normal_tone: str = "ok") -> tuple[int, str]:
    """Return ``(clamped_0_100_value, tone)`` derived from the UNCLAMPED percentage."""
    denom = max(1, int(avail_mib))
    raw_pct = (max(0, int(used_mib)) / denom) * 100.0
    bar_val = min(100, int(round(raw_pct)))
    if raw_pct > 100.0:
        tone = "error"
    elif raw_pct > 85.0:
        tone = "warn"
    else:
        tone = normal_tone
    return bar_val, tone


def format_kv_live_readout(
    budget: VramBudget,
    *,
    n_slots: int,
    ctx_size: int,
    is_zh: bool,
    pool_hot_vram_mib: int = 0,
) -> tuple[str, str, str]:
    """Return ``(kv_vram_text, kv_ram_text, inline_tip_text)`` with transparent per-slot breakdown."""
    slots = max(1, int(n_slots))
    ctx_tag = _fmt_ctx_short(max(0, int(ctx_size)))
    if budget.kv_pool_active:
        kv_vram = (
            f"{_fmt_mib(budget.kv_vram_mib)}（热页池）"
            if is_zh
            else f"{_fmt_mib(budget.kv_vram_mib)} (hot pool)"
        )
        tip = ""
        if slots > 1:
            if budget.kv_unified:
                kv_ram = (
                    f"{_fmt_mib(budget.kv_ram_mib)}（{slots} 槽共享 {ctx_tag} 池）"
                    if is_zh
                    else f"{_fmt_mib(budget.kv_ram_mib)} ({slots} slots shared {ctx_tag} pool)"
                )
            else:
                per_slot_str = _fmt_mib(int(round(budget.kv_ram_mib / float(slots))))
                tot_ram_str = _fmt_mib(budget.kv_ram_mib)
                kv_ram = (
                    f"{tot_ram_str}（{slots} 槽独享 × {per_slot_str}）"
                    if is_zh
                    else f"{tot_ram_str} ({slots} slots × {per_slot_str})"
                )
                if budget.host_ram_overflow or budget.wddm_shared_risk or budget.kv_ram_mib >= 32768:
                    if is_zh:
                        prefix = "内存超限：" if budget.host_ram_overflow else "提示："
                        tip = (
                            f"{prefix}当前 {slots} 个对话各自独享 {ctx_tag} 上下文，完整上下文共占 {tot_ram_str} 系统内存；"
                            f"勾选上方「多个对话共享同一份上下文内存（省显存）」可立即降至 {per_slot_str}。"
                        )
                    else:
                        prefix = "RAM OOM: " if budget.host_ram_overflow else "Tip: "
                        tip = (
                            f"{prefix}{slots} dedicated {ctx_tag} chats require {tot_ram_str} pinned host RAM; "
                            f'check "Share one context memory pool across chats (saves VRAM)" above to drop KV RAM to {per_slot_str}.'
                        )
        else:
            kv_ram = _fmt_mib(budget.kv_ram_mib)
        return kv_vram, kv_ram, tip

    kv_ram = _fmt_mib(budget.kv_ram_mib)
    if slots > 1 and not budget.kv_unified:
        per_slot_str = _fmt_mib(int(round(budget.kv_vram_mib / float(slots))))
        kv_vram = (
            f"{_fmt_mib(budget.kv_vram_mib)}（{slots} 槽独享 × {per_slot_str}）"
            if is_zh
            else f"{_fmt_mib(budget.kv_vram_mib)} ({slots} slots × {per_slot_str})"
        )
        tip = ""
        if budget.kv_vram_mib >= 16384:
            if budget.kv_pool_eligible and pool_hot_vram_mib > 0:
                tip = (
                    f"提示：当前 {slots} 个对话各自独享完整上下文；勾选上方「多个对话共享同一份上下文内存（省显存）」可降至 {per_slot_str}，"
                    f"开启「把上下文放到内存里（省显存）」显存可降至 ~{int(pool_hot_vram_mib)} MiB"
                    if is_zh
                    else f"Tip: {slots} dedicated chats each reserve full context; check 'Share one context memory pool' "
                    f"to drop to {per_slot_str}, or enable 'Keep context in system RAM' to drop VRAM to ~{int(pool_hot_vram_mib)} MiB"
                )
            else:
                tip = (
                    f"提示：当前 {slots} 个对话各自独享完整上下文；勾选上方「多个对话共享同一份上下文内存（省显存）」可降至 {per_slot_str}"
                    if is_zh
                    else f"Tip: {slots} dedicated chats each reserve full context; check 'Share one context memory pool' "
                    f"to drop to {per_slot_str}"
                )
        return kv_vram, kv_ram, tip

    if slots > 1 and budget.kv_unified:
        kv_vram = (
            f"{_fmt_mib(budget.kv_vram_mib)}（{slots} 槽共享 {ctx_tag} 池）"
            if is_zh
            else f"{_fmt_mib(budget.kv_vram_mib)} ({slots} slots shared)"
        )
        return kv_vram, kv_ram, ""

    return _fmt_mib(budget.kv_vram_mib), kv_ram, ""


def format_budget_breakdowns(
    budget: VramBudget,
    *,
    n_slots: int,
    ctx_size: int,
    tr: Callable[..., str],
    is_zh: bool,
) -> tuple[str, str]:
    """Return strictly separated ``(vram_breakdown_text, ram_breakdown_text)``."""
    slots = max(1, int(n_slots))
    ctx_tag = _fmt_ctx_short(max(0, int(ctx_size)))

    # 1) GPU VRAM breakdown (zero host RAM items!)
    w_txt = f"{budget.model_weights_mib / 1024.0:.2f} GiB"
    if budget.ple_host_mib > 0:
        w_txt += f"（{tr('pwiz.step4.excl_ple_hint')}）" if is_zh else f" ({tr('pwiz.step4.excl_ple_hint')})"

    if budget.kv_pool_active:
        kv_vram_txt = f"{_fmt_mib(budget.kv_vram_mib)}{tr('pwiz.step4.kv_paged_tag')}"
    elif slots > 1 and not budget.kv_unified:
        per_slot_str = _fmt_mib(int(round(budget.kv_vram_mib / float(slots))))
        kv_vram_txt = (
            f"{_fmt_mib(budget.kv_vram_mib)}（{slots} 槽独享 × {per_slot_str}）"
            if is_zh
            else f"{_fmt_mib(budget.kv_vram_mib)} ({slots} slots × {per_slot_str})"
        )
    elif slots > 1 and budget.kv_unified:
        kv_vram_txt = (
            f"{_fmt_mib(budget.kv_vram_mib)}（{slots} 槽共享 {ctx_tag} 池）"
            if is_zh
            else f"{_fmt_mib(budget.kv_vram_mib)} ({slots} slots shared {ctx_tag} pool)"
        )
    else:
        kv_vram_txt = _fmt_mib(budget.kv_vram_mib)

    ssm_txt = tr("pwiz.step4.ssm_part", ssm=f"{budget.recurrent_state_mib / 1024.0:.2f} GiB") if budget.recurrent_state_mib > 0 else ""
    scratch_txt = f"{budget.compute_scratch_mib / 1024.0:.2f} GiB"
    extra_parts: list[str] = []
    if budget.mtp_overhead_mib > 0:
        extra_parts.append(f"MTP {budget.mtp_overhead_mib / 1024.0:.2f} GiB")
    if getattr(budget, "dflash2_overhead_mib", 0) > 0:
        extra_parts.append(f"DFlash2 {budget.dflash2_overhead_mib / 1024.0:.2f} GiB")
    if budget.mmproj_overhead_mib > 0:
        extra_parts.append(f"mmproj {budget.mmproj_overhead_mib / 1024.0:.2f} GiB")
    extra_txt = (" · " + " · ".join(extra_parts)) if extra_parts else ""
    vram_breakdown = tr(
        "pwiz.step4.vram_breakdown",
        weights=w_txt,
        kv=kv_vram_txt,
        ssm=ssm_txt,
        scratch=scratch_txt,
        extra=extra_txt,
    )

    # 2) Host RAM breakdown (zero GPU VRAM items!)
    if budget.kv_ram_mib <= 0 and budget.estimated_host_spill_mib <= 0 and budget.mmproj_host_mib <= 0:
        ram_breakdown = tr("pwiz.step4.ram_breakdown_none")
    else:
        ram_parts: list[str] = []
        if budget.kv_ram_mib > 0:
            if budget.kv_pool_active and slots > 1:
                if budget.kv_unified:
                    kv_ram_txt = (
                        f"{_fmt_mib(budget.kv_ram_mib)}（{slots} 槽共享 {ctx_tag} 池）"
                        if is_zh
                        else f"{_fmt_mib(budget.kv_ram_mib)} ({slots} slots shared {ctx_tag} pool)"
                    )
                else:
                    per_slot_str = _fmt_mib(int(round(budget.kv_ram_mib / float(slots))))
                    kv_ram_txt = (
                        f"{_fmt_mib(budget.kv_ram_mib)}（{slots} 槽独享 × {per_slot_str}）"
                        if is_zh
                        else f"{_fmt_mib(budget.kv_ram_mib)} ({slots} slots × {per_slot_str})"
                    )
            else:
                kv_ram_txt = _fmt_mib(budget.kv_ram_mib)
            ram_parts.append(tr("pwiz.step4.ram_kv_part", kv=kv_ram_txt))
        if budget.estimated_host_spill_mib > 0:
            ram_parts.append(tr("pwiz.step4.ram_spill_part", spill=_fmt_mib(budget.estimated_host_spill_mib)))
        if budget.mmproj_host_mib > 0:
            ram_parts.append(tr("pwiz.step4.ram_mmproj_part", mib=_fmt_mib(budget.mmproj_host_mib)))
        ram_breakdown = tr("pwiz.step4.ram_breakdown", items=" · ".join(ram_parts))

    return vram_breakdown, ram_breakdown


def _effective_family(m: ModelEntry) -> str:
    return (m.family_name or m.display_name or Path(str(m.primary_path)).stem).strip()


def _effective_quant(m: ModelEntry) -> str:
    q = (m.quant_label or (m.info.quant_label if m.info else "") or "").strip()
    return q if (q and q.upper() != "UNKNOWN") else "DEFAULT"


def _effective_edition(m: ModelEntry) -> str:
    return "uncensored" if str(m.edition or "").lower() == "uncensored" else "official"


def _gpu_weight_bytes(m: ModelEntry) -> int:
    if m.info is not None and (m.info.dense_and_emb_bytes > 0 or m.info.expert_bytes > 0):
        return int(m.info.dense_and_emb_bytes) + int(m.info.expert_bytes)
    return int(m.total_size_bytes)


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
        self._user_picked_split_mode = False
        self._user_toggled_kv_pool = False
        self._suppress_sync = False

        self._all_models: list[ModelEntry] = list(models or [])
        self._complete_models: list[ModelEntry] = [m for m in self._all_models if m.complete]
        self._selected_model: ModelEntry | None = None
        self._selected_family: str = ""
        self._selected_edition: str = "official"
        self._selected_quant: str = ""
        # Hierarchy: family -> edition -> quant_key -> ModelEntry
        self._family_order: list[str] = []
        self._family_groups: dict[str, dict[str, dict[str, ModelEntry]]] = {}
        self._family_buttons: dict[str, QRadioButton] = {}
        self._family_cards: dict[str, _RadioOptionCard] = {}
        self._family_meta_labels: dict[str, QLabel] = {}
        self._quant_buttons: dict[str, QPushButton] = {}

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
        self._rebuild_gpu_checkboxes()
        self._populate_model_hierarchy()
        self._sync_model_dependent_defaults(force_name=True)
        self._sync_parallel_mode_ui()
        self._apply_default_split_mode()
        self._sync_ctx_buttons()
        self._sync_slot_buttons()
        self._sync_kv_unified_ui()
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

    def select_model(self, target: int | ModelEntry) -> bool:
        """Programmatically select a complete model by index or ModelEntry."""
        if isinstance(target, int):
            if not (0 <= target < len(self._complete_models)):
                return False
            entry = self._complete_models[target]
        else:
            entry = target
        fam = _effective_family(entry)
        edition = _effective_edition(entry)
        quant = _effective_quant(entry)
        if fam not in self._family_groups:
            return False
        self._selected_family = fam
        self._selected_edition = edition
        qmap = self._family_groups.get(fam, {}).get(edition, {})
        matched_q = ""
        target_path = str(entry.primary_path)
        for qk, candidate in qmap.items():
            if candidate is entry or (entry.model_id and candidate.model_id == entry.model_id) or str(candidate.primary_path) == target_path:
                matched_q = qk
                break
        self._selected_quant = matched_q or quant
        self._sync_family_card_styles()
        self._sync_edition_radios()
        self._rebuild_quant_buttons()
        self._apply_selected_hierarchy_model()
        return True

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
        self._rebuild_quant_buttons()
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
            self._rebuild_quant_buttons()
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
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(10)

        self.s1_title = QLabel()
        self.s1_title.setObjectName("cardTitle")
        self.s1_desc = QLabel()
        self.s1_desc.setObjectName("mutedLabel")
        self.s1_desc.setWordWrap(True)
        lay.addWidget(self.s1_title)
        lay.addWidget(self.s1_desc)

        self.step1_content_box = QWidget()
        content_lay = QVBoxLayout(self.step1_content_box)
        content_lay.setContentsMargins(0, 0, 0, 0)
        content_lay.setSpacing(10)

        # Level 1: Model Family
        fam_card = QFrame()
        fam_card.setProperty("subcard", "true")
        fl = QVBoxLayout(fam_card)
        fl.setContentsMargins(14, 10, 14, 10)
        fl.setSpacing(6)
        self.lbl_family_group = QLabel()
        self.lbl_family_group.setObjectName("accentLabel")
        fl.addWidget(self.lbl_family_group)
        self.family_group = QButtonGroup(self)
        self.family_list_widget = QWidget()
        self.family_list_layout = QVBoxLayout(self.family_list_widget)
        self.family_list_layout.setContentsMargins(0, 0, 0, 0)
        self.family_list_layout.setSpacing(6)
        fl.addWidget(self.family_list_widget)
        content_lay.addWidget(fam_card)

        # Level 2: Edition (Official / Uncensored)
        ed_card = QFrame()
        ed_card.setProperty("subcard", "true")
        el = QVBoxLayout(ed_card)
        el.setContentsMargins(14, 10, 14, 10)
        el.setSpacing(6)
        self.lbl_edition_group = QLabel()
        self.lbl_edition_group.setObjectName("accentLabel")
        el.addWidget(self.lbl_edition_group)

        ed_row = QHBoxLayout()
        ed_row.setSpacing(10)
        self.edition_group = QButtonGroup(self)
        self.radio_edition_official = QRadioButton()
        self.radio_edition_uncensored = QRadioButton()
        self.edition_group.addButton(self.radio_edition_official)
        self.edition_group.addButton(self.radio_edition_uncensored)
        self.radio_edition_official.toggled.connect(lambda checked: self._on_edition_toggled("official", checked))
        self.radio_edition_uncensored.toggled.connect(lambda checked: self._on_edition_toggled("uncensored", checked))

        self.card_edition_official = _RadioOptionCard(self.radio_edition_official)
        eol = QHBoxLayout(self.card_edition_official)
        eol.setContentsMargins(12, 8, 12, 8)
        eol.addWidget(self.radio_edition_official)
        eol.addStretch(1)
        self.lbl_edition_official_hint = QLabel()
        self.lbl_edition_official_hint.setObjectName("mutedLabel")
        eol.addWidget(self.lbl_edition_official_hint)

        self.card_edition_uncensored = _RadioOptionCard(self.radio_edition_uncensored)
        eul = QHBoxLayout(self.card_edition_uncensored)
        eul.setContentsMargins(12, 8, 12, 8)
        eul.addWidget(self.radio_edition_uncensored)
        eul.addStretch(1)
        self.lbl_edition_uncensored_hint = QLabel()
        self.lbl_edition_uncensored_hint.setObjectName("mutedLabel")
        eul.addWidget(self.lbl_edition_uncensored_hint)

        ed_row.addWidget(self.card_edition_official, 1)
        ed_row.addWidget(self.card_edition_uncensored, 1)
        el.addLayout(ed_row)
        content_lay.addWidget(ed_card)

        # Level 3: Quant Level (only quants installed under selected family + edition)
        quant_card = QFrame()
        quant_card.setProperty("subcard", "true")
        ql = QVBoxLayout(quant_card)
        ql.setContentsMargins(14, 10, 14, 10)
        ql.setSpacing(6)
        self.lbl_quant_group = QLabel()
        self.lbl_quant_group.setObjectName("accentLabel")
        ql.addWidget(self.lbl_quant_group)
        self.quant_grid_widget = QWidget()
        self.quant_grid_layout = QGridLayout(self.quant_grid_widget)
        self.quant_grid_layout.setContentsMargins(0, 0, 0, 0)
        self.quant_grid_layout.setHorizontalSpacing(8)
        self.quant_grid_layout.setVerticalSpacing(8)
        ql.addWidget(self.quant_grid_widget)
        content_lay.addWidget(quant_card)

        # Selected Model Summary Card
        self.card_selected_model = QFrame()
        self.card_selected_model.setProperty("banner", "true")
        sml = QVBoxLayout(self.card_selected_model)
        sml.setContentsMargins(14, 10, 14, 10)
        sml.setSpacing(4)
        sm_hdr = QHBoxLayout()
        self.lbl_selected_model_cap = QLabel()
        self.lbl_selected_model_cap.setObjectName("accentLabel")
        self.lbl_selected_model_badges = QLabel("—")
        self.lbl_selected_model_badges.setObjectName("mutedLabel")
        sm_hdr.addWidget(self.lbl_selected_model_cap)
        sm_hdr.addStretch(1)
        sm_hdr.addWidget(self.lbl_selected_model_badges)
        sml.addLayout(sm_hdr)

        self.lbl_selected_model_file = QLabel("—")
        self.lbl_selected_model_file.setWordWrap(True)
        self.lbl_selected_model_meta = QLabel("—")
        self.lbl_selected_model_meta.setObjectName("mutedLabel")
        self.lbl_selected_model_meta.setWordWrap(True)
        self.lbl_selected_model_ple = QLabel("")
        self.lbl_selected_model_ple.setObjectName("mutedLabel")
        self.lbl_selected_model_ple.setWordWrap(True)
        self.lbl_selected_model_ple.setVisible(False)
        sml.addWidget(self.lbl_selected_model_file)
        sml.addWidget(self.lbl_selected_model_meta)
        sml.addWidget(self.lbl_selected_model_ple)
        content_lay.addWidget(self.card_selected_model)

        lay.addWidget(self.step1_content_box)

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

        lay.addStretch(1)
        scroll.setWidget(inner)
        self.step1_scroll = scroll
        page_lay = QVBoxLayout(page)
        page_lay.setContentsMargins(0, 0, 0, 0)
        page_lay.addWidget(scroll)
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
        self.radio_sm_tensor.toggled.connect(self._on_split_mode_toggled)
        self.radio_sm_layer.toggled.connect(self._on_split_mode_toggled)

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

        ctx_grid = QGridLayout()
        ctx_grid.setHorizontalSpacing(8)
        ctx_grid.setVerticalSpacing(8)
        for idx, (val, label) in enumerate(_CTX_PRESETS):
            btn = QPushButton(label)
            btn.setProperty("variant", "segment")
            btn.setMinimumWidth(84)
            btn.clicked.connect(lambda _=False, v=val: self._set_ctx_value(v))
            self._ctx_buttons[val] = btn
            ctx_grid.addWidget(btn, idx // 3, idx % 3)
        ctx_grid.setColumnStretch(0, 1)
        ctx_grid.setColumnStretch(1, 1)
        ctx_grid.setColumnStretch(2, 1)
        cl.addLayout(ctx_grid)

        ctx_spin_row = QHBoxLayout()
        ctx_spin_row.setSpacing(8)
        self.spin_ctx = QSpinBox()
        self.spin_ctx.setRange(4096, 1048576)
        self.spin_ctx.setSingleStep(4096)
        self.spin_ctx.setValue(32768)
        self.spin_ctx.setSuffix(" tokens")
        self.spin_ctx.valueChanged.connect(lambda _: self._sync_ctx_buttons())
        ctx_spin_row.addWidget(self.spin_ctx, 1)
        cl.addLayout(ctx_spin_row)

        self.box_yarn_notice = QFrame()
        self.box_yarn_notice.setProperty("banner", "true")
        ynl = QHBoxLayout(self.box_yarn_notice)
        ynl.setContentsMargins(10, 6, 10, 6)
        self.lbl_yarn_notice = QLabel()
        self.lbl_yarn_notice.setWordWrap(True)
        ynl.addWidget(self.lbl_yarn_notice)
        self.box_yarn_notice.setVisible(False)
        cl.addWidget(self.box_yarn_notice)

        kv_row = QHBoxLayout()
        kv_row.setSpacing(14)
        self.lbl_kv_quant = QLabel()
        self.combo_kv = QComboBox()
        for q in _KV_QUANTS:
            self.combo_kv.addItem(q, q)
        idx_default_kv = self.combo_kv.findData("k8v4")
        if idx_default_kv >= 0:
            self.combo_kv.setCurrentIndex(idx_default_kv)
        self.combo_kv.setMinimumWidth(200)
        self.combo_kv.currentIndexChanged.connect(lambda _: self._refresh_step3_live_budget())
        kv_row.addWidget(self.lbl_kv_quant)
        kv_row.addWidget(self.combo_kv)
        kv_row.addStretch(1)
        cl.addLayout(kv_row)

        self.chk_kv_pool = QCheckBox()
        self.chk_kv_pool.setChecked(False)
        self.chk_kv_pool.toggled.connect(self._on_kv_pool_toggled)
        cl.addWidget(self.chk_kv_pool)

        self.lbl_kv_pool_hint = QLabel()
        self.lbl_kv_pool_hint.setObjectName("mutedLabel")
        self.lbl_kv_pool_hint.setWordWrap(True)
        cl.addWidget(self.lbl_kv_pool_hint)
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
            btn.setMinimumWidth(68)
            btn.clicked.connect(lambda _=False, v=n: self._set_slot_value(v))
            self._slot_buttons[n] = btn
            slot_row.addWidget(btn)
        slot_row.addSpacing(8)
        self.spin_np = QSpinBox()
        self.spin_np.setRange(1, 32)
        self.spin_np.setValue(1)
        self.spin_np.valueChanged.connect(lambda _: self._sync_slot_buttons())
        slot_row.addWidget(self.spin_np, 0)
        slot_row.addStretch(1)
        sl.addLayout(slot_row)

        kvu_row = QHBoxLayout()
        kvu_row.setSpacing(12)
        self.chk_kv_unified = QCheckBox()
        self.chk_kv_unified.setChecked(False)
        self.chk_kv_unified.toggled.connect(lambda _: self._sync_kv_unified_ui())
        self.lbl_kv_unified_hint = QLabel()
        self.lbl_kv_unified_hint.setObjectName("mutedLabel")
        self.lbl_kv_unified_hint.setWordWrap(False)
        kvu_row.addWidget(self.chk_kv_unified)
        kvu_row.addWidget(self.lbl_kv_unified_hint)
        kvu_row.addStretch(1)
        sl.addLayout(kvu_row)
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

        self.row_mtp = QWidget()
        mtp_row = QHBoxLayout(self.row_mtp)
        mtp_row.setContentsMargins(0, 0, 0, 0)
        mtp_row.setSpacing(12)
        self.chk_mtp = QCheckBox()
        self.chk_mtp.toggled.connect(lambda _: self._refresh_step3_live_budget())
        self.lbl_mtp_hint = QLabel()
        self.lbl_mtp_hint.setObjectName("mutedLabel")
        self.lbl_mtp_hint.setWordWrap(False)
        mtp_row.addWidget(self.chk_mtp)
        mtp_row.addWidget(self.lbl_mtp_hint)
        mtp_row.addStretch(1)
        fl.addWidget(self.row_mtp)

        self.row_dflash2 = QWidget()
        df_row = QHBoxLayout(self.row_dflash2)
        df_row.setContentsMargins(0, 0, 0, 0)
        df_row.setSpacing(12)
        self.chk_dflash2 = QCheckBox()
        self.chk_dflash2.toggled.connect(lambda _: self._refresh_step3_live_budget())
        self.lbl_dflash2_hint = QLabel()
        self.lbl_dflash2_hint.setObjectName("mutedLabel")
        self.lbl_dflash2_hint.setWordWrap(False)
        df_row.addWidget(self.chk_dflash2)
        df_row.addWidget(self.lbl_dflash2_hint)
        df_row.addStretch(1)
        self.row_dflash2.setVisible(False)
        fl.addWidget(self.row_dflash2)

        mm_row = QHBoxLayout()
        mm_row.setSpacing(12)
        self.chk_mmproj = QCheckBox()
        self.chk_mmproj.toggled.connect(lambda _: self._on_mmproj_toggled())
        self.lbl_mmproj_hint = QLabel()
        self.lbl_mmproj_hint.setObjectName("mutedLabel")
        self.lbl_mmproj_hint.setWordWrap(False)
        mm_row.addWidget(self.chk_mmproj)
        mm_row.addWidget(self.lbl_mmproj_hint)
        mm_row.addStretch(1)
        fl.addLayout(mm_row)

        # Vision host weights (--mmproj-host-weights): only shown once Vision is checked
        self.row_mmproj_host = QWidget()
        mmh_row = QHBoxLayout(self.row_mmproj_host)
        mmh_row.setContentsMargins(26, 0, 0, 0)
        mmh_row.setSpacing(12)
        self.chk_mmproj_host = QCheckBox()
        self.chk_mmproj_host.setChecked(False)
        self.chk_mmproj_host.toggled.connect(lambda _: self._refresh_step3_live_budget())
        self.lbl_mmproj_host_hint = QLabel()
        self.lbl_mmproj_host_hint.setObjectName("mutedLabel")
        self.lbl_mmproj_host_hint.setWordWrap(False)
        mmh_row.addWidget(self.chk_mmproj_host)
        mmh_row.addWidget(self.lbl_mmproj_host_hint)
        mmh_row.addStretch(1)
        self.row_mmproj_host.setVisible(False)
        fl.addWidget(self.row_mmproj_host)
        lay.addWidget(feat_card)

        # Live VRAM / RAM Footprint Card (Step 3)
        live_card = QFrame()
        live_card.setProperty("banner", "true")
        lvl = QVBoxLayout(live_card)
        lvl.setContentsMargins(14, 10, 14, 10)
        lvl.setSpacing(6)
        self.s3_verdict_banner = BudgetVerdictBanner()
        lvl.addWidget(self.s3_verdict_banner)
        lv_hdr = QHBoxLayout()
        self.lbl_s3_live_title = QLabel()
        self.lbl_s3_live_title.setObjectName("accentLabel")
        self.badge_s3_fit = QLabel("—")
        self.badge_s3_fit.setProperty("pill", "ok")
        lv_hdr.addWidget(self.lbl_s3_live_title)
        lv_hdr.addStretch(1)
        lv_hdr.addWidget(self.badge_s3_fit)
        lvl.addLayout(lv_hdr)

        lv_grid = QGridLayout()
        lv_grid.setHorizontalSpacing(18)
        lv_grid.setVerticalSpacing(2)
        self.lbl_s3_kv_vram_cap = QLabel()
        self.lbl_s3_kv_vram_cap.setObjectName("mutedLabel")
        self.lbl_s3_kv_vram_val = QLabel("—")
        self.lbl_s3_kv_vram_val.setWordWrap(True)
        self.lbl_s3_kv_ram_cap = QLabel()
        self.lbl_s3_kv_ram_cap.setObjectName("mutedLabel")
        self.lbl_s3_kv_ram_val = QLabel("—")
        self.lbl_s3_kv_ram_val.setWordWrap(True)
        self.lbl_s3_tot_vram_cap = QLabel()
        self.lbl_s3_tot_vram_cap.setObjectName("mutedLabel")
        self.lbl_s3_tot_vram_val = QLabel("—")
        self.lbl_s3_tot_ram_cap = QLabel()
        self.lbl_s3_tot_ram_cap.setObjectName("mutedLabel")
        self.lbl_s3_tot_ram_val = QLabel("—")
        for col, (cap, val) in enumerate((
            (self.lbl_s3_kv_vram_cap, self.lbl_s3_kv_vram_val),
            (self.lbl_s3_kv_ram_cap, self.lbl_s3_kv_ram_val),
            (self.lbl_s3_tot_vram_cap, self.lbl_s3_tot_vram_val),
            (self.lbl_s3_tot_ram_cap, self.lbl_s3_tot_ram_val),
        )):
            lv_grid.addWidget(cap, 0, col)
            lv_grid.addWidget(val, 1, col)
            lv_grid.setColumnStretch(col, 1)
        lvl.addLayout(lv_grid)

        self.lbl_s3_kv_tip = QLabel("")
        self.lbl_s3_kv_tip.setObjectName("warningLabel")
        self.lbl_s3_kv_tip.setWordWrap(True)
        self.lbl_s3_kv_tip.setVisible(False)
        lvl.addWidget(self.lbl_s3_kv_tip)

        self.lbl_s3_ple_note = QLabel("")
        self.lbl_s3_ple_note.setObjectName("mutedLabel")
        self.lbl_s3_ple_note.setWordWrap(True)
        self.lbl_s3_ple_note.setVisible(False)
        lvl.addWidget(self.lbl_s3_ple_note)
        lay.addWidget(live_card)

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
        self.s4_verdict_banner = BudgetVerdictBanner()
        bl.addWidget(self.s4_verdict_banner)
        bhdr = QHBoxLayout()
        self.lbl_budget_title = QLabel()
        self.lbl_budget_title.setObjectName("accentLabel")
        self.badge_fit = QLabel("—")
        self.badge_fit.setProperty("pill", "ok")
        bhdr.addWidget(self.lbl_budget_title)
        bhdr.addStretch(1)
        bhdr.addWidget(self.badge_fit)
        bl.addLayout(bhdr)

        # Section 1 — GPU VRAM
        vrow = QHBoxLayout()
        self.lbl_b_vram = QLabel()
        self.lbl_b_vram.setMinimumWidth(116)
        self.bar_b_vram = QProgressBar()
        self.bar_b_vram.setRange(0, 100)
        self.bar_b_vram.setTextVisible(True)
        self.lbl_b_vram_val = QLabel("—")
        self.lbl_b_vram_val.setMinimumWidth(160)
        self.lbl_b_vram_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        vrow.addWidget(self.lbl_b_vram)
        vrow.addWidget(self.bar_b_vram, 1)
        vrow.addWidget(self.lbl_b_vram_val)
        bl.addLayout(vrow)

        self.lbl_b_vram_breakdown = QLabel("")
        self.lbl_b_vram_breakdown.setObjectName("mutedLabel")
        self.lbl_b_vram_breakdown.setWordWrap(True)
        bl.addWidget(self.lbl_b_vram_breakdown)

        bud_sep = QFrame()
        bud_sep.setFrameShape(QFrame.Shape.HLine)
        bud_sep.setFrameShadow(QFrame.Shadow.Plain)
        bud_sep.setFixedHeight(1)
        bud_sep.setStyleSheet("background-color: rgba(148, 163, 184, 0.22); border: none; margin: 2px 0;")
        bl.addWidget(bud_sep)

        # Section 2 — Host RAM
        rrow = QHBoxLayout()
        self.lbl_b_ram = QLabel()
        self.lbl_b_ram.setMinimumWidth(116)
        self.bar_b_ram = QProgressBar()
        self.bar_b_ram.setRange(0, 100)
        self.bar_b_ram.setTextVisible(True)
        self.lbl_b_ram_val = QLabel("—")
        self.lbl_b_ram_val.setMinimumWidth(160)
        self.lbl_b_ram_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        rrow.addWidget(self.lbl_b_ram)
        rrow.addWidget(self.bar_b_ram, 1)
        rrow.addWidget(self.lbl_b_ram_val)
        bl.addLayout(rrow)

        self.lbl_b_ram_breakdown = QLabel("")
        self.lbl_b_ram_breakdown.setObjectName("mutedLabel")
        self.lbl_b_ram_breakdown.setWordWrap(True)
        bl.addWidget(self.lbl_b_ram_breakdown)

        self.lbl_b_ple_note = QLabel("")
        self.lbl_b_ple_note.setObjectName("mutedLabel")
        self.lbl_b_ple_note.setWordWrap(True)
        self.lbl_b_ple_note.setVisible(False)
        bl.addWidget(self.lbl_b_ple_note)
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
    def _populate_model_hierarchy(self) -> None:
        complete = [m for m in self._all_models if m.complete]
        self._complete_models = complete
        self._family_groups.clear()
        self._family_order.clear()

        for m in complete:
            fam = _effective_family(m)
            edition = _effective_edition(m)
            quant = _effective_quant(m)
            if fam not in self._family_groups:
                self._family_groups[fam] = {}
                self._family_order.append(fam)
            emap = self._family_groups[fam]
            qmap = emap.setdefault(edition, {})
            if quant in qmap:
                counter = 2
                cand_q = f"{quant} (#{counter})"
                while cand_q in qmap:
                    counter += 1
                    cand_q = f"{quant} (#{counter})"
                quant = cand_q
            qmap[quant] = m

        has_any = bool(complete)
        self.step1_content_box.setVisible(has_any)
        self.box_no_models.setVisible(not has_any)

        # Rebuild family cards
        while self.family_list_layout.count():
            item = self.family_list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for btn in list(self.family_group.buttons()):
            self.family_group.removeButton(btn)
        self._family_buttons.clear()
        self._family_cards.clear()
        self._family_meta_labels.clear()

        if not has_any:
            self._selected_family = ""
            self._selected_edition = "official"
            self._selected_quant = ""
            self._selected_model = None
            self._update_next_enabled()
            return

        for fam in self._family_order:
            radio = QRadioButton(fam)
            card = _RadioOptionCard(radio)
            row = QHBoxLayout(card)
            row.setContentsMargins(12, 8, 12, 8)
            row.setSpacing(10)
            meta = QLabel("")
            meta.setObjectName("mutedLabel")
            row.addWidget(radio, 1)
            row.addWidget(meta, 0)
            self.family_group.addButton(radio)
            radio.toggled.connect(lambda checked, f=fam: self._on_family_toggled(f, checked))
            self.family_list_layout.addWidget(card)
            self._family_buttons[fam] = radio
            self._family_cards[fam] = card
            self._family_meta_labels[fam] = meta

        if self._selected_family not in self._family_groups:
            self._selected_family = self._family_order[0]
        self._update_family_meta_labels()
        self._sync_family_card_styles()
        self._sync_edition_radios()
        self._rebuild_quant_buttons()
        self._apply_selected_hierarchy_model()

    def _update_family_meta_labels(self) -> None:
        t = self._i18n.tr
        for fam in self._family_order:
            emap = self._family_groups.get(fam, {})
            entries = [m for qmap in emap.values() for m in qmap.values()]
            if not entries:
                continue
            sample = entries[0]
            is_moe = bool((sample.info and sample.info.is_moe) or ("moe" in sample.tags))
            parts = ["MoE" if is_moe else "Dense"]
            nctx = int(sample.info.context_length) if (sample.info and sample.info.context_length) else 0
            if nctx > 0:
                parts.append(t("pwiz.step1.native_ctx", ctx=_fmt_ctx_short(nctx)))
            parts.append(t("pwiz.step1.variant_count", n=len(entries)))
            lbl = self._family_meta_labels.get(fam)
            if lbl is not None:
                lbl.setText(" · ".join(parts))

    def _sync_family_card_styles(self) -> None:
        self._suppress_sync = True
        try:
            for fam, card in self._family_cards.items():
                active = fam == self._selected_family
                radio = self._family_buttons[fam]
                radio.setChecked(active)
                card.setProperty("banner", "true" if active else "false")
                card.setProperty("subcard", "false" if active else "true")
                _repolish(card)
        finally:
            self._suppress_sync = False

    def _on_family_toggled(self, fam: str, checked: bool) -> None:
        if self._suppress_sync or not checked:
            return
        if fam == self._selected_family:
            return
        self._selected_family = fam
        self._sync_family_card_styles()
        self._sync_edition_radios()
        self._rebuild_quant_buttons()
        self._apply_selected_hierarchy_model()

    def _sync_edition_radios(self) -> None:
        t = self._i18n.tr
        emap = self._family_groups.get(self._selected_family, {})
        off_quants = emap.get("official", {})
        unc_quants = emap.get("uncensored", {})
        has_off = bool(off_quants)
        has_unc = bool(unc_quants)

        if self._selected_edition == "official" and not has_off and has_unc:
            self._selected_edition = "uncensored"
        elif self._selected_edition == "uncensored" and not has_unc and has_off:
            self._selected_edition = "official"
        elif not has_off and has_unc:
            self._selected_edition = "uncensored"
        elif has_off and not has_unc:
            self._selected_edition = "official"

        self._suppress_sync = True
        try:
            self.radio_edition_official.setEnabled(has_off)
            self.card_edition_official.setEnabled(has_off)
            self.radio_edition_uncensored.setEnabled(has_unc)
            self.card_edition_uncensored.setEnabled(has_unc)
            self.lbl_edition_official_hint.setText(
                t("pwiz.step1.edition_quant_count", n=len(off_quants))
                if has_off
                else t("pwiz.step1.edition_missing")
            )
            self.lbl_edition_uncensored_hint.setText(
                t("pwiz.step1.edition_quant_count", n=len(unc_quants))
                if has_unc
                else t("pwiz.step1.edition_missing")
            )

            off_checked = has_off and self._selected_edition == "official"
            unc_checked = has_unc and self._selected_edition == "uncensored"
            self.radio_edition_official.setChecked(off_checked)
            self.radio_edition_uncensored.setChecked(unc_checked)
            self.card_edition_official.setProperty("banner", "true" if off_checked else "false")
            self.card_edition_official.setProperty("subcard", "false" if off_checked else "true")
            self.card_edition_uncensored.setProperty("banner", "true" if unc_checked else "false")
            self.card_edition_uncensored.setProperty("subcard", "false" if unc_checked else "true")
            _repolish(self.card_edition_official)
            _repolish(self.card_edition_uncensored)
        finally:
            self._suppress_sync = False

    def _on_edition_toggled(self, edition: str, checked: bool) -> None:
        if self._suppress_sync or not checked:
            return
        if edition == self._selected_edition:
            return
        self._selected_edition = edition
        self._sync_edition_radios()
        self._rebuild_quant_buttons()
        self._apply_selected_hierarchy_model()

    def _available_vram_mib_for_quant_badges(self) -> int:
        """Return total VRAM MiB of selected/detected GPUs, or 0 when using placeholder."""
        if self._using_placeholder_gpu:
            return 0
        chosen = set(self.selected_device_indices())
        devs = [d for d in self._hip_devices if d.index in chosen] if chosen else list(self._hip_devices)
        return sum(max(0, int(d.vram_total_mib or 0)) for d in devs)

    def _rebuild_quant_buttons(self) -> None:
        while self.quant_grid_layout.count():
            item = self.quant_grid_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                # Hide + detach immediately so stale buttons never overlap the new row
                # before the deferred delete runs.
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._quant_buttons.clear()

        qmap = self._family_groups.get(self._selected_family, {}).get(self._selected_edition, {})
        quants = list(qmap.keys())
        if not quants:
            self._selected_quant = ""
            return
        if self._selected_quant not in qmap:
            self._selected_quant = quants[0]

        t = self._i18n.tr
        avail_vram_mib = self._available_vram_mib_for_quant_badges()
        recs = compute_quant_recommendations(
            {q: _gpu_weight_bytes(qmap[q]) for q in quants},
            avail_vram_mib,
        )

        for idx, q in enumerate(quants):
            sample = qmap[q]
            gw_gib = _gpu_weight_bytes(sample) / (1024.0 ** 3)
            label = f"{q} ({gw_gib:.1f} GiB)"
            rec_info = recs.get(q)
            if rec_info is not None:
                speed_tag, is_rec = rec_info
                badges: list[str] = []
                if is_rec:
                    badges.append(t("pwiz.step1.quant_rec"))
                badges.append(t("pwiz.step1.quant_fast" if speed_tag == "fast" else "pwiz.step1.quant_ram"))
                label = f"{label} · {' · '.join(badges)}"
            btn = QPushButton(label)
            btn.setProperty("variant", "segment")
            btn.setProperty("active", "true" if q == self._selected_quant else "false")
            btn.setMinimumWidth(120)
            btn.clicked.connect(lambda _=False, qv=q: self._on_quant_clicked(qv))
            self._quant_buttons[q] = btn
            self.quant_grid_layout.addWidget(btn, idx // 3, idx % 3)

    def _on_quant_clicked(self, quant: str) -> None:
        if quant == self._selected_quant:
            return
        self._selected_quant = quant
        for q, btn in self._quant_buttons.items():
            btn.setProperty("active", "true" if q == self._selected_quant else "false")
            _repolish(btn)
        self._apply_selected_hierarchy_model()

    def _apply_selected_hierarchy_model(self) -> None:
        qmap = self._family_groups.get(self._selected_family, {}).get(self._selected_edition, {})
        m = qmap.get(self._selected_quant) or (next(iter(qmap.values())) if qmap else None)
        self._selected_model = m
        self._user_toggled_kv_pool = False
        self._update_selected_model_card()
        self._sync_model_dependent_defaults(force_name=False)
        if not self._user_picked_split_mode:
            self._apply_default_split_mode()
        self._sync_ctx_buttons()
        self._refresh_moe_notice()
        self._update_next_enabled()

    def _update_selected_model_card(self) -> None:
        t = self._i18n.tr
        m = self._selected_model
        if m is None:
            self.lbl_selected_model_file.setText("—")
            self.lbl_selected_model_meta.setText("—")
            self.lbl_selected_model_badges.setText("—")
            self.lbl_selected_model_ple.setVisible(False)
            return
        fam = _effective_family(m)
        ed_key = "pwiz.step1.edition_uncensored" if _effective_edition(m) == "uncensored" else "pwiz.step1.edition_official"
        ed_label = t(ed_key)
        quant = _effective_quant(m)
        title_parts = [fam, ed_label]
        if quant and quant != "DEFAULT":
            title_parts.append(quant)
        self.lbl_selected_model_file.setText(" · ".join(title_parts))
        is_moe = bool((m.info and m.info.is_moe) or ("moe" in m.tags))
        gw_gib = _gpu_weight_bytes(m) / (1024.0 ** 3)
        parts = [
            "MoE" if is_moe else "Dense",
            t("pwiz.step1.gpu_weight", gib=f"{gw_gib:.2f}"),
        ]
        nctx = int(m.info.context_length) if (m.info and m.info.context_length) else 0
        if nctx > 0:
            parts.append(t("pwiz.step1.native_ctx", ctx=_fmt_ctx_short(nctx)))
        self.lbl_selected_model_meta.setText(" · ".join(parts))

        badges: list[str] = []
        if m.mmproj_path:
            badges.append("mmproj")
        if getattr(m, "dflash2_draft_path", None):
            badges.append("DFlash2")
        elif m.mtp_draft_path or (m.info and m.info.nextn_predict_layers > 0):
            badges.append("MTP")
        self.lbl_selected_model_badges.setText(" · ".join(badges) if badges else "—")

        ple_b = int(m.info.ple_bytes) if (m.info and m.info.ple_bytes > 0) else 0
        if ple_b > 0:
            self.lbl_selected_model_ple.setText(t("pwiz.step1.ple_note", gib=f"{ple_b / (1024.0 ** 3):.2f}"))
            self.lbl_selected_model_ple.setVisible(True)
        else:
            self.lbl_selected_model_ple.setVisible(False)

    def _default_name_for_model(self, m: ModelEntry | None) -> str:
        if m is None:
            return self._i18n.tr("preset.default_name")
        fam = _effective_family(m)
        quant = _effective_quant(m)
        ed_tag = ""
        if _effective_edition(m) == "uncensored":
            ed_tag = " · " + self._i18n.tr("pwiz.step1.edition_uncensored")
        if quant and quant != "DEFAULT":
            return f"{fam} · {quant}{ed_tag}"
        return f"{fam}{ed_tag}"

    def _sync_model_dependent_defaults(self, *, force_name: bool = False) -> None:
        m = self._selected_model
        if m is not None and (force_name or not self._name_edited_by_user):
            self.edit_name.setText(self._default_name_for_model(m))

        has_dflash2_draft = bool(m and getattr(m, "dflash2_draft_path", None))
        has_mtp_draft = bool(m and m.mtp_draft_path)
        has_nextn = bool(m and m.info and m.info.nextn_predict_layers > 0)
        has_mmproj = bool(m and m.mmproj_path)

        show_dflash2 = has_dflash2_draft
        show_mtp = not show_dflash2 or has_mtp_draft or has_nextn
        self.row_dflash2.setVisible(show_dflash2)
        self.row_mtp.setVisible(show_mtp)
        self.chk_dflash2.setChecked(has_dflash2_draft)
        self.chk_mtp.setChecked((has_mtp_draft or has_nextn) and not has_dflash2_draft)
        self.chk_mmproj.setChecked(has_mmproj)
        self.chk_mmproj.setEnabled(has_mmproj)
        self._sync_mmproj_host_row()
        self._update_feature_hints()

    def _sync_mmproj_host_row(self) -> None:
        show = bool(self.chk_mmproj.isEnabled() and self.chk_mmproj.isChecked())
        self.row_mmproj_host.setVisible(show)
        self.chk_mmproj_host.setEnabled(show)

    def _on_mmproj_toggled(self) -> None:
        self._sync_mmproj_host_row()
        self._refresh_step3_live_budget()

    def _mmproj_host_effective(self) -> bool:
        return bool(self.chk_mmproj_host.isChecked() and self.chk_mmproj.isChecked() and self.chk_mmproj.isEnabled())

    def _update_feature_hints(self) -> None:
        t = self._i18n.tr
        m = self._selected_model
        if m and m.mtp_draft_path:
            self.lbl_mtp_hint.setText(t("pwiz.step3.mtp_hint_draft", name=Path(str(m.mtp_draft_path)).name))
        elif m and m.info and m.info.nextn_predict_layers > 0:
            self.lbl_mtp_hint.setText(t("pwiz.step3.mtp_hint_builtin"))
        else:
            self.lbl_mtp_hint.setText(t("pwiz.step3.mtp_hint_none"))

        if m and getattr(m, "dflash2_draft_path", None):
            self.lbl_dflash2_hint.setText(
                t("pwiz.step3.dflash2_hint_draft", name=Path(str(m.dflash2_draft_path)).name)
            )
        else:
            self.lbl_dflash2_hint.setText(t("pwiz.step3.dflash2_hint_none"))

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
        if not self._suppress_sync:
            self._user_toggled_kv_pool = False
        self._rebuild_quant_buttons()
        self._sync_parallel_mode_ui()
        self._refresh_step3_live_budget()
        self._update_next_enabled()

    def _on_kv_pool_toggled(self, _checked: bool) -> None:
        if not self._suppress_sync:
            self._user_toggled_kv_pool = True
        self._refresh_step3_live_budget()

    def _apply_default_split_mode(self) -> None:
        if not hasattr(self, "radio_sm_tensor"):
            return
        chosen = set(self.selected_device_indices())
        active_devs = [d for d in self._hip_devices if d.index in chosen]
        if len(active_devs) < 2:
            return
        m = self._selected_model
        mode, _, _ = recommended_split_mode(active_devs, m.info if m else None)
        prev = self._suppress_sync
        self._suppress_sync = True
        try:
            if mode == "layer":
                self.radio_sm_layer.setChecked(True)
            else:
                self.radio_sm_tensor.setChecked(True)
        finally:
            self._suppress_sync = prev
        self._update_parallel_card_styles()

    def _on_split_mode_toggled(self, checked: bool) -> None:
        if not checked:
            return
        if not self._suppress_sync:
            self._user_picked_split_mode = True
        self._update_parallel_card_styles()
        if not self._suppress_sync:
            self._refresh_step3_live_budget()

    def _sync_parallel_mode_ui(self) -> None:
        chosen = self.selected_device_indices()
        has_gpu = len(chosen) >= 1
        multi = len(chosen) >= 2
        self.lbl_no_gpu_warn.setVisible(not has_gpu)
        self.card_single_gpu.setVisible(not multi and has_gpu)
        self.card_sm_tensor.setVisible(multi)
        self.card_sm_layer.setVisible(multi)
        prev = self._suppress_sync
        self._suppress_sync = True
        try:
            if not multi:
                self.radio_sm_none.setChecked(True)
            elif not self._user_picked_split_mode or (
                not self.radio_sm_tensor.isChecked() and not self.radio_sm_layer.isChecked()
            ):
                active_devs = [d for d in self._hip_devices if d.index in set(chosen)]
                m = self._selected_model
                mode, _, _ = recommended_split_mode(active_devs, m.info if m else None)
                if mode == "layer":
                    self.radio_sm_layer.setChecked(True)
                else:
                    self.radio_sm_tensor.setChecked(True)
        finally:
            self._suppress_sync = prev
        self._update_parallel_card_styles()

    def _update_parallel_card_styles(self) -> None:
        is_tensor = self.radio_sm_tensor.isChecked()
        self.card_sm_tensor.setProperty("banner", "true" if is_tensor else "false")
        self.card_sm_tensor.setProperty("subcard", "false" if is_tensor else "true")
        self.card_sm_layer.setProperty("banner", "true" if not is_tensor else "false")
        self.card_sm_layer.setProperty("subcard", "false" if not is_tensor else "true")
        _repolish(self.card_sm_tensor)
        _repolish(self.card_sm_layer)

    def _build_step3_budget_config(self) -> tuple[list[HipDevice], LaunchConfig | None]:
        m = self._selected_model
        if m is None:
            return [], None
        chosen = set(self.selected_device_indices())
        active_devs = [d for d in self._hip_devices if d.index in chosen] if chosen else list(self._hip_devices)
        n_slots = int(self.spin_np.value())
        df_path = str(m.dflash2_draft_path) if getattr(m, "dflash2_draft_path", None) else ""
        use_df = bool(self.chk_dflash2.isChecked() and df_path)
        use_mtp = bool(self.chk_mtp.isChecked() and not use_df)
        cfg = LaunchConfig(
            model_path=str(m.primary_path),
            selected_devices=sorted(d.index for d in active_devs),
            split_mode=self._selected_split_mode(),  # type: ignore[arg-type]
            context_size=int(self.spin_ctx.value()),
            kv_quant=str(self.combo_kv.currentData() or "k8v4"),  # type: ignore[arg-type]
            flash_attn=True,
            n_parallel=n_slots,
            kv_unified=bool(self.chk_kv_unified.isChecked() and n_slots > 1),
            kv_attendance_pool=bool(self.chk_kv_pool.isChecked()),
            use_mtp=use_mtp,
            mtp_draft_path=str(m.mtp_draft_path) if m.mtp_draft_path else "",
            use_dflash2=use_df,
            dflash2_draft_path=df_path if use_df else "",
            use_mmproj=bool(self.chk_mmproj.isChecked() and m.mmproj_path),
            mmproj_path=str(m.mmproj_path) if m.mmproj_path else "",
            mmproj_host_weights=self._mmproj_host_effective(),
        )
        return active_devs, cfg

    def _model_exceeds_selected_vram(self) -> bool:
        m = self._selected_model
        if m is None or not self.selected_device_indices():
            return False
        active_devs, cfg = self._build_step3_budget_config()
        if cfg is None or not active_devs or sum(max(0, int(d.vram_total_mib or 0)) for d in active_devs) <= 0:
            return False
        budget = estimate_vram_budget(
            cfg,
            active_devs,
            m.info,
            host_ram_available_mib=self._host_ram_available_mib,
        )
        return budget.estimated_total_mib > budget.usable_vram_mib

    def _refresh_step3_live_budget(self) -> None:
        if not hasattr(self, "lbl_s3_kv_vram_val"):
            return
        t = self._i18n.tr
        is_zh = self._i18n.language != "en"
        m = self._selected_model
        active_devs, cfg = self._build_step3_budget_config()
        if m is None or cfg is None:
            self.chk_kv_pool.setEnabled(False)
            self.lbl_kv_pool_hint.setText(t("pwiz.step3.kv_pool_hint"))
            return
        budget_base = estimate_vram_budget(
            replace(cfg, kv_attendance_pool=False),
            active_devs,
            m.info,
            host_ram_available_mib=self._host_ram_available_mib,
        )
        auto_pool, weight_pct = should_auto_enable_kv_pool(budget_base)
        if not self._user_toggled_kv_pool:
            desired_pool = bool(auto_pool)
            if self.chk_kv_pool.isChecked() != desired_pool:
                prev_sup = self._suppress_sync
                self._suppress_sync = True
                try:
                    self.chk_kv_pool.setChecked(desired_pool)
                finally:
                    self._suppress_sync = prev_sup
                cfg = replace(cfg, kv_attendance_pool=desired_pool)

        if cfg.kv_attendance_pool:
            budget = estimate_vram_budget(
                cfg,
                active_devs,
                m.info,
                host_ram_available_mib=self._host_ram_available_mib,
            )
        else:
            budget = budget_base

        self.chk_kv_pool.setEnabled(budget.kv_pool_eligible)
        if budget.kv_pool_eligible:
            if auto_pool and self.chk_kv_pool.isChecked():
                self.lbl_kv_pool_hint.setText(t("pwiz.step3.kv_pool_auto_hint", pct=weight_pct))
            else:
                self.lbl_kv_pool_hint.setText(t("pwiz.step3.kv_pool_hint"))
        else:
            reason = budget.kv_pool_reason_zh if is_zh else budget.kv_pool_reason_en
            self.lbl_kv_pool_hint.setText(reason or t("pwiz.step3.kv_pool_hint"))

        self.s3_verdict_banner.update_verdict(budget, t)
        fit_txt, fit_tone = resolve_fit_badge(budget, t)
        self.badge_s3_fit.setText(fit_txt)
        self.badge_s3_fit.setProperty("pill", fit_tone)
        _repolish(self.badge_s3_fit)

        pool_hot_vram_mib = 0
        if budget.kv_pool_eligible and not budget.kv_pool_active:
            _, pool_hot_vram_mib, _, _ = evaluate_kv_attendance_pool(cfg, active_devs, m.info)
        kv_vram_txt, kv_ram_txt, kv_tip = format_kv_live_readout(
            budget,
            n_slots=cfg.n_parallel,
            ctx_size=cfg.context_size,
            is_zh=is_zh,
            pool_hot_vram_mib=pool_hot_vram_mib,
        )
        self.lbl_s3_kv_vram_val.setText(kv_vram_txt)
        self.lbl_s3_kv_ram_val.setText(kv_ram_txt)
        self.lbl_s3_kv_tip.setObjectName("errorLabel" if budget.host_ram_overflow else "warningLabel")
        _repolish(self.lbl_s3_kv_tip)
        self.lbl_s3_kv_tip.setText(kv_tip)
        self.lbl_s3_kv_tip.setVisible(bool(kv_tip))
        tot_v = max(0, budget.usable_vram_mib)
        self.lbl_s3_tot_vram_val.setText(
            f"{budget.estimated_total_mib / 1024.0:.1f} / {tot_v / 1024.0:.1f} GiB" if tot_v > 0 else _fmt_mib(budget.estimated_total_mib)
        )
        locked_ram_mib = budget.kv_ram_mib + budget.estimated_host_spill_mib + budget.mmproj_host_mib
        ram_avail_gib = (budget.host_ram_available_mib / 1024.0) if budget.host_ram_available_mib > 0 else 0.0
        if ram_avail_gib > 0:
            lme_tag = f" (-lme {budget.recommended_lme_gib}G)" if budget.recommended_lme_gib else ""
            self.lbl_s3_tot_ram_val.setText(f"{locked_ram_mib / 1024.0:.1f} / {ram_avail_gib:.1f} GiB{lme_tag}")
        else:
            self.lbl_s3_tot_ram_val.setText(_fmt_mib(locked_ram_mib))

        if budget.ple_host_mib > 0:
            self.lbl_s3_ple_note.setText(t("pwiz.step4.ple_note", gib=f"{budget.ple_host_mib / 1024.0:.2f}"))
            self.lbl_s3_ple_note.setVisible(True)
        else:
            self.lbl_s3_ple_note.setVisible(False)
        self._refresh_moe_notice()

    def _is_selected_moe(self) -> bool:
        m = self._selected_model
        return bool(m and ((m.info and m.info.is_moe) or ("moe" in m.tags)))

    def _refresh_moe_notice(self) -> None:
        show = self._is_selected_moe() and self._model_exceeds_selected_vram()
        self.box_moe_notice.setVisible(show)

    # ---- Step 3 logic ----
    def _selected_native_ctx(self) -> int:
        m = self._selected_model
        if m and m.info and m.info.context_length and m.info.context_length > 0:
            return int(m.info.context_length)
        return 0

    def _set_ctx_value(self, value: int) -> None:
        self.spin_ctx.setValue(int(value))
        self._sync_ctx_buttons()

    def _sync_ctx_buttons(self) -> None:
        t = self._i18n.tr
        cur = int(self.spin_ctx.value())
        native_ctx = self._selected_native_ctx()
        label_map = dict(_CTX_PRESETS)
        for val, btn in self._ctx_buttons.items():
            base_lbl = label_map.get(val, _fmt_ctx_short(val))
            if native_ctx > 0 and val > native_ctx:
                factor_str = f"{val / float(native_ctx):g}"
                btn.setText(t("pwiz.step3.ctx_ext_badge", label=base_lbl, factor=factor_str))
            else:
                btn.setText(base_lbl)
            btn.setProperty("active", "true" if cur == val else "false")
            _repolish(btn)

        if native_ctx > 0 and cur > native_ctx:
            factor_str = f"{cur / float(native_ctx):g}"
            self.lbl_yarn_notice.setText(
                t("pwiz.step3.yarn_notice", native=_fmt_ctx_short(native_ctx), factor=factor_str)
            )
            self.box_yarn_notice.setVisible(True)
        else:
            self.box_yarn_notice.setVisible(False)
        self._refresh_step3_live_budget()

    def _set_slot_value(self, value: int) -> None:
        self.spin_np.setValue(int(value))
        self._sync_slot_buttons()

    def _sync_slot_buttons(self) -> None:
        cur = int(self.spin_np.value())
        for val, btn in self._slot_buttons.items():
            btn.setProperty("active", "true" if cur == val else "false")
            _repolish(btn)
        self._sync_kv_unified_ui()

    def _sync_kv_unified_ui(self) -> None:
        t = self._i18n.tr
        multi = int(self.spin_np.value()) > 1
        self.chk_kv_unified.setEnabled(multi)
        shared = multi and self.chk_kv_unified.isChecked()
        self.lbl_kv_unified_hint.setText(
            t("pwiz.step3.kv_unified_shared_inline" if shared else "pwiz.step3.kv_unified_dedicated_inline")
        )
        self._refresh_step3_live_budget()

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
        df_path = str(m.dflash2_draft_path) if (m and getattr(m, "dflash2_draft_path", None)) else ""
        use_dflash2 = bool(self.chk_dflash2.isChecked() and df_path)
        use_mtp = bool(self.chk_mtp.isChecked() and not use_dflash2)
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
            "use_dflash2": use_dflash2,
            "dflash2_draft_path": df_path if use_dflash2 else "",
            "dflash2_n_max": 0,
            "auto_dflash2": use_dflash2,
            "use_mmproj": use_mmproj,
            "mmproj_path": mmproj_path,
            "mmproj_host_weights": bool(use_mmproj and self._mmproj_host_effective()),
            "auto_mtp": False,
            "context_size": int(self.spin_ctx.value()),
            "kv_quant": str(self.combo_kv.currentData() or "k8v4"),
            "flash_attn": True,
            "n_parallel": int(self.spin_np.value()),
            "kv_unified": bool(self.chk_kv_unified.isChecked() and int(self.spin_np.value()) > 1),
            "kv_attendance_pool": bool(self.chk_kv_pool.isChecked() and self.chk_kv_pool.isEnabled()),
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
            use_dflash2=bool(cfg.get("use_dflash2", False)),
            dflash2_draft_path=str(cfg.get("dflash2_draft_path") or ""),
            dflash2_n_max=int(cfg.get("dflash2_n_max") or 0),
            use_mmproj=bool(cfg["use_mmproj"]),
            mmproj_path=cfg["mmproj_path"],
            mmproj_host_weights=bool(cfg.get("mmproj_host_weights", False)),
            context_size=int(cfg["context_size"]),
            kv_quant=cfg["kv_quant"],  # type: ignore[arg-type]
            flash_attn=bool(cfg["flash_attn"]),
            batch_size=int(cfg["batch_size"]),
            ubatch_size=int(cfg["ubatch_size"]),
            n_parallel=int(cfg["n_parallel"]),
            kv_unified=bool(cfg.get("kv_unified", False)),
            kv_attendance_pool=bool(cfg.get("kv_attendance_pool", False)),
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
        is_zh = self._i18n.language != "en"
        self.s4_verdict_banner.update_verdict(b, t)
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
        locked_mib = b.kv_ram_mib + b.estimated_host_spill_mib + b.mmproj_host_mib
        locked_gib = locked_mib / 1024.0
        lme_rec = f" · -lme {b.recommended_lme_gib} GiB" if b.recommended_lme_gib else ""
        ram_pct, ram_tone = compute_bar_pct_and_tone(locked_mib, ram_avail, normal_tone="info")
        self.bar_b_ram.setValue(ram_pct)
        self.bar_b_ram.setProperty("tone", ram_tone)
        _repolish(self.bar_b_ram)
        if locked_mib <= 0:
            self.lbl_b_ram_val.setText(t("pwiz.step4.lme_zero"))
        else:
            self.lbl_b_ram_val.setText(f"{locked_gib:.1f} / {ram_avail / 1024.0:.1f} GiB{lme_rec}")

        vram_bd, ram_bd = format_budget_breakdowns(
            b,
            n_slots=int(self.spin_np.value()),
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
        elif self._step == 2:
            self._refresh_step3_live_budget()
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
        self.lbl_family_group.setText(t("pwiz.step1.family_group"))
        self.lbl_quant_group.setText(t("pwiz.step1.quant_group"))
        self.lbl_edition_group.setText(t("pwiz.step1.edition_group"))
        self.radio_edition_official.setText(t("pwiz.step1.edition_official"))
        self.radio_edition_official.setToolTip(t("wizard.step2.edition.official_tip"))
        self.radio_edition_uncensored.setText(t("pwiz.step1.edition_uncensored"))
        self.radio_edition_uncensored.setToolTip(t("wizard.step2.edition.uncensored_tip"))
        self.lbl_selected_model_cap.setText(t("pwiz.step1.selected_title"))
        self.lbl_no_models_title.setText(t("pwiz.step1.empty_title"))
        self.lbl_no_models_desc.setText(t("pwiz.step1.empty_desc"))
        self._update_family_meta_labels()
        self._sync_edition_radios()
        self._rebuild_quant_buttons()
        self._update_selected_model_card()

        # Step 2
        self.s2_title.setText(t("pwiz.step2.title"))
        self.s2_desc.setText(t("pwiz.step2.desc"))
        self.btn_refresh_gpu.setText(t("run.gpu.refresh"))
        self.btn_refresh_gpu.setToolTip(t("editor.tip.refresh_gpu"))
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
        self.lbl_moe_auto_notice.setToolTip(t("pwiz.step2.moe_auto_notice.tip"))
        self.box_moe_notice.setToolTip(t("pwiz.step2.moe_auto_notice.tip"))
        self._update_gpu_fallback_note()

        # Step 3
        self.s3_title.setText(t("pwiz.step3.title"))
        self.s3_desc.setText(t("pwiz.step3.desc"))
        self.lbl_ctx_group.setText(t("pwiz.step3.ctx_group"))
        self.lbl_ctx_group.setToolTip(t("pwiz.step3.ctx_group.tip"))
        self.spin_ctx.setToolTip(t("pwiz.step3.ctx_group.tip"))
        self.lbl_kv_quant.setText(t("pwiz.step3.kv_quant_label"))
        self.combo_kv.setToolTip(t("pwiz.step3.kv_quant.tip"))
        kv_labels = {
            "fp16": t("pwiz.step3.kv_fp16"),
            "k8v8": t("pwiz.step3.kv_k8v8"),
            "k8v4": t("pwiz.step3.kv_k8v4"),
            "k4v4": t("pwiz.step3.kv_k4v4"),
        }
        for idx, q in enumerate(_KV_QUANTS):
            self.combo_kv.setItemText(idx, kv_labels.get(q, q))
        self.lbl_slot_group.setText(t("pwiz.step3.slot_group"))
        self.lbl_slot_group.setToolTip(t("pwiz.step3.slot_group.tip"))
        self.spin_np.setToolTip(t("pwiz.step3.slot_group.tip"))
        for n, btn in self._slot_buttons.items():
            key = "pwiz.step3.slot_btn_1" if n == 1 else "pwiz.step3.slot_btn"
            btn.setText(t(key, n=n))
            btn.setToolTip(t("pwiz.step3.slot_group.tip"))
        self.chk_kv_unified.setText(t("pwiz.step3.kv_unified_label"))
        self.chk_kv_unified.setToolTip(t("pwiz.step3.kv_unified.tip"))
        self.chk_kv_pool.setText(t("pwiz.step3.kv_pool_label"))
        self.chk_kv_pool.setToolTip(t("pwiz.step3.kv_pool.tip"))
        self.lbl_s3_live_title.setText(t("pwiz.step3.live_card_title"))
        self.lbl_s3_kv_vram_cap.setText(t("pwiz.step3.live_kv_vram"))
        self.lbl_s3_kv_ram_cap.setText(t("pwiz.step3.live_kv_ram"))
        self.lbl_s3_tot_vram_cap.setText(t("pwiz.step3.live_total_vram"))
        self.lbl_s3_tot_ram_cap.setText(t("pwiz.step3.live_total_ram"))
        self.lbl_feat_group.setText(t("pwiz.step3.feat_group"))
        self.chk_mtp.setText(t("pwiz.step3.mtp_label"))
        self.chk_mtp.setToolTip(t("pwiz.step3.mtp.tip"))
        self.chk_dflash2.setText(t("pwiz.step3.dflash2_label"))
        self.chk_dflash2.setToolTip(t("pwiz.step3.dflash2.tip"))
        self.chk_mmproj.setText(t("pwiz.step3.mmproj_label"))
        self.chk_mmproj.setToolTip(t("pwiz.step3.mmproj.tip"))
        mmh_mib = CalibrationConstants().mmproj_host_weights_vram_mib
        self.chk_mmproj_host.setText(t("opt.mmproj_host.label"))
        self.chk_mmproj_host.setToolTip(t("opt.mmproj_host.tip", mib=mmh_mib))
        self.lbl_mmproj_host_hint.setText(t("opt.mmproj_host.hint", mib=mmh_mib))
        self._sync_ctx_buttons()
        self._sync_kv_unified_ui()
        self._refresh_step3_live_budget()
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
