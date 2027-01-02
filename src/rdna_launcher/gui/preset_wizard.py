"""Single-page One-Click Auto-Fit Preset Wizard with collapsible Advanced Options drawer."""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont, QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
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
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.presets import (
    LauncherPreset,
    normalize_preset_config,
)
from ..derive.budget import (
    estimate_vram_budget,
    evaluate_kv_attendance_pool,
    should_auto_enable_kv_pool,
)
from ..derive.calibration import normalize_kv_tier_code
from ..derive.oracle_bridge import OracleResult, run_config_oracle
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
_SLOT_PRESETS: tuple[int, ...] = (1, 2, 4, 8)
_GOAL_PRESETS: tuple[tuple[str, str], ...] = (
    ("balanced", "pwiz.goal.balanced"),
    ("throughput", "pwiz.goal.throughput"),
    ("low-mem", "pwiz.goal.low_mem"),
    ("latency", "pwiz.goal.latency"),
)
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
        per_slot_str = _fmt_mib(int(round(budget.kv_ram_mib / float(slots)))) if budget.kv_ram_mib else _fmt_mib(int(round(budget.kv_vram_mib / float(slots))))
        kv_vram = (
            f"{_fmt_mib(budget.kv_vram_mib)}（{slots} 槽独享 × {per_slot_str}）"
            if is_zh
            else f"{_fmt_mib(budget.kv_vram_mib)} ({slots} slots × {per_slot_str})"
        )
        tip = ""
        if budget.kv_vram_mib >= 16384:
            if budget.kv_pool_eligible and pool_hot_vram_mib > 0:
                tip = (
                    f"提示：当前 {slots} 个对话各自独享完整上下文；勾选「多个对话共享同一份上下文内存（省显存）」可降至 {per_slot_str}，"
                    f"开启「把上下文放到内存里（省显存）」显存可降至 ~{int(pool_hot_vram_mib)} MiB"
                    if is_zh
                    else f"Tip: {slots} dedicated chats each reserve full context; check 'Share one context memory pool' "
                    f"to drop to {per_slot_str}, or enable 'Keep context in system RAM' to drop VRAM to ~{int(pool_hot_vram_mib)} MiB"
                )
            else:
                tip = (
                    f"提示：当前 {slots} 个对话各自独享完整上下文；勾选「多个对话共享同一份上下文内存（省显存）」可降至 {per_slot_str}"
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

    if budget.kv_ram_mib <= 0 and budget.mmproj_host_mib <= 0 and not (budget.estimated_host_spill_mib > 0 and budget.moe_spill_active):
        if budget.fit_mode == "oom_risk" and budget.estimated_host_spill_mib > 0:
            ram_breakdown = tr("pwiz.step4.ram_breakdown_oom_non_moe")
        else:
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
        if budget.estimated_host_spill_mib > 0 and budget.moe_spill_active:
            ram_parts.append(tr("pwiz.step4.ram_spill_part", spill=_fmt_mib(budget.estimated_host_spill_mib)))
        if budget.mmproj_host_mib > 0:
            ram_parts.append(tr("pwiz.step4.ram_mmproj_part", mib=_fmt_mib(budget.mmproj_host_mib)))
        ram_breakdown = tr("pwiz.step4.ram_breakdown", items=" · ".join(ram_parts))

    return vram_breakdown, ram_breakdown


def format_oracle_verdict(verdict: str, tr: Callable[..., str]) -> str:
    """Map an Oracle verdict token to a localized user-facing label."""
    v = str(verdict or "UNKNOWN").strip().upper()
    if v == "OK":
        return tr("oracle.verdict.ok")
    if v == "WARN_TIGHT":
        return tr("oracle.verdict.warn_tight")
    if v == "OOM_RISK":
        return tr("oracle.verdict.oom_risk")
    return tr("oracle.verdict.unknown")


def oracle_status_object_name(verdict: str, banner_tone: str) -> str:
    """Align top Oracle status color with the worse of Oracle verdict and budget banner tone."""
    v = str(verdict or "UNKNOWN").strip().upper()
    if v == "OOM_RISK" or banner_tone == "error":
        return "errorLabel"
    if v in ("WARN_TIGHT", "UNKNOWN") or banner_tone == "warn":
        return "warningLabel"
    return "okLabel"


def _localize_oracle_decision(flag: str, value: str, reason: str, *, is_zh: bool) -> str:
    if not is_zh:
        return reason
    f = (flag or "").strip()
    fl = f.lower()
    rl = (reason or "").lower()
    if f == "active_gpus":
        return (
            f"实际启用 {value} 张显卡：已自动排除驱动枚举但当前交付版未验证为拆分节点的集成核显（仅 gfx1151 已验证），"
            "该核显不参与显存预算、多卡拆分或 UMA 拒绝判定。"
        )
    if f == "-sm":
        if "tensor" in value:
            return f"多卡显存充裕，启用张量并行（-sm tensor）以提升吞吐。"
        if "layer" in value:
            return f"按层切分（-sm layer）以兼顾多卡兼容性与稳定性。"
        return f"单卡运行，无需多卡切分。"
    if f == "-ts":
        return f"按显卡可用显存比例分配权重切分：{value}。"
    if f == "-cmoe":
        return f"显存容纳不下全部专家权重，启用动态 MoE 缓存（-cmoe，缓存 {value}）并将冷专家卸载至内存。"
    if f == "-ncmoe":
        return f"内存较紧张，启用尾部固定层卸载（-ncmoe / 缓存 {value}）以控制主机内存占用。"
    if f == "--moe-cache-mib":
        return f"专家 L1 GPU 缓存设为 {value} MiB。"
    if f == "-lme":
        if "default" in value.lower() or "omitted" in value.lower():
            return "专家溢出量较小（< 1 GiB），保留引擎默认锁页内存上限。"
        return f"将主机锁页专家池限制在 {value} GiB，防止 Windows WDDM 提交内存耗尽或系统抖动。"
    if f in ("MOE_CPU_MISS_POOL",):
        if value == "auto":
            return "满足 RDNA4 MoE 溢出与精确量化条件，启用 CPU 专家未命中池加速（auto）。"
        return "未启用 CPU 专家未命中池（保持关闭以确保数值与性能稳定）。"
    if f == "MOE_EXPERT_HEATMAP":
        return "MoE 溢出期间启用专家热度统计，便于优化后续缓存命中率。"
    if f in ("-ctk/-ctv", "-ctk / -ctv"):
        return f"KV 缓存量化设为 {value}，平衡显存占用与长上下文质量。"
    if f == "--kv-unified":
        return "多槽位启用共享 KV 池（-kvu），减少重复上下文显存占用。"
    if f == "--kv-attendance-pool":
        return "将上下文 KV 分页到系统内存以释放显存余量。"
    if f == "-b / -ub":
        return f"逻辑批大小与物理微批大小设为 {value}。"
    if f == "-t":
        return f"限制 CPU 推理线程数为 {value}，为 GPU 中断预留核心。"
    if f == "--lazy-mode":
        if value == "off":
            return "关闭 mmap 懒加载，避免冷缺页抖动。"
        return "开启 mmap 懒加载，降低初始内存提交压力。"
    if "LLAMA_SERVER_PREFILL_SRTF" in f:
        return (
            "多槽位低延迟模式：关闭提示检查点（-ctxcp 0）与预填充占空比限流（DUTY=0），"
            "并启用 r746 短任务优先预填充调度（SRTF=1；权衡：禁用服务端上下文检查点，同时避免近尾检查点拆分）。"
        )
    if "LLAMA_SERVER_PREFILL_DUTY" in f:
        return "多槽位低延迟模式：关闭提示检查点（-ctxcp 0）与预填充占空比限流（DUTY=0）。"
    if f == "--mmproj":
        if "host ram" in rl or "offloaded" in rl:
            return "视觉投影权重卸载到系统内存，仅在显存保留工作缓冲。"
        return "已在显存预算中预留视觉投影（mmproj）开销。"
    if f == "--mmproj-host-weights":
        return "显存紧张，已将视觉投影权重放至系统内存。"
    if f == "--spec-draft-model / --spec-type":
        if "draft-dflash2" in value:
            return "挂载 DFlash2 草稿模型（--spec-type draft-dflash2）。"
        if "draft-mtp-adaptive" in value:
            return "挂载外部 MTP 草稿模型（--spec-type draft-mtp-adaptive）。"
        if "draft-mtp" in value:
            return "挂载外部 MTP 草稿模型（--spec-type draft-mtp）。"
    return reason


def _localize_oracle_warning(warning: str, *, is_zh: bool) -> str:
    if not is_zh:
        return warning
    wl = (warning or "").lower()
    if warning.startswith("OOM_RISK:"):
        return "显存不足风险：" + (
            warning.replace("OOM_RISK: VRAM deficit of", "显存缺口约")
            .replace("usable", "可用")
            .replace("required", "需要")
            .replace("Mitigations:", "建议：")
            .replace("reduce --ctx (currently", "缩短上下文（当前")
            .replace("use --kv-quant k8v4 (or k4v4)", "降低 KV 量化至 k8v4 或 k4v4")
            .replace("reduce --slots to 1 (currently", "将并发槽位降为 1（当前")
            .replace("enable --kv-attendance-pool on for qwen4exp", "对 qwen4exp 开启上下文内存分页")
            .replace(")", "）")
            .replace("(", "（")
            .replace(";", "；")
            .replace(",", "，")
        )
    if "excluded from the active" in wl:
        m = re.search(r"Integrated device\(s\)\s+(.+?)\s+are enumerated", warning)
        detail = f"（{m.group(1)}）" if m else ""
        return (
            f"已自动排除未验证的集成核显{detail}（当前交付版仅验证 gfx1151 作为核显拆分节点）："
            "已从本次推荐与选卡中移除，不会计入显存或触发 UMA 卸载拒绝。"
        )
    if "host ram overflow risk" in wl:
        return "主机内存溢出风险：估算溢出 + PLE + 视觉权重超过可用系统内存，可能触发系统换页导致显著降速。"
    if "wddm shared-memory risk" in wl:
        return "Windows WDDM 共享内存风险：主机溢出接近或超过安全锁页上限，已限制 -lme 防止提交内存耗尽。"
    if "mixed routed expert quants detected" in wl:
        return "检测到混合专家量化：部分量化专家会回退通用 CPU 内核，可能带来轻微精度波动。"
    if "does not yet have exact cpu-gpu parity" in wl:
        return "当前主导专家量化暂未列入精确 CPU-GPU 一致性集合，已默认关闭 CPU 未命中池。"
    return warning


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


def _make_summary_tile(caption: str = "") -> tuple[QFrame, QLabel, QLabel]:
    frame = QFrame()
    frame.setProperty("subcard", "true")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(10, 7, 10, 7)
    lay.setSpacing(2)
    cap = QLabel(caption)
    cap.setObjectName("mutedLabel")
    val = QLabel("—")
    val.setWordWrap(True)
    lay.addWidget(cap)
    lay.addWidget(val)
    return frame, cap, val


class PresetWizardDialog(QDialog):
    """Single-page modal wizard: Core Options + One-Click Oracle Auto-Fit + Collapsible Advanced."""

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

        self._name_edited_by_user = False
        self._manual_override = False
        self._user_toggled_kv_pool = False
        self._suppress_sync = False

        self._selected_goal = "balanced"
        self._oracle_result: OracleResult | None = None
        self._oracle_excluded_indices: set[int] = set()
        self._oracle_status_state: tuple[str, dict[str, Any]] | None = None
        self._extra_env: dict[str, str] = {}
        self._extra_args: list[str] = []
        self._heatmap_mode = "on"
        self._heatmap_dir = default_heatmap_dir
        self._expert_seed = "auto"
        self._preset_hint = "rdna_auto"
        self._mtp_adaptive = True
        self._oracle_managed_multislot_keys: list[str] = []

        self._all_models: list[ModelEntry] = list(models or [])
        self._complete_models: list[ModelEntry] = [m for m in self._all_models if m.complete]
        self._selected_model: ModelEntry | None = None
        self._selected_family: str = ""
        self._selected_edition: str = "official"
        self._selected_quant: str = ""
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
        self._goal_buttons: dict[str, QPushButton] = {}
        self._current_plan: DerivedPlan | None = None
        self.result_preset: LauncherPreset | None = None
        self.open_in_editor: bool = False

        self.setObjectName("presetWizardDialog")
        self.setWindowIcon(create_app_icon("idle"))
        self.resize(980, 790)
        self.setMinimumSize(840, 620)
        self.setModal(True)

        self._build_ui()
        self._rebuild_gpu_checkboxes()
        self._populate_model_hierarchy()
        self._sync_model_dependent_defaults(force_name=True)
        self._sync_ctx_buttons(trigger_fit=False)
        self._sync_slot_buttons(trigger_fit=False)
        self._sync_goal_buttons()
        self.retranslate()
        self.apply_auto_fit(clear_overrides=True)
        self._lang_conn = self._i18n.language_changed.connect(self._on_language_changed)
        apply_win11_titlebar_theme(self, dark=self._dark_theme)

    # ---- Lifecycle ----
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

    # ---- Public API ----
    @property
    def current_oracle_result(self) -> OracleResult | None:
        return self._oracle_result

    @property
    def current_plan(self) -> DerivedPlan | None:
        return self._current_plan

    @property
    def manual_override_active(self) -> bool:
        return self._manual_override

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
        return sorted(dev.index for dev, chk in self._gpu_checks if chk.isChecked())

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
        if not self._manual_override:
            self.apply_auto_fit(clear_overrides=True)
        else:
            self._refresh_live_plan_and_summary()

    def set_detected_gpus(self, gpus: list[DetectedAmdGpu]) -> None:
        self._detected_gpus = list(gpus)
        if (self._using_dxgi_fallback or self._using_placeholder_gpu) and self._detected_gpus:
            prev = set(self.selected_device_indices())
            self._hip_devices = _detected_to_hip_devices(self._detected_gpus)
            self._using_dxgi_fallback = True
            self._using_placeholder_gpu = False
            self._rebuild_gpu_checkboxes(preselect=prev or None)
            self._rebuild_quant_buttons()
            if not self._manual_override:
                self.apply_auto_fit(clear_overrides=True)
            else:
                self._refresh_live_plan_and_summary()

    def set_advanced_expanded(self, expanded: bool) -> None:
        exp = bool(expanded)
        if self.btn_toggle_advanced.isChecked() != exp:
            self.btn_toggle_advanced.blockSignals(True)
            self.btn_toggle_advanced.setChecked(exp)
            self.btn_toggle_advanced.blockSignals(False)
        self.advanced_body.setVisible(exp)
        self.btn_toggle_advanced.setText(
            self._i18n.tr("pwiz.adv.toggle_hide" if exp else "pwiz.adv.toggle_show")
        )

    # ---- UI Construction ----
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Elevated header banner
        self.header_frame = QFrame()
        self.header_frame.setObjectName("wizardHeader")
        hdr = QHBoxLayout(self.header_frame)
        hdr.setContentsMargins(22, 12, 22, 12)
        hdr.setSpacing(12)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(create_app_icon("running").pixmap(36, 36))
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

        # Single scrollable page
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        root = QVBoxLayout(body)
        root.setContentsMargins(20, 12, 20, 14)
        root.setSpacing(12)

        root.addWidget(self._build_core_options_card())
        root.addWidget(self._build_summary_card())
        root.addWidget(self._build_advanced_drawer())
        root.addStretch(1)

        self.scroll.setWidget(body)
        outer.addWidget(self.scroll, 1)

        # Elevated footer action bar
        self.footer_frame = QFrame()
        self.footer_frame.setObjectName("wizardFooter")
        nav = QHBoxLayout(self.footer_frame)
        nav.setContentsMargins(22, 10, 22, 10)
        nav.setSpacing(10)
        self.btn_cancel = QPushButton()
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_save_and_edit = QPushButton()
        self.btn_save_and_edit.setProperty("variant", "secondary")
        self.btn_save_and_edit.clicked.connect(lambda: self._on_save(open_editor=True))
        self.btn_save = QPushButton()
        self.btn_save.setProperty("variant", "primary")
        self.btn_save.clicked.connect(lambda: self._on_save(open_editor=False))
        nav.addWidget(self.btn_cancel)
        nav.addStretch(1)
        nav.addWidget(self.btn_save_and_edit)
        nav.addWidget(self.btn_save)
        outer.addWidget(self.footer_frame)

    def _build_core_options_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("card", "true")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(10)

        # Empty-models state
        self.box_no_models = QFrame()
        self.box_no_models.setProperty("subcard", "guide")
        nml = QVBoxLayout(self.box_no_models)
        nml.setContentsMargins(20, 24, 20, 24)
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
        lay.addWidget(self.box_no_models)

        self.core_content_box = QWidget()
        cl = QVBoxLayout(self.core_content_box)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(10)

        # Preset name + prominent Auto-Fit button
        top_row = QHBoxLayout()
        top_row.setSpacing(10)
        self.lbl_preset_name = QLabel()
        self.lbl_preset_name.setObjectName("cardTitle")
        self.edit_name = QLineEdit()
        self.edit_name.textEdited.connect(lambda _: setattr(self, "_name_edited_by_user", True))
        self.btn_auto_fit = QPushButton()
        self.btn_auto_fit.setProperty("variant", "primary")
        self.btn_auto_fit.setMinimumHeight(34)
        self.btn_auto_fit.setMinimumWidth(160)
        self.btn_auto_fit.clicked.connect(lambda: self.apply_auto_fit(clear_overrides=True))
        top_row.addWidget(self.lbl_preset_name)
        top_row.addWidget(self.edit_name, 1)
        top_row.addWidget(self.btn_auto_fit)
        cl.addLayout(top_row)

        self.lbl_oracle_status = QLabel("")
        self.lbl_oracle_status.setObjectName("mutedLabel")
        self.lbl_oracle_status.setWordWrap(True)
        cl.addWidget(self.lbl_oracle_status)

        # Model hierarchy: Family + Edition + Quant
        model_split = QHBoxLayout()
        model_split.setSpacing(10)

        fam_card = QFrame()
        fam_card.setProperty("subcard", "true")
        fl = QVBoxLayout(fam_card)
        fl.setContentsMargins(12, 8, 12, 8)
        fl.setSpacing(5)
        self.lbl_family_group = QLabel()
        self.lbl_family_group.setObjectName("accentLabel")
        fl.addWidget(self.lbl_family_group)
        self.family_group = QButtonGroup(self)
        self.family_list_widget = QWidget()
        self.family_list_layout = QVBoxLayout(self.family_list_widget)
        self.family_list_layout.setContentsMargins(0, 0, 0, 0)
        self.family_list_layout.setSpacing(4)
        fl.addWidget(self.family_list_widget)
        fl.addStretch(1)
        model_split.addWidget(fam_card, 3)

        right_model_col = QVBoxLayout()
        right_model_col.setSpacing(8)

        # Edition
        ed_card = QFrame()
        ed_card.setProperty("subcard", "true")
        el = QVBoxLayout(ed_card)
        el.setContentsMargins(12, 8, 12, 8)
        el.setSpacing(5)
        self.lbl_edition_group = QLabel()
        self.lbl_edition_group.setObjectName("accentLabel")
        el.addWidget(self.lbl_edition_group)
        ed_row = QHBoxLayout()
        ed_row.setSpacing(8)
        self.edition_group = QButtonGroup(self)
        self.radio_edition_official = QRadioButton()
        self.radio_edition_uncensored = QRadioButton()
        self.edition_group.addButton(self.radio_edition_official)
        self.edition_group.addButton(self.radio_edition_uncensored)
        self.radio_edition_official.toggled.connect(lambda c: self._on_edition_toggled("official", c))
        self.radio_edition_uncensored.toggled.connect(lambda c: self._on_edition_toggled("uncensored", c))

        self.card_edition_official = _RadioOptionCard(self.radio_edition_official)
        eol = QHBoxLayout(self.card_edition_official)
        eol.setContentsMargins(10, 6, 10, 6)
        eol.addWidget(self.radio_edition_official)
        eol.addStretch(1)
        self.lbl_edition_official_hint = QLabel()
        self.lbl_edition_official_hint.setObjectName("mutedLabel")
        eol.addWidget(self.lbl_edition_official_hint)

        self.card_edition_uncensored = _RadioOptionCard(self.radio_edition_uncensored)
        eul = QHBoxLayout(self.card_edition_uncensored)
        eul.setContentsMargins(10, 6, 10, 6)
        eul.addWidget(self.radio_edition_uncensored)
        eul.addStretch(1)
        self.lbl_edition_uncensored_hint = QLabel()
        self.lbl_edition_uncensored_hint.setObjectName("mutedLabel")
        eul.addWidget(self.lbl_edition_uncensored_hint)

        ed_row.addWidget(self.card_edition_official, 1)
        ed_row.addWidget(self.card_edition_uncensored, 1)
        el.addLayout(ed_row)
        right_model_col.addWidget(ed_card)

        # Quant grid
        quant_card = QFrame()
        quant_card.setProperty("subcard", "true")
        ql = QVBoxLayout(quant_card)
        ql.setContentsMargins(12, 8, 12, 8)
        ql.setSpacing(5)
        self.lbl_quant_group = QLabel()
        self.lbl_quant_group.setObjectName("accentLabel")
        ql.addWidget(self.lbl_quant_group)
        self.quant_grid_widget = QWidget()
        self.quant_grid_layout = QGridLayout(self.quant_grid_widget)
        self.quant_grid_layout.setContentsMargins(0, 0, 0, 0)
        self.quant_grid_layout.setHorizontalSpacing(6)
        self.quant_grid_layout.setVerticalSpacing(6)
        ql.addWidget(self.quant_grid_widget)
        right_model_col.addWidget(quant_card)

        # Compact selected model info + optional attachments strip
        self.card_selected_model = QFrame()
        self.card_selected_model.setProperty("subcard", "true")
        sml = QVBoxLayout(self.card_selected_model)
        sml.setContentsMargins(12, 7, 12, 7)
        sml.setSpacing(3)
        sm_hdr = QHBoxLayout()
        self.lbl_selected_model_file = QLabel("—")
        self.lbl_selected_model_file.setWordWrap(True)
        self.lbl_selected_model_badges = QLabel("—")
        self.lbl_selected_model_badges.setObjectName("mutedLabel")
        sm_hdr.addWidget(self.lbl_selected_model_file, 1)
        sm_hdr.addWidget(self.lbl_selected_model_badges)
        sml.addLayout(sm_hdr)
        self.lbl_selected_model_meta = QLabel("—")
        self.lbl_selected_model_meta.setObjectName("mutedLabel")
        self.lbl_selected_model_meta.setWordWrap(True)
        self.lbl_selected_model_ple = QLabel("")
        self.lbl_selected_model_ple.setObjectName("mutedLabel")
        self.lbl_selected_model_ple.setWordWrap(True)
        self.lbl_selected_model_ple.setVisible(False)
        sml.addWidget(self.lbl_selected_model_meta)
        sml.addWidget(self.lbl_selected_model_ple)

        self.attach_strip = QWidget()
        att_lay = QHBoxLayout(self.attach_strip)
        att_lay.setContentsMargins(0, 2, 0, 0)
        att_lay.setSpacing(14)
        self.chk_mmproj = QCheckBox()
        self.chk_mmproj.toggled.connect(self._on_core_attachment_toggled)
        self.chk_mtp = QCheckBox()
        self.chk_mtp.toggled.connect(lambda c: self._on_spec_toggled("mtp", c))
        self.chk_dflash2 = QCheckBox()
        self.chk_dflash2.toggled.connect(lambda c: self._on_spec_toggled("dflash2", c))
        att_lay.addWidget(self.chk_mmproj)
        att_lay.addWidget(self.chk_mtp)
        att_lay.addWidget(self.chk_dflash2)
        att_lay.addStretch(1)
        sml.addWidget(self.attach_strip)
        right_model_col.addWidget(self.card_selected_model)

        model_split.addLayout(right_model_col, 4)
        cl.addLayout(model_split)

        # Core knobs row: Context length, Slots, Goal (stacked cleanly to prevent clipping in both zh/en)
        knobs_card = QFrame()
        knobs_card.setProperty("subcard", "true")
        kl = QVBoxLayout(knobs_card)
        kl.setContentsMargins(12, 10, 12, 10)
        kl.setSpacing(8)

        # Context
        ctx_top = QHBoxLayout()
        ctx_top.setSpacing(8)
        self.lbl_ctx_group = QLabel()
        self.lbl_ctx_group.setObjectName("accentLabel")
        ctx_top.addWidget(self.lbl_ctx_group)
        ctx_top.addStretch(1)
        self.spin_ctx = QSpinBox()
        self.spin_ctx.setRange(4096, 1048576)
        self.spin_ctx.setSingleStep(4096)
        self.spin_ctx.setValue(32768)
        self.spin_ctx.setSuffix(" tok")
        self.spin_ctx.setMinimumWidth(124)
        self.spin_ctx.valueChanged.connect(lambda _: self._sync_ctx_buttons(trigger_fit=True))
        ctx_top.addWidget(self.spin_ctx)
        kl.addLayout(ctx_top)

        ctx_row = QHBoxLayout()
        ctx_row.setSpacing(6)
        for val, label in _CTX_PRESETS:
            btn = QPushButton(label)
            btn.setProperty("variant", "segment")
            btn.setMinimumWidth(68)
            btn.clicked.connect(lambda _=False, v=val: self._set_ctx_value(v))
            self._ctx_buttons[val] = btn
            ctx_row.addWidget(btn, 1)
        kl.addLayout(ctx_row)

        self.box_yarn_notice = QFrame()
        self.box_yarn_notice.setProperty("banner", "true")
        ynl = QHBoxLayout(self.box_yarn_notice)
        ynl.setContentsMargins(10, 4, 10, 4)
        self.lbl_yarn_notice = QLabel()
        self.lbl_yarn_notice.setWordWrap(True)
        ynl.addWidget(self.lbl_yarn_notice)
        self.box_yarn_notice.setVisible(False)
        kl.addWidget(self.box_yarn_notice)

        # Slots + Goal split cleanly in 2 columns
        sg_grid = QGridLayout()
        sg_grid.setContentsMargins(0, 2, 0, 0)
        sg_grid.setHorizontalSpacing(18)
        sg_grid.setVerticalSpacing(4)

        self.lbl_slot_group = QLabel()
        self.lbl_slot_group.setObjectName("accentLabel")
        self.lbl_goal_group = QLabel()
        self.lbl_goal_group.setObjectName("accentLabel")
        sg_grid.addWidget(self.lbl_slot_group, 0, 0)
        sg_grid.addWidget(self.lbl_goal_group, 0, 1)

        slot_row = QHBoxLayout()
        slot_row.setSpacing(6)
        for n in _SLOT_PRESETS:
            btn = QPushButton(str(n))
            btn.setProperty("variant", "segment")
            btn.setMinimumWidth(44)
            btn.clicked.connect(lambda _=False, v=n: self._set_slot_value(v))
            self._slot_buttons[n] = btn
            slot_row.addWidget(btn, 1)
        self.spin_np = QSpinBox()
        self.spin_np.setRange(1, 32)
        self.spin_np.setValue(1)
        self.spin_np.setMinimumWidth(62)
        self.spin_np.valueChanged.connect(lambda _: self._sync_slot_buttons(trigger_fit=True))
        slot_row.addWidget(self.spin_np)
        sg_grid.addLayout(slot_row, 1, 0)

        goal_row = QHBoxLayout()
        goal_row.setSpacing(6)
        for gid, _key in _GOAL_PRESETS:
            btn = QPushButton()
            btn.setProperty("variant", "segment")
            btn.setMinimumWidth(72)
            btn.clicked.connect(lambda _=False, g=gid: self._set_goal(g))
            self._goal_buttons[gid] = btn
            goal_row.addWidget(btn, 1)
        sg_grid.addLayout(goal_row, 1, 1)
        sg_grid.setColumnStretch(0, 2)
        sg_grid.setColumnStretch(1, 3)
        kl.addLayout(sg_grid)
        cl.addWidget(knobs_card)

        lay.addWidget(self.core_content_box)
        return card

    def _build_summary_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("card", "true")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        self.lbl_summary_title = QLabel()
        self.lbl_summary_title.setObjectName("cardTitle")
        self.badge_fit = QLabel("—")
        self.badge_fit.setProperty("pill", "ok")
        hdr.addWidget(self.lbl_summary_title)
        hdr.addStretch(1)
        hdr.addWidget(self.badge_fit)
        lay.addLayout(hdr)

        self.verdict_banner = BudgetVerdictBanner()
        lay.addWidget(self.verdict_banner)

        # VRAM & RAM progress bars
        bars = QGridLayout()
        bars.setHorizontalSpacing(10)
        bars.setVerticalSpacing(4)
        self.lbl_b_vram = QLabel()
        self.lbl_b_vram.setMinimumWidth(116)
        self.bar_b_vram = QProgressBar()
        self.bar_b_vram.setRange(0, 100)
        self.bar_b_vram.setTextVisible(True)
        self.lbl_b_vram_val = QLabel("—")
        self.lbl_b_vram_val.setMinimumWidth(170)
        self.lbl_b_vram_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        bars.addWidget(self.lbl_b_vram, 0, 0)
        bars.addWidget(self.bar_b_vram, 0, 1)
        bars.addWidget(self.lbl_b_vram_val, 0, 2)
        self.lbl_b_vram_breakdown = QLabel("")
        self.lbl_b_vram_breakdown.setObjectName("mutedLabel")
        self.lbl_b_vram_breakdown.setWordWrap(True)
        bars.addWidget(self.lbl_b_vram_breakdown, 1, 0, 1, 3)

        self.lbl_b_ram = QLabel()
        self.lbl_b_ram.setMinimumWidth(116)
        self.bar_b_ram = QProgressBar()
        self.bar_b_ram.setRange(0, 100)
        self.bar_b_ram.setTextVisible(True)
        self.lbl_b_ram_val = QLabel("—")
        self.lbl_b_ram_val.setMinimumWidth(170)
        self.lbl_b_ram_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        bars.addWidget(self.lbl_b_ram, 2, 0)
        bars.addWidget(self.bar_b_ram, 2, 1)
        bars.addWidget(self.lbl_b_ram_val, 2, 2)
        self.lbl_b_ram_breakdown = QLabel("")
        self.lbl_b_ram_breakdown.setObjectName("mutedLabel")
        self.lbl_b_ram_breakdown.setWordWrap(True)
        bars.addWidget(self.lbl_b_ram_breakdown, 3, 0, 1, 3)

        self.lbl_b_ple_note = QLabel("")
        self.lbl_b_ple_note.setObjectName("mutedLabel")
        self.lbl_b_ple_note.setWordWrap(True)
        self.lbl_b_ple_note.setVisible(False)
        bars.addWidget(self.lbl_b_ple_note, 4, 0, 1, 3)
        bars.setColumnStretch(1, 1)
        lay.addLayout(bars)

        # 5-tile Strategy Summary Grid
        tiles = QGridLayout()
        tiles.setHorizontalSpacing(8)
        tiles.setVerticalSpacing(6)
        t_gpu, self.lbl_tile_gpu_cap, self.lbl_tile_gpu_val = _make_summary_tile()
        t_moe, self.lbl_tile_moe_cap, self.lbl_tile_moe_val = _make_summary_tile()
        t_kv, self.lbl_tile_kv_cap, self.lbl_tile_kv_val = _make_summary_tile()
        t_bt, self.lbl_tile_bt_cap, self.lbl_tile_bt_val = _make_summary_tile()
        t_env, self.lbl_tile_env_cap, self.lbl_tile_env_val = _make_summary_tile()
        tiles.addWidget(t_gpu, 0, 0)
        tiles.addWidget(t_moe, 0, 1)
        tiles.addWidget(t_kv, 0, 2)
        tiles.addWidget(t_bt, 1, 0)
        tiles.addWidget(t_env, 1, 1, 1, 2)
        tiles.setColumnStretch(0, 1)
        tiles.setColumnStretch(1, 1)
        tiles.setColumnStretch(2, 1)
        lay.addLayout(tiles)

        # Oracle decisions & warnings readout
        self.lbl_decisions_title = QLabel()
        self.lbl_decisions_title.setObjectName("mutedLabel")
        lay.addWidget(self.lbl_decisions_title)
        self.txt_decisions = QPlainTextEdit()
        self.txt_decisions.setReadOnly(True)
        self.txt_decisions.setMinimumHeight(88)
        self.txt_decisions.setMaximumHeight(140)
        lay.addWidget(self.txt_decisions)
        return card

    def _build_advanced_drawer(self) -> QFrame:
        card = QFrame()
        card.setProperty("card", "true")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        self.btn_toggle_advanced = QPushButton()
        self.btn_toggle_advanced.setProperty("variant", "disclosure")
        self.btn_toggle_advanced.setCheckable(True)
        self.btn_toggle_advanced.setChecked(False)
        self.btn_toggle_advanced.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_advanced.toggled.connect(self.set_advanced_expanded)
        self.lbl_manual_override = QLabel()
        self.lbl_manual_override.setObjectName("warningLabel")
        self.lbl_manual_override.setVisible(False)
        hdr.addWidget(self.btn_toggle_advanced, 1)
        hdr.addWidget(self.lbl_manual_override)
        lay.addLayout(hdr)

        self.advanced_body = QWidget()
        al = QVBoxLayout(self.advanced_body)
        al.setContentsMargins(0, 4, 0, 2)
        al.setSpacing(10)

        # Sub-section 1: GPU & Parallel Mode
        gpu_box = QFrame()
        gpu_box.setProperty("subcard", "true")
        gl = QVBoxLayout(gpu_box)
        gl.setContentsMargins(12, 8, 12, 8)
        gl.setSpacing(6)
        ghdr = QHBoxLayout()
        self.lbl_adv_gpu_title = QLabel()
        self.lbl_adv_gpu_title.setObjectName("accentLabel")
        self.btn_refresh_gpu = QPushButton()
        self.btn_refresh_gpu.setProperty("variant", "secondary")
        self.btn_refresh_gpu.clicked.connect(self.refresh_devices_requested.emit)
        ghdr.addWidget(self.lbl_adv_gpu_title)
        ghdr.addStretch(1)
        ghdr.addWidget(self.btn_refresh_gpu)
        gl.addLayout(ghdr)

        self.lbl_gpu_fallback_note = QLabel()
        self.lbl_gpu_fallback_note.setObjectName("mutedLabel")
        self.lbl_gpu_fallback_note.setWordWrap(True)
        self.lbl_gpu_fallback_note.setVisible(False)
        gl.addWidget(self.lbl_gpu_fallback_note)

        self.gpu_list_container = QWidget()
        self.gpu_list_layout = QVBoxLayout(self.gpu_list_container)
        self.gpu_list_layout.setContentsMargins(0, 0, 0, 0)
        self.gpu_list_layout.setSpacing(4)
        gl.addWidget(self.gpu_list_container)

        self.lbl_no_gpu_warn = QLabel()
        self.lbl_no_gpu_warn.setObjectName("errorLabel")
        self.lbl_no_gpu_warn.setVisible(False)
        gl.addWidget(self.lbl_no_gpu_warn)

        gpu_form = QHBoxLayout()
        gpu_form.setSpacing(10)
        self.lbl_split_mode = QLabel()
        self.combo_split_mode = QComboBox()
        self.combo_split_mode.addItem("none", "none")
        self.combo_split_mode.addItem("layer", "layer")
        self.combo_split_mode.addItem("tensor", "tensor")
        self.combo_split_mode.currentIndexChanged.connect(self._on_advanced_edited)
        self.lbl_tensor_split = QLabel()
        self.edit_tensor_split = QLineEdit()
        self.edit_tensor_split.textEdited.connect(self._on_advanced_edited)
        self.lbl_port = QLabel()
        self.spin_port = QSpinBox()
        self.spin_port.setRange(1, 65535)
        self.spin_port.setValue(8080)
        self.spin_port.setMinimumWidth(84)
        self.spin_port.valueChanged.connect(self._on_port_changed)
        gpu_form.addWidget(self.lbl_split_mode)
        gpu_form.addWidget(self.combo_split_mode)
        gpu_form.addSpacing(8)
        gpu_form.addWidget(self.lbl_tensor_split)
        gpu_form.addWidget(self.edit_tensor_split, 1)
        gpu_form.addSpacing(8)
        gpu_form.addWidget(self.lbl_port)
        gpu_form.addWidget(self.spin_port)
        gl.addLayout(gpu_form)
        al.addWidget(gpu_box)

        # Sub-section 2: KV & Attachments + MoE/Batch/Threads
        grid2 = QHBoxLayout()
        grid2.setSpacing(10)

        kv_box = QFrame()
        kv_box.setProperty("subcard", "true")
        kvl = QVBoxLayout(kv_box)
        kvl.setContentsMargins(12, 8, 12, 8)
        kvl.setSpacing(6)
        self.lbl_adv_kv_title = QLabel()
        self.lbl_adv_kv_title.setObjectName("accentLabel")
        kvl.addWidget(self.lbl_adv_kv_title)
        kv_form = QFormLayout()
        kv_form.setHorizontalSpacing(10)
        kv_form.setVerticalSpacing(6)
        self.lbl_kv_quant = QLabel()
        self.combo_kv = QComboBox()
        for q in _KV_QUANTS:
            self.combo_kv.addItem(q, q)
        idx_def_kv = self.combo_kv.findData("k8v4")
        if idx_def_kv >= 0:
            self.combo_kv.setCurrentIndex(idx_def_kv)
        self.combo_kv.currentIndexChanged.connect(self._on_advanced_edited)
        kv_form.addRow(self.lbl_kv_quant, self.combo_kv)
        kvl.addLayout(kv_form)

        self.chk_kv_unified = QCheckBox()
        self.chk_kv_unified.toggled.connect(self._on_advanced_edited)
        self.chk_kv_pool = QCheckBox()
        self.chk_kv_pool.toggled.connect(self._on_kv_pool_toggled)
        self.lbl_kv_pool_hint = QLabel()
        self.lbl_kv_pool_hint.setObjectName("mutedLabel")
        self.lbl_kv_pool_hint.setWordWrap(True)
        self.chk_mmproj_host = QCheckBox()
        self.chk_mmproj_host.toggled.connect(self._on_advanced_edited)
        kvl.addWidget(self.chk_kv_unified)
        kvl.addWidget(self.chk_kv_pool)
        kvl.addWidget(self.lbl_kv_pool_hint)
        kvl.addWidget(self.chk_mmproj_host)
        kvl.addStretch(1)
        grid2.addWidget(kv_box, 1)

        moe_box = QFrame()
        moe_box.setProperty("subcard", "true")
        ml = QVBoxLayout(moe_box)
        ml.setContentsMargins(12, 8, 12, 8)
        ml.setSpacing(6)
        self.lbl_adv_moe_title = QLabel()
        self.lbl_adv_moe_title.setObjectName("accentLabel")
        ml.addWidget(self.lbl_adv_moe_title)
        mform = QFormLayout()
        mform.setHorizontalSpacing(10)
        mform.setVerticalSpacing(6)
        self._mform = mform

        self.lbl_moe_mode = QLabel()
        moe_row = QHBoxLayout()
        self.combo_moe_mode = QComboBox()
        self.combo_moe_mode.addItem("auto", "auto")
        self.combo_moe_mode.addItem("cmoe", "cmoe")
        self.combo_moe_mode.addItem("ncmoe", "ncmoe")
        self.combo_moe_mode.addItem("none", "none")
        self.combo_moe_mode.currentIndexChanged.connect(self._on_moe_mode_changed)
        self.lbl_ncmoe = QLabel()
        self.spin_ncmoe = QSpinBox()
        self.spin_ncmoe.setRange(0, 256)
        self.spin_ncmoe.valueChanged.connect(self._on_advanced_edited)
        moe_row.addWidget(self.combo_moe_mode, 1)
        moe_row.addSpacing(8)
        moe_row.addWidget(self.lbl_ncmoe)
        moe_row.addWidget(self.spin_ncmoe)
        mform.addRow(self.lbl_moe_mode, moe_row)

        self.lbl_moe_cache = QLabel()
        self.spin_moe_cache = QSpinBox()
        self.spin_moe_cache.setRange(0, 1048576)
        self.spin_moe_cache.setSingleStep(64)
        self.spin_moe_cache.setSuffix(" MiB")
        self.spin_moe_cache.valueChanged.connect(self._on_advanced_edited)
        mform.addRow(self.lbl_moe_cache, self.spin_moe_cache)

        self.lbl_lme_mode = QLabel()
        lme_row = QHBoxLayout()
        self.combo_lme_mode = QComboBox()
        self.combo_lme_mode.addItem("auto", "auto")
        self.combo_lme_mode.addItem("mirror", "mirror")
        self.combo_lme_mode.addItem("manual", "manual")
        self.combo_lme_mode.addItem("off", "off")
        self.combo_lme_mode.currentIndexChanged.connect(self._on_lme_mode_changed)
        self.spin_lme_gib = QSpinBox()
        self.spin_lme_gib.setRange(1, 1024)
        self.spin_lme_gib.setValue(16)
        self.spin_lme_gib.setSuffix(" GiB")
        self.spin_lme_gib.valueChanged.connect(self._on_advanced_edited)
        lme_row.addWidget(self.combo_lme_mode, 1)
        lme_row.addWidget(self.spin_lme_gib, 1)
        mform.addRow(self.lbl_lme_mode, lme_row)

        self.lbl_batch = QLabel()
        bu_row = QHBoxLayout()
        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(64, 16384)
        self.spin_batch.setSingleStep(256)
        self.spin_batch.setValue(2048)
        self.spin_batch.valueChanged.connect(self._on_advanced_edited)
        self.lbl_ubatch = QLabel()
        self.spin_ubatch = QSpinBox()
        self.spin_ubatch.setRange(32, 4096)
        self.spin_ubatch.setSingleStep(64)
        self.spin_ubatch.setValue(512)
        self.spin_ubatch.valueChanged.connect(self._on_advanced_edited)
        bu_row.addWidget(self.spin_batch, 1)
        bu_row.addSpacing(8)
        bu_row.addWidget(self.lbl_ubatch)
        bu_row.addWidget(self.spin_ubatch, 1)
        mform.addRow(self.lbl_batch, bu_row)

        self.lbl_threads = QLabel()
        self.spin_threads = QSpinBox()
        self.spin_threads.setRange(0, 256)
        self.spin_threads.valueChanged.connect(self._on_advanced_edited)
        mform.addRow(self.lbl_threads, self.spin_threads)

        self.lbl_lazy_mode = QLabel()
        self.combo_lazy_mode = QComboBox()
        self.combo_lazy_mode.addItem("Default", "")
        self.combo_lazy_mode.addItem("off", "off")
        self.combo_lazy_mode.addItem("on", "on")
        self.combo_lazy_mode.currentIndexChanged.connect(self._on_advanced_edited)
        mform.addRow(self.lbl_lazy_mode, self.combo_lazy_mode)
        self._moe_only_widgets = [self.lbl_moe_mode, self.lbl_moe_cache, self.lbl_lme_mode]
        ml.addLayout(mform)
        grid2.addWidget(moe_box, 1)
        al.addLayout(grid2)

        # Sub-section 3: Command Preview & Copy
        cmd_box = QFrame()
        cmd_box.setProperty("subcard", "true")
        cml = QVBoxLayout(cmd_box)
        cml.setContentsMargins(12, 8, 12, 8)
        cml.setSpacing(6)
        chdr = QHBoxLayout()
        self.lbl_adv_cmd_title = QLabel()
        self.lbl_adv_cmd_title.setObjectName("accentLabel")
        self.btn_copy_cmd = QPushButton()
        self.btn_copy_cmd.setProperty("variant", "secondary")
        self.btn_copy_cmd.clicked.connect(self._copy_cmd)
        chdr.addWidget(self.lbl_adv_cmd_title)
        chdr.addStretch(1)
        chdr.addWidget(self.btn_copy_cmd)
        cml.addLayout(chdr)
        self.txt_cmd = QPlainTextEdit()
        self.txt_cmd.setReadOnly(True)
        self.txt_cmd.setMinimumHeight(86)
        self.txt_cmd.setMaximumHeight(140)
        self.txt_cmd.setFont(QFont("Consolas", 10))
        cml.addWidget(self.txt_cmd)
        al.addWidget(cmd_box)

        self.advanced_body.setVisible(False)
        lay.addWidget(self.advanced_body)
        return card

    # ---- Model Hierarchy ----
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
        self.core_content_box.setVisible(has_any)
        self.box_no_models.setVisible(not has_any)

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
            self.btn_save.setEnabled(False)
            self.btn_save_and_edit.setEnabled(False)
            self.btn_auto_fit.setEnabled(False)
            return

        for fam in self._family_order:
            radio = QRadioButton(fam)
            card = _RadioOptionCard(radio)
            row = QHBoxLayout(card)
            row.setContentsMargins(10, 6, 10, 6)
            row.setSpacing(8)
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
        self._apply_selected_hierarchy_model(trigger_fit=False)

    def _update_family_meta_labels(self) -> None:
        t = self._i18n.tr
        for fam in self._family_order:
            emap = self._family_groups.get(fam, {})
            entries = [m for qmap in emap.values() for m in qmap.values()]
            if not entries:
                continue
            sample = entries[0]
            is_moe = bool((sample.info and sample.info.is_moe) or ("moe" in sample.tags))
            parts = ["MoE" if is_moe else "Dense", t("pwiz.step1.variant_count", n=len(entries))]
            lbl = self._family_meta_labels.get(fam)
            if lbl is not None:
                lbl.setText(" · ".join(parts))

    def _sync_family_card_styles(self) -> None:
        prev = self._suppress_sync
        self._suppress_sync = True
        try:
            for fam, card in self._family_cards.items():
                active = fam == self._selected_family
                self._family_buttons[fam].setChecked(active)
                card.setProperty("banner", "true" if active else "false")
                card.setProperty("subcard", "false" if active else "true")
                _repolish(card)
        finally:
            self._suppress_sync = prev

    def _on_family_toggled(self, fam: str, checked: bool) -> None:
        if self._suppress_sync or not checked or fam == self._selected_family:
            return
        self._selected_family = fam
        self._sync_family_card_styles()
        self._sync_edition_radios()
        self._rebuild_quant_buttons()
        self._apply_selected_hierarchy_model(trigger_fit=True)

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

        prev = self._suppress_sync
        self._suppress_sync = True
        try:
            self.radio_edition_official.setEnabled(has_off)
            self.card_edition_official.setEnabled(has_off)
            self.radio_edition_uncensored.setEnabled(has_unc)
            self.card_edition_uncensored.setEnabled(has_unc)
            self.lbl_edition_official_hint.setText(
                t("pwiz.step1.edition_quant_count", n=len(off_quants)) if has_off else t("pwiz.step1.edition_missing")
            )
            self.lbl_edition_uncensored_hint.setText(
                t("pwiz.step1.edition_quant_count", n=len(unc_quants)) if has_unc else t("pwiz.step1.edition_missing")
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
            self._suppress_sync = prev

    def _on_edition_toggled(self, edition: str, checked: bool) -> None:
        if self._suppress_sync or not checked or edition == self._selected_edition:
            return
        self._selected_edition = edition
        self._sync_edition_radios()
        self._rebuild_quant_buttons()
        self._apply_selected_hierarchy_model(trigger_fit=True)

    def _rebuild_quant_buttons(self) -> None:
        t = self._i18n.tr
        while self.quant_grid_layout.count():
            item = self.quant_grid_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._quant_buttons.clear()

        qmap = self._family_groups.get(self._selected_family, {}).get(self._selected_edition, {})
        quants = list(qmap.keys())
        if not quants:
            self._selected_quant = ""
            return
        if self._selected_quant not in qmap:
            self._selected_quant = quants[0]

        chosen = set(self.selected_device_indices())
        active_devs = [d for d in self._hip_devices if d.index in chosen] if chosen else list(self._hip_devices)
        avail_vram_mib = 0 if self._using_placeholder_gpu else sum(max(0, int(d.vram_total_mib or 0)) for d in active_devs)
        recs = compute_quant_recommendations({q: _gpu_weight_bytes(qmap[q]) for q in quants}, avail_vram_mib)

        for idx, q in enumerate(quants):
            sample = qmap[q]
            gw_gib = _gpu_weight_bytes(sample) / (1024.0 ** 3)
            label = f"{q} ({gw_gib:.1f}G)"
            rec_info = recs.get(q)
            if rec_info is not None:
                speed_tag, is_rec = rec_info
                tags: list[str] = []
                if is_rec:
                    tags.append(t("pwiz.step1.quant_rec"))
                tags.append(t("pwiz.step1.quant_fast" if speed_tag == "fast" else "pwiz.step1.quant_ram"))
                label = f"{label} · {' · '.join(tags)}"
            btn = QPushButton(label)
            btn.setProperty("variant", "segment")
            btn.setProperty("active", "true" if q == self._selected_quant else "false")
            btn.setMinimumWidth(110)
            btn.clicked.connect(lambda _=False, qv=q: self._on_quant_clicked(qv))
            self._quant_buttons[q] = btn
            self.quant_grid_layout.addWidget(btn, idx // 2, idx % 2)

    def _on_quant_clicked(self, quant: str) -> None:
        if quant == self._selected_quant:
            return
        self._selected_quant = quant
        for q, btn in self._quant_buttons.items():
            btn.setProperty("active", "true" if q == self._selected_quant else "false")
            _repolish(btn)
        self._apply_selected_hierarchy_model(trigger_fit=True)

    def _apply_selected_hierarchy_model(self, *, trigger_fit: bool = True) -> None:
        qmap = self._family_groups.get(self._selected_family, {}).get(self._selected_edition, {})
        m = qmap.get(self._selected_quant) or (next(iter(qmap.values())) if qmap else None)
        self._selected_model = m
        self._user_toggled_kv_pool = False
        self._manual_override = False
        self._update_selected_model_card()
        self._sync_model_dependent_defaults(force_name=False)
        self._sync_ctx_buttons(trigger_fit=False)
        self._update_save_enabled()
        if trigger_fit:
            self.apply_auto_fit(clear_overrides=True)

    def _sync_model_specific_advanced_rows(self) -> None:
        t = self._i18n.tr
        m = self._selected_model
        show_moe = bool(m is None or (m.info and m.info.is_moe) or ("moe" in m.tags))
        for w in self._moe_only_widgets:
            self._mform.setRowVisible(w, show_moe)
        self.lbl_adv_moe_title.setText(t("pwiz.adv.moe_section" if show_moe else "pwiz.adv.batch_section"))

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
        quant = _effective_quant(m)
        parts_t = [fam, t(ed_key)]
        if quant and quant != "DEFAULT":
            parts_t.append(quant)
        self.lbl_selected_model_file.setText(" · ".join(parts_t))
        is_moe = bool((m.info and m.info.is_moe) or ("moe" in m.tags))
        gw_gib = _gpu_weight_bytes(m) / (1024.0 ** 3)
        meta = ["MoE" if is_moe else "Dense", t("pwiz.step1.gpu_weight", gib=f"{gw_gib:.2f}")]
        nctx = int(m.info.context_length) if (m.info and m.info.context_length) else 0
        if nctx > 0:
            meta.append(t("pwiz.step1.native_ctx", ctx=_fmt_ctx_short(nctx)))
        self.lbl_selected_model_meta.setText(" · ".join(meta))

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
        self._sync_model_specific_advanced_rows()

    def _default_name_for_model(self, m: ModelEntry | None) -> str:
        if m is None:
            return self._i18n.tr("preset.default_name")
        fam = _effective_family(m)
        quant = _effective_quant(m)
        ed_tag = f" · {self._i18n.tr('pwiz.step1.edition_uncensored')}" if _effective_edition(m) == "uncensored" else ""
        if quant and quant != "DEFAULT":
            return f"{fam} · {quant}{ed_tag}"
        return f"{fam}{ed_tag}"

    def _sync_model_dependent_defaults(self, *, force_name: bool = False) -> None:
        m = self._selected_model
        if m is not None and (force_name or not self._name_edited_by_user):
            self.edit_name.setText(self._default_name_for_model(m))

        has_df = bool(m and getattr(m, "dflash2_draft_path", None))
        has_mtp_draft = bool(m and m.mtp_draft_path)
        has_nextn = bool(m and m.info and m.info.nextn_predict_layers > 0)
        has_mm = bool(m and m.mmproj_path)

        prev = self._suppress_sync
        self._suppress_sync = True
        try:
            self.chk_dflash2.setVisible(has_df)
            self.chk_mtp.setVisible((has_mtp_draft or has_nextn) and not has_df)
            self.chk_mmproj.setVisible(has_mm)
            self.chk_mmproj.setEnabled(has_mm)
            self.chk_dflash2.setChecked(has_df)
            self.chk_mtp.setChecked((has_mtp_draft or has_nextn) and not has_df)
            self.chk_mmproj.setChecked(has_mm)
            self.chk_mmproj_host.setEnabled(has_mm)
            self.attach_strip.setVisible(has_df or has_mtp_draft or has_nextn or has_mm)
        finally:
            self._suppress_sync = prev

    def _on_core_attachment_toggled(self, _checked: bool) -> None:
        if self._suppress_sync:
            return
        self.chk_mmproj_host.setEnabled(self.chk_mmproj.isEnabled() and self.chk_mmproj.isChecked())
        if not self.chk_mmproj.isChecked():
            prev = self._suppress_sync
            self._suppress_sync = True
            self.chk_mmproj_host.setChecked(False)
            self._suppress_sync = prev
        self.apply_auto_fit(clear_overrides=True)

    def _on_spec_toggled(self, kind: str, checked: bool) -> None:
        if self._suppress_sync:
            return
        if checked:
            prev = self._suppress_sync
            self._suppress_sync = True
            if kind == "dflash2":
                self.chk_mtp.setChecked(False)
            else:
                self.chk_dflash2.setChecked(False)
            self._suppress_sync = prev
        self.apply_auto_fit(clear_overrides=True)

    # ---- Core knobs ----
    def _selected_native_ctx(self) -> int:
        m = self._selected_model
        if m and m.info and m.info.context_length and m.info.context_length > 0:
            return int(m.info.context_length)
        return 0

    def _set_ctx_value(self, value: int) -> None:
        self.spin_ctx.setValue(int(value))

    def _sync_ctx_buttons(self, *, trigger_fit: bool = True) -> None:
        t = self._i18n.tr
        cur = int(self.spin_ctx.value())
        native_ctx = self._selected_native_ctx()
        label_map = dict(_CTX_PRESETS)
        for val, btn in self._ctx_buttons.items():
            base_lbl = label_map.get(val, _fmt_ctx_short(val))
            if native_ctx > 0 and val > native_ctx:
                btn.setText(t("pwiz.step3.ctx_ext_badge", label=base_lbl, factor=f"{val / float(native_ctx):g}"))
            else:
                btn.setText(base_lbl)
            btn.setProperty("active", "true" if cur == val else "false")
            _repolish(btn)
        if native_ctx > 0 and cur > native_ctx:
            self.lbl_yarn_notice.setText(
                t("pwiz.step3.yarn_notice", native=_fmt_ctx_short(native_ctx), factor=f"{cur / float(native_ctx):g}")
            )
            self.box_yarn_notice.setVisible(True)
        else:
            self.box_yarn_notice.setVisible(False)
        if trigger_fit and not self._suppress_sync:
            self.apply_auto_fit(clear_overrides=True)

    def _set_slot_value(self, value: int) -> None:
        self.spin_np.setValue(int(value))

    def _sync_slot_buttons(self, *, trigger_fit: bool = True) -> None:
        cur = int(self.spin_np.value())
        for val, btn in self._slot_buttons.items():
            btn.setProperty("active", "true" if cur == val else "false")
            _repolish(btn)
        self.chk_kv_unified.setEnabled(cur > 1)
        if trigger_fit and not self._suppress_sync:
            self.apply_auto_fit(clear_overrides=True)

    def _set_goal(self, goal: str) -> None:
        if goal == self._selected_goal:
            return
        self._selected_goal = goal
        self._sync_goal_buttons()
        if not self._suppress_sync:
            self.apply_auto_fit(clear_overrides=True)

    def _sync_goal_buttons(self) -> None:
        for gid, btn in self._goal_buttons.items():
            btn.setProperty("active", "true" if gid == self._selected_goal else "false")
            _repolish(btn)

    # ---- GPU Checkboxes ----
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
        if self._suppress_sync:
            return
        self._manual_override = True
        self._user_toggled_kv_pool = False
        self._rebuild_quant_buttons()
        self._update_save_enabled()
        self._refresh_live_plan_and_summary()

    def _on_moe_mode_changed(self) -> None:
        self.spin_ncmoe.setEnabled(str(self.combo_moe_mode.currentData() or "") == "ncmoe")
        self._on_advanced_edited()

    def _on_lme_mode_changed(self) -> None:
        self.spin_lme_gib.setEnabled(str(self.combo_lme_mode.currentData() or "") == "manual")
        self._on_advanced_edited()

    def _on_kv_pool_toggled(self, _checked: bool) -> None:
        if self._suppress_sync:
            return
        self._user_toggled_kv_pool = True
        self._manual_override = True
        self._refresh_live_plan_and_summary()

    def _on_port_changed(self) -> None:
        if self._suppress_sync:
            return
        self._refresh_live_plan_and_summary()

    def _on_advanced_edited(self, *_args: object) -> None:
        if self._suppress_sync:
            return
        self._manual_override = True
        self._refresh_live_plan_and_summary()

    def _update_save_enabled(self) -> None:
        ok = self._selected_model is not None and len(self.selected_device_indices()) >= 1
        self.btn_save.setEnabled(ok)
        self.btn_save_and_edit.setEnabled(ok)
        self.btn_auto_fit.setEnabled(self._selected_model is not None)
        self.lbl_no_gpu_warn.setVisible(len(self.selected_device_indices()) == 0)

    # ---- Oracle Auto-Fit ----
    def apply_auto_fit(self, *, clear_overrides: bool = True) -> OracleResult | None:
        """Invoke config-oracle on current core options and apply all recommended parameters."""
        t = self._i18n.tr
        m = self._selected_model
        if m is None:
            self._oracle_result = None
            self._oracle_status_state = None
            self.lbl_oracle_status.setText("")
            return None

        if clear_overrides:
            self._manual_override = False
            self._user_toggled_kv_pool = False

        chosen = self.selected_device_indices() or [d.index for d in self._hip_devices[:1]]
        df_path = str(m.dflash2_draft_path) if getattr(m, "dflash2_draft_path", None) else ""
        use_df = bool(self.chk_dflash2.isChecked() and df_path)
        use_mtp = bool(self.chk_mtp.isChecked() and not use_df)
        mtp_path = str(m.mtp_draft_path) if m.mtp_draft_path else ""
        use_mm = bool(self.chk_mmproj.isChecked() and m.mmproj_path)
        mm_path = str(m.mmproj_path) if (use_mm and m.mmproj_path) else ""

        res = run_config_oracle(
            model=m,
            devices=self._hip_devices,
            detected_gpus=self._detected_gpus,
            selected_devices=chosen,
            host_ram_available_mib=self._host_ram_available_mib,
            ctx=int(self.spin_ctx.value()),
            slots=int(self.spin_np.value()),
            goal=self._selected_goal,
            kv_quant="auto",
            kv_unified="auto",
            use_mmproj=use_mm,
            mmproj_path=mm_path,
            use_mtp=use_mtp,
            mtp_path=mtp_path,
            use_dflash2=use_df,
            dflash2_path=df_path,
            heatmap_dir=self._default_heatmap_dir,
            host="127.0.0.1",
            port=int(self.spin_port.value()),
            executable=self._executable,
            kv_attendance_pool=False,
        )
        self._oracle_result = res

        if res.is_ok:
            cfg = normalize_preset_config(res.preset_config)
            self._oracle_excluded_indices = set(res.excluded_gpu_indices)
            if res.excluded_gpu_indices and cfg.get("selected_devices"):
                active_set = {int(i) for i in cfg["selected_devices"]}
                prev_sup = self._suppress_sync
                self._suppress_sync = True
                try:
                    for dev, chk in self._gpu_checks:
                        chk.setChecked(dev.index in active_set)
                finally:
                    self._suppress_sync = prev_sup
                self._rebuild_quant_buttons()
                self._update_save_enabled()
            self._apply_cfg_to_advanced_widgets(cfg)
            self._extra_env = dict(cfg.get("extra_env") or {})
            self._extra_args = list(cfg.get("extra_args") or [])
            self._heatmap_mode = str(cfg.get("moe_heatmap_mode") or "on")
            self._heatmap_dir = str(cfg.get("moe_heatmap_dir") or self._default_heatmap_dir)
            self._expert_seed = str(cfg.get("moe_expert_seed") or "auto")
            self._preset_hint = str(cfg.get("preset") or "rdna_auto")
            self._mtp_adaptive = bool(cfg.get("mtp_adaptive", False))
            self._oracle_managed_multislot_keys = list(cfg.get("oracle_managed_multislot_keys") or [])
            self._oracle_status_state = ("ok", {"verdict": res.verdict, "goal": self._selected_goal, "n": len(res.decisions)})
            self._render_oracle_status("ok" if res.verdict == "OK" else ("error" if res.verdict == "OOM_RISK" else "warn"))
        else:
            # Graceful fallback: leave Launcher defaults valid and inform the user cleanly.
            self._oracle_excluded_indices = set()
            self._extra_env = {}
            self._extra_args = []
            self._oracle_managed_multislot_keys = []
            reason = res.error or "; ".join(res.warnings) or "UNKNOWN"
            self._oracle_status_state = ("unknown", {"reason": reason})
            self._render_oracle_status("warn")
            self._apply_fallback_defaults(m, chosen)

        self._refresh_live_plan_and_summary()
        return res

    def _apply_fallback_defaults(self, m: ModelEntry, chosen: list[int]) -> None:
        is_moe = bool((m.info and m.info.is_moe) or ("moe" in m.tags))
        active_devs = [d for d in self._hip_devices if d.index in set(chosen)]
        sm, _, _ = recommended_split_mode(active_devs, m.info if m else None)
        cfg = normalize_preset_config({
            "split_mode": sm if len(chosen) >= 2 else "none",
            "moe_offload_mode": "auto" if is_moe else "none",
            "lme_mode": "auto" if is_moe else "off",
            "moe_heatmap_mode": "on" if is_moe else "off",
            "kv_quant": "k8v4",
            "batch_size": 2048,
            "ubatch_size": 512,
        })
        self._apply_cfg_to_advanced_widgets(cfg)
        self._heatmap_mode = cfg["moe_heatmap_mode"]
        self._preset_hint = "rdna_auto"
        self._mtp_adaptive = True
        self._oracle_managed_multislot_keys: list[str] = []

    def _apply_cfg_to_advanced_widgets(self, cfg: dict[str, Any]) -> None:
        prev = self._suppress_sync
        self._suppress_sync = True
        try:
            idx_sm = self.combo_split_mode.findData(str(cfg.get("split_mode") or "none"))
            if idx_sm >= 0:
                self.combo_split_mode.setCurrentIndex(idx_sm)
            self.edit_tensor_split.setText(str(cfg.get("tensor_split") or ""))

            raw_kv = str(cfg.get("kv_quant") or "k8v4").strip().lower()
            canon_kv = normalize_kv_tier_code(raw_kv)
            idx_kv = self.combo_kv.findData(canon_kv)
            if idx_kv >= 0:
                self.combo_kv.setCurrentIndex(idx_kv)
            self.chk_kv_unified.setEnabled(int(self.spin_np.value()) > 1)
            self.chk_kv_unified.setChecked(bool(cfg.get("kv_unified", False)) and int(self.spin_np.value()) > 1)
            self.chk_mmproj_host.setChecked(bool(cfg.get("mmproj_host_weights", False)) and self.chk_mmproj.isChecked())

            idx_moe = self.combo_moe_mode.findData(str(cfg.get("moe_offload_mode") or "none"))
            if idx_moe >= 0:
                self.combo_moe_mode.setCurrentIndex(idx_moe)
            self.spin_ncmoe.setValue(int(cfg.get("n_cpu_moe") or 0))
            self.spin_ncmoe.setEnabled(str(self.combo_moe_mode.currentData() or "") == "ncmoe")
            mcm = cfg.get("moe_cache_mib")
            self.spin_moe_cache.setValue(int(mcm) if (mcm is not None and int(mcm) > 0) else 0)

            idx_lme = self.combo_lme_mode.findData(str(cfg.get("lme_mode") or "off"))
            if idx_lme >= 0:
                self.combo_lme_mode.setCurrentIndex(idx_lme)
            self.spin_lme_gib.setValue(max(1, int(cfg.get("lme_gib") or 16)))
            self.spin_lme_gib.setEnabled(str(self.combo_lme_mode.currentData() or "") == "manual")

            self.spin_batch.setValue(max(64, int(cfg.get("batch_size") or 2048)))
            self.spin_ubatch.setValue(max(32, int(cfg.get("ubatch_size") or 512)))
            self.spin_threads.setValue(max(0, int(cfg.get("threads") or 0)))

            idx_lazy = self.combo_lazy_mode.findData(str(cfg.get("lazy_mode") or ""))
            if idx_lazy >= 0:
                self.combo_lazy_mode.setCurrentIndex(idx_lazy)

            # Check qwen4exp auto KV paging when not manually overridden
            self.chk_kv_pool.setChecked(bool(cfg.get("kv_attendance_pool", False)))
        finally:
            self._suppress_sync = prev

    # ---- Config export & Live summary ----
    def _mmproj_host_effective(self) -> bool:
        return bool(self.chk_mmproj_host.isChecked() and self.chk_mmproj.isChecked() and self.chk_mmproj.isEnabled())

    def export_config(self) -> dict[str, Any]:
        m = self._selected_model
        chosen = self.selected_device_indices() or [0]
        moe_mode = str(self.combo_moe_mode.currentData() or "none")
        lme_mode = str(self.combo_lme_mode.currentData() or "off")
        df_path = str(m.dflash2_draft_path) if (m and getattr(m, "dflash2_draft_path", None)) else ""
        use_df = bool(self.chk_dflash2.isChecked() and df_path)
        use_mtp = bool(self.chk_mtp.isChecked() and not use_df)
        mtp_path = str(m.mtp_draft_path) if (m and m.mtp_draft_path) else ""
        use_mm = bool(self.chk_mmproj.isChecked() and m and m.mmproj_path)
        mm_path = str(m.mmproj_path) if (use_mm and m and m.mmproj_path) else ""
        cache_mib = int(self.spin_moe_cache.value())
        is_moe = bool(m and ((m.info and m.info.is_moe) or ("moe" in m.tags)))
        hm_mode = self._heatmap_mode if is_moe else "off"
        hm_dir = self._heatmap_dir if (is_moe and hm_mode != "off") else ""
        if not is_moe:
            moe_mode = "none"
            lme_mode = "off"
            cache_mib = 0

        return normalize_preset_config({
            "model_path": str(m.primary_path) if m else "",
            "preset": self._preset_hint,
            "selected_devices": chosen,
            "split_mode": str(self.combo_split_mode.currentData() or "none") if len(chosen) >= 2 else "none",
            "tensor_split": self.edit_tensor_split.text().strip(),
            "moe_offload_mode": moe_mode,
            "lme_mode": lme_mode,
            "lme_gib": int(self.spin_lme_gib.value()),
            "moe_heatmap_mode": hm_mode,
            "moe_heatmap_dir": hm_dir,
            "moe_expert_seed": self._expert_seed,
            "n_cpu_moe": int(self.spin_ncmoe.value()) if (is_moe and moe_mode == "ncmoe") else 0,
            "moe_cache_mib": cache_mib if cache_mib > 0 else None,
            "batch_size": int(self.spin_batch.value()),
            "ubatch_size": int(self.spin_ubatch.value()),
            "threads": int(self.spin_threads.value()),
            "lazy_mode": str(self.combo_lazy_mode.currentData() or ""),
            "oracle_goal": self._selected_goal,
            "oracle_managed_multislot_keys": list(self._oracle_managed_multislot_keys),
            "use_mtp": use_mtp,
            "mtp_adaptive": bool(self._mtp_adaptive),
            "mtp_draft_path": mtp_path if use_mtp else "",
            "use_dflash2": use_df,
            "dflash2_draft_path": df_path if use_df else "",
            "dflash2_n_max": 0,
            "auto_dflash2": use_df,
            "use_mmproj": use_mm,
            "mmproj_path": mm_path,
            "mmproj_host_weights": bool(use_mm and self._mmproj_host_effective()),
            "auto_mtp": bool(use_mtp and mtp_path),
            "context_size": int(self.spin_ctx.value()),
            "kv_quant": str(self.combo_kv.currentData() or "k8v4"),
            "flash_attn": True,
            "n_parallel": int(self.spin_np.value()),
            "kv_unified": bool(self.chk_kv_unified.isChecked() and int(self.spin_np.value()) > 1),
            "kv_attendance_pool": bool(self.chk_kv_pool.isChecked() and self.chk_kv_pool.isEnabled()),
            "host": "127.0.0.1",
            "port": int(self.spin_port.value()),
            "extra_args": list(self._extra_args),
            "extra_env": dict(self._extra_env),
        })

    def build_config(self) -> LaunchConfig:
        cfg = self.export_config()
        ts_raw = str(cfg.get("tensor_split") or "").strip()
        ts_vals: list[float] | None = None
        if ts_raw:
            try:
                parsed = [float(p.strip()) for p in ts_raw.split(",") if p.strip()]
                ts_vals = parsed if parsed else None
            except ValueError:
                ts_vals = None
        return LaunchConfig(
            model_path=cfg["model_path"] or "model.gguf",
            preset=cfg["preset"],  # type: ignore[arg-type]
            selected_devices=list(cfg["selected_devices"]),
            split_mode=cfg["split_mode"],  # type: ignore[arg-type]
            tensor_split=ts_vals,
            moe_offload_mode=cfg["moe_offload_mode"],  # type: ignore[arg-type]
            cmoe_enabled=(cfg["moe_offload_mode"] == "cmoe"),
            lme_mode=cfg["lme_mode"],  # type: ignore[arg-type]
            lme_gib=int(cfg["lme_gib"]) if cfg["lme_mode"] == "manual" else None,
            moe_heatmap_mode=cfg["moe_heatmap_mode"],  # type: ignore[arg-type]
            moe_heatmap_dir=cfg["moe_heatmap_dir"],
            moe_expert_seed=cfg["moe_expert_seed"],  # type: ignore[arg-type]
            n_cpu_moe=int(cfg["n_cpu_moe"]) if cfg["moe_offload_mode"] == "ncmoe" else None,
            moe_cache_mib=int(cfg["moe_cache_mib"]) if cfg.get("moe_cache_mib") is not None else None,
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
            threads=int(cfg.get("threads") or 0),
            lazy_mode=str(cfg.get("lazy_mode") or ""),  # type: ignore[arg-type]
            oracle_goal=str(cfg.get("oracle_goal") or "balanced"),  # type: ignore[arg-type]
            n_parallel=int(cfg["n_parallel"]),
            kv_unified=bool(cfg.get("kv_unified", False)),
            kv_attendance_pool=bool(cfg.get("kv_attendance_pool", False)),
            host=str(cfg["host"]),
            port=int(cfg["port"]),
            extra_args=list(cfg.get("extra_args") or []),
            extra_env=dict(cfg.get("extra_env") or {}),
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

    def _active_excluded_count(self) -> int:
        if not self._oracle_excluded_indices:
            return 0
        return len(self._oracle_excluded_indices - set(self.selected_device_indices()))

    def _render_oracle_status(self, banner_tone: str = "ok") -> None:
        state = self._oracle_status_state
        if state is None:
            self.lbl_oracle_status.setText("")
            return
        t = self._i18n.tr
        kind, payload = state
        if kind == "unknown":
            self.lbl_oracle_status.setObjectName("warningLabel")
            self.lbl_oracle_status.setText(
                t("oracle.status.unknown", reason=str(payload.get("reason") or "UNKNOWN"))
            )
        elif kind == "overridden":
            verdict = str(payload.get("verdict") or "UNKNOWN")
            self.lbl_oracle_status.setObjectName(oracle_status_object_name(verdict, banner_tone))
            self.lbl_oracle_status.setText(
                t("oracle.status.overridden", verdict=format_oracle_verdict(verdict, t))
            )
        else:
            verdict = str(payload.get("verdict") or "UNKNOWN")
            goal_key = dict(_GOAL_PRESETS).get(str(payload.get("goal") or self._selected_goal), "pwiz.goal.balanced")
            self.lbl_oracle_status.setObjectName(oracle_status_object_name(verdict, banner_tone))
            msg = t("oracle.status.ok", verdict=format_oracle_verdict(verdict, t), goal=t(goal_key), n=int(payload.get("n") or 0))
            n_excl = self._active_excluded_count() if (self._oracle_result is not None and self._oracle_result.is_ok) else 0
            if n_excl > 0:
                msg = f"{msg} · {t('oracle.status.excluded_part', n=n_excl)}"
            self.lbl_oracle_status.setText(msg)
        _repolish(self.lbl_oracle_status)

    def _refresh_live_plan_and_summary(self) -> None:
        t = self._i18n.tr
        is_zh = self._i18n.language != "en"
        m = self._selected_model
        if m is None:
            self.lbl_manual_override.setVisible(False)
            return

        # Sync KV pool eligibility & optional auto-enable when not manually toggled
        lc = self.build_config()
        chosen = set(self.selected_device_indices())
        active_devs = [d for d in self._hip_devices if d.index in chosen] if chosen else list(self._hip_devices)
        budget_base = estimate_vram_budget(
            replace(lc, kv_attendance_pool=False),
            active_devs,
            m.info,
            host_ram_available_mib=self._host_ram_available_mib,
        )
        auto_pool, weight_pct = should_auto_enable_kv_pool(budget_base)
        oracle_active = self._oracle_result is not None and self._oracle_result.is_ok
        if (
            not oracle_active
            and not self._user_toggled_kv_pool
            and not self._manual_override
            and auto_pool != self.chk_kv_pool.isChecked()
        ):
            prev = self._suppress_sync
            self._suppress_sync = True
            self.chk_kv_pool.setChecked(bool(auto_pool))
            self._suppress_sync = prev
            lc = self.build_config()

        plan = derive_launch_plan(
            lc,
            self._hip_devices,
            m.info if m else None,
            executable=self._executable,
            host_ram_available_mib=self._host_ram_available_mib,
        )
        self._current_plan = plan
        b = plan.budget
        rc = plan.resolved_config

        self.chk_kv_pool.setEnabled(b.kv_pool_eligible)
        if b.kv_pool_eligible:
            if auto_pool and self.chk_kv_pool.isChecked():
                self.lbl_kv_pool_hint.setText(t("pwiz.step3.kv_pool_auto_hint", pct=weight_pct))
            else:
                self.lbl_kv_pool_hint.setText(t("pwiz.step3.kv_pool_hint"))
        else:
            reason = b.kv_pool_reason_zh if is_zh else b.kv_pool_reason_en
            self.lbl_kv_pool_hint.setText(reason or t("pwiz.step3.kv_pool_hint"))

        # Verdict banner & pill
        _vtitle, _vadvice, banner_tone = self.verdict_banner.update_verdict(b, t)
        fit_txt, fit_tone = resolve_fit_badge(b, t)
        self.badge_fit.setText(fit_txt)
        self.badge_fit.setProperty("pill", fit_tone)
        _repolish(self.badge_fit)

        # Manual override & aligned Oracle status indicator
        self.lbl_manual_override.setVisible(self._manual_override)
        if self._oracle_result is not None and self._oracle_result.is_ok:
            if self._manual_override:
                self._oracle_status_state = ("overridden", {"verdict": self._oracle_result.verdict})
            else:
                self._oracle_status_state = (
                    "ok",
                    {"verdict": self._oracle_result.verdict, "goal": self._selected_goal, "n": len(self._oracle_result.decisions)},
                )
        self._render_oracle_status(banner_tone)

        # Bars
        usable_v = max(1, b.usable_vram_mib if b.usable_vram_mib > 0 else b.total_vram_mib)
        vram_pct, vram_tone = compute_bar_pct_and_tone(b.estimated_total_mib, usable_v, normal_tone="ok")
        self.bar_b_vram.setValue(vram_pct)
        self.bar_b_vram.setProperty("tone", vram_tone)
        _repolish(self.bar_b_vram)
        self.lbl_b_vram_val.setText(f"{b.estimated_total_mib / 1024.0:.1f} / {usable_v / 1024.0:.1f} GiB")

        ram_avail = max(1, b.host_ram_available_mib) if b.host_ram_available_mib > 0 else 65536
        spill_for_ram = b.estimated_host_spill_mib if b.moe_spill_active else 0
        locked_mib = b.kv_ram_mib + spill_for_ram + b.mmproj_host_mib
        lme_rec = f" · -lme {b.recommended_lme_gib}G" if (b.moe_spill_active and b.recommended_lme_gib) else ""
        if b.moe_spill_active and rc.lme_mode == "manual" and rc.lme_gib:
            lme_rec = f" · -lme {int(rc.lme_gib)}G"
        ram_pct, ram_tone = compute_bar_pct_and_tone(locked_mib, ram_avail, normal_tone="info")
        self.bar_b_ram.setValue(ram_pct)
        self.bar_b_ram.setProperty("tone", ram_tone)
        _repolish(self.bar_b_ram)
        if locked_mib <= 0:
            self.lbl_b_ram_val.setText(t("pwiz.step4.lme_zero_oom" if b.fit_mode == "oom_risk" else "pwiz.step4.lme_zero"))
        else:
            self.lbl_b_ram_val.setText(f"{locked_mib / 1024.0:.1f} / {ram_avail / 1024.0:.1f} GiB{lme_rec}")

        vram_bd, ram_bd = format_budget_breakdowns(
            b,
            n_slots=rc.n_parallel,
            ctx_size=rc.context_size,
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

        # Strategy Summary tiles
        gpu_ids = ",".join(str(i) for i in rc.selected_devices)
        sm_txt = f"-sm {rc.split_mode}" if rc.split_mode != "none" else t("preset.parallel.none")
        ts_txt = f" (-ts {','.join(f'{w:g}' for w in rc.tensor_split)})" if (rc.split_mode != "none" and rc.tensor_split) else ""
        n_excl = self._active_excluded_count() if (self._oracle_result is not None and self._oracle_result.is_ok) else 0
        excl_txt = f" · {t('pwiz.summary.excluded_igpu_part', n=n_excl)}" if n_excl > 0 else ""
        self.lbl_tile_gpu_val.setText(f"GPU {gpu_ids} · {sm_txt}{ts_txt}{excl_txt}")

        if "-ncmoe" in plan.argv and rc.n_cpu_moe:
            moe_parts = [t("pwiz.summary.moe_ncmoe", n=rc.n_cpu_moe)]
        elif "-cmoe" in plan.argv:
            moe_parts = [t("pwiz.summary.moe_cmoe")]
        else:
            moe_parts = [t("pwiz.summary.moe_none")]
        if rc.moe_cache_mib and ("-cmoe" in plan.argv or "-ncmoe" in plan.argv):
            moe_parts.append(t("pwiz.summary.cache_part", mib=rc.moe_cache_mib))
        if rc.lme_mode == "manual" and rc.lme_gib:
            moe_parts.append(t("pwiz.summary.lme_part", gib=int(rc.lme_gib)))
        self.lbl_tile_moe_val.setText(" · ".join(moe_parts))

        kv_parts = [normalize_kv_tier_code(rc.kv_quant)]
        if rc.n_parallel > 1:
            kv_parts.append(t("pwiz.summary.kv_shared" if rc.kv_unified else "pwiz.summary.kv_dedicated"))
        if b.kv_pool_active:
            kv_parts.append(t("pwiz.summary.kv_paged"))
        if rc.mmproj_host_weights and rc.use_mmproj:
            kv_parts.append(t("pwiz.summary.mmproj_host"))
        self.lbl_tile_kv_val.setText(" · ".join(kv_parts))

        t_txt = f"-t {rc.threads}" if rc.threads > 0 else t("pwiz.summary.threads_auto")
        bt_parts = [f"-b {rc.batch_size} / -ub {rc.ubatch_size}", t_txt]
        if rc.lazy_mode == "off":
            bt_parts.append(t("pwiz.summary.lazy_off"))
        elif rc.lazy_mode == "on":
            bt_parts.append(t("pwiz.summary.lazy_on"))
        self.lbl_tile_bt_val.setText(" · ".join(bt_parts))

        env_pairs = [f"{k}={v}" for k, v in plan.env.items()]
        self.lbl_tile_env_val.setText(" · ".join(env_pairs) if env_pairs else t("pwiz.summary.none"))

        # Decisions & warnings
        d_lines: list[str] = []
        if self._oracle_result is not None and self._oracle_result.decisions:
            for d in self._oracle_result.decisions:
                if n_excl == 0 and d.get("flag") == "active_gpus":
                    continue
                reason_txt = _localize_oracle_decision(d["flag"], d["value"], d["reason"], is_zh=is_zh)
                d_lines.append(f"• {d['flag']} {d['value']} — {reason_txt}")
        elif plan.notes:
            for n in plan.notes:
                d_lines.append(f"• {n.flag} {n.value} — {n.reason_zh if is_zh else n.reason_en}")
        seen_w: set[str] = set()
        for w in [*(self._oracle_result.warnings if self._oracle_result else []), *plan.warnings]:
            if n_excl == 0 and "excluded from the active" in str(w).lower():
                continue
            if w and w not in seen_w:
                seen_w.add(w)
                d_lines.append(f"⚠ {_localize_oracle_warning(w, is_zh=is_zh)}")
        self.txt_decisions.setPlainText("\n".join(d_lines) if d_lines else "—")

        # Command preview
        env_lines = [f"{k}={v}" for k, v in plan.env.items()]
        if os.name == "nt":
            cmd_str = subprocess.list2cmdline(plan.argv)
        else:
            cmd_str = " ".join(shlex.quote(a) if (" " in a or "\t" in a) else a for a in plan.argv)
        self.txt_cmd.setPlainText(("\n".join(env_lines) + "\n\n" if env_lines else "") + cmd_str)

    def _copy_cmd(self) -> None:
        QApplication.clipboard().setText(self.txt_cmd.toPlainText())
        self.btn_copy_cmd.setText(self._i18n.tr("common.copied"))
        QTimer.singleShot(1400, lambda: self.btn_copy_cmd.setText(self._i18n.tr("pwiz.btn.copy_cmd")))

    def _on_save(self, *, open_editor: bool) -> None:
        name = self.edit_name.text().strip()
        if not name:
            QMessageBox.warning(self, self.windowTitle(), self._i18n.tr("editor.error.no_name"))
            self.edit_name.setFocus()
            return
        if self._selected_model is None:
            QMessageBox.warning(self, self.windowTitle(), self._i18n.tr("editor.error.no_model"))
            return
        if not self.selected_device_indices():
            QMessageBox.warning(self, self.windowTitle(), self._i18n.tr("pwiz.step2.no_gpu_warn"))
            return
        self.result_preset = self._build_temp_preset()
        self.result_preset.name = name
        self.open_in_editor = bool(open_editor)
        self.accept()

    # ---- i18n ----
    def retranslate(self) -> None:
        t = self._i18n.tr
        self.setWindowTitle(t("pwiz.title"))
        self.lbl_title.setText(t("pwiz.title"))
        self.lbl_subtitle.setText(t("pwiz.subtitle"))
        self.lbl_modal_badge.setText(t("pwiz.modal_badge"))

        self.lbl_no_models_title.setText(t("pwiz.step1.empty_title"))
        self.lbl_no_models_desc.setText(t("pwiz.step1.empty_desc"))
        self.lbl_preset_name.setText(t("editor.name.label"))
        self.edit_name.setPlaceholderText(t("editor.name.ph"))
        self.btn_auto_fit.setText(t("oracle.autofit_btn"))
        self.btn_auto_fit.setToolTip(t("oracle.autofit_tip"))

        self.lbl_family_group.setText(t("pwiz.step1.family_group"))
        self.lbl_edition_group.setText(t("pwiz.step1.edition_group"))
        self.lbl_quant_group.setText(t("pwiz.step1.quant_group"))
        self.radio_edition_official.setText(t("pwiz.step1.edition_official"))
        self.radio_edition_uncensored.setText(t("pwiz.step1.edition_uncensored"))
        self._update_family_meta_labels()
        self._sync_edition_radios()
        self._rebuild_quant_buttons()
        self._update_selected_model_card()

        self.chk_mmproj.setText(t("pwiz.step3.mmproj_label"))
        self.chk_mtp.setText(t("pwiz.step3.mtp_label"))
        self.chk_dflash2.setText(t("pwiz.step3.dflash2_label"))

        self.lbl_ctx_group.setText(t("pwiz.step3.ctx_group"))
        self.lbl_slot_group.setText(t("pwiz.step3.slot_group"))
        self.lbl_goal_group.setText(t("pwiz.goal.group"))
        for gid, key in _GOAL_PRESETS:
            self._goal_buttons[gid].setText(t(key))
            self._goal_buttons[gid].setToolTip(t("pwiz.goal.tip"))
        self._sync_ctx_buttons(trigger_fit=False)
        self._sync_slot_buttons(trigger_fit=False)
        self._sync_goal_buttons()

        self.lbl_summary_title.setText(t("pwiz.summary.card_title"))
        self.lbl_b_vram.setText(t("run.budget.vram"))
        self.lbl_b_ram.setText(t("run.budget.ram"))
        self.lbl_tile_gpu_cap.setText(t("pwiz.summary.gpu_parallel"))
        self.lbl_tile_moe_cap.setText(t("pwiz.summary.moe_policy"))
        self.lbl_tile_kv_cap.setText(t("pwiz.summary.kv_policy"))
        self.lbl_tile_bt_cap.setText(t("pwiz.summary.batch_threads"))
        self.lbl_tile_env_cap.setText(t("pwiz.summary.env"))
        self.lbl_decisions_title.setText(t("pwiz.summary.decisions_title"))

        self.set_advanced_expanded(self.btn_toggle_advanced.isChecked())
        self.lbl_manual_override.setText(t("pwiz.adv.manual_override"))
        self.lbl_adv_gpu_title.setText(t("pwiz.adv.gpu_section"))
        self.btn_refresh_gpu.setText(t("run.gpu.refresh"))
        self.lbl_no_gpu_warn.setText(t("pwiz.step2.no_gpu_warn"))
        self.lbl_split_mode.setText(t("run.gpu.split_mode"))
        self.combo_split_mode.setItemText(0, t("run.gpu.sm.none"))
        self.combo_split_mode.setItemText(1, t("run.gpu.sm.layer"))
        self.combo_split_mode.setItemText(2, t("run.gpu.sm.tensor"))
        self.lbl_tensor_split.setText(t("pwiz.adv.tensor_split"))
        self.edit_tensor_split.setPlaceholderText(t("pwiz.adv.tensor_split_ph"))
        self.lbl_port.setText(t("run.server.port"))
        self._update_gpu_fallback_note()

        self.lbl_adv_kv_title.setText(t("pwiz.adv.kv_section"))
        self.lbl_kv_quant.setText(t("pwiz.step3.kv_quant_label"))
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
        self.chk_kv_unified.setText(t("pwiz.step3.kv_unified_label"))
        self.chk_kv_pool.setText(t("pwiz.step3.kv_pool_label"))
        self.chk_mmproj_host.setText(t("opt.mmproj_host.label"))
        self.lbl_manual_override.setWordWrap(False)

        self._sync_model_specific_advanced_rows()
        self.lbl_moe_mode.setText(t("run.moe.mode"))
        self.combo_moe_mode.setItemText(0, t("run.moe.mode.auto"))
        self.combo_moe_mode.setItemText(1, t("run.moe.mode.cmoe"))
        self.combo_moe_mode.setItemText(2, t("run.moe.mode.ncmoe"))
        self.combo_moe_mode.setItemText(3, t("run.moe.mode.none"))
        self.lbl_ncmoe.setText("-ncmoe")
        self.lbl_moe_cache.setText(t("editor.moe.cache"))
        self.spin_moe_cache.setSpecialValueText(t("editor.moe.cache.auto"))
        self.lbl_lme_mode.setText("-lme")
        self.combo_lme_mode.setItemText(0, t("run.moe.lme.auto"))
        self.combo_lme_mode.setItemText(1, t("run.moe.lme.mirror"))
        self.combo_lme_mode.setItemText(2, t("run.moe.lme.manual"))
        self.combo_lme_mode.setItemText(3, t("run.moe.lme.off"))
        self.lbl_batch.setText(t("run.moe.batch"))
        self.lbl_ubatch.setText(t("run.moe.ubatch"))
        self.lbl_threads.setText(t("editor.threads.label"))
        self.spin_threads.setSpecialValueText(t("editor.threads.auto"))
        self.lbl_lazy_mode.setText(t("editor.lazy_mode.label"))
        self.combo_lazy_mode.setItemText(0, t("editor.lazy_mode.default"))
        self.combo_lazy_mode.setItemText(1, t("editor.lazy_mode.off"))
        self.combo_lazy_mode.setItemText(2, t("editor.lazy_mode.on"))

        self.lbl_adv_cmd_title.setText(t("pwiz.adv.cmd_section"))
        self.btn_copy_cmd.setText(t("pwiz.btn.copy_cmd"))

        self.btn_cancel.setText(t("common.cancel"))
        self.btn_save_and_edit.setText(t("pwiz.btn.save_and_edit"))
        self.btn_save.setText(t("pwiz.finish"))

        if self._selected_model is not None:
            self._refresh_live_plan_and_summary()
        else:
            self._render_oracle_status()
