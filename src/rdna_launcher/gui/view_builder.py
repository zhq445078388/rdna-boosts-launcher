"""Page 3 — Self-Build Center: zero-jargon 1-click auto-build + collapsible Advanced panel."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import shiboken6
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..builder.compiler import SUPPORTED_GPU_ARCHS, BuildOptions, resolve_build_shape
from ..builder.patches import ReleaseManifest
from ..builder.snapshots import BuildSnapshot
from ..builder.toolchain import ToolStatus, ToolchainReport
from ..builder.toolchain_installer import DEFAULT_ROCM_VERSION, InstallProgress
from ..hardware.gpu_detect import ArchRecommendation
from .i18n import I18n


def _fmt_bytes_short(num_bytes: int) -> str:
    val = float(max(0, int(num_bytes)))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} TB"


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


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


def _short_gpu_name(raw_name: str) -> str:
    """Shorten verbose adapter names slightly for friendly single-line display."""
    name = str(raw_name or "").strip()
    if name.startswith("AMD Radeon AI PRO "):
        return name.replace("AMD Radeon AI PRO ", "Radeon AI PRO ", 1)
    if name.startswith("AMD Radeon "):
        return name.replace("AMD Radeon ", "Radeon ", 1)
    return name or "AMD GPU"


def format_gpu_summary(rec: ArchRecommendation) -> str:
    """Return a friendly GPU summary without gfx* / PCI jargon."""
    gpus = [g for g in rec.detected_gpus if g.gfx_arch] or list(rec.detected_gpus)
    if not gpus:
        return ""
    counts = Counter(_short_gpu_name(g.name) for g in gpus)
    parts = [f"{cnt}× {name}" if cnt > 1 else name for name, cnt in counts.items()]
    return " + ".join(parts)


_FRIENDLY_TOOL_NAMES_ZH: dict[str, str] = {
    "rocm_sdk_override": "你指定的 ROCm Python",
    "rocm_sdk": "ROCm（TheRock）Python SDK",
    "rocm_sdk_libraries": "ROCm 运行库（libraries）",
    "_rocm_sdk_core": "ROCm 运行库",
    "_rocm_sdk_devel": "ROCm 编译工具",
    "clang": "ROCm 编译器（clang）",
    "clang++": "ROCm 编译器（clang）",
    "cmake": "CMake 构建工具",
    "ninja": "Ninja 构建工具",
    "git": "Git 源码工具",
    "vs_buildtools": "Visual Studio 生成工具",
    "vswhere": "Visual Studio 生成工具",
    "vcvars64": "Visual Studio 生成工具",
    "windows_sdk_mt_rc": "Windows SDK",
    "mt.exe": "Windows SDK",
    "rc.exe": "Windows SDK",
}

_FRIENDLY_TOOL_NAMES_EN: dict[str, str] = {
    "rocm_sdk_override": "Your Specified ROCm Python",
    "rocm_sdk": "ROCm (TheRock) Python SDK",
    "rocm_sdk_libraries": "ROCm Libraries Package",
    "_rocm_sdk_core": "ROCm Runtime",
    "_rocm_sdk_devel": "ROCm Build Tools",
    "clang": "ROCm Compiler (clang)",
    "clang++": "ROCm Compiler (clang)",
    "cmake": "CMake",
    "ninja": "Ninja",
    "git": "Git",
    "vs_buildtools": "Visual Studio Build Tools",
    "vswhere": "Visual Studio Build Tools",
    "vcvars64": "Visual Studio Build Tools",
    "windows_sdk_mt_rc": "Windows SDK",
    "mt.exe": "Windows SDK",
    "rc.exe": "Windows SDK",
}

TOOLCHAIN_DOWNLOAD_URLS: dict[str, str] = {
    "cmake": "https://cmake.org/download/",
    "ninja": "https://github.com/ninja-build/ninja/releases",
    "git": "https://git-scm.com/download/win",
    "vs_buildtools": "https://visualstudio.microsoft.com/visual-cpp-build-tools/",
    "vswhere": "https://visualstudio.microsoft.com/visual-cpp-build-tools/",
    "vcvars64": "https://visualstudio.microsoft.com/visual-cpp-build-tools/",
    "windows_sdk_mt_rc": "https://visualstudio.microsoft.com/visual-cpp-build-tools/",
    "mt.exe": "https://visualstudio.microsoft.com/visual-cpp-build-tools/",
    "rc.exe": "https://visualstudio.microsoft.com/visual-cpp-build-tools/",
    "rocm_sdk": "https://github.com/ROCm/TheRock",
    "rocm_sdk_libraries": "https://github.com/ROCm/TheRock",
    "_rocm_sdk_core": "https://github.com/ROCm/TheRock",
    "_rocm_sdk_devel": "https://github.com/ROCm/TheRock",
    "clang": "https://github.com/ROCm/TheRock",
    "clang++": "https://github.com/ROCm/TheRock",
}

TOOLCHAIN_INSTALL_COMMANDS: dict[str, str] = {
    "cmake": "pip install cmake",
    "ninja": "pip install ninja",
}

_TOOL_ROLE_I18N_KEYS: dict[str, str] = {
    "rocm_sdk_override": "builder.tool.role.rocm_sdk",
    "rocm_sdk": "builder.tool.role.rocm_sdk",
    "_rocm_sdk_core": "builder.tool.role.rocm_sdk",
    "_rocm_sdk_devel": "builder.tool.role.rocm_sdk",
    "rocm_sdk_libraries": "builder.tool.role.rocm_sdk_libraries",
    "clang": "builder.tool.role.clang",
    "clang++": "builder.tool.role.clang",
    "cmake": "builder.tool.role.cmake",
    "ninja": "builder.tool.role.ninja",
    "git": "builder.tool.role.git",
    "vs_buildtools": "builder.tool.role.vs_buildtools",
    "vswhere": "builder.tool.role.vs_buildtools",
    "vcvars64": "builder.tool.role.vs_buildtools",
    "windows_sdk_mt_rc": "builder.tool.role.windows_sdk_mt_rc",
    "mt.exe": "builder.tool.role.windows_sdk_mt_rc",
    "rc.exe": "builder.tool.role.windows_sdk_mt_rc",
}


def format_missing_toolchain_details(report: ToolchainReport, *, is_zh: bool) -> list[dict[str, str]]:
    """Deduplicate missing toolchain items into structured dicts for guidance cards."""
    name_map = _FRIENDLY_TOOL_NAMES_ZH if is_zh else _FRIENDLY_TOOL_NAMES_EN
    has_override_missing = any(
        item.status == "missing" and item.name.strip().lower() == "rocm_sdk_override"
        for item in report.items
    )
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for item in report.items:
        if item.status != "missing":
            continue
        key = item.name.strip().lower()
        if has_override_missing and key == "rocm_sdk":
            continue
        friendly = name_map.get(key, item.name)
        if friendly in seen:
            continue
        seen.add(friendly)
        detail = (item.detail_zh if is_zh else item.detail_en) or ""
        fix = (item.fix_zh if is_zh else item.fix_en) or ""
        if key == "rocm_sdk_override" and detail and fix:
            fix_text = f"{detail} {fix}"
        else:
            fix_text = fix or detail
        out.append({
            "key": key,
            "name": friendly,
            "role_key": _TOOL_ROLE_I18N_KEYS.get(key, ""),
            "fix": fix_text.strip(),
            "url": TOOLCHAIN_DOWNLOAD_URLS.get(key, ""),
            "install_cmd": TOOLCHAIN_INSTALL_COMMANDS.get(key, ""),
        })
    return out


def format_missing_toolchain_items(report: ToolchainReport, *, is_zh: bool) -> list[tuple[str, str]]:
    """Deduplicate missing toolchain items into (friendly_name, 1-line fix) pairs."""
    return [(d["name"], d["fix"]) for d in format_missing_toolchain_details(report, is_zh=is_zh)]


class _MissingEnvGuideBox(QFrame):
    """Container for per-item missing toolchain cards + re-check / docs footer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._summary_text = ""
        self._rows_layout = QVBoxLayout()
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(6)

        self.footer_row = QHBoxLayout()
        self.footer_row.setContentsMargins(0, 4, 0, 0)
        self.footer_row.setSpacing(8)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 4, 0, 0)
        outer.setSpacing(6)
        outer.addLayout(self._rows_layout)
        outer.addLayout(self.footer_row)

    def clear_rows(self) -> None:
        self._summary_text = ""
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    def add_row_widget(self, widget: QWidget) -> None:
        self._rows_layout.addWidget(widget)

    def set_summary_text(self, text: str) -> None:
        self._summary_text = text

    def text(self) -> str:
        return self._summary_text


class BuildCenterView(QWidget):
    """Layer 1: 1-Click Auto-Build Hero · Layer 2: Installed Versions · Layer 3: Collapsed Advanced."""

    recheck_toolchain_requested = Signal()
    redetect_gpu_requested = Signal()
    sync_repos_requested = Signal()
    start_build_requested = Signal(object, list)  # (BuildOptions, list[str] extra_patch_paths)
    prepare_and_build_requested = Signal(object, list)  # (BuildOptions, list[str] extra_patch_paths)
    cancel_build_requested = Signal()
    cancel_toolchain_install_requested = Signal()
    rocm_check_requested = Signal(str)  # channel
    rocm_install_requested = Signal(str, str)  # (channel, version)
    rocm_rollback_requested = Signal()
    open_settings_requested = Signal()
    import_bin_requested = Signal(str)
    activate_snapshot_requested = Signal(str)
    delete_snapshot_requested = Signal(str, bool)  # (snapshot_id, delete_files)

    def __init__(
        self,
        i18n: I18n,
        *,
        repo_root: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._repo_root: Path | None = Path(repo_root) if repo_root is not None else None
        self._snapshots: list[BuildSnapshot] = []
        self._active_build_id: str = ""
        self._manifest: ReleaseManifest | None = None
        self._toolchain: ToolchainReport | None = None
        self._gpu_recommendation: ArchRecommendation | None = None
        self._building = False
        self._installing_toolchain = False
        self._build_state = "idle"
        self._local_patches: list[str] = []
        self._missing_item_rows: list[QFrame] = []
        self._rocm_busy = False
        self._rocm_has_python = False
        self._rocm_current_version: str | None = None
        self._rocm_previous_version: str | None = None
        self._rocm_custom_python: str = ""
        self._rocm_custom_unavailable = False
        self._rocm_channel = "stable"
        self._rocm_versions: list[str] = []

        self._build_ui()
        self._i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()
        self._update_shape_badge()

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

        # =====================================================================
        # LAYER 1 (Hero Card — Visible by Default): One-Click Auto-Build
        # =====================================================================
        c_hero, l_hero, self.lbl_c_opt = _card()
        c_hero.setProperty("banner", "true")

        hero_hdr = QHBoxLayout()
        hero_hdr.setSpacing(8)
        hero_hdr.addWidget(self.lbl_c_opt)
        self.badge_primary_build = QLabel()
        self.badge_primary_build.setProperty("pill", "accent")
        hero_hdr.addWidget(self.badge_primary_build)
        hero_hdr.addStretch(1)
        self.btn_redetect_gpu = QPushButton()
        self.btn_redetect_gpu.setProperty("variant", "secondary")
        self.btn_redetect_gpu.clicked.connect(self._on_redetect_all)
        hero_hdr.addWidget(self.btn_redetect_gpu)
        l_hero.removeWidget(self.lbl_c_opt)
        l_hero.insertLayout(0, hero_hdr)

        self.lbl_primary_hint = QLabel()
        self.lbl_primary_hint.setObjectName("mutedLabel")
        self.lbl_primary_hint.setWordWrap(True)
        l_hero.addWidget(self.lbl_primary_hint)

        # 2-line plain-language auto-status summary card
        self.card_hero_status = QFrame()
        self.card_hero_status.setProperty("subcard", "true")
        hs_lay = QVBoxLayout(self.card_hero_status)
        hs_lay.setContentsMargins(14, 10, 14, 10)
        hs_lay.setSpacing(6)

        gpu_row = QHBoxLayout()
        gpu_row.setSpacing(10)
        self.lbl_hero_gpu_key = QLabel()
        self.lbl_hero_gpu_key.setObjectName("accentLabel")
        self.lbl_hero_gpu_key.setMinimumWidth(84)
        self.lbl_hero_gpu = QLabel()
        self.lbl_hero_gpu.setWordWrap(True)
        gpu_row.addWidget(self.lbl_hero_gpu_key)
        gpu_row.addWidget(self.lbl_hero_gpu, 1)
        hs_lay.addLayout(gpu_row)

        env_row = QHBoxLayout()
        env_row.setSpacing(10)
        self.lbl_hero_env_key = QLabel()
        self.lbl_hero_env_key.setObjectName("accentLabel")
        self.lbl_hero_env_key.setMinimumWidth(84)
        self.lbl_hero_env = QLabel()
        self.lbl_hero_env.setWordWrap(True)
        env_row.addWidget(self.lbl_hero_env_key)
        env_row.addWidget(self.lbl_hero_env, 1)
        hs_lay.addLayout(env_row)

        # Per-item missing-tools manual install guide (moved to default-collapsed section)
        self.btn_toggle_manual_install = QPushButton()
        self.btn_toggle_manual_install.setProperty("variant", "ghost")
        self.btn_toggle_manual_install.setCheckable(True)
        self.btn_toggle_manual_install.setChecked(False)
        self.btn_toggle_manual_install.setStyleSheet("text-align: left; padding: 4px 2px;")
        self.btn_toggle_manual_install.toggled.connect(self._on_toggle_manual_install)
        self.btn_toggle_manual_install.setVisible(False)
        hs_lay.addWidget(self.btn_toggle_manual_install)

        self.manual_install_panel = QWidget()
        mi_lay = QVBoxLayout(self.manual_install_panel)
        mi_lay.setContentsMargins(0, 0, 0, 0)
        mi_lay.setSpacing(6)
        self.lbl_manual_install_hint = QLabel()
        self.lbl_manual_install_hint.setObjectName("mutedLabel")
        self.lbl_manual_install_hint.setWordWrap(True)
        mi_lay.addWidget(self.lbl_manual_install_hint)

        self.callout_missing_env = _MissingEnvGuideBox()
        self.btn_recheck_done = QPushButton()
        self.btn_recheck_done.setProperty("variant", "secondary")
        self.btn_recheck_done.clicked.connect(self.recheck_toolchain_requested.emit)
        self.btn_open_build_docs = QPushButton()
        self.btn_open_build_docs.setProperty("variant", "ghost")
        self.btn_open_build_docs.clicked.connect(self._open_build_docs)
        self.callout_missing_env.footer_row.addWidget(self.btn_recheck_done)
        self.callout_missing_env.footer_row.addWidget(self.btn_open_build_docs)
        self.callout_missing_env.footer_row.addStretch(1)
        self.callout_missing_env.setVisible(False)
        mi_lay.addWidget(self.callout_missing_env)
        self.manual_install_panel.setVisible(False)
        hs_lay.addWidget(self.manual_install_panel)

        l_hero.addWidget(self.card_hero_status)

        # Single primary hero button + progress bar + 4-stage status label
        act_row = QHBoxLayout()
        act_row.setSpacing(12)
        self.btn_start_build = QPushButton()
        self.btn_start_build.setProperty("variant", "primary")
        self.btn_start_build.setMinimumHeight(38)
        self.btn_start_build.clicked.connect(self._on_hero_button_clicked)
        act_row.addWidget(self.btn_start_build)

        prog_col = QVBoxLayout()
        prog_col.setSpacing(4)
        self.lbl_build_step = QLabel()
        self.lbl_build_step.setObjectName("mutedLabel")
        self.lbl_build_step.setWordWrap(True)
        self.bar_build = QProgressBar()
        self.bar_build.setRange(0, 100)
        self.bar_build.setValue(0)
        self.bar_build.setFixedHeight(10)
        self.bar_build.setTextVisible(False)
        prog_col.addWidget(self.lbl_build_step)
        prog_col.addWidget(self.bar_build)
        act_row.addLayout(prog_col, 1)
        l_hero.addLayout(act_row)

        blocked_row = QHBoxLayout()
        blocked_row.setSpacing(10)
        self.lbl_build_blocked_hint = QLabel()
        self.lbl_build_blocked_hint.setObjectName("warningLabel")
        self.lbl_build_blocked_hint.setWordWrap(True)
        self.lbl_build_blocked_hint.setVisible(False)
        self.btn_open_settings_env = QPushButton()
        self.btn_open_settings_env.setProperty("variant", "secondary")
        self.btn_open_settings_env.clicked.connect(self.open_settings_requested.emit)
        self.btn_open_settings_env.setVisible(False)
        blocked_row.addWidget(self.lbl_build_blocked_hint, 1)
        blocked_row.addWidget(self.btn_open_settings_env, 0, Qt.AlignmentFlag.AlignVCenter)
        l_hero.addLayout(blocked_row)

        # Compact log drawer toggle (collapsed when idle; auto-expands on build/error)
        log_hdr = QHBoxLayout()
        self.btn_toggle_log = QPushButton()
        self.btn_toggle_log.setProperty("variant", "secondary")
        self.btn_toggle_log.setCheckable(True)
        self.btn_toggle_log.setChecked(False)
        self.btn_toggle_log.toggled.connect(self._on_toggle_log)
        log_hdr.addWidget(self.btn_toggle_log)
        log_hdr.addStretch(1)
        l_hero.addLayout(log_hdr)

        self.txt_build_log = QPlainTextEdit()
        self.txt_build_log.setReadOnly(True)
        self.txt_build_log.setFixedHeight(130)
        self.txt_build_log.setMaximumBlockCount(4000)
        self.txt_build_log.setVisible(False)
        l_hero.addWidget(self.txt_build_log)

        lay.addWidget(c_hero)

        # =====================================================================
        # LAYER 2 (Clean Card — Visible by Default): Installed Engine Versions
        # =====================================================================
        c_snap, l_snap, self.lbl_c_snap = _card()
        snap_hdr = QHBoxLayout()
        snap_hdr.setSpacing(8)
        snap_hdr.addWidget(self.lbl_c_snap)
        snap_hdr.addStretch(1)
        self.btn_inspect = QPushButton()
        self.btn_inspect.setProperty("variant", "secondary")
        self.btn_inspect.clicked.connect(self._inspect_selected)
        self.btn_import_bin = QPushButton()
        self.btn_import_bin.setProperty("variant", "secondary")
        self.btn_import_bin.clicked.connect(self._import_bin)
        snap_hdr.addWidget(self.btn_inspect)
        snap_hdr.addWidget(self.btn_import_bin)
        l_snap.removeWidget(self.lbl_c_snap)
        l_snap.insertLayout(0, snap_hdr)

        self.lbl_snap_empty = QLabel()
        self.lbl_snap_empty.setObjectName("mutedLabel")
        self.lbl_snap_empty.setWordWrap(True)
        l_snap.addWidget(self.lbl_snap_empty)

        self.snap_table = QTableWidget(0, 3)
        self.snap_table.setAlternatingRowColors(True)
        self.snap_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.snap_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.snap_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.snap_table.verticalHeader().setVisible(False)
        sh = self.snap_table.horizontalHeader()
        sh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        sh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        sh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.snap_table.setFixedHeight(160)
        l_snap.addWidget(self.snap_table)
        lay.addWidget(c_snap)

        # =====================================================================
        # ROCm Version Management Card
        # =====================================================================
        c_rocm, l_rocm, self.lbl_c_rocm = _card()
        rocm_hdr = QHBoxLayout()
        rocm_hdr.setSpacing(8)
        rocm_hdr.addWidget(self.lbl_c_rocm)
        rocm_hdr.addStretch(1)
        self.lbl_rocm_current_key = QLabel()
        self.lbl_rocm_current_key.setObjectName("mutedLabel")
        self.badge_rocm_current = QLabel()
        self.badge_rocm_current.setProperty("pill", "info")
        rocm_hdr.addWidget(self.lbl_rocm_current_key)
        rocm_hdr.addWidget(self.badge_rocm_current)
        l_rocm.removeWidget(self.lbl_c_rocm)
        l_rocm.insertLayout(0, rocm_hdr)

        self.lbl_rocm_need_prepare = QLabel()
        self.lbl_rocm_need_prepare.setObjectName("warningLabel")
        self.lbl_rocm_need_prepare.setWordWrap(True)
        self.lbl_rocm_need_prepare.setVisible(False)
        l_rocm.addWidget(self.lbl_rocm_need_prepare)

        self.lbl_rocm_custom_override = QLabel()
        self.lbl_rocm_custom_override.setObjectName("warningLabel")
        self.lbl_rocm_custom_override.setWordWrap(True)
        self.lbl_rocm_custom_override.setVisible(False)
        l_rocm.addWidget(self.lbl_rocm_custom_override)

        rocm_ch_row = QHBoxLayout()
        rocm_ch_row.setSpacing(10)
        self.lbl_rocm_channel = QLabel()
        self.combo_rocm_channel = QComboBox()
        self.combo_rocm_channel.addItem("", "stable")
        self.combo_rocm_channel.addItem("", "nightly")
        self.combo_rocm_channel.currentIndexChanged.connect(self._on_rocm_channel_changed)
        self.btn_rocm_check = QPushButton()
        self.btn_rocm_check.setProperty("variant", "secondary")
        self.btn_rocm_check.clicked.connect(self._on_rocm_check_clicked)
        rocm_ch_row.addWidget(self.lbl_rocm_channel)
        rocm_ch_row.addWidget(self.combo_rocm_channel)
        rocm_ch_row.addWidget(self.btn_rocm_check)
        rocm_ch_row.addStretch(1)
        l_rocm.addLayout(rocm_ch_row)

        self.lbl_rocm_nightly_warn = QLabel()
        self.lbl_rocm_nightly_warn.setObjectName("warningLabel")
        self.lbl_rocm_nightly_warn.setWordWrap(True)
        self.lbl_rocm_nightly_warn.setVisible(False)
        l_rocm.addWidget(self.lbl_rocm_nightly_warn)

        rocm_ver_row = QHBoxLayout()
        rocm_ver_row.setSpacing(10)
        self.lbl_rocm_versions = QLabel()
        self.combo_rocm_versions = QComboBox()
        self.combo_rocm_versions.setMinimumWidth(180)
        self.btn_rocm_install = QPushButton()
        self.btn_rocm_install.setProperty("variant", "primary")
        self.btn_rocm_install.clicked.connect(self._on_rocm_install_clicked)
        self.btn_rocm_rollback = QPushButton()
        self.btn_rocm_rollback.setProperty("variant", "secondary")
        self.btn_rocm_rollback.clicked.connect(self.rocm_rollback_requested.emit)
        rocm_ver_row.addWidget(self.lbl_rocm_versions)
        rocm_ver_row.addWidget(self.combo_rocm_versions)
        rocm_ver_row.addWidget(self.btn_rocm_install)
        rocm_ver_row.addWidget(self.btn_rocm_rollback)
        rocm_ver_row.addStretch(1)
        l_rocm.addLayout(rocm_ver_row)

        lay.addWidget(c_rocm)

        # =====================================================================
        # LAYER 3 (Collapsed by Default!): Advanced Build Options
        # =====================================================================
        self.btn_toggle_advanced = QPushButton()
        self.btn_toggle_advanced.setProperty("variant", "secondary")
        self.btn_toggle_advanced.setCheckable(True)
        self.btn_toggle_advanced.setChecked(False)
        self.btn_toggle_advanced.setStyleSheet("text-align: left; padding: 8px 14px;")
        self.btn_toggle_advanced.toggled.connect(self._on_toggle_advanced)
        lay.addWidget(self.btn_toggle_advanced)

        self.advanced_panel = QWidget()
        adv_lay = QVBoxLayout(self.advanced_panel)
        adv_lay.setContentsMargins(0, 0, 0, 0)
        adv_lay.setSpacing(12)
        self.advanced_panel.setVisible(False)

        # Advanced Card A: Expert Build Parameters (GPU Arches, Shape A/B, CMake flags, Sync & Patches)
        c_adv_opt, l_adv_opt, self.lbl_adv_opt = _card()

        sync_row = QHBoxLayout()
        sync_row.setSpacing(10)
        self.btn_sync = QPushButton()
        self.btn_sync.setProperty("variant", "secondary")
        self.btn_sync.clicked.connect(self.sync_repos_requested.emit)
        self.lbl_manifest = QLabel()
        self.lbl_manifest.setObjectName("mutedLabel")
        self.lbl_manifest.setWordWrap(True)
        sync_row.addWidget(self.btn_sync)
        sync_row.addWidget(self.lbl_manifest, 1)
        l_adv_opt.addLayout(sync_row)

        # Technical GPU detection details (with gfx* arch badge & reason)
        self.card_gpu_detect = QFrame()
        self.card_gpu_detect.setProperty("subcard", "true")
        gdl = QVBoxLayout(self.card_gpu_detect)
        gdl.setContentsMargins(12, 8, 12, 8)
        gdl.setSpacing(4)
        gd_hdr = QHBoxLayout()
        gd_hdr.setSpacing(8)
        self.lbl_gpu_detect_title = QLabel()
        self.lbl_gpu_detect_title.setObjectName("accentLabel")
        self.badge_gpu_detect = QLabel()
        self.badge_gpu_detect.setProperty("pill", "info")
        gd_hdr.addWidget(self.lbl_gpu_detect_title)
        gd_hdr.addWidget(self.badge_gpu_detect)
        gd_hdr.addStretch(1)
        gdl.addLayout(gd_hdr)
        self.lbl_gpu_detect_reason = QLabel()
        self.lbl_gpu_detect_reason.setObjectName("mutedLabel")
        self.lbl_gpu_detect_reason.setWordWrap(True)
        gdl.addWidget(self.lbl_gpu_detect_reason)
        l_adv_opt.addWidget(self.card_gpu_detect)

        arch_row1 = QHBoxLayout()
        arch_row1.setSpacing(10)
        self.lbl_arch = QLabel()
        arch_row1.addWidget(self.lbl_arch)
        self.arch_checks: dict[str, QCheckBox] = {}
        for arch in SUPPORTED_GPU_ARCHS:
            chk = QCheckBox(arch)
            chk.setChecked(arch == "gfx1201")
            chk.toggled.connect(self._update_shape_badge)
            self.arch_checks[arch] = chk
            arch_row1.addWidget(chk)
        arch_row1.addStretch(1)
        l_adv_opt.addLayout(arch_row1)

        arch_row2 = QHBoxLayout()
        arch_row2.setSpacing(10)
        self.lbl_custom_arch = QLabel()
        self.edit_custom_arch = QLineEdit()
        self.edit_custom_arch.setMaximumWidth(160)
        self.edit_custom_arch.textChanged.connect(self._update_shape_badge)
        self.badge_shape = QLabel()
        self.badge_shape.setProperty("pill", "info")
        arch_row2.addWidget(self.lbl_custom_arch)
        arch_row2.addWidget(self.edit_custom_arch)
        arch_row2.addStretch(1)
        arch_row2.addWidget(self.badge_shape)
        l_adv_opt.addLayout(arch_row2)

        flags_grid = QGridLayout()
        flags_grid.setContentsMargins(0, 0, 0, 0)
        flags_grid.setHorizontalSpacing(14)
        flags_grid.setVerticalSpacing(6)
        self.chk_graphs = QCheckBox()
        self.chk_graphs.setChecked(True)
        self.chk_mfma = QCheckBox()
        self.chk_mfma.setChecked(True)
        self.chk_novmm = QCheckBox()
        self.chk_novmm.setChecked(True)
        self.chk_rccl = QCheckBox()
        self.chk_rccl.setChecked(False)
        self.chk_inc = QCheckBox()
        self.chk_inc.setChecked(True)
        # 2-row grid (3 + 2) prevents horizontal overflow at 1100x720 in zh/en
        flags_grid.addWidget(self.chk_graphs, 0, 0)
        flags_grid.addWidget(self.chk_mfma, 0, 1)
        flags_grid.addWidget(self.chk_novmm, 0, 2)
        flags_grid.addWidget(self.chk_rccl, 1, 0)
        flags_grid.addWidget(self.chk_inc, 1, 1)
        flags_grid.setColumnStretch(3, 1)
        l_adv_opt.addLayout(flags_grid)

        patch_hdr = QHBoxLayout()
        self.lbl_patches = QLabel()
        self.lbl_patches.setObjectName("mutedLabel")
        self.btn_add_patch = QPushButton()
        self.btn_add_patch.clicked.connect(self._add_local_patch)
        self.btn_remove_patch = QPushButton()
        self.btn_remove_patch.clicked.connect(self._remove_selected_patch)
        patch_hdr.addWidget(self.lbl_patches, 1)
        patch_hdr.addWidget(self.btn_add_patch)
        patch_hdr.addWidget(self.btn_remove_patch)
        l_adv_opt.addLayout(patch_hdr)

        self.patch_list = QListWidget()
        self.patch_list.setFixedHeight(74)
        l_adv_opt.addWidget(self.patch_list)
        adv_lay.addWidget(c_adv_opt)

        # Advanced Card B: Full Toolchain Health Path Table (7+ rows)
        c_tc, l_tc, self.lbl_c_tc = _card()
        tc_hdr = QHBoxLayout()
        tc_hdr.addWidget(self.lbl_c_tc)
        tc_hdr.addStretch(1)
        self.badge_tc = QLabel("--")
        self.badge_tc.setProperty("pill", "true")
        self.btn_recheck = QPushButton()
        self.btn_recheck.setProperty("variant", "secondary")
        self.btn_recheck.clicked.connect(self.recheck_toolchain_requested.emit)
        tc_hdr.addWidget(self.badge_tc)
        tc_hdr.addWidget(self.btn_recheck)
        l_tc.removeWidget(self.lbl_c_tc)
        l_tc.insertLayout(0, tc_hdr)

        self.tc_table = QTableWidget(0, 4)
        self.tc_table.setAlternatingRowColors(True)
        self.tc_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tc_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tc_table.verticalHeader().setVisible(False)
        th = self.tc_table.horizontalHeader()
        th.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        th.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tc_table.setFixedHeight(210)
        l_tc.addWidget(self.tc_table)
        adv_lay.addWidget(c_tc)

        lay.addWidget(self.advanced_panel)
        lay.addStretch(1)

    def _on_redetect_all(self) -> None:
        self.redetect_gpu_requested.emit()
        self.recheck_toolchain_requested.emit()

    def _on_toggle_advanced(self, checked: bool) -> None:
        self.advanced_panel.setVisible(bool(checked))
        self.btn_toggle_advanced.setText(
            self._i18n.tr("builder.advanced.hide" if checked else "builder.advanced.show")
        )

    def _on_toggle_log(self, checked: bool) -> None:
        self.txt_build_log.setVisible(bool(checked))
        self.btn_toggle_log.setText(
            self._i18n.tr("builder.log.hide" if checked else "builder.log.show")
        )

    def _on_toggle_manual_install(self, checked: bool) -> None:
        self.manual_install_panel.setVisible(bool(checked))
        self.btn_toggle_manual_install.setText(
            self._i18n.tr("builder.manual.hide" if checked else "builder.manual.show")
        )

    def _rocm_override_blocked_item(self) -> ToolStatus | None:
        if self._toolchain is None:
            return None
        for item in self._toolchain.items:
            if item.name == "rocm_sdk_override" and item.status == "missing":
                return item
        return None

    def _is_rocm_override_blocked(self) -> bool:
        return self._toolchain is not None and self._toolchain.rocm_override_blocked

    def _rocm_override_blocked_message(self) -> str:
        if self._toolchain is None:
            return ""
        is_zh = self._i18n.language == "zh"
        item = self._rocm_override_blocked_item()
        if is_zh:
            detail = (self._toolchain.rocm_override_error_zh or (item.detail_zh if item else "")).strip()
            fix = ((item.fix_zh if item else "") or self._i18n.tr("builder.rocm.override_blocked_fix")).strip()
        else:
            detail = (self._toolchain.rocm_override_error_en or (item.detail_en if item else "")).strip()
            fix = ((item.fix_en if item else "") or self._i18n.tr("builder.rocm.override_blocked_fix")).strip()
        if detail and fix:
            sep = "" if detail.endswith(("。", ".", "!", "！")) else ("。" if is_zh else ". ")
            return f"{detail}{sep}{fix}"
        if detail:
            return detail
        return self._i18n.tr("builder.rocm.override_blocked_short")

    def _on_hero_button_clicked(self) -> None:
        if self._installing_toolchain:
            self.cancel_toolchain_install_requested.emit()
        elif self._building:
            self.cancel_build_requested.emit()
        elif self._is_rocm_override_blocked():
            return
        elif self._toolchain is not None and not self._toolchain.ready:
            self.prepare_and_build_requested.emit(self.build_options(), self._checked_extra_patches())
        else:
            self._on_start_build()

    def set_selected_archs(self, archs: list[str]) -> None:
        wanted = {a.strip() for a in archs if a.strip()}
        custom: list[str] = []
        for a, chk in self.arch_checks.items():
            chk.setChecked(a in wanted)
        for w in archs:
            if w.strip() and w.strip() not in self.arch_checks:
                custom.append(w.strip())
        self.edit_custom_arch.setText(",".join(custom))
        self._update_shape_badge()

    def _selected_archs(self) -> list[str]:
        archs = [a for a, chk in self.arch_checks.items() if chk.isChecked()]
        custom = self.edit_custom_arch.text().strip()
        if custom:
            for part in custom.replace(";", ",").split(","):
                p = part.strip()
                if p and p not in archs:
                    archs.append(p)
        return archs or ["gfx1201"]

    def apply_gpu_recommendation(
        self,
        rec: ArchRecommendation,
        *,
        preselect: bool = True,
    ) -> None:
        self._gpu_recommendation = rec
        if preselect and rec.recommended_arches:
            self.set_selected_archs(rec.recommended_arches)
        self._render_gpu_recommendation()

    def _render_gpu_recommendation(self) -> None:
        t = self._i18n.tr
        rec = self._gpu_recommendation
        if rec is None:
            self.lbl_hero_gpu.setText(t("builder.hero.gpu_checking"))
            self.lbl_hero_gpu.setObjectName("mutedLabel")
            self.badge_gpu_detect.setText(t("gpu.detect.badge_none"))
            self.badge_gpu_detect.setProperty("pill", "info")
            self.lbl_gpu_detect_reason.setText(t("gpu.detect.checking"))
            _repolish(self.lbl_hero_gpu)
            _repolish(self.badge_gpu_detect)
            return

        summary = format_gpu_summary(rec)
        arches_txt = ", ".join(rec.recommended_arches)
        if not rec.detected_gpus or (rec.unmapped_gpus and len(rec.unmapped_gpus) == len(rec.detected_gpus)):
            self.lbl_hero_gpu.setText(t("builder.hero.gpu_none"))
            self.lbl_hero_gpu.setObjectName("warningLabel")
            self.badge_gpu_detect.setText(t("gpu.detect.badge_none"))
            self.badge_gpu_detect.setProperty("pill", "warn")
        elif rec.is_mixed_arch:
            self.lbl_hero_gpu.setText(t("builder.hero.gpu_mixed", summary=summary))
            self.lbl_hero_gpu.setObjectName("okLabel")
            self.badge_gpu_detect.setText(t("gpu.detect.badge_mixed", arches=arches_txt))
            self.badge_gpu_detect.setProperty("pill", "accent")
        else:
            self.lbl_hero_gpu.setText(t("builder.hero.gpu_single", summary=summary))
            self.lbl_hero_gpu.setObjectName("okLabel")
            self.badge_gpu_detect.setText(t("gpu.detect.badge_single", arches=arches_txt))
            self.badge_gpu_detect.setProperty("pill", "ok")
        _repolish(self.lbl_hero_gpu)
        _repolish(self.badge_gpu_detect)
        self.lbl_gpu_detect_reason.setText(rec.reason_zh if self._i18n.language == "zh" else rec.reason_en)

    def _update_shape_badge(self) -> None:
        archs = self._selected_archs()
        shape = resolve_build_shape(BuildOptions(gpu_targets=archs))
        if shape == "shape_b":
            self.badge_shape.setText(self._i18n.tr("builder.shape.b"))
            self.badge_shape.setProperty("pill", "warn")
        elif len(archs) > 1:
            self.badge_shape.setText(self._i18n.tr("builder.shape.a_mixed"))
            self.badge_shape.setProperty("pill", "accent")
        else:
            self.badge_shape.setText(self._i18n.tr("builder.shape.a"))
            self.badge_shape.setProperty("pill", "info")
        _repolish(self.badge_shape)

    def _build_docs_path(self) -> Path | None:
        if self._repo_root is None:
            return None
        cand = self._repo_root / "docs" / "WINDOWS-BUILD.md"
        return cand if cand.is_file() else None

    def _open_build_docs(self) -> None:
        doc_path = self._build_docs_path()
        if doc_path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(doc_path.resolve())))

    _COPY_RESET_MS: int = 1500

    def _copy_install_command(self, cmd: str, btn: QPushButton) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(cmd)
        btn.setText(self._i18n.tr("common.copied"))
        prev_timer = getattr(btn, "_copy_reset_timer", None)
        if isinstance(prev_timer, QTimer) and shiboken6.isValid(prev_timer):
            prev_timer.stop()
            prev_timer.deleteLater()
        timer = QTimer(btn)
        timer.setSingleShot(True)
        timer.setInterval(self._COPY_RESET_MS)
        btn._copy_reset_timer = timer  # type: ignore[attr-defined]

        def _restore() -> None:
            if shiboken6.isValid(btn):
                btn.setText(self._i18n.tr("builder.guide.copy_cmd"))
            if shiboken6.isValid(timer):
                timer.deleteLater()

        timer.timeout.connect(_restore)
        timer.start()

    def set_toolchain(self, report: ToolchainReport) -> None:
        self._toolchain = report
        self._render_toolchain()

    def _render_toolchain(self) -> None:
        t = self._i18n.tr
        self.btn_recheck_done.setText(t("builder.guide.recheck_done"))
        self.btn_open_build_docs.setText(t("builder.guide.open_docs"))
        self.btn_open_build_docs.setVisible(self._build_docs_path() is not None)

        if self._toolchain is None:
            self.lbl_hero_env.setText(t("builder.hero.env_checking"))
            self.lbl_hero_env.setObjectName("mutedLabel")
            self.callout_missing_env.clear_rows()
            self._missing_item_rows.clear()
            self.callout_missing_env.setVisible(False)
            self.btn_toggle_manual_install.setVisible(False)
            self.manual_install_panel.setVisible(False)
            _repolish(self.lbl_hero_env)
            self._refresh_hero_button()
            return

        report = self._toolchain
        is_zh = self._i18n.language == "zh"

        # Plain-language Hero status + per-item install guidance rows
        self.callout_missing_env.clear_rows()
        self._missing_item_rows.clear()
        if report.ready:
            self.lbl_hero_env.setText(t("builder.hero.env_ready"))
            self.lbl_hero_env.setObjectName("okLabel")
            self.callout_missing_env.setVisible(False)
            self.btn_toggle_manual_install.setVisible(False)
            self.manual_install_panel.setVisible(False)
        else:
            details = format_missing_toolchain_details(report, is_zh=is_zh)
            if self._is_rocm_override_blocked():
                override_item = self._rocm_override_blocked_item()
                override_detail = (
                    (report.rocm_override_error_zh or (override_item.detail_zh if override_item else ""))
                    if is_zh
                    else (report.rocm_override_error_en or (override_item.detail_en if override_item else ""))
                )
                self.lbl_hero_env.setText(override_detail or self._rocm_override_blocked_message())
                self.lbl_hero_env.setObjectName("warningLabel")
            else:
                names = ("、" if is_zh else ", ").join(d["name"] for d in details) or "-"
                self.lbl_hero_env.setText(t("builder.hero.env_missing", items=names))
                self.lbl_hero_env.setObjectName("warningLabel")
            summary_lines: list[str] = []
            for d in details:
                name = d["name"]
                fix = d["fix"]
                role = t(d["role_key"]) if d["role_key"] else ""
                url = d["url"]
                cmd = d["install_cmd"]
                summary_lines.append(
                    f"• {name}：{fix}" if is_zh and fix else (f"• {name}: {fix}" if fix else f"• {name}")
                )

                row_card = QFrame()
                row_card.setProperty("subcard", "true")
                rl = QHBoxLayout(row_card)
                rl.setContentsMargins(10, 8, 10, 8)
                rl.setSpacing(10)

                info_col = QVBoxLayout()
                info_col.setContentsMargins(0, 0, 0, 0)
                info_col.setSpacing(2)
                lbl_name = QLabel(name)
                lbl_name.setObjectName("cardTitle")
                lbl_name.setWordWrap(True)
                info_col.addWidget(lbl_name)
                if role:
                    lbl_role = QLabel(role)
                    lbl_role.setObjectName("mutedLabel")
                    lbl_role.setWordWrap(True)
                    info_col.addWidget(lbl_role)
                if fix:
                    lbl_fix = QLabel(fix)
                    lbl_fix.setWordWrap(True)
                    info_col.addWidget(lbl_fix)
                rl.addLayout(info_col, 1)

                btn_col = QVBoxLayout()
                btn_col.setContentsMargins(0, 0, 0, 0)
                btn_col.setSpacing(6)
                if url:
                    btn_dl = QPushButton(t("builder.guide.open_download"))
                    btn_dl.setProperty("variant", "secondary")
                    btn_dl.setToolTip(url)
                    btn_dl.clicked.connect(lambda _=False, u=url: QDesktopServices.openUrl(QUrl(u)))
                    btn_col.addWidget(btn_dl)
                if cmd:
                    btn_cmd = QPushButton(t("builder.guide.copy_cmd"))
                    btn_cmd.setProperty("variant", "secondary")
                    btn_cmd.setToolTip(cmd)
                    btn_cmd.clicked.connect(lambda _=False, c=cmd, b=btn_cmd: self._copy_install_command(c, b))
                    btn_col.addWidget(btn_cmd)
                btn_col.addStretch(1)
                rl.addLayout(btn_col)

                self.callout_missing_env.add_row_widget(row_card)
                self._missing_item_rows.append(row_card)

            if summary_lines:
                self.callout_missing_env.set_summary_text("\n".join(summary_lines))
                self.callout_missing_env.setVisible(True)
                self.btn_toggle_manual_install.setVisible(True)
                self.manual_install_panel.setVisible(self.btn_toggle_manual_install.isChecked())
            else:
                self.callout_missing_env.setVisible(False)
                self.btn_toggle_manual_install.setVisible(False)
                self.manual_install_panel.setVisible(False)
        _repolish(self.lbl_hero_env)
        self._refresh_hero_button()

        # Detailed 7+ row table inside collapsed Advanced panel
        self.badge_tc.setText(t("common.ready") if report.ready else t("common.missing"))
        self.badge_tc.setProperty("pill", "ok" if report.ready else "warn")
        _repolish(self.badge_tc)

        self.tc_table.setRowCount(len(report.items))
        for row, item in enumerate(report.items):
            st_text = {"ok": "OK", "warn": "WARN", "missing": "MISSING"}.get(item.status, item.status.upper())
            ver_or_path = " · ".join(x for x in (item.version, item.path) if x) or "-"
            hint = item.detail_zh if is_zh else item.detail_en
            fix = item.fix_zh if is_zh else item.fix_en
            if fix and item.status != "ok":
                hint = f"{hint} — {fix}" if hint else fix

            cells = [item.name, st_text, ver_or_path, hint]
            for col, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if col == 1:
                    color = "#22C55E" if item.status == "ok" else ("#F59E0B" if item.status == "warn" else "#EF4444")
                    it.setForeground(QColor(color))
                self.tc_table.setItem(row, col, it)

    def set_manifest(self, manifest: ReleaseManifest | None) -> None:
        self._manifest = manifest
        if manifest is None:
            self.lbl_manifest.setText(self._i18n.tr("builder.manifest.none"))
        else:
            self.lbl_manifest.setText(
                f"release.json: {manifest.release} · base={manifest.base[:10]} · blocks={manifest.n_blocks} (default={manifest.n_default}, opt={manifest.n_optional})"
            )

    def set_wip_patches(self, patches: list[dict[str, object]] | list[Path]) -> None:
        # Preserve previously checked paths across refreshes (P2-4)
        previously_checked = set(self._checked_extra_patches())
        self.patch_list.clear()
        for p in patches:
            if isinstance(p, dict):
                raw_path = str(p.get("path") or "").strip()
                label = str(p.get("rel_path") or p.get("name") or raw_path).strip()
            else:
                raw_path = str(p)
                label = str(p.name) if isinstance(p, Path) else str(p)
            if not raw_path:
                continue
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, raw_path)
            item.setData(Qt.ItemDataRole.UserRole + 1, "wip")
            item.setToolTip(raw_path)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if raw_path in previously_checked else Qt.CheckState.Unchecked
            )
            self.patch_list.addItem(item)
        for lp in self._local_patches:
            item = QListWidgetItem(Path(lp).name)
            item.setData(Qt.ItemDataRole.UserRole, lp)
            item.setData(Qt.ItemDataRole.UserRole + 1, "local")
            item.setToolTip(lp)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.patch_list.addItem(item)

    def _add_local_patch(self) -> None:
        f, _ = QFileDialog.getOpenFileName(
            self, self._i18n.tr("builder.patches.add"), "", "Patch (*.patch *.diff);;All (*.*)"
        )
        if f and f not in self._local_patches:
            self._local_patches.append(f)
            item = QListWidgetItem(Path(f).name)
            item.setData(Qt.ItemDataRole.UserRole, f)
            item.setData(Qt.ItemDataRole.UserRole + 1, "local")
            item.setToolTip(f)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.patch_list.addItem(item)

    def _remove_selected_patch(self) -> None:
        row = self.patch_list.currentRow()
        if row < 0:
            return
        it = self.patch_list.item(row)
        if it is None:
            return
        kind = it.data(Qt.ItemDataRole.UserRole + 1)
        path_val = str(it.data(Qt.ItemDataRole.UserRole) or it.text())
        if kind == "local" or path_val in self._local_patches:
            if path_val in self._local_patches:
                self._local_patches.remove(path_val)
            self.patch_list.takeItem(row)
        else:
            it.setCheckState(Qt.CheckState.Unchecked)

    def checked_extra_patches(self) -> list[str]:
        """Return file paths of all checked wip/ and local .patch entries."""
        out: list[str] = []
        for i in range(self.patch_list.count()):
            it = self.patch_list.item(i)
            if it and it.checkState() == Qt.CheckState.Checked:
                raw_path = it.data(Qt.ItemDataRole.UserRole)
                out.append(str(raw_path) if raw_path else it.text())
        return out

    def _checked_extra_patches(self) -> list[str]:
        return self.checked_extra_patches()

    def build_options(self) -> BuildOptions:
        return BuildOptions(
            gpu_targets=self._selected_archs(),
            hip_graphs=self.chk_graphs.isChecked(),
            hip_mmq_mfma=self.chk_mfma.isChecked(),
            hip_no_vmm=self.chk_novmm.isChecked(),
            hip_rccl=self.chk_rccl.isChecked(),
            incremental=self.chk_inc.isChecked(),
        )

    def _on_start_build(self) -> None:
        self.start_build_requested.emit(self.build_options(), self._checked_extra_patches())

    def _refresh_hero_button(self) -> None:
        t = self._i18n.tr
        if self._installing_toolchain:
            self.btn_start_build.setText(t("builder.cancel_install"))
            self.btn_start_build.setToolTip(t("builder.cancel_install.tip"))
            self.btn_start_build.setProperty("variant", "danger")
            self.btn_start_build.setEnabled(True)
            self.lbl_build_blocked_hint.setVisible(False)
            self.btn_open_settings_env.setVisible(False)
        elif self._building:
            self.btn_start_build.setText(t("builder.cancel"))
            self.btn_start_build.setToolTip("")
            self.btn_start_build.setProperty("variant", "danger")
            self.btn_start_build.setEnabled(True)
            self.lbl_build_blocked_hint.setVisible(False)
            self.btn_open_settings_env.setVisible(False)
        elif self._is_rocm_override_blocked():
            blocked_msg = self._rocm_override_blocked_message()
            self.btn_start_build.setText(t("builder.prepare_and_build"))
            self.btn_start_build.setToolTip(blocked_msg)
            self.btn_start_build.setProperty("variant", "primary")
            self.btn_start_build.setEnabled(False)
            self.lbl_build_blocked_hint.setText(blocked_msg)
            self.lbl_build_blocked_hint.setVisible(True)
            self.btn_open_settings_env.setVisible(True)
        else:
            env_incomplete = self._toolchain is not None and not self._toolchain.ready
            if env_incomplete:
                self.btn_start_build.setText(t("builder.prepare_and_build"))
                self.btn_start_build.setToolTip(t("builder.prepare_and_build.tip"))
            else:
                self.btn_start_build.setText(t("builder.start"))
                self.btn_start_build.setToolTip(t("builder.start.tip"))
            self.btn_start_build.setProperty("variant", "primary")
            self.btn_start_build.setEnabled(True)
            self.lbl_build_blocked_hint.setVisible(False)
            self.btn_open_settings_env.setVisible(False)
        _repolish(self.btn_start_build)
        self._refresh_rocm_controls()

    def set_toolchain_installing(self, active: bool) -> None:
        self._installing_toolchain = bool(active)
        if active:
            self._build_state = "installing_env"
            self.btn_toggle_log.setChecked(True)
            self.bar_build.setValue(0)
            self.lbl_build_step.setText(self._i18n.tr("builder.install.planning"))
        elif self._build_state == "installing_env":
            self._build_state = "idle"
        self._refresh_hero_button()

    def set_toolchain_progress(self, progress: InstallProgress) -> None:
        t = self._i18n.tr
        pct = int(round(max(0.0, min(1.0, float(progress.fraction))) * 100.0))
        self.bar_build.setValue(pct)
        stage_label = t(progress.stage_key)
        step = max(1, int(progress.step_index))
        total = max(1, int(progress.total_steps))
        if int(progress.bytes_total) > 0:
            self.lbl_build_step.setText(
                t(
                    "builder.install.progress_step_dl",
                    step=step,
                    total=total,
                    stage=stage_label,
                    done=_fmt_bytes_short(int(progress.bytes_downloaded)),
                    total_size=_fmt_bytes_short(int(progress.bytes_total)),
                )
            )
        else:
            self.lbl_build_step.setText(
                t(
                    "builder.install.progress_step",
                    step=step,
                    total=total,
                    stage=stage_label,
                )
            )

    def _on_rocm_channel_changed(self) -> None:
        self._rocm_channel = str(self.combo_rocm_channel.currentData() or "stable")
        self.lbl_rocm_nightly_warn.setVisible(self._rocm_channel == "nightly")

    def _on_rocm_check_clicked(self) -> None:
        ch = str(self.combo_rocm_channel.currentData() or "stable")
        self.rocm_check_requested.emit(ch)

    def _on_rocm_install_clicked(self) -> None:
        ver = str(self.combo_rocm_versions.currentData() or self.combo_rocm_versions.currentText() or "").strip()
        if not ver:
            return
        ch = str(self.combo_rocm_channel.currentData() or "stable")
        self.rocm_install_requested.emit(ch, ver)

    def set_rocm_state(
        self,
        *,
        current_version: str | None,
        previous_version: str | None,
        has_toolchain_python: bool,
        custom_rocm_python: str | None = None,
        custom_rocm_unavailable: bool = False,
    ) -> None:
        self._rocm_current_version = current_version or None
        self._rocm_previous_version = previous_version or None
        self._rocm_has_python = bool(has_toolchain_python)
        self._rocm_custom_python = str(custom_rocm_python or "").strip()
        self._rocm_custom_unavailable = bool(custom_rocm_unavailable)
        self._refresh_rocm_controls()

    def set_rocm_versions(self, versions: list[str], channel: str | None = None) -> None:
        if channel in {"stable", "nightly"}:
            self._rocm_channel = channel
            idx = self.combo_rocm_channel.findData(channel)
            if idx >= 0:
                self.combo_rocm_channel.blockSignals(True)
                self.combo_rocm_channel.setCurrentIndex(idx)
                self.combo_rocm_channel.blockSignals(False)
        self._rocm_versions = list(versions)
        self.combo_rocm_versions.clear()
        for ver in self._rocm_versions:
            self.combo_rocm_versions.addItem(ver, ver)
        if DEFAULT_ROCM_VERSION in self._rocm_versions:
            idx_def = self.combo_rocm_versions.findData(DEFAULT_ROCM_VERSION)
            if idx_def >= 0:
                self.combo_rocm_versions.setCurrentIndex(idx_def)
        self._refresh_rocm_controls()

    def set_rocm_busy(self, busy: bool) -> None:
        self._rocm_busy = bool(busy)
        self._refresh_rocm_controls()

    def _refresh_rocm_controls(self) -> None:
        t = self._i18n.tr
        if self._rocm_current_version:
            self.badge_rocm_current.setText(self._rocm_current_version)
            self.badge_rocm_current.setProperty("pill", "ok")
        else:
            self.badge_rocm_current.setText(t("builder.rocm.not_installed"))
            self.badge_rocm_current.setProperty("pill", "warn")
        _repolish(self.badge_rocm_current)

        has_custom = bool(self._rocm_custom_python)
        if has_custom:
            custom_unavailable = bool(
                self._rocm_custom_unavailable
                or (not self._rocm_has_python)
                or self._is_rocm_override_blocked()
            )
            msg_key = (
                "builder.rocm.custom_override_unavailable"
                if custom_unavailable
                else "builder.rocm.custom_override"
            )
            self.lbl_rocm_custom_override.setText(t(msg_key, path=self._rocm_custom_python))
            self.lbl_rocm_custom_override.setVisible(True)
            self.lbl_rocm_need_prepare.setVisible(False)
        else:
            self.lbl_rocm_custom_override.setVisible(False)
            self.lbl_rocm_need_prepare.setVisible(not self._rocm_has_python)

        self.lbl_rocm_nightly_warn.setVisible(self._rocm_channel == "nightly")

        busy_any = self._rocm_busy or self._installing_toolchain or self._building
        can_query = self._rocm_has_python and not busy_any and not has_custom
        self.combo_rocm_channel.setEnabled(can_query)
        self.btn_rocm_check.setEnabled(can_query)
        self.combo_rocm_versions.setEnabled(can_query and self.combo_rocm_versions.count() > 0)
        self.btn_rocm_install.setEnabled(can_query and self.combo_rocm_versions.count() > 0)

        if self._rocm_previous_version:
            self.btn_rocm_rollback.setText(t("builder.rocm.rollback_btn", version=self._rocm_previous_version))
            self.btn_rocm_rollback.setEnabled(can_query)
        else:
            self.btn_rocm_rollback.setText(t("builder.rocm.rollback_btn_none"))
            self.btn_rocm_rollback.setEnabled(False)

    def set_build_state(self, state: str) -> None:
        self._build_state = state
        busy = state in {"running", "preparing"}
        self._building = busy
        self._refresh_hero_button()
        t = self._i18n.tr
        if busy:
            self.btn_toggle_log.setChecked(True)
        elif state == "failed":
            self.btn_toggle_log.setChecked(True)
            self.lbl_build_step.setText(t("builder.stage.failed"))
        elif state == "cancelled":
            self.lbl_build_step.setText(t("builder.stage.cancelled"))
        elif state == "succeeded":
            self.bar_build.setValue(100)
            self.lbl_build_step.setText(t("builder.stage.done"))
        else:
            self.lbl_build_step.setText(t("builder.stage.idle"))

    def set_build_stage(self, stage: int, pct: float, detail: str = "") -> None:
        """Show clean 4-stage progress (1=Sync, 2=Patch, 3=Compile, 4=Package & Activate)."""
        val = pct * 100.0 if 0.0 <= pct <= 1.0 else pct
        self.bar_build.setValue(max(0, min(100, int(round(val)))))
        key = f"builder.stage.{stage}"
        base = self._i18n.tr(key)
        self.lbl_build_step.setText(f"{base}  {detail}".strip() if detail else base)

    def set_build_progress(self, step_idx: int, total_steps: int, pct: float, label: str) -> None:
        val = pct * 100.0 if 0.0 <= pct <= 1.0 else pct
        self.bar_build.setValue(max(0, min(100, int(round(val)))))
        if total_steps == 4:
            self.lbl_build_step.setText(label or self._i18n.tr(f"builder.stage.{max(1, min(4, step_idx))}"))
        else:
            self.lbl_build_step.setText(f"{self._i18n.tr('builder.stage.3')} ({step_idx}/{total_steps})")

    def append_build_log(self, line: str) -> None:
        self.txt_build_log.appendPlainText(line.rstrip("\r\n"))

    def set_snapshots(self, snapshots: list[BuildSnapshot], active_build_id: str) -> None:
        self._snapshots = list(snapshots)
        self._active_build_id = active_build_id
        self._render_snapshots()

    def _render_snapshots(self) -> None:
        t = self._i18n.tr
        has_rows = bool(self._snapshots)
        self.lbl_snap_empty.setVisible(not has_rows)
        self.snap_table.setVisible(has_rows)
        self.btn_inspect.setEnabled(has_rows)
        self.snap_table.setRowCount(len(self._snapshots))
        for row, s in enumerate(self._snapshots):
            is_active = s.id == self._active_build_id
            name_item = QTableWidgetItem(s.label or s.id)
            name_item.setToolTip(str(s.bin_dir))
            self.snap_table.setItem(row, 0, name_item)

            if is_active:
                status_txt = t("builder.snap.status_active")
                status_color = "#22C55E"
            elif s.runtime_ok:
                status_txt = t("builder.snap.status_switchable")
                status_color = "#94A3B8"
            else:
                status_txt = t("builder.snap.status_warn")
                status_color = "#F59E0B"
            st_item = QTableWidgetItem(status_txt)
            st_item.setForeground(QColor(status_color))
            self.snap_table.setItem(row, 1, st_item)

            actions_w = QWidget()
            al = QHBoxLayout(actions_w)
            al.setContentsMargins(6, 2, 6, 2)
            al.setSpacing(6)
            btn_act = QPushButton(t("builder.snap.activate"))
            btn_act.setProperty("variant", "secondary")
            btn_act.setEnabled(not is_active)
            btn_act.clicked.connect(lambda _=False, sid=s.id: self.activate_snapshot_requested.emit(sid))
            btn_del = QPushButton(t("builder.snap.remove"))
            btn_del.setProperty("variant", "danger")
            btn_del.clicked.connect(lambda _=False, snap=s: self._remove_snapshot(snap))
            al.addWidget(btn_act)
            al.addWidget(btn_del)
            self.snap_table.setCellWidget(row, 2, actions_w)
            self.snap_table.setRowHeight(row, 38)

        if has_rows and not self.snap_table.selectionModel().selectedRows():
            self.snap_table.selectRow(0)

    def _selected_snapshot(self) -> BuildSnapshot | None:
        rows = self.snap_table.selectionModel().selectedRows()
        if not rows:
            return self._snapshots[0] if self._snapshots else None
        idx = rows[0].row()
        if 0 <= idx < len(self._snapshots):
            return self._snapshots[idx]
        return None

    def _import_bin(self) -> None:
        d = QFileDialog.getExistingDirectory(self, self._i18n.tr("builder.snap.import"))
        if d:
            self.import_bin_requested.emit(d)

    def _activate_selected(self) -> None:
        s = self._selected_snapshot()
        if s is not None:
            self.activate_snapshot_requested.emit(s.id)

    def _inspect_selected(self) -> None:
        s = self._selected_snapshot()
        if s is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(f"{s.label or s.id}")
        dlg.resize(620, 440)
        vl = QVBoxLayout(dlg)
        txt = QPlainTextEdit()
        txt.setReadOnly(True)
        lines = [
            f"ID: {s.id}",
            f"Label: {s.label}",
            f"Source: {s.source}",
            f"Bin Dir: {s.bin_dir}",
            f"Release: {s.release_tag}",
            f"Base Commit: {s.base_commit}",
            f"GPU Targets: {', '.join(s.gpu_targets)}",
            f"Shape: {s.shape}",
            f"Runtime OK: {s.runtime_ok}",
            "",
            "Applied Patches:",
            *(f"  - {p}" for p in (s.applied_patches or ["(none)"])),
            "",
            "ROCm DLL SHA-256:",
            *(f"  {k}: {v}" for k, v in (s.rocm_dll_sha256 or {}).items()),
            "",
            "Warnings:",
            *(f"  ! {w}" for w in (s.runtime_warnings or ["(none)"])),
        ]
        txt.setPlainText("\n".join(lines))
        vl.addWidget(txt, 1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(dlg.reject)
        vl.addWidget(btns)
        dlg.exec()

    def _remove_snapshot(self, s: BuildSnapshot) -> None:
        key = "builder.snap.delete_confirm_imported" if s.source == "imported" else "builder.snap.delete_confirm_self"
        reply = QMessageBox.question(
            self,
            self._i18n.tr("builder.snap.remove"),
            self._i18n.tr(key, label=s.label or s.id),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.delete_snapshot_requested.emit(s.id, s.source == "self_build")

    def _remove_selected(self) -> None:
        s = self._selected_snapshot()
        if s is not None:
            self._remove_snapshot(s)

    def retranslate(self) -> None:
        t = self._i18n.tr
        self.lbl_c_opt.setText(t("builder.card.options"))
        self.badge_primary_build.setText(t("builder.primary_badge"))
        self.lbl_primary_hint.setText(t("builder.primary_hint"))
        self.lbl_hero_gpu_key.setText(t("builder.hero.gpu_label"))
        self.lbl_hero_env_key.setText(t("builder.hero.env_label"))
        self.btn_redetect_gpu.setText(t("builder.hero.redetect"))
        self.btn_open_settings_env.setText(t("builder.open_settings"))
        self._refresh_hero_button()
        if self._build_state == "idle":
            self.lbl_build_step.setText(t("builder.stage.idle"))
        elif self._build_state == "succeeded":
            self.lbl_build_step.setText(t("builder.stage.done"))
        elif self._build_state == "cancelled":
            self.lbl_build_step.setText(t("builder.stage.cancelled"))
        elif self._build_state == "failed":
            self.lbl_build_step.setText(t("builder.stage.failed"))

        self.btn_toggle_log.setText(
            t("builder.log.hide" if self.btn_toggle_log.isChecked() else "builder.log.show")
        )
        self.btn_toggle_manual_install.setText(
            t("builder.manual.hide" if self.btn_toggle_manual_install.isChecked() else "builder.manual.show")
        )
        self.lbl_manual_install_hint.setText(t("builder.manual.hint"))
        self.btn_toggle_advanced.setText(
            t("builder.advanced.hide" if self.btn_toggle_advanced.isChecked() else "builder.advanced.show")
        )

        # Layer 2
        self.lbl_c_snap.setText(t("builder.card.snapshots"))
        self.lbl_snap_empty.setText(t("builder.snap.empty"))
        self.btn_inspect.setText(t("builder.snap.inspect"))
        self.btn_import_bin.setText(t("builder.snap.import"))
        self.snap_table.setHorizontalHeaderLabels([
            t("builder.snap.col.label"),
            t("builder.snap.col.active"),
            t("builder.snap.col.actions"),
        ])

        # ROCm Version Management card
        self.lbl_c_rocm.setText(t("builder.rocm.title"))
        self.lbl_rocm_current_key.setText(t("builder.rocm.current_label"))
        self.lbl_rocm_need_prepare.setText(t("builder.rocm.need_prepare"))
        self.lbl_rocm_channel.setText(t("builder.rocm.channel_label"))
        prev_idx = self.combo_rocm_channel.currentIndex()
        self.combo_rocm_channel.blockSignals(True)
        self.combo_rocm_channel.setItemText(0, t("builder.rocm.channel_stable"))
        self.combo_rocm_channel.setItemText(1, t("builder.rocm.channel_nightly"))
        if prev_idx >= 0:
            self.combo_rocm_channel.setCurrentIndex(prev_idx)
        self.combo_rocm_channel.blockSignals(False)
        self.combo_rocm_channel.setToolTip(t("builder.rocm.channel.tip"))
        self.lbl_rocm_nightly_warn.setText(t("builder.rocm.nightly_warn"))
        self.btn_rocm_check.setText(t("builder.rocm.check_btn"))
        self.btn_rocm_check.setToolTip(t("builder.rocm.check.tip"))
        self.lbl_rocm_versions.setText(t("builder.rocm.versions_label"))
        self.combo_rocm_versions.setToolTip(t("builder.rocm.versions.tip"))
        self.btn_rocm_install.setText(t("builder.rocm.install_btn"))
        self.btn_rocm_install.setToolTip(t("builder.rocm.install.tip"))
        self.btn_rocm_rollback.setToolTip(t("builder.rocm.rollback.tip"))
        self._refresh_rocm_controls()

        # Layer 3 (Advanced)
        self.lbl_adv_opt.setText(t("builder.arch.label"))
        self.lbl_gpu_detect_title.setText(t("gpu.detect.title"))
        self._render_gpu_recommendation()
        self.btn_sync.setText(t("builder.sync_btn"))
        if self._manifest is None:
            self.lbl_manifest.setText(t("builder.manifest.none"))
        self.lbl_arch.setText(t("builder.arch.label"))
        self.lbl_custom_arch.setText(t("builder.arch.custom"))
        self.edit_custom_arch.setPlaceholderText(t("builder.arch.custom_ph"))
        self.chk_graphs.setText(t("builder.flag.graphs"))
        self.chk_mfma.setText(t("builder.flag.mfma"))
        self.chk_novmm.setText(t("builder.flag.novmm"))
        self.chk_rccl.setText(t("builder.flag.rccl"))
        self.chk_inc.setText(t("builder.flag.incremental"))
        self.lbl_patches.setText(t("builder.patches.label"))
        self.btn_add_patch.setText(t("builder.patches.add"))
        self.btn_remove_patch.setText(t("builder.patches.remove"))

        self.lbl_c_tc.setText(t("builder.card.toolchain"))
        self.btn_recheck.setText(t("builder.tc.recheck"))
        self.tc_table.setHorizontalHeaderLabels([
            t("builder.tc.col.tool"),
            t("builder.tc.col.status"),
            t("builder.tc.col.version"),
            t("builder.tc.col.hint"),
        ])
        self._update_shape_badge()
        self._render_toolchain()
        self._render_snapshots()
