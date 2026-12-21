"""Page 3 — Self-Build Center: toolchain health, patch/build pipeline, snapshots & import."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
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
from ..builder.toolchain import ToolchainReport
from ..hardware.gpu_detect import ArchRecommendation
from .i18n import I18n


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


class BuildCenterView(QWidget):
    """Toolchain inspection, RDNA-Boosts self-build options, and snapshot manager."""

    recheck_toolchain_requested = Signal()
    redetect_gpu_requested = Signal()
    sync_repos_requested = Signal()
    start_build_requested = Signal(object, list)  # (BuildOptions, list[str] extra_patch_paths)
    cancel_build_requested = Signal()
    import_bin_requested = Signal(str)
    activate_snapshot_requested = Signal(str)
    delete_snapshot_requested = Signal(str, bool)  # (snapshot_id, delete_files)

    def __init__(self, i18n: I18n, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._snapshots: list[BuildSnapshot] = []
        self._active_build_id: str = ""
        self._manifest: ReleaseManifest | None = None
        self._toolchain: ToolchainReport | None = None
        self._gpu_recommendation: ArchRecommendation | None = None
        self._building = False
        self._local_patches: list[str] = []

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

        # Card 1 (PRIMARY DEFAULT): Source, Patches & Self-Build Options
        c_opt, l_opt, self.lbl_c_opt = _card()
        c_opt.setProperty("banner", "true")
        opt_hdr = QHBoxLayout()
        opt_hdr.addWidget(self.lbl_c_opt)
        self.badge_primary_build = QLabel()
        self.badge_primary_build.setProperty("pill", "accent")
        opt_hdr.addWidget(self.badge_primary_build)
        opt_hdr.addStretch(1)
        l_opt.removeWidget(self.lbl_c_opt)
        l_opt.insertLayout(0, opt_hdr)

        self.lbl_primary_hint = QLabel()
        self.lbl_primary_hint.setObjectName("mutedLabel")
        self.lbl_primary_hint.setWordWrap(True)
        l_opt.addWidget(self.lbl_primary_hint)

        sync_row = QHBoxLayout()
        self.btn_sync = QPushButton()
        self.btn_sync.setProperty("variant", "secondary")
        self.btn_sync.clicked.connect(self.sync_repos_requested.emit)
        self.lbl_manifest = QLabel()
        self.lbl_manifest.setObjectName("mutedLabel")
        self.lbl_manifest.setWordWrap(True)
        sync_row.addWidget(self.btn_sync)
        sync_row.addWidget(self.lbl_manifest, 1)
        l_opt.addLayout(sync_row)

        # Auto-detected AMD GPU recommendation banner (zero-VRAM DXGI)
        self.card_gpu_detect = QFrame()
        self.card_gpu_detect.setProperty("subcard", "true")
        gdl = QVBoxLayout(self.card_gpu_detect)
        gdl.setContentsMargins(12, 10, 12, 10)
        gdl.setSpacing(6)
        gd_hdr = QHBoxLayout()
        gd_hdr.setSpacing(8)
        self.lbl_gpu_detect_title = QLabel()
        self.lbl_gpu_detect_title.setObjectName("accentLabel")
        self.badge_gpu_detect = QLabel()
        self.badge_gpu_detect.setProperty("pill", "info")
        self.btn_redetect_gpu = QPushButton()
        self.btn_redetect_gpu.setProperty("variant", "secondary")
        self.btn_redetect_gpu.clicked.connect(self.redetect_gpu_requested.emit)
        gd_hdr.addWidget(self.lbl_gpu_detect_title)
        gd_hdr.addWidget(self.badge_gpu_detect)
        gd_hdr.addStretch(1)
        gd_hdr.addWidget(self.btn_redetect_gpu)
        gdl.addLayout(gd_hdr)
        self.lbl_gpu_detect_reason = QLabel()
        self.lbl_gpu_detect_reason.setObjectName("mutedLabel")
        self.lbl_gpu_detect_reason.setWordWrap(True)
        gdl.addWidget(self.lbl_gpu_detect_reason)
        l_opt.addWidget(self.card_gpu_detect)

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
        l_opt.addLayout(arch_row1)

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
        l_opt.addLayout(arch_row2)

        flags_row = QHBoxLayout()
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
        for chk in (self.chk_graphs, self.chk_mfma, self.chk_novmm, self.chk_rccl, self.chk_inc):
            flags_row.addWidget(chk)
        flags_row.addStretch(1)
        l_opt.addLayout(flags_row)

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
        l_opt.addLayout(patch_hdr)

        self.patch_list = QListWidget()
        self.patch_list.setFixedHeight(64)
        l_opt.addWidget(self.patch_list)

        build_act = QHBoxLayout()
        self.btn_start_build = QPushButton()
        self.btn_start_build.setProperty("variant", "primary")
        self.btn_start_build.clicked.connect(self._on_start_build)
        self.btn_cancel_build = QPushButton()
        self.btn_cancel_build.setProperty("variant", "danger")
        self.btn_cancel_build.setEnabled(False)
        self.btn_cancel_build.clicked.connect(self.cancel_build_requested.emit)
        self.bar_build = QProgressBar()
        self.bar_build.setRange(0, 100)
        self.bar_build.setValue(0)
        self.lbl_build_step = QLabel("")
        self.lbl_build_step.setObjectName("mutedLabel")
        build_act.addWidget(self.btn_start_build)
        build_act.addWidget(self.btn_cancel_build)
        build_act.addWidget(self.bar_build, 1)
        build_act.addWidget(self.lbl_build_step)
        l_opt.addLayout(build_act)

        self.txt_build_log = QPlainTextEdit()
        self.txt_build_log.setReadOnly(True)
        self.txt_build_log.setFixedHeight(120)
        self.txt_build_log.setMaximumBlockCount(4000)
        l_opt.addWidget(self.txt_build_log)
        lay.addWidget(c_opt)

        # Card 2: Toolchain Health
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
        self.tc_table.setFixedHeight(185)
        l_tc.addWidget(self.tc_table)
        lay.addWidget(c_tc)

        # Card 3: Build Snapshots
        c_snap, l_snap, self.lbl_c_snap = _card()
        snap_btns = QHBoxLayout()
        self.btn_activate = QPushButton()
        self.btn_activate.clicked.connect(self._activate_selected)
        self.btn_inspect = QPushButton()
        self.btn_inspect.clicked.connect(self._inspect_selected)
        self.btn_remove_snap = QPushButton()
        self.btn_remove_snap.setProperty("variant", "danger")
        self.btn_remove_snap.clicked.connect(self._remove_selected)
        snap_btns.addWidget(self.btn_activate)
        snap_btns.addWidget(self.btn_inspect)
        snap_btns.addWidget(self.btn_remove_snap)
        snap_btns.addStretch(1)
        l_snap.addLayout(snap_btns)

        self.snap_table = QTableWidget(0, 6)
        self.snap_table.setAlternatingRowColors(True)
        self.snap_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.snap_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.snap_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.snap_table.verticalHeader().setVisible(False)
        sh = self.snap_table.horizontalHeader()
        sh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3, 4, 5):
            sh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.snap_table.setFixedHeight(150)
        l_snap.addWidget(self.snap_table)
        lay.addWidget(c_snap)

        # Card 4 (SECONDARY): Import Local bin/
        c_imp, l_imp, self.lbl_c_imp = _card()
        imp_row = QHBoxLayout()
        self.lbl_imp_hint = QLabel()
        self.lbl_imp_hint.setObjectName("mutedLabel")
        self.lbl_imp_hint.setWordWrap(True)
        self.btn_import_bin = QPushButton()
        self.btn_import_bin.setProperty("variant", "secondary")
        self.btn_import_bin.clicked.connect(self._import_bin)
        imp_row.addWidget(self.lbl_imp_hint, 1)
        imp_row.addWidget(self.btn_import_bin)
        l_imp.addLayout(imp_row)
        lay.addWidget(c_imp)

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
            self.badge_gpu_detect.setText(t("gpu.detect.badge_none"))
            self.badge_gpu_detect.setProperty("pill", "info")
            self.lbl_gpu_detect_reason.setText(t("gpu.detect.checking"))
            _repolish(self.badge_gpu_detect)
            return
        arches_txt = ", ".join(rec.recommended_arches)
        if not rec.detected_gpus or rec.unmapped_gpus and len(rec.unmapped_gpus) == len(rec.detected_gpus):
            self.badge_gpu_detect.setText(t("gpu.detect.badge_none"))
            self.badge_gpu_detect.setProperty("pill", "warn")
        elif rec.is_mixed_arch:
            self.badge_gpu_detect.setText(t("gpu.detect.badge_mixed", arches=arches_txt))
            self.badge_gpu_detect.setProperty("pill", "accent")
        else:
            self.badge_gpu_detect.setText(t("gpu.detect.badge_single", arches=arches_txt))
            self.badge_gpu_detect.setProperty("pill", "ok")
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

    def set_toolchain(self, report: ToolchainReport) -> None:
        self._toolchain = report
        self._render_toolchain()

    def _render_toolchain(self) -> None:
        if self._toolchain is None:
            return
        report = self._toolchain
        is_zh = self._i18n.language == "zh"
        t = self._i18n.tr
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

    def _checked_extra_patches(self) -> list[str]:
        out: list[str] = []
        for i in range(self.patch_list.count()):
            it = self.patch_list.item(i)
            if it and it.checkState() == Qt.CheckState.Checked:
                raw_path = it.data(Qt.ItemDataRole.UserRole)
                out.append(str(raw_path) if raw_path else it.text())
        return out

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

    def set_build_state(self, state: str) -> None:
        running = state == "running"
        busy = state in {"running", "preparing"}
        self._building = busy
        self.btn_start_build.setEnabled(not busy)
        self.btn_cancel_build.setEnabled(running)

    def set_build_progress(self, step_idx: int, total_steps: int, pct: float, label: str) -> None:
        val = pct * 100.0 if 0.0 <= pct <= 1.0 else pct
        self.bar_build.setValue(max(0, min(100, int(round(val)))))
        self.lbl_build_step.setText(f"[{step_idx}/{total_steps}] {label}")

    def append_build_log(self, line: str) -> None:
        self.txt_build_log.appendPlainText(line.rstrip("\r\n"))

    def set_snapshots(self, snapshots: list[BuildSnapshot], active_build_id: str) -> None:
        self._snapshots = list(snapshots)
        self._active_build_id = active_build_id
        self._render_snapshots()

    def _render_snapshots(self) -> None:
        t = self._i18n.tr
        self.snap_table.setRowCount(len(self._snapshots))
        for row, s in enumerate(self._snapshots):
            src = t("builder.snap.src.self" if s.source == "self_build" else "builder.snap.src.imported")
            arch = ", ".join(s.gpu_targets) if s.gpu_targets else "-"
            rel = s.release_tag or "-"
            rt = t("common.ready") if s.runtime_ok else t("common.warn")
            act = t("common.active") if s.id == self._active_build_id else "-"
            for col, val in enumerate([s.label or s.id, src, arch, rel, rt, act]):
                it = QTableWidgetItem(val)
                if col == 4:
                    it.setForeground(QColor("#22C55E" if s.runtime_ok else "#F59E0B"))
                elif col == 5 and s.id == self._active_build_id:
                    it.setForeground(QColor("#38BDF8"))
                self.snap_table.setItem(row, col, it)

    def _selected_snapshot(self) -> BuildSnapshot | None:
        rows = self.snap_table.selectionModel().selectedRows()
        if not rows:
            return None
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

    def _remove_selected(self) -> None:
        s = self._selected_snapshot()
        if s is None:
            return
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

    def retranslate(self) -> None:
        t = self._i18n.tr
        self.lbl_c_tc.setText(t("builder.card.toolchain"))
        self.btn_recheck.setText(t("builder.tc.recheck"))
        self.tc_table.setHorizontalHeaderLabels([
            t("builder.tc.col.tool"),
            t("builder.tc.col.status"),
            t("builder.tc.col.version"),
            t("builder.tc.col.hint"),
        ])
        self.lbl_c_opt.setText(t("builder.card.options"))
        self.badge_primary_build.setText(t("builder.primary_badge"))
        self.lbl_primary_hint.setText(t("builder.primary_hint"))
        self.lbl_gpu_detect_title.setText(t("gpu.detect.title"))
        self.btn_redetect_gpu.setText(t("gpu.detect.rescan"))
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
        self.btn_start_build.setText(t("builder.start"))
        self.btn_cancel_build.setText(t("builder.cancel"))
        self.lbl_c_snap.setText(t("builder.card.snapshots"))
        self.lbl_c_imp.setText(t("builder.card.import_secondary"))
        self.lbl_imp_hint.setText(t("builder.import_secondary_hint"))
        self.btn_import_bin.setText(t("builder.snap.import"))
        self.btn_activate.setText(t("builder.snap.activate"))
        self.btn_inspect.setText(t("builder.snap.inspect"))
        self.btn_remove_snap.setText(t("builder.snap.remove"))
        self.snap_table.setHorizontalHeaderLabels([
            t("builder.snap.col.label"),
            t("builder.snap.col.source"),
            t("builder.snap.col.arch"),
            t("builder.snap.col.release"),
            t("builder.snap.col.runtime"),
            t("builder.snap.col.active"),
        ])
        self._update_shape_badge()
        self._render_toolchain()
        self._render_snapshots()
