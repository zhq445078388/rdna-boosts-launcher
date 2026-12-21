"""Page 2 — Model Library: zero-copy GGUF root manager, search, and inspector."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..models.library import ModelEntry
from .i18n import I18n


class ModelLibraryView(QWidget):
    """External GGUF folder indexer with live search and Run Console handoff."""

    roots_changed = Signal(list)
    rescan_requested = Signal()
    load_model_requested = Signal(str)  # primary_path

    def __init__(self, i18n: I18n, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._roots: list[str] = []
        self._models: list[ModelEntry] = []
        self._filtered: list[ModelEntry] = []

        self._build_ui()
        self._i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # Roots Manager Card
        roots_card = QFrame()
        roots_card.setProperty("card", "true")
        rl = QVBoxLayout(roots_card)
        rl.setContentsMargins(16, 12, 16, 12)
        rl.setSpacing(8)

        r_top = QHBoxLayout()
        self.btn_add_root = QPushButton()
        self.btn_add_root.setProperty("variant", "secondary")
        self.btn_add_root.clicked.connect(self._add_root)
        self.btn_remove_root = QPushButton()
        self.btn_remove_root.clicked.connect(self._remove_root)
        self.btn_rescan = QPushButton()
        self.btn_rescan.clicked.connect(self.rescan_requested.emit)
        self.edit_search = QLineEdit()
        self.edit_search.textChanged.connect(self._apply_filter)
        r_top.addWidget(self.btn_add_root)
        r_top.addWidget(self.btn_remove_root)
        r_top.addWidget(self.btn_rescan)
        r_top.addSpacing(12)
        r_top.addWidget(self.edit_search, 1)
        rl.addLayout(r_top)

        self.roots_list = QListWidget()
        self.roots_list.setFixedHeight(74)
        rl.addWidget(self.roots_list)
        lay.addWidget(roots_card)

        # Models Table
        table_card = QFrame()
        table_card.setProperty("card", "true")
        tl = QVBoxLayout(table_card)
        tl.setContentsMargins(12, 12, 12, 12)
        self.table = QTableWidget(0, 8)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3, 4, 5, 6):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._update_inspector)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self._load_selected())
        tl.addWidget(self.table, 1)
        lay.addWidget(table_card, 1)

        # Inspector Footer
        insp_card = QFrame()
        insp_card.setProperty("card", "true")
        il = QHBoxLayout(insp_card)
        il.setContentsMargins(16, 12, 16, 12)
        il.setSpacing(14)
        self.lbl_inspector = QLabel()
        self.lbl_inspector.setWordWrap(True)
        self.lbl_inspector.setObjectName("mutedLabel")
        self.btn_load = QPushButton()
        self.btn_load.setProperty("variant", "primary")
        self.btn_load.setEnabled(False)
        self.btn_load.clicked.connect(self._load_selected)
        il.addWidget(self.lbl_inspector, 1)
        il.addWidget(self.btn_load)
        lay.addWidget(insp_card)

    def set_roots(self, roots: list[str]) -> None:
        self._roots = list(roots)
        self.roots_list.clear()
        for r in self._roots:
            self.roots_list.addItem(r)

    def set_models(self, models: list[ModelEntry]) -> None:
        self._models = list(models)
        self._apply_filter()

    def _add_root(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, self._i18n.tr("models.add_root"))
        if folder and folder not in self._roots:
            self._roots.append(folder)
            self.roots_list.addItem(folder)
            self.roots_changed.emit(list(self._roots))

    def _remove_root(self) -> None:
        row = self.roots_list.currentRow()
        if 0 <= row < len(self._roots):
            self._roots.pop(row)
            self.roots_list.takeItem(row)
            self.roots_changed.emit(list(self._roots))

    def _apply_filter(self) -> None:
        q = self.edit_search.text().strip().lower()
        if not q:
            self._filtered = list(self._models)
        else:
            self._filtered = [
                m for m in self._models
                if q in m.display_name.lower()
                or q in (m.info.architecture.lower() if m.info else "")
                or q in (m.info.quant_label.lower() if m.info else "")
                or q in m.primary_path.lower()
            ]
        self._populate_table()

    def _populate_table(self) -> None:
        self.table.setRowCount(len(self._filtered))
        for row, m in enumerate(self._filtered):
            info = m.info
            arch = info.architecture if info and info.architecture else "-"
            quant = info.quant_label if info and info.quant_label else "-"
            size_str = f"{m.total_size_bytes / (1024.0 ** 3):.2f}"
            shard_label = self._i18n.tr("models.shards.ok" if m.complete else "models.shards.incomplete")
            shard_str = f"{len(m.shards)}/{m.shard_count} {shard_label}"
            moe_str = f"{info.expert_count}/{info.expert_used_count}" if (info and info.is_moe) else "-"
            attach = []
            if m.mtp_draft_path:
                attach.append("MTP")
            if m.mmproj_path:
                attach.append("mmproj")
            attach_str = ", ".join(attach) if attach else "-"
            root_str = str(m.directory)

            vals = [m.display_name, arch, quant, size_str, shard_str, moe_str, attach_str, root_str]
            for col, val in enumerate(vals):
                it = QTableWidgetItem(val)
                if col == 4 and not m.complete:
                    it.setForeground(QColor("#F59E0B"))
                elif col == 4:
                    it.setForeground(QColor("#22C55E"))
                self.table.setItem(row, col, it)
        self._update_inspector()

    def _selected_entry(self) -> ModelEntry | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._filtered):
            return self._filtered[idx]
        return None

    def _update_inspector(self) -> None:
        m = self._selected_entry()
        if m is None:
            self.lbl_inspector.setText(self._i18n.tr("models.inspector.empty"))
            self.btn_load.setEnabled(False)
            return
        self.btn_load.setEnabled(True)
        info = m.info
        lines = [f"{m.display_name}  —  {m.primary_path}"]
        meta = []
        if info:
            if info.architecture:
                meta.append(f"arch={info.architecture}")
            if info.block_count:
                meta.append(f"layers={info.block_count}")
            if info.context_length:
                meta.append(f"ctx={info.context_length}")
            if info.is_moe:
                meta.append(f"MoE={info.expert_count}/{info.expert_used_count}")
        if m.mtp_draft_path:
            meta.append(f"MTP={m.mtp_draft_path}")
        if m.mmproj_path:
            meta.append(f"mmproj={m.mmproj_path}")
        if meta:
            lines.append("  |  ".join(meta))
        self.lbl_inspector.setText("\n".join(lines))

    def _load_selected(self) -> None:
        m = self._selected_entry()
        if m is not None:
            self.load_model_requested.emit(m.primary_path)

    def retranslate(self) -> None:
        t = self._i18n.tr
        self.btn_add_root.setText(t("models.add_root"))
        self.btn_remove_root.setText(t("models.remove_root"))
        self.btn_rescan.setText(t("models.rescan"))
        self.edit_search.setPlaceholderText(t("models.search_ph"))
        self.table.setHorizontalHeaderLabels([
            t("models.col.name"),
            t("models.col.arch"),
            t("models.col.quant"),
            t("models.col.size"),
            t("models.col.shards"),
            t("models.col.moe"),
            t("models.col.attach"),
            t("models.col.root"),
        ])
        self.btn_load.setText(t("models.load_btn"))
        self._populate_table()
