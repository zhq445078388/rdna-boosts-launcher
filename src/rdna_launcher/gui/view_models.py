"""Page 2 — Model Library: curated catalog + resumable HF downloader (primary), installed & external library (secondary)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..models.catalog import (
    DEFAULT_HF_MIRROR,
    HF_MIRROR_CN,
    AttachmentItem,
    ModelEdition,
    ModelFamily,
    QuantVariant,
    build_hf_download_url,
    fetch_hf_repo_edition,
    list_catalog_families,
)
from ..models.downloader import DownloadJobStatus, query_free_disk_bytes, required_download_bytes
from ..models.library import ModelEntry
from .i18n import I18n
from .workers import GenericAsyncTask


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def _fmt_gib(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "—"
    gib = num_bytes / (1024.0 ** 3)
    return f"{gib:.2f} GiB" if gib >= 0.1 else f"{num_bytes / (1024.0 ** 2):.1f} MiB"


def _fmt_speed(bps: float) -> str:
    if bps <= 0:
        return "—"
    return f"{bps / (1024.0 ** 2):.1f} MB/s"


def build_download_spec(
    edition: ModelEdition,
    quant: QuantVariant,
    attachments: list[AttachmentItem],
    mirror_base: str,
) -> dict[str, Any]:
    """Build a serializable download specification dict for ModelDownloadManager."""
    files: list[dict[str, Any]] = []
    for cf in quant.files:
        files.append({
            "url": build_hf_download_url(edition.repo_id, cf.remote_path, mirror_base),
            "filename": cf.filename,
            "expected_bytes": cf.size_bytes,
        })
    for att in attachments:
        cf = att.file
        files.append({
            "url": build_hf_download_url(edition.repo_id, cf.remote_path, mirror_base),
            "filename": cf.filename,
            "expected_bytes": cf.size_bytes,
        })
    total_bytes = sum(int(f.get("expected_bytes") or 0) for f in files)
    return {
        "label": f"{edition.subdir_name} · {quant.quant}",
        "repo_id": edition.repo_id,
        "subdir_name": edition.subdir_name,
        "mirror_base": mirror_base,
        "total_bytes": total_bytes,
        "files": files,
    }


class ExternalStructureGuide(QFrame):
    """Reusable directory structure guide box for external GGUF model libraries."""

    def __init__(self, i18n: I18n, *, compact: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self.setProperty("subcard", "guide")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("cardTitle")
        self.lbl_rules = QLabel()
        self.lbl_rules.setObjectName("mutedLabel")
        self.lbl_rules.setWordWrap(True)
        self.txt_tree = QPlainTextEdit()
        self.txt_tree.setReadOnly(True)
        self.txt_tree.setProperty("guide", "true")
        self.txt_tree.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.txt_tree.setFixedHeight(120 if compact else 142)

        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_rules)
        lay.addWidget(self.txt_tree)

        self._i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()

    def retranslate(self) -> None:
        t = self._i18n.tr
        self.lbl_title.setText(t("models.ext.guide_title"))
        self.lbl_rules.setText(t("models.ext.guide_rules"))
        self.txt_tree.setPlainText(t("models.ext.guide_tree"))


class ModelLibraryView(QWidget):
    """Model Download Center (Primary) + Installed Models & External Roots (Secondary)."""

    roots_changed = Signal(list)
    rescan_requested = Signal()
    load_model_requested = Signal(str)  # primary_path
    download_requested = Signal(object)  # download spec dict
    pause_download_requested = Signal(str)  # job_id
    resume_download_requested = Signal(str)  # job_id
    cancel_download_requested = Signal(str)  # job_id
    mirror_changed = Signal(str)

    def __init__(
        self,
        i18n: I18n,
        *,
        models_dir: Path | None = None,
        initial_mirror: str = DEFAULT_HF_MIRROR,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._models_dir = models_dir if models_dir is not None else Path(".local-data/models")
        self._mirror = initial_mirror if initial_mirror in (DEFAULT_HF_MIRROR, HF_MIRROR_CN) else DEFAULT_HF_MIRROR
        self._proxy_url = ""
        self._roots: list[str] = []
        self._models: list[ModelEntry] = []
        self._filtered: list[ModelEntry] = []
        self._families: list[ModelFamily] = list_catalog_families()
        self._edition_kind: Literal["official", "uncensored"] = "official"
        self._current_edition: ModelEdition | None = None
        self._custom_edition: ModelEdition | None = None
        self._jobs: dict[str, DownloadJobStatus] = {}
        self._job_widgets: dict[str, dict[str, Any]] = {}
        self._fetch_tasks: list[GenericAsyncTask] = []
        self._user_switched_tab = False

        self._build_ui()
        self._populate_families()
        self._i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()

    def _build_ui(self) -> None:
        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.tabBarClicked.connect(lambda _idx: setattr(self, "_user_switched_tab", True))
        root_lay.addWidget(self.tabs, 1)

        # ---- Tab 1: Download Models (Primary) ----
        dl_scroll = QScrollArea()
        dl_scroll.setWidgetResizable(True)
        dl_scroll.setFrameShape(QFrame.Shape.NoFrame)
        dl_host = QWidget()
        dl = QVBoxLayout(dl_host)
        dl.setContentsMargins(6, 6, 10, 12)
        dl.setSpacing(12)
        dl_scroll.setWidget(dl_host)

        # Curated Catalog Card
        c_cat = QFrame()
        c_cat.setProperty("card", "true")
        cl = QVBoxLayout(c_cat)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(10)

        cat_hdr = QHBoxLayout()
        self.lbl_cat_title = QLabel()
        self.lbl_cat_title.setObjectName("cardTitle")
        self.badge_arch = QLabel("MoE")
        self.badge_arch.setProperty("pill", "info")
        cat_hdr.addWidget(self.lbl_cat_title)
        cat_hdr.addStretch(1)
        cat_hdr.addWidget(self.badge_arch)
        cl.addLayout(cat_hdr)

        fam_row = QHBoxLayout()
        fam_row.setSpacing(10)
        self.lbl_family = QLabel()
        self.combo_family = QComboBox()
        self.combo_family.setMinimumWidth(220)
        self.combo_family.currentIndexChanged.connect(self._on_family_changed)
        self.lbl_family_summary = QLabel()
        self.lbl_family_summary.setObjectName("mutedLabel")
        self.lbl_family_summary.setWordWrap(True)
        self.lbl_family_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        fam_row.addWidget(self.lbl_family)
        fam_row.addWidget(self.combo_family)
        fam_row.addWidget(self.lbl_family_summary, 1)
        cl.addLayout(fam_row)

        # Edition Switcher (Official vs Uncensored / Heretic)
        ed_row = QHBoxLayout()
        ed_row.setSpacing(8)
        self.lbl_edition = QLabel()
        self.btn_ed_official = QPushButton()
        self.btn_ed_official.setProperty("variant", "segment")
        self.btn_ed_official.setProperty("tone", "official")
        self.btn_ed_official.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ed_official.clicked.connect(lambda: self.set_edition_kind("official"))

        self.btn_ed_uncensored = QPushButton()
        self.btn_ed_uncensored.setProperty("variant", "segment")
        self.btn_ed_uncensored.setProperty("tone", "uncensored")
        self.btn_ed_uncensored.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ed_uncensored.clicked.connect(lambda: self.set_edition_kind("uncensored"))

        self.lbl_variant = QLabel()
        self.combo_variant = QComboBox()
        self.combo_variant.setMinimumWidth(180)
        self.combo_variant.currentIndexChanged.connect(self._on_variant_changed)

        ed_row.addWidget(self.lbl_edition)
        ed_row.addWidget(self.btn_ed_official)
        ed_row.addWidget(self.btn_ed_uncensored)
        ed_row.addSpacing(8)
        ed_row.addWidget(self.lbl_variant)
        ed_row.addWidget(self.combo_variant, 1)
        cl.addLayout(ed_row)

        self.lbl_edition_summary = QLabel()
        self.lbl_edition_summary.setObjectName("mutedLabel")
        self.lbl_edition_summary.setWordWrap(True)
        cl.addWidget(self.lbl_edition_summary)

        # Quantization selector table
        self.quant_table = QTableWidget(0, 4)
        self.quant_table.setAlternatingRowColors(True)
        self.quant_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.quant_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.quant_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.quant_table.verticalHeader().setVisible(False)
        qh = self.quant_table.horizontalHeader()
        qh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        qh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        qh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        qh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.quant_table.setFixedHeight(148)
        cl.addWidget(self.quant_table)

        # Bundled mandatory attachments row (mmproj & MTP/DFlash2 are always included)
        att_row = QHBoxLayout()
        att_row.setSpacing(10)
        self.lbl_mtp_bundle = QLabel()
        self.lbl_mtp_bundle.setObjectName("accentLabel")
        self.combo_mtp = QComboBox()
        self.combo_mtp.setMinimumWidth(165)
        self.combo_mtp.currentIndexChanged.connect(self._update_total_size_preview)
        self.lbl_dflash2_bundle = QLabel()
        self.lbl_dflash2_bundle.setObjectName("accentLabel")
        self.lbl_dflash2_bundle.setVisible(False)
        self.combo_dflash2 = QComboBox()
        self.combo_dflash2.setVisible(False)
        self.combo_dflash2.setMinimumWidth(175)
        self.combo_dflash2.currentIndexChanged.connect(self._update_total_size_preview)
        self.lbl_mmproj_bundle = QLabel()
        self.lbl_mmproj_bundle.setObjectName("accentLabel")
        self.combo_mmproj = QComboBox()
        self.combo_mmproj.setMinimumWidth(165)
        self.combo_mmproj.currentIndexChanged.connect(self._update_total_size_preview)
        self.lbl_no_attach = QLabel()
        self.lbl_no_attach.setObjectName("mutedLabel")
        self.lbl_dl_total = QLabel()
        self.lbl_dl_total.setProperty("pill", "info")
        att_row.addWidget(self.lbl_mtp_bundle)
        att_row.addWidget(self.combo_mtp)
        att_row.addWidget(self.lbl_dflash2_bundle)
        att_row.addWidget(self.combo_dflash2)
        att_row.addWidget(self.lbl_mmproj_bundle)
        att_row.addWidget(self.combo_mmproj)
        att_row.addWidget(self.lbl_no_attach)
        att_row.addStretch(1)
        att_row.addWidget(self.lbl_dl_total)
        cl.addLayout(att_row)
        self.quant_table.itemSelectionChanged.connect(self._update_total_size_preview)

        # Mirror, Destination & Download Button row
        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.lbl_mirror = QLabel()
        self.combo_mirror = QComboBox()
        self.combo_mirror.addItem("hf-mirror.com (CN)", HF_MIRROR_CN)
        self.combo_mirror.addItem("huggingface.co (Official)", DEFAULT_HF_MIRROR)
        idx_m = self.combo_mirror.findData(self._mirror)
        self.combo_mirror.setCurrentIndex(max(0, idx_m))
        self.combo_mirror.currentIndexChanged.connect(self._on_mirror_changed)

        self.lbl_dest = QLabel()
        self.lbl_dest.setObjectName("mutedLabel")
        self.lbl_dest.setWordWrap(False)
        self.lbl_dest.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self.btn_start_dl = QPushButton()
        self.btn_start_dl.setProperty("variant", "primary")
        self.btn_start_dl.setMinimumWidth(132)
        self.btn_start_dl.clicked.connect(self._emit_catalog_download)

        action_row.addWidget(self.lbl_mirror)
        action_row.addWidget(self.combo_mirror)
        action_row.addWidget(self.lbl_dest, 1)
        action_row.addWidget(self.btn_start_dl)
        cl.addLayout(action_row)
        dl.addWidget(c_cat)

        # Custom Hugging Face Repo Card
        c_custom = QFrame()
        c_custom.setProperty("card", "true")
        cul = QVBoxLayout(c_custom)
        cul.setContentsMargins(16, 12, 16, 12)
        cul.setSpacing(8)
        self.lbl_custom_title = QLabel()
        self.lbl_custom_title.setObjectName("cardTitle")
        cul.addWidget(self.lbl_custom_title)

        cu_row = QHBoxLayout()
        cu_row.setSpacing(8)
        self.edit_custom_repo = QLineEdit()
        self.edit_custom_repo.returnPressed.connect(self._fetch_custom_repo)
        self.btn_fetch_repo = QPushButton()
        self.btn_fetch_repo.setProperty("variant", "secondary")
        self.btn_fetch_repo.clicked.connect(self._fetch_custom_repo)
        cu_row.addWidget(self.edit_custom_repo, 1)
        cu_row.addWidget(self.btn_fetch_repo)
        cul.addLayout(cu_row)

        cu_res_row = QHBoxLayout()
        cu_res_row.setSpacing(8)
        self.lbl_custom_status = QLabel()
        self.lbl_custom_status.setObjectName("mutedLabel")
        self.lbl_custom_status.setWordWrap(True)
        self.combo_custom_quant = QComboBox()
        self.combo_custom_quant.setVisible(False)
        self.combo_custom_quant.setMinimumWidth(200)
        self.combo_custom_quant.currentIndexChanged.connect(self._update_custom_total_size_preview)
        self.btn_custom_dl = QPushButton()
        self.btn_custom_dl.setProperty("variant", "primary")
        self.btn_custom_dl.setVisible(False)
        self.btn_custom_dl.clicked.connect(self._emit_custom_download)
        cu_res_row.addWidget(self.lbl_custom_status, 1)
        cu_res_row.addWidget(self.combo_custom_quant)
        cu_res_row.addWidget(self.btn_custom_dl)
        cul.addLayout(cu_res_row)

        cu_att_row = QHBoxLayout()
        cu_att_row.setSpacing(10)
        self.lbl_custom_mtp_bundle = QLabel()
        self.lbl_custom_mtp_bundle.setObjectName("accentLabel")
        self.lbl_custom_mtp_bundle.setVisible(False)
        self.combo_custom_mtp = QComboBox()
        self.combo_custom_mtp.setVisible(False)
        self.combo_custom_mtp.setMinimumWidth(165)
        self.combo_custom_mtp.currentIndexChanged.connect(self._update_custom_total_size_preview)
        self.lbl_custom_dflash2_bundle = QLabel()
        self.lbl_custom_dflash2_bundle.setObjectName("accentLabel")
        self.lbl_custom_dflash2_bundle.setVisible(False)
        self.combo_custom_dflash2 = QComboBox()
        self.combo_custom_dflash2.setVisible(False)
        self.combo_custom_dflash2.setMinimumWidth(175)
        self.combo_custom_dflash2.currentIndexChanged.connect(self._update_custom_total_size_preview)
        self.lbl_custom_mmproj_bundle = QLabel()
        self.lbl_custom_mmproj_bundle.setObjectName("accentLabel")
        self.lbl_custom_mmproj_bundle.setVisible(False)
        self.combo_custom_mmproj = QComboBox()
        self.combo_custom_mmproj.setVisible(False)
        self.combo_custom_mmproj.setMinimumWidth(165)
        self.combo_custom_mmproj.currentIndexChanged.connect(self._update_custom_total_size_preview)
        self.lbl_custom_dl_total = QLabel()
        self.lbl_custom_dl_total.setProperty("pill", "info")
        self.lbl_custom_dl_total.setVisible(False)
        cu_att_row.addWidget(self.lbl_custom_mtp_bundle)
        cu_att_row.addWidget(self.combo_custom_mtp)
        cu_att_row.addWidget(self.lbl_custom_dflash2_bundle)
        cu_att_row.addWidget(self.combo_custom_dflash2)
        cu_att_row.addWidget(self.lbl_custom_mmproj_bundle)
        cu_att_row.addWidget(self.combo_custom_mmproj)
        cu_att_row.addStretch(1)
        cu_att_row.addWidget(self.lbl_custom_dl_total)
        cul.addLayout(cu_att_row)
        dl.addWidget(c_custom)

        # Active Download Queue Card
        c_queue = QFrame()
        c_queue.setProperty("card", "true")
        ql = QVBoxLayout(c_queue)
        ql.setContentsMargins(16, 12, 16, 12)
        ql.setSpacing(8)
        self.lbl_queue_title = QLabel()
        self.lbl_queue_title.setObjectName("cardTitle")
        ql.addWidget(self.lbl_queue_title)

        self.lbl_queue_empty = QLabel()
        self.lbl_queue_empty.setObjectName("mutedLabel")
        self.lbl_queue_empty.setWordWrap(True)
        ql.addWidget(self.lbl_queue_empty)

        self.queue_items_layout = QVBoxLayout()
        self.queue_items_layout.setSpacing(8)
        ql.addLayout(self.queue_items_layout)
        dl.addWidget(c_queue)
        dl.addStretch(1)

        self.tabs.addTab(dl_scroll, "")

        # ---- Tab 2: Installed Models & External Library (Secondary) ----
        inst_page = QWidget()
        il_outer = QVBoxLayout(inst_page)
        il_outer.setContentsMargins(6, 6, 6, 6)
        il_outer.setSpacing(10)

        # Search / filter top bar
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.edit_search = QLineEdit()
        self.edit_search.textChanged.connect(self._apply_filter)
        self.btn_rescan = QPushButton()
        self.btn_rescan.clicked.connect(self.rescan_requested.emit)
        top_row.addWidget(self.edit_search, 1)
        top_row.addWidget(self.btn_rescan)
        il_outer.addLayout(top_row)

        # Models Table
        table_card = QFrame()
        table_card.setProperty("card", "true")
        tl = QVBoxLayout(table_card)
        tl.setContentsMargins(10, 10, 10, 10)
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
        il_outer.addWidget(table_card, 1)

        # Inspector Footer
        insp_card = QFrame()
        insp_card.setProperty("card", "true")
        il = QHBoxLayout(insp_card)
        il.setContentsMargins(14, 10, 14, 10)
        il.setSpacing(12)
        self.lbl_inspector = QLabel()
        self.lbl_inspector.setWordWrap(True)
        self.lbl_inspector.setObjectName("mutedLabel")
        self.btn_load = QPushButton()
        self.btn_load.setProperty("variant", "primary")
        self.btn_load.setEnabled(False)
        self.btn_load.clicked.connect(self._load_selected)
        il.addWidget(self.lbl_inspector, 1)
        il.addWidget(self.btn_load)
        il_outer.addWidget(insp_card)

        # External Model Folders (Secondary) + Structure Guide
        ext_card = QFrame()
        ext_card.setProperty("card", "true")
        el = QVBoxLayout(ext_card)
        el.setContentsMargins(14, 12, 14, 12)
        el.setSpacing(8)

        self.lbl_ext_title = QLabel()
        self.lbl_ext_title.setObjectName("cardTitle")
        self.lbl_ext_default_note = QLabel()
        self.lbl_ext_default_note.setObjectName("mutedLabel")
        self.lbl_ext_default_note.setWordWrap(True)
        el.addWidget(self.lbl_ext_title)
        el.addWidget(self.lbl_ext_default_note)

        ext_split = QHBoxLayout()
        ext_split.setSpacing(12)

        ext_left = QVBoxLayout()
        ext_left.setSpacing(6)
        self.roots_list = QListWidget()
        self.roots_list.setMinimumHeight(92)
        ext_left.addWidget(self.roots_list, 1)
        ext_btns = QHBoxLayout()
        self.btn_add_root = QPushButton()
        self.btn_add_root.setProperty("variant", "secondary")
        self.btn_add_root.clicked.connect(self._add_root)
        self.btn_remove_root = QPushButton()
        self.btn_remove_root.clicked.connect(self._remove_root)
        ext_btns.addWidget(self.btn_add_root)
        ext_btns.addWidget(self.btn_remove_root)
        ext_btns.addStretch(1)
        ext_left.addLayout(ext_btns)

        self.ext_guide = ExternalStructureGuide(self._i18n, compact=True)
        ext_split.addLayout(ext_left, 2)
        ext_split.addWidget(self.ext_guide, 3)
        el.addLayout(ext_split)
        il_outer.addWidget(ext_card)

        self.tabs.addTab(inst_page, "")
        self.tabs.setCurrentIndex(0)

    def set_models_dir(self, models_dir: Path) -> None:
        self._models_dir = models_dir
        self._update_dest_preview()
        self.lbl_ext_default_note.setText(
            self._i18n.tr("models.ext.default_dir_note", path=str(self._models_dir))
        )

    def set_proxy_url(self, proxy_url: str) -> None:
        self._proxy_url = str(proxy_url or "").strip()

    def set_mirror(self, mirror_base: str) -> None:
        idx = self.combo_mirror.findData(mirror_base)
        if idx >= 0:
            self.combo_mirror.blockSignals(True)
            self.combo_mirror.setCurrentIndex(idx)
            self.combo_mirror.blockSignals(False)
            self._mirror = mirror_base

    def _populate_families(self) -> None:
        self.combo_family.blockSignals(True)
        self.combo_family.clear()
        for fam in self._families:
            self.combo_family.addItem(f"{fam.name}  ({fam.params_hint})", fam.id)
        self.combo_family.setCurrentIndex(0)
        self.combo_family.blockSignals(False)
        self._on_family_changed()

    def current_family(self) -> ModelFamily | None:
        fid = str(self.combo_family.currentData() or "")
        for fam in self._families:
            if fam.id == fid:
                return fam
        return self._families[0] if self._families else None

    def current_edition(self) -> ModelEdition | None:
        return self._current_edition

    def set_edition_kind(self, kind: Literal["official", "uncensored"]) -> None:
        self._edition_kind = "uncensored" if kind == "uncensored" else "official"
        self.btn_ed_official.setProperty("active", "true" if self._edition_kind == "official" else "false")
        self.btn_ed_uncensored.setProperty("active", "true" if self._edition_kind == "uncensored" else "false")
        _repolish(self.btn_ed_official)
        _repolish(self.btn_ed_uncensored)
        self._populate_variants()

    def _on_family_changed(self) -> None:
        fam = self.current_family()
        if fam is None:
            return
        self.badge_arch.setText(f"{fam.arch_hint} · {'MoE' if fam.is_moe else 'Dense'}")
        is_zh = self._i18n.language == "zh"
        self.lbl_family_summary.setText(fam.summary_zh if is_zh else fam.summary_en)
        self.set_edition_kind(self._edition_kind)

    def _populate_variants(self) -> None:
        fam = self.current_family()
        if fam is None:
            return
        editions = fam.editions_of_kind(self._edition_kind)
        if not editions:
            editions = fam.editions
        is_zh = self._i18n.language == "zh"
        self.combo_variant.blockSignals(True)
        self.combo_variant.clear()
        for ed in editions:
            label = ed.label_zh if is_zh else ed.label_en
            self.combo_variant.addItem(f"{label} — {ed.repo_id}", ed.id)
        self.combo_variant.setCurrentIndex(0)
        self.combo_variant.blockSignals(False)
        self.combo_variant.setEnabled(len(editions) > 1)
        self._on_variant_changed()

    def _on_variant_changed(self) -> None:
        fam = self.current_family()
        if fam is None:
            return
        ed_id = str(self.combo_variant.currentData() or "")
        edition = next((e for e in fam.editions if e.id == ed_id), None)
        if edition is None and fam.editions:
            edition = fam.editions[0]
        self._current_edition = edition
        self._render_edition_details()

    def _render_edition_details(self) -> None:
        ed = self._current_edition
        if ed is None:
            return
        is_zh = self._i18n.language == "zh"
        t = self._i18n.tr
        self.lbl_edition_summary.setText(f"{ed.summary_zh if is_zh else ed.summary_en}  [{ed.repo_id}]")

        # Populate quant table
        has_mtp = bool(ed.mtp_attachments())
        has_df = bool(ed.dflash2_attachments())
        has_mm = bool(ed.mmproj_attachments())
        comp_parts = [t("models.dl.comp.main")]
        if has_mtp:
            comp_parts.append("MTP")
        if has_df:
            comp_parts.append(t("models.dl.comp.dflash2"))
        if has_mm:
            comp_parts.append(t("models.dl.comp.vision"))
        files_text = " + ".join(comp_parts)
        self.quant_table.setRowCount(len(ed.quants))
        rec_row = 0
        for row, q in enumerate(ed.quants):
            if q.recommended:
                rec_row = row
            size_text = _fmt_gib(q.total_bytes)
            rec_text = t("models.dl.rec_badge") if q.recommended else "-"
            for col, text in enumerate([q.quant, files_text, size_text, rec_text]):
                it = QTableWidgetItem(text)
                if col == 3 and q.recommended:
                    it.setForeground(QColor("#22C55E"))
                self.quant_table.setItem(row, col, it)
        if ed.quants:
            self.quant_table.selectRow(rec_row)

        # Populate mandatory bundled attachments (mmproj & MTP/DFlash2 are always included)
        mtps = ed.mtp_attachments()
        dfs = ed.dflash2_attachments()
        mms = ed.mmproj_attachments()

        self.combo_mtp.blockSignals(True)
        self.combo_mtp.clear()
        default_mtp = ed.default_mtp()
        mtp_def_idx = 0
        for idx, a in enumerate(mtps):
            self.combo_mtp.addItem(a.label, a)
            if default_mtp is not None and a.file.filename == default_mtp.file.filename:
                mtp_def_idx = idx
        if mtps:
            self.combo_mtp.setCurrentIndex(mtp_def_idx)
        self.combo_mtp.blockSignals(False)

        self.lbl_mtp_bundle.setVisible(bool(mtps))
        self.combo_mtp.setVisible(len(mtps) > 1)
        if len(mtps) == 1:
            self.lbl_mtp_bundle.setText(t("models.dl.attach.mtp_required", label=mtps[0].label))
        elif len(mtps) > 1:
            self.lbl_mtp_bundle.setText(t("models.dl.attach.mtp_pick"))

        self.combo_dflash2.blockSignals(True)
        self.combo_dflash2.clear()
        default_df = ed.default_dflash2()
        df_def_idx = 0
        for idx, a in enumerate(dfs):
            self.combo_dflash2.addItem(a.label, a)
            self.combo_dflash2.setItemData(idx, a.file.filename, Qt.ItemDataRole.ToolTipRole)
            if default_df is not None and a.file.filename == default_df.file.filename:
                df_def_idx = idx
        if dfs:
            self.combo_dflash2.setCurrentIndex(df_def_idx)
            self.combo_dflash2.setToolTip(dfs[df_def_idx].file.filename)
        else:
            self.combo_dflash2.setToolTip("")
        self.combo_dflash2.blockSignals(False)

        self.lbl_dflash2_bundle.setVisible(bool(dfs))
        self.combo_dflash2.setVisible(len(dfs) > 1)
        if len(dfs) == 1:
            self.lbl_dflash2_bundle.setText(t("models.dl.attach.dflash2_required", label=dfs[0].label))
            self.lbl_dflash2_bundle.setToolTip(dfs[0].file.filename)
        elif len(dfs) > 1:
            self.lbl_dflash2_bundle.setText(t("models.dl.attach.dflash2_pick"))
            self.lbl_dflash2_bundle.setToolTip("")

        self.combo_mmproj.blockSignals(True)
        self.combo_mmproj.clear()
        for idx, a in enumerate(mms):
            self.combo_mmproj.addItem(a.label, a)
            self.combo_mmproj.setItemData(idx, a.file.filename, Qt.ItemDataRole.ToolTipRole)
        if mms:
            self.combo_mmproj.setCurrentIndex(0)
            self.combo_mmproj.setToolTip(mms[0].file.filename)
        else:
            self.combo_mmproj.setToolTip("")
        self.combo_mmproj.blockSignals(False)

        self.lbl_mmproj_bundle.setVisible(bool(mms))
        self.combo_mmproj.setVisible(len(mms) > 1)
        if len(mms) == 1:
            self.lbl_mmproj_bundle.setText(t("models.dl.attach.mmproj_required", label=mms[0].label))
            self.lbl_mmproj_bundle.setToolTip(mms[0].file.filename)
        elif len(mms) > 1:
            self.lbl_mmproj_bundle.setText(t("models.dl.attach.mmproj_pick"))
            self.lbl_mmproj_bundle.setToolTip("")

        self.lbl_no_attach.setVisible(not mtps and not dfs and not mms)
        self._update_total_size_preview()
        self._update_dest_preview()

    def _update_total_size_preview(self) -> None:
        df_it = self.combo_dflash2.currentData() if self.combo_dflash2.count() > 0 else None
        self.combo_dflash2.setToolTip(df_it.file.filename if isinstance(df_it, AttachmentItem) else "")
        mm_it = self.combo_mmproj.currentData() if self.combo_mmproj.count() > 0 else None
        self.combo_mmproj.setToolTip(mm_it.file.filename if isinstance(mm_it, AttachmentItem) else "")
        q = self._selected_quant()
        if q is None:
            self.lbl_dl_total.setVisible(False)
            return
        total = int(q.total_bytes) + sum(int(a.file.size_bytes) for a in self._selected_attachments())
        self.lbl_dl_total.setVisible(True)
        self.lbl_dl_total.setText(self._i18n.tr("models.dl.total_size", size=_fmt_gib(total)))

    def _update_dest_preview(self) -> None:
        ed = self._current_edition
        subdir = ed.subdir_name if ed is not None else "<model>"
        dest = self._models_dir / subdir
        self.lbl_dest.setText(f"{self._i18n.tr('models.dl.dest')} {dest}")
        self.lbl_dest.setToolTip(str(dest))

    def _on_mirror_changed(self) -> None:
        self._mirror = str(self.combo_mirror.currentData() or DEFAULT_HF_MIRROR)
        self.mirror_changed.emit(self._mirror)

    def _selected_quant(self) -> QuantVariant | None:
        ed = self._current_edition
        if ed is None or not ed.quants:
            return None
        rows = self.quant_table.selectionModel().selectedRows()
        if rows:
            idx = rows[0].row()
            if 0 <= idx < len(ed.quants):
                return ed.quants[idx]
        return ed.default_quant()

    def _selected_attachments(self) -> list[AttachmentItem]:
        ed = self._current_edition
        if ed is None:
            return []
        mtp_data = self.combo_mtp.currentData() if self.combo_mtp.count() > 0 else None
        df_data = self.combo_dflash2.currentData() if self.combo_dflash2.count() > 0 else None
        mm_data = self.combo_mmproj.currentData() if self.combo_mmproj.count() > 0 else None
        return ed.bundled_attachments(
            mtp_filename=mtp_data.file.filename if isinstance(mtp_data, AttachmentItem) else None,
            dflash2_filename=df_data.file.filename if isinstance(df_data, AttachmentItem) else None,
            mmproj_filename=mm_data.file.filename if isinstance(mm_data, AttachmentItem) else None,
        )

    def _confirm_disk_space_for_spec(self, spec: dict[str, Any]) -> bool:
        total_bytes = int(spec.get("total_bytes") or 0)
        needed = required_download_bytes(total_bytes)
        if needed <= 0:
            return True
        free_bytes = query_free_disk_bytes(self._models_dir)
        if free_bytes is None or needed <= free_bytes:
            return True
        reply = QMessageBox.warning(
            self,
            self._i18n.tr("models.dl.disk_warn_title"),
            self._i18n.tr("models.dl.disk_warn_body", needed=_fmt_gib(needed), free=_fmt_gib(free_bytes)),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _emit_catalog_download(self) -> None:
        ed = self._current_edition
        q = self._selected_quant()
        if ed is None or q is None:
            return
        spec = build_download_spec(ed, q, self._selected_attachments(), self._mirror)
        if not self._confirm_disk_space_for_spec(spec):
            return
        self.download_requested.emit(spec)

    def _fetch_custom_repo(self) -> None:
        repo_id = self.edit_custom_repo.text().strip()
        if not repo_id:
            return
        mirror = self._mirror
        proxy = self._proxy_url
        self.btn_fetch_repo.setEnabled(False)
        self.lbl_custom_status.setObjectName("mutedLabel")
        self.lbl_custom_status.setText(self._i18n.tr("models.dl.custom_fetching"))
        _repolish(self.lbl_custom_status)

        task = GenericAsyncTask(
            lambda: fetch_hf_repo_edition(repo_id, mirror_base=mirror, proxy_url=proxy),
            parent=self,
        )
        self._fetch_tasks.append(task)

        def _ok(ed: object) -> None:
            self.btn_fetch_repo.setEnabled(True)
            assert isinstance(ed, ModelEdition)
            self._custom_edition = ed
            self.combo_custom_quant.clear()
            for q in ed.quants:
                self.combo_custom_quant.addItem(f"{q.label}  ({_fmt_gib(q.total_bytes)})", q)
            has_q = bool(ed.quants)
            self.combo_custom_quant.setVisible(has_q)
            self.btn_custom_dl.setVisible(has_q)
            self._populate_custom_attachments(ed)
            self.lbl_custom_status.setObjectName("okLabel" if has_q else "warningLabel")
            self.lbl_custom_status.setText(
                self._i18n.tr(
                    "models.dl.custom_loaded",
                    repo=ed.repo_id,
                    n_quants=len(ed.quants),
                    n_attach=len(ed.attachments),
                )
            )
            _repolish(self.lbl_custom_status)

        def _err(msg: str) -> None:
            self.btn_fetch_repo.setEnabled(True)
            self._custom_edition = None
            self.combo_custom_quant.setVisible(False)
            self.btn_custom_dl.setVisible(False)
            self._clear_custom_attachments()
            self.lbl_custom_status.setObjectName("errorLabel")
            self.lbl_custom_status.setText(msg.splitlines()[0])
            _repolish(self.lbl_custom_status)

        def _cleanup() -> None:
            if task in self._fetch_tasks:
                self._fetch_tasks.remove(task)

        task.succeeded.connect(_ok)
        task.failed.connect(_err)
        task.finished.connect(_cleanup)
        task.finished.connect(task.deleteLater)
        task.start()

    def _clear_custom_attachments(self) -> None:
        self.lbl_custom_mtp_bundle.setVisible(False)
        self.combo_custom_mtp.clear()
        self.combo_custom_mtp.setVisible(False)
        self.lbl_custom_dflash2_bundle.setVisible(False)
        self.combo_custom_dflash2.clear()
        self.combo_custom_dflash2.setVisible(False)
        self.lbl_custom_mmproj_bundle.setVisible(False)
        self.combo_custom_mmproj.clear()
        self.combo_custom_mmproj.setVisible(False)
        self.lbl_custom_dl_total.setVisible(False)

    def _update_custom_total_size_preview(self) -> None:
        df_it = self.combo_custom_dflash2.currentData() if self.combo_custom_dflash2.count() > 0 else None
        self.combo_custom_dflash2.setToolTip(df_it.file.filename if isinstance(df_it, AttachmentItem) else "")
        mm_it = self.combo_custom_mmproj.currentData() if self.combo_custom_mmproj.count() > 0 else None
        self.combo_custom_mmproj.setToolTip(mm_it.file.filename if isinstance(mm_it, AttachmentItem) else "")
        ed = self._custom_edition
        q = self.combo_custom_quant.currentData()
        if ed is None or not isinstance(q, QuantVariant):
            self.lbl_custom_dl_total.setVisible(False)
            return
        total = int(q.total_bytes) + sum(int(a.file.size_bytes) for a in self._selected_custom_attachments())
        self.lbl_custom_dl_total.setVisible(True)
        self.lbl_custom_dl_total.setText(self._i18n.tr("models.dl.total_size", size=_fmt_gib(total)))

    def _populate_custom_attachments(
        self,
        ed: ModelEdition,
        *,
        preserve_state: bool = False,
    ) -> None:
        t = self._i18n.tr
        prev_mtp_item = self.combo_custom_mtp.currentData()
        prev_mtp_file = prev_mtp_item.file.filename if isinstance(prev_mtp_item, AttachmentItem) else ""
        prev_df_item = self.combo_custom_dflash2.currentData()
        prev_df_file = prev_df_item.file.filename if isinstance(prev_df_item, AttachmentItem) else ""
        prev_mm_item = self.combo_custom_mmproj.currentData()
        prev_mm_file = prev_mm_item.file.filename if isinstance(prev_mm_item, AttachmentItem) else ""

        mtps = ed.mtp_attachments()
        dfs = ed.dflash2_attachments()
        mms = ed.mmproj_attachments()

        self.combo_custom_mtp.clear()
        default_mtp = ed.default_mtp()
        mtp_def_idx = 0
        for idx, a in enumerate(mtps):
            self.combo_custom_mtp.addItem(a.label, a)
            if default_mtp is not None and a.file.filename == default_mtp.file.filename:
                mtp_def_idx = idx
        if mtps:
            self.combo_custom_mtp.setCurrentIndex(mtp_def_idx)
            if preserve_state and prev_mtp_file:
                for i in range(self.combo_custom_mtp.count()):
                    it = self.combo_custom_mtp.itemData(i)
                    if isinstance(it, AttachmentItem) and it.file.filename == prev_mtp_file:
                        self.combo_custom_mtp.setCurrentIndex(i)
                        break

        self.lbl_custom_mtp_bundle.setVisible(bool(mtps))
        self.combo_custom_mtp.setVisible(len(mtps) > 1)
        if len(mtps) == 1:
            self.lbl_custom_mtp_bundle.setText(t("models.dl.attach.mtp_required", label=mtps[0].label))
        elif len(mtps) > 1:
            self.lbl_custom_mtp_bundle.setText(t("models.dl.attach.mtp_pick"))

        self.combo_custom_dflash2.clear()
        default_df = ed.default_dflash2()
        df_def_idx = 0
        for idx, a in enumerate(dfs):
            self.combo_custom_dflash2.addItem(a.label, a)
            self.combo_custom_dflash2.setItemData(idx, a.file.filename, Qt.ItemDataRole.ToolTipRole)
            if default_df is not None and a.file.filename == default_df.file.filename:
                df_def_idx = idx
        if dfs:
            self.combo_custom_dflash2.setCurrentIndex(df_def_idx)
            if preserve_state and prev_df_file:
                for i in range(self.combo_custom_dflash2.count()):
                    it = self.combo_custom_dflash2.itemData(i)
                    if isinstance(it, AttachmentItem) and it.file.filename == prev_df_file:
                        self.combo_custom_dflash2.setCurrentIndex(i)
                        break
            cur_df_it = self.combo_custom_dflash2.currentData()
            self.combo_custom_dflash2.setToolTip(
                cur_df_it.file.filename if isinstance(cur_df_it, AttachmentItem) else ""
            )
        else:
            self.combo_custom_dflash2.setToolTip("")

        self.lbl_custom_dflash2_bundle.setVisible(bool(dfs))
        self.combo_custom_dflash2.setVisible(len(dfs) > 1)
        if len(dfs) == 1:
            self.lbl_custom_dflash2_bundle.setText(t("models.dl.attach.dflash2_required", label=dfs[0].label))
            self.lbl_custom_dflash2_bundle.setToolTip(dfs[0].file.filename)
        elif len(dfs) > 1:
            self.lbl_custom_dflash2_bundle.setText(t("models.dl.attach.dflash2_pick"))
            self.lbl_custom_dflash2_bundle.setToolTip("")

        self.combo_custom_mmproj.clear()
        for idx, a in enumerate(mms):
            self.combo_custom_mmproj.addItem(a.label, a)
            self.combo_custom_mmproj.setItemData(idx, a.file.filename, Qt.ItemDataRole.ToolTipRole)
        if mms:
            self.combo_custom_mmproj.setCurrentIndex(0)
            if preserve_state and prev_mm_file:
                for i in range(self.combo_custom_mmproj.count()):
                    it = self.combo_custom_mmproj.itemData(i)
                    if isinstance(it, AttachmentItem) and it.file.filename == prev_mm_file:
                        self.combo_custom_mmproj.setCurrentIndex(i)
                        break
            cur_mm_it = self.combo_custom_mmproj.currentData()
            self.combo_custom_mmproj.setToolTip(
                cur_mm_it.file.filename if isinstance(cur_mm_it, AttachmentItem) else ""
            )
        else:
            self.combo_custom_mmproj.setToolTip("")

        self.lbl_custom_mmproj_bundle.setVisible(bool(mms))
        self.combo_custom_mmproj.setVisible(len(mms) > 1)
        if len(mms) == 1:
            self.lbl_custom_mmproj_bundle.setText(t("models.dl.attach.mmproj_required", label=mms[0].label))
            self.lbl_custom_mmproj_bundle.setToolTip(mms[0].file.filename)
        elif len(mms) > 1:
            self.lbl_custom_mmproj_bundle.setText(t("models.dl.attach.mmproj_pick"))
            self.lbl_custom_mmproj_bundle.setToolTip("")

        self._update_custom_total_size_preview()

    def _selected_custom_attachments(self) -> list[AttachmentItem]:
        ed = self._custom_edition
        if ed is None:
            return []
        mtp_data = self.combo_custom_mtp.currentData() if self.combo_custom_mtp.count() > 0 else None
        df_data = self.combo_custom_dflash2.currentData() if self.combo_custom_dflash2.count() > 0 else None
        mm_data = self.combo_custom_mmproj.currentData() if self.combo_custom_mmproj.count() > 0 else None
        return ed.bundled_attachments(
            mtp_filename=mtp_data.file.filename if isinstance(mtp_data, AttachmentItem) else None,
            dflash2_filename=df_data.file.filename if isinstance(df_data, AttachmentItem) else None,
            mmproj_filename=mm_data.file.filename if isinstance(mm_data, AttachmentItem) else None,
        )

    def _emit_custom_download(self) -> None:
        ed = self._custom_edition
        q = self.combo_custom_quant.currentData()
        if ed is None or not isinstance(q, QuantVariant):
            return
        spec = build_download_spec(ed, q, self._selected_custom_attachments(), self._mirror)
        if not self._confirm_disk_space_for_spec(spec):
            return
        self.download_requested.emit(spec)

    def upsert_download_job(self, status: DownloadJobStatus) -> None:
        self._jobs[status.job_id] = status
        self.lbl_queue_empty.setVisible(not self._jobs)
        row = self._job_widgets.get(status.job_id)
        if row is None:
            frame = QFrame()
            frame.setProperty("subcard", "true")
            fl = QVBoxLayout(frame)
            fl.setContentsMargins(12, 8, 12, 8)
            fl.setSpacing(6)

            top = QHBoxLayout()
            lbl_name = QLabel()
            lbl_name.setObjectName("cardTitle")
            lbl_state = QLabel()
            lbl_state.setProperty("pill", "true")
            btn_pause = QPushButton()
            btn_pause.clicked.connect(lambda _=False, jid=status.job_id: self.pause_download_requested.emit(jid))
            btn_resume = QPushButton()
            btn_resume.setProperty("variant", "secondary")
            btn_resume.clicked.connect(lambda _=False, jid=status.job_id: self.resume_download_requested.emit(jid))
            btn_cancel = QPushButton()
            btn_cancel.setProperty("variant", "danger")
            btn_cancel.clicked.connect(lambda _=False, jid=status.job_id: self.cancel_download_requested.emit(jid))
            top.addWidget(lbl_name, 1)
            top.addWidget(lbl_state)
            top.addWidget(btn_pause)
            top.addWidget(btn_resume)
            top.addWidget(btn_cancel)
            fl.addLayout(top)

            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            fl.addWidget(bar)

            lbl_meta = QLabel()
            lbl_meta.setObjectName("mutedLabel")
            lbl_meta.setWordWrap(True)
            fl.addWidget(lbl_meta)

            self.queue_items_layout.addWidget(frame)
            row = {
                "frame": frame,
                "name": lbl_name,
                "state": lbl_state,
                "bar": bar,
                "meta": lbl_meta,
                "pause": btn_pause,
                "resume": btn_resume,
                "cancel": btn_cancel,
            }
            self._job_widgets[status.job_id] = row

        self._render_job_row(row, status)

    def _render_job_row(self, row: dict[str, Any], st: DownloadJobStatus) -> None:
        t = self._i18n.tr
        row["name"].setText(f"{st.label}  ({st.repo_id})")
        pill_tone = {
            "downloading": "info",
            "completed": "ok",
            "paused": "warn",
            "failed": "error",
            "cancelled": "true",
            "queued": "true",
        }.get(st.state, "true")
        row["state"].setText(t(f"models.dl.state.{st.state}"))
        row["state"].setProperty("pill", pill_tone)
        _repolish(row["state"])

        pct = 0
        if st.state == "completed":
            pct = 100
        elif st.bytes_total > 0:
            pct = max(0, min(100, int(round(st.bytes_downloaded * 100.0 / st.bytes_total))))
        row["bar"].setValue(pct)
        row["bar"].setProperty("tone", "ok" if st.state == "completed" else ("warn" if st.state == "paused" else ("error" if st.state == "failed" else "accent")))
        _repolish(row["bar"])

        row["pause"].setText(t("models.dl.pause"))
        row["resume"].setText(t("models.dl.resume"))
        row["cancel"].setText(t("models.dl.cancel"))
        row["pause"].setVisible(st.state in {"queued", "downloading"})
        row["resume"].setVisible(st.state in {"paused", "failed"})
        row["cancel"].setVisible(st.state not in {"completed", "cancelled"})

        meta_parts = [
            f"{st.files_done}/{st.files_total} files",
            f"{_fmt_gib(st.bytes_downloaded)} / {_fmt_gib(st.bytes_total)}",
        ]
        if st.state == "downloading":
            meta_parts.append(_fmt_speed(st.speed_bps))
        if st.current_file:
            meta_parts.append(st.current_file)
        if st.error:
            meta_parts.append(f"ERROR: {st.error}")
        row["meta"].setText("  ·  ".join(meta_parts))

    def shutdown_tasks(self) -> None:
        for task in list(self._fetch_tasks):
            try:
                task.blockSignals(True)
            except Exception:
                pass
            if task.isRunning():
                task.wait(1500)
        self._fetch_tasks.clear()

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
                or q in str(m.primary_path).lower()
            ]
        self._populate_table()

    def _populate_table(self) -> None:
        self.table.setRowCount(len(self._filtered))
        for row, m in enumerate(self._filtered):
            info = m.info
            arch = info.architecture if info and info.architecture else "-"
            quant = info.quant_label if info and info.quant_label else "-"
            size_str = f"{m.total_size_bytes / (1024.0 ** 3):.2f}"
            status_str = self._i18n.tr("models.status.complete" if m.complete else "models.status.incomplete")
            moe_str = f"{info.expert_count}/{info.expert_used_count}" if (info and info.is_moe) else "-"
            attach = []
            if m.mtp_draft_path:
                attach.append("MTP")
            if getattr(m, "dflash2_draft_path", None):
                attach.append("DFlash2")
            if m.mmproj_path:
                attach.append("mmproj")
            attach_str = ", ".join(attach) if attach else "-"
            root_str = str(m.directory)

            vals = [m.display_name, arch, quant, size_str, status_str, moe_str, attach_str, root_str]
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
            key = "models.installed.empty" if not self._models else "models.inspector.empty"
            self.lbl_inspector.setText(self._i18n.tr(key))
            self.btn_load.setEnabled(False)
            return
        self.btn_load.setEnabled(True)
        info = m.info
        lines = [f"{m.display_name}  —  {m.directory}"]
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
        if getattr(m, "dflash2_draft_path", None):
            meta.append(f"DFlash2={m.dflash2_draft_path}")
        if m.mmproj_path:
            meta.append(f"mmproj={m.mmproj_path}")
        if meta:
            lines.append("  |  ".join(meta))
        self.lbl_inspector.setText("\n".join(lines))

    def _load_selected(self) -> None:
        m = self._selected_entry()
        if m is not None:
            self.load_model_requested.emit(str(m.primary_path))

    def retranslate(self) -> None:
        t = self._i18n.tr
        self.tabs.setTabText(0, t("models.tab.download"))
        self.tabs.setTabText(1, t("models.tab.installed"))

        # Tab 1: Download
        self.lbl_cat_title.setText(t("models.dl.card.catalog"))
        self.lbl_family.setText(t("models.dl.family"))
        self.lbl_edition.setText(t("models.dl.edition"))
        self.btn_ed_official.setText(t("models.dl.edition.official"))
        self.btn_ed_official.setToolTip(t("wizard.step2.edition.official_tip"))
        self.btn_ed_uncensored.setText(t("models.dl.edition.uncensored"))
        self.btn_ed_uncensored.setToolTip(t("wizard.step2.edition.uncensored_tip"))
        self.lbl_variant.setText(t("models.dl.variant"))
        self.lbl_no_attach.setText(t("models.dl.attach.none"))
        self.lbl_mirror.setText(t("models.dl.mirror"))
        self.combo_mirror.setToolTip(t("models.dl.mirror.tip"))
        self.btn_start_dl.setText(t("models.dl.start_btn"))
        self.btn_start_dl.setToolTip(t("models.dl.start.tip"))
        self.quant_table.setHorizontalHeaderLabels([
            t("models.dl.col.quant"),
            t("models.dl.col.files"),
            t("models.dl.col.size"),
            t("models.dl.col.rec"),
        ])

        self.lbl_custom_title.setText(t("models.dl.custom_card"))
        self.edit_custom_repo.setPlaceholderText(t("models.dl.custom_ph"))
        self.btn_fetch_repo.setText(t("models.dl.custom_fetch"))
        self.btn_fetch_repo.setToolTip(t("models.dl.custom_fetch.tip"))
        if not self.lbl_custom_status.text() or self.lbl_custom_status.objectName() == "mutedLabel":
            if not self._custom_edition:
                self.lbl_custom_status.setText(t("models.dl.custom_hint"))
        self.btn_custom_dl.setText(t("models.dl.start_btn"))
        self.btn_custom_dl.setToolTip(t("models.dl.start.tip"))

        self.lbl_queue_title.setText(t("models.dl.queue_card"))
        self.lbl_queue_empty.setText(t("models.dl.queue_empty"))
        self.lbl_queue_empty.setVisible(not self._jobs)

        fam = self.current_family()
        if fam is not None:
            is_zh = self._i18n.language == "zh"
            self.lbl_family_summary.setText(fam.summary_zh if is_zh else fam.summary_en)
            cur_ed_id = self._current_edition.id if self._current_edition else ""
            prev_q = self._selected_quant()
            prev_quant_name = prev_q.quant if prev_q is not None else ""
            prev_mtp_it = self.combo_mtp.currentData()
            prev_mtp_file = prev_mtp_it.file.filename if isinstance(prev_mtp_it, AttachmentItem) else ""
            prev_df_it = self.combo_dflash2.currentData()
            prev_df_file = prev_df_it.file.filename if isinstance(prev_df_it, AttachmentItem) else ""
            prev_mm_it = self.combo_mmproj.currentData()
            prev_mm_file = prev_mm_it.file.filename if isinstance(prev_mm_it, AttachmentItem) else ""

            editions = fam.editions_of_kind(self._edition_kind) or fam.editions
            self.combo_variant.blockSignals(True)
            self.combo_variant.clear()
            for ed in editions:
                label = ed.label_zh if is_zh else ed.label_en
                self.combo_variant.addItem(f"{label} — {ed.repo_id}", ed.id)
            if cur_ed_id:
                idx = self.combo_variant.findData(cur_ed_id)
                self.combo_variant.setCurrentIndex(idx if idx >= 0 else 0)
            else:
                self.combo_variant.setCurrentIndex(0)
            self.combo_variant.setEnabled(len(editions) > 1)
            self.combo_variant.blockSignals(False)

            self._on_variant_changed()
            # Restore selected quant row & attachment selections
            ed_now = self._current_edition
            if ed_now is not None and prev_quant_name:
                for row_idx, q in enumerate(ed_now.quants):
                    if q.quant == prev_quant_name:
                        self.quant_table.selectRow(row_idx)
                        break
            if self.combo_mtp.count() > 0 and prev_mtp_file:
                for i in range(self.combo_mtp.count()):
                    it = self.combo_mtp.itemData(i)
                    if isinstance(it, AttachmentItem) and it.file.filename == prev_mtp_file:
                        self.combo_mtp.setCurrentIndex(i)
                        break
            if self.combo_dflash2.count() > 0 and prev_df_file:
                for i in range(self.combo_dflash2.count()):
                    it = self.combo_dflash2.itemData(i)
                    if isinstance(it, AttachmentItem) and it.file.filename == prev_df_file:
                        self.combo_dflash2.setCurrentIndex(i)
                        break
            if self.combo_mmproj.count() > 0 and prev_mm_file:
                for i in range(self.combo_mmproj.count()):
                    it = self.combo_mmproj.itemData(i)
                    if isinstance(it, AttachmentItem) and it.file.filename == prev_mm_file:
                        self.combo_mmproj.setCurrentIndex(i)
                        break
            self._update_total_size_preview()
        if self._custom_edition is not None:
            self._populate_custom_attachments(self._custom_edition, preserve_state=True)
        for jid, st in self._jobs.items():
            row = self._job_widgets.get(jid)
            if row is not None:
                self._render_job_row(row, st)

        # Tab 2: Installed & External
        self.lbl_ext_title.setText(t("models.ext.card_title"))
        self.lbl_ext_default_note.setText(
            t("models.ext.default_dir_note", path=str(self._models_dir))
        )
        self.btn_add_root.setText(t("models.add_root"))
        self.btn_add_root.setToolTip(t("models.add_root.tip"))
        self.btn_remove_root.setText(t("models.remove_root"))
        self.btn_remove_root.setToolTip(t("models.remove_root.tip"))
        self.btn_rescan.setText(t("models.rescan"))
        self.btn_rescan.setToolTip(t("models.rescan.tip"))
        self.edit_search.setPlaceholderText(t("models.search_ph"))
        self.table.setHorizontalHeaderLabels([
            t("models.col.name"),
            t("models.col.arch"),
            t("models.col.quant"),
            t("models.col.size"),
            t("models.col.status"),
            t("models.col.moe"),
            t("models.col.attach"),
            t("models.col.root"),
        ])
        self.btn_load.setText(t("models.load_btn"))
        self.btn_load.setToolTip(t("models.load_btn.tip"))
        self._populate_table()
