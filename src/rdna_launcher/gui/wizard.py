"""3-step First-Run Setup Wizard: Self-Build Default + Model Download Default + Preferences."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..builder.compiler import SUPPORTED_GPU_ARCHS
from ..builder.toolchain import detect_toolchain
from ..hardware.gpu_detect import ArchRecommendation, detect_amd_gpus, recommend_build_targets
from ..hardware.rocm_runtime import validate_bin_dir
from ..models.catalog import (
    DEFAULT_HF_MIRROR,
    HF_MIRROR_CN,
    AttachmentItem,
    ModelEdition,
    ModelFamily,
    QuantVariant,
    list_catalog_families,
)
from .i18n import I18n
from .icon import create_app_icon
from .theme import apply_win11_titlebar_theme
from .view_models import ExternalStructureGuide, build_download_spec
from .workers import GenericAsyncTask


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def _fmt_gib(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "—"
    gib = num_bytes / (1024.0 ** 3)
    return f"{gib:.2f} GiB" if gib >= 0.1 else f"{num_bytes / (1024.0 ** 2):.1f} MiB"


class FirstRunWizard(QDialog):
    """3-step setup dialog prioritizing Self-Build and Direct Model Download."""

    def __init__(
        self,
        i18n: I18n,
        *,
        initial_model_roots: list[str] | None = None,
        initial_language: str = "zh",
        initial_theme: str = "dark",
        initial_minimize_to_tray: bool = True,
        initial_mirror: str = DEFAULT_HF_MIRROR,
        probe_toolchain: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._step = 0
        self._families: list[ModelFamily] = list_catalog_families()
        self._edition_kind: Literal["official", "uncensored"] = "official"
        self._current_edition: ModelEdition | None = None
        self._probe_toolchain = probe_toolchain

        # Exported selections
        self.selected_engine_mode: Literal["self_build", "import"] = "self_build"
        self.selected_gpu_archs: list[str] = ["gfx1201"]
        self.selected_bin_dir: str = ""
        self.selected_model_mode: Literal["download", "external"] = "download"
        self.selected_download_spec: dict[str, Any] | None = None
        self.selected_mirror: str = initial_mirror if initial_mirror in (DEFAULT_HF_MIRROR, HF_MIRROR_CN) else DEFAULT_HF_MIRROR
        self.selected_model_roots: list[str] = list(initial_model_roots or [])
        self.selected_language: str = "en" if initial_language == "en" else "zh"
        self.selected_theme: str = "light" if initial_theme == "light" else "dark"
        self.selected_minimize_to_tray: bool = bool(initial_minimize_to_tray)

        self._val_seq = 0
        self._bg_tasks: list[GenericAsyncTask] = []
        self._tc_summary_state: tuple[str, int, int, int] = ("checking", 0, 0, 0)
        self._gpu_recommendation: ArchRecommendation | None = None
        self._extra_detected_arches: list[str] = []
        self._val_timer = QTimer(self)
        self._val_timer.setSingleShot(True)
        self._val_timer.setInterval(250)
        self._val_timer.timeout.connect(self._run_bin_validation_async)

        self.setWindowIcon(create_app_icon("idle"))
        self.resize(840, 660)
        self.setMinimumSize(780, 600)
        self.setModal(True)

        self._build_ui()
        self._populate_families()
        self._apply_texts()
        self._update_engine_mode_ui()
        self._update_model_mode_ui()
        self._update_step_ui()
        apply_win11_titlebar_theme(self, dark=(self.selected_theme != "light"))

        if self._probe_toolchain:
            QTimer.singleShot(80, self._run_toolchain_probe_async)
            QTimer.singleShot(100, self._run_gpu_detect_async)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(14)

        # Header
        hdr = QHBoxLayout()
        hdr.setSpacing(14)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(create_app_icon("running").pixmap(42, 42))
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
        root.addLayout(hdr)

        # Step indicator pills
        self.step_pills_row = QHBoxLayout()
        self.step_pills_row.setSpacing(8)
        self.step_pills: list[QLabel] = []
        for idx in range(3):
            pill = QLabel(f"{idx + 1}")
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill.setProperty("pill", "true")
            self.step_pills.append(pill)
            self.step_pills_row.addWidget(pill, 1)
        root.addLayout(self.step_pills_row)

        # Card body stack
        self.body_card = QFrame()
        self.body_card.setProperty("card", "true")
        body_lay = QVBoxLayout(self.body_card)
        body_lay.setContentsMargins(18, 16, 18, 16)
        self.stack = QStackedWidget()
        body_lay.addWidget(self.stack)
        root.addWidget(self.body_card, 1)

        # ---- Step 1: Engine Setup (Default = Self-Build) ----
        p1 = QWidget()
        l1 = QVBoxLayout(p1)
        l1.setSpacing(12)
        self.s1_title = QLabel()
        self.s1_title.setObjectName("cardTitle")
        self.s1_desc = QLabel()
        self.s1_desc.setObjectName("mutedLabel")
        self.s1_desc.setWordWrap(True)
        l1.addWidget(self.s1_title)
        l1.addWidget(self.s1_desc)

        self.engine_group = QButtonGroup(self)

        # Option 1 (PRIMARY DEFAULT): Self-Build
        self.box_self_build = QFrame()
        self.box_self_build.setProperty("banner", "true")
        sbl = QVBoxLayout(self.box_self_build)
        sbl.setContentsMargins(14, 12, 14, 12)
        sbl.setSpacing(8)
        self.radio_self_build = QRadioButton()
        self.radio_self_build.setChecked(True)
        self.engine_group.addButton(self.radio_self_build, 0)
        self.radio_self_build.toggled.connect(self._update_engine_mode_ui)
        sbl.addWidget(self.radio_self_build)

        self.lbl_tc_status = QLabel()
        self.lbl_tc_status.setObjectName("mutedLabel")
        self.lbl_tc_status.setWordWrap(True)
        sbl.addWidget(self.lbl_tc_status)

        self.card_gpu_detect = QFrame()
        self.card_gpu_detect.setProperty("subcard", "true")
        gdl = QVBoxLayout(self.card_gpu_detect)
        gdl.setContentsMargins(10, 8, 10, 8)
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
        sbl.addWidget(self.card_gpu_detect)

        arch_row = QHBoxLayout()
        arch_row.setSpacing(10)
        self.lbl_s1_arch = QLabel()
        arch_row.addWidget(self.lbl_s1_arch)
        self.arch_checks: dict[str, QCheckBox] = {}
        for arch in SUPPORTED_GPU_ARCHS:
            chk = QCheckBox(arch)
            chk.setChecked(arch == "gfx1201")
            self.arch_checks[arch] = chk
            arch_row.addWidget(chk)
        arch_row.addStretch(1)
        sbl.addLayout(arch_row)

        self.lbl_build_hint = QLabel()
        self.lbl_build_hint.setObjectName("mutedLabel")
        self.lbl_build_hint.setWordWrap(True)
        sbl.addWidget(self.lbl_build_hint)
        l1.addWidget(self.box_self_build)

        # Option 2 (SECONDARY): Import local bin/
        self.box_import = QFrame()
        self.box_import.setProperty("subcard", "true")
        iml = QVBoxLayout(self.box_import)
        iml.setContentsMargins(14, 12, 14, 12)
        iml.setSpacing(8)
        self.radio_import = QRadioButton()
        self.engine_group.addButton(self.radio_import, 1)
        self.radio_import.toggled.connect(self._update_engine_mode_ui)
        iml.addWidget(self.radio_import)

        self.import_panel = QWidget()
        ip_lay = QVBoxLayout(self.import_panel)
        ip_lay.setContentsMargins(0, 2, 0, 0)
        ip_lay.setSpacing(6)
        bin_row = QHBoxLayout()
        self.bin_edit = QLineEdit()
        self.bin_edit.textChanged.connect(self._validate_bin_live)
        self.btn_browse_bin = QPushButton()
        self.btn_browse_bin.clicked.connect(self._browse_bin)
        bin_row.addWidget(self.bin_edit, 1)
        bin_row.addWidget(self.btn_browse_bin)
        ip_lay.addLayout(bin_row)
        self.bin_status = QLabel()
        self.bin_status.setObjectName("mutedLabel")
        self.bin_status.setWordWrap(True)
        ip_lay.addWidget(self.bin_status)
        iml.addWidget(self.import_panel)
        l1.addWidget(self.box_import)
        l1.addStretch(1)
        self.stack.addWidget(p1)

        # ---- Step 2: Model Setup (Default = Download + Secondary External w/ Guide) ----
        p2 = QWidget()
        l2 = QVBoxLayout(p2)
        l2.setSpacing(10)
        self.s2_title = QLabel()
        self.s2_title.setObjectName("cardTitle")
        self.s2_desc = QLabel()
        self.s2_desc.setObjectName("mutedLabel")
        self.s2_desc.setWordWrap(True)
        l2.addWidget(self.s2_title)
        l2.addWidget(self.s2_desc)

        self.model_group = QButtonGroup(self)

        # Option 1 (PRIMARY DEFAULT): Download a Model
        self.box_dl = QFrame()
        self.box_dl.setProperty("banner", "true")
        dll = QVBoxLayout(self.box_dl)
        dll.setContentsMargins(14, 10, 14, 10)
        dll.setSpacing(7)
        self.radio_download = QRadioButton()
        self.radio_download.setChecked(True)
        self.model_group.addButton(self.radio_download, 0)
        self.radio_download.toggled.connect(self._update_model_mode_ui)
        dll.addWidget(self.radio_download)

        self.dl_panel = QWidget()
        dpl = QVBoxLayout(self.dl_panel)
        dpl.setContentsMargins(0, 0, 0, 0)
        dpl.setSpacing(7)

        r_fam = QHBoxLayout()
        r_fam.setSpacing(8)
        self.lbl_dl_family = QLabel()
        self.combo_family = QComboBox()
        self.combo_family.setMinimumWidth(210)
        self.combo_family.currentIndexChanged.connect(self._on_family_changed)
        self.btn_ed_official = QPushButton()
        self.btn_ed_official.setProperty("variant", "segment")
        self.btn_ed_official.setProperty("tone", "official")
        self.btn_ed_official.clicked.connect(lambda: self.set_edition_kind("official"))
        self.btn_ed_uncensored = QPushButton()
        self.btn_ed_uncensored.setProperty("variant", "segment")
        self.btn_ed_uncensored.setProperty("tone", "uncensored")
        self.btn_ed_uncensored.clicked.connect(lambda: self.set_edition_kind("uncensored"))
        r_fam.addWidget(self.lbl_dl_family)
        r_fam.addWidget(self.combo_family, 1)
        r_fam.addWidget(self.btn_ed_official)
        r_fam.addWidget(self.btn_ed_uncensored)
        dpl.addLayout(r_fam)

        r_q = QHBoxLayout()
        r_q.setSpacing(8)
        self.lbl_dl_variant = QLabel()
        self.combo_variant = QComboBox()
        self.combo_variant.currentIndexChanged.connect(self._on_variant_changed)
        self.lbl_dl_quant = QLabel()
        self.combo_quant = QComboBox()
        self.combo_quant.currentIndexChanged.connect(self._update_total_size_preview)
        self.lbl_dl_mirror = QLabel()
        self.combo_mirror = QComboBox()
        self.combo_mirror.addItem("hf-mirror.com", HF_MIRROR_CN)
        self.combo_mirror.addItem("huggingface.co", DEFAULT_HF_MIRROR)
        idx_m = self.combo_mirror.findData(self.selected_mirror)
        self.combo_mirror.setCurrentIndex(max(0, idx_m))
        r_q.addWidget(self.lbl_dl_variant)
        r_q.addWidget(self.combo_variant, 1)
        r_q.addWidget(self.lbl_dl_quant)
        r_q.addWidget(self.combo_quant, 1)
        r_q.addWidget(self.lbl_dl_mirror)
        r_q.addWidget(self.combo_mirror)
        dpl.addLayout(r_q)

        r_att = QHBoxLayout()
        r_att.setSpacing(10)
        self.lbl_mtp_bundle = QLabel()
        self.lbl_mtp_bundle.setObjectName("accentLabel")
        self.combo_mtp = QComboBox()
        self.combo_mtp.setMinimumWidth(155)
        self.combo_mtp.currentIndexChanged.connect(self._update_total_size_preview)
        self.lbl_mmproj_bundle = QLabel()
        self.lbl_mmproj_bundle.setObjectName("accentLabel")
        self.combo_mmproj = QComboBox()
        self.combo_mmproj.setMinimumWidth(155)
        self.combo_mmproj.currentIndexChanged.connect(self._update_total_size_preview)
        r_att.addWidget(self.lbl_mtp_bundle)
        r_att.addWidget(self.combo_mtp)
        r_att.addWidget(self.lbl_mmproj_bundle)
        r_att.addWidget(self.combo_mmproj)
        r_att.addStretch(1)
        dpl.addLayout(r_att)

        r_tot = QHBoxLayout()
        r_tot.setSpacing(10)
        self.lbl_dl_total = QLabel()
        self.lbl_dl_total.setProperty("pill", "info")
        self.chk_start_now = QCheckBox()
        self.chk_start_now.setChecked(True)
        r_tot.addWidget(self.lbl_dl_total)
        r_tot.addStretch(1)
        r_tot.addWidget(self.chk_start_now)
        dpl.addLayout(r_tot)

        dll.addWidget(self.dl_panel)
        l2.addWidget(self.box_dl)

        # Option 2 (SECONDARY): Attach External Model Folder + Structure Guide
        self.box_ext = QFrame()
        self.box_ext.setProperty("subcard", "true")
        exl = QVBoxLayout(self.box_ext)
        exl.setContentsMargins(14, 10, 14, 10)
        exl.setSpacing(7)
        self.radio_external = QRadioButton()
        self.model_group.addButton(self.radio_external, 1)
        self.radio_external.toggled.connect(self._update_model_mode_ui)
        exl.addWidget(self.radio_external)

        ext_split = QHBoxLayout()
        ext_split.setSpacing(10)
        ext_left = QVBoxLayout()
        ext_left.setSpacing(6)
        self.roots_list = QListWidget()
        self.roots_list.setFixedHeight(104)
        for r in self.selected_model_roots:
            self.roots_list.addItem(r)
        ext_left.addWidget(self.roots_list)
        roots_btns = QHBoxLayout()
        self.btn_add_root = QPushButton()
        self.btn_add_root.setProperty("variant", "secondary")
        self.btn_add_root.clicked.connect(self._add_model_root)
        self.btn_remove_root = QPushButton()
        self.btn_remove_root.clicked.connect(self._remove_model_root)
        roots_btns.addWidget(self.btn_add_root)
        roots_btns.addWidget(self.btn_remove_root)
        roots_btns.addStretch(1)
        ext_left.addLayout(roots_btns)

        self.ext_guide = ExternalStructureGuide(self._i18n, compact=True)
        ext_split.addLayout(ext_left, 2)
        ext_split.addWidget(self.ext_guide, 3)
        exl.addLayout(ext_split)
        l2.addWidget(self.box_ext)
        l2.addStretch(1)
        self.stack.addWidget(p2)

        # ---- Step 3: Language, Theme, Tray ----
        p3 = QWidget()
        l3 = QVBoxLayout(p3)
        l3.setSpacing(14)
        self.s3_title = QLabel()
        self.s3_title.setObjectName("cardTitle")
        self.s3_desc = QLabel()
        self.s3_desc.setObjectName("mutedLabel")
        self.s3_desc.setWordWrap(True)
        l3.addWidget(self.s3_title)
        l3.addWidget(self.s3_desc)

        form_row1 = QHBoxLayout()
        self.lbl_lang = QLabel()
        self.combo_lang = QComboBox()
        self.combo_lang.addItem("中文", "zh")
        self.combo_lang.addItem("English", "en")
        self.combo_lang.setCurrentIndex(1 if self.selected_language == "en" else 0)
        self.combo_lang.currentIndexChanged.connect(self._on_pref_changed)
        form_row1.addWidget(self.lbl_lang, 1)
        form_row1.addWidget(self.combo_lang, 1)
        l3.addLayout(form_row1)

        form_row2 = QHBoxLayout()
        self.lbl_theme = QLabel()
        self.combo_theme = QComboBox()
        self.combo_theme.addItem("Dark", "dark")
        self.combo_theme.addItem("Light", "light")
        self.combo_theme.setCurrentIndex(1 if self.selected_theme == "light" else 0)
        self.combo_theme.currentIndexChanged.connect(self._on_pref_changed)
        form_row2.addWidget(self.lbl_theme, 1)
        form_row2.addWidget(self.combo_theme, 1)
        l3.addLayout(form_row2)

        self.chk_tray = QCheckBox()
        self.chk_tray.setChecked(self.selected_minimize_to_tray)
        self.chk_tray.toggled.connect(self._on_pref_changed)
        l3.addWidget(self.chk_tray)
        l3.addStretch(1)
        self.stack.addWidget(p3)

        # Footer navigation
        nav = QHBoxLayout()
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
        root.addLayout(nav)

    def _populate_families(self) -> None:
        self.combo_family.blockSignals(True)
        self.combo_family.clear()
        for fam in self._families:
            self.combo_family.addItem(f"{fam.name} ({'MoE' if fam.is_moe else 'Dense'})", fam.id)
        self.combo_family.setCurrentIndex(0)
        self.combo_family.blockSignals(False)
        self.set_edition_kind(self._edition_kind)

    def _current_family(self) -> ModelFamily | None:
        fid = str(self.combo_family.currentData() or "")
        for fam in self._families:
            if fam.id == fid:
                return fam
        return self._families[0] if self._families else None

    def set_edition_kind(self, kind: Literal["official", "uncensored"]) -> None:
        self._edition_kind = "uncensored" if kind == "uncensored" else "official"
        self.btn_ed_official.setProperty("active", "true" if self._edition_kind == "official" else "false")
        self.btn_ed_uncensored.setProperty("active", "true" if self._edition_kind == "uncensored" else "false")
        _repolish(self.btn_ed_official)
        _repolish(self.btn_ed_uncensored)
        self._populate_variants()

    def _on_family_changed(self) -> None:
        self._populate_variants()

    def _populate_variants(self) -> None:
        fam = self._current_family()
        if fam is None:
            return
        editions = fam.editions_of_kind(self._edition_kind) or fam.editions
        is_zh = self._i18n.language == "zh"
        self.combo_variant.blockSignals(True)
        self.combo_variant.clear()
        for ed in editions:
            self.combo_variant.addItem(ed.label_zh if is_zh else ed.label_en, ed.id)
        self.combo_variant.setCurrentIndex(0)
        self.combo_variant.blockSignals(False)
        self.combo_variant.setEnabled(len(editions) > 1)
        self._on_variant_changed()

    def _on_variant_changed(self) -> None:
        fam = self._current_family()
        if fam is None:
            return
        ed_id = str(self.combo_variant.currentData() or "")
        ed = next((e for e in fam.editions if e.id == ed_id), fam.editions[0] if fam.editions else None)
        self._current_edition = ed
        self.combo_quant.clear()
        if ed is None:
            return
        rec_idx = 0
        for idx, q in enumerate(ed.quants):
            if q.recommended:
                rec_idx = idx
            self.combo_quant.addItem(f"{q.quant} ({_fmt_gib(q.total_bytes)})", q)
        self.combo_quant.setCurrentIndex(rec_idx)

        t = self._i18n.tr
        mtps = ed.mtp_attachments()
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

        self.combo_mmproj.blockSignals(True)
        self.combo_mmproj.clear()
        for a in mms:
            self.combo_mmproj.addItem(a.label, a)
        if mms:
            self.combo_mmproj.setCurrentIndex(0)
        self.combo_mmproj.blockSignals(False)

        self.lbl_mmproj_bundle.setVisible(bool(mms))
        self.combo_mmproj.setVisible(len(mms) > 1)

        self._refresh_attachment_labels()
        self._update_total_size_preview()

    def _refresh_attachment_labels(self) -> None:
        ed = self._current_edition
        if ed is None:
            self.lbl_mtp_bundle.setVisible(False)
            self.lbl_mmproj_bundle.setVisible(False)
            return
        t = self._i18n.tr
        mtps = ed.mtp_attachments()
        mms = ed.mmproj_attachments()
        self.lbl_mtp_bundle.setVisible(bool(mtps))
        if len(mtps) == 1:
            self.lbl_mtp_bundle.setText(t("models.dl.attach.mtp_required", label=mtps[0].label))
        elif len(mtps) > 1:
            self.lbl_mtp_bundle.setText(t("models.dl.attach.mtp_pick"))
        self.lbl_mmproj_bundle.setVisible(bool(mms))
        if len(mms) == 1:
            self.lbl_mmproj_bundle.setText(t("models.dl.attach.mmproj_required", label=mms[0].label))
        elif len(mms) > 1:
            self.lbl_mmproj_bundle.setText(t("models.dl.attach.mmproj_pick"))

    def _selected_attachments(self) -> list[AttachmentItem]:
        ed = self._current_edition
        if ed is None:
            return []
        mtp_data = self.combo_mtp.currentData() if self.combo_mtp.count() > 0 else None
        mm_data = self.combo_mmproj.currentData() if self.combo_mmproj.count() > 0 else None
        return ed.bundled_attachments(
            mtp_filename=mtp_data.file.filename if isinstance(mtp_data, AttachmentItem) else None,
            mmproj_filename=mm_data.file.filename if isinstance(mm_data, AttachmentItem) else None,
        )

    def _update_total_size_preview(self) -> None:
        q = self.combo_quant.currentData()
        if not isinstance(q, QuantVariant):
            self.lbl_dl_total.setVisible(False)
            return
        total = int(q.total_bytes) + sum(int(a.file.size_bytes) for a in self._selected_attachments())
        self.lbl_dl_total.setVisible(True)
        self.lbl_dl_total.setText(self._i18n.tr("models.dl.total_size", size=_fmt_gib(total)))

    def apply_gpu_recommendation(self, rec: ArchRecommendation, *, preselect: bool = True) -> None:
        self._gpu_recommendation = rec
        if preselect and rec.recommended_arches:
            wanted = set(rec.recommended_arches)
            for arch, chk in self.arch_checks.items():
                chk.setChecked(arch in wanted)
            # Preserve any detected arch outside SUPPORTED_GPU_ARCHS (e.g. gfx1150)
            self._extra_detected_arches = [a for a in rec.recommended_arches if a not in self.arch_checks]
            self.selected_gpu_archs = list(rec.recommended_arches)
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
        if not rec.detected_gpus or (rec.unmapped_gpus and len(rec.unmapped_gpus) == len(rec.detected_gpus)):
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

    def _apply_tc_summary(self) -> None:
        t = self._i18n.tr
        state, ok_n, total_n, missing_n = self._tc_summary_state
        if state == "checking":
            self.lbl_tc_status.setObjectName("mutedLabel")
            self.lbl_tc_status.setText(t("wizard.step1.tc_checking"))
        elif state == "ready":
            self.lbl_tc_status.setObjectName("okLabel")
            self.lbl_tc_status.setText(t("wizard.step1.tc_ready", ok=ok_n, total=total_n))
        else:
            self.lbl_tc_status.setObjectName("warningLabel")
            self.lbl_tc_status.setText(t("wizard.step1.tc_missing", ok=ok_n, total=total_n, missing=missing_n))
        _repolish(self.lbl_tc_status)

    def _apply_texts(self) -> None:
        t = self._i18n.tr
        self.setWindowTitle(t("wizard.title"))
        self.lbl_title.setText(t("wizard.title"))
        self.lbl_subtitle.setText(t("wizard.subtitle"))

        self.step_pills[0].setText(t("wizard.pill.step1"))
        self.step_pills[1].setText(t("wizard.pill.step2"))
        self.step_pills[2].setText(t("wizard.pill.step3"))

        self.s1_title.setText(t("wizard.step1.title"))
        self.s1_desc.setText(t("wizard.step1.desc"))
        self.radio_self_build.setText(t("wizard.step1.radio_build"))
        self.lbl_gpu_detect_title.setText(t("gpu.detect.title"))
        self._render_gpu_recommendation()
        self.lbl_s1_arch.setText(t("wizard.step1.arch_label"))
        self.lbl_build_hint.setText(t("wizard.step1.build_hint"))
        self.radio_import.setText(t("wizard.step1.radio_import"))
        self.bin_edit.setPlaceholderText(t("wizard.step1.bin_ph"))
        self.btn_browse_bin.setText(t("common.browse"))
        self._apply_tc_summary()

        self.s2_title.setText(t("wizard.step2.title"))
        self.s2_desc.setText(t("wizard.step2.desc"))
        self.radio_download.setText(t("wizard.step2.radio_download"))
        self.lbl_dl_family.setText(t("models.dl.family"))
        self.btn_ed_official.setText(t("models.dl.edition.official"))
        self.btn_ed_uncensored.setText(t("models.dl.edition.uncensored"))
        self.lbl_dl_variant.setText(t("models.dl.variant"))
        self.lbl_dl_quant.setText(t("models.dl.quant_label"))
        self.lbl_dl_mirror.setText(t("models.dl.mirror"))
        self._refresh_attachment_labels()
        self._update_total_size_preview()
        self.chk_start_now.setText(t("wizard.step2.start_after_finish"))
        self.radio_external.setText(t("wizard.step2.radio_external"))
        self.btn_add_root.setText(t("models.add_root"))
        self.btn_remove_root.setText(t("models.remove_root"))

        self.s3_title.setText(t("wizard.step3.title"))
        self.s3_desc.setText(t("wizard.step3.desc"))
        self.lbl_lang.setText(t("settings.language"))
        self.lbl_theme.setText(t("settings.theme"))
        self.chk_tray.setText(t("settings.tray.minimize"))

        self.btn_cancel.setText(t("common.cancel"))
        self.btn_back.setText(t("wizard.back"))
        self.btn_next.setText(t("wizard.finish") if self._step == 2 else t("wizard.next"))

    def _update_step_ui(self) -> None:
        self.stack.setCurrentIndex(self._step)
        for idx, pill in enumerate(self.step_pills):
            state = "accent" if idx == self._step else ("ok" if idx < self._step else "true")
            pill.setProperty("pill", state)
            _repolish(pill)
        self.btn_back.setEnabled(self._step > 0)
        self.btn_next.setText(self._i18n.tr("wizard.finish" if self._step == 2 else "wizard.next"))

    def _update_engine_mode_ui(self) -> None:
        is_build = self.radio_self_build.isChecked()
        self.selected_engine_mode = "self_build" if is_build else "import"
        for chk in self.arch_checks.values():
            chk.setEnabled(is_build)
        self.import_panel.setEnabled(not is_build)
        self.import_panel.setVisible(not is_build)
        self.box_self_build.setProperty("banner", "true" if is_build else "false")
        self.box_self_build.setProperty("subcard", "false" if is_build else "true")
        self.box_import.setProperty("banner", "true" if not is_build else "false")
        self.box_import.setProperty("subcard", "false" if not is_build else "true")
        _repolish(self.box_self_build)
        _repolish(self.box_import)

    def _update_model_mode_ui(self) -> None:
        is_dl = self.radio_download.isChecked()
        self.selected_model_mode = "download" if is_dl else "external"
        self.dl_panel.setEnabled(is_dl)
        self.roots_list.setEnabled(not is_dl)
        self.btn_add_root.setEnabled(not is_dl)
        self.btn_remove_root.setEnabled(not is_dl)
        self.box_dl.setProperty("banner", "true" if is_dl else "false")
        self.box_dl.setProperty("subcard", "false" if is_dl else "true")
        self.box_ext.setProperty("banner", "true" if not is_dl else "false")
        self.box_ext.setProperty("subcard", "false" if not is_dl else "true")
        _repolish(self.box_dl)
        _repolish(self.box_ext)

    def _run_gpu_detect_async(self) -> None:
        task = GenericAsyncTask(lambda: recommend_build_targets(detect_amd_gpus()), parent=self)
        self._bg_tasks.append(task)

        def _done(rec: object) -> None:
            if isinstance(rec, ArchRecommendation):
                self.apply_gpu_recommendation(rec, preselect=True)

        def _cleanup() -> None:
            if task in self._bg_tasks:
                self._bg_tasks.remove(task)

        task.succeeded.connect(_done)
        task.finished.connect(_cleanup)
        task.finished.connect(task.deleteLater)
        task.start()

    def _run_toolchain_probe_async(self) -> None:
        task = GenericAsyncTask(detect_toolchain, parent=self)
        self._bg_tasks.append(task)

        def _done(report: object) -> None:
            items = getattr(report, "items", [])
            ok_n = sum(1 for i in items if i.status == "ok")
            missing_n = sum(1 for i in items if i.status == "missing")
            ready = bool(getattr(report, "ready", False))
            self._tc_summary_state = ("ready" if ready else "missing", ok_n, len(items), missing_n)
            self._apply_tc_summary()

        def _cleanup() -> None:
            if task in self._bg_tasks:
                self._bg_tasks.remove(task)

        task.succeeded.connect(_done)
        task.finished.connect(_cleanup)
        task.finished.connect(task.deleteLater)
        task.start()

    def _browse_bin(self) -> None:
        path = QFileDialog.getExistingDirectory(self, self._i18n.tr("builder.snap.import"))
        if path:
            self.radio_import.setChecked(True)
            self.bin_edit.setText(path)

    def _validate_bin_live(self, text: str) -> None:
        self._val_seq += 1
        val = text.strip()
        if not val:
            self._val_timer.stop()
            self.bin_status.setObjectName("mutedLabel")
            self.bin_status.setText("")
            return
        self._val_timer.start()

    def _run_bin_validation_async(self) -> None:
        seq = self._val_seq
        val = self.bin_edit.text().strip()
        if not val:
            return
        p = Path(val)

        def _check():
            if not p.is_dir():
                return ("missing", None)
            return ("report", validate_bin_dir(p, compute_hashes=False))

        task = GenericAsyncTask(_check, parent=self)
        self._bg_tasks.append(task)

        def _done(res: object) -> None:
            if seq != self._val_seq:
                return
            kind, report = res  # type: ignore[misc]
            if kind == "missing":
                self.bin_status.setObjectName("errorLabel")
                self.bin_status.setText(f"Directory does not exist: {val}")
            elif report.ok:
                self.bin_status.setObjectName("okLabel")
                self.bin_status.setText(
                    f"OK — llama-server.exe & ROCm runtime verified ({sum(report.library_file_counts.values())} library files)."
                )
            else:
                missing = report.missing_binaries + report.missing_rocm_dlls + report.missing_library_dirs
                self.bin_status.setObjectName("warningLabel")
                self.bin_status.setText(f"Incomplete bin/: missing {', '.join(missing[:6])}")
            _repolish(self.bin_status)

        def _cleanup() -> None:
            if task in self._bg_tasks:
                self._bg_tasks.remove(task)

        task.succeeded.connect(_done)
        task.finished.connect(_cleanup)
        task.finished.connect(task.deleteLater)
        task.start()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._val_timer.stop()
        for t in list(self._bg_tasks):
            try:
                t.succeeded.disconnect()
                t.blockSignals(True)
            except Exception:
                pass
            if t.isRunning():
                t.wait(1500)
        self._bg_tasks.clear()
        super().closeEvent(event)

    def _add_model_root(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, self._i18n.tr("models.add_root"))
        if not folder:
            return
        existing = [self.roots_list.item(i).text() for i in range(self.roots_list.count())]
        if folder not in existing:
            self.roots_list.addItem(folder)

    def _remove_model_root(self) -> None:
        row = self.roots_list.currentRow()
        if row >= 0:
            self.roots_list.takeItem(row)

    def _on_pref_changed(self) -> None:
        self.selected_language = str(self.combo_lang.currentData() or "zh")
        self.selected_theme = str(self.combo_theme.currentData() or "dark")
        self.selected_minimize_to_tray = bool(self.chk_tray.isChecked())

    def _collect_download_spec(self) -> dict[str, Any] | None:
        if not self.radio_download.isChecked() or not self.chk_start_now.isChecked():
            return None
        ed = self._current_edition
        q = self.combo_quant.currentData()
        if ed is None or not isinstance(q, QuantVariant):
            return None
        chosen_att = self._selected_attachments()
        mirror = str(self.combo_mirror.currentData() or DEFAULT_HF_MIRROR)
        return build_download_spec(ed, q, chosen_att, mirror)

    def _prev_step(self) -> None:
        if self._step > 0:
            self._step -= 1
            self._update_step_ui()

    def _next_step(self) -> None:
        if self._step < 2:
            self._step += 1
            self._update_step_ui()
            return
        self.selected_engine_mode = "self_build" if self.radio_self_build.isChecked() else "import"
        archs = [a for a, chk in self.arch_checks.items() if chk.isChecked()]
        for extra in self._extra_detected_arches:
            if extra not in archs:
                archs.append(extra)
        self.selected_gpu_archs = archs or ["gfx1201"]
        self.selected_bin_dir = "" if self.selected_engine_mode == "self_build" else self.bin_edit.text().strip()
        self.selected_model_mode = "download" if self.radio_download.isChecked() else "external"
        self.selected_mirror = str(self.combo_mirror.currentData() or DEFAULT_HF_MIRROR)
        self.selected_download_spec = self._collect_download_spec()
        self.selected_model_roots = [
            self.roots_list.item(i).text() for i in range(self.roots_list.count())
        ]
        self._on_pref_changed()
        self.accept()
