"""3-step First-Run Setup Wizard: Language & Theme -> Prepare Engine -> Prepare Models."""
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
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..builder.toolchain import ToolchainReport, detect_toolchain
from ..builder.toolchain_installer import InstallPlan, plan_toolchain_install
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
from ..models.downloader import query_free_disk_bytes, required_download_bytes
from .i18n import I18n
from .icon import create_app_icon
from .theme import apply_win11_titlebar_theme
from .view_builder import format_gpu_summary, format_missing_toolchain_items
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
    """3-step setup dialog: Language/Theme -> Engine Auto-Build -> Models & Disk Check."""

    def __init__(
        self,
        i18n: I18n,
        *,
        initial_model_roots: list[str] | None = None,
        initial_language: str = "zh",
        initial_theme: str = "dark",
        initial_minimize_to_tray: bool = True,
        initial_mirror: str = DEFAULT_HF_MIRROR,
        existing_model_count: int = 0,
        models_dir: Path | None = None,
        data_dir: Path | None = None,
        probe_toolchain: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self.selected_language: str = "en" if initial_language == "en" else "zh"
        self.selected_theme: str = "light" if initial_theme == "light" else "dark"
        self.selected_minimize_to_tray: bool = bool(initial_minimize_to_tray)

        # Private I18n instance so switching language in Step 1 updates the wizard
        # immediately without mutating the main window's I18n if the user cancels.
        self._local_i18n = I18n(self.selected_language, parent=self)
        self._i18n.language_changed.connect(self._on_external_language_changed)

        self._step = 0
        self._families: list[ModelFamily] = list_catalog_families()
        self._edition_kind: Literal["official", "uncensored"] = "official"
        self._current_edition: ModelEdition | None = None
        self._probe_toolchain = probe_toolchain
        self._existing_model_count = max(0, int(existing_model_count))
        self._models_dir: Path | None = Path(models_dir) if models_dir is not None else None
        self._data_dir: Path | None = (
            Path(data_dir)
            if data_dir is not None
            else (self._models_dir.parent if self._models_dir is not None else None)
        )
        self._free_disk_bytes: int | None = None
        self._disk_probe_state: Literal["pending", "known", "unavailable"] = (
            "pending" if self._models_dir is not None else "unavailable"
        )
        self._last_total_bytes: int = 0

        # Exported selections
        self.selected_engine_mode: Literal["self_build", "import"] = "self_build"
        self.selected_gpu_archs: list[str] = ["gfx1201"]
        self.selected_auto_start_build: bool = True
        self.selected_bin_dir: str = ""
        self.selected_model_mode: Literal["download", "external"] = "download"
        self.selected_download_spec: dict[str, Any] | None = None
        self.selected_mirror: str = initial_mirror if initial_mirror in (DEFAULT_HF_MIRROR, HF_MIRROR_CN) else DEFAULT_HF_MIRROR
        self.selected_model_roots: list[str] = list(initial_model_roots or [])

        self._val_seq = 0
        self._bg_tasks: list[GenericAsyncTask] = []
        self._tc_report: ToolchainReport | None = None
        self._tc_probed = False
        self._install_plan: InstallPlan | None = None
        self._user_toggled_start_now = False
        self._user_toggled_auto_build = False
        self._gpu_recommendation: ArchRecommendation | None = None
        self._val_timer = QTimer(self)
        self._val_timer.setSingleShot(True)
        self._val_timer.setInterval(250)
        self._val_timer.timeout.connect(self._run_bin_validation_async)

        self.setObjectName("setupWizardDialog")
        self.setWindowIcon(create_app_icon("idle"))
        self.resize(840, 620)
        self.setMinimumSize(780, 560)
        self.setModal(True)

        self._build_ui()
        self._populate_families()
        self._apply_texts()
        self._update_engine_mode_ui()
        self._update_model_mode_ui()
        self._update_step_ui()
        apply_win11_titlebar_theme(self, dark=(self.selected_theme != "light"))

        if self._models_dir is not None:
            QTimer.singleShot(60, self._run_disk_space_probe_async)
        if self._probe_toolchain:
            QTimer.singleShot(80, self._run_toolchain_probe_async)
            QTimer.singleShot(100, self._run_gpu_detect_async)

    def _on_external_language_changed(self, lang: str) -> None:
        self._local_i18n.set_language(lang)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Elevated modal header banner
        self.header_frame = QFrame()
        self.header_frame.setObjectName("wizardHeader")
        hdr = QHBoxLayout(self.header_frame)
        hdr.setContentsMargins(24, 16, 24, 16)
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
        self.lbl_modal_badge = QLabel()
        self.lbl_modal_badge.setProperty("pill", "accent")
        hdr.addWidget(self.lbl_modal_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addWidget(self.header_frame)

        # Main dialog content wrapper
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(24, 14, 24, 14)
        root.setSpacing(10)
        outer.addWidget(content, 1)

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
        body_lay.setContentsMargins(18, 14, 18, 14)
        self.stack = QStackedWidget()
        body_lay.addWidget(self.stack)
        root.addWidget(self.body_card, 1)

        # ---- Stack Index 0 (Step 1 of 3): Language, Theme, Tray ----
        p_prefs = QWidget()
        l3 = QVBoxLayout(p_prefs)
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
        self.combo_theme.addItem("深色", "dark")
        self.combo_theme.addItem("浅色", "light")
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
        self.stack.addWidget(p_prefs)

        # ---- Stack Index 1 (Step 2 of 3): Engine Setup (Zero-Jargon One-Click Auto-Build) ----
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

        # Primary default hero option: One-Click Auto-Build
        self.box_self_build = QFrame()
        self.box_self_build.setProperty("banner", "true")
        sbl = QVBoxLayout(self.box_self_build)
        sbl.setContentsMargins(16, 14, 16, 14)
        sbl.setSpacing(10)

        self.radio_self_build = QRadioButton()
        self.radio_self_build.setChecked(True)
        self.engine_group.addButton(self.radio_self_build, 0)
        self.radio_self_build.toggled.connect(self._update_engine_mode_ui)
        sbl.addWidget(self.radio_self_build)

        # Clean 2-row plain-language status card
        self.card_auto_status = QFrame()
        self.card_auto_status.setProperty("subcard", "true")
        asl = QVBoxLayout(self.card_auto_status)
        asl.setContentsMargins(14, 10, 14, 10)
        asl.setSpacing(8)

        gpu_row = QHBoxLayout()
        gpu_row.setSpacing(10)
        self.lbl_gpu_key = QLabel()
        self.lbl_gpu_key.setObjectName("accentLabel")
        self.lbl_gpu_key.setMinimumWidth(78)
        self.lbl_gpu_summary = QLabel()
        self.lbl_gpu_summary.setWordWrap(True)
        gpu_row.addWidget(self.lbl_gpu_key)
        gpu_row.addWidget(self.lbl_gpu_summary, 1)
        asl.addLayout(gpu_row)

        env_row = QHBoxLayout()
        env_row.setSpacing(10)
        self.lbl_env_key = QLabel()
        self.lbl_env_key.setObjectName("accentLabel")
        self.lbl_env_key.setMinimumWidth(78)
        self.lbl_tc_status = QLabel()
        self.lbl_tc_status.setWordWrap(True)
        env_row.addWidget(self.lbl_env_key)
        env_row.addWidget(self.lbl_tc_status, 1)
        asl.addLayout(env_row)

        sbl.addWidget(self.card_auto_status)

        self.chk_auto_start_build = QCheckBox()
        self.chk_auto_start_build.setChecked(True)
        self.chk_auto_start_build.clicked.connect(lambda _: setattr(self, "_user_toggled_auto_build", True))
        self.chk_auto_start_build.toggled.connect(self._on_auto_build_toggled)
        sbl.addWidget(self.chk_auto_start_build)

        self.lbl_auto_build_hint = QLabel()
        self.lbl_auto_build_hint.setObjectName("mutedLabel")
        self.lbl_auto_build_hint.setWordWrap(True)
        sbl.addWidget(self.lbl_auto_build_hint)
        l1.addWidget(self.box_self_build)

        # Quiet secondary toggle at bottom: hidden unless user clicks it
        imp_toggle_row = QHBoxLayout()
        self.btn_toggle_import = QPushButton()
        self.btn_toggle_import.setProperty("variant", "secondary")
        self.btn_toggle_import.setCheckable(True)
        self.btn_toggle_import.setChecked(False)
        self.btn_toggle_import.toggled.connect(self._on_toggle_import_panel)
        imp_toggle_row.addWidget(self.btn_toggle_import)
        imp_toggle_row.addStretch(1)
        l1.addLayout(imp_toggle_row)

        # Collapsible optional local import box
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
        self.box_import.setVisible(False)
        l1.addWidget(self.box_import)

        l1.addStretch(1)
        self.stack.addWidget(p1)

        # ---- Stack Index 2 (Step 3 of 3): Model Setup + Disk Check + Finish Summary ----
        p2_scroll = QScrollArea()
        p2_scroll.setWidgetResizable(True)
        p2_scroll.setFrameShape(QFrame.Shape.NoFrame)
        p2 = QWidget()
        l2 = QVBoxLayout(p2)
        l2.setContentsMargins(0, 0, 4, 0)
        l2.setSpacing(10)
        p2_scroll.setWidget(p2)

        self.s2_title = QLabel()
        self.s2_title.setObjectName("cardTitle")
        self.s2_desc = QLabel()
        self.s2_desc.setObjectName("mutedLabel")
        self.s2_desc.setWordWrap(True)
        l2.addWidget(self.s2_title)
        l2.addWidget(self.s2_desc)

        # Green banner shown automatically when existing local models are detected
        self.banner_existing_models = QFrame()
        self.banner_existing_models.setProperty("banner", "true")
        bem_lay = QHBoxLayout(self.banner_existing_models)
        bem_lay.setContentsMargins(14, 10, 14, 10)
        self.lbl_existing_models = QLabel()
        self.lbl_existing_models.setObjectName("okLabel")
        self.lbl_existing_models.setWordWrap(True)
        bem_lay.addWidget(self.lbl_existing_models, 1)
        self.banner_existing_models.setVisible(self._existing_model_count > 0)
        l2.addWidget(self.banner_existing_models)

        # Collapsible toggle shown ONLY when models already exist so download UI stays hidden
        self.btn_toggle_step2_more = QPushButton()
        self.btn_toggle_step2_more.setProperty("variant", "ghost")
        self.btn_toggle_step2_more.setCheckable(True)
        self.btn_toggle_step2_more.setChecked(False)
        self.btn_toggle_step2_more.toggled.connect(self._sync_step2_existing_ui)
        l2.addWidget(self.btn_toggle_step2_more, 0, Qt.AlignmentFlag.AlignLeft)

        self.step2_actions_container = QWidget()
        s2_act_lay = QVBoxLayout(self.step2_actions_container)
        s2_act_lay.setContentsMargins(0, 0, 0, 0)
        s2_act_lay.setSpacing(8)

        self.model_group = QButtonGroup(self)

        # Option 1: Download a Model
        self.box_dl = QFrame()
        self.box_dl.setProperty("banner", "true")
        dll = QVBoxLayout(self.box_dl)
        dll.setContentsMargins(14, 10, 14, 10)
        dll.setSpacing(8)
        self.radio_download = QRadioButton()
        self.radio_download.setChecked(True)
        self.model_group.addButton(self.radio_download, 0)
        self.radio_download.toggled.connect(self._update_model_mode_ui)
        dll.addWidget(self.radio_download)

        self.dl_panel = QWidget()
        dpl = QVBoxLayout(self.dl_panel)
        dpl.setContentsMargins(0, 0, 0, 0)
        dpl.setSpacing(8)

        # Row 1: Family + Short Edition Buttons (Official / Uncensored)
        r_fam = QHBoxLayout()
        r_fam.setSpacing(8)
        self.lbl_dl_family = QLabel()
        self.combo_family = QComboBox()
        self.combo_family.setMinimumWidth(200)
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

        # Row 2: Specific Repo (full row so it never clips)
        r_var = QHBoxLayout()
        r_var.setSpacing(8)
        self.lbl_dl_variant = QLabel()
        self.combo_variant = QComboBox()
        self.combo_variant.currentIndexChanged.connect(self._on_variant_changed)
        r_var.addWidget(self.lbl_dl_variant)
        r_var.addWidget(self.combo_variant, 1)
        dpl.addLayout(r_var)

        # Row 3: Quant + Mirror
        r_q = QHBoxLayout()
        r_q.setSpacing(8)
        self.lbl_dl_quant = QLabel()
        self.combo_quant = QComboBox()
        self.combo_quant.currentIndexChanged.connect(self._update_total_size_preview)
        self.lbl_dl_mirror = QLabel()
        self.combo_mirror = QComboBox()
        self.combo_mirror.addItem("hf-mirror.com", HF_MIRROR_CN)
        self.combo_mirror.addItem("huggingface.co", DEFAULT_HF_MIRROR)
        idx_m = self.combo_mirror.findData(self.selected_mirror)
        self.combo_mirror.setCurrentIndex(max(0, idx_m))
        r_q.addWidget(self.lbl_dl_quant)
        r_q.addWidget(self.combo_quant, 1)
        r_q.addWidget(self.lbl_dl_mirror)
        r_q.addWidget(self.combo_mirror)
        dpl.addLayout(r_q)

        # Row 4: Mandatory attachments (MTP / DFlash2 / mmproj)
        r_att = QHBoxLayout()
        r_att.setSpacing(10)
        self.lbl_mtp_bundle = QLabel()
        self.lbl_mtp_bundle.setObjectName("accentLabel")
        self.combo_mtp = QComboBox()
        self.combo_mtp.setMinimumWidth(155)
        self.combo_mtp.currentIndexChanged.connect(self._update_total_size_preview)
        self.lbl_dflash2_bundle = QLabel()
        self.lbl_dflash2_bundle.setObjectName("accentLabel")
        self.lbl_dflash2_bundle.setVisible(False)
        self.combo_dflash2 = QComboBox()
        self.combo_dflash2.setVisible(False)
        self.combo_dflash2.setMinimumWidth(165)
        self.combo_dflash2.currentIndexChanged.connect(self._update_total_size_preview)
        self.lbl_mmproj_bundle = QLabel()
        self.lbl_mmproj_bundle.setObjectName("accentLabel")
        self.combo_mmproj = QComboBox()
        self.combo_mmproj.setMinimumWidth(155)
        self.combo_mmproj.currentIndexChanged.connect(self._update_total_size_preview)
        r_att.addWidget(self.lbl_mtp_bundle)
        r_att.addWidget(self.combo_mtp)
        r_att.addWidget(self.lbl_dflash2_bundle)
        r_att.addWidget(self.combo_dflash2)
        r_att.addWidget(self.lbl_mmproj_bundle)
        r_att.addWidget(self.combo_mmproj)
        r_att.addStretch(1)
        dpl.addLayout(r_att)

        # Row 5: Total download + Free disk space + Start now checkbox
        r_tot = QHBoxLayout()
        r_tot.setSpacing(10)
        self.lbl_dl_total = QLabel()
        self.lbl_dl_total.setProperty("pill", "info")
        self.lbl_disk_free = QLabel()
        self.lbl_disk_free.setObjectName("mutedLabel")
        self.lbl_disk_free.setVisible(False)
        self.chk_start_now = QCheckBox()
        self.chk_start_now.setChecked(self._existing_model_count == 0)
        self.chk_start_now.clicked.connect(lambda _: setattr(self, "_user_toggled_start_now", True))
        self.chk_start_now.toggled.connect(self._on_start_now_toggled)
        r_tot.addWidget(self.lbl_dl_total)
        r_tot.addWidget(self.lbl_disk_free)
        r_tot.addStretch(1)
        r_tot.addWidget(self.chk_start_now)
        dpl.addLayout(r_tot)

        # Row 6: Insufficient disk space warning
        self.lbl_disk_warn = QLabel()
        self.lbl_disk_warn.setObjectName("errorLabel")
        self.lbl_disk_warn.setWordWrap(True)
        self.lbl_disk_warn.setVisible(False)
        dpl.addWidget(self.lbl_disk_warn)

        dll.addWidget(self.dl_panel)
        s2_act_lay.addWidget(self.box_dl)

        # Option 2 (Secondary): Attach External Model Folder (collapsed by default unless initial_model_roots)
        self.box_ext = QFrame()
        self.box_ext.setProperty("subcard", "true")
        exl = QVBoxLayout(self.box_ext)
        exl.setContentsMargins(14, 10, 14, 10)
        exl.setSpacing(6)
        self.radio_external = QRadioButton()
        self.model_group.addButton(self.radio_external, 1)
        self.radio_external.toggled.connect(self._update_model_mode_ui)
        exl.addWidget(self.radio_external)

        self.ext_body = QWidget()
        ext_body_lay = QVBoxLayout(self.ext_body)
        ext_body_lay.setContentsMargins(0, 4, 0, 0)
        ext_body_lay.setSpacing(6)
        self.roots_list = QListWidget()
        self.roots_list.setFixedHeight(78)
        for r in self.selected_model_roots:
            self.roots_list.addItem(r)
        ext_body_lay.addWidget(self.roots_list)
        roots_btns = QHBoxLayout()
        self.btn_add_root = QPushButton()
        self.btn_add_root.setProperty("variant", "secondary")
        self.btn_add_root.clicked.connect(self._add_model_root)
        self.btn_remove_root = QPushButton()
        self.btn_remove_root.clicked.connect(self._remove_model_root)
        self.btn_toggle_ext_guide = QPushButton()
        self.btn_toggle_ext_guide.setProperty("variant", "ghost")
        self.btn_toggle_ext_guide.setCheckable(True)
        self.btn_toggle_ext_guide.setChecked(False)
        self.btn_toggle_ext_guide.toggled.connect(self._on_toggle_ext_guide)
        roots_btns.addWidget(self.btn_add_root)
        roots_btns.addWidget(self.btn_remove_root)
        roots_btns.addStretch(1)
        roots_btns.addWidget(self.btn_toggle_ext_guide)
        ext_body_lay.addLayout(roots_btns)

        self.ext_guide = ExternalStructureGuide(self._local_i18n, compact=True)
        self.ext_guide.setVisible(False)
        ext_body_lay.addWidget(self.ext_guide)
        self.ext_body.setVisible(bool(self.selected_model_roots))
        exl.addWidget(self.ext_body)
        s2_act_lay.addWidget(self.box_ext)

        l2.addWidget(self.step2_actions_container)

        # Live finish summary card ("What happens next:")
        self.summary_card = QFrame()
        self.summary_card.setProperty("subcard", "true")
        sum_lay = QVBoxLayout(self.summary_card)
        sum_lay.setContentsMargins(12, 8, 12, 8)
        sum_lay.setSpacing(4)
        self.lbl_summary_title = QLabel()
        self.lbl_summary_title.setObjectName("cardTitle")
        self.lbl_summary_body = QLabel()
        self.lbl_summary_body.setObjectName("mutedLabel")
        self.lbl_summary_body.setWordWrap(True)
        sum_lay.addWidget(self.lbl_summary_title)
        sum_lay.addWidget(self.lbl_summary_body)
        l2.addWidget(self.summary_card)

        l2.addStretch(1)
        self.stack.addWidget(p2_scroll)

        # Elevated footer navigation bar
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

    def _on_toggle_import_panel(self, checked: bool) -> None:
        self.box_import.setVisible(bool(checked))
        self.btn_toggle_import.setText(
            self._local_i18n.tr("wizard.step1.import_toggle_hide" if checked else "wizard.step1.import_toggle_show")
        )
        if checked:
            self.radio_import.setChecked(True)
        else:
            self.radio_self_build.setChecked(True)
        self._update_engine_mode_ui()

    def _on_toggle_ext_guide(self, checked: bool) -> None:
        self.ext_guide.setVisible(bool(checked))
        self.btn_toggle_ext_guide.setText(
            self._local_i18n.tr("wizard.step2.ext_guide_hide" if checked else "wizard.step2.ext_guide_show")
        )

    def _on_auto_build_toggled(self) -> None:
        self.selected_auto_start_build = bool(
            self.radio_self_build.isChecked()
            and self.chk_auto_start_build.isEnabled()
            and self.chk_auto_start_build.isChecked()
        )
        self._update_finish_summary()

    def _on_start_now_toggled(self) -> None:
        self._update_disk_space_ui()
        self._update_finish_summary()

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

    def _populate_variants(self, *, preserve_selection: bool = False) -> None:
        fam = self._current_family()
        if fam is None:
            return
        prev_ed_id = self._current_edition.id if (preserve_selection and self._current_edition is not None) else ""
        editions = fam.editions_of_kind(self._edition_kind) or fam.editions
        is_zh = self._local_i18n.language == "zh"
        self.combo_variant.blockSignals(True)
        self.combo_variant.clear()
        for ed in editions:
            self.combo_variant.addItem(ed.label_zh if is_zh else ed.label_en, ed.id)
        target_idx = 0
        if prev_ed_id:
            found = self.combo_variant.findData(prev_ed_id)
            if found >= 0:
                target_idx = found
        self.combo_variant.setCurrentIndex(target_idx)
        self.combo_variant.blockSignals(False)
        self.combo_variant.setEnabled(len(editions) > 1)
        if not preserve_selection:
            self._on_variant_changed()

    def _on_variant_changed(self) -> None:
        fam = self._current_family()
        if fam is None:
            return
        ed_id = str(self.combo_variant.currentData() or "")
        ed = next((e for e in fam.editions if e.id == ed_id), fam.editions[0] if fam.editions else None)
        self._current_edition = ed
        self.combo_quant.blockSignals(True)
        self.combo_quant.clear()
        if ed is None:
            self.combo_quant.blockSignals(False)
            return
        rec_idx = 0
        for idx, q in enumerate(ed.quants):
            if q.recommended:
                rec_idx = idx
            self.combo_quant.addItem(f"{q.quant} ({_fmt_gib(q.total_bytes)})", q)
        self.combo_quant.setCurrentIndex(rec_idx)
        self.combo_quant.blockSignals(False)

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
            self.lbl_dflash2_bundle.setVisible(False)
            self.lbl_mmproj_bundle.setVisible(False)
            return
        t = self._local_i18n.tr
        mtps = ed.mtp_attachments()
        dfs = ed.dflash2_attachments()
        mms = ed.mmproj_attachments()
        self.lbl_mtp_bundle.setVisible(bool(mtps))
        if len(mtps) == 1:
            self.lbl_mtp_bundle.setText(t("models.dl.attach.mtp_required", label=mtps[0].label))
        elif len(mtps) > 1:
            self.lbl_mtp_bundle.setText(t("models.dl.attach.mtp_pick"))
        self.lbl_dflash2_bundle.setVisible(bool(dfs))
        if len(dfs) == 1:
            self.lbl_dflash2_bundle.setText(t("models.dl.attach.dflash2_required", label=dfs[0].label))
        elif len(dfs) > 1:
            self.lbl_dflash2_bundle.setText(t("models.dl.attach.dflash2_pick"))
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
        df_data = self.combo_dflash2.currentData() if self.combo_dflash2.count() > 0 else None
        mm_data = self.combo_mmproj.currentData() if self.combo_mmproj.count() > 0 else None
        return ed.bundled_attachments(
            mtp_filename=mtp_data.file.filename if isinstance(mtp_data, AttachmentItem) else None,
            dflash2_filename=df_data.file.filename if isinstance(df_data, AttachmentItem) else None,
            mmproj_filename=mm_data.file.filename if isinstance(mm_data, AttachmentItem) else None,
        )

    def _update_total_size_preview(self) -> None:
        df_it = self.combo_dflash2.currentData() if self.combo_dflash2.count() > 0 else None
        self.combo_dflash2.setToolTip(df_it.file.filename if isinstance(df_it, AttachmentItem) else "")
        mm_it = self.combo_mmproj.currentData() if self.combo_mmproj.count() > 0 else None
        self.combo_mmproj.setToolTip(mm_it.file.filename if isinstance(mm_it, AttachmentItem) else "")
        q = self.combo_quant.currentData()
        if not isinstance(q, QuantVariant):
            self._last_total_bytes = 0
            self.lbl_dl_total.setVisible(False)
            self._update_disk_space_ui()
            self._update_finish_summary()
            return
        total = int(q.total_bytes) + sum(int(a.file.size_bytes) for a in self._selected_attachments())
        self._last_total_bytes = total
        self.lbl_dl_total.setVisible(True)
        self.lbl_dl_total.setText(self._local_i18n.tr("models.dl.total_size", size=_fmt_gib(total)))
        self._update_disk_space_ui()
        self._update_finish_summary()

    def apply_free_disk_bytes(
        self,
        free_bytes: int | None,
        *,
        state: Literal["pending", "known", "unavailable"] | None = None,
    ) -> None:
        """Update free disk space measurement (from async probe or tests)."""
        if state is not None:
            self._disk_probe_state = state
            self._free_disk_bytes = int(free_bytes) if (state == "known" and free_bytes is not None) else None
        elif free_bytes is not None:
            self._free_disk_bytes = int(free_bytes)
            self._disk_probe_state = "known"
        else:
            self._free_disk_bytes = None
            self._disk_probe_state = "unavailable"
        self._update_disk_space_ui()

    def _is_disk_space_insufficient(self) -> bool:
        if self._disk_probe_state != "known" or self._free_disk_bytes is None:
            return False
        needed = required_download_bytes(self._last_total_bytes)
        return needed > 0 and needed > self._free_disk_bytes

    def _is_disk_space_blocking(self) -> bool:
        if self._collect_download_spec() is None:
            return False
        if self._disk_probe_state == "pending":
            return True
        return self._is_disk_space_insufficient()

    def _update_disk_space_ui(self) -> None:
        t = self._local_i18n.tr
        dl_visible = self.radio_download.isChecked() and (
            self._existing_model_count == 0 or self.btn_toggle_step2_more.isChecked()
        )
        if self._disk_probe_state == "pending":
            self.lbl_disk_free.setText(t("wizard.step2.disk_checking"))
            self.lbl_disk_free.setVisible(dl_visible)
            self.lbl_disk_warn.setVisible(False)
        elif self._disk_probe_state == "unavailable" or self._free_disk_bytes is None:
            self.lbl_disk_free.setVisible(False)
            if dl_visible:
                self.lbl_disk_warn.setObjectName("warningLabel")
                self.lbl_disk_warn.setText(t("wizard.step2.disk_unavailable"))
                self.lbl_disk_warn.setVisible(True)
                _repolish(self.lbl_disk_warn)
            else:
                self.lbl_disk_warn.setVisible(False)
        else:
            self.lbl_disk_free.setText(t("wizard.step2.disk_free", free=_fmt_gib(self._free_disk_bytes)))
            self.lbl_disk_free.setVisible(True)
            needed = required_download_bytes(self._last_total_bytes)
            insufficient = needed > 0 and needed > self._free_disk_bytes
            if insufficient and dl_visible:
                self.lbl_disk_warn.setObjectName("errorLabel")
                self.lbl_disk_warn.setText(
                    t(
                        "wizard.step2.disk_insufficient",
                        needed=_fmt_gib(needed),
                        free=_fmt_gib(self._free_disk_bytes),
                    )
                )
                self.lbl_disk_warn.setVisible(True)
                _repolish(self.lbl_disk_warn)
            else:
                self.lbl_disk_warn.setVisible(False)
        self._refresh_next_button_state()

    def _refresh_next_button_state(self) -> None:
        if self._step == 2:
            self.btn_next.setEnabled(not self._is_disk_space_blocking())
        else:
            self.btn_next.setEnabled(True)

    def _sync_step2_existing_ui(self) -> None:
        """Hide download/external forms by default whenever local models already exist."""
        t = self._local_i18n.tr
        has_existing = self._existing_model_count > 0
        self.banner_existing_models.setVisible(has_existing)
        self.btn_toggle_step2_more.setVisible(has_existing)
        if has_existing:
            self.s2_desc.setText(t("wizard.step2.desc_ready"))
            self.lbl_existing_models.setText(
                t("wizard.step2.existing_notice", count=self._existing_model_count)
            )
            self.radio_download.setText(t("wizard.step2.radio_download_optional"))
            expanded = self.btn_toggle_step2_more.isChecked()
            self.btn_toggle_step2_more.setText(
                t("wizard.step2.more_toggle_hide" if expanded else "wizard.step2.more_toggle_show")
            )
            self.step2_actions_container.setVisible(expanded)
        else:
            self.s2_desc.setText(t("wizard.step2.desc"))
            self.radio_download.setText(t("wizard.step2.radio_download"))
            self.step2_actions_container.setVisible(True)
        self._update_disk_space_ui()
        self._update_finish_summary()

    def set_existing_model_count(self, count: int) -> None:
        """Update existing local model count dynamically (e.g. when async scan finishes)."""
        self._existing_model_count = max(0, int(count))
        if not self._user_toggled_start_now:
            self.chk_start_now.setChecked(self._existing_model_count == 0)
        self._sync_step2_existing_ui()

    def apply_gpu_recommendation(self, rec: ArchRecommendation, *, preselect: bool = True) -> None:
        self._gpu_recommendation = rec
        if preselect and rec.recommended_arches:
            self.selected_gpu_archs = list(rec.recommended_arches)
        self._render_gpu_recommendation()

    def _render_gpu_recommendation(self) -> None:
        t = self._local_i18n.tr
        rec = self._gpu_recommendation
        if rec is None:
            self.lbl_gpu_summary.setObjectName("mutedLabel")
            self.lbl_gpu_summary.setText(t("wizard.step1.gpu_checking"))
            _repolish(self.lbl_gpu_summary)
            return
        summary = format_gpu_summary(rec)
        if not rec.detected_gpus or (rec.unmapped_gpus and len(rec.unmapped_gpus) == len(rec.detected_gpus)):
            self.lbl_gpu_summary.setObjectName("warningLabel")
            self.lbl_gpu_summary.setText(t("wizard.step1.gpu_none"))
        elif rec.is_mixed_arch:
            self.lbl_gpu_summary.setObjectName("okLabel")
            self.lbl_gpu_summary.setText(t("wizard.step1.gpu_mixed", summary=summary))
        else:
            self.lbl_gpu_summary.setObjectName("okLabel")
            self.lbl_gpu_summary.setText(t("wizard.step1.gpu_single", summary=summary))
        _repolish(self.lbl_gpu_summary)

    def apply_toolchain_report(self, report: ToolchainReport) -> None:
        self._tc_report = report
        self._tc_probed = True
        self._install_plan = None
        if not self._user_toggled_auto_build:
            self.chk_auto_start_build.setChecked(True)
        if not report.ready and self._data_dir is not None:
            self._run_install_plan_async(report)
        self._apply_tc_summary()
        self._update_engine_mode_ui()

    def apply_install_plan(self, plan: InstallPlan) -> None:
        self._install_plan = plan
        self._apply_tc_summary()

    def _apply_tc_summary(self) -> None:
        t = self._local_i18n.tr
        is_zh = self._local_i18n.language == "zh"
        if not self._tc_probed or self._tc_report is None:
            self.lbl_tc_status.setObjectName("mutedLabel")
            self.lbl_tc_status.setText(t("wizard.step1.tc_checking"))
            self.lbl_auto_build_hint.setObjectName("mutedLabel")
            self.lbl_auto_build_hint.setText(t("wizard.step1.auto_build_hint"))
        elif self._tc_report.ready:
            self.lbl_tc_status.setObjectName("okLabel")
            self.lbl_tc_status.setText(t("wizard.step1.tc_ready"))
            self.lbl_auto_build_hint.setObjectName("mutedLabel")
            self.lbl_auto_build_hint.setText(t("wizard.step1.auto_build_hint"))
        else:
            missing = format_missing_toolchain_items(self._tc_report, is_zh=is_zh)
            short_names = [name for name, _ in missing[:3]]
            items_txt = (" / " if is_zh else ", ").join(short_names) or "-"
            if len(missing) > 3:
                items_txt += f" +{len(missing) - 3}"
            self.lbl_tc_status.setObjectName("warningLabel")
            self.lbl_tc_status.setText(t("wizard.step1.tc_missing", items=items_txt))
            self.lbl_auto_build_hint.setObjectName("warningLabel")
            if self._install_plan is not None:
                gb = f"{max(0.0, self._install_plan.total_download_bytes / (1024 ** 3)):.1f}"
                self.lbl_auto_build_hint.setText(t("wizard.step1.auto_build_hint_missing", gb=gb))
            else:
                self.lbl_auto_build_hint.setText(t("wizard.step1.auto_build_hint_estimating"))
        _repolish(self.lbl_tc_status)
        _repolish(self.lbl_auto_build_hint)

    def _update_finish_summary(self) -> None:
        t = self._local_i18n.tr
        lines: list[str] = []
        if self.radio_import.isChecked():
            lines.append(t("wizard.summary.engine_import"))
        elif self.chk_auto_start_build.isEnabled() and self.chk_auto_start_build.isChecked():
            lines.append(t("wizard.summary.engine_build_now"))
        else:
            lines.append(t("wizard.summary.engine_build_later"))

        spec = self._collect_download_spec()
        if spec is not None:
            lines.append(
                t(
                    "wizard.summary.model_download",
                    label=str(spec.get("label") or ""),
                    size=_fmt_gib(int(spec.get("total_bytes") or 0)),
                )
            )
        elif self._existing_model_count > 0:
            lines.append(t("wizard.summary.model_existing", count=self._existing_model_count))
        elif self.radio_external.isChecked() and self.roots_list.count() > 0:
            lines.append(t("wizard.summary.model_external", count=self.roots_list.count()))
        else:
            lines.append(t("wizard.summary.model_later"))

        lines.append(t("wizard.summary.next_home"))
        self.lbl_summary_title.setText(t("wizard.summary.title"))
        self.lbl_summary_body.setText("\n".join(lines))

    def _apply_texts(self) -> None:
        t = self._local_i18n.tr
        self.setWindowTitle(t("wizard.title"))
        self.lbl_title.setText(t("wizard.title"))
        self.lbl_subtitle.setText(t("wizard.subtitle"))
        self.lbl_modal_badge.setText(t("wizard.modal_badge"))

        self.step_pills[0].setText(t("wizard.pill.step1"))
        self.step_pills[1].setText(t("wizard.pill.step2"))
        self.step_pills[2].setText(t("wizard.pill.step3"))

        # Step 1 (Preferences)
        self.s3_title.setText(t("wizard.step3.title"))
        self.s3_desc.setText(t("wizard.step3.desc"))
        self.lbl_lang.setText(t("settings.language"))
        self.combo_lang.setToolTip(t("wizard.lang.tip"))
        self.lbl_theme.setText(t("settings.theme"))
        self.combo_theme.setItemText(0, t("wizard.theme.dark"))
        self.combo_theme.setItemText(1, t("wizard.theme.light"))
        self.combo_theme.setToolTip(t("wizard.theme.tip"))
        self.chk_tray.setText(t("settings.tray.minimize"))
        self.chk_tray.setToolTip(t("wizard.tray.tip"))

        # Step 2 (Engine)
        self.s1_title.setText(t("wizard.step1.title"))
        self.s1_desc.setText(t("wizard.step1.desc"))
        self.radio_self_build.setText(t("wizard.step1.radio_build"))
        self.radio_self_build.setToolTip(t("wizard.engine_build.tip"))
        self.lbl_gpu_key.setText(t("wizard.step1.gpu_label"))
        self.lbl_env_key.setText(t("wizard.step1.env_label"))
        self.chk_auto_start_build.setText(t("wizard.step1.auto_start_build"))
        self.chk_auto_start_build.setToolTip(t("wizard.auto_start_build.tip"))
        self.btn_toggle_import.setText(
            t("wizard.step1.import_toggle_hide" if self.btn_toggle_import.isChecked() else "wizard.step1.import_toggle_show")
        )
        self.btn_toggle_import.setToolTip(t("wizard.import_toggle.tip"))
        self._render_gpu_recommendation()
        self._apply_tc_summary()
        self.radio_import.setText(t("wizard.step1.radio_import"))
        self.bin_edit.setPlaceholderText(t("wizard.step1.bin_ph"))
        self.btn_browse_bin.setText(t("common.browse"))
        self.btn_browse_bin.setToolTip(t("wizard.import_browse.tip"))

        # Step 3 (Models)
        self.s2_title.setText(t("wizard.step2.title"))
        self._sync_step2_existing_ui()
        self.radio_download.setToolTip(t("wizard.model_download.tip"))
        self.lbl_dl_family.setText(t("models.dl.family"))
        self.combo_family.setToolTip(t("wizard.model_family.tip"))
        self.btn_ed_official.setText(t("wizard.step2.edition.official"))
        self.btn_ed_official.setToolTip(t("wizard.step2.edition.official_tip"))
        self.btn_ed_uncensored.setText(t("wizard.step2.edition.uncensored"))
        self.btn_ed_uncensored.setToolTip(t("wizard.step2.edition.uncensored_tip"))
        self.lbl_dl_variant.setText(t("models.dl.variant"))
        self.combo_variant.setToolTip(t("wizard.model_variant.tip"))
        self.lbl_dl_quant.setText(t("models.dl.quant_label"))
        self.combo_quant.setToolTip(t("wizard.model_quant.tip"))
        self.lbl_dl_mirror.setText(t("models.dl.mirror"))
        self.combo_mirror.setToolTip(t("wizard.model_mirror.tip"))
        self._populate_variants(preserve_selection=True)
        self._refresh_attachment_labels()
        self._update_total_size_preview()
        self.chk_start_now.setText(t("wizard.step2.start_after_finish"))
        self.chk_start_now.setToolTip(t("wizard.start_download_now.tip"))
        self.radio_external.setText(t("wizard.step2.radio_external"))
        self.radio_external.setToolTip(t("wizard.model_external.tip"))
        self.btn_add_root.setText(t("models.add_root"))
        self.btn_remove_root.setText(t("models.remove_root"))
        self.btn_toggle_ext_guide.setText(
            t("wizard.step2.ext_guide_hide" if self.btn_toggle_ext_guide.isChecked() else "wizard.step2.ext_guide_show")
        )
        self.ext_guide.retranslate()
        self._update_finish_summary()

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
        self.btn_next.setText(self._local_i18n.tr("wizard.finish" if self._step == 2 else "wizard.next"))
        self._refresh_next_button_state()

    def _update_engine_mode_ui(self) -> None:
        is_build = self.radio_self_build.isChecked()
        self.selected_engine_mode = "self_build" if is_build else "import"
        can_auto_build = is_build
        self.chk_auto_start_build.setEnabled(can_auto_build)
        self.selected_auto_start_build = bool(can_auto_build and self.chk_auto_start_build.isChecked())
        self.import_panel.setEnabled(not is_build)
        self.import_panel.setVisible(not is_build and self.btn_toggle_import.isChecked())
        self.box_self_build.setProperty("banner", "true" if is_build else "false")
        self.box_self_build.setProperty("subcard", "false" if is_build else "true")
        self.box_import.setProperty("banner", "true" if not is_build else "false")
        self.box_import.setProperty("subcard", "false" if not is_build else "true")
        _repolish(self.box_self_build)
        _repolish(self.box_import)
        self._update_finish_summary()

    def _update_model_mode_ui(self) -> None:
        is_dl = self.radio_download.isChecked()
        self.selected_model_mode = "download" if is_dl else "external"
        self.dl_panel.setEnabled(is_dl)
        self.roots_list.setEnabled(not is_dl)
        self.btn_add_root.setEnabled(not is_dl)
        self.btn_remove_root.setEnabled(not is_dl)
        if not is_dl:
            self.ext_body.setVisible(True)
        elif self.roots_list.count() == 0:
            self.ext_body.setVisible(False)
        self.box_dl.setProperty("banner", "true" if is_dl else "false")
        self.box_dl.setProperty("subcard", "false" if is_dl else "true")
        self.box_ext.setProperty("banner", "true" if not is_dl else "false")
        self.box_ext.setProperty("subcard", "false" if not is_dl else "true")
        _repolish(self.box_dl)
        _repolish(self.box_ext)
        self._update_disk_space_ui()
        self._update_finish_summary()

    def _run_disk_space_probe_async(self) -> None:
        target = self._models_dir
        if target is None:
            self.apply_free_disk_bytes(None, state="unavailable")
            return
        self.apply_free_disk_bytes(None, state="pending")
        task = GenericAsyncTask(lambda: query_free_disk_bytes(target), parent=self)
        self._bg_tasks.append(task)

        def _done(free_bytes: object) -> None:
            if isinstance(free_bytes, int):
                self.apply_free_disk_bytes(free_bytes, state="known")
            else:
                self.apply_free_disk_bytes(None, state="unavailable")

        def _err(_msg: str) -> None:
            self.apply_free_disk_bytes(None, state="unavailable")

        def _cleanup() -> None:
            if task in self._bg_tasks:
                self._bg_tasks.remove(task)

        task.succeeded.connect(_done)
        task.failed.connect(_err)
        task.finished.connect(_cleanup)
        task.finished.connect(task.deleteLater)
        task.start()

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
        data_dir = self._data_dir
        task = GenericAsyncTask(lambda: detect_toolchain(data_dir=data_dir), parent=self)
        self._bg_tasks.append(task)

        def _done(report: object) -> None:
            if isinstance(report, ToolchainReport):
                self.apply_toolchain_report(report)

        def _cleanup() -> None:
            if task in self._bg_tasks:
                self._bg_tasks.remove(task)

        task.succeeded.connect(_done)
        task.finished.connect(_cleanup)
        task.finished.connect(task.deleteLater)
        task.start()

    def _run_install_plan_async(self, report: ToolchainReport) -> None:
        data_dir = self._data_dir
        if data_dir is None:
            return
        gpu_archs = list(self.selected_gpu_archs) if self.selected_gpu_archs else None

        def _plan():
            return plan_toolchain_install(data_dir, report=report, gpu_archs=gpu_archs)

        task = GenericAsyncTask(_plan, parent=self)
        self._bg_tasks.append(task)

        def _done(plan: object) -> None:
            if isinstance(plan, InstallPlan):
                self.apply_install_plan(plan)

        def _cleanup() -> None:
            if task in self._bg_tasks:
                self._bg_tasks.remove(task)

        task.succeeded.connect(_done)
        task.finished.connect(_cleanup)
        task.finished.connect(task.deleteLater)
        task.start()

    def _browse_bin(self) -> None:
        path = QFileDialog.getExistingDirectory(self, self._local_i18n.tr("builder.snap.import"))
        if path:
            self.btn_toggle_import.setChecked(True)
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
        try:
            self._i18n.language_changed.disconnect(self._on_external_language_changed)
        except Exception:
            pass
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
        folder = QFileDialog.getExistingDirectory(self, self._local_i18n.tr("models.add_root"))
        if not folder:
            return
        existing = [self.roots_list.item(i).text() for i in range(self.roots_list.count())]
        if folder not in existing:
            self.roots_list.addItem(folder)
            self._update_finish_summary()

    def _remove_model_root(self) -> None:
        row = self.roots_list.currentRow()
        if row >= 0:
            self.roots_list.takeItem(row)
            self._update_finish_summary()

    def _on_pref_changed(self) -> None:
        new_lang = str(self.combo_lang.currentData() or "zh")
        lang_changed = new_lang != self.selected_language
        self.selected_language = new_lang
        self.selected_theme = str(self.combo_theme.currentData() or "dark")
        self.selected_minimize_to_tray = bool(self.chk_tray.isChecked())
        if lang_changed:
            self._local_i18n.set_language(new_lang)
            self._apply_texts()

    def _collect_download_spec(self) -> dict[str, Any] | None:
        if self._existing_model_count > 0 and not self.btn_toggle_step2_more.isChecked():
            return None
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
        if self._is_disk_space_blocking():
            return
        self.selected_engine_mode = "self_build" if self.radio_self_build.isChecked() else "import"
        self.selected_auto_start_build = bool(
            self.selected_engine_mode == "self_build"
            and self.chk_auto_start_build.isEnabled()
            and self.chk_auto_start_build.isChecked()
        )
        if not self.selected_gpu_archs:
            self.selected_gpu_archs = ["gfx1201"]
        self.selected_bin_dir = "" if self.selected_engine_mode == "self_build" else self.bin_edit.text().strip()
        self.selected_model_mode = "download" if self.radio_download.isChecked() else "external"
        self.selected_mirror = str(self.combo_mirror.currentData() or DEFAULT_HF_MIRROR)
        self.selected_download_spec = self._collect_download_spec()
        self.selected_model_roots = [
            self.roots_list.item(i).text() for i in range(self.roots_list.count())
        ]
        self._on_pref_changed()
        self.accept()
