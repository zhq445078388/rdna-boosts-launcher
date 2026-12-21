"""3-step First-Run Setup Wizard dialog."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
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
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..hardware.rocm_runtime import validate_bin_dir
from .i18n import I18n
from .icon import create_app_icon
from .theme import apply_win11_titlebar_theme
from .workers import GenericAsyncTask


class FirstRunWizard(QDialog):
    """Clean 3-step setup dialog for first-time configuration."""

    def __init__(
        self,
        i18n: I18n,
        *,
        initial_model_roots: list[str] | None = None,
        initial_language: str = "zh",
        initial_theme: str = "dark",
        initial_minimize_to_tray: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._step = 0
        self.selected_bin_dir: str = ""
        self.selected_model_roots: list[str] = list(initial_model_roots or [])
        self.selected_language: str = "en" if initial_language == "en" else "zh"
        self.selected_theme: str = "light" if initial_theme == "light" else "dark"
        self.selected_minimize_to_tray: bool = bool(initial_minimize_to_tray)
        self._val_seq = 0
        self._val_tasks: list[GenericAsyncTask] = []
        self._val_timer = QTimer(self)
        self._val_timer.setSingleShot(True)
        self._val_timer.setInterval(250)
        self._val_timer.timeout.connect(self._run_bin_validation_async)

        self.setWindowIcon(create_app_icon("idle"))
        self.resize(740, 500)
        self.setModal(True)

        self._build_ui()
        self._apply_texts()
        self._update_step_ui()
        apply_win11_titlebar_theme(self, dark=(self.selected_theme != "light"))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 20)
        root.setSpacing(16)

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
        body_lay.setContentsMargins(20, 18, 20, 18)
        self.stack = QStackedWidget()
        body_lay.addWidget(self.stack)
        root.addWidget(self.body_card, 1)

        # Step 1: Import local bin/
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

        bin_row = QHBoxLayout()
        self.bin_edit = QLineEdit()
        self.bin_edit.textChanged.connect(self._validate_bin_live)
        self.btn_browse_bin = QPushButton()
        self.btn_browse_bin.clicked.connect(self._browse_bin)
        bin_row.addWidget(self.bin_edit, 1)
        bin_row.addWidget(self.btn_browse_bin)
        l1.addLayout(bin_row)

        self.chk_skip_bin = QCheckBox()
        self.chk_skip_bin.toggled.connect(self._on_skip_bin_toggled)
        l1.addWidget(self.chk_skip_bin)

        self.bin_status = QLabel()
        self.bin_status.setObjectName("mutedLabel")
        self.bin_status.setWordWrap(True)
        l1.addWidget(self.bin_status)
        l1.addStretch(1)
        self.stack.addWidget(p1)

        # Step 2: Model folders
        p2 = QWidget()
        l2 = QVBoxLayout(p2)
        l2.setSpacing(12)
        self.s2_title = QLabel()
        self.s2_title.setObjectName("cardTitle")
        self.s2_desc = QLabel()
        self.s2_desc.setObjectName("mutedLabel")
        self.s2_desc.setWordWrap(True)
        l2.addWidget(self.s2_title)
        l2.addWidget(self.s2_desc)

        self.roots_list = QListWidget()
        for r in self.selected_model_roots:
            self.roots_list.addItem(r)
        l2.addWidget(self.roots_list, 1)

        roots_btns = QHBoxLayout()
        self.btn_add_root = QPushButton()
        self.btn_add_root.setProperty("variant", "secondary")
        self.btn_add_root.clicked.connect(self._add_model_root)
        self.btn_remove_root = QPushButton()
        self.btn_remove_root.clicked.connect(self._remove_model_root)
        roots_btns.addWidget(self.btn_add_root)
        roots_btns.addWidget(self.btn_remove_root)
        roots_btns.addStretch(1)
        l2.addLayout(roots_btns)
        self.stack.addWidget(p2)

        # Step 3: Language, Theme, Tray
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

    def _apply_texts(self) -> None:
        t = self._i18n.tr
        self.setWindowTitle(t("wizard.title"))
        self.lbl_title.setText(t("wizard.title"))
        self.lbl_subtitle.setText(t("wizard.subtitle"))

        self.step_pills[0].setText(f"1 · {t('builder.snap.import').replace('...', '')}")
        self.step_pills[1].setText(f"2 · {t('nav.models')}")
        self.step_pills[2].setText(f"3 · {t('settings.card.ui')}")

        self.s1_title.setText(t("wizard.step1.title"))
        self.s1_desc.setText(t("wizard.step1.desc"))
        self.bin_edit.setPlaceholderText(t("wizard.step1.bin_ph"))
        self.btn_browse_bin.setText(t("common.browse"))
        self.chk_skip_bin.setText(t("wizard.step1.skip"))

        self.s2_title.setText(t("wizard.step2.title"))
        self.s2_desc.setText(t("wizard.step2.desc"))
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
            pill.style().unpolish(pill)
            pill.style().polish(pill)
        self.btn_back.setEnabled(self._step > 0)
        self.btn_next.setText(self._i18n.tr("wizard.finish" if self._step == 2 else "wizard.next"))

    def _browse_bin(self) -> None:
        path = QFileDialog.getExistingDirectory(self, self._i18n.tr("builder.snap.import"))
        if path:
            self.chk_skip_bin.setChecked(False)
            self.bin_edit.setText(path)

    def _on_skip_bin_toggled(self, checked: bool) -> None:
        self.bin_edit.setEnabled(not checked)
        self.btn_browse_bin.setEnabled(not checked)
        if checked:
            self.bin_status.setText("")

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
        self._val_tasks.append(task)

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
            self.bin_status.style().unpolish(self.bin_status)
            self.bin_status.style().polish(self.bin_status)

        def _cleanup() -> None:
            if task in self._val_tasks:
                self._val_tasks.remove(task)

        task.succeeded.connect(_done)
        task.finished.connect(_cleanup)
        task.finished.connect(task.deleteLater)
        task.start()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._val_timer.stop()
        for t in list(self._val_tasks):
            try:
                t.succeeded.disconnect()
            except Exception:
                pass
            if t.isRunning():
                t.wait(1500)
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

    def _prev_step(self) -> None:
        if self._step > 0:
            self._step -= 1
            self._update_step_ui()

    def _next_step(self) -> None:
        if self._step < 2:
            self._step += 1
            self._update_step_ui()
            return
        self.selected_bin_dir = "" if self.chk_skip_bin.isChecked() else self.bin_edit.text().strip()
        self.selected_model_roots = [
            self.roots_list.item(i).text() for i in range(self.roots_list.count())
        ]
        self._on_pref_changed()
        self.accept()
