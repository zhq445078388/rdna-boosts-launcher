"""Page 5 — Settings: data directory, appearance, language, tray, opt-in proxy, wizard."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..core.settings import LauncherSettings
from .i18n import I18n


def _card(title: str = "") -> tuple[QFrame, QVBoxLayout, QLabel]:
    frame = QFrame()
    frame.setProperty("card", "true")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(10)
    lbl = QLabel(title)
    lbl.setObjectName("cardTitle")
    lay.addWidget(lbl)
    return frame, lay, lbl


class SettingsView(QWidget):
    """Application preferences editor with immediate live theme/language apply."""

    settings_changed = Signal(object)  # dict of updated fields
    reopen_wizard_requested = Signal()

    def __init__(self, i18n: I18n, data_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._data_dir = data_dir
        self._loading = False
        self._last_emitted: dict[str, object] = {}

        self._build_ui()
        self._i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(0, 0, 8, 16)
        lay.setSpacing(12)
        scroll.setWidget(root)
        outer.addWidget(scroll, 1)

        # Data dir card
        c_data, l_data, self.lbl_c_data = _card()
        d_row = QHBoxLayout()
        self.edit_data_dir = QLineEdit(str(self._data_dir))
        self.edit_data_dir.setReadOnly(True)
        self.btn_open_data = QPushButton()
        self.btn_open_data.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._data_dir)))
        )
        d_row.addWidget(self.edit_data_dir, 1)
        d_row.addWidget(self.btn_open_data)
        l_data.addLayout(d_row)
        lay.addWidget(c_data)

        # Appearance & Language card
        c_ui, l_ui, self.lbl_c_ui = _card()
        f_ui = QFormLayout()
        f_ui.setHorizontalSpacing(16)
        f_ui.setVerticalSpacing(10)
        self.lbl_theme = QLabel()
        self.combo_theme = QComboBox()
        self.combo_theme.addItem("Dark", "dark")
        self.combo_theme.addItem("Light", "light")
        self.combo_theme.currentIndexChanged.connect(self._emit_changes)
        f_ui.addRow(self.lbl_theme, self.combo_theme)

        self.lbl_lang = QLabel()
        self.combo_lang = QComboBox()
        self.combo_lang.addItem("中文", "zh")
        self.combo_lang.addItem("English", "en")
        self.combo_lang.currentIndexChanged.connect(self._emit_changes)
        f_ui.addRow(self.lbl_lang, self.combo_lang)
        l_ui.addLayout(f_ui)
        lay.addWidget(c_ui)

        # Tray card
        c_tray, l_tray, self.lbl_c_tray = _card()
        self.chk_min_tray = QCheckBox()
        self.chk_min_tray.toggled.connect(self._emit_changes)
        self.chk_start_min = QCheckBox()
        self.chk_start_min.toggled.connect(self._emit_changes)
        l_tray.addWidget(self.chk_min_tray)
        l_tray.addWidget(self.chk_start_min)
        lay.addWidget(c_tray)

        # Proxy card
        c_proxy, l_proxy, self.lbl_c_proxy = _card()
        self.chk_proxy = QCheckBox()
        self.chk_proxy.toggled.connect(self._on_proxy_toggled)
        l_proxy.addWidget(self.chk_proxy)
        f_proxy = QFormLayout()
        self.lbl_proxy_url = QLabel()
        self.edit_proxy_url = QLineEdit()
        self.edit_proxy_url.editingFinished.connect(self._emit_changes)
        f_proxy.addRow(self.lbl_proxy_url, self.edit_proxy_url)
        l_proxy.addLayout(f_proxy)
        lay.addWidget(c_proxy)

        # Setup Wizard card
        c_wiz, l_wiz, self.lbl_c_wiz = _card()
        w_row = QHBoxLayout()
        self.btn_reopen_wiz = QPushButton()
        self.btn_reopen_wiz.setProperty("variant", "secondary")
        self.btn_reopen_wiz.clicked.connect(self.reopen_wizard_requested.emit)
        w_row.addWidget(self.btn_reopen_wiz)
        w_row.addStretch(1)
        self.lbl_saved = QLabel()
        self.lbl_saved.setObjectName("okLabel")
        self.lbl_saved.setVisible(False)
        w_row.addWidget(self.lbl_saved)
        l_wiz.addLayout(w_row)
        lay.addWidget(c_wiz)

        # Advanced / Toolchain card (bottom)
        c_tc, l_tc, self.lbl_c_tc = _card()
        self.lbl_tc_note = QLabel()
        self.lbl_tc_note.setObjectName("mutedLabel")
        self.lbl_tc_note.setWordWrap(True)
        l_tc.addWidget(self.lbl_tc_note)
        f_tc = QFormLayout()
        self.lbl_rocm_py = QLabel()
        tc_row = QHBoxLayout()
        self.edit_rocm_py = QLineEdit()
        self.edit_rocm_py.editingFinished.connect(self._emit_changes)
        self.btn_browse_rocm_py = QPushButton()
        self.btn_browse_rocm_py.clicked.connect(self._browse_rocm_py)
        tc_row.addWidget(self.edit_rocm_py, 1)
        tc_row.addWidget(self.btn_browse_rocm_py)
        f_tc.addRow(self.lbl_rocm_py, tc_row)
        l_tc.addLayout(f_tc)
        lay.addWidget(c_tc)
        lay.addStretch(1)

    def load_settings(self, settings: LauncherSettings) -> None:
        self._loading = True
        idx_t = self.combo_theme.findData("light" if settings.theme == "light" else "dark")
        self.combo_theme.setCurrentIndex(max(0, idx_t))
        idx_l = self.combo_lang.findData("en" if settings.language == "en" else "zh")
        self.combo_lang.setCurrentIndex(max(0, idx_l))
        self.chk_min_tray.setChecked(bool(settings.minimize_to_tray))
        self.chk_start_min.setChecked(bool(settings.start_minimized))
        self.chk_proxy.setChecked(bool(settings.proxy_enabled))
        self.edit_proxy_url.setText(settings.proxy_url)
        self.edit_proxy_url.setEnabled(bool(settings.proxy_enabled))
        preferred_py = ""
        if isinstance(settings.last_run_config, dict):
            preferred_py = str(settings.last_run_config.get("preferred_rocm_python") or "")
        self.edit_rocm_py.setText(preferred_py)
        self._last_emitted = {
            "theme": str(self.combo_theme.currentData() or "dark"),
            "language": str(self.combo_lang.currentData() or "zh"),
            "minimize_to_tray": bool(self.chk_min_tray.isChecked()),
            "start_minimized": bool(self.chk_start_min.isChecked()),
            "proxy_enabled": bool(self.chk_proxy.isChecked()),
            "proxy_url": self.edit_proxy_url.text().strip(),
            "preferred_rocm_python": self.edit_rocm_py.text().strip(),
        }
        self._loading = False

    def _on_proxy_toggled(self, checked: bool) -> None:
        self.edit_proxy_url.setEnabled(checked)
        self._emit_changes()

    def _browse_rocm_py(self) -> None:
        f, _ = QFileDialog.getOpenFileName(
            self,
            self._i18n.tr("settings.tc.rocm_py"),
            "",
            "Python (python.exe);;All (*.*)",
        )
        if f:
            self.edit_rocm_py.setText(f)
            self._emit_changes()

    def _emit_changes(self) -> None:
        if self._loading:
            return
        payload = {
            "theme": str(self.combo_theme.currentData() or "dark"),
            "language": str(self.combo_lang.currentData() or "zh"),
            "minimize_to_tray": bool(self.chk_min_tray.isChecked()),
            "start_minimized": bool(self.chk_start_min.isChecked()),
            "proxy_enabled": bool(self.chk_proxy.isChecked()),
            "proxy_url": self.edit_proxy_url.text().strip(),
            "preferred_rocm_python": self.edit_rocm_py.text().strip(),
        }
        changed: dict[str, object] = {}
        for k, v in payload.items():
            if self._last_emitted.get(k) != v:
                changed[k] = v
        if not changed:
            return
        self._last_emitted = dict(payload)
        self.settings_changed.emit(changed)
        self.lbl_saved.setText(self._i18n.tr("settings.saved"))
        self.lbl_saved.setVisible(True)

    def retranslate(self) -> None:
        t = self._i18n.tr
        self.lbl_c_data.setText(t("settings.card.data"))
        self.btn_open_data.setText(t("common.open_folder"))
        self.btn_open_data.setToolTip(t("settings.open_data.tip"))
        self.lbl_c_ui.setText(t("settings.card.ui"))
        self.lbl_theme.setText(t("settings.theme"))
        self.combo_theme.setItemText(0, t("settings.theme.dark"))
        self.combo_theme.setItemText(1, t("settings.theme.light"))
        self.combo_theme.setToolTip(t("settings.theme.tip"))
        self.lbl_lang.setText(t("settings.language"))
        self.combo_lang.setToolTip(t("settings.language.tip"))
        self.lbl_c_tray.setText(t("settings.card.tray"))
        self.chk_min_tray.setText(t("settings.tray.minimize"))
        self.chk_min_tray.setToolTip(t("settings.tray_minimize.tip"))
        self.chk_start_min.setText(t("settings.tray.start_min"))
        self.chk_start_min.setToolTip(t("settings.tray_start_min.tip"))
        self.lbl_c_proxy.setText(t("settings.card.proxy"))
        self.chk_proxy.setText(t("settings.proxy.enable"))
        self.chk_proxy.setToolTip(t("settings.proxy_enable.tip"))
        self.lbl_proxy_url.setText(t("settings.proxy.url"))
        self.edit_proxy_url.setPlaceholderText(t("settings.proxy.ph"))
        self.edit_proxy_url.setToolTip(t("settings.proxy_url.tip"))
        self.lbl_c_tc.setText(t("settings.card.toolchain"))
        self.lbl_tc_note.setText(t("settings.advanced.note"))
        self.lbl_rocm_py.setText(t("settings.tc.rocm_py"))
        self.edit_rocm_py.setPlaceholderText(t("settings.tc.rocm_py_ph"))
        self.edit_rocm_py.setToolTip(t("settings.rocm_py.tip"))
        self.btn_browse_rocm_py.setText(t("common.browse"))
        self.btn_browse_rocm_py.setToolTip(t("settings.rocm_py.tip"))
        self.lbl_c_wiz.setText(t("settings.card.wizard"))
        self.btn_reopen_wiz.setText(t("settings.wizard.reopen"))
        self.btn_reopen_wiz.setToolTip(t("settings.reopen_wizard.tip"))
