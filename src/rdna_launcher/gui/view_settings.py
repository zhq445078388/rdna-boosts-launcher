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

from ..builder.toolchain_installer import InstallerConfig
from ..core.settings import LauncherSettings
from .i18n import I18n

_SOURCE_FIELD_SPECS: tuple[tuple[str, str], ...] = (
    ("python_embed_url", "settings.sources.python_embed"),
    ("get_pip_url", "settings.sources.get_pip"),
    ("mingit_releases_api_url", "settings.sources.mingit_api"),
    ("mingit_zip_url", "settings.sources.mingit_zip"),
    ("vs_buildtools_url", "settings.sources.vs_buildtools"),
    ("rocm_stable_index_url", "settings.sources.rocm_stable"),
    ("rocm_nightly_index_url", "settings.sources.rocm_nightly"),
    ("rocm_extra_index_url", "settings.sources.rocm_extra"),
)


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
        self._default_cfg = InstallerConfig()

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
        rocm_field_col = QVBoxLayout()
        rocm_field_col.setContentsMargins(0, 0, 0, 0)
        rocm_field_col.setSpacing(4)
        tc_row = QHBoxLayout()
        self.edit_rocm_py = QLineEdit()
        self.edit_rocm_py.editingFinished.connect(self._emit_changes)
        self.btn_browse_rocm_py = QPushButton()
        self.btn_browse_rocm_py.clicked.connect(self._browse_rocm_py)
        tc_row.addWidget(self.edit_rocm_py, 1)
        tc_row.addWidget(self.btn_browse_rocm_py)
        rocm_field_col.addLayout(tc_row)
        self.lbl_rocm_py_hint = QLabel()
        self.lbl_rocm_py_hint.setObjectName("mutedLabel")
        self.lbl_rocm_py_hint.setWordWrap(True)
        rocm_field_col.addWidget(self.lbl_rocm_py_hint)
        f_tc.addRow(self.lbl_rocm_py, rocm_field_col)
        l_tc.addLayout(f_tc)

        # Collapsible custom download sources (mirror / intranet server)
        self.btn_toggle_sources = QPushButton()
        self.btn_toggle_sources.setProperty("variant", "disclosure")
        self.btn_toggle_sources.setCheckable(True)
        self.btn_toggle_sources.setChecked(False)
        self.btn_toggle_sources.toggled.connect(self._on_toggle_sources)
        l_tc.addWidget(self.btn_toggle_sources)

        self.sources_panel = QFrame()
        self.sources_panel.setProperty("subcard", "true")
        src_lay = QVBoxLayout(self.sources_panel)
        src_lay.setContentsMargins(14, 12, 14, 12)
        src_lay.setSpacing(8)

        self.lbl_sources_note = QLabel()
        self.lbl_sources_note.setObjectName("mutedLabel")
        self.lbl_sources_note.setWordWrap(True)
        src_lay.addWidget(self.lbl_sources_note)

        self.source_edits: dict[str, QLineEdit] = {}
        self.source_labels: dict[str, QLabel] = {}
        self.source_defaults: dict[str, QLabel] = {}

        for field_name, i18n_key in _SOURCE_FIELD_SPECS:
            row_wrap = QVBoxLayout()
            row_wrap.setSpacing(2)
            lbl = QLabel()
            self.source_labels[field_name] = lbl
            edit = QLineEdit()
            edit.setProperty("mono", "true")
            edit.editingFinished.connect(self._emit_changes)
            self.source_edits[field_name] = edit
            def_lbl = QLabel()
            def_lbl.setObjectName("mutedLabel")
            def_lbl.setWordWrap(True)
            self.source_defaults[field_name] = def_lbl
            row_wrap.addWidget(lbl)
            row_wrap.addWidget(edit)
            row_wrap.addWidget(def_lbl)
            src_lay.addLayout(row_wrap)

        self.chk_try_sidecar = QCheckBox()
        self.chk_try_sidecar.toggled.connect(self._emit_changes)
        src_lay.addWidget(self.chk_try_sidecar)

        src_btn_row = QHBoxLayout()
        self.btn_reset_sources = QPushButton()
        self.btn_reset_sources.setProperty("variant", "secondary")
        self.btn_reset_sources.clicked.connect(self._reset_sources_to_default)
        src_btn_row.addWidget(self.btn_reset_sources)
        src_btn_row.addStretch(1)
        src_lay.addLayout(src_btn_row)

        self.sources_panel.setVisible(False)
        l_tc.addWidget(self.sources_panel)

        lay.addWidget(c_tc)
        lay.addStretch(1)

    def _on_toggle_sources(self, checked: bool) -> None:
        self.sources_panel.setVisible(bool(checked))
        self.btn_toggle_sources.setText(
            self._i18n.tr("settings.sources.hide" if checked else "settings.sources.show")
        )

    def _collect_toolchain_sources(self) -> dict[str, object]:
        out: dict[str, object] = {}
        defaults = self._default_cfg
        for field_name, _key in _SOURCE_FIELD_SPECS:
            val = self.source_edits[field_name].text().strip()
            default_val = str(getattr(defaults, field_name) or "")
            if val and val != default_val:
                out[field_name] = val
        if bool(self.chk_try_sidecar.isChecked()) != bool(defaults.try_sidecar_digest):
            out["try_sidecar_digest"] = bool(self.chk_try_sidecar.isChecked())
        return out

    def _reset_sources_to_default(self) -> None:
        self._loading = True
        for field_name, _key in _SOURCE_FIELD_SPECS:
            self.source_edits[field_name].setText("")
        self.chk_try_sidecar.setChecked(bool(self._default_cfg.try_sidecar_digest))
        self._loading = False
        self._emit_changes()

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

        src_map = settings.toolchain_sources if isinstance(settings.toolchain_sources, dict) else {}
        for field_name, _key in _SOURCE_FIELD_SPECS:
            raw_val = src_map.get(field_name)
            default_val = str(getattr(self._default_cfg, field_name) or "")
            if raw_val is not None and str(raw_val).strip() != default_val:
                self.source_edits[field_name].setText(str(raw_val).strip())
            else:
                self.source_edits[field_name].setText("")
        raw_sidecar = src_map.get("try_sidecar_digest")
        self.chk_try_sidecar.setChecked(
            bool(raw_sidecar) if raw_sidecar is not None else bool(self._default_cfg.try_sidecar_digest)
        )

        self._last_emitted = {
            "theme": str(self.combo_theme.currentData() or "dark"),
            "language": str(self.combo_lang.currentData() or "zh"),
            "minimize_to_tray": bool(self.chk_min_tray.isChecked()),
            "start_minimized": bool(self.chk_start_min.isChecked()),
            "proxy_enabled": bool(self.chk_proxy.isChecked()),
            "proxy_url": self.edit_proxy_url.text().strip(),
            "preferred_rocm_python": self.edit_rocm_py.text().strip(),
            "toolchain_sources": self._collect_toolchain_sources(),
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
        payload: dict[str, object] = {
            "theme": str(self.combo_theme.currentData() or "dark"),
            "language": str(self.combo_lang.currentData() or "zh"),
            "minimize_to_tray": bool(self.chk_min_tray.isChecked()),
            "start_minimized": bool(self.chk_start_min.isChecked()),
            "proxy_enabled": bool(self.chk_proxy.isChecked()),
            "proxy_url": self.edit_proxy_url.text().strip(),
            "preferred_rocm_python": self.edit_rocm_py.text().strip(),
            "toolchain_sources": self._collect_toolchain_sources(),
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
        self.lbl_rocm_py.setToolTip(t("settings.rocm_py.tip"))
        self.lbl_rocm_py_hint.setText(t("settings.tc.rocm_py_hint"))
        self.lbl_rocm_py_hint.setToolTip(t("settings.rocm_py.tip"))
        self.edit_rocm_py.setPlaceholderText(t("settings.tc.rocm_py_ph"))
        self.edit_rocm_py.setToolTip(t("settings.rocm_py.tip"))
        self.btn_browse_rocm_py.setText(t("common.browse"))
        self.btn_browse_rocm_py.setToolTip(t("settings.rocm_py.tip"))
        self.btn_toggle_sources.setText(
            t("settings.sources.hide" if self.btn_toggle_sources.isChecked() else "settings.sources.show")
        )
        self.lbl_sources_note.setText(t("settings.sources.note"))
        for field_name, i18n_key in _SOURCE_FIELD_SPECS:
            self.source_labels[field_name].setText(t(i18n_key))
            default_val = str(getattr(self._default_cfg, field_name) or "")
            if field_name == "mingit_zip_url":
                self.source_defaults[field_name].setText(t("settings.sources.mingit_hint"))
                self.source_edits[field_name].setPlaceholderText("http(s)://.../MinGit-*-64-bit.zip")
            else:
                self.source_defaults[field_name].setText(
                    t("settings.sources.default_fmt", value=default_val)
                )
                self.source_edits[field_name].setPlaceholderText(default_val)
            self.source_edits[field_name].setToolTip(t(f"{i18n_key}.tip"))
        self.chk_try_sidecar.setText(t("settings.sources.try_sidecar"))
        self.chk_try_sidecar.setToolTip(t("settings.sources.try_sidecar.tip"))
        self.btn_reset_sources.setText(t("settings.sources.reset_all"))
        self.btn_reset_sources.setToolTip(t("settings.sources.reset_all.tip"))
        self.lbl_c_wiz.setText(t("settings.card.wizard"))
        self.btn_reopen_wiz.setText(t("settings.wizard.reopen"))
        self.btn_reopen_wiz.setToolTip(t("settings.reopen_wizard.tip"))
