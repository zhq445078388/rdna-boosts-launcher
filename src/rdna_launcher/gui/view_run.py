"""Page 1 — Ultra-clean Preset-First Run Console with one-click Start/Stop & Edit lock."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..core.presets import (
    LauncherPreset,
    format_preset_summary,
    generate_recommended_presets,
    preset_to_launch_config,
)
from ..derive.rdna_derive import derive_launch_plan
from ..derive.types import DerivedPlan
from ..hardware.devices import HipDevice
from ..hardware.gpu_detect import DetectedAmdGpu
from ..models.library import ModelEntry
from .i18n import I18n
from .preset_editor import PresetEditorDialog
from .preset_wizard import PresetWizardDialog


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class _PresetRowWidgets:
    def __init__(
        self,
        preset_id: str,
        frame: QFrame,
        lbl_name: QLabel,
        badge_state: QLabel,
        lbl_model: QLabel,
        lbl_gpus: QLabel,
        lbl_parallel: QLabel,
        lbl_ctx: QLabel,
        tags_container: QWidget,
        btn_start_stop: QPushButton,
        btn_edit: QPushButton,
    ) -> None:
        self.preset_id = preset_id
        self.frame = frame
        self.lbl_name = lbl_name
        self.badge_state = badge_state
        self.lbl_model = lbl_model
        self.lbl_gpus = lbl_gpus
        self.lbl_parallel = lbl_parallel
        self.lbl_ctx = lbl_ctx
        self.tags_container = tags_container
        self.btn_start_stop = btn_start_stop
        self.btn_edit = btn_edit


class RunConsoleView(QWidget):
    """Preset-first home page: glanceable preset cards + compact live log drawer."""

    start_requested = Signal(object)  # DerivedPlan
    stop_requested = Signal()
    switch_requested = Signal(str, object)  # (target_preset_id, DerivedPlan)
    presets_changed = Signal(object)  # list[LauncherPreset]
    active_preset_changed = Signal(str)
    refresh_devices_requested = Signal()
    diagnose_requested = Signal(str)
    copy_api_requested = Signal(str)
    run_config_changed = Signal(object)  # dict[str, Any]

    def __init__(
        self,
        i18n: I18n,
        *,
        default_heatmap_dir: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._i18n = i18n
        self._default_heatmap_dir = default_heatmap_dir
        self._models: list[ModelEntry] = []
        self._devices: list[HipDevice] = []
        self._detected_gpus: list[DetectedAmdGpu] = []
        self._presets: list[LauncherPreset] = []
        self._row_widgets: dict[str, _PresetRowWidgets] = {}
        self._selected_preset_id: str = ""
        self._active_preset_id: str = ""
        self._pending_start_preset_id: str = ""
        self._host_ram_available_mib: int = 0
        self._executable: str = "llama-server.exe"
        self._has_active_build: bool = False
        self._server_state: str = "stopped"
        self._current_plan: DerivedPlan | None = None
        self._dark_theme: bool = True
        self._open_wizard: PresetWizardDialog | None = None

        self._build_ui()
        self._i18n.language_changed.connect(lambda _: self.retranslate())
        self.retranslate()

    @property
    def presets(self) -> list[LauncherPreset]:
        return list(self._presets)

    @property
    def active_preset_id(self) -> str:
        return self._active_preset_id

    @property
    def selected_preset_id(self) -> str:
        return self._selected_preset_id

    @property
    def current_plan(self) -> DerivedPlan | None:
        p = self._get_preset(self._active_preset_id) or self._get_preset(self._selected_preset_id)
        if p is None and self._presets:
            p = self._presets[0]
        if p is None:
            return None
        return self._derive_for_preset(p)

    @property
    def endpoint(self) -> str:
        p = self._get_preset(self._active_preset_id) or self._get_preset(self._selected_preset_id)
        if p is None and self._presets:
            p = self._presets[0]
        if p is None:
            return "127.0.0.1:8080"
        host = str(p.config.get("host") or "127.0.0.1").strip() or "127.0.0.1"
        port = int(p.config.get("port") or 8080)
        return f"{host}:{port}"

    def api_url(self) -> str:
        p = self._get_preset(self._active_preset_id) or self._get_preset(self._selected_preset_id)
        if p is None and self._presets:
            p = self._presets[0]
        host = str((p.config.get("host") if p else None) or "127.0.0.1").strip() or "127.0.0.1"
        raw_port = p.config.get("port") if p else None
        try:
            port = int(raw_port) if raw_port not in (None, "") else 8080
        except (TypeError, ValueError):
            port = 8080
        if not (1 <= port <= 65535):
            port = 8080
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{port}/v1"

    def consume_pending_start_preset_id(self) -> str:
        pid = self._pending_start_preset_id
        self._pending_start_preset_id = ""
        return pid

    def set_dark_theme(self, dark: bool) -> None:
        self._dark_theme = bool(dark)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        # ---- TOP: Header + Clean Preset Cards ----
        top_widget = QWidget()
        top_lay = QVBoxLayout(top_widget)
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.setSpacing(10)

        hdr_card = QFrame()
        hdr_card.setProperty("subcard", "true")
        hdr_lay = QHBoxLayout(hdr_card)
        hdr_lay.setContentsMargins(16, 12, 16, 12)
        hdr_lay.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.lbl_header_title = QLabel()
        self.lbl_header_title.setObjectName("cardTitle")
        self.lbl_header_sub = QLabel()
        self.lbl_header_sub.setObjectName("mutedLabel")
        self.lbl_header_sub.setWordWrap(True)
        title_col.addWidget(self.lbl_header_title)
        title_col.addWidget(self.lbl_header_sub)
        hdr_lay.addLayout(title_col, 1)

        self.btn_new_preset = QPushButton()
        self.btn_new_preset.setProperty("variant", "primary")
        self.btn_new_preset.clicked.connect(self.open_new_preset_wizard)
        hdr_lay.addWidget(self.btn_new_preset)
        top_lay.addWidget(hdr_card)

        self.lbl_build_warn = QLabel()
        self.lbl_build_warn.setObjectName("warningLabel")
        self.lbl_build_warn.setWordWrap(True)
        self.lbl_build_warn.setVisible(False)
        top_lay.addWidget(self.lbl_build_warn)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.list_container = QWidget()
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(0, 0, 6, 6)
        self.list_layout.setSpacing(10)

        self.empty_card = QFrame()
        self.empty_card.setProperty("card", "true")
        el = QVBoxLayout(self.empty_card)
        el.setContentsMargins(28, 36, 28, 36)
        el.setSpacing(10)
        self.lbl_empty_title = QLabel()
        self.lbl_empty_title.setObjectName("cardTitle")
        self.lbl_empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_empty_desc = QLabel()
        self.lbl_empty_desc.setObjectName("mutedLabel")
        self.lbl_empty_desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_empty_desc.setWordWrap(True)
        self.btn_empty_new_wizard = QPushButton()
        self.btn_empty_new_wizard.setProperty("variant", "primary")
        self.btn_empty_new_wizard.setMinimumHeight(42)
        self.btn_empty_new_wizard.setMinimumWidth(210)
        self.btn_empty_new_wizard.clicked.connect(self.open_new_preset_wizard)
        el.addWidget(self.lbl_empty_title)
        el.addWidget(self.lbl_empty_desc)
        el.addSpacing(6)
        el.addWidget(self.btn_empty_new_wizard, 0, Qt.AlignmentFlag.AlignCenter)
        self.list_layout.addWidget(self.empty_card)
        self.list_layout.addStretch(1)

        self.scroll.setWidget(self.list_container)
        top_lay.addWidget(self.scroll, 1)
        splitter.addWidget(top_widget)

        # ---- BOTTOM: Compact Server Status & Live Log Drawer ----
        log_card = QFrame()
        log_card.setProperty("card", "true")
        ll = QVBoxLayout(log_card)
        ll.setContentsMargins(14, 10, 14, 10)
        ll.setSpacing(8)

        lhdr = QHBoxLayout()
        lhdr.setSpacing(8)
        self.lbl_card_logs = QLabel()
        self.lbl_card_logs.setObjectName("cardTitle")
        self.lbl_api_url = QLabel()
        self.lbl_api_url.setProperty("pill", "info")
        self.btn_copy_api = QPushButton()
        self.btn_copy_api.clicked.connect(lambda: self.copy_api_requested.emit(self.api_url()))
        self.btn_diag_logs = QPushButton()
        self.btn_diag_logs.setProperty("variant", "secondary")
        self.btn_diag_logs.clicked.connect(lambda: self.diagnose_requested.emit(self.txt_logs.toPlainText()))
        self.btn_clear_logs = QPushButton()
        self.btn_clear_logs.clicked.connect(self.txt_logs_clear)
        lhdr.addWidget(self.lbl_card_logs)
        lhdr.addWidget(self.lbl_api_url)
        lhdr.addStretch(1)
        lhdr.addWidget(self.btn_copy_api)
        lhdr.addWidget(self.btn_diag_logs)
        lhdr.addWidget(self.btn_clear_logs)
        ll.addLayout(lhdr)

        self.txt_logs = QPlainTextEdit()
        self.txt_logs.setReadOnly(True)
        self.txt_logs.setMaximumBlockCount(4000)
        self.txt_logs.setMinimumHeight(110)
        ll.addWidget(self.txt_logs, 1)
        splitter.addWidget(log_card)

        splitter.setSizes([560, 210])

    # ---- Public APIs ----
    def _get_preset(self, preset_id: str) -> LauncherPreset | None:
        if not preset_id:
            return None
        for p in self._presets:
            if p.id == preset_id:
                return p
        return None

    def _find_model_for_preset(self, preset: LauncherPreset) -> ModelEntry | None:
        mp = str(preset.config.get("model_path") or "")
        if not mp:
            return None
        for m in self._models:
            if str(m.primary_path) == mp:
                return m
        return None

    def _derive_for_preset(self, preset: LauncherPreset) -> DerivedPlan:
        model = self._find_model_for_preset(preset)
        cfg = preset_to_launch_config(
            preset,
            model,
            default_heatmap_dir=self._default_heatmap_dir,
        )
        return derive_launch_plan(
            cfg,
            self._devices,
            model.info if model else None,
            executable=self._executable,
            host_ram_available_mib=self._host_ram_available_mib,
        )

    def txt_logs_clear(self) -> None:
        self.txt_logs.clear()

    def append_log(self, line: str) -> None:
        self.txt_logs.appendPlainText(line.rstrip("\r\n"))

    def set_executable_state(self, executable: str, has_active_build: bool) -> None:
        self._executable = executable or "llama-server.exe"
        self._has_active_build = bool(has_active_build)
        self.lbl_build_warn.setVisible(not self._has_active_build)

    def set_server_state(self, state: str) -> None:
        self._server_state = state
        if state == "stopped" or state == "crashed":
            pass  # keep _active_preset_id for highlight until another starts or user stops
        self._refresh_row_states()
        self._update_api_badge()

    def set_active_preset_id(self, preset_id: str) -> None:
        self._active_preset_id = preset_id
        self.active_preset_changed.emit(preset_id)
        self._refresh_row_states()
        self._update_api_badge()

    def set_host_ram_available_mib(self, mib: int) -> None:
        if mib > 0 and abs(mib - self._host_ram_available_mib) > 256:
            self._host_ram_available_mib = int(mib)

    def set_devices(self, devices: list[HipDevice]) -> None:
        self._devices = list(devices)
        if self._open_wizard is not None:
            self._open_wizard.set_devices(self._devices)
        self._rebuild_preset_list()

    def set_detected_gpus(self, gpus: list[DetectedAmdGpu]) -> None:
        self._detected_gpus = list(gpus)
        if self._open_wizard is not None:
            self._open_wizard.set_detected_gpus(self._detected_gpus)
        self._rebuild_preset_list()

    def set_models(self, models: list[ModelEntry], select_path: str | None = None) -> None:
        self._models = list(models)
        if select_path:
            self.select_model_by_path(select_path)
        self._rebuild_preset_list()

    def set_presets(self, presets: list[LauncherPreset], *, selected_id: str = "") -> None:
        self._presets = [p.normalized() for p in presets]
        if selected_id and self._get_preset(selected_id) is not None:
            self._selected_preset_id = selected_id
        elif not self._get_preset(self._selected_preset_id):
            self._selected_preset_id = self._presets[0].id if self._presets else ""
        self._rebuild_preset_list()
        self._update_api_badge()

    def select_model_by_path(self, path: str) -> None:
        for p in self._presets:
            if str(p.config.get("model_path") or "") == path:
                self._selected_preset_id = p.id
                self._refresh_row_states()
                self._update_api_badge()
                return

    def selected_model(self) -> ModelEntry | None:
        p = self._get_preset(self._active_preset_id) or self._get_preset(self._selected_preset_id)
        if p is not None:
            return self._find_model_for_preset(p)
        return self._models[0] if self._models else None

    def auto_generate_presets(
        self,
        *,
        emit_signal: bool = True,
        confirm_fn: Callable[[int], bool] | None = None,
    ) -> list[LauncherPreset]:
        if self._is_busy_state():
            if confirm_fn is None:
                QMessageBox.warning(
                    self,
                    self._i18n.tr("preset.autogen.replace_title"),
                    self._i18n.tr("preset.autogen.busy_body"),
                )
            return []
        if self._presets:
            if confirm_fn is not None:
                ok = bool(confirm_fn(len(self._presets)))
            else:
                reply = QMessageBox.question(
                    self,
                    self._i18n.tr("preset.autogen.replace_title"),
                    self._i18n.tr("preset.autogen.replace_body", count=len(self._presets)),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                ok = reply == QMessageBox.StandardButton.Yes
            if not ok:
                return []
        generated = generate_recommended_presets(
            self._models,
            devices=self._devices,
            detected_gpus=self._detected_gpus,
            default_heatmap_dir=self._default_heatmap_dir,
        )
        if not generated:
            return []
        self._presets = generated
        self._selected_preset_id = generated[0].id
        self._rebuild_preset_list()
        self._update_api_badge()
        if emit_signal:
            self.presets_changed.emit(list(self._presets))
            self.run_config_changed.emit(self.export_run_config())
        return generated

    def export_run_config(self) -> dict[str, Any]:
        return {
            "selected_preset_id": self._selected_preset_id,
            "active_preset_id": self._active_preset_id,
        }

    def apply_run_config(self, cfg: dict[str, Any] | None) -> None:
        if not isinstance(cfg, dict):
            return
        sel = str(cfg.get("selected_preset_id") or "").strip()
        if sel and self._get_preset(sel) is not None:
            self._selected_preset_id = sel
            self._refresh_row_states()
            self._update_api_badge()

    # ---- Preset Row Rendering ----
    def _clear_rows(self) -> None:
        self._row_widgets.clear()
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            w = item.widget()
            if w is not None and w is not self.empty_card:
                w.deleteLater()

    def _rebuild_preset_list(self) -> None:
        self._clear_rows()
        if not self._presets:
            self.empty_card.setVisible(True)
            self.list_layout.addWidget(self.empty_card)
            self.list_layout.addStretch(1)
            return
        self.empty_card.setVisible(False)
        for p in self._presets:
            rw = self._create_preset_row(p)
            self._row_widgets[p.id] = rw
            self.list_layout.addWidget(rw.frame)
        self.list_layout.addStretch(1)
        self._refresh_row_states()

    def _create_preset_row(self, preset: LauncherPreset) -> _PresetRowWidgets:
        t = self._i18n.tr
        summary = format_preset_summary(
            preset,
            models=self._models,
            devices=self._devices,
            detected_gpus=self._detected_gpus,
            lang=self._i18n.language,
        )

        frame = QFrame()
        frame.setProperty("card", "true")
        frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row_lay = QHBoxLayout(frame)
        row_lay.setContentsMargins(16, 12, 16, 12)
        row_lay.setSpacing(14)

        # Left column: glanceable preset identity + 4 core facts ONLY
        info_col = QVBoxLayout()
        info_col.setSpacing(6)

        top_line = QHBoxLayout()
        top_line.setSpacing(8)
        lbl_name = QLabel(preset.name)
        lbl_name.setObjectName("cardTitle")
        badge_state = QLabel()
        badge_state.setProperty("pill", "ok")
        badge_state.setVisible(False)
        top_line.addWidget(lbl_name)
        top_line.addWidget(badge_state)
        top_line.addStretch(1)

        tags_container = QWidget()
        tags_lay = QHBoxLayout(tags_container)
        tags_lay.setContentsMargins(0, 0, 0, 0)
        tags_lay.setSpacing(5)
        for tag in summary["tags"]:
            pill = QLabel(tag)
            pill.setProperty("pill", "info")
            tags_lay.addWidget(pill)
        top_line.addWidget(tags_container)
        info_col.addLayout(top_line)

        facts_line = QHBoxLayout()
        facts_line.setSpacing(18)

        def _make_fact(caption: str, value: str, stretch: int) -> tuple[QWidget, QLabel]:
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.setSpacing(1)
            cap = QLabel(caption)
            cap.setObjectName("mutedLabel")
            val = QLabel(value)
            val.setWordWrap(False)
            val.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            bl.addWidget(cap)
            bl.addWidget(val)
            facts_line.addWidget(box, stretch)
            return box, val

        _b1, lbl_model = _make_fact(t("preset.col.model"), summary["model_line"], 3)
        _b2, lbl_gpus = _make_fact(t("preset.col.gpus"), summary["gpu_line"], 2)
        _b3, lbl_parallel = _make_fact(t("preset.col.parallel"), summary["parallel_line"], 2)
        _b4, lbl_ctx = _make_fact(t("preset.col.ctx"), summary["ctx_line"], 2)
        info_col.addLayout(facts_line)
        row_lay.addLayout(info_col, 1)

        # Right column: strictly TWO clear buttons (Start/Stop + Edit)
        btn_col = QHBoxLayout()
        btn_col.setSpacing(8)
        btn_start_stop = QPushButton(t("preset.action.start"))
        btn_start_stop.setProperty("variant", "primary")
        btn_start_stop.setMinimumWidth(92)
        btn_start_stop.setMinimumHeight(36)
        btn_start_stop.clicked.connect(lambda _=False, pid=preset.id: self.request_start_or_stop(pid))

        btn_edit = QPushButton(t("preset.action.edit"))
        btn_edit.setProperty("variant", "secondary")
        btn_edit.setMinimumWidth(78)
        btn_edit.setMinimumHeight(36)
        btn_edit.clicked.connect(lambda _=False, pid=preset.id: self.open_edit_preset_dialog(pid))

        btn_col.addWidget(btn_start_stop)
        btn_col.addWidget(btn_edit)
        row_lay.addLayout(btn_col)

        return _PresetRowWidgets(
            preset_id=preset.id,
            frame=frame,
            lbl_name=lbl_name,
            badge_state=badge_state,
            lbl_model=lbl_model,
            lbl_gpus=lbl_gpus,
            lbl_parallel=lbl_parallel,
            lbl_ctx=lbl_ctx,
            tags_container=tags_container,
            btn_start_stop=btn_start_stop,
            btn_edit=btn_edit,
        )

    def _is_busy_state(self) -> bool:
        return self._server_state in {"running", "starting", "stopping"}

    def _refresh_row_states(self) -> None:
        t = self._i18n.tr
        busy = self._is_busy_state()
        for pid, rw in self._row_widgets.items():
            is_active = bool(self._active_preset_id and pid == self._active_preset_id and busy)
            if is_active:
                if self._server_state == "running":
                    rw.badge_state.setText(t("preset.badge.running"))
                    rw.badge_state.setProperty("pill", "ok")
                    rw.btn_start_stop.setText(t("preset.action.stop"))
                    rw.btn_start_stop.setProperty("variant", "danger")
                    rw.btn_start_stop.setEnabled(True)
                elif self._server_state == "starting":
                    rw.badge_state.setText(t("preset.badge.starting"))
                    rw.badge_state.setProperty("pill", "warn")
                    rw.btn_start_stop.setText(t("preset.action.stop"))
                    rw.btn_start_stop.setProperty("variant", "danger")
                    rw.btn_start_stop.setEnabled(True)
                else:
                    rw.badge_state.setText(t("preset.badge.stopping"))
                    rw.badge_state.setProperty("pill", "warn")
                    rw.btn_start_stop.setText(t("preset.badge.stopping"))
                    rw.btn_start_stop.setProperty("variant", "secondary")
                    rw.btn_start_stop.setEnabled(False)
                rw.badge_state.setVisible(True)
                rw.btn_edit.setEnabled(False)
                rw.btn_edit.setToolTip(t("preset.edit_locked_tip"))
            else:
                rw.badge_state.setVisible(False)
                rw.btn_start_stop.setText(t("preset.action.start"))
                rw.btn_start_stop.setProperty("variant", "primary")
                rw.btn_start_stop.setEnabled(self._server_state != "stopping")
                rw.btn_edit.setEnabled(True)
                rw.btn_edit.setToolTip("")
            _repolish(rw.badge_state)
            _repolish(rw.btn_start_stop)

    # ---- Start / Stop / Switch / Edit ----
    def request_start_or_stop(
        self,
        preset_id: str,
        *,
        confirm_fn: Callable[[str, str], bool] | None = None,
    ) -> bool:
        """Start or stop a preset; confirms stopping active preset before switching."""
        if self._server_state == "stopping":
            return False
        preset = self._get_preset(preset_id)
        if preset is None:
            return False
        self._selected_preset_id = preset.id
        busy = self._server_state in {"running", "starting"}

        if busy and preset.id == self._active_preset_id:
            self.stop_requested.emit()
            return True

        if busy and self._active_preset_id and preset.id != self._active_preset_id:
            current = self._get_preset(self._active_preset_id)
            cur_name = current.name if current else self._active_preset_id
            if confirm_fn is not None:
                ok = bool(confirm_fn(cur_name, preset.name))
            else:
                reply = QMessageBox.question(
                    self,
                    self._i18n.tr("preset.switch.title"),
                    self._i18n.tr("preset.switch.body", current=cur_name, target=preset.name),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                ok = reply == QMessageBox.StandardButton.Yes
            if not ok:
                return False
            plan = self._derive_for_preset(preset)
            self._current_plan = plan
            self.switch_requested.emit(preset.id, plan)
            return True

        plan = self._derive_for_preset(preset)
        self._current_plan = plan
        # Commit _active_preset_id only AFTER start_server() succeeds (see MainWindow).
        self._pending_start_preset_id = preset.id
        self.start_requested.emit(plan)
        return True

    def create_editor_dialog(self, preset: LauncherPreset | None = None) -> PresetEditorDialog:
        dlg = PresetEditorDialog(
            self._i18n,
            preset=preset,
            models=self._models,
            devices=self._devices,
            executable=self._executable,
            host_ram_available_mib=self._host_ram_available_mib,
            default_heatmap_dir=self._default_heatmap_dir,
            dark_theme=self._dark_theme,
            parent=self,
        )
        dlg.refresh_devices_requested.connect(self.refresh_devices_requested.emit)
        return dlg

    def create_preset_wizard_dialog(self, *, allow_dxgi_fallback: bool = False) -> PresetWizardDialog:
        # Pass cached detected_gpus (or [] when absent) so opening the wizard never blocks
        # the UI thread with synchronous DXGI probing; live async updates arrive via set_detected_gpus().
        dlg = PresetWizardDialog(
            self._i18n,
            models=self._models,
            devices=self._devices,
            detected_gpus=list(self._detected_gpus),
            executable=self._executable,
            host_ram_available_mib=self._host_ram_available_mib,
            default_heatmap_dir=self._default_heatmap_dir,
            dark_theme=self._dark_theme,
            allow_dxgi_fallback=allow_dxgi_fallback,
            parent=self,
        )
        dlg.refresh_devices_requested.connect(self.refresh_devices_requested.emit)
        return dlg

    def _exec_dialog(self, dlg: QDialog) -> int:
        host = self.window()
        if hasattr(host, "exec_modal_dialog"):
            return int(host.exec_modal_dialog(dlg))
        return int(dlg.exec())

    def open_new_preset_wizard(self) -> LauncherPreset | None:
        dlg = self.create_preset_wizard_dialog()
        self._open_wizard = dlg
        try:
            accepted = self._exec_dialog(dlg) == PresetWizardDialog.DialogCode.Accepted
        finally:
            self._open_wizard = None
        if accepted and dlg.result_preset is not None:
            new_p = dlg.result_preset
            self._presets.append(new_p)
            self._selected_preset_id = new_p.id
            self._rebuild_preset_list()
            self._update_api_badge()
            self.presets_changed.emit(list(self._presets))
            return new_p
        return None

    def open_new_preset_dialog(self) -> LauncherPreset | None:
        return self.open_new_preset_wizard()

    def open_edit_preset_dialog(self, preset_id: str) -> LauncherPreset | None:
        if self._is_busy_state() and preset_id == self._active_preset_id:
            return None
        preset = self._get_preset(preset_id)
        if preset is None:
            return None
        dlg = self.create_editor_dialog(preset)
        if self._exec_dialog(dlg) == PresetEditorDialog.DialogCode.Accepted:
            if dlg.deleted:
                self._presets = [p for p in self._presets if p.id != preset.id]
                if self._selected_preset_id == preset.id:
                    self._selected_preset_id = self._presets[0].id if self._presets else ""
                if self._active_preset_id == preset.id:
                    self._active_preset_id = ""
                self._rebuild_preset_list()
                self._update_api_badge()
                self.presets_changed.emit(list(self._presets))
                return None
            if dlg.result_preset is not None:
                updated = dlg.result_preset
                for idx, item in enumerate(self._presets):
                    if item.id == preset.id:
                        self._presets[idx] = updated
                        break
                self._selected_preset_id = updated.id
                self._rebuild_preset_list()
                self._update_api_badge()
                self.presets_changed.emit(list(self._presets))
                return updated
        return None

    def _update_api_badge(self) -> None:
        self.lbl_api_url.setText(self.api_url())

    def retranslate(self) -> None:
        t = self._i18n.tr
        self.lbl_header_title.setText(t("preset.header.title"))
        self.lbl_header_sub.setText(t("preset.header.subtitle"))
        self.btn_new_preset.setText(t("preset.action.new"))
        self.lbl_empty_title.setText(t("preset.empty.title"))
        self.lbl_empty_desc.setText(t("preset.empty.desc"))
        self.btn_empty_new_wizard.setText(t("preset.empty.cta"))
        self.lbl_build_warn.setText(t("run.action.no_build"))
        self.lbl_card_logs.setText(t("run.card.logs"))
        self.btn_copy_api.setText(t("run.action.copy_api"))
        self.btn_diag_logs.setText(t("run.logs.diagnose"))
        self.btn_clear_logs.setText(t("run.logs.clear"))
        self._update_api_badge()
        self._rebuild_preset_list()
