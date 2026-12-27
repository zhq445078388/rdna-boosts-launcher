"""Modern Windows 11 Fluent-inspired QSS themes and DWM titlebar integration."""
from __future__ import annotations

import ctypes
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path

from PySide6.QtWidgets import QWidget

_CHECKMARK_PNG_CACHE: str | None = None


def _ensure_checkmark_icon_url() -> str:
    """Create a cached 16x16 anti-aliased white checkmark PNG for QCheckBox QSS."""
    global _CHECKMARK_PNG_CACHE
    if _CHECKMARK_PNG_CACHE is not None and Path(_CHECKMARK_PNG_CACHE).is_file():
        return Path(_CHECKMARK_PNG_CACHE).as_posix()
    size = 16
    # Draw anti-aliased checkmark polyline (3.0, 8.2) -> (6.6, 11.8) -> (13.0, 4.4)
    segs = (((3.0, 8.2), (6.6, 11.8)), ((6.6, 11.8), (13.0, 4.4)))
    half_w = 1.05
    raw = bytearray()
    for y in range(size):
        raw.append(0)
        py = y + 0.5
        for x in range(size):
            px = x + 0.5
            best_d = 999.0
            for (x1, y1), (x2, y2) in segs:
                dx, dy = x2 - x1, y2 - y1
                denom = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / denom))
                cx, cy = x1 + t * dx, y1 + t * dy
                d = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
                if d < best_d:
                    best_d = d
            alpha = max(0.0, min(1.0, (half_w + 0.55 - best_d) / 1.0))
            raw.extend((255, 255, 255, int(round(alpha * 255))))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + _chunk(b"IEND", b"")
    )
    tmp_path: str | None = None
    try:
        tmp_dir = Path(tempfile.gettempdir())
        out_path = tmp_dir / "rdna_launcher_checkmark_16_v1.png"
        if not out_path.is_file() or out_path.read_bytes() != png_bytes:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(tmp_dir),
                prefix="rdna_launcher_ck_",
                suffix=".png",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                fh.write(png_bytes)
                fh.flush()
            os.replace(tmp_path, out_path)
            tmp_path = None
        _CHECKMARK_PNG_CACHE = str(out_path)
        return out_path.as_posix()
    except OSError:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        return ""

DARK_PALETTE = {
    "window": "#12151A",
    "sidebar": "#171B22",
    "card": "#1D222B",
    "card_alt": "#222834",
    "input": "#141820",
    "border": "#2B3340",
    "border_strong": "#3B4657",
    "accent": "#E5483B",
    "accent_hover": "#F0584B",
    "accent_pressed": "#C9392D",
    "accent_soft": "#3B1E1E",
    "secondary": "#38BDF8",
    "secondary_soft": "#162C3B",
    "info": "#60A5FA",
    "ok": "#22C55E",
    "ok_soft": "#143022",
    "warn": "#F59E0B",
    "warn_soft": "#332613",
    "error": "#EF4444",
    "error_soft": "#3A1A1D",
    "text": "#F1F5F9",
    "text_secondary": "#CBD5E1",
    "muted": "#94A3B8",
    "console_bg": "#0D1117",
    "console_text": "#E2E8F0",
    "selection": "#2A394D",
    "dialog_bg": "#1C2330",
    "dialog_header": "#232C3D",
    "dialog_footer": "#171D28",
    "dialog_border": "#4A5972",
    "backdrop": "rgba(5, 8, 14, 175)",
}

LIGHT_PALETTE = {
    "window": "#F4F6F9",
    "sidebar": "#EBEEF3",
    "card": "#FFFFFF",
    "card_alt": "#F8FAFC",
    "input": "#FFFFFF",
    "border": "#D8DEE9",
    "border_strong": "#BCC6D6",
    "accent": "#D93829",
    "accent_hover": "#E5483B",
    "accent_pressed": "#B82B1E",
    "accent_soft": "#FCEBE9",
    "secondary": "#0284C7",
    "secondary_soft": "#E0F2FE",
    "info": "#2563EB",
    "ok": "#16A34A",
    "ok_soft": "#DCFCE7",
    "warn": "#D97706",
    "warn_soft": "#FEF3C7",
    "error": "#DC2626",
    "error_soft": "#FEE2E2",
    "text": "#0F172A",
    "text_secondary": "#334155",
    "muted": "#475569",
    "console_bg": "#F8FAFC",
    "console_text": "#1E293B",
    "selection": "#DBEAFE",
    "dialog_bg": "#FFFFFF",
    "dialog_header": "#EFF3F9",
    "dialog_footer": "#F5F7FB",
    "dialog_border": "#94A3B8",
    "backdrop": "rgba(15, 23, 42, 100)",
}


def _build_qss(p: dict[str, str]) -> str:
    check_url = _ensure_checkmark_icon_url()
    if check_url:
        check_image_css = f'image: url("{check_url}");'
    else:
        check_image_css = f"border: 4px solid {p['accent']}; background-color: #FFFFFF;"
    return f"""
QWidget {{
    color: {p["text"]};
    font-family: "Segoe UI Variable", "Segoe UI", "Microsoft YaHei UI", sans-serif;
    font-size: 13px;
}}

QMainWindow, QDialog, QWidget#centralRoot {{
    background-color: {p["window"]};
}}

/* Elevated modal dialogs & dimmed backdrop for unmistakable visual separation */
QDialog#setupWizardDialog, QDialog#presetEditorDialog, QDialog#presetWizardDialog {{
    background-color: {p["dialog_bg"]};
    border: 1px solid {p["dialog_border"]};
}}

QFrame#wizardHeader {{
    background-color: {p["dialog_header"]};
    border-top: 3px solid {p["accent"]};
    border-bottom: 1px solid {p["dialog_border"]};
}}

QFrame#wizardFooter {{
    background-color: {p["dialog_footer"]};
    border-top: 1px solid {p["border_strong"]};
}}

QWidget#modalBackdrop {{
    background-color: {p["backdrop"]};
}}

QScrollArea {{
    background: transparent;
    border: none;
}}

QScrollArea > QWidget > QWidget {{
    background: transparent;
}}

/* Sidebar */
QFrame#sidebar {{
    background-color: {p["sidebar"]};
    border-right: 1px solid {p["border"]};
}}

QLabel#brandTitle {{
    font-size: 15px;
    font-weight: 700;
    color: {p["text"]};
    letter-spacing: 0.2px;
}}

QLabel#brandSubtitle {{
    font-size: 11px;
    color: {p["muted"]};
}}

QPushButton#navButton {{
    text-align: left;
    padding: 10px 10px;
    border-radius: 8px;
    border: 1px solid transparent;
    background: transparent;
    color: {p["text_secondary"]};
    font-size: 13px;
    font-weight: 500;
}}

QPushButton#navButton:hover {{
    background-color: {p["card"]};
    color: {p["text"]};
}}

QPushButton#navButton[active="true"] {{
    background-color: {p["accent_soft"]};
    border: 1px solid {p["accent"]};
    color: {p["text"]};
    font-weight: 600;
}}

/* Top Bar */
QFrame#topBar {{
    background-color: {p["sidebar"]};
    border-bottom: 1px solid {p["border"]};
}}

QLabel#pageTitle {{
    font-size: 18px;
    font-weight: 700;
    color: {p["text"]};
}}

QLabel#pageSubtitle {{
    font-size: 12px;
    color: {p["muted"]};
}}

/* Cards */
QFrame[card="true"] {{
    background-color: {p["card"]};
    border: 1px solid {p["border"]};
    border-radius: 10px;
}}

QFrame[subcard="true"] {{
    background-color: {p["card_alt"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
}}

QLabel#cardTitle {{
    font-size: 13px;
    font-weight: 700;
    color: {p["text"]};
}}

QLabel#mutedLabel {{
    color: {p["muted"]};
    font-size: 12px;
}}

QLabel#warningLabel {{
    color: {p["warn"]};
    font-size: 12px;
    font-weight: 500;
}}

QLabel#errorLabel {{
    color: {p["error"]};
    font-size: 12px;
    font-weight: 600;
}}

QLabel#okLabel {{
    color: {p["ok"]};
    font-size: 12px;
    font-weight: 600;
}}

QLabel#accentLabel {{
    color: {p["secondary"]};
    font-size: 12px;
    font-weight: 600;
}}

/* Pill badges (both QLabel and clickable top-bar QPushButton) */
QLabel[pill="true"], QPushButton[pill="true"] {{
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid {p["border"]};
    background-color: {p["card_alt"]};
    color: {p["text_secondary"]};
}}

QLabel[pill="ok"], QPushButton[pill="ok"] {{
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid {p["ok"]};
    background-color: {p["ok_soft"]};
    color: {p["ok"]};
}}

QLabel[pill="warn"], QPushButton[pill="warn"] {{
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid {p["warn"]};
    background-color: {p["warn_soft"]};
    color: {p["warn"]};
}}

QLabel[pill="error"], QPushButton[pill="error"] {{
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid {p["error"]};
    background-color: {p["error_soft"]};
    color: {p["error"]};
}}

QLabel[pill="info"], QPushButton[pill="info"] {{
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid {p["secondary"]};
    background-color: {p["secondary_soft"]};
    color: {p["secondary"]};
}}

QLabel[pill="accent"], QPushButton[pill="accent"] {{
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid {p["accent"]};
    background-color: {p["accent_soft"]};
    color: {p["accent"]};
}}

QPushButton[pill="true"]:hover, QPushButton[pill="ok"]:hover, QPushButton[pill="warn"]:hover,
QPushButton[pill="error"]:hover, QPushButton[pill="info"]:hover, QPushButton[pill="accent"]:hover {{
    border-color: {p["text"]};
}}

/* Buttons */
QPushButton {{
    background-color: {p["card_alt"]};
    border: 1px solid {p["border_strong"]};
    border-radius: 7px;
    padding: 6px 14px;
    color: {p["text"]};
    font-weight: 500;
}}

QPushButton:hover {{
    border-color: {p["secondary"]};
    background-color: {p["card"]};
}}

QPushButton:pressed {{
    background-color: {p["input"]};
}}

QPushButton:disabled {{
    color: {p["muted"]};
    border-color: {p["border"]};
    background-color: {p["input"]};
}}

QPushButton[variant="primary"] {{
    background-color: {p["accent"]};
    border: 1px solid {p["accent"]};
    color: #FFFFFF;
    font-weight: 700;
    padding: 8px 18px;
}}

QPushButton[variant="primary"]:hover {{
    background-color: {p["accent_hover"]};
    border-color: {p["accent_hover"]};
}}

QPushButton[variant="primary"]:pressed {{
    background-color: {p["accent_pressed"]};
    border-color: {p["accent_pressed"]};
}}

QPushButton[variant="primary"]:disabled {{
    background-color: {p["border"]};
    border-color: {p["border"]};
    color: {p["muted"]};
}}

QPushButton[variant="secondary"] {{
    background-color: {p["secondary_soft"]};
    border: 1px solid {p["secondary"]};
    color: {p["secondary"]};
    font-weight: 600;
}}

QPushButton[variant="danger"] {{
    background-color: {p["error_soft"]};
    border: 1px solid {p["error"]};
    color: {p["error"]};
    font-weight: 600;
}}

QPushButton[variant="preset"] {{
    padding: 6px 10px;
    font-size: 12px;
    border-radius: 6px;
}}

QPushButton[variant="preset"][active="true"] {{
    background-color: {p["accent_soft"]};
    border: 1px solid {p["accent"]};
    color: {p["text"]};
    font-weight: 700;
}}

/* Quick-pick env chips */
QPushButton[variant="chip"] {{
    background-color: {p["card_alt"]};
    border: 1px solid {p["border_strong"]};
    border-radius: 6px;
    padding: 3px 9px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11px;
    font-weight: 500;
    color: {p["text_secondary"]};
}}

QPushButton[variant="chip"]:hover {{
    border-color: {p["secondary"]};
    color: {p["text"]};
}}

QPushButton[variant="chip"][tone="pr"] {{
    border: 1px dashed {p["warn"]};
}}

QPushButton[variant="chip"][active="true"] {{
    background-color: {p["secondary_soft"]};
    border: 1px solid {p["secondary"]};
    color: {p["text"]};
}}

/* Collapsible section header */
QPushButton[variant="disclosure"] {{
    background-color: transparent;
    border: none;
    padding: 2px 0px;
    text-align: left;
    font-size: 13px;
    font-weight: 700;
    color: {p["text"]};
}}

QPushButton[variant="disclosure"]:hover {{
    color: {p["secondary"]};
    background-color: transparent;
}}

QPushButton[variant="ghost"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 2px 6px;
    color: {p["muted"]};
    font-weight: 600;
}}

QPushButton[variant="ghost"]:hover {{
    border-color: {p["error"]};
    color: {p["error"]};
    background-color: {p["error_soft"]};
}}

QLineEdit[mono="true"] {{
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 12px;
}}

QLineEdit[invalid="true"], QLineEdit[invalid="true"]:focus {{
    border: 1px solid {p["error"]};
    background-color: {p["error_soft"]};
}}

/* Inputs */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {p["input"]};
    border: 1px solid {p["border"]};
    border-radius: 6px;
    padding: 5px 10px;
    min-height: 22px;
    color: {p["text"]};
    selection-background-color: {p["selection"]};
}}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {p["secondary"]};
}}

QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: {p["muted"]};
    background-color: {p["card_alt"]};
}}

QComboBox::drop-down {{
    border: none;
    width: 24px;
}}

QComboBox QAbstractItemView {{
    background-color: {p["card"]};
    border: 1px solid {p["border_strong"]};
    selection-background-color: {p["selection"]};
    color: {p["text"]};
    outline: 0;
}}

QCheckBox {{
    spacing: 8px;
    color: {p["text"]};
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 2px solid {p["border_strong"]};
    background-color: {p["input"]};
}}

QCheckBox::indicator:hover {{
    border-color: {p["accent"]};
}}

QCheckBox:disabled {{
    color: {p["muted"]};
}}

QCheckBox::indicator:disabled {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 2px solid {p["border"]};
    background-color: {p["card_alt"]};
}}

QCheckBox::indicator:checked {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 2px solid {p["accent"]};
    background-color: {p["accent"]};
    {check_image_css}
}}

QCheckBox::indicator:checked:disabled {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 2px solid {p["muted"]};
    background-color: {p["muted"]};
    {check_image_css if check_url else f"border: 4px solid {p['muted']}; background-color: {p['card_alt']};"}
}}

/* Progress bars */
QProgressBar {{
    background-color: {p["input"]};
    border: 1px solid {p["border"]};
    border-radius: 5px;
    text-align: center;
    font-size: 11px;
    font-weight: 600;
    min-height: 14px;
    color: {p["text"]};
}}

QProgressBar::chunk {{
    background-color: {p["secondary"]};
    border-radius: 4px;
}}

QProgressBar[mini="true"] {{
    min-height: 8px;
    max-height: 10px;
    border-radius: 4px;
    border: 1px solid {p["border"]};
}}

QProgressBar[tone="ok"]::chunk {{
    background-color: {p["ok"]};
}}

QProgressBar[tone="warn"]::chunk {{
    background-color: {p["warn"]};
}}

QProgressBar[tone="error"]::chunk {{
    background-color: {p["error"]};
}}

QProgressBar[tone="info"]::chunk {{
    background-color: {p["info"]};
}}

QProgressBar[tone="accent"]::chunk {{
    background-color: {p["accent"]};
}}

/* Monospace consoles */
QPlainTextEdit {{
    background-color: {p["console_bg"]};
    color: {p["console_text"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
    padding: 8px;
    font-family: "Cascadia Code", "JetBrains Mono", "Consolas", monospace;
    font-size: 12px;
    selection-background-color: {p["selection"]};
}}

/* Tables & Lists */
QTableWidget, QListWidget {{
    background-color: {p["input"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
    gridline-color: {p["border"]};
    alternate-background-color: {p["card_alt"]};
    color: {p["text"]};
    outline: 0;
}}

QTableWidget::item, QListWidget::item {{
    padding: 6px 8px;
}}

QTableWidget::item:selected, QListWidget::item:selected {{
    background-color: {p["selection"]};
    color: {p["text"]};
}}

QHeaderView::section {{
    background-color: {p["card_alt"]};
    color: {p["muted"]};
    border: none;
    border-bottom: 1px solid {p["border"]};
    border-right: 1px solid {p["border"]};
    padding: 7px 10px;
    font-size: 12px;
    font-weight: 600;
}}

QTableCornerButton::section {{
    background-color: {p["card_alt"]};
    border: none;
    border-bottom: 1px solid {p["border"]};
}}

/* Splitters */
QSplitter::handle {{
    background-color: {p["border"]};
    margin: 4px;
    border-radius: 2px;
}}

QSplitter::handle:horizontal {{
    width: 3px;
}}

QSplitter::handle:vertical {{
    height: 3px;
}}

/* Scrollbars */
QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background: {p["border_strong"]};
    border-radius: 4px;
    min-height: 28px;
}}

QScrollBar::handle:vertical:hover {{
    background: {p["muted"]};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 9px;
    margin: 2px;
}}

QScrollBar::handle:horizontal {{
    background: {p["border_strong"]};
    border-radius: 4px;
    min-width: 28px;
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
    width: 0px;
}}

/* Tabs & Tooltips & Menus */
QTabWidget::pane {{
    border: 1px solid {p["border"]};
    border-radius: 8px;
    background-color: transparent;
    padding: 8px 4px 4px 4px;
    top: -1px;
}}

QTabBar::tab {{
    background-color: {p["card_alt"]};
    color: {p["muted"]};
    border: 1px solid {p["border"]};
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 8px 18px;
    margin-right: 4px;
    font-weight: 600;
}}

QTabBar::tab:selected {{
    background-color: {p["card"]};
    color: {p["text"]};
    border-bottom: 2px solid {p["accent"]};
}}

QTabBar::tab:hover:!selected {{
    background-color: {p["selection"]};
    color: {p["text"]};
}}

QRadioButton {{
    spacing: 8px;
    color: {p["text"]};
    font-weight: 600;
}}

QRadioButton::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 10px;
    border: 2px solid {p["border_strong"]};
    background-color: {p["input"]};
}}

QRadioButton::indicator:hover {{
    border-color: {p["accent"]};
}}

QRadioButton:disabled {{
    color: {p["muted"]};
}}

QRadioButton::indicator:disabled {{
    width: 16px;
    height: 16px;
    border-radius: 10px;
    border: 2px solid {p["border"]};
    background-color: {p["card_alt"]};
}}

QRadioButton::indicator:checked {{
    width: 16px;
    height: 16px;
    border-radius: 10px;
    border: 2px solid {p["accent"]};
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
        stop:0.0 #FFFFFF,
        stop:0.38 #FFFFFF,
        stop:0.44 {p["accent"]},
        stop:1.0 {p["accent"]}
    );
}}

QRadioButton::indicator:checked:disabled {{
    width: 16px;
    height: 16px;
    border-radius: 10px;
    border: 2px solid {p["muted"]};
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
        stop:0.0 {p["card_alt"]},
        stop:0.38 {p["card_alt"]},
        stop:0.44 {p["muted"]},
        stop:1.0 {p["muted"]}
    );
}}

QPushButton[variant="segment"] {{
    background-color: {p["card_alt"]};
    border: 1px solid {p["border_strong"]};
    color: {p["text"]};
    padding: 7px 14px;
    border-radius: 7px;
    font-weight: 600;
}}

QPushButton[variant="segment"][active="true"] {{
    background-color: {p["accent"]};
    border-color: {p["accent"]};
    color: #FFFFFF;
}}

QPushButton[variant="segment"][tone="uncensored"][active="true"] {{
    background-color: #D97706;
    border-color: #D97706;
    color: #FFFFFF;
}}

QFrame[banner="true"] {{
    background-color: {p["card_alt"]};
    border: 1px solid {p["accent"]};
    border-radius: 8px;
}}

QFrame[readyBanner="true"] {{
    background-color: {p["ok_soft"]};
    border: 1px solid {p["ok"]};
    border-radius: 8px;
}}

QFrame[verdictBanner="ok"] {{
    background-color: {p["ok_soft"]};
    border: 1px solid {p["ok"]};
    border-radius: 8px;
}}

QFrame[verdictBanner="warn"] {{
    background-color: {p["warn_soft"]};
    border: 1px solid {p["warn"]};
    border-radius: 8px;
}}

QFrame[verdictBanner="error"] {{
    background-color: {p["error_soft"]};
    border: 1px solid {p["error"]};
    border-radius: 8px;
}}

QLabel#verdictTitle {{
    font-size: 14px;
    font-weight: 700;
    color: {p["text"]};
}}

QLabel#verdictAdvice {{
    font-size: 12px;
    color: {p["text_secondary"]};
}}

QFrame[onboardingRow="done"] {{
    background-color: {p["card_alt"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
}}

QFrame[onboardingRow="current"] {{
    background-color: {p["accent_soft"]};
    border: 1px solid {p["accent"]};
    border-radius: 8px;
}}

QFrame[onboardingRow="pending"] {{
    background-color: {p["card_alt"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
}}

QLabel[stepState="done"] {{
    color: {p["ok"]};
    font-size: 14px;
    font-weight: 700;
}}

QLabel[stepState="current"] {{
    color: {p["accent"]};
    font-size: 14px;
    font-weight: 700;
}}

QLabel[stepState="pending"] {{
    color: {p["muted"]};
    font-size: 14px;
    font-weight: 600;
}}

QFrame[subcard="guide"] {{
    background-color: {p["card_alt"]};
    border: 1px dashed {p["border_strong"]};
    border-radius: 8px;
}}

QPlainTextEdit[guide="true"] {{
    background-color: {p["console_bg"]};
    border: 1px solid {p["border"]};
    border-radius: 6px;
    color: {p["console_text"]};
    font-family: "Cascadia Code", "JetBrains Mono", "Consolas", monospace;
    font-size: 11.5px;
    padding: 6px 8px;
}}

QToolTip {{
    background-color: {p["card"]};
    color: {p["text"]};
    border: 1px solid {p["border_strong"]};
    border-radius: 5px;
    padding: 5px 8px;
}}

QMenu {{
    background-color: {p["card"]};
    color: {p["text"]};
    border: 1px solid {p["border_strong"]};
    border-radius: 8px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 18px;
    border-radius: 5px;
}}

QMenu::item:selected {{
    background-color: {p["selection"]};
}}

QMenu::separator {{
    height: 1px;
    background: {p["border"]};
    margin: 4px 8px;
}}
"""


DARK_QSS: str = _build_qss(DARK_PALETTE)
LIGHT_QSS: str = _build_qss(LIGHT_PALETTE)


def get_stylesheet(theme: str) -> str:
    """Return the QSS stylesheet for 'dark' or 'light' (defaults to dark)."""
    return LIGHT_QSS if str(theme).lower() == "light" else DARK_QSS


def apply_win11_titlebar_theme(widget: QWidget, dark: bool) -> bool:
    """Request Windows 10/11 immersive dark/light titlebar via DwmSetWindowAttribute.

    Safe no-op on non-Windows platforms or offscreen Qt surfaces.
    """
    if sys.platform != "win32":
        return False
    try:
        from PySide6.QtGui import QGuiApplication

        if QGuiApplication.platformName().lower() in {"offscreen", "minimal"}:
            return False
        hwnd = int(widget.winId())
        if not hwnd:
            return False
        dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
        dwmapi.DwmSetWindowAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        dwmapi.DwmSetWindowAttribute.restype = ctypes.c_long
        value = ctypes.c_int(1 if dark else 0)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (Win11 / Win10 1903)
            hr = dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_uint(attr),
                ctypes.byref(value),
                ctypes.sizeof(value),
            )
            if hr == 0:
                return True
        return False
    except Exception:
        return False
