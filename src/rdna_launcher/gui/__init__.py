"""Native Windows PySide6 desktop GUI package for RDNA-Boosts Launcher."""
from __future__ import annotations

__all__ = ["run_gui"]


def run_gui(paths=None) -> int:
    from .app import run_gui as _run_gui

    return _run_gui(paths)
