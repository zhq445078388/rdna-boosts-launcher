"""Atomic JSON settings persistence for RDNA-Boosts Launcher."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_LANGUAGES = frozenset({"zh", "en"})
VALID_THEMES = frozenset({"dark", "light", "system"})
DEFAULT_DOWNLOAD_MIRROR = "https://huggingface.co"
VALID_DOWNLOAD_MIRRORS = frozenset({
    "https://huggingface.co",
    "https://hf-mirror.com",
})


@dataclass
class LauncherSettings:
    """User-editable launcher settings stored at <data_dir>/config/settings.json."""

    model_roots: list[str] = field(default_factory=list)
    active_build_id: str = ""
    custom_bin_dirs: list[str] = field(default_factory=list)
    language: str = "zh"
    theme: str = "dark"
    minimize_to_tray: bool = True
    start_minimized: bool = False
    proxy_enabled: bool = False
    proxy_url: str = ""
    download_mirror: str = DEFAULT_DOWNLOAD_MIRROR
    server_host: str = "127.0.0.1"
    server_port: int = 8080
    last_run_config: dict[str, Any] = field(default_factory=dict)
    toolchain_sources: dict[str, Any] = field(default_factory=dict)

    def normalize(self) -> "LauncherSettings":
        """Sanitize loaded or edited fields into valid ranges/types."""
        self.model_roots = [str(p).strip() for p in (self.model_roots or []) if str(p).strip()]
        self.custom_bin_dirs = [str(p).strip() for p in (self.custom_bin_dirs or []) if str(p).strip()]
        self.active_build_id = str(self.active_build_id or "").strip()
        lang = str(self.language or "zh").strip().lower()
        self.language = lang if lang in VALID_LANGUAGES else "zh"
        theme = str(self.theme or "dark").strip().lower()
        self.theme = theme if theme in VALID_THEMES else "dark"
        self.minimize_to_tray = bool(self.minimize_to_tray)
        self.start_minimized = bool(self.start_minimized)
        self.proxy_enabled = bool(self.proxy_enabled)
        self.proxy_url = str(self.proxy_url or "").strip()
        mirror = str(self.download_mirror or DEFAULT_DOWNLOAD_MIRROR).strip().rstrip("/")
        self.download_mirror = mirror if mirror in VALID_DOWNLOAD_MIRRORS else DEFAULT_DOWNLOAD_MIRROR
        self.server_host = str(self.server_host or "127.0.0.1").strip() or "127.0.0.1"
        try:
            port = int(self.server_port)
        except (TypeError, ValueError):
            port = 8080
        self.server_port = port if 1 <= port <= 65535 else 8080
        if not isinstance(self.last_run_config, dict):
            self.last_run_config = {}
        if not isinstance(self.toolchain_sources, dict):
            self.toolchain_sources = {}
        return self

    def effective_proxy(self) -> str:
        """Return configured proxy URL only when explicitly enabled."""
        if self.proxy_enabled and self.proxy_url:
            return self.proxy_url
        return ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LauncherSettings":
        if not isinstance(data, dict):
            return cls()
        known = {
            "model_roots": data.get("model_roots", []),
            "active_build_id": data.get("active_build_id", ""),
            "custom_bin_dirs": data.get("custom_bin_dirs", []),
            "language": data.get("language", "zh"),
            "theme": data.get("theme", "dark"),
            "minimize_to_tray": data.get("minimize_to_tray", True),
            "start_minimized": data.get("start_minimized", False),
            "proxy_enabled": data.get("proxy_enabled", False),
            "proxy_url": data.get("proxy_url", ""),
            "download_mirror": data.get("download_mirror", DEFAULT_DOWNLOAD_MIRROR),
            "server_host": data.get("server_host", "127.0.0.1"),
            "server_port": data.get("server_port", 8080),
            "last_run_config": data.get("last_run_config", {}),
            "toolchain_sources": data.get("toolchain_sources", {}),
        }
        return cls(**known).normalize()


def load_settings(path: Path) -> LauncherSettings:
    """Load settings from JSON file; returns defaults if missing or unreadable."""
    try:
        if not path.is_file():
            return LauncherSettings()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return LauncherSettings.from_dict(raw)
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return LauncherSettings()


def save_settings(path: Path, settings: LauncherSettings) -> Path:
    """Atomically write settings JSON via temp file + os.replace."""
    settings.normalize()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(settings.to_dict(), indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".settings-",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path
