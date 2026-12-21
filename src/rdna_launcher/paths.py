"""Path resolution for RDNA-Boosts Launcher (portable and repo modes)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV_DATA_DIR = "RDNA_LAUNCHER_DATA_DIR"


@dataclass(frozen=True)
class LauncherPaths:
    """Resolved root and mutable data directories."""

    repo_root: Path
    data_dir: Path

    @property
    def config_dir(self) -> Path:
        return self.data_dir / "config"

    @property
    def settings_file(self) -> Path:
        return self.config_dir / "settings.json"

    @property
    def presets_file(self) -> Path:
        return self.config_dir / "presets.json"

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "runtime"

    @property
    def python_dir(self) -> Path:
        return self.runtime_dir / "python"

    @property
    def repos_dir(self) -> Path:
        return self.data_dir / "repos"

    @property
    def builds_dir(self) -> Path:
        return self.data_dir / "builds"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def heatmaps_dir(self) -> Path:
        return self.data_dir / "heatmaps"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.config_dir,
            self.python_dir,
            self.repos_dir,
            self.builds_dir,
            self.models_dir,
            self.heatmaps_dir,
            self.logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, str]:
        return {
            "repo_root": str(self.repo_root),
            "data_dir": str(self.data_dir),
            "config_dir": str(self.config_dir),
            "settings_file": str(self.settings_file),
            "python_dir": str(self.python_dir),
            "repos_dir": str(self.repos_dir),
            "builds_dir": str(self.builds_dir),
            "models_dir": str(self.models_dir),
            "heatmaps_dir": str(self.heatmaps_dir),
            "logs_dir": str(self.logs_dir),
        }


def resolve_paths(cli_data_dir: str | Path | None = None) -> LauncherPaths:
    """Resolve repo_root and data_dir using precedence:
    cli_data_dir > RDNA_LAUNCHER_DATA_DIR > repo_root/.local-data
    """
    repo_root = Path(__file__).resolve().parents[2]
    if cli_data_dir is not None and str(cli_data_dir).strip():
        data_dir = Path(cli_data_dir).expanduser().resolve()
    else:
        env_val = os.environ.get(ENV_DATA_DIR, "").strip()
        if env_val:
            data_dir = Path(env_val).expanduser().resolve()
        else:
            data_dir = (repo_root / ".local-data").resolve()
    return LauncherPaths(repo_root=repo_root, data_dir=data_dir)
