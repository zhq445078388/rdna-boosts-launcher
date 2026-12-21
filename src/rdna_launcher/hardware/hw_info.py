"""Lightweight host CPU, OS, RAM, and free disk space queries (pure stdlib)."""
from __future__ import annotations

import os
import platform
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .sensors import read_host_memory


@dataclass
class HostInfo:
    os_name: str
    os_release: str
    os_version: str
    machine: str
    python_version: str
    cpu_count: int
    ram_total_bytes: int
    ram_available_bytes: int
    disk_free_bytes: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def disk_free_bytes(path: str | Path) -> int:
    """Return free bytes on the volume hosting `path` (walking up to existing ancestor)."""
    p = Path(path).expanduser().resolve()
    cur = p
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            return 0
        cur = parent
    try:
        return int(shutil.disk_usage(cur).free)
    except OSError:
        return 0


def collect_host_info(probe_paths: list[str | Path] | None = None) -> HostInfo:
    mem = read_host_memory()
    disk_map: dict[str, int] = {}
    for p in probe_paths or []:
        key = str(p)
        disk_map[key] = disk_free_bytes(p)
    return HostInfo(
        os_name=platform.system(),
        os_release=platform.release(),
        os_version=platform.version(),
        machine=platform.machine(),
        python_version=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        ram_total_bytes=mem.total_bytes if mem else 0,
        ram_available_bytes=mem.available_bytes if mem else 0,
        disk_free_bytes=disk_map,
    )
