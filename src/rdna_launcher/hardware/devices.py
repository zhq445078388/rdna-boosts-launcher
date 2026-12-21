"""Zero-VRAM ROCm/HIP device discovery via `llama-server.exe --list-devices`."""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_DEV_LINE_RE = re.compile(
    r"^\s*(?P<id>[A-Za-z][A-Za-z0-9_]*):\s*(?P<name>.+?)(?:\s*\((?P<detail>[^()]*)\))?\s*$"
)
_MEM_RE = re.compile(r"(?P<total>\d+)\s*MiB(?:,\s*(?P<free>\d+)\s*MiB\s*free)?", re.IGNORECASE)
_ARCH_RE = re.compile(r"\b(gfx\d{3,5})\b", re.IGNORECASE)


@dataclass
class HipDevice:
    id: str
    index: int
    name: str
    arch: str = ""
    vram_total_mib: int = 0
    vram_free_mib: int = 0
    raw_detail: str = ""

    def label(self) -> str:
        parts = []
        if self.vram_total_mib > 0:
            parts.append(f"{self.vram_total_mib / 1024:.1f} GiB")
        if self.arch:
            parts.append(self.arch)
        if self.id:
            parts.append(self.id)
        return f"{self.name} ({', '.join(parts)})" if parts else self.name

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["label"] = self.label()
        return d


def parse_list_devices_output(text: str) -> list[HipDevice]:
    """Parse `Available devices:` output from `llama-server.exe --list-devices`.

    Strictly extracts ROCm/HIP entries (ignoring non-HIP lines if present).
    """
    devices: list[HipDevice] = []
    started = False
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("available devices"):
            started = True
            continue
        if not started:
            continue
        if line.lower() in ("(none)", "none"):
            return []
        m = _DEV_LINE_RE.match(raw_line)
        if not m:
            continue
        dev_id = m.group("id")
        if not dev_id.upper().startswith(("ROCM", "HIP")):
            continue
        name = m.group("name").strip()
        detail = (m.group("detail") or "").strip()
        full_info = f"{name} ({detail})" if detail else name

        # Search VRAM across the entire line so trailing "(gfx1201)" never hides "(N MiB, M MiB free)"
        total_mib = 0
        free_mib = 0
        mem_m = _MEM_RE.search(full_info)
        if mem_m:
            total_mib = int(mem_m.group("total"))
            free_mib = int(mem_m.group("free")) if mem_m.group("free") else 0
            name = re.sub(r"\s*\([^()]*\d+\s*MiB[^()]*\)\s*", " ", name, flags=re.IGNORECASE).strip()

        arch = ""
        arch_m = _ARCH_RE.search(full_info)
        if arch_m:
            arch = arch_m.group(1).lower()
            name = re.sub(rf"\s*\({re.escape(arch_m.group(1))}\)\s*", " ", name, flags=re.IGNORECASE).strip()

        idx_m = re.search(r"(\d+)$", dev_id)
        index = int(idx_m.group(1)) if idx_m else len(devices)
        devices.append(
            HipDevice(
                id=dev_id,
                index=index,
                name=name,
                arch=arch,
                vram_total_mib=total_mib,
                vram_free_mib=free_mib,
                raw_detail=detail,
            )
        )
    return devices


def discover_hip_devices(
    llama_server_exe: str | Path,
    *,
    timeout: float = 15.0,
    env: dict[str, str] | None = None,
) -> list[HipDevice]:
    """Run `llama-server.exe --list-devices` (zero VRAM allocation) and parse HIP GPUs."""
    exe = Path(llama_server_exe)
    if not exe.is_file():
        return []
    merged_env = os.environ.copy()
    if env:
        merged_env.update({str(k): str(v) for k, v in env.items()})
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": max(2.0, float(timeout)),
        "env": merged_env,
        "cwd": str(exe.parent),
    }
    if os.name == "nt":
        kwargs["creationflags"] = _CREATE_NO_WINDOW
    try:
        proc = subprocess.run([str(exe), "--list-devices"], **kwargs)
    except (OSError, subprocess.SubprocessError):
        return []
    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    return parse_list_devices_output(combined)
