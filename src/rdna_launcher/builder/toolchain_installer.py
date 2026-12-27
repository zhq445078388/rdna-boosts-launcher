"""Pure-stdlib automated build toolchain installer and ROCm version manager.

Installs isolated build dependencies under ``<DataDir>\\toolchain\\`` without
modifying system PATH or touching any existing system Python installation:
  1. MinGit (64-bit official zip from git-for-windows, SHA-256 verified)
  2. Toolchain Python (isolated Python 3.11.9 embeddable + site + pip/setuptools/wheel)
  3. CMake & Ninja (installed into toolchain Python via pip)
  4. ROCm (TheRock) Python SDK (default pinned to 10.0.0 stable + ``rocm-sdk init``)
  5. Visual Studio 2022 Build Tools + Windows SDK (official installer via UAC runas)

Also provides PEP 503 ROCm version discovery, in-place switching, and rollback.
100% pure Python standard library (zero PySide6 or third-party imports).
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
import itertools
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import subprocess
import threading
import time
from typing import Any, Callable, Literal, Sequence
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

from ..core.procman import _CREATE_NO_WINDOW, _tree_kill_pid
from ..hardware.rocm_runtime import sha256_file
from ..models.downloader import (
    _build_opener,
    _parse_content_range,
    query_free_disk_bytes,
    required_download_bytes,
)
from .patches import _redact_credentials
from .toolchain import ToolchainReport, detect_toolchain

# ---------------------------------------------------------------------------
# Public Constants & Defaults
# ---------------------------------------------------------------------------

ComponentId = Literal[
    "mingit",
    "toolchain_python",
    "cmake_ninja",
    "rocm_sdk",
    "vs_buildtools",
]
InstallOutcomeStatus = Literal[
    "succeeded",
    "succeeded_reboot_required",
    "cancelled",
    "uac_cancelled",
    "failed",
]
RocmChannel = Literal["stable", "nightly"]

INSTALL_ORDER: tuple[ComponentId, ...] = (
    "mingit",
    "toolchain_python",
    "cmake_ninja",
    "rocm_sdk",
    "vs_buildtools",
)

DEFAULT_ROCM_VERSION = "10.0.0"
DEFAULT_PYTHON_VERSION = "3.11.9"
DEFAULT_PYTHON_EMBED_URL = (
    f"https://www.python.org/ftp/python/{DEFAULT_PYTHON_VERSION}/"
    f"python-{DEFAULT_PYTHON_VERSION}-embed-amd64.zip"
)
# SHA-256 for python-3.11.9-embed-amd64.zip. python.org publishes only MD5
# (6d9aa08531d48fcc261ba667e2df17c4) for this file; the SHA-256 below was computed
# from an official download whose MD5 matched that published value.
DEFAULT_PYTHON_EMBED_SHA256 = "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b"
DEFAULT_GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

ROCM_STABLE_INDEX_URL = "https://stable.repo.amd.com/rocm/whl-next/"
ROCM_NIGHTLY_INDEX_URL = "https://nightly.repo.amd.com/rocm/whl-next/"
PYPI_SIMPLE_URL = "https://pypi.org/simple"

MINGIT_RELEASES_API_URL = "https://api.github.com/repos/git-for-windows/git/releases/latest"
VS_BUILDTOOLS_URL = "https://aka.ms/vs/17/release/vs_BuildTools.exe"
VS_BUILDTOOLS_ARGS: tuple[str, ...] = (
    "--passive",
    "--wait",
    "--norestart",
    "--add",
    "Microsoft.VisualStudio.Workload.VCTools",
    "--includeRecommended",
)

# Win32 ShellExecuteExW & process constants
SEE_MASK_NOCLOSEPROCESS = 0x00000040
SEE_MASK_NOASYNC = 0x00000100
SW_SHOWNORMAL = 1
ERROR_CANCELLED = 1223
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102
VS_EXIT_SUCCESS = 0
VS_EXIT_REBOOT_REQUIRED = 3010

# Conservative size & time estimates for pre-install summary (bytes / minutes)
_COMPONENT_ESTIMATES: dict[ComponentId, dict[str, Any]] = {
    "mingit": {
        "download_bytes": 40 * 1024 * 1024,
        "disk_bytes": 110 * 1024 * 1024,
        "minutes": 0.5,
        "requires_admin": False,
        "stage_key": "toolchain.component.mingit",
    },
    "toolchain_python": {
        "download_bytes": 18 * 1024 * 1024,
        "disk_bytes": 80 * 1024 * 1024,
        "minutes": 0.5,
        "requires_admin": False,
        "stage_key": "toolchain.component.toolchain_python",
    },
    "cmake_ninja": {
        "download_bytes": 45 * 1024 * 1024,
        "disk_bytes": 120 * 1024 * 1024,
        "minutes": 0.5,
        "requires_admin": False,
        "stage_key": "toolchain.component.cmake_ninja",
    },
    "rocm_sdk": {
        "download_bytes": 2200 * 1024 * 1024,
        "disk_bytes": 6500 * 1024 * 1024,
        "minutes": 5.0,
        "requires_admin": False,
        "stage_key": "toolchain.component.rocm_sdk",
    },
    "vs_buildtools": {
        "download_bytes": 1800 * 1024 * 1024,
        "disk_bytes": 6500 * 1024 * 1024,
        "minutes": 6.0,
        "requires_admin": True,
        "stage_key": "toolchain.component.vs_buildtools",
    },
}

_CHUNK_SIZE = 512 * 1024  # 512 KiB
_PROGRESS_INTERVAL_S = 0.15
_USER_AGENT = "rdna-boosts-launcher/0.1"
_GFX_ARCH_RE = re.compile(r"^gfx[0-9a-f]+$")
_SHA256_HEX_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{64})(?![0-9a-fA-F])")
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_PEP440_VERSION_RE = re.compile(
    r"""^\s*v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?P<pre>
        [-_\.]?
        (?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)
        [-_\.]?
        (?P<pre_n>[0-9]+)?
    )?
    (?P<post>
        (?:-(?P<post_n1>[0-9]+))
        |
        (?:
            [-_\.]?
            (?P<post_l>post|rev|r)
            [-_\.]?
            (?P<post_n2>[0-9]+)?
        )
    )?
    (?P<dev>
        [-_\.]?
        (?P<dev_l>dev)
        [-_\.]?
        (?P<dev_n>[0-9]+)?
    )?
    (?:\+(?P<local>[a-z0-9]+(?:[-_\.][a-z0-9]+)*))?
    \s*$""",
    re.VERBOSE | re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ToolchainInstallError(RuntimeError):
    """Base error for automated toolchain installation or ROCm version changes."""


class ChecksumMismatchError(ToolchainInstallError):
    """Raised when a required SHA-256 digest is missing or does not match."""


class InstallCancelledError(ToolchainInstallError):
    """Raised when installation is cancelled via ``cancel_event``."""


class UacCancelledError(ToolchainInstallError):
    """Raised when the user declines Windows UAC elevation (ERROR_CANCELLED 1223)."""


class DiskSpaceError(ToolchainInstallError):
    """Raised when free disk space is insufficient for the planned installation."""


# ---------------------------------------------------------------------------
# Data Models & Callbacks
# ---------------------------------------------------------------------------

@dataclass
class InstallComponentPlan:
    """Planned installation item for a single toolchain component."""

    id: ComponentId
    already_installed: bool
    skip_reason: str = ""
    estimated_download_bytes: int = 0
    estimated_disk_bytes: int = 0
    estimated_minutes: float = 0.0
    requires_admin: bool = False
    stage_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InstallPlan:
    """Complete pre-flight installation plan for U2 confirmation & execution."""

    data_dir: str
    toolchain_dir: str
    gpu_archs: list[str]
    rocm_version: str
    components: list[InstallComponentPlan]
    total_download_bytes: int
    total_disk_bytes: int
    estimated_minutes: float
    requires_admin: bool
    free_disk_bytes: int | None
    disk_space_ok: bool

    @property
    def pending_components(self) -> list[InstallComponentPlan]:
        return [c for c in self.components if not c.already_installed]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pending_component_ids"] = [c.id for c in self.pending_components]
        return data


@dataclass
class InstallProgress:
    """Structured progress event emitted during toolchain installation."""

    step_index: int
    total_steps: int
    component_id: str
    stage_key: str
    bytes_downloaded: int = 0
    bytes_total: int = 0
    fraction: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ComponentInstallResult:
    """Per-component installation outcome."""

    id: ComponentId
    status: Literal[
        "installed",
        "skipped",
        "cancelled",
        "uac_cancelled",
        "failed",
        "reboot_required",
    ]
    exit_code: int | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InstallResult:
    """Aggregated outcome of ``install_toolchain``."""

    status: InstallOutcomeStatus
    completed_components: list[str] = field(default_factory=list)
    skipped_components: list[str] = field(default_factory=list)
    failed_component: str | None = None
    reboot_required: bool = False
    uac_cancelled: bool = False
    cancelled: bool = False
    error: str = ""
    results: list[ComponentInstallResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RocmVersionChangeResult:
    """Outcome of installing or rolling back a ROCm SDK version."""

    ok: bool
    previous_version: str | None
    target_version: str
    channel: RocmChannel = "stable"
    cancelled: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InstallerConfig:
    """Overridable endpoints and package parameters for ``install_toolchain``."""

    python_embed_url: str = DEFAULT_PYTHON_EMBED_URL
    python_embed_sha256: str = DEFAULT_PYTHON_EMBED_SHA256
    get_pip_url: str = DEFAULT_GET_PIP_URL
    mingit_releases_api_url: str = MINGIT_RELEASES_API_URL
    rocm_index_url: str = ROCM_STABLE_INDEX_URL
    rocm_extra_index_url: str = PYPI_SIMPLE_URL
    rocm_channel: RocmChannel = "stable"
    vs_buildtools_url: str = VS_BUILDTOOLS_URL
    vs_buildtools_args: tuple[str, ...] = VS_BUILDTOOLS_ARGS
    http_timeout: float = 60.0
    pip_timeout: float = 1800.0


ProgressCallback = Callable[[InstallProgress], None]
LogCallback = Callable[[str], None]
AdminPromptCallback = Callable[[str], bool | None]


# ---------------------------------------------------------------------------
# Path & State Helpers
# ---------------------------------------------------------------------------

def toolchain_root(data_dir: Path | str) -> Path:
    return Path(data_dir) / "toolchain"


def toolchain_python_dir(data_dir: Path | str) -> Path:
    return toolchain_root(data_dir) / "python"


def toolchain_python_exe(data_dir: Path | str) -> Path:
    return toolchain_python_dir(data_dir) / ("python.exe" if os.name == "nt" else "python")


def toolchain_git_dir(data_dir: Path | str) -> Path:
    return toolchain_root(data_dir) / "git"


def toolchain_git_exe(data_dir: Path | str) -> Path:
    return toolchain_git_dir(data_dir) / "cmd" / ("git.exe" if os.name == "nt" else "git")


def toolchain_downloads_dir(data_dir: Path | str) -> Path:
    return toolchain_root(data_dir) / "downloads"


def toolchain_state_path(data_dir: Path | str) -> Path:
    return toolchain_root(data_dir) / "state.json"


def load_install_state(data_dir: Path | str) -> dict[str, Any]:
    """Load ``<DataDir>\\toolchain\\state.json`` (returning clean defaults if absent)."""
    path = toolchain_state_path(data_dir)
    default_state: dict[str, Any] = {
        "schema_version": 1,
        "completed_components": [],
        "rocm_version": None,
        "rocm_channel": "stable",
        "previous_rocm_version": None,
        "previous_rocm_channel": None,
        "reboot_required": False,
        "updated_at": "",
    }
    if not path.is_file():
        return default_state
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return default_state
    except (OSError, json.JSONDecodeError):
        return default_state

    merged = dict(default_state)
    merged.update(raw)
    comp = merged.get("completed_components")
    if isinstance(comp, list):
        merged["completed_components"] = [str(x) for x in comp if str(x)]
    else:
        merged["completed_components"] = []
    return merged


def save_install_state(data_dir: Path | str, state: dict[str, Any]) -> Path:
    """Atomically persist ``<DataDir>\\toolchain\\state.json``."""
    path = toolchain_state_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(state)
    payload["schema_version"] = 1
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _mark_component_completed(
    data_dir: Path | str,
    component_id: ComponentId,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state = load_install_state(data_dir)
    completed = list(state.get("completed_components") or [])
    if component_id not in completed:
        completed.append(component_id)
    state["completed_components"] = completed
    if extra:
        state.update(extra)
    save_install_state(data_dir, state)
    return state


def _unmark_component_completed(
    data_dir: Path | str,
    component_id: ComponentId,
) -> dict[str, Any]:
    state = load_install_state(data_dir)
    completed = [c for c in (state.get("completed_components") or []) if c != component_id]
    state["completed_components"] = completed
    save_install_state(data_dir, state)
    return state


def _path_is_file(val: str | Path | None) -> bool:
    if not val:
        return False
    try:
        return Path(val).is_file()
    except OSError:
        return False


def _path_is_dir(val: str | Path | None) -> bool:
    if not val:
        return False
    try:
        return Path(val).is_dir()
    except OSError:
        return False


def is_component_usable(
    component_id: ComponentId,
    data_dir: Path | str,
    report: ToolchainReport | None = None,
) -> bool:
    """Verify via live filesystem/toolchain detection that ``component_id`` is usable."""
    dd = Path(data_dir)
    if component_id == "mingit":
        if toolchain_git_exe(dd).is_file():
            return True
        tc = report if report is not None else detect_toolchain(data_dir=dd)
        return bool(tc.git)
    if component_id == "toolchain_python":
        py_exe = toolchain_python_exe(dd)
        if not py_exe.is_file():
            return False
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 10.0,
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = _CREATE_NO_WINDOW
        try:
            res = subprocess.run([str(py_exe), "-c", "import pip, setuptools"], **kwargs)
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    if component_id == "cmake_ninja":
        scripts_dir = toolchain_python_dir(dd) / "Scripts"
        cmake_name = "cmake.exe" if os.name == "nt" else "cmake"
        ninja_name = "ninja.exe" if os.name == "nt" else "ninja"
        if (scripts_dir / cmake_name).is_file() and (scripts_dir / ninja_name).is_file():
            return True
        tc = report if report is not None else detect_toolchain(data_dir=dd)
        return bool(tc.cmake and tc.ninja)
    if component_id == "rocm_sdk":
        tc = report if report is not None else detect_toolchain(data_dir=dd)
        return (
            _path_is_dir(tc.rocm_sdk_core)
            and _path_is_dir(tc.rocm_sdk_devel)
            and _path_is_file(tc.clang)
            and _path_is_file(tc.clangxx)
        )
    if component_id == "vs_buildtools":
        tc = report if report is not None else detect_toolchain(data_dir=dd)
        return (
            _path_is_file(tc.vcvars64)
            and _path_is_file(tc.mt_exe)
            and _path_is_file(tc.rc_exe)
        )
    return False


def _normalize_gpu_archs(gpu_archs: Sequence[str] | None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in gpu_archs or ():
        arch = str(raw).strip().lower()
        if not arch or not _GFX_ARCH_RE.match(arch):
            continue
        if arch not in seen:
            seen.add(arch)
            out.append(arch)
    return out


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def plan_toolchain_install(
    data_dir: Path | str,
    report: ToolchainReport | None = None,
    gpu_archs: Sequence[str] | None = None,
    rocm_version: str = DEFAULT_ROCM_VERSION,
) -> InstallPlan:
    """Compute which toolchain components need installation and estimate sizes/time."""
    dd = Path(data_dir)
    tc_report = report if report is not None else detect_toolchain(data_dir=dd)
    state = load_install_state(dd)
    completed_set = set(state.get("completed_components") or [])
    archs = _normalize_gpu_archs(gpu_archs)
    ver = str(rocm_version or DEFAULT_ROCM_VERSION).strip() or DEFAULT_ROCM_VERSION

    has_git = is_component_usable("mingit", dd, tc_report)
    has_cmake_ninja = is_component_usable("cmake_ninja", dd, tc_report)
    has_rocm = is_component_usable("rocm_sdk", dd, tc_report)
    has_vs = is_component_usable("vs_buildtools", dd, tc_report)
    has_tc_python_file = is_component_usable("toolchain_python", dd, tc_report)
    # If both cmake+ninja and ROCm SDK are already present via another environment,
    # we do not need to provision toolchain Python.
    need_tc_python = not (has_cmake_ninja and has_rocm)
    has_tc_python = (not need_tc_python) or has_tc_python_file

    usable_map: dict[ComponentId, bool] = {
        "mingit": has_git,
        "toolchain_python": has_tc_python,
        "cmake_ninja": has_cmake_ninja,
        "rocm_sdk": has_rocm,
        "vs_buildtools": has_vs,
    }

    components: list[InstallComponentPlan] = []
    total_dl = 0
    total_disk = 0
    total_min = 0.0
    requires_admin = False

    for comp_id in INSTALL_ORDER:
        est = _COMPONENT_ESTIMATES[comp_id]
        if usable_map[comp_id]:
            already = True
            reason = "state_completed" if (comp_id in completed_set and comp_id in ("mingit", "toolchain_python") and not getattr(tc_report, "git" if comp_id == "mingit" else "rocm_python", None)) else "detected"
        else:
            # Never trust state.json completed_components when live usability check fails.
            already = False
            reason = ""

        dl_b = 0 if already else int(est["download_bytes"])
        disk_b = 0 if already else int(est["disk_bytes"])
        mins = 0.0 if already else float(est["minutes"])
        admin = False if already else bool(est["requires_admin"])

        total_dl += dl_b
        total_disk += disk_b
        total_min += mins
        requires_admin = requires_admin or admin

        components.append(
            InstallComponentPlan(
                id=comp_id,
                already_installed=already,
                skip_reason=reason,
                estimated_download_bytes=dl_b,
                estimated_disk_bytes=disk_b,
                estimated_minutes=mins,
                requires_admin=admin,
                stage_key=str(est["stage_key"]),
            )
        )

    free_bytes = query_free_disk_bytes(dd)
    required_bytes = required_download_bytes(total_disk)
    disk_ok = True if (free_bytes is None or required_bytes <= 0) else (free_bytes >= required_bytes)

    return InstallPlan(
        data_dir=str(dd),
        toolchain_dir=str(toolchain_root(dd)),
        gpu_archs=archs,
        rocm_version=ver,
        components=components,
        total_download_bytes=total_dl,
        total_disk_bytes=total_disk,
        estimated_minutes=round(total_min, 1),
        requires_admin=requires_admin,
        free_disk_bytes=free_bytes,
        disk_space_ok=disk_ok,
    )


# ---------------------------------------------------------------------------
# Resumable HTTP Range Download & Zip Helpers
# ---------------------------------------------------------------------------

def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InstallCancelledError("Toolchain installation cancelled")


def _part_meta_path(part: Path) -> Path:
    return part.with_name(part.name + ".meta.json")


def _load_part_meta(meta_path: Path) -> dict[str, Any] | None:
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _save_part_meta(
    meta_path: Path,
    *,
    url: str,
    etag: str,
    last_modified: str,
    total_bytes: int,
) -> None:
    payload = {
        "url": url,
        "etag": etag,
        "last_modified": last_modified,
        "total_bytes": int(total_bytes),
    }
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, meta_path)


def _cleanup_part(part: Path, meta_path: Path) -> None:
    part.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)


def _header_get_ci(headers: Any, name: str) -> str:
    if headers is None:
        return ""
    val = headers.get(name)
    if val is not None:
        return str(val).strip()
    low = name.lower()
    if hasattr(headers, "items"):
        for k, v in headers.items():
            if str(k).lower() == low and v is not None:
                return str(v).strip()
    return ""


def download_file_resumable(
    url: str,
    dest_path: Path | str,
    *,
    proxy_url: str = "",
    expected_bytes: int = 0,
    expected_sha256: str = "",
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float = 60.0,
    headers: dict[str, str] | None = None,
    _retried_416: bool = False,
) -> Path:
    """Download ``url`` to ``dest_path`` with verified HTTP Range resume via ``.part`` + metadata."""
    _check_cancel(cancel_event)
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    meta_path = _part_meta_path(part)
    want_sha = str(expected_sha256 or "").strip().lower()

    # If the final file already exists and satisfies expected_bytes (and SHA-256 if configured), reuse it.
    if dest.is_file():
        actual_size = dest.stat().st_size
        size_ok = actual_size > 0 and (expected_bytes <= 0 or actual_size == expected_bytes)
        if size_ok:
            if want_sha:
                if sha256_file(dest).lower() == want_sha:
                    if progress_cb:
                        progress_cb(actual_size, actual_size)
                    return dest
                dest.unlink(missing_ok=True)
                _cleanup_part(part, meta_path)
            else:
                if progress_cb:
                    progress_cb(actual_size, actual_size)
                return dest

    existing = part.stat().st_size if part.is_file() else 0
    meta: dict[str, Any] | None = None
    if existing > 0 and not _retried_416:
        meta = _load_part_meta(meta_path)
        meta_url = str(meta.get("url") or "") if meta else ""
        meta_total = int(meta.get("total_bytes") or 0) if meta else 0
        if (
            meta is None
            or meta_url != url
            or (expected_bytes > 0 and meta_total > 0 and meta_total != expected_bytes)
            or (meta_total > 0 and existing > meta_total)
        ):
            _cleanup_part(part, meta_path)
            existing = 0
            meta = None
    elif _retried_416:
        _cleanup_part(part, meta_path)
        existing = 0
        meta = None

    req_headers = {"User-Agent": _USER_AGENT}
    if headers:
        req_headers.update(headers)
    if existing > 0 and not _retried_416 and meta is not None:
        req_headers["Range"] = f"bytes={existing}-"

    opener = _build_opener(proxy_url)
    req = urllib.request.Request(url, headers=req_headers)
    try:
        resp = opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        cr_header = _header_get_ci(exc.headers, "Content-Range")
        resp_etag = _header_get_ci(exc.headers, "ETag")
        resp_lm = _header_get_ci(exc.headers, "Last-Modified")
        code = exc.code
        exc.close()
        if code == 416 and existing > 0 and not _retried_416:
            _, _, cr_total = _parse_content_range(cr_header)
            meta_etag = str(meta.get("etag") or "").strip() if meta else ""
            meta_lm = str(meta.get("last_modified") or "").strip() if meta else ""
            meta_total = int(meta.get("total_bytes") or 0) if meta else 0
            etag_ok = not (meta_etag and resp_etag and resp_etag != meta_etag)
            lm_ok = not (meta_lm and resp_lm and resp_lm != meta_lm)
            total_ok = (
                meta is not None
                and cr_total > 0
                and existing == cr_total
                and (meta_total <= 0 or meta_total == cr_total)
                and (expected_bytes <= 0 or existing == expected_bytes)
            )
            if total_ok and etag_ok and lm_ok:
                if want_sha:
                    actual_sha = sha256_file(part).lower()
                    if actual_sha != want_sha:
                        _cleanup_part(part, meta_path)
                        raise ChecksumMismatchError(
                            f"SHA-256 mismatch for {dest.name}: expected {want_sha}, got {actual_sha}"
                        )
                os.replace(part, dest)
                meta_path.unlink(missing_ok=True)
                if progress_cb:
                    progress_cb(existing, existing)
                return dest
            _cleanup_part(part, meta_path)
            return download_file_resumable(
                url,
                dest,
                proxy_url=proxy_url,
                expected_bytes=expected_bytes,
                expected_sha256=expected_sha256,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
                timeout=timeout,
                headers=headers,
                _retried_416=True,
            )
        raise ToolchainInstallError(
            _redact_credentials(f"HTTP {code} downloading {dest.name}")
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise ToolchainInstallError(
            _redact_credentials(f"Network error downloading {dest.name}: {exc}")
        ) from exc

    need_restart = False
    with resp:
        status_code = getattr(resp, "status", 200)
        known_total = max(0, int(expected_bytes or 0))
        resp_etag = _header_get_ci(resp.headers, "ETag")
        resp_lm = _header_get_ci(resp.headers, "Last-Modified")
        accept_ranges = _header_get_ci(resp.headers, "Accept-Ranges").lower()

        if existing > 0 and not _retried_416:
            if status_code == 206:
                cr_start, _cr_end, cr_total = _parse_content_range(
                    _header_get_ci(resp.headers, "Content-Range")
                )
                meta_etag = str(meta.get("etag") or "").strip() if meta else ""
                meta_lm = str(meta.get("last_modified") or "").strip() if meta else ""
                meta_total = int(meta.get("total_bytes") or 0) if meta else 0

                range_supported = accept_ranges != "none"
                cr_consistent = (
                    cr_start == existing
                    and cr_total > 0
                    and (expected_bytes <= 0 or cr_total == expected_bytes)
                    and (meta_total <= 0 or cr_total == meta_total)
                )
                etag_consistent = not (meta_etag and resp_etag and resp_etag != meta_etag)
                lm_consistent = not (meta_lm and resp_lm and resp_lm != meta_lm)

                if meta is not None and range_supported and cr_consistent and etag_consistent and lm_consistent:
                    mode = "ab"
                    offset = existing
                    known_total = cr_total
                else:
                    need_restart = True
            else:
                # Server ignored Range and returned a full response (e.g. HTTP 200);
                # discard any partial file and write cleanly from byte 0.
                _cleanup_part(part, meta_path)
                mode = "wb"
                offset = 0
                cl = _header_get_ci(resp.headers, "Content-Length")
                if cl and cl.isdigit():
                    known_total = int(cl)
                _save_part_meta(
                    meta_path,
                    url=url,
                    etag=resp_etag,
                    last_modified=resp_lm,
                    total_bytes=known_total,
                )
        else:
            mode = "wb"
            offset = 0
            cl = _header_get_ci(resp.headers, "Content-Length")
            if cl and cl.isdigit():
                known_total = int(cl)
            _save_part_meta(
                meta_path,
                url=url,
                etag=resp_etag,
                last_modified=resp_lm,
                total_bytes=known_total,
            )

        if not need_restart:
            if progress_cb:
                progress_cb(offset, known_total)

            last_notify = time.monotonic()
            read_fn = getattr(resp, "read1", resp.read)
            with part.open(mode) as fh:
                while True:
                    _check_cancel(cancel_event)
                    chunk = read_fn(_CHUNK_SIZE)
                    if not chunk:
                        break
                    fh.write(chunk)
                    offset += len(chunk)
                    now = time.monotonic()
                    if progress_cb and (now - last_notify >= _PROGRESS_INTERVAL_S):
                        progress_cb(offset, max(known_total, offset))
                        last_notify = now
                fh.flush()

    if need_restart:
        _cleanup_part(part, meta_path)
        return download_file_resumable(
            url,
            dest,
            proxy_url=proxy_url,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            timeout=timeout,
            headers=headers,
            _retried_416=True,
        )

    _check_cancel(cancel_event)
    target_total = expected_bytes if expected_bytes > 0 else known_total
    if target_total > 0 and offset != target_total:
        raise ToolchainInstallError(
            f"Incomplete download for {dest.name}: got {offset} / {target_total} bytes"
        )
    if want_sha:
        actual_sha = sha256_file(part).lower()
        if actual_sha != want_sha:
            _cleanup_part(part, meta_path)
            raise ChecksumMismatchError(
                f"SHA-256 mismatch for {dest.name}: expected {want_sha}, got {actual_sha}"
            )
    os.replace(part, dest)
    meta_path.unlink(missing_ok=True)
    if progress_cb:
        progress_cb(offset, max(known_total, offset))
    return dest


def _http_get_text(
    url: str,
    *,
    proxy_url: str = "",
    timeout: float = 30.0,
    headers: dict[str, str] | None = None,
) -> str:
    req_headers = {"User-Agent": _USER_AGENT}
    if headers:
        req_headers.update(headers)
    opener = _build_opener(proxy_url)
    req = urllib.request.Request(url, headers=req_headers)
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read()
            charset = "utf-8"
            if resp.headers is not None:
                cs = resp.headers.get_content_charset()
                if cs:
                    charset = cs
            return raw.decode(charset, errors="replace")
    except (urllib.error.URLError, OSError) as exc:
        raise ToolchainInstallError(
            _redact_credentials(f"HTTP request failed for {url}: {exc}")
        ) from exc


def _is_symlink_or_reparse_point(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = getattr(st, "st_file_attributes", 0)
    return bool(file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _validate_zip_member(info: zipfile.ZipInfo) -> tuple[str, ...]:
    raw = info.filename
    if not raw or "\x00" in raw:
        raise ToolchainInstallError(f"Unsafe zip member name: {raw!r}")

    unix_mode = (info.external_attr >> 16) & 0xFFFF
    if unix_mode:
        if stat.S_ISLNK(unix_mode):
            raise ToolchainInstallError(f"Unsafe zip member (symlink): {raw!r}")
        if (
            stat.S_ISFIFO(unix_mode)
            or stat.S_ISCHR(unix_mode)
            or stat.S_ISBLK(unix_mode)
            or stat.S_ISSOCK(unix_mode)
        ):
            raise ToolchainInstallError(f"Unsafe zip member (special file): {raw!r}")

    dos_attrs = info.external_attr & 0xFFFF
    if dos_attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
        raise ToolchainInstallError(f"Unsafe zip member (reparse point): {raw!r}")

    if raw.startswith(("/", "\\")) or raw.startswith(("//", "\\\\")):
        raise ToolchainInstallError(f"Unsafe zip member (absolute/UNC path): {raw!r}")
    if PureWindowsPath(raw).drive or re.match(r"^[A-Za-z]:", raw):
        raise ToolchainInstallError(f"Unsafe zip member (drive path): {raw!r}")

    norm = raw.replace("\\", "/")
    parts: list[str] = []
    for seg in norm.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            raise ToolchainInstallError(f"Unsafe zip member (parent traversal): {raw!r}")
        parts.append(seg)
    return tuple(parts)


def _ensure_safe_dir(root: Path, rel_parts: tuple[str, ...]) -> Path:
    cur = root
    for seg in rel_parts:
        cur = cur / seg
        if _is_symlink_or_reparse_point(cur):
            raise ToolchainInstallError(
                f"Unsafe extraction path (symlink or reparse point): {cur}"
            )
        if not cur.exists():
            cur.mkdir()
        elif not cur.is_dir():
            raise ToolchainInstallError(f"Expected directory during zip extraction: {cur}")
        if _is_symlink_or_reparse_point(cur):
            raise ToolchainInstallError(
                f"Unsafe extraction path (symlink or reparse point): {cur}"
            )
    return cur


def _atomic_replace_dir(staging: Path, dest: Path) -> None:
    backup: Path | None = None
    if dest.exists() or _is_symlink_or_reparse_point(dest):
        if _is_symlink_or_reparse_point(dest):
            raise ToolchainInstallError(f"Refusing to extract into symlink/reparse point: {dest}")
        backup = dest.parent / f".{dest.name}.backup-{uuid.uuid4().hex[:8]}"
        os.rename(dest, backup)
    try:
        os.rename(staging, dest)
    except Exception:
        if backup is not None and backup.exists() and not dest.exists():
            try:
                os.rename(backup, dest)
            except OSError:
                pass
        raise
    else:
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)


def _safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    cancel_event: threading.Event | None = None,
    staging_validator: Callable[[Path], None] | None = None,
) -> None:
    dest_path = Path(dest_dir)
    if _is_symlink_or_reparse_point(dest_path):
        raise ToolchainInstallError(f"Refusing to extract into symlink/reparse point: {dest_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_res = dest_path.resolve()

    staging = dest_res.parent / f".{dest_res.name}.staging-{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=False, exist_ok=False)
    staging_res = staging.resolve()

    open_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_TRUNC
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            validated: list[tuple[zipfile.ZipInfo, tuple[str, ...]]] = []
            for info in infos:
                _check_cancel(cancel_event)
                parts = _validate_zip_member(info)
                validated.append((info, parts))

            for info, parts in validated:
                _check_cancel(cancel_event)
                if not parts:
                    continue
                target = (staging_res / Path(*parts)).resolve()
                try:
                    target.relative_to(staging_res)
                except ValueError as exc:
                    raise ToolchainInstallError(
                        f"Unsafe zip member path outside destination: {info.filename!r}"
                    ) from exc

                if info.is_dir():
                    _ensure_safe_dir(staging_res, parts)
                else:
                    parent = _ensure_safe_dir(staging_res, parts[:-1])
                    file_target = parent / parts[-1]
                    if _is_symlink_or_reparse_point(file_target):
                        raise ToolchainInstallError(
                            f"Unsafe zip member target (symlink/reparse point): {info.filename!r}"
                        )
                    fd = os.open(str(file_target), open_flags, 0o600)
                    with zf.open(info, "r") as src_fh, os.fdopen(fd, "wb") as dst_fh:
                        while True:
                            buf = src_fh.read(_CHUNK_SIZE)
                            if not buf:
                                break
                            dst_fh.write(buf)

        if staging_validator is not None:
            staging_validator(staging_res)

        _atomic_replace_dir(staging_res, dest_res)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _enable_embed_python_site(py_dir: Path) -> Path | None:
    """Uncomment ``import site`` in ``python*._pth`` without injecting repo ``src``."""
    pth_files = sorted(py_dir.glob("python*._pth"))
    if not pth_files:
        return None
    target = pth_files[0]
    raw_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    out_lines: list[str] = []
    has_site = False
    for line in raw_lines:
        stripped = line.strip()
        if stripped in ("#import site", "import site"):
            if not has_site:
                out_lines.append("import site")
                has_site = True
            continue
        out_lines.append(line)
    if not has_site:
        out_lines.append("import site")
    target.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# Subprocess Helper (cancellable + streaming logs)
# ---------------------------------------------------------------------------

def _run_subprocess(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    log_cb: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float = 1800.0,
) -> tuple[int, str]:
    """Run a subprocess with live log streaming, timeout, and cancel support."""
    _check_cancel(cancel_event)
    kwargs: dict[str, Any] = {
        "cwd": str(cwd) if cwd else None,
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = _CREATE_NO_WINDOW

    proc = subprocess.Popen(cmd, **kwargs)
    lines: list[str] = []

    def _reader() -> None:
        if proc.stdout is None:
            return
        try:
            for raw in proc.stdout:
                clean = _redact_credentials(raw.rstrip("\r\n"))
                lines.append(clean)
                if log_cb:
                    log_cb(clean)
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    deadline = time.monotonic() + float(timeout)
    cancelled = False
    timed_out = False
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                if os.name == "nt":
                    _tree_kill_pid(proc.pid)
                else:
                    proc.kill()
                break
            if time.monotonic() >= deadline:
                timed_out = True
                if os.name == "nt":
                    _tree_kill_pid(proc.pid)
                else:
                    proc.kill()
                break
            time.sleep(0.05)
    finally:
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        t.join(timeout=2.0)

    if cancelled:
        raise InstallCancelledError("Toolchain installation cancelled")
    if timed_out:
        raise ToolchainInstallError(f"Command timed out after {timeout}s: {cmd[0]}")
    return proc.returncode if proc.returncode is not None else -1, "\n".join(lines)


# ---------------------------------------------------------------------------
# MinGit Resolution & Verification
# ---------------------------------------------------------------------------

def parse_mingit_sha256(release_body: str, asset_name: str) -> str | None:
    """Extract the 64-hex SHA-256 digest for ``asset_name`` from GitHub release notes."""
    if not release_body or not asset_name:
        return None
    needle = asset_name.lower()
    for line in release_body.splitlines():
        if needle in line.lower():
            m = _SHA256_HEX_RE.search(line)
            if m:
                return m.group(1).lower()
    return None


def resolve_mingit_release(
    *,
    api_url: str = MINGIT_RELEASES_API_URL,
    proxy_url: str = "",
    timeout: float = 30.0,
) -> tuple[str, str, str, int]:
    """Query GitHub latest release API for 64-bit MinGit asset.

    Returns ``(asset_name, download_url, expected_sha256, size_bytes)``.
    Raises ``ChecksumMismatchError`` if the SHA-256 cannot be parsed from release notes.
    """
    text = _http_get_text(
        api_url,
        proxy_url=proxy_url,
        timeout=timeout,
        headers={"Accept": "application/vnd.github+json"},
    )
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ToolchainInstallError(f"Invalid JSON from GitHub releases API: {exc}") from exc

    assets = payload.get("assets") if isinstance(payload, dict) else None
    if not isinstance(assets, list):
        raise ToolchainInstallError("GitHub release response missing 'assets' list")

    chosen: dict[str, Any] | None = None
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "")
        low = name.lower()
        if low.startswith("mingit-") and low.endswith("-64-bit.zip") and "busybox" not in low:
            chosen = asset
            break

    if chosen is None:
        raise ToolchainInstallError("Could not locate MinGit-*-64-bit.zip in latest git-for-windows release")

    asset_name = str(chosen["name"])
    dl_url = str(chosen.get("browser_download_url") or "").strip()
    if not dl_url:
        raise ToolchainInstallError(f"Missing browser_download_url for {asset_name}")
    size_bytes = int(chosen.get("size") or 0)

    body = str(payload.get("body") or "")
    expected_sha = parse_mingit_sha256(body, asset_name)
    if not expected_sha:
        raise ChecksumMismatchError(
            f"SHA-256 checksum for {asset_name} not found in release notes; refusing unverified download."
        )
    return asset_name, dl_url, expected_sha, size_bytes


# ---------------------------------------------------------------------------
# ROCm Package Spec & PEP 503 Version Management
# ---------------------------------------------------------------------------

def build_rocm_pip_command(
    python_exe: Path | str,
    version: str,
    gpu_archs: Sequence[str] | None = None,
    *,
    index_url: str = ROCM_STABLE_INDEX_URL,
    extra_index_url: str = PYPI_SIMPLE_URL,
    proxy_url: str = "",
) -> list[str]:
    """Construct the pip install command for TheRock / ROCm Python SDK.

    Note: ``rocm`` is an sdist meta-package whose PEP 517 build isolation may
    need ``setuptools`` from PyPI, so ``--extra-index-url https://pypi.org/simple``
    is passed alongside the AMD ROCm index (and kept configurable via
    ``InstallerConfig`` / function parameters).
    """
    archs = _normalize_gpu_archs(gpu_archs)
    extras = ["libraries", "devel", *(f"device-{a}" for a in archs)]
    spec = f"rocm[{','.join(extras)}]=={version.strip()}"
    cmd = [
        str(python_exe),
        "-m",
        "pip",
        "install",
        "--no-warn-script-location",
        "--index-url",
        index_url,
    ]
    if extra_index_url:
        cmd.extend(["--extra-index-url", extra_index_url])
    if proxy_url and proxy_url.strip():
        cmd.extend(["--proxy", proxy_url.strip()])
    cmd.append(spec)
    return cmd


class _Pep503LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._cur_href: str | None = None
        self._cur_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            href = ""
            for k, v in attrs:
                if k.lower() == "href" and v:
                    href = v
                    break
            self._cur_href = href
            self._cur_text = []

    def handle_data(self, data: str) -> None:
        if self._cur_href is not None:
            self._cur_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._cur_href is not None:
            self.links.append((self._cur_href, "".join(self._cur_text).strip()))
            self._cur_href = None
            self._cur_text = []


class _NegInfType:
    def __repr__(self) -> str:
        return "-Infinity"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _NegInfType)

    def __lt__(self, other: object) -> bool:
        return not isinstance(other, _NegInfType)

    def __le__(self, other: object) -> bool:
        return True

    def __gt__(self, other: object) -> bool:
        return False

    def __ge__(self, other: object) -> bool:
        return isinstance(other, _NegInfType)

    def __hash__(self) -> int:
        return hash(_NegInfType)


class _PosInfType:
    def __repr__(self) -> str:
        return "+Infinity"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _PosInfType)

    def __lt__(self, other: object) -> bool:
        return False

    def __le__(self, other: object) -> bool:
        return isinstance(other, _PosInfType)

    def __gt__(self, other: object) -> bool:
        return not isinstance(other, _PosInfType)

    def __ge__(self, other: object) -> bool:
        return True

    def __hash__(self) -> int:
        return hash(_PosInfType)


_NEG_INF = _NegInfType()
_POS_INF = _PosInfType()


def _parse_pep440_version(ver: str) -> tuple[str, tuple[Any, ...], bool] | None:
    """Parse a PEP 440 version string into ``(canonical_str, sort_key, is_prerelease)``."""
    m = _PEP440_VERSION_RE.match(ver)
    if not m:
        return None

    epoch = int(m.group("epoch")) if m.group("epoch") else 0
    release = tuple(int(p) for p in m.group("release").split("."))

    pre: tuple[str, int] | None = None
    if m.group("pre_l"):
        pre_l = m.group("pre_l").lower()
        if pre_l in ("a", "alpha"):
            pre_tag = "a"
        elif pre_l in ("b", "beta"):
            pre_tag = "b"
        else:
            pre_tag = "rc"
        pre = (pre_tag, int(m.group("pre_n") or 0))

    post: tuple[str, int] | None = None
    if m.group("post_n1") is not None:
        post = ("post", int(m.group("post_n1")))
    elif m.group("post_l") is not None:
        post = ("post", int(m.group("post_n2") or 0))

    dev: tuple[str, int] | None = None
    if m.group("dev_l") is not None:
        dev = ("dev", int(m.group("dev_n") or 0))

    local_raw = m.group("local")
    local_parts: tuple[int | str, ...] | None = None
    if local_raw is not None:
        parts: list[int | str] = []
        for seg in re.split(r"[-_.]", local_raw):
            if seg.isdigit():
                parts.append(int(seg))
            else:
                parts.append(seg.lower())
        local_parts = tuple(parts)

    # Canonical PEP 440 string
    chunks: list[str] = []
    if epoch != 0:
        chunks.append(f"{epoch}!")
    chunks.append(".".join(str(x) for x in release))
    if pre is not None:
        chunks.append(f"{pre[0]}{pre[1]}")
    if post is not None:
        chunks.append(f".post{post[1]}")
    if dev is not None:
        chunks.append(f".dev{dev[1]}")
    if local_parts is not None:
        chunks.append("+" + ".".join(str(x) for x in local_parts))
    canonical = "".join(chunks)

    # PEP 440 comparison key (equivalent to packaging.version._cmpkey)
    norm_release = tuple(reversed(list(itertools.dropwhile(lambda x: x == 0, reversed(release)))))
    if pre is None and post is None and dev is not None:
        k_pre: Any = _NEG_INF
    elif pre is None:
        k_pre = _POS_INF
    else:
        k_pre = pre

    k_post: Any = _NEG_INF if post is None else post
    k_dev: Any = _POS_INF if dev is None else dev
    if local_parts is None:
        k_local: Any = _NEG_INF
    else:
        k_local = tuple((seg, "") if isinstance(seg, int) else (_NEG_INF, seg) for seg in local_parts)

    sort_key = (epoch, norm_release, k_pre, k_post, k_dev, k_local)
    is_prerelease = (pre is not None) or (dev is not None)
    return canonical, sort_key, is_prerelease


def _version_sort_key(ver: str) -> tuple[Any, ...]:
    parsed = _parse_pep440_version(ver)
    if parsed is None:
        return (-1, (), _NEG_INF, _NEG_INF, _NEG_INF, _NEG_INF)
    return parsed[1]


def _extract_version_from_filename(filename: str, package_name: str = "rocm") -> str | None:
    clean = urllib.parse.unquote(filename).split("#", 1)[0].split("?", 1)[0]
    base = clean.rsplit("/", 1)[-1].strip()
    if not base:
        return None
    norm_pkg = re.escape(package_name.lower()).replace(r"\-", "[-_]")
    # Match sdist: rocm-10.0.0.tar.gz / rocm-1!10.0.0.zip
    m_sdist = re.match(
        rf"^{norm_pkg}-([0-9][A-Za-z0-9._+!-]*)\.(?:tar\.gz|zip|tar\.bz2|tgz)$",
        base,
        re.IGNORECASE,
    )
    if m_sdist:
        return m_sdist.group(1)
    # Match wheel: rocm-10.0.0-py3-none-any.whl
    m_whl = re.match(
        rf"^{norm_pkg}-([0-9][A-Za-z0-9._+!]*?)-[^-]+-[^-]+-[^-]+\.whl$",
        base,
        re.IGNORECASE,
    )
    if m_whl:
        return m_whl.group(1)
    return None


def _canonical_release_len(canonical: str) -> int:
    m = _PEP440_VERSION_RE.match(canonical)
    if not m:
        return 0
    return len(m.group("release").split("."))


def parse_pep503_versions(
    html_text: str,
    package_name: str = "rocm",
    *,
    include_prerelease: bool = False,
) -> list[str]:
    """Parse a PEP 503 simple repository HTML page and return canonical PEP 440 versions newest-first."""
    parser = _Pep503LinkParser()
    parser.feed(html_text or "")
    best_by_key: dict[tuple[Any, ...], tuple[int, str]] = {}
    for href, text in parser.links:
        ver = _extract_version_from_filename(text, package_name) or _extract_version_from_filename(
            href, package_name
        )
        if not ver:
            continue
        parsed = _parse_pep440_version(ver)
        if parsed is None:
            continue
        canonical, sort_key, is_prerelease = parsed
        if not include_prerelease and is_prerelease:
            continue
        candidate = (_canonical_release_len(canonical), canonical)
        prev = best_by_key.get(sort_key)
        if prev is None or candidate > prev:
            best_by_key[sort_key] = candidate
    ordered = sorted(best_by_key.items(), key=lambda item: item[0], reverse=True)
    return [canonical for _key, (_rel_len, canonical) in ordered]


def list_rocm_versions(
    channel: RocmChannel = "stable",
    *,
    proxy_url: str = "",
    index_url: str | None = None,
    timeout: float = 30.0,
) -> list[str]:
    """Fetch available ROCm versions from the AMD PEP 503 simple index."""
    if channel not in ("stable", "nightly"):
        raise ValueError(f"Unsupported ROCm channel: {channel!r}")
    base = (index_url or (ROCM_STABLE_INDEX_URL if channel == "stable" else ROCM_NIGHTLY_INDEX_URL)).rstrip("/")
    page_url = f"{base}/rocm/"
    html_text = _http_get_text(page_url, proxy_url=proxy_url, timeout=timeout)
    return parse_pep503_versions(
        html_text,
        package_name="rocm",
        include_prerelease=(channel == "nightly"),
    )


def current_rocm_version(toolchain_python: str | Path | None) -> str | None:
    """Return the installed ROCm version from ``toolchain_python`` metadata or CLI."""
    if not toolchain_python:
        return None
    py = Path(toolchain_python)
    if not py.is_file():
        return None

    snippet = (
        "import importlib.metadata as m\n"
        "for name in ('rocm', 'rocm-sdk-core', 'rocm-sdk-devel'):\n"
        "    try:\n"
        "        print(m.version(name)); break\n"
        "    except Exception:\n"
        "        pass\n"
    )
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 8.0,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = _CREATE_NO_WINDOW
    try:
        res = subprocess.run([str(py), "-c", snippet], **kwargs)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass

    # Fallback: rocm-sdk version
    rocm_sdk_cli = py.parent / "Scripts" / ("rocm-sdk.exe" if os.name == "nt" else "rocm-sdk")
    if rocm_sdk_cli.is_file():
        try:
            res = subprocess.run([str(rocm_sdk_cli), "version"], **kwargs)
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip().splitlines()[0].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def _run_rocm_sdk_init(
    py_exe: Path,
    *,
    log_cb: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Initialize ROCm devel links via ``rocm-sdk init`` (or ``python -m rocm_sdk init``)."""
    cli = py_exe.parent / "Scripts" / ("rocm-sdk.exe" if os.name == "nt" else "rocm-sdk")
    cmd = [str(cli), "init"] if cli.is_file() else [str(py_exe), "-m", "rocm_sdk", "init"]
    if log_cb:
        log_cb(f"[toolchain] Running ROCm SDK init: {' '.join(cmd)}")
    rc, out = _run_subprocess(cmd, log_cb=log_cb, cancel_event=cancel_event, timeout=300.0)
    if rc != 0:
        raise ToolchainInstallError(f"rocm-sdk init failed (exit {rc}): {out[-400:]}")


def install_rocm_version(
    data_dir: Path | str,
    version: str,
    *,
    channel: RocmChannel = "stable",
    gpu_archs: Sequence[str] | None = None,
    proxy_url: str = "",
    toolchain_python: str | Path | None = None,
    index_url: str | None = None,
    extra_index_url: str = PYPI_SIMPLE_URL,
    log_cb: LogCallback | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> RocmVersionChangeResult:
    """Install a specific ROCm version in-place, recording the previous version for rollback."""
    dd = Path(data_dir)
    target_ver = str(version or "").strip()
    if not target_ver:
        return RocmVersionChangeResult(
            ok=False,
            previous_version=None,
            target_version="",
            channel=channel,
            error="Target ROCm version must not be empty",
        )

    py_path = Path(toolchain_python) if toolchain_python else toolchain_python_exe(dd)
    if not py_path.is_file():
        return RocmVersionChangeResult(
            ok=False,
            previous_version=None,
            target_version=target_ver,
            channel=channel,
            error=f"Toolchain Python not found: {py_path}",
        )

    state = load_install_state(dd)
    prev_ver = current_rocm_version(py_path) or state.get("rocm_version")
    prev_channel = state.get("rocm_channel") or "stable"

    if prev_ver and prev_ver != target_ver:
        state["previous_rocm_version"] = prev_ver
        state["previous_rocm_channel"] = prev_channel
        save_install_state(dd, state)

    resolved_index = index_url or (
        ROCM_STABLE_INDEX_URL if channel == "stable" else ROCM_NIGHTLY_INDEX_URL
    )
    cmd = build_rocm_pip_command(
        py_path,
        target_ver,
        gpu_archs=gpu_archs,
        index_url=resolved_index,
        extra_index_url=extra_index_url,
        proxy_url=proxy_url,
    )

    try:
        if progress_cb:
            progress_cb(
                InstallProgress(
                    step_index=1,
                    total_steps=2,
                    component_id="rocm_sdk",
                    stage_key="toolchain.stage.rocm_version.install",
                    fraction=0.1,
                )
            )
        if log_cb:
            log_cb(f"[rocm] Installing ROCm {target_ver} ({channel})...")
        rc, out = _run_subprocess(cmd, log_cb=log_cb, cancel_event=cancel_event, timeout=1800.0)
        if rc != 0:
            return RocmVersionChangeResult(
                ok=False,
                previous_version=prev_ver,
                target_version=target_ver,
                channel=channel,
                error=f"pip install ROCm {target_ver} failed (exit {rc}): {out[-400:]}",
            )

        if progress_cb:
            progress_cb(
                InstallProgress(
                    step_index=2,
                    total_steps=2,
                    component_id="rocm_sdk",
                    stage_key="toolchain.stage.rocm_sdk.init",
                    fraction=0.85,
                )
            )
        _run_rocm_sdk_init(py_path, log_cb=log_cb, cancel_event=cancel_event)

        _mark_component_completed(
            dd,
            "rocm_sdk",
            extra={
                "rocm_version": target_ver,
                "rocm_channel": channel,
                "previous_rocm_version": prev_ver if (prev_ver and prev_ver != target_ver) else state.get("previous_rocm_version"),
                "previous_rocm_channel": prev_channel if (prev_ver and prev_ver != target_ver) else state.get("previous_rocm_channel"),
            },
        )
        if progress_cb:
            progress_cb(
                InstallProgress(
                    step_index=2,
                    total_steps=2,
                    component_id="rocm_sdk",
                    stage_key="toolchain.stage.rocm_version.install",
                    fraction=1.0,
                )
            )
        return RocmVersionChangeResult(
            ok=True,
            previous_version=prev_ver,
            target_version=target_ver,
            channel=channel,
        )
    except InstallCancelledError as exc:
        return RocmVersionChangeResult(
            ok=False,
            previous_version=prev_ver,
            target_version=target_ver,
            channel=channel,
            cancelled=True,
            error=str(exc),
        )
    except ToolchainInstallError as exc:
        return RocmVersionChangeResult(
            ok=False,
            previous_version=prev_ver,
            target_version=target_ver,
            channel=channel,
            error=str(exc),
        )


def rollback_rocm_version(
    data_dir: Path | str,
    *,
    gpu_archs: Sequence[str] | None = None,
    proxy_url: str = "",
    toolchain_python: str | Path | None = None,
    extra_index_url: str = PYPI_SIMPLE_URL,
    log_cb: LogCallback | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> RocmVersionChangeResult:
    """Roll back ROCm SDK to the ``previous_rocm_version`` stored in ``state.json``."""
    state = load_install_state(data_dir)
    prev_ver = state.get("previous_rocm_version")
    prev_channel: RocmChannel = (
        "nightly" if state.get("previous_rocm_channel") == "nightly" else "stable"
    )
    if not prev_ver:
        return RocmVersionChangeResult(
            ok=False,
            previous_version=None,
            target_version="",
            channel="stable",
            error="No previous ROCm version recorded in toolchain state",
        )
    if log_cb:
        log_cb(f"[rocm] Rolling back to previous ROCm version {prev_ver} ({prev_channel})...")
    return install_rocm_version(
        data_dir,
        str(prev_ver),
        channel=prev_channel,
        gpu_archs=gpu_archs,
        proxy_url=proxy_url,
        toolchain_python=toolchain_python,
        extra_index_url=extra_index_url,
        log_cb=log_cb,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )


# ---------------------------------------------------------------------------
# Elevated Windows Installer Execution (ShellExecuteExW)
# ---------------------------------------------------------------------------

class _SHELLEXECUTEINFOW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("fMask", wintypes.ULONG),
        ("hwnd", wintypes.HWND),
        ("lpVerb", wintypes.LPCWSTR),
        ("lpFile", wintypes.LPCWSTR),
        ("lpParameters", wintypes.LPCWSTR),
        ("lpDirectory", wintypes.LPCWSTR),
        ("nShow", ctypes.c_int),
        ("hInstApp", wintypes.HINSTANCE),
        ("lpIDList", ctypes.c_void_p),
        ("lpClass", wintypes.LPCWSTR),
        ("hkeyClass", wintypes.HKEY),
        ("dwHotKey", wintypes.DWORD),
        ("hIconOrMonitor", wintypes.HANDLE),
        ("hProcess", wintypes.HANDLE),
    ]


def _shell_execute_runas(
    exe_path: Path,
    parameters: str,
    *,
    cancel_event: threading.Event | None = None,
) -> int:
    """Launch ``exe_path`` elevated via ``ShellExecuteExW(runas)`` and return its exit code.

    Raises ``UacCancelledError`` when Windows reports ``ERROR_CANCELLED`` (1223).
    """
    if os.name != "nt":
        raise ToolchainInstallError("Elevated VS Build Tools installation is only supported on Windows")

    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(_SHELLEXECUTEINFOW)]
    shell32.ShellExecuteExW.restype = wintypes.BOOL

    sei = _SHELLEXECUTEINFOW()
    sei.cbSize = ctypes.sizeof(_SHELLEXECUTEINFOW)
    sei.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC
    sei.hwnd = None
    sei.lpVerb = "runas"
    sei.lpFile = str(exe_path)
    sei.lpParameters = parameters
    sei.lpDirectory = str(exe_path.parent)
    sei.nShow = SW_SHOWNORMAL

    ctypes.set_last_error(0)
    ok = shell32.ShellExecuteExW(ctypes.byref(sei))
    if not ok:
        err = ctypes.get_last_error()
        if err == ERROR_CANCELLED:
            raise UacCancelledError(
                "User declined the Windows administrator (UAC) elevation prompt (ERROR_CANCELLED 1223)"
            )
        raise ToolchainInstallError(f"ShellExecuteExW failed with Win32 error code {err}")

    h_proc = sei.hProcess
    if not h_proc:
        return 0

    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                try:
                    kernel32.TerminateProcess(h_proc, 1)
                except Exception:
                    pass
                raise InstallCancelledError("VS Build Tools installation cancelled")
            wait_res = kernel32.WaitForSingleObject(h_proc, 200)
            if wait_res == WAIT_OBJECT_0:
                break
            if wait_res != WAIT_TIMEOUT:
                raise ToolchainInstallError(f"WaitForSingleObject failed with status {wait_res}")

        exit_code = wintypes.DWORD(0)
        if not kernel32.GetExitCodeProcess(h_proc, ctypes.byref(exit_code)):
            err = ctypes.get_last_error()
            raise ToolchainInstallError(f"GetExitCodeProcess failed with Win32 error {err}")
        return int(exit_code.value)
    finally:
        try:
            kernel32.CloseHandle(h_proc)
        except Exception:
            pass


def _unescape_x509_value(raw_val: str) -> str:
    val = raw_val.strip()
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        inner = val[1:-1]
        out: list[str] = []
        i = 0
        n = len(inner)
        while i < n:
            ch = inner[i]
            if ch == '\\' and i + 1 < n:
                out.append(inner[i + 1])
                i += 2
            elif ch == '"' and i + 1 < n and inner[i + 1] == '"':
                out.append('"')
                i += 2
            else:
                out.append(ch)
                i += 1
        return "".join(out).strip()
    out = []
    i = 0
    n = len(val)
    while i < n:
        ch = val[i]
        if ch == '\\' and i + 1 < n:
            out.append(val[i + 1])
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out).strip()


def _parse_x509_rdns(subject: str) -> dict[str, list[str]]:
    """Parse X.509 Distinguished Name ``KEY=VALUE`` pairs (handling quotes and backslash escapes)."""
    rdns: dict[str, list[str]] = {}
    if not subject:
        return rdns
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    i = 0
    n = len(subject)
    while i < n:
        ch = subject[i]
        if ch == '\\' and i + 1 < n:
            buf.append(ch)
            buf.append(subject[i + 1])
            i += 2
            continue
        if ch == '"':
            if in_quotes and i + 1 < n and subject[i + 1] == '"':
                buf.append('""')
                i += 2
                continue
            in_quotes = not in_quotes
            buf.append(ch)
        elif ch == "," and not in_quotes:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    if buf:
        parts.append("".join(buf).strip())

    for part in parts:
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        key = k.strip().upper()
        val = _unescape_x509_value(v)
        if key:
            rdns.setdefault(key, []).append(val)
    return rdns


def _is_microsoft_subject(subject: str) -> bool:
    rdns = _parse_x509_rdns(subject)
    o_values = rdns.get("O", [])
    return bool(o_values) and all(v == "Microsoft Corporation" for v in o_values)


def verify_authenticode_microsoft(
    exe_path: Path | str,
    *,
    timeout: float = 30.0,
) -> None:
    """Verify Windows Authenticode signature via PowerShell ``Get-AuthenticodeSignature``.

    Passes arguments as a list without shell interpolation and rejects any executable
    whose signature status is not ``Valid`` or whose signer is not Microsoft.
    """
    target = Path(exe_path)
    if not target.is_file():
        raise ToolchainInstallError(f"Executable missing before Authenticode verification: {target}")

    ps_script = (
        "& { param([string]$Path) "
        "$ProgressPreference = 'SilentlyContinue'; "
        "$sig = Get-AuthenticodeSignature -LiteralPath $Path; "
        "[pscustomobject]@{"
        "Status = [string]$sig.Status; "
        "StatusMessage = [string]$sig.StatusMessage; "
        "Subject = if ($sig.SignerCertificate) { [string]$sig.SignerCertificate.Subject } else { '' }"
        "} | ConvertTo-Json -Compress }"
    )
    cmd = [
        "powershell",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        ps_script,
        str(target),
    ]
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = _CREATE_NO_WINDOW

    try:
        res = subprocess.run(cmd, **kwargs)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ToolchainInstallError(
            f"Authenticode verification failed to run for {target.name}: {exc}"
        ) from exc

    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()[-300:]
        raise ToolchainInstallError(
            f"Authenticode verification exited with code {res.returncode} for {target.name}: {detail}"
        )

    raw_out = (res.stdout or "").strip()
    try:
        payload = json.loads(raw_out)
    except json.JSONDecodeError as exc:
        raise ToolchainInstallError(
            f"Invalid Authenticode verification output for {target.name}: {raw_out[:200]!r}"
        ) from exc
    if not isinstance(payload, dict):
        raise ToolchainInstallError(f"Unexpected Authenticode verification payload for {target.name}")

    status = str(payload.get("Status") or "").strip()
    subject = str(payload.get("Subject") or "").strip()
    if status != "Valid":
        msg = str(payload.get("StatusMessage") or "").strip()
        raise ToolchainInstallError(
            f"Authenticode signature for {target.name} is not Valid (status={status!r}, detail={msg!r})"
        )
    if not _is_microsoft_subject(subject):
        raise ToolchainInstallError(
            f"Authenticode signer for {target.name} is not Microsoft (subject={subject!r})"
        )


# ---------------------------------------------------------------------------
# Individual Component Installers
# ---------------------------------------------------------------------------

def _emit_progress(
    cb: ProgressCallback | None,
    step_idx: int,
    total_steps: int,
    component_id: ComponentId,
    stage_key: str,
    bytes_downloaded: int = 0,
    bytes_total: int = 0,
    step_fraction: float = 0.0,
) -> None:
    if cb is None:
        return
    denom = max(1, total_steps)
    clamped = max(0.0, min(1.0, float(step_fraction)))
    overall = min(1.0, ((step_idx - 1) + clamped) / denom)
    cb(
        InstallProgress(
            step_index=step_idx,
            total_steps=total_steps,
            component_id=component_id,
            stage_key=stage_key,
            bytes_downloaded=bytes_downloaded,
            bytes_total=bytes_total,
            fraction=overall,
        )
    )


def _install_mingit(
    data_dir: Path,
    *,
    config: InstallerConfig,
    proxy_url: str,
    step_idx: int,
    total_steps: int,
    progress_cb: ProgressCallback | None,
    log_cb: LogCallback | None,
    cancel_event: threading.Event | None,
) -> ComponentInstallResult:
    _check_cancel(cancel_event)
    if log_cb:
        log_cb("[toolchain] Resolving latest MinGit 64-bit release from GitHub...")
    asset_name, dl_url, expected_sha, expected_size = resolve_mingit_release(
        api_url=config.mingit_releases_api_url,
        proxy_url=proxy_url,
        timeout=config.http_timeout,
    )
    zip_dest = toolchain_downloads_dir(data_dir) / asset_name

    def _on_dl(done: int, total: int) -> None:
        frac = (done / total) * 0.7 if total > 0 else 0.1
        _emit_progress(
            progress_cb,
            step_idx,
            total_steps,
            "mingit",
            "toolchain.stage.mingit.download",
            done,
            total,
            frac,
        )

    if log_cb:
        log_cb(f"[toolchain] Downloading {asset_name}...")
    download_file_resumable(
        dl_url,
        zip_dest,
        proxy_url=proxy_url,
        expected_bytes=expected_size,
        expected_sha256=expected_sha,
        progress_cb=_on_dl,
        cancel_event=cancel_event,
        timeout=config.http_timeout,
    )

    _emit_progress(
        progress_cb, step_idx, total_steps, "mingit", "toolchain.stage.mingit.verify", step_fraction=0.75
    )
    actual_sha = sha256_file(zip_dest).lower()
    if actual_sha != expected_sha.lower():
        zip_dest.unlink(missing_ok=True)
        raise ChecksumMismatchError(
            f"SHA-256 mismatch for {asset_name}: expected {expected_sha}, got {actual_sha}"
        )
    if log_cb:
        log_cb(f"[toolchain] SHA-256 verified for {asset_name}.")

    _emit_progress(
        progress_cb, step_idx, total_steps, "mingit", "toolchain.stage.mingit.extract", step_fraction=0.85
    )
    git_dir = toolchain_git_dir(data_dir)
    git_rel = Path("cmd") / ("git.exe" if os.name == "nt" else "git")

    def _validate_mingit_staging(staging_dir: Path) -> None:
        if not (staging_dir / git_rel).is_file():
            raise ToolchainInstallError(
                f"MinGit archive missing expected executable: {git_rel}"
            )

    if log_cb:
        log_cb(f"[toolchain] Extracting MinGit to {git_dir}...")
    _safe_extract_zip(
        zip_dest,
        git_dir,
        cancel_event=cancel_event,
        staging_validator=_validate_mingit_staging,
    )
    if not is_component_usable("mingit", data_dir):
        raise ToolchainInstallError(
            f"MinGit post-install verification failed: {toolchain_git_exe(data_dir)} not found"
        )
    _mark_component_completed(data_dir, "mingit")
    _emit_progress(
        progress_cb, step_idx, total_steps, "mingit", "toolchain.stage.mingit.extract", step_fraction=1.0
    )
    return ComponentInstallResult(id="mingit", status="installed", exit_code=0, detail=str(git_dir))


def _install_toolchain_python(
    data_dir: Path,
    *,
    config: InstallerConfig,
    proxy_url: str,
    step_idx: int,
    total_steps: int,
    progress_cb: ProgressCallback | None,
    log_cb: LogCallback | None,
    cancel_event: threading.Event | None,
) -> ComponentInstallResult:
    _check_cancel(cancel_event)
    py_dir = toolchain_python_dir(data_dir)
    py_exe = toolchain_python_exe(data_dir)
    zip_dest = toolchain_downloads_dir(data_dir) / f"python-{DEFAULT_PYTHON_VERSION}-embed-amd64.zip"
    expected_py_sha = str(config.python_embed_sha256 or "").strip().lower()

    def _on_dl(done: int, total: int) -> None:
        frac = (done / total) * 0.45 if total > 0 else 0.1
        _emit_progress(
            progress_cb,
            step_idx,
            total_steps,
            "toolchain_python",
            "toolchain.stage.python.download",
            done,
            total,
            frac,
        )

    if log_cb:
        log_cb(f"[toolchain] Downloading embedded Python {DEFAULT_PYTHON_VERSION}...")
    download_file_resumable(
        config.python_embed_url,
        zip_dest,
        proxy_url=proxy_url,
        expected_sha256=expected_py_sha,
        progress_cb=_on_dl,
        cancel_event=cancel_event,
        timeout=config.http_timeout,
    )
    if expected_py_sha:
        actual_sha = sha256_file(zip_dest).lower()
        if actual_sha != expected_py_sha:
            zip_dest.unlink(missing_ok=True)
            raise ChecksumMismatchError(
                f"SHA-256 mismatch for {zip_dest.name}: expected {expected_py_sha}, got {actual_sha}"
            )
        if log_cb:
            log_cb(f"[toolchain] SHA-256 verified for {zip_dest.name}.")

    _emit_progress(
        progress_cb,
        step_idx,
        total_steps,
        "toolchain_python",
        "toolchain.stage.python.extract",
        step_fraction=0.5,
    )
    py_name = "python.exe" if os.name == "nt" else "python"

    def _validate_python_staging(staging_dir: Path) -> None:
        if not (staging_dir / py_name).is_file():
            raise ToolchainInstallError(
                f"Embedded Python archive missing expected executable: {py_name}"
            )
        _enable_embed_python_site(staging_dir)

    if log_cb:
        log_cb(f"[toolchain] Extracting embedded Python to {py_dir}...")
    _safe_extract_zip(
        zip_dest,
        py_dir,
        cancel_event=cancel_event,
        staging_validator=_validate_python_staging,
    )

    _emit_progress(
        progress_cb,
        step_idx,
        total_steps,
        "toolchain_python",
        "toolchain.stage.python.bootstrap_pip",
        step_fraction=0.65,
    )
    get_pip_dest = toolchain_downloads_dir(data_dir) / "get-pip.py"
    if log_cb:
        log_cb("[toolchain] Bootstrapping pip, setuptools, and wheel...")
    download_file_resumable(
        config.get_pip_url,
        get_pip_dest,
        proxy_url=proxy_url,
        cancel_event=cancel_event,
        timeout=config.http_timeout,
    )

    get_pip_cmd = [str(py_exe), str(get_pip_dest), "--no-warn-script-location"]
    if proxy_url and proxy_url.strip():
        get_pip_cmd.extend(["--proxy", proxy_url.strip()])
    rc, out = _run_subprocess(
        get_pip_cmd, log_cb=log_cb, cancel_event=cancel_event, timeout=config.pip_timeout
    )
    if rc != 0:
        raise ToolchainInstallError(f"get-pip.py failed (exit {rc}): {out[-400:]}")

    pip_base_cmd = [
        str(py_exe),
        "-m",
        "pip",
        "install",
        "--no-warn-script-location",
        "--upgrade",
        "pip",
        "setuptools",
        "wheel",
    ]
    if proxy_url and proxy_url.strip():
        pip_base_cmd.extend(["--proxy", proxy_url.strip()])
    rc2, out2 = _run_subprocess(
        pip_base_cmd, log_cb=log_cb, cancel_event=cancel_event, timeout=config.pip_timeout
    )
    if rc2 != 0:
        raise ToolchainInstallError(
            f"Failed installing setuptools/wheel in toolchain Python (exit {rc2}): {out2[-400:]}"
        )

    if not is_component_usable("toolchain_python", data_dir):
        raise ToolchainInstallError(
            f"Toolchain Python post-install verification failed: {py_exe} not found"
        )
    _mark_component_completed(data_dir, "toolchain_python")
    _emit_progress(
        progress_cb,
        step_idx,
        total_steps,
        "toolchain_python",
        "toolchain.stage.python.bootstrap_pip",
        step_fraction=1.0,
    )
    return ComponentInstallResult(
        id="toolchain_python", status="installed", exit_code=0, detail=str(py_exe)
    )


def _install_cmake_ninja(
    data_dir: Path,
    *,
    config: InstallerConfig,
    proxy_url: str,
    step_idx: int,
    total_steps: int,
    progress_cb: ProgressCallback | None,
    log_cb: LogCallback | None,
    cancel_event: threading.Event | None,
) -> ComponentInstallResult:
    _check_cancel(cancel_event)
    py_exe = toolchain_python_exe(data_dir)
    _emit_progress(
        progress_cb,
        step_idx,
        total_steps,
        "cmake_ninja",
        "toolchain.stage.cmake_ninja.install",
        step_fraction=0.1,
    )
    cmd = [str(py_exe), "-m", "pip", "install", "--no-warn-script-location", "cmake", "ninja"]
    if proxy_url and proxy_url.strip():
        cmd.extend(["--proxy", proxy_url.strip()])
    if log_cb:
        log_cb("[toolchain] Installing cmake and ninja via pip...")
    rc, out = _run_subprocess(cmd, log_cb=log_cb, cancel_event=cancel_event, timeout=config.pip_timeout)
    if rc != 0:
        raise ToolchainInstallError(f"pip install cmake ninja failed (exit {rc}): {out[-400:]}")

    if not is_component_usable("cmake_ninja", data_dir):
        raise ToolchainInstallError(
            "CMake/Ninja post-install verification failed: executables not found"
        )
    _mark_component_completed(data_dir, "cmake_ninja")
    _emit_progress(
        progress_cb,
        step_idx,
        total_steps,
        "cmake_ninja",
        "toolchain.stage.cmake_ninja.install",
        step_fraction=1.0,
    )
    return ComponentInstallResult(id="cmake_ninja", status="installed", exit_code=0)


def _install_rocm_sdk(
    data_dir: Path,
    *,
    gpu_archs: list[str],
    rocm_version: str,
    config: InstallerConfig,
    proxy_url: str,
    step_idx: int,
    total_steps: int,
    progress_cb: ProgressCallback | None,
    log_cb: LogCallback | None,
    cancel_event: threading.Event | None,
) -> ComponentInstallResult:
    _check_cancel(cancel_event)
    py_exe = toolchain_python_exe(data_dir)
    _emit_progress(
        progress_cb,
        step_idx,
        total_steps,
        "rocm_sdk",
        "toolchain.stage.rocm_sdk.install",
        step_fraction=0.1,
    )
    cmd = build_rocm_pip_command(
        py_exe,
        rocm_version,
        gpu_archs=gpu_archs,
        index_url=config.rocm_index_url,
        extra_index_url=config.rocm_extra_index_url,
        proxy_url=proxy_url,
    )
    if log_cb:
        log_cb(f"[toolchain] Installing ROCm SDK {rocm_version} ({', '.join(gpu_archs) or 'generic'})...")
    rc, out = _run_subprocess(cmd, log_cb=log_cb, cancel_event=cancel_event, timeout=config.pip_timeout)
    if rc != 0:
        raise ToolchainInstallError(f"pip install ROCm SDK failed (exit {rc}): {out[-400:]}")

    _emit_progress(
        progress_cb,
        step_idx,
        total_steps,
        "rocm_sdk",
        "toolchain.stage.rocm_sdk.init",
        step_fraction=0.85,
    )
    _run_rocm_sdk_init(py_exe, log_cb=log_cb, cancel_event=cancel_event)

    if not is_component_usable("rocm_sdk", data_dir):
        raise ToolchainInstallError(
            "ROCm SDK post-install verification failed: core/devel/clang not detected"
        )
    _mark_component_completed(
        data_dir,
        "rocm_sdk",
        extra={
            "rocm_version": rocm_version,
            "rocm_channel": config.rocm_channel,
        },
    )
    _emit_progress(
        progress_cb,
        step_idx,
        total_steps,
        "rocm_sdk",
        "toolchain.stage.rocm_sdk.init",
        step_fraction=1.0,
    )
    return ComponentInstallResult(
        id="rocm_sdk", status="installed", exit_code=0, detail=rocm_version
    )


def _install_vs_buildtools(
    data_dir: Path,
    *,
    config: InstallerConfig,
    proxy_url: str,
    step_idx: int,
    total_steps: int,
    progress_cb: ProgressCallback | None,
    log_cb: LogCallback | None,
    admin_prompt_cb: AdminPromptCallback | None,
    cancel_event: threading.Event | None,
) -> ComponentInstallResult:
    _check_cancel(cancel_event)
    installer_dest = toolchain_downloads_dir(data_dir) / "vs_BuildTools.exe"

    def _on_dl(done: int, total: int) -> None:
        frac = (done / total) * 0.25 if total > 0 else 0.05
        _emit_progress(
            progress_cb,
            step_idx,
            total_steps,
            "vs_buildtools",
            "toolchain.stage.vs_buildtools.download",
            done,
            total,
            frac,
        )

    if log_cb:
        log_cb("[toolchain] Downloading Visual Studio 2022 Build Tools bootstrapper...")
    download_file_resumable(
        config.vs_buildtools_url,
        installer_dest,
        proxy_url=proxy_url,
        progress_cb=_on_dl,
        cancel_event=cancel_event,
        timeout=config.http_timeout,
    )

    _check_cancel(cancel_event)
    if log_cb:
        log_cb("[toolchain] Verifying Authenticode signature of vs_BuildTools.exe...")
    verify_authenticode_microsoft(installer_dest, timeout=config.http_timeout)

    _emit_progress(
        progress_cb,
        step_idx,
        total_steps,
        "vs_buildtools",
        "toolchain.stage.vs_buildtools.uac_prompt",
        step_fraction=0.3,
    )
    if admin_prompt_cb is not None:
        proceed = admin_prompt_cb("toolchain.uac.vs_buildtools")
        if proceed is False:
            raise UacCancelledError("User cancelled before UAC elevation prompt")

    _emit_progress(
        progress_cb,
        step_idx,
        total_steps,
        "vs_buildtools",
        "toolchain.stage.vs_buildtools.install",
        step_fraction=0.4,
    )
    params = " ".join(config.vs_buildtools_args)
    if log_cb:
        log_cb("[toolchain] Launching elevated VS 2022 Build Tools installer...")
    exit_code = _shell_execute_runas(installer_dest, params, cancel_event=cancel_event)

    if exit_code == VS_EXIT_SUCCESS:
        if not is_component_usable("vs_buildtools", data_dir):
            raise ToolchainInstallError(
                "Visual Studio 2022 Build Tools post-install verification failed: vcvars64/mt/rc not detected"
            )
        _mark_component_completed(data_dir, "vs_buildtools", extra={"reboot_required": False})
        _emit_progress(
            progress_cb,
            step_idx,
            total_steps,
            "vs_buildtools",
            "toolchain.stage.vs_buildtools.install",
            step_fraction=1.0,
        )
        return ComponentInstallResult(id="vs_buildtools", status="installed", exit_code=0)

    if exit_code == VS_EXIT_REBOOT_REQUIRED:
        _mark_component_completed(data_dir, "vs_buildtools", extra={"reboot_required": True})
        if log_cb:
            log_cb("[toolchain] VS Build Tools installed (exit 3010: Windows reboot recommended).")
        _emit_progress(
            progress_cb,
            step_idx,
            total_steps,
            "vs_buildtools",
            "toolchain.stage.vs_buildtools.install",
            step_fraction=1.0,
        )
        return ComponentInstallResult(
            id="vs_buildtools",
            status="reboot_required",
            exit_code=VS_EXIT_REBOOT_REQUIRED,
            detail="reboot_required",
        )

    raise ToolchainInstallError(
        f"Visual Studio 2022 Build Tools installer failed with exit code {exit_code}"
    )


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def install_toolchain(
    plan: InstallPlan,
    *,
    proxy_url: str = "",
    progress_cb: ProgressCallback | None = None,
    log_cb: LogCallback | None = None,
    admin_prompt_cb: AdminPromptCallback | None = None,
    cancel_event: threading.Event | None = None,
    config: InstallerConfig | None = None,
    enforce_disk_space: bool = False,
) -> InstallResult:
    """Execute an ``InstallPlan`` in canonical order with checkpoint resume & cancel support.

    Order: MinGit -> Toolchain Python -> CMake/Ninja -> ROCm SDK -> VS Build Tools.
    Previously completed components are skipped only when live usability verification passes.
    """
    cfg = config or InstallerConfig()
    dd = Path(plan.data_dir)
    toolchain_root(dd).mkdir(parents=True, exist_ok=True)
    toolchain_downloads_dir(dd).mkdir(parents=True, exist_ok=True)

    if enforce_disk_space and not plan.disk_space_ok:
        return InstallResult(
            status="failed",
            error="Insufficient free disk space for planned toolchain installation",
        )

    live_state = load_install_state(dd)
    completed_state = set(live_state.get("completed_components") or [])

    pending: list[InstallComponentPlan] = []
    skipped_ids: list[str] = []
    results: list[ComponentInstallResult] = []

    for comp in plan.components:
        if comp.already_installed:
            if comp.skip_reason == "state_completed" and not is_component_usable(comp.id, dd):
                _unmark_component_completed(dd, comp.id)
                if log_cb:
                    log_cb(f"[toolchain] Component {comp.id} marked completed in state.json is unusable; reinstalling.")
                pending.append(comp)
            else:
                skipped_ids.append(comp.id)
                results.append(
                    ComponentInstallResult(
                        id=comp.id,
                        status="skipped",
                        detail=comp.skip_reason or "detected",
                    )
                )
        elif comp.id in completed_state:
            if is_component_usable(comp.id, dd):
                skipped_ids.append(comp.id)
                results.append(
                    ComponentInstallResult(
                        id=comp.id,
                        status="skipped",
                        detail="state_completed",
                    )
                )
            else:
                _unmark_component_completed(dd, comp.id)
                if log_cb:
                    log_cb(f"[toolchain] Stale state.json entry for {comp.id}; component not usable, reinstalling.")
                pending.append(comp)
        else:
            pending.append(comp)

    if not pending:
        return InstallResult(
            status="succeeded",
            completed_components=[],
            skipped_components=skipped_ids,
            results=results,
        )

    completed_now: list[str] = []
    reboot_required = False
    total_steps = len(pending)

    for idx, comp in enumerate(pending, start=1):
        try:
            _check_cancel(cancel_event)
            if comp.id == "mingit":
                res = _install_mingit(
                    dd,
                    config=cfg,
                    proxy_url=proxy_url,
                    step_idx=idx,
                    total_steps=total_steps,
                    progress_cb=progress_cb,
                    log_cb=log_cb,
                    cancel_event=cancel_event,
                )
            elif comp.id == "toolchain_python":
                res = _install_toolchain_python(
                    dd,
                    config=cfg,
                    proxy_url=proxy_url,
                    step_idx=idx,
                    total_steps=total_steps,
                    progress_cb=progress_cb,
                    log_cb=log_cb,
                    cancel_event=cancel_event,
                )
            elif comp.id == "cmake_ninja":
                res = _install_cmake_ninja(
                    dd,
                    config=cfg,
                    proxy_url=proxy_url,
                    step_idx=idx,
                    total_steps=total_steps,
                    progress_cb=progress_cb,
                    log_cb=log_cb,
                    cancel_event=cancel_event,
                )
            elif comp.id == "rocm_sdk":
                res = _install_rocm_sdk(
                    dd,
                    gpu_archs=plan.gpu_archs,
                    rocm_version=plan.rocm_version,
                    config=cfg,
                    proxy_url=proxy_url,
                    step_idx=idx,
                    total_steps=total_steps,
                    progress_cb=progress_cb,
                    log_cb=log_cb,
                    cancel_event=cancel_event,
                )
            elif comp.id == "vs_buildtools":
                res = _install_vs_buildtools(
                    dd,
                    config=cfg,
                    proxy_url=proxy_url,
                    step_idx=idx,
                    total_steps=total_steps,
                    progress_cb=progress_cb,
                    log_cb=log_cb,
                    admin_prompt_cb=admin_prompt_cb,
                    cancel_event=cancel_event,
                )
            else:
                raise ToolchainInstallError(f"Unknown toolchain component: {comp.id!r}")

            results.append(res)
            completed_now.append(comp.id)
            if res.status == "reboot_required":
                reboot_required = True
        except UacCancelledError as exc:
            if log_cb:
                log_cb(f"[toolchain] UAC cancelled during {comp.id}: {exc}")
            results.append(
                ComponentInstallResult(
                    id=comp.id,
                    status="uac_cancelled",
                    exit_code=ERROR_CANCELLED,
                    detail=str(exc),
                )
            )
            return InstallResult(
                status="uac_cancelled",
                completed_components=completed_now,
                skipped_components=skipped_ids,
                failed_component=comp.id,
                uac_cancelled=True,
                error=str(exc),
                results=results,
            )
        except InstallCancelledError as exc:
            if log_cb:
                log_cb(f"[toolchain] Installation cancelled during {comp.id}.")
            results.append(
                ComponentInstallResult(id=comp.id, status="cancelled", detail=str(exc))
            )
            return InstallResult(
                status="cancelled",
                completed_components=completed_now,
                skipped_components=skipped_ids,
                failed_component=comp.id,
                cancelled=True,
                error=str(exc),
                results=results,
            )
        except Exception as exc:
            msg = _redact_credentials(str(exc))
            if log_cb:
                log_cb(f"[toolchain] ERROR installing {comp.id}: {msg}")
            results.append(
                ComponentInstallResult(id=comp.id, status="failed", detail=msg)
            )
            return InstallResult(
                status="failed",
                completed_components=completed_now,
                skipped_components=skipped_ids,
                failed_component=comp.id,
                error=msg,
                results=results,
            )

    return InstallResult(
        status="succeeded_reboot_required" if reboot_required else "succeeded",
        completed_components=completed_now,
        skipped_components=skipped_ids,
        reboot_required=reboot_required,
        results=results,
    )
