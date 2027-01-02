"""Pure-stdlib process discovery, liveness, port ownership, and loaded-DLL probes.

Provides read-only, zero-GPU-allocation probes for automated CLI verification:
- `list_running_processes(image_name)` — list matching processes (`pid`, `name`) via
  native Unicode Toolhelp32 on Windows (with OEM-decoded `tasklist` fallback).
- `is_pid_running(pid)` — cross-platform liveness probe using `WaitForSingleObject`
  on Windows so exited processes with exit code 259 are never misreported as alive.
- `get_process_tree_pids(root_pid)` — collect `root_pid` and all descendant PIDs.
- `get_listening_pids_for_port(port, host="")` — Windows `iphlpapi.dll` TCP listener
  owner PID lookup to prevent port-hijack false readiness.
- `probe_loaded_dlls(pid, engine_dir=..., key_patterns=...)` — Windows Toolhelp32
  enumeration of actually loaded engine/ROCm DLLs with disk path, size, and SHA-256.
"""
from __future__ import annotations

import ctypes
import errno
import ipaddress
import locale
import os
import socket
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any

from ..hardware.rocm_runtime import sha256_file

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0x00000000
_WAIT_TIMEOUT = 0x00000102
_STILL_ACTIVE = 259
_ERROR_ACCESS_DENIED = 5
_TH32CS_SNAPPROCESS = 0x00000002
_TH32CS_SNAPMODULE = 0x00000008
_TH32CS_SNAPMODULE32 = 0x00000010
_ERROR_BAD_LENGTH = 24
_ERROR_INSUFFICIENT_BUFFER = 122
_TCP_TABLE_OWNER_PID_LISTENER = 3
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

DEFAULT_KEY_MODULE_PREFIXES: tuple[str, ...] = (
    "ggml",
    "llama",
    "mtmd",
    "amdhip",
    "hiprtc",
    "rocblas",
    "hipblas",
    "rocm",
    "amd_comgr",
    "hsa-runtime",
    "libomp",
    "hipfft",
    "hiprand",
    "hipsparse",
    "rocsolver",
    "rocsparse",
)

if os.name == "nt":
    import ctypes.wintypes as _wt

    class _MODULEENTRY32W(ctypes.Structure):
        """Win32/Win64 MODULEENTRY32W (1080 bytes on x64)."""

        _fields_ = [
            ("dwSize", _wt.DWORD),
            ("th32ModuleID", _wt.DWORD),
            ("th32ProcessID", _wt.DWORD),
            ("GlblcntUsage", _wt.DWORD),
            ("ProccntUsage", _wt.DWORD),
            ("modBaseAddr", ctypes.POINTER(_wt.BYTE)),
            ("modBaseSize", _wt.DWORD),
            ("hModule", _wt.HMODULE),
            ("szModule", _wt.WCHAR * 256),
            ("szExePath", _wt.WCHAR * 260),
        ]

    class _PROCESSENTRY32W(ctypes.Structure):
        """Win32/Win64 PROCESSENTRY32W (568 bytes on x64)."""

        _fields_ = [
            ("dwSize", _wt.DWORD),
            ("cntUsage", _wt.DWORD),
            ("th32ProcessID", _wt.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", _wt.DWORD),
            ("cntThreads", _wt.DWORD),
            ("th32ParentProcessID", _wt.DWORD),
            ("pcPriClassBase", _wt.LONG),
            ("dwFlags", _wt.DWORD),
            ("szExeFile", _wt.WCHAR * 260),
        ]

    class _MIB_TCPROW_OWNER_PID(ctypes.Structure):
        _fields_ = [
            ("dwState", _wt.DWORD),
            ("dwLocalAddr", _wt.DWORD),
            ("dwLocalPort", _wt.DWORD),
            ("dwRemoteAddr", _wt.DWORD),
            ("dwRemotePort", _wt.DWORD),
            ("dwOwningPid", _wt.DWORD),
        ]

    class _MIB_TCP6ROW_OWNER_PID(ctypes.Structure):
        _fields_ = [
            ("ucLocalAddr", ctypes.c_ubyte * 16),
            ("dwLocalScopeId", _wt.DWORD),
            ("dwLocalPort", _wt.DWORD),
            ("ucRemoteAddr", ctypes.c_ubyte * 16),
            ("dwRemoteScopeId", _wt.DWORD),
            ("dwRemotePort", _wt.DWORD),
            ("dwState", _wt.DWORD),
            ("dwOwningPid", _wt.DWORD),
        ]


def _win_oem_encoding() -> str:
    if os.name == "nt":
        try:
            cp = int(ctypes.windll.kernel32.GetOEMCP())
            if cp > 0:
                return f"cp{cp}"
        except Exception:
            pass
    return locale.getpreferredencoding(False) or "utf-8"


def _snapshot_processes_win() -> list[tuple[int, int, str]] | None:
    """Return `[(pid, parent_pid, exe_name), ...]` via Toolhelp32W, or None on error."""
    if os.name != "nt":
        return None
    try:
        k32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        k32.CreateToolhelp32Snapshot.argtypes = [_wt.DWORD, _wt.DWORD]
        k32.CreateToolhelp32Snapshot.restype = _wt.HANDLE
        k32.Process32FirstW.argtypes = [_wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32FirstW.restype = _wt.BOOL
        k32.Process32NextW.argtypes = [_wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        k32.Process32NextW.restype = _wt.BOOL
        k32.CloseHandle.argtypes = [_wt.HANDLE]
        k32.CloseHandle.restype = _wt.BOOL

        snap = k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
        if not snap or snap == _INVALID_HANDLE_VALUE:
            return None
        rows: list[tuple[int, int, str]] = []
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            if not k32.Process32FirstW(snap, ctypes.byref(entry)):
                return None
            while True:
                rows.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID), str(entry.szExeFile or "")))
                entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
                if not k32.Process32NextW(snap, ctypes.byref(entry)):
                    break
        finally:
            k32.CloseHandle(snap)
        return rows
    except Exception:
        return None


def list_running_processes(image_name: str = "llama-server.exe") -> list[dict[str, Any]]:
    """Return running processes matching `image_name` as `[{'pid': int, 'name': str}]`."""
    target = str(image_name or "").strip()
    if not target:
        return []
    target_cf = target.casefold()
    found: list[dict[str, Any]] = []

    if os.name == "nt":
        rows = _snapshot_processes_win()
        if rows is not None:
            for pid, _ppid, name in rows:
                if name.casefold() == target_cf:
                    found.append({"pid": pid, "name": name})
            return sorted(found, key=lambda item: int(item["pid"]))

        # Fallback to tasklist with system OEM encoding.
        try:
            proc = subprocess.run(
                ["tasklist", "/FI", f"IMAGENAME eq {target}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                encoding=_win_oem_encoding(),
                errors="replace",
                timeout=5.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            for raw_line in proc.stdout.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("INFO:"):
                    continue
                parts = [p.strip().strip('"') for p in line.split('","')]
                if len(parts) >= 2 and parts[0].casefold() == target_cf:
                    try:
                        pid = int(parts[1])
                    except ValueError:
                        continue
                    found.append({"pid": pid, "name": parts[0]})
        except (OSError, subprocess.SubprocessError):
            return []
        return sorted(found, key=lambda item: int(item["pid"]))

    # POSIX best-effort via /proc (pure stdlib, no subprocess)
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if comm.casefold() == target_cf:
                found.append({"pid": int(entry.name), "name": comm})
    return sorted(found, key=lambda item: int(item["pid"]))


def get_process_tree_pids(root_pid: int) -> set[int]:
    """Return `{root_pid}` plus all live descendant PIDs (best-effort)."""
    if isinstance(root_pid, bool) or not isinstance(root_pid, int) or root_pid <= 0 or root_pid > 0xFFFFFFFF:
        return set()
    tree: set[int] = {root_pid}
    if os.name == "nt":
        rows = _snapshot_processes_win()
        if rows is None:
            return tree
        children: dict[int, list[int]] = {}
        for pid, ppid, _name in rows:
            children.setdefault(ppid, []).append(pid)
        queue: deque[int] = deque([root_pid])
        while queue:
            cur = queue.popleft()
            for child in children.get(cur, ()):
                if child not in tree:
                    tree.add(child)
                    queue.append(child)
        return tree

    proc_root = Path("/proc")
    if proc_root.is_dir():
        children = {}
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="replace")
                rparen = stat_txt.rfind(")")
                if rparen == -1:
                    continue
                fields = stat_txt[rparen + 2:].split()
                ppid = int(fields[1])
                children.setdefault(ppid, []).append(int(entry.name))
            except (OSError, IndexError, ValueError):
                continue
        queue = deque([root_pid])
        while queue:
            cur = queue.popleft()
            for child in children.get(cur, ()):
                if child not in tree:
                    tree.add(child)
                    queue.append(child)
    return tree


def is_pid_running(pid: int) -> bool:
    """Return True if process `pid` is currently alive.

    On Windows uses `SYNCHRONIZE` + `WaitForSingleObject(handle, 0) == WAIT_TIMEOUT`
    so a terminated process whose exit code happens to be `259` (`STILL_ACTIVE`)
    is not misreported as alive even while another handle remains open.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or pid > 0xFFFFFFFF:
        return False

    if os.name == "nt":
        k32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        k32.OpenProcess.argtypes = [_wt.DWORD, _wt.BOOL, _wt.DWORD]
        k32.OpenProcess.restype = _wt.HANDLE
        k32.WaitForSingleObject.argtypes = [_wt.HANDLE, _wt.DWORD]
        k32.WaitForSingleObject.restype = _wt.DWORD
        k32.GetExitCodeProcess.argtypes = [_wt.HANDLE, ctypes.POINTER(_wt.DWORD)]
        k32.GetExitCodeProcess.restype = _wt.BOOL
        k32.CloseHandle.argtypes = [_wt.HANDLE]
        k32.CloseHandle.restype = _wt.BOOL

        ctypes.set_last_error(0)
        handle = k32.OpenProcess(_SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        has_sync = True
        if not handle:
            err = ctypes.get_last_error()
            if err == _ERROR_ACCESS_DENIED:
                handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                has_sync = False
            if not handle:
                return False
        try:
            if has_sync:
                wait_res = int(k32.WaitForSingleObject(handle, 0))
                if wait_res == _WAIT_TIMEOUT:
                    return True
                if wait_res == _WAIT_OBJECT_0:
                    return False
            exit_code = _wt.DWORD(0)
            ok = k32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            if not ok:
                return False
            return int(exit_code.value) == _STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return False
        if exc.errno == errno.EPERM:
            return True
        return False


def _ip_matches_listener(target_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None, local_ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if target_ip is None:
        return True
    # P2-2: strictly isolate IPv4 vs IPv6 so `[::]:port` (IPV6_V6ONLY=1) never blocks IPv4.
    if isinstance(target_ip, ipaddress.IPv4Address):
        if not isinstance(local_ip, ipaddress.IPv4Address):
            return False
        return target_ip.is_unspecified or local_ip.is_unspecified or local_ip == target_ip
    if not isinstance(local_ip, ipaddress.IPv6Address):
        return False
    return target_ip.is_unspecified or local_ip.is_unspecified or local_ip == target_ip


def get_listening_pids_for_port(port: int, host: str = "") -> list[int] | None:
    """Return sorted owning PID(s) listening on TCP `port` (Windows `iphlpapi`), or None if unavailable."""
    if os.name != "nt":
        return None
    try:
        port_int = int(port)
    except (TypeError, ValueError):
        return None
    if port_int <= 0 or port_int > 65535:
        return None

    target_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    raw_host = str(host or "").strip()
    if raw_host:
        bare = raw_host[1:-1] if (raw_host.startswith("[") and raw_host.endswith("]")) else raw_host
        try:
            target_ip = ipaddress.ip_address(bare)
        except ValueError:
            target_ip = None

    try:
        iphlp = ctypes.WinDLL("iphlpapi.dll", use_last_error=True)
        iphlp.GetExtendedTcpTable.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_wt.DWORD),
            _wt.BOOL,
            _wt.ULONG,
            ctypes.c_int,
            _wt.ULONG,
        ]
        iphlp.GetExtendedTcpTable.restype = _wt.DWORD
    except Exception:
        return None

    owners: set[int] = set()
    any_family_ok = False

    def _scan_table(af: int, row_cls: type[ctypes.Structure], addr_fn: Any) -> bool:
        size = _wt.DWORD(0)
        rc = int(iphlp.GetExtendedTcpTable(None, ctypes.byref(size), False, af, _TCP_TABLE_OWNER_PID_LISTENER, 0))
        if rc not in (0, _ERROR_INSUFFICIENT_BUFFER) or size.value < 4:
            return False
        for _ in range(3):
            buf = ctypes.create_string_buffer(max(4, int(size.value)))
            rc = int(iphlp.GetExtendedTcpTable(buf, ctypes.byref(size), False, af, _TCP_TABLE_OWNER_PID_LISTENER, 0))
            if rc == _ERROR_INSUFFICIENT_BUFFER:
                continue
            if rc != 0:
                return False
            num_entries = int(_wt.DWORD.from_buffer(buf, 0).value)
            row_size = ctypes.sizeof(row_cls)
            offset = 4
            for _idx in range(num_entries):
                if offset + row_size > len(buf):
                    break
                row = row_cls.from_buffer_copy(buf, offset)
                offset += row_size
                local_port = socket.ntohs(int(row.dwLocalPort) & 0xFFFF)
                if local_port != port_int:
                    continue
                try:
                    local_ip = addr_fn(row)
                except ValueError:
                    continue
                if _ip_matches_listener(target_ip, local_ip):
                    owners.add(int(row.dwOwningPid))
            return True
        return False

    scan_v4 = target_ip is None or isinstance(target_ip, ipaddress.IPv4Address)
    scan_v6 = target_ip is None or isinstance(target_ip, ipaddress.IPv6Address)
    if scan_v4 and _scan_table(
        socket.AF_INET,
        _MIB_TCPROW_OWNER_PID,
        lambda r: ipaddress.IPv4Address(int(r.dwLocalAddr).to_bytes(4, "little")),
    ):
        any_family_ok = True
    if scan_v6 and _scan_table(
        socket.AF_INET6,
        _MIB_TCP6ROW_OWNER_PID,
        lambda r: ipaddress.IPv6Address(bytes(r.ucLocalAddr)),
    ):
        any_family_ok = True

    if not any_family_ok:
        return None
    return sorted(owners)


def _is_path_within(candidate: Path, root: Path) -> bool:
    """Return True if resolved `candidate` equals `root` or lies within its subtree."""
    try:
        cand_res = candidate.resolve()
        root_res = root.resolve()
    except OSError:
        return False
    if os.name == "nt":
        cand_str = os.path.normcase(str(cand_res))
        root_str = os.path.normcase(str(root_res))
        try:
            return os.path.commonpath([cand_str, root_str]) == root_str
        except ValueError:
            return False
    try:
        cand_res.relative_to(root_res)
        return True
    except ValueError:
        return False


def _matches_key_module(name: str, prefixes: tuple[str, ...]) -> bool:
    low = name.lower()
    return any(low.startswith(prefix) for prefix in prefixes if prefix)


def _format_win_error(err_code: int) -> str:
    if not err_code:
        return "unknown Windows error"
    try:
        return f"WinError {err_code}: {ctypes.FormatError(err_code).strip()}"
    except Exception:
        return f"WinError {err_code}"


def probe_loaded_dlls(
    pid: int,
    *,
    engine_dir: Path | None = None,
    key_patterns: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Enumerate loaded modules for `pid` and hash key engine/ROCm DLLs."""
    if isinstance(pid, bool) or not isinstance(pid, int):
        try:
            if isinstance(pid, bool):
                raise ValueError("bool is not a PID")
            pid_int = int(pid)
        except (TypeError, ValueError):
            return {
                "pid": pid,
                "probe_ok": False,
                "error": f"Invalid PID: {pid!r}",
                "total_module_count": 0,
                "engine_dir": None,
                "modules": [],
            }
    else:
        pid_int = pid

    resolved_engine_dir: Path | None = None
    if engine_dir is not None:
        try:
            resolved_engine_dir = Path(engine_dir).resolve()
        except OSError:
            resolved_engine_dir = Path(engine_dir)

    if pid_int <= 0 or pid_int > 0xFFFFFFFF:
        return {
            "pid": pid_int,
            "probe_ok": False,
            "error": f"Invalid PID: {pid_int}",
            "total_module_count": 0,
            "engine_dir": str(resolved_engine_dir) if resolved_engine_dir else None,
            "modules": [],
        }

    if os.name != "nt":
        return {
            "pid": pid_int,
            "probe_ok": False,
            "error": "Loaded DLL probing via Toolhelp32 is only supported on Windows.",
            "total_module_count": 0,
            "engine_dir": str(resolved_engine_dir) if resolved_engine_dir else None,
            "modules": [],
        }

    prefixes = tuple(
        str(p).strip().lower()
        for p in (DEFAULT_KEY_MODULE_PREFIXES if key_patterns is None else key_patterns)
        if str(p).strip()
    )

    k32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
    k32.CreateToolhelp32Snapshot.argtypes = [_wt.DWORD, _wt.DWORD]
    k32.CreateToolhelp32Snapshot.restype = _wt.HANDLE
    k32.Module32FirstW.argtypes = [_wt.HANDLE, ctypes.POINTER(_MODULEENTRY32W)]
    k32.Module32FirstW.restype = _wt.BOOL
    k32.Module32NextW.argtypes = [_wt.HANDLE, ctypes.POINTER(_MODULEENTRY32W)]
    k32.Module32NextW.restype = _wt.BOOL
    k32.CloseHandle.argtypes = [_wt.HANDLE]
    k32.CloseHandle.restype = _wt.BOOL

    snap = None
    last_err = 0
    for attempt in range(5):
        ctypes.set_last_error(0)
        snap = k32.CreateToolhelp32Snapshot(_TH32CS_SNAPMODULE | _TH32CS_SNAPMODULE32, pid_int)
        if snap and snap != _INVALID_HANDLE_VALUE:
            break
        last_err = ctypes.get_last_error()
        if last_err == _ERROR_BAD_LENGTH and attempt < 4:
            time.sleep(0.05)
            continue
        return {
            "pid": pid_int,
            "probe_ok": False,
            "error": f"CreateToolhelp32Snapshot failed ({_format_win_error(last_err)})",
            "total_module_count": 0,
            "engine_dir": str(resolved_engine_dir) if resolved_engine_dir else None,
            "modules": [],
        }

    raw_modules: list[tuple[str, str]] = []
    try:
        entry = _MODULEENTRY32W()
        entry.dwSize = ctypes.sizeof(_MODULEENTRY32W)
        ctypes.set_last_error(0)
        if not k32.Module32FirstW(snap, ctypes.byref(entry)):
            err_code = ctypes.get_last_error()
            return {
                "pid": pid_int,
                "probe_ok": False,
                "error": f"Module32FirstW failed ({_format_win_error(err_code)})",
                "total_module_count": 0,
                "engine_dir": str(resolved_engine_dir) if resolved_engine_dir else None,
                "modules": [],
            }
        while True:
            mod_name = str(entry.szModule or "").strip()
            mod_path = str(entry.szExePath or "").strip()
            if mod_path or mod_name:
                raw_modules.append((mod_name, mod_path))
            entry.dwSize = ctypes.sizeof(_MODULEENTRY32W)
            if not k32.Module32NextW(snap, ctypes.byref(entry)):
                break
    finally:
        k32.CloseHandle(snap)

    seen_paths: set[str] = set()
    matched: list[dict[str, Any]] = []
    for mod_name, mod_path in raw_modules:
        if not mod_path:
            continue
        raw_p = Path(mod_path)
        try:
            real_p = raw_p.resolve()
        except OSError:
            real_p = raw_p
        dedup_key = os.path.normcase(str(real_p))
        if dedup_key in seen_paths:
            continue
        seen_paths.add(dedup_key)

        eff_name = mod_name or real_p.name
        suffix_low = real_p.suffix.lower()
        in_engine = bool(
            resolved_engine_dir is not None
            and suffix_low in (".dll", ".exe")
            and _is_path_within(real_p, resolved_engine_dir)
        )
        is_key_name = _matches_key_module(eff_name, prefixes)
        if not (in_engine or is_key_name):
            continue

        size_bytes: int | None = None
        digest: str | None = None
        try:
            if real_p.is_file():
                size_bytes = int(real_p.stat().st_size)
                digest = sha256_file(real_p)
        except OSError:
            pass

        matched.append(
            {
                "name": eff_name,
                "path": str(real_p),
                "size_bytes": size_bytes,
                "sha256": digest,
                "in_engine_dir": in_engine,
            }
        )

    matched.sort(key=lambda item: (not bool(item["in_engine_dir"]), item["name"].lower(), item["path"].lower()))
    return {
        "pid": pid_int,
        "probe_ok": True,
        "error": None,
        "total_module_count": len(raw_modules),
        "engine_dir": str(resolved_engine_dir) if resolved_engine_dir else None,
        "modules": matched,
    }


__all__ = [
    "DEFAULT_KEY_MODULE_PREFIXES",
    "get_listening_pids_for_port",
    "get_process_tree_pids",
    "is_pid_running",
    "list_running_processes",
    "probe_loaded_dlls",
]
