"""Single-backend process manager for RDNA-Boosts `llama-server.exe`.

Features:
- Windows JobObject (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) via kernel32.dll so child
  processes cannot survive launcher termination or crash.
- Bounded ring buffer (deque maxlen=4000) with async stdout/stderr reader thread and
  observer callbacks invoked strictly outside internal locks.
- Proxy-bypassing HTTP /health probe (brackets IPv6 literals, never routes loopback
  through system proxy).
- Stray `llama-server.exe` detection and cleanup.
"""
from __future__ import annotations

import collections
import ctypes
import ipaddress
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

ServerState = Literal["stopped", "starting", "running", "stopping", "crashed"]

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_CREATE_NEW_PROCESS_GROUP = 0x00000200 if os.name == "nt" else 0
_JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


if os.name == "nt":
    import ctypes.wintypes as _wt

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", _wt.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", _wt.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", _wt.DWORD),
            ("SchedulingClass", _wt.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


class _WindowsJobObject:
    """Thin RAII wrapper around a Windows Job Object with KILL_ON_JOB_CLOSE."""

    def __init__(self) -> None:
        self._handle: int | None = None
        if os.name != "nt":
            return
        try:
            k32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            k32.CreateJobObjectW.restype = _wt.HANDLE
            k32.SetInformationJobObject.argtypes = [_wt.HANDLE, ctypes.c_int, ctypes.c_void_p, _wt.DWORD]
            k32.SetInformationJobObject.restype = _wt.BOOL
            k32.AssignProcessToJobObject.argtypes = [_wt.HANDLE, _wt.HANDLE]
            k32.AssignProcessToJobObject.restype = _wt.BOOL
            k32.TerminateJobObject.argtypes = [_wt.HANDLE, _wt.UINT]
            k32.TerminateJobObject.restype = _wt.BOOL
            k32.CloseHandle.argtypes = [_wt.HANDLE]
            k32.CloseHandle.restype = _wt.BOOL
            self._k32 = k32

            h_job = k32.CreateJobObjectW(None, None)
            if not h_job:
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(
                h_job,
                _JOB_OBJECT_EXTENDED_LIMIT_INFO,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                k32.CloseHandle(h_job)
                return
            self._handle = int(h_job)
        except Exception:
            self._handle = None

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign_process(self, proc: subprocess.Popen[str]) -> bool:
        if self._handle is None or os.name != "nt":
            return False
        raw_handle = getattr(proc, "_handle", None)
        if not raw_handle:
            return False
        try:
            return bool(self._k32.AssignProcessToJobObject(_wt.HANDLE(self._handle), _wt.HANDLE(int(raw_handle))))
        except Exception:
            return False

    def terminate(self, exit_code: int = 1) -> bool:
        if self._handle is None or os.name != "nt":
            return False
        try:
            return bool(self._k32.TerminateJobObject(_wt.HANDLE(self._handle), int(exit_code)))
        except Exception:
            return False

    def close(self) -> None:
        if self._handle is not None and os.name == "nt":
            try:
                self._k32.CloseHandle(_wt.HANDLE(self._handle))
            except Exception:
                pass
            self._handle = None


def _tree_kill_pid(pid: int) -> None:
    """Terminate a process and all descendants."""
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(int(pid))],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
                creationflags=_CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError):
            pass


def _format_url_host(host: str) -> str:
    addr = (host or "").strip()
    if addr in ("::", "[::]"):
        return "[::1]"
    if addr in ("0.0.0.0", ""):
        return "127.0.0.1"
    # Strip existing brackets before validating
    bare = addr[1:-1] if (addr.startswith("[") and addr.endswith("]")) else addr
    try:
        ip = ipaddress.ip_address(bare)
        if isinstance(ip, ipaddress.IPv6Address):
            return "[::1]" if ip.is_unspecified else f"[{ip.compressed}]"
        return "127.0.0.1" if ip.is_unspecified else str(ip)
    except ValueError:
        return bare


@dataclass
class ServerStatus:
    state: ServerState
    pid: int | None
    exit_code: int | None
    started_at: float | None
    command: list[str]
    job_attached: bool
    log_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "pid": self.pid,
            "exit_code": self.exit_code,
            "started_at": self.started_at,
            "command": list(self.command),
            "job_attached": self.job_attached,
            "log_count": self.log_count,
        }


class LlamaServerManager:
    """Manages lifecycle, logs, JobObject ownership, and health probing for llama-server.exe."""

    def __init__(self, log_capacity: int = 4000) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._job: _WindowsJobObject | None = None
        self._job_attached: bool = False
        self._reader: threading.Thread | None = None
        self._logs: collections.deque[str] = collections.deque(maxlen=max(100, int(log_capacity)))
        self._state: ServerState = "stopped"
        self._exit_code: int | None = None
        self._started_at: float | None = None
        self._command: list[str] = []
        self._stopping: bool = False
        self._log_listeners: list[Callable[[str], None]] = []
        self._state_listeners: list[Callable[[ServerState], None]] = []

    def add_log_listener(self, cb: Callable[[str], None]) -> None:
        with self._lock:
            if cb not in self._log_listeners:
                self._log_listeners.append(cb)

    def remove_log_listener(self, cb: Callable[[str], None]) -> None:
        with self._lock:
            if cb in self._log_listeners:
                self._log_listeners.remove(cb)

    def add_state_listener(self, cb: Callable[[ServerState], None]) -> None:
        with self._lock:
            if cb not in self._state_listeners:
                self._state_listeners.append(cb)

    def remove_state_listener(self, cb: Callable[[ServerState], None]) -> None:
        with self._lock:
            if cb in self._state_listeners:
                self._state_listeners.remove(cb)

    def _emit_state(self, new_state: ServerState) -> None:
        """Transition state under lock and invoke listeners strictly outside the lock."""
        with self._lock:
            if self._state == new_state:
                return
            self._state = new_state
            listeners = list(self._state_listeners)
        for cb in listeners:
            try:
                cb(new_state)
            except Exception:
                pass

    def _append_log(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        with self._lock:
            self._logs.append(clean)
            listeners = list(self._log_listeners)
        for cb in listeners:
            try:
                cb(clean)
            except Exception:
                pass

    def start(
        self,
        cmd: list[str],
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        clear_logs: bool = True,
        new_process_group: bool = False,
    ) -> ServerStatus:
        """Spawn the server process and attach it to a kill-on-close JobObject."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError(f"Server is already running (pid={self._proc.pid}).")
            if clear_logs:
                self._logs.clear()
            self._stopping = False
            self._exit_code = None
            self._job_attached = False
            self._command = [str(x) for x in cmd]
            self._started_at = time.time()

            merged_env = os.environ.copy()
            if env:
                for k, v in env.items():
                    if v is None:
                        merged_env.pop(k, None)
                    else:
                        merged_env[str(k)] = str(v)

            kwargs: dict[str, Any] = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "stdin": subprocess.DEVNULL,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "bufsize": 1,
                "env": merged_env,
                "cwd": str(cwd) if cwd else None,
            }
            if os.name == "nt":
                flags = _CREATE_NO_WINDOW
                if new_process_group:
                    flags |= _CREATE_NEW_PROCESS_GROUP
                kwargs["creationflags"] = flags

            if self._job is None or not self._job.active:
                self._job = _WindowsJobObject()

            try:
                self._proc = subprocess.Popen(self._command, **kwargs)
            except Exception:
                # Reset stale launch metadata on failed spawn
                self._proc = None
                self._started_at = None
                self._command = []
                self._job_attached = False
                raise

            self._job_attached = self._job.assign_process(self._proc)
            proc_ref = self._proc

        # Transition starting -> running BEFORE starting reader thread so _pump()
        # finishing immediately can never be overwritten back to "running".
        self._emit_state("starting")
        with self._lock:
            still_alive = (self._proc is proc_ref and proc_ref.poll() is None)
        if still_alive:
            self._emit_state("running")

        def _pump() -> None:
            try:
                if proc_ref.stdout is not None:
                    for raw_line in proc_ref.stdout:
                        self._append_log(raw_line)
            finally:
                if proc_ref.stdout is not None:
                    try:
                        proc_ref.stdout.close()
                    except OSError:
                        pass
                rc = proc_ref.wait()
                with self._lock:
                    was_stopping = self._stopping
                    self._exit_code = rc
                    if self._proc is proc_ref:
                        self._proc = None
                next_state: ServerState = "stopped" if (was_stopping or rc == 0) else "crashed"
                self._emit_state(next_state)

        reader = threading.Thread(target=_pump, name="rdna-server-log", daemon=True)
        with self._lock:
            self._reader = reader
        reader.start()

        return self.status()

    def stop(self, timeout: float = 8.0) -> ServerStatus:
        """Gracefully terminate the managed server process (and any descendants)."""
        with self._lock:
            proc = self._proc
            reader = self._reader
            job = self._job
            job_attached = self._job_attached
            if proc is None:
                self._stopping = False
                already_dead = True
            elif proc.poll() is not None:
                self._exit_code = proc.returncode
                self._proc = None
                self._stopping = False
                already_dead = True
            else:
                self._stopping = True
                already_dead = False

        if already_dead:
            if reader is not None and reader.is_alive():
                reader.join(timeout=2.0)
            self._emit_state("stopped")
            return self.status()

        assert proc is not None
        self._emit_state("stopping")
        try:
            proc.terminate()
            try:
                proc.wait(timeout=max(0.5, float(timeout)))
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    if job is not None and job.active and job_attached:
                        job.terminate(exit_code=1)
                    _tree_kill_pid(proc.pid)
                else:
                    proc.kill()
                proc.wait(timeout=3.0)
        except OSError:
            pass
        finally:
            if os.name == "nt":
                if proc.poll() is None:
                    _tree_kill_pid(proc.pid)
                if job is not None and job.active and job_attached:
                    job.terminate(exit_code=0)

        with self._lock:
            reader = self._reader
        if reader is not None and reader.is_alive():
            reader.join(timeout=2.0)

        with self._lock:
            if self._proc is proc:
                self._exit_code = proc.returncode
                self._proc = None
            elif self._exit_code is None and proc.returncode is not None:
                self._exit_code = proc.returncode
            self._stopping = False
        self._emit_state("stopped")
        return self.status()

    def status(self) -> ServerStatus:
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is not None:
                self._exit_code = proc.returncode
                self._proc = None
                if self._state in ("starting", "running", "stopping"):
                    self._state = "stopped" if (self._stopping or self._exit_code == 0) else "crashed"
            pid = self._proc.pid if (self._proc is not None and self._proc.poll() is None) else None
            return ServerStatus(
                state=self._state,
                pid=pid,
                exit_code=self._exit_code,
                started_at=self._started_at,
                command=list(self._command),
                job_attached=self._job_attached,
                log_count=len(self._logs),
            )

    def get_logs(self, tail: int = 200) -> list[str]:
        with self._lock:
            if tail <= 0:
                return []
            items = list(self._logs)
            return items[-int(tail):]

    def close(self) -> None:
        self.stop(timeout=4.0)
        with self._lock:
            if self._job is not None:
                self._job.close()
                self._job = None

    @staticmethod
    def find_stray_servers(image_name: str = "llama-server.exe") -> list[dict[str, Any]]:
        """List running stray server processes by executable image name (no GPU access)."""
        found: list[dict[str, Any]] = []
        if os.name == "nt":
            try:
                proc = subprocess.run(
                    ["tasklist", "/FI", f"IMAGENAME eq {image_name}", "/FO", "CSV", "/NH"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    creationflags=_CREATE_NO_WINDOW,
                )
                for line in proc.stdout.splitlines():
                    line = line.strip()
                    if not line or line.startswith("INFO:"):
                        continue
                    parts = [p.strip().strip('"') for p in line.split('","')]
                    if len(parts) >= 2 and parts[0].lower() == image_name.lower():
                        try:
                            pid = int(parts[1])
                        except ValueError:
                            continue
                        found.append({"pid": pid, "name": parts[0]})
            except (OSError, subprocess.SubprocessError):
                return []
        return found

    def terminate_strays(self, image_name: str = "llama-server.exe") -> int:
        """Force-stop any running stray llama-server.exe processes. Returns count killed."""
        strays = self.find_stray_servers(image_name=image_name)
        if not strays or os.name != "nt":
            return 0
        killed = 0
        for item in strays:
            pid = int(item["pid"])
            try:
                res = subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    creationflags=_CREATE_NO_WINDOW,
                )
                if res.returncode == 0:
                    killed += 1
            except (OSError, subprocess.SubprocessError):
                continue
        return killed

    @staticmethod
    def probe_health(host: str = "127.0.0.1", port: int = 8080, timeout: float = 1.5) -> dict[str, Any]:
        """Probe llama-server `/health` endpoint while strictly bypassing all proxies."""
        addr = _format_url_host(host)
        url = f"http://{addr}:{int(port)}/health"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(url, method="GET")
        try:
            with opener.open(req, timeout=max(0.2, float(timeout))) as resp:
                status_code = int(getattr(resp, "status", 200))
                body = resp.read(2048).decode("utf-8", errors="replace")
                return {"ok": status_code == 200, "status": status_code, "url": url, "body": body}
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read(1024).decode("utf-8", errors="replace")
            except Exception:
                pass
            return {"ok": False, "status": int(exc.code), "url": url, "body": body}
        except Exception as exc:
            return {"ok": False, "status": None, "url": url, "error": f"{type(exc).__name__}: {exc}"}
