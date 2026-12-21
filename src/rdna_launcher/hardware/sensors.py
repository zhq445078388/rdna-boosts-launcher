"""Zero-VRAM Windows telemetry via `gdi32.dll!D3DKMTQueryStatistics` & DXGI.

Never allocates VRAM, never queries PDH GPU counters (avoids Task Manager stalls),
and reports both Dedicated VRAM and WDDM Shared Memory (Non Local Usage), plus
host RAM (`GlobalMemoryStatusEx`) and optional target process WorkingSet.
"""
from __future__ import annotations

import ctypes
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GpuVramReading:
    luid: str
    hw_key: str
    name: str
    vendor_id: int
    total_bytes: int
    used_bytes: int
    free_bytes: int
    shared_used_bytes: int
    shared_limit_bytes: int
    dxgi_budget_bytes: int | None = None
    self_bytes: int = 0

    @property
    def shared_ratio(self) -> float:
        if self.shared_limit_bytes <= 0:
            return 0.0
        return self.shared_used_bytes / self.shared_limit_bytes

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["shared_ratio"] = round(self.shared_ratio, 4)
        return d


@dataclass
class HostMemoryReading:
    total_bytes: int
    available_bytes: int
    used_bytes: int
    load_percent: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelemetrySnapshot:
    ok: bool
    method: str
    elapsed_ms: int
    adapters: list[GpuVramReading] = field(default_factory=list)
    host_memory: HostMemoryReading | None = None
    process_working_set_bytes: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "method": self.method,
            "elapsed_ms": self.elapsed_ms,
            "adapters": [a.to_dict() for a in self.adapters],
            "host_memory": self.host_memory.to_dict() if self.host_memory else None,
            "process_working_set_bytes": self.process_working_set_bytes,
            "error": self.error,
        }


def _hw_key(vendor_id: int, device_id: int, subsys_id: int) -> str:
    return f"{vendor_id:04x}:{device_id:04x}:{subsys_id:08x}"


if os.name == "nt":
    import ctypes.wintypes as _wt

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _LUID(ctypes.Structure):
        _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

    class _DxgiAdapterDesc(ctypes.Structure):
        _fields_ = [
            ("Description", ctypes.c_wchar * 128),
            ("VendorId", ctypes.c_uint),
            ("DeviceId", ctypes.c_uint),
            ("SubSysId", ctypes.c_uint),
            ("Revision", ctypes.c_uint),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", _LUID),
        ]

    class _DxgiQueryVmi(ctypes.Structure):
        _fields_ = [
            ("Budget", ctypes.c_uint64),
            ("CurrentUsage", ctypes.c_uint64),
            ("AvailableForReservation", ctypes.c_uint64),
            ("CurrentReservation", ctypes.c_uint64),
        ]

    class _D3dkmtQueryStats(ctypes.Structure):
        # x64 WDK d3dkmthk.h layout:
        # Type(0..3), AdapterLuid(4..11), pad(12..15), hProcess(16..23),
        # ResultBuf(24..799, 776 B), QueryElement(800..831).
        _fields_ = [
            ("Type", ctypes.c_uint32),
            ("AdapterLuid", _LUID),
            ("hProcess", ctypes.c_void_p),
            ("ResultBuf", ctypes.c_ubyte * 776),
            ("QueryElement", ctypes.c_uint32 * 8),
        ]

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", _wt.DWORD),
            ("dwMemoryLoad", _wt.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", _wt.DWORD),
            ("PageFaultCount", _wt.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _IID_IDXGIFACTORY1 = _GUID(
        0x770AAE78, 0xF26F, 0x4DBA,
        (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
    )
    _IID_IDXGIADAPTER3 = _GUID(
        0x645967A4, 0x1392, 0x4310,
        (ctypes.c_ubyte * 8)(0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD),
    )

    def _com_release(obj: ctypes.c_void_p) -> None:
        if not obj or not obj.value:
            return
        try:
            vt = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vt[2])(obj)
        except Exception:
            pass

    def _enumerate_dxgi_discrete() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        factory = ctypes.c_void_p()
        try:
            dxgi = ctypes.WinDLL("dxgi.dll")
            dxgi.CreateDXGIFactory1.restype = ctypes.c_int
            dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
            if dxgi.CreateDXGIFactory1(ctypes.byref(_IID_IDXGIFACTORY1), ctypes.byref(factory)) != 0:
                return out
            vt = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            enum_adapters1 = ctypes.WINFUNCTYPE(
                ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
            )(vt[12])
            for idx in range(16):
                ad = ctypes.c_void_p()
                if enum_adapters1(factory, idx, ctypes.byref(ad)) != 0:
                    break
                try:
                    av = ctypes.cast(ad, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                    get_desc = ctypes.WINFUNCTYPE(
                        ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_DxgiAdapterDesc)
                    )(av[8])
                    desc = _DxgiAdapterDesc()
                    if get_desc(ad, ctypes.byref(desc)) != 0:
                        continue
                    ded_mib = int(desc.DedicatedVideoMemory) // (1024 * 1024)
                    # Relax floor for AMD adapters (0x1002) so APUs with small UMA BIOS allocation are detected.
                    min_ded_mib = 64 if int(desc.VendorId) == 0x1002 else 256
                    if ded_mib < min_ded_mib:
                        continue
                    luid_val = ((desc.AdapterLuid.HighPart & 0xFFFFFFFF) << 32) | desc.AdapterLuid.LowPart
                    budget: int | None = None
                    ad3 = ctypes.c_void_p()
                    qi = ctypes.WINFUNCTYPE(
                        ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
                    )(av[0])
                    if qi(ad, ctypes.byref(_IID_IDXGIADAPTER3), ctypes.byref(ad3)) == 0 and ad3.value:
                        try:
                            av3 = ctypes.cast(ad3, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                            qvmi = ctypes.WINFUNCTYPE(
                                ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(_DxgiQueryVmi)
                            )(av3[14])
                            info = _DxgiQueryVmi()
                            if qvmi(ad3, 0, 0, ctypes.byref(info)) == 0 and info.Budget > 0:
                                budget = int(info.Budget)
                        finally:
                            _com_release(ad3)
                    out.append({
                        "luid": f"0x{luid_val:016x}",
                        "luid_low": int(desc.AdapterLuid.LowPart),
                        "luid_high": int(desc.AdapterLuid.HighPart),
                        "name": str(desc.Description),
                        "vendor_id": int(desc.VendorId),
                        "device_id": int(desc.DeviceId),
                        "subsys_id": int(desc.SubSysId),
                        "dedicated_bytes": int(desc.DedicatedVideoMemory),
                        "shared_bytes": int(desc.SharedSystemMemory),
                        "dxgi_budget_bytes": budget,
                    })
                finally:
                    _com_release(ad)
        except Exception:
            return out
        finally:
            _com_release(factory)
        return out


def read_host_memory() -> HostMemoryReading | None:
    """Read total/available host physical RAM via GlobalMemoryStatusEx."""
    if os.name != "nt":
        return None
    try:
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        k32 = ctypes.WinDLL("kernel32.dll")
        k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
        k32.GlobalMemoryStatusEx.restype = _wt.BOOL
        if not k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return None
        total = int(ms.ullTotalPhys)
        avail = int(ms.ullAvailPhys)
        return HostMemoryReading(
            total_bytes=total,
            available_bytes=avail,
            used_bytes=max(0, total - avail),
            load_percent=int(ms.dwMemoryLoad),
        )
    except Exception:
        return None


def read_process_working_set(pid: int | None) -> int | None:
    """Read WorkingSetSize (bytes) for a specific PID via GetProcessMemoryInfo."""
    if os.name != "nt" or not pid or int(pid) <= 0:
        return None
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    try:
        k32 = ctypes.WinDLL("kernel32.dll")
        k32.OpenProcess.argtypes = [_wt.DWORD, _wt.BOOL, _wt.DWORD]
        k32.OpenProcess.restype = _wt.HANDLE
        k32.CloseHandle.argtypes = [_wt.HANDLE]
        k32.CloseHandle.restype = _wt.BOOL
        h_proc = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h_proc:
            return None
        try:
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            fn = getattr(k32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                psapi = ctypes.WinDLL("psapi.dll")
                fn = psapi.GetProcessMemoryInfo
            fn.argtypes = [_wt.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), _wt.DWORD]
            fn.restype = _wt.BOOL
            if not fn(h_proc, ctypes.byref(pmc), pmc.cb):
                return None
            return int(pmc.WorkingSetSize)
        finally:
            k32.CloseHandle(h_proc)
    except Exception:
        return None


def read_gpu_vram(target_pid: int | None = None) -> dict[str, Any]:
    """Read per-GPU Dedicated VRAM & WDDM Shared Memory via D3DKMTQueryStatistics."""
    started = time.perf_counter()
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return {
            "ok": False,
            "method": "d3dkmt",
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "adapters": [],
            "error": "D3DKMTQueryStatistics requires 64-bit Windows",
        }
    try:
        gdi32 = ctypes.WinDLL("gdi32.dll")
        k32 = ctypes.WinDLL("kernel32.dll")
        gdi32.D3DKMTQueryStatistics.argtypes = [ctypes.c_void_p]
        gdi32.D3DKMTQueryStatistics.restype = ctypes.c_int32
        k32.OpenProcess.argtypes = [_wt.DWORD, _wt.BOOL, _wt.DWORD]
        k32.OpenProcess.restype = _wt.HANDLE
        k32.CloseHandle.argtypes = [_wt.HANDLE]
        k32.CloseHandle.restype = _wt.BOOL

        adapters_raw = _enumerate_dxgi_discrete()
        h_target = None
        if target_pid and int(target_pid) > 0:
            h_target = k32.OpenProcess(0x0400, False, int(target_pid))  # PROCESS_QUERY_INFORMATION

        readings: list[GpuVramReading] = []
        try:
            for ad in adapters_raw:
                luid = _LUID(ad["luid_low"], ad["luid_high"])
                qs = _D3dkmtQueryStats()
                qs.Type = 0  # D3DKMT_QUERYSTATISTICS_ADAPTER
                qs.AdapterLuid = luid
                if gdi32.D3DKMTQueryStatistics(ctypes.byref(qs)) != 0:
                    continue
                nb_seg = int(ctypes.c_uint32.from_buffer(qs.ResultBuf, 0).value)
                ded_segs: list[int] = []
                ded_limit = 0
                ded_used = 0
                shared_used = 0
                for seg in range(min(nb_seg, 32)):
                    qs2 = _D3dkmtQueryStats()
                    qs2.Type = 3  # D3DKMT_QUERYSTATISTICS_SEGMENT
                    qs2.AdapterLuid = luid
                    qs2.QueryElement[0] = seg
                    if gdi32.D3DKMTQueryStatistics(ctypes.byref(qs2)) != 0:
                        continue
                    limit = int(ctypes.c_uint64.from_buffer(qs2.ResultBuf, 0).value)
                    comm = int(ctypes.c_uint64.from_buffer(qs2.ResultBuf, 8).value)
                    aperture = int(ctypes.c_uint32.from_buffer(qs2.ResultBuf, 40).value)
                    flags = int(ctypes.c_uint32.from_buffer(qs2.ResultBuf, 104).value)
                    if aperture == 0 and (flags & 1) == 0:
                        ded_segs.append(seg)
                        ded_limit += limit
                        ded_used += comm
                    else:
                        shared_used += comm
                if ded_limit <= 0:
                    ded_limit = ad["dedicated_bytes"]
                # Use DXGI SharedSystemMemory directly rather than summing aperture segment limits.
                shared_limit = int(ad["shared_bytes"])

                self_bytes = 0
                if h_target and ded_segs:
                    for seg in ded_segs:
                        qs3 = _D3dkmtQueryStats()
                        qs3.Type = 4  # D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT
                        qs3.AdapterLuid = luid
                        qs3.hProcess = h_target
                        qs3.QueryElement[0] = seg
                        if gdi32.D3DKMTQueryStatistics(ctypes.byref(qs3)) == 0:
                            self_bytes += int(ctypes.c_uint64.from_buffer(qs3.ResultBuf, 0).value)

                readings.append(
                    GpuVramReading(
                        luid=ad["luid"],
                        hw_key=_hw_key(ad["vendor_id"], ad["device_id"], ad["subsys_id"]),
                        name=ad["name"],
                        vendor_id=ad["vendor_id"],
                        total_bytes=ded_limit,
                        used_bytes=ded_used,
                        free_bytes=max(0, ded_limit - ded_used),
                        shared_used_bytes=shared_used,
                        shared_limit_bytes=shared_limit,
                        dxgi_budget_bytes=ad["dxgi_budget_bytes"],
                        self_bytes=min(ded_used, self_bytes),
                    )
                )
        finally:
            if h_target:
                k32.CloseHandle(h_target)

        if adapters_raw and not readings:
            return {
                "ok": False,
                "method": "d3dkmt",
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                "adapters": [],
                "error": "D3DKMTQueryStatistics failed for all enumerated DXGI adapters",
            }

        return {
            "ok": True,
            "method": "d3dkmt",
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "adapters": readings,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "method": "d3dkmt",
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "adapters": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def read_telemetry(target_pid: int | None = None) -> TelemetrySnapshot:
    """Collect a complete zero-VRAM GPU + host RAM (+ optional process) snapshot."""
    vram = read_gpu_vram(target_pid=target_pid)
    host_mem = read_host_memory()
    proc_ws = read_process_working_set(target_pid)
    return TelemetrySnapshot(
        ok=bool(vram.get("ok")),
        method=str(vram.get("method") or "d3dkmt"),
        elapsed_ms=int(vram.get("elapsed_ms") or 0),
        adapters=list(vram.get("adapters") or []),
        host_memory=host_mem,
        process_working_set_bytes=proc_ws,
        error=vram.get("error"),
    )
