"""Pure-stdlib static PE32/PE32+ header and import table inspector.

Never executes the inspected binary.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

_IMAGE_FILE_MACHINE_AMD64 = 0x8664
_IMAGE_FILE_MACHINE_I386 = 0x014C


def _rva_to_offset(
    rva: int,
    sections: list[tuple[int, int, int, int]],
    file_len: int | None = None,
) -> int | None:
    """Map an RVA strictly inside file-backed raw section bytes.

    sections: list of (VirtualAddress, VirtualSize, PointerToRawData, SizeOfRawData).
    Unbacked virtual/BSS tails (where SizeOfRawData == 0 or PointerToRawData == 0 or
    rva >= VirtualAddress + SizeOfRawData) return None instead of aliasing adjacent bytes.
    """
    for va, _vsize, praw, ssize in sections:
        if ssize <= 0 or praw <= 0:
            continue
        if va <= rva < va + ssize:
            off = praw + (rva - va)
            if file_len is not None and off >= file_len:
                return None
            return off
    return None


def pe_imports(path: str | Path) -> dict[str, Any]:
    """Parse PE32/PE32+ imported DLL names statically.

    Returns:
      {
        "path": str,
        "machine": int | None,
        "is_pe64": bool | None,
        "dlls": list[str],
        "error": str | None,
      }
    """
    p = Path(path)
    out: dict[str, Any] = {
        "path": str(p),
        "machine": None,
        "is_pe64": None,
        "dlls": [],
        "error": None,
    }
    try:
        data = p.read_bytes()
    except OSError as exc:
        out["error"] = f"read failed: {exc}"
        return out

    data_len = len(data)
    if data_len < 0x40 or data[:2] != b"MZ":
        out["error"] = "not a PE file (missing MZ header)"
        return out

    try:
        e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
        if e_lfanew + 24 > data_len or data[e_lfanew:e_lfanew + 4] != b"PE\0\0":
            out["error"] = "not a PE file (missing PE signature)"
            return out
        coff = e_lfanew + 4
        machine, num_sections = struct.unpack_from("<HH", data, coff)
        out["machine"] = int(machine)
        size_opt = struct.unpack_from("<H", data, coff + 16)[0]
        opt = coff + 20
        magic = struct.unpack_from("<H", data, opt)[0]
        if magic == 0x20B:  # PE32+
            out["is_pe64"] = True
            num_dd_off = opt + 108
            dd_off = opt + 112
        elif magic == 0x10B:  # PE32
            out["is_pe64"] = False
            num_dd_off = opt + 92
            dd_off = opt + 96
        else:
            out["error"] = f"unknown optional header magic 0x{magic:x}"
            return out

        num_dd = struct.unpack_from("<I", data, num_dd_off)[0]
        if num_dd < 2:
            return out
        imp_rva, _imp_size = struct.unpack_from("<II", data, dd_off + 8)
        if imp_rva == 0:
            return out

        sections: list[tuple[int, int, int, int]] = []
        sec_off = opt + size_opt
        for i in range(num_sections):
            base = sec_off + i * 40
            if base + 40 > data_len:
                break
            vsize, va = struct.unpack_from("<II", data, base + 8)
            ssize, praw = struct.unpack_from("<II", data, base + 16)
            sections.append((va, vsize, praw, ssize))

        imp_off = _rva_to_offset(imp_rva, sections, file_len=data_len)
        if imp_off is None:
            out["error"] = "import directory RVA not mapped"
            return out

        seen: list[str] = []
        for idx in range(4096):
            desc_off = imp_off + idx * 20
            if desc_off + 20 > data_len:
                break
            name_rva = struct.unpack_from("<I", data, desc_off + 12)[0]
            if name_rva == 0:
                break
            name_off = _rva_to_offset(name_rva, sections, file_len=data_len)
            if name_off is None:
                break
            end = data.find(b"\0", name_off)
            if end < 0:
                break
            dll_name = data[name_off:end].decode("ascii", errors="replace")
            if dll_name:
                seen.append(dll_name)
        out["dlls"] = sorted(set(seen), key=str.lower)
    except (struct.error, IndexError, ValueError) as exc:
        out["error"] = f"parse failed: {exc}"
    return out
