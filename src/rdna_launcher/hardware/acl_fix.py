"""Additive-only Windows directory ACL inspection and grant helper (`icacls`).

Never deletes files and never removes existing ACL entries.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _current_identity() -> str:
    domain = os.environ.get("USERDOMAIN", "").strip()
    user = os.environ.get("USERNAME", "").strip()
    if domain and user:
        return f"{domain}\\{user}"
    return user


def check_dir_access(path: str | Path) -> dict[str, Any]:
    """Check whether the current user can read/write a target directory."""
    p = Path(path)
    out: dict[str, Any] = {
        "path": str(p),
        "exists": p.exists(),
        "is_dir": p.is_dir(),
        "has_user_ace": None,
        "error": None,
    }
    if not p.exists():
        return out
    if os.name != "nt":
        out["has_user_ace"] = os.access(p, os.R_OK | os.W_OK)
        return out
    ident = _current_identity().lower()
    user_only = os.environ.get("USERNAME", "").strip().lower()
    try:
        res = subprocess.run(
            ["icacls", str(p)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res.returncode != 0:
            out["error"] = (res.stderr or res.stdout or "").strip()
            return out
        low = res.stdout.lower()
        out["has_user_ace"] = bool((ident and ident in low) or (user_only and f"\\{user_only}:" in low))
    except (OSError, subprocess.SubprocessError) as exc:
        out["error"] = str(exc)
    return out


def grant_current_user_access(path: str | Path, *, dry_run: bool = True) -> dict[str, Any]:
    """Additively grant Modify (OI)(CI)M permission to the current user via icacls."""
    p = Path(path)
    if os.name != "nt":
        return {"ok": False, "dry_run": dry_run, "path": str(p), "error": "Windows only"}
    ident = _current_identity()
    if not ident:
        return {"ok": False, "dry_run": dry_run, "path": str(p), "error": "Unable to resolve current Windows user"}
    cmd = ["icacls", str(p), "/grant", f"{ident}:(OI)(CI)M", "/T", "/C"]
    if dry_run:
        return {"ok": True, "dry_run": True, "path": str(p), "command": cmd}
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        return {
            "ok": res.returncode == 0,
            "dry_run": False,
            "path": str(p),
            "command": cmd,
            "returncode": res.returncode,
            "output": (res.stdout or "")[-2000:],
            "error": (res.stderr or "")[-1000:] if res.returncode != 0 else None,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "dry_run": False, "path": str(p), "command": cmd, "error": str(exc)}
