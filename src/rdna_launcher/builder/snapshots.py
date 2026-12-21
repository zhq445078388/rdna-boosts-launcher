"""Versioned build snapshot registry & plug-and-play local `bin/` import manager.

Safety invariants:
- Atomic JSON persistence to `<data_dir>/config/builds.json` via temp file + os.replace.
- `source == "imported"` snapshots NEVER copy gigabytes, mutate source files, or get
  deleted from disk (even when `delete_files=True`).
- `source == "self_build"` deletions strictly require the target path to resolve
  inside `paths.builds_dir`.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ..core.settings import LauncherSettings, save_settings
from ..hardware.pe_probe import pe_imports
from ..hardware.rocm_runtime import validate_bin_dir
from ..paths import LauncherPaths

SnapshotSource = Literal["self_build", "imported"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _is_strictly_inside(target: Path, root: Path) -> bool:
    """Return True iff resolved `target` is strictly a descendant of resolved `root`."""
    try:
        t_res = target.resolve()
        r_res = root.resolve()
    except OSError:
        return False
    if t_res == r_res:
        return False
    try:
        t_res.relative_to(r_res)
        return True
    except ValueError:
        return False


@dataclass
class BuildSnapshot:
    """Metadata record for a self-compiled or locally imported RDNA-Boosts `bin/`."""

    id: str
    label: str
    source: SnapshotSource
    bin_dir: str
    created_at: str = field(default_factory=_utc_now_iso)
    release_tag: str = ""
    base_commit: str = ""
    gpu_targets: list[str] = field(default_factory=list)
    shape: str = ""
    cmake_flags: dict[str, Any] = field(default_factory=dict)
    applied_patches: list[str] = field(default_factory=list)
    rocm_dll_sha256: dict[str, str] = field(default_factory=dict)
    runtime_ok: bool = False
    runtime_warnings: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BuildSnapshot":
        source_val = str(data.get("source") or "imported")
        source: SnapshotSource = "self_build" if source_val == "self_build" else "imported"
        return cls(
            id=str(data.get("id") or ""),
            label=str(data.get("label") or ""),
            source=source,
            bin_dir=str(data.get("bin_dir") or ""),
            created_at=str(data.get("created_at") or _utc_now_iso()),
            release_tag=str(data.get("release_tag") or ""),
            base_commit=str(data.get("base_commit") or ""),
            gpu_targets=[str(x) for x in (data.get("gpu_targets") or [])],
            shape=str(data.get("shape") or ""),
            cmake_flags=dict(data.get("cmake_flags") or {}),
            applied_patches=[str(x) for x in (data.get("applied_patches") or [])],
            rocm_dll_sha256={str(k): str(v) for k, v in (data.get("rocm_dll_sha256") or {}).items()},
            runtime_ok=bool(data.get("runtime_ok", False)),
            runtime_warnings=[str(x) for x in (data.get("runtime_warnings") or [])],
            notes=str(data.get("notes") or ""),
        )


class BuildSnapshotManager:
    """Manages versioned build snapshots persisted at `<data_dir>/config/builds.json`."""

    def __init__(self, paths: LauncherPaths, settings_store: Any = None) -> None:
        self.paths = paths
        self.settings_store = settings_store
        self.registry_file: Path = paths.config_dir / "builds.json"

    def _load_all(self) -> list[BuildSnapshot]:
        if not self.registry_file.is_file():
            return []
        try:
            raw = json.loads(self.registry_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Failed to read build snapshot registry {self.registry_file}: {exc}"
            ) from exc
        if isinstance(raw, dict):
            items = raw.get("snapshots", [])
        elif isinstance(raw, list):
            items = raw
        else:
            raise RuntimeError(
                f"Invalid build snapshot registry schema in {self.registry_file}: expected JSON object or array"
            )
        if not isinstance(items, list):
            raise RuntimeError(
                f"Invalid build snapshot registry schema in {self.registry_file}: 'snapshots' must be a list"
            )
        result: list[BuildSnapshot] = []
        for entry in items:
            if isinstance(entry, dict) and entry.get("id"):
                result.append(BuildSnapshot.from_dict(entry))
        return result

    def _save_all(self, snapshots: list[BuildSnapshot]) -> None:
        self.registry_file.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"version": 1, "snapshots": [s.to_dict() for s in snapshots]},
            indent=2,
            ensure_ascii=False,
        ) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".builds-",
            suffix=".tmp",
            dir=str(self.registry_file.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.registry_file)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def list_snapshots(self) -> list[BuildSnapshot]:
        return self._load_all()

    def get_snapshot(self, snapshot_id: str) -> BuildSnapshot | None:
        target_id = (snapshot_id or "").strip()
        if not target_id:
            return None
        for snap in self._load_all():
            if snap.id == target_id:
                return snap
        return None

    def get_active_snapshot(self, active_id: str | None = None) -> BuildSnapshot | None:
        if active_id is not None:
            return self.get_snapshot(active_id)
        if isinstance(self.settings_store, LauncherSettings):
            return self.get_snapshot(self.settings_store.active_build_id)
        return None

    def _make_id(self, prefix: str) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        short = uuid.uuid4().hex[:6]
        return f"{prefix}-{stamp}-{short}"

    def register_self_build(
        self,
        bin_dir: Path,
        *,
        label: str = "",
        snapshot_id: str | None = None,
        release_tag: str = "",
        base_commit: str = "",
        gpu_targets: list[str] | None = None,
        shape: str = "",
        cmake_flags: dict[str, Any] | None = None,
        applied_patches: list[str] | None = None,
        notes: str = "",
    ) -> BuildSnapshot:
        """Validate and register a self-compiled build output snapshot."""
        root = Path(bin_dir).resolve()
        validation = validate_bin_dir(root)
        snap_id = (snapshot_id or "").strip() or self._make_id("build")
        snap_label = label.strip() or (f"{release_tag} ({', '.join(gpu_targets or [])})" if release_tag else snap_id)
        snap = BuildSnapshot(
            id=snap_id,
            label=snap_label,
            source="self_build",
            bin_dir=str(root),
            created_at=_utc_now_iso(),
            release_tag=release_tag,
            base_commit=base_commit,
            gpu_targets=list(gpu_targets or []),
            shape=shape,
            cmake_flags=dict(cmake_flags or {}),
            applied_patches=list(applied_patches or []),
            rocm_dll_sha256=dict(validation.dll_sha256),
            runtime_ok=validation.ok,
            runtime_warnings=list(validation.warnings),
            notes=notes,
        )
        snapshots = [s for s in self._load_all() if s.id != snap.id]
        snapshots.insert(0, snap)
        self._save_all(snapshots)
        return snap

    def import_local_bin(
        self,
        bin_dir: Path,
        *,
        label: str = "",
        notes: str = "",
    ) -> BuildSnapshot:
        """Register an existing local `bin/` directory in-place without copying or mutating."""
        root = Path(bin_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"bin directory does not exist: {root}")
        server_exe = root / "llama-server.exe"
        if not server_exe.is_file():
            raise FileNotFoundError(f"llama-server.exe not found in: {root}")

        validation = validate_bin_dir(root)
        pe_info = pe_imports(server_exe)
        warnings = list(validation.warnings)
        if pe_info.get("error"):
            warnings.append(f"Static PE check warning: {pe_info['error']}")

        snap_id = self._make_id("import")
        snap_label = label.strip() or root.name or snap_id
        snap = BuildSnapshot(
            id=snap_id,
            label=snap_label,
            source="imported",
            bin_dir=str(root),
            created_at=_utc_now_iso(),
            rocm_dll_sha256=dict(validation.dll_sha256),
            runtime_ok=validation.ok,
            runtime_warnings=warnings,
            notes=notes,
        )
        snapshots = self._load_all()
        snapshots.insert(0, snap)
        self._save_all(snapshots)
        return snap

    def set_active(
        self,
        snapshot_id: str,
        settings: LauncherSettings | None = None,
    ) -> BuildSnapshot:
        """Set the active build snapshot ID on `settings` (and persist atomically)."""
        snap = self.get_snapshot(snapshot_id)
        if snap is None:
            raise KeyError(f"Build snapshot not found: {snapshot_id}")

        target_settings = settings if settings is not None else (
            self.settings_store if isinstance(self.settings_store, LauncherSettings) else None
        )
        if target_settings is not None:
            target_settings.active_build_id = snap.id
            save_settings(self.paths.settings_file, target_settings)
        elif self.settings_store is not None and callable(getattr(self.settings_store, "save", None)):
            self.settings_store.save(snap.id)
        return snap

    def delete_snapshot(
        self,
        snapshot_id: str,
        *,
        delete_files: bool = True,
        settings: LauncherSettings | None = None,
    ) -> bool:
        """Remove a snapshot entry and clear dangling `active_build_id` if applicable.

        SAFETY INVARIANT:
        - `source == "imported"`: NEVER deletes any file on disk, even if `delete_files=True`.
        - `source == "self_build"`: deletes files ONLY if strictly inside `paths.builds_dir`.
        """
        snapshots = self._load_all()
        target: BuildSnapshot | None = None
        remaining: list[BuildSnapshot] = []
        for snap in snapshots:
            if snap.id == snapshot_id and target is None:
                target = snap
            else:
                remaining.append(snap)

        if target is None:
            return False

        self._save_all(remaining)

        target_settings = settings if settings is not None else (
            self.settings_store if isinstance(self.settings_store, LauncherSettings) else None
        )
        if target_settings is not None and target_settings.active_build_id == snapshot_id:
            target_settings.active_build_id = ""
            save_settings(self.paths.settings_file, target_settings)

        if delete_files and target.source == "self_build" and target.bin_dir:
            bin_path = Path(target.bin_dir)
            builds_root = self.paths.builds_dir
            # If layout is <builds_dir>/<snap_id>/bin, remove the snapshot folder itself
            delete_target = bin_path
            if (
                bin_path.name.lower() == "bin"
                and _is_strictly_inside(bin_path.parent, builds_root)
            ):
                delete_target = bin_path.parent

            if delete_target.exists() and not delete_target.is_symlink() and _is_strictly_inside(delete_target, builds_root):
                shutil.rmtree(delete_target, ignore_errors=False)

        return True
