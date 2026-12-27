#!/usr/bin/env python3
"""Assemble a self-contained portable Windows release ZIP for RDNA-Boosts Launcher.

Pure standard library. Excludes .git/, caches, logs, models, and personal data.
Rewrites any bundled `python*._pth` file to use portable relative `..\\..\\src`
so relocated archives never depend on the build machine's absolute paths.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

ROOT_FILES = (
    "start.bat",
    "stop.bat",
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "requirements-gui.txt",
)

INCLUDE_DIRS = (
    "src",
    "scripts",
)

EXCLUDE_DIR_NAMES = frozenset({
    ".git",
    ".agents",
    ".local-data",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".vscode",
    ".idea",
    "dist",
    "build",
    "logs",
    "toolchain",
})

EXCLUDE_SUFFIXES = frozenset({
    ".pyc",
    ".pyo",
    ".log",
    ".gguf",
    ".moe-heatmap",
})

_PORTABLE_SRC_REL = r"..\..\src"
_OLD_SRC_RE = re.compile(r"(^|[\\/])src$", re.IGNORECASE)


def _read_version() -> str:
    version_file = SRC_DIR / "rdna_launcher" / "version.py"
    if not version_file.is_file():
        return "0.1.0"
    ns: dict[str, object] = {}
    exec(version_file.read_text(encoding="utf-8"), ns)
    return str(ns.get("APP_VERSION", "0.1.0"))


def _should_exclude(path: Path, base: Path) -> bool:
    rel = path.relative_to(base)
    for part in rel.parts:
        if part in EXCLUDE_DIR_NAMES or part.startswith("_tmp_"):
            return True
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return True
    return False


def normalize_portable_pth(text: str, src_entry: str = _PORTABLE_SRC_REL) -> str:
    """Rewrite a bundled embedded Python `._pth` file to be strictly portable."""
    out: list[str] = []
    has_src = False
    has_site = False
    for raw in text.splitlines():
        trimmed = raw.strip()
        if trimmed in ("#import site", "import site"):
            if not has_site:
                out.append("import site")
                has_site = True
            continue
        if _OLD_SRC_RE.search(trimmed):
            if not has_src:
                out.append(src_entry)
                has_src = True
            continue
        out.append(raw)
    if not has_src:
        out.append(src_entry)
    if not has_site:
        out.append("import site")
    return "\n".join(out) + "\n"


def _is_pth_file(arc_name: str) -> bool:
    name = arc_name.rsplit("/", 1)[-1].lower()
    return name.startswith("python") and name.endswith("._pth")


def collect_bundle_entries(
    repo_root: Path,
    runtime_dir: Path | None = None,
) -> list[tuple[Path, str]]:
    """Return list of (source_path, archive_relative_path) pairs."""
    entries: list[tuple[Path, str]] = []

    for fname in ROOT_FILES:
        src = repo_root / fname
        if src.is_file():
            entries.append((src, fname))

    for dname in INCLUDE_DIRS:
        root_d = repo_root / dname
        if not root_d.is_dir():
            continue
        for item in sorted(root_d.rglob("*")):
            if not item.is_file():
                continue
            if _should_exclude(item, repo_root):
                continue
            arc = item.relative_to(repo_root).as_posix()
            entries.append((item, arc))

    if runtime_dir is not None and runtime_dir.is_dir() and runtime_dir.name.lower() != "toolchain":
        for item in sorted(runtime_dir.rglob("*")):
            if not item.is_file():
                continue
            if _should_exclude(item, runtime_dir):
                continue
            arc = f"runtime/python/{item.relative_to(runtime_dir).as_posix()}"
            entries.append((item, arc))

    return entries


def build_release(
    output_path: Path,
    *,
    repo_root: Path = REPO_ROOT,
    runtime_dir: Path | None = None,
    dry_run: bool = False,
) -> list[str]:
    entries = collect_bundle_entries(repo_root, runtime_dir)
    arc_names = [arc for _, arc in entries]
    if dry_run:
        return arc_names

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arc in entries:
            if _is_pth_file(arc):
                rewritten = normalize_portable_pth(src.read_text(encoding="utf-8", errors="replace"))
                zf.writestr(arc, rewritten.encode("utf-8"))
            else:
                zf.write(src, arcname=arc)
    return arc_names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build portable RDNA-Boosts Launcher ZIP.")
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=None,
        help="Path to an embedded Python runtime directory to bundle under runtime/python/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output zip path (default: dist/RDNA-Boosts-Launcher-<version>-win64-portable.zip).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be bundled without creating the zip.",
    )
    args = parser.parse_args(argv)

    version = _read_version()
    out_path = args.output or (REPO_ROOT / "dist" / f"RDNA-Boosts-Launcher-{version}-win64-portable.zip")
    runtime_dir = args.runtime_dir
    if runtime_dir is not None and not runtime_dir.is_dir():
        print(f"error: runtime directory does not exist: {runtime_dir}", file=sys.stderr)
        return 2

    names = build_release(out_path, repo_root=REPO_ROOT, runtime_dir=runtime_dir, dry_run=args.dry_run)
    if args.dry_run:
        print(f"[dry-run] Target: {out_path}")
        print(f"[dry-run] Total files: {len(names)}")
        for name in names:
            print(f"  {name}")
        return 0

    print(f"Built portable release: {out_path} ({len(names)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
