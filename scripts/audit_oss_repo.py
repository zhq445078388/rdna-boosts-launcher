#!/usr/bin/env python3
"""Pure-stdlib open-source privacy, hygiene, and import-purity auditor.

Scans `rdna-boosts-launcher/` (tracked + non-gitignored untracked files) to verify:
1. No `.agents/` directory or `TASKBOOK.md` inside the open-source repository.
2. No large binaries (> 2 MiB) or forbidden artifact extensions.
3. No machine-specific paths, default personal proxy URLs, or legacy backend identifiers.
4. All Python modules under `src/rdna_launcher/` (except `gui/`) import stdlib only.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB

FORBIDDEN_EXTENSIONS = frozenset(
    {
        ".gguf",
        ".moe-heatmap",
        ".dll",
        ".exe",
        ".pyd",
        ".zip",
        ".log",
    }
)

TEXT_SCAN_EXCLUDES = frozenset(
    {
        "scripts/audit_oss_repo.py",
        "tests/test_bootstrap_packaging.py",
    }
)

TEXT_EXTENSIONS = frozenset(
    {
        ".py",
        ".ps1",
        ".bat",
        ".cmd",
        ".md",
        ".txt",
        ".toml",
        ".json",
        ".yaml",
        ".yml",
        ".cfg",
        ".ini",
        ".sh",
    }
)

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hardcoded Windows user path", re.compile(r"[A-Za-z]:[\\/]Users[\\/]", re.IGNORECASE)),
    ("personal proxy default (loopback:7897)", re.compile(r"127\.0\.0\.1:7897")),
    ("legacy identifier strata_pack", re.compile(r"\bstrata_pack\b", re.IGNORECASE)),
    ("legacy identifier strata_mtp", re.compile(r"\bstrata_mtp\b", re.IGNORECASE)),
    ("legacy identifier strata_derive", re.compile(r"\bstrata_derive\b", re.IGNORECASE)),
)

FALLBACK_SKIP_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".local-data",
        ".venv",
        "venv",
        "build",
        "dist",
    }
)


def _list_repo_files(repo_root: Path) -> list[Path]:
    """Return tracked and non-gitignored untracked files under `repo_root`."""
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            check=False,
            timeout=15.0,
        )
        if res.returncode == 0:
            files: list[Path] = []
            for raw in res.stdout.decode("utf-8", errors="surrogateescape").split("\0"):
                if not raw:
                    continue
                candidate = repo_root / raw
                if candidate.is_file():
                    files.append(candidate)
            return sorted(set(files))
    except (OSError, subprocess.SubprocessError):
        pass

    files = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = [d for d in dirnames if d not in FALLBACK_SKIP_DIRS and not d.startswith("_tmp_")]
        base = Path(dirpath)
        for name in filenames:
            p = base / name
            if p.is_file():
                files.append(p)
    return sorted(files)


def _check_forbidden_metadata(repo_root: Path) -> list[str]:
    """Verify `.agents/` and `TASKBOOK.md` do not exist anywhere inside `repo_root`."""
    issues: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        if ".git" in dirnames:
            dirnames.remove(".git")
        base = Path(dirpath)
        for d in dirnames:
            if d == ".agents":
                rel = (base / d).relative_to(repo_root).as_posix()
                issues.append(f"forbidden directory inside OSS repo: {rel}")
        for f in filenames:
            if f.upper() == "TASKBOOK.MD":
                rel = (base / f).relative_to(repo_root).as_posix()
                issues.append(f"forbidden workspace file inside OSS repo: {rel}")
    return issues


def _check_size_and_extensions(repo_root: Path, files: list[Path]) -> list[str]:
    issues: list[str] = []
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        try:
            size = path.stat().st_size
        except OSError as exc:
            issues.append(f"cannot stat {rel}: {exc}")
            continue
        if size > MAX_FILE_BYTES:
            issues.append(f"file exceeds 2 MiB ({size} bytes): {rel}")
        suffix = path.suffix.lower()
        if suffix in FORBIDDEN_EXTENSIONS:
            issues.append(f"forbidden artifact extension '{suffix}': {rel}")
    return issues


def _check_forbidden_patterns(repo_root: Path, files: list[Path]) -> list[str]:
    issues: list[str] = []
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        if rel in TEXT_SCAN_EXCLUDES:
            continue
        if path.suffix.lower() not in TEXT_EXTENSIONS and path.name not in (".gitignore", "LICENSE"):
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            issues.append(f"cannot read {rel}: {exc}")
            continue
        for label, pattern in FORBIDDEN_PATTERNS:
            for match in pattern.finditer(content):
                lineno = content.count("\n", 0, match.start()) + 1
                issues.append(f"{rel}:{lineno}: {label} ({match.group(0)!r})")
                break
    return issues


def _check_pure_stdlib_imports(repo_root: Path) -> list[str]:
    """Ensure all `src/rdna_launcher/**/*.py` except `gui/` use Python stdlib only."""
    pkg_root = repo_root / "src" / "rdna_launcher"
    if not pkg_root.is_dir():
        return [f"missing package directory: {pkg_root}"]

    allowed_stdlib = set(sys.stdlib_module_names)
    allowed_stdlib.add("__future__")
    allowed_stdlib.add("rdna_launcher")

    issues: list[str] = []
    for path in sorted(pkg_root.rglob("*.py")):
        rel_pkg = path.relative_to(pkg_root)
        if rel_pkg.parts and rel_pkg.parts[0] == "gui":
            continue
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(repo_root).as_posix()
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel)
        except (OSError, SyntaxError) as exc:
            issues.append(f"{rel}: failed to parse AST: {exc}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top not in allowed_stdlib:
                        issues.append(f"{rel}:{node.lineno}: non-stdlib import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                if not node.module:
                    continue
                top = node.module.split(".", 1)[0]
                if top not in allowed_stdlib:
                    issues.append(f"{rel}:{node.lineno}: non-stdlib import from '{node.module}'")
    return issues


def audit_repo(repo_root: Path) -> tuple[bool, list[str]]:
    """Run all OSS checks on `repo_root` and return `(passed, report_lines)`."""
    root = repo_root.resolve()
    files = _list_repo_files(root)

    checks = [
        ("No .agents/ or TASKBOOK.md inside repo", _check_forbidden_metadata(root)),
        ("No large binaries (>2 MiB) or forbidden extensions", _check_size_and_extensions(root, files)),
        ("No hardcoded paths, personal proxies, or legacy identifiers", _check_forbidden_patterns(root, files)),
        ("Pure-stdlib AST imports outside src/rdna_launcher/gui/", _check_pure_stdlib_imports(root)),
    ]

    all_ok = True
    lines: list[str] = [f"Auditing OSS repo: {root} ({len(files)} file(s))"]
    for title, issues in checks:
        if not issues:
            lines.append(f"[PASS] {title}")
        else:
            all_ok = False
            lines.append(f"[FAIL] {title} ({len(issues)} issue(s))")
            for issue in issues:
                lines.append(f"  - {issue}")
    return all_ok, lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit rdna-boosts-launcher for OSS privacy, hygiene, and stdlib purity.")
    parser.add_argument(
        "repo_root",
        nargs="?",
        default=str(Path(__file__).resolve().parents[1]),
        help="Path to rdna-boosts-launcher repository root (default: auto-detected from script location).",
    )
    args = parser.parse_args(argv)
    ok, lines = audit_repo(Path(args.repo_root))
    for line in lines:
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
