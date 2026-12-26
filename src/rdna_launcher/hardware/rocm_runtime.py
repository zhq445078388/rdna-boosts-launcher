"""Pure-stdlib SHA-256 verifier & bundler for RDNA-Boosts ROCm `bin/` directories.

Always identifies core ROCm DLLs by SHA-256 (never trusting misleading driver vs
TheRock version strings) and verifies mandatory `rocblas/library/` and
`hipblaslt/library/` subdirectories to prevent comgr JIT hangs.
"""
from __future__ import annotations

import hashlib
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CORE_BINARIES: tuple[str, ...] = (
    "llama-server.exe",
    "ggml-hip.dll",
    "ggml.dll",
    "llama.dll",
)

# Note on ROCm 10.2+ core DLL compatibility:
# Current RDNA-Boosts / TheRock Windows runtimes ship `amdhip64_7.dll` alongside
# `amd_comgr.dll` and `rocm_kpack.dll`. Future ROCm 10.2+ drops may bump the
# versioned HIP runtime DLL suffix; keep exact-filename SHA-256 verification here
# and only add verified DLL names once upstream runtime manifests confirm them.
CORE_ROCM_DLLS: tuple[str, ...] = (
    "amdhip64_7.dll",
    "amd_comgr.dll",
    "rocm_kpack.dll",
)

MANDATORY_LIBRARY_DIRS: tuple[str, ...] = (
    "rocblas/library",
    "hipblaslt/library",
)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass
class RuntimeValidationReport:
    bin_dir: str
    ok: bool
    missing_binaries: list[str] = field(default_factory=list)
    missing_rocm_dlls: list[str] = field(default_factory=list)
    dll_sha256: dict[str, str] = field(default_factory=dict)
    dll_sha_mismatch: list[str] = field(default_factory=list)
    missing_library_dirs: list[str] = field(default_factory=list)
    library_file_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_bin_dir(
    bin_dir: str | Path,
    *,
    expected_sha256: dict[str, str] | None = None,
    compute_hashes: bool = True,
) -> RuntimeValidationReport:
    """Validate an RDNA-Boosts `bin/` directory without executing any binary."""
    root = Path(bin_dir)
    report = RuntimeValidationReport(bin_dir=str(root), ok=False)
    if not root.is_dir():
        report.missing_binaries = list(CORE_BINARIES)
        report.missing_rocm_dlls = list(CORE_ROCM_DLLS)
        report.missing_library_dirs = list(MANDATORY_LIBRARY_DIRS)
        report.warnings.append(f"bin directory does not exist: {root}")
        return report

    for name in CORE_BINARIES:
        if not (root / name).is_file():
            report.missing_binaries.append(name)

    expected = {k.lower(): v.strip().lower() for k, v in (expected_sha256 or {}).items()}
    for name in CORE_ROCM_DLLS:
        dll_path = root / name
        if not dll_path.is_file():
            report.missing_rocm_dlls.append(name)
            continue
        if compute_hashes or name.lower() in expected:
            digest = sha256_file(dll_path)
            report.dll_sha256[name] = digest
            exp = expected.get(name.lower())
            if exp and digest != exp:
                report.dll_sha_mismatch.append(name)

    for rel in MANDATORY_LIBRARY_DIRS:
        lib_dir = root / Path(rel)
        if not lib_dir.is_dir():
            report.missing_library_dirs.append(rel)
            report.library_file_counts[rel] = 0
            continue
        count = sum(1 for item in lib_dir.rglob("*") if item.is_file())
        report.library_file_counts[rel] = count
        if count == 0:
            report.missing_library_dirs.append(rel)

    if report.missing_library_dirs:
        report.warnings.append(
            "Missing or empty kernel library directories "
            f"({', '.join(report.missing_library_dirs)}): comgr JIT compilation may stall or hang on first GEMM."
        )
    if report.dll_sha_mismatch:
        report.warnings.append(
            f"ROCm DLL SHA-256 mismatch for: {', '.join(report.dll_sha_mismatch)}"
        )

    report.ok = not (
        report.missing_binaries
        or report.missing_rocm_dlls
        or report.dll_sha_mismatch
        or report.missing_library_dirs
    )
    return report


def copy_rocm_runtime(
    source_dir: str | Path,
    dest_dir: str | Path,
    *,
    include_libraries: bool = True,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Copy (never hardlink) core ROCm DLLs and kernel libraries into `dest_dir`.

    When `skip_existing=True`, any core DLL already present in `dest_dir` or any
    non-empty mandatory library directory already present in `dest_dir` is left
    untouched so lower-priority runtime dirs never overwrite higher-priority ones.
    """
    src = Path(source_dir)
    dst = Path(dest_dir)
    dst.mkdir(parents=True, exist_ok=True)
    copied_files: list[str] = []
    copied_dirs: list[str] = []
    skipped_files: list[str] = []
    skipped_dirs: list[str] = []
    missing: list[str] = []

    for name in CORE_ROCM_DLLS:
        target = dst / name
        if skip_existing and target.is_file():
            skipped_files.append(name)
            continue
        sp = src / name
        if not sp.is_file():
            missing.append(name)
            continue
        shutil.copy2(sp, target)
        copied_files.append(name)

    if include_libraries:
        for rel in MANDATORY_LIBRARY_DIRS:
            ddir = dst / Path(rel)
            if skip_existing and ddir.is_dir() and any(item.is_file() for item in ddir.rglob("*")):
                skipped_dirs.append(rel)
                continue
            sdir = src / Path(rel)
            if not sdir.is_dir():
                missing.append(rel)
                continue
            ddir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(sdir, ddir, dirs_exist_ok=True)
            copied_dirs.append(rel)

    return {
        "source": str(src),
        "dest": str(dst),
        "copied_files": copied_files,
        "copied_dirs": copied_dirs,
        "skipped_files": skipped_files,
        "skipped_dirs": skipped_dirs,
        "missing": missing,
    }
