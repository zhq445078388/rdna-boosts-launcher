"""Shape A / Shape B CMake + Ninja build runner and ROCm runtime packager.

100% pure Python stdlib. Supports:
- Shape A (single GPU architecture) and Shape B (per-arch builds + collective
  `ggml-multi-ar` following `BUILDING.md` to stay under Windows ~2 GiB TLS link ceiling).
- Copy-based packaging of built binaries, per-arch `ggml-hip-<arch>.dll` outputs,
  priority-preserving ROCm runtime DLLs, and mandatory `rocblas/library/` +
  `hipblaslt/library/` directories.
- Threaded `RdnaBuildRunner` with bounded log ring buffer, persistent log file,
  lock-free observer callbacks, and Windows JobObject / tree-kill cancellation.
"""
from __future__ import annotations

import collections
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Literal, Sequence

from ..core.procman import _CREATE_NO_WINDOW, _WindowsJobObject, _tree_kill_pid
from ..hardware.rocm_runtime import (
    CORE_ROCM_DLLS,
    MANDATORY_LIBRARY_DIRS,
    copy_rocm_runtime,
    validate_bin_dir,
)
from .toolchain import ToolchainReport

SUPPORTED_GPU_ARCHS: tuple[str, ...] = ("gfx1201", "gfx1200", "gfx1100", "gfx1101", "gfx1102", "gfx1151")
DEFAULT_FA_QUANTS: str = (
    "q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3"
)
DEFAULT_BUILD_TARGETS: tuple[str, ...] = (
    "llama-server",
    "llama-bench",
    "llama-cli",
    "llama-fit-params",
)

BuildShapeMode = Literal["auto", "shape_a", "shape_b"]
ResolvedBuildShape = Literal["shape_a", "shape_b"]
RunnerState = Literal["idle", "running", "succeeded", "failed", "cancelled"]

_GFX_ARCH_RE = re.compile(r"^gfx[0-9a-f]+$")
_NINJA_PROGRESS_RE = re.compile(r"^\[(\d+)/(\d+)\]\s*(.*)$")

# Additional HIP runtime / BLAS / RTC DLLs commonly needed by ggml-hip.dll
_EXTRA_ROCM_DLL_PREFIXES: tuple[str, ...] = (
    "hipblas",
    "libhipblaslt",
    "rocblas",
    "hiprtc",
    "hipfft",
    "hiprand",
    "hipsolver",
    "hipsparse",
    "origami",
    "rocm-openblas",
    "miopen",
    "hipdnn_backend",
    "rocfft",
    "rocrand",
    "rocsolver",
    "rocsparse",
)

_WINDOWS_MULTI_AR_WARNING_ZH = (
    "警告：上游 ggml/src/ggml-hip/CMakeLists.txt 在 WIN32 下无条件设置了 "
    "CXX_IS_HIPCC=TRUE，并将 ggml-multi-ar 目标限制在 `NOT CXX_IS_HIPCC` 条件下。"
    "因此在未修改上游 CMake 的 Windows 环境下，Shape B 的 ggml-multi-ar.dll 目标不会生成。"
)
_WINDOWS_MULTI_AR_WARNING_EN = (
    "Warning: upstream ggml/src/ggml-hip/CMakeLists.txt unconditionally sets "
    "CXX_IS_HIPCC=TRUE on WIN32 and gates ggml-multi-ar behind `NOT CXX_IS_HIPCC`. "
    "On unmodified upstream CMake on Windows, Shape B cannot emit ggml-multi-ar.dll."
)

LogCallback = Callable[[str], None]
StateCallback = Callable[[RunnerState], None]
ProgressCallback = Callable[[int, int, float, str], None]


@dataclass
class BuildOptions:
    """User-selectable CMake/Ninja build configuration."""

    gpu_targets: list[str]
    shape: BuildShapeMode = "auto"
    hip_graphs: bool = True
    hip_mmq_mfma: bool = True
    hip_no_vmm: bool = True
    hip_rccl: bool = False
    build_tests: bool = False
    incremental: bool = False
    jobs: int | None = None
    fa_quants: str = DEFAULT_FA_QUANTS
    targets: list[str] = field(default_factory=lambda: list(DEFAULT_BUILD_TARGETS))

    def __post_init__(self) -> None:
        self.gpu_targets = _validate_gpu_targets(self.gpu_targets)
        if self.shape not in ("auto", "shape_a", "shape_b"):
            raise ValueError(f"Unsupported build shape: {self.shape!r}")
        if self.jobs is not None:
            self.jobs = max(1, int(self.jobs))
        if not self.targets:
            self.targets = list(DEFAULT_BUILD_TARGETS)
        else:
            self.targets = [str(t).strip() for t in self.targets if str(t).strip()]
            if not self.targets:
                raise ValueError("targets must not be empty")

    def to_cmake_flags_dict(self) -> dict[str, Any]:
        return {
            "gpu_targets": list(self.gpu_targets),
            "shape": resolve_build_shape(self),
            "GGML_HIP": "ON",
            "GGML_BACKEND_DL": "ON",
            "GGML_CPU": "ON",
            "GGML_NATIVE": "OFF",
            "GGML_HIP_GRAPHS": "ON" if self.hip_graphs else "OFF",
            "GGML_HIP_MMQ_MFMA": "ON" if self.hip_mmq_mfma else "OFF",
            "GGML_HIP_NO_VMM": "ON" if self.hip_no_vmm else "OFF",
            "GGML_HIP_RCCL": "ON" if self.hip_rccl else "OFF",
            "GGML_CUDA_FA_QUANTS": self.fa_quants,
            "LLAMA_BUILD_WEBUI": "OFF",
            "LLAMA_BUILD_TESTS": "ON" if self.build_tests else "OFF",
        }


def _validate_gpu_targets(targets: Sequence[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in targets or ():
        arch = str(raw).strip().lower()
        if not arch:
            continue
        if not _GFX_ARCH_RE.match(arch):
            raise ValueError(f"Invalid GPU architecture target: {raw!r} (expected ^gfx[0-9a-f]+$)")
        if arch not in seen:
            seen.add(arch)
            deduped.append(arch)
    if not deduped:
        raise ValueError("gpu_targets must contain at least one valid gfx* target")
    return deduped


def resolve_build_shape(
    options: BuildOptions,
    *,
    platform: str | None = None,
) -> ResolvedBuildShape:
    """Resolve ``auto`` build shape.

    - Explicit ``shape_a`` / ``shape_b`` are honored directly.
    - On Windows (``win32``), 1–3 arches default to ``shape_a`` (combined single
      library, safely below the ~2 GiB TLS link ceiling and avoiding the
      upstream ``CXX_IS_HIPCC`` ``ggml-multi-ar.dll`` skip); 4+ arches default
      to ``shape_b``.
    - On non-Windows platforms, single-arch uses ``shape_a`` and 2+ uses ``shape_b``.
    """
    if options.shape == "shape_a":
        return "shape_a"
    if options.shape == "shape_b":
        return "shape_b"
    plat = sys.platform if platform is None else platform
    is_win = str(plat or "").lower().startswith("win")
    count = len(options.gpu_targets)
    if is_win:
        return "shape_a" if count <= 3 else "shape_b"
    return "shape_a" if count == 1 else "shape_b"


def _on_off(flag: bool) -> str:
    return "ON" if flag else "OFF"


def _cmake_path(value: str) -> str:
    """Use CMake-safe separators for Windows toolchain paths."""
    if os.name == "nt" or PureWindowsPath(value).drive:
        return PureWindowsPath(value).as_posix()
    return Path(value).as_posix()


def _build_cmake_prefix_path(toolchain: ToolchainReport) -> str:
    """Join `rocm_sdk_devel;rocm_sdk_libraries...;rocm_sdk_core` (or HIP_PATH fallback)."""
    raw_entries: list[str] = []
    if toolchain.rocm_sdk_devel:
        raw_entries.append(toolchain.rocm_sdk_devel)
    for lib_dir in toolchain.rocm_sdk_libraries:
        if lib_dir:
            raw_entries.append(lib_dir)
    if toolchain.rocm_sdk_core:
        raw_entries.append(toolchain.rocm_sdk_core)
    if not raw_entries and toolchain.hip_path_fallback:
        raw_entries.append(toolchain.hip_path_fallback)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_entries:
        norm = os.path.normcase(os.path.normpath(str(item)))
        if norm not in seen:
            seen.add(norm)
            deduped.append(_cmake_path(item))
    return ";".join(deduped)


def generate_cmake_configure_cmd(
    source_dir: Path,
    build_dir: Path,
    toolchain: ToolchainReport,
    options: BuildOptions,
    *,
    target_arch: str | None = None,
) -> list[str]:
    """Generate a verified Ninja Release CMake configure command list."""
    cmake_exe = toolchain.cmake or "cmake"
    if target_arch is not None:
        arch_list = _validate_gpu_targets([target_arch])
        gpu_targets_str = ";".join(arch_list)
    else:
        gpu_targets_str = ";".join(options.gpu_targets)

    cmd: list[str] = [
        str(cmake_exe),
        "-S",
        str(source_dir),
        "-B",
        str(build_dir),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    # CMake embeds these values in scripts; Windows backslashes can be parsed
    # as invalid escapes (for example, `\P` in Program Files).
    for variable, value in (
        ("CMAKE_C_COMPILER", toolchain.clang),
        ("CMAKE_CXX_COMPILER", toolchain.clangxx),
        ("CMAKE_RC_COMPILER", toolchain.rc_exe),
    ):
        if value:
            cmd.append(f"-D{variable}={_cmake_path(value)}")

    prefix_path = _build_cmake_prefix_path(toolchain)
    if prefix_path:
        cmd.append(f"-DCMAKE_PREFIX_PATH={prefix_path}")

    cmd.extend([
        f"-DGPU_TARGETS={gpu_targets_str}",
        f"-DAMDGPU_TARGETS={gpu_targets_str}",
        "-DGGML_HIP=ON",
        "-DGGML_BACKEND_DL=ON",
        "-DGGML_CPU=ON",
        "-DGGML_NATIVE=OFF",
        f"-DGGML_HIP_GRAPHS={_on_off(options.hip_graphs)}",
        f"-DGGML_HIP_MMQ_MFMA={_on_off(options.hip_mmq_mfma)}",
        f"-DGGML_HIP_NO_VMM={_on_off(options.hip_no_vmm)}",
        f"-DGGML_HIP_RCCL={_on_off(options.hip_rccl)}",
        f"-DGGML_CUDA_FA_QUANTS={options.fa_quants}",
        "-DLLAMA_BUILD_WEBUI=OFF",
        f"-DLLAMA_BUILD_TESTS={_on_off(options.build_tests)}",
    ])
    return cmd


def generate_cmake_build_cmd(
    build_dir: Path,
    toolchain: ToolchainReport,
    targets: Sequence[str],
    *,
    jobs: int | None = None,
) -> list[str]:
    """Generate a CMake Ninja build invocation for specific targets."""
    cmake_exe = toolchain.cmake or "cmake"
    cmd: list[str] = [str(cmake_exe), "--build", str(build_dir), "--config", "Release"]
    if jobs is not None:
        cmd.extend(["-j", str(max(1, int(jobs)))])
    clean_targets = [str(t).strip() for t in targets if str(t).strip()]
    if clean_targets:
        cmd.extend(["--target", *clean_targets])
    return cmd


def _dedupe_targets(targets: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in targets:
        s = str(t).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def generate_build_plan(
    source_dir: Path,
    build_root: Path,
    toolchain: ToolchainReport,
    options: BuildOptions,
    *,
    platform: str | None = None,
) -> dict[str, Any]:
    """Build the ordered CMake configure + build step plan for Shape A or Shape B.

    Shape A handles both single-arch builds and Windows 2–3 mixed-arch combined
    single-library builds (emitting `;`-joined `GPU_TARGETS` / `AMDGPU_TARGETS`).
    Shape B follows `BUILDING.md`:
    1. First arch builds executables + `ggml-hip` (plus `ggml-hip-arch` when present).
    2. Each subsequent arch builds `--target ggml-hip` in its own `build-<arch>/`.
    3. Collective `build-multi-ar/` configures with union `;`-joined `GPU_TARGETS`
       and `AMDGPU_TARGETS` and builds `--target ggml-multi-ar`.
    """
    shape = resolve_build_shape(options, platform=platform)
    steps: list[dict[str, Any]] = []
    arch_bin_dirs: dict[str, Path] = {}
    extra_bin_dirs: list[Path] = []
    collective_bin_dir: Path | None = None
    warnings: list[dict[str, str]] = []

    if shape == "shape_a":
        if len(options.gpu_targets) > 1:
            joined = ";".join(options.gpu_targets)
            bdir = Path(build_root) / f"build-{'-'.join(options.gpu_targets)}"
            steps.append({
                "label": f"configure ({joined})",
                "cmd": generate_cmake_configure_cmd(
                    source_dir,
                    bdir,
                    toolchain,
                    options,
                    target_arch=None,
                ),
            })
            steps.append({
                "label": f"build ({joined})",
                "cmd": generate_cmake_build_cmd(bdir, toolchain, options.targets, jobs=options.jobs),
            })
            primary_bin_dir = bdir / "bin"
            # Leave arch_bin_dirs empty for combined Shape A so package_build_output()
            # installs the single combined ggml-hip.dll without duplicating per arch.
        else:
            arch = options.gpu_targets[0]
            bdir = Path(build_root) / f"build-{arch}"
            steps.append({
                "label": f"configure ({arch})",
                "cmd": generate_cmake_configure_cmd(source_dir, bdir, toolchain, options, target_arch=arch),
            })
            steps.append({
                "label": f"build ({arch})",
                "cmd": generate_cmake_build_cmd(bdir, toolchain, options.targets, jobs=options.jobs),
            })
            primary_bin_dir = bdir / "bin"
            arch_bin_dirs[arch] = primary_bin_dir
    else:
        first_arch = options.gpu_targets[0]
        other_arches = options.gpu_targets[1:]

        # Step 1: executables + first architecture's ggml-hip (+ ggml-hip-arch if built)
        first_dir = Path(build_root) / f"build-{first_arch}"
        first_targets = _dedupe_targets([*options.targets, "ggml-hip"])
        steps.append({
            "label": f"configure ({first_arch} + executables)",
            "cmd": generate_cmake_configure_cmd(
                source_dir,
                first_dir,
                toolchain,
                options,
                target_arch=first_arch,
            ),
        })
        steps.append({
            "label": f"build ({first_arch} + executables)",
            "cmd": generate_cmake_build_cmd(first_dir, toolchain, first_targets, jobs=options.jobs),
        })
        primary_bin_dir = first_dir / "bin"
        arch_bin_dirs[first_arch] = primary_bin_dir

        # Step 2: each remaining architecture builds ggml-hip only
        for arch in other_arches:
            bdir = Path(build_root) / f"build-{arch}"
            steps.append({
                "label": f"configure ({arch})",
                "cmd": generate_cmake_configure_cmd(
                    source_dir,
                    bdir,
                    toolchain,
                    options,
                    target_arch=arch,
                ),
            })
            steps.append({
                "label": f"build ({arch}: ggml-hip)",
                "cmd": generate_cmake_build_cmd(bdir, toolchain, ["ggml-hip"], jobs=options.jobs),
            })
            arch_bin_dirs[arch] = bdir / "bin"
            extra_bin_dirs.append(bdir / "bin")

        # Step 3: collective ggml-multi-ar with union GPU_TARGETS/AMDGPU_TARGETS
        col_dir = Path(build_root) / "build-multi-ar"
        steps.append({
            "label": "configure (collective ggml-multi-ar)",
            "cmd": generate_cmake_configure_cmd(
                source_dir,
                col_dir,
                toolchain,
                options,
                target_arch=None,
            ),
        })
        steps.append({
            "label": "build (collective: ggml-multi-ar)",
            "cmd": generate_cmake_build_cmd(col_dir, toolchain, ["ggml-multi-ar"], jobs=options.jobs),
        })
        collective_bin_dir = col_dir / "bin"

        # Surface Windows CXX_IS_HIPCC limitation explicitly
        warnings.append({
            "code": "windows_multi_ar_cxx_is_hipcc",
            "zh": _WINDOWS_MULTI_AR_WARNING_ZH,
            "en": _WINDOWS_MULTI_AR_WARNING_EN,
        })

    return {
        "shape": shape,
        "gpu_targets": list(options.gpu_targets),
        "primary_bin_dir": primary_bin_dir,
        "arch_bin_dirs": arch_bin_dirs,
        "collective_bin_dir": collective_bin_dir,
        "extra_bin_dirs": extra_bin_dirs,
        "warnings": warnings,
        "steps": steps,
    }


def _candidate_rocm_runtime_dirs(toolchain: ToolchainReport) -> list[Path]:
    dirs: list[Path] = []
    if toolchain.rocm_sdk_devel:
        d = Path(toolchain.rocm_sdk_devel)
        dirs.extend([d / "bin", d])
    if toolchain.rocm_sdk_core:
        c = Path(toolchain.rocm_sdk_core)
        dirs.extend([c / "bin", c])
    for lib_root in toolchain.rocm_sdk_libraries:
        lr = Path(lib_root)
        dirs.extend([lr / "bin", lr])
    if toolchain.hip_path_fallback:
        hp = Path(toolchain.hip_path_fallback)
        dirs.extend([hp / "bin", hp])

    seen: set[str] = set()
    unique: list[Path] = []
    for cand in dirs:
        if not cand.is_dir():
            continue
        key = os.path.normcase(os.path.normpath(str(cand)))
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique


def _is_extra_rocm_dll(filename: str) -> bool:
    low = filename.lower()
    if not low.endswith(".dll"):
        return False
    return any(low.startswith(prefix) for prefix in _EXTRA_ROCM_DLL_PREFIXES)


def _normalize_arch_bin_dirs(
    arch_bin_dirs: dict[str, Path] | Sequence[tuple[str, Path]] | None,
) -> list[tuple[str, Path]]:
    if not arch_bin_dirs:
        return []
    pairs = arch_bin_dirs.items() if isinstance(arch_bin_dirs, dict) else arch_bin_dirs
    normalized: list[tuple[str, Path]] = []
    for arch, bdir in pairs:
        clean_arch = _validate_gpu_targets([arch])[0]
        normalized.append((clean_arch, Path(bdir)))
    return normalized


def package_build_output(
    build_bin_dir: Path,
    dest_bin_dir: Path,
    toolchain: ToolchainReport,
    *,
    extra_bin_dirs: list[Path] | None = None,
    arch_bin_dirs: dict[str, Path] | Sequence[tuple[str, Path]] | None = None,
    collective_bin_dir: Path | None = None,
) -> dict[str, Any]:
    """Copy built `.exe`/`.dll` artifacts, ROCm DLLs, and kernel libraries into `dest_bin_dir`.

    - Always uses file copies (never cross-volume hardlinks).
    - When `arch_bin_dirs` is supplied (Shape B), installs each architecture's
      `ggml-hip.dll` as `ggml-hip-<arch>.dll` (never clobbering `ggml-hip.dll`),
      alongside `ggml-hip-arch.dll` and `ggml-multi-ar.dll` when present.
    - Respects `runtime_dirs` priority order via `skip_existing=True` so
      lower-priority directories never overwrite higher-priority DLLs or libraries.
    """
    src_bin = Path(build_bin_dir)
    dst_bin = Path(dest_bin_dir)
    dst_bin.mkdir(parents=True, exist_ok=True)

    copied_outputs: list[str] = []
    copied_arch_dlls: list[str] = []
    arch_pairs = _normalize_arch_bin_dirs(arch_bin_dirs)

    # 1. Copy primary build_bin_dir outputs (executables, core ggml/llama DLLs, ggml-hip.dll, ggml-hip-arch.dll)
    if src_bin.is_dir():
        for entry in sorted(src_bin.iterdir()):
            if not entry.is_file():
                continue
            if entry.suffix.lower() in (".exe", ".dll"):
                shutil.copy2(entry, dst_bin / entry.name)
                copied_outputs.append(entry.name)

    # 2. Copy any extra_bin_dirs outputs (never clobbering primary ggml-hip.dll when arch_bin_dirs is used)
    for odir in (Path(p) for p in (extra_bin_dirs or [])):
        if not odir.is_dir():
            continue
        for entry in sorted(odir.iterdir()):
            if not entry.is_file() or entry.suffix.lower() not in (".exe", ".dll"):
                continue
            if arch_pairs and entry.name.lower() == "ggml-hip.dll":
                continue
            target = dst_bin / entry.name
            if not target.exists():
                shutil.copy2(entry, target)
                copied_outputs.append(entry.name)

    # 3. Shape B per-architecture ggml-hip-<arch>.dll (+ ggml-hip-arch.dll when present)
    for arch, adir in arch_pairs:
        if not adir.is_dir():
            continue
        hip_dll = adir / "ggml-hip.dll"
        if hip_dll.is_file():
            dst_name = f"ggml-hip-{arch}.dll"
            shutil.copy2(hip_dll, dst_bin / dst_name)
            copied_arch_dlls.append(dst_name)
            copied_outputs.append(dst_name)
        arch_probe_dll = adir / "ggml-hip-arch.dll"
        if arch_probe_dll.is_file() and not (dst_bin / "ggml-hip-arch.dll").exists():
            shutil.copy2(arch_probe_dll, dst_bin / "ggml-hip-arch.dll")
            copied_outputs.append("ggml-hip-arch.dll")

    # 4. Collective ggml-multi-ar.dll (when produced)
    if collective_bin_dir is not None:
        col_dll = Path(collective_bin_dir) / "ggml-multi-ar.dll"
        if col_dll.is_file():
            shutil.copy2(col_dll, dst_bin / "ggml-multi-ar.dll")
            copied_outputs.append("ggml-multi-ar.dll")

    # 5. Copy ROCm runtime DLLs and mandatory kernel libraries respecting priority order
    runtime_dirs = _candidate_rocm_runtime_dirs(toolchain)
    copied_runtime_dlls: list[str] = []
    copied_lib_dirs: list[str] = []
    still_missing_dlls = set(CORE_ROCM_DLLS)
    still_missing_libs = set(MANDATORY_LIBRARY_DIRS)

    for rdir in runtime_dirs:
        need_core = any((rdir / name).is_file() for name in still_missing_dlls)
        need_libs = any((rdir / Path(rel)).is_dir() for rel in still_missing_libs)
        if need_core or need_libs:
            res = copy_rocm_runtime(
                rdir,
                dst_bin,
                include_libraries=need_libs,
                skip_existing=True,
            )
            for name in res["copied_files"]:
                if name in still_missing_dlls:
                    still_missing_dlls.discard(name)
                    copied_runtime_dlls.append(name)
            for rel in res["copied_dirs"]:
                if rel in still_missing_libs:
                    still_missing_libs.discard(rel)
                    copied_lib_dirs.append(rel)

        # Also bundle HIP BLAS / RTC / solver / etc. runtime DLLs if not already present
        for entry in sorted(rdir.glob("*.dll")):
            if not _is_extra_rocm_dll(entry.name):
                continue
            target = dst_bin / entry.name
            if not target.exists():
                shutil.copy2(entry, target)
                copied_runtime_dlls.append(entry.name)

    validation = validate_bin_dir(dst_bin)
    return {
        "ok": validation.ok,
        "dest_bin_dir": str(dst_bin),
        "copied_outputs": sorted(set(copied_outputs)),
        "copied_arch_dlls": sorted(set(copied_arch_dlls)),
        "copied_runtime_dlls": sorted(set(copied_runtime_dlls)),
        "copied_library_dirs": sorted(set(copied_lib_dirs)),
        "dll_sha256": dict(validation.dll_sha256),
        "validation": validation.to_dict(),
    }


@dataclass
class BuildRunResult:
    """Result summary returned by `RdnaBuildRunner`."""

    state: RunnerState
    exit_code: int | None
    log_path: str | None
    elapsed_sec: float
    steps_completed: int
    total_steps: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_step(step: Any, idx: int) -> tuple[str, list[str], Path | None]:
    if isinstance(step, dict):
        label = str(step.get("label") or f"step-{idx + 1}")
        cmd = [str(x) for x in step["cmd"]]
        cwd_raw = step.get("cwd")
        cwd = Path(cwd_raw) if cwd_raw else None
        return label, cmd, cwd
    if isinstance(step, tuple) and len(step) == 2 and isinstance(step[0], str):
        return step[0], [str(x) for x in step[1]], None
    if isinstance(step, (list, tuple)):
        return f"step-{idx + 1}", [str(x) for x in step], None
    raise TypeError(f"Unsupported build step specification: {step!r}")


class RdnaBuildRunner:
    """Single-active-job CMake/Ninja build executor with streaming logs and JobObject cancel."""

    def __init__(
        self,
        *,
        log_capacity: int = 5000,
        on_log_line: LogCallback | None = None,
        on_state_change: StateCallback | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._state: RunnerState = "idle"
        self._logs: collections.deque[str] = collections.deque(maxlen=max(200, int(log_capacity)))
        self._log_listeners: list[LogCallback] = [on_log_line] if on_log_line else []
        self._state_listeners: list[StateCallback] = [on_state_change] if on_state_change else []
        self._progress_listeners: list[ProgressCallback] = [on_progress] if on_progress else []
        self._cancel_event = threading.Event()
        self._active_proc: subprocess.Popen[str] | None = None
        self._active_job: _WindowsJobObject | None = None
        self._job_attached = False
        self._worker: threading.Thread | None = None
        self._last_result: BuildRunResult | None = None

    @property
    def state(self) -> RunnerState:
        with self._lock:
            return self._state

    @property
    def last_result(self) -> BuildRunResult | None:
        with self._lock:
            return self._last_result

    def get_logs(self, tail: int | None = None) -> list[str]:
        with self._lock:
            items = list(self._logs)
        if tail is not None and tail >= 0:
            return items[-tail:] if tail > 0 else []
        return items

    def add_log_listener(self, cb: LogCallback) -> None:
        with self._lock:
            if cb not in self._log_listeners:
                self._log_listeners.append(cb)

    def remove_log_listener(self, cb: LogCallback) -> None:
        with self._lock:
            if cb in self._log_listeners:
                self._log_listeners.remove(cb)

    def add_state_listener(self, cb: StateCallback) -> None:
        with self._lock:
            if cb not in self._state_listeners:
                self._state_listeners.append(cb)

    def remove_state_listener(self, cb: StateCallback) -> None:
        with self._lock:
            if cb in self._state_listeners:
                self._state_listeners.remove(cb)

    def add_progress_listener(self, cb: ProgressCallback) -> None:
        with self._lock:
            if cb not in self._progress_listeners:
                self._progress_listeners.append(cb)

    def remove_progress_listener(self, cb: ProgressCallback) -> None:
        with self._lock:
            if cb in self._progress_listeners:
                self._progress_listeners.remove(cb)

    def _emit_state(self, new_state: RunnerState) -> None:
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

    def _emit_log(self, line: str, log_fh: Any | None = None) -> None:
        clean = line.rstrip("\r\n")
        if log_fh is not None:
            try:
                log_fh.write(clean + "\n")
                log_fh.flush()
            except OSError:
                pass
        with self._lock:
            self._logs.append(clean)
            listeners = list(self._log_listeners)
        for cb in listeners:
            try:
                cb(clean)
            except Exception:
                pass

    def _emit_progress(self, step_idx: int, total_steps: int, fraction: float, message: str) -> None:
        with self._lock:
            listeners = list(self._progress_listeners)
        clamped = max(0.0, min(1.0, float(fraction)))
        for cb in listeners:
            try:
                cb(step_idx, total_steps, clamped, message)
            except Exception:
                pass

    def _terminate_active_process(self) -> None:
        with self._lock:
            proc = self._active_proc
            job = self._active_job
            job_attached = self._job_attached
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
        except Exception:
            return
        try:
            if os.name == "nt":
                if job is not None and job.active and job_attached:
                    job.terminate(exit_code=1)
                _tree_kill_pid(proc.pid)
            else:
                proc.kill()
        except OSError:
            pass

    def cancel(self) -> None:
        """Request immediate cancellation and tree-kill any running build subprocess."""
        self._cancel_event.set()
        self._terminate_active_process()

    def run_command_steps(
        self,
        steps: Sequence[Any],
        env: dict[str, str] | None = None,
        log_path: Path | None = None,
        cwd: Path | None = None,
        *,
        _clear_cancel: bool = True,
    ) -> BuildRunResult:
        """Execute a sequence of command steps synchronously with streaming logs & cancellation."""
        normalized = [_normalize_step(s, i) for i, s in enumerate(steps)]
        total = len(normalized)
        t0 = time.monotonic()

        with self._lock:
            self._logs.clear()
            if _clear_cancel:
                self._cancel_event.clear()

        self._emit_state("running")
        log_fh = None
        if log_path is not None:
            lp = Path(log_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            log_fh = lp.open("w", encoding="utf-8", errors="replace", newline="\n")

        steps_done = 0
        exit_code: int | None = 0
        error_msg: str | None = None
        final_state: RunnerState = "succeeded"

        try:
            merged_env = os.environ.copy() if env is None else dict(env)
            for idx, (label, cmd, step_cwd) in enumerate(normalized):
                if self._cancel_event.is_set():
                    final_state = "cancelled"
                    exit_code = -1
                    error_msg = "Cancelled before step started"
                    break

                self._emit_log(f"==> [{idx + 1}/{total}] {label}: {' '.join(cmd)}", log_fh)
                self._emit_progress(idx + 1, total, idx / max(1, total), label)

                job = _WindowsJobObject()
                proc: subprocess.Popen[str] | None = None
                rc: int = -1
                try:
                    kwargs: dict[str, Any] = {
                        "stdout": subprocess.PIPE,
                        "stderr": subprocess.STDOUT,
                        "stdin": subprocess.DEVNULL,
                        "text": True,
                        "encoding": "utf-8",
                        "errors": "replace",
                        "bufsize": 1,
                        "env": merged_env,
                        "cwd": str(step_cwd or cwd) if (step_cwd or cwd) else None,
                    }
                    if os.name == "nt":
                        kwargs["creationflags"] = _CREATE_NO_WINDOW

                    proc = subprocess.Popen(cmd, **kwargs)
                    attached = job.assign_process(proc)
                    with self._lock:
                        self._active_proc = proc
                        self._active_job = job
                        self._job_attached = attached

                    # Handle cancellation racing with Popen spawn
                    if self._cancel_event.is_set():
                        self._terminate_active_process()

                    if proc.stdout is not None:
                        for raw_line in proc.stdout:
                            self._emit_log(raw_line, log_fh)
                            m = _NINJA_PROGRESS_RE.match(raw_line.strip())
                            if m:
                                cur_n, tot_n = int(m.group(1)), max(1, int(m.group(2)))
                                frac = (idx + (cur_n / tot_n)) / max(1, total)
                                self._emit_progress(idx + 1, total, frac, m.group(3) or label)
                finally:
                    if proc is not None:
                        if proc.stdout is not None:
                            try:
                                proc.stdout.close()
                            except OSError:
                                pass
                        rc = proc.wait()
                    with self._lock:
                        self._active_proc = None
                        self._active_job = None
                        self._job_attached = False
                    job.close()

                if self._cancel_event.is_set():
                    final_state = "cancelled"
                    exit_code = rc
                    error_msg = f"Cancelled during {label}"
                    self._emit_log(f"==> Build cancelled during {label}", log_fh)
                    break

                if rc != 0:
                    final_state = "failed"
                    exit_code = rc
                    error_msg = f"Step '{label}' exited with code {rc}"
                    self._emit_log(f"==> ERROR: {error_msg}", log_fh)
                    break

                steps_done += 1
                self._emit_progress(idx + 1, total, steps_done / max(1, total), f"done: {label}")

            if final_state == "succeeded":
                self._emit_log(f"==> Build succeeded ({steps_done}/{total} steps)", log_fh)
        except Exception as exc:
            if self._cancel_event.is_set():
                final_state = "cancelled"
                exit_code = -1
                error_msg = "Cancelled"
            else:
                final_state = "failed"
                exit_code = -1
                error_msg = str(exc)
                self._emit_log(f"==> EXCEPTION: {exc}", log_fh)
        finally:
            if log_fh is not None:
                try:
                    log_fh.close()
                except OSError:
                    pass

        result = BuildRunResult(
            state=final_state,
            exit_code=exit_code,
            log_path=str(log_path) if log_path is not None else None,
            elapsed_sec=round(time.monotonic() - t0, 3),
            steps_completed=steps_done,
            total_steps=total,
            error=error_msg,
        )
        with self._lock:
            self._last_result = result
        self._emit_state(final_state)
        return result

    def start_async(
        self,
        steps: Sequence[Any],
        env: dict[str, str] | None = None,
        log_path: Path | None = None,
        cwd: Path | None = None,
    ) -> threading.Thread:
        """Launch `run_command_steps` in a background daemon thread (one active build max)."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("A build is already running.")
            self._cancel_event.clear()

            def _worker_fn() -> None:
                self.run_command_steps(
                    steps,
                    env=env,
                    log_path=log_path,
                    cwd=cwd,
                    _clear_cancel=False,
                )

            t = threading.Thread(target=_worker_fn, name="rdna-build-runner", daemon=True)
            self._worker = t
            t.start()
            return t

    def wait(self, timeout: float | None = None) -> BuildRunResult | None:
        """Wait for the active background build thread to finish."""
        with self._lock:
            worker = self._worker
        if worker is not None:
            worker.join(timeout=timeout)
        with self._lock:
            return self._last_result
