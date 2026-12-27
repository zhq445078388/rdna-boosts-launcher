"""Windows ROCm/HIP build toolchain discovery and clean CMake environment helper.

100% pure Python stdlib. Performs only read-only checks (version flags, file
existence, tiny Python import probe) and never modifies system state or invokes GPU.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

StatusLevel = Literal["ok", "warn", "missing"]

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_VERSION_RE = re.compile(r"(\d+\.\d+(?:\.\d+)*(?:[-+._a-zA-Z0-9]+)?)")
_NUMERIC_VERSION_DIR_RE = re.compile(r"^\d+(?:\.\d+)+$")

_ROCM_PROBE_SNIPPET = r"""
import json, pathlib, sys
info = {"python": sys.executable, "core": None, "devel": None, "libraries": []}
try:
    import _rocm_sdk_core as _c
    info["core"] = str(pathlib.Path(_c.__file__).resolve().parent)
except Exception:
    pass
try:
    import _rocm_sdk_devel as _d
    info["devel"] = str(pathlib.Path(_d.__file__).resolve().parent)
except Exception:
    pass
sp_candidates = []
for key in ("core", "devel"):
    if info[key]:
        sp_candidates.append(pathlib.Path(info[key]).parent)
if not sp_candidates:
    for p in sys.path:
        if p and "site-packages" in p.lower():
            sp_candidates.append(pathlib.Path(p))
seen = set()
for sp in sp_candidates:
    if not sp.is_dir():
        continue
    for entry in sorted(sp.iterdir()):
        if entry.is_dir() and entry.name.startswith("_rocm_sdk_libraries"):
            rp = str(entry.resolve())
            if rp not in seen:
                seen.add(rp)
                info["libraries"].append(rp)
print(json.dumps(info))
"""


@dataclass
class ToolStatus:
    """Health-check entry for a single build tool or SDK component."""

    name: str
    status: StatusLevel
    path: str | None = None
    version: str | None = None
    detail_zh: str = ""
    detail_en: str = ""
    fix_zh: str = ""
    fix_en: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolchainReport:
    """Aggregated Windows ROCm/HIP build toolchain discovery report."""

    ready: bool = False
    rocm_python: str | None = None
    rocm_sdk_core: str | None = None
    rocm_sdk_devel: str | None = None
    rocm_sdk_libraries: list[str] = field(default_factory=list)
    clang: str | None = None
    clangxx: str | None = None
    cmake: str | None = None
    ninja: str | None = None
    git: str | None = None
    mt_exe: str | None = None
    rc_exe: str | None = None
    vswhere: str | None = None
    vcvars64: str | None = None
    hip_path_fallback: str | None = None
    items: list[ToolStatus] = field(default_factory=list)
    rocm_override_path: str | None = None
    rocm_override_error_zh: str = ""
    rocm_override_error_en: str = ""

    @property
    def rocm_override_blocked(self) -> bool:
        if self.rocm_override_error_zh or self.rocm_override_error_en:
            return True
        return any(i.name == "rocm_sdk_override" and i.status == "missing" for i in self.items)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rocm_override_blocked"] = self.rocm_override_blocked
        return data


def _run_readonly(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = _CREATE_NO_WINDOW
    try:
        proc = subprocess.run(cmd, **kwargs)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, "", str(exc)


def _norm_key(path_str: str) -> str:
    p = os.path.normpath(path_str)
    return p.lower() if os.name == "nt" else p


def _extract_version(text: str) -> str | None:
    first_line = ""
    for line in text.splitlines():
        s = line.strip()
        if s:
            first_line = s
            break
    if not first_line:
        return None
    m = _VERSION_RE.search(first_line)
    return m.group(1) if m else first_line[:64]


def _probe_tool_version(exe_path: str | None, args: tuple[str, ...] = ("--version",)) -> str | None:
    if not exe_path or not Path(exe_path).is_file():
        return None
    rc, out, err = _run_readonly([exe_path, *args], timeout=5.0)
    if rc != 0:
        return None
    return _extract_version(out or err)


def _collect_python_candidates(
    preferred_rocm_python: str | None = None,
    *,
    data_dir: Path | str | None = None,
) -> list[str]:
    raw: list[str] = []
    pref = str(preferred_rocm_python or "").strip()
    has_data_dir = data_dir is not None and bool(str(data_dir).strip())
    if pref:
        # Strict override: when preferred_rocm_python is set, never fall back to
        # managed toolchain Python or system Python candidates.
        raw.append(pref)
    elif has_data_dir:
        py_name = "python.exe" if os.name == "nt" else "python"
        raw.append(str(Path(data_dir) / "toolchain" / "python" / py_name))
    else:
        if sys.executable:
            raw.append(sys.executable)

        # Query Windows Python launcher (`py -0p`)
        py_launcher = shutil.which("py")
        if py_launcher:
            rc, out, _ = _run_readonly([py_launcher, "-0p"], timeout=4.0)
            if rc == 0:
                for line in out.splitlines():
                    m = re.search(r"([A-Za-z]:\\.+?python(?:\d+(?:\.\d+)*)?\.exe)\s*$", line.strip(), re.IGNORECASE)
                    if m:
                        raw.append(m.group(1).strip())
                    else:
                        parts = line.strip().split()
                        if parts and parts[-1].lower().endswith(".exe") and Path(parts[-1]).is_file():
                            raw.append(parts[-1])

        # Query `where python` / PATH
        if os.name == "nt":
            rc, out, _ = _run_readonly(["where", "python"], timeout=4.0)
            if rc == 0:
                for line in out.splitlines():
                    cand = line.strip()
                    if cand:
                        raw.append(cand)
        else:
            wp = shutil.which("python3") or shutil.which("python")
            if wp:
                raw.append(wp)

        # Standard Windows Python install directories
        if os.name == "nt":
            local_app = os.environ.get("LOCALAPPDATA", "")
            if local_app:
                la_path = Path(local_app)
                for pattern in (
                    "Programs/Python/Python*/python.exe",
                    "Python/pythoncore-*/python.exe",
                    "Python/bin/python.exe",
                ):
                    for match in sorted(la_path.glob(pattern)):
                        raw.append(str(match))
            for env_name in ("ProgramFiles", "ProgramW6432"):
                pf = os.environ.get(env_name, "")
                if pf:
                    for match in sorted(Path(pf).glob("Python*/python.exe")):
                        raw.append(str(match))

    # Deduplicate while preserving order; skip missing files and Store stubs if empty
    seen: set[str] = set()
    result: list[str] = []
    for cand in raw:
        try:
            p = Path(cand)
            if not p.is_file():
                continue
            key = _norm_key(str(p.resolve()))
        except OSError:
            continue
        if "microsoft\\windowsapps\\" in key:
            continue
        if key not in seen:
            seen.add(key)
            result.append(str(p.resolve()))
    return result


def _probe_python_rocm_sdk(python_exe: str) -> dict[str, Any] | None:
    rc, out, _ = _run_readonly([python_exe, "-c", _ROCM_PROBE_SNIPPET], timeout=6.0)
    if rc != 0 or not out.strip():
        return None
    for line in reversed(out.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                data = json.loads(s)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                continue
    return None


def _find_rocm_clang(root_dir: Path) -> tuple[str | None, str | None]:
    exe_c = "clang.exe" if os.name == "nt" else "clang"
    exe_cxx = "clang++.exe" if os.name == "nt" else "clang++"
    for rel in ("lib/llvm/bin", "bin"):
        c_path = root_dir / rel / exe_c
        cxx_path = root_dir / rel / exe_cxx
        if c_path.is_file() and cxx_path.is_file():
            return str(c_path), str(cxx_path)
    return None, None


def _find_exe(
    name: str,
    extra_dirs: list[Path],
    preferred_dirs: list[Path] | None = None,
) -> str | None:
    exe_name = name if (os.name != "nt" or name.lower().endswith(".exe")) else f"{name}.exe"
    for d in preferred_dirs or ():
        if not d.is_dir():
            continue
        cand = d / exe_name
        if cand.is_file():
            return str(cand.resolve())
    found = shutil.which(name)
    if found and Path(found).is_file():
        return str(Path(found).resolve())
    for d in extra_dirs:
        if not d.is_dir():
            continue
        cand = d / exe_name
        if cand.is_file():
            return str(cand.resolve())
    return None


def _parse_version_tuple(name: str) -> tuple[int, ...]:
    return tuple(int(part) for part in name.split("."))


def _find_windows_sdk_tools() -> tuple[str | None, str | None]:
    """Locate the newest Windows 10/11 SDK x64 directory containing BOTH mt.exe and rc.exe."""
    roots: list[Path] = []
    env_sdk = os.environ.get("WindowsSdkDir", "").strip()
    if env_sdk:
        roots.append(Path(env_sdk) / "bin")
    pf_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    if pf_x86:
        roots.append(Path(pf_x86) / "Windows Kits" / "10" / "bin")

    version_dirs: list[tuple[tuple[int, ...], Path]] = []
    seen_dirs: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        try:
            entries = list(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir() or not _NUMERIC_VERSION_DIR_RE.match(entry.name):
                continue
            x64_dir = entry / "x64"
            if not x64_dir.is_dir():
                continue
            key = _norm_key(str(x64_dir))
            if key in seen_dirs:
                continue
            seen_dirs.add(key)
            version_dirs.append((_parse_version_tuple(entry.name), x64_dir))

    version_dirs.sort(key=lambda item: item[0], reverse=True)
    for _ver, x64_dir in version_dirs:
        mt = x64_dir / "mt.exe"
        rc = x64_dir / "rc.exe"
        if mt.is_file() and rc.is_file():
            return str(mt), str(rc)

    # Fallback: PATH lookup if SDK root wasn't found
    mt_which = shutil.which("mt.exe") or shutil.which("mt")
    rc_which = shutil.which("rc.exe") or shutil.which("rc")
    return (
        str(Path(mt_which).resolve()) if mt_which else None,
        str(Path(rc_which).resolve()) if rc_which else None,
    )


def _find_vs_build_tools() -> tuple[str | None, str | None]:
    """Locate vswhere.exe and vcvars64.bat if Visual Studio / Build Tools is installed."""
    vswhere_path = shutil.which("vswhere.exe") or shutil.which("vswhere")
    if not vswhere_path:
        pf_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        cand = Path(pf_x86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if cand.is_file():
            vswhere_path = str(cand)
    if not vswhere_path:
        return None, None

    rc, out, _ = _run_readonly(
        [vswhere_path, "-latest", "-products", "*", "-property", "installationPath"],
        timeout=5.0,
    )
    if rc == 0:
        for line in out.splitlines():
            inst = line.strip()
            if not inst:
                continue
            vcvars = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if vcvars.is_file():
                return vswhere_path, str(vcvars)

    # Broader enumeration if latest instance lacked VC tools
    rc, out, _ = _run_readonly(
        [vswhere_path, "-all", "-products", "*", "-property", "installationPath"],
        timeout=5.0,
    )
    if rc == 0:
        for line in out.splitlines():
            inst = line.strip()
            if not inst:
                continue
            vcvars = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if vcvars.is_file():
                return vswhere_path, str(vcvars)
    return vswhere_path, None


def detect_toolchain(
    preferred_rocm_python: str | None = None,
    *,
    data_dir: Path | str | None = None,
) -> ToolchainReport:
    """Probe the local machine for Windows ROCm/HIP self-build tools (read-only)."""
    report = ToolchainReport()
    pref = str(preferred_rocm_python or "").strip()
    override_reason_zh = ""
    override_reason_en = ""

    # 1. Python ROCm SDK discovery
    best_probe: dict[str, Any] | None = None
    partial_probe: dict[str, Any] | None = None
    if pref:
        report.rocm_override_path = pref
        pref_path = Path(pref)
        is_file = False
        is_dir = False
        try:
            is_file = pref_path.is_file()
            is_dir = pref_path.is_dir()
        except OSError:
            is_file = False
            is_dir = False
        if not is_file:
            if is_dir:
                override_reason_zh = "指定的是文件夹而非 Python 可执行文件"
                override_reason_en = "path is a directory, not a Python executable"
            else:
                override_reason_zh = "文件不存在"
                override_reason_en = "file does not exist"
        else:
            try:
                pref_resolved = str(pref_path.resolve())
            except OSError:
                pref_resolved = pref
            info = _probe_python_rocm_sdk(pref_resolved)
            if not info:
                override_reason_zh = "无法运行该 Python"
                override_reason_en = "failed to run this Python executable"
            else:
                has_core = bool(info.get("core"))
                has_devel = bool(info.get("devel"))
                if has_core and has_devel:
                    best_probe = info
                elif not has_core and not has_devel:
                    override_reason_zh = "未探测到 ROCm SDK"
                    override_reason_en = "ROCm SDK not detected"
                else:
                    missing_pkgs = []
                    if not has_core:
                        missing_pkgs.append("_rocm_sdk_core")
                    if not has_devel:
                        missing_pkgs.append("_rocm_sdk_devel")
                    joined = " / ".join(missing_pkgs)
                    override_reason_zh = f"缺少 {joined}"
                    override_reason_en = f"missing {joined}"
    else:
        for py_exe in _collect_python_candidates(None, data_dir=data_dir):
            info = _probe_python_rocm_sdk(py_exe)
            if not info:
                continue
            has_core = bool(info.get("core"))
            has_devel = bool(info.get("devel"))
            if has_core and has_devel:
                best_probe = info
                break
            if (has_core or has_devel) and partial_probe is None:
                partial_probe = info

    chosen = best_probe or partial_probe
    if chosen:
        report.rocm_python = str(chosen.get("python") or "") or None
        report.rocm_sdk_core = str(chosen.get("core") or "") or None
        report.rocm_sdk_devel = str(chosen.get("devel") or "") or None
        report.rocm_sdk_libraries = [str(p) for p in (chosen.get("libraries") or []) if p]
        if report.rocm_sdk_core:
            c, cxx = _find_rocm_clang(Path(report.rocm_sdk_core))
            report.clang = c
            report.clangxx = cxx
        if (not report.clang or not report.clangxx) and report.rocm_sdk_devel:
            c, cxx = _find_rocm_clang(Path(report.rocm_sdk_devel))
            report.clang = report.clang or c
            report.clangxx = report.clangxx or cxx

    has_data_dir = data_dir is not None and bool(str(data_dir).strip())
    # Fallback to HIP_PATH only in legacy (data_dir=None, no preferred override) discovery mode
    hip_env = os.environ.get("HIP_PATH", "").strip()
    if not pref and not has_data_dir and not (report.rocm_sdk_core and report.rocm_sdk_devel) and hip_env:
        hip_root = Path(hip_env)
        if hip_root.is_dir():
            report.hip_path_fallback = str(hip_root)
            if not report.clang or not report.clangxx:
                c, cxx = _find_rocm_clang(hip_root)
                report.clang = report.clang or c
                report.clangxx = report.clangxx or cxx

    # Record ROCm SDK status items
    if override_reason_zh:
        report.rocm_override_error_zh = f"你指定的 ROCm Python 不可用：{pref}（{override_reason_zh}）"
        report.rocm_override_error_en = f"Your specified ROCm Python is unavailable: {pref} ({override_reason_en})"
        report.items.append(ToolStatus(
            name="rocm_sdk_override",
            status="missing",
            path=pref,
            detail_zh=report.rocm_override_error_zh,
            detail_en=report.rocm_override_error_en,
            fix_zh="检查路径，或在设置里清空此项以使用启动器自带的 ROCm。",
            fix_en="Check the path, or clear this setting to use the launcher's built-in ROCm.",
        ))

    if report.rocm_sdk_core and report.rocm_sdk_devel:
        report.items.append(ToolStatus(
            name="rocm_sdk",
            status="ok",
            path=report.rocm_sdk_devel,
            detail_zh=f"已通过 Python ROCm SDK 发现 core 与 devel ({len(report.rocm_sdk_libraries)} 个 libraries 包)",
            detail_en=f"Found Python ROCm SDK core & devel ({len(report.rocm_sdk_libraries)} libraries package(s))",
        ))
    elif report.hip_path_fallback:
        report.items.append(ToolStatus(
            name="rocm_sdk",
            status="warn",
            path=report.hip_path_fallback,
            detail_zh="未发现 Python ROCm SDK，已回退到 HIP_PATH 环境变量",
            detail_en="Python ROCm SDK not found; falling back to HIP_PATH environment variable",
            fix_zh="推荐安装 TheRock/ROCm Python wheel（rocm-sdk-core / rocm-sdk-devel / rocm-sdk-libraries）以隔离环境。",
            fix_en="Install ROCm Python wheels (rocm-sdk-core / rocm-sdk-devel / rocm-sdk-libraries) for isolated builds.",
        ))
    elif override_reason_zh:
        report.items.append(ToolStatus(
            name="rocm_sdk",
            status="missing",
            path=pref,
            detail_zh=report.rocm_override_error_zh,
            detail_en=report.rocm_override_error_en,
            fix_zh="检查路径，或在设置里清空此项以使用启动器自带的 ROCm。",
            fix_en="Check the path, or clear this setting to use the launcher's built-in ROCm.",
        ))
    else:
        report.items.append(ToolStatus(
            name="rocm_sdk",
            status="missing",
            detail_zh="未找到 Python ROCm SDK（_rocm_sdk_core / _rocm_sdk_devel）且未设置有效 HIP_PATH",
            detail_en="No Python ROCm SDK (_rocm_sdk_core / _rocm_sdk_devel) or valid HIP_PATH found",
            fix_zh="请安装 AMD ROCm/TheRock Python SDK，或在设置中指定包含 ROCm SDK 的 Python 路径。",
            fix_en="Install AMD ROCm/TheRock Python SDK, or specify the Python executable hosting it.",
        ))

    if report.rocm_sdk_core and report.rocm_sdk_devel and not report.rocm_sdk_libraries:
        report.items.append(ToolStatus(
            name="rocm_sdk_libraries",
            status="warn",
            detail_zh="未发现 _rocm_sdk_libraries* 包，打包时可能缺少 rocblas/library 或 hipblaslt/library",
            detail_en="No _rocm_sdk_libraries* package found; bundled bin/ may miss rocblas/library or hipblaslt/library",
            fix_zh="安装对应的 rocm-sdk-libraries wheel，避免运行期 comgr JIT 卡死。",
            fix_en="Install the matching rocm-sdk-libraries wheel to prevent runtime comgr JIT hangs.",
        ))
    elif report.rocm_sdk_libraries:
        report.items.append(ToolStatus(
            name="rocm_sdk_libraries",
            status="ok",
            path=report.rocm_sdk_libraries[0],
            detail_zh=f"已发现 {len(report.rocm_sdk_libraries)} 个 _rocm_sdk_libraries* 目录",
            detail_en=f"Found {len(report.rocm_sdk_libraries)} _rocm_sdk_libraries* directory(ies)",
        ))

    # clang / clang++
    clang_ver = _probe_tool_version(report.clangxx or report.clang)
    if report.clang and report.clangxx:
        report.items.append(ToolStatus(
            name="clang",
            status="ok",
            path=report.clangxx,
            version=clang_ver,
            detail_zh="已就绪（ROCm LLVM clang / clang++）",
            detail_en="Ready (ROCm LLVM clang / clang++)",
        ))
    else:
        report.items.append(ToolStatus(
            name="clang",
            status="missing",
            detail_zh="未找到 ROCm clang.exe / clang++.exe",
            detail_en="ROCm clang.exe / clang++.exe not found",
            fix_zh="确认 _rocm_sdk_core/lib/llvm/bin 或 HIP_PATH/bin 中存在 clang.exe 与 clang++.exe。",
            fix_en="Ensure clang.exe and clang++.exe exist under _rocm_sdk_core/lib/llvm/bin or HIP_PATH/bin.",
        ))

    # 2. CMake / Ninja / Git discovery
    preferred_tool_dirs: list[Path] = []
    if report.rocm_python:
        preferred_tool_dirs.append(Path(report.rocm_python).parent / "Scripts")
    if has_data_dir:
        tc_root = Path(data_dir) / "toolchain"
        tc_scripts = tc_root / "python" / "Scripts"
        if tc_scripts not in preferred_tool_dirs:
            preferred_tool_dirs.append(tc_scripts)
        preferred_tool_dirs.append(tc_root / "git" / "cmd")
        preferred_tool_dirs.append(tc_root / "git" / "mingw64" / "bin")

    extra_tool_dirs: list[Path] = []
    if os.name == "nt":
        for env_name in ("ProgramFiles", "ProgramW6432"):
            pf = os.environ.get(env_name, "")
            if pf:
                extra_tool_dirs.append(Path(pf) / "Git" / "cmd")
                extra_tool_dirs.append(Path(pf) / "Git" / "mingw64" / "bin")
                extra_tool_dirs.append(Path(pf) / "CMake" / "bin")

    report.cmake = _find_exe("cmake", extra_tool_dirs, preferred_dirs=preferred_tool_dirs)
    report.ninja = _find_exe("ninja", extra_tool_dirs, preferred_dirs=preferred_tool_dirs)
    report.git = _find_exe("git", extra_tool_dirs, preferred_dirs=preferred_tool_dirs)

    for tool_name, exe_path, fix_zh, fix_en in (
        (
            "cmake",
            report.cmake,
            "请运行 `pip install cmake` 或安装官方 CMake 并加入 PATH。",
            "Run `pip install cmake` or install CMake and add it to PATH.",
        ),
        (
            "ninja",
            report.ninja,
            "请运行 `pip install ninja` 或将 ninja.exe 加入 PATH。",
            "Run `pip install ninja` or add ninja.exe to PATH.",
        ),
        (
            "git",
            report.git,
            "请安装 Git for Windows 并确保 git.exe 可用（补丁管道依赖 git am）。",
            "Install Git for Windows and ensure git.exe is available (patch pipeline uses git am).",
        ),
    ):
        ver = _probe_tool_version(exe_path)
        if exe_path:
            report.items.append(ToolStatus(
                name=tool_name,
                status="ok",
                path=exe_path,
                version=ver,
                detail_zh=f"已检测到 {tool_name}",
                detail_en=f"Detected {tool_name}",
            ))
        else:
            report.items.append(ToolStatus(
                name=tool_name,
                status="missing",
                detail_zh=f"未检测到 {tool_name}",
                detail_en=f"{tool_name} not found",
                fix_zh=fix_zh,
                fix_en=fix_en,
            ))

    # 3. VS BuildTools / vswhere & Windows SDK mt.exe + rc.exe
    report.vswhere, report.vcvars64 = _find_vs_build_tools()
    if report.vcvars64:
        report.items.append(ToolStatus(
            name="vs_buildtools",
            status="ok",
            path=report.vcvars64,
            detail_zh="已检测到 Visual Studio Build Tools / vcvars64.bat",
            detail_en="Detected Visual Studio Build Tools / vcvars64.bat",
        ))
    else:
        report.items.append(ToolStatus(
            name="vs_buildtools",
            status="warn" if os.name == "nt" else "missing",
            path=report.vswhere,
            detail_zh="未检测到 vcvars64.bat（MSVC 链接器/标准库环境可能缺失）",
            detail_en="vcvars64.bat not found (MSVC linker/CRT headers may be missing)",
            fix_zh="安装 Visual Studio 2022 Build Tools（勾选 C++ 桌面开发与 Windows SDK）。",
            fix_en="Install Visual Studio 2022 Build Tools with C++ Desktop workload and Windows SDK.",
        ))

    report.mt_exe, report.rc_exe = _find_windows_sdk_tools()
    if report.mt_exe and report.rc_exe:
        sdk_ver_match = re.search(r"(\d+\.\d+\.\d+\.\d+)", report.mt_exe)
        sdk_ver = sdk_ver_match.group(1) if sdk_ver_match else None
        report.items.append(ToolStatus(
            name="windows_sdk_mt_rc",
            status="ok",
            path=str(Path(report.mt_exe).parent),
            version=sdk_ver,
            detail_zh="已检测到 Windows SDK mt.exe 与 rc.exe（Ninja Release 清单链接必需）",
            detail_en="Detected Windows SDK mt.exe and rc.exe (required for Ninja Release .exe manifest linking)",
        ))
    else:
        missing_pair = []
        if not report.mt_exe:
            missing_pair.append("mt.exe")
        if not report.rc_exe:
            missing_pair.append("rc.exe")
        report.items.append(ToolStatus(
            name="windows_sdk_mt_rc",
            status="missing",
            path=report.mt_exe or report.rc_exe,
            detail_zh=(
                f"缺少 Windows SDK 工具: {', '.join(missing_pair)}。"
                "Ninja Release 构建在链接 .exe 时依赖 mt.exe 嵌入 manifest 清单，否则会链接失败。"
            ),
            detail_en=(
                f"Missing Windows SDK tool(s): {', '.join(missing_pair)}. "
                "mt.exe is required by Ninja Release builds to embed manifests during .exe linking."
            ),
            fix_zh="在 Visual Studio Installer 中安装 Windows 10/11 SDK，并确保 bin/<ver>/x64 下包含 mt.exe 与 rc.exe。",
            fix_en="Install Windows 10/11 SDK via Visual Studio Installer so bin/<ver>/x64 provides mt.exe and rc.exe.",
        ))

    has_rocm = bool((report.rocm_sdk_core and report.rocm_sdk_devel) or report.hip_path_fallback)
    report.ready = bool(
        has_rocm
        and report.clang
        and report.clangxx
        and report.cmake
        and report.ninja
        and report.git
        and report.mt_exe
        and report.rc_exe
    )
    return report


def build_clean_cmake_env(
    report: ToolchainReport,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a sanitized environment dict for CMake/Ninja invocations.

    - Unsets ROCM_PATH and HIP_PATH (case-insensitively) whenever Python ROCm SDK
      (`rocm_sdk_devel`) is active to avoid stale system-wide overrides.
    - Prepends mt.exe/rc.exe, clang++.exe, cmake, and ninja directories to PATH
      without duplicates.
    """
    env = dict(os.environ if base_env is None else base_env)

    if report.rocm_sdk_devel:
        stale_keys = [k for k in env if k.upper() in ("ROCM_PATH", "HIP_PATH")]
        for k in stale_keys:
            del env[k]

    # Locate existing PATH key case-insensitively on Windows
    path_key = "PATH"
    for k in env:
        if k.upper() == "PATH":
            path_key = k
            break

    prepend_dirs: list[str] = []
    for tool_path in (
        report.mt_exe,
        report.rc_exe,
        report.clangxx,
        report.clang,
        report.cmake,
        report.ninja,
        report.git,
    ):
        if not tool_path:
            continue
        parent = str(Path(tool_path).parent)
        prepend_dirs.append(parent)

    existing_parts = [p for p in env.get(path_key, "").split(os.pathsep) if p]
    merged: list[str] = []
    seen: set[str] = set()
    for part in [*prepend_dirs, *existing_parts]:
        norm = _norm_key(part)
        if norm in seen:
            continue
        seen.add(norm)
        merged.append(part)

    env[path_key] = os.pathsep.join(merged)
    return env
