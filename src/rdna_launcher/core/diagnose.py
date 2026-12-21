"""Structured bilingual failure diagnosis engine for RDNA-Boosts."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

Severity = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class DiagnosisItem:
    code: str
    severity: Severity
    title_zh: str
    title_en: str
    cause_zh: str
    cause_en: str
    fix_zh: str
    fix_en: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_LOG_RULES: tuple[tuple[str, re.Pattern[str], DiagnosisItem], ...] = (
    (
        "vram_oom",
        re.compile(
            r"(hipErrorOutOfMemory|out of memory|failed to allocate.*(?:buffer|vram|device)|ggml_backend_hip.*alloc.*fail)",
            re.IGNORECASE,
        ),
        DiagnosisItem(
            code="vram_oom",
            severity="error",
            title_zh="显存不足 (HIP OOM)",
            title_en="VRAM Out of Memory (HIP OOM)",
            cause_zh="模型权重、KV 缓存与计算缓冲合计超过了当前 GPU 可用专用显存。",
            cause_en="Model weights, KV cache, and compute buffers exceeded available dedicated VRAM.",
            fix_zh="启用动态 MoE 卸载（-cmoe + -lme auto 或指定整数 GiB 锁定宿主内存上限）、降低上下文长度 -c，或改用更低量化档位。",
            fix_en="Enable dynamic MoE offload (-cmoe + -lme auto|<GiB> to cap non-swappable pinned host RAM), reduce -c context size, or pick a smaller quant.",
        ),
    ),
    (
        "missing_blas_library",
        re.compile(
            r"(hipblaslt[/\\]library|rocblas[/\\]library|TensileLibrary.*not found|could not find.*tensile|comgr.*compile.*hang)",
            re.IGNORECASE,
        ),
        DiagnosisItem(
            code="missing_blas_library",
            severity="error",
            title_zh="缺少 hipblaslt/rocblas 内核库",
            title_en="Missing hipblaslt/rocblas kernel library",
            cause_zh="bin 目录缺少 hipblaslt/library/ 或 rocblas/library/，首次 GEMM 会触发 comgr JIT 现场编译并可能卡死。",
            cause_en="The bin directory is missing hipblaslt/library/ or rocblas/library/, which triggers slow or hanging comgr JIT compilation.",
            fix_zh="从 ROCm SDK 将对应架构的 hipblaslt/library/ 和 rocblas/library/ 完整复制到 llama-server.exe 同级目录。",
            fix_en="Copy hipblaslt/library/ and rocblas/library/ for your GPU arch next to llama-server.exe.",
        ),
    ),
    (
        "rocm_dll_mismatch",
        re.compile(
            r"(amdhip64_7\.dll|amd_comgr\.dll|rocm_kpack\.dll).*(mismatch|incompatible|entry point|failed to load|sha256)",
            re.IGNORECASE,
        ),
        DiagnosisItem(
            code="rocm_dll_mismatch",
            severity="error",
            title_zh="ROCm 核心 DLL 不匹配或损坏",
            title_en="ROCm core DLL mismatch or load failure",
            cause_zh="amdhip64_7.dll / amd_comgr.dll / rocm_kpack.dll 版本混杂或 SHA-256 与已验证运行时不一致。",
            cause_en="Core ROCm DLLs (amdhip64_7.dll / amd_comgr.dll / rocm_kpack.dll) are mismatched or failed SHA-256 validation.",
            fix_zh="切勿仅凭版本号判断，请通过 SHA-256 核对并成套复制同一 ROCm 构建的三个核心 DLL。",
            fix_en="Verify runtime DLLs by SHA-256 (not version string alone) and copy the matched trio together.",
        ),
    ),
    (
        "port_in_use",
        re.compile(
            r"(address already in use|port.*already in use|bind.*failed|WSAEADDRINUSE|10048)",
            re.IGNORECASE,
        ),
        DiagnosisItem(
            code="port_in_use",
            severity="error",
            title_zh="端口已被占用",
            title_en="Server port already in use",
            cause_zh="目标监听端口可能被残留的 llama-server.exe 或其他服务占用。",
            cause_en="The configured host:port is already bound by a stray llama-server.exe or another process.",
            fix_zh="运行 stop.bat 清理残留 llama-server.exe，或在设置中更换监听端口。",
            fix_en="Run stop.bat to terminate stray llama-server.exe processes, or change the server port.",
        ),
    ),
    (
        "incomplete_gguf_shards",
        re.compile(
            r"(split.*shard.*missing|incomplete.*gguf|failed to open split|gguf_init_from_file.*missing)",
            re.IGNORECASE,
        ),
        DiagnosisItem(
            code="incomplete_gguf_shards",
            severity="error",
            title_zh="GGUF 分片不完整",
            title_en="Incomplete GGUF multi-part shards",
            cause_zh="多卷模型 *-00001-of-0000N.gguf 缺少部分分片文件。",
            cause_en="A sharded GGUF model (*-00001-of-0000N.gguf) is missing one or more shard files.",
            fix_zh="检查模型目录并补齐缺失分片，确保 1..N 全部存在后再启动。",
            fix_en="Verify that all shard files 1..N are present in the model directory before launching.",
        ),
    ),
    (
        "build_missing_toolchain",
        re.compile(
            r"(mt\.exe.*not found|rc\.exe.*not found|CMAKE_HIP_COMPILER.*not found|ROCM_PATH.*not set|hipcc.*not found)",
            re.IGNORECASE,
        ),
        DiagnosisItem(
            code="build_missing_toolchain",
            severity="error",
            title_zh="缺少构建工具链 (mt.exe / rc.exe / ROCm SDK)",
            title_en="Missing build toolchain (mt.exe / rc.exe / ROCm SDK)",
            cause_zh="编译 RDNA-Boosts 时未找到 Windows SDK 工具（mt.exe / rc.exe）或 ROCm/HIP 编译器。",
            cause_en="Building RDNA-Boosts failed because Windows SDK tools (mt.exe / rc.exe) or the ROCm/HIP compiler were not found.",
            fix_zh="安装 Visual Studio C++ 构建工具（含 Windows 10/11 SDK）以及 ROCm/TheRock SDK，并在开发者环境配置 PATH。",
            fix_en="Install Visual Studio C++ Build Tools (with Windows SDK) and the ROCm/TheRock SDK, and ensure PATH is configured.",
        ),
    ),
)


def diagnose_logs(
    lines: list[str] | str,
    *,
    runtime_issues: dict[str, Any] | None = None,
    shared_vram_ratio: float | None = None,
    stray_pids: list[int] | None = None,
    incomplete_shards: list[str] | None = None,
) -> list[DiagnosisItem]:
    """Scan server/build logs and live runtime state for known RDNA-Boosts failure modes."""
    text = lines if isinstance(lines, str) else "\n".join(lines)
    items: list[DiagnosisItem] = []
    seen: set[str] = set()

    def _add(item: DiagnosisItem) -> None:
        if item.code not in seen:
            seen.add(item.code)
            items.append(item)

    for _key, pattern, item in _LOG_RULES:
        if text and pattern.search(text):
            _add(item)

    if shared_vram_ratio is not None and shared_vram_ratio >= 0.15:
        _add(
            DiagnosisItem(
                code="wddm_shared_thrashing",
                severity="warning",
                title_zh="WDDM 共享内存溢出抖动风险",
                title_en="WDDM Shared Memory thrashing detected",
                cause_zh=f"检测到 GPU 非本地共享内存 (Non Local Usage) 占比约 {shared_vram_ratio * 100:.0f}%，推理会经 PCIe 显著降速。",
                cause_en=f"WDDM shared memory (Non Local Usage) reached ~{shared_vram_ratio * 100:.0f}%, causing severe PCIe slowdown.",
                fix_zh="启用 -cmoe 与 -lme auto|<GiB> 控制非显存专家锁定宿主内存，避免驱动把活跃张量静默挤入系统共享内存。",
                fix_en="Enable -cmoe with -lme auto|<GiB> to bound pinned host RAM for off-VRAM experts and avoid WDDM shared memory spill.",
            )
        )

    if runtime_issues:
        missing_dirs = runtime_issues.get("missing_library_dirs") or []
        if missing_dirs:
            _add(
                DiagnosisItem(
                    code="missing_blas_library",
                    severity="error",
                    title_zh="缺少 hipblaslt/rocblas 内核库",
                    title_en="Missing hipblaslt/rocblas kernel library",
                    cause_zh=f"运行时目录缺少或为空：{', '.join(missing_dirs)}。",
                    cause_en=f"Runtime directory is missing or empty: {', '.join(missing_dirs)}.",
                    fix_zh="从匹配版本的 ROCm SDK 复制完整内核库子目录至 bin 目录，避免 comgr JIT 卡死。",
                    fix_en="Copy the matching kernel library directories from the ROCm SDK into bin/ to prevent comgr JIT hangs.",
                )
            )
        if runtime_issues.get("dll_sha_mismatch"):
            _add(
                DiagnosisItem(
                    code="rocm_dll_mismatch",
                    severity="error",
                    title_zh="ROCm 核心 DLL SHA-256 不一致",
                    title_en="ROCm core DLL SHA-256 mismatch",
                    cause_zh="检测到的 ROCm 核心 DLL 指纹与预期基线不匹配。",
                    cause_en="Detected ROCm core DLL SHA-256 fingerprint does not match the expected baseline.",
                    fix_zh="核对并重新成套复制 amdhip64_7.dll、amd_comgr.dll 与 rocm_kpack.dll。",
                    fix_en="Re-verify and copy amdhip64_7.dll, amd_comgr.dll, and rocm_kpack.dll as a matched set.",
                )
            )

    if stray_pids:
        pid_str = ", ".join(str(p) for p in stray_pids[:8])
        _add(
            DiagnosisItem(
                code="stray_server_running",
                severity="warning",
                title_zh="检测到残留 llama-server.exe 进程",
                title_en="Stray llama-server.exe process detected",
                cause_zh=f"后台已有未接管的 llama-server.exe 进程（PID: {pid_str}），可能占用端口或显存。",
                cause_en=f"Unmanaged llama-server.exe process(es) are running (PID: {pid_str}) and may hold VRAM or port.",
                fix_zh="点击停止/清理残留进程，或运行 stop.bat。",
                fix_en="Terminate stray processes or run stop.bat before launching a new instance.",
            )
        )

    if incomplete_shards:
        sample = ", ".join(incomplete_shards[:4])
        _add(
            DiagnosisItem(
                code="incomplete_gguf_shards",
                severity="error",
                title_zh="GGUF 分片不完整",
                title_en="Incomplete GGUF multi-part shards",
                cause_zh=f"以下模型缺少部分分片：{sample}。",
                cause_en=f"The following model(s) are missing shard files: {sample}.",
                fix_zh="检查磁盘并补齐全部 1..N 分片文件。",
                fix_en="Restore all missing shard files (1..N) in the model folder.",
            )
        )

    return items
