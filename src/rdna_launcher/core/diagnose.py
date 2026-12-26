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
            fix_zh="启用动态 MoE 卸载（-cmoe + -lme auto 或指定整数 GiB 锁定宿主内存上限）、降低上下文长度 -c 或改用更低量化档位；在 WDDM 内存压力/流水线 OOM 排查时，可关注 GGML_SCHED_PIPE_WDDM_CAP（默认 =1 启用上限，=0 可作为 A/B 测试开关关闭）。",
            fix_en="Enable dynamic MoE offload (-cmoe + -lme auto|<GiB> to cap non-swappable pinned host RAM), reduce -c context size, or pick a smaller quant; for WDDM pipeline pressure A/B checks see GGML_SCHED_PIPE_WDDM_CAP (=1 default cap, =0 kill-switch).",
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

_WDDM_PIPE_INFO_RE = re.compile(r"pipeline\s+staging\s+depth\s+capped", re.IGNORECASE)
_WDDM_PIPE_CAP_RE = re.compile(
    r"(?:"
    r"GGML_SCHED_PIPE_WDDM_CAP.*(?:fail|error|oom|abort|timeout|cannot|pressure)"
    r"|(?:fail|error|oom|abort|timeout|cannot|pressure).*GGML_SCHED_PIPE_WDDM_CAP"
    r"|wddm.*memory\s+pressure"
    r"|wddm.*(?:pipe|pipeline|slab).*(?:fail|error|oom|abort|timeout|cannot|pressure)"
    r"|slab.*(?:pipeline|pipe).*(?:fail|error|oom|abort|timeout|cannot)"
    r"|pipe.*wddm.*cap.*(?:fail|error|oom|abort|timeout|cannot|pressure)"
    r")",
    re.IGNORECASE,
)

# Only refusal / fallback wording counts. The normal upstream INFO line
# ("moe_cache_init: MoE expert cache enabled on device 0: budget=auto MiB/device, ...")
# must not match, so a bare "budget" / "minimum" mention is not enough on its own.
_MOE_CACHE_WARN_RE = re.compile(
    r"(?:"
    r"MOE_EXPERT_CACHE_MIB(?:_TOTAL)?\s*=.*(?:too small|below\s+(?:the\s+)?64\s*MiB/device)"
    r"|moe[-_\s]*(?:expert[-_\s]*)?cache.*(?:too small|below\s+(?:the\s+)?(?:minimum|64\s*MiB)|no[-_\s]?slab)"
    r"|plain\s+\(?no[-_\s]?slab\)?\s+(?:fallback|path)"
    r"|no[-_\s]?slab\s+(?:fallback|path)"
    r")",
    re.IGNORECASE,
)
_MOE_CACHE_FLAG_RE = re.compile(r"--moe-cache-mib(?:\s*[:=]\s*|\s+)(-?\d+)", re.IGNORECASE)
_LOAD_MODE_TEXT_RE = re.compile(
    r"(?:^|[\s,(])(?:--load-mode|-lm)(?:\s*[:=]\s*|\s+)([a-z0-9_-]+)\b",
    re.IGNORECASE,
)
_LAZY_SIZE_FLAG_RE = re.compile(
    r"(?:^|[\s,(])--lazy-size(?:\s*[:=]\s*|\s+)([^\s,;]+)",
    re.IGNORECASE,
)
_LEADING_NUM_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)")


def _is_positive_size(raw: str) -> bool:
    m = _LEADING_NUM_RE.match(str(raw or ""))
    if not m:
        return False
    try:
        return float(m.group(1)) > 0.0
    except ValueError:
        return False


def _extract_flag_values(argv: list[str] | tuple[str, ...], *flags: str) -> list[str]:
    vals: list[str] = []
    low_flags = tuple(f.lower() for f in flags)
    prefixes = tuple(f"{f}=" for f in low_flags)
    i = 0
    n = len(argv)
    while i < n:
        tok = str(argv[i]).strip()
        low = tok.lower()
        if low in low_flags:
            if i + 1 < n:
                vals.append(str(argv[i + 1]).strip())
                i += 2
                continue
        else:
            for prefix in prefixes:
                if low.startswith(prefix):
                    vals.append(tok[len(prefix):].strip())
                    break
        i += 1
    return vals


def _make_wddm_pipe_cap_item() -> DiagnosisItem:
    return DiagnosisItem(
        code="wddm_pipe_cap",
        severity="warning",
        title_zh="WDDM 流水线上限与内存压力 (GGML_SCHED_PIPE_WDDM_CAP)",
        title_en="WDDM pipeline cap / memory pressure (GGML_SCHED_PIPE_WDDM_CAP)",
        cause_zh="上游 r632+ (#637) 在 WDDM 下默认启用 GGML_SCHED_PIPE_WDDM_CAP=1 限制调度/Slab 流水线显存压力；若出现 WDDM 内存压力或 Slab 流水线错误，可能与该上限或显存余量不足有关。",
        cause_en="Upstream r632+ (#637) enables GGML_SCHED_PIPE_WDDM_CAP=1 by default on WDDM to cap scheduler/slab pipeline memory pressure; WDDM memory pressure or slab pipeline errors may relate to this cap or tight VRAM headroom.",
        fix_zh="保持默认 GGML_SCHED_PIPE_WDDM_CAP=1 可减轻 WDDM 显存压力；如需 A/B 对比测试，可在 extra_env 中临时设置 GGML_SCHED_PIPE_WDDM_CAP=0 关闭该上限。",
        fix_en="Keep the default GGML_SCHED_PIPE_WDDM_CAP=1 cap under WDDM memory pressure, or set GGML_SCHED_PIPE_WDDM_CAP=0 via extra_env as a kill-switch for A/B testing.",
    )


def _make_dio_unbounded_ple_item() -> DiagnosisItem:
    return DiagnosisItem(
        code="dio_unbounded_ple",
        severity="warning",
        title_zh="Direct I/O (--load-mode dio) 未设置正数 --lazy-size 上限",
        title_en="Direct I/O (--load-mode dio) without positive --lazy-size",
        cause_zh="在 r639 之前的构建中，--load-mode dio 搭配无界统一 PLE 管理器会导致严重的 PP/TG 性能回退（-45% PP / -25% TG）。",
        cause_en="Pre-r639 builds suffer severe PP/TG regression (-45% PP / -25% TG) when --load-mode dio runs with an unbounded unified PLE manager.",
        fix_zh="建议升级至上游 r639+ 构建（#650 已修复），或显式传递正数 --lazy-size N（如 --lazy-size 16）限制 PLE 缓存上限。",
        fix_en="Upgrade to upstream r639+ (#650) or explicitly pass a positive --lazy-size N to bound the unified PLE manager.",
    )


def _make_moe_cache_mib_item() -> DiagnosisItem:
    return DiagnosisItem(
        code="moe_cache_mib_small_budget",
        severity="warning",
        title_zh="MoE 缓存预算过小或触发无 Slab 回退 (--moe-cache-mib)",
        title_en="MoE cache budget below 64 MiB/device or plain no-slab fallback (--moe-cache-mib)",
        cause_zh="上游 r634+ (#640) 将 --moe-cache-mib 视为跨宿主专家设备的总预算（MOE_EXPERT_CACHE_MIB_TOTAL），并要求每卡分额至少 64 MiB/device（0 表示关闭缓存），否则将直接中止而非截断；极小显式份额在 Slab 无法承载时会回退至无 Slab 普通路径（plain no-slab fallback）。",
        cause_en="Upstream r634+ (#640) treats --moe-cache-mib as a TOTAL across host-expert devices (MOE_EXPERT_CACHE_MIB_TOTAL) requiring >= 64 MiB/device (0 disables cache), aborting below the minimum; explicit small shares fall back to the plain (no-slab) path if slab cannot host them.",
        fix_zh="请将 --moe-cache-mib 设为至少 64 × GPU 数（单位 MiB 总量，或设为 0 显式关闭缓存）；若希望稳定使用 Slab 池化分配，建议每卡 >= 2048 MiB 或留空自动预算。",
        fix_en="Set --moe-cache-mib to at least 64 * n_devices MiB total (or 0 to disable cache); for slab allocation, use >= 2048 MiB/device or leave unset for automatic sizing.",
    )


def diagnose_logs(
    lines: list[str] | str,
    *,
    runtime_issues: dict[str, Any] | None = None,
    shared_vram_ratio: float | None = None,
    stray_pids: list[int] | None = None,
    incomplete_shards: list[str] | None = None,
    launch_argv: list[str] | tuple[str, ...] | None = None,
) -> list[DiagnosisItem]:
    """Scan server/build logs, launch argv, and live runtime state for known RDNA-Boosts failure modes."""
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

    # Upstream #637 / r632+: WDDM pipeline cap / memory pressure (exclude normal INFO cap lines)
    if text:
        for line in text.splitlines():
            if _WDDM_PIPE_INFO_RE.search(line):
                continue
            if _WDDM_PIPE_CAP_RE.search(line):
                _add(_make_wddm_pipe_cap_item())
                break

    # Upstream #650 / r639: --load-mode/-lm dio without a positive --lazy-size (last-wins)
    dio_detected = False
    has_positive_lazy = False
    argv_had_load_mode = False
    if launch_argv:
        load_modes = [v.lower() for v in _extract_flag_values(launch_argv, "--load-mode", "-lm")]
        if load_modes:
            argv_had_load_mode = True
            if load_modes[-1] == "dio":
                dio_detected = True
                lazy_vals = _extract_flag_values(launch_argv, "--lazy-size")
                has_positive_lazy = bool(lazy_vals) and _is_positive_size(lazy_vals[-1])
    if not argv_had_load_mode and text:
        mode_matches = list(_LOAD_MODE_TEXT_RE.finditer(text))
        if mode_matches and mode_matches[-1].group(1).lower() == "dio":
            dio_detected = True
            lazy_matches = list(_LAZY_SIZE_FLAG_RE.finditer(text))
            has_positive_lazy = bool(lazy_matches) and _is_positive_size(lazy_matches[-1].group(1))
    if dio_detected and not has_positive_lazy:
        _add(_make_dio_unbounded_ple_item())

    # Upstream #640 / r634: --moe-cache-mib < 64 MiB (0 = intentional disable) or refusal/no-slab logs
    moe_cache_issue = False
    if launch_argv:
        mcm_vals = _extract_flag_values(launch_argv, "--moe-cache-mib")
        if mcm_vals:
            raw_v = mcm_vals[-1]
            try:
                v_int = int(raw_v)
                if v_int != 0 and v_int < 64:
                    moe_cache_issue = True
            except ValueError:
                moe_cache_issue = True
    if not moe_cache_issue and text:
        if _MOE_CACHE_WARN_RE.search(text):
            moe_cache_issue = True
        else:
            flag_matches = list(_MOE_CACHE_FLAG_RE.finditer(text))
            if flag_matches:
                try:
                    v_int = int(flag_matches[-1].group(1))
                    if v_int != 0 and v_int < 64:
                        moe_cache_issue = True
                except ValueError:
                    pass
    if moe_cache_issue:
        _add(_make_moe_cache_mib_item())

    if shared_vram_ratio is not None and shared_vram_ratio >= 0.15:
        _add(
            DiagnosisItem(
                code="wddm_shared_thrashing",
                severity="warning",
                title_zh="WDDM 共享内存溢出抖动风险",
                title_en="WDDM Shared Memory thrashing detected",
                cause_zh=f"检测到 GPU 非本地共享内存 (Non Local Usage) 占比约 {shared_vram_ratio * 100:.0f}%，推理会经 PCIe 显著降速。",
                cause_en=f"WDDM shared memory (Non Local Usage) reached ~{shared_vram_ratio * 100:.0f}%, causing severe PCIe slowdown.",
                fix_zh="启用 -cmoe 与 -lme auto|<GiB> 控制非显存专家锁定宿主内存，避免驱动把活跃张量静默挤入系统共享内存；另可结合 GGML_SCHED_PIPE_WDDM_CAP（默认 =1 上限，=0 可用于 A/B 对比测试）排查 WDDM 流水线压力。",
                fix_en="Enable -cmoe with -lme auto|<GiB> to bound pinned host RAM for off-VRAM experts and avoid WDDM shared memory spill; see GGML_SCHED_PIPE_WDDM_CAP (=1 default cap, =0 kill-switch for A/B testing).",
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
