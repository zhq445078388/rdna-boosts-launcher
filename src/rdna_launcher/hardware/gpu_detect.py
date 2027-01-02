"""Zero-VRAM AMD GPU auto-detection and build target recommendation (pure stdlib).

Reuses the lightweight DXGI adapter enumeration from ``hardware.sensors`` on
Windows so target ``gfx`` architectures can be detected before ``llama-server``
is ever compiled. Never allocates VRAM or calls PDH counters.
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

AMD_VENDOR_ID = 0x1002

# Integrated (APU / iGPU) AMD architectures that share host memory.
_APU_ARCHS = frozenset({
    "gfx1150", "gfx1151", "gfx1152", "gfx1153",
    "gfx1035", "gfx1036", "gfx1037",
    "gfx1103",
})
_DELIVERY_VALIDATED_APU_ARCHS = ("gfx1151",)
_GENERIC_IGPU_NAME_RE = re.compile(r"\bamd\s+radeon(?:\s*\(tm\))?\s+graphics\b", re.IGNORECASE)
_GENERIC_IGPU_MAX_VRAM_BYTES = 2 * 1024 ** 3

# (pattern, gfx_arch, family_label) — ordered most-specific first.
_NAME_ARCH_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\br9700\b", re.IGNORECASE), "gfx1201", "RDNA 4"),
    (re.compile(r"\b9070\s*xt\b|\brx\s*9070\b|\b9070\b", re.IGNORECASE), "gfx1201", "RDNA 4"),
    (re.compile(r"\b9060\s*xt\b|\brx\s*9060\b|\b9060\b", re.IGNORECASE), "gfx1200", "RDNA 4"),
    (re.compile(r"\b7900\s*xtx\b|\b7900\s*xt\b|\b7900\s*gre\b|\bw7900\b|\bw7800\b", re.IGNORECASE), "gfx1100", "RDNA 3"),
    (re.compile(r"\b7800\s*xt\b|\b7700\s*xt\b|\bw7700\b", re.IGNORECASE), "gfx1101", "RDNA 3"),
    (re.compile(r"\b7600\s*xt\b|\b7600\b|\bw7600\b|\bw7500\b", re.IGNORECASE), "gfx1102", "RDNA 3"),
    (re.compile(r"\b8060s\b|\b8050s\b|strix\s*halo|ryzen\s*ai\s*max", re.IGNORECASE), "gfx1151", "RDNA 3.5"),
    (re.compile(r"\b890m\b|\b880m\b|strix\s*point", re.IGNORECASE), "gfx1150", "RDNA 3.5"),
    (re.compile(r"\b860m\b|\b840m\b|krackan", re.IGNORECASE), "gfx1152", "RDNA 3.5"),
    (re.compile(r"\b780m\b|\b760m\b|\b740m\b", re.IGNORECASE), "gfx1103", "RDNA 3"),
    (re.compile(r"\b680m\b|\b660m\b|rembrandt", re.IGNORECASE), "gfx1035", "RDNA 2"),
)

# PCI DeviceId fallback table for AMD (VendorId == 0x1002).
_DEVICE_ID_ARCH_MAP: dict[int, tuple[str, str]] = {
    # Navi 48 (RDNA 4) — gfx1201
    0x7550: ("gfx1201", "RDNA 4"),
    0x7551: ("gfx1201", "RDNA 4"),  # Verified live: Radeon AI PRO R9700
    0x7552: ("gfx1201", "RDNA 4"),
    # Navi 44 (RDNA 4) — gfx1200
    0x7590: ("gfx1200", "RDNA 4"),
    0x7591: ("gfx1200", "RDNA 4"),
    # Navi 31 (RDNA 3) — gfx1100
    0x7448: ("gfx1100", "RDNA 3"),
    0x7449: ("gfx1100", "RDNA 3"),
    0x744A: ("gfx1100", "RDNA 3"),
    0x744C: ("gfx1100", "RDNA 3"),
    0x745E: ("gfx1100", "RDNA 3"),
    # Navi 32 (RDNA 3) — gfx1101
    0x7470: ("gfx1101", "RDNA 3"),
    0x7479: ("gfx1101", "RDNA 3"),
    0x747E: ("gfx1101", "RDNA 3"),
    # Navi 33 (RDNA 3) — gfx1102
    0x7480: ("gfx1102", "RDNA 3"),
    0x7483: ("gfx1102", "RDNA 3"),
    0x7489: ("gfx1102", "RDNA 3"),
    # Strix Halo (RDNA 3.5) — gfx1151
    0x1586: ("gfx1151", "RDNA 3.5"),
    # Strix Point (RDNA 3.5) — gfx1150
    0x150E: ("gfx1150", "RDNA 3.5"),
    0x150F: ("gfx1150", "RDNA 3.5"),
    # Krackan (RDNA 3.5) — gfx1152
    0x1114: ("gfx1152", "RDNA 3.5"),
    # Phoenix / Hawk Point (RDNA 3) — gfx1103
    0x15BF: ("gfx1103", "RDNA 3"),
    0x15C8: ("gfx1103", "RDNA 3"),
    # Raphael / Granite Ridge (RDNA 2) — gfx1036
    0x164E: ("gfx1036", "RDNA 2"),
    # Rembrandt (RDNA 2) — gfx1035
    0x1681: ("gfx1035", "RDNA 2"),
    0x164D: ("gfx1035", "RDNA 2"),
}


@dataclass(frozen=True)
class DetectedAmdGpu:
    index: int
    name: str
    vendor_id: int
    device_id: int
    subsys_id: int
    vram_bytes: int
    gfx_arch: str | None = None
    family: str = ""
    luid: str = ""
    is_uma: bool = False

    @property
    def vram_gib(self) -> float:
        return self.vram_bytes / (1024.0 ** 3)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["vram_gib"] = round(self.vram_gib, 1)
        return d


@dataclass(frozen=True)
class ArchRecommendation:
    detected_gpus: list[DetectedAmdGpu] = field(default_factory=list)
    recommended_arches: list[str] = field(default_factory=lambda: ["gfx1201"])
    recommended_shape: Literal["shape_a", "shape_b"] = "shape_a"
    is_mixed_arch: bool = False
    reason_zh: str = ""
    reason_en: str = ""
    unmapped_gpus: list[DetectedAmdGpu] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected_gpus": [g.to_dict() for g in self.detected_gpus],
            "recommended_arches": list(self.recommended_arches),
            "recommended_shape": self.recommended_shape,
            "is_mixed_arch": self.is_mixed_arch,
            "reason_zh": self.reason_zh,
            "reason_en": self.reason_en,
            "unmapped_gpus": [g.to_dict() for g in self.unmapped_gpus],
        }


def infer_gfx_arch(device_id: int, description: str) -> tuple[str | None, str]:
    """Infer ROCm ``gfx`` architecture & family from GPU description and PCI DeviceId."""
    desc = str(description or "").strip()
    for pat, arch, family in _NAME_ARCH_PATTERNS:
        if pat.search(desc):
            return arch, family
    mapped = _DEVICE_ID_ARCH_MAP.get(int(device_id) & 0xFFFF)
    if mapped is not None:
        return mapped
    return None, ""


def is_uma_gpu(gfx_arch: str | None, description: str = "", vram_bytes: int = 0) -> bool:
    """Return True for integrated/APU AMD GPUs sharing host memory."""
    arch = str(gfx_arch or "").strip().lower()
    if arch:
        return any(arch.startswith(a) for a in _APU_ARCHS)
    desc = str(description or "").strip()
    if desc and _GENERIC_IGPU_NAME_RE.search(desc) and 0 <= int(vram_bytes or 0) <= _GENERIC_IGPU_MAX_VRAM_BYTES:
        return True
    return False


def _is_gpu_uma(gpu: DetectedAmdGpu) -> bool:
    return bool(gpu.is_uma or is_uma_gpu(gpu.gfx_arch, gpu.name, gpu.vram_bytes))


def _is_unserved_apu(gpu: DetectedAmdGpu) -> bool:
    if not _is_gpu_uma(gpu):
        return False
    arch = str(gpu.gfx_arch or "").strip().lower()
    if not arch:
        return True
    return not any(arch.startswith(a) for a in _DELIVERY_VALIDATED_APU_ARCHS)


def _short_gpu_label(name: str) -> str:
    text = str(name or "").strip()
    for prefix in ("AMD ", "Radeon "):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text.strip() or str(name or "AMD GPU")


def format_gpu_list_summary(gpus: list[DetectedAmdGpu]) -> str:
    """Compact human-readable GPU summary, e.g. '2× Radeon AI PRO R9700 (31.7 GiB, gfx1201)'."""
    if not gpus:
        return ""
    grouped: dict[tuple[str, str, int], int] = {}
    order: list[tuple[str, str, int]] = []
    for g in gpus:
        key = (g.name.strip() or "AMD GPU", g.gfx_arch or "?", round(g.vram_gib))
        if key not in grouped:
            grouped[key] = 0
            order.append(key)
        grouped[key] += 1
    parts: list[str] = []
    for name, arch, vram_int in order:
        cnt = grouped[(name, arch, vram_int)]
        prefix = f"{cnt}× " if cnt > 1 else ""
        vram_txt = f"{vram_int} GiB" if vram_int > 0 else "?"
        parts.append(f"{prefix}{name} ({vram_txt}, {arch})")
    return " + ".join(parts)


def detect_amd_gpus() -> list[DetectedAmdGpu]:
    """Enumerate local AMD GPUs via zero-VRAM DXGI ``IDXGIAdapter::GetDesc`` on Windows.

    Returns an empty list on non-Windows platforms or if DXGI is unavailable.
    Never allocates VRAM, never starts ROCm/HIP, and never queries PDH counters.
    """
    if os.name != "nt":
        return []
    try:
        from .sensors import _enumerate_dxgi_discrete

        raw_adapters = _enumerate_dxgi_discrete()
    except Exception:
        return []

    out: list[DetectedAmdGpu] = []
    amd_idx = 0
    for ad in raw_adapters:
        vendor_id = int(ad.get("vendor_id") or 0)
        if vendor_id != AMD_VENDOR_ID:
            continue
        name = str(ad.get("name") or "").strip()
        if "microsoft basic" in name.lower():
            continue
        device_id = int(ad.get("device_id") or 0)
        subsys_id = int(ad.get("subsys_id") or 0)
        vram_bytes = int(ad.get("dedicated_bytes") or 0)
        luid = str(ad.get("luid") or "")
        gfx, family = infer_gfx_arch(device_id, name)
        uma = is_uma_gpu(gfx, name, vram_bytes)
        out.append(
            DetectedAmdGpu(
                index=amd_idx,
                name=name or f"AMD GPU 0x{device_id:04X}",
                vendor_id=vendor_id,
                device_id=device_id,
                subsys_id=subsys_id,
                vram_bytes=vram_bytes,
                gfx_arch=gfx,
                family=family,
                luid=luid,
                is_uma=uma,
            )
        )
        amd_idx += 1
    return out


def recommend_build_targets(
    gpus: list[DetectedAmdGpu],
    platform: str = sys.platform,
) -> ArchRecommendation:
    """Recommend target ``gfx`` architectures and build shape with plain-language reasons."""
    has_discrete = any(not _is_gpu_uma(g) for g in gpus)
    target_gpus = [g for g in gpus if not (has_discrete and _is_unserved_apu(g))]
    arches: list[str] = []
    unmapped: list[DetectedAmdGpu] = []
    seen: set[str] = set()
    for g in target_gpus:
        if g.gfx_arch:
            if g.gfx_arch not in seen:
                seen.add(g.gfx_arch)
                arches.append(g.gfx_arch)
        else:
            unmapped.append(g)

    if not arches:
        if unmapped:
            names = ", ".join(g.name for g in unmapped)
            reason_zh = (
                f"检测到 AMD 显卡（{names}），但暂未自动匹配到已知 gfx 架构；"
                "已默认选中 gfx1201（Shape A），请根据实际显卡型号手动勾选目标架构。"
            )
            reason_en = (
                f"Detected AMD GPU(s) ({names}), but could not auto-map to a known gfx arch. "
                "Defaulted to gfx1201 (Shape A) — please select your target arch manually."
            )
        else:
            reason_zh = (
                "未通过 DXGI 检测到本机 AMD 独立/集成显卡；已默认选中 gfx1201（Shape A），"
                "请手动勾选目标架构。"
            )
            reason_en = (
                "No AMD GPU detected via DXGI. Defaulted to gfx1201 (Shape A) — "
                "please pick your target gfx architecture manually."
            )
        return ArchRecommendation(
            detected_gpus=list(gpus),
            recommended_arches=["gfx1201"],
            recommended_shape="shape_a",
            is_mixed_arch=False,
            reason_zh=reason_zh,
            reason_en=reason_en,
            unmapped_gpus=unmapped,
        )

    gpu_summary = format_gpu_list_summary(gpus)
    arch_list = ";".join(arches)
    is_win = str(platform or "").lower().startswith("win")
    unmapped_note_zh = (
        f"（另有 {len(unmapped)} 张未识别显卡：{', '.join(g.name for g in unmapped)}）"
        if unmapped
        else ""
    )
    unmapped_note_en = (
        f" ({len(unmapped)} unmapped GPU(s): {', '.join(g.name for g in unmapped)})"
        if unmapped
        else ""
    )

    if len(arches) == 1:
        arch = arches[0]
        return ArchRecommendation(
            detected_gpus=list(gpus),
            recommended_arches=arches,
            recommended_shape="shape_a",
            is_mixed_arch=False,
            reason_zh=(
                f"已识别本机显卡：{gpu_summary}{unmapped_note_zh}。"
                f"所有已识别显卡均为同一架构 {arch}，推荐 Shape A 单架构构建"
                "（编译最快，设备端代码约 350 MB，完整支持多卡并行）。"
            ),
            reason_en=(
                f"Detected {gpu_summary}{unmapped_note_en}. "
                f"All mapped GPUs share {arch}, so Shape A single-arch build is recommended "
                "(fastest build, ~350 MB device code, full multi-GPU support)."
            ),
            unmapped_gpus=unmapped,
        )

    if is_win and 2 <= len(arches) <= 3:
        approx_mb_hi = round(len(arches) * 0.35, 2)
        return ArchRecommendation(
            detected_gpus=list(gpus),
            recommended_arches=arches,
            recommended_shape="shape_a",
            is_mixed_arch=True,
            reason_zh=(
                f"已识别混合架构显卡：{gpu_summary}{unmapped_note_zh}。"
                f"在 Windows 下 2–3 个架构推荐 Shape A 合并单库（-DAMDGPU_TARGETS=\"{arch_list}\"）："
                f"设备端代码约 700 MB–{approx_mb_hi:.2f} GiB，安全低于 4–5 架构约 2 GiB 的 TLS 链接上限，"
                "且可避开 Windows 下游/上游 CXX_IS_HIPCC 跳过 ggml-multi-ar.dll 的限制，使混合卡 -sm layer 与 -sm tensor 开箱即用。"
            ),
            reason_en=(
                f"Detected mixed-arch GPUs: {gpu_summary}{unmapped_note_en}. "
                f"On Windows, 2–3 arches are best built as Shape A combined single library (-DAMDGPU_TARGETS=\"{arch_list}\"): "
                f"device code is ~700 MB–{approx_mb_hi:.2f} GiB (safely under the ~2 GiB TLS link ceiling at 4–5 arches) "
                "and avoids the Windows CXX_IS_HIPCC ggml-multi-ar.dll skip so mixed-arch -sm layer and -sm tensor both work out of the box."
            ),
            unmapped_gpus=unmapped,
        )

    return ArchRecommendation(
        detected_gpus=list(gpus),
        recommended_arches=arches,
        recommended_shape="shape_b",
        is_mixed_arch=True,
        reason_zh=(
            f"已识别 {len(arches)} 种架构：{gpu_summary}{unmapped_note_zh}。"
            + (
                "达到 4 个及以上架构时，推荐 Shape B 分架构库以避开约 2 GiB 的 TLS 链接上限"
                "（注意：Windows 下若上游跳过 ggml-multi-ar.dll，请留意跨架构回退提示）。"
                if is_win
                else "非 Windows 多架构环境推荐 Shape B 分架构库以控制单库体积与链接上限。"
            )
        ),
        reason_en=(
            f"Detected {len(arches)} architectures: {gpu_summary}{unmapped_note_en}. "
            + (
                "With 4+ arches, Shape B split per-arch libraries is recommended to avoid the ~2 GiB TLS link ceiling "
                "(note: on Windows, watch for ggml-multi-ar.dll fallback if upstream skips it)."
                if is_win
                else "On non-Windows multi-arch systems, Shape B split per-arch libraries is recommended to avoid link-size ceilings."
            )
        ),
        unmapped_gpus=unmapped,
    )


__all__ = [
    "AMD_VENDOR_ID",
    "ArchRecommendation",
    "DetectedAmdGpu",
    "detect_amd_gpus",
    "format_gpu_list_summary",
    "infer_gfx_arch",
    "is_uma_gpu",
    "recommend_build_targets",
]
