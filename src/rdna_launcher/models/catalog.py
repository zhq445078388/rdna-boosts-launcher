"""Pure-stdlib curated GGUF model catalog and live Hugging Face repo resolver."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Literal

from ..builder.patches import _redact_credentials

DEFAULT_HF_MIRROR = "https://huggingface.co"
HF_MIRROR_CN = "https://hf-mirror.com"
ALLOWED_MIRRORS: tuple[str, ...] = (DEFAULT_HF_MIRROR, HF_MIRROR_CN)
_MAX_HF_TREE_BYTES = 16 * 1024 * 1024  # 16 MiB cap on HF tree API response

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_QUANT_TOKEN_RE = re.compile(
    r"(?:^|[-_.])(INT4-Q[2-8]_[A-Z0-9]+|UD-IQ[1-4]_[A-Z0-9]+|UD-Q[2-8]_[A-Z0-9_]+|IQ[1-4]_[A-Z0-9]+|Q[2-8]_K_[SML]|Q[2-8]_[01]|Q[2-8]_K|BF16|F16|F32)(?:$|[-_.])",
    re.IGNORECASE,
)
_LORA_RE = re.compile(r"(?:^|[-_.])lora(?:[-_.]|$)", re.IGNORECASE)


@dataclass(frozen=True)
class CatalogFile:
    remote_path: str
    filename: str
    size_bytes: int = 0


@dataclass(frozen=True)
class QuantVariant:
    quant: str
    label: str
    files: list[CatalogFile]
    total_bytes: int
    recommended: bool = False


@dataclass(frozen=True)
class AttachmentItem:
    kind: Literal["mtp", "dflash2", "mmproj"]
    label: str
    file: CatalogFile


@dataclass(frozen=True)
class ModelEdition:
    id: str
    edition_kind: Literal["official", "uncensored"]
    label_zh: str
    label_en: str
    repo_id: str
    subdir_name: str
    summary_zh: str
    summary_en: str
    quants: list[QuantVariant] = field(default_factory=list)
    attachments: list[AttachmentItem] = field(default_factory=list)

    def default_quant(self) -> QuantVariant | None:
        for q in self.quants:
            if q.recommended:
                return q
        return self.quants[0] if self.quants else None

    def mtp_attachments(self) -> list[AttachmentItem]:
        """Return all standalone MTP draft head attachments for this edition."""
        return [a for a in self.attachments if a.kind == "mtp"]

    def dflash2_attachments(self) -> list[AttachmentItem]:
        """Return all standalone DFlash2 speculative drafter attachments for this edition."""
        return [a for a in self.attachments if a.kind == "dflash2"]

    def mmproj_attachments(self) -> list[AttachmentItem]:
        """Return all vision projector (mmproj) attachments for this edition."""
        return [a for a in self.attachments if a.kind == "mmproj"]

    def default_mtp(self) -> AttachmentItem | None:
        """Return the recommended MTP attachment (prefers Q8_0 when multiple exist)."""
        mtps = self.mtp_attachments()
        if not mtps:
            return None
        for att in mtps:
            if "q8_0" in att.file.filename.lower() or "q8_0" in att.label.lower():
                return att
        return mtps[0]

    def default_dflash2(self) -> AttachmentItem | None:
        """Return the recommended DFlash2 drafter (prefers Q4_0 when multiple exist to keep dense 30B headroom)."""
        dfs = self.dflash2_attachments()
        if not dfs:
            return None
        for att in dfs:
            low = f"{att.file.filename} {att.label}".lower()
            if "q4_0" in low:
                return att
        return dfs[0]

    def default_mmproj(self) -> AttachmentItem | None:
        """Return the recommended vision projector (mmproj) attachment."""
        mms = self.mmproj_attachments()
        return mms[0] if mms else None

    def bundled_attachments(
        self,
        *,
        mtp_filename: str | None = None,
        dflash2_filename: str | None = None,
        mmproj_filename: str | None = None,
    ) -> list[AttachmentItem]:
        """Always return mandatory mmproj + MTP/DFlash2 attachments (never skips available ones)."""
        out: list[AttachmentItem] = []
        mtps = self.mtp_attachments()
        if mtps:
            chosen_mtp = None
            if mtp_filename:
                chosen_mtp = next((a for a in mtps if a.file.filename == mtp_filename), None)
            out.append(chosen_mtp or self.default_mtp() or mtps[0])
        dfs = self.dflash2_attachments()
        if dfs:
            chosen_df = None
            if dflash2_filename:
                chosen_df = next((a for a in dfs if a.file.filename == dflash2_filename), None)
            out.append(chosen_df or self.default_dflash2() or dfs[0])
        mms = self.mmproj_attachments()
        if mms:
            chosen_mm = None
            if mmproj_filename:
                chosen_mm = next((a for a in mms if a.file.filename == mmproj_filename), None)
            out.append(chosen_mm or self.default_mmproj() or mms[0])
        return out


@dataclass(frozen=True)
class ModelFamily:
    id: str
    name: str
    arch_hint: str
    params_hint: str
    is_moe: bool
    summary_zh: str
    summary_en: str
    editions: list[ModelEdition] = field(default_factory=list)

    def editions_of_kind(self, kind: Literal["official", "uncensored"]) -> list[ModelEdition]:
        return [ed for ed in self.editions if ed.edition_kind == kind]


def _make_single_quant(
    quant: str,
    remote_path: str,
    size_bytes: int,
    *,
    label: str = "",
    recommended: bool = False,
) -> QuantVariant:
    filename = remote_path.rsplit("/", 1)[-1]
    return QuantVariant(
        quant=quant,
        label=label or quant,
        files=[CatalogFile(remote_path=remote_path, filename=filename, size_bytes=size_bytes)],
        total_bytes=size_bytes,
        recommended=recommended,
    )


def _make_multi_quant(
    quant: str,
    parts: list[tuple[str, int]],
    *,
    label: str = "",
    recommended: bool = False,
) -> QuantVariant:
    files = [
        CatalogFile(remote_path=rp, filename=rp.rsplit("/", 1)[-1], size_bytes=sz)
        for rp, sz in parts
    ]
    total = sum(sz for _, sz in parts)
    return QuantVariant(
        quant=quant,
        label=label or f"{quant} ({len(files)}-part)",
        files=files,
        total_bytes=total,
        recommended=recommended,
    )


def _make_attach(
    kind: Literal["mtp", "dflash2", "mmproj"],
    label: str,
    remote_path: str,
    size_bytes: int,
) -> AttachmentItem:
    return AttachmentItem(
        kind=kind,
        label=label,
        file=CatalogFile(remote_path=remote_path, filename=remote_path.rsplit("/", 1)[-1], size_bytes=size_bytes),
    )


CURATED_CATALOG: tuple[ModelFamily, ...] = (
    ModelFamily(
        id="qwen4-35b-a3b",
        name="Qwen4-35B-A3B",
        arch_hint="qwen4exp",
        params_hint="MoE 35B / 3B active · 40L / 256E",
        is_moe=True,
        summary_zh="高吞吐轻量 MoE 旗舰，3B 激活参数，适合单卡/双卡 RDNA 4 高速推理。",
        summary_en="Fast lightweight MoE (35B total / 3B active), ideal for single or dual RDNA 4 GPUs.",
        editions=[
            ModelEdition(
                id="qwen4-35b-a3b-official",
                edition_kind="official",
                label_zh="官方版 (ggml-org)",
                label_en="Official (ggml-org)",
                repo_id="ggml-org/Qwen4-35B-A3B-GGUF",
                subdir_name="Qwen4-35B-A3B-Official",
                summary_zh="ggml-org 官方发布的 3 分片 Q4_K_M 量化与 Q8_0 MTP / mmproj 附件。",
                summary_en="Official ggml-org 3-part Q4_K_M GGUF with Q8_0 MTP and mmproj attachments.",
                quants=[
                    _make_multi_quant(
                        "Q4_K_M",
                        [
                            ("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_948_032),
                            ("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", 27_989_660_224),
                            ("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf", 4_897_230_240),
                        ],
                        label="Q4_K_M (3 shards)",
                        recommended=True,
                    ),
                ],
                attachments=[
                    _make_attach("mtp", "MTP Q8_0 (2.0 GiB)", "mtp-Qwen4-35B-A3B-Q8_0.gguf", 2_006_806_176),
                    _make_attach("mmproj", "mmproj Q8_0 (0.6 GiB)", "mmproj-Qwen4-35B-A3B-Q8_0.gguf", 614_194_208),
                ],
            ),
            ModelEdition(
                id="qwen4-35b-a3b-heretic",
                edition_kind="uncensored",
                label_zh="去审核版 Heretic (synthetic0x)",
                label_en="Uncensored / Heretic (synthetic0x)",
                repo_id="synthetic0x/Qwen4-35B-A3B-Heretic-GGUF",
                subdir_name="Qwen4-35B-A3B-Heretic",
                summary_zh="社区 Heretic 去审核微调版，单文件多档量化，附带 Q8_0/Q4_K_M MTP 与 BF16 视觉头。",
                summary_en="Community Heretic uncensored edition with single-file quants, MTP, and BF16 mmproj.",
                quants=[
                    _make_single_quant("Q4_K_M", "Qwen4-35B-A3B-Heretic-Q4_K_M.gguf", 36_007_915_232, recommended=True),
                    _make_single_quant("Q5_K_M", "Qwen4-35B-A3B-Heretic-Q5_K_M.gguf", 39_557_738_208),
                    _make_single_quant("IQ4_XS", "Qwen4-35B-A3B-Heretic-IQ4_XS.gguf", 33_578_446_560),
                    _make_single_quant("Q3_K_M", "Qwen4-35B-A3B-Heretic-Q3_K_M.gguf", 29_048_843_904),
                ],
                attachments=[
                    _make_attach("mtp", "MTP Q8_0 (1.9 GiB)", "mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf", 2_006_806_080),
                    _make_attach("mtp", "MTP Q4_K_M (1.2 GiB)", "mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf", 1_271_279_424),
                    _make_attach("mmproj", "mmproj BF16 (0.8 GiB)", "mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf", 902_822_464),
                ],
            ),
        ],
    ),
    ModelFamily(
        id="qwen3.8-27b",
        name="Qwen3.8-27B",
        arch_hint="qwen35",
        params_hint="Dense 27B · 65L · Embedded MTP",
        is_moe=False,
        summary_zh="稠密 27B 通用模型，内置 MTP 投机解码层，Q4_K_M 可直接装入 32 GiB 单卡。",
        summary_en="Dense 27B model with embedded MTP layers; Q4_K_M fits comfortably on a single 32 GiB GPU.",
        editions=[
            ModelEdition(
                id="qwen3.8-27b-official",
                edition_kind="official",
                label_zh="官方版 (lmstudio-community)",
                label_en="Official (lmstudio-community)",
                repo_id="lmstudio-community/Qwen3.8-27B-GGUF",
                subdir_name="Qwen3.8-27B-Official",
                summary_zh="LM Studio 社区标准官方量化，附带 BF16 视觉投影。",
                summary_en="Standard official quantization by lmstudio-community with BF16 mmproj.",
                quants=[
                    _make_single_quant("Q4_K_M", "Qwen3.8-27B-Q4_K_M.gguf", 16_810_714_336, recommended=True),
                    _make_single_quant("Q6_K", "Qwen3.8-27B-Q6_K.gguf", 22_430_999_776),
                    _make_single_quant("Q8_0", "Qwen3.8-27B-Q8_0.gguf", 29_047_084_256),
                ],
                attachments=[
                    _make_attach("mmproj", "mmproj BF16 (0.9 GiB)", "mmproj-Qwen3.8-27B-BF16.gguf", 931_145_856),
                ],
            ),
            ModelEdition(
                id="qwen3.8-27b-heretic",
                edition_kind="uncensored",
                label_zh="去审核版 Heretic (0bserverx)",
                label_en="Uncensored / Heretic (0bserverx)",
                repo_id="0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
                subdir_name="Qwen3.8-27B-Heretic",
                summary_zh="Heretic / Abliterated 去审核版，内置多语言 MTP 权重。",
                summary_en="Heretic/Abliterated uncensored edition with embedded multilingual MTP.",
                quants=[
                    _make_single_quant("Q4_K_M", "RVN-Q4_K_M-multilingual-mtp.gguf", 16_998_720_992, recommended=True),
                    _make_single_quant("Q5_K_M", "RVN-Q5_K_M-multilingual-mtp.gguf", 19_682_420_192),
                    _make_single_quant("Q6_K", "RVN-Q6_K-multilingual-mtp.gguf", 22_533_850_592),
                    _make_single_quant("Q8_0", "RVN-Q8_0-multilingual-mtp.gguf", 29_047_084_512),
                    _make_single_quant("IQ4_XS", "RVN-IQ4_XS-multilingual-mtp.gguf", 15_533_827_552),
                ],
                attachments=[
                    _make_attach("mmproj", "mmproj Q8_0 (0.6 GiB)", "mmproj-Qwen3.8-27B-Q8_0.gguf", 629_247_008),
                ],
            ),
        ],
    ),
    ModelFamily(
        id="qwen3.8-flash-next",
        name="Qwen3.8-Flash-Next",
        arch_hint="qwen4exp",
        params_hint="MoE 48L / 512E · 26.82 GiB PLE",
        is_moe=True,
        summary_zh="超大规模 MoE 模型，推荐搭配 -cmoe 与锁页主机内存 (-lme) 运行。",
        summary_en="Large MoE architecture with 26.82 GiB PLE; recommended with -cmoe and pinned host RAM (-lme).",
        editions=[
            ModelEdition(
                id="qwen3.8-flash-next-official-gsq",
                edition_kind="official",
                label_zh="官方原版 GSQ-RCO (ISTA-DASLab)",
                label_en="Official GSQ-RCO (ISTA-DASLab)",
                repo_id="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
                subdir_name="Qwen3.8-Flash-Next-Official-GSQ",
                summary_zh="ISTA-DASLab 官方 GSQ-RCO 量化系列（2 分片，含 PLE 专家层）。",
                summary_en="Official ISTA-DASLab GSQ-RCO 2-part quantizations with PLE.",
                quants=[
                    _make_multi_quant(
                        "IQ3_S",
                        [
                            ("IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 54_817_524_224),
                            ("IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf", 28_800_138_432),
                        ],
                        label="IQ3_S (2 shards)",
                        recommended=True,
                    ),
                    _make_multi_quant(
                        "IQ3_XXS",
                        [
                            ("IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 47_039_860_096),
                            ("IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf", 28_800_138_432),
                        ],
                        label="IQ3_XXS (2 shards)",
                    ),
                    _make_multi_quant(
                        "IQ2_XS",
                        [
                            ("IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf", 39_225_954_592),
                            ("IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf", 28_800_138_432),
                        ],
                        label="IQ2_XS (2 shards)",
                    ),
                    _make_multi_quant(
                        "Q2_0",
                        [
                            ("Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf", 37_623_740_192),
                            ("Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf", 28_800_138_432),
                        ],
                        label="Q2_0 (2 shards)",
                    ),
                ],
                attachments=[
                    _make_attach("mmproj", "mmproj BF16 (0.8 GiB)", "mmproj-Qwen3.8-Flash-Next-BF16.gguf", 907_543_008),
                ],
            ),
            ModelEdition(
                id="qwen3.8-flash-next-official-std",
                edition_kind="official",
                label_zh="官方常规量化 (lmstudio-community)",
                label_en="Official Standard Quant (lmstudio-community)",
                repo_id="lmstudio-community/Qwen3.8-Flash-Next-GGUF",
                subdir_name="Qwen3.8-Flash-Next-Official",
                summary_zh="常规 K-quant 多分片官方版本（Q4_K_M / Q6_K / Q8_0），适合大内存工作站。",
                summary_en="Standard K-quant official multi-shard releases (Q4_K_M / Q6_K / Q8_0).",
                quants=[
                    _make_multi_quant(
                        "Q4_K_M",
                        [
                            ("Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf", 39_928_319_168),
                            ("Qwen3.8-Flash-Next-Q4_K_M-00002-of-00003.gguf", 39_874_671_712),
                            ("Qwen3.8-Flash-Next-Q4_K_M-00003-of-00003.gguf", 39_347_731_360),
                        ],
                        label="Q4_K_M (3 shards)",
                        recommended=True,
                    ),
                    _make_multi_quant(
                        "Q6_K",
                        [
                            ("Qwen3.8-Flash-Next-Q6_K-00001-of-00005.gguf", 538_627_872),
                            ("Qwen3.8-Flash-Next-Q6_K-00002-of-00005.gguf", 54_400_261_312),
                            ("Qwen3.8-Flash-Next-Q6_K-00003-of-00005.gguf", 39_554_850_240),
                            ("Qwen3.8-Flash-Next-Q6_K-00004-of-00005.gguf", 39_721_523_392),
                            ("Qwen3.8-Flash-Next-Q6_K-00005-of-00005.gguf", 33_424_575_808),
                        ],
                        label="Q6_K (5 shards)",
                    ),
                    _make_multi_quant(
                        "Q8_0",
                        [
                            ("Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf", 693_379_872),
                            ("Qwen3.8-Flash-Next-Q8_0-00002-of-00006.gguf", 54_400_261_312),
                            ("Qwen3.8-Flash-Next-Q8_0-00003-of-00006.gguf", 39_380_516_832),
                            ("Qwen3.8-Flash-Next-Q8_0-00004-of-00006.gguf", 39_513_029_696),
                            ("Qwen3.8-Flash-Next-Q8_0-00005-of-00006.gguf", 39_523_784_672),
                            ("Qwen3.8-Flash-Next-Q8_0-00006-of-00006.gguf", 14_713_977_408),
                        ],
                        label="Q8_0 (6 shards)",
                    ),
                ],
                attachments=[
                    _make_attach("mmproj", "mmproj BF16 (0.8 GiB)", "mmproj-Qwen3.8-Flash-Next-BF16.gguf", 907_542_592),
                ],
            ),
            ModelEdition(
                id="qwen3.8-flash-next-abliterated",
                edition_kind="uncensored",
                label_zh="去审核版 Abliterated (SC117)",
                label_en="Uncensored / Abliterated (SC117)",
                repo_id="SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF",
                subdir_name="Qwen3.8-Flash-Next-Abliterated",
                summary_zh="SC117 Abliterated 去审核 GSQ-RCO 版本，附带 Q8_0/Q4_0 MTP 与 BF16 视觉头。",
                summary_en="SC117 Abliterated GSQ-RCO uncensored edition with Q8_0/Q4_0 MTP and BF16 mmproj.",
                quants=[
                    _make_multi_quant(
                        "IQ3_S",
                        [
                            ("IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf", 55_063_448_064),
                            ("IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf", 28_800_138_432),
                        ],
                        label="IQ3_S (2 shards)",
                        recommended=True,
                    ),
                    _make_multi_quant(
                        "IQ3_XXS",
                        [
                            ("IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf", 47_342_144_896),
                            ("IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00002-of-00002.gguf", 28_800_138_432),
                        ],
                        label="IQ3_XXS (2 shards)",
                    ),
                    _make_multi_quant(
                        "IQ2_XS",
                        [
                            ("IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf", 39_665_015_072),
                            ("IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00002-of-00002.gguf", 28_800_138_432),
                        ],
                        label="IQ2_XS (2 shards)",
                    ),
                    _make_multi_quant(
                        "Q2_0",
                        [
                            ("Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf", 38_021_379_872),
                            ("Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00002-of-00002.gguf", 28_800_138_432),
                        ],
                        label="Q2_0 (2 shards)",
                    ),
                ],
                attachments=[
                    _make_attach("mtp", "MTP Q8_0 (3.9 GiB)", "mtp-Qwen3.8-Flash-Next-Q8_0.gguf", 4_137_429_312),
                    _make_attach("mtp", "MTP Q4_0 (2.0 GiB)", "mtp-Qwen3.8-Flash-Next-Q4_0.gguf", 2_199_652_672),
                    _make_attach("mmproj", "mmproj BF16 (0.8 GiB)", "mmproj-Qwen3.8-Flash-Next-BF16.gguf", 907_542_944),
                ],
            ),
        ],
    ),
    ModelFamily(
        id="muse-glimmer-1.5-30b",
        name="Muse-Glimmer-1.5-30B",
        arch_hint="muse-glimmer",
        params_hint="Dense 30B · 52L · SWA-2048 · DFlash2",
        is_moe=False,
        summary_zh="Meta 稠密 30B 多模态模型，52 层局部/全局混合注意力（SWA-2048），支持 DFlash2 投机解码与视觉输入。",
        summary_en="Meta dense 30B multimodal model (52L, 3:1 SWA-2048/global attention) with DFlash2 drafting and vision.",
        editions=[
            ModelEdition(
                id="muse-glimmer-1.5-30b-official",
                edition_kind="official",
                label_zh="官方版 (meta-models)",
                label_en="Official (meta-models)",
                repo_id="meta-models/Muse-Glimmer-1.5-30B-GGUF",
                subdir_name="Muse-Glimmer-1.5-30B-Official",
                summary_zh="Meta 官方发布的 INT4-Q4_K 量化主模型，配套 INT4 DFlash2 草稿模型与 INT4 视觉投影。",
                summary_en="Official Meta INT4-Q4_K GGUF with paired INT4 DFlash2 drafter and INT4 vision projector.",
                quants=[
                    _make_single_quant(
                        "INT4-Q4_K",
                        "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                        15_686_273_440,
                        recommended=True,
                    ),
                ],
                attachments=[
                    _make_attach(
                        "dflash2",
                        "DFlash2 INT4-Q4_K (1.75 GiB)",
                        "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                        1_883_980_192,
                    ),
                    _make_attach(
                        "mmproj",
                        "mmproj INT4 (1.55 GiB)",
                        "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
                        1_664_293_760,
                    ),
                ],
            ),
            ModelEdition(
                id="muse-glimmer-1.5-30b-uncensored",
                edition_kind="uncensored",
                label_zh="去审核版 (AtomicChat)",
                label_en="Uncensored (AtomicChat)",
                repo_id="AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
                subdir_name="Muse-Glimmer-1.5-30B-Uncensored",
                summary_zh="AtomicChat 社区去审核版，提供 IQ2 至 Q8 多档量化，配套可选 Q4_0/Q8_0 DFlash2 与 BF16/F16 视觉投影。",
                summary_en="AtomicChat uncensored edition with IQ2–Q8 quants plus selectable Q4_0/Q8_0 DFlash2 and BF16/F16 mmproj.",
                quants=[
                    _make_single_quant("Q4_K_M", "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", 16_935_316_192, recommended=True),
                    _make_single_quant("Q5_K_M", "Muse-Glimmer-1.5-30B-Uncensored-Q5_K_M.gguf", 19_811_400_416),
                    _make_single_quant("Q6_K", "Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf", 22_867_239_904),
                    _make_single_quant("Q8_0", "Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf", 29_612_982_752),
                    _make_single_quant("IQ4_XS", "Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf", 15_218_454_464),
                    _make_single_quant("Q3_K_M", "Muse-Glimmer-1.5-30B-Uncensored-Q3_K_M.gguf", 13_680_542_176),
                    _make_single_quant("IQ3_S", "Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf", 12_524_102_336),
                    _make_single_quant("IQ3_XXS", "Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf", 11_142_406_592),
                    _make_single_quant("Q2_K", "Muse-Glimmer-1.5-30B-Uncensored-Q2_K.gguf", 10_686_723_520),
                    _make_single_quant("IQ2_M", "Muse-Glimmer-1.5-30B-Uncensored-IQ2_M.gguf", 9_845_178_816),
                    _make_single_quant("IQ2_S", "Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf", 9_130_803_648),
                    _make_single_quant("IQ2_XS", "Muse-Glimmer-1.5-30B-Uncensored-IQ2_XS.gguf", 8_713_868_480),
                    _make_single_quant("IQ2_XXS", "Muse-Glimmer-1.5-30B-Uncensored-IQ2_XXS.gguf", 7_955_190_976),
                ],
                attachments=[
                    _make_attach(
                        "dflash2",
                        "DFlash2 Q4_0 (1.47 GiB)",
                        "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf",
                        1_573_620_736,
                    ),
                    _make_attach(
                        "dflash2",
                        "DFlash2 Q8_0 (2.76 GiB)",
                        "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
                        2_959_526_912,
                    ),
                    _make_attach(
                        "mmproj",
                        "mmproj BF16 (3.59 GiB)",
                        "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf",
                        3_852_786_720,
                    ),
                    _make_attach(
                        "mmproj",
                        "mmproj F16 (3.58 GiB)",
                        "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf",
                        3_849_174_048,
                    ),
                ],
            ),
        ],
    ),
)


def list_catalog_families() -> list[ModelFamily]:
    """Return all built-in curated model families."""
    return list(CURATED_CATALOG)


def get_family(family_id: str) -> ModelFamily | None:
    """Lookup a curated model family by ID."""
    for fam in CURATED_CATALOG:
        if fam.id == family_id:
            return fam
    return None


def validate_hf_repo_id(repo_id: str) -> str:
    """Validate and normalize a Hugging Face `owner/repo` identifier."""
    clean = str(repo_id or "").strip().strip("/")
    if not clean or ".." in clean or "\\" in clean or not _REPO_ID_RE.match(clean):
        raise ValueError(f"Invalid Hugging Face repo id: {repo_id!r} (expected 'owner/repo').")
    return clean


def normalize_mirror_base(mirror_base: str) -> str:
    """Validate mirror origin to prevent unexpected schemes or path injection."""
    clean = str(mirror_base or DEFAULT_HF_MIRROR).strip().rstrip("/")
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid mirror base URL: {mirror_base!r}")
    return f"{parsed.scheme}://{parsed.netloc}"


def build_hf_download_url(
    repo_id: str,
    remote_path: str,
    mirror_base: str = DEFAULT_HF_MIRROR,
) -> str:
    """Construct `<mirror>/<owner>/<repo>/resolve/main/<path>?download=true`."""
    safe_repo = validate_hf_repo_id(repo_id)
    base = normalize_mirror_base(mirror_base)
    rel = str(remote_path or "").replace("\\", "/").lstrip("/")
    if not rel or any(part in {"", ".", ".."} for part in rel.split("/")):
        raise ValueError(f"Invalid remote file path: {remote_path!r}")
    quoted = urllib.parse.quote(rel, safe="/")
    return f"{base}/{safe_repo}/resolve/main/{quoted}?download=true"


def _sanitize_subdir_name(repo_id: str) -> str:
    name = repo_id.replace("/", "--")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-")
    return safe or "custom-model"


def _extract_quant_label(name: str) -> str:
    m = _QUANT_TOKEN_RE.search(name)
    if m:
        return m.group(1).upper()
    return name.rsplit(".", 1)[0]


def _format_size_short(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "size unknown"
    gib = num_bytes / (1024.0 ** 3)
    return f"{gib:.2f} GiB" if gib >= 0.1 else f"{num_bytes / (1024.0 ** 2):.1f} MiB"


def parse_hf_tree_edition(repo_id: str, tree_items: list[dict[str, object]]) -> ModelEdition:
    """Parse a Hugging Face `/api/models/<repo>/tree/main?recursive=1` payload into a ModelEdition."""
    safe_repo = validate_hf_repo_id(repo_id)
    if not isinstance(tree_items, list):
        raise ValueError("Expected JSON list from Hugging Face tree API.")

    attachments: list[AttachmentItem] = []
    shard_groups: dict[tuple[str, int], list[tuple[int, CatalogFile]]] = {}
    singles: list[CatalogFile] = []

    for item in tree_items:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "file").lower()
        if item_type != "file":
            continue
        raw_path = str(item.get("path") or "").replace("\\", "/").lstrip("/")
        if not raw_path or not raw_path.lower().endswith(".gguf"):
            continue
        if any(part in {"", ".", ".."} for part in raw_path.split("/")):
            continue
        try:
            size = max(0, int(item.get("size") or 0))
        except (TypeError, ValueError):
            size = 0
        filename = raw_path.rsplit("/", 1)[-1]
        cf = CatalogFile(remote_path=raw_path, filename=filename, size_bytes=size)

        low = filename.lower()
        if _LORA_RE.search(low):
            continue
        if low.startswith("mmproj") or "-mmproj" in low:
            q_short = _extract_quant_label(filename)
            short_lbl = f"mmproj {q_short} ({_format_size_short(size)})" if q_short != filename.rsplit(".", 1)[0].upper() else f"mmproj ({_format_size_short(size)})"
            attachments.append(
                AttachmentItem(
                    kind="mmproj",
                    label=short_lbl,
                    file=cf,
                )
            )
            continue
        if low.startswith(("dflash-", "dflash_", "dflash2-", "dflash2_")):
            q_short = _extract_quant_label(filename)
            short_lbl = f"DFlash2 {q_short} ({_format_size_short(size)})" if q_short != filename.rsplit(".", 1)[0].upper() else f"DFlash2 ({_format_size_short(size)})"
            attachments.append(
                AttachmentItem(
                    kind="dflash2",
                    label=short_lbl,
                    file=cf,
                )
            )
            continue
        if low.startswith("mtp-") or low.startswith("mtp_"):
            q_short = _extract_quant_label(filename)
            short_lbl = f"MTP {q_short} ({_format_size_short(size)})" if q_short != filename.rsplit(".", 1)[0].upper() else f"MTP ({_format_size_short(size)})"
            attachments.append(
                AttachmentItem(
                    kind="mtp",
                    label=short_lbl,
                    file=cf,
                )
            )
            continue

        m = _SHARD_RE.match(raw_path)
        if m:
            idx = int(m.group("idx"))
            total = int(m.group("total"))
            if 1 <= idx <= total:
                key = (m.group("stem"), total)
                shard_groups.setdefault(key, []).append((idx, cf))
                continue
        singles.append(cf)

    quants: list[QuantVariant] = []
    for (stem_path, total), parts in sorted(shard_groups.items(), key=lambda kv: kv[0][0].lower()):
        parts_sorted = sorted(parts, key=lambda pair: pair[0])
        files = [cf for _, cf in parts_sorted]
        total_bytes = sum(cf.size_bytes for cf in files)
        stem_name = stem_path.rsplit("/", 1)[-1]
        qname = _extract_quant_label(stem_name)
        label = f"{qname} ({len(files)}/{total} shards)" if len(files) != total else f"{qname} ({total} shards)"
        quants.append(
            QuantVariant(
                quant=qname,
                label=label,
                files=files,
                total_bytes=total_bytes,
                recommended=False,
            )
        )

    for cf in sorted(singles, key=lambda c: c.remote_path.lower()):
        qname = _extract_quant_label(cf.filename)
        quants.append(
            QuantVariant(
                quant=qname,
                label=qname,
                files=[cf],
                total_bytes=cf.size_bytes,
                recommended=False,
            )
        )

    # Mark one sensible default as recommended
    if quants:
        pref_idx = next(
            (i for i, q in enumerate(quants) if "Q4_K_M" in q.quant.upper()),
            next((i for i, q in enumerate(quants) if "IQ3_S" in q.quant.upper()), 0),
        )
        chosen = quants[pref_idx]
        quants[pref_idx] = QuantVariant(
            quant=chosen.quant,
            label=chosen.label,
            files=chosen.files,
            total_bytes=chosen.total_bytes,
            recommended=True,
        )

    attachments.sort(key=lambda a: (a.kind, a.file.filename.lower()))
    low_repo = safe_repo.lower()
    kind: Literal["official", "uncensored"] = (
        "uncensored"
        if any(tok in low_repo for tok in ("heretic", "abliterated", "uncensored"))
        else "official"
    )
    return ModelEdition(
        id=f"hf-{_sanitize_subdir_name(safe_repo).lower()}",
        edition_kind=kind,
        label_zh=f"自定义仓库 ({safe_repo})",
        label_en=f"Custom Repo ({safe_repo})",
        repo_id=safe_repo,
        subdir_name=_sanitize_subdir_name(safe_repo),
        summary_zh=f"来自 Hugging Face 仓库 {safe_repo} 的在线 GGUF 列表。",
        summary_en=f"Live GGUF file listing from Hugging Face repository {safe_repo}.",
        quants=quants,
        attachments=attachments,
    )


def _build_opener(proxy_url: str) -> urllib.request.OpenerDirector:
    proxy = str(proxy_url or "").strip()
    if proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch_hf_repo_edition(
    repo_id: str,
    *,
    mirror_base: str = DEFAULT_HF_MIRROR,
    proxy_url: str = "",
    timeout: float = 15.0,
) -> ModelEdition:
    """Query Hugging Face tree API (pure stdlib) and parse `.gguf` variants & attachments."""
    safe_repo = validate_hf_repo_id(repo_id)
    base = normalize_mirror_base(mirror_base)
    api_url = f"{base}/api/models/{safe_repo}/tree/main?recursive=1"
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/json",
            "User-Agent": "rdna-boosts-launcher/0.1",
        },
    )
    opener = _build_opener(proxy_url)
    try:
        with opener.open(req, timeout=max(1.0, float(timeout))) as resp:
            payload = resp.read(_MAX_HF_TREE_BYTES + 1)
            if len(payload) > _MAX_HF_TREE_BYTES:
                raise RuntimeError(f"Hugging Face API response too large (>16 MiB) for {safe_repo}")
            raw = payload.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        raise RuntimeError(_redact_credentials(f"Hugging Face API HTTP {code} for {safe_repo}")) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(_redact_credentials(f"Failed to query {safe_repo}: {exc.reason}")) from exc

    data = json.loads(raw)
    return parse_hf_tree_edition(safe_repo, data)
