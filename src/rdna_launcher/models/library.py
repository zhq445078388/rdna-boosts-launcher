"""User-configured GGUF model library scanner (zero hardcoded paths)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .gguf import GgufError, GgufInfo, group_shards, populate_shard_tensor_breakdown, read_gguf_info

_UNCENSORED_RE = re.compile(
    r"(?:^|[-_.\s])(heretic|uncensored|abliterated|obliterated|dealigned|unfiltered)(?:$|[-_.\s])",
    re.IGNORECASE,
)
_EDITION_SUFFIX_RE = re.compile(
    r"[-_.\s]+(?:heretic|uncensored|abliterated|obliterated|dealigned|unfiltered|official)$",
    re.IGNORECASE,
)
_EDITION_MARKER_RE = re.compile(
    r"(?:^|[-_.\s])(?:heretic|uncensored|abliterated|obliterated|dealigned|unfiltered|official)(?=$|[-_.\s])",
    re.IGNORECASE,
)
_INT4_MARKER_RE = re.compile(r"(?:^|[-_.\s])int4(?:$|[-_.\s])", re.IGNORECASE)
_ATTACHMENT_PREFIX_RE = re.compile(
    r"^(?:mmproj|mtp|dflash2?)(?:[-_.\s]+|$)",
    re.IGNORECASE,
)
_ATTACHMENT_TAG_RE = re.compile(
    r"(?:^|[-_.\s])(?:mmproj|mtp|dflash2?)(?=$|[-_.\s])",
    re.IGNORECASE,
)
_PLAIN_QUANT_RE = re.compile(
    r"(?:^|[-_.])("
    r"(?:INT4)[-_]Q[2-8]_[A-Z0-9]+|"
    r"(?:GSQ-RCO|UD)[-_](?:I?Q[1-8]_[A-Z0-9_]+)|"
    r"Q[2-8]_(?:K(?:_(?:[SML]|XL))?|0|1)|"
    r"IQ[1-4]_(?:XXS|XS|NL|S|M)|"
    r"MXFP4|NVFP4|FP8|F8_E4M3|BF16|F16|F32|TQ[12]_0"
    r")(?:$|[-_.])",
    re.IGNORECASE,
)
_STRIP_QUANT_ANY_RE = re.compile(
    r"(?:^|[-_.\s])(?:"
    r"INT4[-_]Q[2-8]_[A-Z0-9]+|"
    r"INT4[-_]Q[2-8]|"
    r"(?:GSQ[-_]RCO|UD)[-_]I?Q[1-8]_[A-Z0-9_]+|"
    r"GSQ[-_]RCO|"
    r"Q[2-8]_(?:K(?:_(?:[SML]|XL))?|0|1)|"
    r"IQ[1-4]_(?:XXS|XS|NL|S|M)|"
    r"MXFP4|NVFP4|FP8|F8_E4M3|BF16|F16|F32|TQ[12]_0|INT4"
    r")(?=$|[-_.\s])",
    re.IGNORECASE,
)
_STRIP_QUANT_TAIL_RE = re.compile(
    r"[-_.\s]+(?:(?:GSQ-RCO|UD|INT4)[-_])?(?:I?Q[1-8]_(?:XXS|XS|NL|K(?:_(?:[SML]|XL))?|0|1|S|M)|MXFP4|NVFP4|FP8|F8_E4M3|BF16|F16|F32|TQ[12]_0).*$",
    re.IGNORECASE,
)
_SIZE_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?b$")
_ACTIVE_TOKEN_RE = re.compile(r"^a\d+(?:\.\d+)?b$")
_VERSION_TOKEN_RE = re.compile(r"^(?:v?\d+(?:\.\d+)+|v\d+)$")
_KNOWN_FAMILY_RE = re.compile(
    r"(?:^|[-_.\s])(?:qwen\d*(?:\.\d+)?|muse|glimmer|llama\d*|deepseek|gemma\d*|mistral|mixtral|glm\d*|phi\d*|yi)(?=$|[-_.\s])",
    re.IGNORECASE,
)
_VARIANT_TAG_TOKENS = frozenset({
    "instruct", "chat", "base", "thinking", "reasoning", "preview", "it", "pt", "sft", "dpo", "ft",
})
_GENERIC_DIR_NAMES = frozenset({
    "models", "gguf", "llm", "local", "shared", "downloads",
})
_HF_OWNER_REPO_DIR_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}?--([A-Za-z0-9][A-Za-z0-9._-]{0,127})$"
)


def _normalize_dir_family_hint(dir_name: str) -> str:
    """Strip an ``owner--`` prefix from HF-generated ``owner--repo`` directories."""
    hint = dir_name.strip()
    if not hint:
        return ""
    m = _HF_OWNER_REPO_DIR_RE.match(hint)
    if m:
        return m.group(1).strip()
    return hint

_IGNORED_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".cache",
    "__pycache__",
    "$RECYCLE.BIN",
    "System Volume Information",
})

_STOP_TOKENS = frozenset({
    "mmproj", "mtp", "dflash", "dflash2", "lora", "gguf",
    "model", "draft", "head", "vision", "vl", "proj", "vit", "projector", "multilingual",
    "f16", "f32", "bf16", "fp8", "int4", "mxfp4", "nvfp4",
    "q2", "q3", "q4", "q5", "q6", "q8", "iq1", "iq2", "iq3", "iq4",
    "k", "m", "s", "l", "xl", "xs", "xxs", "nl", "0", "1", "ud", "gsq", "rco",
})


@dataclass
class ModelEntry:
    model_id: str
    display_name: str
    primary_path: Path
    directory: Path
    shards: list[Path]
    shard_count: int
    complete: bool
    missing_indices: list[int]
    total_size_bytes: int
    info: GgufInfo | None = None
    parse_error: str | None = None
    mmproj_path: Path | None = None
    mtp_draft_path: Path | None = None
    dflash2_draft_path: Path | None = None
    recommended_preset: str = "rdna_auto"
    tags: list[str] = field(default_factory=list)
    family_name: str = ""
    edition: str = "official"
    quant_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "primary_path": str(self.primary_path),
            "directory": str(self.directory),
            "shards": [str(s) for s in self.shards],
            "shard_count": self.shard_count,
            "complete": self.complete,
            "missing_indices": list(self.missing_indices),
            "total_size_bytes": self.total_size_bytes,
            "info": self.info.to_dict() if self.info else None,
            "parse_error": self.parse_error,
            "mmproj_path": str(self.mmproj_path) if self.mmproj_path else None,
            "mtp_draft_path": str(self.mtp_draft_path) if self.mtp_draft_path else None,
            "dflash2_draft_path": str(self.dflash2_draft_path) if self.dflash2_draft_path else None,
            "recommended_preset": self.recommended_preset,
            "tags": list(self.tags),
            "family_name": self.family_name,
            "edition": self.edition,
            "quant_label": self.quant_label,
        }


def _safe_resolve(p: Path) -> Path:
    try:
        return p.resolve()
    except OSError:
        return p


def dedupe_model_roots(roots: list[str | Path]) -> list[Path]:
    """Deduplicate model root directories while preserving order."""
    out: list[Path] = []
    seen: set[str] = set()
    for raw in roots:
        text = str(raw).strip()
        if not text:
            continue
        p = Path(text).expanduser()
        key = str(_safe_resolve(p)).lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


@dataclass(frozen=True)
class _StemIdentity:
    core: frozenset[str]
    sizes: frozenset[str]
    active: frozenset[str]
    vers: frozenset[str]

    @property
    def is_generic(self) -> bool:
        return not (self.core or self.sizes or self.active or self.vers)


def _is_glimmer_stem(stem: str, model_arch: str = "") -> bool:
    if model_arch.strip().lower().startswith("muse-glimmer"):
        return True
    low = stem.lower()
    return "muse" in low and "glimmer" in low


def _extract_identity(name: str) -> _StemIdentity:
    text = _ATTACHMENT_PREFIX_RE.sub(" ", name.strip())
    text = _ATTACHMENT_TAG_RE.sub(" ", text)
    # Strip multi-token quant phrases before splitting so version dots stay intact.
    prev = None
    while prev != text:
        prev = text
        text = _STRIP_QUANT_ANY_RE.sub(" ", text)
    text = _EDITION_MARKER_RE.sub(" ", text)

    core: set[str] = set()
    sizes: set[str] = set()
    active: set[str] = set()
    vers: set[str] = set()
    for raw in re.split(r"[^a-z0-9.]+", text.lower()):
        tok = raw.strip(".")
        if not tok or tok in _STOP_TOKENS or tok in _VARIANT_TAG_TOKENS:
            continue
        if _ACTIVE_TOKEN_RE.match(tok):
            active.add(tok)
        elif _SIZE_TOKEN_RE.match(tok):
            sizes.add(tok)
        elif _VERSION_TOKEN_RE.match(tok):
            vers.add(tok.lstrip("v"))
        elif len(tok) >= 2:
            core.add(tok)
    return _StemIdentity(
        core=frozenset(core),
        sizes=frozenset(sizes),
        active=frozenset(active),
        vers=frozenset(vers),
    )


def _stem_tokens(name: str) -> set[str]:
    ident = _extract_identity(name)
    return set(ident.core | ident.sizes | ident.active | ident.vers)


def _score_identity(m_id: _StemIdentity, c_id: _StemIdentity) -> int:
    """Return >0 only when companion matches model family, size, active params, and version."""
    if not m_id.core or not c_id.core:
        return 0
    if m_id.core != c_id.core:
        return 0
    if m_id.sizes and c_id.sizes and m_id.sizes != c_id.sizes:
        return 0
    if m_id.active and c_id.active and m_id.active != c_id.active:
        return 0
    if m_id.vers and c_id.vers and m_id.vers != c_id.vers:
        return 0
    return (
        len(m_id.core) * 10
        + len(m_id.sizes & c_id.sizes) * 3
        + len(m_id.active & c_id.active) * 3
        + len(m_id.vers & c_id.vers) * 3
    )


def _edition_compatible(
    model_stem: str,
    cand_stem: str,
    *,
    kind: str,
    model_arch: str = "",
) -> bool:
    """Check edition compatibility without breaking neutral companions of uncensored models.

    - Official models never pick up explicitly uncensored-marked companions.
    - Uncensored/abliterated models may pair with unsuffixed (neutral) companions of the same
      family (e.g. SC117 Qwen3.8-Flash-Next-GSQ-RCO-abliterated or AtomicChat community dflash2).
    - Muse-Glimmer INT4 restrictions apply strictly to Muse-Glimmer so other families with INT4
      quant labels are unaffected.
    """
    m_unc = bool(_UNCENSORED_RE.search(model_stem))
    c_unc = bool(_UNCENSORED_RE.search(cand_stem))
    if not m_unc and c_unc:
        return False

    is_glimmer = _is_glimmer_stem(model_stem, model_arch) or _is_glimmer_stem(cand_stem)
    if is_glimmer and kind in ("dflash2", "mmproj"):
        m_int4 = bool(_INT4_MARKER_RE.search(model_stem))
        c_int4 = bool(_INT4_MARKER_RE.search(cand_stem))
        if m_int4 != c_int4:
            return False
    return True


def _pick_companion(
    model_stem: str,
    candidates: list[Path],
    *,
    num_models_in_dir: int,
    kind: str = "generic",
    dir_family_hint: str = "",
    model_arch: str = "",
) -> Path | None:
    """Match sibling mmproj/mtp/dflash2 file strictly by family/version identity & edition."""
    if not candidates:
        return None
    ordered = sorted(candidates, key=lambda p: p.name.lower())
    compatible = [
        cand for cand in ordered
        if _edition_compatible(model_stem, cand.stem, kind=kind, model_arch=model_arch)
    ]
    if not compatible:
        return None

    m_id = _extract_identity(model_stem)
    m_unc = bool(_UNCENSORED_RE.search(model_stem))
    m_int4 = bool(_INT4_MARKER_RE.search(model_stem))
    is_glimmer = _is_glimmer_stem(model_stem, model_arch)

    # Prefer smaller Q4_0 over Q8_0 for community DFlash2 when both match equally well.
    def _tie_key(path: Path) -> tuple[int, str]:
        low = path.name.lower()
        if kind == "dflash2":
            if "q4_0" in low:
                return (0, low)
            if "q8_0" in low:
                return (1, low)
        return (0, low)

    def _best_for_identity(ident: _StemIdentity, *, allow_edition_boost: bool) -> Path | None:
        scored: list[tuple[int, int, str, Path]] = []
        for cand in compatible:
            c_id = _extract_identity(cand.stem)
            base_score = _score_identity(ident, c_id)
            if base_score <= 0:
                continue
            score = base_score
            if allow_edition_boost:
                # Edition alignment only breaks ties AFTER family/version identity matches.
                if m_unc and _UNCENSORED_RE.search(cand.stem):
                    score += 2
                if is_glimmer and m_int4 and _INT4_MARKER_RE.search(cand.stem):
                    score += 2
            prio, low = _tie_key(cand)
            scored.append((score, -prio, low, cand))
        if not scored:
            return None
        scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
        return scored[0][3]

    best = _best_for_identity(m_id, allow_edition_boost=True)
    if best is not None:
        return best

    if num_models_in_dir == 1:
        # Allow a single-model directory name (e.g. Qwen3.8-27B-Heretic or HF-generated
        # 0bserverx--Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) to match its companion
        # only when the main stem itself does not explicitly name another known family.
        hint = _normalize_dir_family_hint(dir_family_hint)
        if hint and hint.lower() not in _GENERIC_DIR_NAMES:
            dir_id = _extract_identity(hint)
            if not _KNOWN_FAMILY_RE.search(model_stem) or _score_identity(m_id, dir_id) > 0:
                best_dir = _best_for_identity(dir_id, allow_edition_boost=False)
                if best_dir is not None:
                    return best_dir

        # Allow a truly generic companion (no model family/version tokens, e.g. mmproj-F16.gguf)
        # when it is unambiguous in a single-model directory.
        if kind != "dflash2":
            generic = [cand for cand in compatible if _extract_identity(cand.stem).is_generic]
            if generic:
                return generic[0]
    return None


def _extract_quant_label(stem: str, info: GgufInfo | None) -> str:
    m = _PLAIN_QUANT_RE.search(stem)
    if m:
        return m.group(1).upper()
    if info and info.quant_label and info.quant_label.upper() != "UNKNOWN":
        return info.quant_label.upper()
    return "UNKNOWN"


def classify_model_fields(
    directory: Path,
    stem: str,
    info: GgufInfo | None,
    *,
    root_dirs: set[str] | None = None,
) -> tuple[str, str, str]:
    """Return ``(family_name, edition, quant_label)`` deterministically."""
    dir_key = str(_safe_resolve(directory)).lower()
    in_subfolder = bool(directory.name) and (not root_dirs or dir_key not in root_dirs)
    dir_name = directory.name if in_subfolder else ""
    info_name = (info.name if info else "") or ""

    probe = " ".join(p for p in (dir_name, stem, info_name) if p)
    edition = "uncensored" if _UNCENSORED_RE.search(probe) else "official"

    family = ""
    if in_subfolder:
        family = _EDITION_SUFFIX_RE.sub("", dir_name).strip(" -_")
        if family.lower() in {"models", "gguf", "llm", "local"}:
            family = ""
    if not family:
        cleaned_stem = _STRIP_QUANT_TAIL_RE.sub("", stem).strip(" -_")
        cleaned_stem = _EDITION_SUFFIX_RE.sub("", cleaned_stem).strip(" -_")
        family = cleaned_stem or (info_name.strip() if info_name else stem)
        family = _EDITION_SUFFIX_RE.sub("", family).strip(" -_") or stem

    quant = _extract_quant_label(stem, info)
    return (family, edition, quant)


def _recommend_preset(info: GgufInfo | None, total_size_bytes: int) -> tuple[str, list[str]]:
    tags: list[str] = []
    if info is None:
        return "rdna_auto", tags
    if info.is_moe:
        tags.append("moe")
    else:
        tags.append("dense")
    if info.nextn_predict_layers > 0:
        tags.append("mtp")
    size_gib = total_size_bytes / (1024 ** 3)
    if info.is_moe and size_gib >= 24.0:
        return "single_gpu_spill", tags
    if size_gib <= 20.0:
        return "full_vram_fast", tags
    return "rdna_auto", tags


def _iter_gguf_files(root: Path, max_depth: int) -> list[Path]:
    found: list[Path] = []
    if not root.is_dir():
        return found
    root_resolved = _safe_resolve(root)
    for dirpath, dirnames, filenames in os.walk(root_resolved):
        cur = Path(dirpath)
        try:
            depth = len(cur.relative_to(root_resolved).parts)
        except ValueError:
            depth = 0
        dirnames[:] = [
            d for d in sorted(dirnames)
            if (
                d not in _IGNORED_DIRS
                and not d.startswith(".")
                and not d.startswith("_tmp_")
                and d.lower() not in {"mtp", "mmproj"}
                and not d.lower().endswith("-mtp")
            )
        ]
        if depth >= max_depth:
            dirnames[:] = []
        for fn in sorted(filenames):
            if fn.startswith(".") or fn.startswith("_tmp_"):
                continue
            if fn.lower().endswith(".gguf"):
                found.append(cur / fn)
    return found


class ModelLibraryScanner:
    """Scans arbitrary local directories for GGUF models, pairing sibling mmproj/mtp."""

    def __init__(self, max_depth: int = 3) -> None:
        self.max_depth = max(0, int(max_depth))

    def scan(self, roots: list[str | Path]) -> list[ModelEntry]:
        all_files: list[Path] = []
        seen_real: set[str] = set()
        root_dirs: set[str] = set()
        for root_path in dedupe_model_roots(roots):
            if not root_path.is_dir():
                continue
            root_dirs.add(str(_safe_resolve(root_path)).lower())
            for f in _iter_gguf_files(root_path, self.max_depth):
                key = str(_safe_resolve(f)).lower()
                if key not in seen_real:
                    seen_real.add(key)
                    all_files.append(f)

        groups = group_shards(all_files)
        mmproj_by_dir: dict[Path, list[Path]] = {}
        mtp_by_dir: dict[Path, list[Path]] = {}
        dflash2_by_dir: dict[Path, list[Path]] = {}
        primary_groups = []
        models_per_dir: dict[Path, int] = {}

        for g in groups:
            dir_key = _safe_resolve(g.directory)
            info: GgufInfo | None = None
            err: str | None = None
            try:
                info = read_gguf_info(g.primary_path)
                info.total_size_bytes = g.total_size_bytes
                info.shard_count = g.expected_count
                try:
                    populate_shard_tensor_breakdown(info, g.shards)
                except (OSError, GgufError):
                    pass
            except (OSError, GgufError) as exc:
                err = str(exc)

            low_name = g.primary_path.name.lower()
            has_lora_name = bool(re.search(r"(?:^|[-_.])lora(?:[-_.]|$)", low_name, re.IGNORECASE))
            is_lora = (
                info.is_lora_adapter
                if info is not None
                else has_lora_name
            )
            if is_lora and g.expected_count == 1:
                continue

            has_mmproj_prefix = low_name.startswith("mmproj") or "-mmproj" in low_name or "_mmproj" in low_name
            has_dflash_prefix = low_name.startswith(("dflash-", "dflash_", "dflash2-", "dflash2_"))
            has_mtp_prefix = low_name.startswith(("mtp-", "mtp_"))

            is_mmproj = info.is_mmproj if info else has_mmproj_prefix
            is_dflash2 = info.is_dflash2_draft if info else has_dflash_prefix
            is_mtp = info.is_mtp_draft if info else (not is_dflash2 and has_mtp_prefix)

            # Corrupt/unreadable or disguised prefix-vs-header mismatch attachments must NEVER
            # pair as companions AND must NEVER masquerade as launchable main models.
            if (is_mmproj or is_dflash2 or is_mtp or has_mmproj_prefix or has_dflash_prefix or has_mtp_prefix) and g.expected_count == 1:
                if info is None or err is not None:
                    continue
                if is_mmproj and not has_dflash_prefix:
                    mmproj_by_dir.setdefault(dir_key, []).append(g.primary_path)
                elif is_dflash2 and not has_mmproj_prefix:
                    dflash2_by_dir.setdefault(dir_key, []).append(g.primary_path)
                elif is_mtp and not has_dflash_prefix and not has_mmproj_prefix:
                    mtp_by_dir.setdefault(dir_key, []).append(g.primary_path)
                continue
            primary_groups.append((g, info, err))
            models_per_dir[dir_key] = models_per_dir.get(dir_key, 0) + 1

        entries: list[ModelEntry] = []
        for g, info, err in primary_groups:
            dir_key = _safe_resolve(g.directory)
            n_models = models_per_dir.get(dir_key, 1)
            dir_hint = g.directory.name
            model_arch = info.architecture if info is not None else ""
            mmproj = _pick_companion(
                g.stem,
                mmproj_by_dir.get(dir_key, []),
                num_models_in_dir=n_models,
                kind="mmproj",
                dir_family_hint=dir_hint,
                model_arch=model_arch,
            )
            mtp = _pick_companion(
                g.stem,
                mtp_by_dir.get(dir_key, []),
                num_models_in_dir=n_models,
                kind="mtp",
                dir_family_hint=dir_hint,
                model_arch=model_arch,
            )
            dflash2 = _pick_companion(
                g.stem,
                dflash2_by_dir.get(dir_key, []),
                num_models_in_dir=n_models,
                kind="dflash2",
                dir_family_hint=dir_hint,
                model_arch=model_arch,
            )
            preset, tags = _recommend_preset(info, g.total_size_bytes)
            if not g.complete:
                tags.append("incomplete")
            if mmproj is not None:
                tags.append("vision")
            if mtp is not None and "mtp" not in tags:
                tags.append("mtp")
            if dflash2 is not None and "dflash2" not in tags:
                tags.append("dflash2")
            display = info.name if (info and info.name) else g.stem
            family_name, edition, quant_label = classify_model_fields(
                g.directory,
                g.stem,
                info,
                root_dirs=root_dirs,
            )
            entries.append(
                ModelEntry(
                    model_id=g.key,
                    display_name=display,
                    primary_path=g.primary_path,
                    directory=g.directory,
                    shards=g.shards,
                    shard_count=g.expected_count,
                    complete=g.complete,
                    missing_indices=g.missing_indices,
                    total_size_bytes=g.total_size_bytes,
                    info=info,
                    parse_error=err,
                    mmproj_path=mmproj,
                    mtp_draft_path=mtp,
                    dflash2_draft_path=dflash2,
                    recommended_preset=preset,
                    tags=tags,
                    family_name=family_name,
                    edition=edition,
                    quant_label=quant_label,
                )
            )
        entries.sort(key=lambda e: (not e.complete, e.display_name.lower()))
        return entries
