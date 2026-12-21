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
    r"[-_.\s]+(?:heretic|uncensored|abliterated|obliterated|dealigned|unfiltered)$",
    re.IGNORECASE,
)
_PLAIN_QUANT_RE = re.compile(
    r"(?:^|[-_.])("
    r"(?:GSQ-RCO|UD)[-_](?:I?Q[1-8]_[A-Z0-9_]+)|"
    r"Q[2-8]_(?:K(?:_(?:[SML]|XL))?|0|1)|"
    r"IQ[1-4]_(?:XXS|XS|NL|S|M)|"
    r"MXFP4|NVFP4|FP8|F8_E4M3|BF16|F16|F32|TQ[12]_0"
    r")(?:$|[-_.])",
    re.IGNORECASE,
)
_STRIP_QUANT_TAIL_RE = re.compile(
    r"[-_.\s]+(?:(?:GSQ-RCO|UD)[-_])?(?:I?Q[1-8]_(?:XXS|XS|NL|K(?:_(?:[SML]|XL))?|0|1|S|M)|MXFP4|NVFP4|FP8|F8_E4M3|BF16|F16|F32|TQ[12]_0).*$",
    re.IGNORECASE,
)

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
    "mmproj", "mtp", "gguf", "f16", "f32", "bf16", "q4", "q5", "q6", "q8", "k", "m", "s", "l", "0", "1", "ud",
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


def _stem_tokens(name: str) -> set[str]:
    parts = re.split(r"[^a-z0-9]+", name.lower())
    return {t for t in parts if len(t) >= 2 and t not in _STOP_TOKENS}


def _pick_companion(model_stem: str, candidates: list[Path], *, num_models_in_dir: int) -> Path | None:
    """Match sibling mmproj/mtp file by stem tokens when multiple models share a dir."""
    if not candidates:
        return None
    ordered = sorted(candidates, key=lambda p: p.name.lower())
    if num_models_in_dir == 1 and len(ordered) == 1:
        return ordered[0]
    model_toks = _stem_tokens(model_stem)
    if model_toks:
        scored: list[tuple[int, str, Path]] = []
        for cand in ordered:
            ctoks = _stem_tokens(cand.stem)
            overlap = len(model_toks & ctoks)
            if overlap > 0:
                scored.append((overlap, cand.name.lower(), cand))
        if scored:
            scored.sort(key=lambda t: (-t[0], t[1]))
            return scored[0][2]
    # Only fall back to the lone candidate when there is a single model in the dir.
    if num_models_in_dir == 1:
        return ordered[0]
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
            is_mmproj = (info.is_mmproj if info else (low_name.startswith("mmproj") or "-mmproj" in low_name))
            is_mtp = (info.is_mtp_draft if info else (low_name.startswith("mtp-") or low_name.startswith("mtp_")))

            if is_mmproj and g.expected_count == 1:
                mmproj_by_dir.setdefault(dir_key, []).append(g.primary_path)
                continue
            if is_mtp and g.expected_count == 1:
                mtp_by_dir.setdefault(dir_key, []).append(g.primary_path)
                continue
            primary_groups.append((g, info, err))
            models_per_dir[dir_key] = models_per_dir.get(dir_key, 0) + 1

        entries: list[ModelEntry] = []
        for g, info, err in primary_groups:
            dir_key = _safe_resolve(g.directory)
            n_models = models_per_dir.get(dir_key, 1)
            mmproj = _pick_companion(g.stem, mmproj_by_dir.get(dir_key, []), num_models_in_dir=n_models)
            mtp = _pick_companion(g.stem, mtp_by_dir.get(dir_key, []), num_models_in_dir=n_models)
            preset, tags = _recommend_preset(info, g.total_size_bytes)
            if not g.complete:
                tags.append("incomplete")
            if mmproj is not None:
                tags.append("vision")
            if mtp is not None and "mtp" not in tags:
                tags.append("mtp")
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
                    recommended_preset=preset,
                    tags=tags,
                    family_name=family_name,
                    edition=edition,
                    quant_label=quant_label,
                )
            )
        entries.sort(key=lambda e: (not e.complete, e.display_name.lower()))
        return entries
