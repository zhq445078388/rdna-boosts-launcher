"""Pure-stdlib binary GGUF v2/v3 header parser and multi-part shard grouper.

Reads only the header and KV metadata (never tensor payloads), safely skipping
large string/scalar arrays such as tokenizer vocabularies.
"""
from __future__ import annotations

import os
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class GgufError(ValueError):
    """Raised when a file is not a valid GGUF v2/v3 header."""


_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")

_SCALAR_FMT: dict[int, tuple[struct.Struct, int]] = {
    0: (struct.Struct("<B"), 1),   # uint8
    1: (struct.Struct("<b"), 1),   # int8
    2: (struct.Struct("<H"), 2),   # uint16
    3: (struct.Struct("<h"), 2),   # int16
    4: (struct.Struct("<I"), 4),   # uint32
    5: (struct.Struct("<i"), 4),   # int32
    6: (struct.Struct("<f"), 4),   # float32
    7: (struct.Struct("<B"), 1),   # bool
    10: (struct.Struct("<Q"), 8),  # uint64
    11: (struct.Struct("<q"), 8),  # int64
    12: (struct.Struct("<d"), 8),  # float64
}
# Width table synced strictly with _SCALAR_FMT above.
_SCALAR_SIZE: dict[int, int] = {k: size for k, (_, size) in _SCALAR_FMT.items()}

_MAX_STRING_BYTES = 20_000_000
_MAX_ARRAY_LEN = 4_000_000
_MAX_NESTING_DEPTH = 8
_KEEP_ARRAY_LIMIT = 256
_MAX_TENSOR_DIMS = 8
_MAX_TENSOR_COUNT = 200_000
_SKIP_CHUNK_BYTES = 1 << 20  # 1 MiB

_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_LORA_TOKEN_RE = re.compile(r"(?:^|[-_.])lora(?:[-_.]|$)", re.IGNORECASE)
_DFLASH_ARCHES = frozenset({"dflash", "dflash2"})
_MMPROJ_ARCHES = frozenset({"clip", "mmproj"})
_QUANT_RE = re.compile(
    r"(?:^|[-_.])("
    r"Q[2-8]_(?:K(?:_[SML])?|0|1)|"
    r"IQ[1-4]_(?:XXS|XS|NL|S|M)|"
    r"UD-(?:I?Q[1-8]_[A-Z0-9_]+)|"
    r"MXFP4|NVFP4|FP8|F8_E4M3|BF16|F16|F32|"
    r"TQ[12]_0"
    r")(?:$|[-_.])",
    re.IGNORECASE,
)

# llama.cpp general.file_type enum subset for human-friendly quant labels
_FILE_TYPE_LABELS: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4",
}


def _read_exact(fh: Any, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise GgufError(f"Unexpected EOF (expected {n} bytes, got {len(buf)})")
    return buf


def _read_str(fh: Any) -> str:
    length = _U64.unpack(_read_exact(fh, 8))[0]
    if length > _MAX_STRING_BYTES:
        raise GgufError(f"Invalid GGUF string length: {length}")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _seek_checked(fh: Any, delta: int, file_size: int | None) -> None:
    if delta <= 0:
        return
    if file_size is not None:
        cur = fh.tell()
        if cur + delta > file_size:
            raise GgufError(
                f"Unexpected EOF while seeking (offset {cur} + {delta} > size {file_size})"
            )
    fh.seek(delta, os.SEEK_CUR)


def _skip_scalar_array(
    fh: Any,
    elem_type: int,
    count: int,
    *,
    file_size: int | None = None,
    depth: int = 0,
) -> None:
    width = _SCALAR_SIZE.get(elem_type)
    if width is not None:
        _seek_checked(fh, width * count, file_size)
        return
    for _ in range(count):
        _read_value(fh, elem_type, keep=False, file_size=file_size, depth=depth + 1)


def _skip_string_array(fh: Any, count: int, *, file_size: int | None = None) -> None:
    if count <= 0:
        return
    unpack_u64 = _U64.unpack_from
    buf = bytearray()
    pos = 0
    remaining = count
    while remaining > 0:
        while len(buf) - pos < 8:
            if pos:
                del buf[:pos]
                pos = 0
            chunk = fh.read(_SKIP_CHUNK_BYTES)
            if not chunk:
                raise GgufError("Unexpected EOF while skipping string array")
            buf.extend(chunk)
        str_len = unpack_u64(buf, pos)[0]
        if str_len > _MAX_STRING_BYTES:
            raise GgufError(f"Invalid GGUF string length in array: {str_len}")
        pos += 8
        avail = len(buf) - pos
        if str_len <= avail:
            pos += str_len
        else:
            to_seek = str_len - avail
            buf.clear()
            pos = 0
            _seek_checked(fh, to_seek, file_size)
        remaining -= 1
    unread = len(buf) - pos
    if unread:
        fh.seek(-unread, os.SEEK_CUR)


def _read_value(
    fh: Any,
    val_type: int,
    *,
    keep: bool = True,
    file_size: int | None = None,
    depth: int = 0,
) -> Any:
    if depth > _MAX_NESTING_DEPTH:
        raise GgufError(f"GGUF metadata array nesting too deep (>{_MAX_NESTING_DEPTH})")
    if val_type == 7:
        return bool(_read_exact(fh, 1)[0])
    if val_type == 8:
        return _read_str(fh)
    scalar = _SCALAR_FMT.get(val_type)
    if scalar is not None:
        st, size = scalar
        return st.unpack(_read_exact(fh, size))[0]
    if val_type == 9:
        elem_type = _U32.unpack(_read_exact(fh, 4))[0]
        count = _U64.unpack(_read_exact(fh, 8))[0]
        if count > _MAX_ARRAY_LEN:
            raise GgufError(f"GGUF array too large: {count}")
        keep_elems = keep and count <= _KEEP_ARRAY_LIMIT
        if elem_type == 8:
            if keep_elems:
                return [_read_str(fh) for _ in range(count)]
            _skip_string_array(fh, count, file_size=file_size)
            return f"<{count} strings>"
        if keep_elems:
            return [
                _read_value(fh, elem_type, keep=keep, file_size=file_size, depth=depth + 1)
                for _ in range(count)
            ]
        _skip_scalar_array(fh, elem_type, count, file_size=file_size, depth=depth)
        return f"<{count} scalars>"
    raise GgufError(f"Unknown GGUF metadata value type: {val_type}")


def parse_shard_name(path: str | Path) -> tuple[str, int, int] | None:
    """Parse `*-00001-of-0000N.gguf` returning (stem, index, count) or None."""
    name = Path(path).name
    m = _SHARD_RE.match(name)
    if not m:
        return None
    idx = int(m.group("idx"))
    total = int(m.group("total"))
    if total < 1 or idx < 1 or idx > total:
        return None
    return (m.group("stem"), idx, total)


def infer_quant_label(name_or_path: str | Path, file_type: int | None = None) -> str:
    """Derive a clean quant label from file_type metadata or filename."""
    if file_type is not None and file_type in _FILE_TYPE_LABELS:
        return _FILE_TYPE_LABELS[file_type]
    stem = Path(name_or_path).name
    m = _QUANT_RE.search(stem)
    if m:
        return m.group(1).upper()
    return "UNKNOWN"


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _int_or_list_stat(value: Any) -> int | None:
    """Extract scalar int, or max positive value for per-layer GQA lists."""
    scalar = _int_or_none(value)
    if scalar is not None:
        return scalar
    if isinstance(value, list) and value:
        nums = [_int_or_none(v) for v in value]
        valid = [n for n in nums if n is not None and n >= 0]
        if valid:
            return max(valid)
    return None


@dataclass
class GgufInfo:
    path: Path
    version: int = 0
    tensor_count: int = 0
    architecture: str = ""
    name: str = ""
    quant_label: str = "UNKNOWN"
    file_type: int | None = None
    block_count: int | None = None
    context_length: int | None = None
    embedding_length: int | None = None
    head_count: int | None = None
    head_count_kv: int | None = None
    head_count_kv_per_layer: list[int] | None = None
    key_length: int | None = None
    value_length: int | None = None
    expert_count: int | None = None
    expert_used_count: int | None = None
    is_moe: bool = False
    nextn_predict_layers: int = 0
    is_mmproj: bool = False
    is_mtp_draft: bool = False
    is_dflash2_draft: bool = False
    is_lora_adapter: bool = False
    shard_index: int = 1
    shard_count: int = 1
    total_size_bytes: int = 0
    full_attention_interval: int = 0
    kv_layer_count: int = 0
    sliding_window: int = 0
    sliding_window_pattern: list[bool] = field(default_factory=list)
    ssm_inner_size: int = 0
    ssm_state_size: int = 0
    ssm_conv_kernel: int = 0
    dense_and_emb_bytes: int = 0
    expert_bytes: int = 0
    ple_bytes: int = 0
    compress_ratios: list[int] = field(default_factory=list)
    indexer_top_k: int = 0
    kv_preview: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["path"] = str(self.path)
        return d


def _kv_arch_raw(kv: dict[str, Any], arch: str, suffix: str) -> Any:
    if arch:
        key = f"{arch}.{suffix}"
        if key in kv:
            return kv[key]
    tail = f".{suffix}"
    for k, v in kv.items():
        if k.endswith(tail):
            return v
    return None


def _kv_arch_int(kv: dict[str, Any], arch: str, suffix: str) -> int | None:
    return _int_or_none(_kv_arch_raw(kv, arch, suffix))


def _align_up(offset: int, alignment: int) -> int:
    align = alignment if alignment > 0 else 32
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def _compute_kv_layer_count(
    kv: dict[str, Any],
    arch: str,
    block_count: int | None,
    full_attention_interval: int,
) -> int:
    recurrent = _kv_arch_raw(kv, arch, "attention.recurrent_layers")
    if isinstance(recurrent, list) and recurrent:
        return sum(1 for v in recurrent if not bool(v))
    compress = _kv_arch_raw(kv, arch, "attention.compress_ratios")
    if isinstance(compress, list) and compress:
        nums = [_int_or_none(v) for v in compress]
        valid = [n for n in nums if n is not None]
        if valid and any(n > 0 for n in valid):
            return sum(1 for n in valid if n > 0)
    total_blocks = int(block_count or 0)
    if total_blocks <= 0:
        return 0
    if full_attention_interval > 1:
        return sum(1 for i in range(total_blocks) if (i + 1) % full_attention_interval == 0)
    return total_blocks


def _scan_shard_tensor_bytes(path: Path) -> tuple[int, int, int]:
    """Read a single GGUF shard header+tensor table (zero payload reads).

    Returns ``(dense_and_emb_bytes, expert_bytes, ple_bytes)``.
    """
    try:
        file_size = path.stat().st_size
    except OSError:
        file_size = 0
    if file_size <= 0:
        return (0, 0, 0)

    with path.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != b"GGUF":
            raise GgufError(f"Not a GGUF file (bad magic: {magic!r})")
        version = _U32.unpack(_read_exact(fh, 4))[0]
        if version not in (2, 3):
            raise GgufError(f"Unsupported GGUF version: {version}")
        tensor_count = _U64.unpack(_read_exact(fh, 8))[0]
        kv_count = _U64.unpack(_read_exact(fh, 8))[0]
        if tensor_count > _MAX_TENSOR_COUNT:
            raise GgufError(f"Invalid GGUF tensor count: {tensor_count}")

        alignment = 32
        stream_size = file_size if file_size > 0 else None
        for _ in range(kv_count):
            key = _read_str(fh)
            val_type = _U32.unpack(_read_exact(fh, 4))[0]
            if key == "general.alignment":
                val = _read_value(fh, val_type, keep=True, file_size=stream_size, depth=0)
                parsed_align = _int_or_none(val)
                if parsed_align and parsed_align > 0:
                    alignment = parsed_align
            else:
                _read_value(fh, val_type, keep=False, file_size=stream_size, depth=0)

        if tensor_count == 0:
            return (0, 0, 0)

        tensors: list[tuple[int, str]] = []
        for _ in range(tensor_count):
            name = _read_str(fh)
            n_dims = _U32.unpack(_read_exact(fh, 4))[0]
            if n_dims > _MAX_TENSOR_DIMS:
                raise GgufError(f"Invalid GGUF tensor dims for {name!r}: {n_dims}")
            if n_dims:
                _seek_checked(fh, 8 * n_dims, stream_size)
            _read_exact(fh, 4)  # ggml_type
            offset = _U64.unpack(_read_exact(fh, 8))[0]
            tensors.append((offset, name))

        data_start = _align_up(fh.tell(), alignment)

    tensors.sort(key=lambda item: item[0])
    dense_and_emb = 0
    expert = 0
    ple = 0
    last_idx = len(tensors) - 1
    for i, (off, name) in enumerate(tensors):
        if i < last_idx:
            size_b = max(0, tensors[i + 1][0] - off)
        else:
            size_b = max(0, file_size - data_start - off)
        if name.startswith("per_layer_token_embd"):
            ple += size_b
        elif name.startswith("blk.") and "_exps" in name:
            expert += size_b
        else:
            dense_and_emb += size_b
    return (dense_and_emb, expert, ple)


def populate_shard_tensor_breakdown(info: GgufInfo, shards: list[Path]) -> None:
    """Populate dense/expert/PLE byte totals across all GGUF shards (header-only)."""
    dense_total = 0
    expert_total = 0
    ple_total = 0
    for sp in shards:
        d_b, e_b, p_b = _scan_shard_tensor_bytes(sp)
        dense_total += d_b
        expert_total += e_b
        ple_total += p_b
    info.dense_and_emb_bytes = dense_total
    info.expert_bytes = expert_total
    info.ple_bytes = ple_total


def read_gguf_info(path: str | Path, *, keep_kv_preview: bool = False) -> GgufInfo:
    """Parse a GGUF v2/v3 file header into structured GgufInfo without reading tensors."""
    p = Path(path)
    try:
        file_size = p.stat().st_size
    except OSError:
        file_size = 0

    with p.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != b"GGUF":
            raise GgufError(f"Not a GGUF file (bad magic: {magic!r})")
        version = _U32.unpack(_read_exact(fh, 4))[0]
        if version not in (2, 3):
            raise GgufError(f"Unsupported GGUF version: {version}")
        tensor_count = _U64.unpack(_read_exact(fh, 8))[0]
        kv_count = _U64.unpack(_read_exact(fh, 8))[0]

        kv: dict[str, Any] = {}
        stream_size = file_size if file_size > 0 else None
        for _ in range(kv_count):
            key = _read_str(fh)
            val_type = _U32.unpack(_read_exact(fh, 4))[0]
            keep = not key.startswith("tokenizer.ggml.")
            kv[key] = _read_value(fh, val_type, keep=keep, file_size=stream_size, depth=0)

    arch = str(kv.get("general.architecture") or "").strip()
    name = str(kv.get("general.name") or p.stem).strip()
    file_type = _int_or_none(kv.get("general.file_type"))
    quant_label = infer_quant_label(p, file_type)

    block_count = _kv_arch_int(kv, arch, "block_count")
    context_length = _kv_arch_int(kv, arch, "context_length")
    embedding_length = _kv_arch_int(kv, arch, "embedding_length")
    head_count = _kv_arch_int(kv, arch, "attention.head_count")

    raw_kv_heads = _kv_arch_raw(kv, arch, "attention.head_count_kv")
    head_count_kv_per_layer: list[int] | None = None
    if isinstance(raw_kv_heads, list) and raw_kv_heads:
        parsed_list = [int(v) for v in raw_kv_heads if isinstance(v, int) and not isinstance(v, bool) and v >= 0]
        if parsed_list:
            head_count_kv_per_layer = parsed_list
    head_count_kv = _int_or_list_stat(raw_kv_heads)
    if head_count_kv is None and head_count is not None:
        head_count_kv = head_count

    key_length = _kv_arch_int(kv, arch, "attention.key_length")
    value_length = _kv_arch_int(kv, arch, "attention.value_length")

    expert_count = _kv_arch_int(kv, arch, "expert_count")
    expert_used_count = _kv_arch_int(kv, arch, "expert_used_count")
    nextn_layers = _kv_arch_int(kv, arch, "nextn_predict_layers") or 0
    full_attn_interval = _kv_arch_int(kv, arch, "full_attention_interval") or 0
    kv_layer_count = _compute_kv_layer_count(kv, arch, block_count, full_attn_interval)
    sliding_window = _kv_arch_int(kv, arch, "attention.sliding_window") or 0
    raw_swa_pat = _kv_arch_raw(kv, arch, "attention.sliding_window_pattern")
    sliding_window_pattern: list[bool] = []
    if isinstance(raw_swa_pat, list) and raw_swa_pat:
        sliding_window_pattern = [bool(v) for v in raw_swa_pat]
    ssm_inner_size = _kv_arch_int(kv, arch, "ssm.inner_size") or 0
    ssm_state_size = _kv_arch_int(kv, arch, "ssm.state_size") or 0
    ssm_conv_kernel = _kv_arch_int(kv, arch, "ssm.conv_kernel") or 0
    raw_compress = _kv_arch_raw(kv, arch, "attention.compress_ratios")
    compress_ratios: list[int] = []
    if isinstance(raw_compress, list) and raw_compress:
        compress_ratios = [int(_int_or_none(v) or 0) for v in raw_compress]
    indexer_top_k = _kv_arch_int(kv, arch, "attention.indexer.top_k") or 0

    low_name = p.name.lower()
    arch_low = arch.lower()
    general_type = str(kv.get("general.type") or "").strip().lower()
    has_mmproj_name = (
        low_name.startswith("mmproj")
        or "-mmproj" in low_name
        or "_mmproj" in low_name
    )
    has_vision_keys = any(k.startswith(("clip.", "vision.")) or ".vision." in k for k in kv)
    has_mmproj_header = arch_low in _MMPROJ_ARCHES or has_vision_keys
    has_dflash_prefix = low_name.startswith(("dflash-", "dflash_", "dflash2-", "dflash2_"))
    has_dflash_header = arch_low in _DFLASH_ARCHES or any(k.startswith("dflash.") for k in kv)
    is_full_model_like = (
        file_size > 8 * 1024 ** 3
        or tensor_count > 128
        or (block_count is not None and block_count > 4 and tensor_count == 0)
    )
    is_lora_adapter = (
        general_type == "adapter"
        or any(k.startswith("adapter.") for k in kv)
        or (
            bool(_LORA_TOKEN_RE.search(low_name))
            and file_size <= 2 * 1024 ** 3
            and tensor_count <= 512
        )
    )
    arch_conflicts_mmproj = bool(arch_low) and arch_low not in _MMPROJ_ARCHES and not has_vision_keys
    arch_conflicts_dflash = (
        (bool(arch_low) and arch_low not in _DFLASH_ARCHES)
        or has_mmproj_header
        or general_type == "adapter"
    )
    # Reject disguised prefix/header mismatches (e.g. dflash-* with arch=llama/qwen35/muse-glimmer/clip,
    # or mmproj-* with arch=llama/dflash).
    is_mmproj = (
        not is_lora_adapter
        and not (has_dflash_prefix and not has_mmproj_name and has_mmproj_header)
        and (
            (has_mmproj_header and not (has_dflash_prefix and not has_mmproj_name))
            or (has_mmproj_name and not arch_conflicts_mmproj and not has_dflash_header)
        )
    )
    has_mtp_prefix = low_name.startswith("mtp-") or low_name.startswith("mtp_")
    is_dflash2_draft = (
        not is_mmproj
        and not is_lora_adapter
        and not (has_mmproj_name and not has_dflash_prefix)
        and not (has_mtp_prefix and not has_dflash_prefix)
        and (
            has_dflash_header
            or (
                has_dflash_prefix
                and not arch_conflicts_dflash
                and file_size <= 8 * 1024 ** 3
                and tensor_count <= 256
            )
        )
    )
    is_draft_type = general_type == "draft"
    has_mtp_infix_or_suffix = (
        "-mtp-" in low_name
        or "_mtp_" in low_name
        or low_name.endswith("-mtp.gguf")
        or low_name.endswith("_mtp.gguf")
    )
    is_mtp_draft = (
        not is_dflash2_draft
        and not is_mmproj
        and not is_lora_adapter
        and not has_dflash_prefix
        and not has_dflash_header
        and not has_mmproj_name
        and (
            is_draft_type
            or (has_mtp_prefix and file_size <= 8 * 1024 ** 3 and tensor_count <= 128)
            or (has_mtp_infix_or_suffix and not is_full_model_like)
        )
    )

    shard_index = _int_or_none(kv.get("split.no"))
    shard_count = _int_or_none(kv.get("split.count"))
    if shard_index is not None:
        shard_index = shard_index + 1
    parsed = parse_shard_name(p)
    if parsed is not None:
        _, fname_idx, fname_total = parsed
        shard_index = fname_idx
        shard_count = fname_total
    shard_index = shard_index or 1
    shard_count = shard_count or 1

    preview: dict[str, Any] = {}
    if keep_kv_preview:
        for k, v in kv.items():
            if not k.startswith("tokenizer.") and not (isinstance(v, str) and v.startswith("<")):
                preview[k] = v

    return GgufInfo(
        path=p,
        version=version,
        tensor_count=tensor_count,
        architecture=arch,
        name=name,
        quant_label=quant_label,
        file_type=file_type,
        block_count=block_count,
        context_length=context_length,
        embedding_length=embedding_length,
        head_count=head_count,
        head_count_kv=head_count_kv,
        head_count_kv_per_layer=head_count_kv_per_layer,
        key_length=key_length,
        value_length=value_length,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        is_moe=bool(expert_count and expert_count > 1),
        nextn_predict_layers=int(nextn_layers),
        is_mmproj=is_mmproj,
        is_mtp_draft=is_mtp_draft,
        is_dflash2_draft=is_dflash2_draft,
        is_lora_adapter=is_lora_adapter,
        shard_index=shard_index,
        shard_count=shard_count,
        total_size_bytes=file_size,
        full_attention_interval=full_attn_interval,
        kv_layer_count=kv_layer_count,
        sliding_window=sliding_window,
        sliding_window_pattern=sliding_window_pattern,
        ssm_inner_size=ssm_inner_size,
        ssm_state_size=ssm_state_size,
        ssm_conv_kernel=ssm_conv_kernel,
        compress_ratios=compress_ratios,
        indexer_top_k=indexer_top_k,
        kv_preview=preview,
    )


@dataclass
class ShardGroup:
    key: str
    stem: str
    directory: Path
    primary_path: Path
    shards: list[Path]
    expected_count: int
    present_indices: list[int]
    missing_indices: list[int]
    complete: bool
    total_size_bytes: int


def group_shards(paths: list[Path]) -> list[ShardGroup]:
    """Group GGUF files into logical models (handling `*-00001-of-0000N.gguf`)."""
    buckets: dict[str, list[tuple[int, int, str, Path]]] = {}
    singles: list[Path] = []

    for p in sorted(set(paths), key=lambda x: str(x).lower()):
        parsed = parse_shard_name(p)
        if parsed is None:
            singles.append(p)
            continue
        stem, idx, total = parsed
        try:
            parent_key = str(p.parent.resolve())
        except OSError:
            parent_key = str(p.parent)
        key = f"{parent_key}::{stem.lower()}::of-{total:05d}"
        buckets.setdefault(key, []).append((idx, total, stem, p))

    groups: list[ShardGroup] = []
    for key, entries in sorted(buckets.items()):
        entries.sort(key=lambda t: t[0])
        expected = max(t[1] for t in entries)
        stem = entries[0][2]
        directory = entries[0][3].parent
        present = sorted({t[0] for t in entries})
        missing = [i for i in range(1, expected + 1) if i not in present]
        shard_paths = [t[3] for t in entries]
        total_bytes = 0
        for sp in shard_paths:
            try:
                total_bytes += sp.stat().st_size
            except OSError:
                pass
        groups.append(
            ShardGroup(
                key=key,
                stem=stem,
                directory=directory,
                primary_path=shard_paths[0],
                shards=shard_paths,
                expected_count=expected,
                present_indices=present,
                missing_indices=missing,
                complete=(len(missing) == 0 and 1 in present),
                total_size_bytes=total_bytes,
            )
        )

    for sp in singles:
        try:
            size_b = sp.stat().st_size
        except OSError:
            size_b = 0
        try:
            key = str(sp.resolve())
        except OSError:
            key = str(sp)
        groups.append(
            ShardGroup(
                key=key,
                stem=sp.stem,
                directory=sp.parent,
                primary_path=sp,
                shards=[sp],
                expected_count=1,
                present_indices=[1],
                missing_indices=[],
                complete=True,
                total_size_bytes=size_b,
            )
        )
    return groups
