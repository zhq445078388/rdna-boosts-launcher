"""GGUF metadata reader, model library scanner, curated catalog, and downloader."""

from .catalog import (
    ALLOWED_MIRRORS,
    CURATED_CATALOG,
    DEFAULT_HF_MIRROR,
    HF_MIRROR_CN,
    AttachmentItem,
    CatalogFile,
    ModelEdition,
    ModelFamily,
    QuantVariant,
    build_hf_download_url,
    fetch_hf_repo_edition,
    get_family,
    list_catalog_families,
    parse_hf_tree_edition,
    validate_hf_repo_id,
)
from .downloader import (
    DownloadFileSpec,
    DownloadJobStatus,
    ModelDownloadManager,
)
from .gguf import (
    GgufError,
    GgufInfo,
    ShardGroup,
    group_shards,
    parse_shard_name,
    read_gguf_info,
)
from .library import ModelEntry, ModelLibraryScanner, dedupe_model_roots
from .output_limits import get_output_limits

__all__ = [
    "ALLOWED_MIRRORS",
    "AttachmentItem",
    "CURATED_CATALOG",
    "CatalogFile",
    "DEFAULT_HF_MIRROR",
    "DownloadFileSpec",
    "DownloadJobStatus",
    "GgufError",
    "GgufInfo",
    "HF_MIRROR_CN",
    "ModelDownloadManager",
    "ModelEdition",
    "ModelEntry",
    "ModelFamily",
    "ModelLibraryScanner",
    "QuantVariant",
    "ShardGroup",
    "build_hf_download_url",
    "dedupe_model_roots",
    "fetch_hf_repo_edition",
    "get_family",
    "get_output_limits",
    "group_shards",
    "list_catalog_families",
    "parse_hf_tree_edition",
    "parse_shard_name",
    "read_gguf_info",
    "validate_hf_repo_id",
]
