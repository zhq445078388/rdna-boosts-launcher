"""Hardware discovery, zero-VRAM telemetry, PE inspection, and ROCm validation."""

from .acl_fix import check_dir_access, grant_current_user_access
from .devices import HipDevice, discover_hip_devices, parse_list_devices_output
from .hw_info import HostInfo, collect_host_info, disk_free_bytes
from .pe_probe import pe_imports
from .rocm_runtime import (
    CORE_BINARIES,
    CORE_ROCM_DLLS,
    MANDATORY_LIBRARY_DIRS,
    RuntimeValidationReport,
    copy_rocm_runtime,
    sha256_file,
    validate_bin_dir,
)
from .sensors import (
    GpuVramReading,
    HostMemoryReading,
    TelemetrySnapshot,
    read_gpu_vram,
    read_host_memory,
    read_process_working_set,
    read_telemetry,
)

__all__ = [
    "CORE_BINARIES",
    "CORE_ROCM_DLLS",
    "GpuVramReading",
    "HipDevice",
    "HostInfo",
    "HostMemoryReading",
    "MANDATORY_LIBRARY_DIRS",
    "RuntimeValidationReport",
    "TelemetrySnapshot",
    "check_dir_access",
    "collect_host_info",
    "copy_rocm_runtime",
    "discover_hip_devices",
    "disk_free_bytes",
    "grant_current_user_access",
    "parse_list_devices_output",
    "pe_imports",
    "read_gpu_vram",
    "read_host_memory",
    "read_process_working_set",
    "read_telemetry",
    "sha256_file",
    "validate_bin_dir",
]
