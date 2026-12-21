# RDNA-Boosts Launcher

Native Windows desktop launcher and pure-stdlib Python core backend for self-compiled **RDNA-Boosts** (Windows ROCm/HIP `llama.cpp`).

## Highlights

- **Zero System Python Dependency**: `start.bat` automatically provisions an isolated embedded Windows Python 3.11.9 runtime under `<DataDir>\runtime\python\`.
- **Pure Standard Library Core**: All backend modules (`core/`, `models/`, `hardware/`, `derive/`) use only the Python 3.11+ standard library.
- **Single-Backend Focus**: Built strictly for self-compiled RDNA-Boosts (ROCm/HIP `llama.cpp`) with first-class support for:
  - Dynamic MoE expert cache (`-cmoe`, `-lme auto|mirror|<GiB>`, `MOE_EXPERT_HEATMAP` / `MOE_EXPERT_HEATMAP_DIR`, `MOE_EXPERT_SEED`) and classic `-ncmoe`
  - MTP speculative decoding (`--spec-type draft-mtp` / `draft-mtp-adaptive` + `-md`)
  - Diagonal KV quantization (`-ctk` / `-ctv`) and Flash Attention (`-fa on`)
  - Zero-VRAM `D3DKMTQueryStatistics` telemetry (dedicated VRAM & WDDM shared memory)
  - SHA-256 ROCm DLL validation and `rocblas/library` + `hipblaslt/library` checks
- **Native Desktop Architecture**: No WebUI or local HTTP console; `PySide6` GUI connects directly to the core backend.

## Quick Start (Windows)

```bat
start.bat
```

CLI self-test (no GPU allocation, no `llama-server.exe` launch):

```bat
set PYTHONPATH=src
python -m rdna_launcher --selftest --data-dir .local-data
```

Stop stray/managed `llama-server.exe`:

```bat
stop.bat
```

## License

MIT — see [LICENSE](LICENSE).
