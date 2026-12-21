# RDNA-Boosts Launcher

[中文文档](docs/README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Windows Build Guide](docs/WINDOWS-BUILD.md) · [Contributing](CONTRIBUTING.md)

Native Windows desktop client (`PySide6-Essentials` Qt 6 + System Tray, zero WebUI) and pure-stdlib Python 3.11+ core backend dedicated to self-compiled **RDNA-Boosts** (`stew675/llama-cpp-rdna-boosts`, Windows ROCm/HIP `llama.cpp`).

## Highlights

- **Self-Contained Embedded Python 3.11.9 Auto-Bootstrapper**: `start.bat` provisions an isolated Windows embedded Python 3.11.9 runtime under `<DataDir>\runtime\python\` and installs `PySide6-Essentials` automatically with zero system Python dependency.
- **Portable Release ZIP Builder**: `scripts/build_portable_release.py` packages the launcher and optional pre-bootstrapped runtime into a distributable ZIP with normalized relative `python311._pth` entries (`..\..\src`).
- **Native Windows 11 Desktop UI**: Qt 6 interface with dark/light DWM titlebar synchronization, CN/EN bilingual toggle, and full `QSystemTrayIcon` system tray support (minimize-to-tray, show/hide, quick start/stop, exit).
- **Built-in Windows ROCm/HIP Self-Build Center**:
  - Toolchain health checks covering Python ROCm SDK (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries*`), CMake, Ninja, Git, and Windows Kits `mt.exe` / `rc.exe`.
  - Upstream sync with `release.json` SHA-256 verification and deterministic `git am` block patch application (`00xx` -> `03xx`).
  - Shape A (single-arch) and Shape B (multi-arch) CMake/Ninja build planning with versioned snapshots and plug-and-play local `bin/` import.
  - Priority-preserving ROCm DLL validation (SHA-256) and mandatory `rocblas/library/` + `hipblaslt/library/` bundling.
- **First-Class RDNA-Boosts Runtime Controls**:
  - Dynamic MoE expert cache (`-cmoe`, `-lme auto|mirror|<GiB>` non-swappable host RAM, `MOE_EXPERT_HEATMAP` mode switch + `MOE_EXPERT_HEATMAP_DIR`, `MOE_EXPERT_SEED`) and classic `-ncmoe`.
  - MTP speculative decoding (`--spec-type draft-mtp` / `draft-mtp-adaptive` + `-md`).
  - Diagonal KV cache quantization (`-ctk` / `-ctv`) paired with Flash Attention (`-fa on`).
  - Multi-GPU split mode (`-sm layer|tensor`) with VRAM-weighted tensor split suggestions.
  - Zero-VRAM GPU discovery via `--list-devices` and low-overhead `D3DKMTQueryStatistics` telemetry (dedicated VRAM & WDDM `Non Local Usage` shared memory, zero PDH contention).
- **Pure Standard Library Core**: All non-GUI backend packages (`core/`, `models/`, `hardware/`, `derive/`, `builder/`) rely exclusively on the Python 3.11+ standard library.

## System Requirements

- **OS**: Windows 11 (x64)
- **GPU**: AMD RDNA 3 / RDNA 3.5 / RDNA 4 supported by your ROCm/HIP build (e.g., `gfx1100`, `gfx1151`, `gfx1201`)
- **Runtime**: No pre-installed system Python required when launching via `start.bat` (uses isolated embedded Python 3.11.9)
- **Build Center (optional)**: Windows Kits (`mt.exe`, `rc.exe`), CMake, Ninja, Git, and Python ROCm SDK wheels — see [docs/WINDOWS-BUILD.md](docs/WINDOWS-BUILD.md)

## Quick Start

### Launch the Desktop App

```bat
start.bat
```

`start.bat` checks `<DataDir>\runtime\python\`, downloads/configures embedded Python 3.11.9 if missing, installs `PySide6-Essentials`, and launches the native desktop GUI (`pythonw.exe`).

Keep the console attached for troubleshooting:

```bat
start.bat --console
```

### Stop Managed or Stray `llama-server.exe`

```bat
stop.bat
```

### Custom Data Directory

All mutable runtime files (embedded Python, settings, build workspaces, snapshots, logs) live under `.local-data/` by default. Override it via CLI flag or environment variable:

```bat
start.bat --data-dir D:\my-rdna-data
```

```bat
set RDNA_LAUNCHER_DATA_DIR=D:\my-rdna-data
start.bat
```

### CLI Commands (No GUI / No GPU Allocation)

```bat
set PYTHONPATH=src
python -m rdna_launcher --selftest --data-dir .local-data
python -m rdna_launcher --check-toolchain --data-dir .local-data
python -m rdna_launcher --info --data-dir .local-data
python -m rdna_launcher --stop-server
```

## Portable Release Packaging

Build a clean portable release archive (add `--dry-run` to inspect bundled entries without writing a ZIP):

```bat
python scripts/build_portable_release.py --dry-run
python scripts/build_portable_release.py --runtime-dir .local-data\runtime\python --output dist\rdna-boosts-launcher-portable.zip
```

The packager rewrites any `python*._pth` file to replace machine-specific source paths with the relative entry `..\..\src` and enables `import site`.

## Repository Layout

```text
rdna-boosts-launcher/
├── start.bat                    # Windows entry point (auto-bootstrap + GUI launch)
├── stop.bat                     # Cleanly stops managed/stray llama-server.exe
├── pyproject.toml               # Package metadata (stdlib core + optional gui extra)
├── requirements-gui.txt         # PySide6-Essentials dependency pin
├── LICENSE                      # MIT License
├── CONTRIBUTING.md              # Contributor workflow & code boundaries
├── docs/
│   ├── README.zh-CN.md          # Chinese companion README
│   ├── ARCHITECTURE.md          # Module architecture & data flow
│   └── WINDOWS-BUILD.md         # Windows 11 ROCm/HIP build guide
├── scripts/
│   ├── bootstrap_runtime.ps1    # Embedded Python 3.11.9 & PySide6 bootstrapper
│   ├── build_portable_release.py# Portable ZIP release builder
│   └── audit_oss_repo.py        # Pure-stdlib privacy, hygiene & import auditor
├── src/rdna_launcher/
│   ├── main.py                  # CLI entry point & GUI handoff
│   ├── paths.py                 # Relative/portable data directory resolver
│   ├── version.py               # App name, ID, and version constants
│   ├── core/                    # Settings, process lifecycle, log diagnosis
│   ├── models/                  # GGUF v3 parser, shard grouping, model scanner
│   ├── hardware/                # Zero-VRAM device probe, D3DKMT telemetry, PE/ROCm checks
│   ├── derive/                  # Launch flag derivation, VRAM budget, presets
│   ├── builder/                 # Toolchain probe, git-am patches, Shape A/B builds, snapshots
│   └── gui/                     # PySide6 Qt 6 views, tray, theme, CN/EN i18n, workers
└── tests/                       # Unit tests (core, builder, packaging, audit, offscreen GUI)
```

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) — upstream inference engine
- [`stew675/llama-cpp-rdna-boosts`](https://github.com/stew675/llama-cpp-rdna-boosts) — RDNA-Boosts ROCm/HIP optimizations and patch series
- **AMD ROCm / TheRock** — Windows ROCm/HIP compiler toolchain and runtime libraries
