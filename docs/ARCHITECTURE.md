# Architecture Overview

RDNA-Boosts Launcher uses a strict **two-tier separation**: a **100% pure-stdlib Python 3.11+ core** (`src/rdna_launcher/` excluding `gui/`) and a **native Windows Qt 6 desktop GUI** (`src/rdna_launcher/gui/`) built on `PySide6-Essentials`. There is no WebUI or local management HTTP server.

## Module Diagram

```text
start.bat -> scripts/bootstrap_runtime.ps1
                  |  (embedded Python 3.11.9 + PySide6-Essentials)
                  v
         src/rdna_launcher/main.py  (CLI: --selftest / --info / --check-toolchain / --stop-server)
                  |
        +---------+---------+
        |                   |
        v                   v
  gui/ (PySide6 Qt 6)    paths.py & version.py
   - app.py / main_window.py / tray.py / wizard.py
   - view_run.py / view_models.py / view_builder.py
   - view_diagnostics.py / view_settings.py
   - theme.py / i18n.py / icon.py / workers.py
        |
        |  direct Python calls + QThread / signals
        v
  +----------------------------------------------------------------------+
  | Pure-Stdlib Core Backend (zero third-party imports)                  |
  |                                                                      |
  |  core/      settings.py, procman.py, diagnose.py                     |
  |  models/    gguf.py, library.py, catalog.py, downloader.py,          |
  |             output_limits.py                                         |
  |  hardware/  devices.py, sensors.py, hw_info.py,                      |
  |             pe_probe.py, rocm_runtime.py, acl_fix.py                 |
  |  derive/    types.py, calibration.py, resolve.py,                    |
  |             budget.py, rdna_derive.py                                |
  |  builder/   toolchain.py, patches.py, compiler.py, snapshots.py      |
  +----------------------------------------------------------------------+
        |
        v
  llama-server.exe (self-compiled RDNA-Boosts ROCm/HIP)
```

## Package Responsibilities

| Package / Path | Dependencies | Responsibility |
| --- | --- | --- |
| `paths.py`, `version.py`, `main.py` | stdlib | Portable data directory resolution (`--data-dir`, `RDNA_LAUNCHER_DATA_DIR`, `.local-data/`), app identity, CLI dispatcher & GUI launch handoff. |
| `core/` | stdlib | Persistent JSON settings (`settings.py`), Windows Job Object-backed `llama-server.exe` process lifecycle & safe tree termination (`procman.py`), and log diagnosis rules (`diagnose.py`). |
| `models/` | stdlib | Binary GGUF v3 header/metadata parser & multi-shard grouping (`gguf.py`), local model directory scanner with companion/draft discovery (`library.py`), curated Official vs Uncensored/Heretic catalog + live HF repo tree resolver (`catalog.py`), resumable HTTP Range multi-file downloader (`downloader.py`), and output token limits (`output_limits.py`). |
| `hardware/` | stdlib | Zero-VRAM GPU enumeration via `--list-devices` (`devices.py`), `D3DKMTQueryStatistics` VRAM/shared-memory & host RAM telemetry (`sensors.py`), host info (`hw_info.py`), PE import inspector (`pe_probe.py`), SHA-256 ROCm DLL & `rocblas/library` + `hipblaslt/library` validation (`rocm_runtime.py`), and Windows ACL helper (`acl_fix.py`). |
| `derive/` | stdlib | Strongly typed launch config/plan dataclasses (`types.py`), calibration constants (`calibration.py`), device/split/preset resolution (`resolve.py`), VRAM budget estimation (`budget.py`), and deterministic RDNA-Boosts flag/env derivation (`rdna_derive.py`). |
| `builder/` | stdlib | ROCm/CMake/Ninja/Git/Windows Kits toolchain probing & clean CMake env (`toolchain.py`), `release.json` SHA-256 & `git am` block patch pipeline (`patches.py`), Shape A/B CMake/Ninja runner & runtime packager (`compiler.py`), and versioned build snapshot manager (`snapshots.py`). |
| `gui/` | `PySide6-Essentials` | Native Windows 11 desktop window, DWM dark/light titlebar theming, CN/EN live i18n, system tray controller, first-run wizard, Run/Models/Builder/Diagnostics/Settings views, and background worker bridges. |
| `scripts/` | stdlib / PowerShell | Embedded runtime auto-bootstrapper (`bootstrap_runtime.ps1`), portable ZIP release packager (`build_portable_release.py`), and OSS privacy/hygiene/import auditor (`audit_oss_repo.py`). |

## Key Design Invariants

- **Zero-VRAM passive inspection**: Device discovery (`--list-devices`), GGUF scanning, toolchain checks, and `D3DKMTQueryStatistics` telemetry never allocate GPU VRAM or contend with Windows PDH GPU counters.
- **Process lifecycle safety**: `LlamaServerManager` uses a Windows Job Object on Windows and tree-kill fallback (`stop.bat` / `--stop-server`) so orphaned `llama-server.exe` processes do not hold VRAM.
- **Single-source flag derivation**: `derive_launch_plan()` is the sole emitter of RDNA-Boosts CLI flags (`-cmoe`, `-lme`, `-ctk/-ctv`, `-fa on`, `--spec-type`, `-sm`) and environment variables (`MOE_EXPERT_HEATMAP`, `MOE_EXPERT_HEATMAP_DIR`, `MOE_EXPERT_SEED`).
