# RDNA-Boosts Launcher

[中文文档](docs/README.zh-CN.md) · [Automation CLI](docs/CLI-AUTOMATION.md) · [Architecture](docs/ARCHITECTURE.md) · [Windows Build Guide](docs/WINDOWS-BUILD.md) · [Contributing](CONTRIBUTING.md)

Native Windows desktop client (`PySide6-Essentials` Qt 6 + System Tray, zero WebUI) and pure-stdlib Python 3.11+ core backend dedicated to self-compiled **RDNA-Boosts** (`stew675/llama-cpp-rdna-boosts`, Windows ROCm/HIP `llama.cpp`).

## 3-Step Quick Start (First Time)

1. **Double-click `start.bat`**: no pre-installed Python is needed. The first launch downloads a private embedded Python runtime and the UI components, so it needs an internet connection and may take a few minutes.
2. **Follow the First-time setup wizard**: pick language and appearance → prepare the engine (**One-Click Auto-Build** is recommended; if build tools are missing, the launcher automatically downloads and installs them into `<DataDir>\toolchain\`, asking for one administrator confirmation for Visual Studio 2022 Build Tools, before building the engine) → pick a model to download, or add a folder of GGUF models you already have.
3. **Finish the home-page Get-started checklist**: on the Run Console click **New Preset**, follow the 4-step wizard (it tells you plainly whether the model fits in your VRAM and RAM), then click **Start** on the preset card. When the top status shows **Ready**, click **Open Chat in Browser**, or use **Copy OpenAI API URL** in any OpenAI-compatible chat app.

## Quick FAQ

- **What software do I need to build the engine?**
  Nothing needs to be pre-installed manually: click **Prepare Build Environment & Build** in the Build Center (or keep it checked in the setup wizard) and the launcher automatically installs Git (MinGit), an isolated Python 3.11 environment, CMake, Ninja, AMD ROCm (TheRock) SDK (default `10.0.0`), and Visual Studio 2022 Build Tools (with the Windows SDK) into `<DataDir>\toolchain\`. Only VS Build Tools triggers one Windows UAC confirmation prompt. For ROCm specifically, the launcher **always uses its own isolated copy** under `<DataDir>\toolchain\python` and never picks up system Python ROCm installations (existing system Git, VS Build Tools, and Windows SDK are still reused); developers who want to use their own ROCm Python can specify it under **Settings → Advanced → Use my own ROCm (Developer Option)** (which disables the Build Center's ROCm Version Management). Otherwise you can manage/roll back ROCm versions (stable/nightly) directly in the Build Center and customize download URLs under **Settings → Advanced → Custom Download Sources**. Manual installation steps remain available under **Advanced: Manual Install** and [docs/WINDOWS-BUILD.md](docs/WINDOWS-BUILD.md).
- **I already have a compiled `llama-server.exe`.**
  Choose **Import Local Engine Folder** in the setup wizard's engine step or in the Build Center and point it at the folder that contains `llama-server.exe`. No rebuild needed.
- **I already have GGUF model files.**
  Add their folder as an external model directory in the setup wizard or under Model Library. The launcher only reads them; it never moves, edits, or deletes your files.
- **How do I pick a quantization (Q4 / Q6 / Q8)?**
  Higher numbers are closer to the original quality but need more VRAM. Step 1 of the preset wizard labels each option for your GPU; picking the one marked **Recommended** is a safe choice.
- **Official vs. Uncensored?**
  Official keeps the vendor's safety behavior. Uncensored (Heretic / Abliterated, etc.) are community variants with refusals removed. Both automatically download the vision and acceleration companions.
- **Can I run a model that is bigger than my VRAM?**
  For MoE models, yes: the part that does not fit is placed in system RAM, which is slower. The preset wizard tells you whether it fits fully, runs but slower, or will not fit at all.
- **How do I fully quit?**
  Closing the main window minimizes to the system tray by default. Use **Quit Application** in the tray menu to exit; run `stop.bat` to force-stop any leftover inference server.

## Highlights

- **Self-Contained Embedded Python 3.11.9 Auto-Bootstrapper**: `start.bat` provisions an isolated Windows embedded Python 3.11.9 runtime under `<DataDir>\runtime\python\` and installs `PySide6-Essentials` automatically with zero system Python dependency.
- **Portable Release ZIP Builder**: `scripts/build_portable_release.py` packages the launcher and optional pre-bootstrapped runtime into a distributable ZIP with normalized relative `python311._pth` entries (`..\..\src`).
- **Native Windows 11 Desktop UI**: Qt 6 interface with dark/light DWM titlebar synchronization, CN/EN bilingual toggle, and full `QSystemTrayIcon` system tray support (minimize-to-tray, show/hide, quick start/stop, exit).
- **Preset-First Ultra-Clean Home Page (`core/presets.py` + `PresetEditorDialog`)**:
  - Pick a preset and launch in one click: each card shows only **Model (Quant)**, **GPUs**, **Parallel Mode**, and **Context (KV) × Slots**, with **Start/Stop** and **Edit** buttons (plus a compact live log drawer).
  - Running presets lock their **Edit** button to prevent mid-flight changes; starting a different preset prompts confirmation to stop the currently running preset first.
  - All detailed RDNA-Boosts knobs (`-cmoe`, `-lme`, heatmaps, MTP, KV quant, tensor split, live VRAM/RAM budget, CLI preview) live inside the modal **Edit Preset** dialog. Starter presets are auto-generated from installed models.
- **Built-in Windows ROCm/HIP Self-Build Center (One-Click Auto-Build + Collapsible Advanced)**:
  - The First-Run Setup Wizard and Build Center both default to **zero-jargon One-Click Auto-Build** (plain-language GPU & environment status + one **Sync & Build Latest** button driving the 4-stage sync → patch → compile → package & activate flow, while already-present local models are detected automatically in Wizard Step 2).
  - Expert controls (`gfx*` architecture checkboxes, Shape A/B details, `GGML_HIP_*` CMake flags, `wip/` & local `.patch` list, manual source sync, and the full 7-row toolchain path table) live inside a default-collapsed **Advanced Build Options** panel. Importing an existing local `bin/` folder remains available as an optional secondary button.
  - **Zero-VRAM DXGI AMD GPU Auto-Detection (`hardware/gpu_detect.py`)**: Automatically identifies local AMD GPUs (`gfx1201`, `gfx1200`, `gfx1100`, `gfx1101`, `gfx1102`, `gfx1151`, `gfx1150`) before `llama-server.exe` is ever built, pre-checks target arch(es), and explains why **Windows 2–3 mixed-arch setups** (e.g. R9700 + RX 7800 XT) default to **Shape A combined single library** (`-DAMDGPU_TARGETS="gfx1201;gfx1101"`, safely below the ~2 GiB TLS link ceiling at 4–5 arches and avoiding the Windows `CXX_IS_HIPCC` `ggml-multi-ar.dll` skip).
  - Toolchain health checks covering isolated Python ROCm SDK (`<DataDir>\toolchain\python`, or an explicitly configured developer ROCm Python; `_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries*`), CMake, Ninja, Git, and Windows Kits `mt.exe` / `rc.exe`.
  - Upstream sync with `release.json` SHA-256 verification and deterministic `git am` block patch application (`00xx` -> `03xx`).
  - Shape A (single-arch or Windows 2–3 mixed-arch combined) and Shape B (4+ arch split / non-Windows multi-arch) CMake/Ninja build planning with versioned snapshots and optional plug-and-play local `bin/` import.
  - Priority-preserving ROCm DLL validation (SHA-256) and mandatory `rocblas/library/` + `hipblaslt/library/` bundling.
- **Curated Model Catalog & Mandatory MTP/DFlash2/mmproj Bundling (`models/catalog.py`)**:
  - Built-in catalog for **`Qwen4-35B-A3B`**, **`Qwen3.8-27B`**, **`Qwen3.8-Flash-Next`**, and **`Muse-Glimmer-1.5-30B`** (dense `muse-glimmer`), each offering **Official** and **Uncensored / Heretic / Abliterated** editions and quantization selection.
  - Whenever an edition (curated or custom Hugging Face repo) provides `mmproj`, `mtp`, or `dflash2`, the required companion attachments are **always bundled automatically** (no skip toggle). `dflash-*.gguf` is treated strictly as DFlash2 (`--spec-type draft-dflash2`), never as MTP or a main model, and standalone `-LoRA.gguf` adapters are excluded from main model selection. Multiple draft/mmproj quants present selector dropdowns with live combined download size preview.
  - Live Hugging Face repository browser (`owner/repo`) parsing single/sharded `.gguf` files and sibling `mtp` / `dflash2` / `mmproj` attachments from any public repo.
  - Pure-stdlib resumable downloader (`models/downloader.py`) supporting HTTP `Range` pause/resume/cancel, atomic `.part` promotion, mirror selection (`https://huggingface.co` / `https://hf-mirror.com`), and opt-in proxy support. Downloads land in `<DataDir>\models\<subdir>\` and are scanned automatically.
- **First-Class RDNA-Boosts Runtime Controls**:
  - Dynamic MoE expert cache (`-cmoe`, `-lme auto|mirror|<GiB>` non-swappable host RAM, `MOE_EXPERT_HEATMAP` mode switch + `MOE_EXPERT_HEATMAP_DIR`, `MOE_EXPERT_SEED`) and classic `-ncmoe` (hidden/suppressed for dense models).
  - MTP speculative decoding (`--spec-type draft-mtp` / `draft-mtp-adaptive` + `-md`) and explicit DFlash2 speculative decoding (`--spec-type draft-dflash2 -md <path>`, optional `--spec-draft-n-max 1..15`, never emitted together with MTP or legacy `--draft-max`).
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

### Headless Automation CLI (JSON)

Full reference and PowerShell A/B examples: [docs/CLI-AUTOMATION.md](docs/CLI-AUTOMATION.md).

```bat
set PYTHONPATH=src
python -m rdna_launcher --selftest --data-dir .local-data
python -m rdna_launcher --check-toolchain --data-dir .local-data
python -m rdna_launcher --info --data-dir .local-data
python -m rdna_launcher --stop-server
```

```powershell
$env:PYTHONPATH = "src"
# 1. Pure-CPU config recommendation (zero VRAM allocation)
python -m rdna_launcher auto-fit --model D:\Models\model.gguf --engine-dir D:\Engines\bin --devices 0,1 --ctx 32768 --slots 1 --json

# 2. Detached server lifecycle (survives CLI exit, probes loaded DLL SHA-256)
python -m rdna_launcher server start --data-dir .local-data --engine-dir D:\Engines\bin --model D:\Models\model.gguf --port 8080 --json
python -m rdna_launcher server status --data-dir .local-data --port 8080 --tail 40 --json
python -m rdna_launcher server stop --data-dir .local-data --port 8080 --timeout 10 --json

# 3. One-shot managed or attached smoke test (concurrent SSE TTFT, hashes, 0-residue shutdown)
python -m rdna_launcher smoke --engine-dir D:\Engines\bin --model D:\Models\model.gguf --concurrency 2 --max-tokens 64 --stream --json
python -m rdna_launcher smoke --attach-port 8080 --concurrency 1 --endpoint completion --no-stream --json
```

## External Model Directory Structure (Secondary)

Downloaded models are stored under `<DataDir>\models\` and indexed automatically. If you already have GGUF files elsewhere, attach an external directory as a secondary source (zero copy — original files are never modified or deleted).

Supported layouts (scanned up to 3 levels deep):

```text
MyModels/
├── Qwen4-35B-A3B-Official/                  # Recommended: one subfolder per model
│   ├── Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
│   ├── Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf
│   ├── Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf
│   ├── mtp-Qwen4-35B-A3B-Q8_0.gguf          # Auto-paired MTP draft model
│   └── mmproj-Qwen4-35B-A3B-Q8_0.gguf       # Auto-paired vision projector
├── Qwen3.8-27B-Q4_K_M.gguf                  # Flat .gguf files also supported
└── mmproj-Qwen3.8-27B-BF16.gguf             # Matched by filename stem tokens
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
│   ├── models/                  # GGUF v3 parser, curated HF catalog, Range downloader, scanner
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
