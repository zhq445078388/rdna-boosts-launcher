# Windows 11 ROCm/HIP Build Guide

This guide describes the Windows 11 toolchain, patch pipeline, build shapes, and runtime bundling required to self-compile **RDNA-Boosts** (`stew675/llama-cpp-rdna-boosts`) for **RDNA-Boosts Launcher**.

## 1. Prerequisites

In the launcher UI, click **Prepare Build Environment & Build** in the **Build Center** (or leave it checked in the First-Run Setup Wizard) to automatically download and install all missing components below into `<DataDir>\toolchain\`. Only **Visual Studio 2022 Build Tools** prompts once for Windows administrator (UAC) confirmation. You can override any download URL or PEP 503 index under **Settings → Advanced → Custom Download Sources** (both `http://` and `https://` are supported), and switch or roll back ROCm versions (default `10.0.0`, stable/nightly) from the **ROCm Version Management** card.

> **ROCm Isolation Policy**: The launcher **always uses its own ROCm installation** inside `<DataDir>\toolchain\python` and never scans or reuses system Python ROCm installations (this keeps the default `10.0.0` version pinned and ensures **ROCm Version Management** matches the compiler actually used). General tools such as Git, Visual Studio Build Tools, Windows SDK, and fallback CMake/Ninja can still be reused from the system. Developers who want to build with their own ROCm Python environment can explicitly set its `python.exe` path under **Settings → Advanced → Use my own ROCm (Developer Option)** (when set, the Build Center's **ROCm Version Management** is disabled).

If you prefer installing prerequisites manually, the launcher's Build Center probes these components automatically (`python -m rdna_launcher --check-toolchain --data-dir <DataDir>`):

1. **Python ROCm SDK wheels** (from AMD ROCm / TheRock, installed into `<DataDir>\toolchain\python` or the developer-specified ROCm Python):
   - `_rocm_sdk_core` — core runtime libraries and compiler tools
   - `_rocm_sdk_devel` — headers, CMake config files, and development libs
   - `_rocm_sdk_libraries*` — math libraries (`rocblas`, `hipblaslt`, etc.)
2. **CMake** and **Ninja** build generator.
3. **Git** (used for detached worktrees and `git am` patch application).
4. **Windows Kits (`mt.exe` and `rc.exe`)**: Required by Ninja Release linking on Windows for embedding resource manifests. The launcher probes Windows SDK directories automatically if they are not on `PATH`.
5. **Visual Studio Build Tools (MSVC)** compatible with your ROCm/HIP SDK.

## 2. Environment Hygiene (`ROCM_PATH` / `HIP_PATH`)

Stale system-wide `ROCM_PATH` or `HIP_PATH` environment variables can cause CMake to mix headers or libraries from a different ROCm installation instead of the selected `_rocm_sdk_devel` package.

Before running CMake configure manually, unset both variables (the launcher's `build_clean_cmake_env()` does this automatically):

```bat
set ROCM_PATH=
set HIP_PATH=
```

Pass the selected SDK prefixes explicitly via `CMAKE_PREFIX_PATH` in order:

```text
<rocm_sdk_devel>;<rocm_sdk_libraries*>;<rocm_sdk_core>
```

## 3. Patch Application (`release.json` + `git am`)

The Build Center applies patches strictly against a clean detached worktree checked out at `release.json`'s `base` commit SHA:

1. Verify every patch file's SHA-256 against `release.json`.
2. Order default block patches deterministically: **`00xx` ascending, then `03xx` ascending**.
3. Apply patches strictly via **`git am`** (never `git apply`, which can silently drop hunks).
4. Verify the resulting Git tree SHA when `release.json` provides `tree`.

> **Note on `rdna-boosts-all.patch`**: Upstream `rdna-boosts-all.patch` is a plain unified `git diff`, **not** a `git format-patch` mbox series. Use block mode (`patches/00xx` -> `03xx` with `git am`). The launcher detects plain unified diffs and rejects them early with a clear error.

## 4. Shape A vs. Shape B Builds

- **Shape A (single GPU architecture)** — recommended for a single card (e.g., `gfx1100`, `gfx1151`, or `gfx1201`):
  - Single CMake configure + Ninja build for one target architecture.
  - Fastest build time and simplest runtime layout.
- **Shape B (multi-architecture)** — per-architecture builds combined with a collective `ggml-multi-ar` target to stay under Windows' ~2 GiB TLS link ceiling:
  - Step 1: Configure and build each target architecture separately to emit `ggml-hip-<arch>.dll` (and `ggml-hip-arch.dll` when produced).
  - Step 2: Configure and build the collective `ggml-multi-ar` target with the union of `GPU_TARGETS` / `AMDGPU_TARGETS`.

> **Windows `ggml-multi-ar` note**: On unmodified upstream CMake on Windows, `CXX_IS_HIPCC=TRUE` gates `ggml-multi-ar` behind `NOT CXX_IS_HIPCC`, so Shape B cannot emit `ggml-multi-ar.dll` unless the CMake definition is patched or built with a compatible configuration. Prefer **Shape A** for single-GPU Windows setups.

## 5. Mandatory Runtime Bundling

Always ship the following alongside `llama-server.exe` in the same `bin/` directory (or snapshot):

1. **Priority-preserving ROCm runtime DLLs** (validated by SHA-256 — driver and TheRock DLLs such as `amdhip64_7.dll`, `amd_comgr.dll`, and `rocm_kpack.dll` can share misleading version strings).
2. **`rocblas/library/`** — version-matched Tensile/rocBLAS kernel library files.
3. **`hipblaslt/library/`** — version-matched hipBLASLt kernel library files.

Omitting `rocblas/library/` or `hipblaslt/library/` can cause `llama-server.exe` to hang or fail during comgr JIT compilation at startup.

## 6. Importing an Existing Build

If you already compiled RDNA-Boosts outside the launcher, open the **Build Center** and import your local `bin/` directory directly. The launcher runs PE/DLL import checks, SHA-256 validation, and verifies `rocblas/library/` + `hipblaslt/library/` without allocating GPU VRAM.

## 7. Runtime Notes for `r578+` Builds

- Use `-lme auto|mirror|<integer GiB>` for host-resident pinned MoE experts. Do **not** pass deprecated `--host-experts pool` alongside `-lme` (it forces `-lme <N>` back to `auto`).
- `MOE_EXPERT_HEATMAP` is a mode switch (`1`, `0`, or `load`), **not** a file path. Use `MOE_EXPERT_HEATMAP_DIR` to override the heatmap sidecar directory.
