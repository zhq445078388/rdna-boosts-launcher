# Contributing to RDNA-Boosts Launcher

Thank you for contributing! This document outlines development setup, coding boundaries, verification commands, and pull request requirements.

## Development Setup

1. Clone the repository and use Python 3.11+ (or the isolated embedded runtime provisioned under `.local-data/runtime/python/` by running `start.bat`).
2. Core backend tests and CLI checks require **no third-party packages**.
3. To run GUI tests locally, install `PySide6-Essentials` (see `requirements-gui.txt`):

```bat
python -m pip install -r requirements-gui.txt
```

## Coding Standards & Hard Boundaries

- **Pure-stdlib core vs `gui/` boundary**: Everything under `src/rdna_launcher/` **except** `src/rdna_launcher/gui/` must import only Python 3.11+ standard library modules. Third-party GUI packages (`PySide6`) belong strictly inside `src/rdna_launcher/gui/`.
- **Single-backend purity**: RDNA-Boosts Launcher targets self-compiled **RDNA-Boosts (Windows ROCm/HIP `llama.cpp`)** only. Do not add unrelated backend downloaders, Vulkan/CUDA runners, or WebUI/HTTP console servers.
- **Zero hardcoded machine paths or personal defaults**: Resolve all paths dynamically via `paths.py`, `__file__`, CLI arguments, or environment variables (`RDNA_LAUNCHER_DATA_DIR`). Never commit personal drive letters, usernames, or default proxy URLs.
- **Zero-VRAM passive checks**: Unit tests, CLI `--selftest`, device discovery (`--list-devices`), and telemetry probes (`D3DKMTQueryStatistics`) must never allocate GPU VRAM or launch model-loading `llama-server.exe`.
- **OSS repo cleanliness**: Do not commit `.gguf`, `.moe-heatmap`, `.dll`, `.exe`, `.pyd`, `.zip`, `.log`, local data directories, or internal workspace metadata.

## Verification Commands

Run the full CPU-only verification suite before opening a pull request:

```bat
REM 1. OSS privacy, hygiene & stdlib-import audit
python scripts/audit_oss_repo.py

REM 2. Syntax compilation check
python -m compileall -q src tests scripts

REM 3. Core tests with bare Python (GUI tests skip cleanly when PySide6 is absent)
set PYTHONPATH=src
python -m unittest discover -s tests

REM 4. Full test suite including offscreen Qt GUI tests (embedded or venv Python with PySide6)
set QT_QPA_PLATFORM=offscreen
.local-data\runtime\python\python.exe -m unittest discover -s tests -v

REM 5. Pure-CPU CLI self-test
python -m rdna_launcher --selftest --data-dir .local-data

REM 6. Portable release dry-run
python scripts/build_portable_release.py --dry-run
```

## Pull Request Checklist

- [ ] `python scripts/audit_oss_repo.py` exits `0` (`[PASS]`).
- [ ] All core tests pass with bare Python and GUI tests pass with `QT_QPA_PLATFORM=offscreen`.
- [ ] No new third-party imports were introduced outside `src/rdna_launcher/gui/`.
- [ ] No hardcoded paths, usernames, proxies, binaries, or logs are included in the diff.
- [ ] User-facing GUI strings are updated in both Chinese and English in `src/rdna_launcher/gui/i18n.py`.
- [ ] Documentation (`README.md`, `docs/`) is updated if CLI flags, build steps, or architecture changed.
