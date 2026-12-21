from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rdna_launcher.core.settings import LauncherSettings, load_settings, save_settings
from rdna_launcher.paths import ENV_DATA_DIR, resolve_paths


class TestPathsAndSettings(unittest.TestCase):
    def test_resolve_paths_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            with mock.patch.dict(os.environ, {ENV_DATA_DIR: td1}, clear=False):
                # CLI beats env var
                p_cli = resolve_paths(cli_data_dir=td2)
                self.assertEqual(p_cli.data_dir, Path(td2).resolve())
                # Env var beats default
                p_env = resolve_paths()
                self.assertEqual(p_env.data_dir, Path(td1).resolve())
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(ENV_DATA_DIR, None)
                p_def = resolve_paths()
                self.assertEqual(p_def.data_dir, (p_def.repo_root / ".local-data").resolve())

    def test_ensure_dirs_creates_layout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = resolve_paths(cli_data_dir=td)
            paths.ensure_dirs()
            for sub in (
                paths.config_dir,
                paths.python_dir,
                paths.repos_dir,
                paths.builds_dir,
                paths.models_dir,
                paths.heatmaps_dir,
                paths.logs_dir,
            ):
                self.assertTrue(sub.is_dir(), f"missing dir: {sub}")

    def test_settings_defaults_and_atomic_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "config" / "settings.json"
            defaults = load_settings(cfg_file)
            self.assertEqual(defaults.model_roots, [])
            self.assertEqual(defaults.language, "zh")
            self.assertEqual(defaults.theme, "dark")
            self.assertTrue(defaults.minimize_to_tray)
            self.assertFalse(defaults.proxy_enabled)
            self.assertEqual(defaults.proxy_url, "")
            self.assertEqual(defaults.effective_proxy(), "")
            self.assertEqual(defaults.download_mirror, "https://huggingface.co")

            custom = LauncherSettings(
                model_roots=[str(Path(td) / "models")],
                active_build_id="rb-001",
                custom_bin_dirs=[str(Path(td) / "bin")],
                language="en",
                theme="light",
                minimize_to_tray=False,
                start_minimized=True,
                proxy_enabled=True,
                proxy_url="http://example.invalid:3128",
                download_mirror="https://hf-mirror.com",
                server_host="0.0.0.0",
                server_port=9090,
                last_run_config={"context_size": 65536},
            )
            save_settings(cfg_file, custom)
            loaded = load_settings(cfg_file)
            self.assertEqual(loaded.language, "en")
            self.assertEqual(loaded.theme, "light")
            self.assertEqual(loaded.server_port, 9090)
            self.assertEqual(loaded.effective_proxy(), "http://example.invalid:3128")
            self.assertEqual(loaded.download_mirror, "https://hf-mirror.com")
            self.assertEqual(loaded.last_run_config["context_size"], 65536)

    def test_settings_normalize_invalid_values(self) -> None:
        s = LauncherSettings(language="fr", theme="neon", server_port=99999, proxy_enabled=False, proxy_url="http://x:1")
        s.normalize()
        self.assertEqual(s.language, "zh")
        self.assertEqual(s.theme, "dark")
        self.assertEqual(s.server_port, 8080)
        self.assertEqual(s.effective_proxy(), "")

    def test_corrupt_settings_falls_back_to_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "settings.json"
            cfg_file.write_text("{not valid json", encoding="utf-8")
            loaded = load_settings(cfg_file)
            self.assertEqual(loaded.server_port, 8080)


if __name__ == "__main__":
    unittest.main()
