from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_portable_release import build_release, normalize_portable_pth


class TestBootstrapAndPackaging(unittest.TestCase):
    def test_powershell_bootstrap_ast_syntax(self) -> None:
        ps = shutil.which("powershell")
        if not ps:
            self.skipTest("powershell not available")
        script = REPO_ROOT / "scripts" / "bootstrap_runtime.ps1"
        self.assertTrue(script.is_file())
        cmd = [
            ps,
            "-NoProfile",
            "-Command",
            (
                "$tokens=$null; $errors=$null; "
                f"[void][System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$tokens, [ref]$errors); "
                "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }"
            ),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0)
        self.assertEqual(res.returncode, 0, f"PS1 parse failed:\n{res.stdout}\n{res.stderr}")

    def test_powershell_test_pyimport_and_checkonly_no_throw(self) -> None:
        # P0-4 & P2-2 regression test: real PowerShell 5.1 execution with missing module
        ps = shutil.which("powershell")
        if not ps:
            self.skipTest("powershell not available")
        script = REPO_ROOT / "scripts" / "bootstrap_runtime.ps1"

        # 1. Run -CheckOnly against an empty data dir: returns exit 1 with valid JSON & pythonw_exists key
        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-CheckOnly", "-DataDir", td],
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            self.assertEqual(res.returncode, 1)
            data = json.loads(res.stdout)
            self.assertIn("pythonw_exists", data)
            self.assertFalse(data["python_exists"])
            self.assertFalse(data["pyside6_ready"])

        # 2. Directly invoke Test-PyImport under StrictMode + ErrorActionPreference=Stop against missing module
        ps_snippet = (
            "Set-StrictMode -Version Latest; $ErrorActionPreference = 'Stop'; "
            f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$null, [ref]$null); "
            "$fn = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Test-PyImport' }, $true); "
            "Invoke-Expression $fn.Extent.Text; "
            f"$ok = Test-PyImport -Exe '{sys.executable}' -ModuleName 'definitely_missing_mod_xyz_123'; "
            "if ($ok) { exit 2 } else { Write-Output 'RETURNED_FALSE'; exit 0 }"
        )
        res2 = subprocess.run([ps, "-NoProfile", "-Command", ps_snippet], capture_output=True, text=True, timeout=15.0)
        self.assertEqual(res2.returncode, 0, f"Test-PyImport threw in PS 5.1:\n{res2.stdout}\n{res2.stderr}")
        self.assertIn("RETURNED_FALSE", res2.stdout)

    def test_portable_pth_normalization_and_zip_rewrite(self) -> None:
        # P1-1 regression test
        old_pth = "python311.zip\n.\n#import site\nC:\\BuildMachine\\repo\\src\n"
        norm = normalize_portable_pth(old_pth)
        self.assertIn(r"..\..\src", norm)
        self.assertIn("import site", norm)
        self.assertNotIn("BuildMachine", norm)
        self.assertNotIn("#import site", norm)

        with tempfile.TemporaryDirectory() as td:
            rt = Path(td) / "rt"
            rt.mkdir()
            (rt / "python.exe").write_bytes(b"fake")
            (rt / "python311._pth").write_text(old_pth, encoding="utf-8")
            out_zip = Path(td) / "portable.zip"
            build_release(out_zip, repo_root=REPO_ROOT, runtime_dir=rt, dry_run=False)
            with zipfile.ZipFile(out_zip, "r") as zf:
                bundled_pth = zf.read("runtime/python/python311._pth").decode("utf-8")
                self.assertIn(r"..\..\src", bundled_pth)
                self.assertNotIn("BuildMachine", bundled_pth)

    def test_build_portable_release_dry_run(self) -> None:
        script = REPO_ROOT / "scripts" / "build_portable_release.py"
        res = subprocess.run(
            [sys.executable, str(script), "--dry-run"],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        self.assertEqual(res.returncode, 0, f"dry-run failed:\n{res.stderr}")
        self.assertIn("start.bat", res.stdout)
        self.assertIn("stop.bat", res.stdout)
        self.assertIn("src/rdna_launcher/main.py", res.stdout)
        self.assertNotIn(".git/", res.stdout)
        self.assertNotIn(".local-data/", res.stdout)

    def test_cli_selftest_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT / "src")
            res = subprocess.run(
                [sys.executable, "-m", "rdna_launcher", "--selftest", "--data-dir", td],
                capture_output=True,
                text=True,
                env=env,
                timeout=20.0,
            )
            self.assertEqual(res.returncode, 0, f"selftest failed:\n{res.stdout}\n{res.stderr}")
            self.assertIn('"ok": true', res.stdout.lower())

    def test_zero_hardcoded_paths_or_legacy_backends(self) -> None:
        forbidden = [
            r"[A-Za-z]:[\\/]Users[\\/]",
            r"\bstrata\b",
            r"127\.0\.0\.1:7897",
            r"http_server\.py",
            r"webui\.py",
        ]
        pat = re.compile("|".join(forbidden), re.IGNORECASE)
        hits: list[str] = []
        for scan_root in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
            for path in scan_root.rglob("*"):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                if path.suffix.lower() not in (".py", ".ps1", ".bat", ".txt", ".md"):
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                m = pat.search(text)
                if m:
                    hits.append(f"{path.relative_to(REPO_ROOT)}: {m.group(0)}")
        self.assertEqual(hits, [], f"Forbidden tokens found: {hits}")

    def test_audit_oss_repo_passes(self) -> None:
        script = REPO_ROOT / "scripts" / "audit_oss_repo.py"
        self.assertTrue(script.is_file())
        res = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        self.assertEqual(res.returncode, 0, f"audit_oss_repo.py failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("[PASS]", res.stdout)
        self.assertNotIn("[FAIL]", res.stdout)


if __name__ == "__main__":
    unittest.main()
