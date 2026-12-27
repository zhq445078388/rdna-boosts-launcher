"""Offline unit tests for toolchain_installer, toolchain wiring, and portable exclusions.

All network I/O, subprocess calls, and Windows ShellExecuteExW invocations are mocked.
Never accesses the network, never triggers UAC, never modifies system state.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_portable_release import build_release
from rdna_launcher.builder import patches as patches_mod
from rdna_launcher.builder import toolchain as toolchain_mod
from rdna_launcher.builder import toolchain_installer as ti
from rdna_launcher.builder.toolchain import (
    ToolchainReport,
    build_clean_cmake_env,
    detect_toolchain,
)


class _FakeHTTPResponse:
    def __init__(
        self,
        body: bytes,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        self._headers = dict(headers or {})
        if "Content-Length" not in self._headers:
            self._headers["Content-Length"] = str(len(body))

    class _Headers(dict):
        def get_content_charset(self) -> str:
            return "utf-8"

    @property
    def headers(self) -> _Headers:
        return self._Headers(self._headers)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def read1(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        self._buf.close()


def _make_zip(path: Path, files: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, data in files.items():
            zf.writestr(arc, data)
    return path


def _make_disk_report(
    root: Path | str,
    *,
    rocm: bool = False,
    vs: bool = False,
    git: bool = False,
    cmake_ninja: bool = False,
    ready: bool = False,
) -> ToolchainReport:
    base = Path(root) / "_disk_tc"
    base.mkdir(parents=True, exist_ok=True)
    kw: dict[str, object] = {"ready": ready}
    if rocm:
        core = base / "core"
        devel = base / "devel"
        core.mkdir(exist_ok=True)
        devel.mkdir(exist_ok=True)
        py = ti.toolchain_python_exe(root)
        py.parent.mkdir(parents=True, exist_ok=True)
        clang = base / "clang.exe"
        clangxx = base / "clang++.exe"
        for f in (py, clang, clangxx):
            f.write_bytes(b"fake")
        kw.update(
            rocm_python=str(py),
            rocm_sdk_core=str(core),
            rocm_sdk_devel=str(devel),
            clang=str(clang),
            clangxx=str(clangxx),
        )
    if vs:
        vcvars = base / "vcvars64.bat"
        mt = base / "mt.exe"
        rc = base / "rc.exe"
        for f in (vcvars, mt, rc):
            f.write_bytes(b"fake")
        kw.update(vcvars64=str(vcvars), mt_exe=str(mt), rc_exe=str(rc))
    if git:
        git_exe = base / "git.exe"
        git_exe.write_bytes(b"fake")
        kw["git"] = str(git_exe)
    if cmake_ninja:
        cmake = base / "cmake.exe"
        ninja = base / "ninja.exe"
        cmake.write_bytes(b"fake")
        ninja.write_bytes(b"fake")
        kw.update(cmake=str(cmake), ninja=str(ninja))
    return ToolchainReport(**kw)


class TestPlanToolchainInstall(unittest.TestCase):
    def test_all_missing_plans_every_component_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report = ToolchainReport()
            with mock.patch.object(ti, "query_free_disk_bytes", return_value=50 * 1024**3):
                plan = ti.plan_toolchain_install(td, report=report, gpu_archs=["gfx1201", "GFX1201"])
            self.assertEqual([c.id for c in plan.components], list(ti.INSTALL_ORDER))
            self.assertEqual([c.id for c in plan.pending_components], list(ti.INSTALL_ORDER))
            self.assertEqual(plan.gpu_archs, ["gfx1201"])
            self.assertEqual(plan.rocm_version, "10.0.0")
            self.assertTrue(plan.requires_admin)
            self.assertTrue(plan.disk_space_ok)
            self.assertGreater(plan.total_download_bytes, 0)
            self.assertGreater(plan.total_disk_bytes, 0)

    def test_all_detected_skips_everything_and_no_admin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report = _make_disk_report(td, rocm=True, vs=True, git=True, cmake_ninja=True, ready=True)
            plan = ti.plan_toolchain_install(td, report=report, gpu_archs=["gfx1201"])
            self.assertEqual(plan.pending_components, [])
            self.assertFalse(plan.requires_admin)
            self.assertEqual(plan.total_download_bytes, 0)
            self.assertEqual(plan.total_disk_bytes, 0)
            for comp in plan.components:
                self.assertTrue(comp.already_installed)
                self.assertEqual(comp.skip_reason, "detected")

    def test_partial_detected_and_low_disk_space(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report = _make_disk_report(td, git=True, vs=True)
            with mock.patch.object(ti, "query_free_disk_bytes", return_value=100 * 1024 * 1024):
                plan = ti.plan_toolchain_install(td, report=report, gpu_archs=["gfx1100"])
            self.assertEqual(
                [c.id for c in plan.pending_components],
                ["toolchain_python", "cmake_ninja", "rocm_sdk"],
            )
            self.assertFalse(plan.requires_admin)
            self.assertFalse(plan.disk_space_ok)


class TestResumableDownload(unittest.TestCase):
    def test_range_resume_from_part_file_with_proxy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "archive.zip"
            part = dest.with_name(dest.name + ".part")
            meta = dest.with_name(dest.name + ".part.meta.json")
            part.write_bytes(b"HELLO_")
            meta.write_text(
                json.dumps({
                    "url": ti.DEFAULT_PYTHON_EMBED_URL,
                    "etag": '"v1"',
                    "last_modified": "Mon, 01 Jan 2026 00:00:00 GMT",
                    "total_bytes": 12,
                }),
                encoding="utf-8",
            )
            seen_headers: list[dict[str, str]] = []
            seen_proxies: list[str] = []

            class _FakeOpener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    seen_headers.append(dict(req.header_items()))
                    return _FakeHTTPResponse(
                        b"WORLD!",
                        status=206,
                        headers={
                            "Content-Range": "bytes 6-11/12",
                            "Content-Length": "6",
                            "ETag": '"v1"',
                            "Accept-Ranges": "bytes",
                        },
                    )

            def _fake_opener(proxy: str) -> _FakeOpener:
                seen_proxies.append(proxy)
                return _FakeOpener()

            progress_events: list[tuple[int, int]] = []
            with mock.patch.object(ti, "_build_opener", side_effect=_fake_opener):
                out = ti.download_file_resumable(
                    ti.DEFAULT_PYTHON_EMBED_URL,
                    dest,
                    proxy_url="proxy.local:8080",
                    expected_bytes=12,
                    progress_cb=lambda d, t: progress_events.append((d, t)),
                )

            self.assertEqual(out, dest)
            self.assertEqual(dest.read_bytes(), b"HELLO_WORLD!")
            self.assertFalse(part.exists())
            self.assertFalse(meta.exists())
            self.assertEqual(seen_proxies, ["proxy.local:8080"])
            self.assertEqual(seen_headers[0].get("Range"), "bytes=6-")
            self.assertTrue(progress_events)
            self.assertEqual(progress_events[-1], (12, 12))


class TestMinGitAndPythonInstall(unittest.TestCase):
    def test_resolve_mingit_release_without_sha_returns_empty_digest(self) -> None:
        release_json = json.dumps({
            "body": "No checksums listed here.",
            "assets": [
                {
                    "name": "MinGit-2.47.1-64-bit.zip",
                    "browser_download_url": ti.MINGIT_RELEASES_API_URL,
                    "size": 12345,
                }
            ],
        })
        with mock.patch.object(ti, "_http_get_text", return_value=release_json):
            res = ti.resolve_mingit_release()
        self.assertEqual(
            res,
            ("MinGit-2.47.1-64-bit.zip", ti.MINGIT_RELEASES_API_URL, 12345, ""),
        )

    def test_install_flow_skips_powershell_and_hashing(self) -> None:
        import inspect
        from rdna_launcher import builder as builder_pkg

        for removed in (
            "verify_authenticode_microsoft",
            "parse_mingit_sha256",
            "DEFAULT_PYTHON_EMBED_SHA256",
            "ChecksumMismatchError",
        ):
            self.assertFalse(hasattr(ti, removed), f"{removed} should be removed from toolchain_installer")
            self.assertFalse(hasattr(builder_pkg, removed), f"{removed} should be removed from builder")
        self.assertFalse(hasattr(ti.InstallerConfig(), "python_embed_sha256"))
        self.assertNotIn("expected_sha256", inspect.signature(ti.download_file_resumable).parameters)

        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            mingit_zip = _make_zip(dd / "src_mingit.zip", {"cmd/git.exe": b"fake-git"})
            py_zip = _make_zip(
                dd / "src_py.zip",
                {"python.exe": b"fake-py", "python311._pth": b"python311.zip\n.\n#import site\n"},
            )
            release_json = json.dumps({
                "body": "Release notes without hashes.",
                "assets": [
                    {
                        "name": "MinGit-2.47.1-64-bit.zip",
                        "browser_download_url": ti.MINGIT_RELEASES_API_URL,
                        "size": mingit_zip.stat().st_size,
                    }
                ],
            })

            def _fake_dl(url: str, dest: Path, **_kw: object) -> Path:
                Path(dest).parent.mkdir(parents=True, exist_ok=True)
                if "MinGit" in str(dest):
                    Path(dest).write_bytes(mingit_zip.read_bytes())
                elif "python-" in str(dest):
                    Path(dest).write_bytes(py_zip.read_bytes())
                elif "get-pip.py" in str(dest):
                    Path(dest).write_bytes(b"# fake get-pip\n")
                else:
                    Path(dest).write_bytes(b"fake-vs-exe")
                return Path(dest)

            seen_run_cmds: list[list[str]] = []

            def _fake_subprocess_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                seen_run_cmds.append(list(cmd))
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

            full_plan = ti.plan_toolchain_install(dd, report=ToolchainReport(), gpu_archs=["gfx1201"])
            for c in full_plan.components:
                if c.id in ("cmake_ninja", "rocm_sdk"):
                    c.already_installed = True
                    c.skip_reason = "detected"

            vs_ready = _make_disk_report(dd, vs=True)
            with (
                mock.patch.object(ti, "_http_get_text", return_value=release_json),
                mock.patch.object(ti, "download_file_resumable", side_effect=_fake_dl),
                mock.patch.object(ti, "_run_subprocess", return_value=(0, "ok")),
                mock.patch.object(ti, "_shell_execute_runas", return_value=0) as mock_runas,
                mock.patch.object(ti, "detect_toolchain", return_value=vs_ready),
                mock.patch.object(ti.subprocess, "run", side_effect=_fake_subprocess_run),
                mock.patch.object(hashlib, "sha256", side_effect=AssertionError("hashlib.sha256 must not be called")),
            ):
                res = ti.install_toolchain(full_plan)

            self.assertEqual(res.status, "succeeded")
            self.assertEqual(res.completed_components, ["mingit", "toolchain_python", "vs_buildtools"])
            mock_runas.assert_called_once()
            for cmd in seen_run_cmds:
                self.assertFalse(
                    any("powershell" in str(arg).lower() for arg in cmd),
                    f"PowerShell must not be called during install: {cmd}",
                )

    def test_checkpoint_resume_skips_completed_and_runs_remaining(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            ti.save_install_state(
                dd,
                {
                    "completed_components": ["mingit", "toolchain_python"],
                },
            )
            git_exe = ti.toolchain_git_exe(dd)
            git_exe.parent.mkdir(parents=True, exist_ok=True)
            git_exe.write_bytes(b"fake-git")
            py_exe = ti.toolchain_python_exe(dd)
            py_exe.parent.mkdir(parents=True, exist_ok=True)
            py_exe.write_bytes(b"fake")

            report = _make_disk_report(dd, vs=True)
            ok_py = subprocess.CompletedProcess(args=[str(py_exe)], returncode=0, stdout="", stderr="")
            with mock.patch.object(ti.subprocess, "run", return_value=ok_py):
                plan = ti.plan_toolchain_install(dd, report=report, gpu_archs=["gfx1201"])
            self.assertEqual([c.id for c in plan.pending_components], ["cmake_ninja", "rocm_sdk"])

            executed_cmds: list[list[str]] = []
            rocm_installed = {"done": False}

            def _fake_subproc(cmd: list[str], **_kw: object) -> tuple[int, str]:
                executed_cmds.append(list(cmd))
                if "cmake" in cmd and "ninja" in cmd:
                    scripts = ti.toolchain_python_dir(dd) / "Scripts"
                    scripts.mkdir(parents=True, exist_ok=True)
                    (scripts / ("cmake.exe" if os.name == "nt" else "cmake")).write_bytes(b"fake")
                    (scripts / ("ninja.exe" if os.name == "nt" else "ninja")).write_bytes(b"fake")
                if "init" in cmd:
                    rocm_installed["done"] = True
                return 0, "ok"

            def _fake_detect(**_kw: object) -> ToolchainReport:
                if rocm_installed["done"]:
                    return _make_disk_report(dd, rocm=True)
                return ToolchainReport()

            with (
                mock.patch.object(ti.subprocess, "run", return_value=ok_py),
                mock.patch.object(ti, "_run_subprocess", side_effect=_fake_subproc),
                mock.patch.object(ti, "detect_toolchain", side_effect=_fake_detect),
            ):
                res = ti.install_toolchain(plan, proxy_url="proxy.local:9000")

            self.assertEqual(res.status, "succeeded")
            self.assertEqual(res.skipped_components, ["mingit", "toolchain_python", "vs_buildtools"])
            self.assertEqual(res.completed_components, ["cmake_ninja", "rocm_sdk"])
            self.assertEqual(len(executed_cmds), 3)
            self.assertIn("cmake", executed_cmds[0])
            self.assertIn("ninja", executed_cmds[0])
            self.assertIn("--proxy", executed_cmds[0])
            self.assertIn("rocm[libraries,devel,device-gfx1201]==10.0.0", executed_cmds[1])
            self.assertIn(ti.ROCM_STABLE_INDEX_URL, executed_cmds[1])
            self.assertIn(ti.PYPI_SIMPLE_URL, executed_cmds[1])
            self.assertIn("init", executed_cmds[2])

            saved = ti.load_install_state(dd)
            self.assertIn("cmake_ninja", saved["completed_components"])
            self.assertIn("rocm_sdk", saved["completed_components"])
            self.assertEqual(saved["rocm_version"], "10.0.0")

    def test_embed_python_enables_import_site_without_repo_src(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            py_dir = Path(td) / "python"
            py_dir.mkdir()
            pth = py_dir / "python311._pth"
            pth.write_text("python311.zip\n.\n#import site\n", encoding="utf-8")
            ti._enable_embed_python_site(py_dir)
            text = pth.read_text(encoding="utf-8")
            self.assertIn("import site", text)
            self.assertNotIn("#import site", text)
            self.assertNotIn("src", text)


class TestVsBuildToolsAndCancel(unittest.TestCase):
    def _plan_vs_only(self, dd: Path) -> ti.InstallPlan:
        report = _make_disk_report(dd, rocm=True, cmake_ninja=True, git=True)
        return ti.plan_toolchain_install(dd, report=report, gpu_archs=["gfx1201"])

    def _fake_download(self, _url: str, dest: Path, **_kw: object) -> Path:
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(b"fake-vs-installer")
        return Path(dest)

    def test_uac_denied_1223_returns_uac_cancelled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            plan = self._plan_vs_only(dd)
            prompts: list[str] = []

            with (
                mock.patch.object(ti, "download_file_resumable", side_effect=self._fake_download),
                mock.patch.object(
                    ti,
                    "_shell_execute_runas",
                    side_effect=ti.UacCancelledError("User cancelled UAC (1223)"),
                ),
            ):
                res = ti.install_toolchain(plan, admin_prompt_cb=lambda key: (prompts.append(key), True)[1])

            self.assertEqual(prompts, ["toolchain.uac.vs_buildtools"])
            self.assertEqual(res.status, "uac_cancelled")
            self.assertTrue(res.uac_cancelled)
            self.assertEqual(res.failed_component, "vs_buildtools")
            self.assertNotIn("vs_buildtools", ti.load_install_state(dd)["completed_components"])

    def test_shell_execute_ex_w_error_1223_maps_to_uac_cancelled(self) -> None:
        if os.name != "nt":
            self.skipTest("Win32 ShellExecuteExW test requires Windows")
        fake_shell32 = mock.MagicMock()
        fake_shell32.ShellExecuteExW.return_value = 0
        fake_kernel32 = mock.MagicMock()
        with (
            mock.patch.object(ti.ctypes, "WinDLL", side_effect=[fake_shell32, fake_kernel32]),
            mock.patch.object(ti.ctypes, "get_last_error", return_value=ti.ERROR_CANCELLED),
        ):
            with self.assertRaises(ti.UacCancelledError):
                ti._shell_execute_runas(Path("C:/fake/vs_BuildTools.exe"), "--passive")

    def test_vs_exit_code_0_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            plan = self._plan_vs_only(dd)
            vs_ready = _make_disk_report(dd, vs=True)
            with (
                mock.patch.object(ti, "download_file_resumable", side_effect=self._fake_download),
                mock.patch.object(ti, "_shell_execute_runas", return_value=0),
                mock.patch.object(ti, "detect_toolchain", return_value=vs_ready),
            ):
                res = ti.install_toolchain(plan)
            self.assertEqual(res.status, "succeeded")
            self.assertFalse(res.reboot_required)
            self.assertIn("vs_buildtools", res.completed_components)

    def test_vs_exit_code_3010_marks_reboot_required(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            plan = self._plan_vs_only(dd)
            with (
                mock.patch.object(ti, "download_file_resumable", side_effect=self._fake_download),
                mock.patch.object(ti, "_shell_execute_runas", return_value=3010),
            ):
                res = ti.install_toolchain(plan)
            self.assertEqual(res.status, "succeeded_reboot_required")
            self.assertTrue(res.reboot_required)
            self.assertIn("vs_buildtools", res.completed_components)
            self.assertTrue(ti.load_install_state(dd)["reboot_required"])

    def test_vs_exit_code_nonzero_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            plan = self._plan_vs_only(dd)
            with (
                mock.patch.object(ti, "download_file_resumable", side_effect=self._fake_download),
                mock.patch.object(ti, "_shell_execute_runas", return_value=1603),
            ):
                res = ti.install_toolchain(plan)
            self.assertEqual(res.status, "failed")
            self.assertEqual(res.failed_component, "vs_buildtools")
            self.assertIn("1603", res.error)

    def test_cancel_event_stops_installation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            plan = ti.plan_toolchain_install(dd, report=ToolchainReport(), gpu_archs=["gfx1201"])
            cancel_ev = threading.Event()
            cancel_ev.set()
            res = ti.install_toolchain(plan, cancel_event=cancel_ev)
            self.assertEqual(res.status, "cancelled")
            self.assertTrue(res.cancelled)
            self.assertEqual(res.completed_components, [])


class TestRocmVersionManagement(unittest.TestCase):
    SAMPLE_PEP503_HTML = """<!DOCTYPE html>
    <html><body>
      <a href="rocm-7.1.0.tar.gz#sha256=aaa">rocm-7.1.0.tar.gz</a>
      <a href="rocm-10.0.0.tar.gz#sha256=bbb">rocm-10.0.0.tar.gz</a>
      <a href="rocm-10.1.0a20261220.tar.gz">rocm-10.1.0a20261220.tar.gz</a>
      <a href="rocm-10.2.0.dev0.tar.gz">rocm-10.2.0.dev0.tar.gz</a>
      <a href="rocm-10.1.0rc1-py3-none-any.whl">rocm-10.1.0rc1-py3-none-any.whl</a>
      <a href="rocm-9.2.1.tar.gz">rocm-9.2.1.tar.gz</a>
      <a href="rocm-10.0.0-py3-none-any.whl">rocm-10.0.0-py3-none-any.whl</a>
    </body></html>
    """

    def test_pep503_parse_stable_filters_prereleases_and_sorts_desc(self) -> None:
        versions = ti.parse_pep503_versions(self.SAMPLE_PEP503_HTML, include_prerelease=False)
        self.assertEqual(versions, ["10.0.0", "9.2.1", "7.1.0"])

    def test_pep503_parse_nightly_includes_prereleases_and_sorts_desc(self) -> None:
        versions = ti.parse_pep503_versions(self.SAMPLE_PEP503_HTML, include_prerelease=True)
        self.assertEqual(
            versions,
            ["10.2.0.dev0", "10.1.0rc1", "10.1.0a20261220", "10.0.0", "9.2.1", "7.1.0"],
        )

    def test_list_rocm_versions_routes_channels(self) -> None:
        seen_urls: list[str] = []

        def _fake_get(url: str, **_kw: object) -> str:
            seen_urls.append(url)
            return self.SAMPLE_PEP503_HTML

        with mock.patch.object(ti, "_http_get_text", side_effect=_fake_get):
            stable = ti.list_rocm_versions("stable")
            nightly = ti.list_rocm_versions("nightly")

        self.assertEqual(stable, ["10.0.0", "9.2.1", "7.1.0"])
        self.assertIn("10.1.0a20261220", nightly)
        self.assertTrue(seen_urls[0].startswith(ti.ROCM_STABLE_INDEX_URL))
        self.assertTrue(seen_urls[1].startswith(ti.ROCM_NIGHTLY_INDEX_URL))

    def test_install_and_rollback_rocm_version(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            py_exe = ti.toolchain_python_exe(dd)
            py_exe.parent.mkdir(parents=True, exist_ok=True)
            py_exe.write_bytes(b"fake")

            ti.save_install_state(dd, {"completed_components": ["rocm_sdk"], "rocm_version": "10.0.0"})
            ran_cmds: list[list[str]] = []

            def _fake_subproc(cmd: list[str], **_kw: object) -> tuple[int, str]:
                ran_cmds.append(list(cmd))
                return 0, "ok"

            with (
                mock.patch.object(ti, "current_rocm_version", return_value="10.0.0"),
                mock.patch.object(ti, "_run_subprocess", side_effect=_fake_subproc),
            ):
                up_res = ti.install_rocm_version(dd, "10.1.0", channel="stable", gpu_archs=["gfx1201"])

            self.assertTrue(up_res.ok)
            self.assertEqual(up_res.previous_version, "10.0.0")
            self.assertEqual(up_res.target_version, "10.1.0")
            st = ti.load_install_state(dd)
            self.assertEqual(st["rocm_version"], "10.1.0")
            self.assertEqual(st["previous_rocm_version"], "10.0.0")

            with (
                mock.patch.object(ti, "current_rocm_version", return_value="10.1.0"),
                mock.patch.object(ti, "_run_subprocess", side_effect=_fake_subproc),
            ):
                rb_res = ti.rollback_rocm_version(dd, gpu_archs=["gfx1201"])

            self.assertTrue(rb_res.ok)
            self.assertEqual(rb_res.target_version, "10.0.0")
            self.assertEqual(rb_res.previous_version, "10.1.0")
            self.assertEqual(ti.load_install_state(dd)["rocm_version"], "10.0.0")
            self.assertTrue(any("rocm[libraries,devel,device-gfx1201]==10.0.0" in " ".join(c) for c in ran_cmds))


class TestToolchainWiringAndPortableExclusion(unittest.TestCase):
    def test_detect_toolchain_discovers_managed_python_and_git_and_clean_env_includes_git(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            py_exe = ti.toolchain_python_exe(dd)
            py_exe.parent.mkdir(parents=True, exist_ok=True)
            py_exe.write_bytes(b"fake-py")

            scripts_dir = py_exe.parent / "Scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            cmake_name = "cmake.exe" if os.name == "nt" else "cmake"
            ninja_name = "ninja.exe" if os.name == "nt" else "ninja"
            (scripts_dir / cmake_name).write_bytes(b"fake-cmake")
            (scripts_dir / ninja_name).write_bytes(b"fake-ninja")

            git_exe = ti.toolchain_git_exe(dd)
            git_exe.parent.mkdir(parents=True, exist_ok=True)
            git_exe.write_bytes(b"fake-git")

            fake_core = dd / "fake_core"
            fake_devel = dd / "fake_devel"
            clang_bin = fake_core / "lib" / "llvm" / "bin"
            clang_bin.mkdir(parents=True, exist_ok=True)
            (clang_bin / ("clang.exe" if os.name == "nt" else "clang")).write_bytes(b"c")
            (clang_bin / ("clang++.exe" if os.name == "nt" else "clang++")).write_bytes(b"cxx")
            fake_devel.mkdir(parents=True, exist_ok=True)

            probed_pythons: list[str] = []

            def _fake_probe(exe: str) -> dict[str, object] | None:
                probed_pythons.append(exe)
                if Path(exe).resolve() == py_exe.resolve():
                    return {
                        "python": str(py_exe.resolve()),
                        "core": str(fake_core),
                        "devel": str(fake_devel),
                        "libraries": [],
                    }
                return None

            with (
                mock.patch.object(toolchain_mod, "_probe_python_rocm_sdk", side_effect=_fake_probe),
                mock.patch.object(toolchain_mod, "_probe_tool_version", return_value="1.0.0"),
                mock.patch.object(toolchain_mod, "_find_vs_build_tools", return_value=(None, None)),
                mock.patch.object(toolchain_mod, "_find_windows_sdk_tools", return_value=(None, None)),
            ):
                report = detect_toolchain(data_dir=dd)

            self.assertEqual(Path(probed_pythons[0]).resolve(), py_exe.resolve())
            self.assertEqual(Path(report.rocm_python or "").resolve(), py_exe.resolve())
            self.assertEqual(Path(report.git or "").resolve(), git_exe.resolve())
            self.assertEqual(Path(report.cmake or "").resolve(), (scripts_dir / cmake_name).resolve())
            self.assertEqual(Path(report.ninja or "").resolve(), (scripts_dir / ninja_name).resolve())

            env = build_clean_cmake_env(report, base_env={"PATH": ""})
            path_entries = [Path(p).resolve() for p in env["PATH"].split(os.pathsep) if p]
            self.assertIn(git_exe.parent.resolve(), path_entries)

    def test_patches_sync_forwards_custom_git_exe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repos_dir = Path(td) / "repos"
            seen_git_exes: list[str] = []

            def _fake_run_git(args: list[str], **kw: object) -> tuple[int, str, str]:
                seen_git_exes.append(str(kw.get("git_exe", "")))
                return 0, "", ""

            custom_git = str(Path(td) / "toolchain" / "git" / "cmd" / "git.exe")
            with mock.patch.object(patches_mod, "_run_git", side_effect=_fake_run_git):
                patches_mod.sync_repositories(repos_dir, git_exe=custom_git)

            self.assertEqual(seen_git_exes, [custom_git, custom_git])

    def test_portable_release_excludes_toolchain_even_when_runtime_dir_is_datadir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_data_dir = Path(td) / "data_dir"
            (fake_data_dir / "python.exe").parent.mkdir(parents=True, exist_ok=True)
            (fake_data_dir / "python.exe").write_bytes(b"rt-py")
            (fake_data_dir / "toolchain" / "python").mkdir(parents=True, exist_ok=True)
            (fake_data_dir / "toolchain" / "python" / "python.exe").write_bytes(b"tc-py")
            (fake_data_dir / "toolchain" / "git" / "cmd").mkdir(parents=True, exist_ok=True)
            (fake_data_dir / "toolchain" / "git" / "cmd" / "git.exe").write_bytes(b"tc-git")
            (fake_data_dir / "toolchain" / "state.json").write_text("{}", encoding="utf-8")

            out_zip = Path(td) / "portable.zip"
            arc_names = build_release(out_zip, repo_root=REPO_ROOT, runtime_dir=fake_data_dir, dry_run=False)
            leaked = [name for name in arc_names if "toolchain" in name.lower().split("/")]
            self.assertEqual(leaked, [], f"toolchain directory leaked into portable archive: {leaked}")
            with zipfile.ZipFile(out_zip, "r") as zf:
                names = zf.namelist()
                self.assertIn("runtime/python/python.exe", names)
                self.assertFalse(any("toolchain" in n.lower().split("/") for n in names))


class TestP1AndP2Regressions(unittest.TestCase):
    def test_p1_1_stale_state_completed_does_not_skip_missing_component(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            ti.save_install_state(dd, {"completed_components": ["mingit"]})
            plan = ti.plan_toolchain_install(dd, report=ToolchainReport(), gpu_archs=["gfx1201"])
            mingit_plan = next(c for c in plan.components if c.id == "mingit")
            self.assertFalse(mingit_plan.already_installed)
            self.assertIn("mingit", [c.id for c in plan.pending_components])

            with (
                mock.patch.object(ti, "detect_toolchain", return_value=ToolchainReport()),
                mock.patch.object(
                    ti,
                    "resolve_mingit_release",
                    side_effect=ti.ToolchainInstallError("mingit-install-attempted"),
                ),
            ):
                res = ti.install_toolchain(plan)

            self.assertEqual(res.status, "failed")
            self.assertEqual(res.failed_component, "mingit")
            self.assertNotIn("mingit", res.skipped_components)
            self.assertIn("mingit-install-attempted", res.error)

    def test_p1_1_failed_post_install_verification_does_not_mark_completed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            src_zip = dd / "incomplete_mingit.zip"
            _make_zip(src_zip, {"README.txt": b"no git exe here"})
            release_json = json.dumps({
                "body": "Release notes",
                "assets": [
                    {
                        "name": "MinGit-2.47.1-64-bit.zip",
                        "browser_download_url": ti.MINGIT_RELEASES_API_URL,
                        "size": src_zip.stat().st_size,
                    }
                ],
            })

            def _fake_dl(_url: str, dest: Path, **_kw: object) -> Path:
                Path(dest).parent.mkdir(parents=True, exist_ok=True)
                Path(dest).write_bytes(src_zip.read_bytes())
                return Path(dest)

            plan = ti.plan_toolchain_install(dd, report=ToolchainReport(), gpu_archs=["gfx1201"])
            with (
                mock.patch.object(ti, "detect_toolchain", return_value=ToolchainReport()),
                mock.patch.object(ti, "_http_get_text", return_value=release_json),
                mock.patch.object(ti, "download_file_resumable", side_effect=_fake_dl),
            ):
                res = ti.install_toolchain(plan)

            self.assertEqual(res.status, "failed")
            self.assertEqual(res.failed_component, "mingit")
            self.assertNotIn("mingit", ti.load_install_state(dd)["completed_components"])

    def test_p1_2_safe_extract_zip_rejects_symlink_member(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            zpath = dd / "symlink_attack.zip"
            dest = dd / "dest"
            with zipfile.ZipFile(zpath, "w") as zf:
                sym = zipfile.ZipInfo("outside-link")
                sym.create_system = 3  # Unix
                sym.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(sym, b"../../outside")
                zf.writestr("outside-link/payload.txt", b"pwned")

            with self.assertRaises(ti.ToolchainInstallError):
                ti._safe_extract_zip(zpath, dest)
            self.assertFalse((dest / "outside-link").exists())

    def test_p1_2_safe_extract_zip_rejects_drive_path_and_reparse_point(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            z_reparse = dd / "reparse.zip"
            with zipfile.ZipFile(z_reparse, "w") as zf:
                info = zipfile.ZipInfo("junction")
                info.external_attr = 0x0400  # FILE_ATTRIBUTE_REPARSE_POINT
                zf.writestr(info, b"target")
            with self.assertRaises(ti.ToolchainInstallError):
                ti._safe_extract_zip(z_reparse, dd / "out1")

            z_drive = dd / "drive.zip"
            with zipfile.ZipFile(z_drive, "w") as zf:
                zf.writestr("C:/evil.txt", b"bad")
            with self.assertRaises(ti.ToolchainInstallError):
                ti._safe_extract_zip(z_drive, dd / "out2")

    def test_p1_3_pep440_version_ordering_and_normalization(self) -> None:
        html = """<!DOCTYPE html><html><body>
          <a href="rocm-10.0.0.tar.gz">rocm-10.0.0.tar.gz</a>
          <a href="rocm-10.0.0rc1.tar.gz">rocm-10.0.0rc1.tar.gz</a>
          <a href="rocm-10.0.0-rc1.tar.gz">rocm-10.0.0-rc1.tar.gz</a>
          <a href="rocm-10.0.0rc1.dev1.tar.gz">rocm-10.0.0rc1.dev1.tar.gz</a>
          <a href="rocm-10.0.0.dev1.tar.gz">rocm-10.0.0.dev1.tar.gz</a>
          <a href="rocm-10.0.0.post1.tar.gz">rocm-10.0.0.post1.tar.gz</a>
          <a href="rocm-10.0.0.post1.dev1.tar.gz">rocm-10.0.0.post1.dev1.tar.gz</a>
          <a href="rocm-10.0.0alpha1.tar.gz">rocm-10.0.0alpha1.tar.gz</a>
          <a href="rocm-10.0.0b1.tar.gz">rocm-10.0.0b1.tar.gz</a>
          <a href="rocm-1!9.0.0.tar.gz">rocm-1!9.0.0.tar.gz</a>
        </body></html>"""
        all_vers = ti.parse_pep503_versions(html, include_prerelease=True)
        self.assertEqual(
            all_vers,
            [
                "1!9.0.0",
                "10.0.0.post1",
                "10.0.0.post1.dev1",
                "10.0.0",
                "10.0.0rc1",
                "10.0.0rc1.dev1",
                "10.0.0b1",
                "10.0.0a1",
                "10.0.0.dev1",
            ],
        )
        stable_vers = ti.parse_pep503_versions(html, include_prerelease=False)
        self.assertEqual(stable_vers, ["1!9.0.0", "10.0.0.post1", "10.0.0"])

    def test_p2_1_resumable_download_resets_part_when_meta_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "get-pip.py"
            part = dest.with_name(dest.name + ".part")
            part.write_bytes(b"TAMPER")
            seen_headers: list[dict[str, str]] = []

            class _FakeOpener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    hdrs = dict(req.header_items())
                    seen_headers.append(hdrs)
                    if "Range" in hdrs:
                        return _FakeHTTPResponse(
                            b"WORLD!",
                            status=206,
                            headers={"Content-Range": "bytes 6-11/12", "Content-Length": "6"},
                        )
                    return _FakeHTTPResponse(
                        b"HELLO_WORLD!",
                        status=200,
                        headers={"Content-Length": "12", "ETag": '"v1"', "Accept-Ranges": "bytes"},
                    )

            with mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()):
                ti.download_file_resumable(ti.DEFAULT_GET_PIP_URL, dest, expected_bytes=12)

            self.assertNotIn("Range", seen_headers[0])
            self.assertEqual(dest.read_bytes(), b"HELLO_WORLD!")

    def test_p2_1_resumable_download_resets_part_when_etag_changes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "vs_BuildTools.exe"
            part = dest.with_name(dest.name + ".part")
            meta = dest.with_name(dest.name + ".part.meta.json")
            part.write_bytes(b"OLDPFX")
            meta.write_text(
                json.dumps({
                    "url": ti.VS_BUILDTOOLS_URL,
                    "etag": '"v1"',
                    "last_modified": "Mon, 01 Jan 2026 00:00:00 GMT",
                    "total_bytes": 12,
                }),
                encoding="utf-8",
            )
            calls: list[dict[str, str]] = []

            class _FakeOpener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    hdrs = dict(req.header_items())
                    calls.append(hdrs)
                    if "Range" in hdrs:
                        return _FakeHTTPResponse(
                            b"NEWEND",
                            status=206,
                            headers={
                                "Content-Range": "bytes 6-11/12",
                                "Content-Length": "6",
                                "ETag": '"v2"',
                                "Accept-Ranges": "bytes",
                            },
                        )
                    return _FakeHTTPResponse(
                        b"FRESH_BINARY",
                        status=200,
                        headers={"Content-Length": "12", "ETag": '"v2"', "Accept-Ranges": "bytes"},
                    )

            with mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()):
                ti.download_file_resumable(ti.VS_BUILDTOOLS_URL, dest, expected_bytes=12)

            self.assertEqual(len(calls), 2)
            self.assertIn("Range", calls[0])
            self.assertNotIn("Range", calls[1])
            self.assertEqual(dest.read_bytes(), b"FRESH_BINARY")
            self.assertFalse(meta.exists())

    def test_p2_1_resumable_download_resets_when_accept_ranges_none_or_cr_mismatch(self) -> None:
        for bad_headers in (
            {
                "Content-Range": "bytes 6-11/12",
                "Content-Length": "6",
                "ETag": '"v1"',
                "Accept-Ranges": "none",
            },
            {
                "Content-Range": "bytes 6-11/99",
                "Content-Length": "6",
                "ETag": '"v1"',
                "Accept-Ranges": "bytes",
            },
        ):
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "get-pip.py"
                part = dest.with_name(dest.name + ".part")
                meta = dest.with_name(dest.name + ".part.meta.json")
                part.write_bytes(b"OLDPFX")
                meta.write_text(
                    json.dumps({
                        "url": ti.DEFAULT_GET_PIP_URL,
                        "etag": '"v1"',
                        "last_modified": "",
                        "total_bytes": 12,
                    }),
                    encoding="utf-8",
                )
                calls: list[dict[str, str]] = []

                class _FakeOpener:
                    def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                        hdrs = dict(req.header_items())
                        calls.append(hdrs)
                        if "Range" in hdrs:
                            return _FakeHTTPResponse(b"BADEND", status=206, headers=bad_headers)
                        return _FakeHTTPResponse(
                            b"CLEAN_SCRIPT",
                            status=200,
                            headers={"Content-Length": "12", "ETag": '"v1"'},
                        )

                with mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()):
                    ti.download_file_resumable(ti.DEFAULT_GET_PIP_URL, dest, expected_bytes=12)

                self.assertEqual(len(calls), 2)
                self.assertIn("Range", calls[0])
                self.assertNotIn("Range", calls[1])
                self.assertEqual(dest.read_bytes(), b"CLEAN_SCRIPT")


class TestRound2ReviewRegressions(unittest.TestCase):
    def test_r2_setup_tools_distutils_env_is_default_and_overridable(self) -> None:
        with mock.patch.dict(os.environ, {"SETUPTOOLS_USE_DISTUTILS": "caller"}, clear=False):
            self.assertEqual(ti._toolchain_subprocess_env()["SETUPTOOLS_USE_DISTUTILS"], "caller")
        self.assertEqual(
            ti._toolchain_subprocess_env({"SETUPTOOLS_USE_DISTUTILS": "override"})["SETUPTOOLS_USE_DISTUTILS"],
            "override",
        )
        self.assertEqual(ti._toolchain_subprocess_env({})["SETUPTOOLS_USE_DISTUTILS"], "stdlib")

        captured: dict[str, object] = {}
        class _Proc:
            stdout = None
            pid = 1
            returncode = 0
            def poll(self): return 0
            def wait(self, **kwargs): return 0
        with mock.patch.object(ti.subprocess, "Popen", side_effect=lambda *a, **kw: (captured.update(kw) or _Proc())):
            ti._run_subprocess(["fake"], env={"SETUPTOOLS_USE_DISTUTILS": "run-override"})
        self.assertEqual(captured["env"]["SETUPTOOLS_USE_DISTUTILS"], "run-override")

    def test_r2_p2_pep503_trailing_zero_normalization_order_independent(self) -> None:
        links = [
            '<a href="rocm-10.0.tar.gz">rocm-10.0.tar.gz</a>',
            '<a href="rocm-10.0.0.tar.gz">rocm-10.0.0.tar.gz</a>',
            '<a href="rocm-10.0rc1.tar.gz">rocm-10.0rc1.tar.gz</a>',
            '<a href="rocm-10.0.0-rc1.tar.gz">rocm-10.0.0-rc1.tar.gz</a>',
            '<a href="rocm-9.2.tar.gz">rocm-9.2.tar.gz</a>',
            '<a href="rocm-9.2.0.tar.gz">rocm-9.2.0.tar.gz</a>',
            '<a href="rocm-9.2.0.0.tar.gz">rocm-9.2.0.0.tar.gz</a>',
        ]
        orderings = [
            links,
            list(reversed(links)),
            [links[1], links[6], links[3], links[0], links[4], links[2], links[5]],
            [links[4], links[0], links[2], links[5], links[1], links[6], links[3]],
        ]
        stable_results = []
        all_results = []
        for order in orderings:
            html = "<!DOCTYPE html><html><body>\n" + "\n".join(order) + "\n</body></html>"
            stable_results.append(ti.parse_pep503_versions(html, include_prerelease=False))
            all_results.append(ti.parse_pep503_versions(html, include_prerelease=True))

        for res in stable_results:
            self.assertEqual(res, ["10.0.0", "9.2.0.0"])
        for res in all_results:
            self.assertEqual(res, ["10.0.0", "10.0.0rc1", "9.2.0.0"])

    def test_r2_s1_toolchain_python_usability_checks_pip_and_setuptools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            py_exe = ti.toolchain_python_exe(dd)
            py_exe.parent.mkdir(parents=True, exist_ok=True)
            py_exe.write_bytes(b"fake-python")

            ok_proc = subprocess.CompletedProcess(args=[str(py_exe)], returncode=0, stdout="", stderr="")
            with mock.patch.object(ti.subprocess, "run", return_value=ok_proc) as mock_run:
                self.assertTrue(ti.is_component_usable("toolchain_python", dd))
                mock_run.assert_called_once()
                cmd = mock_run.call_args[0][0]
                self.assertEqual(cmd, [str(py_exe), "-c", "import pip, setuptools"])
                self.assertGreater(mock_run.call_args[1].get("timeout", 0), 0)
                self.assertEqual(mock_run.call_args[1]["env"]["SETUPTOOLS_USE_DISTUTILS"], "stdlib")

            fail_proc = subprocess.CompletedProcess(args=[str(py_exe)], returncode=1, stdout="", stderr="No module")
            with mock.patch.object(ti.subprocess, "run", return_value=fail_proc):
                self.assertFalse(ti.is_component_usable("toolchain_python", dd))
                self.assertIn("No module", ti._toolchain_python_error(py_exe) or "")

            with mock.patch.object(
                ti.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd=[str(py_exe)], timeout=10.0),
            ):
                self.assertFalse(ti.is_component_usable("toolchain_python", dd))

    def test_r2_s2_report_rocm_and_vs_require_paths_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            fake_report = ToolchainReport(
                rocm_sdk_core=str(dd / "missing_core"),
                rocm_sdk_devel=str(dd / "missing_devel"),
                clang=str(dd / "missing_clang.exe"),
                clangxx=str(dd / "missing_clang++.exe"),
                vcvars64=str(dd / "missing_vcvars64.bat"),
                mt_exe=str(dd / "missing_mt.exe"),
                rc_exe=str(dd / "missing_rc.exe"),
            )
            self.assertFalse(ti.is_component_usable("rocm_sdk", dd, fake_report))
            self.assertFalse(ti.is_component_usable("vs_buildtools", dd, fake_report))

            core = dd / "core"
            devel = dd / "devel"
            core.mkdir()
            devel.mkdir()
            clang = dd / "clang.exe"
            clangxx = dd / "clang++.exe"
            vcvars64 = dd / "vcvars64.bat"
            mt_exe = dd / "mt.exe"
            rc_exe = dd / "rc.exe"
            for p in (clang, clangxx, vcvars64, mt_exe, rc_exe):
                p.write_bytes(b"ok")

            tc_py = ti.toolchain_python_exe(dd)
            tc_py.parent.mkdir(parents=True, exist_ok=True)
            tc_py.write_bytes(b"ok")
            real_report = ToolchainReport(
                rocm_python=str(tc_py),
                rocm_sdk_core=str(core),
                rocm_sdk_devel=str(devel),
                clang=str(clang),
                clangxx=str(clangxx),
                vcvars64=str(vcvars64),
                mt_exe=str(mt_exe),
                rc_exe=str(rc_exe),
            )
            self.assertTrue(ti.is_component_usable("rocm_sdk", dd, real_report))
            self.assertTrue(ti.is_component_usable("vs_buildtools", dd, real_report))

            clang.unlink()
            rc_exe.unlink()
            self.assertFalse(ti.is_component_usable("rocm_sdk", dd, real_report))
            self.assertFalse(ti.is_component_usable("vs_buildtools", dd, real_report))


class TestU1ConfigurableSourcesDigestAndResume(unittest.TestCase):
    @staticmethod
    def _http_variant(https_url: str) -> str:
        return https_url.replace("https" + "://", "http" + "://", 1)

    def test_installer_config_mapping_roundtrip_and_defaults(self) -> None:
        base_http = self._http_variant(ti.DEFAULT_PYTHON_EMBED_URL)
        custom = ti.InstallerConfig(
            python_embed_url=base_http,
            get_pip_url=self._http_variant(ti.DEFAULT_GET_PIP_URL),
            mingit_releases_api_url=ti.MINGIT_RELEASES_API_URL + "?mirror=1",
            mingit_zip_url=self._http_variant(ti.MINGIT_RELEASES_API_URL) + "/MinGit-2.47.1-64-bit.zip",
            rocm_stable_index_url=self._http_variant(ti.ROCM_STABLE_INDEX_URL),
            rocm_nightly_index_url=self._http_variant(ti.ROCM_NIGHTLY_INDEX_URL),
            rocm_extra_index_url=self._http_variant(ti.PYPI_SIMPLE_URL),
            rocm_channel="nightly",
            vs_buildtools_url=self._http_variant(ti.VS_BUILDTOOLS_URL),
            vs_buildtools_args=("--passive", "--wait"),
            try_sidecar_digest=True,
            http_timeout=45.0,
            pip_timeout=900.0,
        )
        mapping = custom.to_mapping()
        mapping["unknown_future_key"] = "ignored"
        restored = ti.InstallerConfig.from_mapping(mapping)
        self.assertEqual(restored, custom)
        self.assertEqual(
            restored.rocm_index_for_channel("stable"),
            self._http_variant(ti.ROCM_STABLE_INDEX_URL),
        )
        self.assertEqual(
            restored.rocm_index_for_channel("nightly"),
            self._http_variant(ti.ROCM_NIGHTLY_INDEX_URL),
        )

        # Missing fields fall back to official defaults
        partial = ti.InstallerConfig.from_mapping({"try_sidecar_digest": True, "extra_ignored": 123})
        self.assertTrue(partial.try_sidecar_digest)
        self.assertEqual(partial.python_embed_url, ti.DEFAULT_PYTHON_EMBED_URL)
        self.assertEqual(partial.get_pip_url, ti.DEFAULT_GET_PIP_URL)
        self.assertEqual(partial.mingit_releases_api_url, ti.MINGIT_RELEASES_API_URL)
        self.assertEqual(partial.mingit_zip_url, "")
        self.assertEqual(partial.rocm_stable_index_url, ti.ROCM_STABLE_INDEX_URL)
        self.assertEqual(partial.rocm_nightly_index_url, ti.ROCM_NIGHTLY_INDEX_URL)
        self.assertEqual(partial.rocm_extra_index_url, ti.PYPI_SIMPLE_URL)
        self.assertEqual(partial.vs_buildtools_url, ti.VS_BUILDTOOLS_URL)

        # list_rocm_versions honors config's stable & nightly index URLs
        seen_urls: list[str] = []

        def _fake_get(url: str, **_kw: object) -> str:
            seen_urls.append(url)
            return '<a href="rocm-10.0.0.tar.gz">rocm-10.0.0.tar.gz</a>'

        with mock.patch.object(ti, "_http_get_text", side_effect=_fake_get):
            ti.list_rocm_versions("stable", config=custom)
            ti.list_rocm_versions("nightly", config=custom)
        self.assertEqual(
            seen_urls,
            [
                custom.rocm_stable_index_url.rstrip("/") + "/rocm/",
                custom.rocm_nightly_index_url.rstrip("/") + "/rocm/",
            ],
        )

    def test_custom_http_download_allowed(self) -> None:
        http_url = self._http_variant(ti.DEFAULT_PYTHON_EMBED_URL)
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "custom.zip"

            class _FakeOpener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    resp = _FakeHTTPResponse(b"INTRANET_DATA", status=200)
                    resp.url = req.full_url
                    return resp

            with mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()):
                out = ti.download_file_resumable(http_url, dest)
            self.assertEqual(out, dest)
            self.assertEqual(dest.read_bytes(), b"INTRANET_DATA")

    def test_https_to_http_redirect_downgrade_rejected_and_https_to_https_allowed(self) -> None:
        handler = ti._NoHttpsDowngradeRedirectHandler()
        https_url = ti.DEFAULT_PYTHON_EMBED_URL
        http_downgrade_url = self._http_variant(https_url)
        https_cdn_url = ti.DEFAULT_GET_PIP_URL

        https_req = ti.urllib.request.Request(https_url)

        # https -> http downgrade MUST be rejected
        with self.assertRaises(ti.ToolchainInstallError) as ctx:
            handler.redirect_request(https_req, None, 302, "Found", {}, http_downgrade_url)
        self.assertIn("downgrade", str(ctx.exception).lower())

        # https -> https redirect MUST be allowed
        redirected = handler.redirect_request(https_req, None, 302, "Found", {}, https_cdn_url)
        self.assertIsNotNone(redirected)
        self.assertEqual(redirected.full_url, https_cdn_url)

        # http -> http redirect MUST be allowed (user-configured http mirror)
        http_req = ti.urllib.request.Request(http_downgrade_url)
        http_target = self._http_variant(https_cdn_url)
        http_redir = handler.redirect_request(http_req, None, 302, "Found", {}, http_target)
        self.assertIsNotNone(http_redir)
        self.assertEqual(http_redir.full_url, http_target)

        # Also verify download_file_resumable rejects a downgraded final URL
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "file.zip"

            class _DowngradedOpener:
                def open(self, _req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    resp = _FakeHTTPResponse(b"DATA", status=200)
                    resp.url = http_downgrade_url
                    return resp

            with mock.patch.object(ti, "_build_opener", return_value=_DowngradedOpener()):
                with self.assertRaises(ti.ToolchainInstallError):
                    ti.download_file_resumable(https_url, dest)
            self.assertFalse(dest.exists())

    def test_mingit_api_digest_verified_and_mismatch_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            src_zip = _make_zip(dd / "src_mingit.zip", {"cmd/git.exe": b"fake-git-bin"})
            zip_bytes = src_zip.read_bytes()
            good_sha = hashlib.sha256(zip_bytes).hexdigest()
            bad_sha = ("0" if good_sha[0] != "0" else "1") + good_sha[1:]

            # 1) API digest matches -> succeeds
            good_release = json.dumps({
                "body": "",
                "assets": [
                    {
                        "name": "MinGit-2.47.1-64-bit.zip",
                        "browser_download_url": ti.MINGIT_RELEASES_API_URL,
                        "size": len(zip_bytes),
                        "digest": f"sha256:{good_sha}",
                    }
                ],
            })

            class _FakeOpener:
                def open(self, _req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    return _FakeHTTPResponse(zip_bytes, status=200)

            with (
                mock.patch.object(ti, "_http_get_text", return_value=good_release),
                mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()),
            ):
                res = ti._install_mingit(
                    dd / "ok_run",
                    config=ti.InstallerConfig(),
                    proxy_url="",
                    step_idx=1,
                    total_steps=1,
                    progress_cb=None,
                    log_cb=None,
                    cancel_event=None,
                )
            self.assertEqual(res.status, "installed")

            # 2) API digest mismatches -> raises & removes downloaded file
            bad_release = json.dumps({
                "body": "",
                "assets": [
                    {
                        "name": "MinGit-2.47.1-64-bit.zip",
                        "browser_download_url": ti.MINGIT_RELEASES_API_URL,
                        "size": len(zip_bytes),
                        "digest": f"sha256:{bad_sha}",
                    }
                ],
            })
            bad_dd = dd / "bad_run"
            with (
                mock.patch.object(ti, "_http_get_text", return_value=bad_release),
                mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()),
            ):
                with self.assertRaises(ti.ToolchainInstallError) as ctx:
                    ti._install_mingit(
                        bad_dd,
                        config=ti.InstallerConfig(),
                        proxy_url="",
                        step_idx=1,
                        total_steps=1,
                        progress_cb=None,
                        log_cb=None,
                        cancel_event=None,
                    )
            self.assertIn("mismatch", str(ctx.exception).lower())
            self.assertFalse((ti.toolchain_downloads_dir(bad_dd) / "MinGit-2.47.1-64-bit.zip").exists())

            # 3) Fallback to release body SHA when API digest is absent
            body_release = json.dumps({
                "body": f"| MinGit-2.47.1-64-bit.zip | {good_sha} |\n",
                "assets": [
                    {
                        "name": "MinGit-2.47.1-64-bit.zip",
                        "browser_download_url": ti.MINGIT_RELEASES_API_URL,
                        "size": len(zip_bytes),
                    }
                ],
            })
            with mock.patch.object(ti, "_http_get_text", return_value=body_release):
                resolved = ti.resolve_mingit_release()
            self.assertEqual(resolved[3], f"sha256:{good_sha}")

    def test_mingit_no_digest_and_direct_zip_url_skip_and_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            src_zip = _make_zip(dd / "src_mingit.zip", {"cmd/git.exe": b"fake-git-bin"})
            zip_bytes = src_zip.read_bytes()

            class _FakeOpener:
                def open(self, _req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    return _FakeHTTPResponse(zip_bytes, status=200)

            # A) GitHub API returns no digest and no body SHA
            no_digest_release = json.dumps({
                "body": "No hashes here.",
                "assets": [
                    {
                        "name": "MinGit-2.47.1-64-bit.zip",
                        "browser_download_url": ti.MINGIT_RELEASES_API_URL,
                        "size": len(zip_bytes),
                    }
                ],
            })
            logs_api: list[str] = []
            with (
                mock.patch.object(ti, "_http_get_text", return_value=no_digest_release),
                mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()),
            ):
                res_api = ti._install_mingit(
                    dd / "api_no_digest",
                    config=ti.InstallerConfig(),
                    proxy_url="",
                    step_idx=1,
                    total_steps=1,
                    progress_cb=None,
                    log_cb=logs_api.append,
                    cancel_event=None,
                )
            self.assertEqual(res_api.status, "installed")
            self.assertTrue(any("来源未提供摘要，已跳过完整性校验" in line for line in logs_api))

            # B) Direct mingit_zip_url bypasses API and skips digest verification
            logs_direct: list[str] = []
            direct_url = self._http_variant(ti.MINGIT_RELEASES_API_URL) + "/MinGit-custom-64-bit.zip"
            cfg_direct = ti.InstallerConfig(mingit_zip_url=direct_url)
            with (
                mock.patch.object(
                    ti,
                    "resolve_mingit_release",
                    side_effect=AssertionError("API must not be called when mingit_zip_url is set"),
                ),
                mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()),
            ):
                res_direct = ti._install_mingit(
                    dd / "direct_zip",
                    config=cfg_direct,
                    proxy_url="",
                    step_idx=1,
                    total_steps=1,
                    progress_cb=None,
                    log_cb=logs_direct.append,
                    cancel_event=None,
                )
            self.assertEqual(res_direct.status, "installed")
            self.assertTrue(any("来源未提供摘要，已跳过完整性校验" in line for line in logs_direct))

    def test_expected_digest_match_mismatch_and_unknown_algo(self) -> None:
        payload = b"PAYLOAD_BYTES_12345"
        good_sha = hashlib.sha256(payload).hexdigest()
        bad_sha = ("0" if good_sha[0] != "0" else "1") + good_sha[1:]

        class _FakeOpener:
            def open(self, _req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                return _FakeHTTPResponse(payload, status=200)

        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            # Match passes
            ok_dest = dd / "ok.bin"
            with mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()):
                ti.download_file_resumable(
                    ti.DEFAULT_PYTHON_EMBED_URL,
                    ok_dest,
                    expected_digest=f"sha256:{good_sha}",
                )
            self.assertEqual(ok_dest.read_bytes(), payload)

            # Mismatch deletes file + part and raises
            bad_dest = dd / "bad.bin"
            with mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()):
                with self.assertRaises(ti.ToolchainInstallError):
                    ti.download_file_resumable(
                        ti.DEFAULT_PYTHON_EMBED_URL,
                        bad_dest,
                        expected_digest=f"sha256:{bad_sha}",
                    )
            self.assertFalse(bad_dest.exists())
            self.assertFalse(bad_dest.with_name(bad_dest.name + ".part").exists())

            # Unknown algorithm skips and logs
            unk_dest = dd / "unk.bin"
            logs: list[str] = []
            with mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()):
                ti.download_file_resumable(
                    ti.DEFAULT_PYTHON_EMBED_URL,
                    unk_dest,
                    expected_digest="blake999:abcdef",
                    log_cb=logs.append,
                )
            self.assertEqual(unk_dest.read_bytes(), payload)
            self.assertTrue(any("blake999" in line for line in logs))

    def test_sidecar_digest_enabled_404_and_disabled_default(self) -> None:
        payload = b"SIDECAR_TEST_DATA"
        good_sha = hashlib.sha256(payload).hexdigest()
        bad_sha = ("0" if good_sha[0] != "0" else "1") + good_sha[1:]
        target_url = ti.DEFAULT_PYTHON_EMBED_URL

        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)

            # 1) Default (try_sidecar_digest=False) NEVER requests .sha256
            seen_default: list[str] = []

            class _DefaultOpener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    seen_default.append(req.full_url)
                    return _FakeHTTPResponse(payload, status=200)

            with mock.patch.object(ti, "_build_opener", return_value=_DefaultOpener()):
                ti.download_file_resumable(target_url, dd / "default.zip")
            self.assertEqual(seen_default, [target_url])

            # 2) Enabled + valid .sha256 passes; mismatched .sha256 fails
            seen_ok: list[str] = []

            class _SidecarOkOpener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    seen_ok.append(req.full_url)
                    if req.full_url.endswith(".sha256"):
                        return _FakeHTTPResponse(f"{good_sha}  ok.zip\n".encode("utf-8"), status=200)
                    return _FakeHTTPResponse(payload, status=200)

            with mock.patch.object(ti, "_build_opener", return_value=_SidecarOkOpener()):
                ti.download_file_resumable(
                    target_url,
                    dd / "ok.zip",
                    try_sidecar_digest=True,
                )
            self.assertEqual(seen_ok, [target_url + ".sha256", target_url])

            class _SidecarBadOpener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    if req.full_url.endswith(".sha256"):
                        return _FakeHTTPResponse(f"{bad_sha}  bad.zip\n".encode("utf-8"), status=200)
                    return _FakeHTTPResponse(payload, status=200)

            with mock.patch.object(ti, "_build_opener", return_value=_SidecarBadOpener()):
                with self.assertRaises(ti.ToolchainInstallError):
                    ti.download_file_resumable(
                        target_url,
                        dd / "bad.zip",
                        try_sidecar_digest=True,
                    )
            self.assertFalse((dd / "bad.zip").exists())

            # 3) Enabled + 404 on .sha256 skips cleanly
            logs_404: list[str] = []

            class _Sidecar404Opener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    if req.full_url.endswith(".sha256"):
                        raise ti.urllib.error.HTTPError(
                            req.full_url, 404, "Not Found", {}, io.BytesIO(b"")
                        )
                    return _FakeHTTPResponse(payload, status=200)

            with mock.patch.object(ti, "_build_opener", return_value=_Sidecar404Opener()):
                ti.download_file_resumable(
                    target_url,
                    dd / "no_sidecar.zip",
                    try_sidecar_digest=True,
                    log_cb=logs_404.append,
                )
            self.assertEqual((dd / "no_sidecar.zip").read_bytes(), payload)
            self.assertTrue(any("来源未提供摘要，已跳过完整性校验" in line for line in logs_404))

    def test_resume_unexpected_206_without_range_discards_and_retries(self) -> None:
        target_url = ti.DEFAULT_GET_PIP_URL
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "full.bin"
            calls: list[dict[str, str]] = []

            class _Flaky206Opener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    hdrs = dict(req.header_items())
                    calls.append(hdrs)
                    if len(calls) == 1:
                        return _FakeHTTPResponse(
                            b"PARTIAL_JUNK",
                            status=206,
                            headers={"Content-Range": "bytes 0-11/24", "Content-Length": "12"},
                        )
                    return _FakeHTTPResponse(b"CLEAN_FULL_200_BODY", status=200)

            with mock.patch.object(ti, "_build_opener", return_value=_Flaky206Opener()):
                ti.download_file_resumable(target_url, dest)

            self.assertEqual(len(calls), 2)
            self.assertNotIn("Range", calls[0])
            self.assertNotIn("Range", calls[1])
            self.assertEqual(dest.read_bytes(), b"CLEAN_FULL_200_BODY")

            # Persistent unexpected 206 must fail and not write dest
            dest2 = Path(td) / "always206.bin"

            class _Always206Opener:
                def open(self, _req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    return _FakeHTTPResponse(b"PARTIAL", status=206)

            with mock.patch.object(ti, "_build_opener", return_value=_Always206Opener()):
                with self.assertRaises(ti.ToolchainInstallError):
                    ti.download_file_resumable(target_url, dest2)
            self.assertFalse(dest2.exists())

    def test_resume_206_content_range_end_or_body_mismatch_restarts(self) -> None:
        target_url = ti.DEFAULT_PYTHON_EMBED_URL
        for cr_header, body_bytes in (
            # Content-Range end says 5 bytes (6-10/12) even though body has 6 bytes (final len 12)
            ("bytes 6-10/12", b"WORLD!"),
            # Content-Range end says 6 bytes (6-11/12) but body actually has 5 bytes
            ("bytes 6-11/12", b"WORLD"),
        ):
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "pkg.zip"
                part = dest.with_name(dest.name + ".part")
                meta = dest.with_name(dest.name + ".part.meta.json")
                part.write_bytes(b"HELLO_")
                meta.write_text(
                    json.dumps({
                        "url": target_url,
                        "etag": '"v1"',
                        "last_modified": "",
                        "total_bytes": 12,
                    }),
                    encoding="utf-8",
                )
                calls: list[dict[str, str]] = []

                class _BadCrEndOpener:
                    def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                        hdrs = dict(req.header_items())
                        calls.append(hdrs)
                        if "Range" in hdrs:
                            return _FakeHTTPResponse(
                                body_bytes,
                                status=206,
                                headers={
                                    "Content-Range": cr_header,
                                    "Content-Length": "6",
                                    "ETag": '"v1"',
                                    "Accept-Ranges": "bytes",
                                },
                            )
                        return _FakeHTTPResponse(
                            b"FRESH_12BYTE",
                            status=200,
                            headers={"Content-Length": "12", "ETag": '"v1"'},
                        )

                with mock.patch.object(ti, "_build_opener", return_value=_BadCrEndOpener()):
                    ti.download_file_resumable(target_url, dest, expected_bytes=12)

                self.assertEqual(len(calls), 2)
                self.assertIn("Range", calls[0])
                self.assertEqual(calls[0].get("If-range") or calls[0].get("If-Range"), '"v1"')
                self.assertNotIn("Range", calls[1])
                self.assertEqual(dest.read_bytes(), b"FRESH_12BYTE")

    def test_resume_local_etag_missing_in_206_response_restarts(self) -> None:
        target_url = ti.DEFAULT_PYTHON_EMBED_URL
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "pkg.zip"
            part = dest.with_name(dest.name + ".part")
            meta = dest.with_name(dest.name + ".part.meta.json")
            part.write_bytes(b"HELLO_")
            meta.write_text(
                json.dumps({
                    "url": target_url,
                    "etag": '"v1"',
                    "last_modified": "",
                    "total_bytes": 12,
                }),
                encoding="utf-8",
            )
            calls: list[dict[str, str]] = []

            class _MissingEtagOpener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    hdrs = dict(req.header_items())
                    calls.append(hdrs)
                    if "Range" in hdrs:
                        return _FakeHTTPResponse(
                            b"WORLD!",
                            status=206,
                            headers={
                                "Content-Range": "bytes 6-11/12",
                                "Content-Length": "6",
                                "Accept-Ranges": "bytes",
                            },
                        )
                    return _FakeHTTPResponse(
                        b"FRESH_RELOAD",
                        status=200,
                        headers={"Content-Length": "12", "ETag": '"v2"'},
                    )

            with mock.patch.object(ti, "_build_opener", return_value=_MissingEtagOpener()):
                ti.download_file_resumable(target_url, dest, expected_bytes=12)

            self.assertEqual(len(calls), 2)
            self.assertIn("Range", calls[0])
            self.assertEqual(calls[0].get("If-range") or calls[0].get("If-Range"), '"v1"')
            self.assertNotIn("Range", calls[1])
            self.assertEqual(dest.read_bytes(), b"FRESH_RELOAD")

    def test_resume_416_requires_unchanged_proof(self) -> None:
        target_url = ti.VS_BUILDTOOLS_URL
        with tempfile.TemporaryDirectory() as td:
            # A) 416 without ETag proof must NOT trust old .part; must restart fresh
            dest_unproven = Path(td) / "unproven.bin"
            part = dest_unproven.with_name(dest_unproven.name + ".part")
            meta = dest_unproven.with_name(dest_unproven.name + ".part.meta.json")
            part.write_bytes(b"STALE_12BYTE")
            meta.write_text(
                json.dumps({
                    "url": target_url,
                    "etag": '"v1"',
                    "last_modified": "",
                    "total_bytes": 12,
                }),
                encoding="utf-8",
            )
            calls_a: list[dict[str, str]] = []

            class _Unproven416Opener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    hdrs = dict(req.header_items())
                    calls_a.append(hdrs)
                    if "Range" in hdrs:
                        raise ti.urllib.error.HTTPError(
                            req.full_url,
                            416,
                            "Range Not Satisfiable",
                            {"Content-Range": "bytes */12"},
                            io.BytesIO(b""),
                        )
                    return _FakeHTTPResponse(b"FRESH_12BYTE", status=200, headers={"ETag": '"v2"'})

            with mock.patch.object(ti, "_build_opener", return_value=_Unproven416Opener()):
                ti.download_file_resumable(target_url, dest_unproven, expected_bytes=12)
            self.assertEqual(len(calls_a), 2)
            self.assertEqual(dest_unproven.read_bytes(), b"FRESH_12BYTE")

            # B) 416 with matching strong ETag & exact length promotes .part cleanly
            dest_proven = Path(td) / "proven.bin"
            part2 = dest_proven.with_name(dest_proven.name + ".part")
            meta2 = dest_proven.with_name(dest_proven.name + ".part.meta.json")
            part2.write_bytes(b"VALID_12BYTE")
            meta2.write_text(
                json.dumps({
                    "url": target_url,
                    "etag": '"v1"',
                    "last_modified": "",
                    "total_bytes": 12,
                }),
                encoding="utf-8",
            )
            calls_b: list[dict[str, str]] = []

            class _Proven416Opener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    calls_b.append(dict(req.header_items()))
                    raise ti.urllib.error.HTTPError(
                        req.full_url,
                        416,
                        "Range Not Satisfiable",
                        {"Content-Range": "bytes */12", "ETag": '"v1"'},
                        io.BytesIO(b""),
                    )

            with mock.patch.object(ti, "_build_opener", return_value=_Proven416Opener()):
                ti.download_file_resumable(target_url, dest_proven, expected_bytes=12)
            self.assertEqual(len(calls_b), 1)
            self.assertEqual(dest_proven.read_bytes(), b"VALID_12BYTE")

    def test_no_hardcoded_sha256_constants_or_signature_checks(self) -> None:
        import re as _re

        src = Path(ti.__file__).read_text(encoding="utf-8")
        self.assertIsNone(
            _re.search(r"""['"][0-9a-fA-F]{64}['"]""", src),
            "toolchain_installer.py must not contain hardcoded 64-hex hash constants",
        )
        low = src.lower()
        self.assertNotIn("authenticode", low)
        self.assertNotIn("powershell", low)


class TestRocmIsolationPolicy(unittest.TestCase):
    @staticmethod
    def _create_fake_rocm_layout(root: Path, label: str) -> tuple[Path, Path, Path]:
        core = root / f"{label}_core"
        devel = root / f"{label}_devel"
        clang_bin = core / "lib" / "llvm" / "bin"
        clang_bin.mkdir(parents=True, exist_ok=True)
        devel.mkdir(parents=True, exist_ok=True)
        (clang_bin / ("clang.exe" if os.name == "nt" else "clang")).write_bytes(b"c")
        (clang_bin / ("clang++.exe" if os.name == "nt" else "clang++")).write_bytes(b"cxx")
        return core, devel, clang_bin

    def test_data_dir_ignores_system_rocm_python_and_plans_toolchain_python_and_rocm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dd = root / "data_dir"
            dd.mkdir()

            # Simulate a system Python with full ROCm SDK visible via py -0p, where, LOCALAPPDATA, and sys.executable
            local_app = root / "LocalAppData"
            sys_py = local_app / "Programs" / "Python" / "Python311" / ("python.exe" if os.name == "nt" else "python")
            sys_py.parent.mkdir(parents=True, exist_ok=True)
            sys_py.write_bytes(b"sys-py")
            sys_core, sys_devel, _ = self._create_fake_rocm_layout(root, "sys")

            probed: list[str] = []
            readonly_cmds: list[list[str]] = []

            def _fake_probe(exe: str) -> dict[str, object] | None:
                probed.append(exe)
                if Path(exe).resolve() == sys_py.resolve():
                    return {
                        "python": str(sys_py.resolve()),
                        "core": str(sys_core),
                        "devel": str(sys_devel),
                        "libraries": [],
                    }
                return None

            def _fake_readonly(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
                readonly_cmds.append(list(cmd))
                if cmd and (cmd[0].lower().endswith("py.exe") or cmd[0] == "py"):
                    return 0, f" -V:3.11 *        {sys_py}\n", ""
                if cmd and cmd[0] == "where":
                    return 0, f"{sys_py}\n", ""
                return 0, "1.0.0", ""

            with (
                mock.patch.dict(os.environ, {"LOCALAPPDATA": str(local_app), "HIP_PATH": ""}, clear=False),
                mock.patch.object(toolchain_mod.sys, "executable", str(sys_py)),
                mock.patch.object(
                    toolchain_mod.shutil,
                    "which",
                    side_effect=lambda name: str(sys_py) if name in ("py", "python", "python3") else None,
                ),
                mock.patch.object(toolchain_mod, "_run_readonly", side_effect=_fake_readonly),
                mock.patch.object(toolchain_mod, "_probe_python_rocm_sdk", side_effect=_fake_probe),
                mock.patch.object(toolchain_mod, "_find_vs_build_tools", return_value=(None, None)),
                mock.patch.object(toolchain_mod, "_find_windows_sdk_tools", return_value=(None, None)),
            ):
                report = detect_toolchain(data_dir=dd)
                self.assertIsNone(report.rocm_python)
                self.assertNotEqual(report.rocm_python, str(sys_py.resolve()))
                rocm_item = next(i for i in report.items if i.name == "rocm_sdk")
                self.assertEqual(rocm_item.status, "missing")
                self.assertEqual(probed, [])
                self.assertFalse(any(c and (c[0] == "where" or "-0p" in c) for c in readonly_cmds))

                # Plan MUST include toolchain_python and rocm_sdk
                plan = ti.plan_toolchain_install(dd, report=report, gpu_archs=["gfx1201"])
                pending_ids = [c.id for c in plan.pending_components]
                self.assertIn("toolchain_python", pending_ids)
                self.assertIn("rocm_sdk", pending_ids)

            # Even if a report referencing system Python is passed directly, rocm_sdk is NOT usable
            sys_report = ToolchainReport(
                rocm_python=str(sys_py.resolve()),
                rocm_sdk_core=str(sys_core),
                rocm_sdk_devel=str(sys_devel),
                clang=str(sys_core / "lib" / "llvm" / "bin" / ("clang.exe" if os.name == "nt" else "clang")),
                clangxx=str(sys_core / "lib" / "llvm" / "bin" / ("clang++.exe" if os.name == "nt" else "clang++")),
                cmake=str(sys_py),
                ninja=str(sys_py),
            )
            self.assertFalse(ti.is_component_usable("rocm_sdk", dd, sys_report))
            plan_from_sys = ti.plan_toolchain_install(dd, report=sys_report, gpu_archs=["gfx1201"])
            pending_sys = [c.id for c in plan_from_sys.pending_components]
            self.assertIn("toolchain_python", pending_sys)
            self.assertIn("rocm_sdk", pending_sys)

    def test_data_dir_selects_managed_toolchain_python(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            tc_py = ti.toolchain_python_exe(dd)
            tc_py.parent.mkdir(parents=True, exist_ok=True)
            tc_py.write_bytes(b"tc-py")
            core, devel, _ = self._create_fake_rocm_layout(dd, "tc")

            def _fake_probe(exe: str) -> dict[str, object] | None:
                if Path(exe).resolve() == tc_py.resolve():
                    return {
                        "python": str(tc_py.resolve()),
                        "core": str(core),
                        "devel": str(devel),
                        "libraries": [],
                    }
                return None

            with (
                mock.patch.object(toolchain_mod, "_probe_python_rocm_sdk", side_effect=_fake_probe),
                mock.patch.object(toolchain_mod, "_probe_tool_version", return_value="1.0.0"),
                mock.patch.object(toolchain_mod, "_find_vs_build_tools", return_value=(None, None)),
                mock.patch.object(toolchain_mod, "_find_windows_sdk_tools", return_value=(None, None)),
            ):
                report = detect_toolchain(data_dir=dd)
            self.assertEqual(Path(report.rocm_python or "").resolve(), tc_py.resolve())
            self.assertTrue(ti.is_component_usable("rocm_sdk", dd, report))

    def test_preferred_rocm_python_selected_and_skips_rocm_sdk_in_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dd = root / "data_dir"
            dd.mkdir()
            pref_dir = root / "my_rocm_py"
            pref_py = pref_dir / ("python.exe" if os.name == "nt" else "python")
            pref_scripts = pref_dir / "Scripts"
            pref_scripts.mkdir(parents=True, exist_ok=True)
            pref_py.write_bytes(b"pref-py")
            cmake_name = "cmake.exe" if os.name == "nt" else "cmake"
            ninja_name = "ninja.exe" if os.name == "nt" else "ninja"
            (pref_scripts / cmake_name).write_bytes(b"pref-cmake")
            (pref_scripts / ninja_name).write_bytes(b"pref-ninja")
            core, devel, _ = self._create_fake_rocm_layout(root, "pref")

            def _fake_probe(exe: str) -> dict[str, object] | None:
                if Path(exe).resolve() == pref_py.resolve():
                    return {
                        "python": str(pref_py.resolve()),
                        "core": str(core),
                        "devel": str(devel),
                        "libraries": [],
                    }
                return None

            with (
                mock.patch.object(toolchain_mod, "_probe_python_rocm_sdk", side_effect=_fake_probe),
                mock.patch.object(toolchain_mod, "_probe_tool_version", return_value="1.0.0"),
                mock.patch.object(toolchain_mod, "_find_vs_build_tools", return_value=(None, None)),
                mock.patch.object(toolchain_mod, "_find_windows_sdk_tools", return_value=(None, None)),
            ):
                report = detect_toolchain(preferred_rocm_python=str(pref_py), data_dir=dd)

            self.assertEqual(Path(report.rocm_python or "").resolve(), pref_py.resolve())
            self.assertEqual(Path(report.cmake or "").resolve(), (pref_scripts / cmake_name).resolve())
            self.assertEqual(Path(report.ninja or "").resolve(), (pref_scripts / ninja_name).resolve())
            self.assertTrue(ti.is_component_usable("rocm_sdk", dd, report, preferred_rocm_python=str(pref_py)))

            # With cmake/ninja present from preferred Scripts, both rocm_sdk and toolchain_python are skipped
            plan_with_tools = ti.plan_toolchain_install(
                dd,
                report=report,
                gpu_archs=["gfx1201"],
                preferred_rocm_python=str(pref_py),
            )
            pending_with_tools = [c.id for c in plan_with_tools.pending_components]
            self.assertNotIn("rocm_sdk", pending_with_tools)
            self.assertNotIn("toolchain_python", pending_with_tools)

            # Without cmake/ninja, rocm_sdk is still skipped while toolchain_python + cmake_ninja are planned
            report_no_cmake = ToolchainReport(
                rocm_python=report.rocm_python,
                rocm_sdk_core=report.rocm_sdk_core,
                rocm_sdk_devel=report.rocm_sdk_devel,
                clang=report.clang,
                clangxx=report.clangxx,
            )
            plan_no_cmake = ti.plan_toolchain_install(
                dd,
                report=report_no_cmake,
                gpu_archs=["gfx1201"],
                preferred_rocm_python=str(pref_py),
            )
            pending_no_cmake = [c.id for c in plan_no_cmake.pending_components]
            self.assertNotIn("rocm_sdk", pending_no_cmake)
            self.assertIn("toolchain_python", pending_no_cmake)
            self.assertIn("cmake_ninja", pending_no_cmake)
            self.assertFalse(plan_no_cmake.is_blocked)

    def test_preferred_rocm_python_missing_file_does_not_fallback_and_blocks_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dd = root / "data_dir"
            tc_py = ti.toolchain_python_exe(dd)
            tc_py.parent.mkdir(parents=True, exist_ok=True)
            tc_py.write_bytes(b"tc-py")
            core, devel, _ = self._create_fake_rocm_layout(dd, "tc")

            missing_pref = str(root / "missing_rocm" / ("python.exe" if os.name == "nt" else "python"))

            def _fake_probe(exe: str) -> dict[str, object] | None:
                if Path(exe).resolve() == tc_py.resolve():
                    return {
                        "python": str(tc_py.resolve()),
                        "core": str(core),
                        "devel": str(devel),
                        "libraries": [],
                    }
                return None

            with (
                mock.patch.object(toolchain_mod, "_probe_python_rocm_sdk", side_effect=_fake_probe),
                mock.patch.object(toolchain_mod, "_probe_tool_version", return_value="1.0.0"),
                mock.patch.object(toolchain_mod, "_find_vs_build_tools", return_value=(None, None)),
                mock.patch.object(toolchain_mod, "_find_windows_sdk_tools", return_value=(None, None)),
            ):
                self.assertEqual(
                    toolchain_mod._collect_python_candidates(missing_pref, data_dir=dd),
                    [],
                )
                report = detect_toolchain(preferred_rocm_python=missing_pref, data_dir=dd)
                managed_report = detect_toolchain(data_dir=dd)

            self.assertIsNone(report.rocm_python)
            self.assertIsNone(report.rocm_sdk_core)
            self.assertIsNone(report.rocm_sdk_devel)
            self.assertFalse(report.ready)
            self.assertTrue(report.rocm_override_blocked)
            override_item = next(
                (i for i in report.items if i.name == "rocm_sdk_override"),
                None,
            )
            self.assertIsNotNone(override_item)
            assert override_item is not None
            self.assertEqual(override_item.status, "missing")
            self.assertIn(missing_pref, override_item.detail_zh)
            self.assertIn("不可用", override_item.detail_zh)
            self.assertIn("清空", override_item.fix_zh)
            self.assertIn(missing_pref, override_item.detail_en)
            self.assertIn("clear", override_item.fix_en.lower())

            self.assertFalse(
                ti.is_component_usable("rocm_sdk", dd, report, preferred_rocm_python=missing_pref)
            )
            # Even if a report from managed toolchain Python is supplied, strict override rejects it
            self.assertFalse(
                ti.is_component_usable("rocm_sdk", dd, managed_report, preferred_rocm_python=missing_pref)
            )

            plan = ti.plan_toolchain_install(
                dd,
                report=report,
                gpu_archs=["gfx1201"],
                preferred_rocm_python=missing_pref,
            )
            self.assertTrue(plan.is_blocked)
            self.assertIn(missing_pref, plan.blocked_reason)
            self.assertEqual(plan.blocked_reason_key, "builder.rocm.override_blocked")
            rocm_comp = next(c for c in plan.components if c.id == "rocm_sdk")
            self.assertTrue(rocm_comp.blocked)
            self.assertFalse(rocm_comp.already_installed)
            self.assertEqual(rocm_comp.skip_reason, "blocked_by_preferred_rocm_python")
            self.assertNotIn("rocm_sdk", [c.id for c in plan.pending_components])

            res = ti.install_toolchain(plan)
            self.assertEqual(res.status, "failed")
            self.assertEqual(res.failed_component, "rocm_sdk")

    def test_preferred_rocm_python_exists_without_rocm_does_not_fallback_and_blocks_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dd = root / "data_dir"
            tc_py = ti.toolchain_python_exe(dd)
            tc_py.parent.mkdir(parents=True, exist_ok=True)
            tc_py.write_bytes(b"tc-py")
            core, devel, _ = self._create_fake_rocm_layout(dd, "tc")

            no_rocm_py = root / "plain_python" / ("python.exe" if os.name == "nt" else "python")
            no_rocm_py.parent.mkdir(parents=True, exist_ok=True)
            no_rocm_py.write_bytes(b"plain-py")

            def _fake_probe_no_rocm(exe: str) -> dict[str, object] | None:
                if Path(exe).resolve() == tc_py.resolve():
                    return {
                        "python": str(tc_py.resolve()),
                        "core": str(core),
                        "devel": str(devel),
                        "libraries": [],
                    }
                if Path(exe).resolve() == no_rocm_py.resolve():
                    return {
                        "python": str(no_rocm_py.resolve()),
                        "core": None,
                        "devel": None,
                        "libraries": [],
                    }
                return None

            with (
                mock.patch.object(toolchain_mod, "_probe_python_rocm_sdk", side_effect=_fake_probe_no_rocm),
                mock.patch.object(toolchain_mod, "_probe_tool_version", return_value="1.0.0"),
                mock.patch.object(toolchain_mod, "_find_vs_build_tools", return_value=(None, None)),
                mock.patch.object(toolchain_mod, "_find_windows_sdk_tools", return_value=(None, None)),
            ):
                report = detect_toolchain(preferred_rocm_python=str(no_rocm_py), data_dir=dd)

            self.assertIsNone(report.rocm_python)
            self.assertFalse(report.ready)
            self.assertTrue(report.rocm_override_blocked)
            override_item = next(i for i in report.items if i.name == "rocm_sdk_override")
            self.assertEqual(override_item.status, "missing")
            self.assertIn(str(no_rocm_py), override_item.detail_zh)
            self.assertFalse(
                ti.is_component_usable("rocm_sdk", dd, report, preferred_rocm_python=str(no_rocm_py))
            )

            plan = ti.plan_toolchain_install(
                dd,
                report=report,
                gpu_archs=["gfx1201"],
                preferred_rocm_python=str(no_rocm_py),
            )
            self.assertTrue(plan.is_blocked)
            self.assertNotIn("rocm_sdk", [c.id for c in plan.pending_components])
            rocm_comp = next(c for c in plan.components if c.id == "rocm_sdk")
            self.assertTrue(rocm_comp.blocked)

            # Also verify unrunnable preferred Python (probe returns None) does not fall back
            with (
                mock.patch.object(toolchain_mod, "_probe_python_rocm_sdk", return_value=None),
                mock.patch.object(toolchain_mod, "_probe_tool_version", return_value="1.0.0"),
                mock.patch.object(toolchain_mod, "_find_vs_build_tools", return_value=(None, None)),
                mock.patch.object(toolchain_mod, "_find_windows_sdk_tools", return_value=(None, None)),
            ):
                report_unrunnable = detect_toolchain(preferred_rocm_python=str(no_rocm_py), data_dir=dd)
            self.assertTrue(report_unrunnable.rocm_override_blocked)
            self.assertIsNone(report_unrunnable.rocm_python)

    def test_preferred_rocm_python_empty_preserves_managed_toolchain_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            tc_py = ti.toolchain_python_exe(dd)
            tc_py.parent.mkdir(parents=True, exist_ok=True)
            tc_py.write_bytes(b"tc-py")
            core, devel, _ = self._create_fake_rocm_layout(dd, "tc")

            def _fake_probe(exe: str) -> dict[str, object] | None:
                if Path(exe).resolve() == tc_py.resolve():
                    return {
                        "python": str(tc_py.resolve()),
                        "core": str(core),
                        "devel": str(devel),
                        "libraries": [],
                    }
                return None

            with (
                mock.patch.object(toolchain_mod, "_probe_python_rocm_sdk", side_effect=_fake_probe),
                mock.patch.object(toolchain_mod, "_probe_tool_version", return_value="1.0.0"),
                mock.patch.object(toolchain_mod, "_find_vs_build_tools", return_value=(None, None)),
                mock.patch.object(toolchain_mod, "_find_windows_sdk_tools", return_value=(None, None)),
            ):
                for empty_val in (None, "", "   "):
                    report = detect_toolchain(preferred_rocm_python=empty_val, data_dir=dd)
                    self.assertFalse(report.rocm_override_blocked)
                    self.assertEqual(Path(report.rocm_python or "").resolve(), tc_py.resolve())
                    self.assertTrue(ti.is_component_usable("rocm_sdk", dd, report, preferred_rocm_python=empty_val))
                    plan = ti.plan_toolchain_install(dd, report=report, gpu_archs=["gfx1201"], preferred_rocm_python=empty_val)
                    self.assertFalse(plan.is_blocked)
                    rocm_comp = next(c for c in plan.components if c.id == "rocm_sdk")
                    self.assertTrue(rocm_comp.already_installed)
                    self.assertFalse(rocm_comp.blocked)

    def test_legacy_detect_toolchain_without_data_dir_still_scans_system(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sys_py = root / ("python.exe" if os.name == "nt" else "python")
            sys_py.write_bytes(b"sys-py")
            core, devel, _ = self._create_fake_rocm_layout(root, "legacy")

            def _fake_probe(exe: str) -> dict[str, object] | None:
                if Path(exe).resolve() == sys_py.resolve():
                    return {
                        "python": str(sys_py.resolve()),
                        "core": str(core),
                        "devel": str(devel),
                        "libraries": [],
                    }
                return None

            with (
                mock.patch.object(toolchain_mod.sys, "executable", str(sys_py)),
                mock.patch.object(toolchain_mod, "_probe_python_rocm_sdk", side_effect=_fake_probe),
                mock.patch.object(toolchain_mod, "_probe_tool_version", return_value="1.0.0"),
                mock.patch.object(toolchain_mod, "_find_vs_build_tools", return_value=(None, None)),
                mock.patch.object(toolchain_mod, "_find_windows_sdk_tools", return_value=(None, None)),
            ):
                report = detect_toolchain()
            self.assertEqual(Path(report.rocm_python or "").resolve(), sys_py.resolve())

    def test_main_cli_passes_data_dir_and_preferred_to_detect_toolchain(self) -> None:
        import contextlib
        from rdna_launcher import main as main_mod
        from rdna_launcher.core.settings import LauncherSettings, save_settings
        from rdna_launcher.paths import resolve_paths

        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            paths = resolve_paths(cli_data_dir=str(dd))
            paths.ensure_dirs()
            custom_py = str(dd / "custom" / "python.exe")
            cfg = LauncherSettings(last_run_config={"preferred_rocm_python": custom_py})
            save_settings(paths.settings_file, cfg)

            with (
                mock.patch.object(main_mod, "detect_toolchain", return_value=ToolchainReport()) as m_detect,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc_check = main_mod.main(["--check-toolchain", "--data-dir", str(dd)])
                rc_info = main_mod.main(["--info", "--data-dir", str(dd)])

            self.assertEqual(rc_check, 0)
            self.assertEqual(rc_info, 0)
            self.assertEqual(m_detect.call_count, 2)
            for call in m_detect.call_args_list:
                self.assertEqual(Path(call.kwargs["data_dir"]).resolve(), paths.data_dir.resolve())
                self.assertEqual(call.kwargs["preferred_rocm_python"], custom_py)


if __name__ == "__main__":
    unittest.main()
