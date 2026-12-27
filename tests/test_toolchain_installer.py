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


def _make_zip(path: Path, files: dict[str, bytes]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, data in files.items():
            zf.writestr(arc, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        py = base / "python.exe"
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
    def test_mingit_sha256_mismatch_raises_and_does_not_extract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            src_zip = dd / "source_mingit.zip"
            _make_zip(src_zip, {"cmd/git.exe": b"fake-git"})
            bad_sha = "0" * 64

            release_json = json.dumps({
                "body": f"Filename | SHA-256\nMinGit-2.47.1-64-bit.zip | {bad_sha}\n",
                "assets": [
                    {
                        "name": "MinGit-2.47.1-64-bit.zip",
                        "browser_download_url": ti.MINGIT_RELEASES_API_URL,
                        "size": src_zip.stat().st_size,
                    }
                ],
            })

            def _fake_dl(url: str, dest: Path, **_kw: object) -> Path:
                Path(dest).parent.mkdir(parents=True, exist_ok=True)
                Path(dest).write_bytes(src_zip.read_bytes())
                return Path(dest)

            plan = ti.plan_toolchain_install(dd, report=ToolchainReport(), gpu_archs=["gfx1201"])
            with (
                mock.patch.object(ti, "_http_get_text", return_value=release_json),
                mock.patch.object(ti, "download_file_resumable", side_effect=_fake_dl),
            ):
                res = ti.install_toolchain(plan)

            self.assertEqual(res.status, "failed")
            self.assertEqual(res.failed_component, "mingit")
            self.assertIn("SHA-256 mismatch", res.error)
            self.assertFalse((dd / "toolchain" / "git" / "cmd" / "git.exe").exists())

    def test_mingit_missing_sha_in_release_notes_fails_strictly(self) -> None:
        release_json = json.dumps({
            "body": "No checksums listed here.",
            "assets": [
                {
                    "name": "MinGit-2.47.1-64-bit.zip",
                    "browser_download_url": ti.MINGIT_RELEASES_API_URL,
                    "size": 100,
                }
            ],
        })
        with mock.patch.object(ti, "_http_get_text", return_value=release_json):
            with self.assertRaises(ti.ChecksumMismatchError):
                ti.resolve_mingit_release()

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
                mock.patch.object(ti, "verify_authenticode_microsoft", return_value=None),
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
                mock.patch.object(ti, "verify_authenticode_microsoft", return_value=None),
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
                mock.patch.object(ti, "verify_authenticode_microsoft", return_value=None),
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
                mock.patch.object(ti, "verify_authenticode_microsoft", return_value=None),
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
            good_sha = _make_zip(src_zip, {"README.txt": b"no git exe here"})
            release_json = json.dumps({
                "body": f"MinGit-2.47.1-64-bit.zip | {good_sha}\n",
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

    def test_p2_1_python_embed_sha256_mismatch_fails_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            src_zip = dd / "py_embed.zip"
            _make_zip(src_zip, {"python.exe": b"fake-py", "python311._pth": b"#import site\n"})
            cfg = ti.InstallerConfig(python_embed_sha256="f" * 64)
            report = _make_disk_report(dd, git=True, vs=True)
            plan = ti.plan_toolchain_install(dd, report=report, gpu_archs=["gfx1201"])

            class _FakeOpener:
                def open(self, _req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    data = src_zip.read_bytes()
                    return _FakeHTTPResponse(
                        data, status=200, headers={"Content-Length": str(len(data))}
                    )

            with mock.patch.object(ti, "_build_opener", return_value=_FakeOpener()):
                res = ti.install_toolchain(plan, config=cfg)

            self.assertEqual(res.status, "failed")
            self.assertEqual(res.failed_component, "toolchain_python")
            self.assertIn("SHA-256", res.error)
            self.assertFalse(ti.toolchain_python_exe(dd).exists())

    def test_p2_1_vs_buildtools_rejects_unsigned_and_non_microsoft_signature(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            report = _make_disk_report(dd, rocm=True, cmake_ninja=True, git=True)
            plan = ti.plan_toolchain_install(dd, report=report, gpu_archs=["gfx1201"])

            def _fake_dl(_url: str, dest: Path, **_kw: object) -> Path:
                Path(dest).parent.mkdir(parents=True, exist_ok=True)
                Path(dest).write_bytes(b"fake-vs-exe")
                return Path(dest)

            for ps_payload in (
                {"Status": "NotSigned", "StatusMessage": "Not signed", "Subject": ""},
                {
                    "Status": "Valid",
                    "StatusMessage": "Valid",
                    "Subject": "CN=Evil Corp, O=Evil Corp, C=US",
                },
            ):
                fake_proc = subprocess.CompletedProcess(
                    args=["powershell"],
                    returncode=0,
                    stdout=json.dumps(ps_payload),
                    stderr="",
                )
                with (
                    mock.patch.object(ti, "download_file_resumable", side_effect=_fake_dl),
                    mock.patch.object(ti.subprocess, "run", return_value=fake_proc) as mock_run,
                    mock.patch.object(ti, "_shell_execute_runas") as mock_runas,
                ):
                    res = ti.install_toolchain(plan)

                self.assertEqual(res.status, "failed")
                self.assertEqual(res.failed_component, "vs_buildtools")
                mock_runas.assert_not_called()
                mock_run.assert_called_once()
                cmd_arg = mock_run.call_args[0][0]
                self.assertIsInstance(cmd_arg, list)
                self.assertFalse(mock_run.call_args[1].get("shell", False))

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

    def test_p2_1_vs_buildtools_accepts_valid_microsoft_signature(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dd = Path(td)
            report = _make_disk_report(dd, rocm=True, cmake_ninja=True, git=True)
            plan = ti.plan_toolchain_install(dd, report=report, gpu_archs=["gfx1201"])

            def _fake_dl(_url: str, dest: Path, **_kw: object) -> Path:
                Path(dest).parent.mkdir(parents=True, exist_ok=True)
                Path(dest).write_bytes(b"fake-vs-exe")
                return Path(dest)

            valid_proc = subprocess.CompletedProcess(
                args=["powershell"],
                returncode=0,
                stdout=json.dumps({
                    "Status": "Valid",
                    "StatusMessage": "Signature verified.",
                    "Subject": "CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US",
                }),
                stderr="",
            )
            vs_ready = _make_disk_report(dd, vs=True)
            with (
                mock.patch.object(ti, "download_file_resumable", side_effect=_fake_dl),
                mock.patch.object(ti.subprocess, "run", return_value=valid_proc) as mock_run,
                mock.patch.object(ti, "_shell_execute_runas", return_value=0) as mock_runas,
                mock.patch.object(ti, "detect_toolchain", return_value=vs_ready),
            ):
                res = ti.install_toolchain(plan)

            self.assertEqual(res.status, "succeeded")
            mock_run.assert_called_once()
            mock_runas.assert_called_once()


class TestRound2ReviewRegressions(unittest.TestCase):
    def test_r2_p1_authenticode_strict_o_and_rdn_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "vs_BuildTools.exe"
            exe.write_bytes(b"fake-vs-exe")

            def _run_verify(status: str, subject: str) -> None:
                fake_proc = subprocess.CompletedProcess(
                    args=["powershell"],
                    returncode=0,
                    stdout=json.dumps({
                        "Status": status,
                        "StatusMessage": status,
                        "Subject": subject,
                    }),
                    stderr="",
                )
                with mock.patch.object(ti.subprocess, "run", return_value=fake_proc):
                    ti.verify_authenticode_microsoft(exe)

            # Should pass: Status == "Valid" and parsed O == "Microsoft Corporation"
            for valid_subject in (
                "CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US",
                'CN="Microsoft Corporation", O="Microsoft Corporation", L=Redmond, C=US',
                r'CN=Microsoft\, Build, O="Microsoft Corporation", L=Redmond, C=US',
            ):
                _run_verify("Valid", valid_subject)

            # Should reject: non-Valid status
            for bad_status in ("NotSigned", "HashMismatch", "UnknownError", "valid"):
                with self.assertRaises(ti.ToolchainInstallError, msg=f"status={bad_status}"):
                    _run_verify(
                        bad_status,
                        "CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US",
                    )

            # Should reject: O not strictly equal to "Microsoft Corporation" or spoofed via quotes/escapes
            for bad_subject in (
                "O=Microsoft Evil Corp",
                "CN=Microsoft Corporation, O=Microsoft Evil Corp, L=Redmond, C=US",
                'CN="Evil, O=Microsoft Corporation", O=Evil Corp, C=US',
                r"CN=Evil\, O=Microsoft Corporation, O=Evil Corp, C=US",
                r"CN=Microsoft Corporation, O=Microsoft\, Corporation, C=US",
                "CN=Microsoft Corporation, L=Redmond, C=US",
            ):
                with self.assertRaises(ti.ToolchainInstallError, msg=f"subject={bad_subject}"):
                    _run_verify("Valid", bad_subject)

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

            fail_proc = subprocess.CompletedProcess(args=[str(py_exe)], returncode=1, stdout="", stderr="No module")
            with mock.patch.object(ti.subprocess, "run", return_value=fail_proc):
                self.assertFalse(ti.is_component_usable("toolchain_python", dd))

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

            real_report = ToolchainReport(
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


if __name__ == "__main__":
    unittest.main()
