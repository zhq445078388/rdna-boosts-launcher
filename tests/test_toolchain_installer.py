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
            report = ToolchainReport(
                ready=True,
                rocm_python="C:/fake/python.exe",
                rocm_sdk_core="C:/fake/core",
                rocm_sdk_devel="C:/fake/devel",
                clang="C:/fake/clang.exe",
                clangxx="C:/fake/clang++.exe",
                cmake="C:/fake/cmake.exe",
                ninja="C:/fake/ninja.exe",
                git="C:/fake/git.exe",
                vcvars64="C:/fake/vcvars64.bat",
                mt_exe="C:/fake/mt.exe",
                rc_exe="C:/fake/rc.exe",
            )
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
            report = ToolchainReport(
                git="C:/fake/git.exe",
                vcvars64="C:/fake/vcvars64.bat",
                mt_exe="C:/fake/mt.exe",
                rc_exe="C:/fake/rc.exe",
            )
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
            part.write_bytes(b"HELLO_")
            seen_headers: list[dict[str, str]] = []
            seen_proxies: list[str] = []

            class _FakeOpener:
                def open(self, req: ti.urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
                    seen_headers.append(dict(req.header_items()))
                    return _FakeHTTPResponse(
                        b"WORLD!",
                        status=206,
                        headers={"Content-Range": "bytes 6-11/12", "Content-Length": "6"},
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
            py_exe = ti.toolchain_python_exe(dd)
            py_exe.parent.mkdir(parents=True, exist_ok=True)
            py_exe.write_bytes(b"fake")

            report = ToolchainReport(
                vcvars64="C:/vs/vcvars64.bat",
                mt_exe="C:/sdk/mt.exe",
                rc_exe="C:/sdk/rc.exe",
            )
            plan = ti.plan_toolchain_install(dd, report=report, gpu_archs=["gfx1201"])
            self.assertEqual([c.id for c in plan.pending_components], ["cmake_ninja", "rocm_sdk"])

            executed_cmds: list[list[str]] = []

            def _fake_subproc(cmd: list[str], **_kw: object) -> tuple[int, str]:
                executed_cmds.append(list(cmd))
                return 0, "ok"

            with mock.patch.object(ti, "_run_subprocess", side_effect=_fake_subproc):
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
        report = ToolchainReport(
            rocm_python="C:/fake/python.exe",
            rocm_sdk_core="C:/fake/core",
            rocm_sdk_devel="C:/fake/devel",
            clang="C:/fake/clang.exe",
            clangxx="C:/fake/clang++.exe",
            cmake="C:/fake/cmake.exe",
            ninja="C:/fake/ninja.exe",
            git="C:/fake/git.exe",
        )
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
            with (
                mock.patch.object(ti, "download_file_resumable", side_effect=self._fake_download),
                mock.patch.object(ti, "_shell_execute_runas", return_value=0),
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


if __name__ == "__main__":
    unittest.main()
