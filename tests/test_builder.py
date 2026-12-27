"""Pure-CPU unit tests for Phase 2 builder modules (zero GPU / zero llama-server.exe)."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from rdna_launcher.builder import (
    DEFAULT_FA_QUANTS,
    BuildOptions,
    BuildSnapshotManager,
    PatchApplyError,
    PatchError,
    PatchVerificationError,
    RdnaBuildRunner,
    ReleaseManifest,
    ToolchainReport,
    build_clean_cmake_env,
    detect_toolchain,
    generate_build_plan,
    generate_cmake_configure_cmd,
    list_wip_patches,
    load_release_manifest,
    ordered_default_patches,
    package_build_output,
    prepare_patched_worktree,
    resolve_build_shape,
    sync_repositories,
    verify_patch_sha256,
)
from rdna_launcher.builder.patches import _redact_credentials, _run_git, PatchError
from rdna_launcher.core.settings import LauncherSettings, load_settings
from rdna_launcher.hardware.rocm_runtime import CORE_ROCM_DLLS, copy_rocm_runtime, sha256_file
from rdna_launcher.main import main as cli_main
from rdna_launcher.paths import LauncherPaths


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged = os.environ.copy()
    merged.update({
        "GIT_AUTHOR_NAME": "Test Author",
        "GIT_AUTHOR_EMAIL": "author@test.invalid",
        "GIT_COMMITTER_NAME": "Test Author",
        "GIT_COMMITTER_EMAIL": "author@test.invalid",
    })
    if env:
        merged.update(env)
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=merged,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout.strip()


def _create_mock_bin(root: Path, *, include_hipblaslt: bool = True) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in ("llama-server.exe", "ggml-hip.dll", "ggml.dll", "llama.dll"):
        (root / name).write_bytes(b"MOCKBIN-" + name.encode("ascii"))
    for name in CORE_ROCM_DLLS:
        (root / name).write_bytes(b"MOCKROCM-" + name.encode("ascii"))
    rocblas_lib = root / "rocblas" / "library"
    rocblas_lib.mkdir(parents=True, exist_ok=True)
    (rocblas_lib / "TensileLibrary.dat").write_bytes(b"rb")
    if include_hipblaslt:
        hb_lib = root / "hipblaslt" / "library"
        hb_lib.mkdir(parents=True, exist_ok=True)
        (hb_lib / "hipblasltTransform.hsaco").write_bytes(b"hb")


class TestToolchain(unittest.TestCase):
    def test_detect_toolchain_readonly_and_clean_env(self) -> None:
        report = detect_toolchain()
        self.assertIsInstance(report, ToolchainReport)
        self.assertTrue(report.cmake, "expected cmake on test host")
        self.assertTrue(report.ninja, "expected ninja on test host")
        self.assertTrue(report.git, "expected git on test host")
        if os.name == "nt":
            self.assertTrue(report.mt_exe, "expected mt.exe on Windows host")
            self.assertTrue(report.rc_exe, "expected rc.exe on Windows host")
        names = {item.name for item in report.items}
        self.assertTrue({"rocm_sdk", "clang", "cmake", "ninja", "git", "windows_sdk_mt_rc"}.issubset(names))

        # Test build_clean_cmake_env strips ROCM_PATH and HIP_PATH case-insensitively
        fake_report = ToolchainReport(
            ready=True,
            rocm_sdk_devel=r"C:\fake\rocm\devel",
            clang=r"C:\fake\llvm\bin\clang.exe",
            clangxx=r"C:\fake\llvm\bin\clang++.exe",
            cmake=r"C:\fake\tools\cmake.exe",
            ninja=r"C:\fake\tools\ninja.exe",
            mt_exe=r"C:\fake\winsdk\x64\mt.exe",
            rc_exe=r"C:\fake\winsdk\x64\rc.exe",
        )
        dirty_env = {
            "ROCM_PATH": r"C:\stale\rocm",
            "hip_path": r"C:\stale\hip",
            "Path": os.pathsep.join([r"C:\fake\tools", r"C:\Windows\System32"]),
            "KEEP_ME": "1",
        }
        clean = build_clean_cmake_env(fake_report, base_env=dirty_env)
        upper_keys = {k.upper() for k in clean}
        self.assertNotIn("ROCM_PATH", upper_keys)
        self.assertNotIn("HIP_PATH", upper_keys)
        self.assertEqual(clean["KEEP_ME"], "1")
        path_key = next(k for k in clean if k.upper() == "PATH")
        parts = clean[path_key].split(os.pathsep)
        self.assertEqual(parts[0], r"C:\fake\winsdk\x64")
        self.assertEqual(parts[1], r"C:\fake\llvm\bin")
        self.assertEqual(parts[2], r"C:\fake\tools")
        self.assertEqual(sum(1 for p in parts if p.lower() == r"c:\fake\tools"), 1)


class TestPatchesPipeline(unittest.TestCase):
    def _setup_mock_repos(self, root: Path) -> tuple[Path, Path, str, str]:
        upstream = root / "llama.cpp"
        rdna = root / "llama-cpp-rdna-boosts"
        upstream.mkdir(parents=True)
        rdna.mkdir(parents=True)

        _git(upstream, "init")
        (upstream / "README.txt").write_text("base\n", encoding="utf-8")
        (upstream / "A.txt").write_text("line1\n", encoding="utf-8")
        _git(upstream, "add", ".")
        _git(upstream, "commit", "-m", "base commit")
        base_sha = _git(upstream, "rev-parse", "HEAD")
        base_tree = _git(upstream, "rev-parse", "HEAD^{tree}")

        # Build two sequential patches (0000 official, 0300 temp)
        (upstream / "A.txt").write_text("line1\nofficial\n", encoding="utf-8")
        _git(upstream, "add", "A.txt")
        _git(upstream, "commit", "-m", "0000 official block")
        p0_text = _git(upstream, "format-patch", "-1", "--stdout", "HEAD")
        p0_path = rdna / "0000-official.patch"
        p0_path.write_text(p0_text + "\n", encoding="utf-8", newline="\n")

        (upstream / "B.txt").write_text("temporary\n", encoding="utf-8")
        _git(upstream, "add", "B.txt")
        _git(upstream, "commit", "-m", "0300 temp block")
        p3_text = _git(upstream, "format-patch", "-1", "--stdout", "HEAD")
        p3_path = rdna / "0300-temp.patch"
        p3_path.write_text(p3_text + "\n", encoding="utf-8", newline="\n")

        expected_tip = _git(upstream, "rev-parse", "HEAD")
        expected_tree = _git(upstream, "rev-parse", "HEAD^{tree}")

        # Realistic plain unified diff (matching real rdna-pr-repo rdna-boosts-all.patch)
        unified_diff = _git(upstream, "diff", base_sha, expected_tip)
        all_patch_path = rdna / "rdna-boosts-all.patch"
        all_patch_path.write_text(unified_diff + "\n", encoding="utf-8", newline="\n")

        # Extra WIP patch on top of expected_tip
        (upstream / "WIP.txt").write_text("experimental\n", encoding="utf-8")
        _git(upstream, "add", "WIP.txt")
        _git(upstream, "commit", "-m", "wip exp")
        wip_dir = rdna / "wip"
        wip_dir.mkdir(parents=True)
        wip_patch = wip_dir / "exp.patch"
        wip_patch.write_text(_git(upstream, "format-patch", "-1", "--stdout", "HEAD") + "\n", encoding="utf-8", newline="\n")

        # Reset upstream back to base commit
        _git(upstream, "reset", "--hard", base_sha)

        # Optional patch placeholder (must be excluded by ordered_default_patches)
        opt_patch = rdna / "0100-optional.patch"
        opt_patch.write_text("optional\n", encoding="utf-8")

        manifest = {
            "release": "v0.0.1-test",
            "base": base_sha,
            "base_tree": base_tree,
            "tip": expected_tip,
            "tree": expected_tree,
            "n_blocks": 2,
            "n_default": 1,
            "n_temporary": 1,
            "n_optional": 1,
            "all_patch_name": all_patch_path.name,
            "all_patch_sha256": sha256_file(all_patch_path),
            "patches": {
                "0300-temp.patch": sha256_file(p3_path),
                "0000-official.patch": sha256_file(p0_path),
                "0100-optional.patch": sha256_file(opt_patch),
            },
            "optional": {
                "0100-optional.patch": sha256_file(opt_patch),
            },
        }
        (rdna / "release.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return upstream, rdna, base_sha, expected_tree

    def test_ordering_wip_sha_and_worktree_apply(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rdna_patch_test_") as tmp:
            root = Path(tmp)
            upstream, rdna, _base_sha, expected_tree = self._setup_mock_repos(root)

            manifest = load_release_manifest(rdna)
            self.assertIsInstance(manifest, ReleaseManifest)
            self.assertEqual(
                ordered_default_patches(manifest),
                ["0000-official.patch", "0300-temp.patch"],
            )

            wip_items = list_wip_patches(rdna)
            self.assertEqual(len(wip_items), 1)
            self.assertEqual(wip_items[0]["name"], "exp.patch")

            # SHA-256 pass and tampered rejection
            verify_patch_sha256(rdna / "0000-official.patch", manifest.patches["0000-official.patch"])
            with self.assertRaises(PatchVerificationError):
                verify_patch_sha256(rdna / "0000-official.patch", "0" * 64)

            # Blocks mode: applies via git am and verifies exact tree SHA
            wt_blocks = root / "wt-blocks"
            res = prepare_patched_worktree(upstream, rdna, wt_blocks, mode="blocks", verify_tree=True)
            self.assertTrue(res["tree_verified"])
            self.assertEqual(res["tree"], expected_tree)
            self.assertEqual(res["applied_patches"], ["0000-official.patch", "0300-temp.patch"])
            self.assertTrue((wt_blocks / "B.txt").is_file())
            self.assertEqual(_git(wt_blocks, "rev-list", "--count", f"{manifest.base}..HEAD"), "2")

            # Blocks mode + stacked wip/exp.patch
            wt_wip = root / "wt-wip"
            res_wip = prepare_patched_worktree(
                upstream,
                rdna,
                wt_wip,
                mode="blocks",
                extra_patches=[Path(wip_items[0]["path"])],
                verify_tree=True,
            )
            self.assertFalse(res_wip["tree_verified"])  # extra patch stacked on top
            self.assertTrue((wt_wip / "WIP.txt").is_file())
            self.assertEqual(_git(wt_wip, "rev-list", "--count", f"{manifest.base}..HEAD"), "3")

            # P0-2: mode="all_patch" on real plain unified diff raises clear PatchApplyError
            all_patch_content = (rdna / "rdna-boosts-all.patch").read_text(encoding="utf-8")
            self.assertTrue(all_patch_content.startswith("diff --git "))
            wt_all = root / "wt-all"
            with self.assertRaises(PatchApplyError) as ctx:
                prepare_patched_worktree(upstream, rdna, wt_all, mode="all_patch")
            self.assertIn("unified diff", str(ctx.exception).lower())
            self.assertIn("blocks", str(ctx.exception).lower())
            self.assertFalse(wt_all.exists())

    def test_tampered_patch_and_conflict_cleanup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rdna_patch_err_") as tmp:
            root = Path(tmp)
            upstream, rdna, _base_sha, _expected_tree = self._setup_mock_repos(root)

            # Tamper patch content -> PatchVerificationError
            p0 = rdna / "0000-official.patch"
            orig_bytes = p0.read_bytes()
            p0.write_bytes(orig_bytes + b"\n# tampered\n")
            wt_bad = root / "wt-bad"
            with self.assertRaises(PatchVerificationError):
                prepare_patched_worktree(upstream, rdna, wt_bad, mode="blocks")
            self.assertFalse(wt_bad.exists())

            # Restore exact bytes and inject conflicting extra patch -> PatchApplyError + cleanup
            p0.write_bytes(orig_bytes)
            conflict_patch = root / "conflict.patch"
            conflict_patch.write_text(
                "From 1111111111111111111111111111111111111111 Mon Sep 17 00:00:00 2001\n"
                "From: Test <test@test.invalid>\n"
                "Date: Mon, 1 Jan 2024 00:00:00 +0000\n"
                "Subject: [PATCH] conflict\n\n---\n A.txt | 1 -\n 1 file changed, 1 deletion(-)\n\n"
                "diff --git a/A.txt b/A.txt\nindex 0000000..1111111 100644\n--- a/A.txt\n+++ b/A.txt\n"
                "@@ -1 +1 @@\n-nonexistent line that will fail\n+boom\n--\n2.40.0\n",
                encoding="utf-8",
            )
            wt_conflict = root / "wt-conflict"
            with self.assertRaises(PatchApplyError):
                prepare_patched_worktree(
                    upstream,
                    rdna,
                    wt_conflict,
                    mode="blocks",
                    extra_patches=[conflict_patch],
                )
            self.assertFalse(wt_conflict.exists(), "broken worktree must be cleaned up on git am failure")

    def test_sync_repositories_proxy_only_when_set_and_credential_redaction(self) -> None:
        recorded_cmds: list[list[str]] = []
        logs: list[str] = []

        def fake_run_git(args, **kwargs):
            proxy_url = kwargs.get("proxy_url", "")
            cmd = ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf"]
            if proxy_url:
                cmd.extend(["-c", f"http.proxy={proxy_url}"])
            cmd.extend(args)
            recorded_cmds.append(cmd)
            if args[0] == "clone":
                target = Path(args[-1])
                (target / ".git").mkdir(parents=True, exist_ok=True)
            return 0, "", ""

        with tempfile.TemporaryDirectory(prefix="rdna_sync_") as tmp:
            with mock.patch("rdna_launcher.builder.patches._run_git", side_effect=fake_run_git):
                sync_repositories(Path(tmp) / "r1", proxy_url="")
                sync_repositories(
                    Path(tmp) / "r2",
                    llama_url="https://tok:supersecret@example.com/llama.cpp.git",
                    proxy_url="http://user:pw123@proxy.example:8080",
                    log_cb=logs.append,
                )
        for cmd in recorded_cmds:
            self.assertIn("core.autocrlf=false", cmd)
            self.assertIn("core.eol=lf", cmd)
        self.assertFalse(any("http.proxy=" in part for part in recorded_cmds[0]))
        self.assertFalse(any("http.proxy=" in part for part in recorded_cmds[1]))
        self.assertIn("http.proxy=http://user:pw123@proxy.example:8080", recorded_cmds[2])
        self.assertIn("http.proxy=http://user:pw123@proxy.example:8080", recorded_cmds[3])
        self.assertIn("--config", recorded_cmds[2])
        self.assertIn("core.autocrlf=false", recorded_cmds[2])
        combined_logs = "\n".join(logs)
        self.assertNotIn("supersecret", combined_logs)
        self.assertIn("https://***@example.com/llama.cpp.git", combined_logs)
        self.assertEqual(
            _redact_credentials("fatal: proxy http://alice:s3cr3t@proxy.example:8080 failed"),
            "fatal: proxy http://***@proxy.example:8080 failed",
        )

    def test_sync_repositories_only_refreshes_stale_line_endings(self) -> None:
        commands: list[list[str]] = []

        with tempfile.TemporaryDirectory(prefix="rdna_sync_lf_") as tmp:
            root = Path(tmp)
            for name in ("llama.cpp", "llama-cpp-rdna-boosts"):
                (root / name / ".git").mkdir(parents=True)
            def fake_run_git2(args, **kwargs):
                commands.append(list(args))
                if args[0] == "symbolic-ref": return 0, "origin/main\n", ""
                if args[0] == "show-ref": return 0, "", ""
                if args[0] == "ls-files" and "--eol" in args: return 0, "", ""
                if args[0] == "ls-files" and "--others" in args: return 0, "", ""
                if args[0] == "ls-tree": return 0, "", ""
                return 0, "", ""
            with mock.patch("rdna_launcher.builder.patches._run_git", side_effect=fake_run_git2):
                sync_repositories(root, proxy_url="")

        self.assertEqual(commands.count(["config", "--local", "core.autocrlf", "false"]), 2)
        self.assertEqual(commands.count(["config", "--local", "core.eol", "lf"]), 2)
        self.assertFalse(any(cmd[:2] == ["rm", "-r"] for cmd in commands))
        self.assertEqual(commands.count(["reset", "--hard", "refs/remotes/origin/main"]), 2)

    def test_sync_repositories_refreshes_crlf_and_mixed_tracked_files(self) -> None:
        commands: list[list[str]] = []
        with tempfile.TemporaryDirectory(prefix="rdna_sync_eol_") as tmp:
            root = Path(tmp)
            for name in ("llama.cpp", "llama-cpp-rdna-boosts"):
                target = root / name
                (target / ".git").mkdir(parents=True)
                (target / "patches").mkdir()
                (target / "patches" / "crlf.patch").write_bytes(b"crlf")
                (target / "patches" / "mixed.patch").write_bytes(b"mixed")

            def fake_run_git(args, **kwargs):
                commands.append(list(args))
                if args[0] == "symbolic-ref": return 0, "origin/main\n", ""
                if args[0] == "show-ref": return 0, "", ""
                if args[0] == "ls-files" and "--others" in args: return 0, "", ""
                if args[0] == "ls-tree": return 0, "", ""
                if args[0] == "ls-files" and "--eol" in args:
                    return 0, "i/lf w/crlf attr/\tpatches/crlf.patch\0i/lf w/mixed attr/\tpatches/mixed.patch\0", ""
                return 0, "", ""

            with mock.patch("rdna_launcher.builder.patches._run_git", side_effect=fake_run_git):
                sync_repositories(root)
        self.assertEqual(commands.count(["reset", "--hard", "refs/remotes/origin/main"]), 4)
        self.assertEqual(commands.count(["ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z"]), 2)

    def test_sync_repositories_skips_eol_crlf_and_text_disabled_attributes(self) -> None:
        commands: list[list[str]] = []
        with tempfile.TemporaryDirectory(prefix="rdna_sync_attrs_") as tmp:
            root = Path(tmp)
            for name in ("llama.cpp", "llama-cpp-rdna-boosts"):
                target = root / name
                (target / ".git").mkdir(parents=True)
                (target / "crlf.txt").write_bytes(b"crlf")
                (target / "binary.txt").write_bytes(b"binary")

            def fake_run_git(args, **kwargs):
                commands.append(list(args))
                if args[0] == "symbolic-ref": return 0, "origin/main\n", ""
                if args[0] == "show-ref": return 0, "", ""
                if args[0] == "ls-files" and "--others" in args: return 0, "", ""
                if args[0] == "ls-tree": return 0, "", ""
                if args[0] == "ls-files" and "--eol" in args:
                    return 0, "i/lf w/crlf attr/eol=crlf attr/foo\tcrlf.txt\0i/lf w/mixed attr/-text\tbinary.txt\0", ""
                return 0, "", ""

            with mock.patch("rdna_launcher.builder.patches._run_git", side_effect=fake_run_git):
                sync_repositories(root)
            self.assertEqual(commands.count(["reset", "--hard", "refs/remotes/origin/main"]), 2)
            self.assertTrue(any(cmd[:2] == ["reset", "--hard"] for cmd in commands))
            self.assertTrue((root / "llama.cpp" / "crlf.txt").exists())
            self.assertTrue((root / "llama.cpp" / "binary.txt").exists())

    def test_sync_repositories_rejects_untracked_ignored_path_conflicts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rdna_sync_conflict_") as tmp:
            root = Path(tmp)
            for name in ("llama.cpp", "llama-cpp-rdna-boosts"):
                (root / name / ".git").mkdir(parents=True)

            def fake_run_git(args, **kwargs):
                if args[0] == "symbolic-ref": return 0, "origin/main\n", ""
                if args[0] == "show-ref": return 0, "", ""
                if args[0] == "ls-files" and "--others" in args: return 0, "build/\0", ""
                if args[0] == "ls-tree": return 0, "build/output.exe\0", ""
                return 0, "", ""

            with mock.patch("rdna_launcher.builder.patches._run_git", side_effect=fake_run_git):
                with self.assertRaises(PatchError) as ctx:
                    sync_repositories(root)
        self.assertIn("untracked path", str(ctx.exception))

    def test_sync_repositories_errors_when_all_default_refs_are_missing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rdna_sync_no_ref_") as tmp:
            root = Path(tmp)
            for name in ("llama.cpp", "llama-cpp-rdna-boosts"):
                (root / name / ".git").mkdir(parents=True)

            def fake_run_git(args, **kwargs):
                if args[0] == "symbolic-ref": return 1, "", "missing HEAD"
                if args[0] == "show-ref": return 1, "", "missing ref"
                return 0, "", ""

            with mock.patch("rdna_launcher.builder.patches._run_git", side_effect=fake_run_git):
                with self.assertRaises(PatchError) as ctx:
                    sync_repositories(root)
        self.assertIn("origin/main", str(ctx.exception))
        self.assertIn("origin/master", str(ctx.exception))

    def test_sync_repositories_falls_back_when_origin_head_was_pruned(self) -> None:
        commands: list[list[str]] = []
        with tempfile.TemporaryDirectory(prefix="rdna_sync_pruned_") as tmp:
            root = Path(tmp)
            for name in ("llama.cpp", "llama-cpp-rdna-boosts"):
                (root / name / ".git").mkdir(parents=True)

            def fake_run_git(args, **kwargs):
                commands.append(list(args))
                if args[0] == "symbolic-ref": return 0, "origin/removed\n", ""
                if args[0] == "show-ref":
                    return (0, "", "") if args[-1].endswith("origin/main") else (1, "", "")
                if args[0] == "ls-files" and "--others" in args: return 0, "", ""
                if args[0] == "ls-tree": return 0, "", ""
                return 0, "", ""

            with mock.patch("rdna_launcher.builder.patches._run_git", side_effect=fake_run_git):
                sync_repositories(root)
        self.assertEqual(commands.count(["reset", "--hard", "refs/remotes/origin/main"]), 2)

    def test_sync_repositories_falls_back_when_origin_head_missing(self) -> None:
        commands: list[list[str]] = []
        def fake_run_git(args, **kwargs):
            commands.append(list(args))
            if args[0] == "symbolic-ref": return 1, "", "missing HEAD"
            if args[0] == "show-ref": return (0, "", "") if args[-1].endswith("origin/main") else (1, "", "")
            if args[0] == "ls-files": return 0, "", ""
            if args[0] == "ls-tree": return 0, "", ""
            return 0, "", ""
        with tempfile.TemporaryDirectory(prefix="rdna_sync_fallback_") as tmp:
            root = Path(tmp)
            for name in ("llama.cpp", "llama-cpp-rdna-boosts"):
                (root / name / ".git").mkdir(parents=True)
            with mock.patch("rdna_launcher.builder.patches._run_git", side_effect=fake_run_git):
                sync_repositories(root)
        self.assertEqual(commands.count(["reset", "--hard", "refs/remotes/origin/main"]), 2)

    def test_run_git_injects_line_ending_options_on_command_line(self) -> None:
        class _Proc:
            pid = 1
            returncode = 0
            stdout = None
            stderr = None
            def poll(self): return 0
            def wait(self, **kwargs): return 0
        captured: dict[str, object] = {}
        with mock.patch("rdna_launcher.builder.patches.subprocess.Popen", side_effect=lambda cmd, **kw: (captured.update({"cmd": cmd, "env": kw["env"]}) or _Proc())):
            _run_git(["status"], proxy_url="http://proxy.invalid:7890")
        cmd = captured["cmd"]
        self.assertEqual(cmd[1:5], ["-c", "core.autocrlf=false", "-c", "core.eol=lf"])
        self.assertIn("-c", cmd)
        self.assertIn("http.proxy=http://proxy.invalid:7890", cmd)
        self.assertNotIn("GIT_CONFIG_COUNT", captured["env"])

    @unittest.skipUnless(os.name == "nt", "uses a Windows .cmd fake git")
    def test_run_git_cancel_and_timeout(self) -> None:
        # In-flight cancel interrupts a sleeping fake git while preserving -c options.
        with tempfile.TemporaryDirectory(prefix="rdna_fake_git_") as td:
            fake = Path(td) / "fake_git.cmd"
            fake.write_text(
                f'@echo off\r\n"{sys.executable}" -c "import time; time.sleep(20)"\r\n',
                encoding="utf-8",
            )
            ev = threading.Event()
            t_cancel = threading.Timer(0.25, ev.set)
            t_cancel.start()
            t0 = time.monotonic()
            try:
                with self.assertRaises(PatchError) as ctx:
                    _run_git(["--sleep"], git_exe=str(fake), cancel_event=ev, timeout=10.0)
            finally:
                t_cancel.cancel()
            self.assertIn("cancelled", str(ctx.exception).lower())
            self.assertLess(time.monotonic() - t0, 5.0)

            t1 = time.monotonic()
            with self.assertRaises(PatchError) as ctx_to:
                _run_git(["--sleep"], git_exe=str(fake), timeout=0.3)
            self.assertIn("timed out", str(ctx_to.exception).lower())
            self.assertLess(time.monotonic() - t1, 5.0)


class TestCompilerAndPackager(unittest.TestCase):
    def _fake_toolchain(self) -> ToolchainReport:
        return ToolchainReport(
            ready=True,
            rocm_sdk_devel=r"C:\mock\rocm\devel",
            rocm_sdk_core=r"C:\mock\rocm\core",
            rocm_sdk_libraries=[r"C:\mock\rocm\libs"],
            clang=r"C:\mock\llvm\bin\clang.exe",
            clangxx=r"C:\mock\llvm\bin\clang++.exe",
            cmake=r"C:\mock\tools\cmake.exe",
            ninja=r"C:\mock\tools\ninja.exe",
            rc_exe=r"C:\mock\winsdk\x64\rc.exe",
        )

    def test_shape_a_and_shape_b_cmake_flags(self) -> None:
        tc = self._fake_toolchain()

        # Shape A (single arch) + P3-2 semicolon-joined CMAKE_PREFIX_PATH
        opts_a = BuildOptions(gpu_targets=["gfx1201"], hip_graphs=True, hip_mmq_mfma=True, hip_no_vmm=True, hip_rccl=False)
        self.assertEqual(resolve_build_shape(opts_a), "shape_a")
        cmd_a = generate_cmake_configure_cmd(Path("src"), Path("build"), tc, opts_a)
        self.assertIn("-DCMAKE_C_COMPILER=C:/mock/llvm/bin/clang.exe", cmd_a)
        self.assertIn("-DCMAKE_CXX_COMPILER=C:/mock/llvm/bin/clang++.exe", cmd_a)
        self.assertIn("-DCMAKE_RC_COMPILER=C:/mock/winsdk/x64/rc.exe", cmd_a)
        for flag in (
            "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_PREFIX_PATH=C:/mock/rocm/devel;C:/mock/rocm/libs;C:/mock/rocm/core",
            "-DGPU_TARGETS=gfx1201",
            "-DAMDGPU_TARGETS=gfx1201",
            "-DGGML_HIP=ON",
            "-DGGML_BACKEND_DL=ON",
            "-DGGML_CPU=ON",
            "-DGGML_NATIVE=OFF",
            "-DGGML_HIP_GRAPHS=ON",
            "-DGGML_HIP_MMQ_MFMA=ON",
            "-DGGML_HIP_NO_VMM=ON",
            "-DGGML_HIP_RCCL=OFF",
            f"-DGGML_CUDA_FA_QUANTS={DEFAULT_FA_QUANTS}",
            "-DLLAMA_BUILD_WEBUI=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
        ):
            self.assertIn(flag, cmd_a)

        # Windows 2–3 mixed arches default to Shape A combined single library
        opts_mix_win = BuildOptions(gpu_targets=["gfx1201", "gfx1101"])
        self.assertEqual(resolve_build_shape(opts_mix_win, platform="win32"), "shape_a")
        self.assertEqual(resolve_build_shape(opts_mix_win, platform="linux"), "shape_b")
        plan_mix_win = generate_build_plan(Path("src"), Path("out"), tc, opts_mix_win, platform="win32")
        self.assertEqual(plan_mix_win["shape"], "shape_a")
        self.assertEqual(plan_mix_win["steps"][0]["label"], "configure (gfx1201;gfx1101)")
        self.assertEqual(plan_mix_win["steps"][1]["label"], "build (gfx1201;gfx1101)")
        self.assertIn("-DGPU_TARGETS=gfx1201;gfx1101", plan_mix_win["steps"][0]["cmd"])
        self.assertIn("-DAMDGPU_TARGETS=gfx1201;gfx1101", plan_mix_win["steps"][0]["cmd"])
        self.assertEqual(plan_mix_win["arch_bin_dirs"], {})
        self.assertEqual(plan_mix_win["primary_bin_dir"], Path("out") / "build-gfx1201-gfx1101" / "bin")

        # 4+ arches default to Shape B even on Windows (avoid ~2 GiB TLS link ceiling)
        opts_four = BuildOptions(gpu_targets=["gfx1201", "gfx1200", "gfx1100", "gfx1101"])
        self.assertEqual(resolve_build_shape(opts_four, platform="win32"), "shape_b")

        # Explicit Shape B plan (following BUILDING.md: first arch exe+ggml-hip, others ggml-hip, collective ggml-multi-ar)
        opts_b = BuildOptions(gpu_targets=["gfx1201", "gfx1100", "gfx1201"], shape="shape_b", hip_rccl=True, build_tests=True)
        self.assertEqual(opts_b.gpu_targets, ["gfx1201", "gfx1100"])
        self.assertEqual(resolve_build_shape(opts_b), "shape_b")
        plan_b = generate_build_plan(Path("src"), Path("out"), tc, opts_b)
        self.assertEqual(plan_b["shape"], "shape_b")
        self.assertEqual(len(plan_b["steps"]), 6)

        # Verify nonexistent flag is completely gone across ALL steps
        for step in plan_b["steps"]:
            self.assertNotIn("-DGGML_HIP_MULTI_AR_ONLY=ON", step["cmd"])

        # Step 1 build: first arch executables + ggml-hip
        first_build_cmd = plan_b["steps"][1]["cmd"]
        self.assertIn("--target", first_build_cmd)
        self.assertIn("llama-server", first_build_cmd)
        self.assertIn("ggml-hip", first_build_cmd)

        # Step 2 build: second arch ggml-hip ONLY
        second_cfg_cmd = plan_b["steps"][2]["cmd"]
        second_build_cmd = plan_b["steps"][3]["cmd"]
        self.assertIn("-DAMDGPU_TARGETS=gfx1100", second_cfg_cmd)
        self.assertEqual(second_build_cmd[second_build_cmd.index("--target") + 1:], ["ggml-hip"])

        # Step 3 collective: union GPU_TARGETS/AMDGPU_TARGETS + --target ggml-multi-ar
        col_cfg_cmd = plan_b["steps"][4]["cmd"]
        col_build_cmd = plan_b["steps"][5]["cmd"]
        self.assertIn("-DGPU_TARGETS=gfx1201;gfx1100", col_cfg_cmd)
        self.assertIn("-DAMDGPU_TARGETS=gfx1201;gfx1100", col_cfg_cmd)
        self.assertIn("-DGGML_HIP_RCCL=ON", col_cfg_cmd)
        self.assertIn("-DLLAMA_BUILD_TESTS=ON", col_cfg_cmd)
        self.assertEqual(col_build_cmd[col_build_cmd.index("--target") + 1:], ["ggml-multi-ar"])

        # Windows CXX_IS_HIPCC warning surfaced explicitly
        self.assertTrue(any(w["code"] == "windows_multi_ar_cxx_is_hipcc" for w in plan_b["warnings"]))
        self.assertEqual(set(plan_b["arch_bin_dirs"].keys()), {"gfx1201", "gfx1100"})
        self.assertIsNotNone(plan_b["collective_bin_dir"])

        # Reject invalid arch
        with self.assertRaises(ValueError):
            BuildOptions(gpu_targets=["sm_90"])

    def test_package_build_output_shape_b_and_runtime_priority(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rdna_pkg_") as tmp:
            root = Path(tmp)
            b1 = root / "build-gfx1201" / "bin"
            b2 = root / "build-gfx1100" / "bin"
            bm = root / "build-multi-ar" / "bin"
            for d in (b1, b2, bm):
                d.mkdir(parents=True)
            for name in ("llama-server.exe", "ggml.dll", "llama.dll"):
                (b1 / name).write_bytes(b"BUILT-" + name.encode("ascii"))
            (b1 / "ggml-hip.dll").write_bytes(b"HIP-GFX1201")
            (b1 / "ggml-hip-arch.dll").write_bytes(b"ARCH-PROBE")
            (b2 / "ggml-hip.dll").write_bytes(b"HIP-GFX1100")
            (bm / "ggml-multi-ar.dll").write_bytes(b"MULTI-AR")

            # Higher-priority devel/bin vs lower-priority core/bin & libraries/bin
            devel = root / "rocm_devel"
            (devel / "bin").mkdir(parents=True)
            (devel / "bin" / "amdhip64_7.dll").write_bytes(b"DEVEL-HIP-NEW")
            (devel / "bin" / "amd_comgr.dll").write_bytes(b"DEVEL-COMGR")
            (devel / "bin" / "rocblas" / "library").mkdir(parents=True)
            (devel / "bin" / "rocblas" / "library" / "kernel.dat").write_bytes(b"DEVEL-ROCBLAS-LIB")

            core = root / "rocm_core"
            (core / "bin").mkdir(parents=True)
            # Stale copies that MUST NOT overwrite devel/bin copies (P2-1)
            (core / "bin" / "amdhip64_7.dll").write_bytes(b"CORE-HIP-STALE")
            (core / "bin" / "rocm_kpack.dll").write_bytes(b"CORE-KPACK")
            (core / "bin" / "hiprtc0715.dll").write_bytes(b"CORE-HIPRTC")

            libs = root / "_rocm_sdk_libraries_mock"
            (libs / "bin" / "rocblas" / "library").mkdir(parents=True)
            (libs / "bin" / "rocblas" / "library" / "kernel.dat").write_bytes(b"LIBS-ROCBLAS-STALE")
            (libs / "bin" / "hipblaslt" / "library").mkdir(parents=True)
            (libs / "bin" / "hipblaslt" / "library" / "kernel.dat").write_bytes(b"LIBS-HIPBLASLT")
            (libs / "bin" / "rocblas.dll").write_bytes(b"ROCBLAS")

            tc = ToolchainReport(
                ready=True,
                rocm_sdk_devel=str(devel),
                rocm_sdk_core=str(core),
                rocm_sdk_libraries=[str(libs)],
            )
            dest = root / "packaged" / "bin"
            res = package_build_output(
                b1,
                dest,
                tc,
                extra_bin_dirs=[b2],
                arch_bin_dirs={"gfx1201": b1, "gfx1100": b2},
                collective_bin_dir=bm,
            )
            self.assertTrue(res["ok"], f"validation failed: {res['validation']}")
            # Shape B distinct per-arch DLLs without clobbering primary ggml-hip.dll
            self.assertEqual((dest / "ggml-hip.dll").read_bytes(), b"HIP-GFX1201")
            self.assertEqual((dest / "ggml-hip-gfx1201.dll").read_bytes(), b"HIP-GFX1201")
            self.assertEqual((dest / "ggml-hip-gfx1100.dll").read_bytes(), b"HIP-GFX1100")
            self.assertEqual((dest / "ggml-hip-arch.dll").read_bytes(), b"ARCH-PROBE")
            self.assertEqual((dest / "ggml-multi-ar.dll").read_bytes(), b"MULTI-AR")
            self.assertEqual(res["copied_arch_dlls"], ["ggml-hip-gfx1100.dll", "ggml-hip-gfx1201.dll"])

            # P2-1 priority preservation: devel copies NOT overwritten by core/libs
            self.assertEqual((dest / "amdhip64_7.dll").read_bytes(), b"DEVEL-HIP-NEW")
            self.assertEqual((dest / "rocm_kpack.dll").read_bytes(), b"CORE-KPACK")
            self.assertEqual((dest / "rocblas" / "library" / "kernel.dat").read_bytes(), b"DEVEL-ROCBLAS-LIB")
            self.assertEqual((dest / "hipblaslt" / "library" / "kernel.dat").read_bytes(), b"LIBS-HIPBLASLT")
            self.assertTrue((dest / "hiprtc0715.dll").is_file())
            self.assertTrue((dest / "rocblas.dll").is_file())

    def test_copy_rocm_runtime_skip_existing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rdna_skip_") as tmp:
            root = Path(tmp)
            src1, src2, dst = root / "s1", root / "s2", root / "dst"
            for s, tag in ((src1, b"FIRST"), (src2, b"SECOND")):
                s.mkdir(parents=True)
                (s / "amdhip64_7.dll").write_bytes(tag)
                (s / "rocblas" / "library").mkdir(parents=True)
                (s / "rocblas" / "library" / "k.dat").write_bytes(tag)
            copy_rocm_runtime(src1, dst, include_libraries=True, skip_existing=True)
            res2 = copy_rocm_runtime(src2, dst, include_libraries=True, skip_existing=True)
            self.assertEqual((dst / "amdhip64_7.dll").read_bytes(), b"FIRST")
            self.assertEqual((dst / "rocblas" / "library" / "k.dat").read_bytes(), b"FIRST")
            self.assertIn("amdhip64_7.dll", res2["skipped_files"])
            self.assertIn("rocblas/library", res2["skipped_dirs"])


class TestSnapshotManager(unittest.TestCase):
    def test_register_import_switch_and_safe_delete(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rdna_snap_") as tmp:
            root = Path(tmp)
            paths = LauncherPaths(repo_root=root / "repo", data_dir=root / "data")
            paths.ensure_dirs()
            settings = LauncherSettings()
            mgr = BuildSnapshotManager(paths, settings)

            # Self-build inside paths.builds_dir
            self_bin = paths.builds_dir / "self-001" / "bin"
            _create_mock_bin(self_bin, include_hipblaslt=True)
            s_self = mgr.register_self_build(
                self_bin,
                label="Self gfx1201",
                release_tag="r1",
                gpu_targets=["gfx1201"],
                shape="shape_a",
            )
            self.assertTrue(s_self.runtime_ok)

            # External valid local bin/
            ext_valid = root / "external_valid_bin"
            _create_mock_bin(ext_valid, include_hipblaslt=True)
            s_imp = mgr.import_local_bin(ext_valid, label="Local Valid")
            self.assertEqual(s_imp.source, "imported")
            self.assertTrue(s_imp.runtime_ok)

            # External bin/ missing hipblaslt/library -> warning flagged
            ext_missing = root / "external_missing_hb"
            _create_mock_bin(ext_missing, include_hipblaslt=False)
            s_warn = mgr.import_local_bin(ext_missing, label="Missing HB")
            self.assertFalse(s_warn.runtime_ok)
            self.assertTrue(any("hipblaslt/library" in w for w in s_warn.runtime_warnings))

            # Switch active and rollback
            mgr.set_active(s_imp.id, settings)
            loaded = load_settings(paths.settings_file)
            self.assertEqual(loaded.active_build_id, s_imp.id)
            mgr.set_active(s_self.id, settings)
            self.assertEqual(load_settings(paths.settings_file).active_build_id, s_self.id)

            # SAFETY INVARIANT: deleting imported snapshot MUST NEVER delete external dir
            self.assertTrue(mgr.delete_snapshot(s_imp.id, delete_files=True, settings=settings))
            self.assertTrue(ext_valid.is_dir())
            self.assertTrue((ext_valid / "llama-server.exe").is_file())
            self.assertIsNone(mgr.get_snapshot(s_imp.id))
            self.assertEqual(settings.active_build_id, s_self.id)

            # P3-4: deleting active self-build clears dangling active_build_id & removes subdir
            self.assertTrue(mgr.delete_snapshot(s_self.id, delete_files=True, settings=settings))
            self.assertFalse((paths.builds_dir / "self-001").exists())
            self.assertEqual(settings.active_build_id, "")
            self.assertEqual(load_settings(paths.settings_file).active_build_id, "")

            # Self-build pointing outside builds_dir must NEVER delete outside folder
            outside = root / "outside_self"
            _create_mock_bin(outside, include_hipblaslt=True)
            s_out = mgr.register_self_build(outside, label="Outside Self")
            self.assertTrue(mgr.delete_snapshot(s_out.id, delete_files=True))
            self.assertTrue(outside.is_dir(), "must never delete paths outside builds_dir")

    def test_corrupted_builds_json_raises_instead_of_clobbering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rdna_snap_corrupt_") as tmp:
            root = Path(tmp)
            paths = LauncherPaths(repo_root=root / "repo", data_dir=root / "data")
            paths.ensure_dirs()
            mgr = BuildSnapshotManager(paths)
            corrupt_content = "{not valid json!!!"
            mgr.registry_file.write_text(corrupt_content, encoding="utf-8")

            with self.assertRaises(RuntimeError):
                mgr.list_snapshots()
            with self.assertRaises(RuntimeError):
                mgr.delete_snapshot("any-id")
            # File must remain intact (never silently overwritten with empty list)
            self.assertEqual(mgr.registry_file.read_text(encoding="utf-8"), corrupt_content)


class TestBuildRunnerAndCli(unittest.TestCase):
    def test_async_streaming_callbacks_and_log_file(self) -> None:
        logs: list[str] = []
        states: list[str] = []
        progress: list[tuple[int, int, float, str]] = []
        runner_ref: list[RdnaBuildRunner] = []

        def on_log(line: str) -> None:
            _ = runner_ref[0].get_logs(tail=5)
            _ = runner_ref[0].state
            logs.append(line)

        def on_state(st: str) -> None:
            _ = runner_ref[0].state
            states.append(st)

        runner = RdnaBuildRunner(
            on_log_line=on_log,
            on_state_change=on_state,
            on_progress=lambda s, t, f, m: progress.append((s, t, f, m)),
        )
        runner_ref.append(runner)

        with tempfile.TemporaryDirectory(prefix="rdna_run_") as tmp:
            log_path = Path(tmp) / "logs" / "build-test.log"
            script = "import sys; print('[1/2] compiling a'); print('[2/2] linking b'); sys.stdout.flush()"
            runner.start_async(
                [("mock-ninja", [sys.executable, "-u", "-c", script])],
                log_path=log_path,
            )
            res = runner.wait(timeout=10.0)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res.state, "succeeded")
            self.assertEqual(res.steps_completed, 1)
            self.assertTrue(log_path.is_file())
            self.assertIn("[2/2] linking b", log_path.read_text(encoding="utf-8"))
            self.assertTrue(any("[1/2] compiling a" in line for line in logs))
            self.assertEqual(states, ["running", "succeeded"])
            self.assertTrue(any(f >= 0.5 for _, _, f, _ in progress))

    def test_mid_run_cancel_stops_child(self) -> None:
        started = threading.Event()

        def on_log(line: str) -> None:
            if "SLEEP_STARTED" in line:
                started.set()

        runner = RdnaBuildRunner(on_log_line=on_log)
        script = "import time; print('SLEEP_STARTED', flush=True); time.sleep(30)"
        runner.start_async([("slow-step", [sys.executable, "-u", "-c", script])])
        self.assertTrue(started.wait(timeout=5.0))
        t0 = time.monotonic()
        runner.cancel()
        res = runner.wait(timeout=8.0)
        elapsed = time.monotonic() - t0
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.state, "cancelled")
        self.assertLess(elapsed, 6.0)

    def test_start_async_cancel_race_not_lost(self) -> None:
        # P2-2: pre-set cancel event with _clear_cancel=False must never be cleared
        runner = RdnaBuildRunner()
        runner.cancel()
        res = runner.run_command_steps(
            [("should-not-run", [sys.executable, "-c", "raise SystemExit(0)"])],
            _clear_cancel=False,
        )
        self.assertEqual(res.state, "cancelled")
        self.assertEqual(res.steps_completed, 0)

        # Also test delaying worker start right after start_async() then calling cancel()
        gate = threading.Event()
        orig_run = runner.run_command_steps

        def delayed_run(*args, **kwargs):
            gate.wait(timeout=2.0)
            return orig_run(*args, **kwargs)

        with mock.patch.object(runner, "run_command_steps", side_effect=delayed_run):
            runner.start_async([("never-run", [sys.executable, "-c", "print('SHOULD_NOT_RUN')"])])
            runner.cancel()
            gate.set()
            res2 = runner.wait(timeout=5.0)
        self.assertIsNotNone(res2)
        assert res2 is not None
        self.assertEqual(res2.state, "cancelled")
        self.assertEqual(res2.steps_completed, 0)

    def test_prepare_patched_worktree_cancel_event_cleans_up(self) -> None:
        from rdna_launcher.builder import patches as patches_mod

        with tempfile.TemporaryDirectory(prefix="rdna_wt_cancel_") as td:
            root = Path(td)
            llama_repo = root / "llama.cpp"
            rdna_repo = root / "llama-cpp-rdna-boosts"
            wt_dir = root / "builds" / "_worktree"
            llama_repo.mkdir()
            (rdna_repo / "patches").mkdir(parents=True)

            patch_file = rdna_repo / "patches" / "0001-demo.patch"
            patch_file.write_text("From: a <a@b>\nSubject: demo\n", encoding="utf-8")
            import hashlib
            sha = hashlib.sha256(patch_file.read_bytes()).hexdigest()
            (rdna_repo / "release.json").write_text(
                json.dumps({
                    "release": "v0.0.1",
                    "base": "deadbeef",
                    "tree": "",
                    "patches": {"0001-demo.patch": sha},
                }),
                encoding="utf-8",
            )

            # 1. Pre-set cancel_event aborts immediately without touching worktree
            pre_cancel = threading.Event()
            pre_cancel.set()
            with self.assertRaises(PatchError):
                prepare_patched_worktree(llama_repo, rdna_repo, wt_dir, cancel_event=pre_cancel)
            self.assertFalse(wt_dir.exists())

            # 2. Mid-flight cancel after worktree add triggers _cleanup_worktree
            mid_cancel = threading.Event()
            cleaned: list[Path] = []

            def fake_run_git(args, **kwargs):
                if args[:2] == ["worktree", "add"]:
                    wt_dir.mkdir(parents=True, exist_ok=True)
                    (wt_dir / "marker.txt").write_text("temp", encoding="utf-8")
                    mid_cancel.set()
                    return (0, "", "")
                raise AssertionError(f"Should not run git after cancel: {args}")

            orig_cleanup = patches_mod._cleanup_worktree

            def track_cleanup(repo_dir, w_dir):
                cleaned.append(w_dir)
                orig_cleanup(repo_dir, w_dir)

            with (
                mock.patch.object(patches_mod, "_run_git", side_effect=fake_run_git),
                mock.patch.object(patches_mod, "_cleanup_worktree", side_effect=track_cleanup),
            ):
                with self.assertRaises(PatchError):
                    prepare_patched_worktree(llama_repo, rdna_repo, wt_dir, cancel_event=mid_cancel)
            self.assertFalse(wt_dir.exists())
            self.assertIn(wt_dir, cleaned)

    def test_cli_check_toolchain(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory(prefix="rdna_cli_") as tmp:
            with redirect_stdout(buf):
                rc = cli_main(["--check-toolchain", "--data-dir", tmp])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertIn("ready", payload)
        self.assertIn("items", payload)
        self.assertIsInstance(payload["items"], list)


if __name__ == "__main__":
    unittest.main()
