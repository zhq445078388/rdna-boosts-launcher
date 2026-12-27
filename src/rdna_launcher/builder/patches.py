"""Upstream `llama.cpp` + `stew675/llama-cpp-rdna-boosts` sync and `git am` patch pipeline.

Strictly applies patches using `git am` (never `git apply`) with deterministic
committer identity and SHA-256 verification against `release.json`.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from ..core.procman import _CREATE_NO_WINDOW, _tree_kill_pid
from ..hardware.rocm_runtime import sha256_file

DEFAULT_LLAMA_REPO_URL = "https://github.com/ggml-org/llama.cpp.git"
DEFAULT_RDNA_BOOSTS_REPO_URL = "https://github.com/stew675/llama-cpp-rdna-boosts.git"
DEFAULT_GIT_TIMEOUT_SEC = 300.0

_DETERMINISTIC_GIT_ENV = {
    "GIT_COMMITTER_NAME": "rdna-boosts-builder",
    "GIT_COMMITTER_EMAIL": "builder@local.invalid",
    "GIT_AUTHOR_NAME": "rdna-boosts-builder",
    "GIT_AUTHOR_EMAIL": "builder@local.invalid",
}

_URL_CREDENTIALS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s@]+@")

LogCallback = Callable[[str], None]


class PatchError(RuntimeError):
    """Base error for RDNA-Boosts patch sync/verification/application."""


class PatchVerificationError(PatchError):
    """Raised when a patch file is missing or fails SHA-256 verification."""


class PatchApplyError(PatchError):
    """Raised when creating a worktree, applying patches via git am, or verifying tree fails."""


def _redact_credentials(text: str) -> str:
    """Scrub embedded `user:pass@` or `token@` credentials from URLs in logs/errors."""
    if not text:
        return text
    return _URL_CREDENTIALS_RE.sub(r"\1***@", text)


def _is_unified_diff_patch(patch_path: Path) -> bool:
    """Return True if `patch_path` starts as a raw unified diff (not a git-am mbox)."""
    try:
        with Path(patch_path).open("rb") as fh:
            head = fh.read(4096)
    except OSError:
        return False
    text = head.decode("utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("From "):
            return False
        if line.startswith("diff --git ") or line.startswith("--- "):
            return True
        return False
    return False


@dataclass
class ReleaseManifest:
    """Parsed `release.json` manifest from `llama-cpp-rdna-boosts`."""

    release: str = ""
    base: str = ""
    base_tree: str = ""
    tip: str = ""
    tree: str = ""
    n_blocks: int = 0
    n_default: int = 0
    n_temporary: int = 0
    n_optional: int = 0
    all_patch_name: str = ""
    all_patch_sha256: str = ""
    patches: dict[str, str] = field(default_factory=dict)
    optional: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_patch_map(raw: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            name = str(k).strip()
            if not name:
                continue
            if isinstance(v, dict):
                digest = str(v.get("sha256") or "").strip().lower()
            else:
                digest = str(v or "").strip().lower()
            out[name] = digest
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("file") or item.get("path") or "").strip()
            if name:
                out[name] = str(item.get("sha256") or "").strip().lower()
    return out


def load_release_manifest(rdna_repo_dir: Path) -> ReleaseManifest:
    """Load and parse `release.json` from a local `llama-cpp-rdna-boosts` checkout."""
    repo = Path(rdna_repo_dir)
    manifest_path = repo / "release.json"
    if not manifest_path.is_file():
        raise PatchError(f"release.json not found in: {repo}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PatchError(f"Failed to parse release.json: {exc}") from exc
    if not isinstance(data, dict):
        raise PatchError("release.json root must be a JSON object")

    all_patch_obj = data.get("all_patch")
    all_patch_name = str(data.get("all_patch_name") or "").strip()
    all_patch_sha256 = str(data.get("all_patch_sha256") or "").strip().lower()
    if isinstance(all_patch_obj, dict):
        if not all_patch_name:
            all_patch_name = str(all_patch_obj.get("name") or all_patch_obj.get("file") or "").strip()
        if not all_patch_sha256:
            all_patch_sha256 = str(all_patch_obj.get("sha256") or "").strip().lower()
    elif isinstance(all_patch_obj, str) and not all_patch_name:
        all_patch_name = all_patch_obj.strip()

    patches = _normalize_patch_map(data.get("patches", {}))
    optional = _normalize_patch_map(data.get("optional", {}))

    return ReleaseManifest(
        release=str(data.get("release") or ""),
        base=str(data.get("base") or ""),
        base_tree=str(data.get("base_tree") or ""),
        tip=str(data.get("tip") or ""),
        tree=str(data.get("tree") or ""),
        n_blocks=int(data.get("n_blocks") or len(patches)),
        n_default=int(data.get("n_default") or 0),
        n_temporary=int(data.get("n_temporary") or 0),
        n_optional=int(data.get("n_optional") or len(optional)),
        all_patch_name=all_patch_name,
        all_patch_sha256=all_patch_sha256,
        patches=patches,
        optional=optional,
    )


def verify_patch_sha256(patch_path: Path, expected_sha256: str) -> None:
    """Assert `patch_path` exists and matches `expected_sha256` (case-insensitive)."""
    p = Path(patch_path)
    expected = (expected_sha256 or "").strip().lower()
    if not expected:
        raise PatchVerificationError(f"Expected SHA-256 is empty for patch: {p}")
    if not p.is_file():
        raise PatchVerificationError(f"Patch file is missing: {p}")
    actual = sha256_file(p).lower()
    if actual != expected:
        raise PatchVerificationError(
            f"SHA-256 mismatch for {p.name}: expected {expected}, got {actual}"
        )


def _patch_sort_key(name: str) -> tuple[int, int, str]:
    base = Path(name).name
    m = re.match(r"^(\d+)", base)
    if base.startswith("00"):
        group = 0
    elif base.startswith("03"):
        group = 1
    else:
        group = 2
    num = int(m.group(1)) if m else 999999
    return (group, num, base.lower())


def ordered_default_patches(manifest: ReleaseManifest) -> list[str]:
    """Return default patches ordered as `00xx` ascending, then `03xx` ascending.

    Matches `apply-all.sh` ordering and excludes keys listed in `manifest.optional`.
    """
    optional_keys = set(manifest.optional.keys())
    candidates = [name for name in manifest.patches.keys() if name not in optional_keys]
    return sorted(candidates, key=_patch_sort_key)


def list_wip_patches(rdna_repo_dir: Path) -> list[dict[str, Any]]:
    """Discover available patch files and series descriptors under `wip/`."""
    wip_dir = Path(rdna_repo_dir) / "wip"
    if not wip_dir.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for item in sorted(wip_dir.rglob("*")):
        if not item.is_file():
            continue
        suffix = item.suffix.lower()
        is_series = item.name.lower() == "series"
        if suffix in (".patch", ".mbox") or is_series:
            rel = item.relative_to(wip_dir).as_posix()
            try:
                size = item.stat().st_size
            except OSError:
                size = 0
            found.append({
                "name": item.name,
                "rel_path": rel,
                "path": str(item),
                "size_bytes": size,
                "is_series": is_series,
            })
    return found


def _resolve_patch_file(rdna_repo_dir: Path, patch_name: str) -> Path:
    """Resolve a manifest patch entry to an actual file inside `rdna_repo_dir`."""
    direct = rdna_repo_dir / Path(patch_name)
    if direct.is_file():
        return direct
    for subdir in ("patches", "blocks", "release"):
        cand = rdna_repo_dir / subdir / Path(patch_name)
        if cand.is_file():
            return cand
    return direct


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return
    try:
        if os.name == "nt":
            _tree_kill_pid(proc.pid)
        else:
            proc.kill()
    except OSError:
        pass


def _run_git(
    args: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    proxy_url: str = "",
    log_cb: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float | None = DEFAULT_GIT_TIMEOUT_SEC,
    git_exe: str = "git",
) -> tuple[int, str, str]:
    """Run a git command with in-flight cancel polling, timeout, and credential redaction."""
    cmd: list[str] = [git_exe, "-c", "core.autocrlf=false", "-c", "core.eol=lf"]
    proxy = (proxy_url or "").strip()
    if proxy:
        cmd.extend(["-c", f"http.proxy={proxy}"])
    cmd.extend(args)

    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    if cancel_event is not None and cancel_event.is_set():
        raise PatchError("Operation cancelled")

    kwargs: dict[str, Any] = {
        "cwd": str(cwd) if cwd else None,
        "env": merged_env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = _CREATE_NO_WINDOW

    proc = subprocess.Popen(cmd, **kwargs)
    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain(stream: Any, bucket: list[str]) -> None:
        if stream is None:
            return
        try:
            for line in stream:
                bucket.append(line)
        finally:
            try:
                stream.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
    cancelled = False
    timed_out = False
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _terminate_proc(proc)
                break
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                _terminate_proc(proc)
                break
            time.sleep(0.05)
    finally:
        if proc.poll() is None:
            _terminate_proc(proc)
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    stdout_text = "".join(out_chunks)
    stderr_text = _redact_credentials("".join(err_chunks))
    if log_cb:
        for stream_text in (stdout_text, stderr_text):
            if stream_text:
                for line in stream_text.splitlines():
                    log_cb(_redact_credentials(line))

    if cancelled:
        raise PatchError("Operation cancelled")
    if timed_out:
        raise PatchError(f"git command timed out after {timeout}s")

    return proc.returncode or 0, stdout_text, stderr_text


def _sync_existing_checkout(
    name: str,
    target: Path,
    *,
    log_cb: LogCallback | None,
    cancel_event: threading.Event | None,
    timeout: float | None,
    git_exe: str,
) -> None:
    def run(args: list[str], *, log: bool = False) -> tuple[int, str, str]:
        return _run_git(
            args, cwd=target, log_cb=log_cb if log else None,
            cancel_event=cancel_event, timeout=timeout, git_exe=git_exe,
        )

    def checked(args: list[str], *, log: bool = False) -> str:
        rc, out, err = run(args, log=log)
        if rc != 0:
            raise PatchError(f"git {' '.join(args[:3])} failed for {name}: {_redact_credentials(err.strip())}")
        return out

    rc, ref_out, _ = run(["symbolic-ref", "--short", "refs/remotes/origin/HEAD"])
    default_ref = ref_out.strip() if rc == 0 else ""
    # A symbolic ref may still point to a branch that fetch --prune just removed.
    for candidate in dict.fromkeys((default_ref, "origin/main", "origin/master")):
        if candidate and run(["show-ref", "--verify", "--quiet", f"refs/remotes/{candidate}"])[0] == 0:
            default_ref = candidate
            break
    else:
        raise PatchError(
            f"Could not determine the default remote branch for {name}: "
            "origin/HEAD does not resolve to a fetched branch and neither origin/main nor origin/master exists."
        )

    # reset --hard can remove untracked files in the way of a tracked path. Check
    # both path directions first, including ignored directories, so sync never
    # clobbers them. `--directory` keeps large ignored trees as one directory
    # entry instead of expanding every file. Build all incoming path prefixes
    # once, then each local path is an O(depth) set lookup.
    untracked = checked(
        ["ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z"]
    ).split("\0")
    if any(untracked):
        tree_paths = checked(["ls-tree", "-r", "--name-only", "-z", f"refs/remotes/{default_ref}"])
        incoming_prefixes: set[str] = set()
        for raw_path in tree_paths.split("\0"):
            path = os.path.normcase(raw_path.replace("\\", "/")).replace("\\", "/").rstrip("/")
            if not path:
                continue
            parts = path.split("/")
            incoming_prefixes.update("/".join(parts[:idx]) for idx in range(1, len(parts) + 1))
        for raw_path in filter(None, untracked):
            path = raw_path.rstrip("/")
            key = os.path.normcase(path.replace("\\", "/")).replace("\\", "/").rstrip("/")
            if key in incoming_prefixes:
                raise PatchError(f"Cannot sync {name}: untracked path {raw_path!r} conflicts with {default_ref}.")

    if log_cb:
        log_cb(
            f"[sync] {name}: updating to {default_ref}; sync resets local changes "
            "to tracked files in this managed repository. Untracked files are not affected."
        )
    checked(["config", "--local", "core.autocrlf", "false"])
    checked(["config", "--local", "core.eol", "lf"])

    reset = ["reset", "--hard", f"refs/remotes/{default_ref}"]
    checked(reset, log=True)

    # Git's stat cache can mask CRLF conversions even with autocrlf disabled.
    # ls-files --eol inspects the actual bytes; explicit eol=crlf is intentional.
    # Remove only the stale tracked files, not index entries. If interrupted after
    # unlinking a file, the next reset restores it instead of mistaking it for an
    # untracked file. Checking after reset also accounts for upstream deletions.
    stale_paths: list[str] = []
    for row in checked(["ls-files", "--eol", "-z"]).split("\0"):
        modes, _, path = row.partition("\t")
        fields = modes.split()
        attrs = {token.removeprefix("attr/") for token in fields[2:]}
        if (
            path
            and fields[:2] in (["i/lf", "w/crlf"], ["i/lf", "w/mixed"])
            and "eol=crlf" not in attrs
            and "-text" not in attrs
        ):
            stale_paths.append(path)
    if stale_paths:
        if log_cb:
            log_cb(f"[sync] Re-checking out {len(stale_paths)} tracked LF files in {name} with stale CRLF endings.")
        for path in stale_paths:
            if cancel_event is not None and cancel_event.is_set():
                raise PatchError("Operation cancelled")
            try:
                (target / path).unlink(missing_ok=True)
            except OSError as exc:
                raise PatchError(f"Could not refresh tracked file {path!r} in {name}: {exc}") from exc
        checked(reset, log=True)


def sync_repositories(
    repos_dir: Path,
    *,
    llama_url: str = DEFAULT_LLAMA_REPO_URL,
    rdna_url: str = DEFAULT_RDNA_BOOSTS_REPO_URL,
    proxy_url: str = "",
    log_cb: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float | None = DEFAULT_GIT_TIMEOUT_SEC,
    git_exe: str | Path | None = None,
) -> tuple[Path, Path]:
    """Clone or refresh `llama.cpp` and `llama-cpp-rdna-boosts` in `repos_dir`.

    Existing managed checkouts reset tracked local changes to the fetched branch.

    Passes line-ending configuration and `-c http.proxy=...` to git only when
    `proxy_url` is explicitly non-empty. Redacts credentials in URLs/errors.
    """
    resolved_git = str(git_exe).strip() if git_exe and str(git_exe).strip() else "git"
    root = Path(repos_dir)
    root.mkdir(parents=True, exist_ok=True)
    llama_dir = root / "llama.cpp"
    rdna_dir = root / "llama-cpp-rdna-boosts"

    for name, url, target in (
        ("llama.cpp", llama_url, llama_dir),
        ("llama-cpp-rdna-boosts", rdna_url, rdna_dir),
    ):
        if cancel_event is not None and cancel_event.is_set():
            raise PatchError("Repository sync cancelled")
        if (target / ".git").exists():
            if log_cb:
                log_cb(f"[sync] Fetching {name}...")
            rc, _out, err = _run_git(
                ["fetch", "--tags", "--prune", "origin"],
                cwd=target,
                proxy_url=proxy_url,
                log_cb=log_cb,
                cancel_event=cancel_event,
                timeout=timeout,
                git_exe=resolved_git,
            )
            if rc != 0:
                raise PatchError(f"git fetch failed for {name}: {_redact_credentials(err.strip())}")
            _sync_existing_checkout(
                name, target, log_cb=log_cb, cancel_event=cancel_event,
                timeout=timeout, git_exe=resolved_git,
            )
        else:
            if log_cb:
                log_cb(f"[sync] Cloning {name} from {_redact_credentials(url)}...")
            rc, _out, err = _run_git(
                ["clone", "--config", "core.autocrlf=false", "--config", "core.eol=lf", "--", url, str(target)],
                cwd=root,
                proxy_url=proxy_url,
                log_cb=log_cb,
                cancel_event=cancel_event,
                timeout=timeout,
                git_exe=resolved_git,
            )
            if rc != 0:
                raise PatchError(f"git clone failed for {name}: {_redact_credentials(err.strip())}")
    return llama_dir, rdna_dir


def _cleanup_worktree(
    llama_repo_dir: Path,
    worktree_dir: Path,
    *,
    git_exe: str = "git",
) -> None:
    """Best-effort abort of any in-progress git am and removal of `worktree_dir`."""
    if (worktree_dir / ".git").exists():
        try:
            _run_git(["am", "--abort"], cwd=worktree_dir, timeout=30.0, git_exe=git_exe)
        except Exception:
            pass
    try:
        _run_git(
            ["worktree", "remove", "--force", str(worktree_dir)],
            cwd=llama_repo_dir,
            timeout=30.0,
            git_exe=git_exe,
        )
    except Exception:
        pass
    try:
        _run_git(["worktree", "prune"], cwd=llama_repo_dir, timeout=30.0, git_exe=git_exe)
    except Exception:
        pass
    if worktree_dir.exists():
        shutil.rmtree(worktree_dir, ignore_errors=True)


def prepare_patched_worktree(
    llama_repo_dir: Path,
    rdna_repo_dir: Path,
    worktree_dir: Path,
    *,
    mode: Literal["blocks", "all_patch"] = "blocks",
    extra_patches: list[Path] | None = None,
    verify_tree: bool = True,
    log_cb: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
    git_exe: str | Path | None = None,
) -> dict[str, Any]:
    """Create a clean detached worktree at `manifest.base` and apply patches via `git am`.

    Note on `mode="all_patch"`:
        Upstream `rdna-boosts-all.patch` is a plain unified `git diff`, not a
        `git format-patch` mbox series. Passing a plain unified diff in `all_patch`
        mode raises `PatchApplyError` directing callers to use `mode="blocks"`
        (`patches/00xx` -> `03xx` via `git am`), which is the only supported
        deterministic apply flow.

    Raises:
        PatchVerificationError: when any selected patch is missing or fails SHA-256 check.
        PatchApplyError: when worktree setup, patch format, `git am`, or tree SHA check fails.
        PatchError: when `cancel_event` is set before or during preparation.
    """
    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise PatchError("Operation cancelled")

    _check_cancel()

    resolved_git = str(git_exe).strip() if git_exe and str(git_exe).strip() else "git"
    llama_repo = Path(llama_repo_dir)
    rdna_repo = Path(rdna_repo_dir)
    wt_dir = Path(worktree_dir)
    extras = [Path(p) for p in (extra_patches or [])]

    manifest = load_release_manifest(rdna_repo)
    if not manifest.base:
        raise PatchApplyError("release.json is missing required 'base' commit SHA")

    # 1. Resolve & verify SHA-256 of every selected patch BEFORE touching worktree
    selected_patches: list[tuple[str, Path]] = []
    if mode == "blocks":
        ordered = ordered_default_patches(manifest)
        if not ordered:
            raise PatchApplyError("release.json contains no default block patches")
        for name in ordered:
            _check_cancel()
            expected_sha = manifest.patches.get(name, "")
            p_path = _resolve_patch_file(rdna_repo, name)
            verify_patch_sha256(p_path, expected_sha)
            selected_patches.append((name, p_path))
    elif mode == "all_patch":
        if not manifest.all_patch_name:
            raise PatchApplyError("release.json is missing 'all_patch_name'")
        p_path = _resolve_patch_file(rdna_repo, manifest.all_patch_name)
        verify_patch_sha256(p_path, manifest.all_patch_sha256)
        if _is_unified_diff_patch(p_path):
            raise PatchApplyError(
                f"'{p_path.name}' is a plain unified diff (not a git-am mbox series). "
                "Per MANIFESTS.md / apply-all.sh, use mode='blocks' (patches/00xx -> 03xx via git am) "
                "for deterministic patching."
            )
        selected_patches.append((manifest.all_patch_name, p_path))
    else:
        raise PatchApplyError(f"Unsupported patch mode: {mode!r}")

    for ep in extras:
        if not ep.is_file():
            raise PatchVerificationError(f"Extra patch file is missing: {ep}")

    _check_cancel()

    # 2. Prepare clean detached worktree
    if resolved_git != "git":
        _cleanup_worktree(llama_repo, wt_dir, git_exe=resolved_git)
    else:
        _cleanup_worktree(llama_repo, wt_dir)
    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        rc, _out, err = _run_git(
            ["worktree", "add", "--detach", str(wt_dir), manifest.base],
            cwd=llama_repo,
            log_cb=log_cb,
            cancel_event=cancel_event,
            git_exe=resolved_git,
        )
        if rc != 0:
            raise PatchApplyError(
                f"git worktree add failed for base {manifest.base}: {err.strip()}"
            )

        applied_names: list[str] = []
        extra_names: list[str] = []
        tree_verified = False

        # 3. Apply verified patches strictly via `git am` (NEVER `git apply`)
        for name, p_path in selected_patches:
            _check_cancel()
            if log_cb:
                log_cb(f"[patch] git am {name}")
            rc, _out, err = _run_git(
                ["am", "--no-3way", "--committer-date-is-author-date", str(p_path.resolve())],
                cwd=wt_dir,
                env=_DETERMINISTIC_GIT_ENV,
                log_cb=log_cb,
                cancel_event=cancel_event,
                git_exe=resolved_git,
            )
            if rc != 0:
                raise PatchApplyError(f"git am failed on {name}: {err.strip()}")
            applied_names.append(name)

        # 4. Apply any optional WIP / custom extra patches on top
        for ep in extras:
            _check_cancel()
            if log_cb:
                log_cb(f"[patch] git am (extra) {ep.name}")
            rc, _out, err = _run_git(
                ["am", "--no-3way", "--committer-date-is-author-date", str(ep.resolve())],
                cwd=wt_dir,
                env=_DETERMINISTIC_GIT_ENV,
                log_cb=log_cb,
                cancel_event=cancel_event,
                git_exe=resolved_git,
            )
            if rc != 0:
                raise PatchApplyError(f"git am failed on extra patch {ep.name}: {err.strip()}")
            extra_names.append(str(ep))

        # 5. Read resulting HEAD & tree SHA
        _check_cancel()
        rc_head, out_head, err_head = _run_git(
            ["rev-parse", "HEAD"], cwd=wt_dir, cancel_event=cancel_event, git_exe=resolved_git
        )
        if rc_head != 0:
            raise PatchApplyError(f"git rev-parse HEAD failed: {err_head.strip()}")
        head_sha = out_head.strip()

        _check_cancel()
        rc_tree, out_tree, err_tree = _run_git(
            ["rev-parse", "HEAD^{tree}"], cwd=wt_dir, cancel_event=cancel_event, git_exe=resolved_git
        )
        if rc_tree != 0:
            raise PatchApplyError(f"git rev-parse HEAD^{{tree}} failed: {err_tree.strip()}")
        tree_sha = out_tree.strip()

        if verify_tree and not extras:
            if manifest.tree:
                if tree_sha.lower() != manifest.tree.strip().lower():
                    raise PatchApplyError(
                        f"Resulting tree SHA mismatch: expected {manifest.tree}, got {tree_sha}"
                    )
                tree_verified = True
            elif log_cb:
                log_cb("[patch] WARNING: release.json has empty 'tree'; skipping tree SHA verification")

        return {
            "worktree_dir": str(wt_dir),
            "release": manifest.release,
            "base": manifest.base,
            "head": head_sha,
            "tree": tree_sha,
            "mode": mode,
            "applied_patches": applied_names,
            "extra_patches": extra_names,
            "tree_verified": tree_verified,
        }
    except Exception:
        if resolved_git != "git":
            _cleanup_worktree(llama_repo, wt_dir, git_exe=resolved_git)
        else:
            _cleanup_worktree(llama_repo, wt_dir)
        raise
