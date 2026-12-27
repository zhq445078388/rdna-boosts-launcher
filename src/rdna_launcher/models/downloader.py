"""Pure-stdlib resumable multi-file HTTP Range model downloader."""
from __future__ import annotations

import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

from ..builder.patches import _redact_credentials

DownloadState = Literal["queued", "downloading", "paused", "completed", "failed", "cancelled"]
JobListener = Callable[["DownloadJobStatus"], None]

_CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming buffer
_NOTIFY_INTERVAL_S = 0.2
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_CONTENT_RANGE_UNSAT_RE = re.compile(r"^bytes\s+\*/(\d+)$", re.IGNORECASE)
DISK_SPACE_MARGIN = 1.05


def query_free_disk_bytes(path: Path | str | None) -> int | None:
    """Return free disk space in bytes for path, walking up to the first existing ancestor."""
    if path is None:
        return None
    try:
        p = Path(path).expanduser()
        try:
            p = p.resolve()
        except OSError:
            pass
        cur = p
        while not cur.exists():
            parent = cur.parent
            if parent == cur:
                break
            cur = parent
        if not cur.exists():
            return None
        return int(shutil.disk_usage(cur).free)
    except OSError:
        return None


def required_download_bytes(total_bytes: int) -> int:
    """Return required disk bytes with 5% safety headroom (total_bytes * 1.05)."""
    if total_bytes <= 0:
        return 0
    return int(round(total_bytes * DISK_SPACE_MARGIN))


@dataclass(frozen=True)
class DownloadFileSpec:
    url: str
    dest_path: Path
    expected_bytes: int = 0


@dataclass(frozen=True)
class DownloadJobStatus:
    job_id: str
    label: str
    repo_id: str
    target_dir: Path
    state: DownloadState
    files_total: int
    files_done: int
    current_file: str
    bytes_downloaded: int
    bytes_total: int
    speed_bps: float
    error: str
    created_at: str


class _JobPaused(Exception):
    pass


class _JobCancelled(Exception):
    pass


def _resolve_under(base_dir: Path, candidate: Path) -> Path:
    base_res = base_dir.resolve()
    cand_res = candidate.resolve()
    try:
        cand_res.relative_to(base_res)
    except ValueError as exc:
        raise ValueError(f"Refusing path outside target directory: {candidate}") from exc
    if cand_res == base_res:
        raise ValueError(f"Destination path must be a file inside {base_dir}")
    return cand_res


def _build_opener(proxy_url: str) -> urllib.request.OpenerDirector:
    proxy = str(proxy_url or "").strip()
    if proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _ManagedJob:
    def __init__(
        self,
        *,
        job_id: str,
        label: str,
        repo_id: str,
        target_dir: Path,
        files: list[DownloadFileSpec],
        proxy_url: str,
    ) -> None:
        self.job_id = job_id
        self.label = label
        self.repo_id = repo_id
        self.target_dir = target_dir.resolve()
        self.files = files
        self.proxy_url = proxy_url
        self.pause_event = threading.Event()
        self.cancel_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.status = DownloadJobStatus(
            job_id=job_id,
            label=label,
            repo_id=repo_id,
            target_dir=self.target_dir,
            state="queued",
            files_total=len(files),
            files_done=0,
            current_file=files[0].dest_path.name if files else "",
            bytes_downloaded=0,
            bytes_total=sum(max(0, f.expected_bytes) for f in files),
            speed_bps=0.0,
            error="",
            created_at=self.created_at,
        )


def _part_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".part")


def _cleanup_parts(files: list[DownloadFileSpec]) -> None:
    for spec in files:
        try:
            _part_path(spec.dest_path).unlink(missing_ok=True)
        except OSError:
            pass


def _parse_content_range(header_val: str | None) -> tuple[int | None, int | None, int]:
    """Parse HTTP Content-Range into (start, end, total_or_0)."""
    if not header_val:
        return (None, None, 0)
    val = header_val.strip()
    m = _CONTENT_RANGE_RE.match(val)
    if m:
        start = int(m.group(1))
        end = int(m.group(2))
        total = int(m.group(3)) if m.group(3).isdigit() else 0
        return (start, end, total)
    m_unsat = _CONTENT_RANGE_UNSAT_RE.match(val)
    if m_unsat:
        return (None, None, int(m_unsat.group(1)))
    return (None, None, 0)


def _parse_content_range_total(header_val: str | None) -> int:
    return _parse_content_range(header_val)[2]


class ModelDownloadManager:
    """Thread-safe sequential multi-file HTTP Range downloader with pause/resume/cancel."""

    def __init__(self, *, timeout: float = 30.0) -> None:
        self._timeout = max(1.0, float(timeout))
        self._lock = threading.Lock()
        self._jobs: dict[str, _ManagedJob] = {}
        self._listeners: list[JobListener] = []
        self._closed = False

    def add_listener(self, callback: JobListener) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: JobListener) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def _emit(self, status: DownloadJobStatus) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(status)
            except Exception:
                pass

    def _update_status(self, job: _ManagedJob, **changes: object) -> DownloadJobStatus:
        with self._lock:
            job.status = replace(job.status, **changes)  # type: ignore[arg-type]
            snap = job.status
        self._emit(snap)
        return snap

    def list_jobs(self) -> list[DownloadJobStatus]:
        with self._lock:
            return [j.status for j in self._jobs.values()]

    def get_job(self, job_id: str) -> DownloadJobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.status if job is not None else None

    def start_job(
        self,
        *,
        label: str,
        repo_id: str,
        target_dir: Path,
        files: list[DownloadFileSpec],
        proxy_url: str = "",
        job_id: str | None = None,
    ) -> DownloadJobStatus:
        if not files:
            raise ValueError("Download job requires at least one file.")
        resolved_target = Path(target_dir).resolve()
        validated_files: list[DownloadFileSpec] = []
        for spec in files:
            raw_dest = Path(spec.dest_path)
            if not raw_dest.is_absolute():
                raw_dest = resolved_target / raw_dest
            safe_dest = _resolve_under(resolved_target, raw_dest)
            validated_files.append(
                DownloadFileSpec(
                    url=str(spec.url).strip(),
                    dest_path=safe_dest,
                    expected_bytes=max(0, int(spec.expected_bytes or 0)),
                )
            )
            if not validated_files[-1].url.lower().startswith(("http://", "https://")):
                raise ValueError(f"Unsupported download URL scheme: {spec.url!r}")

        jid = job_id or uuid.uuid4().hex[:12]
        job = _ManagedJob(
            job_id=jid,
            label=str(label or repo_id),
            repo_id=str(repo_id),
            target_dir=resolved_target,
            files=validated_files,
            proxy_url=str(proxy_url or "").strip(),
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("ModelDownloadManager is closed.")
            self._jobs[jid] = job
            snap = job.status
        self._emit(snap)
        self._spawn_worker(job)
        return snap

    def _spawn_worker(self, job: _ManagedJob) -> None:
        t = threading.Thread(target=self._run_job, args=(job,), name=f"dl-{job.job_id}", daemon=True)
        with self._lock:
            job.thread = t
        t.start()

    def pause_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job.status.state not in {"queued", "downloading"}:
                return False
            job.pause_event.set()
            return True

    def resume_job(self, job_id: str) -> bool:
        with self._lock:
            if self._closed:
                return False
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job.status.state not in {"paused", "failed"}:
                return False
            if job.thread is not None and job.thread.is_alive():
                return False
            job.pause_event.clear()
            job.cancel_event.clear()
            job.status = replace(job.status, state="queued", error="", speed_bps=0.0)
            snap = job.status
        self._emit(snap)
        self._spawn_worker(job)
        return True

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job.status.state in {"completed", "cancelled"}:
                return False
            job.cancel_event.set()
            job.pause_event.clear()
            is_alive = job.thread is not None and job.thread.is_alive()
            files = list(job.files)
            snap: DownloadJobStatus | None = None
            if not is_alive:
                job.status = replace(job.status, state="cancelled", speed_bps=0.0, error="")
                snap = job.status
        if not is_alive:
            _cleanup_parts(files)
            assert snap is not None
            self._emit(snap)
        return True

    def wait_all(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + max(0.1, float(timeout))
        while True:
            with self._lock:
                alive = [j.thread for j in self._jobs.values() if j.thread is not None and j.thread.is_alive()]
            if not alive:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            alive[0].join(timeout=min(remaining, 0.2))

    def close(self) -> None:
        with self._lock:
            self._closed = True
            active_jobs = list(self._jobs.values())
        for job in active_jobs:
            job.pause_event.set()
        for job in active_jobs:
            t = job.thread
            if t is not None and t.is_alive():
                t.join(timeout=2.5)
        with self._lock:
            self._listeners.clear()

    def _run_job(self, job: _ManagedJob) -> None:
        opener = _build_opener(job.proxy_url)
        try:
            job.target_dir.mkdir(parents=True, exist_ok=True)
            known_totals = [max(0, f.expected_bytes) for f in job.files]
            bytes_done_before = 0
            files_done = 0

            # Pre-account already completed files so resume progress is accurate.
            for idx, spec in enumerate(job.files):
                if spec.dest_path.is_file():
                    actual = spec.dest_path.stat().st_size
                    if spec.expected_bytes <= 0 or actual >= spec.expected_bytes:
                        known_totals[idx] = actual

            self._update_status(
                job,
                state="downloading",
                files_done=0,
                bytes_total=sum(known_totals),
                error="",
            )

            for idx, spec in enumerate(job.files):
                if job.cancel_event.is_set():
                    raise _JobCancelled()
                if job.pause_event.is_set():
                    raise _JobPaused()

                spec.dest_path.parent.mkdir(parents=True, exist_ok=True)
                if spec.dest_path.is_file():
                    actual = spec.dest_path.stat().st_size
                    if spec.expected_bytes <= 0 or actual >= spec.expected_bytes:
                        known_totals[idx] = actual
                        bytes_done_before += actual
                        files_done += 1
                        self._update_status(
                            job,
                            files_done=files_done,
                            current_file=spec.dest_path.name,
                            bytes_downloaded=bytes_done_before,
                            bytes_total=max(bytes_done_before, sum(known_totals)),
                        )
                        continue

                file_total = self._download_single_file(
                    job,
                    opener,
                    spec,
                    idx,
                    known_totals,
                    bytes_done_before,
                    files_done,
                )
                known_totals[idx] = max(known_totals[idx], file_total)
                bytes_done_before += file_total
                files_done += 1
                self._update_status(
                    job,
                    files_done=files_done,
                    current_file=spec.dest_path.name,
                    bytes_downloaded=bytes_done_before,
                    bytes_total=max(bytes_done_before, sum(known_totals)),
                    speed_bps=0.0,
                )

            self._update_status(
                job,
                state="completed",
                files_done=len(job.files),
                bytes_downloaded=bytes_done_before,
                bytes_total=max(bytes_done_before, sum(known_totals)),
                speed_bps=0.0,
                error="",
            )
        except _JobPaused:
            self._update_status(job, state="paused", speed_bps=0.0, error="")
        except _JobCancelled:
            _cleanup_parts(job.files)
            self._update_status(job, state="cancelled", speed_bps=0.0, error="")
        except Exception as exc:
            self._update_status(job, state="failed", speed_bps=0.0, error=_redact_credentials(str(exc)))

    def _download_single_file(
        self,
        job: _ManagedJob,
        opener: urllib.request.OpenerDirector,
        spec: DownloadFileSpec,
        file_idx: int,
        known_totals: list[int],
        bytes_done_before: int,
        files_done: int,
        *,
        _retried_416: bool = False,
    ) -> int:
        part = _part_path(spec.dest_path)
        existing = part.stat().st_size if part.is_file() else 0
        headers = {"User-Agent": "rdna-boosts-launcher/0.1"}
        if existing > 0 and not _retried_416:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(spec.url, headers=headers)
        try:
            resp = opener.open(req, timeout=self._timeout)
        except urllib.error.HTTPError as exc:
            cr_header = exc.headers.get("Content-Range") if exc.headers else None
            code = exc.code
            exc.close()
            if code == 416 and existing > 0 and not _retried_416:
                _, _, cr_total = _parse_content_range(cr_header)
                if (
                    cr_total > 0
                    and existing == cr_total
                    and (spec.expected_bytes <= 0 or existing == spec.expected_bytes)
                ):
                    os.replace(part, spec.dest_path)
                    return existing
                # Partial file mismatches server size or range is invalid; retry once cleanly without Range.
                part.unlink(missing_ok=True)
                return self._download_single_file(
                    job,
                    opener,
                    spec,
                    file_idx,
                    known_totals,
                    bytes_done_before,
                    files_done,
                    _retried_416=True,
                )
            raise RuntimeError(
                _redact_credentials(f"HTTP {code} downloading {spec.dest_path.name}")
            ) from exc

        with resp:
            status_code = getattr(resp, "status", 200)
            if status_code == 206 and existing > 0 and not _retried_416:
                cr_start, _cr_end, cr_total = _parse_content_range(resp.headers.get("Content-Range"))
                if cr_start == existing:
                    mode = "ab"
                    offset = existing
                    if cr_total > 0:
                        known_totals[file_idx] = cr_total
                elif cr_start == 0:
                    mode = "wb"
                    offset = 0
                    if cr_total > 0:
                        known_totals[file_idx] = cr_total
                    else:
                        cl = resp.headers.get("Content-Length")
                        if cl and cl.strip().isdigit():
                            known_totals[file_idx] = int(cl.strip())
                else:
                    raise RuntimeError(
                        _redact_credentials(
                            f"Invalid HTTP 206 Content-Range {resp.headers.get('Content-Range')!r} "
                            f"for {spec.dest_path.name} (expected start={existing})"
                        )
                    )
            else:
                mode = "wb"
                offset = 0
                cl = resp.headers.get("Content-Length")
                if cl and cl.strip().isdigit():
                    known_totals[file_idx] = int(cl.strip())

            self._update_status(
                job,
                current_file=spec.dest_path.name,
                files_done=files_done,
                bytes_downloaded=bytes_done_before + offset,
                bytes_total=max(bytes_done_before + offset, sum(known_totals)),
            )

            started_at = time.monotonic()
            last_notify = started_at
            session_bytes = 0

            read_fn = getattr(resp, "read1", resp.read)
            with open(part, mode) as fh:
                while True:
                    if job.cancel_event.is_set():
                        fh.flush()
                        raise _JobCancelled()
                    if job.pause_event.is_set():
                        fh.flush()
                        raise _JobPaused()
                    chunk = read_fn(_CHUNK_SIZE)
                    if not chunk:
                        break
                    fh.write(chunk)
                    offset += len(chunk)
                    session_bytes += len(chunk)
                    now = time.monotonic()
                    if now - last_notify >= _NOTIFY_INTERVAL_S:
                        elapsed = max(1e-3, now - started_at)
                        self._update_status(
                            job,
                            bytes_downloaded=bytes_done_before + offset,
                            bytes_total=max(bytes_done_before + offset, sum(known_totals)),
                            speed_bps=session_bytes / elapsed,
                        )
                        last_notify = now
                fh.flush()
                os.fsync(fh.fileno())

        # Re-check cancel/pause before atomic commit
        if job.cancel_event.is_set():
            raise _JobCancelled()
        if job.pause_event.is_set():
            raise _JobPaused()
        target_total = spec.expected_bytes if spec.expected_bytes > 0 else known_totals[file_idx]
        if target_total > 0 and offset != target_total:
            raise RuntimeError(
                _redact_credentials(
                    f"Incomplete download for {spec.dest_path.name}: got {offset} / {target_total} bytes"
                )
            )
        os.replace(part, spec.dest_path)
        return offset
