"""Unit tests for pure-stdlib curated model catalog, HF parser, and HTTP Range downloader."""
from __future__ import annotations

import http.server
import json
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rdna_launcher.models.catalog import (
    DEFAULT_HF_MIRROR,
    HF_MIRROR_CN,
    build_hf_download_url,
    fetch_hf_repo_edition,
    get_family,
    list_catalog_families,
    parse_hf_tree_edition,
    validate_hf_repo_id,
)
from rdna_launcher.models.downloader import (
    DownloadFileSpec,
    DownloadJobStatus,
    ModelDownloadManager,
)


class _RangeFixtureServer:
    """Temporary local HTTP server supporting Range resume and HF tree JSON."""

    def __init__(self, files: dict[str, bytes], *, tree_payload: list[dict[str, object]] | None = None, chunk_bytes: int = 8192, chunk_delay_s: float = 0.0) -> None:
        self.files = dict(files)
        self.tree_payload = tree_payload if tree_payload is not None else []
        self.chunk_bytes = chunk_bytes
        self.chunk_delay_s = chunk_delay_s
        self.range_headers: list[str] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path.startswith("/api/models/") and path.endswith("/tree/main"):
                    body = json.dumps(parent.tree_payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                data = parent.files.get(path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return

                total = len(data)
                rng = self.headers.get("Range")
                if rng:
                    with parent._lock:
                        parent.range_headers.append(rng)
                    m = re.match(r"bytes=(\d+)-(\d*)", rng.strip())
                    if m:
                        start = int(m.group(1))
                        end = int(m.group(2)) if m.group(2) else total - 1
                        if start >= total:
                            self.send_response(416)
                            self.send_header("Content-Range", f"bytes */{total}")
                            self.end_headers()
                            return
                        end = min(end, total - 1)
                        slice_data = data[start : end + 1]
                        self.send_response(206)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                        self.send_header("Content-Length", str(len(slice_data)))
                        self.end_headers()
                        self._stream(slice_data)
                        return

                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total))
                self.end_headers()
                self._stream(data)

            def _stream(self, payload: bytes) -> None:
                pos = 0
                while pos < len(payload):
                    nxt = pos + parent.chunk_bytes
                    try:
                        self.wfile.write(payload[pos:nxt])
                        self.wfile.flush()
                    except OSError:
                        return
                    pos = nxt
                    if parent.chunk_delay_s > 0:
                        time.sleep(parent.chunk_delay_s)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self.httpd.server_address[:2]
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_RangeFixtureServer":
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=2.0)


class TestCatalogAndDownloader(unittest.TestCase):
    def test_curated_catalog_structure_and_urls(self) -> None:
        families = list_catalog_families()
        fam_ids = [f.id for f in families]
        self.assertEqual(len(fam_ids), len(set(fam_ids)))

        names = {f.name for f in families}
        for required in ("Qwen4-35B-A3B", "Qwen3.8-27B", "Qwen3.8-Flash-Next"):
            self.assertIn(required, names)

        seen_ed_ids: set[str] = set()
        for fam in families:
            kinds = {e.edition_kind for e in fam.editions}
            self.assertIn("official", kinds, f"{fam.name} missing official edition")
            self.assertIn("uncensored", kinds, f"{fam.name} missing uncensored edition")
            for ed in fam.editions:
                self.assertNotIn(ed.id, seen_ed_ids)
                seen_ed_ids.add(ed.id)
                self.assertTrue(ed.quants, f"{ed.id} has no quants")
                validate_hf_repo_id(ed.repo_id)
                for q in ed.quants:
                    self.assertTrue(q.files)
                    for cf in q.files:
                        url_cn = build_hf_download_url(ed.repo_id, cf.remote_path, HF_MIRROR_CN)
                        url_hf = build_hf_download_url(ed.repo_id, cf.remote_path, DEFAULT_HF_MIRROR)
                        self.assertTrue(url_cn.startswith(HF_MIRROR_CN + "/"))
                        self.assertTrue(url_hf.startswith(DEFAULT_HF_MIRROR + "/"))
                        self.assertIn("/resolve/main/", url_hf)
                        self.assertTrue(url_hf.endswith("?download=true"))

        q4 = get_family("qwen4-35b-a3b")
        self.assertIsNotNone(q4)
        assert q4 is not None
        self.assertTrue(q4.is_moe)
        self.assertTrue(any(e.repo_id == "ggml-org/Qwen4-35B-A3B-GGUF" for e in q4.editions))
        self.assertTrue(any(e.repo_id == "synthetic0x/Qwen4-35B-A3B-Heretic-GGUF" for e in q4.editions))

    def test_validate_repo_id_and_url_safety(self) -> None:
        self.assertEqual(validate_hf_repo_id("ggml-org/Qwen4-35B-A3B-GGUF"), "ggml-org/Qwen4-35B-A3B-GGUF")
        for bad in ("", "onlyone", "a/b/c", "../evil/repo", "owner/repo\\bad", "http://evil/repo"):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                validate_hf_repo_id(bad)
        with self.assertRaises(ValueError):
            build_hf_download_url("owner/repo", "../secret.gguf", DEFAULT_HF_MIRROR)
        with self.assertRaises(ValueError):
            build_hf_download_url("owner/repo", "model.gguf", "file:///etc/passwd")

    def test_parse_and_fetch_hf_tree_edition(self) -> None:
        tree = [
            {"type": "file", "path": "README.md", "size": 100},
            {"type": "directory", "path": "IQ3_S"},
            {"type": "file", "path": "Demo-Q4_K_M-00001-of-00002.gguf", "size": 2000},
            {"type": "file", "path": "Demo-Q4_K_M-00002-of-00002.gguf", "size": 3000},
            {"type": "file", "path": "Demo-IQ4_XS.gguf", "size": 1500},
            {"type": "file", "path": "mmproj-Demo-BF16.gguf", "size": 500},
            {"type": "file", "path": "mtp-Demo-Q8_0.gguf", "size": 400},
            {"type": "file", "path": "../escape.gguf", "size": 10},
        ]
        ed = parse_hf_tree_edition("someone/Demo-Heretic-GGUF", tree)
        self.assertEqual(ed.edition_kind, "uncensored")
        self.assertEqual(len(ed.quants), 2)
        q4 = next(q for q in ed.quants if q.quant == "Q4_K_M")
        self.assertEqual(len(q4.files), 2)
        self.assertEqual(q4.total_bytes, 5000)
        self.assertTrue(q4.recommended)
        self.assertEqual({a.kind for a in ed.attachments}, {"mmproj", "mtp"})

        with _RangeFixtureServer({}, tree_payload=tree) as srv:
            fetched = fetch_hf_repo_edition("someone/Demo-Heretic-GGUF", mirror_base=srv.base_url)
            self.assertEqual(fetched.repo_id, "someone/Demo-Heretic-GGUF")
            self.assertEqual(len(fetched.quants), 2)

    def test_downloader_full_multifile_and_callbacks_unlocked(self) -> None:
        blob1 = b"A" * 50_000
        blob2 = b"B" * 30_000
        events: list[DownloadJobStatus] = []
        mgr = ModelDownloadManager(timeout=10.0)
        try:
            def _listener(st: DownloadJobStatus) -> None:
                # Re-entrant read proves listener runs outside internal lock
                _ = mgr.list_jobs()
                _ = mgr.get_job(st.job_id)
                events.append(st)

            mgr.add_listener(_listener)
            with _RangeFixtureServer({"/f1.gguf": blob1, "/f2.gguf": blob2}) as srv, tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "demo"
                job = mgr.start_job(
                    label="demo",
                    repo_id="org/demo",
                    target_dir=dest,
                    files=[
                        DownloadFileSpec(f"{srv.base_url}/f1.gguf", dest / "f1.gguf", len(blob1)),
                        DownloadFileSpec(f"{srv.base_url}/f2.gguf", dest / "f2.gguf", len(blob2)),
                    ],
                )
                mgr.wait_all(timeout=10.0)
                final = mgr.get_job(job.job_id)
                self.assertIsNotNone(final)
                assert final is not None
                self.assertEqual(final.state, "completed")
                self.assertEqual(final.files_done, 2)
                self.assertEqual(final.bytes_downloaded, len(blob1) + len(blob2))
                self.assertEqual((dest / "f1.gguf").read_bytes(), blob1)
                self.assertEqual((dest / "f2.gguf").read_bytes(), blob2)
                self.assertFalse((dest / "f1.gguf.part").exists())
                self.assertTrue(any(e.state == "completed" for e in events))
        finally:
            mgr.close()

    def test_downloader_pause_range_resume_and_cancel(self) -> None:
        payload = bytes((i % 251) for i in range(160_000))
        mgr = ModelDownloadManager(timeout=10.0)
        try:
            with _RangeFixtureServer(
                {"/big.gguf": payload},
                chunk_bytes=8192,
                chunk_delay_s=0.015,
            ) as srv, tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "big"
                job = mgr.start_job(
                    label="big",
                    repo_id="org/big",
                    target_dir=dest,
                    files=[DownloadFileSpec(f"{srv.base_url}/big.gguf", dest / "big.gguf", len(payload))],
                )
                part = dest / "big.gguf.part"
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and (not part.is_file() or part.stat().st_size < 8192):
                    time.sleep(0.01)
                self.assertTrue(part.is_file())
                self.assertTrue(mgr.pause_job(job.job_id))
                mgr.wait_all(timeout=5.0)
                paused = mgr.get_job(job.job_id)
                assert paused is not None
                self.assertEqual(paused.state, "paused")
                paused_size = part.stat().st_size
                self.assertGreater(paused_size, 0)
                self.assertLess(paused_size, len(payload))

                # Resume via HTTP Range
                self.assertTrue(mgr.resume_job(job.job_id))
                mgr.wait_all(timeout=10.0)
                done = mgr.get_job(job.job_id)
                assert done is not None
                self.assertEqual(done.state, "completed")
                self.assertEqual((dest / "big.gguf").read_bytes(), payload)
                self.assertTrue(any(h.startswith("bytes=") for h in srv.range_headers))

                # Cancel cleans up .part
                job2 = mgr.start_job(
                    label="cancel-me",
                    repo_id="org/cancel",
                    target_dir=dest,
                    files=[DownloadFileSpec(f"{srv.base_url}/big.gguf", dest / "cancel.gguf", len(payload))],
                )
                part2 = dest / "cancel.gguf.part"
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and (not part2.is_file() or part2.stat().st_size < 8192):
                    time.sleep(0.01)
                self.assertTrue(mgr.cancel_job(job2.job_id))
                mgr.wait_all(timeout=5.0)
                cancelled = mgr.get_job(job2.job_id)
                assert cancelled is not None
                self.assertEqual(cancelled.state, "cancelled")
                self.assertFalse(part2.exists())
                self.assertFalse((dest / "cancel.gguf").exists())
        finally:
            mgr.close()

    def test_downloader_rejects_path_traversal(self) -> None:
        mgr = ModelDownloadManager()
        try:
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "target"
                with self.assertRaises(ValueError):
                    mgr.start_job(
                        label="evil",
                        repo_id="org/evil",
                        target_dir=dest,
                        files=[DownloadFileSpec("http://127.0.0.1:9/x.gguf", dest / ".." / "escape.gguf", 10)],
                    )
        finally:
            mgr.close()

    def test_all_curated_catalog_files_have_positive_size(self) -> None:
        # P2-4 regression test
        for fam in list_catalog_families():
            for ed in fam.editions:
                for q in ed.quants:
                    self.assertGreater(q.total_bytes, 0, f"{ed.id}/{q.quant} total_bytes must be > 0")
                    for cf in q.files:
                        self.assertGreater(cf.size_bytes, 0, f"{ed.id}/{q.quant}/{cf.filename} size_bytes must be > 0")
                for att in ed.attachments:
                    self.assertGreater(att.file.size_bytes, 0, f"{ed.id}/{att.file.filename} size_bytes must be > 0")

    def test_p1_1_http_416_does_not_promote_incomplete_part(self) -> None:
        full_blob = b"X" * 1000
        seen_ranges: list[str | None] = []

        class _H416(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                rng = self.headers.get("Range")
                seen_ranges.append(rng)
                if rng:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(full_blob)}")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(full_blob)))
                self.end_headers()
                self.wfile.write(full_blob)

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H416)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        mgr = ModelDownloadManager(timeout=10.0)
        try:
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "m"
                dest.mkdir()
                final_file = dest / "bad416.gguf"
                part_file = dest / "bad416.gguf.part"
                # 10-byte stale .part with expected_bytes=0 must NOT be promoted on 416 bytes */1000
                part_file.write_bytes(b"0123456789")
                job = mgr.start_job(
                    label="p1-1",
                    repo_id="org/p1",
                    target_dir=dest,
                    files=[DownloadFileSpec(f"http://127.0.0.1:{port}/f", final_file, 0)],
                )
                mgr.wait_all(timeout=10.0)
                st = mgr.get_job(job.job_id)
                assert st is not None
                self.assertEqual(st.state, "completed")
                self.assertEqual(final_file.read_bytes(), full_blob)
                self.assertEqual(len(seen_ranges), 2)
                self.assertIsNotNone(seen_ranges[0])
                self.assertIsNone(seen_ranges[1])

                # Exact-size 1000-byte .part hitting 416 bytes */1000 promotes without re-downloading
                seen_ranges.clear()
                final_ok = dest / "ok416.gguf"
                (dest / "ok416.gguf.part").write_bytes(full_blob)
                job2 = mgr.start_job(
                    label="p1-1-ok",
                    repo_id="org/p1",
                    target_dir=dest,
                    files=[DownloadFileSpec(f"http://127.0.0.1:{port}/f", final_ok, 0)],
                )
                mgr.wait_all(timeout=10.0)
                st2 = mgr.get_job(job2.job_id)
                assert st2 is not None
                self.assertEqual(st2.state, "completed")
                self.assertEqual(final_ok.read_bytes(), full_blob)
                self.assertEqual(len(seen_ranges), 1)
        finally:
            mgr.close()
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=2.0)

    def test_p1_2_truncated_stream_fails_when_expected_bytes_zero(self) -> None:
        class _HTrunc(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", "1000")
                self.end_headers()
                self.wfile.write(b"A" * 100)
                self.wfile.flush()

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HTrunc)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        mgr = ModelDownloadManager(timeout=10.0)
        try:
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "m"
                final_file = dest / "trunc.gguf"
                job = mgr.start_job(
                    label="p1-2",
                    repo_id="org/p1",
                    target_dir=dest,
                    files=[DownloadFileSpec(f"http://127.0.0.1:{port}/f", final_file, 0)],
                )
                mgr.wait_all(timeout=10.0)
                st = mgr.get_job(job.job_id)
                assert st is not None
                self.assertEqual(st.state, "failed")
                self.assertFalse(final_file.exists())
                self.assertTrue((dest / "trunc.gguf.part").is_file())
        finally:
            mgr.close()
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=2.0)

    def test_p1_3_bad_206_content_range_does_not_corrupt_part(self) -> None:
        mode_holder = {"range": "bytes 0-9/20", "body": b"0123456789"}

        class _H206Bad(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                body = mode_holder["body"]
                self.send_response(206)
                self.send_header("Content-Range", mode_holder["range"])
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H206Bad)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        mgr = ModelDownloadManager(timeout=10.0)
        try:
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "m"
                dest.mkdir()
                final_file = dest / "corrupt.gguf"
                part_file = dest / "corrupt.gguf.part"
                part_file.write_bytes(b"ABCDEFGHIJ")

                # Case A: 206 Content-Range: bytes 0-9/20 must overwrite from 0 and fail completeness (10 != 20)
                job = mgr.start_job(
                    label="p1-3-a",
                    repo_id="org/p1",
                    target_dir=dest,
                    files=[DownloadFileSpec(f"http://127.0.0.1:{port}/f", final_file, 0)],
                )
                mgr.wait_all(timeout=10.0)
                st = mgr.get_job(job.job_id)
                assert st is not None
                self.assertEqual(st.state, "failed")
                self.assertFalse(final_file.exists())
                self.assertNotEqual(part_file.read_bytes(), b"ABCDEFGHIJ0123456789")

                # Case B: shifted 206 Content-Range: bytes 5-14/20 must fail with protocol error
                part_file.write_bytes(b"ABCDEFGHIJ")
                mode_holder["range"] = "bytes 5-14/20"
                job2 = mgr.start_job(
                    label="p1-3-b",
                    repo_id="org/p1",
                    target_dir=dest,
                    files=[DownloadFileSpec(f"http://127.0.0.1:{port}/f", final_file, 20)],
                )
                mgr.wait_all(timeout=10.0)
                st2 = mgr.get_job(job2.job_id)
                assert st2 is not None
                self.assertEqual(st2.state, "failed")
                self.assertIn("Content-Range", st2.error)
                self.assertFalse(final_file.exists())
                self.assertEqual(part_file.read_bytes(), b"ABCDEFGHIJ")
        finally:
            mgr.close()
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=2.0)

    def test_p2_1_credentials_redacted_in_errors(self) -> None:
        from unittest import mock
        import urllib.error

        secret = "s3cr3tPass"
        url_err = urllib.error.URLError(f"Tunnel error via http://alice:{secret}@proxy.local:8080")
        with mock.patch("urllib.request.OpenerDirector.open", side_effect=url_err):
            with self.assertRaises(RuntimeError) as ctx:
                fetch_hf_repo_edition("ggml-org/Qwen4-35B-A3B-GGUF")
            self.assertNotIn(secret, str(ctx.exception))
            self.assertIn("***@", str(ctx.exception))

            mgr = ModelDownloadManager()
            try:
                with tempfile.TemporaryDirectory() as td:
                    dest = Path(td) / "m"
                    job = mgr.start_job(
                        label="redact",
                        repo_id="org/r",
                        target_dir=dest,
                        files=[DownloadFileSpec("http://127.0.0.1:9/x.gguf", dest / "x.gguf", 10)],
                    )
                    mgr.wait_all(timeout=5.0)
                    st = mgr.get_job(job.job_id)
                    assert st is not None
                    self.assertEqual(st.state, "failed")
                    self.assertNotIn(secret, st.error)
                    self.assertIn("***@", st.error)
            finally:
                mgr.close()


if __name__ == "__main__":
    unittest.main()
