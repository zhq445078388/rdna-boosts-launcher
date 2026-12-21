from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from rdna_launcher.core.diagnose import diagnose_logs
from rdna_launcher.core.procman import LlamaServerManager


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


class TestProcmanAndDiagnose(unittest.TestCase):
    def test_mock_subprocess_lifecycle_logs_and_job_object(self) -> None:
        mgr = LlamaServerManager(log_capacity=500)
        received_logs: list[str] = []
        states: list[str] = []
        mgr.add_log_listener(received_logs.append)
        mgr.add_state_listener(states.append)
        try:
            st = mgr.start(
                [sys.executable, "-c", "import time; print('READY', flush=True); time.sleep(5)"],
            )
            self.assertIsNotNone(st.pid)
            if os.name == "nt":
                self.assertTrue(st.job_attached, "expected Windows JobObject attachment")
            deadline = time.time() + 3.0
            while time.time() < deadline and not any("READY" in line for line in mgr.get_logs()):
                time.sleep(0.05)
            self.assertTrue(any("READY" in line for line in mgr.get_logs()))
            self.assertTrue(any("READY" in line for line in received_logs))

            stopped = mgr.stop(timeout=5.0)
            self.assertEqual(stopped.state, "stopped")
            self.assertIsNone(stopped.pid)
            self.assertIn("running", states)
            self.assertIn("stopped", states)
        finally:
            mgr.close()

    def test_probe_health_bypasses_proxy(self) -> None:
        from rdna_launcher.core.procman import _format_url_host

        # P2-3: IPv6 bracketing
        self.assertEqual(_format_url_host("::1"), "[::1]")
        self.assertEqual(_format_url_host("127.0.0.1"), "127.0.0.1")
        self.assertEqual(_format_url_host("0.0.0.0"), "127.0.0.1")

        # P2-3: failed Popen clears _started_at / _command
        mgr = LlamaServerManager()
        with self.assertRaises(OSError):
            mgr.start(["__nonexistent_binary_rdna_xyz__"])
        st = mgr.status()
        self.assertIsNone(st.started_at)
        self.assertEqual(st.command, [])

        server = HTTPServer(("127.0.0.1", 0), _HealthHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            res = LlamaServerManager.probe_health("127.0.0.1", port, timeout=2.0)
            self.assertTrue(res["ok"], f"health probe failed: {res}")
            self.assertEqual(res["status"], 200)
        finally:
            server.shutdown()
            server.server_close()

    def test_fast_crash_state_and_non_reentrant_listener(self) -> None:
        # P1-2 regression test: immediate crash stays "crashed", and listener is called outside lock
        mgr = LlamaServerManager()
        seen_states: list[str] = []
        observed_from_listener: list[str] = []

        def _listener(state: str) -> None:
            seen_states.append(state)
            # Re-entering mgr.status() must not deadlock
            observed_from_listener.append(mgr.status().state)

        mgr.add_state_listener(_listener)
        try:
            mgr.start([sys.executable, "-c", "import sys; sys.exit(7)"])
            deadline = time.time() + 3.0
            while time.time() < deadline and mgr.status().state != "crashed":
                time.sleep(0.02)
            st = mgr.status()
            self.assertEqual(st.state, "crashed")
            self.assertEqual(st.exit_code, 7)
            self.assertIn("crashed", seen_states)
            self.assertIn("crashed", observed_from_listener)
        finally:
            mgr.close()

    def test_diagnose_rules(self) -> None:
        logs = [
            "hipErrorOutOfMemory: failed to allocate buffer",
            "hipblaslt/library TensileLibrary not found",
            "amdhip64_7.dll sha256 mismatch",
            "bind failed: WSAEADDRINUSE (10048)",
            "mt.exe not found in PATH",
        ]
        items = diagnose_logs(
            logs,
            shared_vram_ratio=0.35,
            stray_pids=[1234],
            incomplete_shards=["model-00001-of-00003.gguf"],
        )
        codes = {it.code for it in items}
        self.assertTrue(
            {
                "vram_oom",
                "missing_blas_library",
                "rocm_dll_mismatch",
                "port_in_use",
                "build_missing_toolchain",
                "wddm_shared_thrashing",
                "stray_server_running",
                "incomplete_gguf_shards",
            }.issubset(codes)
        )


if __name__ == "__main__":
    unittest.main()
