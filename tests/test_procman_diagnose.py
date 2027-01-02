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
        self.assertEqual(_format_url_host("::"), "[::1]")
        self.assertEqual(_format_url_host("[::]"), "[::1]")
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
        # WDDM pipeline cap hint is surfaced on OOM / WDDM shared thrashing
        oom_item = next(it for it in items if it.code == "vram_oom")
        self.assertIn("GGML_SCHED_PIPE_WDDM_CAP", oom_item.fix_en)
        wddm_item = next(it for it in items if it.code == "wddm_shared_thrashing")
        self.assertIn("GGML_SCHED_PIPE_WDDM_CAP", wddm_item.fix_en)

    def test_diagnose_upstream_r632_to_r642_rules(self) -> None:
        # 1) --load-mode / -lm dio without positive --lazy-size -> dio_unbounded_ple (last-wins + colon echo)
        dio_items = diagnose_logs([], launch_argv=["llama-server.exe", "-m", "m.gguf", "--load-mode", "dio"])
        dio_codes = {it.code for it in dio_items}
        self.assertIn("dio_unbounded_ple", dio_codes)
        dio_it = next(it for it in dio_items if it.code == "dio_unbounded_ple")
        self.assertIn("r639", dio_it.fix_en)
        self.assertIn("--lazy-size", dio_it.fix_en)

        # Short alias -lm and -lm=dio
        self.assertIn("dio_unbounded_ple", {it.code for it in diagnose_logs([], launch_argv=["llama-server.exe", "-lm", "dio"])})
        self.assertIn("dio_unbounded_ple", {it.code for it in diagnose_logs([], launch_argv=["llama-server.exe", "-lm=dio"])})

        # Upstream colon-separated config echo
        self.assertIn(
            "dio_unbounded_ple",
            {it.code for it in diagnose_logs(["MoE cache arguments: --load-mode            : dio"])},
        )

        # Last-wins: dio then mmap -> no warning; lazy-size 16 then 0 -> warns
        self.assertNotIn(
            "dio_unbounded_ple",
            {it.code for it in diagnose_logs([], launch_argv=["llama-server.exe", "--load-mode", "dio", "--load-mode", "mmap"])},
        )
        self.assertIn(
            "dio_unbounded_ple",
            {it.code for it in diagnose_logs([], launch_argv=["llama-server.exe", "--load-mode", "dio", "--lazy-size", "16", "--lazy-size", "0"])},
        )

        # With positive --lazy-size -> no dio_unbounded_ple warning
        dio_ok = diagnose_logs(
            [],
            launch_argv=["llama-server.exe", "--load-mode", "dio", "--lazy-size", "16"],
        )
        self.assertNotIn("dio_unbounded_ple", {it.code for it in dio_ok})

        # 2) --moe-cache-mib < 64 via launch_argv, 0 = intentional disable, and real upstream refusal/no-slab logs
        mcm_argv = diagnose_logs([], launch_argv=["llama-server.exe", "--moe-cache-mib", "32"])
        self.assertIn("moe_cache_mib_small_budget", {it.code for it in mcm_argv})
        mcm_it = next(it for it in mcm_argv if it.code == "moe_cache_mib_small_budget")
        self.assertIn("64 MiB/device", mcm_it.cause_en)
        self.assertIn("no-slab", mcm_it.cause_en.lower())

        # --moe-cache-mib 0 is intentional disable -> must NOT trigger warning
        self.assertNotIn(
            "moe_cache_mib_small_budget",
            {it.code for it in diagnose_logs([], launch_argv=["llama-server.exe", "--moe-cache-mib", "0"])},
        )
        self.assertNotIn(
            "moe_cache_mib_small_budget",
            {it.code for it in diagnose_logs(["args: --moe-cache-mib 0"])},
        )

        # Real upstream MOE_EXPERT_CACHE_MIB_TOTAL / MOE_EXPERT_CACHE_MIB refusal & no-slab fallback log formats
        real_total_refusal = (
            "resolve_total_locked: MOE_EXPERT_CACHE_MIB_TOTAL=64 MiB over 2 device(s) gives "
            "dev0=32 MiB, dev1=32 MiB -- below the 64 MiB/device the expert cache needs. "
            "This split needs a total of at least 128 MiB"
        )
        self.assertIn("moe_cache_mib_small_budget", {it.code for it in diagnose_logs([real_total_refusal])})

        real_per_dev_refusal = (
            "parse_env: MOE_EXPERT_CACHE_MIB=32 MiB/device is too small; "
            "the expert cache needs at least 64 MiB/device"
        )
        self.assertIn("moe_cache_mib_small_budget", {it.code for it in diagnose_logs([real_per_dev_refusal])})

        real_noslab_warn = "WARN: explicit small MoE cache budget; falling back to the plain (no-slab) path"
        self.assertIn("moe_cache_mib_small_budget", {it.code for it in diagnose_logs([real_noslab_warn])})

        # Normal upstream INFO line (budget=auto|N MiB/device) must NOT trigger the small-budget warning
        normal_moe_cache_info = (
            "moe_cache_init: MoE expert cache enabled on device 0: budget=auto MiB/device, "
            "period=32 steps, adaptive uniform slots (deferred sizing)"
        )
        for info_line in (normal_moe_cache_info, normal_moe_cache_info.replace("budget=auto", "budget=4096")):
            self.assertNotIn(
                "moe_cache_mib_small_budget",
                {it.code for it in diagnose_logs([info_line])},
            )

        # 3) WDDM pipeline cap: normal upstream INFO line must NOT false-positive; error/pressure DOES trigger
        normal_wddm_info = (
            "sched_pipe_choose_bufs: pipeline staging depth capped 4 -> 2 on slab-inactive device(s): "
            "512.0 MiB live free VRAM, 256.0 MiB floor (usable headroom 256.0 MiB), 128.0 MiB per buffer "
            "(set GGML_SCHED_PIPE_WDDM_CAP=0 to restore legacy behavior)"
        )
        self.assertNotIn("wddm_pipe_cap", {it.code for it in diagnose_logs([normal_wddm_info])})

        pipe_items = diagnose_logs(["WDDM memory pressure detected during slab pipeline allocation"])
        self.assertIn("wddm_pipe_cap", {it.code for it in pipe_items})
        pipe_it = next(it for it in pipe_items if it.code == "wddm_pipe_cap")
        self.assertIn("GGML_SCHED_PIPE_WDDM_CAP", pipe_it.fix_en)

        pipe_err = diagnose_logs(["ERROR: GGML_SCHED_PIPE_WDDM_CAP staging allocation failed"])
        self.assertIn("wddm_pipe_cap", {it.code for it in pipe_err})


if __name__ == "__main__":
    unittest.main()
