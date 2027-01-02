"""Pure-CPU unit and end-to-end tests for headless automation JSON CLI.

Never launches a real GPU `llama-server.exe`; uses a lightweight local Python
fake HTTP server for lifecycle, SSE streaming, env/unset-env, crash, timeout,
conflict, and attachment tests.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rdna_launcher.core.process_probe import is_pid_running, probe_loaded_dlls

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_synthetic_gguf_v3(path: Path) -> None:
    def _s(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    def _kv_str(k: str, v: str) -> bytes:
        return _s(k) + struct.pack("<I", 8) + _s(v)

    def _kv_u32(k: str, v: int) -> bytes:
        return _s(k) + struct.pack("<II", 4, int(v))

    entries = [
        _kv_str("general.architecture", "qwen3moe"),
        _kv_str("general.name", "AutoFit-Test-MoE"),
        _kv_u32("general.file_type", 15),
        _kv_u32("qwen3moe.block_count", 32),
        _kv_u32("qwen3moe.context_length", 65536),
        _kv_u32("qwen3moe.embedding_length", 4096),
        _kv_u32("qwen3moe.attention.head_count", 32),
        _kv_u32("qwen3moe.attention.head_count_kv", 4),
        _kv_u32("qwen3moe.expert_count", 128),
        _kv_u32("qwen3moe.expert_used_count", 8),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries)
    path.write_bytes(header)


def _write_hardware_json(path: Path, *, vram_mib: int = 32624, ram_mib: int = 65536) -> None:
    payload = {
        "os": "windows",
        "cpu": {"physical_cores": 8, "logical_threads": 16, "isa": "avx2_fma"},
        "ram": {"total_mib": ram_mib, "available_mib": ram_mib},
        "gpus": [
            {
                "index": 0,
                "arch": "gfx1201",
                "vram_mib": vram_mib,
                "uma": False,
                "name": "AMD Radeon AI PRO R9700",
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


_FAKE_SERVER_SOURCE = r'''
import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--mode", default="ok")
    p.add_argument("--exit-code", type=int, default=9)
    p.add_argument("--env-dump", default="")
    p.add_argument("--ngl", dest="ngl", default=None)
    p.add_argument("-ngl", dest="ngl", default=None)
    args, unknown = p.parse_known_args()

    if args.env_dump:
        data = {
            "env": dict(os.environ),
            "argv": sys.argv,
            "ngl": args.ngl,
            "unknown": unknown,
        }
        with open(args.env_dump, "w", encoding="utf-8") as fh:
            json.dump(data, fh)

    if args.mode == "crash":
        print("hipErrorOutOfMemory: failed to allocate buffer", flush=True)
        sys.exit(args.exit_code)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                if args.mode == "hang_health":
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"status":"loading"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            stream = bool(body.get("stream", False))
            tokens = ["Hello", " ", "world", "!"]
            full_text = "".join(tokens)
            timings = {
                "prompt_n": 10,
                "prompt_ms": 20.0,
                "prompt_per_second": 500.0,
                "predicted_n": len(tokens),
                "predicted_ms": 80.0,
                "predicted_per_second": 50.0,
            }
            usage = {
                "prompt_tokens": 10,
                "completion_tokens": len(tokens),
                "total_tokens": 10 + len(tokens),
            }

            if self.path == "/v1/chat/completions":
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for tok in tokens:
                        chunk = {"choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.01)
                    done_chunk = {
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "timings": timings,
                        "usage": usage,
                    }
                    self.wfile.write(f"data: {json.dumps(done_chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    payload = {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": "stop"}],
                        "timings": timings,
                        "usage": usage,
                    }
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                return

            if self.path == "/completion":
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for tok in tokens:
                        chunk = {"content": tok, "stop": False}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.01)
                    end_chunk = {"content": "", "stop": True, "stop_type": "eos", "timings": timings}
                    self.wfile.write(f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    payload = {"content": full_text, "stop": True, "stop_type": "eos", "timings": timings}
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format, *a):
            print(f"[fake-server] {format % a}", flush=True)

    print(f"[fake-server] listening on {args.host}:{args.port} mode={args.mode}", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.serve_forever()

if __name__ == "__main__":
    main()
'''


class TestCliAutomation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="rdna_cli_auto_")
        self.tmp_dir = Path(self._tmp.name)
        self.data_dir = self.tmp_dir / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.fake_server = self.tmp_dir / "fake_server.py"
        self.fake_server.write_text(_FAKE_SERVER_SOURCE, encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_cli(
        self,
        args: list[str],
        *,
        env_extra: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC_DIR)
        if env_extra:
            env.update(env_extra)
        kwargs: dict = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": env,
            "timeout": timeout,
        }
        if os.name == "nt":
            kwargs["creationflags"] = _CREATE_NO_WINDOW
        return subprocess.run([sys.executable, "-m", "rdna_launcher", *args], **kwargs)

    def _run_cli_json(
        self,
        args: list[str],
        *,
        env_extra: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, dict]:
        proc = self._run_cli(args, env_extra=env_extra, timeout=timeout)
        self.assertTrue(
            proc.stdout.strip(),
            f"Expected JSON stdout, got empty. rc={proc.returncode}, stderr={proc.stderr!r}",
        )
        payload = json.loads(proc.stdout)
        self.assertIsInstance(payload, dict)
        return proc.returncode, payload

    def test_probe_loaded_dlls_self_process(self) -> None:
        self.assertTrue(is_pid_running(os.getpid()))
        self.assertFalse(is_pid_running(-1))
        py_dir = Path(sys.executable).resolve().parent
        report = probe_loaded_dlls(os.getpid(), engine_dir=py_dir)
        if os.name == "nt":
            self.assertTrue(report["probe_ok"], f"probe failed: {report}")
            self.assertIsNone(report["error"])
            self.assertGreater(report["total_module_count"], 5)
            in_dir_mods = [m for m in report["modules"] if m["in_engine_dir"]]
            self.assertGreater(len(in_dir_mods), 0, f"expected modules inside {py_dir}: {report}")
            for mod in in_dir_mods:
                self.assertTrue(Path(mod["path"]).is_file())
                self.assertGreater(mod["size_bytes"], 0)
                self.assertEqual(len(mod["sha256"]), 64)
        else:
            self.assertFalse(report["probe_ok"])

    def test_auto_fit_json_and_overrides_and_flag_placement(self) -> None:
        gguf = self.tmp_dir / "synth-Q4_K_M.gguf"
        hw_json = self.tmp_dir / "hw.json"
        _write_synthetic_gguf_v3(gguf)
        _write_hardware_json(hw_json, vram_mib=32624, ram_mib=65536)

        # Top-level --data-dir and --json
        rc, payload = self._run_cli_json(
            [
                "--data-dir", str(self.data_dir),
                "--json",
                "auto-fit",
                "--model", str(gguf),
                "--hardware-json", str(hw_json),
                "--ctx", "32768",
                "--slots", "1",
                "--goal", "balanced",
                "--env", "MY_CUSTOM_FLAG=123",
                "--env", "TEMP_TO_UNSET=abc",
                "--unset-env", "temp_to_unset",
                "--extra-arg=-ngl",
                "--extra-arg", "42",
            ]
        )
        self.assertEqual(rc, 0, payload)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["command"], "auto-fit")
        self.assertTrue(payload["ok"])
        self.assertIn(payload["verdict"], ("OK", "WARN_TIGHT", "OOM_RISK"))
        self.assertEqual(payload["oracle_exit_code"], 0)
        self.assertEqual(payload["launch_env"].get("MY_CUSTOM_FLAG"), "123")
        self.assertNotIn("TEMP_TO_UNSET", payload["launch_env"])
        self.assertIn("temp_to_unset", payload["unset_env"])
        self.assertIn("-ngl", payload["launch_argv"])
        self.assertIn("42", payload["launch_argv"])
        for key in ("preset_config", "commands", "budget", "resolved_config", "decisions", "warnings"):
            self.assertIn(key, payload)

        # Subcommand-level --data-dir and --json + missing args returns valid JSON error
        rc_err, err_payload = self._run_cli_json(
            ["auto-fit", "--data-dir", str(self.data_dir), "--json"]
        )
        self.assertNotEqual(rc_err, 0)
        self.assertFalse(err_payload["ok"])
        self.assertTrue(err_payload["error"])

        # Bad argparse flag with --json outputs JSON instead of traceback
        rc_bad, bad_payload = self._run_cli_json(
            ["auto-fit", "--json", "--totally-unknown-flag"]
        )
        self.assertEqual(rc_bad, 2)
        self.assertFalse(bad_payload["ok"])
        self.assertIn("unrecognized arguments", bad_payload["error"])

    def test_auto_fit_fail_on_oom_risk(self) -> None:
        hw_json = self.tmp_dir / "tiny_hw.json"
        model_json = self.tmp_dir / "huge_model.json"
        _write_hardware_json(hw_json, vram_mib=4096, ram_mib=4096)
        model_json.write_text(
            json.dumps(
                {
                    "path": "huge.gguf",
                    "name": "HugeModel",
                    "architecture": "qwen3",
                    "is_moe": False,
                    "block_count": 64,
                    "embedding_length": 8192,
                    "head_count": 64,
                    "head_count_kv": 8,
                    "key_length": 128,
                    "value_length": 128,
                    "dense_and_emb_bytes": 40 * 1024 ** 3,
                    "expert_bytes": 0,
                    "ple_bytes": 0,
                    "per_layer_expert_bytes": {},
                    "routed_quant_bytes": {},
                    "dominant_routed_quant": None,
                }
            ),
            encoding="utf-8",
        )
        rc_ok, p_ok = self._run_cli_json(
            ["auto-fit", "--model-json", str(model_json), "--hardware-json", str(hw_json), "--json"]
        )
        self.assertEqual(rc_ok, 0, p_ok)
        self.assertEqual(p_ok["verdict"], "OOM_RISK")

        rc_fail, p_fail = self._run_cli_json(
            ["auto-fit", "--model-json", str(model_json), "--hardware-json", str(hw_json), "--fail-on-oom-risk", "--json"]
        )
        self.assertNotEqual(rc_fail, 0)
        self.assertFalse(p_fail["ok"])
        self.assertEqual(p_fail["verdict"], "OOM_RISK")

    def test_server_start_status_stop_detached_and_env_overrides(self) -> None:
        port = _free_port()
        env_dump = self.tmp_dir / "env_dump.json"
        state_file = self.tmp_dir / "srv_state.json"

        raw_args = f'"{self.fake_server}" --host 127.0.0.1 --port {port} --env-dump "{env_dump}"'
        rc_start, started = self._run_cli_json(
            [
                "--data-dir", str(self.data_dir),
                "server", "start",
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--raw-args", raw_args,
                "--state-file", str(state_file),
                "--ready-timeout", "15",
                "--env", "RDNA_TEST_SET=hello_world",
                "--unset-env", "rdna_test_drop_me",
                "--extra-arg=-ngl",
                "--extra-arg", "33",
                "--json",
            ],
            env_extra={"RDNA_TEST_DROP_ME": "should_be_removed"},
        )
        self.assertEqual(rc_start, 0, started)
        self.assertTrue(started["ok"])
        self.assertTrue(started["ready"])
        self.assertIsNotNone(started["ready_ms"])
        pid = int(started["pid"])
        self.assertTrue(is_pid_running(pid), "detached server must survive CLI exit")
        self.assertTrue(state_file.is_file())
        self.assertTrue(Path(started["log_path"]).is_file())

        try:
            # Verify env overrides & case-insensitive unset + extra-arg=-ngl
            dump = json.loads(env_dump.read_text(encoding="utf-8"))
            self.assertEqual(dump["env"].get("RDNA_TEST_SET"), "hello_world")
            env_keys_upper = {k.upper() for k in dump["env"]}
            self.assertNotIn("RDNA_TEST_DROP_ME", env_keys_upper)
            self.assertEqual(dump["ngl"], "33")

            # Verify server status
            rc_st, st = self._run_cli_json(
                [
                    "server", "status",
                    "--state-file", str(state_file),
                    "--data-dir", str(self.data_dir),
                    "--tail", "20",
                    "--json",
                ]
            )
            self.assertEqual(rc_st, 0, st)
            self.assertTrue(st["ok"])
            self.assertTrue(st["pid_alive"])
            self.assertTrue(st["ready"])
            self.assertEqual(st["pid"], pid)
            self.assertGreater(len(st["log_tail"]), 0)
            if os.name == "nt":
                self.assertTrue(st["loaded_dlls_probe_ok"])
                self.assertGreater(len(st["loaded_dlls"]), 0)

            # Attach mode smoke test against running detached server (must NOT stop it)
            rc_att, att = self._run_cli_json(
                [
                    "smoke",
                    "--attach-url", f"http://127.0.0.1:{port}",
                    "--state-file", str(state_file),
                    "--concurrency", "2",
                    "--endpoint", "chat",
                    "--stream",
                    "--include-text",
                    "--json",
                ]
            )
            self.assertEqual(rc_att, 0, att)
            self.assertTrue(att["ok"])
            self.assertEqual(att["evidence"]["mode"], "attached")
            self.assertTrue(att["evidence"]["shutdown"]["skipped"])
            self.assertTrue(is_pid_running(pid), "attached smoke must not stop external server")
            self.assertTrue(att["summary"]["all_requests_ok"])
            self.assertEqual(att["requests"][0]["text"], "Hello world!")
        finally:
            rc_stop, stopped = self._run_cli_json(
                [
                    "server", "stop",
                    "--state-file", str(state_file),
                    "--data-dir", str(self.data_dir),
                    "--timeout", "10",
                    "--json",
                ]
            )
            self.assertEqual(rc_stop, 0, stopped)
            self.assertTrue(stopped["ok"])
            self.assertIn(pid, stopped["stopped_pids"])
            self.assertFalse(is_pid_running(pid))
            self.assertFalse(state_file.exists())

    def test_smoke_managed_concurrent_sse_and_completion_non_stream(self) -> None:
        port = _free_port()
        raw_args = f'"{self.fake_server}" --host 127.0.0.1 --port {port}'
        expected_text = "Hello world!"
        expected_sha = hashlib.sha256(expected_text.encode("utf-8")).hexdigest()
        expected_stream_sha = hashlib.sha256(
            json.dumps(
                [{"content": "Hello"}, {"content": " "}, {"content": "world"}, {"content": "!"}],
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()

        rc, payload = self._run_cli_json(
            [
                "--data-dir", str(self.data_dir),
                "--json",
                "smoke",
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--raw-args", raw_args,
                "--concurrency", "3",
                "--endpoint", "chat",
                "--stream",
                "--ready-timeout", "15",
            ]
        )
        self.assertEqual(rc, 0, payload)
        self.assertTrue(payload["ok"])
        summary = payload["summary"]
        self.assertEqual(summary["concurrency"], 3)
        self.assertEqual(summary["succeeded"], 3)
        self.assertEqual(summary["failed"], 0)
        self.assertTrue(summary["all_requests_ok"])
        self.assertTrue(summary["all_text_sha256_identical"])
        self.assertIsNotNone(summary["ttft_ms_median"])
        self.assertIsNotNone(summary["prompt_ms_median"])
        self.assertEqual(summary["decode_tok_s_median"], 50.0)
        self.assertEqual(summary["decode_tok_s_aggregate"], 150.0)

        for idx, req in enumerate(payload["requests"]):
            self.assertEqual(req["slot_index"], idx)
            self.assertTrue(req["ok"])
            self.assertEqual(req["timings_source"], "server")
            self.assertEqual(req["text_sha256"], expected_sha)
            self.assertEqual(req["token_stream_source"], "sse_deltas")
            self.assertEqual(req["token_stream_sha256"], expected_stream_sha)
            self.assertEqual(req["prompt_ms"], 20.0)
            self.assertEqual(req["decode_tok_s"], 50.0)
            self.assertNotIn("text", req)

        ev = payload["evidence"]
        self.assertEqual(ev["mode"], "managed")
        self.assertTrue(Path(ev["log_path"]).is_file())
        self.assertTrue(ev["shutdown"]["stopped_ok"])
        self.assertEqual(ev["shutdown"]["remaining_process_count"], 0)
        self.assertFalse(is_pid_running(int(ev["pid"])))
        if os.name == "nt":
            self.assertTrue(ev["loaded_dlls_probe_ok"])
            self.assertGreater(len(ev["loaded_dlls"]), 0)

        # Completion endpoint, non-streaming, with --include-text
        port2 = _free_port()
        rc2, p2 = self._run_cli_json(
            [
                "smoke",
                "--data-dir", str(self.data_dir),
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port2),
                "--raw-args", f'"{self.fake_server}" --host 127.0.0.1 --port {port2}',
                "--concurrency", "1",
                "--endpoint", "completion",
                "--no-stream",
                "--include-text",
                "--json",
            ]
        )
        self.assertEqual(rc2, 0, p2)
        self.assertTrue(p2["ok"])
        r0 = p2["requests"][0]
        self.assertEqual(r0["text"], expected_text)
        self.assertEqual(r0["finish_reason"], "eos")
        self.assertEqual(r0["text_sha256"], expected_sha)
        self.assertTrue(p2["evidence"]["shutdown"]["stopped_ok"])

    def test_server_early_crash_and_health_timeout_cleanup(self) -> None:
        # 1. Early crash detection + diagnostics + state cleanup
        port_crash = _free_port()
        state_crash = self.tmp_dir / "crash_state.json"
        rc_crash, crash_payload = self._run_cli_json(
            [
                "server", "start",
                "--data-dir", str(self.data_dir),
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port_crash),
                "--raw-args", f'"{self.fake_server}" --host 127.0.0.1 --port {port_crash} --mode crash --exit-code 9',
                "--state-file", str(state_crash),
                "--ready-timeout", "10",
                "--json",
            ]
        )
        self.assertNotEqual(rc_crash, 0)
        self.assertFalse(crash_payload["ok"])
        self.assertEqual(crash_payload["exit_code"], 9)
        self.assertFalse(state_crash.exists())
        diag_codes = {d["code"] for d in crash_payload.get("diagnostics") or []}
        self.assertIn("vram_oom", diag_codes)

        # 2. /health timeout automatically terminates child and leaves 0 residue
        port_hang = _free_port()
        state_hang = self.tmp_dir / "hang_state.json"
        rc_hang, hang_payload = self._run_cli_json(
            [
                "server", "start",
                "--data-dir", str(self.data_dir),
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port_hang),
                "--raw-args", f'"{self.fake_server}" --host 127.0.0.1 --port {port_hang} --mode hang_health',
                "--state-file", str(state_hang),
                "--ready-timeout", "1.2",
                "--json",
            ]
        )
        self.assertNotEqual(rc_hang, 0)
        self.assertFalse(hang_payload["ok"])
        self.assertTrue(hang_payload["shutdown"]["stopped_ok"])
        self.assertFalse(is_pid_running(int(hang_payload["pid"])))
        self.assertFalse(state_hang.exists())

    def test_conflict_guard_blocks_existing_process(self) -> None:
        from rdna_launcher.cli_automation import CliAutomationError, _cmd_server_start
        from rdna_launcher.main import build_parser
        from rdna_launcher.paths import resolve_paths

        parser = build_parser()
        args = parser.parse_args(
            [
                "server", "start",
                "--server-bin", sys.executable,
                "--raw-args", f'"{self.fake_server}"',
                "--json",
            ]
        )
        paths = resolve_paths(self.data_dir)
        fake_existing = [{"pid": 424242, "name": "llama-server.exe"}]
        with mock.patch("rdna_launcher.cli_automation.list_running_processes", return_value=fake_existing):
            with self.assertRaises(CliAutomationError) as ctx:
                _cmd_server_start(args, paths, as_json=True)
        self.assertEqual(ctx.exception.extra.get("active_processes"), fake_existing)
        self.assertEqual(ctx.exception.extra.get("process_count"), 1)

    def test_legacy_cli_flags_backward_compatible(self) -> None:
        rc_selftest, selftest = self._run_cli_json(["--selftest", "--data-dir", str(self.data_dir)])
        self.assertEqual(rc_selftest, 0, selftest)
        self.assertTrue(selftest["ok"])

        rc_info, info = self._run_cli_json(["--info", "--data-dir", str(self.data_dir)])
        self.assertEqual(rc_info, 0, info)
        self.assertIn("paths", info)

        rc_tc, tc = self._run_cli_json(["--check-toolchain", "--data-dir", str(self.data_dir)])
        self.assertEqual(rc_tc, 0, tc)
        self.assertIn("ready", tc)

        from rdna_launcher.core.procman import LlamaServerManager
        from rdna_launcher.main import main as launcher_main
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with (
            mock.patch.object(LlamaServerManager, "find_stray_servers", return_value=[]),
            mock.patch.object(LlamaServerManager, "terminate_strays", return_value=0),
            redirect_stdout(buf),
        ):
            rc_stop = launcher_main(["--stop-server"])
        self.assertEqual(rc_stop, 0)
        self.assertIn("llama-server.exe", buf.getvalue())

    # ------------------------------------------------------------------
    # Review regression suite (P1-1..P1-3, P2-1..P2-6, P3-1..P3-2)
    # ------------------------------------------------------------------

    def test_p1_1_server_stop_pid_only_does_not_touch_default_state(self) -> None:
        default_state = self.data_dir / "runtime" / "cli_server_8080.json"
        default_state.parent.mkdir(parents=True, exist_ok=True)
        p_keep = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            creationflags=_CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        p_kill = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            creationflags=_CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            default_state.write_text(
                json.dumps({"pid": p_keep.pid, "port": 8080, "host": "127.0.0.1"}),
                encoding="utf-8",
            )
            rc, stopped = self._run_cli_json(
                [
                    "server", "stop",
                    "--data-dir", str(self.data_dir),
                    "--pid", str(p_kill.pid),
                    "--timeout", "5",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, stopped)
            self.assertTrue(stopped["ok"])
            self.assertEqual(stopped["stopped_pids"], [p_kill.pid])
            self.assertIsNone(stopped["state_file"])
            self.assertFalse(stopped["state_removed"])
            self.assertFalse(is_pid_running(p_kill.pid))
            self.assertTrue(is_pid_running(p_keep.pid), "unrelated default state PID must stay alive")
            self.assertTrue(default_state.is_file(), "default state file must NOT be deleted")
        finally:
            for proc in (p_keep, p_kill):
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()

    def test_p1_2_port_in_use_rejected_and_foreign_owner_blocked(self) -> None:
        from rdna_launcher.cli_automation import _verify_port_owner

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        busy_port = int(listener.getsockname()[1])
        try:
            rc_s, p_s = self._run_cli_json(
                [
                    "server", "start",
                    "--data-dir", str(self.data_dir),
                    "--server-bin", sys.executable,
                    "--host", "127.0.0.1",
                    "--port", str(busy_port),
                    "--raw-args", f'"{self.fake_server}" --host 127.0.0.1 --port {busy_port}',
                    "--json",
                ]
            )
            self.assertNotEqual(rc_s, 0)
            self.assertFalse(p_s["ok"])
            self.assertTrue(p_s.get("port_in_use"))

            rc_m, p_m = self._run_cli_json(
                [
                    "smoke",
                    "--data-dir", str(self.data_dir),
                    "--server-bin", sys.executable,
                    "--host", "127.0.0.1",
                    "--port", str(busy_port),
                    "--raw-args", f'"{self.fake_server}" --host 127.0.0.1 --port {busy_port}',
                    "--json",
                ]
            )
            self.assertNotEqual(rc_m, 0)
            self.assertFalse(p_m["ok"])
            self.assertTrue(p_m.get("port_in_use"))

            if os.name == "nt":
                ok_self, owners = _verify_port_owner("127.0.0.1", busy_port, os.getpid())
                self.assertTrue(ok_self)
                self.assertIn(os.getpid(), owners)
                ok_foreign, foreign_owners = _verify_port_owner("127.0.0.1", busy_port, 999999)
                self.assertFalse(ok_foreign)
                self.assertIn(os.getpid(), foreign_owners)
        finally:
            listener.close()

    def test_p1_3_state_write_failure_cleans_up_spawned_server(self) -> None:
        from rdna_launcher.cli_automation import CliAutomationError, _cmd_server_start
        from rdna_launcher.main import build_parser
        from rdna_launcher.paths import resolve_paths

        dir_state = self.tmp_dir / "state_is_dir"
        dir_state.mkdir()
        port_dir = _free_port()
        rc_d, p_d = self._run_cli_json(
            [
                "server", "start",
                "--data-dir", str(self.data_dir),
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port_dir),
                "--raw-args", f'"{self.fake_server}" --host 127.0.0.1 --port {port_dir}',
                "--state-file", str(dir_state),
                "--json",
            ]
        )
        self.assertEqual(rc_d, 2)
        self.assertFalse(p_d["ok"])

        port_fail = _free_port()
        state_file = self.tmp_dir / "fail_write_state.json"
        parser = build_parser()
        args = parser.parse_args(
            [
                "server", "start",
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port_fail),
                "--raw-args", f'"{self.fake_server}" --host 127.0.0.1 --port {port_fail}',
                "--state-file", str(state_file),
                "--ready-timeout", "15",
                "--json",
            ]
        )
        paths = resolve_paths(self.data_dir)
        with mock.patch("rdna_launcher.cli_automation._atomic_write_json", side_effect=OSError("disk full")):
            with self.assertRaises(CliAutomationError) as ctx:
                _cmd_server_start(args, paths, as_json=True)
        spawned_pid = int(ctx.exception.extra["pid"])
        self.assertTrue(ctx.exception.extra["shutdown"]["stopped_ok"])
        self.assertFalse(is_pid_running(spawned_pid))

    def test_p2_1_windows_graceful_ctrl_break_and_detached_survival(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows CTRL_BREAK_EVENT test")
        port = _free_port()
        marker = self.tmp_dir / "graceful_exit.marker"
        state_file = self.tmp_dir / "graceful_state.json"
        graceful_srv = self.tmp_dir / "graceful_srv.py"
        graceful_srv.write_text(
            f"""
import atexit, signal, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

marker = r"{marker}"
def _write(tag):
    with open(marker, "a", encoding="utf-8") as fh:
        fh.write(tag + "\\n")

atexit.register(lambda: _write("atexit"))

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{{"status":"ok"}}')
        else:
            self.send_response(404)
            self.end_headers()
    def log_message(self, *a):
        pass

srv = ThreadingHTTPServer(("127.0.0.1", {port}), H)
def _on_break(sig, frame):
    _write("sigbreak")
    threading.Thread(target=srv.shutdown, daemon=True).start()

signal.signal(signal.SIGBREAK, _on_break)
srv.serve_forever()
_write("returned")
""",
            encoding="utf-8",
        )
        rc_start, started = self._run_cli_json(
            [
                "server", "start",
                "--data-dir", str(self.data_dir),
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--raw-args", f'"{graceful_srv}"',
                "--state-file", str(state_file),
                "--ready-timeout", "15",
                "--json",
            ]
        )
        self.assertEqual(rc_start, 0, started)
        pid = int(started["pid"])
        self.assertTrue(is_pid_running(pid), "server must survive CLI exit")
        try:
            rc_stop, stopped = self._run_cli_json(
                [
                    "server", "stop",
                    "--data-dir", str(self.data_dir),
                    "--state-file", str(state_file),
                    "--timeout", "8",
                    "--json",
                ]
            )
            self.assertEqual(rc_stop, 0, stopped)
            self.assertTrue(stopped["ok"])
            self.assertFalse(is_pid_running(pid))
            self.assertTrue(marker.is_file(), "expected graceful exit marker file to be written")
            marker_txt = marker.read_text(encoding="utf-8")
            self.assertIn("sigbreak", marker_txt)
            self.assertIn("atexit", marker_txt)
        finally:
            if is_pid_running(pid):
                from rdna_launcher.core.procman import _tree_kill_pid
                _tree_kill_pid(pid)

    def test_p2_2_p2_3_p2_4_sse_multiline_error_tokens_and_strict_json(self) -> None:
        import math
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from rdna_launcher.cli_automation import (
            _execute_single_request,
            _iter_sse_data_events,
            _sanitize_json_value,
        )

        raw_lines = [
            b": heartbeat\n",
            b'data: {"part":\n',
            b'data: 1}\n',
            b"\n",
            b"data: [DONE]\n",
            b"\n",
        ]
        events = list(_iter_sse_data_events(raw_lines))
        self.assertEqual(events, ['{"part":\n1}', "[DONE]"])

        case_state = {"mode": "error_frame"}

        class CustomHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length)
                self.send_response(200)
                mode = case_state["mode"]
                if mode == "error_frame":
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"error": {"message": "context limit"}}\n\n')
                    self.wfile.flush()
                elif mode == "multiline_dual_and_inf":
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"index":0,"delta":\n')
                    self.wfile.write(b'data: {"content":"Ans","reasoning_content":"Think"}}]}\n\n')
                    self.wfile.write(
                        b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
                        b'"timings":{"prompt_n":4,"prompt_ms":10.0,"predicted_n":2,"predicted_ms":0.0,"predicted_per_second":Infinity}}\n\n'
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                elif mode == "token_ids":
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"content":"Hi","tokens":[101,102],"stop":true,"stop_type":"eos"}\n\n')
                    self.wfile.flush()
                elif mode == "bad_sse_only":
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b"data: {not-valid-json\n\n")
                    self.wfile.flush()
                else:
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error":{"message":"non-stream boom"}}')

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), CustomHandler)
        port = int(srv.server_address[1])
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{port}"

            case_state["mode"] = "error_frame"
            r_err = _execute_single_request(
                slot_index=0, base_url=url, endpoint="chat", prompt="hi",
                max_tokens=8, temperature=0.0, seed=1, stream=True,
                request_timeout=5.0, include_text=True,
            )
            self.assertFalse(r_err["ok"])
            self.assertEqual(r_err["error"], "context limit")

            case_state["mode"] = "non_stream_err"
            r_nserr = _execute_single_request(
                slot_index=0, base_url=url, endpoint="chat", prompt="hi",
                max_tokens=8, temperature=0.0, seed=1, stream=False,
                request_timeout=5.0, include_text=True,
            )
            self.assertFalse(r_nserr["ok"])
            self.assertEqual(r_nserr["error"], "non-stream boom")

            case_state["mode"] = "bad_sse_only"
            r_bad = _execute_single_request(
                slot_index=0, base_url=url, endpoint="chat", prompt="hi",
                max_tokens=8, temperature=0.0, seed=1, stream=True,
                request_timeout=5.0, include_text=False,
            )
            self.assertFalse(r_bad["ok"])
            self.assertTrue(r_bad["error"])

            case_state["mode"] = "multiline_dual_and_inf"
            r_dual = _execute_single_request(
                slot_index=0, base_url=url, endpoint="chat", prompt="hi",
                max_tokens=8, temperature=0.0, seed=1, stream=True,
                request_timeout=5.0, include_text=True,
            )
            self.assertTrue(r_dual["ok"], r_dual)
            self.assertEqual(r_dual["text"], "Ans")
            self.assertEqual(r_dual["token_stream_source"], "sse_deltas")
            expected_dual_sha = hashlib.sha256(
                json.dumps([{"content": "Ans", "reasoning": "Think"}], ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            self.assertEqual(r_dual["token_stream_sha256"], expected_dual_sha)
            self.assertIsNone(r_dual["decode_tok_s"])
            json.dumps(_sanitize_json_value(r_dual), allow_nan=False)
            self.assertEqual(_sanitize_json_value({"a": math.inf, "b": math.nan}), {"a": None, "b": None})

            case_state["mode"] = "token_ids"
            r_tok = _execute_single_request(
                slot_index=0, base_url=url, endpoint="completion", prompt="hi",
                max_tokens=8, temperature=0.0, seed=1, stream=True,
                request_timeout=5.0, include_text=False,
            )
            self.assertTrue(r_tok["ok"], r_tok)
            self.assertEqual(r_tok["token_stream_source"], "token_ids")
            expected_tok_sha = hashlib.sha256(json.dumps([101, 102], ensure_ascii=False).encode("utf-8")).hexdigest()
            self.assertEqual(r_tok["token_stream_sha256"], expected_tok_sha)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_p2_5_preset_preserves_saved_ctx_slots_and_keeps_extra_arg(self) -> None:
        from rdna_launcher.cli_automation import _build_launch_spec
        from rdna_launcher.core.presets import LauncherPreset, PresetManager
        from rdna_launcher.main import build_parser
        from rdna_launcher.paths import resolve_paths

        gguf = self.tmp_dir / "preset-model.gguf"
        hw_json = self.tmp_dir / "preset-hw.json"
        _write_synthetic_gguf_v3(gguf)
        _write_hardware_json(hw_json)

        paths = resolve_paths(self.data_dir)
        pm = PresetManager(paths.presets_file)
        pm.save(
            [
                LauncherPreset(
                    id="p-saved",
                    name="Saved 64K x 4",
                    config={
                        "model_path": str(gguf),
                        "context_size": 65536,
                        "n_parallel": 4,
                        "kv_unified": True,
                        "host": "127.0.0.1",
                        "port": 9099,
                    },
                )
            ]
        )
        parser = build_parser()
        args = parser.parse_args(
            [
                "server", "start",
                "--server-bin", sys.executable,
                "--preset", "p-saved",
                "--hardware-json", str(hw_json),
                "--extra-arg=--custom-keep-flag",
                "--extra-arg", "val77",
                "--json",
            ]
        )
        spec = _build_launch_spec(args, paths)
        argv = spec["launch_argv"]
        self.assertEqual(spec["port"], 9099)
        self.assertEqual(argv[argv.index("-c") + 1], "65536")
        self.assertEqual(argv[argv.index("-np") + 1], "4")
        self.assertIn("--custom-keep-flag", argv)
        self.assertEqual(argv[-2:], ["--custom-keep-flag", "val77"])

    def test_p2_6_unicode_image_name_process_probe(self) -> None:
        import shutil
        from rdna_launcher.core.process_probe import list_running_processes

        if os.name != "nt":
            self.skipTest("Windows Unicode image name test")
        unicode_name = "测试引擎_启动器.exe"
        fake_exe = self.tmp_dir / unicode_name
        shutil.copy2(sys.executable, fake_exe)
        for dll in Path(sys.executable).resolve().parent.glob("python*.dll"):
            shutil.copy2(dll, self.tmp_dir / dll.name)
        proc = subprocess.Popen(
            [str(fake_exe), "-S", "-c", "import time; time.sleep(30)"],
            creationflags=_CREATE_NO_WINDOW,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            matches = list_running_processes(unicode_name)
            pids = [int(m["pid"]) for m in matches]
            self.assertIn(proc.pid, pids, f"expected Unicode process {unicode_name} (pid={proc.pid}), got {matches}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def test_p3_1_is_pid_running_exit_259_and_bounds(self) -> None:
        self.assertFalse(is_pid_running(True))  # type: ignore[arg-type]
        self.assertFalse(is_pid_running(False))  # type: ignore[arg-type]
        self.assertFalse(is_pid_running(0))
        self.assertFalse(is_pid_running(-5))
        self.assertFalse(is_pid_running(2 ** 32))
        self.assertFalse(is_pid_running(2 ** 32 + 123))
        if os.name != "nt":
            self.skipTest("Windows exit code 259 WaitForSingleObject test")
        proc = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.exit(259)"],
            creationflags=_CREATE_NO_WINDOW,
        )
        try:
            rc = proc.wait(timeout=5)
            self.assertEqual(rc, 259)
            self.assertFalse(
                is_pid_running(proc.pid),
                "terminated child with exit code 259 must NOT be reported alive",
            )
        finally:
            proc.wait(timeout=2)

    def test_p3_2_auto_fit_commands_match_final_argv_and_env(self) -> None:
        gguf = self.tmp_dir / "cmd-sync.gguf"
        hw_json = self.tmp_dir / "cmd-sync-hw.json"
        _write_synthetic_gguf_v3(gguf)
        _write_hardware_json(hw_json, vram_mib=32624, ram_mib=65536)

        rc, payload = self._run_cli_json(
            [
                "auto-fit",
                "--model", str(gguf),
                "--hardware-json", str(hw_json),
                "--env", "EXTRA_CLI_ENV=sync_val_9",
                "--env", "DROP_CLI_ENV=gone",
                "--unset-env", "DROP_CLI_ENV",
                "--extra-arg=-ngl",
                "--extra-arg", "55",
                "--json",
            ]
        )
        self.assertEqual(rc, 0, payload)
        cmds = payload["commands"]
        for shell_key in ("bash", "pwsh", "cmd"):
            self.assertIn("EXTRA_CLI_ENV", cmds[shell_key])
            self.assertIn("sync_val_9", cmds[shell_key])
            self.assertNotIn("gone", cmds[shell_key])
            self.assertIn("-ngl", cmds[shell_key])
            self.assertIn("55", cmds[shell_key])
        self.assertIn("env -u DROP_CLI_ENV", cmds["bash"])
        self.assertIn("Remove-Item Env:DROP_CLI_ENV -ErrorAction SilentlyContinue;", cmds["pwsh"])
        self.assertIn('set "DROP_CLI_ENV=" &&', cmds["cmd"])

    # ------------------------------------------------------------------
    # Round-2 targeted closure regression suite (5 items)
    # ------------------------------------------------------------------

    def test_r2_p1_1_state_commit_failure_preserves_existing_live_state_file(self) -> None:
        from rdna_launcher.cli_automation import CliAutomationError, _cmd_server_start
        from rdna_launcher.main import build_parser
        from rdna_launcher.paths import resolve_paths

        state_file = self.tmp_dir / "shared_state.json"
        proc_a = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            creationflags=_CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            original_content = json.dumps({"pid": proc_a.pid, "port": 18080, "host": "127.0.0.1"})
            state_file.write_text(original_content, encoding="utf-8")

            port_b = _free_port()
            parser = build_parser()
            args = parser.parse_args(
                [
                    "server", "start",
                    "--server-bin", sys.executable,
                    "--host", "127.0.0.1",
                    "--port", str(port_b),
                    "--raw-args", f'"{self.fake_server}" --host 127.0.0.1 --port {port_b}',
                    "--state-file", str(state_file),
                    "--no-wait",
                    "--json",
                ]
            )
            paths = resolve_paths(self.data_dir)
            with mock.patch("rdna_launcher.cli_automation._atomic_write_json", side_effect=OSError("atomic replace failed")):
                with self.assertRaises(CliAutomationError) as ctx:
                    _cmd_server_start(args, paths, as_json=True)
            pid_b = int(ctx.exception.extra["pid"])
            self.assertTrue(ctx.exception.extra["shutdown"]["stopped_ok"])
            self.assertFalse(is_pid_running(pid_b), "failed process B must be cleaned up")
            self.assertTrue(is_pid_running(proc_a.pid), "existing live process A must remain running")
            self.assertTrue(state_file.is_file(), "existing state_file belonging to A must NOT be deleted")
            self.assertEqual(state_file.read_text(encoding="utf-8"), original_content)
        finally:
            if proc_a.poll() is None:
                proc_a.terminate()
                try:
                    proc_a.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc_a.kill()

    def test_r2_p2_1_managed_smoke_uses_graceful_ctrl_break(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows CTRL_BREAK_EVENT managed smoke test")
        port = _free_port()
        break_marker = self.tmp_dir / "smoke_break.marker"
        atexit_marker = self.tmp_dir / "smoke_atexit.marker"
        graceful_srv = self.tmp_dir / "smoke_graceful_srv.py"
        graceful_srv.write_text(
            f"""
import atexit, json, signal, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

break_marker = r"{break_marker}"
atexit_marker = r"{atexit_marker}"
atexit.register(lambda: open(atexit_marker, "w", encoding="utf-8").write("atexit\\n"))

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{{"status":"ok"}}')
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or "0")
        _ = self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {{"choices":[{{"index":0,"delta":{{"content":"ok"}},"finish_reason":"stop"}}],"timings":{{"prompt_n":1,"prompt_ms":1.0,"predicted_n":1,"predicted_ms":10.0,"predicted_per_second":100.0}}}}\\n\\n')
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()
    def log_message(self, *a):
        pass

srv = ThreadingHTTPServer(("127.0.0.1", {port}), H)
def _on_break(sig, frame):
    with open(break_marker, "w", encoding="utf-8") as fh:
        fh.write("sigbreak\\n")
    threading.Thread(target=srv.shutdown, daemon=True).start()

signal.signal(signal.SIGBREAK, _on_break)
srv.serve_forever()
""",
            encoding="utf-8",
        )
        rc, payload = self._run_cli_json(
            [
                "smoke",
                "--data-dir", str(self.data_dir),
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--raw-args", f'"{graceful_srv}"',
                "--concurrency", "1",
                "--stream",
                "--ready-timeout", "15",
                "--json",
            ]
        )
        self.assertEqual(rc, 0, payload)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["evidence"]["shutdown"]["stopped_ok"])
        self.assertEqual(payload["evidence"]["shutdown"]["remaining_process_count"], 0)
        self.assertTrue(break_marker.is_file(), "managed smoke must trigger SIGBREAK handler")
        self.assertTrue(atexit_marker.is_file(), "managed smoke must run atexit handler")

    def test_r2_p2_2_ipv6_v6only_wildcard_does_not_block_ipv4_start(self) -> None:
        if not socket.has_ipv6:
            self.skipTest("IPv6 not available")
        sock6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        try:
            try:
                sock6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                sock6.bind(("::", 0))
                sock6.listen(4)
            except OSError as exc:
                self.skipTest(f"IPv6-only bind unavailable: {exc}")
            shared_port = int(sock6.getsockname()[1])
            state_file = self.tmp_dir / "ipv4_coexist.json"
            rc_start, started = self._run_cli_json(
                [
                    "server", "start",
                    "--data-dir", str(self.data_dir),
                    "--server-bin", sys.executable,
                    "--host", "127.0.0.1",
                    "--port", str(shared_port),
                    "--raw-args", f'"{self.fake_server}" --host 127.0.0.1 --port {shared_port}',
                    "--state-file", str(state_file),
                    "--ready-timeout", "15",
                    "--json",
                ]
            )
            self.assertEqual(rc_start, 0, started)
            self.assertTrue(started["ok"])
            self.assertTrue(started["ready"])
            try:
                rc_stop, stopped = self._run_cli_json(
                    [
                        "server", "stop",
                        "--data-dir", str(self.data_dir),
                        "--state-file", str(state_file),
                        "--timeout", "8",
                        "--json",
                    ]
                )
                self.assertEqual(rc_stop, 0, stopped)
            finally:
                if is_pid_running(int(started["pid"])):
                    from rdna_launcher.core.procman import _tree_kill_pid
                    _tree_kill_pid(int(started["pid"]))
        finally:
            sock6.close()

    def test_r2_p2_3_empty_sse_done_and_empty_non_stream_body_fail(self) -> None:
        port = _free_port()
        empty_srv = self.tmp_dir / "empty_srv.py"
        empty_srv.write_text(
            f"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{{"status":"ok"}}')
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or "0")
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {{}}
        self.send_response(200)
        if body.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: [DONE]\\n\\n")
            self.wfile.flush()
        else:
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "0")
            self.end_headers()
    def log_message(self, *a):
        pass

ThreadingHTTPServer(("127.0.0.1", {port}), H).serve_forever()
""",
            encoding="utf-8",
        )

        # 1) Streaming: HTTP 200 with only `data: [DONE]\n\n`, concurrency=2
        rc_s, p_s = self._run_cli_json(
            [
                "smoke",
                "--data-dir", str(self.data_dir),
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--raw-args", f'"{empty_srv}"',
                "--concurrency", "2",
                "--stream",
                "--ready-timeout", "15",
                "--json",
            ]
        )
        self.assertNotEqual(rc_s, 0, p_s)
        self.assertFalse(p_s["ok"])
        self.assertEqual(p_s["summary"]["succeeded"], 0)
        self.assertFalse(p_s["summary"]["all_requests_ok"])
        for req in p_s["requests"]:
            self.assertFalse(req["ok"])
            self.assertTrue(req["error"])

        # 2) Non-streaming: HTTP 200 with empty body, concurrency=2
        rc_n, p_n = self._run_cli_json(
            [
                "smoke",
                "--data-dir", str(self.data_dir),
                "--server-bin", sys.executable,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--raw-args", f'"{empty_srv}"',
                "--concurrency", "2",
                "--no-stream",
                "--ready-timeout", "15",
                "--json",
            ]
        )
        self.assertNotEqual(rc_n, 0, p_n)
        self.assertFalse(p_n["ok"])
        self.assertEqual(p_n["summary"]["succeeded"], 0)
        self.assertFalse(p_n["summary"]["all_requests_ok"])
        for req in p_n["requests"]:
            self.assertFalse(req["ok"])
            self.assertTrue(req["error"])

    def test_r2_p3_1_auto_fit_commands_unset_inherited_env(self) -> None:
        gguf = self.tmp_dir / "unset-cmd.gguf"
        hw_json = self.tmp_dir / "unset-cmd-hw.json"
        probe_py = self.tmp_dir / "env_probe.py"
        _write_synthetic_gguf_v3(gguf)
        _write_hardware_json(hw_json, vram_mib=32624, ram_mib=65536)
        probe_py.write_text(
            "import json, os; print(json.dumps({'val': os.environ.get('RDNA_REVIEW_INHERITED')}))\n",
            encoding="utf-8",
        )

        # Verify bash/pwsh/cmd commands explicitly emit unset directives.
        rc, payload = self._run_cli_json(
            [
                "auto-fit",
                "--model", str(gguf),
                "--hardware-json", str(hw_json),
                "--unset-env", "rdna_review_inherited",
                "--json",
            ],
            env_extra={"RDNA_REVIEW_INHERITED": "ambient"},
        )
        self.assertEqual(rc, 0, payload)
        cmds = payload["commands"]
        self.assertIn("env -u rdna_review_inherited", cmds["bash"])
        self.assertIn("Remove-Item Env:rdna_review_inherited -ErrorAction SilentlyContinue;", cmds["pwsh"])
        self.assertIn('set "rdna_review_inherited=" &&', cmds["cmd"])

        if os.name == "nt":
            # Execute the emitted cmd unset prefix against our pure-CPU env probe script.
            prefix = cmds["cmd"].split('set "rdna_review_inherited=" &&', 1)[0] + 'set "rdna_review_inherited=" && '
            cmd_line = f'{prefix}"{sys.executable}" "{probe_py}"'
            env = os.environ.copy()
            env["RDNA_REVIEW_INHERITED"] = "ambient"
            # Pass raw string with /d /s /c so subprocess.list2cmdline does not backslash-escape quotes for cmd.exe.
            run = subprocess.run(
                f'cmd.exe /d /s /c "{cmd_line}"',
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=10,
                creationflags=_CREATE_NO_WINDOW,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            out = json.loads(run.stdout.strip())
            self.assertIsNone(out["val"], f"expected RDNA_REVIEW_INHERITED to be unset, got {out}")

    def test_r3_p1_ipv6_wildcard_url_and_health_isolated_from_ipv4(self) -> None:
        if not socket.has_ipv6:
            self.skipTest("IPv6 not available")
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        # 1) External IPv4 server listening on 127.0.0.1:port returning /health=200.
        class V4Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok","family":"ipv4"}')
                else:
                    self.send_response(404)
                    self.end_headers()
            def log_message(self, *a):
                pass

        # Verify the port is also free for IPv6 IPV6_V6ONLY=1 bind.
        v4_srv = ThreadingHTTPServer(("127.0.0.1", 0), V4Handler)
        shared_port = int(v4_srv.server_address[1])
        probe6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        try:
            probe6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            probe6.bind(("::", shared_port))
        except OSError as exc:
            v4_srv.server_close()
            self.skipTest(f"IPv6-only bind on shared port unavailable: {exc}")
        finally:
            probe6.close()

        t4 = threading.Thread(target=v4_srv.serve_forever, daemon=True)
        t4.start()

        v6_srv_script = self.tmp_dir / "v6_only_srv.py"
        v6_srv_script.write_text(
            """
import socket, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[1])
status_code = int(sys.argv[2])

class V6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6
    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        super().server_bind()

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(status_code)
            self.end_headers()
            self.wfile.write(b'{"family":"ipv6"}')
        else:
            self.send_response(404)
            self.end_headers()
    def log_message(self, *a):
        pass

V6Server(("::", port), H).serve_forever()
""",
            encoding="utf-8",
        )

        try:
            # Case A: IPv6-only [::]:port returns /health=503 while 127.0.0.1:port returns 200.
            # Must time out and clean up the new PID (never falsely claim ready=true!).
            state_fail = self.tmp_dir / "v6_fail_state.json"
            rc_fail, p_fail = self._run_cli_json(
                [
                    "server", "start",
                    "--data-dir", str(self.data_dir),
                    "--server-bin", sys.executable,
                    "--host", "::",
                    "--port", str(shared_port),
                    "--raw-args", f'"{v6_srv_script}" {shared_port} 503',
                    "--state-file", str(state_fail),
                    "--ready-timeout", "2",
                    "--json",
                ]
            )
            self.assertNotEqual(rc_fail, 0, p_fail)
            self.assertFalse(p_fail["ok"])
            self.assertFalse(p_fail["ready"])
            self.assertEqual(p_fail["url"], f"http://[::1]:{shared_port}")
            self.assertTrue(p_fail["shutdown"]["stopped_ok"])
            self.assertFalse(is_pid_running(int(p_fail["pid"])))
            self.assertFalse(state_fail.exists())

            # Case B: IPv6-only [::]:port returns /health=200 -> succeeds with http://[::1]:port URL.
            state_ok = self.tmp_dir / "v6_ok_state.json"
            rc_ok, p_ok = self._run_cli_json(
                [
                    "server", "start",
                    "--data-dir", str(self.data_dir),
                    "--server-bin", sys.executable,
                    "--host", "::",
                    "--port", str(shared_port),
                    "--raw-args", f'"{v6_srv_script}" {shared_port} 200',
                    "--state-file", str(state_ok),
                    "--ready-timeout", "10",
                    "--json",
                ]
            )
            self.assertEqual(rc_ok, 0, p_ok)
            self.assertTrue(p_ok["ok"])
            self.assertTrue(p_ok["ready"])
            self.assertEqual(p_ok["url"], f"http://[::1]:{shared_port}")
            try:
                rc_stop, p_stop = self._run_cli_json(
                    [
                        "server", "stop",
                        "--data-dir", str(self.data_dir),
                        "--state-file", str(state_ok),
                        "--timeout", "8",
                        "--json",
                    ]
                )
                self.assertEqual(rc_stop, 0, p_stop)
                self.assertTrue(p_stop["ok"])
                self.assertFalse(is_pid_running(int(p_ok["pid"])))
            finally:
                if is_pid_running(int(p_ok["pid"])):
                    from rdna_launcher.core.procman import _tree_kill_pid
                    _tree_kill_pid(int(p_ok["pid"]))
        finally:
            v4_srv.shutdown()
            v4_srv.server_close()

    def test_r741_auto_fit_json_exposes_active_and_excluded_gpus(self) -> None:
        gguf = self.tmp_dir / "mixed-igpu-Q4_K_M.gguf"
        hw_json = self.tmp_dir / "hw_mixed_igpu.json"
        _write_synthetic_gguf_v3(gguf)
        hw_payload = {
            "os": "windows",
            "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
            "ram": {"total_mib": 131072, "available_mib": 98304},
            "gpus": [
                {"index": 0, "arch": "gfx1036", "vram_mib": 2048, "uma": True, "name": "AMD Radeon(TM) Graphics"},
                {"index": 2, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "R9700-2"},
            ],
        }
        hw_json.write_text(json.dumps(hw_payload), encoding="utf-8")

        rc, payload = self._run_cli_json(
            [
                "auto-fit",
                "--data-dir", str(self.data_dir),
                "--model", str(gguf),
                "--hardware-json", str(hw_json),
                "--ctx", "32768",
                "--slots", "1",
                "--goal", "balanced",
                "--json",
            ]
        )
        self.assertEqual(rc, 0, payload)
        self.assertTrue(payload["ok"])
        rc_obj = payload["resolved_config"]
        self.assertEqual(rc_obj["active_gpu_count"], 1)
        self.assertEqual(len(rc_obj["excluded_gpus"]), 1)
        self.assertEqual(rc_obj["excluded_gpus"][0]["arch"], "gfx1036")
        self.assertTrue(rc_obj["excluded_gpus"][0]["uma"])
        self.assertEqual(payload["preset_config"]["selected_devices"], [2])
        self.assertEqual(payload["launch_env"].get("HIP_VISIBLE_DEVICES"), "2")
        for sh_key in ("bash", "pwsh", "cmd"):
            self.assertIn("HIP_VISIBLE_DEVICES", payload["commands"][sh_key])
            self.assertIn("2", payload["commands"][sh_key])
        self.assertTrue(any(d.get("flag") == "active_gpus" for d in payload["decisions"]))
        self.assertTrue(any("excluded from the active" in w for w in payload["warnings"]))
        self.assertNotIn("-ts", payload["launch_argv"])
        self.assertNotIn("-sm", payload["launch_argv"])

        # P1-2: --unset-env HIP_VISIBLE_DEVICES explicitly removes the derived mask
        rc_u, payload_u = self._run_cli_json(
            [
                "auto-fit",
                "--data-dir", str(self.data_dir),
                "--model", str(gguf),
                "--hardware-json", str(hw_json),
                "--unset-env", "HIP_VISIBLE_DEVICES",
                "--json",
            ]
        )
        self.assertEqual(rc_u, 0, payload_u)
        self.assertNotIn("HIP_VISIBLE_DEVICES", payload_u["launch_env"])
        self.assertIn("HIP_VISIBLE_DEVICES", payload_u["unset_env"])

        # P2-1: unmapped generic iGPU (idx 0, arch="", uma=True) alongside R9700 idx 2
        hw_unmapped_json = self.tmp_dir / "hw_unmapped_igpu.json"
        hw_unmapped_json.write_text(
            json.dumps({
                "os": "windows",
                "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
                "ram": {"total_mib": 131072, "available_mib": 98304},
                "gpus": [
                    {"index": 0, "arch": "", "vram_mib": 2048, "uma": True, "name": "AMD Radeon(TM) Graphics"},
                    {"index": 2, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "R9700-2"},
                ],
            }),
            encoding="utf-8",
        )
        rc_m, payload_m = self._run_cli_json(
            [
                "auto-fit",
                "--data-dir", str(self.data_dir),
                "--model", str(gguf),
                "--hardware-json", str(hw_unmapped_json),
                "--ctx", "32768",
                "--slots", "1",
                "--goal", "balanced",
                "--json",
            ]
        )
        self.assertEqual(rc_m, 0, payload_m)
        self.assertTrue(payload_m["ok"])
        self.assertEqual(payload_m["resolved_config"]["active_gpu_count"], 1)
        self.assertEqual(len(payload_m["resolved_config"]["excluded_gpus"]), 1)
        self.assertEqual(payload_m["resolved_config"]["excluded_gpus"][0]["arch"], "unknown")
        self.assertEqual(payload_m["preset_config"]["selected_devices"], [2])
        self.assertEqual(payload_m["launch_env"].get("HIP_VISIBLE_DEVICES"), "2")
        self.assertTrue(any(d.get("flag") == "active_gpus" for d in payload_m["decisions"]))
        self.assertTrue(any("excluded from the active" in w for w in payload_m["warnings"]))

        # P1-2: --devices subset on discrete-only box also emits HIP_VISIBLE_DEVICES
        hw_two_dgpu = self.tmp_dir / "hw_two_dgpu.json"
        hw_two_dgpu.write_text(
            json.dumps({
                "os": "windows",
                "cpu": {"physical_cores": 16, "logical_threads": 32, "isa": "avx2_fma"},
                "ram": {"total_mib": 131072, "available_mib": 98304},
                "gpus": [
                    {"index": 0, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "R9700-0"},
                    {"index": 2, "arch": "gfx1201", "vram_mib": 32624, "uma": False, "name": "R9700-2"},
                ],
            }),
            encoding="utf-8",
        )
        rc_sub, p_sub = self._run_cli_json(
            [
                "auto-fit",
                "--data-dir", str(self.data_dir),
                "--model", str(gguf),
                "--hardware-json", str(hw_two_dgpu),
                "--devices", "2",
                "--json",
            ]
        )
        self.assertEqual(rc_sub, 0, p_sub)
        self.assertEqual(p_sub["preset_config"]["selected_devices"], [2])
        self.assertEqual(p_sub["launch_env"].get("HIP_VISIBLE_DEVICES"), "2")
        self.assertIn("HIP_VISIBLE_DEVICES", p_sub["commands"]["bash"])
        self.assertIn("HIP_VISIBLE_DEVICES", p_sub["commands"]["pwsh"])
        self.assertIn("HIP_VISIBLE_DEVICES", p_sub["commands"]["cmd"])

        # All-active (no exclusion, no subset) keeps HIP_VISIBLE_DEVICES unset
        rc_all, p_all = self._run_cli_json(
            [
                "auto-fit",
                "--data-dir", str(self.data_dir),
                "--model", str(gguf),
                "--hardware-json", str(hw_two_dgpu),
                "--json",
            ]
        )
        self.assertEqual(rc_all, 0, p_all)
        self.assertNotIn("HIP_VISIBLE_DEVICES", p_all["launch_env"])

    def test_r746_auto_fit_json_srtf_gating(self) -> None:
        gguf = self.tmp_dir / "srtf-Q4_K_M.gguf"
        hw_json = self.tmp_dir / "hw_srtf.json"
        _write_synthetic_gguf_v3(gguf)
        _write_hardware_json(hw_json, vram_mib=32624, ram_mib=65536)

        rc_on, p_on = self._run_cli_json(
            [
                "auto-fit",
                "--data-dir", str(self.data_dir),
                "--model", str(gguf),
                "--hardware-json", str(hw_json),
                "--ctx", "8192",
                "--slots", "2",
                "--goal", "latency",
                "--json",
            ]
        )
        self.assertEqual(rc_on, 0, p_on)
        self.assertTrue(p_on["ok"])
        self.assertEqual(p_on["launch_env"].get("LLAMA_SERVER_PREFILL_SRTF"), "1")
        self.assertEqual(p_on["launch_env"].get("LLAMA_SERVER_PREFILL_DUTY"), "0")
        self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL", p_on["launch_env"])
        self.assertIn("-ctxcp", p_on["launch_argv"])
        self.assertEqual(p_on["launch_argv"][p_on["launch_argv"].index("-ctxcp") + 1], "0")
        self.assertIn("LLAMA_SERVER_PREFILL_SRTF=1", p_on["commands"]["bash"])
        self.assertIn("$env:LLAMA_SERVER_PREFILL_SRTF = '1'", p_on["commands"]["pwsh"])
        self.assertIn('set "LLAMA_SERVER_PREFILL_SRTF=1"', p_on["commands"]["cmd"])
        self.assertTrue(any("LLAMA_SERVER_PREFILL_SRTF" in d.get("flag", "") for d in p_on["decisions"]))

        for slots, goal in ((1, "latency"), (2, "balanced"), (2, "throughput"), (2, "low-mem")):
            rc_off, p_off = self._run_cli_json(
                [
                    "auto-fit",
                    "--data-dir", str(self.data_dir),
                    "--model", str(gguf),
                    "--hardware-json", str(hw_json),
                    "--ctx", "8192",
                    "--slots", str(slots),
                    "--goal", goal,
                    "--json",
                ]
            )
            self.assertEqual(rc_off, 0, p_off)
            self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", p_off["launch_env"], msg=f"slots={slots} goal={goal}")
            self.assertNotIn("LLAMA_SERVER_PREFILL_DUTY", p_off["launch_env"], msg=f"slots={slots} goal={goal}")
            self.assertNotIn("-ctxcp", p_off["launch_argv"], msg=f"slots={slots} goal={goal}")
            for sh_key in ("bash", "pwsh", "cmd"):
                self.assertNotIn("LLAMA_SERVER_PREFILL_SRTF", p_off["commands"][sh_key], msg=f"{sh_key} {slots}/{goal}")


if __name__ == "__main__":
    unittest.main()
