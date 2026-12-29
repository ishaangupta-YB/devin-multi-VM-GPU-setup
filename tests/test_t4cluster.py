import copy
import http.server
import socket
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from t4cluster import plan as planner
from t4cluster.config import ConfigError, Worker, load_config, parse_config
from t4cluster.health import check_worker, local_gpus, server_state
from t4cluster.server import build_server_command, start

ROOT = Path(__file__).resolve().parent.parent
BASE = {
    "paths": {"llama_server": "bin/llama-server.exe", "run_dir": "run"},
    "model": {"path": "m.gguf", "n_blocks": 88, "context": 4096, "urls": ["https://x/a.gguf", "https://x/b.gguf"]},
    "server": {"host": "127.0.0.1", "port": 8080, "load_timeout_s": 60, "local_share": 12},
    "worker": [{"name": f"w{i}", "host": f"100.64.0.{i}", "share": 11} for i in range(1, 8)],
}


def make(**changes):
    data = copy.deepcopy(BASE)
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        data[section][key] = value
    return parse_config(data, ROOT)


class ConfigTests(unittest.TestCase):
    def test_shipped_example_cluster_file_is_valid(self):
        config = load_config(ROOT / "cluster.example.toml")
        self.assertEqual(len(config.workers), 7)
        self.assertEqual(sum(config.shares), config.n_blocks + 1)

    def test_shares_put_local_gpu_last(self):
        self.assertEqual(make().shares, (11,) * 7 + (12,))

    def test_ipv6_endpoints_are_bracketed(self):
        cfg = make(server__host="::1")
        self.assertEqual(cfg.base_url, "http://[::1]:8080")
        self.assertEqual(Worker("w1", "fd7a:115c:a1e0::1", 1, 50052).endpoint, "[fd7a:115c:a1e0::1]:50052")

    def test_rejects_bad_values(self):
        cases = {
            "non-IP host": lambda d: d["worker"][0].update(host="t4-w1"),
            "unsafe worker name": lambda d: d["worker"][0].update(name="w1; calc"),
            "bool worker port": lambda d: d["worker"][0].update(port=True),
            "str worker port": lambda d: d["worker"][0].update(port="50052"),
            "zero share": lambda d: d["worker"][0].update(share=0),
            "duplicate endpoint": lambda d: d["worker"][1].update(host="100.64.0.1"),
            "duplicate name": lambda d: d["worker"][1].update(name="w1"),
            "non-loopback server host": lambda d: d["server"].update(host="0.0.0.0"),
            "public server host": lambda d: d["server"].update(host="8.8.8.8"),
            "bad port": lambda d: d["server"].update(port=70000),
            "bool as int": lambda d: d["model"].update(context=True),
            "missing key": lambda d: d["model"].pop("path"),
            "no workers": lambda d: d.update(worker=[]),
            "http url": lambda d: d["model"].update(urls=["http://x/a.gguf"]),
            "url with quote": lambda d: d["model"].update(urls=["https://x/a'b.gguf"]),
            "url with space": lambda d: d["model"].update(urls=["https://x/a b.gguf"]),
            "missing section": lambda d: d.pop("server"),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                data = copy.deepcopy(BASE)
                mutate(data)
                with self.assertRaises(ConfigError):
                    parse_config(data, ROOT)

    def test_missing_file(self):
        with self.assertRaises(ConfigError):
            load_config(ROOT / "does-not-exist.toml")


class PlanTests(unittest.TestCase):
    def test_matches_the_split_llama_cpp_reported(self):
        # Observed on the real cluster: 11 blocks per worker, 11 blocks + output layer locally.
        plan = planner.plan(make())
        self.assertEqual([(a.first_block, a.last_block) for a in plan],
                         [(0, 10), (11, 21), (22, 32), (33, 43), (44, 54), (55, 65), (66, 76), (77, 87)])
        self.assertEqual([a.holds_output_layer for a in plan], [False] * 7 + [True])

    def test_every_layer_assigned_once_in_order(self):
        for shares, n_blocks in (((1, 1), 24), ((3, 1, 2), 31), ((11,) * 7 + (12,), 88), ((5, 5, 5), 7)):
            with self.subTest(shares=shares, n_blocks=n_blocks):
                layers = planner.assign_layers(shares, n_blocks)
                self.assertEqual(len(layers), n_blocks + 1)
                self.assertEqual(layers, sorted(layers))
                self.assertLess(max(layers), len(shares))

    def test_device_without_blocks_is_an_error(self):
        with self.assertRaises(ValueError):
            planner.plan(make(model__n_blocks=3))

    def test_setup_commands_seed_own_blocks_plus_margin(self):
        commands = planner.worker_setup_commands(make())
        self.assertEqual(len(commands), 7)
        self.assertIn("-Name 'w1' ", commands[0])
        self.assertTrue(commands[0].endswith("-BlockFrom 0 -BlockTo 11"))
        self.assertTrue(commands[6].endswith("-BlockFrom 65 -BlockTo 77"))
        self.assertIn("-SeedUrls 'https://x/a.gguf','https://x/b.gguf' ", commands[0])


class CommandTests(unittest.TestCase):
    def test_server_command(self):
        command = build_server_command(make())
        arg = lambda flag: command[command.index(flag) + 1]
        self.assertEqual(arg("--rpc"), ",".join(f"100.64.0.{i}:50052" for i in range(1, 8)))
        self.assertEqual(arg("-ts"), "11,11,11,11,11,11,11,12")
        self.assertEqual((arg("-fit"), arg("-ngl"), arg("-c"), arg("--host"), arg("--port")),
                         ("off", "999", "4096", "127.0.0.1", "8080"))


class ServerLifecycleTests(unittest.TestCase):
    def test_start_cleans_up_keepalives_if_server_spawn_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            exe = base / "llama-server.exe"
            model = base / "m.gguf"
            exe.write_bytes(b"")
            model.write_bytes(b"")
            cfg = parse_config({
                "paths": {"llama_server": str(exe), "run_dir": str(base / "run")},
                "model": {"path": str(model), "n_blocks": 8, "context": 2048, "urls": []},
                "server": {"host": "127.0.0.1", "port": 18080, "load_timeout_s": 10, "local_share": 1},
                "worker": [{"name": "w1", "host": "100.64.0.1", "share": 1}],
            }, base)
            fake_ping = mock.Mock(pid=4242)
            with (
                mock.patch("t4cluster.server.server_running", return_value=False),
                mock.patch("t4cluster.server.server_state", return_value="down"),
                mock.patch("t4cluster.server.check_workers", return_value=[mock.Mock(reachable=True)]),
                mock.patch("t4cluster.server._spawn", side_effect=[fake_ping, OSError("boom")]),
                mock.patch("t4cluster.server._kill") as kill_mock,
            ):
                with self.assertRaises(OSError):
                    start(cfg)
                kill_mock.assert_called_once_with(4242, "ping")


class HealthTests(unittest.TestCase):
    def test_worker_port_open_and_closed(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            self.assertTrue(check_worker(Worker("w", "127.0.0.1", 1, port)).reachable)
        closed = check_worker(Worker("w", "127.0.0.1", 1, port), timeout_s=2)
        self.assertFalse(closed.reachable)
        self.assertIsNotNone(closed.error)

    def test_local_gpus_handles_na_utilization(self):
        fake = subprocess.CompletedProcess([], 0, stdout="Tesla T4, 108, 15360, [N/A]\nmalformed\n")
        with mock.patch("t4cluster.health.shutil.which", return_value="nvidia-smi"), \
             mock.patch("t4cluster.health.subprocess.run", return_value=fake):
            gpus = local_gpus()
        self.assertEqual(len(gpus), 1)
        self.assertEqual((gpus[0].name, gpus[0].used_mib, gpus[0].total_mib, gpus[0].utilization_pct),
                         ("Tesla T4", 108, 15360, None))

    def test_server_states(self):
        replies = {"/ok/health": (200, b'{"status":"ok"}'), "/loading/health": (503, b'{"error":{}}'),
                   "/broken/health": (500, b""), "/html/health": (200, b"<html>")}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                code, body = replies[self.path]
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{httpd.server_port}"
            self.assertEqual(server_state(f"{base}/ok"), "ready")
            self.assertEqual(server_state(f"{base}/loading"), "loading")
            self.assertEqual(server_state(f"{base}/broken"), "error: HTTP 500")
            self.assertTrue(server_state(f"{base}/html").startswith("error"))
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertEqual(server_state(base, timeout_s=2), "down")


if __name__ == "__main__":
    unittest.main()
