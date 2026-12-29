"""Start, watch and stop llama-server and the tunnel keep-alives on the head VM."""

from __future__ import annotations

import csv
import io
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from t4cluster.config import ClusterConfig
from t4cluster.health import check_workers, server_state

IS_WINDOWS = sys.platform == "win32"
STATE_FILE = "state.json"


class ClusterError(RuntimeError):
    """The cluster could not be started or is in an unexpected state."""


@dataclass(frozen=True)
class RunState:
    server_pid: int
    server_exe: str
    keepalive_pids: list[int]
    log_path: str
    started_at: float


def build_server_command(config: ClusterConfig) -> list[str]:
    return [
        str(config.llama_server),
        "-m", str(config.model_path),
        "--rpc", ",".join(w.endpoint for w in config.workers),
        "-ngl", "999",                                   # offload every layer
        "-ts", ",".join(str(s) for s in config.shares),  # explicit split, workers then local GPU
        "-fit", "off",                                   # keep the split exactly as given
        "-c", str(config.context),
        "-np", "1",
        "--host", config.host,
        "--port", str(config.port),
    ]


def _keepalive_command(host: str) -> list[str]:
    # One ICMP echo per second. Without steady traffic the relayed tunnel to a worker goes
    # idle while other workers load, and the first RPC call to it then stalls for minutes.
    return ["ping", "-t", host] if IS_WINDOWS else ["ping", "-i", "1", host]


def _spawn(command: list[str], stdout, stderr) -> subprocess.Popen:
    """Start a process that outlives this one."""
    if IS_WINDOWS:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                creationflags=flags)
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                            start_new_session=True)


def _process_name(pid: int) -> str | None:
    """Executable name of a running pid, or None if it is not running."""
    if IS_WINDOWS:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, check=False).stdout
        rows = [r for r in csv.reader(io.StringIO(out)) if len(r) > 1 and r[1].strip() == str(pid)]
        return rows[0][0] if rows else None
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return None


def _is_running(pid: int, exe_name: str) -> bool:
    """True if `pid` is alive and still the program we started (pids get reused)."""
    name = _process_name(pid)
    if name is None:
        return False
    stem = Path(exe_name).stem.lower()
    return Path(name).stem.lower().startswith(stem[:15])  # /proc comm is cut at 15 chars


def _kill(pid: int, exe_name: str) -> bool:
    if not _is_running(pid, exe_name):
        return False
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return False
    return True


def read_state(config: ClusterConfig) -> RunState | None:
    path = config.run_dir / STATE_FILE
    try:
        return RunState(**json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, TypeError) as e:
        raise ClusterError(f"unreadable state file {path}: {e}") from None


def server_running(config: ClusterConfig) -> bool:
    state = read_state(config)
    return state is not None and _is_running(state.server_pid, state.server_exe)


def _log_tail(path: Path, lines: int = 15) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


def start(config: ClusterConfig, on_progress=lambda message: None) -> RunState:
    """Start keep-alives and llama-server, then block until the model is loaded.

    Raises ClusterError, leaving nothing running, if a precondition fails, the server
    exits, or loading exceeds `load_timeout_s`.
    """
    if server_running(config):
        raise ClusterError("llama-server is already running; run `t4cluster down` first")
    if server_state(config.base_url) != "down":
        raise ClusterError(f"something else is already listening on {config.base_url}")
    for path in (config.llama_server, config.model_path):
        if not path.is_file():
            raise ClusterError(f"file not found: {path}")
    unreachable = [h for h in check_workers(config) if not h.reachable]
    if unreachable:
        detail = ", ".join(f"{h.worker.name} ({h.worker.endpoint}: {h.error})" for h in unreachable)
        raise ClusterError(f"workers not reachable: {detail}")

    # Clean up any leftover keep-alives from a previous server that crashed without `down`.
    if read_state(config) is not None:
        stop(config)

    config.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.run_dir / f"llama-server-{time.strftime('%Y%m%d-%H%M%S')}.log"
    keepalives: list[subprocess.Popen] = []
    server: subprocess.Popen | None = None
    state_written = False
    try:
        for w in config.workers:
            keepalives.append(_spawn(_keepalive_command(w.host), subprocess.DEVNULL, subprocess.DEVNULL))
        with log_path.open("wb") as log:
            server = _spawn(build_server_command(config), log, subprocess.STDOUT)
        state = RunState(server.pid, config.llama_server.name, [p.pid for p in keepalives],
                         str(log_path), time.time())
        (config.run_dir / STATE_FILE).write_text(json.dumps(asdict(state), indent=2), encoding="utf-8")
        state_written = True

        deadline = time.monotonic() + config.load_timeout_s
        started = time.monotonic()
        while True:
            if server.poll() is not None:
                raise ClusterError(
                    f"llama-server exited with code {server.returncode} while loading.\n"
                    f"Last log lines ({log_path}):\n{_log_tail(log_path)}")
            status = server_state(config.base_url)
            if status == "ready":
                return state
            if status.startswith("error"):
                raise ClusterError(f"llama-server health check failed: {status}")
            if time.monotonic() > deadline:
                raise ClusterError(
                    f"model did not finish loading within {config.load_timeout_s} s.\n"
                    f"Last log lines ({log_path}):\n{_log_tail(log_path)}")
            on_progress(f"loading model... {int(time.monotonic() - started)} s")
            time.sleep(10)
    except BaseException:
        if state_written:
            stop(config)
        else:
            if server is not None:
                _kill(server.pid, config.llama_server.name)
            for p in keepalives:
                _kill(p.pid, "ping")
        raise


def stop(config: ClusterConfig) -> bool:
    """Stop llama-server and the keep-alives started by `start`. True if the server was running."""
    state = read_state(config)
    if state is None:
        return False
    was_running = _kill(state.server_pid, state.server_exe)
    for pid in state.keepalive_pids:
        _kill(pid, "ping")
    (config.run_dir / STATE_FILE).unlink(missing_ok=True)
    return was_running
