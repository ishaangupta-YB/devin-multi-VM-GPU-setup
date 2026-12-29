"""Health checks for workers, the llama-server API and the local GPU."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from t4cluster.config import ClusterConfig, Worker


@dataclass(frozen=True)
class WorkerHealth:
    worker: Worker
    reachable: bool
    connect_ms: float | None
    error: str | None = None


@dataclass(frozen=True)
class GpuStatus:
    name: str
    used_mib: int
    total_mib: int
    utilization_pct: int


def check_worker(worker: Worker, timeout_s: float = 5.0) -> WorkerHealth:
    """TCP-connect to the worker's RPC port. The connection is closed without sending anything."""
    start = time.perf_counter()
    try:
        with socket.create_connection((worker.host, worker.port), timeout=timeout_s):
            return WorkerHealth(worker, True, (time.perf_counter() - start) * 1000)
    except OSError as e:
        return WorkerHealth(worker, False, None, str(e))


def check_workers(config: ClusterConfig, timeout_s: float = 5.0) -> list[WorkerHealth]:
    with ThreadPoolExecutor(max_workers=len(config.workers)) as pool:
        return list(pool.map(lambda w: check_worker(w, timeout_s), config.workers))


def server_state(base_url: str, timeout_s: float = 5.0) -> str:
    """`ready`, `loading` (model still loading), `down` (nothing listening) or `error: ...`."""
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=timeout_s) as resp:
            body = json.loads(resp.read() or b"{}")
            return "ready" if body.get("status") == "ok" else f"error: {body}"
    except urllib.error.HTTPError as e:
        return "loading" if e.code == 503 else f"error: HTTP {e.code}"
    except json.JSONDecodeError:
        return "error: /health did not return JSON"
    except (urllib.error.URLError, TimeoutError, OSError):
        return "down"


def local_gpus() -> list[GpuStatus]:
    """GPUs on this machine from nvidia-smi; empty if nvidia-smi is missing or fails."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        name, used, total, util = (part.strip() for part in line.split(","))
        gpus.append(GpuStatus(name, int(used), int(total), int(util)))
    return gpus
