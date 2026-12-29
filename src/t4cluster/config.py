"""Cluster definition, loaded from a TOML file."""

from __future__ import annotations

import ipaddress
import tomllib
from dataclasses import dataclass
from pathlib import Path

RPC_PORT = 50052


class ConfigError(ValueError):
    """The cluster file is missing a value or holds an invalid one."""


@dataclass(frozen=True)
class Worker:
    name: str
    host: str
    share: int
    port: int = RPC_PORT

    @property
    def endpoint(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class ClusterConfig:
    llama_server: Path
    run_dir: Path
    model_path: Path
    model_urls: tuple[str, ...]
    n_blocks: int
    context: int
    host: str
    port: int
    load_timeout_s: int
    local_share: int
    workers: tuple[Worker, ...]

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def shares(self) -> tuple[int, ...]:
        """Layer split in llama.cpp device order: RPC workers first, then the local GPU."""
        return (*(w.share for w in self.workers), self.local_share)


def _require(table: dict, key: str, kind: type, where: str):
    if key not in table:
        raise ConfigError(f"missing `{key}` in [{where}]")
    value = table[key]
    if isinstance(value, bool) or not isinstance(value, kind):
        raise ConfigError(f"`{key}` in [{where}] must be {kind.__name__}, got {value!r}")
    return value


def _positive(value: int, key: str, where: str) -> int:
    if value <= 0:
        raise ConfigError(f"`{key}` in [{where}] must be greater than 0, got {value}")
    return value


def _port(value: int, where: str) -> int:
    if not 1 <= value <= 65535:
        raise ConfigError(f"`port` in [{where}] must be 1..65535, got {value}")
    return value


def parse_config(data: dict, base_dir: Path) -> ClusterConfig:
    """Validate a parsed cluster file. Relative paths are resolved against `base_dir`."""
    for section in ("paths", "model", "server"):
        if not isinstance(data.get(section), dict):
            raise ConfigError(f"missing [{section}] section")
    paths, model, server = data["paths"], data["model"], data["server"]

    raw_workers = data.get("worker", [])
    if not isinstance(raw_workers, list) or not raw_workers:
        raise ConfigError("at least one [[worker]] is required")
    workers = []
    for i, raw in enumerate(raw_workers):
        where = f"worker #{i + 1}"
        host = _require(raw, "host", str, where)
        try:
            ipaddress.ip_address(host)
        except ValueError:
            raise ConfigError(f"`host` in [{where}] must be an IP address, got {host!r}") from None
        workers.append(
            Worker(
                name=_require(raw, "name", str, where),
                host=host,
                share=_positive(_require(raw, "share", int, where), "share", where),
                port=_port(raw.get("port", RPC_PORT), where),
            )
        )
    for attr in ("name", "endpoint"):
        seen = [getattr(w, attr) for w in workers]
        dupes = sorted({v for v in seen if seen.count(v) > 1})
        if dupes:
            raise ConfigError(f"duplicate worker {attr}: {', '.join(dupes)}")

    urls = model.get("urls", [])
    if not isinstance(urls, list) or not all(isinstance(u, str) and u.startswith("https://") for u in urls):
        raise ConfigError("`urls` in [model] must be a list of https:// URLs")

    return ClusterConfig(
        llama_server=(base_dir / _require(paths, "llama_server", str, "paths")).resolve(),
        run_dir=(base_dir / _require(paths, "run_dir", str, "paths")).resolve(),
        model_path=(base_dir / _require(model, "path", str, "model")).resolve(),
        model_urls=tuple(urls),
        n_blocks=_positive(_require(model, "n_blocks", int, "model"), "n_blocks", "model"),
        context=_positive(_require(model, "context", int, "model"), "context", "model"),
        host=_require(server, "host", str, "server"),
        port=_port(_require(server, "port", int, "server"), "server"),
        load_timeout_s=_positive(_require(server, "load_timeout_s", int, "server"), "load_timeout_s", "server"),
        local_share=_positive(_require(server, "local_share", int, "server"), "local_share", "server"),
        workers=tuple(workers),
    )


def load_config(path: str | Path) -> ClusterConfig:
    path = Path(path).resolve()
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"cluster file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None
    return parse_config(data, path.parent)
