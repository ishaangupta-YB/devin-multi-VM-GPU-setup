"""Which transformer blocks each device holds, mirroring llama.cpp's --tensor-split."""

from __future__ import annotations

from dataclasses import dataclass

from t4cluster.config import ClusterConfig


@dataclass(frozen=True)
class Assignment:
    device: str
    first_block: int
    last_block: int
    holds_output_layer: bool

    @property
    def n_blocks(self) -> int:
        return self.last_block - self.first_block + 1


def _ps_quote(value: str) -> str:
    """Single-quote a string safely for PowerShell."""
    return "'" + value.replace("'", "''") + "'"


def assign_layers(shares: tuple[int, ...], n_blocks: int) -> list[int]:
    """Device index for each of the n_blocks + 1 offloaded layers (the last is the output layer).

    llama.cpp places layer i on the first device whose cumulative share fraction exceeds
    i / (n_blocks + 1). Integer arithmetic here avoids its float rounding at exact boundaries.
    """
    total = sum(shares)
    n_layers = n_blocks + 1
    cumulative, running = [], 0
    for share in shares:
        running += share
        cumulative.append(running)
    out = []
    for layer in range(n_layers):
        device = next(d for d, c in enumerate(cumulative) if layer * total < c * n_layers)
        out.append(device)
    return out


def plan(config: ClusterConfig) -> list[Assignment]:
    """Block range per device, workers first and the local GPU last."""
    names = [*(w.name for w in config.workers), "local"]
    layers = assign_layers(config.shares, config.n_blocks)
    result = []
    for d, name in enumerate(names):
        blocks = [i for i, dev in enumerate(layers[: config.n_blocks]) if dev == d]
        if not blocks:
            raise ValueError(f"device {name} gets no transformer blocks; increase its share")
        result.append(Assignment(name, blocks[0], blocks[-1], layers[-1] == d))
    return result


def worker_setup_commands(config: ClusterConfig, margin: int = 1) -> list[str]:
    """PowerShell command per worker that pre-fills its tensor cache with only its own blocks.

    `margin` extra blocks are seeded on each side because llama.cpp's float rounding can
    move a boundary layer to the neighbouring device.
    """
    if not config.model_urls:
        raise ValueError("`urls` in [model] is empty; it is needed to seed worker caches")
    urls = ",".join(_ps_quote(u) for u in config.model_urls)
    commands = []
    for a in plan(config)[:-1]:
        lo = max(0, a.first_block - margin)
        hi = min(config.n_blocks - 1, a.last_block + margin)
        commands.append(
            f".\\tools\\worker-setup.ps1 -Name {_ps_quote(a.device)} -SeedUrls {urls} -BlockFrom {lo} -BlockTo {hi}"
        )
    return commands
