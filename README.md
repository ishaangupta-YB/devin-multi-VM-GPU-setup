# devin-multi-VM-GPU-setup (`t4cluster`)

Reusable toolkit for distributing a large GGUF LLM across multiple 16 GB NVIDIA T4 VMs (such as parallel Devin Windows GPU sessions or isolated sandboxes) using `llama.cpp` RPC over Tailscale.

One VM acts as the **head** (runs `llama-server`, holds the GGUF model, serves an OpenAI-compatible API and web UI). Every other VM acts as a **worker** (runs `ggml-rpc-server` bound to its Tailscale IP with a pre-filled local tensor cache and a foreground keep-alive watchdog).

## Measured Baseline

Tested with **Mistral Large Instruct 2411 Q6_K** (~100.6 GB, 88 transformer blocks + output layer) across **8 × NVIDIA T4 (16 GB)** VMs over Tailscale DERP relays:

- **VRAM split:** 89/89 layers offloaded to GPUs (~12.2 GB on head, ~11.9 GB on each of the 7 workers)
- **Model load time:** ~16 minutes with pre-filled worker tensor caches
- **Throughput:** ~0.39 tokens/sec generation, ~1.1 tokens/sec prompt processing (relay-bound across 7 hops)

> **Note:** On relayed networks (~2.9 MB/s, ~18–25 ms RTT per hop), multi-VM RPC is intended for experimenting with models that exceed single-GPU VRAM. For faster interactive inference on models that fit in a single VM's VRAM + RAM, single-node hybrid offload or a larger single GPU will outperform relayed RPC.

## Repository Layout

| Path | Purpose |
|---|---|
| `cluster.example.toml` | Example cluster config (copy to `cluster.toml`, which is gitignored) |
| `src/t4cluster/` | Python package and `t4cluster` CLI for the head VM |
| `tools/worker-setup.ps1` | Idempotent Windows worker bootstrap: GPU check, VC++ runtime, `llama.cpp`, Tailscale, selective cache pre-fill |
| `tools/seed-rpc-cache.ps1` | Pre-fills `llama.cpp`'s FNV-1a 64-bit RPC tensor cache directly from Hugging Face via HTTP Range requests |
| `tools/watchdog.ps1` | Foreground worker watchdog: keeps Tailscale up, restarts `ggml-rpc-server` bound only to Tailscale IP, prevents idle sleep |
| `tests/` | Unit tests (`python -m unittest discover -s tests`) |
| `AGENTS.md` | Quick-start runbook and environment gotchas for AI agents / Devin sessions |

## Prerequisites

1. **GPU Driver:** NVIDIA driver installed on head and worker VMs (`nvidia-smi` shows Tesla T4). On Devin, add this to your environment blueprint:
   ```yaml
   runs-on: windows
   initialize:
     - name: install NVIDIA driver
       uses: github.com/CognitionAI/actions/setup-nvidia-driver@main
   ```
2. **Tailscale Auth Key:** Create a **Reusable + Ephemeral** auth key in the Tailscale Admin Console and expose it as `TAILSCALE_AUTHKEY` in each VM's environment (never commit or log it).
3. **Python 3.11+** on the head VM.

## Quick Start

### 1. Configure the Cluster (Head VM)

```powershell
Copy-Item cluster.example.toml cluster.toml
pip install -e .
```

Edit `cluster.toml` with your model path, Hugging Face shard URLs, block count, layer shares, and worker names. (You can fill in each worker's real Tailscale IP after Step 2.)

Preview the layer assignment and generate the exact per-worker setup commands:

```powershell
t4cluster plan --commands
```

### 2. Bootstrap Each Worker VM

On each worker VM (with `TAILSCALE_AUTHKEY` set in the shell environment), run the setup command printed by `t4cluster plan --commands` for that worker, then start the foreground watchdog:

```powershell
.\tools\worker-setup.ps1 -Name t4-w1 -SeedUrls '<shard1>','<shard2>' -BlockFrom 0 -BlockTo 11
.\tools\watchdog.ps1
```

Record the `Tailscale IP` printed by `worker-setup.ps1` and put it into `cluster.toml` on the head VM.

> **Head VM prerequisites:** The head VM also needs the VC++ x64 runtime (>= 14.40), `llama.cpp` CUDA 12.4 binaries (`bin/llama-server.exe`), Tailscale joined to the same tailnet, and the GGUF shards downloaded to the path in `cluster.toml`. You can run `.\tools\worker-setup.ps1 -Name t4-head` (without `-SeedUrls` / `-ModelUrls`) to install VC++, `llama.cpp`, and Tailscale automatically.

### 3. Launch and Chat (Head VM)

```powershell
t4cluster status            # verify all worker RPC ports, local GPU, and server state
t4cluster up                # start keep-alive pings + llama-server and wait until ready
t4cluster ask "Hello"       # send one prompt (streamed)
t4cluster chat              # interactive multi-turn chat
t4cluster down              # stop llama-server and keep-alive pings
```

When running, `llama-server` exposes:
- OpenAI-compatible API: `http://127.0.0.1:8080/v1`
- Built-in web chat UI: `http://127.0.0.1:8080`

Python SDK usage:

```python
from t4cluster import load_config
from t4cluster.chat import ChatSession

chat = ChatSession(load_config("cluster.toml").base_url)
for chunk in chat.send("Explain distributed RPC inference in one sentence."):
    print(chunk, end="", flush=True)
```

## Security & Operational Gotchas

- **No authentication on RPC or API:** `ggml-rpc-server` and `llama-server` have no built-in auth. Workers bind strictly to their Tailscale IPv4 address (`100.x.y.z`), and `llama-server` binds strictly to `127.0.0.1`. Do not bind either to `0.0.0.0`.
- **Keep `cluster.toml` local:** `cluster.toml` is gitignored so your live Tailscale IPs are never committed.
- **Idle relayed tunnels stall:** `t4cluster up` spawns a 1 Hz ICMP ping to every worker. Without steady traffic, relayed tunnels to workers sitting idle during model load stall on the first RPC call.
- **Always pre-fill worker caches:** Tailscale DERP relays run at ~2.9 MB/s; streaming 80+ GB of weights from the head takes hours. `seed-rpc-cache.ps1` range-reads only each worker's assigned blocks directly from Hugging Face (~1 Gbit/s).
- **Inactivity suspension:** Managed VM sessions sleep when idle, killing detached RPC servers. Keep `tools\watchdog.ps1` running in the foreground on each worker, and shut down/sleep worker sessions when finished to avoid quota burn.
- **Changing the split:** Any change to `share`, worker order, or model changes block assignments—re-run `t4cluster plan --commands` and re-seed affected workers.

## Running Tests

```powershell
python -m unittest discover -s tests
```

## Future Scope

- Distributed parallel fine-tuning and training across multiple GPU VMs/sandboxes (checkpoint-based periodic averaging, parallel hyperparameter sweeps, and Linux/Ubuntu training support).
