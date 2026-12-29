# devin-multi-VM-GPU-setup (`t4cluster`)

Reusable, forkable toolkit **and `skills.sh` Agent Skill** for distributing large GGUF LLMs across multiple 16 GB NVIDIA T4 VMs (such as parallel Devin Windows GPU sessions or isolated sandboxes) using `llama.cpp` RPC over Tailscale.

One VM acts as the **head** (runs `llama-server`, holds the GGUF shards, serves an OpenAI-compatible API and web UI). Every other VM acts as a **worker** (runs `ggml-rpc-server` bound only to its Tailscale IP, with a pre-filled local tensor cache and a foreground keep-alive watchdog).

## Install as an Agent Skill (`skills.sh`)

```bash
npx skills add <owner>/devin-multi-VM-GPU-setup
```

Or fork/clone this repository into a Devin session—`AGENTS.md` and `skills/multi-vm-gpu-cluster/SKILL.md` guide the agent through onboarding (NVIDIA driver blueprint, Tailscale auth key), spawning worker sessions, pre-filling caches, launching, verifying, and shutting down cleanly.

## Repository Structure

```text
├── AGENTS.md                                      # Entry instructions for Devin / coding agents
├── README.md                                      # Human quick-start & architecture overview
├── pyproject.toml                                 # Python package definition (`t4cluster`)
├── cluster.example.toml                           # Generic config template (copy → cluster.toml)
├── skills/
│   └── multi-vm-gpu-cluster/
│       ├── SKILL.md                               # skills.sh Agent Skill (end-to-end runbook)
│       └── references/
│           └── troubleshooting.md                 # Verified edge cases, recovery & training roadmap
├── src/t4cluster/                                 # Head-VM Python CLI & OpenAI SDK chat wrapper
│   ├── config.py                                  # Strict TOML schema & loopback/hostname validation
│   ├── plan.py                                    # Layer split calculator & safe PowerShell generator
│   ├── health.py                                  # Parallel RPC port, /health, and nvidia-smi checks
│   ├── server.py                                  # llama-server + 1 Hz keep-alive lifecycle manager
│   ├── chat.py                                    # Streaming OpenAI SDK ChatSession
│   └── cli.py                                     # `t4cluster plan|status|up|down|ask|chat`
├── tools/                                         # Windows PowerShell worker/head scripts
│   ├── worker-setup.ps1                           # Idempotent setup: GPU, VC++, llama.cpp, Tailscale, cache
│   ├── seed-rpc-cache.ps1                         # HTTP Range FNV-1a 64-bit GGUF tensor cache seeder
│   └── watchdog.ps1                               # Foreground keep-alive + auto-restart RPC watchdog
└── tests/
    └── test_t4cluster.py                          # Unit tests (`python -W error -m unittest`)
```

## Measured Baseline

Tested with **Mistral Large Instruct 2411 Q6_K** (~100.6 GB, 88 transformer blocks + output layer) across **8 × NVIDIA T4 (16 GB)** VMs over Tailscale DERP relays:

- **VRAM split:** 89/89 layers offloaded to GPUs (~12.2 GB on head, ~11.9 GB on each of the 7 workers)
- **Model load time:** ~16 minutes with pre-filled worker tensor caches
- **Throughput:** ~0.39 tokens/sec generation, ~1.1 tokens/sec prompt processing (relay-bound across 7 hops)

> **Note:** On relayed networks (~2.9 MB/s, ~18–25 ms RTT per hop), multi-VM RPC is meant for running models that do not fit on a single GPU. For faster interactive latency on smaller models, single-VM offload or a larger single GPU will outperform relayed RPC.

## Quick Start (Manual)

### Prerequisites

1. **NVIDIA Driver** on head and worker VMs (`nvidia-smi` shows Tesla T4). On Devin, add to your blueprint:
   ```yaml
   runs-on: windows
   initialize:
     - name: install NVIDIA driver
       uses: github.com/CognitionAI/actions/setup-nvidia-driver@main
   ```
2. **Tailscale Auth Key:** Create a **Reusable + Ephemeral** auth key in the Tailscale Admin Console and expose it as `TAILSCALE_AUTHKEY` in each VM's environment.
3. **Python 3.11+** on the head VM.

### 1. Head VM

```powershell
Copy-Item cluster.example.toml cluster.toml
pip install -e .
.\tools\worker-setup.ps1 -Name t4-head
```

Edit `cluster.toml` with your model path, Hugging Face shard URLs, block count, shares, and worker names, download the GGUF shards into `models/`, and print the worker setup commands:

```powershell
t4cluster plan --commands
```

### 2. Each Worker VM

With `TAILSCALE_AUTHKEY` set in the shell environment, run the worker's setup command from `t4cluster plan --commands`, record its printed Tailscale IPv4 address, and start the foreground watchdog:

```powershell
.\tools\worker-setup.ps1 -Name 't4-w1' -SeedUrls '<shard1>','<shard2>' -BlockFrom 0 -BlockTo 11
.\tools\watchdog.ps1
```

### 3. Launch & Chat (Head VM)

Put the workers' Tailscale IPs into `cluster.toml` (gitignored), then:

```powershell
t4cluster status            # verify worker RPC ports, local GPU, and server state
t4cluster up                # start keep-alive pings + llama-server and wait until ready
t4cluster ask "Hello"       # send one prompt (streamed)
t4cluster chat              # interactive multi-turn chat
t4cluster down              # stop llama-server and keep-alive pings
```

Python SDK usage:

```python
from t4cluster import load_config
from t4cluster.chat import ChatSession

chat = ChatSession(load_config("cluster.toml").base_url)
for chunk in chat.send("Explain distributed RPC inference in one sentence."):
    print(chunk, end="", flush=True)
```

## Running Tests

```powershell
python -W error -m unittest discover -s tests -v
```

## Future Scope

- Distributed parallel fine-tuning and training across multiple GPU VMs/sandboxes (parallel sweeps on Ubuntu GPU sessions, single-T4 mixed-precision + gradient-accumulation templates, and experimental checkpoint-based weight averaging). See `skills/multi-vm-gpu-cluster/references/troubleshooting.md`.
