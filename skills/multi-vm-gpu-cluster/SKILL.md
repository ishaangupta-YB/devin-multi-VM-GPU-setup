---
name: multi-vm-gpu-cluster
description: Orchestrate and run large GGUF LLMs across multiple 16 GB NVIDIA T4 VMs (Devin sessions or isolated sandboxes) using llama.cpp RPC over Tailscale. Guides users through NVIDIA driver blueprint and Tailscale secret setup, spawns worker sessions, pre-fills tensor caches directly from Hugging Face, launches keep-alive watchdogs, verifies health/VRAM split, exposes chat UI/SDK, and shuts down cleanly.
---

# Multi-VM GPU Cluster (`t4cluster`)

Use this skill whenever a user wants to distribute a large LLM (exceeding a single 16 GB T4's VRAM) across multiple GPU VMs/sessions and interact with it via OpenAI-compatible API, CLI, or web chat.

## 1. Preflight & User Onboarding

Before creating any worker sessions, verify what is missing and guide the user cleanly:

1. **GPU & Driver Check:** Run `nvidia-smi`.
   - If `nvidia-smi` fails or shows no T4, offer to add the NVIDIA driver action to the environment blueprint so this and all future worker sessions boot with drivers ready:
     ```yaml
     runs-on: windows
     initialize:
       - name: install NVIDIA driver
         uses: github.com/CognitionAI/actions/setup-nvidia-driver@main
     ```
2. **Tailscale Auth Key (`TAILSCALE_AUTHKEY`):** Check stored secrets (`list_secrets`).
   - If `TAILSCALE_AUTHKEY` is absent, instruct the user to generate a **Reusable + Ephemeral** auth key in the Tailscale Admin Console (`Settings -> Keys -> Generate auth key`) and request it via `request_secret` (offering: skip / this session only / save for all future sessions).
   - **Never** print, log, commit, or write `TAILSCALE_AUTHKEY` to any file. Always pass it via shell `env` binding.
3. **Model & Cluster Sizing:** Confirm the target GGUF model, total VRAM needed, and worker count with the user (warn that holding N GPU sessions awake consumes quota):
   - Each Windows T4 exposes **15,360 MiB** total (~**14.2 GiB** free under WDDM).
   - Plan ~12–12.5 GiB of model weights per T4 to leave room for KV cache and compute buffers.
   - Example: ~100 GB model (e.g., 123B Q6_K) → **8 T4s** (1 head + 7 workers). ~45 GB model (e.g., 70B Q4_K_M) → **4 T4s** (1 head + 3 workers).
   - **Recommended:** On a brand-new environment, validate with a **2-VM pilot** (1 head + 1 worker) on a small GGUF (e.g., 0.5B–7B) before spawning 6+ workers.

## 2. Head VM Setup

1. Install the wrapper package:
   ```powershell
   Copy-Item cluster.example.toml cluster.toml
   pip install -e .
   ```
2. Bootstrap the head VM (verifies T4, installs VC++ x64 >= 14.40, downloads `llama.cpp` CUDA 12.4 `b13368` into `bin/`, enables `iphlpsvc`, installs & joins Tailscale):
   ```powershell
   .\tools\worker-setup.ps1 -Name t4-head
   ```
   *(Bind `TAILSCALE_AUTHKEY` in the shell environment.)*
3. Edit `cluster.toml` with `[model]` (`path`, `n_blocks`, `context`, `urls`), `local_share`, and one `[[worker]]` per worker VM (placeholder IPs until Step 3).
   - Keep `server.host = "127.0.0.1"` (enforced by `t4cluster` because `llama-server` has no authentication).
4. Download all GGUF shard files into `models/` on the head VM and verify file sizes.
5. Generate the exact layer split and per-worker setup commands:
   ```powershell
   t4cluster plan --commands
   ```

## 3. Spawn & Bootstrap Worker Sessions

For each `[[worker]]` in `cluster.toml`:

1. Spawn an isolated child GPU session (`devices={"gpus": [{"type": "T4"}]}`) with this repository preloaded (child sessions never inherit the parent's GPU).
2. Give each worker a **self-contained prompt** instructing it to:
   - Bind `TAILSCALE_AUTHKEY` in the shell `env` (never print or save it).
   - Run its exact `.\tools\worker-setup.ps1 -Name <name> -SeedUrls ... -BlockFrom <lo> -BlockTo <hi>` command from `t4cluster plan --commands`.
   - Report the `WORKER-READY name=... ip=100.x.y.z ...` output line back to the head session.
   - Start `.\tools\watchdog.ps1` **in the foreground** and keep running until explicitly told to stop (do not settle/idle out, or the session will suspend after ~30 minutes and kill `ggml-rpc-server`).

## 4. Launch, Verify, and Serve

1. Update every `[[worker]].host` in `cluster.toml` with the Tailscale IPv4 reported by each worker.
2. Verify all worker RPC ports (`50052`) and local GPU:
   ```powershell
   t4cluster status
   ```
3. Launch the cluster (automatically starts 1 Hz ICMP keep-alive pings to every worker + `llama-server` and waits for `/health` to return `ok`):
   ```powershell
   t4cluster up
   ```
4. Verify end-to-end inference before claiming success:
   ```powershell
   t4cluster ask "Reply with exactly: cluster online" --max-tokens 16
   ```
5. Expose the built-in web chat UI with `browser_preview(name="Multi-VM LLM Chat", ports=[8080])`, or hand over `t4cluster chat` / `t4cluster.chat.ChatSession`.

## 5. Clean Shutdown (Always Offer When Done)

1. Stop `llama-server` and all keep-alive pings on the head VM:
   ```powershell
   t4cluster down
   ```
2. Put all worker child sessions to **sleep** (`devin_session_interact(action="sleep", ...)`).
   - Sleeping stops quota usage while preserving `%LOCALAPPDATA%\llama.cpp\rpc` tensor caches on disk for fast restarts.

## Edge Cases & Failure Recovery

Consult `references/troubleshooting.md` whenever a step fails (VC++ `0xc0000005`, Tailscale MSI `1603`, DERP relay throughput, idle tunnel stalls during warmup, OOM/context fallback, crashed worker recovery, or training feasibility).
