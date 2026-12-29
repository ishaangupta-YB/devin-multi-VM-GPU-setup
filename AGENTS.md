# AGENTS.md — Multi-VM GPU Quick-Start Guide for Devin

This repository contains a verified, reusable setup for running large GGUF LLMs across multiple Devin Windows NVIDIA T4 (16 GB) VMs via `llama.cpp` RPC over Tailscale. Read this before running any discovery commands—the environment quirks below are already solved in the scripts here.

## Verified Environment Facts (Devin Windows GPU VMs)

- **GPU per session:** 1 × NVIDIA Tesla T4 (15,360 MiB total, ~14.2 GiB free under WDDM). Child sessions do **not** inherit the parent's GPU; request one explicitly per child with `devices={"gpus": [{"type": "T4"}]}`.
- **NVIDIA driver blueprint:**
  ```yaml
  runs-on: windows
  initialize:
    - name: install NVIDIA driver
      uses: github.com/CognitionAI/actions/setup-nvidia-driver@main
  ```
- **Visual C++ runtime (`0xc0000005`):** Stock Windows VMs ship an older `msvcp140.dll` that crashes `llama.cpp`. `tools/worker-setup.ps1` automatically installs VC++ x64 >= 14.40.
- **Tailscale MSI (`exit 1603`):** Windows `iphlpsvc` ships disabled and blocks the Tailscale installer. `tools/worker-setup.ps1` enables and starts `iphlpsvc` before running `msiexec`.
- **Network topology:** Hosted VMs are behind NAT with `MappingVariesByDestIP: true`, so Tailscale uses DERP relays (~18–25 ms RTT, ~2.9 MB/s). Do not assume direct peer-to-peer connectivity, and do not stream full model weights from the head over the relay.
- **Idle tunnel stall:** During multi-worker loading, relayed connections to idle workers stall on the first RPC request. `t4cluster up` automatically runs background `ping -t <worker_ip>` keep-alives for every worker and cleans them up on `t4cluster down`.
- **Idle session suspension:** Child sessions suspend after ~30 minutes of inactivity, killing detached processes. Keep `tools/watchdog.ps1` running in the foreground in each worker session while the cluster is active, and explicitly sleep/stop worker sessions when the user is done.
- **llama.cpp RPC cache format (build `b13368`):** Cached under `%LOCALAPPDATA%\llama.cpp\rpc\<fnv1a64_16hex>` for tensors > 10 MiB. `tools/seed-rpc-cache.ps1` parses GGUF headers and range-reads only the assigned `blk.<N>.*` tensors from Hugging Face URLs without downloading the full GGUF to disk.

## Orchestration Runbook (Head + N Worker Sessions)

1. **Head VM setup:**
   - Copy `cluster.example.toml` to `cluster.toml` (gitignored) and configure `[model]` (`path`, `n_blocks`, `context`, `urls`), `local_share`, and `[[worker]]` entries.
   - Install the wrapper: `pip install -e .`
   - Run `.\tools\worker-setup.ps1 -Name t4-head` (with `TAILSCALE_AUTHKEY` bound in `env`) to verify the T4, install VC++ + `llama.cpp` `b13368` into `bin/`, and join Tailscale.
   - Download the GGUF shard(s) into `models/` on the head VM.
   - Run `t4cluster plan --commands` to get the exact block range and setup command for each worker (includes ±1 block margin for float boundary rounding).

2. **Spawn worker child sessions:**
   - Create one child session per `[[worker]]` with `devices={"gpus": [{"type": "T4"}]}` and this repository preloaded.
   - Give each worker a self-contained prompt:
     1. Bind `TAILSCALE_AUTHKEY` in the shell `env` (never print, log, or write it to disk).
     2. Run its exact `.\tools\worker-setup.ps1 -Name <name> -SeedUrls ... -BlockFrom <lo> -BlockTo <hi>` command.
     3. Report its `WORKER-READY` line (which contains its Tailscale IPv4 address).
     4. Start `.\tools\watchdog.ps1` in the foreground and keep it running until instructed to stop.

3. **Start and verify the cluster (Head VM):**
   - Put each worker's reported Tailscale IPv4 address into `cluster.toml`.
   - Run `t4cluster status` and confirm all workers are reachable on port `50052`.
   - Run `t4cluster up` (waits until `/health` returns `{"status":"ok"}`).
   - Verify with `t4cluster ask "Reply with: ready" --max-tokens 16` before handing over the browser preview (`ports=[8080]`) or chat CLI.

4. **Shutdown (Important — saves quota):**
   - Run `t4cluster down` on the head VM.
   - Put all worker child sessions to sleep (`devin_session_interact(action="sleep", ...)`). Sleeping preserves their pre-filled `%LOCALAPPDATA%\llama.cpp\rpc` caches on disk for fast restarts.

## Security & Repo Hygiene Rules

- **Never commit** `cluster.toml`, `.env`, `TAILSCALE_AUTHKEY`, Tailscale IPs, emails, usernames, or session IDs.
- **Never bind** `ggml-rpc-server` to `0.0.0.0` (must bind to Tailscale IPv4 only) or `llama-server` to `0.0.0.0` (must bind to `127.0.0.1` only).
- **Run tests before committing:** `python -W error -m unittest discover -s tests`

## Future Scope

- Distributed parallel fine-tuning and training (Ubuntu GPU sessions, checkpoint-based weight averaging over object storage, parallel sweeps). Not yet implemented in `t4cluster`.
