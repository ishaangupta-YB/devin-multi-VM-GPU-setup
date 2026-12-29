# Troubleshooting, Edge Cases & Future Scope

Verified failure modes and fixes observed on hosted Windows NVIDIA T4 GPU VMs.

## Known Environment & Runtime Failures

| Symptom | Root Cause | Fix / Handling |
|---|---|---|
| `nvidia-smi` missing or no T4 | Driver not in VM image | Add `github.com/CognitionAI/actions/setup-nvidia-driver@main` to blueprint `initialize`. Child sessions must also pass `devices={"gpus": [{"type": "T4"}]}`. |
| `llama-server.exe` crashes with `0xc0000005` | Stock Windows image ships old `msvcp140.dll` | `tools/worker-setup.ps1` automatically installs VC++ x64 redistributable >= 14.40. |
| Tailscale MSI fails with exit `1603` | Windows `iphlpsvc` service ships disabled | `tools/worker-setup.ps1` runs `Set-Service iphlpsvc -StartupType Manual; Start-Service iphlpsvc` before `msiexec`. |
| Tailscale MSI fails with exit `1620` | Truncated/corrupt MSI download | `worker-setup.ps1` uses `curl.exe --fail --retry 5 -C -` and verifies Authenticode signature (`Tailscale Inc`). |
| Model load takes hours | Hosted VMs have `MappingVariesByDestIP: true` → Tailscale uses DERP relays (~2.9 MB/s) | Never stream full weights over the relay. Pre-fill each worker's `%LOCALAPPDATA%\llama.cpp\rpc` cache directly from Hugging Face via `tools/seed-rpc-cache.ps1` (HTTP Range requests, ~1 Gbit/s). |
| Server hangs in warmup (`503 Loading model`, 0% GPU, 0 bytes/s) | Relayed tunnels to workers sitting idle while other workers load stall on first RPC call | `t4cluster up` automatically spawns a 1 Hz `ping` keep-alive per worker and cleans them up on `t4cluster down`. |
| Worker disappears after ~30 minutes | Idle child session suspended by platform | Run `tools/watchdog.ps1` in the **foreground** in each worker session; it also auto-restarts `ggml-rpc-server` if it exits or if the Tailscale IP changes. |
| `seed-rpc-cache.ps1` wrote 0 tensors | Wrong `-BlockFrom`/`-BlockTo` range or comma-joined URL string | `worker-setup.ps1` splits comma-separated URLs/sizes and throws a hard error if `tensors == 0` or `seed-rpc-cache.ps1` exits nonzero. |
| Local or worker OOM during load | Model + KV cache exceeds ~14.2 GiB free per T4 | Lower `model.context` (e.g. `4096` → `2048`), rebalance `local_share` / `worker.share`, add a worker, or step down one quantization level (e.g. `Q6_K` → `Q5_K_M`). |
| `t4cluster up` fails with stale state | Previous `llama-server` crashed without `t4cluster down` | `t4cluster up` automatically cleans up leftover keep-alive `ping` processes from stale `run/state.json` before starting a new server. |

## Security Invariants (Never Relax)

1. **`ggml-rpc-server` has no auth:** `tools/watchdog.ps1` binds strictly to the worker's Tailscale IPv4 (`100.x.y.z`), never `0.0.0.0`.
2. **`llama-server` has no auth:** `t4cluster` enforces loopback-only `server.host` (`127.0.0.1`, `::1`, `localhost`).
3. **Secrets & live IPs:** `TAILSCALE_AUTHKEY` is passed only via environment variables and redacted on error; `cluster.toml` is gitignored so live Tailscale IPs are never committed.

## Future Scope: Distributed Fine-Tuning & Training

Multi-VM gradient-sync training (DDP/FSDP) is **not** practical over Tailscale DERP relays (~2.9 MB/s makes per-step AllReduce take minutes). Planned future modes for this repo:

- **Parallel independent jobs (1 GPU per VM):** Hyperparameter sweeps, multi-seed runs, cross-validation folds, and dataset preprocessing/evaluation across Ubuntu T4 sessions.
- **Single-T4 memory-efficient training:** Mixed precision + gradient accumulation + frozen BatchNorm for vision/detection models (e.g., RT-DETR / D-FINE) that fit in 16 GB with smaller micro-batches, checkpointing frequently to external object storage.
- **Experimental periodic weight averaging:** Asynchronous local-SGD / checkpoint averaging via high-bandwidth external storage (~1 Gbit/s) instead of per-step tunnel sync.
