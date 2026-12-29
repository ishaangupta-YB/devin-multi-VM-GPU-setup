# AGENTS.md — Multi-VM GPU Quick-Start for Devin & AI Agents

This repository is both a **reusable multi-VM GPU toolkit (`t4cluster`)** and a **`skills.sh`-compatible Agent Skill** (`skills/multi-vm-gpu-cluster/SKILL.md`).

When a user opens a session on this repo (or installs the skill), **follow `skills/multi-vm-gpu-cluster/SKILL.md` end-to-end**:

1. **Onboard the user first:** Check `nvidia-smi` (guide blueprint setup if missing) and `TAILSCALE_AUTHKEY` (guide Reusable + Ephemeral key creation and `request_secret` if missing).
2. **Configure & plan on the head VM:** Copy `cluster.example.toml` → `cluster.toml` (gitignored), `pip install -e .`, run `tools\worker-setup.ps1 -Name t4-head`, download the GGUF shards, and run `t4cluster plan --commands`.
3. **Spawn worker sessions automatically:** One child GPU session per worker (`devices={"gpus": [{"type": "T4"}]}`), each running its `worker-setup.ps1` command and then keeping `tools\watchdog.ps1` running in the foreground.
4. **Verify & serve:** Fill worker Tailscale IPs into `cluster.toml`, run `t4cluster status`, `t4cluster up`, verify with `t4cluster ask`, and open `browser_preview` on port `8080`.
5. **Handle failures & shut down cleanly:** Consult `skills/multi-vm-gpu-cluster/references/troubleshooting.md` for all verified Windows/Tailscale/RPC edge cases. Always run `t4cluster down` and put worker sessions to sleep when done so quota is not wasted.

## Rules

- **Never commit** `cluster.toml`, `.env`, `TAILSCALE_AUTHKEY`, live Tailscale IPs, emails, usernames, or session IDs.
- **Never bind** `ggml-rpc-server` or `llama-server` to `0.0.0.0`.
- **Run tests before committing:** `python -W error -m unittest discover -s tests`
