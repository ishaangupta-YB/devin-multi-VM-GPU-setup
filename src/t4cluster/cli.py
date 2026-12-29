"""Command line: t4cluster plan | status | up | down | ask | chat."""

from __future__ import annotations

import argparse
import sys

from t4cluster import plan as planner
from t4cluster.config import ClusterConfig, ConfigError, load_config
from t4cluster.health import check_workers, local_gpus, server_state
from t4cluster.server import ClusterError, server_running, start, stop


def cmd_plan(config: ClusterConfig, args: argparse.Namespace) -> int:
    print(f"{'device':<10}{'blocks':<12}{'count':<7}output layer")
    for a in planner.plan(config):
        blocks = f"{a.first_block}-{a.last_block}"
        print(f"{a.device:<10}{blocks:<12}{a.n_blocks:<7}{'yes' if a.holds_output_layer else ''}")
    if args.commands:
        print("\nRun in each worker VM (PowerShell, from the cluster folder), then tools\\watchdog.ps1:")
        for command in planner.worker_setup_commands(config):
            print(command)
    return 0


def cmd_status(config: ClusterConfig, args: argparse.Namespace) -> int:
    healthy = True
    for h in check_workers(config):
        detail = f"ok  {h.connect_ms:.0f} ms" if h.reachable else f"UNREACHABLE  {h.error}"
        print(f"worker {h.worker.name:<8} {h.worker.endpoint:<22} {detail}")
        healthy &= h.reachable
    for gpu in local_gpus():
        util = f"{gpu.utilization_pct}% busy" if gpu.utilization_pct is not None else "utilization N/A"
        print(f"local GPU {gpu.name}: {gpu.used_mib}/{gpu.total_mib} MiB, {util}")
    state = server_state(config.base_url)
    managed = "started by t4cluster" if server_running(config) else "not started by t4cluster"
    print(f"server {config.base_url}: {state} ({managed})")
    return 0 if healthy and state == "ready" else 1


def cmd_up(config: ClusterConfig, args: argparse.Namespace) -> int:
    state = start(config, on_progress=lambda m: print(m, flush=True))
    print(f"ready: {config.base_url} (pid {state.server_pid}, log {state.log_path})")
    return 0


def cmd_down(config: ClusterConfig, args: argparse.Namespace) -> int:
    print("stopped" if stop(config) else "llama-server was not running")
    return 0


def _session(config: ClusterConfig, args: argparse.Namespace):
    from t4cluster.chat import ChatSession  # imported late so other commands work without openai

    if server_state(config.base_url) != "ready":
        raise ClusterError(f"server at {config.base_url} is not ready; run `t4cluster status`")
    return ChatSession(config.base_url, system_prompt=args.system, max_tokens=args.max_tokens,
                       temperature=args.temperature)


def _stream(session, text: str) -> None:
    for piece in session.send(text):
        print(piece, end="", flush=True)
    print()


def cmd_ask(config: ClusterConfig, args: argparse.Namespace) -> int:
    _stream(_session(config, args), args.prompt)
    return 0


def cmd_chat(config: ClusterConfig, args: argparse.Namespace) -> int:
    session = _session(config, args)
    print("Type a message and press Enter. Ctrl+C stops a reply; an empty line or /exit quits.")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if text in ("", "/exit"):
            return 0
        try:
            _stream(session, text)
        except KeyboardInterrupt:
            print("\n[reply stopped; it was not added to the history]")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="t4cluster", description=__doc__)
    parser.add_argument("-c", "--config", default="cluster.toml", help="cluster file (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="show which transformer blocks each GPU holds")
    p.add_argument("--commands", action="store_true", help="also print the setup command for each worker")
    p.set_defaults(func=cmd_plan)
    sub.add_parser("status", help="check workers, local GPU and the server").set_defaults(func=cmd_status)
    sub.add_parser("up", help="start llama-server and wait until the model is loaded").set_defaults(func=cmd_up)
    sub.add_parser("down", help="stop llama-server and the keep-alives").set_defaults(func=cmd_down)

    for name, func, text in (("ask", cmd_ask, "send one prompt"), ("chat", cmd_chat, "interactive chat")):
        p = sub.add_parser(name, help=text)
        if name == "ask":
            p.add_argument("prompt")
        p.add_argument("--system", help="system prompt")
        p.add_argument("--max-tokens", type=int, default=256)
        p.add_argument("--temperature", type=float, default=0.7)
        p.set_defaults(func=func)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(load_config(args.config), args)
    except (ConfigError, ClusterError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # OpenAI SDK connection/API errors: report without a traceback
        if type(e).__module__.startswith(("openai", "httpx")):
            print(f"error: request to the server failed: {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
