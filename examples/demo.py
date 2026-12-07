"""Offline end-to-end demo of proactive-agent-loop (<1s, zero API keys)."""

from __future__ import annotations

from proactive_agent_loop.cli import run_demo


def main() -> int:
    print(run_demo())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
