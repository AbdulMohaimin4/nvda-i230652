"""Run the agent without the HTTP API (development): ``python -m nvda.agent``."""
from __future__ import annotations

import logging
import signal
import sys

from nvda.agent.loop import Agent
from nvda.config import ConfigError, load_settings


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    agent = Agent(settings)
    signal.signal(signal.SIGTERM, lambda *_: agent.stop())
    try:
        agent.run()
        if agent.outbox is not None:  # keep delivering evidence until the cutoff
            while agent.outbox.running:
                agent.outbox._thread.join(1.0)
    except KeyboardInterrupt:
        agent.stop()
    print(agent.status())
    return 1 if agent.config_error else 0


if __name__ == "__main__":
    sys.exit(main())
