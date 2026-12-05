"""Run the API (and the agent thread it starts): ``python -m nvda.api``. Listens on API_PORT (default 8000)."""
from __future__ import annotations

import logging
import os

import uvicorn


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per central request is noise; errors stay
    uvicorn.run("nvda.api.app:app", host=os.environ.get("API_HOST", "0.0.0.0"),
                port=int(os.environ.get("API_PORT", "8000")), log_level="info")


if __name__ == "__main__":
    main()
