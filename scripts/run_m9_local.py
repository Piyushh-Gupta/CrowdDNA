"""Launch the loopback-only M9 workstation service on the maintained API stack."""

from __future__ import annotations

import argparse
import asyncio
from importlib.metadata import version
import os
from pathlib import Path
import sys

from packaging.version import Version
import uvicorn


def main() -> None:
    """Run a single server process with bounded WebSocket and shutdown settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    minimum = {"fastapi": "0.165.2", "starlette": "1.10.0"}
    if any(Version(version(package)) < Version(required) for package, required in minimum.items()):
        parser.error("Install the maintained API dependencies from requirements-m9-api.txt.")
    simulation_site = os.environ.get("CROWDDNA_SIMULATION_SITE")
    if simulation_site:
        site_path = Path(simulation_site).expanduser().resolve()
        if not (site_path / "pysocialforce" / "__init__.py").is_file():
            parser.error("CROWDDNA_SIMULATION_SITE must identify a site-packages directory containing PySocialForce.")
        # Preserve the maintained API and inference dependency precedence.
        sys.path.append(str(site_path))
    os.environ.setdefault("CROWDDNA_SERVE_STATIC", "1")
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    config = uvicorn.Config(
        "crowdflow_dna.api.app:app", host="127.0.0.1", port=args.port, loop="none",
        proxy_headers=False, access_log=False, ws_max_size=65536,
        ws_max_queue=4, limit_concurrency=32, timeout_graceful_shutdown=10,
    )
    asyncio.run(uvicorn.Server(config).serve())


if __name__ == "__main__":
    main()
