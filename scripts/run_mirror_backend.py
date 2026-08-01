"""Launch the Mirror Mode backend (port 8190 by default).

Usage:
    .venv\\Scripts\\python.exe scripts/run_mirror_backend.py \\
        --config examples/mirror_backend.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

# Ensure repo root is on sys.path when running as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from virtual_tryon_poc.mirror.backend import serve  # noqa: E402
from virtual_tryon_poc.mirror.config import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirror Mode backend")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("examples/mirror_backend.json"),
        help="Path to mirror backend config JSON.",
    )
    parser.add_argument("--host", type=str, default=None, help="Override host.")
    parser.add_argument("--port", type=int, default=None, help="Override port.")
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    if args.host or args.port:
        # replace() keeps every other field -- notably pipeline_kind, which an
        # explicit constructor call would silently reset to the sd15 default.
        cfg = replace(cfg, host=args.host or cfg.host, port=args.port or cfg.port)

    print(f"mirror backend serving on http://{cfg.host}:{cfg.port}")
    print(f"  health: GET  http://{cfg.host}:{cfg.port}/health")
    print(f"  stream: WS   ws://{cfg.host}:{cfg.port}/ws")
    serve(cfg)


if __name__ == "__main__":
    main()
