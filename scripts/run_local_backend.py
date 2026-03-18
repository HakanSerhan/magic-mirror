from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from virtual_tryon_poc.local_backend import create_local_backend_server, load_local_backend_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local inference backend for Virtual Try-On PoC")
    parser.add_argument("--config", type=Path, required=True, help="Path to backend config JSON")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8189)
    args = parser.parse_args()

    config = load_local_backend_config(args.config.resolve())
    server = create_local_backend_server(host=args.host, port=args.port, config=config)
    print(f"backend serving on http://{args.host}:{args.port}")
    print(f"mode={config.mode}")
    print(f"config={args.config.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("shutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
