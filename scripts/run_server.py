from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from virtual_tryon_poc.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Virtual Try-On PoC upload server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument("--upload-root", type=Path, default=Path("uploads"))
    parser.add_argument("--default-backend-url", default="http://127.0.0.1:8189")
    parser.add_argument("--mirror-backend-url", default="http://127.0.0.1:8190")
    parser.add_argument("--mirror-ws-url", default="ws://127.0.0.1:8190/ws")
    args = parser.parse_args()

    server = create_server(
        host=args.host,
        port=args.port,
        output_root=args.output_root.resolve(),
        upload_root=args.upload_root.resolve(),
        default_backend_url=args.default_backend_url,
        mirror_backend_url=args.mirror_backend_url,
        mirror_ws_url=args.mirror_ws_url,
    )
    print(f"serving on http://{args.host}:{args.port}")
    print(f"output_root={server.output_root}")
    print(f"upload_root={server.upload_root}")
    print(f"default_backend_url={server.default_backend_url}")
    print(f"mirror_backend_url={server.mirror_backend_url}")
    print(f"mirror_ws_url={server.mirror_ws_url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("shutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
