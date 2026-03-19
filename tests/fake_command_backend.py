from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fake command backend for integration tests")
    parser.add_argument("--output", required=True)
    parser.add_argument("--angle", required=True)
    parser.add_argument("--yaw", required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--frame-index", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", required=True)
    parser.add_argument("--subject-image", required=True)
    parser.add_argument("--subject-front", required=True)
    parser.add_argument("--subject-left", required=True)
    parser.add_argument("--subject-back", required=True)
    parser.add_argument("--subject-right", required=True)
    parser.add_argument("--garment-front", required=True)
    parser.add_argument("--garment-back", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--layer", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--garment-id", required=True)
    parser.add_argument("--subject-id", required=True)
    parser.add_argument("--palette-hex", required=True)
    parser.add_argument("--accent-hex", required=True)
    parser.add_argument("--neutral-hex", required=True)
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        (
            '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">'
            f'<text x="2" y="16">{args.angle}:{args.yaw}</text>'
            "</svg>"
        ),
        encoding="utf-8",
    )

    metadata_path = Path(f"{output_path}.json")
    metadata_path.write_text(json.dumps(vars(args), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
