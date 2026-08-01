"""Download Wan 2.2 TI2V-5B (diffusers format) into weights/wan.

TI2V-5B is the variant Wan ships for consumer cards -- it is the only Wan 2.2
model that fits a 12 GB GPU without aggressive quantisation. The repo bundles a
umT5-XXL text encoder, which is large and will be kept on CPU at inference time.
"""
from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
DEST = Path(__file__).resolve().parents[1] / "weights" / "wan" / "Wan2.2-TI2V-5B"


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"downloading {REPO}\n  -> {DEST}")
    try:
        path = snapshot_download(
            repo_id=REPO,
            local_dir=str(DEST),
            # .pth mirrors of the same weights would double the download.
            ignore_patterns=["*.pth", "*.onnx", "*.msgpack"],
            max_workers=4,
        )
    except Exception as error:  # noqa: BLE001
        print(f"FAILED: {type(error).__name__}: {error}")
        return 1

    total = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"done: {total / 1e9:.1f} GB in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
