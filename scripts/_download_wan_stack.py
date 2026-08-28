"""Download Wan weights for the turntable video scripts.

Profiles:

  (default)    Wan 2.2 TI2V-5B, prompt-driven. Fits in bf16, no quantisation.
  --i2v-14b    Wan 2.2 I2V-A14B, prompt-driven. A mixture-of-experts model: one
               transformer handles the high-noise steps and a second the
               low-noise ones, so *two* GGUF files are needed. Q4_K_M is ~9.7 GB
               each, which is the largest pair that still leaves room on 31 GB of
               system RAM.
  --vace-14b   Wan 2.1 VACE 14B, pose-driven. Single transformer.

In every 14B case the repo's own full-precision transformer weights are skipped
-- only the config.json is kept, to give the GGUF weights a model definition.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights" / "wan"

TI2V_5B = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
I2V_14B = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
I2V_14B_GGUF = "QuantStack/Wan2.2-I2V-A14B-GGUF"
VACE_14B = "Wan-AI/Wan2.1-VACE-14B-diffusers"
VACE_14B_GGUF = "QuantStack/Wan2.1-VACE-14B-GGUF"


def _fetch_gguf(repo: str, quant: str, dest: Path, must_contain: str = "") -> Path:
    """Pick the GGUF whose name matches `quant` (and `must_contain`) and fetch it."""
    files = [f for f in list_repo_files(repo) if f.lower().endswith(".gguf")]
    match = [f for f in files
             if quant.lower() in f.lower() and must_contain.lower() in f.lower()]
    if not match:
        print(f"no GGUF in {repo} matching quant={quant!r} contains={must_contain!r}. Available:")
        for f in sorted(files):
            print(f"  {f}")
        raise SystemExit(1)
    target = sorted(match, key=len)[0]
    print(f"  {target}")
    path = hf_hub_download(repo_id=repo, filename=target, local_dir=str(dest / "gguf"))
    print(f"    -> {Path(path).stat().st_size / 1e9:.1f} GB")
    return Path(path)


def _base_repo(repo: str, dest: Path, skip: list[str]) -> None:
    print(f"downloading {repo} (without full-precision transformer weights)\n  -> {dest}")
    snapshot_download(
        repo_id=repo, local_dir=str(dest), max_workers=2,
        ignore_patterns=skip + ["*.pth", "*.onnx", "*.msgpack"],
    )


def download_ti2v_5b() -> Path:
    dest = WEIGHTS / "Wan2.2-TI2V-5B"
    print(f"downloading {TI2V_5B}\n  -> {dest}")
    snapshot_download(repo_id=TI2V_5B, local_dir=str(dest), max_workers=2,
                      ignore_patterns=["*.pth", "*.onnx", "*.msgpack"])
    return dest


def download_i2v_14b(quant: str) -> Path:
    dest = WEIGHTS / "Wan2.2-I2V-A14B"
    _base_repo(I2V_14B, dest,
               ["transformer/*.safetensors", "transformer_2/*.safetensors"])
    print("fetching GGUF experts:")
    _fetch_gguf(I2V_14B_GGUF, quant, dest, must_contain="HighNoise")
    _fetch_gguf(I2V_14B_GGUF, quant, dest, must_contain="LowNoise")
    return dest


def download_vace_14b(quant: str) -> Path:
    dest = WEIGHTS / "Wan2.1-VACE-14B"
    _base_repo(VACE_14B, dest, ["transformer/*.safetensors"])
    print("fetching GGUF transformer:")
    _fetch_gguf(VACE_14B_GGUF, quant, dest)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--i2v-14b", action="store_true", help="Prompt-driven 14B (MoE) via GGUF")
    group.add_argument("--vace-14b", action="store_true", help="Pose-driven 14B via GGUF")
    ap.add_argument("--quant", default="Q4_K_M",
                    help="GGUF quantisation (Q4_K_M ~9.7 GB per expert, Q5_K_S ~10.1 GB)")
    args = ap.parse_args()

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    try:
        if args.i2v_14b:
            dest = download_i2v_14b(args.quant)
        elif args.vace_14b:
            dest = download_vace_14b(args.quant)
        else:
            dest = download_ti2v_5b()
    except SystemExit:
        raise
    except Exception as error:  # noqa: BLE001
        print(f"FAILED: {type(error).__name__}: {error}")
        return 1

    total = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"\ndone: {total / 1e9:.1f} GB in {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
