"""Download the pretrained pieces FVHuman needs, into weights/fvhuman/pretrained.

The FVHuman checkpoint (net-40000.pth) carries the trained reference_unet,
denoising_unet, pose_guider, attn_guider and env_proj. These downloads only
supply the *architecture* SD 1.5 is instantiated from, plus the VAE, the CLIP
image encoder and the AnimateDiff motion module used at construction time.

DWPose ONNX models and the SD1.5 OpenPose ControlNet are already on disk from
the FASHN / Mirror stacks, so they are not re-downloaded here.
"""
from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "weights" / "fvhuman" / "pretrained"

# runwayml/stable-diffusion-v1-5 was pulled from the Hub; the community mirror
# under the stable-diffusion-v1-5 org is the drop-in replacement.
JOBS: list[tuple[str, str, str]] = [
    # (repo_id, filename, local subdirectory)
    ("stable-diffusion-v1-5/stable-diffusion-v1-5", "unet/config.json", "stable-diffusion-v1-5"),
    ("stable-diffusion-v1-5/stable-diffusion-v1-5", "unet/diffusion_pytorch_model.bin", "stable-diffusion-v1-5"),
    ("stabilityai/sd-vae-ft-mse", "config.json", "sd-vae-ft-mse"),
    ("stabilityai/sd-vae-ft-mse", "diffusion_pytorch_model.bin", "sd-vae-ft-mse"),
    ("lambdalabs/sd-image-variations-diffusers", "image_encoder/config.json", "."),
    ("lambdalabs/sd-image-variations-diffusers", "image_encoder/pytorch_model.bin", "."),
    ("patrolli/AnimateAnyone", "motion_module.pth", "."),
]


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    for repo_id, filename, subdir in JOBS:
        target_dir = (DEST / subdir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        expected = target_dir / filename
        if expected.exists():
            print(f"[skip] {repo_id}:{filename} already present")
            continue
        print(f"[get ] {repo_id}:{filename}")
        try:
            path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(target_dir))
            size = Path(path).stat().st_size / 1e6
            print(f"       -> {path}  ({size:.0f} MB)")
        except Exception as error:  # noqa: BLE001
            print(f"       !! FAILED: {type(error).__name__}: {error}")
            failures.append(f"{repo_id}:{filename}")

    print()
    if failures:
        print(f"{len(failures)} download(s) failed:")
        for item in failures:
            print(f"  - {item}")
        return 1
    print(f"all downloads complete -> {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
