"""Download SDXL Turbo + ControlNet XL + IP-Adapter SDXL weights.

Replaces the snapshot_download approach with explicit per-file downloads
via hf_hub_download. This is more reliable when HF Hub anonymous rate
limits kick in mid-run -- each file gets its own retry loop and the
progress bar shows actual byte progress per file.
"""

from __future__ import annotations

import os
import sys
import time
from huggingface_hub import hf_hub_download


CACHE_DIR = os.path.abspath("./weights/mirror_sdxl")


# (repo_id, filename) tuples. Order: small files first to validate the
# pipeline, big model files last so a stall doesn't waste bandwidth.
TARGETS = [
    # --- SDXL Turbo (~7 GB total in fp16) ---
    ("stabilityai/sdxl-turbo", "model_index.json"),
    ("stabilityai/sdxl-turbo", "scheduler/scheduler_config.json"),
    ("stabilityai/sdxl-turbo", "vae/config.json"),
    ("stabilityai/sdxl-turbo", "unet/config.json"),
    ("stabilityai/sdxl-turbo", "text_encoder/config.json"),
    ("stabilityai/sdxl-turbo", "text_encoder_2/config.json"),
    ("stabilityai/sdxl-turbo", "tokenizer/merges.txt"),
    ("stabilityai/sdxl-turbo", "tokenizer/special_tokens_map.json"),
    ("stabilityai/sdxl-turbo", "tokenizer/tokenizer_config.json"),
    ("stabilityai/sdxl-turbo", "tokenizer/vocab.json"),
    ("stabilityai/sdxl-turbo", "tokenizer_2/merges.txt"),
    ("stabilityai/sdxl-turbo", "tokenizer_2/special_tokens_map.json"),
    ("stabilityai/sdxl-turbo", "tokenizer_2/tokenizer_config.json"),
    ("stabilityai/sdxl-turbo", "tokenizer_2/vocab.json"),
    ("stabilityai/sdxl-turbo", "vae/diffusion_pytorch_model.fp16.safetensors"),
    ("stabilityai/sdxl-turbo", "text_encoder/model.fp16.safetensors"),
    ("stabilityai/sdxl-turbo", "text_encoder_2/model.fp16.safetensors"),
    ("stabilityai/sdxl-turbo", "unet/diffusion_pytorch_model.fp16.safetensors"),

    # --- ControlNet OpenPose SDXL (~2.5 GB, diffusers-compatible) ---
    # NB: thibaud's repo has non-diffusers filenames (thibaud_xl_openpose.safetensors)
    # that ControlNetModel.from_pretrained can't load directly. xinsir's
    # version is properly packaged in diffusers format.
    ("xinsir/controlnet-openpose-sdxl-1.0", "config.json"),
    ("xinsir/controlnet-openpose-sdxl-1.0", "diffusion_pytorch_model.safetensors"),

    # --- IP-Adapter SDXL Plus (~3.5 GB CLIP encoder + 700 MB adapter) ---
    ("h94/IP-Adapter", "sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors"),
    ("h94/IP-Adapter", "sdxl_models/image_encoder/config.json"),
    ("h94/IP-Adapter", "sdxl_models/image_encoder/model.safetensors"),
]


def fetch(repo_id: str, filename: str, max_attempts: int = 6) -> None:
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            print(f"  [{attempt}/{max_attempts}] {repo_id}::{filename}")
            sys.stdout.flush()
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=CACHE_DIR,
                resume_download=True,
            )
            return
        except Exception as exc:
            last_exc = exc
            print(f"      ! {type(exc).__name__}: {exc}")
            sys.stdout.flush()
            if attempt < max_attempts:
                wait = 2 ** attempt
                print(f"      retrying in {wait}s ...")
                sys.stdout.flush()
                time.sleep(wait)
    raise RuntimeError(f"failed after {max_attempts} attempts: {repo_id}::{filename}") from last_exc


def main() -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    print(f"cache_dir = {CACHE_DIR}")
    print(f"targets   = {len(TARGETS)} files")
    print()

    t0 = time.monotonic()
    for i, (repo_id, filename) in enumerate(TARGETS, 1):
        print(f"[{i}/{len(TARGETS)}] -> {repo_id} :: {filename}")
        sys.stdout.flush()
        fetch(repo_id, filename)

    print()
    print(f"done. ({time.monotonic() - t0:.0f}s)")


if __name__ == "__main__":
    main()
