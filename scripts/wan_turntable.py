"""Generate a turntable video from a dressed still with Wan 2.2 TI2V-5B.

Step 2 of the turntable pipeline. Step 1 (FASHN VTON) produces the dressed
person image; this turns it into a rotating clip.

Unlike FVHuman this is prompt-driven, not pose-driven: there is no driving
video, so the rotation comes from the prompt and the model's own motion prior.
That trades exact control of the rotation for far better preservation of
garment detail.

Memory shape of this model on a 31 GB / 12 GB VRAM box: the weights ship in
fp32, so the umT5-XXL text encoder is 10.6 GB on disk and the transformer is
18.6 GB. Loading both in one process pushes Windows past its commit limit and
raises OSError 1455 ("the paging file is too small"). So prompt encoding runs
in a *separate* process first, its embeddings are cached to disk, and the
pipeline is then built with text_encoder=None. Peak commit becomes the larger
of the two instead of their sum.

    .venv-wan\\Scripts\\python.exe scripts/wan_turntable.py --image <path> --out <path>
"""
from __future__ import annotations

import argparse
import gc
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image

_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "wan"

# scripts/_download_wan_stack.py puts snapshots under weights/, outside the HF
# cache, so prefer a local copy and only fall back to the hub if it is absent.
_CHECKOUTS = {
    "5b": (_WEIGHTS / "Wan2.2-TI2V-5B", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
    "14b": (_WEIGHTS / "Wan2.2-I2V-A14B", "Wan-AI/Wan2.2-I2V-A14B-Diffusers"),
}


def resolve_model(name: str) -> str:
    local, hub = _CHECKOUTS[name]
    return str(local) if (local / "model_index.json").exists() else hub

DEFAULT_PROMPT = (
    "Full-body medium shot of a man wearing the garment shown in the image. "
    "He performs a natural, fluid, continuous 360-degree rotation of his head "
    "and body. The background is completely empty plain white studio with soft "
    "even studio lighting. The garment pattern and print stay sharp and legible."
)

# The negative prompt shipped with the model card (Chinese); it encodes the
# usual "no oversaturation / no blur / no deformed limbs" guidance.
DEFAULT_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

MAX_SEQ_LEN = 226


def letterbox(img: Image.Image, width: int, height: int) -> Image.Image:
    """Fit the subject into the target frame without distorting proportions."""
    img = img.convert("RGB")
    scale = min(width / img.width, height / img.height)
    new = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                     Image.LANCZOS)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    canvas.paste(new, ((width - new.width) // 2, (height - new.height) // 2))
    return canvas


def encode_prompts(prompt: str, negative: str, cache: Path, model_id: str) -> None:
    """Phase 1, run in its own process: text encoder in, embeddings out.

    Mirrors WanImageToVideoPipeline._get_t5_prompt_embeds so the cached tensors
    are identical to what the pipeline would have produced itself.
    """
    from diffusers.pipelines.wan.pipeline_wan_i2v import prompt_clean
    from transformers import AutoTokenizer, UMT5EncoderModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(
        model_id, subfolder="text_encoder", torch_dtype=torch.bfloat16,
    ).to(device).eval()

    def encode(text: str) -> torch.Tensor:
        cleaned = [prompt_clean(text)]
        inputs = tokenizer(
            cleaned, padding="max_length", max_length=MAX_SEQ_LEN, truncation=True,
            add_special_tokens=True, return_attention_mask=True, return_tensors="pt",
        )
        ids, mask = inputs.input_ids, inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()
        with torch.no_grad():
            out = text_encoder(ids.to(device), mask.to(device)).last_hidden_state
        out = out.to(dtype=torch.bfloat16)
        # Zero everything past the real tokens, matching the pipeline exactly.
        trimmed = [u[:v] for u, v in zip(out, seq_lens)]
        return torch.stack(
            [torch.cat([u, u.new_zeros(MAX_SEQ_LEN - u.size(0), u.size(1))]) for u in trimmed],
            dim=0,
        ).cpu()

    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prompt": encode(prompt), "negative": encode(negative)}, cache)
    print(f"cached prompt embeddings -> {cache}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", type=Path, help="Dressed person still")
    ap.add_argument("--out", type=Path, help="Output .mp4")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE)
    # Portrait by default -- a standing person wastes most of a landscape frame.
    ap.add_argument("--width", type=int, default=704)
    ap.add_argument("--height", type=int, default=1280)
    # Wan wants 4n+1 frames. 121 @ 24 fps = 5 s; 61 = 2.5 s and is a cheaper probe.
    ap.add_argument("--num-frames", type=int, default=61)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embeds-cache", type=Path, default=None,
                    help="Where to keep the encoded prompt (defaults next to --out)")
    ap.add_argument("--encode-only", action="store_true",
                    help="Internal: run phase 1 and exit")
    ap.add_argument("--model", choices=tuple(_CHECKOUTS), default="5b",
                    help="5b = TI2V-5B in bf16. 14b = I2V-A14B, which needs --gguf-dir "
                         "because its bf16 weights do not fit this machine's RAM.")
    ap.add_argument("--gguf-dir", type=Path, default=None,
                    help="Folder holding the GGUF experts for --model 14b")
    ap.add_argument("--offload", choices=("model", "sequential", "none"), default="model",
                    help="model: whole modules on GPU when active (~9.3 GB for the "
                         "transformer alone, too much for 12 GB). sequential: one "
                         "submodule at a time, far less VRAM but much slower.")
    args = ap.parse_args()

    model_id = resolve_model(args.model)

    if args.encode_only:
        encode_prompts(args.prompt, args.negative_prompt, args.embeds_cache, model_id)
        return

    if not args.image or not args.out:
        raise SystemExit("--image and --out are required")
    if (args.num_frames - 1) % 4 != 0:
        raise SystemExit(f"--num-frames must be 4n+1 (got {args.num_frames})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cache = args.embeds_cache or args.out.with_name(args.out.stem + "_embeds.pt")

    # --- phase 1: encode in a child process so the OS reclaims the 10.6 GB ---
    print("phase 1: encoding prompt in a separate process ...")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--encode-only",
         "--prompt", args.prompt, "--negative-prompt", args.negative_prompt,
         "--embeds-cache", str(cache), "--model", args.model],
        check=False,
    )
    if proc.returncode != 0 or not cache.exists():
        raise SystemExit(f"prompt encoding failed (exit {proc.returncode})")
    print(f"phase 1 done in {time.perf_counter() - t0:.0f}s")

    embeds = torch.load(cache, map_location="cpu")

    # --- phase 2: pipeline without the text encoder ---
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from diffusers.utils import export_to_video

    print(f"phase 2: loading transformer + VAE from {model_id} ...")
    t0 = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)

    extra: dict = {}
    if args.gguf_dir:
        # I2V-A14B is a mixture of experts: one transformer denoises the noisy
        # early steps and a second the clean late ones, so both must be loaded.
        # bf16 would be ~28 GB per pair; GGUF keeps them quantised on disk and
        # dequantises per module during the forward pass, which is the only way
        # 14B fits 31 GB of system RAM. Pipelines cannot read GGUF, only model
        # classes, so the experts are built separately and injected.
        from diffusers import GGUFQuantizationConfig, WanTransformer3DModel

        def load_expert(marker: str, subfolder: str):
            matches = sorted(args.gguf_dir.rglob(f"*{marker}*.gguf"))
            if not matches:
                raise SystemExit(f"no {marker} GGUF under {args.gguf_dir}")
            print(f"  {subfolder} <- {matches[0].name}")
            return WanTransformer3DModel.from_single_file(
                str(matches[0]),
                quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
                torch_dtype=torch.bfloat16,
                config=model_id,
                subfolder=subfolder,
            )

        extra["transformer"] = load_expert("HighNoise", "transformer")
        extra["transformer_2"] = load_expert("LowNoise", "transformer_2")

    pipe = WanImageToVideoPipeline.from_pretrained(
        model_id, vae=vae, text_encoder=None, torch_dtype=torch.bfloat16, **extra,
    )
    gc.collect()
    if args.offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif args.offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    print(f"loaded in {time.perf_counter() - t0:.0f}s")

    # encode_prompt would have placed these on the execution device itself; since
    # they came from a cache file they are still on CPU and would mismatch the
    # offloaded transformer.
    device = pipe._execution_device
    prompt_embeds = embeds["prompt"].to(device=device, dtype=torch.bfloat16)
    negative_embeds = embeds["negative"].to(device=device, dtype=torch.bfloat16)

    image = letterbox(Image.open(args.image), args.width, args.height)
    staged = args.out.with_name(args.out.stem + "_input.png")
    image.save(staged)
    print(f"input staged at {staged} ({image.width}x{image.height})")

    print(f"generating {args.num_frames} frames @ {args.width}x{args.height}, "
          f"{args.steps} steps ...")
    t0 = time.perf_counter()
    frames = pipe(
        image=image,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_embeds,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        guidance_scale=args.guidance,
        num_inference_steps=args.steps,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
    ).frames[0]
    elapsed = time.perf_counter() - t0

    export_to_video(frames, str(args.out), fps=args.fps)
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"generated in {elapsed / 60:.1f} min  |  peak VRAM {peak:.1f} GB")
    print(f"save to {args.out}")


if __name__ == "__main__":
    main()
