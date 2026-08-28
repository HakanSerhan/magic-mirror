"""Pose-controlled turntable with Wan VACE.

The prompt-driven route (scripts/wan_turntable.py) proved unreliable for motion:
at 480p the subject rotated, at 720p the same prompt produced an almost static
clip, because higher resolution makes the model cling to the input frame. Motion
is not something a prompt can steer dependably.

VACE takes the motion from a control video instead. The rotation then comes from
the reference turntable footage exactly as filmed -- speed, angle and timing are
inputs, not a lottery.

    control video    OpenPose skeletons extracted from the turntable clip
    reference image  the FASHN-dressed still (appearance + identity)

Same two-phase memory split as wan_turntable.py: the umT5-XXL text encoder runs
in its own process first so it never shares RAM with the transformer.

    .venv-wan\\Scripts\\python.exe scripts/wan_vace_turntable.py \\
        --image <dressed.png> --control runs/wan/pose_control.mp4 --out <out.mp4>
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

_LOCAL = Path(__file__).resolve().parents[1] / "weights" / "wan" / "Wan2.1-VACE-1.3B"
MODEL_ID = str(_LOCAL) if (_LOCAL / "model_index.json").exists() else "Wan-AI/Wan2.1-VACE-1.3B-diffusers"

DEFAULT_PROMPT = (
    "A man turns around slowly on the spot in a bright empty photo studio, "
    "filmed straight on with a locked camera. He wears a beige camouflage "
    "long-sleeve shirt with a dark blue printed chest graphic and white layered "
    "sleeves, with dark blue jeans and black sneakers. Plain white background, "
    "soft even studio lighting, sharp focus, photorealistic."
)

DEFAULT_NEGATIVE = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG "
    "compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
    "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, many people in the background, "
    "walking backwards"
)

MAX_SEQ_LEN = 512


def load_control_frames(path: Path, width: int, height: int, limit: int) -> list[Image.Image]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames: list[Image.Image] = []
    while len(frames) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb).resize((width, height), Image.BILINEAR))
    cap.release()
    if not frames:
        raise SystemExit(f"no frames read from {path}")
    return frames


def encode_prompts(prompt: str, negative: str, cache: Path) -> None:
    """Phase 1, own process: text encoder in, embeddings out."""
    from diffusers.pipelines.wan.pipeline_wan_vace import prompt_clean
    from transformers import AutoTokenizer, UMT5EncoderModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(
        MODEL_ID, subfolder="text_encoder", torch_dtype=torch.bfloat16,
    ).to(device).eval()

    def encode(text: str) -> torch.Tensor:
        inputs = tokenizer(
            [prompt_clean(text)], padding="max_length", max_length=MAX_SEQ_LEN,
            truncation=True, add_special_tokens=True, return_attention_mask=True,
            return_tensors="pt",
        )
        ids, mask = inputs.input_ids, inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()
        with torch.no_grad():
            out = text_encoder(ids.to(device), mask.to(device)).last_hidden_state
        out = out.to(dtype=torch.bfloat16)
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
    ap.add_argument("--image", type=Path, help="Dressed person still (appearance reference)")
    ap.add_argument("--control", type=Path, help="Pose skeleton control video")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=832)
    ap.add_argument("--num-frames", type=int, default=81)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--conditioning-scale", type=float, default=1.0,
                    help="How hard the control video constrains the result")
    # The model card pairs 3.0 with 480p and 5.0 with 720p.
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offload", choices=("model", "sequential", "none"), default="model")
    ap.add_argument("--gguf", type=Path, default=None,
                    help="Path to a GGUF transformer (e.g. the 14B Q5_K_M). The rest of "
                         "the pipeline still loads from --model-dir / MODEL_ID.")
    ap.add_argument("--embeds-cache", type=Path, default=None)
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args()

    if args.encode_only:
        encode_prompts(args.prompt, args.negative_prompt, args.embeds_cache)
        return

    for required in ("image", "control", "out"):
        if getattr(args, required) is None:
            raise SystemExit("--image, --control and --out are required")
    if (args.num_frames - 1) % 4 != 0:
        raise SystemExit(f"--num-frames must be 4n+1 (got {args.num_frames})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cache = args.embeds_cache or args.out.with_name(args.out.stem + "_embeds.pt")

    print("phase 1: encoding prompt in a separate process ...")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--encode-only",
         "--prompt", args.prompt, "--negative-prompt", args.negative_prompt,
         "--embeds-cache", str(cache)],
        check=False,
    )
    if proc.returncode != 0 or not cache.exists():
        raise SystemExit(f"prompt encoding failed (exit {proc.returncode})")
    print(f"phase 1 done in {time.perf_counter() - t0:.0f}s")
    embeds = torch.load(cache, map_location="cpu")

    from diffusers import AutoencoderKLWan, WanVACEPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
    from diffusers.utils import export_to_video

    print(f"phase 2: loading VACE from {MODEL_ID} ...")
    t0 = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.float32)

    transformer = None
    if args.gguf:
        # The 14B checkpoint is ~28 GB in bf16 and does not fit 31 GB of system
        # RAM. GGUF keeps the weights quantised (Q5_K_M ≈ 11 GB) and dequantises
        # per module during the forward pass, which is what makes 14B reachable
        # on this box at all. Pipelines cannot load GGUF, only model classes, so
        # the transformer is built separately and injected.
        from diffusers import GGUFQuantizationConfig, WanVACETransformer3DModel

        print(f"  transformer from GGUF: {args.gguf.name}")
        transformer = WanVACETransformer3DModel.from_single_file(
            str(args.gguf),
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            torch_dtype=torch.bfloat16,
            config=MODEL_ID,
            subfolder="transformer",
        )

    pipe = WanVACEPipeline.from_pretrained(
        MODEL_ID, vae=vae, text_encoder=None, torch_dtype=torch.bfloat16,
        **({"transformer": transformer} if transformer is not None else {}),
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=args.flow_shift,
    )
    gc.collect()
    if args.offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif args.offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    print(f"loaded in {time.perf_counter() - t0:.0f}s")

    device = pipe._execution_device
    prompt_embeds = embeds["prompt"].to(device=device, dtype=torch.bfloat16)
    negative_embeds = embeds["negative"].to(device=device, dtype=torch.bfloat16)

    control = load_control_frames(args.control, args.width, args.height, args.num_frames)
    if len(control) < args.num_frames:
        raise SystemExit(f"control video has {len(control)} frames, need {args.num_frames}")
    reference = Image.open(args.image).convert("RGB").resize((args.width, args.height), Image.LANCZOS)
    print(f"control: {len(control)} frames | reference: {args.image.name}")

    print(f"generating {args.num_frames} frames @ {args.width}x{args.height}, "
          f"{args.steps} steps, conditioning_scale={args.conditioning_scale} ...")
    t0 = time.perf_counter()
    frames = pipe(
        video=control,
        reference_images=[reference],
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_embeds,
        conditioning_scale=args.conditioning_scale,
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
