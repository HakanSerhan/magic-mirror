"""Drive a Wan 2.2 I2V turntable through a running ComfyUI server.

Why ComfyUI rather than the diffusers scripts: Wan 2.2 I2V-A14B only fits a 12 GB
card as a GGUF quantisation, and diffusers cannot currently pair GGUF weights with
either offload mode -- sequential offload loses GGUFParameter.quant_type inside
accelerate, and model offload leaves the card at ~95% until the dequantisation
kernel dies. ComfyUI's GGUF node plus its DynamicVRAM manager handle exactly that
combination, so the model runs there instead.

A14B is a mixture of experts: a HighNoise transformer denoises the early steps and
a LowNoise one the rest, wired here as two KSamplerAdvanced stages that hand the
latent over mid-schedule.

ComfyUI runs headless -- the workflow is POSTed to /prompt and the result read
from /history, so nothing needs clicking.

    .venv-wan/Scripts/python.exe scripts/comfy_turntable.py --image dressed_studio.png
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

DEFAULT_PROMPT = (
    "Full-body medium shot of a man wearing the garment shown in the image. He is "
    "performing a natural, fluid, and continuous 360-degree rotation of his head and "
    "body, turning all the way around and back to face the camera. The background is "
    "completely empty and plain white studio with soft even studio lighting. Static "
    "camera, full body in frame."
)

DEFAULT_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def build_workflow(a) -> dict:
    boundary = max(1, round(a.steps * a.boundary))
    return {
        "1": {"class_type": "UnetLoaderGGUF",
              "inputs": {"unet_name": a.high_noise}},
        "2": {"class_type": "UnetLoaderGGUF",
              "inputs": {"unet_name": a.low_noise}},
        "3": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": a.clip, "type": "wan"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": a.vae}},
        "5": {"class_type": "LoadImage", "inputs": {"image": a.image}},
        "6": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["3", 0], "text": a.prompt}},
        "7": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["3", 0], "text": a.negative_prompt}},
        "8": {"class_type": "WanImageToVideo",
              "inputs": {"positive": ["6", 0], "negative": ["7", 0], "vae": ["4", 0],
                         "width": a.width, "height": a.height, "length": a.num_frames,
                         "batch_size": 1, "start_image": ["5", 0]}},
        # Wan wants a high sigma shift; 8.0 is the value its own examples use.
        "9": {"class_type": "ModelSamplingSD3",
              "inputs": {"model": ["1", 0], "shift": a.shift}},
        "10": {"class_type": "ModelSamplingSD3",
               "inputs": {"model": ["2", 0], "shift": a.shift}},
        # Expert 1 takes the noisy half and passes the leftover noise on.
        "11": {"class_type": "KSamplerAdvanced",
               "inputs": {"model": ["9", 0], "add_noise": "enable", "noise_seed": a.seed,
                          "steps": a.steps, "cfg": a.cfg, "sampler_name": a.sampler,
                          "scheduler": a.scheduler, "positive": ["8", 0],
                          "negative": ["8", 1], "latent_image": ["8", 2],
                          "start_at_step": 0, "end_at_step": boundary,
                          "return_with_leftover_noise": "enable"}},
        # Expert 2 finishes from that latent without re-noising.
        "12": {"class_type": "KSamplerAdvanced",
               "inputs": {"model": ["10", 0], "add_noise": "disable", "noise_seed": a.seed,
                          "steps": a.steps, "cfg": a.cfg, "sampler_name": a.sampler,
                          "scheduler": a.scheduler, "positive": ["8", 0],
                          "negative": ["8", 1], "latent_image": ["11", 0],
                          "start_at_step": boundary, "end_at_step": a.steps,
                          "return_with_leftover_noise": "disable"}},
        "13": {"class_type": "VAEDecode",
               "inputs": {"samples": ["12", 0], "vae": ["4", 0]}},
        "14": {"class_type": "SaveWEBM",
               "inputs": {"images": ["13", 0], "filename_prefix": a.prefix,
                          "codec": "vp9", "fps": a.fps, "crf": 20}},
    }


def post(server: str, path: str, payload: dict) -> dict:
    req = urllib.request.Request(f"{server}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as response:
        return json.load(response)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", default="http://127.0.0.1:8199")
    ap.add_argument("--image", default="dressed_studio.png",
                    help="Filename inside the ComfyUI input folder")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE)
    ap.add_argument("--high-noise", default="HighNoise\\Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf")
    ap.add_argument("--low-noise", default="LowNoise\\Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf")
    ap.add_argument("--clip", default="umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    ap.add_argument("--vae", default="wan_2.1_vae.safetensors")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=832)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--boundary", type=float, default=0.5,
                    help="Fraction of the schedule handled by the high-noise expert")
    ap.add_argument("--cfg", type=float, default=3.5)
    ap.add_argument("--shift", type=float, default=8.0)
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--prefix", default="turntable")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()

    workflow = build_workflow(a)
    Path("runs/wan").mkdir(parents=True, exist_ok=True)
    Path("runs/wan/comfy_workflow.json").write_text(
        json.dumps(workflow, indent=2), encoding="utf-8")

    queued = post(a.server, "/prompt", {"prompt": workflow, "client_id": str(uuid.uuid4())})
    pid = queued["prompt_id"]
    boundary = max(1, round(a.steps * a.boundary))
    print(f"kuyruga alindi: {pid}")
    print(f"{a.num_frames} kare @ {a.width}x{a.height}, {a.steps} adim "
          f"(uzman gecisi adim {boundary})")

    started = time.perf_counter()
    while time.perf_counter() - started < a.timeout:
        try:
            with urllib.request.urlopen(f"{a.server}/history/{pid}") as response:
                hist = json.load(response)
        except urllib.error.URLError:
            time.sleep(5)
            continue
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                print("HATA:")
                for message in status.get("messages", []):
                    print(" ", message)
                raise SystemExit(1)
            files = [f for node in entry.get("outputs", {}).values()
                     for f in node.get("images", []) + node.get("videos", [])]
            print(f"bitti: {(time.perf_counter() - started) / 60:.1f} dk")
            for f in files:
                sub = f.get("subfolder", "")
                print(f"  -> third_party/ComfyUI/output/{sub}/{f['filename']}")
            return
        time.sleep(10)
    raise SystemExit(f"zaman asimi ({a.timeout}s)")


if __name__ == "__main__":
    main()
