"""SDXL Turbo per-frame virtual try-on pipeline.

Replaces the older SD 1.5 + LCM-LoRA stack with SDXL Turbo + ControlNet
OpenPose + IP-Adapter Plus SDXL. Targets 3-5 fps on RTX 5070 (12 GB) with
4-step inference at 768x768.

Per-frame flow:
    webcam frame
      -> MediaPipe Pose -> OpenPose skeleton image (ControlNet input)
      -> MediaPipe Selfie Seg (-) head/hands cut -> clothing mask
      -> SDXLControlNetInpaint(pose, ip_adapter=garment, mask=clothing)
      -> alpha composite back over the original frame

SDXL Turbo runs CFG-free (guidance_scale=0.0); 4 steps is the sweet spot
for try-on quality vs latency. IP-Adapter Plus SDXL provides strong
garment style transfer with 0.7-0.9 scale.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image


def _vram_snapshot() -> str:
    """Compact CUDA memory string for logs."""
    try:
        import torch
        if not torch.cuda.is_available():
            return "(no cuda)"
        free, total = torch.cuda.mem_get_info()
        alloc = torch.cuda.memory_allocated()
        return f"vram free={free/1e9:.2f}GB alloc={alloc/1e9:.2f}GB total={total/1e9:.2f}GB"
    except Exception as e:
        return f"(vram probe err: {e})"

from virtual_tryon_poc.mirror.config import MirrorBackendConfig
from virtual_tryon_poc.mirror.garment_encoder import GarmentEmbeddingCache
from virtual_tryon_poc.mirror.keypoint_tracker import PoseTracker
from virtual_tryon_poc.mirror.pose_extractor import PoseExtractor
from virtual_tryon_poc.mirror.segmenter import BodySegmenter, MaskParams

_log = logging.getLogger(__name__)


@dataclass
class GarmentBinding:
    path: Path
    prompt: str
    negative_prompt: str
    embeds: Any   # IP-Adapter encoded embeddings (list of tensors)


@dataclass
class FrameResult:
    rgb: np.ndarray   # uint8 [H, W, 3]
    latency_ms: float


class SDXLTurboPipeline:
    """SDXL Turbo + ControlNet OpenPose + IP-Adapter Plus inpaint."""

    def __init__(self, config: MirrorBackendConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._pipe = None
        self._dtype = None
        self._device = config.runtime.device
        self.tracker = PoseTracker()
        self.pose = PoseExtractor(device=self._device, tracker=self.tracker)
        self.seg = BodySegmenter()
        self._garment_cache = GarmentEmbeddingCache()
        self._current_garment: Optional[GarmentBinding] = None
        self._warm = False
        self._mask_ema: Optional[np.ndarray] = None
        self._mask_ema_alpha = 0.55
        self._frame_seed = 1234
        # Diagnostic state -- exposed via SDXLTurboPipeline.diagnostic()
        # and surfaced through the backend /health endpoint.
        self.last_error: Optional[str] = None
        self.last_traceback: Optional[str] = None
        self.last_frame_timing: Dict[str, float] = {}
        self.frames_processed: int = 0
        self.frames_failed: int = 0
        self.last_inference_at: Optional[float] = None
        self.load_status: str = "unloaded"
        self.load_log: List[str] = []

    def diagnostic(self) -> Dict[str, Any]:
        """Snapshot of current pipeline state, used by /health."""
        return {
            "load_status": self.load_status,
            "warm": self._warm,
            "frames_processed": self.frames_processed,
            "frames_failed": self.frames_failed,
            "last_error": self.last_error,
            "last_traceback": (self.last_traceback.splitlines()[-3:] if self.last_traceback else None),
            "last_frame_timing": self.last_frame_timing,
            "last_inference_age_s": (
                round(time.time() - self.last_inference_at, 2) if self.last_inference_at else None
            ),
            "current_garment": (str(self._current_garment.path.name) if self._current_garment else None),
            "vram": _vram_snapshot(),
        }

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _log_step(self, msg: str) -> None:
        """Record a load-time step both to logger and to diagnostic buffer."""
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        _log.info(msg)
        self.load_log.append(line)
        if len(self.load_log) > 80:
            self.load_log = self.load_log[-80:]

    def load(self) -> None:
        """Load all SDXL weights onto GPU. Blocking, ~30-90 s after the
        first download completes (subsequent loads are cache hits).

        ControlNet is optional: an empty `controlnet` config string skips
        it. Without ControlNet on RTX 5070 (Blackwell + diffusers 0.38)
        SDXL Turbo Inpaint runs ~0.5 s/frame; with ControlNet it slows
        to ~13 s/frame (≈45x penalty), which we treat as not viable for
        live use. Pose enforcement is then carried by the inpaint mask
        (preserves face/body) + the prompt, with IP-Adapter providing
        garment style fidelity.
        """
        self.load_status = "loading"
        try:
            import torch
            from diffusers import EulerAncestralDiscreteScheduler

            cfg = self.config
            self._dtype = torch.float16 if cfg.runtime.dtype == "float16" else torch.float32
            use_controlnet = bool(cfg.models.controlnet and cfg.models.controlnet.strip())

            self._log_step(
                f"load() begin · device={self._device} dtype={self._dtype} cn={use_controlnet}"
            )
            self._log_step(_vram_snapshot())

            if use_controlnet:
                from diffusers import (
                    ControlNetModel,
                    StableDiffusionXLControlNetInpaintPipeline,
                )
                self._log_step(f"loading ControlNet: {cfg.models.controlnet}")
                controlnet = ControlNetModel.from_pretrained(
                    cfg.models.controlnet,
                    torch_dtype=self._dtype,
                    cache_dir=cfg.runtime.cache_dir,
                )
                self._log_step(f"loading inpaint base + CN: {cfg.models.base_model}")
                pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
                    cfg.models.base_model,
                    controlnet=controlnet,
                    torch_dtype=self._dtype,
                    cache_dir=cfg.runtime.cache_dir,
                    variant="fp16",
                    use_safetensors=True,
                )
            else:
                from diffusers import StableDiffusionXLInpaintPipeline
                self._log_step(
                    f"loading inpaint base (no CN): {cfg.models.base_model}"
                )
                pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
                    cfg.models.base_model,
                    torch_dtype=self._dtype,
                    cache_dir=cfg.runtime.cache_dir,
                    variant="fp16",
                    use_safetensors=True,
                )
            self._log_step(_vram_snapshot())

            # SDXL Turbo's recommended scheduler is EulerAncestral.
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
                pipe.scheduler.config
            )

            self._log_step(
                f"loading IP-Adapter: {cfg.models.ip_adapter_repo}/"
                f"{cfg.models.ip_adapter_subfolder}/{cfg.models.ip_adapter_weight}"
            )
            pipe.load_ip_adapter(
                cfg.models.ip_adapter_repo,
                subfolder=cfg.models.ip_adapter_subfolder,
                weight_name=cfg.models.ip_adapter_weight,
            )
            pipe.set_ip_adapter_scale(cfg.inference.ip_adapter_scale)

            # Model CPU offload: keep text encoders + image encoder on CPU,
            # only push the UNet (and active component) to CUDA when used.
            # On 12 GB VRAM cards this is the difference between ~40s/frame
            # (full VRAM, host paging) and ~0.5-1s/frame (UNet headroom).
            try:
                pipe.enable_model_cpu_offload()
                self._log_step("model CPU offload enabled (saves ~5 GB VRAM)")
            except Exception as exc:
                # Fallback: plain .to(device) if offload init fails for any reason.
                self._log_step(f"cpu offload failed ({exc}); falling back to .to('cuda')")
                pipe = pipe.to(self._device)
            self._log_step(_vram_snapshot())

            try:
                pipe.enable_vae_tiling()
                pipe.enable_vae_slicing()
                self._log_step("VAE tiling + slicing enabled")
            except Exception as exc:
                self._log_step(f"VAE tile/slice unavailable: {exc}")

            if cfg.runtime.enable_xformers:
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                    self._log_step("xformers attention enabled")
                except Exception:
                    self._log_step("xformers unavailable; using PyTorch SDPA")

            if cfg.runtime.compile_unet:
                try:
                    pipe.unet = torch.compile(
                        pipe.unet, mode="reduce-overhead", fullgraph=False,
                    )
                    self._log_step("torch.compile enabled on UNet")
                except Exception as exc:
                    self._log_step(f"torch.compile failed: {exc}")

            self._pipe = pipe
            self._log_step(f"pipeline ready · {_vram_snapshot()}")
            self.load_status = "ready"
        except Exception as exc:
            self.load_status = f"failed: {type(exc).__name__}"
            self.last_error = str(exc)
            self.last_traceback = traceback.format_exc()
            self._log_step(f"LOAD FAILED: {type(exc).__name__}: {exc}")
            for line in self.last_traceback.splitlines()[-5:]:
                self._log_step(line)
            _log.exception("pipeline load failed")
            raise

    # ------------------------------------------------------------------
    # Garment binding
    # ------------------------------------------------------------------

    def set_garment(self, path: Path, prompt: str, negative_prompt: str) -> None:
        if self._pipe is None:
            raise RuntimeError("pipeline not loaded")

        # Pre-encode garment via CLIP image encoder ONCE per garment, cache
        # the embeds. Per-frame inference then passes ip_adapter_image_embeds
        # so the image_encoder (3.4 GB CLIP-bigG) doesn't have to dance
        # CPU↔GPU on every frame -- otherwise inference is ~25 s/frame.
        def _encode(image: Image.Image):
            import torch
            t0 = time.perf_counter()
            with torch.inference_mode():
                embeds = self._pipe.prepare_ip_adapter_image_embeds(
                    ip_adapter_image=image,
                    ip_adapter_image_embeds=None,
                    device=self._device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,  # Turbo CFG-free
                )
            _log.info(
                "garment IP-Adapter embeds prepared in %.0f ms (shape: %s)",
                (time.perf_counter() - t0) * 1000.0,
                [tuple(e.shape) if hasattr(e, "shape") else type(e).__name__ for e in (embeds if isinstance(embeds, list) else [embeds])],
            )
            return embeds

        try:
            embeds = self._garment_cache.get(path, _encode)
        except Exception as exc:
            self.last_error = f"garment encode failed: {type(exc).__name__}: {exc}"
            self.last_traceback = traceback.format_exc()
            _log.exception("garment encode failed: %s", exc)
            raise

        with self._lock:
            self._current_garment = GarmentBinding(
                path=path,
                prompt=prompt,
                negative_prompt=negative_prompt,
                embeds=embeds,
            )
            self._mask_ema = None
            self.tracker.reset()
        _log.info("garment bound: %s", path.name)

    # ------------------------------------------------------------------
    # Per-frame
    # ------------------------------------------------------------------

    def warmup(self) -> None:
        if self._pipe is None:
            return
        if self._current_garment is None:
            _log.info("warmup skipped (no garment bound yet)")
            return
        h, w = self.config.inference.height, self.config.inference.width
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        try:
            self.process_frame(dummy)
            self._warm = True
        except Exception as exc:  # pragma: no cover
            _log.warning("warmup failed: %s", exc)

    def is_warm(self) -> bool:
        return self._warm

    def process_frame(self, frame_rgb: np.ndarray) -> FrameResult:
        if self._pipe is None:
            raise RuntimeError("pipeline not loaded")
        with self._lock:
            garment = self._current_garment
        if garment is None:
            raise RuntimeError("no garment bound; call set_garment first")

        cfg = self.config.inference
        target_size = (cfg.width, cfg.height)
        t0 = time.perf_counter()
        timing: Dict[str, float] = {}

        def _mark(label: str, since: float) -> float:
            now = time.perf_counter()
            timing[label] = (now - since) * 1000.0
            return now

        # 1. Resize to canvas
        ts = t0
        src = Image.fromarray(frame_rgb).resize(target_size, Image.BILINEAR)
        src_np = np.array(src)
        ts = _mark("resize", ts)

        # 2. ControlNet OpenPose skeleton + named keypoints (single MP pass)
        pose_img, keypoints = self.pose.extract(
            src_np, target_size=target_size, return_keypoints=True,
        )
        ts = _mark("pose+kps", ts)

        # 3. Clothing mask (body silhouette - head - hands)
        mask_np = self.seg.clothing_mask(
            src_np,
            pose_keypoints=keypoints,
            params=MaskParams(
                dilate_px=cfg.mask_dilate_px,
                feather_px=cfg.mask_feather_px,
            ),
        )
        ts = _mark("seg+mask", ts)

        # 4. Temporal mask EMA
        mask_f = mask_np.astype(np.float32)
        if self._mask_ema is None or self._mask_ema.shape != mask_f.shape:
            self._mask_ema = mask_f
        else:
            a = self._mask_ema_alpha
            self._mask_ema = a * mask_f + (1.0 - a) * self._mask_ema
        mask_smooth = self._mask_ema.clip(0, 255).astype(np.uint8)
        mask_img = Image.fromarray(mask_smooth).convert("L")

        # 5. SDXL Turbo inpaint
        import torch
        generator = torch.Generator(device=self._device).manual_seed(self._frame_seed)
        ts = _mark("ema+seed", ts)

        # Build kwargs based on which pipeline class was loaded -- the
        # base SDXL Inpaint pipeline doesn't accept ControlNet args.
        kwargs = dict(
            prompt=garment.prompt,
            image=src,
            mask_image=mask_img,
            # Pre-computed CLIP embeds -- image_encoder NOT invoked here.
            ip_adapter_image_embeds=garment.embeds,
            num_inference_steps=cfg.num_inference_steps,
            guidance_scale=cfg.guidance_scale,    # 0.0 for Turbo
            strength=cfg.strength,
            width=cfg.width,
            height=cfg.height,
            generator=generator,
            output_type="np",
        )
        if hasattr(self._pipe, "controlnet"):
            kwargs["control_image"] = pose_img
            kwargs["controlnet_conditioning_scale"] = cfg.controlnet_conditioning_scale

        try:
            with torch.inference_mode():
                out = self._pipe(**kwargs)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.last_traceback = traceback.format_exc()
            self.frames_failed += 1
            _log.exception("diffusion call failed (frame #%d)", self.frames_processed + 1)
            raise
        ts = _mark("diffusion", ts)

        out_np = (out.images[0] * 255).astype(np.uint8)

        # 6. Soft alpha composite over original
        alpha = (mask_smooth.astype(np.float32) / 255.0)[..., None]
        composite = (out_np.astype(np.float32) * alpha
                     + src_np.astype(np.float32) * (1 - alpha))
        composite = composite.clip(0, 255).astype(np.uint8)
        ts = _mark("composite", ts)

        self._warm = True
        self.frames_processed += 1
        self.last_inference_at = time.time()
        self.last_frame_timing = dict(timing)
        # Clear last_error after a successful frame so /health reflects truth.
        self.last_error = None
        self.last_traceback = None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        breakdown = " ".join(f"{k}={v:.0f}" for k, v in timing.items())
        _log.info("frame #%d %.0f ms | %s", self.frames_processed, latency_ms, breakdown)
        return FrameResult(rgb=composite, latency_ms=latency_ms)
