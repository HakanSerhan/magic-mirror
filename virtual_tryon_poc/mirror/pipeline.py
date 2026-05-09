"""Real-time-ish virtual try-on pipeline:

  SD 1.5 Inpainting + ControlNet (OpenPose) + IP-Adapter + LCM-LoRA.

Per-frame flow:
    webcam frame
      -> DWPose -> OpenPose skeleton image (ControlNet input)
      -> MediaPipe Selfie Seg (-) head/hands cut -> clothing mask (inpaint mask)
      -> SDInpaint(controlnet=pose, ip_adapter=garment, mask=clothing)
      -> alpha-composite back over the original frame using a feathered mask

The diffusion call only repaints the masked region, so face / hair /
background stay identical to the source frame -- this is the trick that
makes the output stable across frames instead of "morphing into someone
new" every step.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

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
    embeds: Any  # IP-Adapter encoded image embeddings


@dataclass
class FrameResult:
    rgb: np.ndarray  # uint8 [H, W, 3]
    latency_ms: float


class MirrorPipeline:
    """Heavyweight; create once, reuse across frames."""

    def __init__(self, config: MirrorBackendConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._pipe = None
        self._dtype = None
        self._device = config.runtime.device
        # Share one PoseTracker between the skeleton renderer and the
        # mask generator so MediaPipe Pose runs only once per frame.
        self.tracker = PoseTracker()
        self.pose = PoseExtractor(device=self._device, tracker=self.tracker)
        self.seg = BodySegmenter()
        self._garment_cache = GarmentEmbeddingCache()
        self._current_garment: Optional[GarmentBinding] = None
        self._warm = False
        # Frame-to-frame stabilization state
        self._mask_ema: Optional[np.ndarray] = None  # float32 [H, W]
        self._mask_ema_alpha = 0.55                  # weight for current frame
        self._frame_seed = 1234                      # deterministic noise per session
        # Diagnostic state (matches SDXLTurboPipeline.diagnostic shape so
        # the same /health endpoint and debug panel work for either kind).
        self.last_error: Optional[str] = None
        self.last_traceback: Optional[str] = None
        self.last_frame_timing: Dict[str, float] = {}
        self.frames_processed: int = 0
        self.frames_failed: int = 0
        self.last_inference_at: Optional[float] = None
        self.load_status: str = "unloaded"
        self.load_log: list = []

    def diagnostic(self) -> Dict[str, Any]:
        try:
            import torch
            free, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
            alloc = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
            vram = f"vram free={free/1e9:.2f}GB alloc={alloc/1e9:.2f}GB total={total/1e9:.2f}GB"
        except Exception as exc:
            vram = f"(vram probe err: {exc})"
        return {
            "load_status": self.load_status,
            "warm": self._warm,
            "frames_processed": self.frames_processed,
            "frames_failed": self.frames_failed,
            "last_error": self.last_error,
            "last_traceback": (
                self.last_traceback.splitlines()[-3:] if self.last_traceback else None
            ),
            "last_frame_timing": self.last_frame_timing,
            "last_inference_age_s": (
                round(time.time() - self.last_inference_at, 2) if self.last_inference_at else None
            ),
            "current_garment": (
                str(self._current_garment.path.name) if self._current_garment else None
            ),
            "vram": vram,
            "kind": "sd15_lcm",
        }

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load all model weights onto GPU. Blocking, ~30-90s on first call."""
        import torch
        from diffusers import (
            ControlNetModel,
            LCMScheduler,
            StableDiffusionControlNetInpaintPipeline,
        )

        cfg = self.config
        self._dtype = torch.float16 if cfg.runtime.dtype == "float16" else torch.float32

        _log.info("loading ControlNet OpenPose: %s", cfg.models.controlnet)
        controlnet = ControlNetModel.from_pretrained(
            cfg.models.controlnet,
            torch_dtype=self._dtype,
            cache_dir=cfg.runtime.cache_dir,
        )

        _log.info("loading inpaint base: %s", cfg.models.base_model)
        pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
            cfg.models.base_model,
            controlnet=controlnet,
            torch_dtype=self._dtype,
            cache_dir=cfg.runtime.cache_dir,
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

        _log.info("loading LCM-LoRA: %s", cfg.models.lcm_lora_repo)
        pipe.load_lora_weights(
            cfg.models.lcm_lora_repo,
            cache_dir=cfg.runtime.cache_dir,
        )
        pipe.fuse_lora()

        _log.info(
            "loading IP-Adapter: %s/%s/%s",
            cfg.models.ip_adapter_repo,
            cfg.models.ip_adapter_subfolder,
            cfg.models.ip_adapter_weight,
        )
        pipe.load_ip_adapter(
            cfg.models.ip_adapter_repo,
            subfolder=cfg.models.ip_adapter_subfolder,
            weight_name=cfg.models.ip_adapter_weight,
        )
        pipe.set_ip_adapter_scale(cfg.inference.ip_adapter_scale)

        pipe = pipe.to(self._device)
        if cfg.runtime.enable_xformers:
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception as exc:  # pragma: no cover
                _log.warning("xformers unavailable: %s", exc)

        if cfg.runtime.compile_unet:
            try:
                pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=False)
            except Exception as exc:  # pragma: no cover
                _log.warning("torch.compile failed, continuing eager: %s", exc)

        self._pipe = pipe
        self.load_status = "ready"
        _log.info("mirror pipeline ready on %s (%s)", self._device, self._dtype)

    # ------------------------------------------------------------------
    # Garment binding
    # ------------------------------------------------------------------

    def set_garment(self, path: Path, prompt: str, negative_prompt: str) -> None:
        if self._pipe is None:
            raise RuntimeError("pipeline not loaded")

        def _encode(image: Image.Image):
            # diffusers exposes encode_image on the pipeline for IP-Adapter inputs.
            # We use it directly so we can cache the embeds across frames.
            import torch

            with torch.no_grad():
                embeds = self._pipe.prepare_ip_adapter_image_embeds(
                    ip_adapter_image=image,
                    ip_adapter_image_embeds=None,
                    device=self._device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=True,
                )
            return embeds

        embeds = self._garment_cache.get(path, _encode)
        with self._lock:
            self._current_garment = GarmentBinding(
                path=path,
                prompt=prompt,
                negative_prompt=negative_prompt,
                embeds=embeds,
            )
            # Reset frame-to-frame state so a new outfit doesn't inherit
            # the previous one's mask EMA or smoothed keypoints.
            self._mask_ema = None
            self.tracker.reset()
        _log.info("garment bound: %s", path.name)

    # ------------------------------------------------------------------
    # Per-frame
    # ------------------------------------------------------------------

    def warmup(self) -> None:
        """Run one dummy frame to trigger cuda kernel + compile caches.

        Only runs if a garment is already bound -- otherwise we mark warm
        opportunistically once the first real frame succeeds.
        """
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

        # 1. Resize source frame to canvas
        ts = t0
        src = Image.fromarray(frame_rgb).resize(target_size, Image.BILINEAR)
        src_np = np.array(src)
        ts = _mark("resize", ts)

        # 2-3. Single MediaPipe pass: skeleton image + named keypoints.
        pose_img, keypoints = self.pose.extract(
            src_np, target_size=target_size, return_keypoints=True
        )
        ts = _mark("pose+kps", ts)

        # 4. Clothing mask -- carve out head + hands using keypoints
        mask_np = self.seg.clothing_mask(
            src_np,
            pose_keypoints=keypoints,
            params=MaskParams(
                dilate_px=cfg.mask_dilate_px,
                feather_px=cfg.mask_feather_px,
            ),
        )
        ts = _mark("seg+mask", ts)

        # 5. Temporal mask EMA -- softens flicker at mask boundary across frames
        mask_f = mask_np.astype(np.float32)
        if self._mask_ema is None or self._mask_ema.shape != mask_f.shape:
            self._mask_ema = mask_f
        else:
            a = self._mask_ema_alpha
            self._mask_ema = a * mask_f + (1.0 - a) * self._mask_ema
        mask_smooth = self._mask_ema.clip(0, 255).astype(np.uint8)
        mask_img = Image.fromarray(mask_smooth).convert("L")

        # 6. Deterministic noise -- same seed every frame stabilizes outputs
        import torch

        generator = torch.Generator(device=self._device).manual_seed(self._frame_seed)

        ts = _mark("ema+seed", ts)
        with torch.inference_mode():
            out = self._pipe(
                prompt=garment.prompt,
                negative_prompt=garment.negative_prompt,
                image=src,
                mask_image=mask_img,
                control_image=pose_img,
                ip_adapter_image_embeds=garment.embeds,
                num_inference_steps=cfg.num_inference_steps,
                guidance_scale=cfg.guidance_scale,
                strength=cfg.strength,
                controlnet_conditioning_scale=cfg.controlnet_conditioning_scale,
                width=cfg.width,
                height=cfg.height,
                generator=generator,
                output_type="np",
            )
        ts = _mark("diffusion", ts)

        out_np = (out.images[0] * 255).astype(np.uint8)

        # 7. Soft alpha composite using the smoothed mask.
        alpha = (mask_smooth.astype(np.float32) / 255.0)[..., None]
        composite = (out_np.astype(np.float32) * alpha + src_np.astype(np.float32) * (1 - alpha))
        composite = composite.clip(0, 255).astype(np.uint8)

        ts = _mark("composite", ts)

        # Once a real frame round-trips successfully, mark the pipeline warm.
        self._warm = True
        self.frames_processed += 1
        self.last_inference_at = time.time()
        self.last_frame_timing = dict(timing)
        self.last_error = None
        self.last_traceback = None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        breakdown = " ".join(f"{k}={v:.0f}" for k, v in timing.items())
        _log.info("frame #%d %.0f ms | %s", self.frames_processed, latency_ms, breakdown)
        return FrameResult(rgb=composite, latency_ms=latency_ms)
