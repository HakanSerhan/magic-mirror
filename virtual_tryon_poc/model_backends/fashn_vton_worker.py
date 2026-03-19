from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from virtual_tryon_poc.local_backend import BackendWorker

_TOPS_KEYWORDS = frozenset({
    "tops", "top", "shirt", "t-shirt", "tshirt", "blouse", "jacket",
    "hoodie", "sweater", "coat", "vest", "cardigan", "polo",
    "tank", "crop", "blazer", "parka", "windbreaker",
    "upper", "outerwear", "outer",
})
_BOTTOMS_KEYWORDS = frozenset({
    "bottoms", "bottom", "pants", "jeans", "shorts", "skirt",
    "trousers", "leggings", "joggers", "chinos", "slacks",
    "lower",
})
_ONEPIECE_KEYWORDS = frozenset({
    "one-pieces", "one-piece", "onepiece", "dress", "jumpsuit",
    "romper", "overalls", "gown", "overall",
    "full_body", "full-body", "fullbody",
})


def _map_to_fashn_category(category: str, layer: str) -> str:
    cat = category.strip().lower()
    lay = layer.strip().lower()

    if cat in _BOTTOMS_KEYWORDS or lay in _BOTTOMS_KEYWORDS:
        return "bottoms"
    if cat in _ONEPIECE_KEYWORDS or lay in _ONEPIECE_KEYWORDS:
        return "one-pieces"
    if cat in _TOPS_KEYWORDS or lay in _TOPS_KEYWORDS:
        return "tops"

    return "tops"


@dataclass(frozen=True)
class FASHNVTONSettings:
    weights_dir: str
    device: str
    num_timesteps: int
    guidance_scale: float
    garment_photo_type: str
    segmentation_free: bool
    compile_model: bool


class FASHNVTONWorker(BackendWorker):
    def __init__(self, settings: Dict[str, Any], note: str = "") -> None:
        self.settings = FASHNVTONSettings(
            weights_dir=str(settings.get("weights_dir", "./weights/fashn-vton-1.5")),
            device=str(settings.get("device", "cuda")),
            num_timesteps=int(settings.get("num_timesteps", 20)),
            guidance_scale=float(settings.get("guidance_scale", 1.5)),
            garment_photo_type=str(settings.get("garment_photo_type", "auto")),
            segmentation_free=bool(settings.get("segmentation_free", True)),
            compile_model=bool(settings.get("compile_model", False)),
        )
        self.note = note
        self._pipeline = None
        self._cached_front = None
        self._logger = logging.getLogger("FASHNVTONWorker")

    def warmup(self) -> None:
        """Eagerly load the pipeline so the first render doesn't pay the cost."""
        self._get_pipeline()

    def health(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "mode": "fashn_vton",
            "weights_dir": self.settings.weights_dir,
            "device": self.settings.device,
            "num_timesteps": self.settings.num_timesteps,
            "segmentation_free": self.settings.segmentation_free,
            "compile_model": self.settings.compile_model,
            "note": self.note or "FASHN VTON 1.5 -- maskless virtual try-on",
        }
        weights_path = Path(self.settings.weights_dir)
        model_file = weights_path / "model.safetensors"
        info["weights_ready"] = model_file.exists()
        return info

    def render(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        pipeline = self._get_pipeline()

        request = payload["request"]
        inputs = payload["inputs"]
        angle = str(request["angle"])
        yaw_degrees = int(request["yaw_degrees"])
        request_kind = str(payload.get("request_kind", "view"))

        subject_path = self._resolve_subject_image(inputs, angle, yaw_degrees)
        cloth_path = self._resolve_cloth_image(inputs, angle, yaw_degrees)
        output_path = Path(request["output_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)

        category_raw = str(payload.get("category", "tops"))
        layer_raw = str(payload.get("layer", "upper"))
        fashn_category = _map_to_fashn_category(category_raw, layer_raw)

        person_image = Image.open(subject_path).convert("RGB")
        garment_image = Image.open(cloth_path).convert("RGB")

        seed = int(request.get("seed", 42))

        # For orbit frames reuse the cached front render when one exists to
        # avoid running the expensive diffusion process multiple times for
        # angles that are just minor variations of the same viewpoint.
        if request_kind == "orbit" and self._cached_front is not None:
            cached_img, cached_cat = self._cached_front
            if cached_cat == fashn_category:
                self._logger.info(
                    "Orbit frame %s: reusing cached front render", output_path.name,
                )
                cached_img.save(output_path)
                return {"ok": True, "output_path": str(output_path)}

        photo_type = self._detect_garment_photo_type(garment_image)
        canonical = _yaw_to_angle(angle, yaw_degrees)
        is_back = canonical == "back"
        hq = bool(payload.get("high_quality", False))

        if hq:
            num_samples = 3
            timesteps = 40
            guidance = 2.5
            skip_cfg_last = 0
        elif is_back:
            num_samples = 3
            timesteps = 35
            guidance = 2.5
            skip_cfg_last = 0
        else:
            num_samples = 1
            timesteps = self.settings.num_timesteps
            guidance = self.settings.guidance_scale
            skip_cfg_last = 1

        self._logger.info(
            "Rendering: angle=%s, yaw=%d, category=%s, "
            "photo_type=%s, seg_free=%s, timesteps=%d, guidance=%.1f, "
            "skip_cfg_last=%d, samples=%d -> %s",
            angle, yaw_degrees, fashn_category, photo_type,
            self.settings.segmentation_free,
            timesteps, guidance, skip_cfg_last,
            num_samples, output_path.name,
        )

        result = pipeline(
            person_image=person_image,
            garment_image=garment_image,
            category=fashn_category,
            garment_photo_type=photo_type,
            num_timesteps=timesteps,
            guidance_scale=guidance,
            seed=seed,
            segmentation_free=self.settings.segmentation_free,
            num_samples=num_samples,
            skip_cfg_last_n_steps=skip_cfg_last,
        )

        if num_samples > 1:
            output_image = self._pick_best(result.images, garment_image)
        else:
            output_image = result.images[0]
        output_image.save(output_path)

        if angle == "front" and request_kind == "view":
            self._cached_front = (output_image.copy(), fashn_category)

        return {"ok": True, "output_path": str(output_path)}

    def _get_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline

        from virtual_tryon_poc.windows_torch import prepare_torch_dll_path
        prepare_torch_dll_path(Path.cwd())

        import torch
        from fashn_vton import TryOnPipeline

        self._logger.info("Loading FASHN VTON pipeline from %s", self.settings.weights_dir)
        pipeline = TryOnPipeline(
            weights_dir=self.settings.weights_dir,
            device=self.settings.device,
            logger=self._logger,
        )

        if self.settings.compile_model and self.settings.device == "cuda":
            try:
                self._logger.info("Compiling model with torch.compile...")
                pipeline.tryon_model = torch.compile(
                    pipeline.tryon_model, mode="reduce-overhead",
                )
                self._logger.info("torch.compile applied successfully")
            except Exception as exc:
                self._logger.warning("torch.compile failed, running uncompiled: %s", exc)

        self._pipeline = pipeline
        self._logger.info("FASHN VTON pipeline ready")
        return self._pipeline

    def _resolve_subject_image(self, inputs: Dict[str, Any], angle: str, yaw_degrees: int) -> Path:
        subject_image = str(inputs.get("subject_image", "")).strip()
        if subject_image:
            return Path(subject_image)
        subject_views = inputs["subject_views"]
        canonical = _yaw_to_angle(angle, yaw_degrees)
        return Path(subject_views[canonical])

    def _detect_garment_photo_type(self, garment_image: Image.Image) -> str:
        """Return 'flat-lay' or 'model' based on garment image characteristics."""
        if self.settings.garment_photo_type not in ("auto", ""):
            return self.settings.garment_photo_type

        img = garment_image.copy().resize((256, 256))
        arr = np.array(img, dtype=np.float32)

        edge_pixels = np.concatenate([
            arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1],
        ])
        edge_std = edge_pixels.std()

        corner_size = 32
        corners = np.concatenate([
            arr[:corner_size, :corner_size].reshape(-1, 3),
            arr[:corner_size, -corner_size:].reshape(-1, 3),
            arr[-corner_size:, :corner_size].reshape(-1, 3),
            arr[-corner_size:, -corner_size:].reshape(-1, 3),
        ])
        corner_std = corners.std()
        corner_mean = corners.mean()

        is_uniform_bg = edge_std < 40 and corner_std < 35
        is_bright_bg = corner_mean > 200

        if is_uniform_bg and is_bright_bg:
            self._logger.debug("Detected garment photo type: flat-lay (uniform bright bg)")
            return "flat-lay"
        elif is_uniform_bg:
            self._logger.debug("Detected garment photo type: flat-lay (uniform bg)")
            return "flat-lay"
        else:
            self._logger.debug("Detected garment photo type: model (complex bg)")
            return "model"

    def _pick_best(
        self, candidates: List[Image.Image], reference: Image.Image,
    ) -> Image.Image:
        """Select the candidate whose color distribution best matches the garment."""
        ref_hist = self._color_histogram(reference)
        best_img = candidates[0]
        best_score = -1.0
        for i, cand in enumerate(candidates):
            score = float(np.corrcoef(ref_hist, self._color_histogram(cand))[0, 1])
            self._logger.debug("Candidate %d histogram correlation: %.4f", i, score)
            if score > best_score:
                best_score = score
                best_img = cand
        self._logger.info(
            "Picked best candidate (score=%.4f) out of %d",
            best_score, len(candidates),
        )
        return best_img

    @staticmethod
    def _color_histogram(img: Image.Image, bins: int = 64) -> np.ndarray:
        """Compute a flattened, normalized RGB histogram."""
        arr = np.asarray(img.convert("RGB").resize((256, 256)), dtype=np.uint8)
        hist_r, _ = np.histogram(arr[:, :, 0], bins=bins, range=(0, 256))
        hist_g, _ = np.histogram(arr[:, :, 1], bins=bins, range=(0, 256))
        hist_b, _ = np.histogram(arr[:, :, 2], bins=bins, range=(0, 256))
        hist = np.concatenate([hist_r, hist_g, hist_b]).astype(np.float64)
        norm = hist.sum()
        if norm > 0:
            hist /= norm
        return hist

    def _resolve_cloth_image(self, inputs: Dict[str, Any], angle: str, yaw_degrees: int) -> Path:
        canonical = _yaw_to_angle(angle, yaw_degrees)
        if canonical == "back":
            return Path(inputs["garment_back"])
        return Path(inputs["garment_front"])


def _yaw_to_angle(angle: str, yaw_degrees: int) -> str:
    if angle in {"front", "left", "back", "right"}:
        return angle
    normalized = yaw_degrees % 360
    if normalized < 45 or normalized >= 315:
        return "front"
    if normalized < 135:
        return "left"
    if normalized < 225:
        return "back"
    return "right"
