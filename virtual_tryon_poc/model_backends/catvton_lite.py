from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from PIL import Image, ImageDraw

from virtual_tryon_poc.local_backend import BackendWorker
from virtual_tryon_poc.windows_torch import prepare_torch_dll_path


@dataclass(frozen=True)
class CatVTONLiteSettings:
    repo_root: Path
    base_model_path: str
    resume_path: str
    device: str
    mixed_precision: str
    width: int
    height: int
    num_inference_steps: int
    guidance_scale: float
    skip_safety_check: bool
    allow_tf32: bool
    output_format: str


class CatVTONLiteWorker(BackendWorker):
    def __init__(self, settings: Dict[str, Any], note: str = "") -> None:
        repo_root = Path(settings.get("repo_root", "third_party/CatVTON")).resolve()
        self.settings = CatVTONLiteSettings(
            repo_root=repo_root,
            base_model_path=str(settings.get("base_model_path", "booksforcharlie/stable-diffusion-inpainting")),
            resume_path=str(settings.get("resume_path", "zhengchong/CatVTON")),
            device=str(settings.get("device", "cuda")),
            mixed_precision=str(settings.get("mixed_precision", "fp16")),
            width=int(settings.get("width", 384)),
            height=int(settings.get("height", 512)),
            num_inference_steps=int(settings.get("num_inference_steps", 30)),
            guidance_scale=float(settings.get("guidance_scale", 2.5)),
            skip_safety_check=bool(settings.get("skip_safety_check", True)),
            allow_tf32=bool(settings.get("allow_tf32", True)),
            output_format=str(settings.get("output_format", "png")).lower(),
        )
        self.note = note
        self._pipeline = None
        self._torch = None
        self._import_error: str | None = None

    def health(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "mode": "catvton_lite",
            "repo_root": str(self.settings.repo_root),
            "device": self.settings.device,
            "mixed_precision": self.settings.mixed_precision,
            "resolution": f"{self.settings.width}x{self.settings.height}",
            "note": self.note or "CatVTON wrapper with heuristic masks for Windows/low-VRAM testing.",
        }
        try:
            self._ensure_imports()
            info["dependencies_ready"] = True
        except Exception as error:  # noqa: BLE001
            info["dependencies_ready"] = False
            info["error"] = str(error)
        return info

    def render(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        pipeline = self._get_pipeline()
        torch = self._torch
        if torch is None:
            raise RuntimeError("torch failed to initialize for CatVTONLiteWorker")

        request = payload["request"]
        inputs = payload["inputs"]
        angle = str(request["angle"])
        subject_image_path = self._resolve_subject_image(inputs, angle, int(request["yaw_degrees"]))
        cloth_image_path = self._resolve_cloth_image(inputs, angle, int(request["yaw_degrees"]))
        output_path = Path(request["output_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)

        person_image = Image.open(subject_image_path).convert("RGB")
        cloth_image = Image.open(cloth_image_path).convert("RGB")
        mask = self._build_heuristic_mask(
            size=person_image.size,
            category=str(payload.get("category", "upper")),
            layer=str(payload.get("layer", "upper")),
            angle=angle,
        )

        generator = None
        if self.settings.device == "cuda" and torch.cuda.is_available():
            generator = torch.Generator(device="cuda").manual_seed(int(request["seed"]))

        result = pipeline(
            image=person_image,
            condition_image=cloth_image,
            mask=mask,
            num_inference_steps=self.settings.num_inference_steps,
            guidance_scale=self.settings.guidance_scale,
            height=self.settings.height,
            width=self.settings.width,
            generator=generator,
        )[0]
        result.save(output_path)
        return {"ok": True, "output_path": str(output_path)}

    def _get_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline

        self._ensure_imports()
        torch = self._torch
        if torch is None:
            raise RuntimeError("torch is not available")
        weight_dtype = {
            "no": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }.get(self.settings.mixed_precision, torch.float16)

        pipeline_module = importlib.import_module("model.pipeline")
        pipeline_class = getattr(pipeline_module, "CatVTONPipeline")
        self._pipeline = pipeline_class(
            base_ckpt=self.settings.base_model_path,
            attn_ckpt=self.settings.resume_path,
            attn_ckpt_version="mix",
            weight_dtype=weight_dtype,
            device=self.settings.device,
            skip_safety_check=self.settings.skip_safety_check,
            use_tf32=self.settings.allow_tf32,
        )
        return self._pipeline

    def _ensure_imports(self) -> None:
        if self._import_error is not None:
            raise RuntimeError(self._import_error)
        if self._torch is not None:
            return
        if not self.settings.repo_root.exists():
            self._import_error = f"CatVTON repo not found: {self.settings.repo_root}"
            raise RuntimeError(self._import_error)

        repo_root = str(self.settings.repo_root)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        try:
            prepare_torch_dll_path(Path.cwd())
            self._torch = importlib.import_module("torch")
            importlib.import_module("diffusers")
            importlib.import_module("accelerate")
            importlib.import_module("transformers")
            importlib.import_module("huggingface_hub")
        except Exception as error:  # noqa: BLE001
            self._import_error = (
                "CatVTON dependencies are not installed or failed to import. "
                f"Original error: {error}"
            )
            raise RuntimeError(self._import_error) from error

    def _resolve_subject_image(self, inputs: Dict[str, Any], angle: str, yaw_degrees: int) -> Path:
        subject_image = str(inputs.get("subject_image", "")).strip()
        if subject_image:
            return Path(subject_image)
        subject_views = inputs["subject_views"]
        canonical_angle = _yaw_to_angle(angle, yaw_degrees)
        return Path(subject_views[canonical_angle])

    def _resolve_cloth_image(self, inputs: Dict[str, Any], angle: str, yaw_degrees: int) -> Path:
        canonical_angle = _yaw_to_angle(angle, yaw_degrees)
        if canonical_angle == "back":
            return Path(inputs["garment_back"])
        return Path(inputs["garment_front"])

    def _build_heuristic_mask(self, size: tuple[int, int], category: str, layer: str, angle: str) -> Image.Image:
        width, height = size
        mask = Image.new("L", size, color=0)
        draw = ImageDraw.Draw(mask)
        layer_normalized = _resolve_mask_type(category, layer)

        torso_left = int(width * (0.28 if angle in {"front", "back"} else 0.34))
        torso_right = int(width * (0.72 if angle in {"front", "back"} else 0.66))
        torso_top = int(height * 0.18)
        torso_bottom = int(height * 0.62)

        if layer_normalized in {"upper", "overall", "outer"}:
            draw.rounded_rectangle(
                [torso_left, torso_top, torso_right, torso_bottom],
                radius=max(8, width // 18),
                fill=255,
            )
            if angle in {"front", "back"}:
                arm_width = max(10, width // 10)
                draw.rounded_rectangle(
                    [torso_left - arm_width, int(height * 0.24), torso_left + arm_width // 2, int(height * 0.62)],
                    radius=max(8, width // 22),
                    fill=255,
                )
                draw.rounded_rectangle(
                    [torso_right - arm_width // 2, int(height * 0.24), torso_right + arm_width, int(height * 0.62)],
                    radius=max(8, width // 22),
                    fill=255,
                )

        if layer_normalized in {"lower", "overall"}:
            leg_left = int(width * 0.34)
            leg_right = int(width * 0.66)
            hip_top = int(height * 0.54)
            hip_bottom = int(height * 0.92)
            draw.rounded_rectangle(
                [leg_left, hip_top, leg_right, hip_bottom],
                radius=max(8, width // 20),
                fill=255,
            )

        return mask


def _resolve_mask_type(category: str, layer: str) -> str:
    category_value = category.lower()
    layer_value = layer.lower()
    if category_value in {"pants", "jeans", "shorts", "skirt"} or layer_value == "lower":
        return "lower"
    if category_value in {"dress", "jumpsuit"} or layer_value == "full_body":
        return "overall"
    if layer_value == "outerwear":
        return "outer"
    return "upper"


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
