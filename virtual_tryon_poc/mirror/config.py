from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict


@dataclass(frozen=True)
class ModelPaths:
    base_model: str = "Lykon/dreamshaper-8-inpainting"
    controlnet: str = "lllyasviel/control_v11p_sd15_openpose"
    ip_adapter_repo: str = "h94/IP-Adapter"
    ip_adapter_subfolder: str = "models"
    ip_adapter_weight: str = "ip-adapter-plus_sd15.bin"
    lcm_lora_repo: str = "latent-consistency/lcm-lora-sdv1-5"


@dataclass(frozen=True)
class InferenceSettings:
    width: int = 512
    height: int = 512
    num_inference_steps: int = 4
    guidance_scale: float = 1.5
    controlnet_conditioning_scale: float = 0.7
    ip_adapter_scale: float = 0.8
    strength: float = 0.95
    mask_dilate_px: int = 12
    mask_feather_px: int = 8


@dataclass(frozen=True)
class RuntimeSettings:
    device: str = "cuda"
    dtype: str = "float16"
    enable_xformers: bool = True
    compile_unet: bool = False
    cache_dir: str = "./weights/mirror"
    target_fps: int = 12
    drop_frames_when_busy: bool = True
    max_pending_frames: int = 1


@dataclass(frozen=True)
class MirrorBackendConfig:
    host: str = "127.0.0.1"
    port: int = 8190
    pipeline_kind: str = "sd15_lcm"   # "sd15_lcm" (legacy) | "sdxl_turbo"
    models: ModelPaths = field(default_factory=ModelPaths)
    inference: InferenceSettings = field(default_factory=InferenceSettings)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings)
    note: str = ""


def _from_dict(cls, data: Dict[str, Any]):
    """Permissive dataclass loader: ignore unknown keys, fill defaults."""
    if not data:
        return cls()
    fields = {f.name for f in cls.__dataclass_fields__.values()}
    return cls(**{k: v for k, v in data.items() if k in fields})


def load_config(path: Path) -> MirrorBackendConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    # Auto-detect pipeline kind from base_model name when not given
    # explicitly.
    auto_kind = "sd15_lcm"
    base = (raw.get("models") or {}).get("base_model", "").lower()
    if "sdxl" in base or "turbo" in base:
        auto_kind = "sdxl_turbo"
    return MirrorBackendConfig(
        host=raw.get("host", "127.0.0.1"),
        port=int(raw.get("port", 8190)),
        pipeline_kind=raw.get("pipeline_kind", auto_kind),
        models=_from_dict(ModelPaths, raw.get("models", {})),
        inference=_from_dict(InferenceSettings, raw.get("inference", {})),
        runtime=_from_dict(RuntimeSettings, raw.get("runtime", {})),
        note=raw.get("note", ""),
    )
