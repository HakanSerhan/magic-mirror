from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


REQUIRED_VIEWS = ("front", "left", "back", "right")
ORBIT_ANGLES = tuple(range(0, 360, 30))


@dataclass(frozen=True)
class GarmentInput:
    front_image: Path
    back_image: Path
    category: str
    layer: str
    style_notes: str = ""
    fit_notes: str = ""
    target_regions: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class AdapterConfig:
    kind: str = "mock_svg"
    settings: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class JobSpec:
    job_name: str
    output_root: Path
    subject_views: Dict[str, Path]
    garment: GarmentInput
    adapter: AdapterConfig = field(default_factory=AdapterConfig)


@dataclass(frozen=True)
class StagedInputs:
    root: Path
    subject_views: Dict[str, Path]
    garment_front: Path
    garment_back: Path


@dataclass(frozen=True)
class ConsistencyPlan:
    job_id: str
    garment_id: str
    subject_id: str
    palette_hex: str
    accent_hex: str
    neutral_hex: str
    prompt_prefix: str
    negative_prompt: str
    base_seed: int
    orbit_frames: int


@dataclass(frozen=True)
class ViewRenderRequest:
    angle: str
    yaw_degrees: int
    subject_image: Path
    output_path: Path
    prompt: str
    negative_prompt: str
    seed: int


@dataclass(frozen=True)
class OrbitRenderRequest:
    frame_index: int
    yaw_degrees: int
    output_path: Path
    prompt: str
    negative_prompt: str
    seed: int


@dataclass(frozen=True)
class RenderedArtifact:
    kind: str
    path: Path
    angle: str | None = None
    yaw_degrees: int | None = None


@dataclass(frozen=True)
class JobResult:
    job_id: str
    run_root: Path
    manifest_path: Path
    index_path: Path
    orbit_preview_path: Path
    adapter_kind: str
    output_format: str
    view_artifacts: List[RenderedArtifact]
    orbit_artifacts: List[RenderedArtifact]
