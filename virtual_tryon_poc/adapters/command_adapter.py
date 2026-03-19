from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable, List

from virtual_tryon_poc.adapters.base import TryOnAdapter
from virtual_tryon_poc.domain import ConsistencyPlan, OrbitRenderRequest, RenderedArtifact, StagedInputs, ViewRenderRequest


class CommandAdapter(TryOnAdapter):
    def __init__(
        self,
        command_template: List[str],
        orbit_template: List[str] | None = None,
        *,
        category: str,
        layer: str,
    ) -> None:
        if not command_template:
            raise ValueError("command_template must not be empty")
        self.command_template = command_template
        self.orbit_template = orbit_template or command_template
        self.category = category
        self.layer = layer

    def render_views(
        self,
        plan: ConsistencyPlan,
        staged: StagedInputs,
        requests: Iterable[ViewRenderRequest],
    ) -> List[RenderedArtifact]:
        artifacts: List[RenderedArtifact] = []
        for request in requests:
            self._run(
                self.command_template,
                plan,
                staged,
                output_path=request.output_path,
                angle=request.angle,
                yaw=request.yaw_degrees,
                seed=request.seed,
                frame_index=-1,
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                subject_image=request.subject_image,
            )
            artifacts.append(
                RenderedArtifact(
                    kind="view",
                    path=request.output_path,
                    angle=request.angle,
                    yaw_degrees=request.yaw_degrees,
                )
            )
        return artifacts

    def render_orbit(
        self,
        plan: ConsistencyPlan,
        staged: StagedInputs,
        requests: Iterable[OrbitRenderRequest],
    ) -> List[RenderedArtifact]:
        artifacts: List[RenderedArtifact] = []
        for request in requests:
            self._run(
                self.orbit_template,
                plan,
                staged,
                output_path=request.output_path,
                angle="orbit",
                yaw=request.yaw_degrees,
                seed=request.seed,
                frame_index=request.frame_index,
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                subject_image=None,
            )
            artifacts.append(RenderedArtifact(kind="orbit", path=request.output_path, yaw_degrees=request.yaw_degrees))
        return artifacts

    def _run(
        self,
        template: List[str],
        plan: ConsistencyPlan,
        staged: StagedInputs,
        output_path: Path,
        angle: str,
        yaw: int,
        seed: int,
        frame_index: int,
        prompt: str,
        negative_prompt: str,
        subject_image: Path | None,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        replacements = {
            "job_id": plan.job_id,
            "garment_id": plan.garment_id,
            "subject_id": plan.subject_id,
            "category": self.category,
            "layer": self.layer,
            "garment_front": str(staged.garment_front),
            "garment_back": str(staged.garment_back),
            "subject_image": str(subject_image) if subject_image else "",
            "subject_front": str(staged.subject_views["front"]),
            "subject_left": str(staged.subject_views["left"]),
            "subject_back": str(staged.subject_views["back"]),
            "subject_right": str(staged.subject_views["right"]),
            "output": str(output_path),
            "angle": angle,
            "yaw": str(yaw),
            "seed": str(seed),
            "frame_index": str(frame_index),
            "palette_hex": plan.palette_hex,
            "accent_hex": plan.accent_hex,
            "neutral_hex": plan.neutral_hex,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
        }
        command = [part.format(**replacements) for part in template]
        subprocess.run(command, check=True)
