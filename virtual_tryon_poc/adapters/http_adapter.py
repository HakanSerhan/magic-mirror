from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, List

from virtual_tryon_poc.adapters.base import TryOnAdapter
from virtual_tryon_poc.domain import ConsistencyPlan, OrbitRenderRequest, RenderedArtifact, StagedInputs, ViewRenderRequest


class LocalHttpAdapter(TryOnAdapter):
    def __init__(self, base_url: str, category: str, layer: str, timeout_seconds: float = 900.0, high_quality: bool = False) -> None:
        self.base_url = base_url.rstrip("/")
        self.category = category
        self.layer = layer
        self.timeout_seconds = timeout_seconds
        self.high_quality = high_quality

    def render_views(
        self,
        plan: ConsistencyPlan,
        staged: StagedInputs,
        requests: Iterable[ViewRenderRequest],
    ) -> List[RenderedArtifact]:
        artifacts: List[RenderedArtifact] = []
        for request in requests:
            output_path = self._invoke(
                plan=plan,
                staged=staged,
                request_kind="view",
                output_path=request.output_path,
                angle=request.angle,
                yaw_degrees=request.yaw_degrees,
                seed=request.seed,
                frame_index=-1,
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                subject_image=request.subject_image,
            )
            artifacts.append(
                RenderedArtifact(
                    kind="view",
                    path=output_path,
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
            output_path = self._invoke(
                plan=plan,
                staged=staged,
                request_kind="orbit",
                output_path=request.output_path,
                angle="orbit",
                yaw_degrees=request.yaw_degrees,
                seed=request.seed,
                frame_index=request.frame_index,
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                subject_image=None,
            )
            artifacts.append(RenderedArtifact(kind="orbit", path=output_path, yaw_degrees=request.yaw_degrees))
        return artifacts

    def _invoke(
        self,
        plan: ConsistencyPlan,
        staged: StagedInputs,
        request_kind: str,
        output_path: Path,
        angle: str,
        yaw_degrees: int,
        seed: int,
        frame_index: int,
        prompt: str,
        negative_prompt: str,
        subject_image: Path | None,
    ) -> Path:
        payload = {
            "request_kind": request_kind,
            "job_id": plan.job_id,
            "garment_id": plan.garment_id,
            "subject_id": plan.subject_id,
            "category": self.category,
            "layer": self.layer,
            "high_quality": getattr(self, "high_quality", False),
            "plan": {
                "job_id": plan.job_id,
                "garment_id": plan.garment_id,
                "subject_id": plan.subject_id,
                "palette_hex": plan.palette_hex,
                "accent_hex": plan.accent_hex,
                "neutral_hex": plan.neutral_hex,
                "prompt_prefix": plan.prompt_prefix,
                "negative_prompt": plan.negative_prompt,
                "base_seed": plan.base_seed,
                "orbit_frames": plan.orbit_frames,
            },
            "inputs": {
                "subject_views": {key: str(value) for key, value in staged.subject_views.items()},
                "garment_front": str(staged.garment_front),
                "garment_back": str(staged.garment_back),
                "subject_image": str(subject_image) if subject_image else "",
            },
            "request": {
                "output_path": str(output_path),
                "angle": angle,
                "yaw_degrees": yaw_degrees,
                "seed": seed,
                "frame_index": frame_index,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
            },
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=f"{self.base_url}/render",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"local_http backend returned HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"local_http backend unavailable at {self.base_url}: {error.reason}") from error

        if not response_payload.get("ok"):
            raise RuntimeError(response_payload.get("error", "local_http backend failed"))
        returned_output = Path(response_payload.get("output_path", str(output_path)))
        if not returned_output.exists():
            raise RuntimeError(f"local_http backend did not create output: {returned_output}")
        return returned_output
