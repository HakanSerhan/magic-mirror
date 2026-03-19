from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List

from virtual_tryon_poc.domain import (
    ConsistencyPlan,
    JobSpec,
    ORBIT_ANGLES,
    OrbitRenderRequest,
    REQUIRED_VIEWS,
    StagedInputs,
    ViewRenderRequest,
)


VIEW_TO_YAW = {
    "front": 0,
    "left": 90,
    "back": 180,
    "right": 270,
}


def _sha1_for_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _hash_to_palette(seed_text: str) -> tuple[str, str, str]:
    base = int(hashlib.sha1(seed_text.encode("utf-8")).hexdigest()[:6], 16)
    hue = base % 360
    accent_hue = (hue + 27) % 360
    neutral_hue = (hue + 180) % 360
    return _hsl_to_hex(hue, 62, 48), _hsl_to_hex(accent_hue, 74, 56), _hsl_to_hex(neutral_hue, 14, 22)


def _hsl_to_hex(hue: int, saturation: int, lightness: int) -> str:
    sat = saturation / 100.0
    light = lightness / 100.0
    chroma = (1 - abs(2 * light - 1)) * sat
    h_prime = hue / 60.0
    secondary = chroma * (1 - abs(h_prime % 2 - 1))

    red = green = blue = 0.0
    if 0 <= h_prime < 1:
        red, green = chroma, secondary
    elif 1 <= h_prime < 2:
        red, green = secondary, chroma
    elif 2 <= h_prime < 3:
        green, blue = chroma, secondary
    elif 3 <= h_prime < 4:
        green, blue = secondary, chroma
    elif 4 <= h_prime < 5:
        red, blue = secondary, chroma
    else:
        red, blue = chroma, secondary

    match = light - chroma / 2
    red = int((red + match) * 255)
    green = int((green + match) * 255)
    blue = int((blue + match) * 255)
    return f"#{red:02x}{green:02x}{blue:02x}"


def _normalize_regions(regions: Iterable[str], layer: str) -> List[str]:
    values = {region.strip().lower() for region in regions if region.strip()}
    if values:
        return sorted(values)
    if layer == "lower":
        return ["lower"]
    if layer == "full_body":
        return ["upper", "lower"]
    return ["upper"]


def build_consistency_plan(job: JobSpec, staged: StagedInputs) -> ConsistencyPlan:
    garment_front_hash = _sha1_for_file(staged.garment_front)
    garment_back_hash = _sha1_for_file(staged.garment_back)
    subject_hash = hashlib.sha1()
    for view in REQUIRED_VIEWS:
        if view in staged.subject_views:
            subject_hash.update(_sha1_for_file(staged.subject_views[view]).encode("utf-8"))

    garment_basis = "|".join(
        [
            job.garment.category.lower(),
            job.garment.layer.lower(),
            garment_front_hash,
            garment_back_hash,
            job.garment.style_notes.strip().lower(),
            job.garment.fit_notes.strip().lower(),
        ]
    )
    garment_id = hashlib.sha1(garment_basis.encode("utf-8")).hexdigest()[:16]
    subject_id = subject_hash.hexdigest()[:16]
    palette_hex, accent_hex, neutral_hex = _hash_to_palette(garment_id)

    target_regions = ", ".join(_normalize_regions(job.garment.target_regions, job.garment.layer))
    prompt_prefix = (
        f"garment_id={garment_id}; category={job.garment.category}; layer={job.garment.layer}; "
        f"regions={target_regions}; style={job.garment.style_notes or 'clean product transfer'}; "
        f"fit={job.garment.fit_notes or 'preserve natural drape'}; "
        f"color_lock={palette_hex}; preserve garment identity across all views"
    )
    negative_prompt = (
        "do not alter garment length, logo placement, seam placement, sleeve count, "
        "or front/back identity; avoid asymmetric drift between views"
    )

    frame_count = int(job.adapter.settings.get("frame_count", str(len(ORBIT_ANGLES))))
    frame_count = max(4, frame_count)

    base_seed = int(garment_id[:8], 16)
    return ConsistencyPlan(
        job_id="",
        garment_id=garment_id,
        subject_id=subject_id,
        palette_hex=palette_hex,
        accent_hex=accent_hex,
        neutral_hex=neutral_hex,
        prompt_prefix=prompt_prefix,
        negative_prompt=negative_prompt,
        base_seed=base_seed,
        orbit_frames=frame_count,
    )


def attach_job_id(plan: ConsistencyPlan, job_id: str) -> ConsistencyPlan:
    return ConsistencyPlan(
        job_id=job_id,
        garment_id=plan.garment_id,
        subject_id=plan.subject_id,
        palette_hex=plan.palette_hex,
        accent_hex=plan.accent_hex,
        neutral_hex=plan.neutral_hex,
        prompt_prefix=plan.prompt_prefix,
        negative_prompt=plan.negative_prompt,
        base_seed=plan.base_seed,
        orbit_frames=plan.orbit_frames,
    )


def build_view_requests(
    plan: ConsistencyPlan,
    staged: StagedInputs,
    views_root: Path,
    output_extension: str = ".svg",
) -> List[ViewRenderRequest]:
    requests: List[ViewRenderRequest] = []
    for index, angle in enumerate(REQUIRED_VIEWS):
        if angle not in staged.subject_views:
            continue
        requests.append(
            ViewRenderRequest(
                angle=angle,
                yaw_degrees=VIEW_TO_YAW[angle],
                subject_image=staged.subject_views[angle],
                output_path=views_root / f"{angle}{output_extension}",
                prompt=f"{plan.prompt_prefix}; target_view={angle}; yaw={VIEW_TO_YAW[angle]}",
                negative_prompt=plan.negative_prompt,
                seed=plan.base_seed + index,
            )
        )
    return requests


def build_orbit_requests(
    plan: ConsistencyPlan,
    orbit_root: Path,
    output_extension: str = ".svg",
) -> List[OrbitRenderRequest]:
    if plan.orbit_frames == len(ORBIT_ANGLES):
        yaws = list(ORBIT_ANGLES)
    else:
        step = 360 / plan.orbit_frames
        yaws = [int(round(index * step)) % 360 for index in range(plan.orbit_frames)]

    requests: List[OrbitRenderRequest] = []
    for index, yaw in enumerate(yaws):
        requests.append(
            OrbitRenderRequest(
                frame_index=index,
                yaw_degrees=yaw,
                output_path=orbit_root / f"frame_{index:02d}{output_extension}",
                prompt=f"{plan.prompt_prefix}; orbit_frame={index}; yaw={yaw}",
                negative_prompt=plan.negative_prompt,
                seed=plan.base_seed + 100 + index,
            )
        )
    return requests


def build_manifest_payload(job: JobSpec, plan: ConsistencyPlan, run_root: Path) -> Dict[str, object]:
    return {
        "job_name": job.job_name,
        "job_id": plan.job_id,
        "run_root": str(run_root),
        "adapter": {
            "kind": job.adapter.kind,
            "settings": dict(job.adapter.settings),
        },
        "garment": {
            "category": job.garment.category,
            "layer": job.garment.layer,
            "style_notes": job.garment.style_notes,
            "fit_notes": job.garment.fit_notes,
            "target_regions": job.garment.target_regions,
        },
        "consistency": {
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
    }
