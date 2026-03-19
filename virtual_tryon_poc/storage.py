from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict

from virtual_tryon_poc.domain import AdapterConfig, GarmentInput, JobSpec, REQUIRED_VIEWS, StagedInputs


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def load_job_spec(job_path: Path) -> JobSpec:
    payload = json.loads(job_path.read_text(encoding="utf-8"))
    base_dir = job_path.parent.resolve()

    subject_views = {
        view: _resolve_path(base_dir, payload["subject_views"][view])
        for view in REQUIRED_VIEWS
    }

    garment_payload = payload["garment"]
    garment = GarmentInput(
        front_image=_resolve_path(base_dir, garment_payload["front_image"]),
        back_image=_resolve_path(base_dir, garment_payload["back_image"]),
        category=garment_payload["category"],
        layer=garment_payload["layer"],
        style_notes=garment_payload.get("style_notes", ""),
        fit_notes=garment_payload.get("fit_notes", ""),
        target_regions=list(garment_payload.get("target_regions", [])),
    )

    adapter_payload = payload.get("adapter", {})
    adapter = AdapterConfig(
        kind=adapter_payload.get("kind", "mock_svg"),
        settings={str(key): str(value) for key, value in adapter_payload.get("settings", {}).items()},
    )

    output_root = _resolve_path(base_dir, payload.get("output_root", "runs"))
    return JobSpec(
        job_name=payload["job_name"],
        output_root=output_root,
        subject_views=subject_views,
        garment=garment,
        adapter=adapter,
    )


def validate_job_spec(job: JobSpec) -> None:
    missing_views = [view for view in REQUIRED_VIEWS if view not in job.subject_views]
    if missing_views:
        raise ValueError(f"Missing required subject views: {', '.join(missing_views)}")

    for view, path in job.subject_views.items():
        if not path.exists():
            raise FileNotFoundError(f"Subject view '{view}' not found: {path}")

    if not job.garment.front_image.exists():
        raise FileNotFoundError(f"Garment front image not found: {job.garment.front_image}")
    if not job.garment.back_image.exists():
        raise FileNotFoundError(f"Garment back image not found: {job.garment.back_image}")


def _update_digest_with_file(digest: Any, path: Path) -> None:
    digest.update(path.name.encode("utf-8"))
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)


def build_job_id(job: JobSpec) -> str:
    digest = hashlib.sha1()
    digest.update(job.job_name.encode("utf-8"))
    digest.update(job.garment.category.encode("utf-8"))
    digest.update(job.garment.layer.encode("utf-8"))
    digest.update(job.garment.style_notes.encode("utf-8"))
    digest.update(job.garment.fit_notes.encode("utf-8"))
    for region in sorted(job.garment.target_regions):
        digest.update(region.encode("utf-8"))
    digest.update(job.adapter.kind.encode("utf-8"))
    for key, value in sorted(job.adapter.settings.items()):
        digest.update(key.encode("utf-8"))
        digest.update(value.encode("utf-8"))
    for view in REQUIRED_VIEWS:
        digest.update(view.encode("utf-8"))
        _update_digest_with_file(digest, job.subject_views[view])
    _update_digest_with_file(digest, job.garment.front_image)
    _update_digest_with_file(digest, job.garment.back_image)
    return digest.hexdigest()[:12]


def stage_inputs(job: JobSpec, run_root: Path) -> StagedInputs:
    inputs_root = run_root / "inputs"
    subject_root = inputs_root / "subject"
    garment_root = inputs_root / "garment"
    subject_root.mkdir(parents=True, exist_ok=True)
    garment_root.mkdir(parents=True, exist_ok=True)

    staged_subject_views: Dict[str, Path] = {}
    for view, source_path in job.subject_views.items():
        destination = subject_root / f"{view}{source_path.suffix.lower()}"
        shutil.copy2(source_path, destination)
        staged_subject_views[view] = destination

    garment_front = garment_root / f"front{job.garment.front_image.suffix.lower()}"
    garment_back = garment_root / f"back{job.garment.back_image.suffix.lower()}"
    shutil.copy2(job.garment.front_image, garment_front)
    shutil.copy2(job.garment.back_image, garment_back)

    return StagedInputs(
        root=inputs_root,
        subject_views=staged_subject_views,
        garment_front=garment_front,
        garment_back=garment_back,
    )


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
