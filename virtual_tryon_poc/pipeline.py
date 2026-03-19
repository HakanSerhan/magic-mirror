from __future__ import annotations

import shlex
import time
from typing import Callable, Optional

from virtual_tryon_poc.adapters.base import TryOnAdapter
from virtual_tryon_poc.adapters.command_adapter import CommandAdapter
from virtual_tryon_poc.adapters.http_adapter import LocalHttpAdapter
from virtual_tryon_poc.adapters.mock_svg import MockSvgAdapter
from virtual_tryon_poc.consistency import (
    attach_job_id,
    build_consistency_plan,
    build_manifest_payload,
    build_orbit_requests,
    build_view_requests,
)
from virtual_tryon_poc.domain import JobResult, JobSpec, RenderedArtifact
from virtual_tryon_poc.storage import build_job_id, stage_inputs, validate_job_spec, write_json
from virtual_tryon_poc.templates import render_index_html, render_orbit_html

ProgressCallback = Optional[Callable[[int, int, str, float], None]]


def _split_command_template(raw_command: str) -> list[str]:
    parts = shlex.split(raw_command, posix=False)
    normalized: list[str] = []
    for part in parts:
        if len(part) >= 2 and part[0] == part[-1] == '"':
            normalized.append(part[1:-1])
        else:
            normalized.append(part)
    return normalized


def resolve_adapter(job: JobSpec) -> TryOnAdapter:
    if job.adapter.kind == "mock_svg":
        return MockSvgAdapter(category=job.garment.category, layer=job.garment.layer)
    if job.adapter.kind == "command":
        raw_command = job.adapter.settings.get("command", "").strip()
        if not raw_command:
            raise ValueError("command adapter requires adapter.settings.command")
        command_template = _split_command_template(raw_command)
        raw_orbit = job.adapter.settings.get("orbit_command", "").strip()
        orbit_template = _split_command_template(raw_orbit) if raw_orbit else None
        return CommandAdapter(
            command_template=command_template,
            orbit_template=orbit_template,
            category=job.garment.category,
            layer=job.garment.layer,
        )
    if job.adapter.kind == "local_http":
        base_url = job.adapter.settings.get("base_url", "").strip()
        if not base_url:
            raise ValueError("local_http adapter requires adapter.settings.base_url")
        timeout_seconds = float(job.adapter.settings.get("timeout_seconds", "900"))
        high_quality = job.adapter.settings.get("high_quality", "").lower() in ("true", "1", "yes")
        return LocalHttpAdapter(
            base_url=base_url,
            category=job.garment.category,
            layer=job.garment.layer,
            timeout_seconds=timeout_seconds,
            high_quality=high_quality,
        )
    raise ValueError(f"Unknown adapter kind: {job.adapter.kind}")


def resolve_output_extension(job: JobSpec) -> str:
    raw_value = job.adapter.settings.get("output_format", "").strip().lower()
    if not raw_value:
        return ".svg" if job.adapter.kind == "mock_svg" else ".png"
    value = raw_value if raw_value.startswith(".") else f".{raw_value}"
    if value not in {".svg", ".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError(f"Unsupported output_format: {raw_value}")
    if job.adapter.kind == "mock_svg" and value != ".svg":
        raise ValueError("mock_svg adapter only supports output_format=svg")
    return value


def _render_views_with_progress(
    adapter: TryOnAdapter,
    plan,
    staged,
    requests,
    total: int,
    done: int,
    job_start: float,
    progress_cb: ProgressCallback,
):
    """Render views one-by-one, calling *progress_cb* after each."""
    all_requests = list(requests)
    artifacts: list[RenderedArtifact] = []
    for req in all_requests:
        one = adapter.render_views(plan, staged, [req])
        artifacts.extend(one)
        done += 1
        if progress_cb:
            progress_cb(done, total, f"view {req.angle}", time.monotonic() - job_start)
    return artifacts, done


def _render_orbit_with_progress(
    adapter: TryOnAdapter,
    plan,
    staged,
    requests,
    total: int,
    done: int,
    job_start: float,
    progress_cb: ProgressCallback,
):
    """Render orbit frames one-by-one, calling *progress_cb* after each."""
    all_requests = list(requests)
    artifacts: list[RenderedArtifact] = []
    for req in all_requests:
        one = adapter.render_orbit(plan, staged, [req])
        artifacts.extend(one)
        done += 1
        if progress_cb:
            progress_cb(done, total, f"orbit frame {req.frame_index}", time.monotonic() - job_start)
    return artifacts, done


def run_job(
    job: JobSpec,
    progress_callback: ProgressCallback = None,
    skip_orbit: bool = False,
    only_views: list[str] | None = None,
) -> JobResult:
    validate_job_spec(job)
    job_id = build_job_id(job)
    run_root = job.output_root / job_id
    run_root.mkdir(parents=True, exist_ok=True)

    staged = stage_inputs(job, run_root)
    plan = attach_job_id(build_consistency_plan(job, staged), job_id)

    views_root = run_root / "views"
    orbit_root = run_root / "orbit"
    adapter = resolve_adapter(job)
    output_extension = resolve_output_extension(job)
    view_requests = build_view_requests(plan, staged, views_root, output_extension=output_extension)
    if only_views:
        view_requests = [r for r in view_requests if r.angle in only_views]
    orbit_requests = [] if skip_orbit else build_orbit_requests(plan, orbit_root, output_extension=output_extension)

    total = len(view_requests) + len(orbit_requests)
    job_start = time.monotonic()
    if progress_callback:
        progress_callback(0, total, "preparing renders", 0.0)

    view_artifacts, done = _render_views_with_progress(
        adapter, plan, staged, view_requests, total, 0, job_start, progress_callback,
    )

    orbit_artifacts: list[RenderedArtifact] = []
    if not skip_orbit:
        orbit_artifacts, _ = _render_orbit_with_progress(
            adapter, plan, staged, orbit_requests, total, done, job_start, progress_callback,
        )

    manifest_path = run_root / "manifest.json"
    write_json(manifest_path, build_manifest_payload(job, plan, run_root))

    result = JobResult(
        job_id=job_id,
        run_root=run_root,
        manifest_path=manifest_path,
        index_path=run_root / "index.html",
        orbit_preview_path=run_root / "orbit.html",
        adapter_kind=job.adapter.kind,
        output_format=output_extension.lstrip("."),
        view_artifacts=view_artifacts,
        orbit_artifacts=orbit_artifacts,
    )
    result.index_path.write_text(render_index_html(result), encoding="utf-8")
    result.orbit_preview_path.write_text(render_orbit_html(result), encoding="utf-8")
    return result
