from __future__ import annotations

import cgi
import html
import json
import logging
import re
import shutil
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

from virtual_tryon_poc.domain import AdapterConfig, GarmentInput, JobSpec
from virtual_tryon_poc.mirror.library import (
    BakeProgress,
    bake_garment,
    garment_id_for,
    is_baked,
    library_payload_by_id,
)
from virtual_tryon_poc.mirror.reference import reference_to_dict, render_reference
from virtual_tryon_poc.mirror.templates import render_mirror_page
from virtual_tryon_poc.pipeline import run_job
from virtual_tryon_poc.storage import build_job_id
from virtual_tryon_poc.templates import render_app_shell, render_upload_form

_log = logging.getLogger(__name__)

_running_jobs: Dict[str, Dict[str, Any]] = {}
_running_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1)

# Mirror library bake jobs (separate from regular render jobs).
_bake_jobs: Dict[str, Dict[str, Any]] = {}
_bake_lock = threading.Lock()
_bake_executor = ThreadPoolExecutor(max_workers=1)

_RERUN_RE = re.compile(r"^/api/jobs/([a-f0-9]+)/rerun$")

_CATEGORY_ORDER = {"bottoms": 0, "tops": 1, "one-pieces": 2}

_DEBUG_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Debug</title></head>
<body style="font-family:monospace;padding:20px">
<h2>Magic Mirror Debug</h2>
<pre id="log"></pre>
<script>
var L=document.getElementById('log');
function log(m){L.textContent+=m+'\\n';}
log('JS engine OK');
log('User agent: '+navigator.userAgent);

fetch('/api/jobs').then(function(r){return r.json();}).then(function(d){
  log('API /api/jobs: OK, '+d.length+' jobs');
}).catch(function(e){log('API /api/jobs FAILED: '+e);});

fetch('/api/backend/health').then(function(r){return r.json();}).then(function(d){
  log('API /api/backend/health: reachable='+d.reachable);
}).catch(function(e){log('API /api/backend/health FAILED: '+e);});

fetch('/api/jobs/running').then(function(r){return r.json();}).then(function(d){
  log('API /api/jobs/running: OK, '+d.length+' jobs');
}).catch(function(e){log('API /api/jobs/running FAILED: '+e);});

log('Testing onclick...');
var btn=document.createElement('button');
btn.textContent='Click Me';
btn.onclick=function(){log('CLICK WORKS!');};
document.body.appendChild(btn);

log('Testing navigate function...');
try{
  function navigate(p){log('navigate called with: '+p);}
  log('navigate function defined OK');
}catch(e){log('navigate FAILED: '+e);}

setTimeout(function(){log('setTimeout works (async OK)');},500);
</script>
</body></html>"""


def _detect_garment_category(image_path: Path) -> str:
    """Guess tops/bottoms/one-pieces from garment image shape and content."""
    from PIL import Image
    import numpy as np

    img = Image.open(image_path).convert("RGBA")
    w, h = img.size
    ratio = h / w

    arr = np.array(img)
    if arr.shape[2] == 4:
        alpha = arr[:, :, 3]
        has_alpha = alpha.min() < 200
    else:
        has_alpha = False

    if has_alpha:
        mask = alpha > 128
        rows_with_content = mask.any(axis=1)
        if rows_with_content.any():
            first_row = int(np.argmax(rows_with_content))
            last_row = int(h - 1 - np.argmax(rows_with_content[::-1]))
            content_height = last_row - first_row
            content_center = (first_row + last_row) / 2 / h
        else:
            content_height = h
            content_center = 0.5
    else:
        rgb = np.array(img.convert("RGB"), dtype=np.float32)
        corners = np.concatenate([
            rgb[:16, :16].reshape(-1, 3),
            rgb[:16, -16:].reshape(-1, 3),
            rgb[-16:, :16].reshape(-1, 3),
            rgb[-16:, -16:].reshape(-1, 3),
        ])
        bg_color = corners.mean(axis=0)
        diff = np.abs(rgb - bg_color).mean(axis=2)
        mask = diff > 30
        rows_with_content = mask.any(axis=1)
        if rows_with_content.any():
            first_row = int(np.argmax(rows_with_content))
            last_row = int(h - 1 - np.argmax(rows_with_content[::-1]))
            content_height = last_row - first_row
            content_center = (first_row + last_row) / 2 / h
        else:
            content_height = h
            content_center = 0.5

    content_ratio = content_height / max(w, 1)

    if content_ratio > 2.0 or ratio > 2.0:
        return "one-pieces"
    if content_center > 0.6:
        return "bottoms"
    if content_center < 0.45 and content_ratio < 1.3:
        return "tops"

    if ratio > 1.5:
        return "one-pieces"
    return "tops"


def _update_progress(job_id: str, completed: int, total: int, step: str, elapsed: float) -> None:
    with _running_lock:
        entry = _running_jobs.get(job_id)
        if entry:
            entry["completed"] = completed
            entry["total"] = total
            entry["current_step"] = step
            entry["elapsed_seconds"] = round(elapsed, 1)


def _run_job_async(job: JobSpec, job_id: str, upload_root: Path | None) -> None:
    import time as _time
    wall_start = _time.monotonic()
    try:
        result = run_job(
            job,
            progress_callback=lambda done, total, step, elapsed: _update_progress(job_id, done, total, step, elapsed),
        )
        wall_elapsed = round(_time.monotonic() - wall_start, 1)
        with _running_lock:
            entry = _running_jobs.get(job_id)
            if entry:
                entry["status"] = "done"
                entry["completed"] = entry["total"]
                entry["current_step"] = "complete"
                entry["elapsed_seconds"] = wall_elapsed
                entry["result_job_id"] = job_id

        timing_path = result.run_root / "timing.json"
        timing_path.write_text(
            json.dumps({"elapsed_seconds": wall_elapsed, "total_renders": entry["total"] if entry else 0, "job_type": "4-side"}),
            encoding="utf-8",
        )
    except Exception as exc:
        _log.exception("Background job %s failed", job_id)
        with _running_lock:
            entry = _running_jobs.get(job_id)
            if entry:
                entry["status"] = "error"
                entry["current_step"] = str(exc)[:200]
    finally:
        if upload_root is not None:
            shutil.rmtree(upload_root, ignore_errors=True)


def _run_outfit_async(
    garments: list[dict],
    subject_views: Dict[str, Path],
    adapter_cfg: AdapterConfig,
    output_root: Path,
    outfit_id: str,
    outfit_name: str,
    upload_root: Path | None,
) -> None:
    """Outfit Builder: chain garments using front-only for intermediate steps,
    then render all 4 views + orbit for the final garment."""
    import time as _time

    wall_start = _time.monotonic()
    total_garments = len(garments)
    original_subjects = dict(subject_views)
    current_front = subject_views["front"]

    try:
        for step_idx, g in enumerate(garments):
            is_last = step_idx == total_garments - 1
            step_name = f"{outfit_name}/step-{step_idx + 1}-{g['name']}"
            category = g["category"]
            layer = _auto_layer(category)

            if is_last:
                # Final garment: use original side/back views + chained front
                final_subjects = dict(original_subjects)
                final_subjects["front"] = current_front
                step_views = final_subjects
            else:
                # Intermediate: front-only (like Quick Try-On)
                step_views = {"front": current_front}

            job = JobSpec(
                job_name=step_name,
                output_root=output_root,
                subject_views=step_views,
                garment=GarmentInput(
                    front_image=g["front"],
                    back_image=g["back"],
                    category=category,
                    layer=layer,
                ),
                adapter=adapter_cfg,
            )

            job_id = build_job_id(job)

            def _progress(done, total, step, elapsed, _jid=job_id, _step=step_idx):
                with _running_lock:
                    entry = _running_jobs.get(outfit_id)
                    if entry:
                        per_garment = 1.0 / total_garments
                        base = _step * per_garment
                        frac = done / max(total, 1) * per_garment
                        pct = int((base + frac) * 100)
                        entry["completed"] = pct
                        entry["total"] = 100
                        entry["current_step"] = f"[{_step + 1}/{total_garments}] {step}"
                        entry["elapsed_seconds"] = round(_time.monotonic() - wall_start, 1)

            result = run_job(job, progress_callback=_progress, skip_orbit=not is_last)

            # Chain: pick front output for next garment
            front_output = None
            views_dir = result.run_root / "views"
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                candidate = views_dir / f"front{ext}"
                if candidate.exists():
                    front_output = candidate
                    break
            if front_output:
                current_front = front_output

        wall_elapsed = round(_time.monotonic() - wall_start, 1)
        with _running_lock:
            entry = _running_jobs.get(outfit_id)
            if entry:
                entry["status"] = "done"
                entry["completed"] = 100
                entry["total"] = 100
                entry["current_step"] = "complete"
                entry["elapsed_seconds"] = wall_elapsed
                entry["result_job_id"] = job_id

        timing_path = result.run_root / "timing.json"
        timing_path.write_text(
            json.dumps({"elapsed_seconds": wall_elapsed, "total_renders": total_garments, "job_type": "outfit"}),
            encoding="utf-8",
        )
    except Exception as exc:
        _log.exception("Outfit job %s failed", outfit_id)
        with _running_lock:
            entry = _running_jobs.get(outfit_id)
            if entry:
                entry["status"] = "error"
                entry["current_step"] = str(exc)[:200]
    finally:
        if upload_root is not None:
            shutil.rmtree(upload_root, ignore_errors=True)


def _run_quick_outfit_async(
    garments: list[dict],
    person_photo: Path,
    adapter_cfg: AdapterConfig,
    output_root: Path,
    outfit_id: str,
    outfit_name: str,
    upload_root: Path | None,
) -> None:
    """Single-photo outfit: render front view only, chain outputs."""
    import time as _time

    wall_start = _time.monotonic()
    total_garments = len(garments)
    current_person = person_photo

    try:
        for step_idx, g in enumerate(garments):
            step_name = f"{outfit_name}/step-{step_idx + 1}-{g['name']}"
            category = g["category"]
            layer = _auto_layer(category)

            garment_back = g.get("back", g["front"])

            job = JobSpec(
                job_name=step_name,
                output_root=output_root,
                subject_views={
                    "front": current_person,
                },
                garment=GarmentInput(
                    front_image=g["front"],
                    back_image=garment_back,
                    category=category,
                    layer=layer,
                ),
                adapter=adapter_cfg,
            )

            job_id = build_job_id(job)

            def _progress(done, total, step, elapsed, _jid=job_id, _step=step_idx):
                with _running_lock:
                    entry = _running_jobs.get(outfit_id)
                    if entry:
                        per_garment = 1.0 / total_garments
                        base = _step * per_garment
                        frac = done / max(total, 1) * per_garment
                        pct = int((base + frac) * 100)
                        entry["completed"] = pct
                        entry["total"] = 100
                        entry["current_step"] = f"[{_step + 1}/{total_garments}] {g['name']}: {step}"
                        entry["elapsed_seconds"] = round(_time.monotonic() - wall_start, 1)

            result = run_job(job, progress_callback=_progress, skip_orbit=True)

            front_output = None
            views_dir = result.run_root / "views"
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                candidate = views_dir / f"front{ext}"
                if candidate.exists():
                    front_output = candidate
                    break
            if front_output:
                current_person = front_output

        wall_elapsed = round(_time.monotonic() - wall_start, 1)
        with _running_lock:
            entry = _running_jobs.get(outfit_id)
            if entry:
                entry["status"] = "done"
                entry["completed"] = 100
                entry["total"] = 100
                entry["current_step"] = "complete"
                entry["elapsed_seconds"] = wall_elapsed
                entry["result_job_id"] = job_id

        timing_path = result.run_root / "timing.json"
        timing_path.write_text(
            json.dumps({"elapsed_seconds": wall_elapsed, "total_renders": total_garments, "job_type": "quick"}),
            encoding="utf-8",
        )
    except Exception as exc:
        _log.exception("Quick outfit %s failed", outfit_id)
        with _running_lock:
            entry = _running_jobs.get(outfit_id)
            if entry:
                entry["status"] = "error"
                entry["current_step"] = str(exc)[:200]
    finally:
        if upload_root is not None:
            shutil.rmtree(upload_root, ignore_errors=True)


class TryOnHTTPRequestHandler(BaseHTTPRequestHandler):
    server_version = "VirtualTryOnPoC/0.2"

    def do_GET(self) -> None:
        if self.path in {"/", ""}:
            self._send_html(render_app_shell(default_backend_url=self.server.default_backend_url))
            return

        if self.path == "/api/jobs":
            self._send_json(_list_jobs(self.server.output_root))
            return

        if self.path == "/api/jobs/running":
            with _running_lock:
                data = list(_running_jobs.values())
            self._send_json(data)
            return

        if self.path.startswith("/api/jobs/") and not self.path.endswith("/"):
            job_id = self.path.removeprefix("/api/jobs/")
            data = _get_job_detail(self.server.output_root, job_id)
            if data is None:
                self._send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(data)
            return

        if self.path == "/api/backend/health":
            self._send_json(_proxy_backend_health(self.server.default_backend_url))
            return

        if self.path == "/mirror":
            self._send_html(
                render_mirror_page(
                    mirror_ws_url=self.server.mirror_ws_url,
                    mirror_health_url="/api/mirror/health",
                )
            )
            return

        if self.path == "/api/mirror/health":
            self._send_json(_proxy_mirror_health(self.server.mirror_backend_url))
            return

        if self.path == "/api/mirror/garments":
            self._send_json(_list_mirror_garments(
                self.server.mirror_garment_root,
                self.server.mirror_library_root,
            ))
            return

        if self.path.startswith("/uploads/mirror/"):
            relative = self.path.removeprefix("/uploads/mirror/").split("?", 1)[0]
            target = (self.server.mirror_garment_root / relative).resolve()
            if not str(target).startswith(str(self.server.mirror_garment_root.resolve())):
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            if not target.exists() or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            self._send_file(target)
            return

        if self.path.startswith("/api/mirror/library/"):
            gid = self.path.removeprefix("/api/mirror/library/").split("?", 1)[0]
            payload = library_payload_by_id(self.server.mirror_library_root, gid)
            if payload is None:
                self._send_json({"baked": False}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({"baked": True, **payload})
            return

        if self.path.startswith("/api/mirror/bake/"):
            bake_id = self.path.removeprefix("/api/mirror/bake/").split("?", 1)[0]
            with _bake_lock:
                job = _bake_jobs.get(bake_id)
            if job is None:
                self._send_json({"error": "bake not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(job)
            return

        if self.path.startswith("/uploads/mirror_textures/"):
            relative = self.path.removeprefix("/uploads/mirror_textures/").split("?", 1)[0]
            target = (self.server.mirror_texture_root / relative).resolve()
            if not str(target).startswith(str(self.server.mirror_texture_root.resolve())):
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            if not target.exists() or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            self._send_file(target)
            return

        if self.path == "/debug":
            self._send_html(_DEBUG_PAGE)
            return

        if self.path == "/form":
            self._send_html(render_upload_form(default_backend_url=self.server.default_backend_url))
            return

        if self.path.startswith("/jobs/"):
            relative = self.path.removeprefix("/jobs/")
            target = (self.server.output_root / relative).resolve()
            if not str(target).startswith(str(self.server.output_root.resolve())):
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            if not target.exists() or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            self._send_file(target)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        rerun_match = _RERUN_RE.match(self.path)
        if rerun_match:
            self._handle_rerun(rerun_match.group(1))
            return

        if self.path == "/outfit":
            self._handle_outfit()
            return

        if self.path == "/quick-outfit":
            self._handle_quick_outfit()
            return

        if self.path == "/api/mirror/garments":
            self._handle_mirror_garment_upload()
            return

        if self.path == "/api/mirror/reference-render":
            self._handle_mirror_reference_render()
            return

        if self.path == "/api/mirror/bake":
            self._handle_mirror_bake()
            return

        if self.path != "/jobs":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        form = self._parse_form()
        upload_root: Path | None = None
        try:
            saved_files, upload_root = self._save_uploads(form)
            adapter_kind = form.getfirst("adapter_kind", "local_http")
            frame_count = form.getfirst("frame_count", "8")
            adapter_settings: Dict[str, str] = {
                "frame_count": frame_count,
                "output_format": form.getfirst("output_format", "png"),
            }
            if adapter_kind == "command":
                adapter_settings["command"] = form.getfirst("command_template", "")
                orbit_command = form.getfirst("orbit_command_template", "")
                if orbit_command.strip():
                    adapter_settings["orbit_command"] = orbit_command
            elif adapter_kind == "local_http":
                adapter_settings["base_url"] = form.getfirst("backend_url", self.server.default_backend_url)
                adapter_settings["timeout_seconds"] = form.getfirst("backend_timeout_seconds", "900")

            category = form.getfirst("category", "tops")
            layer = form.getfirst("layer", "auto")
            if layer == "auto":
                layer = _auto_layer(category)

            job = JobSpec(
                job_name=form.getfirst("job_name", "demo-job"),
                output_root=self.server.output_root,
                subject_views={
                    "front": saved_files["subject_front"],
                    "left": saved_files["subject_left"],
                    "back": saved_files["subject_back"],
                    "right": saved_files["subject_right"],
                },
                garment=GarmentInput(
                    front_image=saved_files["garment_front"],
                    back_image=saved_files["garment_back"],
                    category=category,
                    layer=layer,
                    style_notes=form.getfirst("style_notes", ""),
                    fit_notes=form.getfirst("fit_notes", ""),
                    target_regions=[],
                ),
                adapter=AdapterConfig(kind=adapter_kind, settings=adapter_settings),
            )

            job_id = build_job_id(job)
            total_renders = 4 + int(frame_count)
            with _running_lock:
                _running_jobs[job_id] = {
                    "job_id": job_id,
                    "job_name": job.job_name,
                    "job_type": "4-side",
                    "status": "running",
                    "completed": 0,
                    "total": total_renders,
                    "current_step": "queued",
                    "started_at": datetime.now(tz=timezone.utc).isoformat(),
                    "elapsed_seconds": 0,
                }

            _executor.submit(_run_job_async, job, job_id, upload_root)
            upload_root = None

        except Exception as error:  # noqa: BLE001
            body = f"<h1>Job failed</h1><pre>{html.escape(str(error))}</pre>"
            self._send_html(body, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        redirect_path = "/#running"
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", redirect_path)
        self.end_headers()

    def _handle_quick_outfit(self) -> None:
        form = self._parse_form()
        upload_root: Path | None = None
        try:
            upload_id = self._next_upload_id()
            upload_root = self.server.upload_root / upload_id
            upload_root.mkdir(parents=True, exist_ok=True)

            if "person_photo" not in form or not getattr(form["person_photo"], "file", None):
                raise ValueError("Missing person photo")
            suffix = Path(form["person_photo"].filename or "").suffix or ".png"
            person_dest = upload_root / f"person{suffix.lower()}"
            with person_dest.open("wb") as handle:
                shutil.copyfileobj(form["person_photo"].file, handle)

            garment_count = int(form.getfirst("garment_count", "0"))
            if garment_count < 1:
                raise ValueError("At least one garment is required")

            garments: list[dict] = []
            for i in range(garment_count):
                g_front_key = f"garment_{i}_photo"
                if g_front_key not in form or not getattr(form[g_front_key], "file", None):
                    raise ValueError(f"Missing garment {i} photo")

                g_name = form.getfirst(f"garment_{i}_name", f"garment-{i}")
                g_category = form.getfirst(f"garment_{i}_category", "auto")

                front_field = form[g_front_key]
                g_suffix = Path(front_field.filename or "").suffix or ".png"
                g_front_dest = upload_root / f"garment_{i}_front{g_suffix.lower()}"
                with g_front_dest.open("wb") as handle:
                    shutil.copyfileobj(front_field.file, handle)

                g_back_key = f"garment_{i}_back"
                g_back_dest = g_front_dest
                if g_back_key in form and getattr(form[g_back_key], "file", None):
                    back_field = form[g_back_key]
                    back_filename = getattr(back_field, "filename", None) or ""
                    if back_filename.strip():
                        b_suffix = Path(back_filename).suffix or ".png"
                        g_back_dest = upload_root / f"garment_{i}_back{b_suffix.lower()}"
                        with g_back_dest.open("wb") as handle:
                            shutil.copyfileobj(back_field.file, handle)

                if g_category == "auto":
                    g_category = _detect_garment_category(g_front_dest)
                    _log.info("Auto-detected category for %s: %s", g_name, g_category)

                garments.append({
                    "name": g_name,
                    "category": g_category,
                    "front": g_front_dest,
                    "back": g_back_dest,
                })

            garments.sort(key=lambda g: _CATEGORY_ORDER.get(g["category"], 1))

            outfit_name = form.getfirst("outfit_name", "quick-outfit")
            backend_url = form.getfirst("backend_url", self.server.default_backend_url)
            adapter_cfg = AdapterConfig(kind="local_http", settings={
                "base_url": backend_url,
                "timeout_seconds": form.getfirst("backend_timeout_seconds", "1800"),
                "frame_count": "0",
                "output_format": form.getfirst("output_format", "png"),
                "high_quality": "true",
            })

            import hashlib
            outfit_id = hashlib.sha1(
                f"quick-{outfit_name}-{datetime.now(tz=timezone.utc).isoformat()}".encode()
            ).hexdigest()[:16]

            with _running_lock:
                _running_jobs[outfit_id] = {
                    "job_id": outfit_id,
                    "job_name": f"Quick: {outfit_name}",
                    "job_type": "quick",
                    "status": "running",
                    "completed": 0,
                    "total": 100,
                    "current_step": "queued",
                    "started_at": datetime.now(tz=timezone.utc).isoformat(),
                    "elapsed_seconds": 0,
                }

            _executor.submit(
                _run_quick_outfit_async,
                garments=garments,
                person_photo=person_dest,
                adapter_cfg=adapter_cfg,
                output_root=self.server.output_root,
                outfit_id=outfit_id,
                outfit_name=outfit_name,
                upload_root=upload_root,
            )
            upload_root = None

        except Exception as error:
            if upload_root is not None:
                shutil.rmtree(upload_root, ignore_errors=True)
            body = f"<h1>Quick outfit failed</h1><pre>{html.escape(str(error))}</pre>"
            self._send_html(body, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", "/#running")
        self.end_headers()

    def _handle_outfit(self) -> None:
        form = self._parse_form()
        upload_root: Path | None = None
        try:
            upload_id = self._next_upload_id()
            upload_root = self.server.upload_root / upload_id
            upload_root.mkdir(parents=True, exist_ok=True)

            saved_subjects: Dict[str, Path] = {}
            for angle in ("front", "left", "back", "right"):
                field_name = f"subject_{angle}"
                if field_name not in form:
                    raise ValueError(f"Missing uploaded file: {field_name}")
                field = form[field_name]
                if not getattr(field, "file", None):
                    raise ValueError(f"Missing uploaded file: {field_name}")
                suffix = Path(field.filename or "").suffix or ".bin"
                dest = upload_root / f"{field_name}{suffix.lower()}"
                with dest.open("wb") as handle:
                    shutil.copyfileobj(field.file, handle)
                saved_subjects[angle] = dest

            garment_count = int(form.getfirst("garment_count", "0"))
            if garment_count < 1:
                raise ValueError("At least one garment is required")

            garments: list[dict] = []
            for i in range(garment_count):
                g_front_key = f"garment_{i}_front"
                g_back_key = f"garment_{i}_back"
                if g_front_key not in form or not getattr(form[g_front_key], "file", None):
                    raise ValueError(f"Missing garment {i} front image")
                if g_back_key not in form or not getattr(form[g_back_key], "file", None):
                    raise ValueError(f"Missing garment {i} back image")

                g_name = form.getfirst(f"garment_{i}_name", f"garment-{i}")
                g_category = form.getfirst(f"garment_{i}_category", "auto")

                for key in (g_front_key, g_back_key):
                    field = form[key]
                    suffix = Path(field.filename or "").suffix or ".bin"
                    dest = upload_root / f"{key}{suffix.lower()}"
                    with dest.open("wb") as handle:
                        shutil.copyfileobj(field.file, handle)

                front_suffix = Path(form[g_front_key].filename or "").suffix or ".bin"
                back_suffix = Path(form[g_back_key].filename or "").suffix or ".bin"
                front_path = upload_root / f"{g_front_key}{front_suffix.lower()}"

                if g_category == "auto":
                    g_category = _detect_garment_category(front_path)
                    _log.info("Auto-detected category for %s: %s", g_name, g_category)

                garments.append({
                    "name": g_name,
                    "category": g_category,
                    "front": front_path,
                    "back": upload_root / f"{g_back_key}{back_suffix.lower()}",
                })

            garments.sort(key=lambda g: _CATEGORY_ORDER.get(g["category"], 1))

            outfit_name = form.getfirst("outfit_name", "outfit")
            backend_url = form.getfirst("backend_url", self.server.default_backend_url)
            frame_count = form.getfirst("frame_count", "8")
            adapter_cfg = AdapterConfig(kind="local_http", settings={
                "base_url": backend_url,
                "timeout_seconds": form.getfirst("backend_timeout_seconds", "1800"),
                "frame_count": frame_count,
                "output_format": form.getfirst("output_format", "png"),
                "high_quality": "true",
            })

            import hashlib
            outfit_id = hashlib.sha1(
                f"{outfit_name}-{datetime.now(tz=timezone.utc).isoformat()}".encode()
            ).hexdigest()[:16]

            with _running_lock:
                _running_jobs[outfit_id] = {
                    "job_id": outfit_id,
                    "job_name": f"Outfit: {outfit_name}",
                    "job_type": "outfit",
                    "status": "running",
                    "completed": 0,
                    "total": 100,
                    "current_step": "queued",
                    "started_at": datetime.now(tz=timezone.utc).isoformat(),
                    "elapsed_seconds": 0,
                }

            _executor.submit(
                _run_outfit_async,
                garments=garments,
                subject_views=saved_subjects,
                adapter_cfg=adapter_cfg,
                output_root=self.server.output_root,
                outfit_id=outfit_id,
                outfit_name=outfit_name,
                upload_root=upload_root,
            )
            upload_root = None

        except Exception as error:
            if upload_root is not None:
                shutil.rmtree(upload_root, ignore_errors=True)
            body = f"<h1>Outfit failed</h1><pre>{html.escape(str(error))}</pre>"
            self._send_html(body, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", "/#running")
        self.end_headers()

    def _handle_rerun(self, job_id: str) -> None:
        job_dir = self.server.output_root / job_id
        manifest_path = job_dir / "manifest.json"
        if not manifest_path.exists():
            self._send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            self._send_json({"error": "Cannot read manifest"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        inputs_dir = job_dir / "inputs"
        subject_dir = inputs_dir / "subject"
        garment_dir = inputs_dir / "garment"

        subject_views: Dict[str, Path] = {}
        for angle in ("front", "left", "back", "right"):
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                candidate = subject_dir / f"{angle}{ext}"
                if candidate.exists():
                    subject_views[angle] = candidate
                    break
            if angle not in subject_views:
                self._send_json({"error": f"Missing staged subject {angle}"}, status=HTTPStatus.BAD_REQUEST)
                return

        garment_front = garment_back = None
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cf = garment_dir / f"front{ext}"
            cb = garment_dir / f"back{ext}"
            if cf.exists() and garment_front is None:
                garment_front = cf
            if cb.exists() and garment_back is None:
                garment_back = cb
        if not garment_front or not garment_back:
            self._send_json({"error": "Missing staged garment images"}, status=HTTPStatus.BAD_REQUEST)
            return

        garment_info = manifest.get("garment", {})
        adapter_info = manifest.get("adapter", {})
        category = garment_info.get("category", "tops")
        layer = garment_info.get("layer", "upper")
        adapter_kind = adapter_info.get("kind", "local_http")
        adapter_settings = {str(k): str(v) for k, v in adapter_info.get("settings", {}).items()}
        if "base_url" not in adapter_settings and adapter_kind == "local_http":
            adapter_settings["base_url"] = self.server.default_backend_url

        job_name = manifest.get("job_name", job_id) + " (re-run)"
        job = JobSpec(
            job_name=job_name,
            output_root=self.server.output_root,
            subject_views=subject_views,
            garment=GarmentInput(
                front_image=garment_front,
                back_image=garment_back,
                category=category,
                layer=layer,
                style_notes=garment_info.get("style_notes", ""),
                fit_notes=garment_info.get("fit_notes", ""),
                target_regions=list(garment_info.get("target_regions", [])),
            ),
            adapter=AdapterConfig(kind=adapter_kind, settings=adapter_settings),
        )

        new_job_id = build_job_id(job)
        frame_count = int(adapter_settings.get("frame_count", "8"))
        total_renders = 4 + frame_count
        with _running_lock:
            _running_jobs[new_job_id] = {
                "job_id": new_job_id,
                "job_name": job_name,
                "job_type": "4-side",
                "status": "running",
                "completed": 0,
                "total": total_renders,
                "current_step": "queued",
                "started_at": datetime.now(tz=timezone.utc).isoformat(),
                "elapsed_seconds": 0,
            }

        _executor.submit(_run_job_async, job, new_job_id, None)
        self._send_json({"ok": True, "job_id": new_job_id})

    def _handle_mirror_bake(self) -> None:
        form = self._parse_form()
        garment_path = form.getfirst("garment_path", "")
        high_quality = form.getfirst("high_quality", "0") in ("1", "true", "yes", "on")
        if not garment_path:
            self._send_json({"error": "missing 'garment_path'"}, status=HTTPStatus.BAD_REQUEST)
            return
        gp = Path(garment_path).resolve()
        if not str(gp).startswith(str(self.server.mirror_garment_root.resolve())):
            self._send_json({"error": "garment_path outside upload root"}, status=HTTPStatus.FORBIDDEN)
            return
        if not gp.exists():
            self._send_json({"error": "garment file not found"}, status=HTTPStatus.NOT_FOUND)
            return

        bake_id = build_job_id()
        gid = garment_id_for(gp)
        with _bake_lock:
            _bake_jobs[bake_id] = {
                "id": bake_id,
                "garment_id": gid,
                "garment_path": str(gp),
                "status": "pending",
                "angle": "",
                "completed": 0,
                "total": 4,
                "high_quality": high_quality,
                "error": "",
            }

        library_root = self.server.mirror_library_root
        template_dir = self.server.mirror_template_dir
        fashn_url = self.server.default_backend_url

        def _progress(p: BakeProgress) -> None:
            with _bake_lock:
                _bake_jobs[bake_id].update(
                    status=p.status,
                    angle=p.angle,
                    completed=p.completed,
                    total=p.total,
                    error=p.error,
                )

        def _run() -> None:
            try:
                with _bake_lock:
                    _bake_jobs[bake_id]["status"] = "running"
                bake_garment(
                    garment_path=gp,
                    template_dir=template_dir,
                    fashn_backend_url=fashn_url,
                    library_root=library_root,
                    high_quality=high_quality,
                    progress_cb=_progress,
                )
                with _bake_lock:
                    _bake_jobs[bake_id]["status"] = "done"
                    _bake_jobs[bake_id]["completed"] = 4
            except Exception as exc:  # noqa: BLE001
                _log.exception("bake failed: %s", exc)
                with _bake_lock:
                    _bake_jobs[bake_id]["status"] = "error"
                    _bake_jobs[bake_id]["error"] = str(exc)

        _bake_executor.submit(_run)
        self._send_json({"ok": True, "bake_id": bake_id, "garment_id": gid})

    def _handle_mirror_reference_render(self) -> None:
        form = self._parse_form()
        snapshot_field = form["snapshot"] if "snapshot" in form else None
        garment_path = form.getfirst("garment_path", "")
        category = form.getfirst("category", "tops") or "tops"
        layer = form.getfirst("layer", "upper") or "upper"
        high_quality = form.getfirst("high_quality", "0") in ("1", "true", "yes", "on")

        if snapshot_field is None or not getattr(snapshot_field, "filename", None):
            self._send_json({"error": "missing 'snapshot'"}, status=HTTPStatus.BAD_REQUEST)
            return
        if not garment_path:
            self._send_json({"error": "missing 'garment_path'"}, status=HTTPStatus.BAD_REQUEST)
            return

        # Sandbox: garment_path MUST live under upload root.
        gp = Path(garment_path).resolve()
        if not str(gp).startswith(str(self.server.mirror_garment_root.resolve())):
            self._send_json({"error": "garment_path outside upload root"}, status=HTTPStatus.FORBIDDEN)
            return
        if not gp.exists():
            self._send_json({"error": "garment file not found"}, status=HTTPStatus.NOT_FOUND)
            return

        snap_bytes = snapshot_field.file.read()
        if not snap_bytes:
            self._send_json({"error": "empty snapshot"}, status=HTTPStatus.BAD_REQUEST)
            return

        texture_root = self.server.mirror_texture_root
        try:
            res = render_reference(
                snapshot_jpeg=snap_bytes,
                garment_path=gp,
                fashn_backend_url=self.server.default_backend_url,
                output_dir=texture_root,
                category=category,
                layer=layer,
                high_quality=high_quality,
            )
        except Exception as exc:  # noqa: BLE001
            _log.exception("reference render failed: %s", exc)
            self._send_json(
                {"error": f"reference render failed: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        texture_url = f"/uploads/mirror_textures/{res.texture_path.name}"
        self._send_json(reference_to_dict(res, texture_url))

    def _handle_mirror_garment_upload(self) -> None:
        form = self._parse_form()
        field = form["garment"] if "garment" in form else None
        field_back = form["garment_back"] if "garment_back" in form else None
        if field is None or not getattr(field, "filename", None):
            self._send_json({"error": "missing 'garment' file"}, status=HTTPStatus.BAD_REQUEST)
            return
        root: Path = self.server.mirror_garment_root
        root.mkdir(parents=True, exist_ok=True)
        suffix = Path(field.filename).suffix.lower() or ".png"
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            self._send_json({"error": "unsupported image type"}, status=HTTPStatus.BAD_REQUEST)
            return
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(field.filename).stem)[:40] or "garment"
        dest = root / f"{ts}_{safe_stem}{suffix}"
        with dest.open("wb") as out:
            shutil.copyfileobj(field.file, out)

        back_url: str | None = None
        if field_back is not None and getattr(field_back, "filename", None):
            back_suffix = Path(field_back.filename).suffix.lower() or ".png"
            if back_suffix in {".png", ".jpg", ".jpeg", ".webp"}:
                # Sibling file: <stem>.back.<ext>
                back_dest = root / f"{ts}_{safe_stem}.back{back_suffix}"
                with back_dest.open("wb") as out:
                    shutil.copyfileobj(field_back.file, out)
                back_url = f"/uploads/mirror/{back_dest.name}"

        self._send_json({
            "ok": True,
            "path": str(dest),
            "url": f"/uploads/mirror/{dest.name}",
            "has_back": back_url is not None,
            "back_url": back_url,
        })

    def _parse_form(self) -> cgi.FieldStorage:
        content_type = self.headers.get("Content-Type", "")
        environ = {
            "REQUEST_METHOD": "POST",
            "CONTENT_TYPE": content_type,
            "CONTENT_LENGTH": self.headers.get("Content-Length", "0"),
        }
        return cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ=environ,
            keep_blank_values=True,
        )

    def _save_uploads(self, form: cgi.FieldStorage) -> Tuple[Dict[str, Path], Path]:
        upload_id = self._next_upload_id()
        upload_root = self.server.upload_root / upload_id
        upload_root.mkdir(parents=True, exist_ok=True)
        saved_files: Dict[str, Path] = {}
        required = [
            "subject_front",
            "subject_left",
            "subject_back",
            "subject_right",
            "garment_front",
            "garment_back",
        ]
        try:
            for field_name in required:
                if field_name not in form:
                    raise ValueError(f"Missing uploaded file: {field_name}")
                field = form[field_name]
                if not getattr(field, "file", None):
                    raise ValueError(f"Missing uploaded file: {field_name}")
                suffix = Path(field.filename or "").suffix or ".bin"
                destination = upload_root / f"{field_name}{suffix.lower()}"
                with destination.open("wb") as handle:
                    shutil.copyfileobj(field.file, handle)
                saved_files[field_name] = destination
        except Exception:
            shutil.rmtree(upload_root, ignore_errors=True)
            raise
        return saved_files, upload_root

    def _next_upload_id(self) -> str:
        existing = sorted(path.name for path in self.server.upload_root.glob("upload_*"))
        next_index = len(existing) + 1
        return f"upload_{next_index:04d}"

    def _send_html(self, body: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, data: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = json.dumps(data, indent=2, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.end_headers()
        self.wfile.write(payload)

    def _send_file(self, path: Path) -> None:
        content_type = _guess_content_type(path)
        payload = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class TryOnServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        output_root: Path,
        upload_root: Path,
        default_backend_url: str,
        mirror_backend_url: str = "http://127.0.0.1:8190",
        mirror_ws_url: str = "ws://127.0.0.1:8190/ws",
        mirror_garment_root: Path | None = None,
        mirror_texture_root: Path | None = None,
        mirror_library_root: Path | None = None,
        mirror_template_dir: Path | None = None,
    ) -> None:
        super().__init__(server_address, TryOnHTTPRequestHandler)
        self.output_root = output_root.resolve()
        self.upload_root = upload_root.resolve()
        self.default_backend_url = default_backend_url
        self.mirror_backend_url = mirror_backend_url
        self.mirror_ws_url = mirror_ws_url
        self.mirror_garment_root = (
            mirror_garment_root or (self.upload_root / "mirror_garments")
        ).resolve()
        self.mirror_texture_root = (
            mirror_texture_root or (self.upload_root / "mirror_textures")
        ).resolve()
        self.mirror_library_root = (
            mirror_library_root or (self.mirror_texture_root / "library")
        ).resolve()
        self.mirror_template_dir = (
            mirror_template_dir or (Path(__file__).resolve().parents[1] / "smoke_assets")
        ).resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.upload_root.mkdir(parents=True, exist_ok=True)
        self.mirror_garment_root.mkdir(parents=True, exist_ok=True)
        self.mirror_texture_root.mkdir(parents=True, exist_ok=True)
        self.mirror_library_root.mkdir(parents=True, exist_ok=True)


def create_server(
    host: str,
    port: int,
    output_root: Path,
    upload_root: Path,
    default_backend_url: str = "http://127.0.0.1:8189",
    mirror_backend_url: str = "http://127.0.0.1:8190",
    mirror_ws_url: str = "ws://127.0.0.1:8190/ws",
    mirror_garment_root: Path | None = None,
    mirror_library_root: Path | None = None,
    mirror_template_dir: Path | None = None,
) -> TryOnServer:
    return TryOnServer(
        (host, port),
        output_root=output_root,
        upload_root=upload_root,
        default_backend_url=default_backend_url,
        mirror_backend_url=mirror_backend_url,
        mirror_ws_url=mirror_ws_url,
        mirror_garment_root=mirror_garment_root,
        mirror_library_root=mirror_library_root,
        mirror_template_dir=mirror_template_dir,
    )


def _auto_layer(category: str) -> str:
    cat = category.strip().lower()
    if cat in {"bottoms", "pants", "jeans", "shorts", "skirt"}:
        return "lower"
    if cat in {"one-pieces", "dress", "jumpsuit"}:
        return "full_body"
    return "upper"


def _guess_content_type(path: Path) -> str:
    suffix = path.suffix.lower()
    return {
        ".html": "text/html; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
    }.get(suffix, "application/octet-stream")


def _list_jobs(output_root: Path) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    if not output_root.exists():
        return jobs
    dirs = [d for d in output_root.iterdir() if d.is_dir() and (d / "manifest.json").exists()]
    dirs.sort(key=lambda d: (d / "manifest.json").stat().st_mtime, reverse=True)
    for job_dir in dirs:
        manifest_path = job_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        views_dir = job_dir / "views"
        thumbnail = None
        if views_dir.exists():
            for candidate in ("front.png", "front.jpg", "front.webp", "front.svg"):
                if (views_dir / candidate).exists():
                    thumbnail = f"/jobs/{job_dir.name}/views/{candidate}"
                    break
        timing: Dict[str, Any] = {}
        timing_path = job_dir / "timing.json"
        if timing_path.exists():
            try:
                timing = json.loads(timing_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                pass

        job_type = timing.get("job_type")
        if not job_type:
            jn = manifest.get("job_name", "")
            if "/step-" in jn:
                job_type = "quick" if timing.get("quick_outfit") else "outfit" if timing.get("outfit") else "quick"
            else:
                job_type = "4-side"

        mtime = datetime.fromtimestamp(manifest_path.stat().st_mtime, tz=timezone.utc).isoformat()
        jobs.append({
            "job_id": job_dir.name,
            "job_name": manifest.get("job_name", job_dir.name),
            "adapter_kind": manifest.get("adapter", {}).get("kind", "unknown"),
            "category": manifest.get("garment", {}).get("category", ""),
            "created_at": mtime,
            "thumbnail": thumbnail,
            "elapsed_seconds": timing.get("elapsed_seconds"),
            "job_type": job_type,
        })
    return jobs


def _get_job_detail(output_root: Path, job_id: str) -> Dict[str, Any] | None:
    job_dir = output_root / job_id
    if not job_dir.is_dir():
        return None
    manifest_path = job_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None

    views: List[Dict[str, str]] = []
    views_dir = job_dir / "views"
    if views_dir.exists():
        for img in sorted(views_dir.iterdir()):
            if img.is_file() and img.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".svg"}:
                views.append({"angle": img.stem, "url": f"/jobs/{job_id}/views/{img.name}"})

    orbit_frames: List[Dict[str, str]] = []
    orbit_dir = job_dir / "orbit"
    if orbit_dir.exists():
        for img in sorted(orbit_dir.iterdir()):
            if img.is_file() and img.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".svg"}:
                orbit_frames.append({"name": img.stem, "url": f"/jobs/{job_id}/orbit/{img.name}"})

    inputs: Dict[str, Any] = {}
    inputs_dir = job_dir / "inputs"
    if inputs_dir.exists():
        for sub in ("subject", "garment"):
            sub_dir = inputs_dir / sub
            if sub_dir.exists():
                inputs[sub] = {
                    img.stem: f"/jobs/{job_id}/inputs/{sub}/{img.name}"
                    for img in sorted(sub_dir.iterdir())
                    if img.is_file()
                }

    timing: Dict[str, Any] = {}
    timing_path = job_dir / "timing.json"
    if timing_path.exists():
        try:
            timing = json.loads(timing_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass

    job_type = timing.get("job_type")
    if not job_type:
        jn = manifest.get("job_name", "")
        if "/step-" in jn:
            job_type = "quick" if timing.get("quick_outfit") else "outfit" if timing.get("outfit") else "quick"
        else:
            job_type = "4-side"

    mtime = datetime.fromtimestamp(manifest_path.stat().st_mtime, tz=timezone.utc).isoformat()
    return {
        "job_id": job_id,
        "job_name": manifest.get("job_name", job_id),
        "job_type": job_type,
        "created_at": mtime,
        "manifest": manifest,
        "views": views,
        "orbit_frames": orbit_frames,
        "inputs": inputs,
        "timing": timing,
    }


def _proxy_backend_health(backend_url: str) -> Dict[str, Any]:
    try:
        req = urllib.request.Request(f"{backend_url.rstrip('/')}/health", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        data["reachable"] = True
        return data
    except Exception as err:  # noqa: BLE001
        return {"reachable": False, "error": str(err)}


def _proxy_mirror_health(backend_url: str) -> Dict[str, Any]:
    try:
        req = urllib.request.Request(f"{backend_url.rstrip('/')}/health", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        data["reachable"] = True
        return data
    except Exception as err:  # noqa: BLE001
        return {"reachable": False, "warm": False, "error": str(err)}


def _list_mirror_garments(root: Path, library_root: Path) -> List[Dict[str, Any]]:
    if not root.exists():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        # Skip back-only sibling files in the main listing.
        if path.stem.lower().endswith(".back"):
            continue
        # Find optional back companion: <stem>.back.<ext>
        back_path: Path | None = None
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = root / f"{path.stem}.back{ext}"
            if cand.exists():
                back_path = cand
                break
        items.append({
            "name": path.name,
            "path": str(path.resolve()),
            "url": f"/uploads/mirror/{path.name}",
            "id": garment_id_for(path),
            "is_baked": is_baked(library_root, path),
            "has_back": back_path is not None,
            "back_url": f"/uploads/mirror/{back_path.name}" if back_path else None,
        })
    return items
