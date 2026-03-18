from __future__ import annotations

import cgi
import html
import shutil
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Tuple

from virtual_tryon_poc.domain import AdapterConfig, GarmentInput, JobSpec
from virtual_tryon_poc.pipeline import run_job
from virtual_tryon_poc.templates import render_upload_form


class TryOnHTTPRequestHandler(BaseHTTPRequestHandler):
    server_version = "VirtualTryOnPoC/0.1"

    def do_GET(self) -> None:
        if self.path in {"/", ""}:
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
        if self.path != "/jobs":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        form = self._parse_form()
        saved_files, upload_root = self._save_uploads(form)
        try:
            adapter_kind = form.getfirst("adapter_kind", "mock_svg")
            frame_count = form.getfirst("frame_count", "12")
            adapter_settings: Dict[str, str] = {
                "frame_count": frame_count,
                "output_format": form.getfirst("output_format", "svg"),
            }
            if adapter_kind == "command":
                adapter_settings["command"] = form.getfirst("command_template", "")
                orbit_command = form.getfirst("orbit_command_template", "")
                if orbit_command.strip():
                    adapter_settings["orbit_command"] = orbit_command
            elif adapter_kind == "local_http":
                adapter_settings["base_url"] = form.getfirst("backend_url", self.server.default_backend_url)
                adapter_settings["timeout_seconds"] = form.getfirst("backend_timeout_seconds", "900")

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
                    category=form.getfirst("category", "jacket"),
                    layer=form.getfirst("layer", "outerwear"),
                    style_notes=form.getfirst("style_notes", ""),
                    fit_notes=form.getfirst("fit_notes", ""),
                    target_regions=[],
                ),
                adapter=AdapterConfig(kind=adapter_kind, settings=adapter_settings),
            )
            result = run_job(job)
        except Exception as error:  # noqa: BLE001
            shutil.rmtree(upload_root, ignore_errors=True)
            body = f"<h1>Job failed</h1><pre>{html.escape(str(error))}</pre>"
            self._send_html(body, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        redirect_path = f"/jobs/{result.job_id}/index.html"
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", redirect_path)
        self.end_headers()

    def _parse_form(self) -> cgi.FieldStorage:
        content_type = self.headers.get("Content-Type", "")
        environ = {
            "REQUEST_METHOD": "POST",
            "CONTENT_TYPE": content_type,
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
        for field_name in required:
            field = form[field_name]
            if not getattr(field, "file", None):
                raise ValueError(f"Missing uploaded file: {field_name}")
            suffix = Path(field.filename or "").suffix or ".bin"
            destination = upload_root / f"{field_name}{suffix.lower()}"
            with destination.open("wb") as handle:
                shutil.copyfileobj(field.file, handle)
            saved_files[field_name] = destination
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
    ) -> None:
        super().__init__(server_address, TryOnHTTPRequestHandler)
        self.output_root = output_root.resolve()
        self.upload_root = upload_root.resolve()
        self.default_backend_url = default_backend_url
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.upload_root.mkdir(parents=True, exist_ok=True)


def create_server(
    host: str,
    port: int,
    output_root: Path,
    upload_root: Path,
    default_backend_url: str = "http://127.0.0.1:8189",
) -> TryOnServer:
    return TryOnServer(
        (host, port),
        output_root=output_root,
        upload_root=upload_root,
        default_backend_url=default_backend_url,
    )


def _guess_content_type(path: Path) -> str:
    if path.suffix.lower() == ".html":
        return "text/html; charset=utf-8"
    if path.suffix.lower() == ".json":
        return "application/json; charset=utf-8"
    if path.suffix.lower() == ".svg":
        return "image/svg+xml"
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if path.suffix.lower() == ".png":
        return "image/png"
    if path.suffix.lower() == ".webp":
        return "image/webp"
    return "application/octet-stream"
