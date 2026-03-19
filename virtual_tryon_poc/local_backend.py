from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from virtual_tryon_poc.adapters.mock_svg import MockSvgAdapter
from virtual_tryon_poc.domain import ConsistencyPlan, OrbitRenderRequest, StagedInputs, ViewRenderRequest


@dataclass(frozen=True)
class LocalBackendConfig:
    mode: str
    view_command: List[str]
    orbit_command: List[str]
    note: str = ""
    settings: Dict[str, Any] | None = None


class BackendWorker:
    def health(self) -> Dict[str, Any]:
        raise NotImplementedError

    def render(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


class MockSvgWorker(BackendWorker):
    def health(self) -> Dict[str, Any]:
        return {"mode": "mock_svg", "note": "writes deterministic svg placeholder outputs"}

    def render(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        plan = _plan_from_payload(payload["plan"])
        staged = _staged_inputs_from_payload(payload["inputs"])
        category = payload["category"]
        layer = payload["layer"]
        request_payload = payload["request"]
        adapter = MockSvgAdapter(category=category, layer=layer)

        if payload["request_kind"] == "view":
            request = ViewRenderRequest(
                angle=request_payload["angle"],
                yaw_degrees=int(request_payload["yaw_degrees"]),
                subject_image=Path(payload["inputs"]["subject_image"]),
                output_path=Path(request_payload["output_path"]),
                prompt=request_payload["prompt"],
                negative_prompt=request_payload["negative_prompt"],
                seed=int(request_payload["seed"]),
            )
            adapter.render_views(plan, staged, [request])
        else:
            request = OrbitRenderRequest(
                frame_index=int(request_payload["frame_index"]),
                yaw_degrees=int(request_payload["yaw_degrees"]),
                output_path=Path(request_payload["output_path"]),
                prompt=request_payload["prompt"],
                negative_prompt=request_payload["negative_prompt"],
                seed=int(request_payload["seed"]),
            )
            adapter.render_orbit(plan, staged, [request])
        return {"ok": True, "output_path": request_payload["output_path"]}


class CommandWorker(BackendWorker):
    def __init__(self, view_command: List[str], orbit_command: List[str], note: str = "") -> None:
        if not view_command:
            raise ValueError("view_command must not be empty for command mode")
        self.view_command = view_command
        self.orbit_command = orbit_command or view_command
        self.note = note

    def health(self) -> Dict[str, Any]:
        return {
            "mode": "command",
            "view_command": self.view_command,
            "orbit_command": self.orbit_command,
            "note": self.note,
        }

    def render(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        request_payload = payload["request"]
        inputs = payload["inputs"]
        plan = payload["plan"]
        subject_views = inputs["subject_views"]
        replacements = {
            "request_kind": payload["request_kind"],
            "job_id": payload["job_id"],
            "garment_id": payload["garment_id"],
            "subject_id": payload["subject_id"],
            "category": payload["category"],
            "layer": payload["layer"],
            "output": request_payload["output_path"],
            "angle": request_payload["angle"],
            "yaw": str(request_payload["yaw_degrees"]),
            "seed": str(request_payload["seed"]),
            "frame_index": str(request_payload["frame_index"]),
            "prompt": request_payload["prompt"],
            "negative_prompt": request_payload["negative_prompt"],
            "garment_front": inputs["garment_front"],
            "garment_back": inputs["garment_back"],
            "subject_image": inputs["subject_image"],
            "subject_front": subject_views["front"],
            "subject_left": subject_views["left"],
            "subject_back": subject_views["back"],
            "subject_right": subject_views["right"],
            "palette_hex": plan["palette_hex"],
            "accent_hex": plan["accent_hex"],
            "neutral_hex": plan["neutral_hex"],
        }
        template = self.view_command if payload["request_kind"] == "view" else self.orbit_command
        command = [part.format(**replacements) for part in template]
        Path(request_payload["output_path"]).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True)
        return {"ok": True, "output_path": request_payload["output_path"]}


class LocalBackendRequestHandler(BaseHTTPRequestHandler):
    server_version = "VirtualTryOnBackend/0.1"

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json({"ok": True, **self.server.worker.health()})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        if self.path != "/render":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        content_length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        try:
            response_payload = self.server.worker.render(payload)
        except Exception as error:  # noqa: BLE001
            self._send_json({"ok": False, "error": str(error)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json(response_payload)

    def _send_json(self, payload: Dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class LocalBackendServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], worker: BackendWorker) -> None:
        super().__init__(address, LocalBackendRequestHandler)
        self.worker = worker


def create_local_backend_server(host: str, port: int, config: LocalBackendConfig) -> LocalBackendServer:
    worker = build_worker(config)
    return LocalBackendServer((host, port), worker=worker)


def load_local_backend_config(path: Path) -> LocalBackendConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return LocalBackendConfig(
        mode=payload.get("mode", "mock_svg"),
        view_command=list(payload.get("view_command", [])),
        orbit_command=list(payload.get("orbit_command", [])),
        note=payload.get("note", ""),
        settings=dict(payload.get("settings", {})),
    )


def build_worker(config: LocalBackendConfig) -> BackendWorker:
    if config.mode == "mock_svg":
        return MockSvgWorker()
    if config.mode == "command":
        return CommandWorker(view_command=config.view_command, orbit_command=config.orbit_command, note=config.note)
    if config.mode == "fashn_vton":
        from virtual_tryon_poc.model_backends.fashn_vton_worker import FASHNVTONWorker

        worker = FASHNVTONWorker(settings=config.settings or {}, note=config.note)
        worker.warmup()
        return worker
    raise ValueError(f"Unsupported local backend mode: {config.mode}")


def _plan_from_payload(payload: Dict[str, Any]) -> ConsistencyPlan:
    return ConsistencyPlan(
        job_id=payload["job_id"],
        garment_id=payload["garment_id"],
        subject_id=payload["subject_id"],
        palette_hex=payload["palette_hex"],
        accent_hex=payload["accent_hex"],
        neutral_hex=payload["neutral_hex"],
        prompt_prefix=payload["prompt_prefix"],
        negative_prompt=payload["negative_prompt"],
        base_seed=int(payload["base_seed"]),
        orbit_frames=int(payload["orbit_frames"]),
    )


def _staged_inputs_from_payload(payload: Dict[str, Any]) -> StagedInputs:
    subject_views = {key: Path(value) for key, value in payload["subject_views"].items()}
    return StagedInputs(
        root=Path(payload["garment_front"]).parent.parent,
        subject_views=subject_views,
        garment_front=Path(payload["garment_front"]),
        garment_back=Path(payload["garment_back"]),
    )
