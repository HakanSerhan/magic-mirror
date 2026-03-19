from __future__ import annotations

import http.client
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http import HTTPStatus
from pathlib import Path

from virtual_tryon_poc.domain import AdapterConfig, GarmentInput, JobSpec
from virtual_tryon_poc.local_backend import LocalBackendConfig, create_local_backend_server
from virtual_tryon_poc.pipeline import run_job
from virtual_tryon_poc.server import create_server
from virtual_tryon_poc.storage import build_job_id


class PipelineTests(unittest.TestCase):
    def test_run_job_creates_expected_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_root = root / "runs"
            subject_views, garment_front, garment_back = _create_inputs(root)

            job = JobSpec(
                job_name="unit-test",
                output_root=output_root,
                subject_views=subject_views,
                garment=GarmentInput(
                    front_image=garment_front,
                    back_image=garment_back,
                    category="jacket",
                    layer="outerwear",
                    style_notes="graphite bomber",
                    fit_notes="regular",
                    target_regions=["upper"],
                ),
                adapter=AdapterConfig(kind="mock_svg", settings={"frame_count": "8"}),
            )

            result = run_job(job)

            self.assertTrue(result.index_path.exists())
            self.assertTrue(result.manifest_path.exists())
            self.assertTrue(result.orbit_preview_path.exists())
            self.assertEqual(len(result.view_artifacts), 4)
            self.assertEqual(len(result.orbit_artifacts), 8)
            self.assertEqual(result.adapter_kind, "mock_svg")

    def test_local_http_adapter_works_against_local_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_root = root / "runs"
            subject_views, garment_front, garment_back = _create_inputs(root)

            backend = create_local_backend_server(
                host="127.0.0.1",
                port=0,
                config=LocalBackendConfig(mode="mock_svg", view_command=[], orbit_command=[]),
            )
            thread = threading.Thread(target=backend.serve_forever, daemon=True)
            thread.start()
            try:
                port = backend.server_address[1]
                job = JobSpec(
                    job_name="unit-test-http",
                    output_root=output_root,
                    subject_views=subject_views,
                    garment=GarmentInput(
                        front_image=garment_front,
                        back_image=garment_back,
                        category="jacket",
                        layer="outerwear",
                        style_notes="graphite bomber",
                        fit_notes="regular",
                        target_regions=["upper"],
                    ),
                    adapter=AdapterConfig(
                        kind="local_http",
                        settings={
                            "base_url": f"http://127.0.0.1:{port}",
                            "output_format": "svg",
                            "frame_count": "4",
                        },
                    ),
                )

                result = run_job(job)
            finally:
                backend.shutdown()
                backend.server_close()
                thread.join(timeout=5)

            self.assertEqual(result.adapter_kind, "local_http")
            self.assertTrue(all(artifact.path.suffix.lower() == ".svg" for artifact in result.view_artifacts))
            self.assertEqual(len(result.orbit_artifacts), 4)

    def test_command_adapter_supports_documented_placeholders(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_root = root / "runs"
            subject_views, garment_front, garment_back = _create_inputs(root)
            helper_script = Path(__file__).with_name("fake_command_backend.py").resolve()
            command = subprocess.list2cmdline(
                [
                    sys.executable,
                    str(helper_script),
                    "--output",
                    "{output}",
                    "--angle",
                    "{angle}",
                    "--yaw",
                    "{yaw}",
                    "--seed",
                    "{seed}",
                    "--frame-index",
                    "{frame_index}",
                    "--prompt",
                    "{prompt}",
                    "--negative-prompt",
                    "{negative_prompt}",
                    "--subject-image",
                    "{subject_image}",
                    "--subject-front",
                    "{subject_front}",
                    "--subject-left",
                    "{subject_left}",
                    "--subject-back",
                    "{subject_back}",
                    "--subject-right",
                    "{subject_right}",
                    "--garment-front",
                    "{garment_front}",
                    "--garment-back",
                    "{garment_back}",
                    "--category",
                    "{category}",
                    "--layer",
                    "{layer}",
                    "--job-id",
                    "{job_id}",
                    "--garment-id",
                    "{garment_id}",
                    "--subject-id",
                    "{subject_id}",
                    "--palette-hex",
                    "{palette_hex}",
                    "--accent-hex",
                    "{accent_hex}",
                    "--neutral-hex",
                    "{neutral_hex}",
                ]
            )

            job = JobSpec(
                job_name="unit-test-command",
                output_root=output_root,
                subject_views=subject_views,
                garment=GarmentInput(
                    front_image=garment_front,
                    back_image=garment_back,
                    category="jacket",
                    layer="outerwear",
                    style_notes="graphite bomber",
                    fit_notes="regular",
                    target_regions=["upper"],
                ),
                adapter=AdapterConfig(
                    kind="command",
                    settings={
                        "command": command,
                        "orbit_command": command,
                        "output_format": "svg",
                        "frame_count": "4",
                    },
                ),
            )

            result = run_job(job)

            front_artifact = next(artifact for artifact in result.view_artifacts if artifact.angle == "front")
            front_payload = json.loads(_metadata_path(front_artifact.path).read_text(encoding="utf-8"))
            self.assertEqual(front_payload["angle"], "front")
            self.assertEqual(front_payload["category"], "jacket")
            self.assertEqual(front_payload["layer"], "outerwear")
            self.assertEqual(front_payload["subject_image"], front_payload["subject_front"])
            self.assertIn("target_view=front", front_payload["prompt"])
            self.assertIn("preserve garment identity across all views", front_payload["prompt"])
            self.assertIn("asymmetric drift", front_payload["negative_prompt"])
            self.assertTrue(Path(front_payload["garment_front"]).exists())
            self.assertTrue(Path(front_payload["subject_right"]).exists())

            orbit_payload = json.loads(_metadata_path(result.orbit_artifacts[0].path).read_text(encoding="utf-8"))
            self.assertEqual(orbit_payload["angle"], "orbit")
            self.assertEqual(orbit_payload["subject_image"], "")
            self.assertEqual(orbit_payload["frame_index"], "0")
            self.assertTrue(Path(orbit_payload["subject_front"]).exists())

    def test_upload_server_creates_job_and_cleans_uploads(self) -> None:
        import time

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_root = root / "runs"
            upload_root = root / "uploads"
            subject_views, garment_front, garment_back = _create_inputs(root)

            server = create_server(
                host="127.0.0.1",
                port=0,
                output_root=output_root,
                upload_root=upload_root,
                default_backend_url="http://127.0.0.1:8189",
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                port = server.server_address[1]
                fields = {
                    "job_name": "unit-test-upload",
                    "category": "jacket",
                    "layer": "outerwear",
                    "style_notes": "graphite bomber",
                    "fit_notes": "regular",
                    "adapter_kind": "mock_svg",
                    "output_format": "svg",
                    "frame_count": "6",
                }
                files = {
                    "subject_front": subject_views["front"],
                    "subject_left": subject_views["left"],
                    "subject_back": subject_views["back"],
                    "subject_right": subject_views["right"],
                    "garment_front": garment_front,
                    "garment_back": garment_back,
                }
                body, boundary = _build_multipart_body(fields, files)

                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                connection.request(
                    "POST",
                    "/jobs",
                    body=body,
                    headers={
                        "Content-Type": f"multipart/form-data; boundary={boundary}",
                        "Content-Length": str(len(body)),
                    },
                )
                response = connection.getresponse()
                response.read()
                location = response.getheader("Location")
                connection.close()

                self.assertEqual(response.status, HTTPStatus.SEE_OTHER)
                self.assertEqual(location, "/#running")

                for _ in range(50):
                    time.sleep(0.1)
                    conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn2.request("GET", "/api/jobs/running")
                    r2 = conn2.getresponse()
                    data = json.loads(r2.read().decode("utf-8"))
                    conn2.close()
                    if data and all(j["status"] != "running" for j in data):
                        break

                self.assertTrue(any(d.is_dir() for d in output_root.iterdir()))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_build_job_id_changes_when_input_contents_change(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_root = root / "runs"
            subject_views, garment_front, garment_back = _create_inputs(root)
            job = JobSpec(
                job_name="unit-test-job-id",
                output_root=output_root,
                subject_views=subject_views,
                garment=GarmentInput(
                    front_image=garment_front,
                    back_image=garment_back,
                    category="jacket",
                    layer="outerwear",
                ),
                adapter=AdapterConfig(kind="mock_svg", settings={}),
            )

            original_job_id = build_job_id(job)
            subject_views["front"].write_bytes(b"subject-front-updated")
            updated_job_id = build_job_id(job)

            self.assertNotEqual(original_job_id, updated_job_id)

    def test_build_job_id_changes_when_render_settings_change(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_root = root / "runs"
            subject_views, garment_front, garment_back = _create_inputs(root)
            base_job = JobSpec(
                job_name="unit-test-job-id-settings",
                output_root=output_root,
                subject_views=subject_views,
                garment=GarmentInput(
                    front_image=garment_front,
                    back_image=garment_back,
                    category="jacket",
                    layer="outerwear",
                    style_notes="graphite bomber",
                    fit_notes="regular",
                    target_regions=["upper"],
                ),
                adapter=AdapterConfig(kind="mock_svg", settings={"frame_count": "8"}),
            )
            changed_job = JobSpec(
                job_name=base_job.job_name,
                output_root=base_job.output_root,
                subject_views=base_job.subject_views,
                garment=GarmentInput(
                    front_image=base_job.garment.front_image,
                    back_image=base_job.garment.back_image,
                    category=base_job.garment.category,
                    layer=base_job.garment.layer,
                    style_notes="structured matte black jacket",
                    fit_notes=base_job.garment.fit_notes,
                    target_regions=base_job.garment.target_regions,
                ),
                adapter=AdapterConfig(kind="mock_svg", settings={"frame_count": "12"}),
            )

            self.assertNotEqual(build_job_id(base_job), build_job_id(changed_job))


def _create_inputs(root: Path) -> tuple[dict[str, Path], Path, Path]:
    subject_root = root / "subject"
    garment_root = root / "garment"
    subject_root.mkdir()
    garment_root.mkdir()

    subject_views = {}
    for view in ("front", "left", "back", "right"):
        path = subject_root / f"{view}.jpg"
        path.write_bytes(f"subject-{view}".encode("utf-8"))
        subject_views[view] = path

    garment_front = garment_root / "front.jpg"
    garment_back = garment_root / "back.jpg"
    garment_front.write_bytes(b"garment-front")
    garment_back.write_bytes(b"garment-back")
    return subject_views, garment_front, garment_back


def _build_multipart_body(fields: dict[str, str], files: dict[str, Path]) -> tuple[bytes, str]:
    boundary = "----VirtualTryOnBoundary"
    payload = bytearray()

    for name, value in fields.items():
        payload.extend(f"--{boundary}\r\n".encode("utf-8"))
        payload.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        payload.extend(value.encode("utf-8"))
        payload.extend(b"\r\n")

    for name, path in files.items():
        payload.extend(f"--{boundary}\r\n".encode("utf-8"))
        payload.extend(
            f'Content-Disposition: form-data; name="{name}"; filename="{path.name}"\r\n'.encode("utf-8")
        )
        payload.extend(f"Content-Type: {_content_type_for(path)}\r\n\r\n".encode("utf-8"))
        payload.extend(path.read_bytes())
        payload.extend(b"\r\n")

    payload.extend(f"--{boundary}--\r\n".encode("utf-8"))
    return bytes(payload), boundary


def _content_type_for(path: Path) -> str:
    if path.suffix.lower() == ".svg":
        return "image/svg+xml"
    if path.suffix.lower() == ".png":
        return "image/png"
    return "image/jpeg"


def _metadata_path(path: Path) -> Path:
    return Path(f"{path}.json")


if __name__ == "__main__":
    unittest.main()
