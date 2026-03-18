from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from virtual_tryon_poc.domain import AdapterConfig, GarmentInput, JobSpec
from virtual_tryon_poc.local_backend import LocalBackendConfig, create_local_backend_server
from virtual_tryon_poc.pipeline import run_job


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


if __name__ == "__main__":
    unittest.main()
