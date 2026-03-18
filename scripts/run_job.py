from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from virtual_tryon_poc.pipeline import run_job
from virtual_tryon_poc.storage import load_job_spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a multi-view virtual try-on PoC job")
    parser.add_argument("--job", type=Path, required=True, help="Path to a job JSON file")
    args = parser.parse_args()

    job = load_job_spec(args.job.resolve())
    result = run_job(job)
    print(f"job_id={result.job_id}")
    print(f"index={result.index_path}")
    print(f"manifest={result.manifest_path}")
    print(f"orbit={result.orbit_preview_path}")


if __name__ == "__main__":
    main()
