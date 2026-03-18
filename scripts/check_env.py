from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from virtual_tryon_poc.windows_torch import prepare_torch_dll_path


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def can_import(name: str) -> tuple[bool, str]:
    if not has_module(name):
        return False, "not installed"
    try:
        if name == "torch":
            prepare_torch_dll_path(ROOT)
        __import__(name)
    except Exception as error:  # noqa: BLE001
        return False, f"import failed: {error}"
    return True, "installed"


def check_command(name: str) -> bool:
    return shutil.which(name) is not None


def run_nvidia_smi() -> tuple[bool, str]:
    if not check_command("nvidia-smi"):
        return False, "not found"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except Exception as error:  # noqa: BLE001
        return False, str(error)
    return True, result.stdout.strip() or "available"


def status_line(label: str, ok: bool, detail: str) -> str:
    state = "OK" if ok else "MISSING"
    return f"{label:<18} {state:<8} {detail}"


def main() -> None:
    python_ok = sys.version_info >= (3, 10)
    browser_hint = "open index.html or http://127.0.0.1:8080 in any browser"
    ffmpeg_ok = check_command("ffmpeg")
    torch_ok, torch_detail = can_import("torch")
    pillow_ok, pillow_detail = can_import("PIL")
    fastapi_ok, fastapi_detail = can_import("fastapi")
    gpu_ok, gpu_detail = run_nvidia_smi()
    os_name = platform.platform()
    catvton_repo_ok = (ROOT / "third_party" / "CatVTON").exists()

    mock_ready = python_ok
    real_ready = python_ok and ffmpeg_ok and torch_ok and gpu_ok
    catvton_lite_ready = python_ok and torch_ok and gpu_ok and catvton_repo_ok

    print("Virtual Try-On PoC Environment Report")
    print()
    print(status_line("python", python_ok, platform.python_version()))
    print(status_line("browser", True, browser_hint))
    print(status_line("ffmpeg", ffmpeg_ok, shutil.which("ffmpeg") or "not found"))
    print(status_line("torch", torch_ok, torch_detail))
    print(status_line("pillow", pillow_ok, pillow_detail))
    print(status_line("fastapi", fastapi_ok, fastapi_detail))
    print(status_line("nvidia-smi", gpu_ok, gpu_detail))
    print(status_line("catvton_repo", catvton_repo_ok, str(ROOT / "third_party" / "CatVTON")))
    print(status_line("platform", True, os_name))
    print()
    print(f"mock_ui_ready      {'YES' if mock_ready else 'NO'}")
    print(f"real_ai_ready      {'YES' if real_ready else 'NO'}")
    print(f"catvton_lite_ready {'YES' if catvton_lite_ready else 'NO'}")

    if not mock_ready:
        print()
        print("To run the current mock UI PoC, install Python 3.10 or newer.")
        return

    print()
    print("Current mock PoC commands:")
    print("  python scripts/run_server.py --host 127.0.0.1 --port 8080")
    print("  python scripts/run_job.py --job examples/job.json")
    print("  python scripts/run_local_backend.py --config examples/local_backend.mock.json")
    print("  python scripts/run_local_backend.py --config examples/local_backend.catvton_lite.json")

    if not real_ready:
        print()
        print("Missing pieces for a real local AI backend:")
        if not torch_ok:
            print("  - install torch with CUDA support")
        if not ffmpeg_ok:
            print("  - install ffmpeg")
        if not gpu_ok:
            print("  - provide an NVIDIA GPU and working nvidia-smi")
        if not catvton_repo_ok:
            print("  - clone third_party/CatVTON")


if __name__ == "__main__":
    main()
