"""Report which Magic Mirror stacks are ready to run on this machine.

    .venv\\Scripts\\python.exe scripts/check_env.py

Checks three layers independently:

    ui          -- the web UI server (stdlib only, always available)
    batch       -- FASHN VTON 1.5 backend on :8189
    mirror      -- live diffusion backend on :8190
"""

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

from virtual_tryon_poc.windows_torch import prepare_torch_dll_path  # noqa: E402


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def can_import(name: str) -> tuple[bool, str]:
    if not has_module(name):
        return False, "not installed"
    try:
        if name == "torch":
            prepare_torch_dll_path(ROOT)
        module = __import__(name)
    except Exception as error:  # noqa: BLE001
        return False, f"import failed: {error}"
    return True, getattr(module, "__version__", "installed")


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


def check_torch_cuda() -> tuple[bool, str]:
    """Report torch build + whether it can actually see a GPU."""
    if not has_module("torch"):
        return False, "not installed"
    try:
        prepare_torch_dll_path(ROOT)
        import torch
    except Exception as error:  # noqa: BLE001
        return False, f"import failed: {error}"

    if not torch.cuda.is_available():
        hint = "CPU-only build" if "+cu" not in torch.__version__ else "no usable GPU"
        return False, f"{torch.__version__} ({hint})"
    return True, f"{torch.__version__} on {torch.cuda.get_device_name(0)}"


def check_fashn_weights() -> tuple[bool, str]:
    """The backend needs the diffusion model plus both DWPose ONNX models."""
    root = ROOT / "weights" / "fashn-vton-1.5"
    required = [
        root / "model.safetensors",
        root / "dwpose" / "yolox_l.onnx",
        root / "dwpose" / "dw-ll_ucoco_384.onnx",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        return False, f"missing {', '.join(missing)} under {root}"
    return True, str(root)


def check_mirror_weights() -> tuple[bool, str]:
    """Either mirror stack is enough to run Mirror Mode."""
    found = [
        name
        for name, path in (
            ("sd15", ROOT / "weights" / "mirror"),
            ("sdxl", ROOT / "weights" / "mirror_sdxl"),
        )
        if path.is_dir() and any(path.iterdir())
    ]
    if not found:
        return False, "no cached weights under weights/mirror or weights/mirror_sdxl"
    return True, f"cached: {', '.join(found)}"


def status_line(label: str, ok: bool, detail: str) -> str:
    state = "OK" if ok else "MISSING"
    return f"{label:<18} {state:<8} {detail}"


def main() -> None:
    python_ok = (3, 10) <= sys.version_info < (3, 13)
    python_detail = platform.python_version()
    if sys.version_info >= (3, 13):
        python_detail += "  (unsupported: server.py needs the 'cgi' module, removed in 3.13)"
    elif sys.version_info < (3, 10):
        python_detail += "  (too old, need 3.10+)"

    gpu_ok, gpu_detail = run_nvidia_smi()
    torch_ok, torch_detail = check_torch_cuda()
    pillow_ok, pillow_detail = can_import("PIL")
    numpy_ok, numpy_detail = can_import("numpy")
    ffmpeg_ok = check_command("ffmpeg")

    fashn_pkg_ok, fashn_pkg_detail = can_import("fashn_vton")
    fashn_weights_ok, fashn_weights_detail = check_fashn_weights()
    onnx_ok, onnx_detail = can_import("onnxruntime")

    mirror_modules = ["fastapi", "uvicorn", "websockets", "cv2", "mediapipe", "diffusers", "transformers"]
    mirror_results = {name: can_import(name) for name in mirror_modules}
    mirror_deps_ok = all(ok for ok, _ in mirror_results.values())
    mirror_weights_ok, mirror_weights_detail = check_mirror_weights()

    ui_ready = python_ok
    batch_ready = python_ok and torch_ok and fashn_pkg_ok and fashn_weights_ok and onnx_ok
    mirror_ready = python_ok and torch_ok and mirror_deps_ok and mirror_weights_ok

    print("Magic Mirror Environment Report")
    print()
    print("-- core --")
    print(status_line("python", python_ok, python_detail))
    print(status_line("platform", True, platform.platform()))
    print(status_line("nvidia-smi", gpu_ok, gpu_detail))
    print(status_line("torch+cuda", torch_ok, torch_detail))
    print(status_line("pillow", pillow_ok, pillow_detail))
    print(status_line("numpy", numpy_ok, numpy_detail))
    print(status_line("ffmpeg", ffmpeg_ok, shutil.which("ffmpeg") or "not found (only needed for MP4 orbit export)"))
    print()
    print("-- batch try-on (FASHN VTON 1.5, :8189) --")
    print(status_line("fashn_vton", fashn_pkg_ok, fashn_pkg_detail))
    print(status_line("onnxruntime", onnx_ok, onnx_detail))
    print(status_line("fashn weights", fashn_weights_ok, fashn_weights_detail))
    print()
    print("-- mirror mode (live diffusion, :8190) --")
    for name, (ok, detail) in mirror_results.items():
        print(status_line(name, ok, detail))
    print(status_line("mirror weights", mirror_weights_ok, mirror_weights_detail))
    print()
    print(f"ui_ready           {'YES' if ui_ready else 'NO'}")
    print(f"batch_tryon_ready  {'YES' if batch_ready else 'NO'}")
    print(f"mirror_mode_ready  {'YES' if mirror_ready else 'NO'}")

    if not python_ok:
        print()
        print("Install Python 3.10, 3.11 or 3.12 and recreate .venv.")
        return

    print()
    print("Commands:")
    print("  ui server      .venv\\Scripts\\python.exe scripts/run_server.py --port 8080")
    if batch_ready:
        print("  batch backend  .venv\\Scripts\\python.exe scripts/run_local_backend.py"
              " --config examples/local_backend.fashn_vton.json --port 8189")
    if mirror_ready:
        print("  live backend   .venv\\Scripts\\python.exe scripts/run_mirror_backend.py"
              " --config examples/mirror_backend_sdxl.json")
    print("  mock render    .venv\\Scripts\\python.exe scripts/run_job.py --job examples/job.json")

    if not batch_ready or not mirror_ready:
        print()
        print("To fix:")
        if not torch_ok:
            print("  - install CUDA torch:  pip install torch torchvision"
                  " --index-url https://download.pytorch.org/whl/cu128")
        if not gpu_ok:
            print("  - provide an NVIDIA GPU with a working nvidia-smi")
        if not batch_ready and (not fashn_pkg_ok or not fashn_weights_ok or not onnx_ok):
            print("  - run scripts/install_fashn_vton.ps1  (clones third_party/fashn-vton-1.5"
                  " and downloads weights)")
        if not mirror_ready and (not mirror_deps_ok or not mirror_weights_ok):
            missing = [name for name, (ok, _) in mirror_results.items() if not ok]
            if missing:
                print(f"  - Mirror Mode packages missing: {', '.join(missing)}")
            print("  - run scripts/install_mirror_stack.ps1 (SD 1.5)"
                  " or scripts/install_sdxl_stack.ps1 (SDXL Turbo)")


if __name__ == "__main__":
    main()
