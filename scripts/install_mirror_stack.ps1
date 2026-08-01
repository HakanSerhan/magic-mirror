# install_mirror_stack.ps1 -- Set up Mirror Mode dependencies and pre-cache weights.
# Run from the magic-mirror repo root:
#   powershell -ExecutionPolicy Bypass -File scripts/install_mirror_stack.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

if (-not (Test-Path ".venv\Scripts\activate.ps1")) {
    Write-Host "Virtual environment not found. Run scripts/install_fashn_vton.ps1 first."
    exit 1
}
. .venv\Scripts\activate.ps1

# NB: controlnet-aux is deliberately NOT installed -- pose_extractor.py
# renders the OpenPose skeleton itself, see the note at the top of that file.
Write-Host "[1/4] Installing Python packages for Mirror Mode..."
pip install `
    "diffusers>=0.27" `
    "transformers>=4.40" `
    "accelerate>=0.30" `
    "peft>=0.10" `
    "mediapipe>=0.10.14" `
    "opencv-python>=4.9" `
    "fastapi>=0.110" `
    "uvicorn[standard]>=0.27" `
    "websockets>=12.0" `
    "huggingface-hub>=0.24"

Write-Host ""
Write-Host "[2/4] Pre-caching Mirror Mode weights to .\weights\mirror ..."
$cache = "$PWD\weights\mirror"
New-Item -ItemType Directory -Force -Path $cache | Out-Null

python - <<'PY'
import os
from huggingface_hub import snapshot_download

cache_dir = os.path.abspath(r"./weights/mirror")
print(f"cache_dir = {cache_dir}")

repos = [
    ("Lykon/dreamshaper-8-inpainting", None, None),
    ("lllyasviel/control_v11p_sd15_openpose", None, None),
    ("h94/IP-Adapter", ["models/ip-adapter-plus_sd15.bin", "models/image_encoder/*"], None),
    ("latent-consistency/lcm-lora-sdv1-5", None, None),
]

for repo_id, allow, ignore in repos:
    print(f"-> {repo_id}")
    snapshot_download(
        repo_id=repo_id,
        cache_dir=cache_dir,
        allow_patterns=allow,
        ignore_patterns=ignore,
    )
print("done.")
PY

Write-Host ""
Write-Host "[3/4] Verifying imports..."
python -c "import diffusers, transformers, mediapipe, fastapi, uvicorn, cv2; print('all imports OK')"

Write-Host ""
Write-Host "[4/4] Installation complete. Launch the mirror backend with:"
Write-Host "  .venv\Scripts\python.exe scripts/run_mirror_backend.py --config examples/mirror_backend.json"
