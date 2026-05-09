# install_sdxl_stack.ps1 -- Phase Y: SDXL Turbo + ControlNet XL + IP-Adapter SDXL
# Run from the magic-mirror repo root:
#   powershell -ExecutionPolicy Bypass -File scripts/install_sdxl_stack.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

if (-not (Test-Path ".venv\Scripts\activate.ps1")) {
    Write-Host "Virtual environment not found. Run scripts/install_fashn_vton.ps1 first."
    exit 1
}
. .venv\Scripts\activate.ps1

Write-Host "[1/3] Ensuring Python deps are SDXL-Turbo capable..."
pip install --upgrade `
    "diffusers>=0.27" `
    "transformers>=4.40" `
    "accelerate>=1.0" `
    "peft>=0.10" `
    "huggingface-hub>=0.24" `
    "safetensors>=0.4"

Write-Host ""
Write-Host "[2/3] Pre-caching SDXL Turbo + ControlNet + IP-Adapter weights to .\weights\mirror_sdxl ..."
$cache = "$PWD\weights\mirror_sdxl"
New-Item -ItemType Directory -Force -Path $cache | Out-Null
python "$PSScriptRoot\_download_sdxl_stack.py"

Write-Host ""
Write-Host "[3/3] Verifying imports..."
python -c "from diffusers import StableDiffusionXLControlNetInpaintPipeline, ControlNetModel, EulerAncestralDiscreteScheduler; print('SDXL imports OK')"

Write-Host ""
Write-Host "Installation complete. Launch the SDXL mirror backend with:"
Write-Host "  .venv\Scripts\python.exe scripts/run_mirror_backend.py --config examples/mirror_backend_sdxl.json"
