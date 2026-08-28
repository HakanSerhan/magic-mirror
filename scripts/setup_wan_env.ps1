# setup_wan_env.ps1 -- build the separate venv the turntable video scripts use.
#
# Kept out of the main .venv on purpose: these pull a different diffusers
# generation than the FASHN stack runs on, and the try-on backend must not be
# disturbed by video experiments.
#
#   powershell -ExecutionPolicy Bypass -File scripts/setup_wan_env.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
$venv = ".venv-wan"

if (-not (Test-Path "$venv\Scripts\python.exe")) {
    Write-Host "[1/4] Creating $venv ..."
    python -m venv $venv
} else {
    Write-Host "[1/4] $venv already exists"
}
$py = "$PWD\$venv\Scripts\python.exe"

# PyTorch must come from the CUDA index; plain PyPI gives a CPU-only build on
# Windows and every generation would then run on the processor.
Write-Host "[2/4] Installing PyTorch (CUDA 12.8) ..."
& $py -m pip install --upgrade pip --quiet
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --quiet

Write-Host "[3/4] Installing diffusers stack ..."
# `gguf` is what lets diffusers read quantised single-file checkpoints, which is
# the only way a 14B model fits this machine's system RAM.
& $py -m pip install diffusers transformers accelerate safetensors sentencepiece `
    protobuf ftfy imageio imageio-ffmpeg opencv-python gguf --quiet

# torch's c10_cuda.dll needs libomp140.x86_64.dll on this machine; the repo ships
# one under runtime_dlls/. Registering it here means no caller has to care.
Write-Host "[4/4] Installing Windows DLL shim ..."
$shim = @'
import os
from pathlib import Path

if os.name == "nt" and hasattr(os, "add_dll_directory"):
    _repo = Path(__file__).resolve().parents[3]
    for _d in (_repo / "runtime_dlls", Path(__file__).resolve().parent / "torch" / "lib"):
        if _d.is_dir():
            try:
                os.add_dll_directory(str(_d))
            except OSError:
                pass
'@
$shim | Out-File -FilePath "$PWD\$venv\Lib\site-packages\sitecustomize.py" -Encoding utf8

& $py -c "import torch, diffusers, gguf; print(f'torch {torch.__version__} cuda={torch.cuda.is_available()}'); print(f'diffusers {diffusers.__version__}')"

Write-Host ""
Write-Host "Done. Next: download weights with"
Write-Host "  $venv\Scripts\python.exe scripts/_download_wan_stack.py --vace-14b"
