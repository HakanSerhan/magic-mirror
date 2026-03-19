# install_fashn_vton.ps1 -- Set up FASHN VTON 1.5 for local inference.
# Run from the magic-mirror repo root:  powershell -File scripts/install_fashn_vton.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

# 1. Create / activate venv
if (-not (Test-Path ".venv\Scripts\activate.ps1")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
}
. .venv\Scripts\activate.ps1

# 2. Upgrade pip
python -m pip install --upgrade pip

# 3. Install PyTorch with CUDA 12.8 (RTX 50xx / Ampere+)
Write-Host "Installing PyTorch (CUDA 12.8)..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 4. Clone and install FASHN VTON 1.5
if (-not (Test-Path "third_party\fashn-vton-1.5")) {
    Write-Host "Cloning FASHN VTON 1.5..."
    git clone https://github.com/fashn-AI/fashn-vton-1.5.git third_party/fashn-vton-1.5
}
Write-Host "Installing fashn-vton package..."
pip install -e third_party/fashn-vton-1.5

# 5. Download model weights (~2 GB)
if (-not (Test-Path "weights\fashn-vton-1.5\model.safetensors")) {
    Write-Host "Downloading model weights..."
    python third_party/fashn-vton-1.5/scripts/download_weights.py --weights-dir ./weights/fashn-vton-1.5
} else {
    Write-Host "Weights already downloaded."
}

# 6. Verify
Write-Host "`nVerifying installation..."
python -c "from fashn_vton import TryOnPipeline; print('fashn_vton OK')"
python -c "import torch; print(f'torch {torch.__version__}  CUDA {torch.cuda.is_available()}')"

Write-Host "`nInstallation complete. Start the backend with:"
Write-Host "  .venv\Scripts\python.exe scripts/run_local_backend.py --config examples/local_backend.fashn_vton.json"
