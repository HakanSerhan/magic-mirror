$ErrorActionPreference = "Stop"

Write-Host "Installing CatVTON lite dependencies into the current Python environment..."
python -m pip install --user --index-url https://download.pytorch.org/whl/cu121 torch==2.4.0 torchvision==0.19.0
python -m pip install --user -r requirements-catvton-lite.txt

Write-Host ""
Write-Host "Installation completed."
Write-Host "First CatVTON run will still download model weights from Hugging Face."
