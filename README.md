# Magic Mirror — Virtual Try-On

AI-powered virtual garment try-on running fully offline with **FASHN VTON 1.5**.

Upload a person photo and garment images, and Magic Mirror renders realistic try-on results using diffusion-based inference on your local GPU.

## Features

### 4 Side Try-On
Provide 4 subject photos (front, left, back, right) and 2 garment photos (front, back). The pipeline renders all 4 views with consistent garment identity, plus optional orbit animation frames.

### Quick Try-On
Upload a single person photo and one or more garments. The system auto-detects garment categories (tops / bottoms / one-pieces) and renders a single high-quality result. Optionally provide front and back garment photos.

### Outfit Builder
Select one person photo and multiple garment items (shirt, pants, jacket, etc.). The pipeline applies garments sequentially in the correct order (bottoms → tops → one-pieces), chaining each result as input for the next layer.

## Tech Stack

- **Model**: [FASHN VTON 1.5](https://github.com/fashn-AI/fashn-vton) — maskless virtual try-on, 972M parameters
- **Inference**: PyTorch + CUDA, ~5-10s per render on RTX-class GPU
- **Backend**: Python HTTP server for GPU inference (port 8189)
- **Frontend**: Python HTTP server with SPA web UI (port 8188)
- **No external services** — everything runs locally

## Requirements

- **OS**: Windows 10/11 (64-bit)
- **Python**: 3.10 or higher
- **GPU**: NVIDIA GPU with 8+ GB VRAM (12 GB+ recommended)
- **CUDA**: 12.x (CUDA toolkit must be installed and visible in PATH)
- **Disk**: ~5 GB free (model weights ~2 GB + Python packages ~3 GB)
- **Browser**: Chrome, Edge, or Firefox (modern version)

## Setup & Installation

### Step 1 — Clone the repository

```powershell
git clone <repo-url> magic-mirror
cd magic-mirror
```

### Step 2 — Create a Python virtual environment

A virtual environment isolates the project dependencies from your system Python. All subsequent commands **must** use this `.venv`.

```powershell
python -m venv .venv
```

Activate it:

```powershell
# PowerShell
.venv\Scripts\Activate.ps1

# CMD
.venv\Scripts\activate.bat

# Git Bash / MSYS2
source .venv/Scripts/activate
```

> **Tip:** After activation your prompt will show `(.venv)`. If you open a new terminal you need to activate again.

### Step 3 — Install Python dependencies

```powershell
pip install -r requirements.txt
```

This installs PyTorch (with CUDA support), Transformers, Diffusers, Pillow, NumPy, and other required packages. The download is ~2-3 GB on a fresh install.

Verify that PyTorch sees your GPU:

```powershell
python -c "import torch; print('PyTorch', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

Expected output (example):
```
PyTorch 2.10.0+cu128
CUDA available: True
GPU: NVIDIA GeForce RTX 4090
```

If `CUDA available: False`, check your NVIDIA driver and CUDA toolkit installation.

### Step 4 — Download model weights

The FASHN VTON 1.5 model weights (~2 GB) must be downloaded once:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_fashn_vton.ps1
```

This places the weights under `weights/fashn-vton-1.5/`. The directory should contain:

```
weights/fashn-vton-1.5/
├── model.safetensors        # Main diffusion model
├── config.json
├── dwpose/
│   ├── yolox_l.onnx         # Body detection model
│   └── dw-ll_ucoco_384.onnx # Pose estimation model
└── ...
```

> **Note:** If you get `FileNotFoundError: Missing model weights` when starting the backend, the weights are missing or in the wrong directory. Re-run the download script.

## Running the Application

The project consists of **two servers** that must run simultaneously:

| Server | Port | Purpose |
|--------|------|---------|
| **Backend** | 8189 | GPU inference — loads the model and renders try-on images |
| **Frontend** | 8080 | Web UI — serves the SPA and manages job queue |

### Step 1 — Start the backend (GPU inference server)

Open a terminal, activate the venv, and run:

```powershell
.venv\Scripts\python.exe scripts/run_local_backend.py --config examples/local_backend.fashn_vton.json --port 8189
```

**What happens during startup:**
1. PyTorch and model dependencies are loaded (~5-10 seconds)
2. ONNX pose detection models are loaded (you may see yellow warnings — this is normal)
3. FASHN VTON diffusion model is loaded into GPU VRAM (~10-20 seconds)
4. If `compile_model` is enabled, the first inference will trigger `torch.compile` (~60-90 seconds extra on first render only)

**Wait for this message before proceeding:**
```
backend serving on http://127.0.0.1:8189
mode=fashn_vton
```

> **Keep this terminal open.** The backend must stay running while you use the application.

### Step 2 — Start the frontend (UI server)

Open a **second terminal**, activate the venv, and run:

```powershell
.venv\Scripts\python.exe scripts/run_server.py --port 8080
```

You should see:
```
serving on http://127.0.0.1:8080
output_root=...\runs
upload_root=...\uploads
default_backend_url=http://127.0.0.1:8189
```

> **Keep this terminal open too.**

### Step 3 — Open the UI

Navigate to **http://127.0.0.1:8080** in your browser.

The sidebar shows a green dot next to "Magic Mirror" when the backend is reachable. If you see a red dot, the backend is either still loading or not running.

### Custom ports (optional)

Both servers accept `--host` and `--port` arguments. If you change the backend port, tell the frontend where to find it:

```powershell
# Backend on custom port
.venv\Scripts\python.exe scripts/run_local_backend.py --config examples/local_backend.fashn_vton.json --port 9000

# Frontend pointing to custom backend
.venv\Scripts\python.exe scripts/run_server.py --port 8080 --default-backend-url http://127.0.0.1:9000
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'torch'` | You are not using the `.venv` Python. Run `.venv\Scripts\python.exe` instead of `python`. |
| `FileNotFoundError: Missing model weights` | Model weights not downloaded. Run `scripts/install_fashn_vton.ps1`. |
| `CUDA available: False` | Install NVIDIA drivers and CUDA toolkit. Verify with `nvidia-smi`. |
| `OSError: [Errno 98] Address already in use` | Another process is using the port. Change the port with `--port` or kill the existing process. |
| Backend starts but first render is very slow | Normal on first run — `torch.compile` optimizes the model (~60-90s). Subsequent renders are fast (~5-10s). |
| Red dot in UI sidebar | Backend is not reachable. Check that the backend terminal is running and the port matches. |
| `UserWarning: A NumPy version >=1.22.4` | Harmless version warning. Does not affect functionality. |

## Project Structure

```
magic-mirror/
├── virtual_tryon_poc/
│   ├── adapters/           # Backend adapter interfaces (http, command)
│   ├── model_backends/     # FASHN VTON worker implementation
│   ├── domain.py           # Core data structures (JobSpec, etc.)
│   ├── pipeline.py         # Job orchestration & rendering pipeline
│   ├── server.py           # HTTP server, API endpoints, job management
│   ├── templates.py        # SPA web UI (HTML/CSS/JS)
│   ├── local_backend.py    # Local GPU inference server
│   └── storage.py          # File system utilities
├── scripts/
│   ├── run_server.py       # Start the UI server
│   ├── run_local_backend.py # Start the GPU backend
│   └── install_fashn_vton.ps1 # Download model weights
├── examples/               # Config templates
├── tests/                  # Test suite
└── smoke_assets/           # Placeholder images for testing
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Web UI |
| `POST` | `/jobs` | Submit 4 Side Try-On job |
| `POST` | `/outfit` | Submit Outfit Builder job |
| `POST` | `/quick-outfit` | Submit Quick Try-On job |
| `GET`  | `/api/jobs/running` | List running jobs with progress |
| `GET`  | `/api/jobs/{id}` | Get job details & results |
| `POST` | `/api/jobs/{id}/rerun` | Re-run a completed job |
| `GET`  | `/api/backend/health` | Check backend status |

## Backend Config

FASHN VTON backend configuration (`examples/local_backend.fashn_vton.json`):

```json
{
  "mode": "fashn_vton",
  "settings": {
    "weights_dir": "./weights/fashn-vton-1.5",
    "device": "cuda",
    "num_timesteps": "30",
    "guidance_scale": "2.0",
    "garment_photo_type": "auto",
    "segmentation_free": true,
    "compile_model": true
  }
}
```

Key parameters:
- `num_timesteps`: Diffusion sampling steps (higher = better quality, slower)
- `guidance_scale`: Classifier-free guidance strength (higher = more faithful to garment)
- `segmentation_free`: Maskless operation (no separate segmentation needed)
- `compile_model`: Use `torch.compile` for faster inference after warmup

Quick Try-On automatically uses enhanced quality settings (40 timesteps, 2.5 guidance, 3 samples with best-pick).

## Tests

```powershell
python -m pytest tests/ -x -q
```

## Limitations

- Back-view rendering quality is inherently limited by pose detection for non-frontal views; the pipeline mitigates this with multi-sample best-pick selection
- First inference after backend start includes model loading time (~60-90s)
- Video/orbit export requires `ffmpeg` for MP4 output
