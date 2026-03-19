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

- Python 3.10+
- NVIDIA GPU with 8+ GB VRAM (12 GB+ recommended)
- CUDA 12.x
- A modern browser

## Quick Start

### 1. Set up the environment

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Install FASHN VTON weights

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_fashn_vton.ps1
```

### 3. Start the backend (GPU inference server)

```powershell
.venv\Scripts\python.exe scripts/run_local_backend.py --config examples/local_backend.fashn_vton.json --port 8189
```

Wait for "backend serving on http://127.0.0.1:8189" and model loading to complete.

### 4. Start the UI server

```powershell
.venv\Scripts\python.exe scripts/run_server.py --port 8188
```

### 5. Open the UI

Navigate to `http://127.0.0.1:8188` in your browser.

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
