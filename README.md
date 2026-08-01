# Magic Mirror — Virtual Try-On

AI-powered virtual garment try-on running fully offline on your own GPU.

Magic Mirror ships **two independent try-on systems** that share one web UI:

| | **Batch Try-On** | **Mirror Mode** |
|---|---|---|
| What it does | Upload photos, render still images | Live webcam stream, try-on per frame |
| Model | FASHN VTON 1.5 (972M, maskless) | SD 1.5 + LCM-LoRA, or SDXL Turbo |
| Backend port | 8189 | 8190 (WebSocket) |
| Speed | ~5–10 s per render | ~5–12 FPS |
| Weights on disk | ~2 GB | ~5 GB (SD1.5) / ~14 GB (SDXL) |

They are **not meant to run at the same time** on a 12 GB card — neither stack fits in VRAM next to the other.

---

## Features

### Batch Try-On (FASHN VTON 1.5 backend, port 8189)

**4 Side Try-On** — Provide 4 subject photos (front, left, back, right) and 2 garment photos (front, back). The pipeline renders all 4 views with consistent garment identity, plus optional orbit animation frames.

**Quick Try-On** — Upload a single person photo and one or more garments. The system auto-detects garment categories (tops / bottoms / one-pieces) and renders a single high-quality result. Optionally provide front and back garment photos.

**Outfit Builder** — Select one person photo and multiple garment items (shirt, pants, jacket, etc.). The pipeline applies garments sequentially in the correct order (bottoms → tops → one-pieces), chaining each result as input for the next layer.

### Mirror Mode (live diffusion backend, port 8190)

Real-time try-on from your webcam, served at `/mirror`. The browser streams JPEG frames over a WebSocket; the backend runs pose extraction, body segmentation and a few-step diffusion pass per frame, then streams the result back.

- **Two pipelines**, selected automatically from the config's `base_model`:
  - `sd15_lcm` — Dreamshaper-8-inpainting + ControlNet OpenPose + IP-Adapter Plus + LCM-LoRA, 4 steps, target 12 FPS
  - `sdxl_turbo` — SDXL Turbo + ControlNet-OpenPose-XL + IP-Adapter SDXL, 4 steps, CFG-free, target 5 FPS
- **Backpressure**: when the GPU is busy, incoming frames overwrite the pending slot instead of queuing — a live stream prefers freshness over completeness (`drop_frames_when_busy`).
- **Keypoint smoothing**: One-Euro filter on pose landmarks to stop garments jittering between frames.
- **Garment library**: uploaded garments are "baked" once (embedding + texture cache) so switching garments mid-stream is instant.

## Tech Stack

- **Batch model**: [FASHN VTON 1.5](https://github.com/fashn-AI/fashn-vton) — maskless virtual try-on, 972M parameters
- **Live models**: Diffusers (SD 1.5 / SDXL Turbo) + ControlNet + IP-Adapter
- **Pose / segmentation**: DWPose (ONNX Runtime) for batch, MediaPipe + OpenCV for live
- **Inference**: PyTorch + CUDA
- **UI server**: Python stdlib `http.server`, SPA rendered from Python templates
- **Live backend**: FastAPI + Uvicorn + WebSockets
- **No external services** — everything runs locally

## Requirements

- **OS**: Windows 10/11 (64-bit)
- **Python**: 3.10, 3.11 or 3.12 (**not 3.13** — see [Known Issues](#known-issues))
- **GPU**: NVIDIA GPU with 8+ GB VRAM (12 GB+ recommended)
- **CUDA**: 12.x driver (the CUDA wheels bundle their own runtime)
- **Disk**: ~5 GB for Batch Try-On; +5 GB (SD1.5) or +14 GB (SDXL) if you also install Mirror Mode
- **Browser**: Chrome, Edge, or Firefox (modern version). Mirror Mode needs webcam permission.
- **ffmpeg** (optional): only for MP4 orbit export

---

## Setup & Installation

### Step 1 — Clone the repository

```powershell
git clone https://github.com/HakanSerhan/magic-mirror.git
```

```powershell
cd magic-mirror
```

### Step 2 — Install Batch Try-On (recommended: one script)

This script creates `.venv`, installs CUDA PyTorch, clones and installs the FASHN VTON package, and downloads the ~2 GB weights:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_fashn_vton.ps1
```

<details>
<summary>Manual equivalent, if you prefer to do it step by step</summary>

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

PyTorch **must** come from the CUDA index — plain `pip install torch` gives you a CPU-only build on Windows:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

```powershell
pip install -r requirements.txt
```

```powershell
git clone https://github.com/fashn-AI/fashn-vton-1.5.git third_party/fashn-vton-1.5
```

```powershell
pip install -e third_party/fashn-vton-1.5
```

```powershell
python third_party/fashn-vton-1.5/scripts/download_weights.py --weights-dir ./weights/fashn-vton-1.5
```

</details>

> **Note on the venv:** every command below uses `.venv\Scripts\python.exe` explicitly, so you never have to remember whether the venv is activated. If you do activate it (`.venv\Scripts\Activate.ps1`), your prompt shows `(.venv)`.

After installation, `weights/fashn-vton-1.5/` should contain:

```
weights/fashn-vton-1.5/
├── model.safetensors        # Main diffusion model (~1.9 GB)
├── dwpose/
│   ├── yolox_l.onnx         # Body detection (~207 MB)
│   └── dw-ll_ucoco_384.onnx # Pose estimation (~128 MB)
└── ...
```

### Step 3 (optional) — Install Mirror Mode

Only needed if you want the live webcam mode. Pick **one** stack; both work, SDXL is slower but noticeably more photoreal.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_mirror_stack.ps1
```

or

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_sdxl_stack.ps1
```

These pre-cache the diffusion weights into `weights/mirror/` (~5 GB) and `weights/mirror_sdxl/` (~14 GB) respectively.

### Step 4 — Verify your environment

```powershell
.venv\Scripts\python.exe scripts/check_env.py
```

This reports which of the two stacks are ready to run, and what is missing.

---

## Running the Application

Every setup needs the **UI server**, plus **one** backend.

| Process | Default port | Command |
|---|---|---|
| UI server | 8080 | `scripts/run_server.py` |
| Batch backend (FASHN) | 8189 | `scripts/run_local_backend.py` |
| Live backend (Mirror) | 8190 | `scripts/run_mirror_backend.py` |

### Option A — Batch Try-On

**Terminal 1 — backend:**

```powershell
.venv\Scripts\python.exe scripts/run_local_backend.py --config examples/local_backend.fashn_vton.json --port 8189
```

Startup takes ~20–40 s: PyTorch loads, ONNX pose models load (yellow warnings here are normal), then the diffusion model moves into VRAM. Wait for:

```
backend serving on http://127.0.0.1:8189
mode=fashn_vton
```

If `compile_model` is enabled, the *first* render additionally pays a `torch.compile` cost of ~60–90 s. Later renders are fast.

**Terminal 2 — UI:**

```powershell
.venv\Scripts\python.exe scripts/run_server.py --port 8080
```

Then open **http://127.0.0.1:8080**. The sidebar dot next to "Magic Mirror" turns green when the backend is reachable.

### Option B — Mirror Mode (live)

**Terminal 1 — live backend** (use `mirror_backend.json` for the SD1.5 stack, `mirror_backend_sdxl.json` for SDXL):

```powershell
.venv\Scripts\python.exe scripts/run_mirror_backend.py --config examples/mirror_backend_sdxl.json
```

Wait ~30–90 s for the model to load, then:

```
mirror backend serving on http://127.0.0.1:8190
  health: GET  http://127.0.0.1:8190/health
  stream: WS   ws://127.0.0.1:8190/ws
```

**Terminal 2 — UI:**

```powershell
.venv\Scripts\python.exe scripts/run_server.py --port 8080
```

Then open **http://127.0.0.1:8080/mirror** and allow webcam access.

### Shortcut: start_all.bat

`scripts/start_all.bat` opens both windows for the **SDXL Mirror Mode** setup in one go, using port **8188** for the UI:

```powershell
scripts\start_all.bat
```

It deliberately does *not* start the FASHN backend — the two stacks do not fit in 12 GB VRAM together. Open http://127.0.0.1:8188/mirror afterwards.

### Custom ports

All three processes accept `--host` and `--port`. If you move a backend, tell the UI server where to find it:

```powershell
.venv\Scripts\python.exe scripts/run_server.py --port 8080 --default-backend-url http://127.0.0.1:9000 --mirror-backend-url http://127.0.0.1:9190 --mirror-ws-url ws://127.0.0.1:9190/ws
```

---

## Project Structure

```
magic-mirror/
├── virtual_tryon_poc/
│   ├── adapters/              # Try-on adapter implementations
│   │   ├── base.py            #   TryOnAdapter interface
│   │   ├── http_adapter.py    #   talks to the FASHN backend over HTTP
│   │   ├── command_adapter.py #   shells out to an external renderer
│   │   └── mock_svg.py        #   dependency-free fake, used by tests
│   ├── model_backends/
│   │   └── fashn_vton_worker.py  # FASHN VTON 1.5 inference worker
│   ├── mirror/                # --- Mirror Mode (live diffusion) ---
│   │   ├── backend.py         #   FastAPI + WebSocket server (:8190)
│   │   ├── config.py          #   config dataclasses & pipeline auto-detect
│   │   ├── frame_protocol.py  #   binary frame / JSON control protocol
│   │   ├── pipeline.py        #   SD 1.5 + LCM-LoRA pipeline
│   │   ├── sdxl_pipeline.py   #   SDXL Turbo pipeline
│   │   ├── pose_extractor.py  #   OpenPose-style skeleton rendering
│   │   ├── segmenter.py       #   MediaPipe body/clothing masks
│   │   ├── keypoint_tracker.py#   One-Euro landmark smoothing
│   │   ├── garment_encoder.py #   IP-Adapter embedding cache
│   │   ├── library.py         #   garment "bake" library
│   │   ├── reference.py       #   reference-render helper
│   │   └── templates.py       #   Mirror Mode web page
│   ├── domain.py              # JobSpec, GarmentInput, JobResult
│   ├── consistency.py         # view/orbit request planning, manifests
│   ├── pipeline.py            # batch job orchestration
│   ├── server.py              # UI server, REST API, job queue
│   ├── local_backend.py       # generic backend server + worker interface
│   ├── storage.py             # job ids, input staging, manifests
│   ├── templates.py           # main SPA web UI
│   └── windows_torch.py       # Windows DLL path fixups for torch
├── scripts/
│   ├── run_server.py            # UI server            (:8080)
│   ├── run_local_backend.py     # FASHN backend        (:8189)
│   ├── run_mirror_backend.py    # live backend         (:8190)
│   ├── run_job.py               # render a job from JSON, no UI
│   ├── check_env.py             # environment report
│   ├── start_all.bat            # launch UI + SDXL backend
│   ├── install_fashn_vton.ps1   # venv + torch + FASHN + weights
│   ├── install_mirror_stack.ps1 # SD 1.5 Mirror Mode stack
│   ├── install_sdxl_stack.ps1   # SDXL Turbo Mirror Mode stack
│   ├── wan_turntable.py         # experimental: prompt-driven rotation video
│   └── wan_vace_turntable.py    # experimental: pose-driven rotation video
├── examples/                  # job & backend config templates
├── tests/                     # pytest suite (no GPU required)
├── smoke_assets/              # placeholder images for manual testing
├── third_party/               # cloned upstream repos (git-ignored)
├── weights/                   # downloaded model weights (git-ignored)
├── uploads/                   # user uploads (git-ignored)
└── runs/                      # rendered job output (git-ignored)
```

## API Endpoints

Served by the UI server (default `http://127.0.0.1:8080`).

### Batch Try-On

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Web UI |
| `GET`  | `/form` | Plain upload form (no SPA) |
| `POST` | `/jobs` | Submit 4 Side Try-On job |
| `POST` | `/outfit` | Submit Outfit Builder job |
| `POST` | `/quick-outfit` | Submit Quick Try-On job |
| `GET`  | `/api/jobs` | List all jobs |
| `GET`  | `/api/jobs/running` | List running jobs with progress |
| `GET`  | `/api/jobs/{id}` | Get job details & results |
| `POST` | `/api/jobs/{id}/rerun` | Re-run a completed job |
| `GET`  | `/jobs/{path}` | Serve a rendered artifact |
| `GET`  | `/api/backend/health` | Proxy health check to the FASHN backend |

### Mirror Mode

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/mirror` | Live try-on page |
| `GET`  | `/api/mirror/health` | Proxy health check to the live backend |
| `GET`  | `/api/mirror/garments` | List uploaded garments |
| `POST` | `/api/mirror/garments` | Upload a garment |
| `POST` | `/api/mirror/reference-render` | Render a reference still |
| `POST` | `/api/mirror/bake` | Start baking a garment into the library |
| `GET`  | `/api/mirror/bake/{id}` | Bake job progress |
| `GET`  | `/api/mirror/library/{id}` | Baked garment payload |
| `GET`  | `/uploads/mirror/{path}` | Serve an uploaded garment image |
| `GET`  | `/uploads/mirror_textures/{path}` | Serve a baked texture |

The live backend itself (`:8190`) exposes `GET /health` and the WebSocket `/ws`.

---

## Configuration

### Batch backend — `examples/local_backend.fashn_vton.json`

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

| Key | Meaning |
|---|---|
| `num_timesteps` | Diffusion sampling steps (higher = better quality, slower) |
| `guidance_scale` | Classifier-free guidance strength (higher = more faithful to garment) |
| `garment_photo_type` | `auto`, `flat-lay` or `model` |
| `segmentation_free` | Maskless operation (no separate segmentation pass) |
| `compile_model` | `torch.compile` for faster inference after warmup |

Quick Try-On overrides these with enhanced quality settings (40 timesteps, 2.5 guidance, 3 samples with best-pick).

### Live backend — `examples/mirror_backend.json` / `mirror_backend_sdxl.json`

```json
{
  "host": "127.0.0.1",
  "port": 8190,
  "models": { "base_model": "stabilityai/sdxl-turbo", "...": "..." },
  "inference": {
    "width": 512, "height": 512,
    "num_inference_steps": 4,
    "guidance_scale": 0.0,
    "controlnet_conditioning_scale": 0.7,
    "ip_adapter_scale": 0.85,
    "strength": 0.85,
    "mask_dilate_px": 10, "mask_feather_px": 6
  },
  "runtime": {
    "device": "cuda", "dtype": "float16",
    "enable_xformers": true, "compile_unet": false,
    "cache_dir": "./weights/mirror_sdxl",
    "target_fps": 5,
    "drop_frames_when_busy": true,
    "max_pending_frames": 1
  }
}
```

| Key | Meaning |
|---|---|
| `pipeline_kind` | `sd15_lcm` or `sdxl_turbo`. Omit it and the loader infers it from `base_model` |
| `strength` | How much of the original frame the diffusion pass may overwrite |
| `mask_dilate_px` / `mask_feather_px` | Grow / soften the clothing mask edges |
| `target_fps` | Upper bound on frames sent to the GPU |
| `drop_frames_when_busy` | Discard stale frames instead of queuing them |
| `cache_dir` | Where the Hugging Face snapshots for this stack live |

---

## Turntable video (experimental)

An exploration of turning a try-on render into a 360° rotation video, so an
outfit can be inspected from every side. Not wired into the app — the scripts run
standalone and the findings are written up in
[docs/turntable-video.md](docs/turntable-video.md).

The pipeline is two stages:

```
person photo + garment  ──►  FASHN VTON  ──►  dressed still     (production code)
dressed still + motion  ──►  video model ──►  rotating clip     (experimental)
```

Stage one is solved: the garment's pattern, print and layered sleeves all survive
the try-on. Stage two was measured across three model families, and the useful
result is that **motion has to be supplied, not described**:

- Prompt-driven image-to-video (`scripts/wan_turntable.py`, Wan 2.2 TI2V-5B) gives
  excellent garment detail at 720p but cannot be steered — the same prompt rotates
  the subject at 480p and produces a static clip at 720p.
- Pose-driven video (`scripts/wan_vace_turntable.py`, Wan VACE) takes motion from
  a control video of OpenPose skeletons, and reproduces a filmed turntable's
  rotation exactly.

VACE was validated with the 1.3B checkpoint, which is too small to hold a legible
print or preserve identity. **The pipeline is checkpoint-agnostic and the same
script runs against the larger VACE releases** — `Wan-AI/Wan2.1-VACE-14B-diffusers`
is a drop-in swap, and is where the proven control mechanism meets the quality the
720p runs demonstrated. Its ~28 GB of bf16 weights exceed 31 GB of system RAM, so
that step needs GGUF quantisation (Q4 ≈ 9 GB) or more RAM; see the doc for the
options.

Two setup traps are worth knowing before running any of this on a 12 GB card:

- Wan ships **fp32** weights, so the text encoder and transformer together exceed
  the Windows commit limit. Both scripts encode the prompt in a separate process
  and build the pipeline with `text_encoder=None`.
- Use `--offload sequential`, not the default. Whole-module offload keeps ~9.3 GB
  resident and the driver pages; sequential offload uses under 2 GB **and is
  several times faster**.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest tests/ -q
```

18 tests, all CPU-only — no GPU or model weights required.

- `tests/test_pipeline.py` starts the real UI server and a fake backend, then drives job submission end to end through the mock adapter.
- `tests/test_mirror_pipeline.py` covers the pure units of Mirror Mode: config loading, frame protocol, garment embedding cache, One-Euro filter, keypoint smoother, clothing mask geometry.

The GPU pipelines (`fashn_vton_worker.py`, `mirror/pipeline.py`, `mirror/sdxl_pipeline.py`) and the WebSocket backend are **not** covered by automated tests — verify those manually after changes.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'torch'` | You are not using the venv Python. Run `.venv\Scripts\python.exe` instead of `python`. |
| `ModuleNotFoundError: No module named 'fashn_vton'` | The editable install is missing. Re-run `scripts/install_fashn_vton.ps1`, or `pip install -e third_party/fashn-vton-1.5`. |
| `FileNotFoundError: Missing model weights` | Weights not downloaded or in the wrong place. Re-run `scripts/install_fashn_vton.ps1`. |
| `CUDA available: False` | Install/refresh the NVIDIA driver, verify with `nvidia-smi`, and make sure torch came from the `cu128` index (`pip index` shows `+cu128` in the version). |
| CPU-only torch got installed | `pip uninstall torch torchvision`, then reinstall with `--index-url https://download.pytorch.org/whl/cu128`. |
| `OSError: [Errno 98] Address already in use` | Port taken. Use `--port`, or kill the process holding it. |
| First render is very slow | Normal — `torch.compile` warms up on the first render (~60–90 s). |
| Red dot in the UI sidebar | Backend not reachable. Check the backend terminal and that the ports match. |
| Mirror Mode page loads but stays black | Webcam permission denied, or the live backend isn't running. Check `GET /api/mirror/health`. |
| `CUDA out of memory` in Mirror Mode | You are probably running the FASHN and live backends at once. Run only one. |
| `UserWarning: A NumPy version >=1.22.4` | Harmless version warning. |

## Known Issues

- **Python 3.13 is not supported.** `virtual_tryon_poc/server.py` imports the `cgi` module for multipart parsing, and `cgi` was removed in Python 3.13. Use 3.10–3.12 until the parser is replaced.
- **Batch and live backends cannot share a 12 GB GPU.** Start one at a time.
- **`vc_redist.x64.exe` / `vc_redist.x86.exe` are committed to the repo** (~39 MB). They are the Visual C++ redistributables some ONNX Runtime builds need on a bare Windows install; they should eventually be a download step rather than repo content.

## Limitations

- Back-view rendering quality is inherently limited by pose detection for non-frontal views; the pipeline mitigates this with multi-sample best-pick selection.
- Mirror Mode is a per-frame diffusion pass with no temporal consistency model, so fine garment details shimmer between frames. Keypoint smoothing reduces, but does not remove, this.
- First inference after backend start includes model loading time.
- Video/orbit MP4 export requires `ffmpeg` on `PATH`.
