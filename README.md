# Virtual Try-On PoC

This repository contains a standard-library-only PoC for a consistent multi-view try-on workflow.

The PoC accepts:
- 4 subject photos: `front`, `left`, `back`, `right`
- 2 garment photos: `front`, `back`
- garment metadata: category, layer, notes

It produces:
- a staged job package under `runs/<job_id>/`
- 4 consistent render outputs
- orbit frames for a pseudo-video preview
- HTML previews and JSON manifests

The default renderer is `mock_svg`. The repository also supports two real integration paths for local inference:
- `local_http`
- `command`

There is now a third local backend mode for an actual model:
- `catvton_lite`

## What Runs Now

This repository already includes a local UI and runs fully offline with the standard library.

Current state:
- local upload UI exists
- local job runner exists
- local HTML preview exists
- no external Python packages are required
- no internet access is required
- a real local model can now be connected through `local_http` or `command`

What you need right now:
- Python `3.10+`
- a browser
- 4 subject images: `front`, `left`, `back`, `right`
- 2 garment images: `front`, `back`

## Quick Start

1. Create a job JSON based on [examples/job.json](/c:/Users/Emirhan/Desktop/VirtualTryOn/examples/job.json).
2. Run:

```powershell
python scripts/run_job.py --job examples/job.json
```

3. Open the generated preview:

```text
runs/<job_id>/index.html
```

## Upload UI

Run the local web UI:

```powershell
python scripts/run_server.py --host 127.0.0.1 --port 8080
```

Then open `http://127.0.0.1:8080`.

The UI now lets you choose:
- `Mock SVG`
- `Local HTTP Backend`
- `Direct Command`

For a real local model, keep using `Local HTTP Backend` and point it to a backend started with `catvton_lite`.

## Environment Check

You can inspect the current machine readiness with:

```powershell
python scripts/check_env.py
```

The script reports two things:
- whether the current machine is ready for the mock UI PoC
- whether the current machine is ready for a real local AI backend

## What This PoC Solves

- keeps all 4 views under one shared garment identity
- generates deterministic view seeds from the same garment token
- stages all inputs/outputs in one reproducible job folder
- leaves a clean adapter seam for a real model backend

## Where A Real Model Fits

Replace or extend `mock_svg` with an adapter that calls:
- a local diffusion pipeline
- a separate GPU inference service
- a command-line model runner

The adapter interface lives in [virtual_tryon_poc/adapters/base.py](/c:/Users/Emirhan/Desktop/VirtualTryOn/virtual_tryon_poc/adapters/base.py).

Key integration files:
- [virtual_tryon_poc/adapters/http_adapter.py](/c:/Users/Emirhan/Desktop/VirtualTryOn/virtual_tryon_poc/adapters/http_adapter.py)
- [virtual_tryon_poc/local_backend.py](/c:/Users/Emirhan/Desktop/VirtualTryOn/virtual_tryon_poc/local_backend.py)
- [scripts/run_local_backend.py](/c:/Users/Emirhan/Desktop/VirtualTryOn/scripts/run_local_backend.py)
- [virtual_tryon_poc/model_backends/catvton_lite.py](/c:/Users/Emirhan/Desktop/VirtualTryOn/virtual_tryon_poc/model_backends/catvton_lite.py)

## Local Backend Modes

`mock_svg` mode works immediately and is useful for validating the local UI to local backend path:

```powershell
python scripts/run_local_backend.py --config examples/local_backend.mock.json
python scripts/run_server.py --host 127.0.0.1 --port 8080
```

Then choose `Local HTTP Backend` in the UI and keep `SVG` as the output format.

`catvton_lite` mode is the first real-model backend in this repo. It wraps the official [CatVTON](https://github.com/Zheng-Chong/CatVTON) code under [third_party/CatVTON](/c:/Users/Emirhan/Desktop/VirtualTryOn/third_party/CatVTON), but uses a heuristic mask fallback so it can at least be tested on Windows without DensePose/SCHP.

Important constraints for `catvton_lite`:
- non-commercial license inherited from CatVTON
- quality is limited because heuristic masks replace the official automasker
- `4 GB` VRAM may still be too tight; low resolution and fewer steps are configured to maximize the chance of a run
- the first run downloads model weights from Hugging Face

Suggested test commands:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_catvton_lite.ps1
python scripts/run_local_backend.py --config examples/local_backend.catvton_lite.json --port 8189
python scripts/run_server.py --host 127.0.0.1 --port 8080 --default-backend-url http://127.0.0.1:8189
```

Or with CLI only:

```powershell
python scripts/run_job.py --job examples/job.catvton_lite.json
```

`command` mode is for a real local model runner that already exists on your machine. The backend reads a JSON config and executes command arrays with placeholders.

Useful placeholders:
- `{subject_image}`
- `{subject_front}`
- `{subject_left}`
- `{subject_back}`
- `{subject_right}`
- `{garment_front}`
- `{garment_back}`
- `{output}`
- `{prompt}`
- `{negative_prompt}`
- `{angle}`
- `{yaw}`
- `{seed}`
- `{frame_index}`
- `{category}`
- `{layer}`

Typical backend config:

```json
{
  "mode": "command",
  "view_command": [
    "python",
    "my_real_model_runner.py",
    "--subject",
    "{subject_image}",
    "--garment-front",
    "{garment_front}",
    "--garment-back",
    "{garment_back}",
    "--output",
    "{output}",
    "--prompt",
    "{prompt}"
  ],
  "orbit_command": [
    "python",
    "my_real_model_runner.py",
    "--subject",
    "{subject_front}",
    "--garment-front",
    "{garment_front}",
    "--garment-back",
    "{garment_back}",
    "--output",
    "{output}",
    "--prompt",
    "{prompt}",
    "--yaw",
    "{yaw}"
  ]
}
```

When you use `command` or `local_http`, make sure `output_format` in the UI matches what the backend writes.

## Suggested Real Backend Path

For a real MVP matching this PoC shape:
- multi-view preprocessing: `SAM2`, `DensePose`, body parsing
- canonical body/garment state: your own consistency layer
- render/refine backend: a diffusion or try-on model per view
- orbit/video: render deterministic frames first, then apply temporal refinement

## What A Real Local AI Version Needs

If you want actual local try-on instead of the current mock renderer, you will need more than this repo:

- `Ubuntu` or `WSL2` is the safer path
- NVIDIA GPU with enough VRAM
- local model weights
- `ffmpeg`
- `torch` and CUDA-compatible runtime
- a real adapter implementation behind `virtual_tryon_poc/adapters`

Practical minimum for a believable local AI PoC:
- RTX `4090` / `3090` class GPU or better
- `24 GB` VRAM is the comfortable target
- CUDA `12.x`
- enough disk for checkpoints and cache

This repository currently gives you the UI, job orchestration, staging, preview pages, and adapter seam. It does not yet give you the model itself.

## Example Files

- mock job config: [examples/job.json](/c:/Users/Emirhan/Desktop/VirtualTryOn/examples/job.json)
- local http job config: [examples/job.local_http.json](/c:/Users/Emirhan/Desktop/VirtualTryOn/examples/job.local_http.json)
- mock local backend config: [examples/local_backend.mock.json](/c:/Users/Emirhan/Desktop/VirtualTryOn/examples/local_backend.mock.json)
- command backend template: [examples/local_backend.command.template.json](/c:/Users/Emirhan/Desktop/VirtualTryOn/examples/local_backend.command.template.json)
- CatVTON lite backend config: [examples/local_backend.catvton_lite.json](/c:/Users/Emirhan/Desktop/VirtualTryOn/examples/local_backend.catvton_lite.json)
- CatVTON lite job config: [examples/job.catvton_lite.json](/c:/Users/Emirhan/Desktop/VirtualTryOn/examples/job.catvton_lite.json)

## Limitations

- no actual garment transfer yet
- no segmentation or pose extraction yet
- no video export file because `ffmpeg` is not available in this environment
- generated orbit output is an HTML animation over SVG frames

## Tests

```powershell
python -m unittest discover -s tests
```
