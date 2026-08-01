# FVHuman turntable spike — findings and patches

Feasibility spike for the turntable feature: given a person photo (plus optional
extra angles) and a 360° reference video, generate the person rotating.

Model evaluated: [FVHuman](https://github.com/harlanhong/FVHuman) (CVPR 2025
Highlight, HKUST + Adobe Research). Chosen because it is the only released model
that takes **multiple reference images** and picks per frame which one to draw
appearance from — which maps directly onto "one photo required, more optional".

**License: CC BY-SA 4.0.** Share-alike. Fine for research and internal use;
needs legal review before shipping in a closed-source product.

---

## Environment

Everything lives outside the main project so the working FASHN stack is untouched:

| Thing | Location |
|---|---|
| Upstream checkout | `third_party/FVHuman/` (git-ignored) |
| Separate venv | `.venv-fvhuman/` (git-ignored) |
| Trained checkpoint | `weights/fvhuman/net-40000.pth` (9.5 GB, fp32) |
| Pretrained pieces | `weights/fvhuman/pretrained/` (~6.4 GB) |
| Download script | `scripts/_download_fvhuman_stack.py` |

The upstream `requirements.txt` pins `torch==2.0.1`, which predates Blackwell and
cannot run on an RTX 50-series card. The venv instead uses torch 2.11.0+cu128
with `diffusers==0.30.3` / `transformers==4.46.3` — recent enough for the GPU,
close enough to the pinned versions that no API porting was needed.

`xformers` is not installed (no wheel for this combination); PyTorch SDPA is used.

DWPose reuses the ONNX models the FASHN stack already downloaded, so nothing is
duplicated. `onnxruntime-gpu` is pinned to 1.24.4 — 1.28 requires CUDA 13.

Windows needs `libomp140.x86_64.dll` on the DLL path for `torch` to import; the
venv gets a `sitecustomize.py` that registers `runtime_dlls/` automatically.

---

## Patches applied to third_party/FVHuman

`third_party/` is git-ignored, so these are recorded here. Each is marked with a
`PATCHED:` comment at the site.

### 1. `inference_video_full.py` — fp16 never took effect *(the important one)*

Two independent bugs left the whole model in fp32:

- `reference_unet`, `denoising_unet`, `pose_guider`, `attn_guider` and `env_proj`
  are created with `.to(device="cuda")` and **no dtype**.
- `log_validation()` declares `dtype=torch.float32` as a default and `main()`
  never passes it, so its `vae = vae.to(dtype=dtype)` lines actively **undo** the
  fp16 cast `main()` had applied to the VAE and image encoder.

Net effect: `weight_dtype: fp16` in the config did nothing. 2.38 B parameters at
4 bytes = **9.5 GB of weights**, which matches the checkpoint size exactly. On the
authors' H100 this is invisible; on a 12 GB card it leaves ~2 GB for activations
and the driver pages GPU memory to system RAM.

Measured impact: a 16-frame clip went from **not finishing in 90 minutes** to
**4 minutes** (12.67 s/step).

Fix: cast the assembled model after loading the checkpoint, and pass
`dtype=weight_dtype` into `log_validation`.

### 2. `pipelines/pipeline_pose2vid_..._spatial_selection.py` — `pdb.set_trace()` in the denoising loop

Upstream wraps the UNet, runs a full `ptflops` FLOP analysis **on every denoising
step**, then drops into `pdb`. Non-interactively this raises `BdbQuit` and the run
dies. The whole profiling block was removed, keeping the real UNet call.

### 3. `dwpose_tools/dwpose/wholebody.py` — hardcoded cluster paths

Pointed at `/apdcephfs_cq8/.../dwpose_tools/*.onnx`. Now defaults to the repo's
own DWPose models with a `DWPOSE_DIR` environment override.

### 4. `inference_video_full.py` — dead imports that break the run

- `from datasets.video_anyone import VideoDataset` — **the module does not exist
  in the repo**, and `VideoDataset` is never used.
- `from utils.video_level_evaluation import ...` — pulls in `lpips` for
  training-time metrics that inference never computes.

### 5. `inference_video_full.py` — sliding-context knobs exposed

`context_frames` / `context_overlap` / `context_batch_size` are now readable from
the config so VRAM can be traded against temporal context without editing code.

### 6. Config schema

The shipped `configs/inference/inference_ted.yaml` **does not match the code**.
`inference_video_full.py` reads `ref_imgs_path`, `target_image_path`,
`data.params.image_size`, `validation.denoising_steps`, `validation.guidance_scale`
and `wandb_key` — none of which exist in that file. Working configs were derived
from the code and live in `configs/inference/magic_mirror*.yaml`.

### Missing pip dependencies

Not in the upstream requirements but imported: `fvcore`, `ptflops`, `pandas`,
`wandb`, `controlnet-aux`, plus `scikit-learn`, `timm`, `termcolor`, `loguru`.

---

## How it runs

```powershell
.venv-fvhuman\Scripts\python.exe -u third_party\FVHuman\inference_video_full.py `
  --config configs/inference/magic_mirror.yaml `
  --checkpoint_path ../../weights/fvhuman/net-40000.pth `
  --save_name user_data/out/result.mp4
```

Run it from `third_party/FVHuman` with `PYTHONPATH` set to that directory and
`WANDB_MODE=disabled`.

Output is written as a side-by-side comparison strip:
`[reference stills] | [driving pose] | [generated] | [ground truth]`.

Reference images **must** end in `.jpg` — the loader branches on the extension and
treats anything else as a video.

---

## Results

Test design: reference stills are cropped from the turntable clip itself, so the
generated rotation can be compared against the real footage frame for frame.

Driving clip: 16 frames sampled across the real rotation (the source clip's last
~25 frames are static and were dropped).

### Measurements

| Config | s / denoising step | 16-frame clip | VRAM |
|---|---|---|---|
| 1 reference | 12.7 | ~4 min | ~11.9 GB |
| 4 references | 31–72 (settles ~31) | ~14 min | ~11.8 GB |

Reference count is the dominant cost. Early steps at 4 references run ~72 s and
settle to ~31 s once the reference features are cached, so the run is roughly
3.5× the single-reference time rather than the 5.7× the first steps suggest.

Extrapolated to a 120-frame production clip: ~30 min at 1 reference, ~1.5–2 h at 4.

### Quality, single front reference

Works: the model genuinely rotates the subject following the driving poses, and
the back view is plausible despite never having seen it.

Fails: shoes drift from black to white, the face degrades noticeably by the time
it comes back to front, white streak artifacts appear on the legs, the body reads
thinner than the reference, and the background is rendered black instead of the
white studio.

### Quality, four references

Clearly better, and it validates the paper's central claim — pose-correlated
reference selection does work. Body proportions become faithful to the reference,
the silhouette is clean, the profile frames lose their distortion, and shoe colour
stops drifting.

Still wrong: white streak artifacts along limbs (left leg, right sleeve), the face
never recovers reference sharpness, and the background is still black.

### End-to-end product test: dressed reference → turntable

The one that actually answers the product question. A real garment (beige camo
long-sleeve with a legible "NO SIGNAL NEEDED" chest print) was put on a full-body
person photo with `FASHNVTONWorker` (40 steps, 3 samples, best-pick), and that
render was fed to FVHuman as the single reference.

**The try-on step is excellent.** Pattern, print, layered white sleeves, jeans and
shoes all correct.

**The garment does not survive the rotation.** At the back and three-quarter
angles the camo collapses into a flat beige mass or degenerates into pattern
noise; at the profiles it washes out; and the chest print is illegible in *every*
generated frame, including the front view where it should be easiest.

Why this is structural rather than a tuning problem: FVHuman runs at 512×512
through an SD 1.5 VAE, so latents are 64×64. A chest print covering ~100×60 px of
the frame lands on roughly 12×7 latent cells — there is not enough resolution
there to carry legible text. On top of that the model's training objective was
identity and pose consistency on TED footage, never garment fidelity.

**Consequence:** "dress first, then rotate" does not work. The alternative order —
rotate first, then run try-on per frame — would preserve garment detail but
reintroduces per-frame independent diffusion, i.e. exactly the flicker that the
"seamless" requirement rules out. As things stand, seamless motion and garment
fidelity are mutually exclusive in this stack.

### Why the remaining artifacts look systematic

FVHuman is trained on **MSTed — 1,084 identities of TED talk footage**. That
distribution is dark stages, mostly upper body, speakers facing front, legs often
out of frame, and almost no full rotations.

An e-commerce turntable is the opposite: white studio, full body, a complete 360°.
The three residual failures line up with that gap one for one — black background
(dark stages), leg artifacts (legs rarely in frame), degradation at back angles
(speakers do not turn around). This is a training-data mismatch, not a bug, so it
will not be fixed by tuning inference parameters.

---

## Source video notes

The supplied turntable (1280×720, 24 fps, 120 frames, 5 s) is good for testing —
it contains front, both profiles and back — but is not ideal as a production
driver:

- coverage is ~315°, not a full 360; it starts at a front-right three-quarter and
  ends facing front, so it does not loop
- the last ~25 frames are essentially static
- rotation speed is not uniform

A production turntable wants constant angular speed, a full 360°, and a first
frame that matches the last.
