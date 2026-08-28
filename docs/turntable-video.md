# Turntable video — findings

Goal: take one person photo plus garment images, dress the person, and produce a
video of them rotating 360° so the outfit can be seen from every side.

Step 1 (dressing) is solved and already in the product: `FASHNVTONWorker` renders
the garment onto the person photo with pattern, print and layered sleeves intact.

Step 2 (rotating that still into a video) is what this document covers. Four
model families were measured on an RTX 5070 (12 GB VRAM, 31 GB system RAM).

---

## Summary

**Solved.** `Wan 2.2 I2V-A14B` run through ComfyUI produces a full 360° rotation
with the chest print legible and identity held across the turn, entirely locally.

| Approach | Motion control | Garment detail | Identity |
|---|---|---|---|
| FVHuman (pose-driven) | yes | **collapses** | poor |
| Wan 2.2 TI2V-5B, 480p (prompt-driven) | unreliable | blurry | drifts |
| Wan 2.2 TI2V-5B, 720p (prompt-driven) | **none — clip is static** | good, print legible | good |
| Wan VACE 1.3B, 480p (pose-driven) | **exact** | blurry | lost |
| **Wan 2.2 I2V-A14B, 720p (prompt-driven)** | **follows the prompt** | **print + sleeve text legible** | **holds** |

The decisive variable turned out to be model capacity, not the control method.
At 5B the instruction "rotate 360 degrees" is followed at 480p and ignored at
720p; at 14B it is followed at 720p. Pose control via VACE remains the reliable
fallback — it reproduced a filmed rotation exactly — but it is not needed once
the model is large enough to obey the prompt.

Pipeline as it stands:

```
person photo + garment  ->  FASHN VTON       ->  dressed still     (production code)
dressed still           ->  background clean ->  studio still      (scripts/)
studio still + prompt   ->  ComfyUI + 14B    ->  rotating clip     (scripts/comfy_turntable.py)
```

See [fvhuman-spike.md](fvhuman-spike.md) for the FVHuman investigation.

---

## Wan 2.2 TI2V-5B (prompt-driven image-to-video)

Garment fidelity is dramatically better than FVHuman: the camouflage pattern
stays coherent through the back view, the layered sleeves survive, and at 720p
the chest print is legible. The problem is motion.

### Motion cannot be steered by the prompt

Three runs, and the behaviour changed every time:

- 480p, generic prompt → the subject **walks** instead of turning
- 480p, prompt forbidding walking ("feet planted", "no stepping") → rotates in
  place, but only ~180° over 81 frames and most of it in the last third
- **720p, the exact same prompt** → the subject barely moves at all

The last pair is the important one: the only variable was resolution. Higher
resolution makes image-to-video cling harder to the conditioning frame, so
fidelity goes up and motion goes down. Prompt wording is not a control surface
for rotation — the same words produce different motion at different resolutions.

### Memory: two non-obvious traps

**Windows commit limit.** Wan ships fp32 weights: the umT5-XXL text encoder is
10.6 GB and the transformer 18.6 GB. Loading both in one process needs ~29 GB of
commit against ~27 GB of headroom and dies with `OSError 1455` ("the paging file
is too small"). `scripts/wan_turntable.py` therefore encodes the prompt in a
*separate process*, caches the embeddings, and builds the pipeline with
`text_encoder=None`. Peak commit becomes the larger of the two, not the sum.

**`enable_model_cpu_offload()` is the wrong offload here.** It keeps whole
modules resident, so the 5B transformer (~9.3 GB in bf16) nearly fills a 12 GB
card and the driver starts paging: the first denoising step did not finish in
24 minutes. `enable_sequential_cpu_offload()` streams one submodule at a time and
is both far lighter *and* much faster — PCIe traffic is cheaper than driver
paging. Dropping resolution did not help, which is what identified the fixed
weight residency rather than activations as the cause.

### Measurements (sequential offload)

| Frames | Resolution | Steps | Time | Peak VRAM |
|---|---|---|---|---|
| 33 | 480×832 | 25 | 3.0 min | 1.8 GB |
| 81 | 480×832 | 30 | 7.1 min | 2.2 GB |
| 81 | 704×1280 | 30 | 17.1 min | 4.2 GB |
| 81 | 704×1280 | 40 | 20.9 min | 4.2 GB |

VRAM is not the constraint once sequential offload is used — 4.2 GB at native
resolution leaves most of a 12 GB card free.

---

## Wan VACE (pose-driven)

VACE takes motion from a control video instead of the prompt. The control video
here is a sequence of OpenPose skeletons extracted with DWPose from a filmed
turntable clip, so rotation speed, angle and timing become inputs rather than a
per-run lottery.

`scripts/wan_vace_turntable.py` runs this: control video plus the dressed still
as `reference_images`.

**Result: motion control works exactly.** The generated clip follows the skeleton
sequence through a full, even 360° — front, profile, back, profile, front. This
is the problem the prompt-driven route could not solve.

At 1.3B and 480p the rest is weak, as expected for that capacity: the chest print
is garbled, identity is not preserved, and in one frame the chest graphic was
rendered on the back. None of this contradicts the 720p result from the 5B model —
it is a capacity and resolution limit, not a flaw in the approach.

| Frames | Resolution | Steps | Time | Peak VRAM |
|---|---|---|---|---|
| 81 | 480×832 | 30 | 19.1 min | 9.8 GB |

### Scaling up: superseded, but still the fallback

The plan at this point was VACE at 14B, on the assumption that prompt-driven
motion was a dead end and control had to come from a driving video. That turned
out to be wrong: a large enough model *does* obey the prompt (see the I2V-A14B
section below), so VACE was never scaled up.

It remains the fallback worth reaching for when a rotation must match an exact
filmed trajectory rather than merely be a rotation, since the control mechanism
is proven and `runs/wan/pose_control.mp4` already exists. `scripts/wan_vace_turntable.py`
is checkpoint-agnostic and takes `--gguf` for the 14B weights; the memory
constraints and the diffusers/GGUF walls described below apply to it equally,
so it would also need to run through ComfyUI rather than diffusers.

### Reproducing the control video

```powershell
# DWPose skeletons from a filmed turntable clip -> control video
# (uses the DWPose ONNX models the FASHN stack already downloaded)
```

The extraction crops the subject, samples the rotating portion of the source clip
(the tail of a filmed turntable is often static and should be dropped) and writes
one skeleton frame per output frame.

---

## Source footage notes

A turntable clip used as motion reference should have constant angular speed, a
complete 360°, and a last frame matching the first so it loops. The clip tested
here covered ~315°, was not loopable, and held still for its final ~25 frames,
all of which had to be worked around when sampling.


---

## Wan 2.2 I2V-A14B — the configuration that works

A14B is a mixture of experts: a HighNoise transformer denoises the early steps
and a LowNoise one the rest. Its bf16 weights are ~28 GB per pair, so on this
machine it only exists as a GGUF quantisation (Q4_K_M, 9.7 GB per expert).

### diffusers cannot run it, and the reason is worth recording

Two independent walls, both hit before switching tools:

- `enable_sequential_cpu_offload()` — accelerate moves parameters through the
  meta device and reconstructs them, but does not carry `GGUFParameter.quant_type`
  across. The rebuild lands in `GGML_QUANT_SIZES[None]` and raises `KeyError: None`.
- `enable_model_cpu_offload()` — loads fine, but keeps ~9 GB of quantised weights
  resident, leaving the card at ~95%. One denoising step spent 9 minutes in
  `dequantize_blocks_Q4_K` before the kernel died with a generic CUDA error.

Neither is a configuration mistake. diffusers can *load* GGUF for this model but
has no memory manager that pairs quantised weights with offload.

### ComfyUI closes exactly that gap

`ComfyUI-GGUF` plus ComfyUI's DynamicVRAM manager splits the model instead of
choosing all-or-nothing:

```
loaded partially; 7782 MB usable, 7740 MB loaded, 1596 MB offloaded
```

Setup notes that cost time to work out:

- The GGUF files are already in ComfyUI's format — `extra_model_paths.yaml` points
  at `weights/wan/Wan2.2-I2V-A14B/gguf`, so the 19 GB is not duplicated.
- The VAE and text encoder are **not** reusable from the diffusers checkout;
  ComfyUI needs single-file versions. `wan_2.1_vae.safetensors` (I2V-A14B uses the
  2.1 VAE, not the 2.2 one) and `umt5_xxl_fp8_e4m3fn_scaled.safetensors` come from
  `Comfy-Org/Wan_2.2_ComfyUI_Repackaged`. The fp8 encoder is also 4 GB lighter
  than the fp32 one in the diffusers repo.
- The two experts are wired as two `KSamplerAdvanced` stages: the first runs
  steps 0..N/2 with `return_with_leftover_noise=enable`, the second finishes from
  that latent with `add_noise=disable`.
- ComfyUI runs headless. `scripts/comfy_turntable.py` builds the workflow, POSTs
  it to `/prompt` and reads `/history` — no clicking, and the same path is
  available to the app later.

### Measurements

| Frames | Resolution | Steps | Time |
|---|---|---|---|
| 33 | 480×832 | 20 | **7 min** |
| 81 | 720×1280 | 30 | **106 min** |

480p is already usable: the chest print reads. 720p sharpens it and makes the
sleeve text legible too, but costs 15×. Per-step time goes from 18 s to 207 s,
far more than the 2.25× pixel increase — the card is at its limit and ComfyUI is
swapping constantly.

For production the obvious lever is a step-distilled checkpoint
(`LightX2V_StepCfgDistill`, 4-8 steps instead of 30), which should bring 720p
into roughly 20-25 minutes. Not yet tested.

### Source-image preparation matters

The try-on render keeps the background of the original photo. Every rotation
prompt asks for an empty white studio, so leaving a busy background in the input
makes the image fight the prompt. Removing it first (rembg, then compositing onto
flat studio grey with padding) measurably improved results and is why
`runs/tryon/dressed_studio.png` rather than the raw try-on output is the input.
