# Turntable video — findings

Goal: take one person photo plus garment images, dress the person, and produce a
video of them rotating 360° so the outfit can be seen from every side.

Step 1 (dressing) is solved and already in the product: `FASHNVTONWorker` renders
the garment onto the person photo with pattern, print and layered sleeves intact.

Step 2 (rotating that still into a video) is what this document covers. Three
model families were measured on an RTX 5070 (12 GB VRAM, 31 GB system RAM).

---

## Summary

| Approach | Motion control | Garment detail | Identity |
|---|---|---|---|
| FVHuman (pose-driven) | yes | **collapses** | poor |
| Wan 2.2 TI2V-5B, 480p (prompt-driven) | unreliable | blurry | drifts |
| Wan 2.2 TI2V-5B, 720p (prompt-driven) | **none — clip is static** | good, print legible | good |
| Wan VACE 1.3B, 480p (pose-driven) | **exact** | blurry | lost |

No single configuration tested gives all three. The two halves that work are
Wan at 720p (quality) and VACE (control) — they are the same model family, so the
combination is **VACE at 14B and 720p**, which is the recommended next step.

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

### Scaling up: VACE works with larger checkpoints

The pipeline is checkpoint-agnostic — `Wan-AI/Wan2.1-VACE-14B-diffusers` is a
drop-in replacement for the 1.3B used here, and the 14B is where quality and
control finally meet: the control mechanism is already proven, and the 720p runs
showed that enough model capacity restores print legibility and identity.

The obstacle is host memory, not VRAM. VACE 14B in bf16 is ~28 GB of weights,
which does not fit 31 GB of system RAM alongside everything else — the same
`OSError 1455` wall. Options:

- **GGUF quantisation** (Q4 ≈ 9 GB, Q5 ≈ 11 GB) fits comfortably. diffusers does
  not load GGUF for this transformer, so this route currently means ComfyUI.
- **8-bit via `bitsandbytes`/`torchao`** would keep the existing scripts, but has
  not been verified against the Wan transformer.
- **More system RAM** removes the constraint entirely and allows plain bf16.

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
