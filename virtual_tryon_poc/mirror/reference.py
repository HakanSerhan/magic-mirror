"""Render a high-quality try-on reference using the FASHN backend, then
prepare it for browser-side pose-warping.

This module is the server-side half of the "diffusion-as-texture +
pose-as-geometry" hybrid: FASHN produces ONE photoreal try-on for the
captured snapshot, we extract the garment-region alpha mask + named
keypoints, and the browser does the per-frame warping from there.
"""

from __future__ import annotations

import json
import logging
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

_log = logging.getLogger(__name__)

# Indices on the MediaPipe Pose 33-point skeleton that we expose to the
# browser. The browser uses these for warping; we send a superset so the
# JS side can pick whichever it needs.
_LANDMARK_NAMES = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


@dataclass
class ReferenceResult:
    texture_path: Path
    keypoints: Dict[str, Tuple[float, float]]
    visibility: Dict[str, float]
    image_width: int
    image_height: int


def _extract_keypoints(rgb: np.ndarray) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, float]]:
    """Run MediaPipe Pose once on a frame; return named pixel coords + visibilities."""
    import mediapipe as mp

    h, w = rgb.shape[:2]
    pose = mp.solutions.pose.Pose(
        model_complexity=2,
        smooth_landmarks=False,
        enable_segmentation=False,
        min_detection_confidence=0.4,
    )
    try:
        result = pose.process(rgb)
    finally:
        pose.close()

    landmarks = getattr(result, "pose_landmarks", None)
    if landmarks is None:
        return {}, {}

    kps: Dict[str, Tuple[float, float]] = {}
    vis: Dict[str, float] = {}
    for name, idx in _LANDMARK_NAMES.items():
        lm = landmarks.landmark[idx]
        kps[name] = (float(lm.x) * w, float(lm.y) * h)
        vis[name] = float(lm.visibility)
    return kps, vis


def _make_garment_alpha(rgb: np.ndarray, keypoints: Dict[str, Tuple[float, float]]) -> np.ndarray:
    """Body silhouette minus head + hands -> alpha for the warped texture.

    Tuning notes:
      * head_cutoff_ratio=0.78 puts the cut ~22% of the nose->shoulder
        distance above the shoulder line: enough to cover the collar /
        yoke (so no strip of live shirt at the top), but tight enough
        that we don't overlay the neck/chin onto the live person.
      * hand_radius_px=16 keeps long-sleeve cuffs from being clipped at
        the wrist while still removing palms.
    """
    from virtual_tryon_poc.mirror.segmenter import BodySegmenter, MaskParams

    seg = BodySegmenter()
    return seg.clothing_mask(
        rgb,
        pose_keypoints=keypoints if keypoints else None,
        params=MaskParams(
            dilate_px=4,
            feather_px=10,
            head_cutoff_ratio=0.78,
            hand_radius_px=16,
        ),
    )


def resolve_garment_back(garment_front: Path) -> Path:
    """If a sibling `<stem>.back.<ext>` exists, return it; else return front."""
    parent = garment_front.parent
    stem = garment_front.stem
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        back = parent / f"{stem}.back{ext}"
        if back.exists():
            return back
    return garment_front


def _call_fashn_render(
    backend_url: str,
    subject_image: Path,
    garment_front: Path,
    output_path: Path,
    seed: int = 42,
    category: str = "tops",
    layer: str = "upper",
    high_quality: bool = False,
    angle: str = "front",
    garment_back: Optional[Path] = None,
    timeout: float = 600.0,
) -> Dict[str, Any]:
    """Synchronously call the FASHN local backend's /render endpoint."""
    yaw_for_angle = {"front": 0, "left": 90, "back": 180, "right": 270}
    back_path = garment_back if garment_back is not None else resolve_garment_back(garment_front)
    payload = {
        "request": {
            "angle": angle,
            "yaw_degrees": yaw_for_angle.get(angle, 0),
            "output_path": str(output_path.resolve()),
            "seed": seed,
            "prompt": "",
            "negative_prompt": "",
        },
        "inputs": {
            "subject_image": str(subject_image.resolve()),
            "garment_front": str(garment_front.resolve()),
            "garment_back": str(back_path.resolve()),
        },
        "category": category,
        "layer": layer,
        "request_kind": "view",
        "high_quality": high_quality,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{backend_url.rstrip('/')}/render",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def render_reference(
    snapshot_jpeg: bytes,
    garment_path: Path,
    fashn_backend_url: str,
    output_dir: Path,
    category: str = "tops",
    layer: str = "upper",
    high_quality: bool = False,
) -> ReferenceResult:
    """Full pipeline:
        bytes JPEG  -> save -> FASHN render -> alpha mask
                    -> keypoints (from snapshot)
                    -> RGBA texture written, ready to serve.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rid = uuid.uuid4().hex[:12]
    snap_path = output_dir / f"snap_{rid}.jpg"
    snap_path.write_bytes(snapshot_jpeg)

    # 1. FASHN render -> RGB texture
    texture_path = output_dir / f"tex_{rid}.png"
    _log.info("calling FASHN /render hq=%s -> %s", high_quality, texture_path.name)
    fashn_resp = _call_fashn_render(
        fashn_backend_url,
        subject_image=snap_path,
        garment_front=garment_path,
        output_path=texture_path,
        category=category,
        layer=layer,
        high_quality=high_quality,
    )
    if not fashn_resp.get("ok", False):
        raise RuntimeError(f"FASHN render failed: {fashn_resp}")

    # 2. Compute keypoints on the FASHN OUTPUT (this is what the browser
    #    warps FROM -- has to match where the texture's body actually is,
    #    since FASHN can shift the person slightly vs. the input snapshot).
    tex_rgb = np.array(Image.open(texture_path).convert("RGB"))
    kps, vis = _extract_keypoints(tex_rgb)

    # 3. Compute alpha on the FASHN output: body mask minus head + hands.
    alpha = _make_garment_alpha(tex_rgb, kps)

    # 4. Write back as RGBA so the browser <img> ships alpha for compositing.
    rgba = np.dstack([tex_rgb, alpha]).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(texture_path)

    h, w = tex_rgb.shape[:2]
    return ReferenceResult(
        texture_path=texture_path,
        keypoints=kps,
        visibility=vis,
        image_width=w,
        image_height=h,
    )


def reference_to_dict(res: ReferenceResult, texture_url: str) -> Dict[str, Any]:
    return {
        "ok": True,
        "texture_url": texture_url,
        "image_width": res.image_width,
        "image_height": res.image_height,
        "keypoints": {k: list(v) for k, v in res.keypoints.items()},
        "visibility": dict(res.visibility),
    }
