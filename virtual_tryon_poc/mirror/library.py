"""Pre-bake garment textures from 4 angles using a TEMPLATE person.

When a garment is "baked", FASHN renders it on a generic template body
from front/left/back/right angles. The 4 RGBA textures + their named
keypoints are stored under
    uploads/mirror_textures/library/<garment_id>/

Subsequent users selecting a baked garment skip the per-user FASHN call:
the browser loads all four textures instantly and the pose-warp layer
applies them in real time.

The "garment_id" is a short stable hash of the garment file path; if the
underlying file changes (different bytes / new mtime), we currently keep
the same id -- callers can pass `force=True` to re-bake.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image

from virtual_tryon_poc.mirror.reference import (
    _call_fashn_render,
    _extract_keypoints,
    _make_garment_alpha,
)

_log = logging.getLogger(__name__)

# Angle names FASHN itself understands. Browser uses different labels;
# translation below.
FASHN_ANGLES: List[str] = ["front", "left", "back", "right"]

# Map FASHN view name -> browser orientation label.
#   FASHN "left" view shows the subject's left side (camera at subject-left)
#   so the subject is presenting their left to the camera, i.e. the user is
#   "facing their right" -> browser label "side_right".
FASHN_TO_BROWSER: Dict[str, str] = {
    "front": "front",
    "left":  "side_right",
    "right": "side_left",
    "back":  "back",
}


def garment_id_for(garment_path: Path) -> str:
    return hashlib.sha1(str(garment_path.resolve()).encode("utf-8")).hexdigest()[:12]


def library_dir_for(library_root: Path, garment_path: Path) -> Path:
    return library_root / garment_id_for(garment_path)


def is_baked(library_root: Path, garment_path: Path) -> bool:
    d = library_dir_for(library_root, garment_path)
    if not (d / "meta.json").exists():
        return False
    return all((d / f"{a}.png").exists() for a in FASHN_ANGLES)


@dataclass
class BakeProgress:
    angle: str
    completed: int
    total: int
    status: str           # "running" | "done" | "error"
    error: str = ""


def bake_garment(
    garment_path: Path,
    template_dir: Path,
    fashn_backend_url: str,
    library_root: Path,
    high_quality: bool = False,
    progress_cb: Optional[Callable[[BakeProgress], None]] = None,
) -> Dict:
    """Render the garment from 4 angles on a template body. Blocking."""
    out_dir = library_dir_for(library_root, garment_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    keypoints_per_view: Dict[str, Dict] = {}
    image_w: Optional[int] = None
    image_h: Optional[int] = None

    for i, angle in enumerate(FASHN_ANGLES):
        if progress_cb:
            progress_cb(BakeProgress(angle, i, len(FASHN_ANGLES), "running"))

        template_path = template_dir / f"subject_{angle}.png"
        if not template_path.exists():
            template_path = template_dir / "subject_front.png"
        if not template_path.exists():
            raise RuntimeError(
                f"template subject photos not found in {template_dir} "
                "(expected subject_front.png at minimum)"
            )

        out_path = out_dir / f"{angle}.png"
        _log.info("baking '%s' angle=%s template=%s -> %s",
                  garment_path.name, angle, template_path.name, out_path.name)
        resp = _call_fashn_render(
            fashn_backend_url,
            subject_image=template_path,
            garment_front=garment_path,
            output_path=out_path,
            high_quality=high_quality,
            angle=angle,
        )
        if not resp.get("ok", False):
            raise RuntimeError(f"FASHN render failed for {angle}: {resp}")

        rgb = np.array(Image.open(out_path).convert("RGB"))
        kps, _ = _extract_keypoints(rgb)
        alpha = _make_garment_alpha(rgb, kps)
        rgba = np.dstack([rgb, alpha]).astype(np.uint8)
        Image.fromarray(rgba, "RGBA").save(out_path)

        keypoints_per_view[angle] = {k: list(v) for k, v in kps.items()}
        if image_w is None:
            image_h, image_w = rgb.shape[:2]

    meta = {
        "garment_path": str(garment_path.resolve()),
        "image_width": image_w,
        "image_height": image_h,
        "keypoints": keypoints_per_view,   # keyed by FASHN angle
        "high_quality": high_quality,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if progress_cb:
        progress_cb(BakeProgress("", len(FASHN_ANGLES), len(FASHN_ANGLES), "done"))
    return meta


def library_payload_by_id(
    library_root: Path,
    garment_id: str,
    base_url: str = "/uploads/mirror_textures/library",
) -> Optional[Dict]:
    """Browser-facing payload for /api/mirror/library/<gid>."""
    d = library_root / garment_id
    if not (d / "meta.json").exists():
        return None
    if not all((d / f"{a}.png").exists() for a in FASHN_ANGLES):
        return None
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))

    textures: Dict[str, str] = {}
    keypoints: Dict[str, Dict] = {}
    for fashn_angle, browser_orient in FASHN_TO_BROWSER.items():
        textures[browser_orient] = f"{base_url}/{garment_id}/{fashn_angle}.png"
        keypoints[browser_orient] = meta["keypoints"].get(fashn_angle, {})
    return {
        "garment_id": garment_id,
        "image_width": meta["image_width"],
        "image_height": meta["image_height"],
        "textures": textures,
        "keypoints": keypoints,
    }
