"""OpenPose-style skeleton renderer for ControlNet.

We do NOT depend on controlnet_aux (its version-fragile DWPose loader has
broken several times across mediapipe upgrades). Instead we use the
MediaPipe Pose keypoints we already extract in `keypoint_tracker.py` and
draw a minimal OpenPose-style skeleton on a black canvas using OpenCV.
ControlNet `lllyasviel/control_v11p_sd15_openpose` is robust to this --
it was trained on body-only OpenPose skeletons drawn with the same
limb colors and joint dots.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from virtual_tryon_poc.mirror.keypoint_tracker import PoseTracker

_log = logging.getLogger(__name__)


# OpenPose 18-keypoint body skeleton -- BGR limb colors (we'll convert to RGB).
# Mediapipe -> OpenPose body keypoint mapping where it overlaps.
_LIMB_PAIRS_BGR = [
    # (joint_a, joint_b, BGR color)
    ("right_shoulder", "left_shoulder",      (255,   0,   0)),  # neck line (blue in BGR)
    ("right_shoulder", "right_elbow",        (255,  85,   0)),
    ("right_elbow",    "right_wrist",        (255, 170,   0)),
    ("left_shoulder",  "left_elbow",         (170, 255,   0)),
    ("left_elbow",     "left_wrist",         ( 85, 255,   0)),
    ("right_shoulder", "right_hip",          (  0, 170, 255)),
    ("left_shoulder",  "left_hip",           (  0,  85, 255)),
    ("right_hip",      "left_hip",           (  0,   0, 255)),  # pelvis
    ("right_hip",      "right_knee",         (  0, 255,  85)),
    ("right_knee",     "right_ankle",        (  0, 255, 170)),
    ("left_hip",       "left_knee",          (  0, 255, 255)),
    ("left_knee",      "left_ankle",         (  0, 170, 255)),
    ("nose",           "right_shoulder",     (255,   0,  85)),  # neck-ish
    ("nose",           "left_shoulder",      (255,   0, 170)),
]

_JOINT_BGR = {
    "nose":            (  0,   0, 255),
    "right_shoulder":  (255,   0,   0),
    "left_shoulder":   (255,  85,   0),
    "right_elbow":     (255, 170,   0),
    "left_elbow":      (170, 255,   0),
    "right_wrist":     ( 85, 255,   0),
    "left_wrist":      (  0, 255,   0),
    "right_hip":       (  0, 255, 170),
    "left_hip":        (  0, 255, 255),
    "right_knee":      (  0, 170, 255),
    "left_knee":       (  0,  85, 255),
    "right_ankle":     (  0,   0, 255),
    "left_ankle":      ( 85,   0, 255),
}

_LIMB_THICKNESS = 4
_JOINT_RADIUS = 4


def _bgr_to_rgb(c: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (c[2], c[1], c[0])


class PoseExtractor:
    """Renders an OpenPose-style RGB skeleton image from MediaPipe Pose.

    Reuses `PoseTracker` so a single MediaPipe call powers both ControlNet
    skeleton generation and the named-keypoint mask.
    """

    def __init__(self, device: str = "cpu", tracker: Optional[PoseTracker] = None) -> None:
        # MediaPipe runs on CPU; `device` kept for API compatibility.
        self.device = device
        self._tracker = tracker or PoseTracker()
        # Extra ankle/knee landmarks beyond what keypoint_tracker exposes.
        self._extra_indices = {
            "left_knee": 25,
            "right_knee": 26,
            "left_ankle": 27,
            "right_ankle": 28,
        }

    @property
    def tracker(self) -> PoseTracker:
        return self._tracker

    # ------------------------------------------------------------------

    def _detect_full(self, frame_rgb: np.ndarray) -> Optional[Dict[str, Tuple[float, float]]]:
        """Run MediaPipe Pose once and extract all named keypoints we draw.

        Falls back to the tracker's smoothed keypoints for the upper body,
        then reads the raw pose result for the extra leg keypoints.
        """
        sample = self._tracker.detect(frame_rgb)
        if sample is None:
            return None

        keypoints: Dict[str, Tuple[float, float]] = dict(sample.keypoints)

        # Pull leg keypoints directly from the (already-loaded) detector.
        pose = self._tracker._pose
        if pose is None:
            return keypoints
        h, w = frame_rgb.shape[:2]
        result = pose.process(frame_rgb)
        landmarks = getattr(result, "pose_landmarks", None)
        if landmarks is None:
            return keypoints
        for name, idx in self._extra_indices.items():
            lm = landmarks.landmark[idx]
            if lm.visibility < 0.2:
                continue
            keypoints[name] = (float(lm.x) * w, float(lm.y) * h)
        return keypoints

    # ------------------------------------------------------------------

    def extract(
        self,
        frame_rgb: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None,
        return_keypoints: bool = False,
    ):
        h, w = frame_rgb.shape[:2]
        canvas = np.zeros((h, w, 3), dtype=np.uint8)  # black RGB

        kps = self._detect_full(frame_rgb)
        if kps is not None:
            # Limbs first, joints on top.
            for a_name, b_name, color_bgr in _LIMB_PAIRS_BGR:
                a = kps.get(a_name)
                b = kps.get(b_name)
                if a is None or b is None:
                    continue
                pa = (int(a[0]), int(a[1]))
                pb = (int(b[0]), int(b[1]))
                cv2.line(canvas, pa, pb, _bgr_to_rgb(color_bgr), _LIMB_THICKNESS, cv2.LINE_AA)

            for name, color_bgr in _JOINT_BGR.items():
                p = kps.get(name)
                if p is None:
                    continue
                cv2.circle(
                    canvas,
                    (int(p[0]), int(p[1])),
                    _JOINT_RADIUS,
                    _bgr_to_rgb(color_bgr),
                    -1,
                    cv2.LINE_AA,
                )

        if target_size is not None and (target_size[0] != w or target_size[1] != h):
            canvas = cv2.resize(canvas, target_size, interpolation=cv2.INTER_LINEAR)
            # Rescale keypoints to match resized canvas so the caller can
            # use them for masking without resampling separately.
            if kps is not None:
                sx = target_size[0] / w
                sy = target_size[1] / h
                kps = {k: (v[0] * sx, v[1] * sy) for k, v in kps.items()}

        img = Image.fromarray(canvas)
        if return_keypoints:
            return img, kps
        return img
