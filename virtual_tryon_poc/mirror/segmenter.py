"""Body segmentation for inpaint masking.

Two-step strategy:
  1. MediaPipe Selfie Segmentation -> person vs. background mask.
  2. Cut off head + hands from that mask using DWPose keypoints, so we
     only inpaint the clothing region (torso + arms + legs).

The result is a uint8 [H, W] mask: 255 where we want to repaint, 0 elsewhere.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MaskParams:
    dilate_px: int = 12
    feather_px: int = 8
    head_cutoff_ratio: float = 0.92  # keep face: cut mask above this y of nose-shoulder line
    hand_radius_px: int = 28


class BodySegmenter:
    """Lazy-init wrapper around MediaPipe Selfie Segmentation."""

    def __init__(self) -> None:
        self._seg = None

    def _ensure(self) -> None:
        if self._seg is not None:
            return
        import mediapipe as mp

        _log.info("loading MediaPipe Selfie Segmentation")
        self._seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

    def person_mask(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Return uint8 mask [H, W], 255 where person."""
        self._ensure()
        result = self._seg.process(frame_rgb)
        soft = result.segmentation_mask  # float32 [0..1]
        return (soft > 0.5).astype(np.uint8) * 255

    def clothing_mask(
        self,
        frame_rgb: np.ndarray,
        pose_keypoints: dict | None = None,
        params: MaskParams = MaskParams(),
    ) -> np.ndarray:
        """Person mask minus head + hand regions."""
        mask = self.person_mask(frame_rgb).copy()
        h, w = mask.shape

        if pose_keypoints:
            nose = pose_keypoints.get("nose")
            ls = pose_keypoints.get("left_shoulder")
            rs = pose_keypoints.get("right_shoulder")
            if nose and ls and rs:
                shoulder_y = int((ls[1] + rs[1]) / 2)
                nose_y = int(nose[1])
                cutoff = int(nose_y + (shoulder_y - nose_y) * params.head_cutoff_ratio)
                cutoff = max(0, min(h - 1, cutoff))
                mask[:cutoff, :] = 0

            for key in ("left_wrist", "right_wrist"):
                pt = pose_keypoints.get(key)
                if pt is None:
                    continue
                cv2.circle(mask, (int(pt[0]), int(pt[1])), params.hand_radius_px, 0, -1)

        if params.dilate_px > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (params.dilate_px, params.dilate_px)
            )
            mask = cv2.dilate(mask, kernel)
        if params.feather_px > 0:
            k = params.feather_px | 1  # odd
            mask = cv2.GaussianBlur(mask, (k, k), 0)
        return mask
