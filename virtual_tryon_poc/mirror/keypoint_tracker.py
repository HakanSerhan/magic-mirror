"""MediaPipe Pose -> named keypoints in pixel coordinates, with
One Euro Filter smoothing across frames.

We separate this from `pose_extractor.py` (which produces the OpenPose
skeleton image for ControlNet) because the two consumers want different
output formats:

  * ControlNet wants a rendered RGB skeleton image (DWPose / OpenPose).
  * The clothing mask wants named (x, y) tuples for nose / shoulders /
    wrists / hips so it can carve out the head and hands.

MediaPipe Pose is ~5 ms on CPU per frame and runs alongside DWPose
without a meaningful perf hit.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

_log = logging.getLogger(__name__)


# MediaPipe pose landmark indices we actually use for masking.
_LANDMARKS = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
}


# ---------------------------------------------------------------------------
# One Euro Filter
# ---------------------------------------------------------------------------


def _smoothing_alpha(cutoff: float, dt: float) -> float:
    if dt <= 0:
        return 1.0
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class _LowPass:
    __slots__ = ("y", "initialized")

    def __init__(self) -> None:
        self.y: float = 0.0
        self.initialized: bool = False

    def __call__(self, x: float, alpha: float) -> float:
        if not self.initialized:
            self.y = x
            self.initialized = True
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y


class OneEuroFilter:
    """One Euro Filter (Casiez et al.) for a single scalar signal.

    Defaults are conservative for ~12-15 fps webcam streams:
      * mincutoff is the lowpass on the raw signal -- lower = smoother
      * beta is how aggressively the cutoff opens up when motion is fast
    """

    def __init__(
        self,
        mincutoff: float = 1.0,
        beta: float = 0.02,
        dcutoff: float = 1.0,
    ) -> None:
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._t_prev: Optional[float] = None

    def __call__(self, x: float, t: Optional[float] = None) -> float:
        if t is None:
            t = time.monotonic()
        if self._t_prev is None:
            dt = 1.0 / 30.0
        else:
            dt = max(1e-6, t - self._t_prev)
        self._t_prev = t

        prev_x = self._x.y if self._x.initialized else x
        dx = (x - prev_x) / dt
        edx = self._dx(dx, _smoothing_alpha(self.dcutoff, dt))
        cutoff = self.mincutoff + self.beta * abs(edx)
        return self._x(x, _smoothing_alpha(cutoff, dt))


@dataclass
class _KeypointSmoother:
    """One pair of OneEuroFilters (x, y) per named keypoint."""

    filters: Dict[str, Tuple[OneEuroFilter, OneEuroFilter]] = field(default_factory=dict)
    mincutoff: float = 1.0
    beta: float = 0.02

    def smooth(self, name: str, x: float, y: float, t: float) -> Tuple[float, float]:
        pair = self.filters.get(name)
        if pair is None:
            pair = (
                OneEuroFilter(self.mincutoff, self.beta),
                OneEuroFilter(self.mincutoff, self.beta),
            )
            self.filters[name] = pair
        return pair[0](x, t), pair[1](y, t)


# ---------------------------------------------------------------------------
# Pose tracker
# ---------------------------------------------------------------------------


@dataclass
class PoseSample:
    keypoints: Dict[str, Tuple[float, float]]   # smoothed pixel coords
    raw: Dict[str, Tuple[float, float]]         # unsmoothed pixel coords
    visibility: Dict[str, float]
    image_size: Tuple[int, int]                 # (w, h)


class PoseTracker:
    """Lazy-init wrapper around MediaPipe Pose with built-in smoothing."""

    def __init__(
        self,
        mincutoff: float = 1.0,
        beta: float = 0.02,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._mp = None
        self._pose = None
        self._smoother = _KeypointSmoother(mincutoff=mincutoff, beta=beta)
        self._cfg = (min_detection_confidence, min_tracking_confidence)

    def _ensure(self) -> None:
        if self._pose is not None:
            return
        import mediapipe as mp

        _log.info("loading MediaPipe Pose")
        self._mp = mp
        det, track = self._cfg
        self._pose = mp.solutions.pose.Pose(
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=det,
            min_tracking_confidence=track,
        )

    def reset(self) -> None:
        self._smoother = _KeypointSmoother(
            mincutoff=self._smoother.mincutoff,
            beta=self._smoother.beta,
        )

    def detect(self, frame_rgb: np.ndarray) -> Optional[PoseSample]:
        self._ensure()
        h, w = frame_rgb.shape[:2]
        result = self._pose.process(frame_rgb)
        landmarks = getattr(result, "pose_landmarks", None)
        if landmarks is None:
            return None

        t = time.monotonic()
        kps: Dict[str, Tuple[float, float]] = {}
        raw: Dict[str, Tuple[float, float]] = {}
        vis: Dict[str, float] = {}
        for name, idx in _LANDMARKS.items():
            lm = landmarks.landmark[idx]
            x_px = float(lm.x) * w
            y_px = float(lm.y) * h
            raw[name] = (x_px, y_px)
            vis[name] = float(lm.visibility)
            sx, sy = self._smoother.smooth(name, x_px, y_px, t)
            kps[name] = (sx, sy)
        return PoseSample(keypoints=kps, raw=raw, visibility=vis, image_size=(w, h))
