"""CPU-only smoke tests for the mirror module.

These tests do NOT load any ML model. They cover:
  * config parsing
  * frame protocol round-trips
  * mask shaping (cv2 + numpy only)
  * garment cache identity / eviction

The heavy GPU pipeline is intentionally not exercised here -- it's
covered by manual run via scripts/run_mirror_backend.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from virtual_tryon_poc.mirror.config import (
    InferenceSettings,
    MirrorBackendConfig,
    ModelPaths,
    RuntimeSettings,
    load_config,
)
from virtual_tryon_poc.mirror.frame_protocol import (
    TAG_FRAME_IN,
    TAG_FRAME_OUT,
    TAG_JSON,
    parse_control,
)
from virtual_tryon_poc.mirror.garment_encoder import GarmentEmbeddingCache
from virtual_tryon_poc.mirror.keypoint_tracker import OneEuroFilter, _KeypointSmoother


def test_config_defaults():
    cfg = MirrorBackendConfig()
    assert cfg.port == 8190
    assert cfg.inference.num_inference_steps == 4
    assert cfg.inference.width == 512
    assert cfg.runtime.device == "cuda"


def test_config_loads_from_json(tmp_path: Path):
    payload = {
        "host": "0.0.0.0",
        "port": 9999,
        "inference": {"width": 384, "height": 384, "num_inference_steps": 6},
        "runtime": {"device": "cpu", "dtype": "float32"},
        "extra_unknown_key_should_be_ignored": True,
    }
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    cfg = load_config(p)
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 9999
    assert cfg.inference.width == 384
    assert cfg.inference.num_inference_steps == 6
    assert cfg.runtime.device == "cpu"
    # defaults preserved for fields not in JSON
    assert cfg.inference.guidance_scale == InferenceSettings().guidance_scale
    assert cfg.models.controlnet == ModelPaths().controlnet


def test_frame_protocol_tags_distinct():
    assert TAG_JSON != TAG_FRAME_IN != TAG_FRAME_OUT
    assert all(0 <= t <= 255 for t in (TAG_JSON, TAG_FRAME_IN, TAG_FRAME_OUT))


def test_parse_control_accepts_known_types():
    parse_control({"type": "set_garment", "garment_path": "/tmp/x.png"})
    parse_control({"type": "set_settings", "width": 256})
    parse_control({"type": "ping"})


def test_parse_control_rejects_unknown():
    with pytest.raises(ValueError):
        parse_control({"type": "delete_universe"})


def _write_dummy_png(path: Path, color: tuple[int, int, int]) -> None:
    from PIL import Image

    Image.new("RGB", (8, 8), color).save(path, format="PNG")


def test_garment_cache_basic(tmp_path: Path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    _write_dummy_png(a, (255, 0, 0))
    _write_dummy_png(b, (0, 255, 0))

    cache = GarmentEmbeddingCache(max_entries=4)
    calls = {"n": 0}

    def encode(_image):
        calls["n"] += 1
        return calls["n"]

    e1 = cache.get(a, encode)
    e2 = cache.get(b, encode)
    e1_again = cache.get(a, encode)

    assert e1 == 1
    assert e2 == 2
    assert e1_again == 1, "second lookup must be cached"
    assert calls["n"] == 2


def test_garment_cache_evicts_oldest(tmp_path: Path):
    cache = GarmentEmbeddingCache(max_entries=2)
    paths = []
    for i in range(3):
        p = tmp_path / f"g{i}.png"
        _write_dummy_png(p, (i * 40, i * 40, i * 40))
        paths.append(p)

    counter = {"n": 0}

    def encode(_image):
        counter["n"] += 1
        return counter["n"]

    cache.get(paths[0], encode)
    cache.get(paths[1], encode)
    cache.get(paths[2], encode)
    # paths[0] should be evicted now -> reading it again forces re-encode
    cache.get(paths[0], encode)
    assert counter["n"] == 4


def test_one_euro_filter_passthrough_first_sample():
    f = OneEuroFilter(mincutoff=1.0, beta=0.02)
    y = f(100.0, t=0.0)
    assert y == pytest.approx(100.0, rel=1e-6)


def test_one_euro_filter_smooths_step_input():
    """A step input should be visibly smoothed -- the filter shouldn't
    jump fully to the new value on a single sample."""
    f = OneEuroFilter(mincutoff=0.5, beta=0.0)
    f(0.0, t=0.0)
    f(0.0, t=0.1)
    f(0.0, t=0.2)
    y = f(100.0, t=0.3)
    assert 0.0 < y < 100.0, "step should be partially attenuated"


def test_one_euro_filter_converges_on_constant_input():
    f = OneEuroFilter(mincutoff=2.0, beta=0.0)
    t = 0.0
    last = None
    for _ in range(50):
        last = f(42.0, t=t)
        t += 1 / 30.0
    assert last == pytest.approx(42.0, abs=0.1)


def test_keypoint_smoother_creates_filters_lazily():
    sm = _KeypointSmoother()
    sm.smooth("nose", 10.0, 20.0, t=0.0)
    sm.smooth("left_shoulder", 30.0, 40.0, t=0.0)
    assert set(sm.filters.keys()) == {"nose", "left_shoulder"}
    # repeat call doesn't add new entries
    sm.smooth("nose", 11.0, 21.0, t=0.1)
    assert len(sm.filters) == 2


def test_clothing_mask_shape_and_zero_above_head():
    """Mask matrix manipulation runs without GPU; we mock the segmenter
    output and only test the head/hand cutoff math."""
    pytest.importorskip("cv2")
    from virtual_tryon_poc.mirror.segmenter import BodySegmenter, MaskParams

    seg = BodySegmenter()
    # bypass mediapipe by injecting a fake person mask
    h, w = 256, 256

    def fake_person_mask(_frame):
        return np.full((h, w), 255, dtype=np.uint8)

    seg.person_mask = fake_person_mask  # type: ignore[assignment]

    keypoints = {
        "nose": (128.0, 40.0),
        "left_shoulder": (100.0, 90.0),
        "right_shoulder": (156.0, 90.0),
        "left_wrist": (60.0, 200.0),
        "right_wrist": (200.0, 200.0),
    }
    mask = seg.clothing_mask(
        np.zeros((h, w, 3), dtype=np.uint8),
        pose_keypoints=keypoints,
        params=MaskParams(dilate_px=0, feather_px=0),
    )
    assert mask.shape == (h, w)
    # area at the very top (above the nose) must be 0 after cutoff
    assert mask[0:30, :].max() == 0
    # area in the torso must still be active
    assert mask[120, 128] == 255
