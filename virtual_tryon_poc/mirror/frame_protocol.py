"""WebSocket message schema for the mirror stream.

Binary path: raw JPEG bytes (frames). JSON path: control messages.
The first byte distinguishes them at the framing layer:
    0x01 = JSON control
    0x02 = JPEG video frame (browser -> server)
    0x03 = JPEG result frame (server -> browser)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional

TAG_JSON = 0x01
TAG_FRAME_IN = 0x02
TAG_FRAME_OUT = 0x03


@dataclass(frozen=True)
class SetGarmentMessage:
    type: Literal["set_garment"]
    garment_path: str
    prompt: str = "person wearing clothing, photo, detailed fabric"
    negative_prompt: str = (
        "deformed, blurry, low quality, extra limbs, bad anatomy, watermark"
    )

    def to_json(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "garment_path": self.garment_path,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
        }


@dataclass(frozen=True)
class SetSettingsMessage:
    type: Literal["set_settings"]
    width: Optional[int] = None
    height: Optional[int] = None
    num_inference_steps: Optional[int] = None
    ip_adapter_scale: Optional[float] = None
    controlnet_conditioning_scale: Optional[float] = None
    strength: Optional[float] = None


@dataclass(frozen=True)
class StatsMessage:
    type: Literal["stats"]
    fps_in: float
    fps_out: float
    queue_depth: int
    last_latency_ms: float
    backend_warm: bool


def parse_control(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Light validation; returns the dict unchanged if recognized."""
    msg_type = payload.get("type")
    if msg_type not in {"set_garment", "set_settings", "ping"}:
        raise ValueError(f"unknown control type: {msg_type!r}")
    return payload
