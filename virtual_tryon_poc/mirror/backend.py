"""FastAPI WebSocket backend for Mirror Mode.

Endpoints
---------
GET  /health              -> {"ok": true, "warm": bool}
WS   /ws                  -> bidirectional binary protocol (see frame_protocol).

Browser frame loop
------------------
    -> binary [TAG_FRAME_IN][jpeg bytes]   (browser -> server)
    <- binary [TAG_FRAME_OUT][jpeg bytes]  (server -> browser)
    <-> JSON  control messages (set_garment, set_settings, stats, ping/pong)

Backpressure: when the worker is busy and `drop_frames_when_busy` is on,
new incoming frames overwrite the pending slot rather than queuing -- a
real-time stream prefers freshness over completeness.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import struct
import time
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from PIL import Image

from virtual_tryon_poc.mirror.config import MirrorBackendConfig
from virtual_tryon_poc.mirror.frame_protocol import (
    TAG_FRAME_IN,
    TAG_FRAME_OUT,
    TAG_JSON,
    parse_control,
)
from virtual_tryon_poc.mirror.pipeline import MirrorPipeline
from virtual_tryon_poc.mirror.sdxl_pipeline import SDXLTurboPipeline

_log = logging.getLogger(__name__)


def _decode_jpeg(buf: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(buf)).convert("RGB")
    return np.array(img)


def _encode_jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    img = Image.fromarray(rgb)
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality)
    return out.getvalue()


class MirrorBackend:
    def __init__(self, config: MirrorBackendConfig) -> None:
        self.config = config
        if config.pipeline_kind == "sdxl_turbo":
            _log.info("backend pipeline: SDXL Turbo (Phase Y)")
            self.pipeline = SDXLTurboPipeline(config)
        else:
            _log.info("backend pipeline: SD 1.5 + LCM-LoRA (legacy)")
            self.pipeline = MirrorPipeline(config)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_lock: Optional[asyncio.Lock] = None
        self._frames_in = 0
        self._frames_out = 0
        self._last_latency_ms = 0.0
        self._last_stats_ts = time.time()

    def build_app(self):
        app = FastAPI(title="Mirror Mode Backend")

        @app.on_event("startup")
        async def _startup() -> None:
            self._loop = asyncio.get_running_loop()
            self._pending_lock = asyncio.Lock()
            await asyncio.get_running_loop().run_in_executor(None, self.pipeline.load)

        @app.get("/health")
        async def health():
            base = {
                "ok": True,
                "warm": self.pipeline.is_warm(),
                "fps_in": self._frames_in,
                "fps_out": self._frames_out,
                "last_latency_ms": self._last_latency_ms,
            }
            # Surface the pipeline's own diagnostic block so the browser
            # can show "what failed" even when the WS itself is fine.
            try:
                if hasattr(self.pipeline, "diagnostic"):
                    base["pipeline"] = self.pipeline.diagnostic()
            except Exception as exc:  # pragma: no cover
                base["pipeline_err"] = str(exc)
            return base

        @app.get("/diagnostic/load_log")
        async def load_log():
            try:
                return {"lines": getattr(self.pipeline, "load_log", [])}
            except Exception as exc:
                return {"error": str(exc)}

        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket):
            await ws.accept()
            _log.info("client connected")
            worker_task = asyncio.create_task(self._worker_loop(ws))
            try:
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        break
                    if "bytes" in msg and msg["bytes"]:
                        await self._handle_binary(msg["bytes"])
                    elif "text" in msg and msg["text"]:
                        await self._handle_text(ws, msg["text"])
            except WebSocketDisconnect:
                pass
            finally:
                worker_task.cancel()
                _log.info("client disconnected")

        return app

    # ------------------------------------------------------------------

    async def _handle_binary(self, data: bytes) -> None:
        if not data:
            return
        tag = data[0]
        body = data[1:]
        if tag == TAG_FRAME_IN:
            try:
                rgb = _decode_jpeg(body)
            except Exception as exc:
                _log.warning("bad jpeg: %s", exc)
                return
            assert self._pending_lock is not None
            async with self._pending_lock:
                # latest-wins: drop any older pending frame
                self._pending_frame = rgb
            self._frames_in += 1
        elif tag == TAG_JSON:
            try:
                payload = json.loads(body.decode("utf-8"))
                await self._dispatch_control(payload)
            except Exception as exc:
                _log.warning("bad control json: %s", exc)
        else:
            _log.debug("unknown tag: %d", tag)

    async def _handle_text(self, ws, text: str) -> None:
        try:
            payload = json.loads(text)
        except Exception:
            return
        await self._dispatch_control(payload)

    async def _dispatch_control(self, payload: dict) -> None:
        try:
            payload = parse_control(payload)
        except ValueError as exc:
            _log.warning(str(exc))
            return
        if payload["type"] == "set_garment":
            path = Path(payload["garment_path"])
            prompt = payload.get("prompt", "person wearing clothing")
            negative = payload.get(
                "negative_prompt",
                "deformed, blurry, low quality, extra limbs, bad anatomy",
            )
            await asyncio.get_running_loop().run_in_executor(
                None,
                self.pipeline.set_garment,
                path,
                prompt,
                negative,
            )

    async def _worker_loop(self, ws) -> None:
        """Pull pending frame, run inference, send result."""
        while True:
            await asyncio.sleep(0)  # cooperative yield
            if self._pending_frame is None:
                await asyncio.sleep(0.005)
                continue
            assert self._pending_lock is not None
            async with self._pending_lock:
                frame = self._pending_frame
                self._pending_frame = None
            try:
                result = await asyncio.get_running_loop().run_in_executor(
                    None, self.pipeline.process_frame, frame
                )
            except RuntimeError as exc:
                # Expected: "no garment bound" etc. Tell the client so the
                # UI can prompt the user; surface in INFO log too so this
                # is no longer a silent skip.
                msg = str(exc)
                _log.info("skip frame (RuntimeError): %s", msg)
                try:
                    await ws.send_text(json.dumps({
                        "type": "frame_skipped",
                        "reason": msg,
                    }))
                except Exception:
                    pass
                await asyncio.sleep(0.05)
                continue
            except Exception as exc:
                _log.exception("inference error: %s", exc)
                # Send full error to the client so the debug panel can show it.
                try:
                    import traceback as _tb
                    await ws.send_text(json.dumps({
                        "type": "inference_error",
                        "exc_type": type(exc).__name__,
                        "message": str(exc),
                        "traceback_tail": _tb.format_exc().splitlines()[-6:],
                    }))
                except Exception:
                    pass
                await asyncio.sleep(0.1)
                continue

            self._last_latency_ms = result.latency_ms
            jpeg = _encode_jpeg(result.rgb)
            await ws.send_bytes(bytes([TAG_FRAME_OUT]) + jpeg)
            self._frames_out += 1

            now = time.time()
            if now - self._last_stats_ts >= 1.0:
                stats = {
                    "type": "stats",
                    "fps_in": self._frames_in,
                    "fps_out": self._frames_out,
                    "last_latency_ms": round(self._last_latency_ms, 1),
                    "warm": self.pipeline.is_warm(),
                }
                try:
                    await ws.send_text(json.dumps(stats))
                except Exception:
                    pass
                self._frames_in = 0
                self._frames_out = 0
                self._last_stats_ts = now


def serve(config: MirrorBackendConfig) -> None:
    """Blocking entry point used by run_mirror_backend.py."""
    import uvicorn

    backend = MirrorBackend(config)
    app = backend.build_app()
    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level="info",
        ws="wsproto",
        ws_max_size=16 * 1024 * 1024,
    )
