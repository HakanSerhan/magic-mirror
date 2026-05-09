"""Mirror Mode — real-time virtual try-on on streaming webcam video.

Independent from the main FASHN VTON pipeline. Adds a second backend
(default port 8190) running SD 1.5 inpainting + ControlNet OpenPose +
IP-Adapter + LCM-LoRA, fed by browser webcam frames over WebSocket.
"""

from virtual_tryon_poc.mirror.config import MirrorBackendConfig, load_config

__all__ = ["MirrorBackendConfig", "load_config"]
