"""Cache for IP-Adapter image embeddings keyed by garment image path.

Encoding a garment with the CLIP image encoder is the slowest part of
switching outfits. We cache the resulting embeddings so re-selecting a
garment is instant.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image

_log = logging.getLogger(__name__)


def _hash_path(path: Path) -> str:
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


class GarmentEmbeddingCache:
    def __init__(self, max_entries: int = 32) -> None:
        self._cache: Dict[str, Any] = {}
        self._order: list[str] = []
        self._max_entries = max_entries

    def get(
        self,
        path: Path,
        encode_fn,
    ) -> Any:
        key = _hash_path(path)
        if key in self._cache:
            return self._cache[key]

        image = Image.open(path).convert("RGB")
        embedding = encode_fn(image)
        self._cache[key] = embedding
        self._order.append(key)

        while len(self._order) > self._max_entries:
            stale = self._order.pop(0)
            self._cache.pop(stale, None)

        _log.info("encoded garment %s -> cache key %s", path.name, key)
        return embedding

    def clear(self) -> None:
        self._cache.clear()
        self._order.clear()
