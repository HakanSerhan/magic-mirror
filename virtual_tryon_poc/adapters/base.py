from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, List

from virtual_tryon_poc.domain import ConsistencyPlan, OrbitRenderRequest, RenderedArtifact, StagedInputs, ViewRenderRequest


class TryOnAdapter(ABC):
    @abstractmethod
    def render_views(
        self,
        plan: ConsistencyPlan,
        staged: StagedInputs,
        requests: Iterable[ViewRenderRequest],
    ) -> List[RenderedArtifact]:
        raise NotImplementedError

    @abstractmethod
    def render_orbit(
        self,
        plan: ConsistencyPlan,
        staged: StagedInputs,
        requests: Iterable[OrbitRenderRequest],
    ) -> List[RenderedArtifact]:
        raise NotImplementedError

    @staticmethod
    def relative(from_path: Path, to_path: Path) -> str:
        return os.path.relpath(to_path, start=from_path.parent).replace("\\", "/")
