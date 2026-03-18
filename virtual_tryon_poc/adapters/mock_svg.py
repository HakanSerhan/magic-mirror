from __future__ import annotations

from typing import Iterable, List

from virtual_tryon_poc.adapters.base import TryOnAdapter
from virtual_tryon_poc.domain import ConsistencyPlan, OrbitRenderRequest, RenderedArtifact, StagedInputs, ViewRenderRequest


UPPER_CATEGORIES = {"tshirt", "shirt", "jacket", "coat", "hoodie", "blazer", "sweater"}
LOWER_CATEGORIES = {"pants", "jeans", "shorts", "skirt"}
FULL_BODY_CATEGORIES = {"dress", "jumpsuit"}


class MockSvgAdapter(TryOnAdapter):
    def __init__(self, category: str, layer: str) -> None:
        self.category = category.lower()
        self.layer = layer.lower()

    def render_views(
        self,
        plan: ConsistencyPlan,
        staged: StagedInputs,
        requests: Iterable[ViewRenderRequest],
    ) -> List[RenderedArtifact]:
        artifacts: List[RenderedArtifact] = []
        for request in requests:
            svg = self._build_view_svg(plan, staged, request)
            request.output_path.parent.mkdir(parents=True, exist_ok=True)
            request.output_path.write_text(svg, encoding="utf-8")
            artifacts.append(
                RenderedArtifact(
                    kind="view",
                    path=request.output_path,
                    angle=request.angle,
                    yaw_degrees=request.yaw_degrees,
                )
            )
        return artifacts

    def render_orbit(
        self,
        plan: ConsistencyPlan,
        staged: StagedInputs,
        requests: Iterable[OrbitRenderRequest],
    ) -> List[RenderedArtifact]:
        artifacts: List[RenderedArtifact] = []
        for request in requests:
            svg = self._build_orbit_svg(plan, request)
            request.output_path.parent.mkdir(parents=True, exist_ok=True)
            request.output_path.write_text(svg, encoding="utf-8")
            artifacts.append(
                RenderedArtifact(
                    kind="orbit",
                    path=request.output_path,
                    yaw_degrees=request.yaw_degrees,
                )
            )
        return artifacts

    def _build_view_svg(self, plan: ConsistencyPlan, staged: StagedInputs, request: ViewRenderRequest) -> str:
        subject_ref = self.relative(request.output_path, staged.subject_views[request.angle])
        garment_front_ref = self.relative(request.output_path, staged.garment_front)
        garment_back_ref = self.relative(request.output_path, staged.garment_back)
        mannequin = _mannequin_group(
            category=self.category,
            layer=self.layer,
            angle=request.angle,
            palette=plan.palette_hex,
            accent=plan.accent_hex,
            neutral=plan.neutral_hex,
        )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1080" viewBox="0 0 1440 1080">
  <defs>
    <linearGradient id="bg" x1="0" x2="1" y1="0" y2="1">
      <stop offset="0%" stop-color="#fbf7ef"/>
      <stop offset="100%" stop-color="#e5ebf3"/>
    </linearGradient>
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="14" stdDeviation="14" flood-color="#111827" flood-opacity="0.18"/>
    </filter>
  </defs>
  <rect x="0" y="0" width="1440" height="1080" fill="url(#bg)"/>
  <rect x="48" y="48" width="380" height="984" rx="34" fill="#ffffff" filter="url(#shadow)"/>
  <text x="84" y="108" font-size="32" font-family="Segoe UI, Arial, sans-serif" fill="#111827">Subject / {request.angle}</text>
  <image href="{subject_ref}" x="84" y="146" width="308" height="820" preserveAspectRatio="xMidYMid slice"/>
  <rect x="1012" y="48" width="380" height="472" rx="34" fill="#ffffff" filter="url(#shadow)"/>
  <text x="1048" y="108" font-size="32" font-family="Segoe UI, Arial, sans-serif" fill="#111827">Garment Front</text>
  <image href="{garment_front_ref}" x="1048" y="146" width="308" height="308" preserveAspectRatio="xMidYMid meet"/>
  <rect x="1012" y="560" width="380" height="472" rx="34" fill="#ffffff" filter="url(#shadow)"/>
  <text x="1048" y="620" font-size="32" font-family="Segoe UI, Arial, sans-serif" fill="#111827">Garment Back</text>
  <image href="{garment_back_ref}" x="1048" y="658" width="308" height="308" preserveAspectRatio="xMidYMid meet"/>
  <rect x="468" y="48" width="504" height="984" rx="42" fill="#0f172a" filter="url(#shadow)"/>
  <rect x="492" y="72" width="456" height="936" rx="30" fill="#f8fafc"/>
  <text x="528" y="118" font-size="28" font-family="Segoe UI, Arial, sans-serif" fill="#475569">Consistency Token</text>
  <text x="528" y="156" font-size="26" font-family="Consolas, monospace" fill="#0f172a">{plan.garment_id}</text>
  <text x="528" y="194" font-size="24" font-family="Segoe UI, Arial, sans-serif" fill="#475569">Seed {request.seed} / Yaw {request.yaw_degrees}</text>
  {mannequin}
  <text x="528" y="930" font-size="20" font-family="Segoe UI, Arial, sans-serif" fill="#334155">Prompt: {request.prompt}</text>
  <text x="528" y="966" font-size="18" font-family="Segoe UI, Arial, sans-serif" fill="#64748b">Negative: {request.negative_prompt}</text>
  <text x="528" y="1004" font-size="18" font-family="Segoe UI, Arial, sans-serif" fill="#64748b">PoC renderer only: replace adapter for real diffusion outputs.</text>
</svg>
"""

    def _build_orbit_svg(self, plan: ConsistencyPlan, request: OrbitRenderRequest) -> str:
        angle = _yaw_to_angle_label(request.yaw_degrees)
        mannequin = _mannequin_group(
            category=self.category,
            layer=self.layer,
            angle=angle,
            palette=plan.palette_hex,
            accent=plan.accent_hex,
            neutral=plan.neutral_hex,
        )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="1280" viewBox="0 0 1280 1280">
  <defs>
    <radialGradient id="bg" cx="50%" cy="40%" r="75%">
      <stop offset="0%" stop-color="#fefce8"/>
      <stop offset="100%" stop-color="#dbe4f0"/>
    </radialGradient>
  </defs>
  <rect x="0" y="0" width="1280" height="1280" fill="url(#bg)"/>
  <circle cx="640" cy="660" r="418" fill="#f8fafc" stroke="{plan.neutral_hex}" stroke-width="10"/>
  <text x="96" y="104" font-size="40" font-family="Segoe UI, Arial, sans-serif" fill="#0f172a">Orbit Frame {request.frame_index:02d}</text>
  <text x="96" y="154" font-size="28" font-family="Consolas, monospace" fill="#334155">garment_id={plan.garment_id}</text>
  <text x="96" y="198" font-size="28" font-family="Segoe UI, Arial, sans-serif" fill="#334155">yaw={request.yaw_degrees} seed={request.seed}</text>
  {mannequin}
  <text x="96" y="1188" font-size="24" font-family="Segoe UI, Arial, sans-serif" fill="#64748b">Deterministic pseudo-video frame generated by the mock adapter.</text>
</svg>
"""


def _yaw_to_angle_label(yaw: int) -> str:
    normalized = yaw % 360
    if normalized < 45 or normalized >= 315:
        return "front"
    if normalized < 135:
        return "left"
    if normalized < 225:
        return "back"
    return "right"


def _mannequin_group(category: str, layer: str, angle: str, palette: str, accent: str, neutral: str) -> str:
    head = '<circle cx="720" cy="286" r="72" fill="#fde4d0"/>'
    neck = '<rect x="684" y="332" width="72" height="44" rx="18" fill="#f2c9a9"/>'
    legs = _lower_garment(category, layer, angle, palette, accent, neutral)
    torso = _upper_garment(category, layer, angle, palette, accent, neutral)
    base_body = _base_body(angle, neutral)
    shadow = '<ellipse cx="720" cy="826" rx="178" ry="44" fill="#94a3b8" opacity="0.22"/>'
    return f'<g transform="translate(0, 70)">{shadow}{head}{neck}{base_body}{torso}{legs}</g>'


def _base_body(angle: str, neutral: str) -> str:
    torso_width = {"front": 224, "back": 230, "left": 176, "right": 176}[angle]
    x = 720 - torso_width // 2
    return (
        f'<rect x="{x}" y="366" width="{torso_width}" height="300" rx="92" fill="#f1d4bc"/>'
        f'<rect x="{x + 24}" y="650" width="{torso_width - 48}" height="250" rx="48" fill="#e2c0a1"/>'
        f'<line x1="{x - 24}" y1="420" x2="{x + 28}" y2="692" stroke="{neutral}" stroke-width="34" stroke-linecap="round"/>'
        f'<line x1="{x + torso_width + 24}" y1="420" x2="{x + torso_width - 28}" y2="692" stroke="{neutral}" stroke-width="34" stroke-linecap="round"/>'
    )


def _upper_garment(category: str, layer: str, angle: str, palette: str, accent: str, neutral: str) -> str:
    if category not in UPPER_CATEGORIES and category not in FULL_BODY_CATEGORIES and layer not in {"upper", "outerwear", "full_body"}:
        return ""

    width = {"front": 278, "back": 286, "left": 208, "right": 208}[angle]
    x = 720 - width // 2
    shoulder_extra = 30 if category in {"coat", "jacket", "blazer"} else 12
    length = 350 if category in {"coat"} else 280
    sleeve_width = 58 if angle in {"front", "back"} else 46
    collar = '<path d="M640 386 L720 456 L800 386" fill="none" stroke="#f8fafc" stroke-width="12" stroke-linecap="round"/>'

    front_detail = ""
    if angle in {"front", "back"}:
        front_detail = f'<line x1="720" y1="398" x2="720" y2="{398 + length - 18}" stroke="{accent}" stroke-width="8" stroke-linecap="round"/>'

    if angle == "front":
        left_arm = f'<rect x="{x - 34}" y="410" width="{sleeve_width}" height="262" rx="26" fill="{palette}" transform="rotate(10 {x - 34} 410)"/>'
        right_arm = f'<rect x="{x + width - 24}" y="410" width="{sleeve_width}" height="262" rx="26" fill="{palette}" transform="rotate(-10 {x + width - 24} 410)"/>'
    elif angle == "back":
        left_arm = f'<rect x="{x - 26}" y="414" width="{sleeve_width}" height="258" rx="26" fill="{palette}" transform="rotate(8 {x - 26} 414)"/>'
        right_arm = f'<rect x="{x + width - 30}" y="414" width="{sleeve_width}" height="258" rx="26" fill="{palette}" transform="rotate(-8 {x + width - 30} 414)"/>'
    elif angle == "left":
        left_arm = f'<rect x="{x + width - 8}" y="408" width="{sleeve_width}" height="250" rx="22" fill="{palette}" transform="rotate(-8 {x + width - 8} 408)"/>'
        right_arm = ""
    else:
        left_arm = f'<rect x="{x - 42}" y="408" width="{sleeve_width}" height="250" rx="22" fill="{palette}" transform="rotate(8 {x - 42} 408)"/>'
        right_arm = ""

    hem_round = 48 if category in {"hoodie", "tshirt", "shirt", "sweater"} else 28
    hood = ""
    if category == "hoodie":
        hood = f'<path d="M640 360 Q720 282 800 360 L782 410 Q720 366 658 410 Z" fill="{accent}" opacity="0.88"/>'

    return (
        f'<g>{hood}<rect x="{x - shoulder_extra}" y="384" width="{width + shoulder_extra * 2}" '
        f'height="{length}" rx="{hem_round}" fill="{palette}" stroke="{neutral}" stroke-width="4"/>'
        f'{left_arm}{right_arm}{collar}{front_detail}</g>'
    )


def _lower_garment(category: str, layer: str, angle: str, palette: str, accent: str, neutral: str) -> str:
    if category in UPPER_CATEGORIES and layer not in {"full_body"}:
        return ""

    if category in FULL_BODY_CATEGORIES:
        skirt_or_legs = (
            f'<path d="M620 660 L820 660 L862 918 L578 918 Z" fill="{palette}" stroke="{neutral}" stroke-width="4"/>'
        )
        return f'<g>{skirt_or_legs}<line x1="686" y1="918" x2="664" y2="1080" stroke="{neutral}" stroke-width="28" stroke-linecap="round"/><line x1="754" y1="918" x2="776" y2="1080" stroke="{neutral}" stroke-width="28" stroke-linecap="round"/></g>'

    if category in {"skirt"}:
        skirt = f'<path d="M620 666 L820 666 L870 920 L570 920 Z" fill="{palette}" stroke="{neutral}" stroke-width="4"/>'
        return f'<g>{skirt}<line x1="672" y1="920" x2="650" y2="1080" stroke="{neutral}" stroke-width="28" stroke-linecap="round"/><line x1="768" y1="920" x2="790" y2="1080" stroke="{neutral}" stroke-width="28" stroke-linecap="round"/></g>'

    if layer not in {"lower", "full_body"} and category not in LOWER_CATEGORIES:
        return ""

    hip_width = {"front": 184, "back": 194, "left": 148, "right": 148}[angle]
    x = 720 - hip_width // 2
    seam = f'<line x1="720" y1="678" x2="720" y2="1016" stroke="{accent}" stroke-width="6" stroke-linecap="round"/>' if angle in {"front", "back"} else ""
    return (
        f'<g><rect x="{x}" y="654" width="{hip_width}" height="136" rx="34" fill="{palette}" stroke="{neutral}" stroke-width="4"/>'
        f'<path d="M{x + 12} 778 L{x + hip_width // 2 - 16} 778 L{x + hip_width // 2 - 36} 1088 L{x + 8} 1088 Z" fill="{palette}" stroke="{neutral}" stroke-width="4"/>'
        f'<path d="M{x + hip_width // 2 + 16} 778 L{x + hip_width - 12} 778 L{x + hip_width - 8} 1088 L{x + hip_width // 2 + 36} 1088 Z" fill="{palette}" stroke="{neutral}" stroke-width="4"/>'
        f'{seam}</g>'
    )
