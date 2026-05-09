"""SPA page for Mirror Mode (hybrid: FASHN texture + browser pose-warp).

When the user picks a garment, the page captures the current frame and
asks the server for a reference render via FASHN VTON. The server returns
a high-quality try-on texture (RGBA, with the garment region as alpha)
plus the named pose keypoints of the snapshot.

From that point on, every video frame runs MediaPipe Pose IN THE BROWSER,
warps the texture via two-triangle affine mapping (anchored on shoulders
+ hips), and composites it on top of the live video. No per-frame round
trip to the server -- the diffusion cost is paid once per garment.
"""

from __future__ import annotations


def render_mirror_page(
    mirror_ws_url: str = "ws://127.0.0.1:8190/ws",   # kept for signature compat, unused
    mirror_health_url: str = "/api/mirror/health",
) -> str:
    return _PAGE


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Magic Mirror — Mirror Mode</title>
<script type="importmap">
{
  "imports": {
    "three":          "https://cdn.jsdelivr.net/npm/three@0.158.0/build/three.module.js",
    "three/addons/":  "https://cdn.jsdelivr.net/npm/three@0.158.0/examples/jsm/"
  }
}
</script>
<style>
  :root {
    --bg: #0d0e12; --panel: #15171d; --panel-2: #1c1f27;
    --border: #2a2e38; --text: #e8eaed; --muted: #8a8f99;
    --accent: #7c5cff; --accent-2: #5cc8ff;
    --good: #4ade80; --warn: #fbbf24; --bad: #f87171;
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif; font-size:14px; }
  header { display:flex; align-items:center; justify-content:space-between;
    padding:10px 18px; border-bottom:1px solid var(--border); background:var(--panel); }
  header h1 { font-size:16px; margin:0; font-weight:600; }
  header h1 .accent { color:var(--accent-2); }
  .status-pill { display:inline-flex; align-items:center; gap:6px;
    padding:4px 10px; border-radius:12px; background:var(--panel-2);
    font-size:12px; color:var(--muted); }
  .dot { width:8px; height:8px; border-radius:50%; background:var(--bad); }
  .dot.good { background:var(--good); }
  .dot.warn { background:var(--warn); }
  .back-link { color:var(--muted); text-decoration:none; font-size:13px; }
  .back-link:hover { color:var(--text); }

  main { display:grid; grid-template-columns:280px 1fr 280px; gap:12px;
    padding:12px; height:calc(100vh - 51px); }
  .panel { background:var(--panel); border:1px solid var(--border);
    border-radius:10px; padding:14px; display:flex; flex-direction:column; overflow:hidden; }
  .panel h2 { font-size:12px; text-transform:uppercase; letter-spacing:0.06em;
    color:var(--muted); margin:0 0 10px; font-weight:600; }

  .stage { padding:0; align-items:center; justify-content:center; }
  .stage-wrap { position:relative; width:100%; height:100%;
    display:flex; align-items:center; justify-content:center;
    overflow:hidden; border-radius:10px; background:#000; }
  .stage-wrap canvas { max-width:100%; max-height:100%; object-fit:contain; background:#000; }
  .stage-overlay { position:absolute; bottom:12px; left:12px;
    display:flex; gap:8px; background:rgba(0,0,0,0.55); padding:6px 10px;
    border-radius:999px; font-size:12px; color:#ddd; backdrop-filter:blur(4px); }
  .stage-overlay b { color:var(--accent-2); font-weight:600; }
  .stage-banner { position:absolute; top:12px; left:50%; transform:translateX(-50%);
    background:rgba(124,92,255,0.92); color:#fff; padding:10px 18px; border-radius:8px;
    font-size:13px; box-shadow:0 4px 16px rgba(0,0,0,0.5); display:none; }
  .stage-banner.visible { display:block; }

  .garment-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; overflow-y:auto; }
  .garment-tile { border:2px solid transparent; border-radius:8px; overflow:hidden;
    cursor:pointer; background:var(--panel-2); aspect-ratio:1; position:relative; }
  .garment-tile img { width:100%; height:100%; object-fit:cover; display:block; }
  .garment-tile.active { border-color:var(--accent); }
  .garment-tile:hover { border-color:var(--accent-2); }
  .garment-tile .tile-label { position:absolute; bottom:0; left:0; right:0;
    background:linear-gradient(0deg,rgba(0,0,0,0.7),transparent);
    padding:4px 6px; font-size:10px; color:#ccc;
    overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .upload-row { margin-bottom:10px; display:flex; gap:6px; align-items:center; }
  .btn { background:var(--accent); color:#fff; border:none; border-radius:6px;
    padding:8px 12px; font-size:13px; font-weight:500; cursor:pointer; transition:filter 0.15s; }
  .btn:hover { filter:brightness(1.1); }
  .btn.ghost { background:var(--panel-2); color:var(--text); border:1px solid var(--border); }
  .btn:disabled { opacity:0.5; cursor:not-allowed; }
  input[type=file] { display:none; }
  label.btn { display:inline-block; }

  .control { margin-bottom:14px; }
  .control label { display:flex; justify-content:space-between;
    font-size:12px; color:var(--muted); margin-bottom:4px; }
  .control label b { color:var(--text); font-weight:500; }
  .control input[type=range] { width:100%; accent-color:var(--accent); }

  .stats { display:grid; grid-template-columns:1fr 1fr; gap:6px;
    padding:10px; background:var(--panel-2); border-radius:6px; font-size:12px; }
  .stats .stat { display:flex; flex-direction:column; }
  .stats .stat span { color:var(--muted); font-size:11px; }
  .stats .stat b { color:var(--text); font-size:14px; font-weight:600; }

  .empty-state { color:var(--muted); font-size:13px; text-align:center; padding:20px 10px; }
  .toggle-row { display:flex; gap:6px; align-items:center; margin-top:6px; }
  .toggle-row input { accent-color:var(--accent); }
  .ob-row { display:flex; gap:6px; flex-wrap:wrap; }
  .ob {
    display:inline-block; padding:4px 10px; border-radius:999px;
    font-size:11px; cursor:pointer; user-select:none;
    background:var(--panel-2); border:1px solid var(--border); color:var(--muted);
  }
  .ob:hover { border-color: var(--accent-2); }
  .ob-cached { background:rgba(74,222,128,0.12); border-color:var(--good); color:#bbf7d0; }
  .ob-active { border-color:var(--accent); color:var(--text); }
  .ob-on { background:var(--accent); color:#fff; border-color:var(--accent); }
  /* Phase Y diagnostic UI */
  .debug-panel {
    position: fixed; bottom: 12px; right: 12px; z-index: 1000;
    width: 380px; max-height: 70vh; overflow-y: auto;
    background: rgba(13,14,18,0.96); color: var(--text);
    border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px; font-size: 11px; font-family: ui-monospace, Consolas, monospace;
    line-height: 1.4; box-shadow: 0 8px 24px rgba(0,0,0,0.5);
  }
  .debug-panel h3 {
    margin: 0 0 6px; font-size: 12px; color: var(--accent-2);
    display: flex; justify-content: space-between; align-items: center;
  }
  .debug-panel h3 button {
    background: var(--panel-2); color: var(--muted); border: 1px solid var(--border);
    border-radius: 4px; padding: 1px 6px; font-size: 10px; cursor: pointer;
  }
  .debug-panel .row { display: flex; justify-content: space-between; gap: 8px; }
  .debug-panel .row b { color: var(--text); }
  .debug-panel .err { color: var(--bad); white-space: pre-wrap; word-break: break-word; }
  .debug-panel .toast {
    background: rgba(248,113,113,0.18); border: 1px solid var(--bad);
    border-radius: 6px; padding: 6px 8px; margin: 6px 0; color: #fecaca;
  }
  .debug-toggle {
    position: fixed; bottom: 12px; right: 12px; z-index: 999;
    background: var(--accent); color: #fff; border: none;
    border-radius: 8px; padding: 6px 12px; font-size: 11px; cursor: pointer;
    box-shadow: 0 2px 8px rgba(0,0,0,0.4);
  }
  .baked-badge {
    position:absolute; top:4px; left:4px;
    background:var(--good); color:#0d0e12; font-weight:700;
    border-radius:4px; padding:1px 5px; font-size:9px;
    text-transform:uppercase; letter-spacing:0.05em;
  }
  .tex-debug {
    position:absolute; bottom:60px; left:12px;
    width:120px; height:120px; border:2px solid var(--accent-2); border-radius:8px;
    background:#000; opacity:0.92;
  }
  .tex-debug img { width:100%; height:100%; object-fit:contain; }
</style>
</head>
<body>

<header>
  <h1>Magic <span class="accent">Mirror</span> — live try-on</h1>
  <div style="display:flex; gap:14px; align-items:center;">
    <span class="status-pill">
      <span class="dot" id="cameraDot"></span>camera
    </span>
    <span class="status-pill">
      <span class="dot" id="poseDot"></span><span id="poseLabel">pose: loading</span>
    </span>
    <span class="status-pill">
      <span class="dot" id="backendDot"></span><span id="backendLabel">backend</span>
    </span>
    <a class="back-link" href="/">← back to dashboard</a>
  </div>
</header>

<main>
  <!-- LEFT: garments -->
  <section class="panel">
    <h2>Garment</h2>
    <div class="upload-row">
      <label class="btn" for="garmentUpload">Front</label>
      <input type="file" id="garmentUpload" accept="image/*">
      <label class="btn ghost" for="garmentBackUpload">Back (opt)</label>
      <input type="file" id="garmentBackUpload" accept="image/*">
      <button class="btn ghost" id="refreshGarments" style="margin-left:auto;">⟳</button>
    </div>
    <div id="uploadHint" style="font-size:11px; color:var(--muted); margin:-4px 0 8px;">
      pick front (required) — back optional, used only for back-view render
    </div>
    <div class="garment-grid" id="garmentGrid">
      <div class="empty-state">no garments yet — upload one</div>
    </div>
  </section>

  <!-- CENTER: stage -->
  <section class="panel stage">
    <div class="stage-wrap">
      <canvas id="outputCanvas" width="640" height="640"></canvas>
      <!-- Offscreen-style render target. We never show this directly to
           the user; the 3D output is composited (with silhouette clip)
           onto the visible outputCanvas in 2D below. -->
      <canvas id="webglCanvas" width="640" height="640"
              style="position:absolute; top:0; left:0; width:1px; height:1px;
                     pointer-events:none; opacity:0;"></canvas>
      <video id="webcam" autoplay muted playsinline
             style="position:absolute; top:12px; right:12px; width:140px; height:140px;
                    object-fit:cover; border:2px solid var(--accent); border-radius:10px;
                    box-shadow:0 4px 16px rgba(0,0,0,0.6);"></video>
      <div class="stage-banner" id="stageBanner">Loading…</div>
      <div id="texDebug" class="tex-debug" style="display:none">
        <img id="texDebugImg" alt="">
      </div>
      <div class="stage-overlay">
        <span>fps: <b id="fpsLabel">0</b></span>
        <span>pose: <b id="poseFpsLabel">0</b></span>
        <span>state: <b id="stateLabel">idle</b></span>
        <span id="modeBadge" style="display:none; background:rgba(124,92,255,0.85); color:#fff; padding:2px 8px; border-radius:8px; font-size:11px;">3D</span>
      </div>
    </div>
  </section>

  <!-- RIGHT: settings -->
  <section class="panel">
    <h2>Source</h2>
    <div class="control">
      <div style="display:flex; gap:6px;">
        <button class="btn" id="useCamera">Camera</button>
        <label class="btn ghost" for="videoUpload" style="flex:1; text-align:center;">Use video file…</label>
        <input type="file" id="videoUpload" accept="video/*">
      </div>
      <div id="sourceLabel" style="font-size:11px; color:var(--muted); margin-top:6px;">source: camera</div>
    </div>

    <h2 style="margin-top:14px">Garment type</h2>
    <div class="control">
      <select id="garmentCategory" style="width:100%; padding:7px 8px; background:var(--panel-2);
              color:var(--text); border:1px solid var(--border); border-radius:6px; font-size:13px;">
        <option value="tops">Top (shirt, jacket, hoodie)</option>
        <option value="bottoms">Bottom (pants, skirt, shorts)</option>
        <option value="one-pieces">One-piece (dress, jumpsuit)</option>
      </select>
      <div style="font-size:11px; color:var(--muted); margin-top:6px;">
        Picks which body regions get warped + which category FASHN renders.
      </div>
    </div>

    <h2 style="margin-top:14px">Reference views</h2>
    <div class="control">
      <div id="orientationBadges" class="ob-row"></div>
      <div id="orientationLabel" style="font-size:11px; color:var(--muted); margin-top:6px;">facing: —</div>
      <button class="btn" id="rerunReference" style="width:100%; margin-top:8px;" disabled>Re-render this view</button>
      <div class="toggle-row" style="margin-top:8px;">
        <input type="checkbox" id="autoRender" checked>
        <label for="autoRender" style="margin:0; color:var(--text);">Auto-render new orientations</label>
      </div>
      <div class="toggle-row" style="margin-top:6px;">
        <input type="checkbox" id="hqRender">
        <label for="hqRender" style="margin:0; color:var(--text);">HQ render (~2 dk per view)</label>
      </div>
      <div style="font-size:11px; color:var(--muted); margin-top:6px;">
        FASHN renders a foto-realistic reference per orientation; the live video warps the matching view to your pose. Turn slowly the first time so each view gets cached.
      </div>
    </div>

    <h2 style="margin-top:14px">Render</h2>
    <div class="control">
      <div class="toggle-row">
        <input type="checkbox" id="liveDiffusion" checked>
        <label for="liveDiffusion" style="margin:0; color:var(--text);"><b>Live diffusion (SDXL Turbo)</b> — default</label>
      </div>
      <div id="liveDiffusionStatus" style="font-size:11px; color:var(--muted); margin-top:4px;">
        per-frame photoreal try-on • backend on :8190
      </div>
      <div class="toggle-row" style="margin-top:8px;">
        <input type="checkbox" id="use3D">
        <label for="use3D" style="margin:0; color:var(--text);">3D body (legacy)</label>
      </div>
      <div class="toggle-row" style="margin-top:6px;">
        <input type="checkbox" id="useCloth" checked>
        <label for="useCloth" style="margin:0; color:var(--text);">Cloth physics (loose top garment)</label>
      </div>
      <div style="font-size:11px; color:var(--muted); margin-top:4px;">
        Phase 1: rigged body driven by MediaPipe Pose. Garment texture wrap comes in Phase 2.
      </div>
    </div>
    <div class="control">
      <div class="toggle-row">
        <input type="checkbox" id="showSkeleton">
        <label for="showSkeleton" style="margin:0; color:var(--text);">Show pose skeleton overlay</label>
      </div>
    </div>
    <div class="control">
      <div class="toggle-row">
        <input type="checkbox" id="showRaw">
        <label for="showRaw" style="margin:0; color:var(--text);">Show raw video (no try-on)</label>
      </div>
      <div class="toggle-row">
        <input type="checkbox" id="showTexture">
        <label for="showTexture" style="margin:0; color:var(--text);">Show source texture (debug)</label>
      </div>
    </div>

    <h2 style="margin-top:14px">Library</h2>
    <div class="control">
      <button class="btn" id="bakeButton" style="width:100%" disabled>Bake garment to library (~5–10 min)</button>
      <div id="bakeStatus" style="font-size:11px; color:var(--muted); margin-top:6px;">pick a garment first</div>
    </div>
  </section>
</main>

<button id="debugToggle" class="debug-toggle">debug</button>
<div id="debugPanel" class="debug-panel" style="display:none">
  <h3>Diagnostic
    <span>
      <button id="debugRefresh">↻</button>
      <button id="debugClose">×</button>
    </span>
  </h3>
  <div id="debugBody">loading…</div>
</div>

<script type="module">
import { PoseLandmarker, ImageSegmenter, FilesetResolver, DrawingUtils } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/+esm";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const $ = (id) => document.getElementById(id);
const video = $("webcam");
const canvas = $("outputCanvas");
const ctx = canvas.getContext("2d");

const ORIENTATIONS = ["front", "side_left", "side_right", "back"];

const state = {
  garments: [],
  activeGarmentPath: null,
  // Multi-view texture cache:  { front: {texture, refKps, w, h}, side_left: {...}, ... }
  references: {},
  pendingOrientation: null,   // orientation currently being rendered (single-flight)
  poseLandmarker: null,
  livePose: null,
  fps: 0,
  poseFps: 0,
  showSkeleton: false,
  showRaw: false,
  source: "camera",
  currentStream: null,
  currentObjectUrl: null,
  // Orientation detection state
  currentOrientation: "front",   // last classified orientation
  stableOrientation: "front",    // orientation that's been stable for N frames
  orientationStableSince: 0,
  autoRender: true,              // auto-trigger renders on new orientation
  garmentCategory: "tops",       // tops | bottoms | one-pieces
  personChangeSince: 0,          // ms when fingerprints first diverged
  use3D: false,                  // legacy 3D body (off by default; live diffusion is now default)
  useAvatar: true,               // use rigged GLB avatar instead of flat planes
  useCloth: true,                // Phase 7: cloth physics on top garment
  three: null,                   // Three.js bundle: { renderer, scene, camera, bodyParts, avatar, cloth }
  // Phase Y -- live diffusion (SDXL Turbo) over WebSocket  (DEFAULT)
  liveDiffusion: true,
  ws: null,
  wsState: "closed",
  liveFps: 0,
  liveLatencyMs: 0,
  liveFramesIn: 0,
  liveFramesOut: 0,
  lastLiveFrameSent: 0,
  liveResultImg: null,
};

// ---------- Diagnostic / debug panel -----------------------------------
// Captures recent WS events + polls backend /health every 2s; lets the
// user see exactly what the backend is doing (or failing at) without
// opening DevTools. Toggle via the floating "debug" button.
const _debugEvents = [];
function pushDebugEvent(kind, payload) {
  const t = new Date().toLocaleTimeString();
  _debugEvents.push({ t, kind, payload });
  if (_debugEvents.length > 30) _debugEvents.shift();
  if ($("debugPanel").style.display !== "none") renderDebug();
  // Console echo for ERROR events so devtools also catches them.
  if (kind === "ERROR") console.error("[live error]", payload);
  else console.log(`[live ${kind}]`, payload);
}

let _debugPollTimer = null;
function startDebugPoll() {
  if (_debugPollTimer) return;
  const tick = async () => {
    try {
      const r = await fetch("/api/mirror/health");
      const d = await r.json();
      window._lastHealth = d;
    } catch (e) { window._lastHealth = { reachable: false, error: e.message }; }
    if ($("debugPanel").style.display !== "none") renderDebug();
  };
  tick();
  _debugPollTimer = setInterval(tick, 2000);
}

function renderDebug() {
  const h = window._lastHealth || {};
  const p = h.pipeline || {};
  const events = _debugEvents.slice().reverse().slice(0, 12);
  const eventsHtml = events.map(e =>
    `<div class="${e.kind === "ERROR" ? "toast" : ""}"><b>${e.t}</b> [${e.kind}] ` +
    `${typeof e.payload === "string" ? e.payload.replace(/</g,"&lt;") : JSON.stringify(e.payload)}</div>`
  ).join("") || "<div style='color:var(--muted)'>no events yet</div>";

  $("debugBody").innerHTML = `
    <div class="row"><span>backend</span><b>${h.reachable ? "reachable" : "OFFLINE"}</b></div>
    <div class="row"><span>load_status</span><b>${p.load_status ?? "-"}</b></div>
    <div class="row"><span>warm</span><b>${p.warm ? "yes" : "no"}</b></div>
    <div class="row"><span>frames done</span><b>${p.frames_processed ?? "-"}</b></div>
    <div class="row"><span>frames failed</span><b>${p.frames_failed ?? "-"}</b></div>
    <div class="row"><span>last inf age</span><b>${p.last_inference_age_s ?? "-"} s</b></div>
    <div class="row"><span>current garment</span><b>${p.current_garment ?? "-"}</b></div>
    <div class="row"><span>vram</span><b style="font-size:10px">${p.vram ?? "-"}</b></div>
    <div class="row"><span>last timing</span><b style="font-size:10px">${
      p.last_frame_timing
        ? Object.entries(p.last_frame_timing).map(([k,v]) => `${k}=${v|0}`).join(" ")
        : "-"
    }</b></div>
    ${p.last_error ? `<div class="toast"><b>last_error:</b><br>${p.last_error.replace(/</g,"&lt;")}</div>` : ""}
    ${p.last_traceback ? `<div class="err">${(p.last_traceback || []).join("\\n").replace(/</g,"&lt;")}</div>` : ""}

    <div style="margin-top:10px;border-top:1px solid var(--border);padding-top:6px;">
      <div style="color:var(--muted);margin-bottom:4px;">recent events</div>
      ${eventsHtml}
    </div>
  `;
}

// ---------- Phase Y: live diffusion WebSocket client --------------------
// We talk to the mirror backend (port 8190) which runs the SDXL Turbo
// inpaint stack. Tags match virtual_tryon_poc/mirror/frame_protocol.py.
const LIVE_WS_URL = "ws://127.0.0.1:8190/ws";
const TAG_JSON      = 0x01;
const TAG_FRAME_IN  = 0x02;
const TAG_FRAME_OUT = 0x03;

let _liveReconnectTimer = null;

function startLiveDiffusion() {
  if (state.ws) return;
  state.wsState = "connecting";
  $("liveDiffusionStatus").textContent = "connecting to SDXL backend…";
  let ws;
  try {
    ws = new WebSocket(LIVE_WS_URL);
  } catch (e) {
    console.error("[live] WS construct failed", e);
    $("liveDiffusionStatus").textContent = "WS construct failed: " + e.message;
    return;
  }
  ws.binaryType = "arraybuffer";
  state.ws = ws;
  ws.onopen = () => {
    state.wsState = "open";
    pushDebugEvent("ws open", LIVE_WS_URL);
    $("liveDiffusionStatus").textContent = "connected · waiting for garment";
    if (state.activeGarmentPath) sendLiveSetGarment();
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "stats") {
          state.liveLatencyMs = msg.last_latency_ms ?? 0;
          state.liveFps = msg.fps_out ?? 0;
        } else if (msg.type === "frame_skipped") {
          // Soft skip (e.g. no garment bound). Note in debug log only.
          pushDebugEvent("skip", msg.reason);
        } else if (msg.type === "inference_error") {
          // Hard inference error from backend. Surface prominently.
          pushDebugEvent(
            "ERROR",
            `${msg.exc_type}: ${msg.message}\n` +
              (msg.traceback_tail || []).join("\n")
          );
          $("liveDiffusionStatus").textContent =
            `BACKEND ERROR: ${msg.exc_type}: ${msg.message}`;
        }
      } catch (e) { console.warn("[live] non-JSON text msg", ev.data); }
      return;
    }
    const buf = new Uint8Array(ev.data);
    if (buf.length < 2) return;
    if (buf[0] === TAG_FRAME_OUT) {
      drawLiveResult(buf.slice(1));
      state.liveFramesOut++;
    }
  };
  ws.onclose = (ev) => {
    state.wsState = "closed";
    state.ws = null;
    pushDebugEvent("ws close", `code=${ev?.code ?? "?"} reason=${ev?.reason ?? ""}`);
    if (state.liveDiffusion) {
      $("liveDiffusionStatus").textContent =
        "disconnected (code " + (ev?.code ?? "?") + ") · retrying in 3s…";
      if (_liveReconnectTimer) clearTimeout(_liveReconnectTimer);
      _liveReconnectTimer = setTimeout(() => {
        if (state.liveDiffusion && !state.ws) startLiveDiffusion();
      }, 3000);
    }
  };
  ws.onerror = (e) => {
    pushDebugEvent("ws error", e?.message || String(e));
  };
}

function stopLiveDiffusion() {
  if (_liveReconnectTimer) { clearTimeout(_liveReconnectTimer); _liveReconnectTimer = null; }
  if (state.ws) {
    try { state.ws.close(); } catch {}
  }
  state.ws = null;
  state.wsState = "closed";
}

function sendLiveSetGarment() {
  if (!state.ws || state.ws.readyState !== 1) return;
  if (!state.activeGarmentPath) return;
  const payload = {
    type: "set_garment",
    garment_path: state.activeGarmentPath,
    prompt: "person wearing clothing, photorealistic, natural fabric, detailed",
    negative_prompt: "deformed, blurry, extra limbs, watermark, text, low quality",
  };
  state.ws.send(JSON.stringify(payload));
}

function sendLiveFrame(jpegBytes) {
  if (!state.ws || state.ws.readyState !== 1) return;
  const buf = new Uint8Array(jpegBytes.byteLength + 1);
  buf[0] = TAG_FRAME_IN;
  buf.set(new Uint8Array(jpegBytes), 1);
  state.ws.send(buf.buffer);
  state.liveFramesIn++;
}

function captureLiveFrame() {
  if (!video.videoWidth) return;
  const targetSize = 768;
  const c = document.createElement("canvas");
  c.width = targetSize; c.height = targetSize;
  const cx = c.getContext("2d");
  const sz = Math.min(video.videoWidth, video.videoHeight);
  const sx = (video.videoWidth - sz) / 2;
  const sy = (video.videoHeight - sz) / 2;
  cx.drawImage(video, sx, sy, sz, sz, 0, 0, targetSize, targetSize);
  c.toBlob(async (blob) => {
    if (!blob) return;
    const arr = await blob.arrayBuffer();
    sendLiveFrame(arr);
  }, "image/jpeg", 0.85);
}

function drawLiveResult(jpegBytes) {
  if (!state.liveResultImg) state.liveResultImg = new Image();
  const blob = new Blob([jpegBytes], { type: "image/jpeg" });
  const url = URL.createObjectURL(blob);
  state.liveResultImg.onload = () => {
    URL.revokeObjectURL(url);
    // Draw to outputCanvas with aspect fit
    const cw = canvas.width, ch = canvas.height;
    const ar = state.liveResultImg.naturalWidth / state.liveResultImg.naturalHeight;
    const car = cw / ch;
    let dw, dh, dx, dy;
    if (ar > car) { dw = cw; dh = cw / ar; dx = 0; dy = (ch - dh) / 2; }
    else          { dh = ch; dw = ch * ar; dy = 0; dx = (cw - dw) / 2; }
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, cw, ch);
    ctx.drawImage(state.liveResultImg, dx, dy, dw, dh);
  };
  state.liveResultImg.src = url;
}

// ---------- person change detection ------------------------------------
// Compute a coarse "body fingerprint" from MediaPipe keypoints. We use
// shoulder-width-to-torso-length ratio (very stable across pose) plus
// face vertical position. When this fingerprint diverges from the
// reference's saved one for >2s, the live person is most likely a
// DIFFERENT user than the one the texture was rendered for, so we
// invalidate the personal reference cache and trigger a fresh render.
//
// Library (baked) textures are user-agnostic by construction so this
// invalidation is skipped for them.
function bodyFingerprint(kps) {
  if (!kps) return null;
  const ls = kps.left_shoulder, rs = kps.right_shoulder;
  const lh = kps.left_hip,      rh = kps.right_hip;
  const nose = kps.nose;
  if (!ls || !rs || !lh || !rh || !nose) return null;
  const v = (kp) => kp.length >= 3 ? kp[2] : 1.0;
  if (v(ls) < 0.4 || v(rs) < 0.4 || v(lh) < 0.3 || v(rh) < 0.3) return null;
  const sd = Math.hypot(ls[0]-rs[0], ls[1]-rs[1]);
  const msx = (ls[0]+rs[0])/2, msy = (ls[1]+rs[1])/2;
  const mhx = (lh[0]+rh[0])/2, mhy = (lh[1]+rh[1])/2;
  const torsoLen = Math.hypot(msx-mhx, msy-mhy);
  if (torsoLen < 1) return null;
  return { sd, torsoLen, ratio: sd / torsoLen, faceYRel: (nose[1] - msy) / torsoLen };
}

function fingerprintsDiffer(a, b) {
  if (!a || !b) return false;
  const dRatio = Math.abs(a.ratio - b.ratio) / Math.max(0.001, b.ratio);
  const dFaceY = Math.abs(a.faceYRel - b.faceYRel);
  // ~20% change in shoulder/torso ratio OR a sizable face-position shift
  return dRatio > 0.22 || dFaceY > 0.45;
}

// Which body regions to warp for a given category.
const REGION_FILTER = {
  "tops":       { torso: true,  arms: true,  legs: false },
  "bottoms":    { torso: false, arms: false, legs: true  },
  "one-pieces": { torso: true,  arms: true,  legs: true  },
};
function isLimbInCategory(partName, category) {
  const f = REGION_FILTER[category] || REGION_FILTER.tops;
  if (partName.includes("thigh") || partName.includes("shin")) return f.legs;
  if (partName.includes("arm") || partName.includes("forearm")) return f.arms;
  return true;
}

function setDot(el, k) { el.classList.remove("good","warn"); if (k) el.classList.add(k); }
function setBanner(text, visible) {
  const el = $("stageBanner");
  el.textContent = text || "";
  el.classList.toggle("visible", !!visible);
}
function setState(s) { $("stateLabel").textContent = s; }

// ---------- camera / video source --------------------------------------
function _stopSource() {
  if (state.currentStream) {
    state.currentStream.getTracks().forEach(t => t.stop());
    state.currentStream = null;
  }
  if (state.currentObjectUrl) {
    URL.revokeObjectURL(state.currentObjectUrl);
    state.currentObjectUrl = null;
  }
  video.removeAttribute("loop");
  video.muted = true;
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
}
async function startCamera() {
  _stopSource();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 720 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    state.currentStream = stream;
    video.srcObject = stream;
    await new Promise(r => video.onloadedmetadata = r);
    await video.play().catch(()=>{});
    setDot($("cameraDot"), "good");
    state.source = "camera";
    $("sourceLabel").textContent = "source: camera";
  } catch (err) {
    console.error("camera error:", err);
    setDot($("cameraDot"), null);
    alert("Camera permission denied or unavailable: " + err.message);
  }
}
async function useVideoFile(file) {
  _stopSource();
  const url = URL.createObjectURL(file);
  state.currentObjectUrl = url;
  video.src = url;
  video.loop = true;
  video.muted = true;
  await new Promise(r => video.onloadedmetadata = r);
  await video.play().catch(()=>{});
  setDot($("cameraDot"), "good");
  state.source = "video:" + file.name;
  $("sourceLabel").textContent = "source: " + file.name;
}

// ---------- MediaPipe Pose ---------------------------------------------
async function initPose() {
  setDot($("poseDot"), "warn"); $("poseLabel").textContent = "pose: loading";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
  );
  state.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.4,
    minPosePresenceConfidence: 0.4,
    minTrackingConfidence: 0.4,
  });
  // ImageSegmenter (selfie -- person silhouette) for clipping the warped
  // texture to the live body so it doesn't bleed into the background.
  try {
    state.segmenter = await ImageSegmenter.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      outputCategoryMask: false,
      outputConfidenceMasks: true,
    });
  } catch (e) {
    console.warn("[mirror] segmenter init failed; will run without silhouette clip", e);
    state.segmenter = null;
  }
  setDot($("poseDot"), "good"); $("poseLabel").textContent = "pose: ready";
}

// Reusable offscreen canvases for silhouette compositing
const _texCanvas = document.createElement("canvas");
const _maskCanvas = document.createElement("canvas");

function silhouetteToCanvas(maskObj) {
  // maskObj: MediaPipe MPMask. Confidence in [0..1] where 1 = person.
  if (!maskObj) return null;
  let data;
  try { data = maskObj.getAsFloat32Array(); }
  catch (e) { try { data = maskObj.getAsUint8Array(); } catch (_) { return null; } }
  if (!data) return null;
  const w = maskObj.width, h = maskObj.height;
  if (_maskCanvas.width !== w || _maskCanvas.height !== h) {
    _maskCanvas.width = w; _maskCanvas.height = h;
  }
  const mctx = _maskCanvas.getContext("2d");
  const img = mctx.createImageData(w, h);
  const isU8 = data instanceof Uint8Array;
  for (let i = 0; i < data.length; i++) {
    const a = isU8 ? data[i] : Math.max(0, Math.min(1, data[i])) * 255;
    img.data[i*4 + 0] = 255;
    img.data[i*4 + 1] = 255;
    img.data[i*4 + 2] = 255;
    img.data[i*4 + 3] = a;
  }
  mctx.putImageData(img, 0, 0);
  return _maskCanvas;
}

const LANDMARKS = {
  nose: 0,
  left_eye: 2, right_eye: 5,
  left_ear: 7, right_ear: 8,
  left_shoulder: 11, right_shoulder: 12,
  left_elbow: 13, right_elbow: 14, left_wrist: 15, right_wrist: 16,
  left_hip: 23, right_hip: 24,
  left_knee: 25, right_knee: 26, left_ankle: 27, right_ankle: 28,
};

function detectPose() {
  if (!state.poseLandmarker || !video.videoWidth) return null;
  const ts = performance.now();
  let result;
  try {
    result = state.poseLandmarker.detectForVideo(video, ts);
  } catch (e) { return null; }
  if (!result || !result.landmarks || !result.landmarks[0]) return null;
  const lm = result.landmarks[0];
  const w = video.videoWidth, h = video.videoHeight;
  const kps = {};
  for (const [name, idx] of Object.entries(LANDMARKS)) {
    const p = lm[idx];
    if (!p) continue;
    // [px, py, visibility, z_in_image_width_units]
    // MediaPipe z is roughly in image-width units, negative = closer to cam.
    kps[name] = [
      p.x * w,
      p.y * h,
      p.visibility != null ? p.visibility : 1.0,
      (p.z != null ? p.z : 0) * w,
    ];
  }
  return { kps, w, h };
}

// ---------- garments ----------------------------------------------------
async function loadGarments() {
  const r = await fetch("/api/mirror/garments");
  const items = await r.json();
  state.garments = items;
  renderGarments();
}
function renderGarments() {
  const grid = $("garmentGrid");
  if (!state.garments.length) {
    grid.innerHTML = '<div class="empty-state">no garments yet — upload one</div>';
    return;
  }
  grid.innerHTML = state.garments.map(g => `
    <div class="garment-tile ${g.path === state.activeGarmentPath ? 'active' : ''}"
         data-path="${encodeURIComponent(g.path)}"
         data-id="${g.id || ''}"
         data-baked="${g.is_baked ? '1' : '0'}">
      ${g.is_baked ? '<div class="baked-badge">baked</div>' : ''}
      ${g.has_back ? '<div class="baked-badge" style="left:auto;right:4px;background:var(--accent-2);color:#0d0e12;">F+B</div>' : ''}
      <img src="${g.url}" loading="lazy">
      <div class="tile-label">${g.name}</div>
    </div>
  `).join("");
  for (const tile of grid.querySelectorAll(".garment-tile")) {
    tile.addEventListener("click", () => {
      const path = decodeURIComponent(tile.getAttribute("data-path"));
      onGarmentSelected(path);
    });
  }
}
async function uploadGarment(frontFile, backFile) {
  const fd = new FormData();
  fd.append("garment", frontFile);
  if (backFile) fd.append("garment_back", backFile);
  const r = await fetch("/api/mirror/garments", { method: "POST", body: fd });
  if (!r.ok) { alert("upload failed: " + r.status); return; }
  await loadGarments();
}

// Pending front-only upload waits up to 8s for an optional back pick.
let _pendingFront = null;
let _pendingFrontTimer = null;

// ---------- reference render via FASHN ---------------------------------
function captureSnapshot(targetSize = 768) {
  // Center-crop the current video frame to a square JPEG blob.
  const c = document.createElement("canvas");
  c.width = targetSize; c.height = targetSize;
  const cx = c.getContext("2d");
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return null;
  const sz = Math.min(vw, vh);
  const sx = (vw - sz) / 2, sy = (vh - sz) / 2;
  cx.drawImage(video, sx, sy, sz, sz, 0, 0, targetSize, targetSize);
  return new Promise(res => c.toBlob(res, "image/jpeg", 0.92));
}

async function renderReferenceForGarment(path, orientation) {
  if (state.pendingOrientation) return;
  state.pendingOrientation = orientation;
  const orientLabel = orientation.replace("_", " ");
  setBanner(`Rendering ${orientLabel} reference with FASHN VTON…`, true);
  setState(`rendering ${orientation}`);
  setDot($("backendDot"), "warn"); $("backendLabel").textContent = "backend (rendering)";
  try {
    const snap = await captureSnapshot(768);
    if (!snap) throw new Error("could not capture snapshot from video");
    const fd = new FormData();
    fd.append("snapshot", snap, "snap.jpg");
    fd.append("garment_path", path);
    fd.append("high_quality", $("hqRender").checked ? "1" : "0");
    fd.append("category", state.garmentCategory);
    fd.append("layer", state.garmentCategory === "bottoms" ? "lower"
                       : state.garmentCategory === "one-pieces" ? "full_body" : "upper");
    const r = await fetch("/api/mirror/reference-render", { method: "POST", body: fd });
    if (!r.ok) throw new Error("server " + r.status);
    const out = await r.json();
    if (!out.ok) throw new Error(out.error || "unknown");
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = out.texture_url + "?v=" + Date.now();
    await new Promise((res, rej) => { img.onload = res; img.onerror = () => rej(new Error("texture load failed")); });
    const refKps = {};
    for (const [name, p] of Object.entries(out.keypoints)) refKps[name] = p;
    // Stash under the orientation that was active when we captured.
    // Snapshot the body fingerprint of the user we just captured for; if a
    // different person steps in front of the camera later we'll detect it
    // and re-render. Library entries skip this on purpose (user-agnostic).
    const fp = state.livePose ? bodyFingerprint(state.livePose.kps) : null;
    state.references[orientation] = {
      texture: img, refKps, w: out.image_width, h: out.image_height,
      capturedAt: Date.now(), source: "personal", fingerprint: fp,
    };
    _refreshAvatarTextures();
    $("rerunReference").disabled = false;
    setDot($("backendDot"), "good"); $("backendLabel").textContent = "backend (live)";
    setBanner("", false);
    setState("live");
    renderOrientationBadges();
  } catch (e) {
    console.error("reference render failed:", e);
    setBanner("Reference failed: " + e.message, true);
    setDot($("backendDot"), null); $("backendLabel").textContent = "backend (offline)";
    setState("error");
  } finally {
    state.pendingOrientation = null;
  }
}

async function onGarmentSelected(path) {
  // Switching garment invalidates ALL cached views.
  state.activeGarmentPath = path;
  state.references = {};
  renderOrientationBadges();
  renderGarments();

  // Phase Y: when live diffusion is on, the backend handles try-on per-frame
  // -- just notify it which garment to use. We DO NOT call FASHN; the SDXL
  // backend reads the garment file directly via IP-Adapter.
  if (state.liveDiffusion) {
    sendLiveSetGarment();
    return;
  }

  const g = state.garments.find(x => x.path === path);
  $("bakeButton").disabled = false;
  $("bakeStatus").textContent = g && g.is_baked ? "garment is baked — instant try-on" : "not baked yet";

  // If the garment is baked, load all 4 textures from library instantly --
  // no FASHN call, no auto-render flow.
  if (g && g.is_baked) {
    await loadLibraryFor(g.id);
    return;
  }

  // Per-user fallback: render front view via FASHN (auto-render handles
  // the rest as the user turns).
  renderReferenceForGarment(path, state.stableOrientation || "front");
}

async function loadLibraryFor(garmentId) {
  setBanner("Loading baked library textures…", true);
  setState("loading library");
  try {
    const r = await fetch(`/api/mirror/library/${garmentId}`);
    if (!r.ok) throw new Error("library not found (" + r.status + ")");
    const d = await r.json();
    if (!d.baked) throw new Error("garment not baked");
    const wantedOrients = ["front", "side_left", "side_right", "back"];
    const promises = wantedOrients.map(async o => {
      const url = d.textures[o];
      if (!url) return;
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.src = url + "?v=" + Date.now();
      await new Promise((res, rej) => { img.onload = res; img.onerror = () => rej(new Error("tex load " + o)); });
      const refKps = {};
      for (const [name, p] of Object.entries(d.keypoints[o] || {})) refKps[name] = p;
      state.references[o] = {
        texture: img, refKps, w: d.image_width, h: d.image_height,
        capturedAt: Date.now(), source: "library",
      };
    });
    await Promise.all(promises);
    _refreshAvatarTextures();
    $("rerunReference").disabled = false;
    setBanner("", false);
    setState("live (library)");
    renderOrientationBadges();
  } catch (e) {
    console.error("library load failed:", e);
    setBanner("Library load failed: " + e.message, true);
  }
}

// ---------- bake job ---------------------------------------------------
let bakeTimer = null;

async function startBake() {
  if (!state.activeGarmentPath) return;
  $("bakeButton").disabled = true;
  $("bakeStatus").textContent = "starting bake…";
  try {
    const fd = new FormData();
    fd.append("garment_path", state.activeGarmentPath);
    fd.append("high_quality", $("hqRender").checked ? "1" : "0");
    fd.append("category", state.garmentCategory);
    fd.append("layer", state.garmentCategory === "bottoms" ? "lower"
                       : state.garmentCategory === "one-pieces" ? "full_body" : "upper");
    const r = await fetch("/api/mirror/bake", { method: "POST", body: fd });
    if (!r.ok) throw new Error("server " + r.status);
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || "unknown");
    pollBake(d.bake_id, d.garment_id);
  } catch (e) {
    $("bakeStatus").textContent = "bake error: " + e.message;
    $("bakeButton").disabled = false;
  }
}

function pollBake(bakeId, garmentId) {
  if (bakeTimer) clearInterval(bakeTimer);
  bakeTimer = setInterval(async () => {
    try {
      const r = await fetch(`/api/mirror/bake/${bakeId}`);
      const d = await r.json();
      $("bakeStatus").textContent =
        `${d.status} · view ${d.completed}/${d.total}` + (d.angle ? ` (${d.angle})` : "");
      if (d.status === "done") {
        clearInterval(bakeTimer);
        bakeTimer = null;
        $("bakeStatus").textContent = "baked. loading library…";
        $("bakeButton").disabled = false;
        await loadGarments();
        await loadLibraryFor(garmentId);
      } else if (d.status === "error") {
        clearInterval(bakeTimer);
        bakeTimer = null;
        $("bakeStatus").textContent = "bake error: " + (d.error || "unknown");
        $("bakeButton").disabled = false;
      }
    } catch (e) { /* keep polling */ }
  }, 4000);
}

// ---------- orientation detection --------------------------------------
function v(kp) { return kp ? (kp[2] != null ? kp[2] : 1.0) : 0; }

function detectOrientation(kps) {
  const lShoulder = kps.left_shoulder, rShoulder = kps.right_shoulder;
  if (v(lShoulder) < 0.3 || v(rShoulder) < 0.3) return null;

  const noseV = v(kps.nose);
  const lEarV = v(kps.left_ear), rEarV = v(kps.right_ear);
  const lEyeV = v(kps.left_eye), rEyeV = v(kps.right_eye);
  const faceVis = (noseV + lEarV + rEarV + lEyeV + rEyeV) / 5;

  // Back: face mostly invisible
  if (faceVis < 0.35) return "back";

  // Side: ear visibility asymmetry. MediaPipe labels keypoints
  // anatomically, so left_ear visible + right_ear hidden = user
  // showing their right side to the camera = side_right.
  const earDelta = lEarV - rEarV;
  if (earDelta > 0.35) return "side_right";   // user facing their right (we see their left side)
  if (earDelta < -0.35) return "side_left";   // user facing their left

  return "front";
}

function pickOrientationTexture(orientation) {
  // Exact match?
  if (state.references[orientation]) return state.references[orientation];
  // Fallback chain: side -> front, back -> any side -> front
  const fallbacks = {
    front:      ["front", "side_right", "side_left", "back"],
    side_right: ["side_right", "front", "side_left", "back"],
    side_left:  ["side_left", "front", "side_right", "back"],
    back:       ["back", "side_left", "side_right", "front"],
  }[orientation] || ["front"];
  for (const k of fallbacks) {
    if (state.references[k]) return state.references[k];
  }
  return null;
}

function maybeAutoRender(orientation) {
  if (!state.autoRender) return;
  if (!state.activeGarmentPath) return;
  if (state.pendingOrientation) return;
  if (state.references[orientation]) return;
  // Require the orientation to have been stable for 1.5 seconds
  if (performance.now() - state.orientationStableSince < 1500) return;
  console.log("[mirror] auto-rendering", orientation);
  renderReferenceForGarment(state.activeGarmentPath, orientation);
}

function renderOrientationBadges() {
  const el = $("orientationBadges");
  if (!el) return;
  el.innerHTML = ORIENTATIONS.map(o => {
    const has = !!state.references[o];
    const active = state.stableOrientation === o;
    const cls = has ? (active ? "ob ob-on" : "ob ob-cached") : (active ? "ob ob-active" : "ob");
    return `<span class="${cls}" data-orient="${o}">${o.replace("_"," ")}</span>`;
  }).join("");
  for (const b of el.querySelectorAll(".ob")) {
    b.addEventListener("click", () => {
      if (!state.activeGarmentPath) return;
      const o = b.getAttribute("data-orient");
      renderReferenceForGarment(state.activeGarmentPath, o);
    });
  }
}

// ---------- warping helpers --------------------------------------------
// Map source triangle (s0,s1,s2) to destination triangle (d0,d1,d2),
// returning canvas setTransform args [a,b,c,d,e,f] such that:
//   d = M * s   for each pair
function affineFromTriangles(s0, s1, s2, d0, d1, d2) {
  const x0=s0[0], y0=s0[1], x1=s1[0], y1=s1[1], x2=s2[0], y2=s2[1];
  const det = (x1-x0)*(y2-y0) - (x2-x0)*(y1-y0);
  if (Math.abs(det) < 1e-6) return null;
  const a = ((d1[0]-d0[0])*(y2-y0) - (d2[0]-d0[0])*(y1-y0)) / det;
  const c = ((d2[0]-d0[0])*(x1-x0) - (d1[0]-d0[0])*(x2-x0)) / det;
  const e = d0[0] - a*x0 - c*y0;
  const b = ((d1[1]-d0[1])*(y2-y0) - (d2[1]-d0[1])*(y1-y0)) / det;
  const d = ((d2[1]-d0[1])*(x1-x0) - (d1[1]-d0[1])*(x2-x0)) / det;
  const f = d0[1] - b*x0 - d*y0;
  return [a, b, c, d, e, f];
}

function drawWarpedTriangle(ctx2, image, srcTri, dstTri) {
  const m = affineFromTriangles(srcTri[0], srcTri[1], srcTri[2], dstTri[0], dstTri[1], dstTri[2]);
  if (!m) return;
  ctx2.save();
  ctx2.beginPath();
  ctx2.moveTo(dstTri[0][0], dstTri[0][1]);
  ctx2.lineTo(dstTri[1][0], dstTri[1][1]);
  ctx2.lineTo(dstTri[2][0], dstTri[2][1]);
  ctx2.closePath();
  ctx2.clip();
  ctx2.setTransform(m[0], m[1], m[2], m[3], m[4], m[5]);
  ctx2.drawImage(image, 0, 0);
  ctx2.restore();
}

// ---------- main render loop -------------------------------------------
function drawSkeleton(ctx2, kps, color) {
  const pairs = [
    ["left_shoulder","right_shoulder"], ["left_shoulder","left_elbow"],
    ["left_elbow","left_wrist"], ["right_shoulder","right_elbow"],
    ["right_elbow","right_wrist"], ["left_shoulder","left_hip"],
    ["right_shoulder","right_hip"], ["left_hip","right_hip"],
    ["left_hip","left_knee"], ["left_knee","left_ankle"],
    ["right_hip","right_knee"], ["right_knee","right_ankle"],
  ];
  ctx2.save();
  ctx2.strokeStyle = color || "#5cc8ff";
  ctx2.lineWidth = 3;
  for (const [a, b] of pairs) {
    const p1 = kps[a], p2 = kps[b];
    if (!p1 || !p2) continue;
    ctx2.beginPath();
    ctx2.moveTo(p1[0], p1[1]); ctx2.lineTo(p2[0], p2[1]);
    ctx2.stroke();
  }
  ctx2.fillStyle = "#fbbf24";
  for (const [name, p] of Object.entries(kps)) {
    if (!p) continue;
    ctx2.beginPath();
    ctx2.arc(p[0], p[1], 4, 0, Math.PI*2);
    ctx2.fill();
  }
  ctx2.restore();
}

function midpoint(a, b) { return [(a[0]+b[0])/2, (a[1]+b[1])/2]; }

// ---------- 3D body (Three.js) -----------------------------------------
// Phase 1: a basic rigged body assembled from primitive cylinders + sphere
// head, posed every frame from the MediaPipe Pose 33-keypoint stream.
// World units are arbitrary (we use ~normalized coords); the camera is
// positioned to match.
function init3D() {
  if (state.three) return state.three;
  const cv = $("webglCanvas");
  const renderer = new THREE.WebGLRenderer({ canvas: cv, alpha: true, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);

  const scene = new THREE.Scene();
  // FOV=45 with dist=2.0 only fits world coords up to y=±0.83, cutting off
  // limbs that extend to y=±1. dist=2.42 fits y=±1 exactly at FOV=45.
  // Add a tiny margin so the body never touches the frustum edge.
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
  camera.position.set(0, 0, 2.55);
  camera.lookAt(0, 0, 0);

  scene.add(new THREE.AmbientLight(0xffffff, 0.55));
  const key = new THREE.DirectionalLight(0xffffff, 0.85);
  key.position.set(0.6, 1.0, 1.2);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xb8c8ff, 0.35);
  fill.position.set(-1.0, 0.4, 0.6);
  scene.add(fill);

  // Body group (z-up convention but we keep Three's default y-up; we place
  // points in normalized image-like coords: x in [-1,1], y in [-1,1] with
  // y-down inversion handled below in updateBody3D).
  const body = new THREE.Group();
  scene.add(body);

  const limbMat = new THREE.MeshStandardMaterial({
    color: 0x7c5cff, metalness: 0.05, roughness: 0.7,
  });
  const torsoMat = new THREE.MeshStandardMaterial({
    color: 0x5cc8ff, metalness: 0.05, roughness: 0.7,
  });
  const headMat = new THREE.MeshStandardMaterial({
    color: 0xfbbf24, metalness: 0.05, roughness: 0.6,
  });

  function makeCyl(mat, radius = 0.04) {
    // unit cylinder along Y from y=0 to y=1 (so we can scale Y to length)
    const g = new THREE.CylinderGeometry(radius, radius, 1, 16, 1);
    g.translate(0, 0.5, 0);
    const m = new THREE.Mesh(g, mat);
    body.add(m);
    return m;
  }

  const parts = {
    torso:      makeCyl(torsoMat, 0.13),
    l_upperArm: makeCyl(limbMat,  0.045),
    l_forearm:  makeCyl(limbMat,  0.038),
    r_upperArm: makeCyl(limbMat,  0.045),
    r_forearm:  makeCyl(limbMat,  0.038),
    l_thigh:    makeCyl(limbMat,  0.06),
    l_shin:     makeCyl(limbMat,  0.05),
    r_thigh:    makeCyl(limbMat,  0.06),
    r_shin:     makeCyl(limbMat,  0.05),
  };
  const head = new THREE.Mesh(
    new THREE.SphereGeometry(0.10, 24, 16),
    headMat,
  );
  body.add(head);

  // Textured body parts: 4-vertex planes whose vertex positions are
  // refreshed from MediaPipe pose every frame, and whose UVs sample the
  // FASHN reference texture region for that part. Initially hidden until
  // a texture is bound.
  function makeTexturedQuad(material) {
    const g = new THREE.BufferGeometry();
    g.setIndex([0, 1, 2, 0, 2, 3]);
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(12), 3));
    g.setAttribute("uv",       new THREE.BufferAttribute(new Float32Array(8),  2));
    const m = new THREE.Mesh(g, material);
    m.frustumCulled = false;
    m.visible = false;
    body.add(m);
    return m;
  }
  // Single shared material we'll swap .map on per orientation; alpha so
  // garment-region pixels show through and the rest is transparent.
  const textureMaterial = new THREE.MeshBasicMaterial({
    transparent: true,
    side: THREE.DoubleSide,
    alphaTest: 0.05,
    depthWrite: false,
  });

  const textured = {
    torso_upper: makeTexturedQuad(textureMaterial),
    torso_lower: makeTexturedQuad(textureMaterial),
    l_upper_arm: makeTexturedQuad(textureMaterial),
    l_forearm:   makeTexturedQuad(textureMaterial),
    r_upper_arm: makeTexturedQuad(textureMaterial),
    r_forearm:   makeTexturedQuad(textureMaterial),
    l_thigh:     makeTexturedQuad(textureMaterial),
    l_shin:      makeTexturedQuad(textureMaterial),
    r_thigh:     makeTexturedQuad(textureMaterial),
    r_shin:      makeTexturedQuad(textureMaterial),
  };

  state.three = {
    renderer, scene, camera, body, parts, head,
    textured, textureMaterial,
    boundOrientation: null,
    threeTextures: {},   // cached per-orientation THREE.Texture
    transition: { active: false, startTime: 0, duration: 260, pending: null },
  };
  return state.three;
}

// Smooth orientation swap: fade body out, swap material.map at the midpoint,
// fade back in. Hides the hard texture pop you'd otherwise see when the
// user turns past the front/side/back boundaries.
function _scheduleOrientationSwap(newOrient) {
  if (!state.three) return;
  if (state.three.boundOrientation === newOrient) return;
  if (state.three.boundOrientation === null) {
    _bindOrientationTexture(newOrient);  // first bind: instant, no fade
    return;
  }
  state.three.transition.active = true;
  state.three.transition.startTime = performance.now();
  state.three.transition.pending = newOrient;
}

function _updateOrientationTransition() {
  if (!state.three) return;
  const T = state.three.transition;
  const mat = state.three.textureMaterial;
  if (!T.active) { mat.opacity = 1; return; }
  const elapsed = performance.now() - T.startTime;
  const half = T.duration / 2;
  if (elapsed < half) {
    mat.opacity = Math.max(0, 1 - elapsed / half);
  } else if (elapsed < T.duration) {
    if (T.pending) { _bindOrientationTexture(T.pending); T.pending = null; }
    mat.opacity = Math.min(1, (elapsed - half) / half);
  } else {
    if (T.pending) { _bindOrientationTexture(T.pending); T.pending = null; }
    mat.opacity = 1;
    T.active = false;
  }
  mat.transparent = true;
}

// Convert ref keypoint (texture pixel coords) to UV (0..1, Y flipped).
function _kpToUv(kp, refW, refH) {
  if (!kp) return [0, 0];
  return [kp[0] / refW, 1 - kp[1] / refH];
}

function _setQuadAttrs(mesh, posCorners, uvCorners) {
  // posCorners, uvCorners: arrays of 4 elements each.
  const posAttr = mesh.geometry.attributes.position;
  const uvAttr  = mesh.geometry.attributes.uv;
  for (let i = 0; i < 4; i++) {
    posAttr.setXYZ(i, posCorners[i].x, posCorners[i].y, posCorners[i].z);
    uvAttr.setXY (i, uvCorners[i][0],  uvCorners[i][1]);
  }
  posAttr.needsUpdate = true;
  uvAttr.needsUpdate  = true;
  mesh.geometry.computeBoundingSphere();
}

// Build a perpendicular slab in WORLD space along the bone axis with the
// given pixel-space width (translated to world via 1 / canvasHalfWidth ratio).
function _limbSlabWorld(aV, bV, halfWidthWorld) {
  const dx = bV.x - aV.x, dy = bV.y - aV.y;
  const len = Math.hypot(dx, dy) || 1;
  const px = -dy / len * halfWidthWorld;
  const py =  dx / len * halfWidthWorld;
  return [
    new THREE.Vector3(aV.x + px, aV.y + py, aV.z),
    new THREE.Vector3(aV.x - px, aV.y - py, aV.z),
    new THREE.Vector3(bV.x - px, bV.y - py, bV.z),
    new THREE.Vector3(bV.x + px, bV.y + py, bV.z),
  ];
}

function _limbSlabUv(aKp, bKp, halfWidthPx, refW, refH) {
  const dx = bKp[0] - aKp[0], dy = bKp[1] - aKp[1];
  const len = Math.hypot(dx, dy) || 1;
  const px = -dy / len * halfWidthPx;
  const py =  dx / len * halfWidthPx;
  return [
    _kpToUv([aKp[0]+px, aKp[1]+py], refW, refH),
    _kpToUv([aKp[0]-px, aKp[1]-py], refW, refH),
    _kpToUv([bKp[0]-px, bKp[1]-py], refW, refH),
    _kpToUv([bKp[0]+px, bKp[1]+py], refW, refH),
  ];
}

// Pixel-width factors per limb (must mirror LIMB_PARTS for visual parity).
const LIMB_W = {
  l_upper_arm: 0.28, l_forearm: 0.22,
  r_upper_arm: 0.28, r_forearm: 0.22,
  l_thigh:     0.30, l_shin:    0.22,
  r_thigh:     0.30, r_shin:    0.22,
};
const LIMB_KP = {
  l_upper_arm: ["left_shoulder",  "left_elbow"],
  l_forearm:   ["left_elbow",     "left_wrist"],
  r_upper_arm: ["right_shoulder", "right_elbow"],
  r_forearm:   ["right_elbow",    "right_wrist"],
  l_thigh:     ["left_hip",       "left_knee"],
  l_shin:      ["left_knee",      "left_ankle"],
  r_thigh:     ["right_hip",      "right_knee"],
  r_shin:      ["right_knee",     "right_ankle"],
};

// Lazily build a THREE.Texture from a reference's HTMLImageElement and
// cache it. Different orientations share the material.map slot.
function _ensureThreeTexture(orient) {
  if (!state.three) return null;
  const ref = state.references[orient];
  if (!ref) return null;
  if (state.three.threeTextures[orient]) return state.three.threeTextures[orient];
  const tex = new THREE.Texture(ref.texture);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.flipY = true;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  state.three.threeTextures[orient] = tex;
  return tex;
}

function _bindOrientationTexture(orient) {
  if (!state.three) return false;
  const tex = _ensureThreeTexture(orient);
  if (!tex) return false;
  if (state.three.boundOrientation === orient) return true;
  state.three.textureMaterial.map = tex;
  state.three.textureMaterial.needsUpdate = true;
  state.three.boundOrientation = orient;
  return true;
}

function update3DTexturedFromPose(rawKps, srcW, srcH) {
  if (!state.three) return false;

  // Pick the texture for the user's current orientation; fall back chain
  // is the same as the 2D path.
  const ref = pickOrientationTexture(state.stableOrientation);
  if (!ref) return false;
  // Find which orientation key the picked ref corresponds to (so we set
  // material.map to the right cached texture).
  let orient = null;
  for (const k of Object.keys(state.references)) {
    if (state.references[k] === ref) { orient = k; break; }
  }
  if (!orient) return false;
  // Run any in-flight orientation crossfade tick, then schedule a swap if
  // the live orientation has moved on.
  _updateOrientationTransition();
  if (state.three.boundOrientation !== orient) {
    _scheduleOrientationSwap(orient);
  }
  // If we still have no bound texture, can't render yet.
  if (!state.three.boundOrientation) return false;

  // Convert live MediaPipe keypoints to world-space Vec3s, with damped z
  // for real 3D rotation. Z_GAIN=0.7 takes the edge off MediaPipe's
  // noisy z while preserving rotation cues for foreshortening.
  const Z_GAIN = 0.7;
  const J = {};
  for (const name of Object.keys(LANDMARKS)) {
    const kp = rawKps[name];
    if (!kp) continue;
    const zRaw = kp.length >= 4 ? kp[3] : 0;
    J[name] = new THREE.Vector3(
      kp[0] / srcW * 2 - 1,
      -(kp[1] / srcH * 2 - 1),
      -(zRaw / srcW * 2) * Z_GAIN,
    );
  }
  if (!J.left_shoulder || !J.right_shoulder || !J.left_hip || !J.right_hip) return false;

  const refKps = ref.refKps;
  if (!refKps.left_shoulder || !refKps.right_shoulder ||
      !refKps.left_hip || !refKps.right_hip) return false;
  const refW = ref.w, refH = ref.h;

  const filter = REGION_FILTER[state.garmentCategory] || REGION_FILTER.tops;
  const T = state.three.textured;

  // ----- TORSO upper + lower (waist-split, mirrors the 2D path) ---------
  if (filter.torso) {
    function widen(a, b, factor) {
      const cx=(a[0]+b[0])/2, cy=(a[1]+b[1])/2;
      return [[cx+(a[0]-cx)*factor, cy+(a[1]-cy)*factor],
              [cx+(b[0]-cx)*factor, cy+(b[1]-cy)*factor]];
    }
    function widenV(a, b, factor) {
      const cx=(a.x+b.x)/2, cy=(a.y+b.y)/2;
      return [
        new THREE.Vector3(cx+(a.x-cx)*factor, cy+(a.y-cy)*factor, a.z),
        new THREE.Vector3(cx+(b.x-cx)*factor, cy+(b.y-cy)*factor, b.z),
      ];
    }
    const TW = 1.20;
    // ref UVs use 2D pixel widening; world positions use widened keypoints.
    const [rLSx, rRSx] = widen(refKps.left_shoulder, refKps.right_shoulder, TW);
    const [rLHx, rRHx] = widen(refKps.left_hip,      refKps.right_hip,      TW);
    const [lLSx, lRSx] = widenV(J.left_shoulder, J.right_shoulder, TW);
    const [lLHx, lRHx] = widenV(J.left_hip,      J.right_hip,      TW);
    const rLW = [(rLSx[0]+rLHx[0])/2, (rLSx[1]+rLHx[1])/2];
    const rRW = [(rRSx[0]+rRHx[0])/2, (rRSx[1]+rRHx[1])/2];
    const lLW = new THREE.Vector3((lLSx.x+lLHx.x)/2, (lLSx.y+lLHx.y)/2, (lLSx.z+lLHx.z)/2);
    const lRW = new THREE.Vector3((lRSx.x+lRHx.x)/2, (lRSx.y+lRHx.y)/2, (lRSx.z+lRHx.z)/2);

    _setQuadAttrs(T.torso_upper,
      [lLSx, lRSx, lRW,  lLW],
      [_kpToUv(rLSx, refW, refH), _kpToUv(rRSx, refW, refH),
       _kpToUv(rRW,  refW, refH), _kpToUv(rLW,  refW, refH)]);
    _setQuadAttrs(T.torso_lower,
      [lLW,  lRW,  lRHx, lLHx],
      [_kpToUv(rLW,  refW, refH), _kpToUv(rRW,  refW, refH),
       _kpToUv(rRHx, refW, refH), _kpToUv(rLHx, refW, refH)]);
    T.torso_upper.visible = true;
    T.torso_lower.visible = true;
  } else {
    T.torso_upper.visible = false;
    T.torso_lower.visible = false;
  }

  // Shoulder distance (pixel space, used as proxy for limb-width scale).
  const refSDpx  = Math.hypot(refKps.left_shoulder[0]-refKps.right_shoulder[0],
                              refKps.left_shoulder[1]-refKps.right_shoulder[1]);
  const liveSDw  = Math.hypot(J.left_shoulder.x-J.right_shoulder.x,
                              J.left_shoulder.y-J.right_shoulder.y);

  // ----- LIMBS ----------------------------------------------------------
  for (const name of Object.keys(LIMB_W)) {
    const mesh = T[name];
    const onForCategory =
      ((name.includes("arm") || name.includes("forearm")) ? filter.arms :
       (name.includes("thigh") || name.includes("shin")) ? filter.legs : true);
    if (!onForCategory) { mesh.visible = false; continue; }
    const [aN, bN] = LIMB_KP[name];
    if (!refKps[aN] || !refKps[bN]) { mesh.visible = false; continue; }
    if (!visOK(rawKps, aN) || !visOK(rawKps, bN)) { mesh.visible = false; continue; }
    const aRef = refKps[aN], bRef = refKps[bN];
    const aLive = J[aN],     bLive = J[bN];
    if (!aRef || !bRef || !aLive || !bLive) { mesh.visible = false; continue; }
    const halfPx    = refSDpx * LIMB_W[name];
    const halfWorld = liveSDw * LIMB_W[name];
    const posCorners = _limbSlabWorld(aLive, bLive, halfWorld);
    const uvCorners  = _limbSlabUv(aRef, bRef, halfPx, refW, refH);
    _setQuadAttrs(mesh, posCorners, uvCorners);
    mesh.visible = true;
  }

  return true;
}

function _placeCylBetween(cyl, fromV, toV) {
  // Position cylinder so it goes from fromV to toV.
  const dir = new THREE.Vector3().subVectors(toV, fromV);
  const len = dir.length();
  if (len < 1e-4) { cyl.visible = false; return; }
  cyl.visible = true;
  cyl.position.copy(fromV);
  cyl.scale.y = len;
  cyl.quaternion.setFromUnitVectors(
    new THREE.Vector3(0, 1, 0),
    dir.clone().normalize(),
  );
}

// MediaPipe gives normalized x in [0..1] (left-right of frame), y in [0..1]
// (top-down), and z roughly in image-width units (negative = closer to cam).
// Convert to world coords centered on origin with Y up.
function _kpToVec3(kp, srcW, srcH) {
  if (!kp) return null;
  // normalize to [-1, 1] horizontally, scaling vertically by aspect.
  const x = kp[0] / srcW * 2 - 1;
  const y = -(kp[1] / srcH * 2 - 1);
  const z = kp.length >= 4 ? -(kp[3] || 0) : 0;  // z if provided in 4th slot
  return new THREE.Vector3(x, y, z);
}

function update3DBodyFromPose(rawKps, srcW, srcH) {
  if (!state.three) return;
  const { parts, head, body } = state.three;
  // Ingest MediaPipe normalized landmarks (x,y in 0..1 of frame, z in image-width).
  // Build vec3s for the joints we use. We DAMPEN z to avoid extreme
  // foreshortening from MediaPipe's noisy depth -- z=0.7 keeps real
  // 3D rotation while staying stable.
  const Z_GAIN = 0.7;
  const J = {};
  for (const name of Object.keys(LANDMARKS)) {
    const kp = rawKps[name];
    if (!kp) continue;
    const x = kp[0] / srcW * 2 - 1;
    const y = -(kp[1] / srcH * 2 - 1);
    const zRaw = kp.length >= 4 ? kp[3] : 0;
    const z = -(zRaw / srcW * 2) * Z_GAIN;
    J[name] = new THREE.Vector3(x, y, z);
  }
  if (!J.left_shoulder || !J.right_shoulder || !J.left_hip || !J.right_hip) return;

  // Synthetic spine endpoints
  const neck = new THREE.Vector3().addVectors(J.left_shoulder, J.right_shoulder).multiplyScalar(0.5);
  const pelvis = new THREE.Vector3().addVectors(J.left_hip, J.right_hip).multiplyScalar(0.5);

  _placeCylBetween(parts.torso, pelvis, neck);
  if (J.left_shoulder && J.left_elbow)   _placeCylBetween(parts.l_upperArm, J.left_shoulder, J.left_elbow);
  if (J.left_elbow && J.left_wrist)      _placeCylBetween(parts.l_forearm,  J.left_elbow, J.left_wrist);
  if (J.right_shoulder && J.right_elbow) _placeCylBetween(parts.r_upperArm, J.right_shoulder, J.right_elbow);
  if (J.right_elbow && J.right_wrist)    _placeCylBetween(parts.r_forearm,  J.right_elbow, J.right_wrist);
  if (J.left_hip && J.left_knee)         _placeCylBetween(parts.l_thigh,    J.left_hip, J.left_knee);
  if (J.left_knee && J.left_ankle)       _placeCylBetween(parts.l_shin,     J.left_knee, J.left_ankle);
  if (J.right_hip && J.right_knee)       _placeCylBetween(parts.r_thigh,    J.right_hip, J.right_knee);
  if (J.right_knee && J.right_ankle)     _placeCylBetween(parts.r_shin,     J.right_knee, J.right_ankle);

  // Head: above the shoulder midpoint by ~0.12 world units (≈ neck length)
  if (J.nose) {
    head.position.copy(J.nose);
  } else {
    head.position.copy(neck).add(new THREE.Vector3(0, 0.12, 0));
  }
  head.visible = true;
}

// ---------- Phase 5: garment texture wrap shader -----------------------
// Custom ShaderMaterial that projects FASHN front+back textures onto the
// avatar mesh in world-space orthographic coords. World x,y ∈ [-1,1]
// (matching where the avatar lives) → UV [0,1]. Front-facing fragments
// (normal.z > 0) sample mapFront, back-facing sample mapBack, transitions
// blend by |normal.z|. Side views fall back to nearest of front/back.
// Fragments with no garment alpha keep the skin tone.
const GARMENT_VS = /* glsl */`
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;
const GARMENT_FS = /* glsl */`
uniform sampler2D mapFront;
uniform sampler2D mapBack;
uniform float hasFront;
uniform float hasBack;
uniform vec3 skinColor;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;

vec4 sampleSafe(sampler2D tex, vec2 uv, float enabled) {
  if (enabled < 0.5) return vec4(0.0);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return vec4(0.0);
  return texture2D(tex, uv);
}

void main() {
  vec2 uvFront = vec2(vWorldPos.x * 0.5 + 0.5, 1.0 - (vWorldPos.y * 0.5 + 0.5));
  // Back projection mirrors X (we look at the body from behind, so the
  // user's left side appears on the right of the back render).
  vec2 uvBack  = vec2(1.0 - (vWorldPos.x * 0.5 + 0.5), 1.0 - (vWorldPos.y * 0.5 + 0.5));

  vec4 colF = sampleSafe(mapFront, uvFront, hasFront);
  vec4 colB = sampleSafe(mapBack,  uvBack,  hasBack);

  // Surface-normal-driven blend.
  float frontW = clamp(vWorldNormal.z * 1.5, 0.0, 1.0);
  float backW  = clamp(-vWorldNormal.z * 1.5, 0.0, 1.0);
  vec4 garment = colF * frontW + colB * backW;
  // Where neither texture sampled (e.g., side-facing), garment.a is 0.

  vec3 color = mix(skinColor, garment.rgb, garment.a);
  gl_FragColor = vec4(color, 1.0);
}
`;

function _makeGarmentShaderMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: {
      mapFront:  { value: null },
      mapBack:   { value: null },
      hasFront:  { value: 0.0 },
      hasBack:   { value: 0.0 },
      skinColor: { value: new THREE.Color(0xc09e88) },
    },
    vertexShader:   GARMENT_VS,
    fragmentShader: GARMENT_FS,
  });
}

function _refreshAvatarTextures() {
  if (!state.three || !state.three.avatar) return;
  const mat = state.three.avatar.garmentMaterial;
  if (!mat) return;
  const front = state.references.front;
  const back  = state.references.back;
  if (front) {
    const t = _ensureThreeTexture("front");
    mat.uniforms.mapFront.value = t;
    mat.uniforms.hasFront.value = 1.0;
  } else {
    mat.uniforms.hasFront.value = 0.0;
  }
  if (back) {
    const t = _ensureThreeTexture("back");
    mat.uniforms.mapBack.value = t;
    mat.uniforms.hasBack.value = 1.0;
  } else {
    mat.uniforms.hasBack.value = 0.0;
  }
  mat.uniformsNeedUpdate = true;
}

// ---------- Phase 7: cloth physics (Verlet mass-spring) ----------------
// Loose garments need to drape and sway naturally. We attach a 11x13
// quad mesh of mass particles to the avatar's shoulder + neck bones,
// run Verlet integration with gravity + distance constraints each
// frame, and render the deformed grid with the same garment shader so
// the FASHN texture deforms with the cloth.
//
// Limitations (Phase 7 MVP, intentional):
//   * single cloth covering torso + sleeves area (top garments)
//   * no body collision — cloth can clip through avatar
//   * world-space texture projection (texture slides slightly when cloth
//     waves; switching to intrinsic UVs is a follow-up)

class ClothSimulator {
  constructor({ widthSegs, heightSegs, width, height, anchorY = 0 }) {
    this.widthSegs = widthSegs;
    this.heightSegs = heightSegs;
    this.particles = [];
    for (let y = 0; y <= heightSegs; y++) {
      for (let x = 0; x <= widthSegs; x++) {
        const u = x / widthSegs;
        const v = y / heightSegs;
        const px = (u - 0.5) * width;
        const py = anchorY - v * height;
        this.particles.push({
          pos:  new THREE.Vector3(px, py, 0),
          prev: new THREE.Vector3(px, py, 0),
          pinned: false,
          pinTarget: null,
        });
      }
    }

    // Distance constraints: structural (4-neighbor) + shear (diagonals)
    this.constraints = [];
    const idx = (x, y) => y * (widthSegs + 1) + x;
    for (let y = 0; y <= heightSegs; y++) {
      for (let x = 0; x <= widthSegs; x++) {
        if (x < widthSegs)  this._addCon(idx(x, y), idx(x + 1, y));
        if (y < heightSegs) this._addCon(idx(x, y), idx(x, y + 1));
        if (x < widthSegs && y < heightSegs) {
          this._addCon(idx(x, y),     idx(x + 1, y + 1));
          this._addCon(idx(x + 1, y), idx(x, y + 1));
        }
      }
    }

    // Three.js geometry
    this.geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(this.particles.length * 3);
    const uvs       = new Float32Array(this.particles.length * 2);
    const indices   = [];
    for (let y = 0; y <= heightSegs; y++) {
      for (let x = 0; x <= widthSegs; x++) {
        const i = idx(x, y);
        positions[i * 3]     = this.particles[i].pos.x;
        positions[i * 3 + 1] = this.particles[i].pos.y;
        positions[i * 3 + 2] = this.particles[i].pos.z;
        uvs[i * 2]     = x / widthSegs;
        uvs[i * 2 + 1] = 1 - y / heightSegs;
      }
    }
    for (let y = 0; y < heightSegs; y++) {
      for (let x = 0; x < widthSegs; x++) {
        const a = idx(x, y), b = idx(x + 1, y);
        const c = idx(x, y + 1), d = idx(x + 1, y + 1);
        indices.push(a, b, c, b, d, c);
      }
    }
    this.geometry.setIndex(indices);
    this.geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    this.geometry.setAttribute("uv",       new THREE.BufferAttribute(uvs, 2));
    this.geometry.computeVertexNormals();
  }

  _addCon(a, b) {
    const d = this.particles[a].pos.distanceTo(this.particles[b].pos);
    this.constraints.push({ a, b, rest: d });
  }

  pinAt(gx, gy, targetFn) {
    const i = gy * (this.widthSegs + 1) + gx;
    if (!this.particles[i]) return;
    this.particles[i].pinned = true;
    this.particles[i].pinTarget = targetFn;
  }

  step(dt = 1 / 60, gravity = -3.0, damping = 0.98, iters = 6) {
    const out = new THREE.Vector3();
    for (const p of this.particles) {
      if (p.pinned) {
        if (p.pinTarget) {
          p.pinTarget(out);
          p.pos.copy(out);
          p.prev.copy(out);
        }
        continue;
      }
      const vx = (p.pos.x - p.prev.x) * damping;
      const vy = (p.pos.y - p.prev.y) * damping;
      const vz = (p.pos.z - p.prev.z) * damping;
      const nx = p.pos.x + vx;
      const ny = p.pos.y + vy + gravity * dt * dt;
      const nz = p.pos.z + vz;
      p.prev.set(p.pos.x, p.pos.y, p.pos.z);
      p.pos.set(nx, ny, nz);
    }
    for (let it = 0; it < iters; it++) {
      for (const c of this.constraints) {
        const pa = this.particles[c.a], pb = this.particles[c.b];
        const dx = pb.pos.x - pa.pos.x;
        const dy = pb.pos.y - pa.pos.y;
        const dz = pb.pos.z - pa.pos.z;
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (d < 1e-6) continue;
        const corr = ((d - c.rest) / d) * 0.5;
        const cx = dx * corr, cy = dy * corr, cz = dz * corr;
        if (!pa.pinned) { pa.pos.x += cx; pa.pos.y += cy; pa.pos.z += cz; }
        if (!pb.pinned) { pb.pos.x -= cx; pb.pos.y -= cy; pb.pos.z -= cz; }
      }
    }
    const arr = this.geometry.attributes.position.array;
    for (let i = 0; i < this.particles.length; i++) {
      arr[i * 3]     = this.particles[i].pos.x;
      arr[i * 3 + 1] = this.particles[i].pos.y;
      arr[i * 3 + 2] = this.particles[i].pos.z;
    }
    this.geometry.attributes.position.needsUpdate = true;
    this.geometry.computeVertexNormals();
  }
}

function buildClothForAvatar() {
  if (!state.three || !state.three.avatar) return null;
  if (state.three.cloth) return state.three.cloth;
  const av = state.three.avatar;
  const bones = av.bones;
  if (!bones.mixamorigLeftArm || !bones.mixamorigRightArm) return null;

  // Size cloth from avatar's default proportions (avatar root will scale
  // it later via parent transform).
  const ls = bones.mixamorigLeftArm.getWorldPosition(new THREE.Vector3());
  const rs = bones.mixamorigRightArm.getWorldPosition(new THREE.Vector3());
  const lh = bones.mixamorigLeftUpLeg
    ? bones.mixamorigLeftUpLeg.getWorldPosition(new THREE.Vector3())
    : null;
  const shoulderW = ls.distanceTo(rs);
  const torsoH = lh ? Math.abs((ls.y + rs.y) / 2 - lh.y) : shoulderW * 1.6;

  const sim = new ClothSimulator({
    widthSegs: 11,
    heightSegs: 13,
    width: shoulderW * 1.4,
    height: torsoH * 1.4,
    anchorY: (ls.y + rs.y) / 2,
  });

  // Pin TOP ROW (y=0): split into left-shoulder cluster, neck cluster,
  // right-shoulder cluster. Pin targets are functions sampling live bone
  // world positions every frame -> cloth tracks the body.
  const W = sim.widthSegs;
  const tmp = new THREE.Vector3();
  for (let x = 0; x <= 3; x++) {
    sim.pinAt(x, 0, (out) => {
      bones.mixamorigLeftArm.getWorldPosition(out);
      const t = x / 3;
      out.x += (1 - t) * shoulderW * 0.18;
    });
  }
  for (let x = W - 3; x <= W; x++) {
    sim.pinAt(x, 0, (out) => {
      bones.mixamorigRightArm.getWorldPosition(out);
      const t = (x - (W - 3)) / 3;
      out.x -= t * shoulderW * 0.18;
    });
  }
  const neckBone = bones.mixamorigNeck || bones.mixamorigSpine2 || bones.mixamorigSpine;
  if (neckBone) {
    for (let x = 4; x <= W - 4; x++) {
      sim.pinAt(x, 0, (out) => {
        neckBone.getWorldPosition(out);
        out.y -= 0.02;
      });
    }
  }

  // Render with the same garment shader as the avatar (world-space
  // texture projection). Cloth is its OWN scene object, not a child of
  // avatar root, so its physics live in world coords (gravity stays
  // consistent regardless of avatar scaling).
  const mesh = new THREE.Mesh(sim.geometry, av.garmentMaterial);
  mesh.frustumCulled = false;
  state.three.scene.add(mesh);

  state.three.cloth = { sim, mesh };
  return state.three.cloth;
}

function updateCloth(dt) {
  if (!state.three || !state.three.cloth) return;
  if (!state.useCloth) {
    state.three.cloth.mesh.visible = false;
    return;
  }
  state.three.cloth.mesh.visible = true;
  state.three.cloth.sim.step(dt, -3.5, 0.97, 6);
}

// ---------- Phase 6: per-user body proportion fit ----------------------
// Measure live user dimensions in world coords, EMA-smooth them, then
// scale + position the avatar root to match. Without this, every user
// looks like the rigged Soldier (~1.8 world units tall) regardless of
// their real body, and garments visibly slide off shorter/taller bodies.

const _userBodyEMA = {
  shoulderWidth: 0, torsoLength: 0,
  armLength: 0, legLength: 0, height: 0,
  centerX: 0, centerY: 0,
  initialized: false,
};

function _kpVec(rawKps, name, srcW, srcH) {
  const k = rawKps[name];
  if (!k) return null;
  return new THREE.Vector2(
    k[0] / srcW * 2 - 1,
    -(k[1] / srcH * 2 - 1),
  );
}

function measureUserBody(rawKps, srcW, srcH) {
  const ls = _kpVec(rawKps, "left_shoulder",  srcW, srcH);
  const rs = _kpVec(rawKps, "right_shoulder", srcW, srcH);
  const lh = _kpVec(rawKps, "left_hip",       srcW, srcH);
  const rh = _kpVec(rawKps, "right_hip",      srcW, srcH);
  if (!ls || !rs || !lh || !rh) return null;

  const out = {
    shoulderWidth: ls.distanceTo(rs),
    torsoLength:   ls.clone().add(rs).multiplyScalar(0.5)
                     .distanceTo(lh.clone().add(rh).multiplyScalar(0.5)),
    centerX: (ls.x + rs.x + lh.x + rh.x) / 4,
    centerY: (ls.y + rs.y + lh.y + rh.y) / 4,
  };
  const le = _kpVec(rawKps, "left_elbow", srcW, srcH);
  const lw = _kpVec(rawKps, "left_wrist", srcW, srcH);
  if (le && lw) out.armLength = ls.distanceTo(le) + le.distanceTo(lw);
  const lk = _kpVec(rawKps, "left_knee",  srcW, srcH);
  const la = _kpVec(rawKps, "left_ankle", srcW, srcH);
  if (lk && la) out.legLength = lh.distanceTo(lk) + lk.distanceTo(la);
  const nose = _kpVec(rawKps, "nose", srcW, srcH);
  if (nose && la) out.height = Math.abs(nose.y - la.y);
  else if (nose && lk) out.height = Math.abs(nose.y - lk.y) * 1.4;  // heuristic
  return out;
}

function updateUserBody(rawKps, srcW, srcH, alpha = 0.18) {
  const m = measureUserBody(rawKps, srcW, srcH);
  if (!m) return;
  if (!_userBodyEMA.initialized) {
    Object.assign(_userBodyEMA, m, { initialized: true });
    return;
  }
  for (const k of Object.keys(m)) {
    if (m[k] == null) continue;
    _userBodyEMA[k] = alpha * m[k] + (1 - alpha) * (_userBodyEMA[k] || m[k]);
  }
}

function measureAvatarDefaults(bones) {
  // Avatar is in rest pose at this point; compute reference distances.
  const v = (n) => {
    const b = bones[n];
    return b ? b.getWorldPosition(new THREE.Vector3()) : null;
  };
  const lArm = v("mixamorigLeftArm");
  const rArm = v("mixamorigRightArm");
  const lUpLeg = v("mixamorigLeftUpLeg");
  const rUpLeg = v("mixamorigRightUpLeg");
  if (!lArm || !rArm || !lUpLeg || !rUpLeg) return null;

  const shoulderWidth = lArm.distanceTo(rArm);
  const shoulderMid = lArm.clone().add(rArm).multiplyScalar(0.5);
  const hipMid      = lUpLeg.clone().add(rUpLeg).multiplyScalar(0.5);
  const torsoLength = shoulderMid.distanceTo(hipMid);

  const lFore  = v("mixamorigLeftForeArm");
  const lHand  = v("mixamorigLeftHand");
  const armLength = (lFore && lHand)
    ? lArm.distanceTo(lFore) + lFore.distanceTo(lHand) : torsoLength;
  const lLeg  = v("mixamorigLeftLeg");
  const lFoot = v("mixamorigLeftFoot");
  const legLength = (lLeg && lFoot)
    ? lUpLeg.distanceTo(lLeg) + lLeg.distanceTo(lFoot) : torsoLength;

  const head  = v("mixamorigHead") || v("mixamorigNeck");
  const height = (head && lFoot)
    ? Math.abs(head.y - lFoot.y)
    : torsoLength + legLength + 0.2;

  return { shoulderWidth, torsoLength, armLength, legLength, height };
}

function fitAvatarToUser() {
  if (!state.three || !state.three.avatar) return;
  const av = state.three.avatar;
  if (!av.defaultDims) return;
  if (!_userBodyEMA.initialized) return;

  const u = _userBodyEMA;
  const d = av.defaultDims;

  // Use TORSO LENGTH as the primary scaling baseline -- it's the most
  // stable measurement (legs/arms move, shoulders narrow when turning,
  // but torso length stays fairly constant across typical poses).
  const targetWorldTorso = u.torsoLength;
  const baselineWorldTorso = d.torsoLength;
  if (baselineWorldTorso < 1e-4) return;
  const heightScale = THREE.MathUtils.clamp(
    targetWorldTorso / baselineWorldTorso,
    0.4, 2.5,
  );

  // Slight horizontal scale to match shoulder width / torso ratio of user.
  // If user has wider shoulders relative to torso than the rig, stretch x.
  const userRatio = (u.shoulderWidth || 0.001) / (u.torsoLength || 0.001);
  const rigRatio  = (d.shoulderWidth  || 0.001) / (d.torsoLength  || 0.001);
  const widthScaleExtra = THREE.MathUtils.clamp(userRatio / rigRatio, 0.7, 1.4);

  av.root.scale.set(
    heightScale * widthScaleExtra,
    heightScale,
    heightScale,
  );
  av.root.position.set(u.centerX, u.centerY + 0.05, 0);
}
// We load the Three.js example "Soldier" model -- a rigged Mixamo
// humanoid that comes from threejs.org's CDN with proper CORS. The
// skeleton uses the standard Mixamo naming (mixamorig*Hips,
// mixamorig*LeftArm, ...). MediaPipe Pose drives the bones via simple
// look-at IK: each bone's quaternion rotates so that its child sits at
// the corresponding MediaPipe target position.
const AVATAR_URL = "https://threejs.org/examples/models/gltf/Soldier.glb";

// Mapping from semantic joint -> Mixamo bone name. We pick the bone whose
// CHILD endpoint should sit at the MediaPipe joint; for example, the
// "left upper arm" bone aims at the left elbow.
const BONE_TARGETS = [
  // [parent bone, target keypoint]
  ["mixamorigSpine",        "shoulder_mid"],     // synthetic
  ["mixamorigLeftArm",      "left_elbow"],
  ["mixamorigLeftForeArm",  "left_wrist"],
  ["mixamorigRightArm",     "right_elbow"],
  ["mixamorigRightForeArm", "right_wrist"],
  ["mixamorigLeftUpLeg",    "left_knee"],
  ["mixamorigLeftLeg",      "left_ankle"],
  ["mixamorigRightUpLeg",   "right_knee"],
  ["mixamorigRightLeg",     "right_ankle"],
  ["mixamorigNeck",         "nose"],
];

async function loadAvatar() {
  if (!state.three) return null;
  if (state.three.avatar) return state.three.avatar;
  setBanner("Loading 3D avatar…", true);
  try {
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync(AVATAR_URL);
    const root = gltf.scene;

    // Re-position so the body sits centered in our world coords.
    // Soldier is ~1.8 units tall by default; we want body to fill y=±0.95.
    const box = new THREE.Box3().setFromObject(root);
    const size = new THREE.Vector3(); box.getSize(size);
    const scale = 1.9 / size.y;
    root.scale.setScalar(scale);
    box.setFromObject(root);
    box.getCenter(size);
    root.position.x -= size.x;
    root.position.y -= size.y;
    root.position.z -= size.z;

    // Find bones by name
    const bones = {};
    root.traverse((obj) => { if (obj.isBone) bones[obj.name] = obj; });

    // Phase 5: replace mesh materials with our custom garment shader.
    // World-space orthographic UV projection samples the FASHN front/back
    // textures; surfaces with no garment alpha fall back to skin color.
    const garmentMaterial = _makeGarmentShaderMaterial();
    root.traverse((obj) => {
      if (obj.isMesh) {
        obj.material = garmentMaterial;
        obj.castShadow = false;
        obj.receiveShadow = false;
      }
    });

    state.three.scene.add(root);
    // IMPORTANT: measure default proportions BEFORE the per-frame fit
    // starts mutating root.scale. World matrices need to be fresh.
    root.updateWorldMatrix(true, true);
    const defaultDims = measureAvatarDefaults(bones);
    state.three.avatar = { root, bones, garmentMaterial, defaultDims };
    _refreshAvatarTextures();
    setBanner("", false);
    // Phase 7: build cloth simulator now that bones are available.
    if (state.useCloth) buildClothForAvatar();
    return state.three.avatar;
  } catch (e) {
    console.error("[mirror] avatar load failed:", e);
    setBanner("Avatar load failed: " + e.message, true);
    return null;
  }
}

function _kpToWorld(kp, srcW, srcH, zGain = 0.7) {
  if (!kp) return null;
  const zRaw = kp.length >= 4 ? kp[3] : 0;
  return new THREE.Vector3(
    kp[0] / srcW * 2 - 1,
    -(kp[1] / srcH * 2 - 1),
    -(zRaw / srcW * 2) * zGain,
  );
}

function _aimBoneAt(bone, targetWorld) {
  if (!bone || !targetWorld) return;
  if (!bone.parent) return;
  bone.parent.updateWorldMatrix(true, false);
  const bonePos = new THREE.Vector3();
  bone.getWorldPosition(bonePos);
  const dirWorld = targetWorld.clone().sub(bonePos);
  if (dirWorld.lengthSq() < 1e-6) return;
  dirWorld.normalize();
  // Convert direction into bone's PARENT local space.
  const parentMatInv = new THREE.Matrix4().copy(bone.parent.matrixWorld).invert();
  const dirLocal = dirWorld.clone().transformDirection(parentMatInv);
  // Mixamo bones extend along +Y in their local frame.
  const fwd = new THREE.Vector3(0, 1, 0);
  bone.quaternion.setFromUnitVectors(fwd, dirLocal);
  bone.updateMatrixWorld(true);
}

function updateAvatarFromPose(rawKps, srcW, srcH) {
  if (!state.three || !state.three.avatar) return false;
  const av = state.three.avatar;
  const bones = av.bones;

  // Build world-space keypoints
  const kp = (n) => _kpToWorld(rawKps[n], srcW, srcH);
  const ls = kp("left_shoulder"), rs = kp("right_shoulder");
  const lh = kp("left_hip"),      rh = kp("right_hip");
  if (!ls || !rs || !lh || !rh) return false;
  const shoulderMid = ls.clone().add(rs).multiplyScalar(0.5);
  const hipMid      = lh.clone().add(rh).multiplyScalar(0.5);

  // NOTE: Avatar root position + scale is owned by fitAvatarToUser() now
  // (Phase 6). Here we only set bone ROTATIONS via IK; the rig's hip bone
  // stays at its rest-pose position relative to root.

  // Spine aims at neck/shoulder midpoint.
  if (bones.mixamorigSpine)   _aimBoneAt(bones.mixamorigSpine, shoulderMid);
  // Arms
  _aimBoneAt(bones.mixamorigLeftArm,      kp("left_elbow"));
  _aimBoneAt(bones.mixamorigLeftForeArm,  kp("left_wrist"));
  _aimBoneAt(bones.mixamorigRightArm,     kp("right_elbow"));
  _aimBoneAt(bones.mixamorigRightForeArm, kp("right_wrist"));
  // Legs
  _aimBoneAt(bones.mixamorigLeftUpLeg,    kp("left_knee"));
  _aimBoneAt(bones.mixamorigLeftLeg,      kp("left_ankle"));
  _aimBoneAt(bones.mixamorigRightUpLeg,   kp("right_knee"));
  _aimBoneAt(bones.mixamorigRightLeg,     kp("right_ankle"));
  // Neck/head
  _aimBoneAt(bones.mixamorigNeck, kp("nose"));

  return true;
}

function setAvatarVisibility(visible) {
  if (state.three && state.three.avatar) {
    state.three.avatar.root.visible = !!visible;
  }
}

function render3D(srcW, srcH) {
  if (!state.three) return;
  const { renderer, scene, camera } = state.three;
  // We render into the WebGL drawing buffer at the SAME pixel size as the
  // visible 2D outputCanvas; CSS size of the webglCanvas itself is 1px
  // (it's offscreen). Composite happens in the 2D pass below.
  const tw = canvas.width, th = canvas.height;
  const cv = $("webglCanvas");
  if (cv.width !== tw || cv.height !== th) {
    cv.width = tw; cv.height = th;
    renderer.setSize(tw, th, false);
  }
  camera.aspect = (srcW && srcH) ? srcW / srcH : (tw / th || 1);
  camera.updateProjectionMatrix();
  renderer.render(scene, camera);
}

// Build a perpendicular quad along an A->B axis. Returns 4 corners.
function limbQuad(a, b, width) {
  const vx = b[0]-a[0], vy = b[1]-a[1];
  const len = Math.hypot(vx, vy);
  if (len < 1) return null;
  const px = -vy / len * width, py = vx / len * width;
  return [
    [a[0]+px, a[1]+py],   // 0: near-A,  +perp
    [a[0]-px, a[1]-py],   // 1: near-A,  -perp
    [b[0]-px, b[1]-py],   // 2: near-B,  -perp
    [b[0]+px, b[1]+py],   // 3: near-B,  +perp
  ];
}

function drawWarpedQuad(ctx2, image, srcQ, dstQ) {
  drawWarpedTriangle(ctx2, image, [srcQ[0],srcQ[1],srcQ[2]], [dstQ[0],dstQ[1],dstQ[2]]);
  drawWarpedTriangle(ctx2, image, [srcQ[0],srcQ[2],srcQ[3]], [dstQ[0],dstQ[2],dstQ[3]]);
}

function shoulderDist(kps) {
  const a = kps.left_shoulder, b = kps.right_shoulder;
  if (!a || !b) return 0;
  return Math.hypot(a[0]-b[0], a[1]-b[1]);
}

// Body parts -- each definition produces a quad in source (texture) space
// and a quad in destination (canvas) space.
//   key1, key2 -> limb axis endpoints
//   widthFactor -> width of the limb perpendicular slab, in units of shoulder distance
// Slightly oversized: silhouette clip below removes anything outside the
// real body, so over-covering helps the texture *fill* the user's actual
// arm/leg width instead of falling short.
const LIMB_PARTS = [
  { name: "l_upper_arm", a: "left_shoulder",  b: "left_elbow",  w: 0.28 },
  { name: "l_forearm",   a: "left_elbow",     b: "left_wrist",  w: 0.22 },
  { name: "r_upper_arm", a: "right_shoulder", b: "right_elbow", w: 0.28 },
  { name: "r_forearm",   a: "right_elbow",    b: "right_wrist", w: 0.22 },
  { name: "l_thigh",     a: "left_hip",       b: "left_knee",   w: 0.30 },
  { name: "l_shin",      a: "left_knee",      b: "left_ankle",  w: 0.22 },
  { name: "r_thigh",     a: "right_hip",      b: "right_knee",  w: 0.30 },
  { name: "r_shin",      a: "right_knee",     b: "right_ankle", w: 0.22 },
];

const VIS_THRESHOLD = 0.3;
function visOK(kps, name) {
  const p = kps[name];
  return p && (p.length < 3 || p[2] >= VIS_THRESHOLD);
}

function renderTryOn(liveKps, srcW, srcH) {
  const cw = canvas.width, ch = canvas.height;
  const ar = srcW / srcH;
  const car = cw / ch;
  let dw, dh, dx, dy;
  if (ar > car) { dw = cw; dh = cw / ar; dx = 0; dy = (ch - dh) / 2; }
  else          { dh = ch; dw = ch * ar; dy = 0; dx = (cw - dw) / 2; }

  // 1. video background (NOT mirrored -- so texture text reads correctly).
  ctx.save();
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, cw, ch);
  ctx.drawImage(video, dx, dy, dw, dh);
  ctx.restore();

  if (state.showRaw) return;
  const ref = pickOrientationTexture(state.stableOrientation);
  if (!ref) return;

  const sxRatio = dw / srcW, syRatio = dh / srcH;
  const toCanvas = (p) => [dx + p[0] * sxRatio, dy + p[1] * syRatio];

  // We paint the warped texture into an OFFSCREEN canvas first, then clip
  // it by the live body silhouette before compositing onto the main view.
  // This stops the texture bleeding into background or onto the head/hands.
  if (_texCanvas.width !== cw || _texCanvas.height !== ch) {
    _texCanvas.width = cw; _texCanvas.height = ch;
  }
  const tctx = _texCanvas.getContext("2d");
  tctx.save();
  tctx.setTransform(1, 0, 0, 1, 0, 0);
  tctx.clearRect(0, 0, cw, ch);
  tctx.restore();
  const r = ref.refKps;                    // ref keypoints in TEXTURE pixel space
  const l = {};                            // live keypoints, mapped into CANVAS space
  for (const k of Object.keys(LANDMARKS)) {
    if (liveKps[k]) {
      const c = toCanvas(liveKps[k]);
      l[k] = [c[0], c[1], liveKps[k][2] != null ? liveKps[k][2] : 1.0];
    }
  }
  if (!r.left_shoulder || !r.right_shoulder || !r.left_hip || !r.right_hip) return;
  if (!l.left_shoulder || !l.right_shoulder || !l.left_hip || !l.right_hip) return;

  const refSD = shoulderDist(r);
  const liveSD = shoulderDist(l);
  if (refSD < 1 || liveSD < 1) return;

  const filter = REGION_FILTER[state.garmentCategory] || REGION_FILTER.tops;

  // ----- 2. Torso (4-corner quad), oversized horiz + extended up & down -
  // The MediaPipe shoulder keypoints sit BELOW the actual collar/shirt
  // line, so without an upward extension we always leave a strip of
  // un-textured live shirt at the very top. Same idea for hems.
  function widen(a, b, factor) {
    const cx = (a[0] + b[0]) / 2, cy = (a[1] + b[1]) / 2;
    return [
      [cx + (a[0] - cx) * factor, cy + (a[1] - cy) * factor],
      [cx + (b[0] - cx) * factor, cy + (b[1] - cy) * factor],
    ];
  }
  // Extend a vertical pair: returns NEW endpoints pushed away from each
  // other along the torso axis. extendFactor=1.15 moves both endpoints
  // outward by 7.5% of the torso length each.
  function extendVertical(top, bot, upFactor, downFactor) {
    const dx = bot[0] - top[0], dy = bot[1] - top[1];
    return [
      [top[0] - dx * (upFactor - 1), top[1] - dy * (upFactor - 1)],
      [bot[0] + dx * (downFactor - 1), bot[1] + dy * (downFactor - 1)],
    ];
  }
  if (filter.torso) {
    const TORSO_W = 1.20, TORSO_UP = 1.18, TORSO_DOWN = 1.08;
    const [sLSx, sRSx] = widen(r.left_shoulder, r.right_shoulder, TORSO_W);
    const [sLHx, sRHx] = widen(r.left_hip,      r.right_hip,      TORSO_W);
    const [dLSx, dRSx] = widen(l.left_shoulder, l.right_shoulder, TORSO_W);
    const [dLHx, dRHx] = widen(l.left_hip,      l.right_hip,      TORSO_W);
    // Waist midpoints -- a 50/50 split between widened shoulder and hip
    // points. Splitting the torso into UPPER + LOWER quads lets the user
    // bend at the waist without the whole shirt deforming as a slab.
    function mid(a, b) { return [(a[0]+b[0])/2, (a[1]+b[1])/2]; }
    const sLW = mid(sLSx, sLHx), sRW = mid(sRSx, sRHx);
    const dLW = mid(dLSx, dLHx), dRW = mid(dRSx, dRHx);

    // Apply vertical extension only to the EDGES (above shoulders / below
    // hips) so the waist seam stays inside the body.
    function extendUp(top, bot, factor) {
      const dx = bot[0]-top[0], dy = bot[1]-top[1];
      return [top[0] - dx*(factor-1), top[1] - dy*(factor-1)];
    }
    function extendDown(top, bot, factor) {
      const dx = bot[0]-top[0], dy = bot[1]-top[1];
      return [bot[0] + dx*(factor-1), bot[1] + dy*(factor-1)];
    }
    const sLSv = extendUp(sLSx, sLHx, TORSO_UP);
    const sRSv = extendUp(sRSx, sRHx, TORSO_UP);
    const dLSv = extendUp(dLSx, dLHx, TORSO_UP);
    const dRSv = extendUp(dRSx, dRHx, TORSO_UP);
    const sLHv = extendDown(sLSx, sLHx, TORSO_DOWN);
    const sRHv = extendDown(sRSx, sRHx, TORSO_DOWN);
    const dLHv = extendDown(dLSx, dLHx, TORSO_DOWN);
    const dRHv = extendDown(dRSx, dRHx, TORSO_DOWN);

    // Upper torso: extended-shoulder to waist
    drawWarpedQuad(tctx, ref.texture,
      [sLSv, sRSv, sRW,  sLW],
      [dLSv, dRSv, dRW,  dLW]);
    // Lower torso: waist to extended-hip
    drawWarpedQuad(tctx, ref.texture,
      [sLW,  sRW,  sRHv, sLHv],
      [dLW,  dRW,  dRHv, dLHv]);
  }

  // ----- 3. Limbs (filtered by garment category) ------------------------
  for (const part of LIMB_PARTS) {
    if (!isLimbInCategory(part.name, state.garmentCategory)) continue;
    if (!visOK(r, part.a) || !visOK(r, part.b)) continue;
    if (!visOK(l, part.a) || !visOK(l, part.b)) continue;
    const srcQ = limbQuad(r[part.a], r[part.b], refSD * part.w);
    const dstQ = limbQuad(l[part.a], l[part.b], liveSD * part.w);
    if (!srcQ || !dstQ) continue;
    drawWarpedQuad(tctx, ref.texture, srcQ, dstQ);
  }

  // ----- 4. Clip the warped texture to the LIVE body silhouette ---------
  // Anything outside the real person is removed (no bleed into background).
  let silhouetteApplied = false;
  if (state.segmenter) {
    try {
      const segRes = state.segmenter.segmentForVideo(video, performance.now());
      const masks = segRes && segRes.confidenceMasks;
      const m = masks && masks[0];
      if (m) {
        const sm = silhouetteToCanvas(m);
        if (sm) {
          tctx.save();
          tctx.globalCompositeOperation = "destination-in";
          tctx.drawImage(sm, dx, dy, dw, dh);
          tctx.restore();
          silhouetteApplied = true;
        }
      }
      if (segRes && typeof segRes.close === "function") segRes.close();
    } catch (e) { /* keep going without mask */ }
  }

  // ----- 5. Composite onto the main canvas ------------------------------
  ctx.drawImage(_texCanvas, 0, 0);

  if (state.showSkeleton) drawSkeleton(ctx, l, "#5cc8ff");
}

let lastFpsTick = performance.now();
let frameCount = 0;
let poseCount = 0;

function loop() {
  requestAnimationFrame(loop);
  if (!video.videoWidth) return;

  // Resize canvas to match video aspect (helps composite quality)
  const targetW = 640;
  const targetH = Math.round(targetW * video.videoHeight / video.videoWidth);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW; canvas.height = targetH;
  }

  // Phase Y: live diffusion fast-path -- skip the local 3D/2D pipeline
  // entirely. We just stream webcam frames to the SDXL backend at the
  // target FPS and draw whatever it sends back onto the output canvas.
  if (state.liveDiffusion) {
    const wsOpen = !!(state.ws && state.ws.readyState === 1);
    // Always draw the live video to the canvas as a base layer. When a
    // result frame arrives from the backend, drawLiveResult() overwrites
    // it; until then the user at least sees themselves rather than a
    // black canvas.
    if (video.videoWidth) {
      const cw = canvas.width, ch = canvas.height;
      const ar = video.videoWidth / video.videoHeight;
      const car = cw / ch;
      let dw, dh, dx, dy;
      if (ar > car) { dw = cw; dh = cw / ar; dx = 0; dy = (ch - dh) / 2; }
      else          { dh = ch; dw = ch * ar; dy = 0; dx = (cw - dw) / 2; }
      // Only draw the live preview when we DON'T yet have a result; once
      // a result arrives, drawLiveResult takes over the whole canvas.
      if (!state.liveResultImg || !state.liveResultImg.complete || state.liveFramesOut === 0) {
        ctx.fillStyle = "#000"; ctx.fillRect(0, 0, cw, ch);
        ctx.drawImage(video, dx, dy, dw, dh);
      }
    }

    if (wsOpen) {
      const targetFps = 5;
      const now = performance.now();
      if (now - state.lastLiveFrameSent > 1000 / targetFps) {
        captureLiveFrame();
        state.lastLiveFrameSent = now;
      }
      frameCount++;
    }

    const now2 = performance.now();
    if (now2 - lastFpsTick > 1000) {
      $("fpsLabel").textContent = state.liveFramesOut;
      $("poseFpsLabel").textContent = state.liveFramesIn;
      const stateLabel = wsOpen
        ? (state.liveFramesOut > 0 ? "live · streaming" : "live · warming up")
        : "WS " + state.wsState;
      $("liveDiffusionStatus").textContent =
        `${stateLabel} · in ${state.liveFramesIn}/s · out ${state.liveFramesOut}/s · lat ${state.liveLatencyMs|0} ms`
        + (state.activeGarmentPath ? "" : " · pick a garment");
      state.liveFramesIn = 0; state.liveFramesOut = 0;
      frameCount = 0; poseCount = 0;
      lastFpsTick = now2;
    }
    return;
  }

  const sample = detectPose();
  if (sample) {
    state.livePose = sample;
    poseCount++;

    // Orientation classification + stability tracking
    const o = detectOrientation(sample.kps);
    if (o && o !== state.currentOrientation) {
      state.currentOrientation = o;
      state.orientationStableSince = performance.now();
    }
    if (state.currentOrientation === o &&
        performance.now() - state.orientationStableSince > 400 &&
        state.stableOrientation !== o) {
      // Promote to "stable" after 400ms of agreement -> drives texture switch
      state.stableOrientation = o;
      $("orientationLabel").textContent = "facing: " + o.replace("_"," ");
      renderOrientationBadges();
      refreshTextureDebug();
    }
    if (state.activeGarmentPath) maybeAutoRender(state.stableOrientation);

    // Person-change detection: invalidate personal references when the
    // body in front of the camera no longer matches the one we rendered for.
    const activeRef = state.references[state.stableOrientation];
    if (activeRef && activeRef.source === "personal" && activeRef.fingerprint) {
      const fp = bodyFingerprint(sample.kps);
      if (fp && fingerprintsDiffer(fp, activeRef.fingerprint)) {
        if (!state.personChangeSince) state.personChangeSince = performance.now();
        if (performance.now() - state.personChangeSince > 2000 && !state.pendingOrientation) {
          console.log("[mirror] person change detected; invalidating personal references");
          state.references = {};
          state.personChangeSince = 0;
          renderOrientationBadges();
          if (state.activeGarmentPath && state.autoRender) {
            renderReferenceForGarment(state.activeGarmentPath, state.stableOrientation);
          }
        }
      } else {
        state.personChangeSince = 0;
      }
    } else {
      state.personChangeSince = 0;
    }

    if (state.use3D) {
      // 3D mode: video on outputCanvas, 3D body on webglCanvas overlay.
      const cw = canvas.width, ch = canvas.height;
      const ar = sample.w / sample.h, car = cw / ch;
      let dw, dh, dx, dy;
      if (ar > car) { dw = cw; dh = cw / ar; dx = 0; dy = (ch - dh) / 2; }
      else          { dh = ch; dw = ch * ar; dy = 0; dx = (cw - dw) / 2; }
      ctx.save();
      ctx.fillStyle = "#000"; ctx.fillRect(0, 0, cw, ch);
      ctx.drawImage(video, dx, dy, dw, dh);
      ctx.restore();

      // Phase 4-6: rigged avatar pipeline.
      //   - Avatar is the volumetric body with proper z-ordering.
      //   - Old flat-plane / cylinder paths are hidden when avatar is active.
      //   - Phase 5: FASHN texture projected on avatar via custom shader.
      //   - Phase 6: per-user body fit -- avatar scaled+positioned each
      //              frame to match the live person's actual dimensions.
      const t = state.three;
      let avatarActive = false;
      if (state.useAvatar && t && t.avatar) {
        updateUserBody(sample.kps, sample.w, sample.h);
        fitAvatarToUser();
        avatarActive = updateAvatarFromPose(sample.kps, sample.w, sample.h);
        // Phase 7: step cloth physics. Pin targets sample bone world
        // positions which were just updated by IK above.
        updateCloth(1 / 60);
      }
      if (t) {
        // Hide flat planes + cylinders whenever the avatar is the renderer.
        const showLegacy = !avatarActive;
        for (const k of Object.keys(t.parts)) t.parts[k].visible = showLegacy && !state.references[state.stableOrientation];
        t.head.visible = showLegacy && !state.references[state.stableOrientation];
        for (const k of Object.keys(t.textured)) t.textured[k].visible = showLegacy && !!state.references[state.stableOrientation];
        if (avatarActive) {
          setAvatarVisibility(true);
        } else {
          setAvatarVisibility(false);
          // Fall back to old paths so something is visible while the avatar loads.
          const texturedActive = update3DTexturedFromPose(sample.kps, sample.w, sample.h);
          if (!texturedActive) update3DBodyFromPose(sample.kps, sample.w, sample.h);
        }
      } else {
        update3DBodyFromPose(sample.kps, sample.w, sample.h);
      }
      render3D(sample.w, sample.h);

      // Phase 3.5: composite the WebGL frame onto outputCanvas, clipped
      // to the live body silhouette. Keeps the 3D try-on inside the
      // user's actual outline instead of bleeding into background.
      if (_texCanvas.width !== cw || _texCanvas.height !== ch) {
        _texCanvas.width = cw; _texCanvas.height = ch;
      }
      const tctx2 = _texCanvas.getContext("2d");
      tctx2.save();
      tctx2.setTransform(1, 0, 0, 1, 0, 0);
      tctx2.clearRect(0, 0, cw, ch);
      tctx2.drawImage($("webglCanvas"), 0, 0, cw, ch);
      if (state.segmenter) {
        try {
          const segRes2 = state.segmenter.segmentForVideo(video, performance.now());
          const m2 = segRes2 && segRes2.confidenceMasks && segRes2.confidenceMasks[0];
          if (m2) {
            const sm2 = silhouetteToCanvas(m2);
            if (sm2) {
              tctx2.globalCompositeOperation = "destination-in";
              tctx2.drawImage(sm2, dx, dy, dw, dh);
              tctx2.globalCompositeOperation = "source-over";
            }
          }
          if (segRes2 && typeof segRes2.close === "function") segRes2.close();
        } catch (e) { /* fall through, no clip */ }
      }
      tctx2.restore();
      ctx.drawImage(_texCanvas, 0, 0);
      if (state.showSkeleton) {
        // still draw 2D skeleton for debug
        const sxRatio = dw / sample.w, syRatio = dh / sample.h;
        const toCanvas = (p) => [dx + p[0] * sxRatio, dy + p[1] * syRatio];
        const sk = {};
        for (const k of Object.keys(LANDMARKS)) if (sample.kps[k]) sk[k] = toCanvas(sample.kps[k]);
        drawSkeleton(ctx, sk, "#5cc8ff");
      }
    } else {
      renderTryOn(sample.kps, sample.w, sample.h);
    }
  } else {
    // No pose: just show video (un-mirrored, same as the try-on path).
    ctx.save();
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    const ar = video.videoWidth / video.videoHeight, car = canvas.width / canvas.height;
    let dw, dh, dx, dy;
    if (ar > car) { dw = canvas.width; dh = canvas.width / ar; dx = 0; dy = (canvas.height - dh) / 2; }
    else          { dh = canvas.height; dw = canvas.height * ar; dy = 0; dx = (canvas.width - dw) / 2; }
    ctx.drawImage(video, dx, dy, dw, dh);
    ctx.restore();
  }
  frameCount++;

  const now = performance.now();
  if (now - lastFpsTick > 1000) {
    state.fps = frameCount; state.poseFps = poseCount;
    $("fpsLabel").textContent = state.fps;
    $("poseFpsLabel").textContent = state.poseFps;
    frameCount = 0; poseCount = 0;
    lastFpsTick = now;
  }
}

// ---------- ui wiring --------------------------------------------------
function _flushFrontUpload() {
  if (_pendingFrontTimer) { clearTimeout(_pendingFrontTimer); _pendingFrontTimer = null; }
  if (_pendingFront) {
    const f = _pendingFront;
    _pendingFront = null;
    uploadGarment(f, null).then(() => {
      $("uploadHint").textContent = "pick front (required) — back optional, used only for back-view render";
    });
  }
}
$("garmentUpload").addEventListener("change", e => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f) return;
  _pendingFront = f;
  $("uploadHint").textContent = "front picked — choose back within 8s, or it uploads alone";
  if (_pendingFrontTimer) clearTimeout(_pendingFrontTimer);
  _pendingFrontTimer = setTimeout(() => {
    $("uploadHint").textContent = "uploading front only…";
    _flushFrontUpload();
  }, 8000);
});
$("garmentBackUpload").addEventListener("change", e => {
  const back = e.target.files[0];
  e.target.value = "";
  if (!back) return;
  if (_pendingFrontTimer) { clearTimeout(_pendingFrontTimer); _pendingFrontTimer = null; }
  if (!_pendingFront) {
    alert("Pick a front image first.");
    return;
  }
  const front = _pendingFront;
  _pendingFront = null;
  $("uploadHint").textContent = "uploading front + back…";
  uploadGarment(front, back).then(() => {
    $("uploadHint").textContent = "pick front (required) — back optional, used only for back-view render";
  });
});
$("refreshGarments").addEventListener("click", loadGarments);
$("videoUpload").addEventListener("change", e => {
  const f = e.target.files[0];
  if (f) useVideoFile(f);
  e.target.value = "";
});
$("useCamera").addEventListener("click", () => startCamera());
$("rerunReference").addEventListener("click", () => {
  if (state.activeGarmentPath) {
    renderReferenceForGarment(state.activeGarmentPath, state.stableOrientation || "front");
  }
});
$("autoRender").addEventListener("change", e => state.autoRender = e.target.checked);

// Debug panel wiring
$("debugToggle").addEventListener("click", () => {
  const panel = $("debugPanel");
  const open = panel.style.display === "none";
  panel.style.display = open ? "block" : "none";
  $("debugToggle").style.display = open ? "none" : "block";
  if (open) { startDebugPoll(); renderDebug(); }
});
$("debugClose").addEventListener("click", () => {
  $("debugPanel").style.display = "none";
  $("debugToggle").style.display = "block";
});
$("debugRefresh").addEventListener("click", () => {
  fetch("/api/mirror/health").then(r => r.json()).then(d => {
    window._lastHealth = d; renderDebug();
  });
});

// Hook into WS lifecycle to record events
window.addEventListener("error", (ev) => {
  pushDebugEvent("JS ERROR", `${ev.message} @ ${ev.filename}:${ev.lineno}`);
});
window.addEventListener("unhandledrejection", (ev) => {
  pushDebugEvent("JS REJECT", String(ev.reason));
});
$("bakeButton").addEventListener("click", () => startBake());
$("garmentCategory").addEventListener("change", e => {
  state.garmentCategory = e.target.value;
  // Force a re-render with the new category if a garment is already active.
  if (state.activeGarmentPath && state.references.front) {
    // No re-render needed; just apply filter on next frame. But user can
    // hit "Re-render this view" if FASHN render needs different category.
  }
});
$("showTexture").addEventListener("change", e => {
  const dbg = $("texDebug");
  dbg.style.display = e.target.checked ? "block" : "none";
  refreshTextureDebug();
});

function refreshTextureDebug() {
  if (!$("showTexture").checked) return;
  const ref = state.references[state.stableOrientation] || state.references["front"];
  if (!ref) return;
  $("texDebugImg").src = ref.texture.src;
}
$("showSkeleton").addEventListener("change", e => state.showSkeleton = e.target.checked);
$("showRaw").addEventListener("change", e => state.showRaw = e.target.checked);
$("use3D").addEventListener("change", e => {
  state.use3D = e.target.checked;
  // webglCanvas stays offscreen (1px / opacity:0); 3D output is composited
  // into outputCanvas in the main loop with silhouette clipping applied.
  $("modeBadge").style.display = state.use3D ? "inline-block" : "none";
  if (state.use3D) init3D();
});
$("useCloth").addEventListener("change", e => {
  state.useCloth = e.target.checked;
  // Build cloth lazily the first time it's enabled (after avatar is ready).
  if (state.useCloth && state.three && state.three.avatar && !state.three.cloth) {
    buildClothForAvatar();
  }
});
$("liveDiffusion").addEventListener("change", e => {
  state.liveDiffusion = e.target.checked;
  if (state.liveDiffusion) {
    startLiveDiffusion();
    $("liveDiffusionStatus").textContent = "connecting…";
  } else {
    stopLiveDiffusion();
    $("liveDiffusionStatus").textContent = "off";
  }
});

// ---------- backend health (FASHN) -------------------------------------
async function pollBackend() {
  try {
    const r = await fetch("/api/backend/health");
    const d = await r.json();
    if (d.reachable && d.weights_ready) {
      setDot($("backendDot"), "good");
      $("backendLabel").textContent = "backend (ready)";
    } else if (d.reachable) {
      setDot($("backendDot"), "warn");
      $("backendLabel").textContent = "backend (loading)";
    } else {
      setDot($("backendDot"), null);
      $("backendLabel").textContent = "backend (offline)";
    }
  } catch (e) {
    setDot($("backendDot"), null);
    $("backendLabel").textContent = "backend (offline)";
  }
}

// ---------- boot -------------------------------------------------------
(async () => {
  setState("starting");
  await startCamera();
  await initPose();
  await loadGarments();
  setInterval(pollBackend, 3000);
  pollBackend();
  renderOrientationBadges();
  setState("idle (pick a garment)");
  // Phase Y default: live diffusion. Open WS immediately so by the time
  // the user picks a garment the backend is ready to receive frames.
  if (state.liveDiffusion) {
    startLiveDiffusion();
    $("liveDiffusionStatus").textContent = "connecting to SDXL backend…";
  }
  // Legacy 3D mode is off by default; only init if user toggles it on.
  if (state.use3D) {
    init3D();
    $("modeBadge").style.display = "inline-block";
    if (state.useAvatar) loadAvatar();
  }
  loop();
})();
</script>
</body>
</html>
"""
