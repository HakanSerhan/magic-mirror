from __future__ import annotations

import os
from pathlib import Path

from virtual_tryon_poc.domain import JobResult, RenderedArtifact


def render_index_html(result: JobResult) -> str:
    view_cards = "\n".join(_view_card(result.run_root, artifact) for artifact in result.view_artifacts)
    orbit_frames = "\n".join(_orbit_frame(result.run_root, artifact) for artifact in result.orbit_artifacts)
    first_orbit = _relative(result.run_root / "index.html", result.orbit_artifacts[0].path)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Virtual Try-On PoC / {result.job_id}</title>
  <style>
    :root {{
      --bg: #f4efe6;
      --panel: #fffefb;
      --ink: #0f172a;
      --muted: #475569;
      --edge: rgba(15, 23, 42, 0.12);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", Arial, sans-serif;
      background:
        radial-gradient(circle at top left, rgba(247, 222, 196, 0.72), transparent 34%),
        linear-gradient(135deg, #f7f4ee 0%, #e1eaf5 100%);
      color: var(--ink);
    }}
    main {{
      width: min(1280px, calc(100vw - 48px));
      margin: 32px auto 64px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 40px;
    }}
    p {{
      color: var(--muted);
      max-width: 880px;
    }}
    .hero {{
      background: rgba(255,255,255,0.82);
      border: 1px solid var(--edge);
      border-radius: 28px;
      padding: 28px 30px;
      box-shadow: 0 20px 50px rgba(15, 23, 42, 0.08);
      backdrop-filter: blur(8px);
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 24px;
      margin-top: 28px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--edge);
      border-radius: 24px;
      overflow: hidden;
      box-shadow: 0 20px 40px rgba(15, 23, 42, 0.06);
    }}
    .card h2 {{
      margin: 0;
      padding: 18px 20px;
      font-size: 24px;
      border-bottom: 1px solid var(--edge);
    }}
    .card img {{
      display: block;
      width: 100%;
      min-height: 520px;
      background: #f8fafc;
      object-fit: contain;
    }}
    .orbit {{
      margin-top: 28px;
      background: var(--panel);
      border-radius: 24px;
      border: 1px solid var(--edge);
      padding: 20px;
      box-shadow: 0 20px 40px rgba(15, 23, 42, 0.06);
    }}
    .orbit-player {{
      width: 100%;
      aspect-ratio: 1;
      border-radius: 20px;
      border: 1px solid var(--edge);
      overflow: hidden;
      background: #f8fafc;
    }}
    .orbit-player img {{
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }}
    .footer {{
      margin-top: 24px;
      font-size: 14px;
      color: var(--muted);
    }}
    @media (max-width: 900px) {{
      .grid {{
        grid-template-columns: 1fr;
      }}
      h1 {{
        font-size: 30px;
      }}
    }}
  </style>
</head>
<body>
  <main>
    <section class="hero">
      <h1>Virtual Try-On PoC</h1>
      <p>Job <strong>{result.job_id}</strong> keeps all subject views under one shared garment identity. Adapter <strong>{result.adapter_kind}</strong> produced <strong>{result.output_format}</strong> artifacts for the preview.</p>
      <p>Manifest: <a href="manifest.json">manifest.json</a> | Orbit preview: <a href="orbit.html">orbit.html</a></p>
    </section>
    <section class="grid">
      {view_cards}
    </section>
    <section class="orbit">
      <h2>Orbit Preview</h2>
      <div class="orbit-player">
        <img id="orbitFrame" src="{first_orbit}" alt="orbit frame">
      </div>
      <div style="display:none">
        {orbit_frames}
      </div>
      <div class="footer">The browser cycles through generated frames to simulate a turntable video.</div>
    </section>
  </main>
  <script>
    const frames = Array.from(document.querySelectorAll('[data-orbit-frame]')).map((node) => node.getAttribute('data-orbit-frame'));
    const image = document.getElementById('orbitFrame');
    let index = 0;
    if (frames.length > 1) {{
      setInterval(() => {{
        index = (index + 1) % frames.length;
        image.src = frames[index];
      }}, 180);
    }}
  </script>
</body>
</html>
"""


def render_orbit_html(result: JobResult) -> str:
    items = "\n".join(
        f'<img src="{_relative(result.run_root / "orbit.html", artifact.path)}" alt="orbit frame {artifact.yaw_degrees}" loading="lazy">'
        for artifact in result.orbit_artifacts
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Orbit / {result.job_id}</title>
  <style>
    body {{
      margin: 0;
      font-family: "Segoe UI", Arial, sans-serif;
      background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
      color: #f8fafc;
    }}
    main {{
      width: min(1120px, calc(100vw - 32px));
      margin: 28px auto 64px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 18px;
    }}
    img {{
      width: 100%;
      background: #f8fafc;
      border-radius: 20px;
      border: 1px solid rgba(255,255,255,0.12);
    }}
  </style>
</head>
<body>
  <main>
    <h1>Orbit Frames / {result.job_id}</h1>
    <div class="grid">
      {items}
    </div>
  </main>
</body>
</html>
"""


def render_upload_form(default_backend_url: str = "http://127.0.0.1:8189") -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Virtual Try-On PoC Upload</title>
  <style>
    body {
      margin: 0;
      font-family: "Segoe UI", Arial, sans-serif;
      background: linear-gradient(135deg, #f7f1e7 0%, #e5ecf7 100%);
      color: #0f172a;
    }
    main {
      width: min(960px, calc(100vw - 32px));
      margin: 36px auto 64px;
      background: rgba(255,255,255,0.85);
      border: 1px solid rgba(15, 23, 42, 0.12);
      border-radius: 28px;
      padding: 28px;
      box-shadow: 0 20px 50px rgba(15, 23, 42, 0.1);
    }
    form {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }
    label {
      display: block;
      font-size: 14px;
      color: #475569;
      margin-bottom: 6px;
    }
    input, select, textarea, button {
      width: 100%;
      padding: 12px 14px;
      border: 1px solid rgba(15, 23, 42, 0.16);
      border-radius: 14px;
      font: inherit;
      background: #ffffff;
    }
    textarea {
      min-height: 96px;
      resize: vertical;
    }
    .full {
      grid-column: 1 / -1;
    }
    .adapter-panel {
      grid-column: 1 / -1;
      border: 1px solid rgba(15, 23, 42, 0.12);
      border-radius: 18px;
      padding: 18px;
      background: rgba(248, 250, 252, 0.75);
    }
    .adapter-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }
    .help {
      font-size: 13px;
      color: #64748b;
      margin-top: 8px;
    }
    button {
      background: #0f172a;
      color: #ffffff;
      font-weight: 600;
      cursor: pointer;
    }
    @media (max-width: 780px) {
      form {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
  <main>
    <h1>Virtual Try-On PoC</h1>
    <p>Upload four subject views and the garment front/back images. You can run the built-in mock renderer or point the UI to a real local backend that writes `png`, `jpg`, `webp`, or `svg` outputs.</p>
    <form method="post" action="/jobs" enctype="multipart/form-data">
      <div class="full">
        <label for="job_name">Job name</label>
        <input id="job_name" name="job_name" type="text" value="demo-job" required>
      </div>
      <div>
        <label for="category">Category</label>
        <select id="category" name="category">
          <option value="jacket">Jacket</option>
          <option value="coat">Coat</option>
          <option value="hoodie">Hoodie</option>
          <option value="shirt">Shirt</option>
          <option value="tshirt">T-Shirt</option>
          <option value="pants">Pants</option>
          <option value="jeans">Jeans</option>
        </select>
      </div>
      <div>
        <label for="layer">Layer</label>
        <select id="layer" name="layer">
          <option value="outerwear">Outerwear</option>
          <option value="upper">Upper</option>
          <option value="lower">Lower</option>
          <option value="full_body">Full Body</option>
        </select>
      </div>
      <div class="full">
        <label for="style_notes">Style notes</label>
        <textarea id="style_notes" name="style_notes">matte black structured fit</textarea>
      </div>
      <div class="full">
        <label for="fit_notes">Fit notes</label>
        <input id="fit_notes" name="fit_notes" type="text" value="preserve natural drape">
      </div>
      <div class="adapter-panel">
        <div class="adapter-grid">
          <div>
            <label for="adapter_kind">Adapter</label>
            <select id="adapter_kind" name="adapter_kind">
              <option value="mock_svg">Mock SVG</option>
              <option value="local_http">Local HTTP Backend</option>
              <option value="command">Direct Command</option>
            </select>
          </div>
          <div>
            <label for="output_format">Output format</label>
            <select id="output_format" name="output_format">
              <option value="svg">SVG</option>
              <option value="png">PNG</option>
              <option value="jpg">JPG</option>
              <option value="webp">WEBP</option>
            </select>
          </div>
          <div>
            <label for="frame_count">Orbit frame count</label>
            <input id="frame_count" name="frame_count" type="number" min="4" max="72" value="12">
          </div>
        </div>
        <div id="localHttpFields" class="adapter-grid" style="display:none; margin-top:18px;">
          <div>
            <label for="backend_url">Backend URL</label>
            <input id="backend_url" name="backend_url" type="text" value="__DEFAULT_BACKEND_URL__">
          </div>
          <div>
            <label for="backend_timeout_seconds">Backend timeout seconds</label>
            <input id="backend_timeout_seconds" name="backend_timeout_seconds" type="number" min="10" value="900">
          </div>
        </div>
        <div id="commandFields" style="display:none; margin-top:18px;">
          <label for="command_template">Command template</label>
          <input id="command_template" name="command_template" type="text" value="">
          <div class="help">Placeholders: {subject_image}, {garment_front}, {garment_back}, {output}, {prompt}, {angle}, {yaw}, {seed}</div>
          <label for="orbit_command_template" style="margin-top:14px;">Orbit command template</label>
          <input id="orbit_command_template" name="orbit_command_template" type="text" value="">
          <div class="help">Leave blank to reuse the same command for orbit frames.</div>
        </div>
        <div class="help">Use `local_http` when you have a separate local inference server. Use `command` when you want the UI to invoke a local executable directly.</div>
      </div>
      <div>
        <label for="subject_front">Subject front</label>
        <input id="subject_front" name="subject_front" type="file" accept="image/*" required>
      </div>
      <div>
        <label for="subject_left">Subject left</label>
        <input id="subject_left" name="subject_left" type="file" accept="image/*" required>
      </div>
      <div>
        <label for="subject_back">Subject back</label>
        <input id="subject_back" name="subject_back" type="file" accept="image/*" required>
      </div>
      <div>
        <label for="subject_right">Subject right</label>
        <input id="subject_right" name="subject_right" type="file" accept="image/*" required>
      </div>
      <div>
        <label for="garment_front">Garment front</label>
        <input id="garment_front" name="garment_front" type="file" accept="image/*" required>
      </div>
      <div>
        <label for="garment_back">Garment back</label>
        <input id="garment_back" name="garment_back" type="file" accept="image/*" required>
      </div>
      <div class="full">
        <button type="submit">Create PoC job</button>
      </div>
    </form>
  </main>
  <script>
    const adapterSelect = document.getElementById('adapter_kind');
    const outputFormat = document.getElementById('output_format');
    const localHttpFields = document.getElementById('localHttpFields');
    const commandFields = document.getElementById('commandFields');

    function syncAdapterFields() {{
      const value = adapterSelect.value;
      localHttpFields.style.display = value === 'local_http' ? 'grid' : 'none';
      commandFields.style.display = value === 'command' ? 'block' : 'none';
      if (value === 'mock_svg') {{
        outputFormat.value = 'svg';
      }}
    }}

    adapterSelect.addEventListener('change', syncAdapterFields);
    syncAdapterFields();
  </script>
</body>
</html>
""".replace("__DEFAULT_BACKEND_URL__", default_backend_url)


def _view_card(run_root: Path, artifact: RenderedArtifact) -> str:
    relative = _relative(run_root / "index.html", artifact.path)
    title = artifact.angle.title() if artifact.angle else "View"
    return f"""
    <article class="card">
      <h2>{title}</h2>
      <img src="{relative}" alt="{title} render" loading="lazy">
    </article>
    """


def _orbit_frame(run_root: Path, artifact: RenderedArtifact) -> str:
    relative = _relative(run_root / "index.html", artifact.path)
    return f'<span data-orbit-frame="{relative}"></span>'


def _relative(from_path: Path, to_path: Path) -> str:
    return os.path.relpath(to_path, start=from_path.parent).replace("\\", "/")
