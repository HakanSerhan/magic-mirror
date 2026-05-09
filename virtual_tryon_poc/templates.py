from __future__ import annotations

import os
from pathlib import Path

from virtual_tryon_poc.domain import JobResult, RenderedArtifact


def render_app_shell(default_backend_url: str = "http://127.0.0.1:8189") -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Magic Mirror</title>
  <style>
    :root {
      --sidebar-w: 280px;
      --bg: #f3f4f6;
      --sidebar-bg: #0f172a;
      --sidebar-fg: #e2e8f0;
      --sidebar-muted: #94a3b8;
      --sidebar-hover: #1e293b;
      --sidebar-active: #334155;
      --card-bg: #ffffff;
      --ink: #0f172a;
      --muted: #64748b;
      --border: #e2e8f0;
      --accent: #6366f1;
      --accent-light: #818cf8;
      --green: #22c55e;
      --red: #ef4444;
      --radius: 16px;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--ink);
      min-height: 100vh;
    }

    /* ── Sidebar ── */
    .sidebar {
      width: var(--sidebar-w);
      background: var(--sidebar-bg);
      color: var(--sidebar-fg);
      display: flex;
      flex-direction: column;
      position: fixed;
      top: 0; left: 0; bottom: 0;
      z-index: 100;
      overflow-y: auto;
    }
    .sidebar-brand {
      padding: 24px 20px 16px;
      border-bottom: 1px solid rgba(255,255,255,0.08);
    }
    .sidebar-brand h1 {
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .sidebar-brand p {
      font-size: 12px;
      color: var(--sidebar-muted);
      margin-top: 4px;
    }
    .sidebar-nav {
      padding: 12px 10px;
      flex: 1;
    }
    .nav-btn {
      display: flex;
      align-items: center;
      gap: 10px;
      width: 100%;
      padding: 10px 14px;
      border: none;
      background: none;
      color: var(--sidebar-fg);
      font: inherit;
      font-size: 14px;
      border-radius: 10px;
      cursor: pointer;
      text-align: left;
      transition: background 0.15s;
    }
    .nav-btn:hover { background: var(--sidebar-hover); }
    .nav-btn.active { background: var(--sidebar-active); font-weight: 600; }
    .nav-btn svg { width: 18px; height: 18px; flex-shrink: 0; opacity: 0.7; }
    .nav-section {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--sidebar-muted);
      padding: 20px 14px 6px;
    }
    .job-list {
      list-style: none;
      max-height: 50vh;
      overflow-y: auto;
    }
    .job-list li {
      padding: 0;
    }
    .job-link {
      display: block;
      padding: 8px 14px 8px 20px;
      font-size: 13px;
      color: var(--sidebar-muted);
      text-decoration: none;
      border-radius: 8px;
      cursor: pointer;
      transition: background 0.15s;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .job-link:hover { background: var(--sidebar-hover); color: var(--sidebar-fg); }
    .job-link.active { background: var(--sidebar-active); color: #fff; }
    .sidebar-footer {
      padding: 16px 20px;
      border-top: 1px solid rgba(255,255,255,0.08);
      font-size: 12px;
    }
    .backend-status {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .status-dot {
      width: 8px; height: 8px;
      border-radius: 50%;
      background: var(--red);
      flex-shrink: 0;
    }
    .status-dot.online { background: var(--green); }

    /* ── Content ── */
    .content {
      margin-left: var(--sidebar-w);
      width: calc(100% - var(--sidebar-w));
      min-height: 100vh;
      background: linear-gradient(180deg, #f8f9fb 0%, var(--bg) 120px);
    }
    .content-header {
      padding: 24px 32px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      position: sticky;
      top: 0;
      z-index: 50;
      background: rgba(255,255,255,0.97);
    }
    .content-header h2 {
      font-size: 22px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .content-body {
      padding: 28px 32px 48px;
      max-width: 1200px;
    }

    /* ── Cards grid ── */
    .jobs-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
      gap: 20px;
    }
    .job-card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
      cursor: pointer;
      transition: box-shadow 0.2s, transform 0.15s;
    }
    .job-card:hover {
      box-shadow: 0 8px 30px rgba(0,0,0,0.08);
      transform: translateY(-2px);
    }
    .job-card-thumb {
      width: 100%;
      aspect-ratio: 3/4;
      object-fit: cover;
      background: #f1f5f9;
      display: block;
    }
    .job-card-body {
      padding: 14px 16px;
    }
    .job-card-body h3 {
      font-size: 14px;
      font-weight: 600;
      margin-bottom: 4px;
    }
    .job-card-body .meta {
      font-size: 12px;
      color: var(--muted);
    }

    /* ── Detail ── */
    .detail-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 20px;
    }
    .detail-card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
      transition: box-shadow 0.2s;
    }
    .detail-card:hover {
      box-shadow: 0 8px 30px rgba(0,0,0,0.06);
    }
    .detail-card h3 {
      padding: 14px 18px;
      font-size: 14px;
      font-weight: 600;
      text-transform: capitalize;
      border-bottom: 1px solid var(--border);
      color: var(--muted);
      letter-spacing: 0.02em;
    }
    .detail-card img {
      width: 100%;
      display: block;
      background: #f8fafc;
      object-fit: contain;
    }
    .orbit-section {
      margin-top: 24px;
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px;
    }
    .orbit-player {
      width: 100%;
      max-width: 600px;
      margin: 16px auto;
      aspect-ratio: 3/4;
      border-radius: 12px;
      overflow: hidden;
      background: #f8fafc;
    }
    .orbit-player img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    .info-grid {
      margin-top: 24px;
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
      gap: 14px;
    }
    .info-item {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
    }
    .info-item .label {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .info-item .value {
      font-size: 15px;
      font-weight: 600;
    }
    .inputs-row {
      margin-top: 24px;
    }
    .inputs-row h3 {
      font-size: 15px;
      margin-bottom: 12px;
    }
    .inputs-thumbs {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
    }
    .inputs-thumbs img {
      width: 100px;
      height: 130px;
      object-fit: cover;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #f8fafc;
    }

    /* ── Form ── */
    .form-container {
      max-width: 800px;
    }
    .form-container form {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 16px;
    }
    .form-group { display: flex; flex-direction: column; }
    .form-group.full { grid-column: 1 / -1; }
    .form-group label {
      font-size: 13px;
      font-weight: 500;
      color: var(--muted);
      margin-bottom: 6px;
    }
    .form-group input,
    .form-group select,
    .form-group textarea {
      padding: 10px 14px;
      border: 1px solid var(--border);
      border-radius: 10px;
      font: inherit;
      font-size: 14px;
      background: #fff;
      transition: border-color 0.15s;
    }
    .form-group input:focus,
    .form-group select:focus,
    .form-group textarea:focus {
      outline: none;
      border-color: var(--accent);
    }
    .form-group textarea { min-height: 80px; resize: vertical; }
    .form-panel {
      grid-column: 1 / -1;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      background: #fafbfc;
    }
    .form-panel-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 14px;
    }
    .form-panel .help {
      font-size: 12px;
      color: var(--muted);
      margin-top: 10px;
    }
    .btn-submit {
      grid-column: 1 / -1;
      padding: 14px;
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 12px;
      font: inherit;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s;
    }
    .btn-submit:hover { background: var(--accent-light); }
    .btn-submit:disabled {
      opacity: 0.6;
      cursor: not-allowed;
    }

    .empty-state {
      text-align: center;
      padding: 80px 20px;
      color: var(--muted);
    }
    .empty-state svg {
      width: 64px; height: 64px;
      margin-bottom: 16px;
      opacity: 0.3;
    }
    .empty-state h3 {
      font-size: 18px;
      color: var(--ink);
      margin-bottom: 6px;
    }

    .spinner {
      display: inline-block;
      width: 18px; height: 18px;
      border: 2px solid rgba(255,255,255,0.3);
      border-top-color: #fff;
      border-radius: 50%;
      animation: spin 0.6s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* ── Running jobs ── */
    .running-card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: var(--radius);
      padding: 20px 24px;
      margin-bottom: 16px;
      transition: box-shadow 0.2s, border-color 0.3s;
    }
    .running-card:hover { box-shadow: 0 6px 24px rgba(0,0,0,0.07); }
    .running-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 14px;
    }
    .running-header h3 { font-size: 15px; font-weight: 600; }
    .badge {
      display: inline-block;
      padding: 3px 10px;
      border-radius: 20px;
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .badge-running { background: #dbeafe; color: #1d4ed8; }
    .badge-done { background: #dcfce7; color: #15803d; }
    .badge-error { background: #fee2e2; color: #b91c1c; }
    .progress-bar-bg {
      width: 100%;
      height: 10px;
      background: #eef1f6;
      border-radius: 5px;
      overflow: hidden;
      margin-bottom: 10px;
    }
    .progress-bar-fill {
      height: 100%;
      background: linear-gradient(90deg, var(--accent), var(--accent-light));
      border-radius: 5px;
      transition: width 0.5s ease;
      position: relative;
    }
    .progress-bar-fill.done { background: linear-gradient(90deg, #16a34a, var(--green)); }
    .progress-bar-fill.error { background: linear-gradient(90deg, #dc2626, var(--red)); }
    .running-meta {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--muted);
    }
    .nav-badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 20px;
      height: 20px;
      padding: 0 6px;
      border-radius: 10px;
      background: var(--accent);
      color: #fff;
      font-size: 11px;
      font-weight: 700;
      margin-left: auto;
    }
    .btn-rerun {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 12px 24px;
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 12px;
      font: inherit;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, transform 0.1s;
    }
    .btn-rerun:hover { background: var(--accent-light); transform: translateY(-1px); }
    .btn-rerun:active { transform: translateY(0); }
    .btn-rerun:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }
    .btn-rerun svg { flex-shrink: 0; }
    .btn-view-result {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 16px;
      background: var(--green);
      color: #fff;
      border: none;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      transition: opacity 0.15s;
    }
    .btn-view-result:hover { opacity: 0.9; }
    .detail-actions {
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 20px 0;
      margin-top: 8px;
      border-top: 1px solid var(--border);
    }
    .detail-section-title {
      font-size: 16px;
      font-weight: 700;
      margin-bottom: 14px;
      margin-top: 28px;
      color: var(--ink);
    }
    .detail-section-title:first-child { margin-top: 0; }

    @media (max-width: 860px) {
      .sidebar { display: none; }
      .content { margin-left: 0; width: 100%; }
      .detail-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>

<aside class="sidebar">
  <div class="sidebar-brand">
    <h1>Magic Mirror</h1>
    <p>Virtual Try-On</p>
  </div>
  <nav class="sidebar-nav">
    <button class="nav-btn active" data-page="dashboard" onclick="navigate('dashboard')">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg>
      Dashboard
    </button>
    <div class="nav-section">Create</div>
    <button class="nav-btn" data-page="new-job" onclick="navigate('new-job')">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M17 21v-2a4 4 0 00-4-4H5a4 4 0 00-4-4v-2"/><path d="M23 21v-2a4 4 0 00-3-3.87"/><path d="M16 3.13a4 4 0 010 7.75"/><circle cx="9" cy="7" r="4"/></svg>
      4 Side Try-On
    </button>
    <button class="nav-btn" data-page="quick-tryon" onclick="navigate('quick-tryon')">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg>
      Quick Try-On
    </button>
    <button class="nav-btn" data-page="outfit" onclick="navigate('outfit')">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20.38 3.46L16 2 12 5.5 8 2 3.62 3.46a1 1 0 00-.62.94V20a2 2 0 002 2h14a2 2 0 002-2V4.4a1 1 0 00-.62-.94z"/></svg>
      Outfit Builder
    </button>
    <a class="nav-btn" href="/mirror" style="text-decoration:none">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="3" width="16" height="18" rx="3"/><circle cx="12" cy="12" r="3"/><path d="M12 3v2M12 19v2"/></svg>
      Mirror Mode
      <span class="nav-badge" style="background:#7c5cff;display:inline-block">live</span>
    </a>
    <button class="nav-btn" data-page="running" onclick="navigate('running')">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg>
      <span>Running Jobs</span>
      <span class="nav-badge" id="runningBadge" style="display:none">0</span>
    </button>
    <div class="nav-section">Job History</div>
    <ul class="job-list" id="jobList"></ul>
  </nav>
  <div class="sidebar-footer">
    <div class="backend-status" id="backendStatus">
      <span class="status-dot" id="statusDot"></span>
      <span id="statusText">Checking backend...</span>
    </div>
  </div>
</aside>

<main class="content">
  <div class="content-header">
    <h2 id="pageTitle">Dashboard</h2>
  </div>
  <div class="content-body" id="contentBody">
  </div>
</main>

<script>
const BACKEND_URL = '__DEFAULT_BACKEND_URL__';
let allJobs = [];
let currentPage = 'dashboard';
let currentJobId = null;
let runningPollTimer = null;

async function loadJobs() {
  try {
    const r = await fetch('/api/jobs');
    allJobs = await r.json();
  } catch(e) { allJobs = []; }
  renderJobList();
}

function renderJobList() {
  const ul = document.getElementById('jobList');
  if (!allJobs.length) {
    ul.innerHTML = '<li style="padding:8px 14px 8px 20px;font-size:12px;color:var(--sidebar-muted)">No jobs yet</li>';
    return;
  }
  ul.innerHTML = allJobs.map(j => {
    const active = currentJobId === j.job_id ? ' active' : '';
    const name = j.job_name || j.job_id;
    var typeIcon = '';
    if (j.job_type === 'quick') typeIcon = '<span style="font-size:9px;padding:1px 5px;border-radius:4px;background:#fef3c7;color:#92400e;font-weight:600;margin-right:4px">Q</span>';
    else if (j.job_type === 'outfit') typeIcon = '<span style="font-size:9px;padding:1px 5px;border-radius:4px;background:#dbeafe;color:#1d4ed8;font-weight:600;margin-right:4px">O</span>';
    return `<li><a class="job-link${active}" onclick="navigate('job/${j.job_id}')">${typeIcon}${name}</a></li>`;
  }).join('');
}

async function checkBackend() {
  const dot = document.getElementById('statusDot');
  const txt = document.getElementById('statusText');
  try {
    const r = await fetch('/api/backend/health');
    const d = await r.json();
    if (d.reachable) {
      dot.className = 'status-dot online';
      txt.textContent = d.mode ? d.mode + ' ready' : 'Backend online';
    } else {
      dot.className = 'status-dot';
      txt.textContent = 'Backend offline';
    }
  } catch(e) {
    dot.className = 'status-dot';
    txt.textContent = 'Backend offline';
  }
}

function formatDuration(sec) {
  if (sec == null || sec <= 0) return '-';
  sec = Math.round(sec);
  if (sec < 60) return sec + 's';
  var m = Math.floor(sec / 60);
  var s = sec % 60;
  if (m < 60) return m + 'm ' + s + 's';
  var h = Math.floor(m / 60);
  m = m % 60;
  return h + 'h ' + m + 'm';
}

async function updateRunningBadge() {
  try {
    const r = await fetch('/api/jobs/running');
    const jobs = await r.json();
    const active = jobs.filter(j => j.status === 'running').length;
    const badge = document.getElementById('runningBadge');
    if (active > 0) {
      badge.textContent = active;
      badge.style.display = 'inline-flex';
    } else {
      badge.style.display = 'none';
    }
  } catch(e) {}
}

function navigate(page) {
  currentPage = page;
  currentJobId = null;
  if (runningPollTimer) { clearInterval(runningPollTimer); runningPollTimer = null; }
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));

  if (page === 'dashboard') {
    document.querySelector('[data-page="dashboard"]').classList.add('active');
    document.getElementById('pageTitle').textContent = 'Dashboard';
    renderDashboard();
  } else if (page === 'new-job') {
    document.querySelector('[data-page="new-job"]').classList.add('active');
    document.getElementById('pageTitle').textContent = '4 Side Try-On';
    renderNewJob();
  } else if (page === 'outfit') {
    document.querySelector('[data-page="outfit"]').classList.add('active');
    document.getElementById('pageTitle').textContent = 'Outfit Builder (4 Views)';
    renderOutfitBuilder();
  } else if (page === 'quick-tryon') {
    document.querySelector('[data-page="quick-tryon"]').classList.add('active');
    document.getElementById('pageTitle').textContent = 'Quick Try-On (1 Photo)';
    renderQuickTryOn();
  } else if (page === 'running') {
    document.querySelector('[data-page="running"]').classList.add('active');
    document.getElementById('pageTitle').textContent = 'Running Jobs';
    renderRunningJobs();
    runningPollTimer = setInterval(renderRunningJobs, 2000);
  } else if (page.startsWith('job/')) {
    currentJobId = page.split('/')[1];
    document.getElementById('pageTitle').textContent = 'Job Detail — ' + currentJobId.substring(0,8);
    renderJobDetail(currentJobId);
    renderJobList();
  }

  window.location.hash = page;
}

function jobCardHtml(j) {
  var thumb = j.thumbnail
    ? '<img class="job-card-thumb" src="' + j.thumbnail + '" alt="preview" loading="lazy">'
    : '<div class="job-card-thumb" style="display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:13px">No preview</div>';
  var date = j.created_at ? new Date(j.created_at).toLocaleString() : '';
  var dur = j.elapsed_seconds ? formatDuration(j.elapsed_seconds) : '';
  var durBadge = dur ? ' &middot; <svg viewBox="0 0 24 24" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2" style="vertical-align:-1px"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg> ' + dur : '';
  var typeBadge = '';
  if (j.job_type === 'quick') typeBadge = '<span style="display:inline-block;padding:2px 8px;border-radius:6px;background:#fef3c7;color:#92400e;font-size:10px;font-weight:600;margin-right:6px">QUICK</span>';
  else if (j.job_type === 'outfit') typeBadge = '<span style="display:inline-block;padding:2px 8px;border-radius:6px;background:#dbeafe;color:#1d4ed8;font-size:10px;font-weight:600;margin-right:6px">OUTFIT</span>';
  else typeBadge = '<span style="display:inline-block;padding:2px 8px;border-radius:6px;background:#dcfce7;color:#15803d;font-size:10px;font-weight:600;margin-right:6px">4-SIDE</span>';
  return '<div class="job-card" onclick="navigate(&#39;job/' + j.job_id + '&#39;)">' +
    thumb +
    '<div class="job-card-body">' +
      '<h3>' + typeBadge + (j.job_name || j.job_id) + '</h3>' +
      '<div class="meta">' + (j.category || '') + ' &middot; ' + (j.adapter_kind || '') + ' &middot; ' + date + durBadge + '</div>' +
    '</div>' +
  '</div>';
}

function renderDashboard() {
  const body = document.getElementById('contentBody');
  if (!allJobs.length) {
    body.innerHTML = '<div class="empty-state">' +
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>' +
        '<h3>No jobs yet</h3>' +
        '<p>Create your first virtual try-on job to get started.</p>' +
      '</div>';
    return;
  }

  var fourSide = allJobs.filter(function(j) { return !j.job_type || j.job_type === '4-side'; });
  var quick = allJobs.filter(function(j) { return j.job_type === 'quick'; });
  var outfit = allJobs.filter(function(j) { return j.job_type === 'outfit'; });

  var html = '';

  if (quick.length) {
    html += '<h3 class="detail-section-title" style="margin-top:0;display:flex;align-items:center;gap:8px">' +
      '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg>' +
      'Quick Try-On <span style="font-size:12px;font-weight:400;color:var(--muted)">(' + quick.length + ')</span></h3>' +
      '<div class="jobs-grid" style="margin-bottom:32px">' + quick.map(jobCardHtml).join('') + '</div>';
  }

  if (fourSide.length) {
    html += '<h3 class="detail-section-title" style="display:flex;align-items:center;gap:8px">' +
      '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M17 21v-2a4 4 0 00-4-4H5a4 4 0 00-4-4v-2"/><circle cx="9" cy="7" r="4"/></svg>' +
      '4 Side Try-On <span style="font-size:12px;font-weight:400;color:var(--muted)">(' + fourSide.length + ')</span></h3>' +
      '<div class="jobs-grid" style="margin-bottom:32px">' + fourSide.map(jobCardHtml).join('') + '</div>';
  }

  if (outfit.length) {
    html += '<h3 class="detail-section-title" style="display:flex;align-items:center;gap:8px">' +
      '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><path d="M20.38 3.46L16 2 12 5.5 8 2 3.62 3.46a1 1 0 00-.62.94V20a2 2 0 002 2h14a2 2 0 002-2V4.4a1 1 0 00-.62-.94z"/></svg>' +
      'Outfit Builder <span style="font-size:12px;font-weight:400;color:var(--muted)">(' + outfit.length + ')</span></h3>' +
      '<div class="jobs-grid" style="margin-bottom:32px">' + outfit.map(jobCardHtml).join('') + '</div>';
  }

  if (!html) {
    html = '<div class="empty-state"><h3>No jobs yet</h3><p>Create your first virtual try-on job to get started.</p></div>';
  }

  body.innerHTML = html;
}

async function renderRunningJobs() {
  const body = document.getElementById('contentBody');
  try {
    const r = await fetch('/api/jobs/running');
    const jobs = await r.json();
    updateRunningBadge();

    if (!jobs.length) {
      body.innerHTML =
        '<div class="empty-state">' +
          '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polygon points="5 3 19 12 5 21 5 3"/></svg>' +
          '<h3>No running jobs</h3>' +
          '<p>Submit a new job to see progress here.</p>' +
        '</div>';
      return;
    }

    const sorted = jobs.slice().sort(function(a,b) {
      var order = {running: 0, error: 1, done: 2};
      var statusDiff = (order[a.status]||0) - (order[b.status]||0);
      if (statusDiff !== 0) return statusDiff;
      var ta = a.started_at || '';
      var tb = b.started_at || '';
      return ta > tb ? -1 : ta < tb ? 1 : 0;
    });

    var html = '';
    for (var i = 0; i < sorted.length; i++) {
      var j = sorted[i];
      var pct = j.total > 0 ? Math.round((j.completed / j.total) * 100) : 0;
      var badgeClass = j.status === 'done' ? 'badge-done' : j.status === 'error' ? 'badge-error' : 'badge-running';
      var fillClass = j.status === 'done' ? ' done' : j.status === 'error' ? ' error' : '';
      var stepText = j.status === 'done' ? 'Completed' : j.status === 'error' ? j.current_step : (j.current_step || 'Processing...');
      var actionHtml = '';
      if (j.status === 'done') {
        var viewId = j.result_job_id || j.job_id;
        actionHtml = '<button class="btn-view-result" data-viewjob="' + viewId + '"><svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg> View Result</button>';
      } else if (j.status === 'running') {
        actionHtml = '<span class="spinner" style="border-color:var(--border);border-top-color:var(--accent);width:18px;height:18px"></span>';
      }

      var elapsed = j.elapsed_seconds || 0;
      var timeStr = formatDuration(elapsed);
      var etaStr = '';
      if (j.status === 'running' && j.completed > 0 && elapsed > 0) {
        var avgPerRender = elapsed / j.completed;
        var remaining = (j.total - j.completed) * avgPerRender;
        etaStr = ' &middot; ETA ' + formatDuration(remaining);
      }

      var typeTag = '';
      if (j.job_type === 'quick') typeTag = '<span style="display:inline-block;padding:2px 8px;border-radius:6px;background:#fef3c7;color:#92400e;font-size:10px;font-weight:600;margin-right:8px;vertical-align:middle">QUICK</span>';
      else if (j.job_type === 'outfit') typeTag = '<span style="display:inline-block;padding:2px 8px;border-radius:6px;background:#dbeafe;color:#1d4ed8;font-size:10px;font-weight:600;margin-right:8px;vertical-align:middle">OUTFIT</span>';
      else typeTag = '<span style="display:inline-block;padding:2px 8px;border-radius:6px;background:#dcfce7;color:#15803d;font-size:10px;font-weight:600;margin-right:8px;vertical-align:middle">4-SIDE</span>';

      html +=
        '<div class="running-card">' +
          '<div class="running-header">' +
            '<h3>' + typeTag + (j.job_name || j.job_id) + '</h3>' +
            '<span class="badge ' + badgeClass + '">' + j.status + '</span>' +
          '</div>' +
          '<div class="progress-bar-bg">' +
            '<div class="progress-bar-fill' + fillClass + '" style="width:' + pct + '%"></div>' +
          '</div>' +
          '<div class="running-meta">' +
            '<span>' + stepText + '</span>' +
            '<span>' + j.completed + '/' + j.total + ' renders (' + pct + '%)' + etaStr + '</span>' +
          '</div>' +
          '<div class="running-meta" style="margin-top:4px">' +
            '<span style="color:var(--ink)"><svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" style="vertical-align:-2px;margin-right:4px"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>' + timeStr + '</span>' +
            (j.started_at ? '<span>Started ' + new Date(j.started_at).toLocaleTimeString() + '</span>' : '') +
          '</div>' +
          '<div style="margin-top:10px">' + actionHtml + '</div>' +
        '</div>';
    }
    body.innerHTML = html;

    var viewBtns = body.querySelectorAll('[data-viewjob]');
    for (var k = 0; k < viewBtns.length; k++) {
      viewBtns[k].addEventListener('click', function(e) {
        e.stopPropagation();
        loadJobs();
        navigate('job/' + this.getAttribute('data-viewjob'));
      });
    }

    var allDone = jobs.every(function(j) { return j.status !== 'running'; });
    if (allDone && runningPollTimer) {
      clearInterval(runningPollTimer);
      runningPollTimer = null;
      loadJobs();
    }
  } catch(e) {
    body.innerHTML = '<div class="empty-state"><h3>Cannot fetch running jobs</h3></div>';
  }
}

let _detailJobId = null;

async function renderJobDetail(jobId) {
  _detailJobId = jobId;
  const body = document.getElementById('contentBody');
  body.innerHTML = '<div class="empty-state"><div class="spinner" style="border-color:var(--border);border-top-color:var(--accent);width:32px;height:32px;border-width:3px"></div><p style="margin-top:12px">Loading...</p></div>';
  try {
    const r = await fetch('/api/jobs/' + jobId);
    if (!r.ok) throw new Error('Not found');
    const d = await r.json();
    const m = d.manifest || {};
    const g = m.garment || {};
    const c = m.consistency || {};
    const a = m.adapter || {};

    var views = d.views || [];
    var isSingleView = views.length === 1;
    var viewCards = '';
    if (isSingleView) {
      viewCards = '<div style="max-width:600px"><div class="detail-card"><h3>Result</h3><img src="' + views[0].url + '" alt="result" loading="lazy" style="width:100%;border-radius:12px"></div></div>';
    } else {
      viewCards = '<div class="detail-grid">' + views.map(function(v) {
        return '<div class="detail-card"><h3>' + v.angle + '</h3><img src="' + v.url + '" alt="' + v.angle + '" loading="lazy"></div>';
      }).join('') + '</div>';
    }

    const orbitFrames = d.orbit_frames || [];
    let orbitHtml = '';
    if (orbitFrames.length) {
      const frameTags = orbitFrames.map(f => '<span data-src="' + f.url + '"></span>').join('');
      orbitHtml =
        '<div class="orbit-section">' +
          '<h3 style="font-size:16px;font-weight:700;margin-bottom:14px">Orbit Preview</h3>' +
          '<div class="orbit-player"><img id="orbitImg" src="' + orbitFrames[0].url + '" alt="orbit"></div>' +
          '<div style="display:none" id="orbitData">' + frameTags + '</div>' +
        '</div>';
    }

    const t = d.timing || {};
    const totalDuration = t.elapsed_seconds ? formatDuration(t.elapsed_seconds) : '-';
    const totalRenders = t.total_renders || '-';
    const avgRender = (t.elapsed_seconds && t.total_renders) ? formatDuration(t.elapsed_seconds / t.total_renders) : '-';

    var jobTypeLabel = '-';
    if (t.job_type === 'quick') jobTypeLabel = 'Quick Try-On';
    else if (t.job_type === 'outfit') jobTypeLabel = 'Outfit Builder';
    else jobTypeLabel = '4 Side Try-On';

    const infoFields = [
      ['Job ID', d.job_id],
      ['Job Name', d.job_name],
      ['Type', jobTypeLabel],
      ['Category', g.category],
      ['Layer', g.layer],
      ['Adapter', a.kind],
      ['Created', d.created_at ? new Date(d.created_at).toLocaleString() : ''],
      ['Total Duration', totalDuration],
      ['Total Renders', totalRenders],
      ['Avg per Render', avgRender],
    ];
    const infoItems = infoFields.map(function(pair) {
      return '<div class="info-item"><div class="label">' + pair[0] + '</div><div class="value">' + (pair[1]||'-') + '</div></div>';
    }).join('');

    let inputsHtml = '';
    if (d.inputs) {
      const sectionKeys = Object.keys(d.inputs);
      for (let s = 0; s < sectionKeys.length; s++) {
        const section = sectionKeys[s];
        const imgs = d.inputs[section];
        const names = Object.keys(imgs);
        let thumbs = '';
        for (let n = 0; n < names.length; n++) {
          thumbs += '<img src="' + imgs[names[n]] + '" alt="' + names[n] + '" title="' + names[n] + '" loading="lazy">';
        }
        inputsHtml += '<div class="inputs-row"><h3 class="detail-section-title">' + section + ' inputs</h3><div class="inputs-thumbs">' + thumbs + '</div></div>';
      }
    }

    body.innerHTML =
      '<div class="detail-actions">' +
        '<button class="btn-rerun" id="rerunBtn">' +
          '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>' +
          'Re-run Job' +
        '</button>' +
      '</div>' +
      '<div class="detail-section-title">' + (isSingleView ? 'Result' : 'Rendered Views') + '</div>' +
      viewCards +
      orbitHtml +
      '<div class="detail-section-title">Job Info</div>' +
      '<div class="info-grid">' + infoItems + '</div>' +
      inputsHtml;

    document.getElementById('rerunBtn').addEventListener('click', function() { rerunJob(_detailJobId); });

    if (orbitFrames.length > 1) {
      const frames = orbitFrames.map(function(f) { return f.url; });
      const img = document.getElementById('orbitImg');
      let idx = 0;
      setInterval(function() { idx = (idx + 1) % frames.length; img.src = frames[idx]; }, 180);
    }
  } catch(e) {
    body.innerHTML = '<div class="empty-state"><h3>Job not found</h3><p>' + (e.message||'') + '</p></div>';
  }
}

async function rerunJob(jobId) {
  const btn = document.getElementById('rerunBtn');
  if (!btn) return;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Submitting...';
  try {
    const r = await fetch('/api/jobs/' + jobId + '/rerun', { method: 'POST' });
    const d = await r.json();
    if (d.ok) {
      navigate('running');
    } else {
      alert('Re-run failed: ' + (d.error || 'Unknown error'));
      btn.disabled = false;
      btn.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg> Re-run Job';
    }
  } catch (e) {
    alert('Re-run failed: ' + e.message);
    btn.disabled = false;
    btn.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg> Re-run Job';
  }
}

function renderNewJob() {
  const body = document.getElementById('contentBody');
  body.innerHTML = `
  <div class="form-container">
    <form method="post" action="/jobs" enctype="multipart/form-data" id="jobForm">
      <div class="form-group full">
        <label for="job_name">Job name</label>
        <input id="job_name" name="job_name" type="text" value="demo-job" required>
      </div>
      <div class="form-group">
        <label for="category">Category</label>
        <select id="category" name="category">
          <option value="tops" selected>Tops (T-shirt, Jacket, Hoodie, etc.)</option>
          <option value="bottoms">Bottoms (Pants, Skirt, Shorts)</option>
          <option value="one-pieces">One-pieces (Dress, Jumpsuit)</option>
        </select>
      </div>
      <div class="form-group">
        <label for="layer">Layer (optional)</label>
        <select id="layer" name="layer">
          <option value="auto" selected>Auto-detect</option>
          <option value="upper">Upper</option>
          <option value="lower">Lower</option>
          <option value="outerwear">Outerwear</option>
          <option value="full_body">Full Body</option>
        </select>
      </div>
      <div class="form-panel">
        <div class="form-panel-grid">
          <div class="form-group">
            <label for="adapter_kind">Adapter</label>
            <select id="adapter_kind" name="adapter_kind" onchange="syncAdapter()">
              <option value="local_http" selected>Local HTTP Backend</option>
              <option value="mock_svg">Mock SVG</option>
              <option value="command">Direct Command</option>
            </select>
          </div>
          <div class="form-group">
            <label for="output_format">Output format</label>
            <select id="output_format" name="output_format">
              <option value="png" selected>PNG</option>
              <option value="svg">SVG</option>
              <option value="jpg">JPG</option>
              <option value="webp">WEBP</option>
            </select>
          </div>
          <div class="form-group">
            <label for="frame_count">Orbit frame count</label>
            <input id="frame_count" name="frame_count" type="number" min="4" max="72" value="8">
          </div>
        </div>
        <div id="httpFields" class="form-panel-grid" style="margin-top:14px">
          <div class="form-group">
            <label for="backend_url">Backend URL</label>
            <input id="backend_url" name="backend_url" type="text" value="${BACKEND_URL}">
          </div>
          <div class="form-group">
            <label for="backend_timeout_seconds">Timeout (seconds)</label>
            <input id="backend_timeout_seconds" name="backend_timeout_seconds" type="number" min="10" value="1800">
          </div>
        </div>
        <div id="cmdFields" style="display:none;margin-top:14px">
          <div class="form-group full">
            <label for="command_template">Command template</label>
            <input id="command_template" name="command_template" type="text" value="">
          </div>
        </div>
        <div class="help">FASHN VTON backend: maskless try-on, ~5-10 sec per render. Mock SVG for testing without GPU.</div>
      </div>
      <div class="form-group">
        <label for="subject_front">Subject front</label>
        <input id="subject_front" name="subject_front" type="file" accept="image/*" required>
      </div>
      <div class="form-group">
        <label for="subject_left">Subject left</label>
        <input id="subject_left" name="subject_left" type="file" accept="image/*" required>
      </div>
      <div class="form-group">
        <label for="subject_back">Subject back</label>
        <input id="subject_back" name="subject_back" type="file" accept="image/*" required>
      </div>
      <div class="form-group">
        <label for="subject_right">Subject right</label>
        <input id="subject_right" name="subject_right" type="file" accept="image/*" required>
      </div>
      <div class="form-group">
        <label for="garment_front">Garment front</label>
        <input id="garment_front" name="garment_front" type="file" accept="image/*" required>
      </div>
      <div class="form-group">
        <label for="garment_back">Garment back</label>
        <input id="garment_back" name="garment_back" type="file" accept="image/*" required>
      </div>
      <button type="submit" class="btn-submit" id="submitBtn">Create Job</button>
    </form>
  </div>`;

  document.getElementById('jobForm').addEventListener('submit', function() {
    const btn = document.getElementById('submitBtn');
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Submitting...';
  });
}

let quickGarmentCount = 0;

function renderQuickTryOn() {
  quickGarmentCount = 0;
  const body = document.getElementById('contentBody');
  body.innerHTML = `
  <div class="form-container">
    <form method="post" action="/quick-outfit" enctype="multipart/form-data" id="quickForm">
      <div class="form-group full">
        <label for="quick_outfit_name">Outfit name</label>
        <input id="quick_outfit_name" name="outfit_name" type="text" value="my-outfit" required>
      </div>

      <div class="form-panel" style="grid-column:1/-1">
        <div style="font-size:13px;font-weight:600;color:var(--muted);margin-bottom:10px">Person Photo (single front photo)</div>
        <div class="form-group">
          <label for="quick_person_photo">Photo</label>
          <input id="quick_person_photo" name="person_photo" type="file" accept="image/*" required>
        </div>
        <div class="help">Upload a single front-facing photo. Much faster than 4-view mode.</div>
      </div>

      <div class="form-panel" style="grid-column:1/-1">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px">
          <span style="font-size:13px;font-weight:600;color:var(--muted)">Garments</span>
          <button type="button" onclick="addQuickGarment()" style="padding:6px 14px;border-radius:8px;border:1px solid var(--border);background:var(--accent);color:#fff;cursor:pointer;font-size:13px;font-weight:600">+ Add Garment</button>
        </div>
        <div id="quickGarmentSlots"></div>
        <div class="help" style="margin-top:8px">Add 1-5 garments. Front photo required, back photo optional. Category is auto-detected from the image. Order is automatic: bottoms first, then tops, then outerwear.</div>
      </div>

      <div class="form-panel" style="grid-column:1/-1">
        <div class="form-panel-grid">
          <div class="form-group">
            <label for="quick_backend_url">Backend URL</label>
            <input id="quick_backend_url" name="backend_url" type="text" value="${BACKEND_URL}">
          </div>
          <div class="form-group">
            <label for="quick_output_format">Output format</label>
            <select id="quick_output_format" name="output_format">
              <option value="png" selected>PNG</option>
              <option value="jpg">JPG</option>
              <option value="webp">WEBP</option>
            </select>
          </div>
        </div>
      </div>

      <input type="hidden" name="garment_count" id="quickGarmentCountField" value="0">
      <button type="submit" class="btn-submit" id="quickSubmitBtn">Start Quick Try-On</button>
    </form>
  </div>`;

  addQuickGarment();

  document.getElementById('quickForm').addEventListener('submit', function() {
    document.getElementById('quickGarmentCountField').value = quickGarmentCount;
    var btn = document.getElementById('quickSubmitBtn');
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Submitting...';
  });
}

function addQuickGarment() {
  if (quickGarmentCount >= 5) return;
  var i = quickGarmentCount;
  quickGarmentCount++;
  document.getElementById('quickGarmentCountField').value = quickGarmentCount;

  var slot = document.createElement('div');
  slot.className = 'form-panel';
  slot.style.cssText = 'margin-bottom:12px;background:#fff;border:1px solid var(--border)';
  slot.innerHTML =
    '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px">' +
      '<span style="font-size:13px;font-weight:600">Garment ' + (i + 1) + '</span>' +
    '</div>' +
    '<div class="form-panel-grid">' +
      '<div class="form-group">' +
        '<label>Name</label>' +
        '<input name="garment_' + i + '_name" type="text" value="garment-' + (i + 1) + '" required>' +
      '</div>' +
      '<div class="form-group">' +
        '<label>Category</label>' +
        '<select name="garment_' + i + '_category">' +
          '<option value="auto" selected>Auto-detect</option>' +
          '<option value="tops">Tops (shirt, hoodie, jacket...)</option>' +
          '<option value="bottoms">Bottoms (pants, skirt, shorts...)</option>' +
          '<option value="one-pieces">One-pieces (dress, jumpsuit...)</option>' +
        '</select>' +
      '</div>' +
      '<div class="form-group">' +
        '<label>Front photo</label>' +
        '<input name="garment_' + i + '_photo" type="file" accept="image/*" required>' +
      '</div>' +
      '<div class="form-group">' +
        '<label>Back photo (optional)</label>' +
        '<input name="garment_' + i + '_back" type="file" accept="image/*">' +
      '</div>' +
    '</div>';
  document.getElementById('quickGarmentSlots').appendChild(slot);
}

let outfitGarmentCount = 0;

function renderOutfitBuilder() {
  outfitGarmentCount = 0;
  const body = document.getElementById('contentBody');
  body.innerHTML = `
  <div class="form-container">
    <form method="post" action="/outfit" enctype="multipart/form-data" id="outfitForm">
      <div class="form-group full">
        <label for="outfit_name">Outfit name</label>
        <input id="outfit_name" name="outfit_name" type="text" value="my-outfit" required>
      </div>

      <div class="form-panel" style="grid-column:1/-1">
        <div style="font-size:13px;font-weight:600;color:var(--muted);margin-bottom:10px">Subject Photos (4 views)</div>
        <div class="form-panel-grid">
          <div class="form-group">
            <label for="outfit_subject_front">Front</label>
            <input id="outfit_subject_front" name="subject_front" type="file" accept="image/*" required>
          </div>
          <div class="form-group">
            <label for="outfit_subject_left">Left</label>
            <input id="outfit_subject_left" name="subject_left" type="file" accept="image/*" required>
          </div>
          <div class="form-group">
            <label for="outfit_subject_back">Back</label>
            <input id="outfit_subject_back" name="subject_back" type="file" accept="image/*" required>
          </div>
          <div class="form-group">
            <label for="outfit_subject_right">Right</label>
            <input id="outfit_subject_right" name="subject_right" type="file" accept="image/*" required>
          </div>
        </div>
      </div>

      <div class="form-panel" style="grid-column:1/-1">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px">
          <span style="font-size:13px;font-weight:600;color:var(--muted)">Garments</span>
          <button type="button" onclick="addOutfitGarment()" style="padding:6px 14px;border-radius:8px;border:1px solid var(--border);background:var(--accent);color:#fff;cursor:pointer;font-size:13px;font-weight:600">+ Add Garment</button>
        </div>
        <div id="garmentSlots"></div>
        <div class="help" style="margin-top:8px">Add 1-5 garments. They will be applied in the correct order automatically (bottoms first, then tops, then outerwear).</div>
      </div>

      <div class="form-panel" style="grid-column:1/-1">
        <div class="form-panel-grid">
          <div class="form-group">
            <label for="outfit_backend_url">Backend URL</label>
            <input id="outfit_backend_url" name="backend_url" type="text" value="${BACKEND_URL}">
          </div>
          <div class="form-group">
            <label for="outfit_frame_count">Orbit frame count</label>
            <input id="outfit_frame_count" name="frame_count" type="number" min="4" max="72" value="8">
          </div>
          <div class="form-group">
            <label for="outfit_output_format">Output format</label>
            <select id="outfit_output_format" name="output_format">
              <option value="png" selected>PNG</option>
              <option value="jpg">JPG</option>
              <option value="webp">WEBP</option>
            </select>
          </div>
          <div class="form-group">
            <label for="outfit_timeout">Timeout (seconds)</label>
            <input id="outfit_timeout" name="backend_timeout_seconds" type="number" min="10" value="3600">
          </div>
        </div>
      </div>

      <input type="hidden" name="garment_count" id="garmentCountField" value="0">
      <button type="submit" class="btn-submit" id="outfitSubmitBtn">Build Outfit</button>
    </form>
  </div>`;

  addOutfitGarment();

  document.getElementById('outfitForm').addEventListener('submit', function() {
    document.getElementById('garmentCountField').value = outfitGarmentCount;
    var btn = document.getElementById('outfitSubmitBtn');
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Submitting...';
  });
}

function addOutfitGarment() {
  if (outfitGarmentCount >= 5) return;
  var i = outfitGarmentCount;
  outfitGarmentCount++;
  document.getElementById('garmentCountField').value = outfitGarmentCount;

  var slot = document.createElement('div');
  slot.className = 'form-panel';
  slot.style.cssText = 'margin-bottom:12px;background:#fff;border:1px solid var(--border)';
  slot.innerHTML =
    '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px">' +
      '<span style="font-size:13px;font-weight:600">Garment ' + (i + 1) + '</span>' +
    '</div>' +
    '<div class="form-panel-grid">' +
      '<div class="form-group">' +
        '<label>Name</label>' +
        '<input name="garment_' + i + '_name" type="text" value="garment-' + (i + 1) + '" required>' +
      '</div>' +
      '<div class="form-group">' +
        '<label>Category</label>' +
        '<select name="garment_' + i + '_category">' +
          '<option value="auto" selected>Auto-detect</option>' +
          '<option value="tops">Tops</option>' +
          '<option value="bottoms">Bottoms</option>' +
          '<option value="one-pieces">One-pieces</option>' +
        '</select>' +
      '</div>' +
      '<div class="form-group">' +
        '<label>Front photo</label>' +
        '<input name="garment_' + i + '_front" type="file" accept="image/*" required>' +
      '</div>' +
      '<div class="form-group">' +
        '<label>Back photo</label>' +
        '<input name="garment_' + i + '_back" type="file" accept="image/*" required>' +
      '</div>' +
    '</div>';
  document.getElementById('garmentSlots').appendChild(slot);
}

function syncAdapter() {
  const v = document.getElementById('adapter_kind').value;
  document.getElementById('httpFields').style.display = v === 'local_http' ? 'grid' : 'none';
  document.getElementById('cmdFields').style.display = v === 'command' ? 'block' : 'none';
  if (v === 'mock_svg') document.getElementById('output_format').value = 'svg';
}

function initFromHash() {
  const hash = window.location.hash.replace('#','');
  if (hash.startsWith('job/')) { navigate(hash); }
  else if (hash === 'new-job') { navigate('new-job'); }
  else if (hash === 'outfit') { navigate('outfit'); }
  else if (hash === 'quick-tryon') { navigate('quick-tryon'); }
  else if (hash === 'running') { navigate('running'); }
  else { navigate('dashboard'); }
}

loadJobs();
checkBackend();
updateRunningBadge();
setInterval(checkBackend, 30000);
setInterval(updateRunningBadge, 5000);
initFromHash();
window.addEventListener('hashchange', initFromHash);
</script>
</body>
</html>""".replace("__DEFAULT_BACKEND_URL__", default_backend_url)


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
    <p>Upload four subject views and the garment front/back images.</p>
    <form method="post" action="/jobs" enctype="multipart/form-data">
      <div class="full">
        <label for="job_name">Job name</label>
        <input id="job_name" name="job_name" type="text" value="demo-job" required>
      </div>
      <div>
        <label for="category">Category</label>
        <select id="category" name="category">
          <option value="tops" selected>Tops (T-shirt, Jacket, Hoodie, etc.)</option>
          <option value="bottoms">Bottoms (Pants, Skirt, Shorts)</option>
          <option value="one-pieces">One-pieces (Dress, Jumpsuit)</option>
        </select>
      </div>
      <div>
        <label for="layer">Layer (optional)</label>
        <select id="layer" name="layer">
          <option value="auto" selected>Auto-detect</option>
          <option value="upper">Upper</option>
          <option value="lower">Lower</option>
          <option value="outerwear">Outerwear</option>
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
          <div class="help">Placeholders include {subject_image}, {garment_front}, {garment_back}, {output}, {prompt}, {category}, {layer}, {angle}, {yaw}, {seed}</div>
          <label for="orbit_command_template" style="margin-top:14px;">Orbit command template</label>
          <input id="orbit_command_template" name="orbit_command_template" type="text" value="">
        </div>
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

    function syncAdapterFields() {
      const value = adapterSelect.value;
      localHttpFields.style.display = value === 'local_http' ? 'grid' : 'none';
      commandFields.style.display = value === 'command' ? 'block' : 'none';
      if (value === 'mock_svg') {
        outputFormat.value = 'svg';
      }
    }

    adapterSelect.addEventListener('change', syncAdapterFields);
    syncAdapterFields();
  </script>
</body>
</html>
""".replace("__DEFAULT_BACKEND_URL__", default_backend_url)


def render_index_html(result: JobResult) -> str:
    view_cards = "\n".join(_view_card(result.run_root, artifact) for artifact in result.view_artifacts)
    if result.orbit_artifacts:
        orbit_frames_html = "\n".join(_orbit_frame(result.run_root, artifact) for artifact in result.orbit_artifacts)
        first_orbit = _relative(result.run_root / "index.html", result.orbit_artifacts[0].path)
        orbit_section = f"""
    <section class="orbit">
      <h2>Orbit Preview</h2>
      <div class="orbit-player">
        <img id="orbitFrame" src="{first_orbit}" alt="orbit frame">
      </div>
      <div style="display:none">
        {orbit_frames_html}
      </div>
      <div class="footer">The browser cycles through generated frames to simulate a turntable video.</div>
    </section>"""
    else:
        orbit_section = ""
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
    {orbit_section}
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
