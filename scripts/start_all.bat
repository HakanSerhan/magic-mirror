@echo off
REM Magic Mirror -- start the live-diffusion stack (Phase Y default).
REM Double-click this file or run from cmd / PowerShell.
REM
REM   SDXL backend   (8190)  -- live diffusion (per-frame photoreal try-on)
REM   UI server      (8188)  -- web UI
REM
REM FASHN backend (8189) is INTENTIONALLY NOT STARTED here -- it doesn't
REM fit in 12 GB VRAM alongside the SDXL stack and live diffusion does
REM not need it. To use the legacy FASHN-based reference render flow
REM (Phase 1-3.5), close the SDXL window and start FASHN with:
REM   .venv\Scripts\python.exe scripts\run_local_backend.py --config examples\local_backend.fashn_vton.json --port 8189

setlocal
cd /d "%~dp0\.."
echo Magic Mirror starting from: %CD%

start "SDXL backend (8190) - Live Diffusion"  cmd /k ".venv\Scripts\python.exe scripts\run_mirror_backend.py --config examples\mirror_backend_sdxl.json"
start "UI server (8188)"                      cmd /k ".venv\Scripts\python.exe scripts\run_server.py --port 8188"

echo.
echo Two windows opened.
echo Wait ~30-90 seconds for SDXL backend to load,
echo then open: http://127.0.0.1:8188/mirror
echo.
echo If you instead want the legacy FASHN flow (no live diffusion),
echo close the SDXL window and run:
echo   .venv\Scripts\python.exe scripts\run_local_backend.py --config examples\local_backend.fashn_vton.json --port 8189
echo.
pause
