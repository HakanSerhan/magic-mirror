from __future__ import annotations

import os
import shutil
import site
from pathlib import Path


def prepare_torch_dll_path(workspace_root: Path | None = None) -> dict[str, str]:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return {"status": "skipped", "reason": "not_windows"}

    usersite = Path(site.getusersitepackages())
    torch_lib = usersite / "torch" / "lib"
    source_dll = torch_lib / "libiomp5md.dll"
    if not source_dll.exists():
        return {"status": "skipped", "reason": f"missing_source:{source_dll}"}

    workspace = workspace_root or Path.cwd()
    shim_dir = workspace / "runtime_dlls"
    shim_dir.mkdir(parents=True, exist_ok=True)
    target_dll = shim_dir / "libomp140.x86_64.dll"
    if not target_dll.exists():
        shutil.copy2(source_dll, target_dll)

    os.add_dll_directory(str(shim_dir))
    os.add_dll_directory(str(torch_lib))
    return {
        "status": "prepared",
        "torch_lib": str(torch_lib),
        "shim_dir": str(shim_dir),
        "shim_dll": str(target_dll),
    }
