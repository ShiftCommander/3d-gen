#!/usr/bin/env python3
"""Check local or cloud GPU preflight readiness for Hunyuan3D."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str]) -> tuple[int, str]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)
        text = (out.stdout or "").strip() or (out.stderr or "").strip()
        return out.returncode, text
    except Exception as exc:
        return 1, str(exc)


def check_binary(name: str) -> dict:
    path = shutil.which(name)
    return {"name": name, "ok": bool(path), "detail": path or "not found"}


def python_import_check(module: str) -> dict:
    rc, out = run_cmd([sys.executable, "-c", f"import {module}; print('ok')"])
    return {"name": f"python_import:{module}", "ok": rc == 0, "detail": out}


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight check for Hunyuan3D GPU runtime.")
    parser.add_argument("--out-json", default="", help="Optional path to save preflight report JSON")
    args = parser.parse_args()

    checks = [
        {"name": "platform_linux", "ok": sys.platform.startswith("linux"), "detail": sys.platform},
        check_binary("nvidia-smi"),
        check_binary("nvcc"),
        check_binary("blender"),
    ]

    rc, out = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    checks.append({"name": "nvidia_smi_query", "ok": rc == 0, "detail": out})

    for module in ("torch", "diffusers", "trimesh", "PIL"):
        checks.append(python_import_check(module))

    rc, out = run_cmd([
        sys.executable,
        "-c",
        "import torch; print('cuda_available=' + str(torch.cuda.is_available())); "
        "print('device_count=' + str(torch.cuda.device_count()))",
    ])
    checks.append({"name": "torch_cuda_check", "ok": rc == 0 and "cuda_available=True" in out, "detail": out})

    ok = all(c["ok"] for c in checks)
    report = {"status": "PASS" if ok else "FAIL", "checks": checks}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        out_path = Path(args.out_json).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
