#!/usr/bin/env python3
"""Validate a Hunyuan3D avatar delivery bundle (.zip or extracted folder)."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path


def must_exist(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if path.is_file() and path.stat().st_size == 0:
        raise RuntimeError(f"Empty {label}: {path}")


def resolve_entry(root: Path, value: str | None, fallback_glob: str) -> Path | None:
    if value:
        cand = root / Path(value).name
        if cand.exists():
            return cand
        direct = Path(value)
        if direct.exists():
            return direct
    matches = sorted(root.glob(fallback_glob))
    return matches[0] if matches else None


def validate_root(root: Path) -> dict:
    manifest_path = root / "manifest.json"
    must_exist(manifest_path, "manifest.json")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    if data.get("format") == "3dgs_ply":
        final_ply = resolve_entry(root, data.get("final_ply"), "*.ply")
        source_img = resolve_entry(root, data.get("source_image"), "source.*")
        qa_img = resolve_entry(root, data.get("qa_image"), "qa_*.png")
        if final_ply is None:
            raise FileNotFoundError("Missing primary 3DGS PLY file")
        must_exist(final_ply, "primary 3DGS PLY")
        variants_info = {}
        for name, info in (data.get("variants") or {}).items():
            v_file = resolve_entry(root, info.get("file"), f"*_{name}.ply")
            if v_file is None:
                raise FileNotFoundError(f"Missing variant PLY for '{name}'")
            must_exist(v_file, f"variant '{name}' PLY")
            variants_info[name] = {
                "file": v_file.name,
                "size_mb": round(v_file.stat().st_size / 1e6, 2),
                "gaussian_count": info.get("gaussian_count"),
            }
        return {
            "status": "PASS",
            "format": "3dgs_ply",
            "avatar_name": data.get("avatar") or data.get("avatar_name") or root.name,
            "engine": data.get("engine"),
            "model_name": data.get("model_name"),
            "source_image": source_img.name if source_img else None,
            "qa_image": qa_img.name if qa_img else None,
            "final_ply": final_ply.name,
            "final_mb": round(final_ply.stat().st_size / 1e6, 2),
            "variants": variants_info,
        }

    for key in ("pipeline", "texture_status"):
        if key not in data:
            raise RuntimeError(f"Missing '{key}' in manifest.json")
    if "seed" not in data and "selected_seed" not in data:
        raise RuntimeError("Missing 'seed' in manifest.json")

    shape_glb = resolve_entry(root, data.get("shape_glb"), "*_hunyuan_shape.glb")
    final_glb = resolve_entry(root, data.get("final_glb"), "*_hunyuan_textured.glb")
    source_img = resolve_entry(root, data.get("source_image"), "source.*")

    if shape_glb is None:
        raise FileNotFoundError("Missing shape GLB (*_hunyuan_shape.glb)")
    must_exist(shape_glb, "shape GLB")

    if data.get("texture_status") != "PASS":
        raise RuntimeError(
            f"Texture QA did not pass: texture_status={data.get('texture_status')} "
            f"({data.get('texture_error')})"
        )

    if final_glb is None or final_glb == shape_glb:
        raise RuntimeError(
            "texture_status is PASS but textured GLB is missing (bare mesh only)."
        )
    must_exist(final_glb, "textured GLB")

    return {
        "status": "PASS",
        "avatar_name": data.get("avatar_name", root.name),
        "pipeline": data.get("pipeline"),
        "runtime": data.get("runtime"),
        "texture_status": data.get("texture_status"),
        "source_image": source_img.name if source_img else None,
        "shape_glb": shape_glb.name,
        "shape_mb": round(shape_glb.stat().st_size / 1e6, 2),
        "final_glb": final_glb.name,
        "final_mb": round(final_glb.stat().st_size / 1e6, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a Hunyuan3D avatar delivery (.zip or folder).")
    parser.add_argument("--bundle", required=True, help="Path to *_hunyuan_delivery.zip or output folder")
    args = parser.parse_args()

    target = Path(args.bundle).resolve()
    must_exist(target, "bundle")

    cleanup_dir = None
    root = target
    if target.is_file() and target.suffix.lower() == ".zip":
        cleanup_dir = Path(tempfile.mkdtemp(prefix="avatar_validate_"))
        shutil.unpack_archive(str(target), str(cleanup_dir))
        entries = list(cleanup_dir.iterdir())
        root = entries[0] if len(entries) == 1 and entries[0].is_dir() else cleanup_dir

    try:
        summary = validate_root(root)
        print(json.dumps(summary, indent=2))
    finally:
        if cleanup_dir:
            shutil.rmtree(cleanup_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
