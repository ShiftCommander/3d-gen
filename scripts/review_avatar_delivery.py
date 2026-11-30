#!/usr/bin/env python3
"""Inspect an avatar delivery bundle (.zip, .glb, .ply, or folder) and optionally open it in the local 3D Studio."""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import shutil
import socketserver
import tempfile
import webbrowser
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def find_first(paths: list[Path]) -> Path | None:
    for p in paths:
        if p and p.exists():
            return p
    return None


def summarize_bundle(bundle_root: Path) -> dict:
    manifest_path = find_first([bundle_root / "manifest.json"])
    manifest = read_json(manifest_path) if manifest_path else {}

    def from_manifest(key: str, glob_pat: str) -> Path | None:
        val = manifest.get(key)
        cands = []
        if val:
            cands.append(bundle_root / Path(val).name)
        cands.extend(sorted(bundle_root.glob(glob_pat)))
        return find_first(cands)

    is_ply_bundle = manifest.get("format") == "3dgs_ply" or bool(list(bundle_root.glob("*.ply")))
    if is_ply_bundle:
        final_ply = from_manifest("final_ply", "*.ply")
        source_img = from_manifest("source_image", "source.*")
        qa_img = from_manifest("qa_image", "qa_*.png")
        notes: list[str] = []
        if not manifest_path:
            notes.append("manifest.json missing")
        if not source_img:
            notes.append("source.png missing (reference comparison unavailable)")
        status = "PASS" if final_ply else "FAIL"
        if not final_ply:
            notes.append("No PLY Gaussian Splat model found")
        return {
            "status": status,
            "avatar_name": manifest.get("avatar") or manifest.get("avatar_name") or bundle_root.name,
            "pipeline": manifest.get("model_name") or manifest.get("engine") or "LHM++",
            "format": "3dgs_ply",
            "pose_mode": manifest.get("pose_mode"),
            "primary_variant": manifest.get("primary_variant"),
            "variants": manifest.get("variants"),
            "files": {
                "manifest": manifest_path.name if manifest_path else None,
                "source_image": source_img.name if source_img else None,
                "qa_image": qa_img.name if qa_img else None,
                "final_ply": final_ply.name if final_ply else None,
                "final_mb": round(final_ply.stat().st_size / 1e6, 2) if final_ply else None,
            },
            "notes": notes,
        }

    final_glb = from_manifest("final_glb", "*_hunyuan_textured.glb")
    shape_glb = from_manifest("shape_glb", "*_hunyuan_shape.glb")
    if not final_glb and not shape_glb:
        final_glb = find_first(sorted(bundle_root.glob("*.glb")))
    source_img = from_manifest("source_image", "source.*")

    notes: list[str] = []
    if not manifest_path:
        notes.append("manifest.json missing")
    if not source_img:
        notes.append("source.png missing (reference comparison unavailable)")

    texture_status = manifest.get("texture_status")
    if not final_glb and not shape_glb:
        status = "FAIL"
        notes.append("No GLB model found")
    elif texture_status == "PASS" and final_glb and final_glb != shape_glb:
        status = "PASS"
    elif texture_status:
        status = "FAIL"
        notes.append(f"Texture status is {texture_status}: {manifest.get('texture_error')}")
    else:
        status = "UNKNOWN"

    return {
        "status": status,
        "avatar_name": manifest.get("avatar_name") or bundle_root.name,
        "pipeline": manifest.get("pipeline"),
        "runtime": manifest.get("runtime"),
        "seed": manifest.get("seed"),
        "texture_status": texture_status,
        "texture_error": manifest.get("texture_error"),
        "shape_faces": manifest.get("shape_faces"),
        "final_faces": manifest.get("final_faces"),
        "elapsed_seconds": manifest.get("elapsed_seconds"),
        "files": {
            "manifest": manifest_path.name if manifest_path else None,
            "source_image": source_img.name if source_img else None,
            "final_glb": final_glb.name if final_glb else None,
            "final_mb": round(final_glb.stat().st_size / 1e6, 2) if final_glb else None,
            "shape_glb": shape_glb.name if shape_glb else None,
            "shape_mb": round(shape_glb.stat().st_size / 1e6, 2) if shape_glb else None,
        },
        "notes": notes,
    }


def serve_studio(viewer_dir: Path, bundle_file: Path | None, port: int, open_browser: bool = True) -> None:
    class StudioHandler(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path: str) -> str:
            clean = path.split("?", 1)[0].split("#", 1)[0]
            if bundle_file and clean in ("/bundle.zip", "/bundle.glb", "/bundle.ply"):
                return str(bundle_file)
            return super().translate_path(path)

        def log_message(self, fmt: str, *args) -> None:
            pass

    handler = functools.partial(StudioHandler, directory=str(viewer_dir))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        actual_port = httpd.server_address[1]
        query = ""
        if bundle_file:
            ext = bundle_file.suffix.lower()
            query = f"?preload=/bundle{ext}&name={bundle_file.name}"
        url = f"http://127.0.0.1:{actual_port}/{query}"
        print(f"\n3D Avatar Studio -> {url}", flush=True)
        print("Ctrl+C pour arrêter le serveur.", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServeur arrêté.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Review an avatar delivery bundle (.zip, .glb, .ply, or folder).")
    parser.add_argument("--bundle", help="Path to *_delivery.zip, .glb, .ply, or extracted folder")
    parser.add_argument("--out-json", default="", help="Optional path to write JSON summary")
    parser.add_argument("--open", action="store_true", help="Open the local 3D Avatar Studio in your browser")
    parser.add_argument("--no-browser", action="store_true", help="Serve Studio without auto-opening browser")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port for --open (default: 8765)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    viewer_dir = repo_root / "viewer"

    bundle_path = Path(args.bundle).resolve() if args.bundle else None
    if bundle_path and not bundle_path.exists():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")

    cleanup_dir = None
    try:
        if bundle_path and bundle_path.suffix.lower() not in (".glb", ".ply"):
            bundle_root = bundle_path
            if bundle_path.is_file() and bundle_path.suffix.lower() == ".zip":
                cleanup_dir = Path(tempfile.mkdtemp(prefix="avatar_bundle_"))
                shutil.unpack_archive(str(bundle_path), str(cleanup_dir))
                entries = list(cleanup_dir.iterdir())
                bundle_root = entries[0] if len(entries) == 1 and entries[0].is_dir() else cleanup_dir

            report = summarize_bundle(bundle_root)
            text = json.dumps(report, indent=2)
            print(text)
            if args.out_json:
                Path(args.out_json).write_text(text + "\n", encoding="utf-8")

        if args.open:
            if not (viewer_dir / "index.html").exists():
                raise FileNotFoundError(f"Viewer not found at {viewer_dir / 'index.html'}")
            preload = bundle_path if (bundle_path and bundle_path.is_file()) else None
            serve_studio(viewer_dir, preload, args.port, open_browser=not args.no_browser)
    finally:
        if cleanup_dir:
            shutil.rmtree(cleanup_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
