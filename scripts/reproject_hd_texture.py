#!/usr/bin/env python3
"""Re-project a full-resolution front reference photo onto a textured Hunyuan3D GLB UV atlas.

Uses pure NumPy + PIL + Trimesh (no CUDA/OpenCV required):
1. Computes seam-safe smooth normals across coincident 3D vertices.
2. Auto-aligns the 3D mesh front view to the source silhouette (maximizing IoU over FoV + scale + offset).
3. Rasterizes a front-view Z-buffer to prevent bleeding onto occluded/back geometry.
4. Re-projects crisp native pixels from the source image onto visible front-facing UV texels
   with smooth normal-based feathering into the 360° painted texture.
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageFilter


def extract_foreground_mask(img: Image.Image) -> np.ndarray:
    """Return float32 foreground mask in [0, 1] from RGBA alpha or RGB border flood-fill."""
    if img.mode == "RGBA":
        alpha = np.asarray(img.getchannel("A"), dtype=np.float32) / 255.0
        if alpha.min() < 0.5:
            return alpha

    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape
    corners = np.stack([rgb[0, 0], rgb[0, w - 1], rgb[h - 1, 0], rgb[h - 1, w - 1]], axis=0)
    bg_color = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=2)

    # Flood-fill background from image borders with adaptive threshold
    bg_like = dist < 28.0
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if bg_like[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if bg_like[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if bg_like[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if bg_like[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and bg_like[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    mask = (~visited).astype(np.float32)
    return mask


def compute_seam_safe_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted vertex normals shared across coincident UV-split vertices."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)

    # Hash quantized 3D positions so split UV vertices share smooth normals
    q = np.round(vertices * 1e4).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    n_unique = int(inv.max()) + 1

    acc = np.zeros((n_unique, 3), dtype=np.float64)
    for k in range(3):
        idx = inv[faces[:, k]]
        np.add.at(acc, idx, fn)

    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    acc /= np.maximum(norms, 1e-12)
    return acc[inv].astype(np.float32)


def project_points(
    verts: np.ndarray,
    fov_deg: float,
    cam_dist: float,
    scale: float,
    tx: float,
    ty: float,
    img_w: int,
    img_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D vertices (+Z towards camera, +Y up) into image pixel coords (px, py) and depth z."""
    x = verts[:, 0]
    y = verts[:, 1]
    z = verts[:, 2]

    if fov_deg > 1.0:
        d = np.maximum(cam_dist - z, 0.05)
        f = cam_dist / (2.0 * np.tan(np.deg2rad(fov_deg) * 0.5))
        # Normalized camera plane coords
        xn = (x / d) * f
        yn = (y / d) * f
    else:
        xn = x
        yn = y

    px = xn * scale + tx
    py = -yn * scale + ty
    return px, py, z


def rasterize_zbuffer(
    px: np.ndarray,
    py: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    w: int,
    h: int,
) -> np.ndarray:
    """Vectorized front Z-buffer (stores maximum z = closest to +Z camera)."""
    zbuf = np.full((h, w), -1e9, dtype=np.float32)

    x0, x1, x2 = px[faces[:, 0]], px[faces[:, 1]], px[faces[:, 2]]
    y0, y1, y2 = py[faces[:, 0]], py[faces[:, 1]], py[faces[:, 2]]
    z0, z1, z2 = z[faces[:, 0]], z[faces[:, 1]], z[faces[:, 2]]

    # Signed area in screen space
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    valid = np.abs(denom) > 1e-6

    min_x = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32), 0, w - 1)
    max_x = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32), 0, w - 1)
    min_y = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32), 0, h - 1)
    max_y = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32), 0, h - 1)

    bw = max_x - min_x + 1
    bh = max_y - min_y + 1
    valid &= (bw > 0) & (bh > 0)

    idxs = np.nonzero(valid)[0]
    if len(idxs) == 0:
        return zbuf

    # Fast path: batch small triangles (bw <= 24, bh <= 24)
    small_mask = (bw[idxs] <= 24) & (bh[idxs] <= 24)
    small_idxs = idxs[small_mask]
    large_idxs = idxs[~small_mask]

    if len(small_idxs) > 0:
        max_bw = int(bw[small_idxs].max())
        max_bh = int(bh[small_idxs].max())
        gx_base, gy_base = np.meshgrid(np.arange(max_bw, dtype=np.int32), np.arange(max_bh, dtype=np.int32))
        gx_flat = gx_base.ravel()[None, :]
        gy_flat = gy_base.ravel()[None, :]

        chunk = 4096
        for start in range(0, len(small_idxs), chunk):
            ci = small_idxs[start : start + chunk]
            gx = min_x[ci, None] + gx_flat
            gy = min_y[ci, None] + gy_flat
            in_box = (gx <= max_x[ci, None]) & (gy <= max_y[ci, None])

            cx = gx.astype(np.float32) + 0.5
            cy = gy.astype(np.float32) + 0.5

            inv_d = (1.0 / denom[ci])[:, None]
            w0 = ((y1[ci, None] - y2[ci, None]) * (cx - x2[ci, None]) + (x2[ci, None] - x1[ci, None]) * (cy - y2[ci, None])) * inv_d
            w1 = ((y2[ci, None] - y0[ci, None]) * (cx - x2[ci, None]) + (x0[ci, None] - x2[ci, None]) * (cy - y2[ci, None])) * inv_d
            w2 = 1.0 - w0 - w1

            inside = in_box & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue
            t_idx, p_idx = np.nonzero(inside)
            zf = w0[t_idx, p_idx] * z0[ci[t_idx]] + w1[t_idx, p_idx] * z1[ci[t_idx]] + w2[t_idx, p_idx] * z2[ci[t_idx]]
            np.maximum.at(zbuf, (gy[t_idx, p_idx], gx[t_idx, p_idx]), zf)

    for i in large_idxs:
        xs = np.arange(min_x[i], max_x[i] + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y[i], max_y[i] + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        inv_d = 1.0 / denom[i]
        w0 = ((y1[i] - y2[i]) * (gx - x2[i]) + (x2[i] - x1[i]) * (gy - y2[i])) * inv_d
        w1 = ((y2[i] - y0[i]) * (gx - x2[i]) + (x0[i] - x2[i]) * (gy - y2[i])) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        zf = w0[inside] * z0[i] + w1[inside] * z1[i] + w2[inside] * z2[i]
        iy = np.floor(gy[inside]).astype(np.int32)
        ix = np.floor(gx[inside]).astype(np.int32)
        zbuf[iy, ix] = np.maximum(zbuf[iy, ix], zf)

    return zbuf


def fit_camera_alignment(
    verts: np.ndarray,
    faces: np.ndarray,
    src_mask: np.ndarray,
) -> dict:
    """Align mesh front view (+Z) to the foreground silhouette of the source photo via IoU maximization."""
    src_h, src_w = src_mask.shape
    ys, xs = np.nonzero(src_mask > 0.5)
    if len(xs) == 0:
        raise RuntimeError("Empty foreground mask in source image.")

    # Downscale mask to 256px max side for fast IoU optimization
    s_factor = 256.0 / max(src_h, src_w)
    dw = max(32, int(round(src_w * s_factor)))
    dh = max(32, int(round(src_h * s_factor)))
    mask_small = np.asarray(
        Image.fromarray((src_mask * 255).astype(np.uint8)).resize((dw, dh), Image.Resampling.BILINEAR)
    ) > 127

    sy_min, sy_max = ys.min(), ys.max()
    sx_min, sx_max = xs.min(), xs.max()
    src_cx = (sx_min + sx_max) * 0.5
    src_cy = (sy_min + sy_max) * 0.5
    src_bh = max(1.0, float(sy_max - sy_min))

    cam_dist = float(np.max(verts[:, 1]) - np.min(verts[:, 1])) * 2.2
    best = {"iou": -1.0, "fov": 0.0, "scale": 1.0, "tx": src_cx, "ty": src_cy, "cam_dist": cam_dist}

    # Coarse search over FoV (ortho + typical portrait FoVs)
    for fov in (0.0, 20.0, 35.0, 45.0, 55.0):
        px0, py0, _ = project_points(verts, fov, cam_dist, 1.0, 0.0, 0.0, src_w, src_h)
        m_bh = max(1e-4, float(py0.max() - py0.min()))
        m_cx = (px0.min() + px0.max()) * 0.5
        m_cy = (py0.min() + py0.max()) * 0.5
        base_scale = src_bh / m_bh
        base_tx = src_cx - m_cx * base_scale
        base_ty = src_cy - m_cy * base_scale

        for ds in (0.96, 0.99, 1.0, 1.01, 1.04):
            sc = base_scale * ds
            tx = src_cx - m_cx * sc
            ty = src_cy - m_cy * sc
            px, py, z = project_points(verts, fov, cam_dist, sc * s_factor, tx * s_factor, ty * s_factor, dw, dh)
            zb = rasterize_zbuffer(px, py, z, faces, dw, dh)
            mesh_mask = zb > -1e8
            inter = np.logical_and(mesh_mask, mask_small).sum()
            union = np.logical_or(mesh_mask, mask_small).sum()
            iou = float(inter) / max(1.0, float(union))
            if iou > best["iou"]:
                best = {"iou": iou, "fov": fov, "scale": sc, "tx": tx, "ty": ty, "cam_dist": cam_dist}

    # Local fine refinement around best (scale, tx, ty)
    for step_px, step_sc in ((8.0, 0.015), (3.0, 0.006), (1.0, 0.002)):
        improved = True
        while improved:
            improved = False
            for dtx, dty, dsc in (
                (step_px, 0, 0), (-step_px, 0, 0),
                (0, step_px, 0), (0, -step_px, 0),
                (0, 0, step_sc), (0, 0, -step_sc),
            ):
                sc = best["scale"] * (1.0 + dsc)
                tx = best["tx"] + dtx
                ty = best["ty"] + dty
                px, py, z = project_points(
                    verts, best["fov"], cam_dist, sc * s_factor, tx * s_factor, ty * s_factor, dw, dh
                )
                zb = rasterize_zbuffer(px, py, z, faces, dw, dh)
                mesh_mask = zb > -1e8
                inter = np.logical_and(mesh_mask, mask_small).sum()
                union = np.logical_or(mesh_mask, mask_small).sum()
                iou = float(inter) / max(1.0, float(union))
                if iou > best["iou"] + 1e-5:
                    best.update({"iou": iou, "scale": sc, "tx": tx, "ty": ty})
                    improved = True
                    break

    return best


def sample_bilinear(img_arr: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Bilinear sample HxWxC float32 image at float pixel coords (px, py)."""
    h, w = img_arr.shape[:2]
    x = np.clip(px, 0.0, w - 1.001)
    y = np.clip(py, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0

    if img_arr.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]

    c00 = img_arr[y0, x0]
    c10 = img_arr[y0, x1]
    c01 = img_arr[y1, x0]
    c11 = img_arr[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def reproject_hd_onto_glb(
    glb_path: Path,
    source_path: Path,
    out_glb_path: Path,
    tex_size: int = 2048,
    debug_dir: Path | None = None,
) -> dict:
    loaded = trimesh.load(glb_path, force="scene")
    if not loaded.geometry:
        raise RuntimeError(f"No mesh geometry in {glb_path}")

    mesh_name = next(iter(loaded.geometry.keys()))
    mesh = loaded.geometry[mesh_name]
    if getattr(mesh.visual, "uv", None) is None:
        raise RuntimeError("Mesh has no UV coordinates; cannot re-project HD texture.")

    mat = mesh.visual.material
    base_tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if base_tex is None:
        raise RuntimeError("Mesh material has no baseColorTexture.")

    base_tex = base_tex.convert("RGB")
    if base_tex.size != (tex_size, tex_size):
        base_tex = base_tex.resize((tex_size, tex_size), Image.Resampling.LANCZOS)
    atlas = np.asarray(base_tex, dtype=np.float32)

    src_img = Image.open(source_path)
    src_mask = extract_foreground_mask(src_img)
    # Slightly erode silhouette edge so background halo pixels never project onto rim edges
    eroded_pil = Image.fromarray((src_mask * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))
    eroded_pil = eroded_pil.filter(ImageFilter.GaussianBlur(radius=1.5))
    src_alpha = np.asarray(eroded_pil, dtype=np.float32) / 255.0
    src_rgb = np.asarray(src_img.convert("RGB"), dtype=np.float32)
    src_h, src_w = src_rgb.shape[:2]

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    uv = np.asarray(mesh.visual.uv, dtype=np.float32)
    normals = compute_seam_safe_normals(verts, faces)

    # Fit camera alignment on front silhouette
    align = fit_camera_alignment(verts, faces, src_mask)
    px, py, z = project_points(
        verts, align["fov"], align["cam_dist"], align["scale"], align["tx"], align["ty"], src_w, src_h
    )
    zbuf = rasterize_zbuffer(px, py, z, faces, src_w, src_h)
    depth_span = max(1e-4, float(z.max() - z.min()))
    z_eps = 0.018 * depth_span

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        overlay = src_rgb.copy()
        mesh_sil = zbuf > -1e8
        overlay[mesh_sil] = overlay[mesh_sil] * 0.65 + np.array([40.0, 220.0, 120.0]) * 0.35
        Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(debug_dir / "alignment_overlay.png")

    # Rasterize UV triangles directly into the 2048x2048 atlas
    # Note: glTF/trimesh UV v=0 is bottom, v=1 is top -> image row y = (1 - v) * (tex_size - 1)
    u_px = uv[:, 0] * (tex_size - 1)
    v_px = (1.0 - uv[:, 1]) * (tex_size - 1)

    ux0, ux1, ux2 = u_px[faces[:, 0]], u_px[faces[:, 1]], u_px[faces[:, 2]]
    vy0, vy1, vy2 = v_px[faces[:, 0]], v_px[faces[:, 1]], v_px[faces[:, 2]]
    nz = normals[:, 2]

    # Skip triangles whose all 3 vertices face away from the camera
    tri_front = (nz[faces[:, 0]] > 0.15) | (nz[faces[:, 1]] > 0.15) | (nz[faces[:, 2]] > 0.15)
    denom = (vy1 - vy2) * (ux0 - ux2) + (ux2 - ux1) * (vy0 - vy2)
    valid = tri_front & (np.abs(denom) > 1e-6)

    min_x = np.clip(np.floor(np.minimum(np.minimum(ux0, ux1), ux2)).astype(np.int32), 0, tex_size - 1)
    max_x = np.clip(np.ceil(np.maximum(np.maximum(ux0, ux1), ux2)).astype(np.int32), 0, tex_size - 1)
    min_y = np.clip(np.floor(np.minimum(np.minimum(vy0, vy1), vy2)).astype(np.int32), 0, tex_size - 1)
    max_y = np.clip(np.ceil(np.maximum(np.maximum(vy0, vy1), vy2)).astype(np.int32), 0, tex_size - 1)

    bw = max_x - min_x + 1
    bh = max_y - min_y + 1
    valid &= (bw > 0) & (bh > 0)

    proj_rgb = np.zeros_like(atlas)
    proj_w = np.zeros((tex_size, tex_size), dtype=np.float32)

    idxs = np.nonzero(valid)[0]
    small_mask = (bw[idxs] <= 24) & (bh[idxs] <= 24)
    small_idxs = idxs[small_mask]
    large_idxs = idxs[~small_mask]

    def apply_samples(iy, ix, w0, w1, w2, f0, f1, f2):
        s_px = w0 * px[f0] + w1 * px[f1] + w2 * px[f2]
        s_py = w0 * py[f0] + w1 * py[f1] + w2 * py[f2]
        s_z = w0 * z[f0] + w1 * z[f1] + w2 * z[f2]
        s_nz = w0 * nz[f0] + w1 * nz[f1] + w2 * nz[f2]

        in_img = (s_px >= 0) & (s_px < src_w - 1) & (s_py >= 0) & (s_py < src_h - 1) & (s_nz > 0.25)
        if not np.any(in_img):
            return
        iy, ix = iy[in_img], ix[in_img]
        s_px, s_py, s_z, s_nz = s_px[in_img], s_py[in_img], s_z[in_img], s_nz[in_img]

        # Visibility check against front Z-buffer
        zi_x = np.clip(np.round(s_px).astype(np.int32), 0, src_w - 1)
        zi_y = np.clip(np.round(s_py).astype(np.int32), 0, src_h - 1)
        vis = s_z >= (zbuf[zi_y, zi_x] - z_eps)
        if not np.any(vis):
            return
        iy, ix = iy[vis], ix[vis]
        s_px, s_py, s_nz = s_px[vis], s_py[vis], s_nz[vis]

        a = sample_bilinear(src_alpha, s_px, s_py)
        weight = smoothstep(0.28, 0.68, s_nz) * a
        keep = weight > 0.02
        if not np.any(keep):
            return
        iy, ix, s_px, s_py, weight = iy[keep], ix[keep], s_px[keep], s_py[keep], weight[keep]
        rgb_vals = sample_bilinear(src_rgb, s_px, s_py)

        # Keep strongest front-facing sample per texel
        cur = proj_w[iy, ix]
        better = weight > cur
        if np.any(better):
            proj_w[iy[better], ix[better]] = weight[better]
            proj_rgb[iy[better], ix[better]] = rgb_vals[better]

    if len(small_idxs) > 0:
        max_bw = int(bw[small_idxs].max())
        max_bh = int(bh[small_idxs].max())
        gx_base, gy_base = np.meshgrid(np.arange(max_bw, dtype=np.int32), np.arange(max_bh, dtype=np.int32))
        gx_flat = gx_base.ravel()[None, :]
        gy_flat = gy_base.ravel()[None, :]

        chunk = 2048
        for start in range(0, len(small_idxs), chunk):
            ci = small_idxs[start : start + chunk]
            gx = min_x[ci, None] + gx_flat
            gy = min_y[ci, None] + gy_flat
            in_box = (gx <= max_x[ci, None]) & (gy <= max_y[ci, None])

            cx = gx.astype(np.float32) + 0.5
            cy = gy.astype(np.float32) + 0.5
            inv_d = (1.0 / denom[ci])[:, None]
            w0 = ((vy1[ci, None] - vy2[ci, None]) * (cx - ux2[ci, None]) + (ux2[ci, None] - ux1[ci, None]) * (cy - vy2[ci, None])) * inv_d
            w1 = ((vy2[ci, None] - vy0[ci, None]) * (cx - ux2[ci, None]) + (ux0[ci, None] - ux2[ci, None]) * (cy - vy2[ci, None])) * inv_d
            w2 = 1.0 - w0 - w1

            # Slightly expanded triangle tolerance (-0.01) prevents 1px seam cracks between UV triangles
            inside = in_box & (w0 >= -0.01) & (w1 >= -0.01) & (w2 >= -0.01)
            if not np.any(inside):
                continue
            t_idx, p_idx = np.nonzero(inside)
            f_ids = ci[t_idx]
            apply_samples(
                gy[t_idx, p_idx],
                gx[t_idx, p_idx],
                np.clip(w0[t_idx, p_idx], 0.0, 1.0),
                np.clip(w1[t_idx, p_idx], 0.0, 1.0),
                np.clip(w2[t_idx, p_idx], 0.0, 1.0),
                faces[f_ids, 0],
                faces[f_ids, 1],
                faces[f_ids, 2],
            )

    for i in large_idxs:
        xs = np.arange(min_x[i], max_x[i] + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y[i], max_y[i] + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        inv_d = 1.0 / denom[i]
        w0 = ((vy1[i] - vy2[i]) * (gx - ux2[i]) + (ux2[i] - ux1[i]) * (gy - vy2[i])) * inv_d
        w1 = ((vy2[i] - vy0[i]) * (gx - ux2[i]) + (ux0[i] - ux2[i]) * (gy - vy2[i])) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.01) & (w1 >= -0.01) & (w2 >= -0.01)
        if not np.any(inside):
            continue
        n_pix = int(inside.sum())
        apply_samples(
            np.floor(gy[inside]).astype(np.int32),
            np.floor(gx[inside]).astype(np.int32),
            np.clip(w0[inside], 0.0, 1.0),
            np.clip(w1[inside], 0.0, 1.0),
            np.clip(w2[inside], 0.0, 1.0),
            np.full(n_pix, faces[i, 0], dtype=np.int32),
            np.full(n_pix, faces[i, 1], dtype=np.int32),
            np.full(n_pix, faces[i, 2], dtype=np.int32),
        )

    # Match painted base texture overall brightness/color slightly toward source front region for seamless sides
    strong = proj_w > 0.7
    if strong.sum() > 500:
        src_mean = proj_rgb[strong].mean(axis=0)
        base_mean = atlas[strong].mean(axis=0)
        gain = np.clip(src_mean / np.maximum(base_mean, 10.0), 0.78, 1.28)
        atlas = np.clip(atlas * gain[None, None, :], 0.0, 255.0)

    # Blend HD projected pixels cleanly over the 360° base atlas
    w3 = proj_w[:, :, None]
    final_atlas = np.clip(w3 * proj_rgb + (1.0 - w3) * atlas, 0.0, 255.0).astype(np.uint8)
    final_img = Image.fromarray(final_atlas, mode="RGB")

    if debug_dir is not None:
        final_img.save(debug_dir / "atlas_reprojected.png")

    # Assign upgraded texture and seam-safe smooth vertex normals back to the mesh
    if hasattr(mat, "baseColorTexture"):
        mat.baseColorTexture = final_img
    elif hasattr(mat, "image"):
        mat.image = final_img
    mesh.vertex_normals = normals

    out_glb_path.parent.mkdir(parents=True, exist_ok=True)
    loaded.export(out_glb_path)

    return {
        "alignment_iou": round(align["iou"], 4),
        "alignment_fov": align["fov"],
        "projected_texels_pct": round(float((proj_w > 0.2).mean() * 100.0), 2),
        "tex_size": tex_size,
        "out_glb": str(out_glb_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-project HD front source photo onto a textured GLB UV atlas.")
    parser.add_argument("--glb", required=True, help="Input textured GLB")
    parser.add_argument("--source", required=True, help="High-res reference photo (PNG/RGBA)")
    parser.add_argument("--out-glb", required=True, help="Output GLB with HD frontal re-projection")
    parser.add_argument("--tex-size", type=int, default=2048, help="Output UV atlas resolution (default: 2048)")
    parser.add_argument("--debug-dir", default="", help="Optional directory for alignment/atlas debug PNGs")
    args = parser.parse_args()

    res = reproject_hd_onto_glb(
        Path(args.glb).resolve(),
        Path(args.source).resolve(),
        Path(args.out_glb).resolve(),
        tex_size=args.tex_size,
        debug_dir=Path(args.debug_dir).resolve() if args.debug_dir else None,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
