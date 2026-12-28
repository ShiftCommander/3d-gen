"""Silhouette alignment, upscaled face registration, NCC refinement, and front Z-buffer."""
from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image

from .image_ops import blur_gray, blur_rgb, keep_largest_component, mask_closing, mask_dilate, sample_bilinear


def extract_clean_fg_mask(img: Image.Image) -> np.ndarray:
    """Foreground mask robust to soft studio floor shadows near the bottom border."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape
    # Sample top-left, top-right, mid-left, mid-right (avoid floor shadow at bottom!)
    bg_samples = np.stack([rgb[4, 4], rgb[4, w - 5], rgb[h // 3, 4], rgb[h // 3, w - 5]], axis=0)
    bg_color = np.median(bg_samples, axis=0)

    dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=2)
    # Studio floor shadow is neutral grey (low chroma) and darker than bg, strictly in bottom 12%
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    lum = rgb.mean(axis=2)
    bg_lum = float(bg_color.mean())
    floor_shadow = (np.arange(h)[:, None] > int(h * 0.87)) & (chroma < 12.0) & (lum > bg_lum * 0.62)

    bg_like = (dist < 22.0) | floor_shadow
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

    fg = keep_largest_component(~visited)
    return fg.astype(np.float32)


def project_points(
    verts: np.ndarray,
    fov_deg: float,
    cam_dist: float,
    sx: float,
    sy: float,
    tx: float,
    ty: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    if fov_deg > 1.0:
        d = np.maximum(cam_dist - z, 0.05)
        f = cam_dist / (2.0 * np.tan(np.deg2rad(fov_deg) * 0.5))
        xn = (x / d) * f
        yn = (y / d) * f
    else:
        xn, yn = x, y
    return xn * sx + tx, -yn * sy + ty, z


def fit_body_alignment(verts_c: np.ndarray, src_mask: np.ndarray) -> dict:
    """Fast sub-pixel silhouette alignment using all 587k vertices splatted onto the source grid."""
    h, w = src_mask.shape
    fg = src_mask > 0.5
    ys, xs = np.nonzero(fg)
    src_cx = (xs.min() + xs.max()) * 0.5
    src_cy = (ys.min() + ys.max()) * 0.5
    src_bh = float(ys.max() - ys.min())
    cam_dist = float(verts_c[:, 1].max() - verts_c[:, 1].min()) * 2.4

    # Use all vertices + 1px dilation so silhouette is 100% solid (no pinholes!)
    vs = verts_c[::2]
    # Ignore narrow dark floor-contact shadow under soles when computing IoU
    eval_h = int(h * 0.935)
    fg_eval = fg[:eval_h, :]

    def eval_iou(fov: float, sx: float, sy: float, tx: float, ty: float) -> float:
        px, py, _ = project_points(vs, fov, cam_dist, sx, sy, tx, ty)
        ix = np.round(px).astype(np.int32)
        iy = np.round(py).astype(np.int32)
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < eval_h)
        mm = np.zeros((eval_h, w), dtype=bool)
        mm[iy[ok], ix[ok]] = True
        mm = mask_closing(mm, iters=2)
        inter = np.logical_and(mm, fg_eval).sum()
        union = np.logical_or(mm, fg_eval).sum()
        return float(inter) / max(1.0, float(union))

    best = {"iou": -1.0, "fov": 0.0, "sx": 1.0, "sy": 1.0, "tx": src_cx, "ty": src_cy, "cam_dist": cam_dist}
    for fov in (0.0, 12.0, 22.0, 32.0, 42.0):
        px0, py0, _ = project_points(vs, fov, cam_dist, 1.0, 1.0, 0.0, 0.0)
        m_bh = float(py0.max() - py0.min())
        m_cx = (px0.min() + px0.max()) * 0.5
        m_cy = (py0.min() + py0.max()) * 0.5
        base_sc = src_bh / max(m_bh, 1e-4)
        for ds in (0.98, 1.0, 1.02):
            sc = base_sc * ds
            tx = src_cx - m_cx * sc
            ty = src_cy - m_cy * sc
            iou = eval_iou(fov, sc, sc, tx, ty)
            if iou > best["iou"]:
                best = {"iou": iou, "fov": fov, "sx": sc, "sy": sc, "tx": tx, "ty": ty, "cam_dist": cam_dist}

    # Coordinate refinement (tx, ty, uniform scale, then fine aspect sx/sy)
    for step_px, step_sc in ((4.0, 0.01), (1.5, 0.004), (0.5, 0.0015)):
        improved = True
        while improved:
            improved = False
            for dtx, dty, dsx, dsy in (
                (step_px, 0, 0, 0), (-step_px, 0, 0, 0),
                (0, step_px, 0, 0), (0, -step_px, 0, 0),
                (0, 0, step_sc, step_sc), (0, 0, -step_sc, -step_sc),
                (0, 0, step_sc, 0), (0, 0, -step_sc, 0),
                (0, 0, 0, step_sc), (0, 0, 0, -step_sc),
            ):
                sx = best["sx"] * (1.0 + dsx)
                sy = best["sy"] * (1.0 + dsy)
                tx = best["tx"] + dtx
                ty = best["ty"] + dty
                iou = eval_iou(best["fov"], sx, sy, tx, ty)
                if iou > best["iou"] + 1e-5:
                    best.update({"iou": iou, "sx": sx, "sy": sy, "tx": tx, "ty": ty})
                    improved = True
                    break

    return best


def register_upscaled_face_to_concept(
    concept_rgb: np.ndarray,
    face_hi_rgb: np.ndarray,
    crop_box: tuple[int, int, int, int] = (330, 50, 520, 260),
) -> dict:
    """Find exact (sx, sy, ox, oy) mapping concept (px, py) -> face_hi (fx, fy) via NCC on facial features."""
    x0, y0, x1, y1 = crop_box
    cw, ch = x1 - x0, y1 - y0
    fh, fw = face_hi_rgb.shape[:2]

    # Central facial feature template (eyes, brows, nose, mouth - avoids background!)
    tx0, ty0 = int(cw * 0.22), int(ch * 0.28)
    tx1, ty1 = int(cw * 0.78), int(ch * 0.80)
    tpl = concept_rgb[y0 + ty0 : y0 + ty1, x0 + tx0 : x0 + tx1].mean(axis=2).astype(np.float32)
    tpl = (tpl - tpl.mean()) / (tpl.std() + 1e-6)
    th, tw = tpl.shape

    # Grid of concept pixel coords inside template
    gx, gy = np.meshgrid(
        np.arange(x0 + tx0, x0 + tx1, dtype=np.float32),
        np.arange(y0 + ty0, y0 + ty1, dtype=np.float32),
    )
    gx_f, gy_f = gx.ravel(), gy.ravel()
    hi_lum = face_hi_rgb.mean(axis=2).astype(np.float32)

    # Initial estimate: face_hi is 1:1 square centered on the 190x210 crop (height matches ~ch)
    s0 = fh / float(ch)
    ox0 = fw * 0.5 - (x0 + cw * 0.5) * s0
    oy0 = fh * 0.5 - (y0 + ch * 0.5) * s0

    def score(sx: float, sy: float, ox: float, oy: float) -> float:
        fx = gx_f * sx + ox
        fy = gy_f * sy + oy
        if fx.min() < 0 or fx.max() >= fw - 1 or fy.min() < 0 or fy.max() >= fh - 1:
            return -1.0
        samp = sample_bilinear(hi_lum, fx, fy).reshape(th, tw)
        samp = (samp - samp.mean()) / (samp.std() + 1e-6)
        return float((samp * tpl).mean())

    best = {"ncc": -1.0, "sx": s0, "sy": s0, "ox": ox0, "oy": oy0}
    for ds in np.linspace(0.86, 1.14, 15):
        s = s0 * ds
        ox = fw * 0.5 - (x0 + cw * 0.5) * s
        oy = fh * 0.5 - (y0 + ch * 0.5) * s
        for dox in (-24, -12, 0, 12, 24):
            for doy in (-24, -12, 0, 12, 24):
                sc = score(s, s, ox + dox, oy + doy)
                if sc > best["ncc"]:
                    best = {"ncc": sc, "sx": s, "sy": s, "ox": ox + dox, "oy": oy + doy}

    for step_px, step_sc in ((6.0, 0.015), (2.0, 0.005), (0.6, 0.0015)):
        improved = True
        while improved:
            improved = False
            for dox, doy, dsx, dsy in (
                (step_px, 0, 0, 0), (-step_px, 0, 0, 0),
                (0, step_px, 0, 0), (0, -step_px, 0, 0),
                (0, 0, step_sc, step_sc), (0, 0, -step_sc, -step_sc),
                (0, 0, step_sc, 0), (0, 0, -step_sc, 0),
                (0, 0, 0, step_sc), (0, 0, 0, -step_sc),
            ):
                sx = best["sx"] * (1.0 + dsx)
                sy = best["sy"] * (1.0 + dsy)
                ox = best["ox"] + dox
                oy = best["oy"] + doy
                sc = score(sx, sy, ox, oy)
                if sc > best["ncc"] + 1e-5:
                    best.update({"ncc": sc, "sx": sx, "sy": sy, "ox": ox, "oy": oy})
                    improved = True
                    break

    return best


def refine_head_projection_ncc(
    verts_c: np.ndarray,
    normals: np.ndarray,
    uv: np.ndarray,
    orig_basecolor: np.ndarray,
    concept_rgb: np.ndarray,
    body_align: dict,
) -> dict:
    """Refine sub-pixel head offset (dtx, dty, sx, sy) tightly on eyes, nose, mustache & lips."""
    h_span = float(verts_c[:, 1].max() - verts_c[:, 1].min())
    y_min = float(verts_c[:, 1].min())
    # Tight central facial landmark zone (eyes, brows, nose, mustache, lips — excludes hair/ears!)
    head_mask = (
        (verts_c[:, 1] > y_min + 0.862 * h_span)
        & (verts_c[:, 1] < y_min + 0.948 * h_span)
        & (np.abs(verts_c[:, 0]) < 0.048)
        & (normals[:, 2] > 0.32)
    )
    hv = verts_c[head_mask]
    huv = uv[head_mask]
    # Subsample to ~20k points for blazing-fast exact NCC
    if len(hv) > 20000:
        step = len(hv) // 20000
        hv = hv[::step]
        huv = huv[::step]

    ts = orig_basecolor.shape[0]
    u_px = np.clip(huv[:, 0] * (ts - 1), 0, ts - 1.001)
    v_px = np.clip(huv[:, 1] * (ts - 1), 0, ts - 1.001)  # glTF 2.0: v=0 is image top!
    # High-pass feature correlation (subtract smooth lighting so cheek shading NEVER drags alignment sideways!)
    orig_lum_full = orig_basecolor.mean(axis=2).astype(np.float32)
    orig_hp_full = orig_lum_full - blur_rgb(orig_basecolor, radius=18.0).mean(axis=2)
    baked_lum = sample_bilinear(orig_hp_full, u_px, v_px)
    baked_lum = (baked_lum - baked_lum.mean()) / (baked_lum.std() + 1e-6)

    concept_lum_raw = concept_rgb.mean(axis=2).astype(np.float32)
    concept_lum = concept_lum_raw - blur_rgb(concept_rgb, radius=8.0).mean(axis=2)
    ch, cw = concept_lum.shape

    px0, py0, _ = project_points(
        hv, body_align["fov"], body_align["cam_dist"], body_align["sx"], body_align["sy"], body_align["tx"], body_align["ty"]
    )
    hcx, hcy = float(px0.mean()), float(py0.mean())

    def eval_ncc(dx: float, dy: float, sx: float, sy: float) -> float:
        px = (px0 - hcx) * sx + hcx + dx
        py = (py0 - hcy) * sy + hcy + dy
        if px.min() < 0 or px.max() >= cw - 1 or py.min() < 0 or py.max() >= ch - 1:
            return -1.0
        samp = sample_bilinear(concept_lum, px, py)
        samp = (samp - samp.mean()) / (samp.std() + 1e-6)
        return float((samp * baked_lum).mean())

    best = {"ncc": eval_ncc(0, 0, 1.0, 1.0), "dx": 0.0, "dy": 0.0, "sx": 1.0, "sy": 1.0, "hcx": hcx, "hcy": hcy}
    for dx in np.linspace(-2.5, 2.5, 11):
        for dy in np.linspace(-2.5, 2.5, 11):
            sc = eval_ncc(dx, dy, 1.0, 1.0)
            if sc > best["ncc"]:
                best.update({"ncc": sc, "dx": float(dx), "dy": float(dy)})

    for step_px in (0.5, 0.2):
        improved = True
        while improved:
            improved = False
            for ddx, ddy in ((step_px, 0), (-step_px, 0), (0, step_px), (0, -step_px)):
                nx = float(np.clip(best["dx"] + ddx, -2.5, 2.5))
                ny = float(np.clip(best["dy"] + ddy, -2.5, 2.5))
                sc = eval_ncc(nx, ny, 1.0, 1.0)
                if sc > best["ncc"] + 1e-5:
                    best.update({"ncc": sc, "dx": nx, "dy": ny, "sx": 1.0, "sy": 1.0})
                    improved = True
                    break

    return best
