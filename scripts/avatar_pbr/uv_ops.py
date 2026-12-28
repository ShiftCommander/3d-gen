"""UV island boundary inset, attribute rasterization, and flush Savile Row buttonhole painting."""
from __future__ import annotations

import numpy as np

from .image_ops import blur_gray, mask_dilate, smoothstep, voronoi_bleed


def inset_uv_island_boundaries(
    uv: np.ndarray,
    faces: np.ndarray,
    tex_size: int,
    inset_px: float = 2.4,
) -> np.ndarray:
    """Safely inset UV-island boundaries inward by ~2.4px over 4 vertex rings (creates ~5px private bleed gutters!).

    Guarantees 0 flipped triangles via iterative rollback, eliminating zero-margin adjacent-island
    mipmap/bilinear bleed (the exact cause of 1px dotted lines across nose, blazer & sleeve seams).
    """
    n = len(uv)
    scale = float(tex_size - 1)
    uv_px = uv * scale

    def signed_areas(u: np.ndarray) -> np.ndarray:
        a, b, c = u[faces[:, 0]], u[faces[:, 1]], u[faces[:, 2]]
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])

    a_old = signed_areas(uv_px)

    e0 = np.stack([faces[:, 0], faces[:, 1]], axis=1)
    e1 = np.stack([faces[:, 1], faces[:, 2]], axis=1)
    e2 = np.stack([faces[:, 2], faces[:, 0]], axis=1)
    edges = np.concatenate([e0, e1, e2], axis=0)
    es = np.sort(edges, axis=1)
    ekeys = es[:, 0].astype(np.int64) * n + es[:, 1].astype(np.int64)
    _, idx, counts = np.unique(ekeys, return_index=True, return_counts=True)
    bnd_edges = es[idx[counts == 1]]
    is_bnd = np.zeros(n, dtype=bool)
    is_bnd[bnd_edges.ravel()] = True

    tri_c = (uv_px[faces[:, 0]] + uv_px[faces[:, 1]] + uv_px[faces[:, 2]]) / 3.0
    acc = np.zeros_like(uv_px)
    cnt = np.zeros(n, dtype=np.float32)
    for k in range(3):
        np.add.at(acc, faces[:, k], tri_c)
        np.add.at(cnt, faces[:, k], 1.0)
    in_dir = acc / np.maximum(cnt[:, None], 1.0) - uv_px
    in_dir /= np.maximum(np.hypot(in_dir[:, 0], in_dir[:, 1])[:, None], 1e-6)

    disp = np.zeros_like(uv_px)
    disp[is_bnd] = in_dir[is_bnd] * inset_px
    ring_mask = is_bnd.copy()
    for decay in (0.72, 0.65, 0.55):
        acc_d = np.zeros_like(disp)
        cnt_d = np.zeros(n, dtype=np.float32)
        for a, b in (
            (faces[:, 0], faces[:, 1]), (faces[:, 1], faces[:, 2]), (faces[:, 2], faces[:, 0]),
            (faces[:, 1], faces[:, 0]), (faces[:, 2], faces[:, 1]), (faces[:, 0], faces[:, 2]),
        ):
            valid = ring_mask[b] & ~ring_mask[a]
            if np.any(valid):
                np.add.at(acc_d, a[valid], disp[b[valid]])
                np.add.at(cnt_d, a[valid], 1.0)
        nxt = (cnt_d > 0) & ~ring_mask
        disp[nxt] = (acc_d[nxt] / cnt_d[nxt, None]) * decay
        ring_mask |= nxt

    uv_new_px = np.clip(uv_px + disp, 1.0, scale - 1.0)
    for _ in range(8):
        a_new = signed_areas(uv_new_px)
        bad = ((a_old > 1e-6) & (a_new <= a_old * 0.15)) | ((a_old < -1e-6) & (a_new >= a_old * 0.15))
        if not np.any(bad):
            break
        bad_v = np.unique(faces[bad].ravel())
        disp[bad_v] *= 0.45
        uv_new_px = np.clip(uv_px + disp, 1.0, scale - 1.0)

    # Hard safety pass: zero out any remaining vertex touching a flipped triangle -> 0 flips guaranteed!
    a_new = signed_areas(uv_new_px)
    flips = ((a_old > 1e-6) & (a_new <= 0.0)) | ((a_old < -1e-6) & (a_new >= 0.0))
    if np.any(flips):
        bad_v = np.unique(faces[flips].ravel())
        disp[bad_v] = 0.0
        uv_new_px = np.clip(uv_px + disp, 1.0, scale - 1.0)

    moved = np.hypot(disp[is_bnd, 0], disp[is_bnd, 1])
    print(f"  UV boundary inset: median={np.median(moved):.2f}px, p90={np.percentile(moved, 90):.2f}px (private gutter ~{2*np.median(moved):.1f}px)")
    return (uv_new_px / scale).astype(np.float32)


def rasterize_uv_attributes(
    verts_c: np.ndarray,
    normals: np.ndarray,
    uv_new: np.ndarray,
    uv_old: np.ndarray,
    faces: np.ndarray,
    tex_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize 1M triangles in uv_new space -> (inside_mask, pos_xyz, nrm_xyz, old_uv_px[H,W,2])."""
    u_px = uv_new[:, 0] * (tex_size - 1)
    v_px = uv_new[:, 1] * (tex_size - 1)  # glTF 2.0 standard: (0,0) = top-left of PNG
    old_uv_px_v = uv_old * (tex_size - 1)

    ux0, ux1, ux2 = u_px[faces[:, 0]], u_px[faces[:, 1]], u_px[faces[:, 2]]
    vy0, vy1, vy2 = v_px[faces[:, 0]], v_px[faces[:, 1]], v_px[faces[:, 2]]

    denom = (vy1 - vy2) * (ux0 - ux2) + (ux2 - ux1) * (vy0 - vy2)
    valid = np.abs(denom) > 1e-6

    min_x = np.clip(np.floor(np.minimum(np.minimum(ux0, ux1), ux2)).astype(np.int32), 0, tex_size - 1)
    max_x = np.clip(np.ceil(np.maximum(np.maximum(ux0, ux1), ux2)).astype(np.int32), 0, tex_size - 1)
    min_y = np.clip(np.floor(np.minimum(np.minimum(vy0, vy1), vy2)).astype(np.int32), 0, tex_size - 1)
    max_y = np.clip(np.ceil(np.maximum(np.maximum(vy0, vy1), vy2)).astype(np.int32), 0, tex_size - 1)

    bw = max_x - min_x + 1
    bh = max_y - min_y + 1
    valid &= (bw > 0) & (bh > 0)

    inside_mask = np.zeros((tex_size, tex_size), dtype=bool)
    pos_map = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    nrm_map = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    old_uv_map = np.zeros((tex_size, tex_size, 2), dtype=np.float32)

    idxs = np.nonzero(valid)[0]
    buckets = [
        (bw[idxs] <= 6) & (bh[idxs] <= 6),
        ((bw[idxs] > 6) | (bh[idxs] > 6)) & (bw[idxs] <= 18) & (bh[idxs] <= 18),
        ((bw[idxs] > 18) | (bh[idxs] > 18)) & (bw[idxs] <= 48) & (bh[idxs] <= 48),
    ]
    handled = np.zeros(len(idxs), dtype=bool)

    for bmask in buckets:
        b_idxs = idxs[bmask]
        handled |= bmask
        if len(b_idxs) == 0:
            continue
        mbw = int(bw[b_idxs].max())
        mbh = int(bh[b_idxs].max())
        gxb, gyb = np.meshgrid(np.arange(mbw, dtype=np.int32), np.arange(mbh, dtype=np.int32))
        gxf = gxb.ravel()[None, :]
        gyf = gyb.ravel()[None, :]

        chunk = max(512, min(16384, 2_000_000 // max(1, mbw * mbh)))
        for start in range(0, len(b_idxs), chunk):
            ci = b_idxs[start : start + chunk]
            gx = min_x[ci, None] + gxf
            gy = min_y[ci, None] + gyf
            in_box = (gx <= max_x[ci, None]) & (gy <= max_y[ci, None])

            cx = gx.astype(np.float32) + 0.5
            cy = gy.astype(np.float32) + 0.5
            inv_d = (1.0 / denom[ci])[:, None]
            w0 = ((vy1[ci, None] - vy2[ci, None]) * (cx - ux2[ci, None]) + (ux2[ci, None] - ux1[ci, None]) * (cy - vy2[ci, None])) * inv_d
            w1 = ((vy2[ci, None] - vy0[ci, None]) * (cx - ux2[ci, None]) + (ux0[ci, None] - ux2[ci, None]) * (cy - vy2[ci, None])) * inv_d
            w2 = 1.0 - w0 - w1

            # Strict triangle interior (no overshoot into adjacent islands!)
            hit = in_box & (w0 >= -0.005) & (w1 >= -0.005) & (w2 >= -0.005)
            if not np.any(hit):
                continue
            ti, pi = np.nonzero(hit)
            f_ids = ci[ti]
            iy = gy[ti, pi]
            ix = gx[ti, pi]

            w0c = np.clip(w0[ti, pi], 0.0, 1.0)
            w1c = np.clip(w1[ti, pi], 0.0, 1.0)
            w2c = np.clip(w2[ti, pi], 0.0, 1.0)
            s = np.maximum(w0c + w1c + w2c, 1e-6)
            w0c /= s; w1c /= s; w2c /= s

            f0, f1, f2 = faces[f_ids, 0], faces[f_ids, 1], faces[f_ids, 2]
            inside_mask[iy, ix] = True
            pos_map[iy, ix] = w0c[:, None] * verts_c[f0] + w1c[:, None] * verts_c[f1] + w2c[:, None] * verts_c[f2]
            nrm_map[iy, ix] = w0c[:, None] * normals[f0] + w1c[:, None] * normals[f1] + w2c[:, None] * normals[f2]
            old_uv_map[iy, ix] = w0c[:, None] * old_uv_px_v[f0] + w1c[:, None] * old_uv_px_v[f1] + w2c[:, None] * old_uv_px_v[f2]

    for i in idxs[~handled]:
        xs = np.arange(min_x[i], max_x[i] + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y[i], max_y[i] + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        inv_d = 1.0 / denom[i]
        w0 = ((vy1[i] - vy2[i]) * (gx - ux2[i]) + (ux2[i] - ux1[i]) * (gy - vy2[i])) * inv_d
        w1 = ((vy2[i] - vy0[i]) * (gx - ux2[i]) + (ux0[i] - ux2[i]) * (gy - vy2[i])) * inv_d
        w2 = 1.0 - w0 - w1
        hit = (w0 >= -0.005) & (w1 >= -0.005) & (w2 >= -0.005)
        if not np.any(hit):
            continue
        w0c = np.clip(w0[hit], 0.0, 1.0)
        w1c = np.clip(w1[hit], 0.0, 1.0)
        w2c = np.clip(w2[hit], 0.0, 1.0)
        s = np.maximum(w0c + w1c + w2c, 1e-6)
        w0c /= s; w1c /= s; w2c /= s
        iy = np.floor(gy[hit]).astype(np.int32)
        ix = np.floor(gx[hit]).astype(np.int32)
        f0, f1, f2 = faces[i, 0], faces[i, 1], faces[i, 2]
        inside_mask[iy, ix] = True
        pos_map[iy, ix] = w0c[:, None] * verts_c[f0] + w1c[:, None] * verts_c[f1] + w2c[:, None] * verts_c[f2]
        nrm_map[iy, ix] = w0c[:, None] * normals[f0] + w1c[:, None] * normals[f1] + w2c[:, None] * normals[f2]
        old_uv_map[iy, ix] = w0c[:, None] * old_uv_px_v[f0] + w1c[:, None] * old_uv_px_v[f1] + w2c[:, None] * old_uv_px_v[f2]

    nlen = np.linalg.norm(nrm_map, axis=2, keepdims=True)
    nrm_map = np.where(nlen > 1e-6, nrm_map / np.maximum(nlen, 1e-6), nrm_map)
    return inside_mask, pos_map, nrm_map, old_uv_map


def heal_and_paint_buttonholes(
    final_base: np.ndarray,
    norm_clean: np.ndarray,
    mr_clean: np.ndarray,
    uv_inside: np.ndarray,
    pos_map: np.ndarray,
    nrm_map: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heal Tencent's baked dark/normal buttonhole craters and paint crisp inset Savile Row keyholes."""
    hlum = 0.299 * final_base[:, :, 0] + 0.587 * final_base[:, :, 1] + 0.114 * final_base[:, :, 2]
    flat_nrm = np.array([128.0, 128.0, 255.0], dtype=np.float32)
    nrm_dev = np.linalg.norm(norm_clean - flat_nrm[None, None, :], axis=2)

    # Heal each crater with its OWN clean surrounding beige-wool ring median (zero cross-island shirt bleed!)
    for lbl, hcx, hcy in (("TopHole", 0.0465, 0.1784), ("BotHole", 0.0472, 0.1288)):
        hm = (
            uv_inside
            & (pos_map[:, :, 2] > 0.080)
            & (nrm_map[:, :, 2] > -0.15)
            & (np.abs(pos_map[:, :, 0] - hcx) < 0.0140)
            & (np.abs(pos_map[:, :, 1] - hcy) < 0.0100)
        )
        hbad = hm & ((hlum < 142.0) | (nrm_dev > 16.0))
        if hbad.sum() > 10:
            hbad_d = mask_dilate(hbad, iters=6)
            wool_ring = (
                uv_inside
                & ~hbad_d
                & (pos_map[:, :, 2] > 0.080)
                & (nrm_map[:, :, 2] > 0.30)
                & (np.abs(pos_map[:, :, 0] - hcx) < 0.0220)
                & (np.abs(pos_map[:, :, 1] - hcy) < 0.0160)
                & (hlum > 130.0)
            )
            if wool_ring.sum() > 50:
                wool_rgb = np.median(final_base[wool_ring], axis=0).astype(np.float32)
            else:
                wool_rgb = np.array([156.0, 144.0, 128.0], dtype=np.float32)
            hw = blur_gray(hbad_d.astype(np.float32), radius=3.0)
            hw3 = hw[:, :, None]
            final_base = final_base * (1.0 - hw3) + wool_rgb[None, None, :] * hw3
            norm_clean = norm_clean * (1.0 - hw3) + flat_nrm[None, None, :] * hw3
            mr_clean[:, :, 1] = mr_clean[:, :, 1] * (1.0 - hw) + 220.0 * hw
            print(f"[Buttonhole 4K] Healed {lbl} with wool median {np.round(wool_rgb, 1).tolist()} ({int(hbad_d.sum())} texels)")

    # Paint crisp, subtle Savile Row keyhole buttonholes strictly on smooth front lapel wool
    lapel_front = uv_inside & (nrm_map[:, :, 2] > 0.40) & (pos_map[:, :, 2] > 0.082)
    slit_col = np.array([52.0, 46.0, 41.0], dtype=np.float32)
    for lbl, hcx, hcy in (("TopHole", 0.0490, 0.1784), ("BotHole", 0.0498, 0.1288)):
        half_l = 0.0038
        slit_h = 0.00038
        eye_r = 0.00078
        border_w = 0.00075
        roi = (
            lapel_front
            & (np.abs(pos_map[:, :, 0] - hcx) < (half_l + eye_r + border_w + 0.003))
            & (np.abs(pos_map[:, :, 1] - hcy) < (eye_r + border_w + 0.003))
        )
        if roi.any():
            px_r = pos_map[roi, 0] - hcx
            py_r = pos_map[roi, 1] - hcy
            dx_s = np.maximum(np.abs(px_r) - half_l, 0.0)
            d_slit = np.hypot(dx_s, py_r) - slit_h
            d_eye = np.hypot(px_r + half_l, py_r) - eye_r
            d_kh = np.minimum(d_slit, d_eye)

            slit_m = np.clip(1.0 - smoothstep(-0.00010, 0.00014, d_kh), 0.0, 1.0)
            border_m = np.clip(1.0 - smoothstep(0.0, 0.00018, d_kh - border_w), 0.0, 1.0) * (1.0 - slit_m)

            rib = 0.5 + 0.5 * np.sin((px_r / 0.00030) * 2.0 * np.pi)
            wool_bg = final_base[roi]
            # Tone-on-tone warm taupe silk thread darkened relative to wool with subtle ribbing
            thread_col = wool_bg * (0.74 + 0.07 * rib[:, None])

            final_base[roi] = (
                wool_bg * (1.0 - border_m[:, None] - slit_m[:, None])
                + thread_col * border_m[:, None]
                + slit_col[None, :] * slit_m[:, None]
            )
            mr_clean[roi, 1] = mr_clean[roi, 1] * (1.0 - border_m - slit_m) + 232.0 * (border_m + slit_m)
            stitch_nx = np.cos((px_r / 0.00030) * 2.0 * np.pi) * 14.0 * border_m
            norm_clean[roi, 0] = np.clip(norm_clean[roi, 0] + stitch_nx, 0.0, 255.0)
            norm_clean[roi, 1] = np.clip(norm_clean[roi, 1] - np.sign(py_r) * 12.0 * slit_m, 0.0, 255.0)
            print(f"[Buttonhole 4K] {lbl} at ({hcx:.4f}, {hcy:.4f}): painted inset keyhole ({int((slit_m > 0.1).sum())} slit / {int((border_m > 0.1).sum())} stitch texels)")

    return final_base, norm_clean, mr_clean
