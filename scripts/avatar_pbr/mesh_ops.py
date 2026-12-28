"""Mesh slicing, lapel vertical edge smoothing, and buttonhole crater smoothing."""
from __future__ import annotations

import numpy as np

from .glb_io import compute_seam_safe_normals


def slice_mesh_by_sdf(
    verts: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    sdf: np.ndarray,
    active_tri_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact edge-splitting mesh slicer along sdf(v)=0 inside active_tri_mask (keeps sdf<=0, drops sdf>0).

    Produces a razor-smooth curve/plane cut with ZERO sawtooth triangle staircases!
    """
    keep_direct = (~active_tri_mask) | np.all(sdf[faces] <= 0.0, axis=1)
    drop_direct = active_tri_mask & np.all(sdf[faces] > 0.0, axis=1)
    straddle = active_tri_mask & (~keep_direct) & (~drop_direct)
    strad_idx = np.nonzero(straddle)[0]
    if len(strad_idx) == 0:
        return verts, normals, uvs, faces[keep_direct].astype(np.uint32), int(drop_direct.sum())

    new_v_list: list[np.ndarray] = []
    new_n_list: list[np.ndarray] = []
    new_uv_list: list[np.ndarray] = []
    edge_cache: dict[tuple[int, int], int] = {}
    base_n = len(verts)

    def get_split_vert(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        hit = edge_cache.get(key)
        if hit is not None:
            return hit
        sa, sb = float(sdf[a]), float(sdf[b])
        t = sa / (sa - sb) if abs(sa - sb) > 1e-12 else 0.5
        t = max(0.0, min(1.0, t))
        p = verts[a] * (1.0 - t) + verts[b] * t
        n = normals[a] * (1.0 - t) + normals[b] * t
        nl = float(np.linalg.norm(n))
        if nl > 1e-8:
            n = n / nl
        u = uvs[a] * (1.0 - t) + uvs[b] * t
        idx = base_n + len(new_v_list)
        new_v_list.append(p.astype(np.float32))
        new_n_list.append(n.astype(np.float32))
        new_uv_list.append(u.astype(np.float32))
        edge_cache[key] = idx
        return idx

    extra_tris: list[list[int]] = []
    for fi in strad_idx:
        tri = faces[fi]
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        k0, k1, k2 = sdf[i0] <= 0.0, sdf[i1] <= 0.0, sdf[i2] <= 0.0
        n_keep = int(k0) + int(k1) + int(k2)
        if n_keep == 1:
            # Rotate triangle cyclically so kept vertex is first (preserves exact winding!)
            if k0:
                a, b, c = i0, i1, i2
            elif k1:
                a, b, c = i1, i2, i0
            else:
                a, b, c = i2, i0, i1
            ab = get_split_vert(a, b)
            ac = get_split_vert(a, c)
            extra_tris.append([a, ab, ac])
        elif n_keep == 2:
            # Rotate cyclically so dropped vertex is third (a, b kept; c dropped -> preserves exact winding!)
            if not k2:
                a, b, c = i0, i1, i2
            elif not k0:
                a, b, c = i1, i2, i0
            else:
                a, b, c = i2, i0, i1
            ac = get_split_vert(a, c)
            bc = get_split_vert(b, c)
            extra_tris.append([a, b, bc])
            extra_tris.append([a, bc, ac])

    out_v = np.vstack([verts, np.asarray(new_v_list, dtype=np.float32)]) if new_v_list else verts
    out_n = np.vstack([normals, np.asarray(new_n_list, dtype=np.float32)]) if new_n_list else normals
    out_uv = np.vstack([uvs, np.asarray(new_uv_list, dtype=np.float32)]) if new_uv_list else uvs
    kept_f = faces[keep_direct].astype(np.uint32)
    if extra_tris:
        out_f = np.vstack([kept_f, np.asarray(extra_tris, dtype=np.uint32)])
    else:
        out_f = kept_f
    return out_v, out_n, out_uv, out_f, int(drop_direct.sum())


def _taubin_smooth_masked(
    verts_c: np.ndarray,
    faces: np.ndarray,
    roi_mask: np.ndarray,
    free_mask: np.ndarray,
    lambdas: tuple[float, ...],
) -> tuple[np.ndarray, int]:
    """Volume-preserving welded Taubin smoothing restricted to `free_mask` inside `roi_mask`."""
    if not np.any(free_mask):
        return verts_c, 0
    f_near = faces[np.all(roi_mask[faces], axis=1)]
    if len(f_near) == 0:
        return verts_c, 0

    v_out = verts_c.copy()
    used_v = np.unique(f_near.ravel())
    q = np.round(v_out[used_v] * 1e4).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    n_u = int(inv.max()) + 1

    u_pos = np.zeros((n_u, 3), dtype=np.float64)
    u_cnt = np.zeros(n_u, dtype=np.float64)
    u_w = np.zeros(n_u, dtype=np.float64)
    np.add.at(u_pos, inv, v_out[used_v])
    np.add.at(u_cnt, inv, 1.0)
    np.add.at(u_w, inv, free_mask[used_v].astype(np.float64))
    u_pos /= u_cnt[:, None]

    g2l = np.full(len(v_out), -1, dtype=np.int32)
    g2l[used_v] = inv
    wf = g2l[f_near]
    edges = np.vstack([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]])
    deg = np.zeros(n_u, dtype=np.float64)
    np.add.at(deg, edges[:, 0], 1.0)
    np.add.at(deg, edges[:, 1], 1.0)
    w_col = ((u_w > 0) & (deg >= 1.0)).astype(np.float64)[:, None]
    deg = np.maximum(deg, 1.0)[:, None]

    for lam in lambdas:
        ns = np.zeros_like(u_pos)
        np.add.at(ns, edges[:, 0], u_pos[edges[:, 1]])
        np.add.at(ns, edges[:, 1], u_pos[edges[:, 0]])
        u_pos += lam * w_col * (ns / deg - u_pos)

    v_out[used_v] = u_pos[inv].astype(np.float32)
    return v_out, int(free_mask.sum())


def smooth_lapel_vertical_edges(verts_c: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Gentle volume-preserving Taubin smooth strictly along corrugated front vertical lapel rims."""
    y_min, y_max = float(verts_c[:, 1].min()), float(verts_c[:, 1].max())
    yn = (verts_c[:, 1] - y_min) / max(1e-5, y_max - y_min)
    lapel_edge = (
        (yn > 0.465) & (yn < 0.820)
        & (verts_c[:, 2] > 0.082)
        & (np.abs(verts_c[:, 0]) > 0.024) & (np.abs(verts_c[:, 0]) < 0.062)
    )
    for bx, by in ((-0.045, 0.179), (-0.049, 0.104), (0.0462, 0.1784), (0.0470, 0.1288)):
        lapel_edge &= ~((np.abs(verts_c[:, 0] - bx) < 0.015) & (np.abs(verts_c[:, 1] - by) < 0.014))
    if lapel_edge.sum() < 100:
        return verts_c
    near_m = (yn > 0.455) & (yn < 0.830) & (verts_c[:, 2] > 0.075) & (np.abs(verts_c[:, 0]) < 0.072)
    v_out, moved = _taubin_smooth_masked(verts_c, faces, near_m, lapel_edge, (0.42, -0.43, 0.38, -0.39, 0.34, -0.35))
    print(f"[Lapel] Taubin-smoothed vertical lapel edge ({moved:,} verts)")
    return v_out
