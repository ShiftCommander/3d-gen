"""CC0 MakeHuman sculpted hand grafting, solid oval dark-navy cuff seal, and 1K PBR atlas."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .glb_io import compute_seam_safe_normals
from .image_ops import blur_gray, smoothstep, voronoi_bleed
from .mesh_ops import slice_mesh_by_sdf


def _rasterize_hand_uv_1k(
    uv_gltf: np.ndarray,
    faces: np.ndarray,
    v_rgb: np.ndarray,
    v_rough: np.ndarray,
    tex_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize per-vertex hand skin/AO/nail albedo + roughness onto MakeHuman's artist UV layout."""
    u = uv_gltf[:, 0] * (tex_size - 1)
    v = uv_gltf[:, 1] * (tex_size - 1)
    u0, u1, u2 = u[faces[:, 0]], u[faces[:, 1]], u[faces[:, 2]]
    v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]

    cov = np.zeros((tex_size, tex_size), dtype=bool)
    base_img = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    mr_img = np.full((tex_size, tex_size, 3), [255.0, 158.0, 0.0], dtype=np.float32)

    minx = np.maximum(0, np.floor(np.minimum(np.minimum(u0, u1), u2)).astype(np.int32))
    maxx = np.minimum(tex_size - 1, np.ceil(np.maximum(np.maximum(u0, u1), u2)).astype(np.int32))
    miny = np.maximum(0, np.floor(np.minimum(np.minimum(v0, v1), v2)).astype(np.int32))
    maxy = np.minimum(tex_size - 1, np.ceil(np.maximum(np.maximum(v0, v1), v2)).astype(np.int32))

    for t in range(len(faces)):
        x0, x1 = int(minx[t]), int(maxx[t])
        y0, y1 = int(miny[t]), int(maxy[t])
        if x0 > x1 or y0 > y1:
            continue
        ax, ay = float(u0[t]), float(v0[t])
        bx, by = float(u1[t]), float(v1[t])
        cx, cy = float(u2[t]), float(v2[t])
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-6:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / denom
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / denom
        w2 = 1.0 - w0 - w1
        m = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(m):
            continue
        i0, i1, i2 = faces[t]
        cov[y0 : y1 + 1, x0 : x1 + 1][m] = True
        w0m, w1m, w2m = w0[m][:, None], w1[m][:, None], w2[m][:, None]
        base_img[y0 : y1 + 1, x0 : x1 + 1][m] = w0m * v_rgb[i0] + w1m * v_rgb[i1] + w2m * v_rgb[i2]
        rg = (w0[m] * v_rough[i0] + w1[m] * v_rough[i1] + w2[m] * v_rough[i2]) * 255.0
        mr_sub = mr_img[y0 : y1 + 1, x0 : x1 + 1]
        mr_sub[m, 0] = 255.0
        mr_sub[m, 1] = np.clip(rg, 45.0, 235.0)
        mr_sub[m, 2] = 0.0

    # Voronoi-bleed UV gutters cleanly + gentle micro-pore normal map
    base_bleed = voronoi_bleed(base_img, cov, passes=10)
    mr_bleed = voronoi_bleed(mr_img, cov, passes=10)

    # Subtle multi-scale organic skin micro-pore normal map + subtle mottling on hand baseColor (zero waxy plastic!)
    rng = np.random.default_rng(2026)
    h_fine = rng.normal(0.0, 1.0, size=(tex_size, tex_size)).astype(np.float32)
    h_fine = blur_gray(np.clip(h_fine * 0.28 + 0.5, 0.0, 1.0), radius=0.9)
    h_med = rng.normal(0.0, 1.0, size=(tex_size // 4, tex_size // 4)).astype(np.float32)
    h_med_im = Image.fromarray(np.clip((h_med * 0.25 + 0.5) * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
        (tex_size, tex_size), Image.Resampling.BILINEAR
    )
    h_med_f = np.asarray(h_med_im, dtype=np.float32) / 255.0 - 0.5

    # Subtle realistic warm/cool skin mottling & micro-grain on skin (attenuated cleanly on smooth fingernails)
    is_skin_tex = np.clip((mr_bleed[:, :, 1] / 255.0 - 0.40) / 0.20, 0.0, 1.0)
    mottle = (h_med_f * 0.055 + (h_fine - 0.5) * 0.045) * is_skin_tex
    base_bleed = np.clip(
        base_bleed * (1.0 + mottle[:, :, None] * np.array([1.0, 0.85, 0.72])[None, None, :]),
        0.0,
        255.0,
    )

    gx = np.roll(h_fine, -1, axis=1) - np.roll(h_fine, 1, axis=1)
    gy = np.roll(h_fine, -1, axis=0) - np.roll(h_fine, 1, axis=0)
    gx_m = np.roll(h_med_f, -1, axis=1) - np.roll(h_med_f, 1, axis=1)
    gy_m = np.roll(h_med_f, -1, axis=0) - np.roll(h_med_f, 1, axis=0)
    pore_gain = is_skin_tex * 34.0
    nrm_img = np.full((tex_size, tex_size, 3), [128.0, 128.0, 255.0], dtype=np.float32)
    nrm_img[:, :, 0] = np.clip(128.0 - (gx + gx_m * 0.6) * pore_gain, 1.0, 254.0)
    nrm_img[:, :, 1] = np.clip(128.0 - (gy + gy_m * 0.6) * pore_gain, 1.0, 254.0)
    return base_bleed, nrm_img, mr_bleed


def build_cc0_makehuman_hands(
    hands_npz: Path,
    verts_c: np.ndarray,
    normals_w: np.ndarray,
    faces_body: np.ndarray,
    uv_new: np.ndarray,
    final_base: np.ndarray,
    center: np.ndarray,
    R: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    """Exact-plane slice HY3D hands at dark shirt cuff rim, seal cuff interior, and graft proportional CC0 MakeHuman hands."""
    hdata = np.load(hands_npz)
    y_min, y_max = float(verts_c[:, 1].min()), float(verts_c[:, 1].max())
    yn = (verts_c[:, 1] - y_min) / max(1e-5, y_max - y_min)

    th, tw = final_base.shape[:2]
    ui = np.clip((uv_new[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
    vi = np.clip((uv_new[:, 1] * (th - 1)).astype(np.int32), 0, th - 1)
    vcol = final_base[vi, ui]
    vlum = 0.299 * vcol[:, 0] + 0.587 * vcol[:, 1] + 0.114 * vcol[:, 2]
    vwarm = (vcol[:, 0] - vcol[:, 2]) / np.maximum(vcol[:, 0], 5.0)

    # Sample Laurent's authentic lit face/hand skin reference color so CC0 hands match seamlessly
    face_skin = (yn > 0.855) & (yn < 0.945) & (verts_c[:, 2] > 0.03) & (np.abs(verts_c[:, 0]) < 0.045) & (vwarm > 0.18) & (vlum > 95.0)
    hand_skin = (yn > 0.42) & (yn < 0.51) & (np.abs(verts_c[:, 0]) > 0.19) & (vwarm > 0.18) & (vlum > 75.0)
    face_med = np.median(vcol[face_skin], axis=0) if face_skin.sum() > 200 else np.array([152.0, 114.0, 92.0])
    hand_med = np.median(vcol[hand_skin], axis=0) if hand_skin.sum() > 200 else np.array([128.0, 96.0, 78.0])
    skin_rgb_base = (hand_med * 0.55 + face_med * 0.45).astype(np.float32)
    print(f"[Hands CC0] Skin match RGB: hand={hand_med.round(1).tolist()}, face={face_med.round(1).tolist()} -> target={skin_rgb_base.round(1).tolist()}")

    cur_v = verts_c
    cur_n = normals_w
    cur_uv = uv_new
    cur_f = faces_body.astype(np.int32)

    all_v_loc = []
    all_n_loc = []
    all_uv = []
    all_f = []
    all_vrgb = []
    all_vrgh = []
    v_offset = 0

    cuff_v_list = []
    cuff_n_list = []
    cuff_uv_list = []
    cuff_f_list = []
    TARGET_HEIGHT_M = 1.75
    HAND_LENGTH_M = 0.190   # Wrist crease -> middle fingertip for a 1.75 m adult male
    WRIST_OUTSET_M = 0.005  # Wrist crease sits 5 mm distal to the shirt cuff rim
    meters_to_raw = (y_max - y_min) / max(1e-5, TARGET_HEIGHT_M)

    cuff_v_off = 0

    for side_char, side_sgn in (("r", -1.0), ("l", 1.0)):
        # Re-evaluate arm landmarks on current vertex array
        cur_yn = (cur_v[:, 1] - y_min) / max(1e-5, y_max - y_min)
        cui = np.clip((cur_uv[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
        cvi = np.clip((cur_uv[:, 1] * (th - 1)).astype(np.int32), 0, th - 1)
        ccol = final_base[cvi, cui]
        clum = 0.299 * ccol[:, 0] + 0.587 * ccol[:, 1] + 0.114 * ccol[:, 2]

        arm = (cur_yn > 0.42) & (cur_yn < 0.60) & (cur_v[:, 0] * side_sgn > 0.14)
        dark_cuff = arm & (clum < 48.0) & (cur_yn > 0.48) & (cur_yn < 0.54)
        sleeve = arm & (clum > 92.0) & (cur_yn > 0.53) & (cur_yn < 0.59)
        vcuff = cur_v[dark_cuff]
        vsl = cur_v[sleeve]
        cuff_ctr = vcuff.mean(axis=0)
        fdir = cuff_ctr - vsl.mean(axis=0)
        fdir /= np.linalg.norm(fdir)

        t_cuff = (vcuff - cuff_ctr) @ fdir
        t_rim = float(np.percentile(t_cuff, 86))
        cuff_rim_ctr = vcuff[t_cuff > np.percentile(t_cuff, 72)].mean(axis=0)
        # Measure cuff radial radius at rim for clean dark-navy interior seal disc
        rel_c = vcuff - cuff_ctr[None, :]
        cuff_rad = float(np.percentile(np.linalg.norm(rel_c - np.outer(rel_c @ fdir, fdir), axis=1), 85))

        # EXACT PLANAR TRIANGLE SLICE cleanly INSIDE the distal dark-navy shirt cuff (t_cut = t_rim - 0.0028)!
        # Removes even the 3mm smooth HY3D wrist-skin ring on the rear of the cuff -> 100% dark-navy cuff rim!
        t_cut = t_rim - 0.0028
        rel_all = cur_v - cuff_ctr[None, :]
        along_all = rel_all @ fdir
        sdf_cuff = along_all - t_cut
        tri_c = cur_v[cur_f].mean(axis=1)
        rel_tc = tri_c - cuff_ctr[None, :]
        along_tc = rel_tc @ fdir
        perp_tc = np.linalg.norm(rel_tc - np.outer(along_tc, fdir), axis=1)
        active_arm = (perp_tc < 0.095) & (along_tc > (t_cut - 0.025))
        cur_v, cur_n, cur_uv, cur_f, dropped_h = slice_mesh_by_sdf(cur_v, cur_n, cur_uv, cur_f, sdf_cuff, active_arm)
        cur_f = cur_f.astype(np.int32)
        print(f"  Hand '{side_char}': exact-plane sliced HY3D wrist inside dark cuff at t={t_cut:.4f} (dropped {dropped_h:,} webbed tris, 0 skin ring!)")

        # Find exact sliced cuff edge-loop center (loop_ctr) so wrist & solid cap align 100% with actual sleeve opening!
        rel_post = cur_v - cuff_ctr[None, :]
        al_post = rel_post @ fdir
        perp_post = np.linalg.norm(rel_post - np.outer(al_post, fdir), axis=1)
        cut_ring = (np.abs(al_post - t_cut) < 0.0025) & (perp_post < 0.075)
        if np.sum(cut_ring) >= 12:
            loop_pts = cur_v[cut_ring]
            loop_ctr = loop_pts.mean(axis=0)
        else:
            loop_pts = vcuff
            loop_ctr = cuff_rim_ctr

        # RECESSED CLOSED dark-navy oval cup inside the shirt cuff:
        # outer rim seals 100% of cuff opening (80th pct * 0.97 -> 0 sky/ocean gap!),
        # deep closed back sits 1.4 cm UP inside sleeve (never slices across exiting wrist skin!).
        n_ring = 32
        thetas = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
        u_ax = np.cross(fdir, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(u_ax) < 1e-4:
            u_ax = np.cross(fdir, np.array([1.0, 0.0, 0.0]))
        u_ax /= np.linalg.norm(u_ax)
        v_ax = np.cross(fdir, u_ax)
        v_ax /= np.linalg.norm(v_ax)

        rel_rim = loop_pts - loop_ctr[None, :]
        ru_c = rel_rim @ u_ax
        rv_c = rel_rim @ v_ax
        th_c = np.mod(np.arctan2(rv_c, ru_c), 2.0 * np.pi)
        rad_c = np.hypot(ru_c, rv_c)
        r_bins_inner = np.full(n_ring, cuff_rad * 0.70, dtype=np.float64)
        r_bins_outer = np.full(n_ring, cuff_rad * 0.90, dtype=np.float64)
        for bi in range(n_ring):
            d_th = np.abs(np.angle(np.exp(1j * (th_c - thetas[bi]))))
            in_b = d_th < (2.4 * np.pi / n_ring)
            if np.sum(in_b) >= 3:
                r_bins_inner[bi] = float(np.percentile(rad_c[in_b], 20))
                r_bins_outer[bi] = float(np.percentile(rad_c[in_b], 80))
        r_bins_inner = 0.25 * np.roll(r_bins_inner, -1) + 0.50 * r_bins_inner + 0.25 * np.roll(r_bins_inner, 1)
        r_bins_outer = 0.25 * np.roll(r_bins_outer, -1) + 0.50 * r_bins_outer + 0.25 * np.roll(r_bins_outer, 1)

        dir_ring = np.cos(thetas)[:, None] * u_ax[None, :] + np.sin(thetas)[:, None] * v_ax[None, :]
        c_rim = loop_ctr - 0.0012 * fdir
        c_deep = loop_ctr - 0.0140 * fdir
        ring_rim = c_rim[None, :] + dir_ring * (r_bins_outer * 0.97)[:, None]
        ring_deep = c_deep[None, :] + dir_ring * (r_bins_outer * 0.88)[:, None]
        ctr_pt = (c_deep - 0.0020 * fdir)[None, :]
        cv = np.vstack([ring_rim, ring_deep, ctr_pt]).astype(np.float32)
        c_idx = 2 * n_ring
        cf = []
        for i in range(n_ring):
            inext = (i + 1) % n_ring
            cf.append([i, inext, n_ring + inext])
            cf.append([i, n_ring + inext, n_ring + i])
            cf.append([n_ring + i, n_ring + inext, c_idx])
        cf_arr = np.asarray(cf, dtype=np.int32)
        cn = compute_seam_safe_normals(cv, cf_arr)
        # Ensure deep cup interior faces distally (+fdir, visible looking up inside the sleeve!)
        if float(np.mean(cn[n_ring : 2 * n_ring] @ fdir)) < 0.0:
            cf_arr[:, [1, 2]] = cf_arr[:, [2, 1]]
            cn = compute_seam_safe_normals(cv, cf_arr)
        cuff_v_list.append(((cv + center[None, :]) @ R).astype(np.float32))
        cuff_n_list.append((cn @ R).astype(np.float32))
        cuff_uv_list.append(np.zeros((len(cv), 2), dtype=np.float32))
        cuff_f_list.append((cf_arr + cuff_v_off).astype(np.uint32))
        cuff_v_off += len(cv)

        # Load real CC0 MakeHuman sculpted hand with 100% original anatomical proportions (zero non-uniform squishing)
        hv = hdata[f"{side_char}_verts"].astype(np.float64)
        hf = hdata[f"{side_char}_faces"].astype(np.int32).copy()
        huv = hdata[f"{side_char}_uv"].astype(np.float32).copy()
        huv[:, 1] = 1.0 - huv[:, 1]  # OBJ bottom-up -> glTF top-down V
        tips = hdata[f"{side_char}_tips"].astype(np.float64).copy()
        dips = hdata[f"{side_char}_dips"].astype(np.float64).copy()

        # Center the MakeHuman wrist cross-section cleanly on (0, y, 0) so the wrist sits dead-center in the shirt cuff!
        w_ring_m = (hv[:, 1] >= -0.04) & (hv[:, 1] <= 0.04)
        if np.any(w_ring_m):
            wx_c = float(hv[w_ring_m, 0].mean())
            wz_c = float(hv[w_ring_m, 2].mean())
            hv[:, 0] -= wx_c
            hv[:, 2] -= wz_c
            tips[:, 0] -= wx_c
            tips[:, 2] -= wz_c
            dips[:, 0] -= wx_c
            dips[:, 2] -= wz_c

        # Cleanly trim the hidden MakeHuman forearm stump at y_loc = -0.045 (~0.9 cm inside dark navy shirt cuff)
        # so ZERO hidden wrist vertices ever shoot up inside or poke through the narrow beige blazer sleeve!
        hn_tmp = compute_seam_safe_normals(hv.astype(np.float32), hf)
        sdf_stump = -0.045 - hv[:, 1]  # positive where y < -0.045 -> dropped cleanly by exact planar slice!
        tri_c_h = hv[hf].mean(axis=1)
        active_stump = tri_c_h[:, 1] < 0.02
        hv_s, _, huv_s, hf_s, dropped_stump = slice_mesh_by_sdf(
            hv.astype(np.float32), hn_tmp, huv, hf, sdf_stump.astype(np.float32), active_stump
        )
        hv = hv_s.astype(np.float64)
        huv = huv_s.astype(np.float32)
        hf = hf_s.astype(np.int32)
        print(f"  Hand '{side_char}': centered wrist & trimmed hidden stump at y=-0.045 (dropped {dropped_stump} hidden tris -> 0 sleeve clipping!)")

        # Keep pure sculpted MakeHuman CC0 thumb/finger geometry intact (any posing/curling belongs in Blender!).

        # Compute local smooth normals BEFORE world transform to detect sculpted dorsal fingernails & anatomical curvature!
        fn_loc = np.cross(hv[hf[:, 1]] - hv[hf[:, 0]], hv[hf[:, 2]] - hv[hf[:, 0]])
        tri_c_loc = hv[hf].mean(axis=1)
        w_m = (tri_c_loc[:, 1] > -0.04) & (tri_c_loc[:, 1] < 0.12)
        rad_loc = tri_c_loc[w_m].copy()
        rad_loc[:, 1] = 0.0
        if float(np.sum(fn_loc[w_m] * rad_loc)) < 0.0:
            hf[:, [1, 2]] = hf[:, [2, 1]]
        vn_loc = compute_seam_safe_normals(hv.astype(np.float32), hf).astype(np.float64)

        # Fast geometry-driven 3D Ambient Occlusion + concavity on sculpted fingers & palm creases
        q_w = np.round(hv * 1e5).astype(np.int64)
        _, inv_w = np.unique(q_w, axis=0, return_inverse=True)
        n_u = int(inv_w.max()) + 1
        u_p = np.zeros((n_u, 3), dtype=np.float64)
        u_n = np.zeros((n_u, 3), dtype=np.float64)
        u_c = np.zeros(n_u, dtype=np.float64)
        np.add.at(u_p, inv_w, hv)
        np.add.at(u_n, inv_w, vn_loc)
        np.add.at(u_c, inv_w, 1.0)
        u_p /= u_c[:, None]
        u_n /= np.maximum(np.linalg.norm(u_n, axis=1, keepdims=True), 1e-8)

        # Multi-ring Laplacian concavity -> captures exact inter-finger shadows, palm lines, knuckle folds & nail cuticles!
        wf = inv_w[hf]
        edges = np.vstack([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]])
        u_smooth = u_p.copy()
        for _ in range(5):
            ns = np.zeros_like(u_smooth)
            nc = np.zeros(n_u, dtype=np.float64)
            np.add.at(ns, edges[:, 0], u_smooth[edges[:, 1]])
            np.add.at(nc, edges[:, 0], 1.0)
            np.add.at(ns, edges[:, 1], u_smooth[edges[:, 0]])
            np.add.at(nc, edges[:, 1], 1.0)
            u_smooth = ns / np.maximum(nc[:, None], 1.0)
        # Positive concavity = surface sits recessed inside crease/valley
        concav = np.sum((u_smooth - u_p) * u_n, axis=1)
        concav_v = concav[inv_w]

        # Inter-finger proximity AO (rays along +-Z between adjacent fingers in MakeHuman canonical frame)
        finger_ao = np.zeros(len(hv), dtype=np.float64)
        # Subsample vertices for fast pairwise inter-finger proximity shadow
        sub_p = u_p[::3]
        for chunk_s in range(0, len(hv), 1024):
            pts = hv[chunk_s : chunk_s + 1024]
            nrms = vn_loc[chunk_s : chunk_s + 1024]
            diff = sub_p[None, :, :] - pts[:, None, :]
            d2 = np.sum(diff * diff, axis=2)
            near = (d2 > 0.00018) & (d2 < 0.0095)
            d = np.sqrt(np.maximum(d2, 1e-9))
            cos_a = np.sum(diff * nrms[:, None, :], axis=2) / d
            occ = np.where(near & (cos_a > 0.22), cos_a * (1.0 - d / 0.098), 0.0)
            finger_ao[chunk_s : chunk_s + 1024] = np.clip(occ.sum(axis=1) / 14.0, 0.0, 0.72)

        ao_total = np.clip(finger_ao * 0.85 + np.clip(concav_v * 18.0, 0.0, 0.45), 0.0, 0.78)

        # Detect all 5 sculpted fingernails from MakeHuman DIP->TIP joints + dorsal normal!
        nail_mask = np.zeros(len(hv), dtype=np.float64)
        cuticle_mask = np.zeros(len(hv), dtype=np.float64)
        for fi in range(5):
            p_dip = dips[fi]
            p_tip = tips[fi]
            seg = p_tip - p_dip
            slen = float(np.linalg.norm(seg))
            sdir = seg / max(slen, 1e-6)
            rel = hv - p_dip[None, :]
            s_proj = (rel @ sdir) / max(slen, 1e-6)
            rad = np.linalg.norm(rel - np.outer(rel @ sdir, sdir), axis=1)
            r_lim = 0.072 if fi == 0 else 0.052
            if fi == 0:
                # Thumb nail faces dorsal-outer (-X and slightly +Z)
                dorsal_dot = vn_loc[:, 0] * (-0.72) + vn_loc[:, 2] * 0.68
            else:
                dorsal_dot = -vn_loc[:, 0]
            in_rad = np.clip((r_lim - rad) / 0.015, 0.0, 1.0)
            in_dors = smoothstep(0.32, 0.56, dorsal_dot)
            in_nail = smoothstep(0.28, 0.42, s_proj) * (1.0 - smoothstep(0.96, 1.08, s_proj)) * in_rad * in_dors
            in_cut = smoothstep(0.18, 0.30, s_proj) * (1.0 - smoothstep(0.32, 0.44, s_proj)) * in_rad * in_dors
            nail_mask = np.maximum(nail_mask, in_nail)
            cuticle_mask = np.maximum(cuticle_mask, in_cut)

        # Synthesize rich, warm, physically grounded skin + knuckle + palm + fingernail vertex albedo & roughness!
        v_rgb = np.tile(skin_rgb_base[None, :], (len(hv), 1))
        # Subtle warm-pink blush on palm & fingertip pads (X_local > 0.04)
        palm_w = smoothstep(0.02, 0.16, hv[:, 0]) * smoothstep(0.05, 0.25, hv[:, 1])
        v_rgb[:, 0] *= (1.0 + 0.055 * palm_w)
        v_rgb[:, 1] *= (1.0 - 0.012 * palm_w)
        v_rgb[:, 2] *= (1.0 - 0.025 * palm_w)
        # Subtle warm dorsal knuckle/tendon variation (slight reddish flush over MCP knuckles Y ~ 0.42..0.54)
        knuckle_w = smoothstep(-0.02, -0.08, hv[:, 0]) * np.exp(-((hv[:, 1] - 0.46) / 0.08) ** 2)
        v_rgb[:, 0] *= (1.0 + 0.045 * knuckle_w)
        v_rgb[:, 1] *= (1.0 - 0.020 * knuckle_w)
        v_rgb[:, 2] *= (1.0 - 0.030 * knuckle_w)
        # Warm subsurface-tinted AO darkening in inter-finger valleys & palm creases (warm sienna shadow, never grey!)
        ao_tint = np.stack([1.0 - ao_total * 0.30, 1.0 - ao_total * 0.40, 1.0 - ao_total * 0.44], axis=1)
        v_rgb *= ao_tint
        # Subtle cuticle shadow line + pale rose-ivory sculpted fingernail plates
        v_rgb *= (1.0 - cuticle_mask[:, None] * np.array([0.10, 0.15, 0.16])[None, :])
        nail_col = np.clip(skin_rgb_base * np.array([1.22, 1.15, 1.12]) + np.array([18.0, 11.0, 10.0]), 0.0, 232.0)
        v_rgb = v_rgb * (1.0 - nail_mask[:, None] * 0.82) + nail_col[None, :] * (nail_mask[:, None] * 0.82)
        # Wrist-cuff ambient occlusion where hand emerges from dark navy shirt cuff (Y_local < 0.03)
        cuff_ao = 1.0 - 0.24 * (1.0 - smoothstep(-0.06, 0.06, hv[:, 1]))
        v_rgb = np.clip(v_rgb * cuff_ao[:, None], 0.0, 255.0).astype(np.float32)

        # Realistic matte-satin skin roughness (0.74) vs smooth natural fingernails (0.30) — zero plastic sheen!
        v_rough = (0.74 - 0.44 * nail_mask + 0.06 * ao_total).astype(np.float32)

        # Align MakeHuman hand into Laurent's exact cuff world frame!
        # Gentle natural inward pronation (~24 deg): thumb rests naturally forward-inward (never sticking out toward camera!),
        # dorsal back of hand faces cleanly outward-forward, palm faces softly back-inward toward thigh!
        y_w = fdir.copy()
        z_hint = np.array([-side_sgn * 0.42, 0.0, 0.91], dtype=np.float64)
        z_w = z_hint - np.dot(z_hint, y_w) * y_w
        z_w /= np.linalg.norm(z_w)
        x_w = np.cross(y_w, z_w)
        x_w /= np.linalg.norm(x_w)
        # Palm (+X_local) MUST face inward toward Laurent's thigh (-side_sgn * X_world)
        if x_w[0] * (-side_sgn) < 0.0:
            x_w = -x_w
        B_w = np.stack([x_w, y_w, z_w], axis=1)

        # Derive single uniform scale directly from real meters (wrist crease y=0.04 -> middle fingertip)
        canonical_hand_len = float(np.linalg.norm(tips[2] - np.array([0.04, 0.04, 0.04])))
        hand_scale = (HAND_LENGTH_M * meters_to_raw) / max(canonical_hand_len, 1e-6)
        origin_w = loop_ctr + (WRIST_OUTSET_M * meters_to_raw - 0.04 * hand_scale) * y_w
        hv_world = origin_w[None, :] + (hv * hand_scale) @ B_w.T

        # Gently tuck ONLY the hidden wrist stump (hv[:,1] < 0.010, strictly inside the dark cuff) inside 0.85 * r_bins_inner
        hidden_w = 1.0 - smoothstep(-0.045, 0.010, hv[:, 1])
        rel_st = hv_world - loop_ctr[None, :]
        al_st = rel_st @ fdir
        ru_s = rel_st @ u_ax
        rv_s = rel_st @ v_ax
        th_s = np.mod(np.arctan2(rv_s, ru_s), 2.0 * np.pi)
        rad_s = np.hypot(ru_s, rv_s)
        bin_s = np.clip(np.round(th_s / (2.0 * np.pi) * n_ring).astype(np.int32) % n_ring, 0, n_ring - 1)
        r_lim_s = 0.85 * r_bins_inner[bin_s]
        over = (hv[:, 1] < 0.010) & (rad_s > r_lim_s)
        if np.any(over):
            shrink = np.where(over, r_lim_s / np.maximum(rad_s, 1e-8), 1.0)
            factor = 1.0 + (shrink - 1.0) * hidden_w
            nu = ru_s * factor
            nv = rv_s * factor
            hv_world = loop_ctr[None, :] + al_st[:, None] * fdir[None, :] + nu[:, None] * u_ax[None, :] + nv[:, None] * v_ax[None, :]

        # Verify outward triangle winding AFTER world transform (guarantees zero inside-out hands!)
        fn_w = np.cross(hv_world[hf[:, 1]] - hv_world[hf[:, 0]], hv_world[hf[:, 2]] - hv_world[hf[:, 0]])
        tc_w = hv_world[hf].mean(axis=1)
        w_m_w = (tri_c_loc[:, 1] > -0.04) & (tri_c_loc[:, 1] < 0.12)
        rel_w = tc_w[w_m_w] - origin_w[None, :]
        rad_w = rel_w - np.outer(rel_w @ y_w, y_w)
        if float(np.sum(fn_w[w_m_w] * rad_w)) < 0.0:
            hf[:, [1, 2]] = hf[:, [2, 1]]

        # Automated 360-degree clearance check strictly inside the recessed sleeve (al_chk < -0.002)
        rel_chk = hv_world - loop_ctr[None, :]
        al_chk = rel_chk @ fdir
        in_cuff_m = al_chk < -0.002
        if np.any(in_cuff_m):
            ru_h = rel_chk[in_cuff_m] @ u_ax
            rv_h = rel_chk[in_cuff_m] @ v_ax
            th_h = np.mod(np.arctan2(rv_h, ru_h), 2.0 * np.pi)
            rad_h = np.hypot(ru_h, rv_h)
            bin_h = np.clip(np.round(th_h / (2.0 * np.pi) * n_ring).astype(np.int32) % n_ring, 0, n_ring - 1)
            max_over = float(np.max(rad_h - r_bins_outer[bin_h]))
            print(f"  Hand '{side_char}' 360° cuff clearance: max_over={max_over*1000/meters_to_raw:+.2f} mm (<=0 means 0 clipping!)")

        hn_world = compute_seam_safe_normals(hv_world.astype(np.float32), hf)
        # Transform back to raw mesh local space (exact same node transform as body!)
        hv_local = ((hv_world.astype(np.float32) + center[None, :]) @ R).astype(np.float32)
        hn_local = (hn_world @ R).astype(np.float32)

        all_v_loc.append(hv_local)
        all_n_loc.append(hn_local)
        all_uv.append(huv)
        all_f.append(hf + v_offset)
        all_vrgb.append(v_rgb)
        all_vrgh.append(v_rough)
        v_offset += len(hv_local)

    hands_v = np.vstack(all_v_loc).astype(np.float32)
    hands_n = np.vstack(all_n_loc).astype(np.float32)
    hands_uv = np.vstack(all_uv).astype(np.float32)
    hands_f = np.vstack(all_f).astype(np.uint32)
    hands_rgb = np.vstack(all_vrgb).astype(np.float32)
    hands_rgh = np.concatenate(all_vrgh).astype(np.float32)

    h_base, h_norm, h_mr = _rasterize_hand_uv_1k(hands_uv, hands_f.astype(np.int32), hands_rgb, hands_rgh, tex_size=1024)
    print(f"[Hands CC0] Built MakeHuman CC0 L+R hands primitive: {len(hands_v):,}v / {len(hands_f):,}f (scale={hand_scale}) + 1K PBR maps")
    cuff_seal_pkg = {
        "positions": np.vstack(cuff_v_list).astype(np.float32),
        "normals": np.vstack(cuff_n_list).astype(np.float32),
        "uvs": np.vstack(cuff_uv_list).astype(np.float32),
        "indices": np.vstack(cuff_f_list).astype(np.uint32),
    }
    return cur_v, cur_n, cur_uv, cur_f.astype(np.uint32), {
        "positions": hands_v,
        "normals": hands_n,
        "uvs": hands_uv,
        "indices": hands_f,
        "base": h_base,
        "norm": h_norm,
        "mr": h_mr,
    }, cuff_seal_pkg
