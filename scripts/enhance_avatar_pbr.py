#!/usr/bin/env python3
"""4K PBR repair + HD photo & upscaled face re-projection for high-poly Hunyuan3D GLBs.

Modularized orchestrator delegating GLB I/O, image ops, projection alignment, UV operations,
mesh smoothing/slicing, and CC0 MakeHuman hand grafting to `scripts/avatar_pbr/`.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from avatar_pbr.glb_io import compute_seam_safe_normals, quat_to_mat3, read_accessor, read_glb, write_glb
from avatar_pbr.hands_cc0 import build_cc0_makehuman_hands
from avatar_pbr.image_ops import (
    blur_gray,
    blur_rgb,
    mask_dilate,
    mask_erode,
    sample_bilinear,
    smoothstep,
    voronoi_bleed,
)
from avatar_pbr.mesh_ops import smooth_lapel_vertical_edges
from avatar_pbr.projection import (
    extract_clean_fg_mask,
    fit_body_alignment,
    project_points,
    refine_head_projection_ncc,
    register_upscaled_face_to_concept,
)
from avatar_pbr.uv_ops import heal_and_paint_buttonholes, inset_uv_island_boundaries, rasterize_uv_attributes


def enhance_glb(
    glb_path: Path,
    concept_path: Path,
    face_hi_path: Path | None,
    out_glb_path: Path,
    debug_dir: Path | None = None,
    cc0_hands_path: Path | None = None,
) -> dict:
    t0 = time.time()
    gltf, bin_data = read_glb(glb_path)
    prim = gltf["meshes"][0]["primitives"][0]
    verts_raw = read_accessor(gltf, bin_data, prim["attributes"]["POSITION"]).astype(np.float32)
    uv = read_accessor(gltf, bin_data, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
    faces = read_accessor(gltf, bin_data, prim["indices"]).astype(np.int32).reshape(-1, 3)

    # Apply scene node rotation so verts_world is Y-up facing +Z
    node = gltf["nodes"][0]
    rot_q = node.get("rotation")
    if rot_q:
        R = quat_to_mat3(rot_q)
        verts_world = verts_raw @ R.T
    else:
        R = np.eye(3, dtype=np.float32)
        verts_world = verts_raw.copy()

    center = (verts_world.min(axis=0) + verts_world.max(axis=0)) * 0.5
    verts_c = verts_world - center
    normals_world = compute_seam_safe_normals(verts_c, faces)

    # Extract original 4K PBR maps
    mat = gltf["materials"][0]
    idx_normal = mat["normalTexture"]["index"]
    idx_base = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    idx_mr = mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]

    def load_img(tex_idx: int) -> np.ndarray:
        img_idx = gltf["textures"][tex_idx]["source"]
        bv = gltf["bufferViews"][gltf["images"][img_idx]["bufferView"]]
        raw = bin_data[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32)

    norm_arr = load_img(idx_normal)
    base_arr = load_img(idx_base)
    mr_arr = load_img(idx_mr)
    tex_size = base_arr.shape[0]
    print(f"[1/6] Loaded GLB: {len(verts_raw):,} verts, {len(faces):,} tris, {tex_size}px PBR maps ({time.time()-t0:.1f}s)")

    # Align body to concept image
    concept_pil = Image.open(concept_path).convert("RGB")
    concept_rgb = np.asarray(concept_pil, dtype=np.float32)
    src_mask = extract_clean_fg_mask(concept_pil)
    body_align = fit_body_alignment(verts_c, src_mask)
    print(f"[2/6] Body alignment IoU={body_align['iou']:.4f}, fov={body_align['fov']}, sx={body_align['sx']:.1f}, sy={body_align['sy']:.1f} ({time.time()-t0:.1f}s)")

    # Refine head sub-pixel alignment against baked 3D face
    head_ref = refine_head_projection_ncc(verts_c, normals_world, uv, base_arr, concept_rgb, body_align)
    print(f"[2b/6] Head NCC refinement: ncc={head_ref['ncc']:.4f}, dx={head_ref['dx']:+.2f}px, dy={head_ref['dy']:+.2f}px, sx={head_ref['sx']:.4f}, sy={head_ref['sy']:.4f}")

    # Optional 1024px+ faithfully upscaled face registration
    face_hi_rgb = None
    face_reg = None
    if face_hi_path and face_hi_path.exists():
        face_hi_rgb = np.asarray(Image.open(face_hi_path).convert("RGB"), dtype=np.float32)
        face_reg = register_upscaled_face_to_concept(concept_rgb, face_hi_rgb)
        print(f"[2c/6] Upscaled face registered to concept: ncc={face_reg['ncc']:.4f}, sx={face_reg['sx']:.3f}, sy={face_reg['sy']:.3f}")

    # Inset UV island boundaries inward by ~2.4px -> creates ~5px private bleed gutters between ALL islands!
    t1 = time.time()
    uv_new = inset_uv_island_boundaries(uv, faces, tex_size, inset_px=2.4)
    uv_inside, pos_map, nrm_map, old_uv_map = rasterize_uv_attributes(verts_c, normals_world, uv_new, uv, faces, tex_size)
    print(f"[3/6] 4K UV inset + rasterized: coverage={uv_inside.mean()*100:.1f}% ({time.time()-t1:.1f}s)")

    # Remap all 3 original 4K PBR maps cleanly from uv_old -> uv_new (exact 1:1 barycentric resample!)
    iy_in, ix_in = np.nonzero(uv_inside)
    ou = old_uv_map[iy_in, ix_in, 0]
    ov = old_uv_map[iy_in, ix_in, 1]
    base_remap = np.zeros_like(base_arr)
    norm_remap = np.zeros_like(norm_arr)
    mr_remap = np.zeros_like(mr_arr)
    base_remap[iy_in, ix_in] = sample_bilinear(base_arr, ou, ov)
    norm_remap[iy_in, ix_in] = sample_bilinear(norm_arr, ou, ov)
    mr_remap[iy_in, ix_in] = sample_bilinear(mr_arr, ou, ov)

    # Erode 1px along remapped outer edges where islands are >3px wide (kills any residual Tencent border contamination!)
    eroded_1 = mask_erode(uv_inside, iters=1)
    tiny_islands = uv_inside & ~mask_dilate(eroded_1, iters=2)
    clean_orig_mask = eroded_1 | tiny_islands

    base_clean = voronoi_bleed(base_remap, clean_orig_mask, passes=6)
    norm_clean = voronoi_bleed(norm_remap, clean_orig_mask, passes=6)
    mr_valid = clean_orig_mask & (mr_remap[:, :, 1] > 45.0)
    mr_clean = voronoi_bleed(mr_remap, mr_valid, passes=6)

    # CRITICAL FIX: Detect & annihilate Tencent's baked 1px cyan/teal normal-map tile-seam spike lines!
    # (These cut straight through solid UV islands at y=1.0608 nose/cheeks/ears, y=0.5500 lower blazer & forearm sleeve!)
    y_min = float(verts_c[:, 1].min())
    y_max = float(verts_c[:, 1].max())
    y_norm = (pos_map[:, :, 1] - y_min) / max(1e-5, y_max - y_min)

    norm_ref = blur_rgb(norm_clean, radius=2.5)
    norm_jump = np.abs(norm_clean - norm_ref).max(axis=2)
    on_tile_plane = (np.abs(y_norm - 0.905) < 0.0055) | (np.abs(y_norm - 0.469) < 0.0085)
    on_sleeve = uv_inside & (y_norm > 0.485) & (y_norm < 0.80) & (np.abs(pos_map[:, :, 0]) > 0.135)
    norm_spikes = uv_inside & (
        (norm_jump > 23.0)
        | (on_tile_plane & (norm_jump > 10.0))
        | (on_sleeve & (norm_jump > 8.5))
    )
    if norm_spikes.sum() > 100:
        bad_n = mask_dilate(norm_spikes, iters=1)
        norm_clean = voronoi_bleed(norm_clean, uv_inside & ~bad_n, passes=6)
        print(f"[3b/6] Repaired {int(norm_spikes.sum()):,} baked 1px normal-map seam spike texels (incl. forearm sleeves)!")

    # Also softly heal 1px baseColor tile-seam lines, forearm diagonal UV seams & ear brightness step!
    base_ref = blur_rgb(base_clean, radius=2.5)
    base_jump = np.abs(base_clean - base_ref).max(axis=2)
    # Narrow 1-2px bright/dark diagonal seam lines on forearm sleeves (exclude dark cuff border where lum < 45)
    sleeve_beige_or_skin = on_sleeve & (base_clean.mean(axis=2) > 52.0)
    base_spikes = uv_inside & (
        (on_tile_plane & (base_jump > 8.0))
        | (sleeve_beige_or_skin & (base_jump > 7.5))
    )
    if base_spikes.sum() > 50:
        bad_b = mask_dilate(base_spikes, iters=1)
        base_clean = voronoi_bleed(base_clean, uv_inside & ~bad_b, passes=5)
        print(f"  Healed {int(base_spikes.sum()):,} narrow baseColor seam/sleeve ridge texels")

    # Gentle vertical feather across horizontal tile-seam planes (y=0.905 nose/ears & y=0.469 blazer hem)
    # Note: NEVER apply a harsh thresholded brightness multiplier on the blazer hem (causes marbling on shaded edges!)
    ear_plane = uv_inside & (
        (np.abs(y_norm - 0.905) < 0.0038)
        | (np.abs(y_norm - 0.469) < 0.0045)
    )
    if ear_plane.sum() > 50:
        ep_w = blur_gray(ear_plane.astype(np.float32), radius=3.5)[:, :, None]
        base_ep_smooth = blur_rgb(base_clean, radius=4.2)
        norm_ep_smooth = blur_rgb(norm_clean, radius=3.8)
        base_clean = base_clean * (1.0 - ep_w * 0.72) + base_ep_smooth * (ep_w * 0.72)
        norm_clean = norm_clean * (1.0 - ep_w * 0.75) + norm_ep_smooth * (ep_w * 0.75)
        print(f"  Healed horizontal tile-seam baseColor/normal across nose/ears/blazer ({int(ear_plane.sum()):,} texels)")

    # Step 4a: 3D WORLD-SPACE BACK-BLAZER RECONSTRUCTION (albedo + flat cloth normal + uniform matte roughness!)
    # Unify entire back panel INCLUDING lower center vent area so Tencent's shattered UV fragments never leave a hatched stripe;
    # real 3D mesh geometry casts the subtle natural center-vent shadow!
    back_jacket = (
        uv_inside
        & (nrm_map[:, :, 2] < -0.06)
        & (y_norm > 0.454) & (y_norm < 0.850)
        & (np.abs(pos_map[:, :, 0]) < 0.172)
    )
    if back_jacket.sum() > 1000:
        gw, gh = 220, 340
        bx_min, bx_max = -0.176, 0.176
        by_min, by_max = 0.450, 0.854
        by_i, bx_i = np.nonzero(back_jacket)
        px_b = pos_map[by_i, bx_i, 0]
        py_b = y_norm[by_i, bx_i]
        bc_b = base_clean[by_i, bx_i]
        lum_back = bc_b.mean(axis=1)
        clean_s = (lum_back > 74.0) & (lum_back < 185.0) & ((bc_b[:, 0] - bc_b[:, 2]) < 36.0)
        gx_f = np.clip((px_b - bx_min) / (bx_max - bx_min) * (gw - 1), 0.0, gw - 1.001)
        gy_f = np.clip((py_b - by_min) / (by_max - by_min) * (gh - 1), 0.0, gh - 1.001)
        gx_c = np.round(gx_f[clean_s]).astype(np.int32)
        gy_c = np.round(gy_f[clean_s]).astype(np.int32)

        grid_sum = np.zeros((gh, gw, 3), dtype=np.float64)
        grid_cnt = np.zeros((gh, gw), dtype=np.float64)
        np.add.at(grid_sum, (gy_c, gx_c), bc_b[clean_s])
        np.add.at(grid_cnt, (gy_c, gx_c), 1.0)
        grid_valid = grid_cnt >= 2.0
        grid_rgb = np.zeros((gh, gw, 3), dtype=np.float32)
        grid_rgb[grid_valid] = (grid_sum[grid_valid] / grid_cnt[grid_valid, None]).astype(np.float32)
        grid_filled = voronoi_bleed(grid_rgb, grid_valid, passes=28)
        grid_smooth = blur_rgb(grid_filled, radius=5.0)

        recon_rgb = sample_bilinear(grid_smooth, gx_f, gy_f)
        w_bx = 1.0 - smoothstep(0.140, 0.170, np.abs(px_b))
        w_by = smoothstep(0.456, 0.472, py_b) * (1.0 - smoothstep(0.824, 0.848, py_b))
        w_bn = smoothstep(0.08, 0.38, -nrm_map[by_i, bx_i, 2])
        w_3d_back = np.clip(w_bx * w_by * w_bn, 0.0, 1.0)

        # Full 100% seamless albedo + 100% flat cloth normal + uniform matte roughness across back panel -> 0 craters or vent hatch!
        w_eff = w_3d_back[:, None]
        base_clean[by_i, bx_i] = bc_b * (1.0 - w_eff) + recon_rgb * w_eff
        flat_nrm = np.array([128.0, 128.0, 255.0], dtype=np.float32)
        norm_clean[by_i, bx_i] = norm_clean[by_i, bx_i] * (1.0 - w_eff) + flat_nrm[None, :] * w_eff
        matte_mr = np.array([255.0, 222.0, 0.0], dtype=np.float32)
        mr_clean[by_i, bx_i] = mr_clean[by_i, bx_i] * (1.0 - w_eff) + matte_mr[None, :] * w_eff
        print(f"[4a/6] 3D world-space back-blazer unified incl. center vent ({len(by_i):,} texels)")

    # Step 4b: Clean, 100% confetti-free local repairs (ZERO uint8/uint8 UV division, ZERO moiré, ZERO ear-hair bleed!)
    # 1. Equalize ONLY the sharp vertical multi-view brightness step across BOTH lower front pockets & hem (y_norm 0.454..0.615)
    #    using PURE float32 3D-space luminance ratio (target_3d_smooth / raw_3d_grid) -> mathematically IMPOSSIBLE to create confetti!
    lum_all = 0.299 * base_clean[:, :, 0] + 0.587 * base_clean[:, :, 1] + 0.114 * base_clean[:, :, 2]
    rb_diff = base_clean[:, :, 0] - base_clean[:, :, 2]
    lower_pocket_beige = (
        uv_inside
        & (y_norm > 0.454) & (y_norm < 0.615)
        & (pos_map[:, :, 2] > 0.005)
        & (np.abs(pos_map[:, :, 0]) > 0.048) & (np.abs(pos_map[:, :, 0]) < 0.168)
        & (lum_all > 78.0) & (lum_all < 195.0)
        & (rb_diff > 3.0) & (rb_diff < 40.0)
    )
    if lower_pocket_beige.sum() > 1000:
        py_i, px_i = np.nonzero(lower_pocket_beige)
        pp = pos_map[py_i, px_i]
        pc = base_clean[py_i, px_i]
        # Build BOTH fine (raw) and smooth 3D cylindrical grids strictly in float32 — ZERO UV-gutter blur!
        ang_p = np.arctan2(pp[:, 0], pp[:, 2])
        ug_p = np.clip((ang_p + np.pi) / (2.0 * np.pi) * 95.0, 0.0, 94.99)
        vg_p = np.clip((y_norm[py_i, px_i] - 0.454) / (0.615 - 0.454) * 63.0, 0.0, 62.99)
        psum = np.zeros((64, 96, 3), dtype=np.float64)
        pcnt = np.zeros((64, 96), dtype=np.float64)
        np.add.at(psum, (np.round(vg_p).astype(int), np.round(ug_p).astype(int)), pc)
        np.add.at(pcnt, (np.round(vg_p).astype(int), np.round(ug_p).astype(int)), 1.0)
        pv = pcnt >= 2.0
        prgb_raw = np.zeros((64, 96, 3), dtype=np.float32)
        prgb_raw[pv] = (psum[pv] / pcnt[pv, None]).astype(np.float32)
        prgb_raw = voronoi_bleed(prgb_raw, pv, passes=14)
        prgb_smooth = blur_rgb(prgb_raw, radius=7.0)

        # Pure smooth 3D-space gain ratio (clamped +-12%): erases broad vertical camera seam while keeping 100% of pocket stitch detail!
        raw_3d = sample_bilinear(prgb_raw, ug_p, vg_p)
        smooth_3d = sample_bilinear(prgb_smooth, ug_p, vg_p)
        gain_3d = np.clip(smooth_3d / np.maximum(raw_3d, 40.0), 0.88, 1.14)
        w_y_p = smoothstep(0.456, 0.468, y_norm[py_i, px_i]) * (1.0 - smoothstep(0.585, 0.612, y_norm[py_i, px_i]))
        w_x_p = smoothstep(0.052, 0.070, np.abs(pp[:, 0])) * (1.0 - smoothstep(0.148, 0.166, np.abs(pp[:, 0])))
        w_p = (w_y_p * w_x_p * 0.85)[:, None]
        base_clean[py_i, px_i] = np.clip(pc * (1.0 + (gain_3d - 1.0) * w_p), 0.0, 255.0)
        print(f"[4b/6] Confetti-free 3D tonal equalization across lower front pockets ({len(py_i):,} texels)")

    # 2. Clean ONLY the 2 jagged dark notches strictly on the center back blazer collar (z < -0.045, |x| < 0.068 — 5cm away from ears/hair!)
    back_collar_bad = (
        uv_inside
        & (pos_map[:, :, 2] < -0.045)
        & (np.abs(pos_map[:, :, 0]) < 0.068)
        & (y_norm > 0.832) & (y_norm < 0.854)
        & (lum_all < 72.0)
    )
    if back_collar_bad.sum() > 10:
        bad_c = mask_dilate(back_collar_bad, iters=2)
        good_c = uv_inside & (pos_map[:, :, 2] < -0.035) & (y_norm > 0.820) & (y_norm < 0.854) & ~bad_c & (lum_all > 92.0)
        if good_c.sum() > 100:
            filled_c = voronoi_bleed(base_clean, good_c, passes=12)
            wc = blur_gray(bad_c.astype(np.float32), radius=1.8)[:, :, None]
            base_clean = base_clean * (1.0 - wc) + filled_c * wc
            print(f"  Cleaned {int(back_collar_bad.sum()):,} jagged dark back-collar notch texels")

    # 3. Heal back-right hair vertical UV seam crack strictly on back of head (z < -0.025, y_norm > 0.885 — well above ears!)
    back_hair = (
        uv_inside
        & (y_norm > 0.885)
        & (pos_map[:, :, 2] < -0.025)
        & (lum_all < 82.0)
    )
    if back_hair.sum() > 500:
        bh_ref = blur_rgb(base_clean, radius=3.0)
        nh_ref = blur_rgb(norm_clean, radius=3.0)
        bh_jump = np.abs(base_clean - bh_ref).max(axis=2)
        nh_jump = np.abs(norm_clean - nh_ref).max(axis=2)
        hair_crack = back_hair & ((bh_jump > 14.0) | (nh_jump > 18.0))
        if hair_crack.sum() > 25:
            hc_w = blur_gray(mask_dilate(hair_crack, iters=1).astype(np.float32), radius=2.0)[:, :, None]
            base_clean = base_clean * (1.0 - hc_w * 0.80) + bh_ref * (hc_w * 0.80)
            norm_clean = norm_clean * (1.0 - hc_w * 0.80) + nh_ref * (hc_w * 0.80)
            print(f"  Healed {int(hair_crack.sum()):,} back-hair UV seam crack texels")

    # Step 5: SEAMLESS 3D-WEIGHTED 1024px FRONT-FACE HD Enhancement!
    # CRITICAL FIX: Evaluate w_3d strictly in 3D space (NEVER blur_gray(proj_w_map) across black UV gutters!)
    # and keep front-face creases (eyelids, brows, nostrils, mustache) at full weight even where normal tilts down ->
    # 100% eliminates the jagged "torn-paper" UV-island polygon cutouts around eyes, nose & mustache!
    src_h, src_w = concept_rgb.shape[:2]

    eroded_fg = Image.fromarray((src_mask * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(2.5))
    src_alpha = np.asarray(eroded_fg, dtype=np.float32) / 255.0

    face_cand = (
        uv_inside
        & (y_norm > 0.832) & (y_norm < 0.968)
        & (np.abs(pos_map[:, :, 0]) < 0.056)
        & (pos_map[:, :, 2] > 0.004)
        & (nrm_map[:, :, 2] > -0.35)
    )
    fy_idx, fx_idx = np.nonzero(face_cand)
    p3 = pos_map[fy_idx, fx_idx]
    n3 = nrm_map[fy_idx, fx_idx]
    yn = (p3[:, 1] - y_min) / max(1e-5, y_max - y_min)

    px, py, pz = project_points(
        p3, body_align["fov"], body_align["cam_dist"], body_align["sx"], body_align["sy"], body_align["tx"], body_align["ty"]
    )
    px_eff = (px - head_ref["hcx"]) * head_ref["sx"] + head_ref["hcx"] + head_ref["dx"]
    py_eff = (py - head_ref["hcy"]) * head_ref["sy"] + head_ref["hcy"] + head_ref["dy"]

    in_img = (px_eff >= 1) & (px_eff < src_w - 2) & (py_eff >= 1) & (py_eff < src_h - 2)

    w_y = smoothstep(0.836, 0.858, yn) * (1.0 - smoothstep(0.946, 0.966, yn))
    w_x = 1.0 - smoothstep(0.030, 0.055, np.abs(p3[:, 0]))
    w_z = smoothstep(0.006, 0.024, p3[:, 2])
    # Inside core front face (eyes, nostrils, mustache), allow downward-tilted creases (nz > -0.30);
    # on outer cheeks/temples (|x| > 0.035), keep gentle grazing rolloff!
    core_face = (1.0 - smoothstep(0.032, 0.046, np.abs(p3[:, 0]))) * smoothstep(0.024, 0.038, p3[:, 2])
    w_n_outer = smoothstep(0.06, 0.42, n3[:, 2])
    w_n_core = smoothstep(-0.32, 0.04, n3[:, 2])
    w_n = w_n_outer * (1.0 - core_face) + w_n_core * core_face
    w_3d = w_y * w_x * w_z * w_n

    vis = in_img & (w_3d > 0.010)
    fy_v, fx_v = fy_idx[vis], fx_idx[vis]
    px_v, py_v = px_eff[vis], py_eff[vis]
    w_proj = w_3d[vis] * sample_bilinear(src_alpha, px_v, py_v)

    if face_hi_rgb is not None and face_reg is not None:
        fpx = px_v * face_reg["sx"] + face_reg["ox"]
        fpy = py_v * face_reg["sy"] + face_reg["oy"]
        rgb_face = sample_bilinear(face_hi_rgb, fpx, fpy)
    else:
        rgb_face = sample_bilinear(concept_rgb, px_v, py_v)

    # Match overall face WB cleanly
    orig_at_face = base_clean[fy_v, fx_v]
    skin_ref_m = (w_proj > 0.35) & (orig_at_face[:, 0] > 95.0) & (rgb_face[:, 0] > 95.0)
    if skin_ref_m.sum() > 500:
        bak_m = orig_at_face[skin_ref_m].mean(axis=0)
        src_m = rgb_face[skin_ref_m].mean(axis=0)
        raw_gain = np.clip(bak_m / np.maximum(src_m, 12.0), 0.78, 1.28)
        gain_face = 1.0 + (raw_gain - 1.0) * 0.78
        print(f"  Face-to-360° skin WB match: gain={np.round(gain_face, 3).tolist()}")
        rgb_face = np.clip(rgb_face * gain_face[None, :], 0.0, 255.0)

    # PURE 3D-CONTINUOUS COMPOSITING (ZERO UV-gutter blur_gray -> identical weight on BOTH sides of every eye/nose/mustache UV seam!)
    proj_rgb_map = np.zeros_like(base_clean)
    proj_w_map = np.zeros((tex_size, tex_size), dtype=np.float32)
    proj_rgb_map[fy_v, fx_v] = rgb_face
    proj_w_map[fy_v, fx_v] = w_proj

    w3 = np.clip(proj_w_map, 0.0, 1.0)[:, :, None]
    final_base = np.clip(w3 * proj_rgb_map + (1.0 - w3) * base_clean, 0.0, 255.0)

    final_base, norm_clean, mr_clean = heal_and_paint_buttonholes(
        final_base, norm_clean, mr_clean, uv_inside, pos_map, nrm_map
    )

    # CRITICAL: Human skin, hair, linen & wool are 100% dielectric (metalness = 0)!
    # Zero out Tencent's baked B=43 (metalness=0.17) on head/skin/clothes (keep only belt buckle band 0.50..0.56!)
    non_metal = uv_inside & ((y_norm > 0.565) | (y_norm < 0.495))
    mr_clean[non_metal, 2] = 0.0
    # Calibrate head/face roughness cleanly (no glassy plastic/chrome patches on eyelids/brow: R >= 0.54)
    face_rough_zone = uv_inside & (y_norm > 0.82)
    mr_clean[face_rough_zone, 1] = np.clip(mr_clean[face_rough_zone, 1], 138.0, 240.0)

    # CRITICAL FINAL STEP: Voronoi bleed all 3 maps once from uv_inside into our private gutters!
    final_base = voronoi_bleed(final_base, uv_inside, passes=10)
    final_norm = voronoi_bleed(norm_clean, uv_inside, passes=8)
    final_mr = voronoi_bleed(mr_clean, uv_inside, passes=8)

    print(f"[5/6] 4K PBR compositing & Voronoi gutter bleed complete ({time.time()-t0:.1f}s)")

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(final_base.astype(np.uint8)).resize((1024, 1024), Image.Resampling.LANCZOS).save(debug_dir / "basecolor_enhanced_1k.png")
        # Save body alignment overlay
        vis_al = concept_rgb.astype(np.uint8).copy()
        px_a, py_a, _ = project_points(verts_c[::4], body_align["fov"], body_align["cam_dist"], body_align["sx"], body_align["sy"], body_align["tx"], body_align["ty"])
        ixa = np.clip(np.round(px_a).astype(np.int32), 0, src_w - 1)
        iya = np.clip(np.round(py_a).astype(np.int32), 0, src_h - 1)
        mm = np.zeros((src_h, src_w), dtype=bool)
        mm[iya, ixa] = True
        vis_al[mm & ~(src_mask > 0.5)] = [0, 255, 0]
        vis_al[(src_mask > 0.5) & ~mm] = [255, 0, 0]
        Image.fromarray(vis_al).save(debug_dir / "body_align_check.png")

    # Step 5b: Smooth corrugated vertical lapel edge + keep flush 4K Savile Row keyhole buttonholes (no jagged 3D SDF cuts!)
    body_v_cur = smooth_lapel_vertical_edges(verts_c, faces)
    body_n_cur = compute_seam_safe_normals(body_v_cur, faces)
    body_uv_cur = uv_new.copy()
    body_f_cur = faces.astype(np.uint32)

    hands_pkg = None
    cuff_seal_pkg = None
    if cc0_hands_path and cc0_hands_path.exists():
        body_v_cur, body_n_cur, body_uv_cur, body_f_cur, hands_pkg, cuff_seal_pkg = build_cc0_makehuman_hands(
            cc0_hands_path, body_v_cur, body_n_cur, body_f_cur, body_uv_cur, final_base, center, R
        )

    # Step 6: Rebuild GLB binary chunk cleanly with repaired 4K PNGs + sliced/smoothed body + CC0 hands + buttonhole & cuff trim
    def encode_png(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG", compress_level=4)
        return buf.getvalue()

    new_imgs = {
        gltf["textures"][idx_normal]["source"]: encode_png(final_norm),
        gltf["textures"][idx_base]["source"]: encode_png(final_base),
        gltf["textures"][idx_mr]["source"]: encode_png(final_mr),
    }

    # Update body primitive accessors (count + bounds!) since exact SDF slicing added smooth cut-edge vertices
    verts_local_final = ((body_v_cur + center[None, :]) @ R).astype(np.float32)
    normals_local_final = (body_n_cur @ R).astype(np.float32)
    uv_final = body_uv_cur.astype(np.float32)
    faces_body_final = body_f_cur.astype(np.uint32)

    pos_acc_idx = prim["attributes"]["POSITION"]
    pos_bv_idx = gltf["accessors"][pos_acc_idx]["bufferView"]
    norm_acc_idx = prim["attributes"]["NORMAL"]
    norm_bv_idx = gltf["accessors"][norm_acc_idx]["bufferView"]
    uv_acc_idx = prim["attributes"]["TEXCOORD_0"]
    uv_bv_idx = gltf["accessors"][uv_acc_idx]["bufferView"]
    idx_acc_idx = prim["indices"]
    idx_bv_idx = gltf["accessors"][idx_acc_idx]["bufferView"]

    gltf["accessors"][pos_acc_idx]["count"] = len(verts_local_final)
    gltf["accessors"][pos_acc_idx]["min"] = [float(x) for x in verts_local_final.min(axis=0)]
    gltf["accessors"][pos_acc_idx]["max"] = [float(x) for x in verts_local_final.max(axis=0)]
    gltf["accessors"][norm_acc_idx]["count"] = len(normals_local_final)
    gltf["accessors"][uv_acc_idx]["count"] = len(uv_final)
    gltf["accessors"][idx_acc_idx]["count"] = int(faces_body_final.size)
    gltf["accessors"][idx_acc_idx]["componentType"] = 5125  # UNSIGNED_INT

    new_bin = bytearray()
    for bv_idx, bv in enumerate(gltf["bufferViews"]):
        pad = (4 - (len(new_bin) % 4)) % 4
        if pad:
            new_bin.extend(b"\x00" * pad)

        replaced_img = None
        for img_i, img_obj in enumerate(gltf["images"]):
            if img_obj.get("bufferView") == bv_idx and img_i in new_imgs:
                replaced_img = new_imgs[img_i]
                break

        if replaced_img is not None:
            chunk = replaced_img
        elif bv_idx == pos_bv_idx:
            chunk = verts_local_final.tobytes()
        elif bv_idx == norm_bv_idx:
            chunk = normals_local_final.tobytes()
        elif bv_idx == uv_bv_idx:
            chunk = uv_final.tobytes()
        elif bv_idx == idx_bv_idx:
            chunk = faces_body_final.tobytes()
        else:
            off = bv.get("byteOffset", 0)
            chunk = bin_data[off : off + bv["byteLength"]]

        bv["byteOffset"] = len(new_bin)
        bv["byteLength"] = len(chunk)
        new_bin.extend(chunk)

    def append_bv(raw_bytes: bytes, target: int | None = None) -> int:
        pad_n = (4 - (len(new_bin) % 4)) % 4
        if pad_n:
            new_bin.extend(b"\x00" * pad_n)
        bv_obj: dict = {"buffer": 0, "byteOffset": len(new_bin), "byteLength": len(raw_bytes)}
        if target is not None:
            bv_obj["target"] = target
        new_bin.extend(raw_bytes)
        gltf["bufferViews"].append(bv_obj)
        return len(gltf["bufferViews"]) - 1

    def append_acc(bv_i: int, comp_type: int, acc_type: str, count: int, vmin=None, vmax=None) -> int:
        acc_obj: dict = {"bufferView": bv_i, "componentType": comp_type, "type": acc_type, "count": count}
        if vmin is not None:
            acc_obj["min"] = [float(x) for x in vmin]
        if vmax is not None:
            acc_obj["max"] = [float(x) for x in vmax]
        gltf["accessors"].append(acc_obj)
        return len(gltf["accessors"]) - 1

    def append_tex(img_arr: np.ndarray, name: str) -> int:
        bv_i = append_bv(encode_png(img_arr))
        gltf["images"].append({"bufferView": bv_i, "mimeType": "image/png", "name": name})
        img_i = len(gltf["images"]) - 1
        tex_obj = {"source": img_i}
        if gltf.get("samplers"):
            tex_obj["sampler"] = 0
        gltf["textures"].append(tex_obj)
        return len(gltf["textures"]) - 1

    def append_mesh_prim(pkg: dict, mat_idx: int) -> None:
        v_a = pkg["positions"]
        n_a = pkg["normals"]
        u_a = pkg["uvs"]
        i_a = pkg["indices"].ravel()
        bv_p = append_bv(v_a.tobytes(), target=34962)
        bv_n = append_bv(n_a.tobytes(), target=34962)
        bv_u = append_bv(u_a.tobytes(), target=34962)
        bv_i = append_bv(i_a.tobytes(), target=34963)
        acc_p = append_acc(bv_p, 5126, "VEC3", len(v_a), v_a.min(axis=0), v_a.max(axis=0))
        acc_n = append_acc(bv_n, 5126, "VEC3", len(n_a))
        acc_u = append_acc(bv_u, 5126, "VEC2", len(u_a))
        acc_i = append_acc(bv_i, 5125, "SCALAR", int(i_a.size))
        gltf["meshes"][0]["primitives"].append(
            {"attributes": {"POSITION": acc_p, "NORMAL": acc_n, "TEXCOORD_0": acc_u}, "indices": acc_i, "material": mat_idx}
        )

    # Append dark-navy interior shirt cuff seal discs (zero gaps looking up inside cuffs!)
    if cuff_seal_pkg is not None:
        gltf["materials"].append(
            {
                "name": "navy_cuff_interior",
                "pbrMetallicRoughness": {"baseColorFactor": [0.025, 0.028, 0.042, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.92},
                "doubleSided": True,
            }
        )
        append_mesh_prim(cuff_seal_pkg, len(gltf["materials"]) - 1)

    # Append real CC0 MakeHuman hands as primitive with dedicated 1K PBR material
    if hands_pkg is not None:
        tex_hb = append_tex(hands_pkg["base"], "cc0_hands_base")
        tex_hn = append_tex(hands_pkg["norm"], "cc0_hands_normal")
        tex_hmr = append_tex(hands_pkg["mr"], "cc0_hands_mr")
        gltf["materials"].append(
            {
                "name": "cc0_makehuman_hands_pbr",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": tex_hb},
                    "metallicRoughnessTexture": {"index": tex_hmr},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "normalTexture": {"index": tex_hn},
                "doubleSided": False,
            }
        )
        append_mesh_prim(hands_pkg, len(gltf["materials"]) - 1)

    gltf["buffers"][0]["byteLength"] = len(new_bin)

    # Remove artificial 2.0 specular boost so dielectric skin & linen follow physically based F0!
    if "extensions" in mat and "KHR_materials_specular" in mat["extensions"]:
        del mat["extensions"]["KHR_materials_specular"]
        if not mat["extensions"]:
            del mat["extensions"]
    if "extensionsUsed" in gltf and "KHR_materials_specular" in gltf["extensionsUsed"]:
        gltf["extensionsUsed"] = [e for e in gltf["extensionsUsed"] if e != "KHR_materials_specular"]
        if not gltf["extensionsUsed"]:
            del gltf["extensionsUsed"]

    write_glb(out_glb_path, gltf, bytes(new_bin))
    elapsed = time.time() - t0
    size_mb = out_glb_path.stat().st_size / 1e6
    print(f"[6/6] Wrote enhanced GLB: {out_glb_path} ({size_mb:.2f} MB in {elapsed:.1f}s)")

    return {
        "out_glb": str(out_glb_path),
        "size_mb": round(size_mb, 2),
        "elapsed_s": round(elapsed, 1),
        "body_iou": round(body_align["iou"], 4),
        "head_ncc": round(head_ref["ncc"], 4),
        "head_dx": round(head_ref["dx"], 2),
        "head_dy": round(head_ref["dy"], 2),
        "face_hi_ncc": round(face_reg["ncc"], 4) if face_reg else None,
        "uv_coverage_pct": round(float(uv_inside.mean() * 100.0), 2),
        "projected_pct": round(float((proj_w_map > 0.2).mean() * 100.0), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="4K PBR repair + HD photo & upscaled face re-projection for GLB.")
    parser.add_argument("--glb", required=True, help="Input 4K PBR GLB")
    parser.add_argument("--concept", required=True, help="Full-body A-pose concept image")
    parser.add_argument("--face-hi", default="", help="Optional faithfully upscaled 1024px+ face crop")
    parser.add_argument("--out-glb", required=True, help="Output enhanced GLB")
    parser.add_argument("--debug-dir", default="", help="Optional debug directory for alignment & atlas previews")
    parser.add_argument(
        "--cc0-hands",
        default=str(Path(__file__).resolve().parent.parent / "assets" / "cc0_makehuman_hands.npz"),
        help="Optional MakeHuman CC0 sculpted hands .npz to replace webbed hands inside shirt cuffs",
    )
    args = parser.parse_args()

    res = enhance_glb(
        Path(args.glb).resolve(),
        Path(args.concept).resolve(),
        Path(args.face_hi).resolve() if args.face_hi else None,
        Path(args.out_glb).resolve(),
        Path(args.debug_dir).resolve() if args.debug_dir else None,
        Path(args.cc0_hands).resolve() if args.cc0_hands else None,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
