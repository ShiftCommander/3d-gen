#!/usr/bin/env python3
"""Blender 5.2.2 LTS: transfer Mixamo rig onto 970k-tri 4K PBR Laurent, physics-first blueprint seating & 2-bone IK."""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

DEFAULT_RIG_FBX = "/Users/tim/Desktop/laurent_mixamo_ready_mixamo done original pose.fbx"
DEFAULT_MASTER_GLB = "/Users/tim/code_environments/3d-gen/outputs/laurent_hy3d_v31_1m_pbr_hd.glb"
DEFAULT_PLAN_TEX = "/Users/tim/code_environments/3d-gen/assets/cc0_villa_plan_1923.jpg"
DEFAULT_OUT_GLB = "/Users/tim/code_environments/3d-gen/outputs/laurent_posed_blueprint.glb"

TARGET_HEIGHT_M = 1.75
ROLL_LENGTH_M = 0.53
ROLL_OUTER_R = 0.037
ROLL_INNER_R = 0.023
ROLL_TURNS = 2.5
PAPER_THICKNESS_M = 0.0008
BAND_WIDTH_M = 0.105
BAND_T_POS = 0.42
HIP_YAW_DEG = -30.0
ROLL_SLOPE_DEG = 31.0


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Pose Laurent with physics-first blueprint seating and 2-bone IK.")
    parser.add_argument("--rig-fbx", type=Path, default=Path(DEFAULT_RIG_FBX))
    parser.add_argument("--master-glb", type=Path, default=Path(DEFAULT_MASTER_GLB))
    parser.add_argument("--plan-tex", type=Path, default=Path(DEFAULT_PLAN_TEX))
    parser.add_argument("--out-glb", type=Path, default=Path(DEFAULT_OUT_GLB))
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Armature / Math Helpers
# ---------------------------------------------------------------------------
def bone_head_world(arm: bpy.types.Object, bone_name: str) -> Vector:
    return arm.matrix_world @ arm.pose.bones[bone_name].head


def bone_tail_world(arm: bpy.types.Object, bone_name: str) -> Vector:
    return arm.matrix_world @ arm.pose.bones[bone_name].tail


def bone_len_world(arm: bpy.types.Object, bone_name: str) -> float:
    return (bone_tail_world(arm, bone_name) - bone_head_world(arm, bone_name)).length


def rotate_bone_world(arm: bpy.types.Object, bone_name: str, axis_world: Vector, deg: float) -> None:
    if abs(deg) < 1e-4:
        return
    pb = arm.pose.bones[bone_name]
    axis = axis_world.normalized()
    r_delta_w = Matrix.Rotation(math.radians(deg), 3, axis)
    arm_r = arm.matrix_world.to_3x3()
    r_arm = arm_r.inverted() @ r_delta_w @ arm_r
    cur_m = pb.matrix.copy()
    new_m = (r_arm @ cur_m.to_3x3()).to_4x4()
    new_m.translation = cur_m.translation
    pb.matrix = new_m
    bpy.context.view_layer.update()


def aim_bone_toward(arm: bpy.types.Object, bone_name: str, target_world: Vector) -> None:
    pb = arm.pose.bones[bone_name]
    head = arm.matrix_world @ pb.head
    tail = arm.matrix_world @ pb.tail
    cur_dir = (tail - head).normalized()
    dst_dir = target_world - head
    if dst_dir.length < 1e-6:
        return
    dst_dir.normalize()
    if cur_dir.dot(dst_dir) > 0.99998:
        return
    q_delta_w = cur_dir.rotation_difference(dst_dir)
    arm_r = arm.matrix_world.to_3x3()
    r_arm = arm_r.inverted() @ q_delta_w.to_matrix() @ arm_r
    cur_m = pb.matrix.copy()
    new_m = (r_arm @ cur_m.to_3x3()).to_4x4()
    new_m.translation = cur_m.translation
    pb.matrix = new_m
    bpy.context.view_layer.update()


def solve_two_bone_ik(
    arm: bpy.types.Object,
    upper_bone: str,
    fore_bone: str,
    target_wrist: Vector,
    pole_dir: Vector,
) -> tuple[Vector, Vector]:
    """Exact law-of-cosines 2-bone IK solver. Returns (elbow_world, reached_wrist_world)."""
    s = bone_head_world(arm, upper_bone)
    l1 = bone_len_world(arm, upper_bone)
    l2 = bone_len_world(arm, fore_bone)
    to_w = target_wrist - s
    raw_d = to_w.length
    d_min = abs(l1 - l2) + 0.015
    d_max = 0.992 * (l1 + l2)
    d = max(d_min, min(d_max, raw_d))
    dir_w = to_w.normalized() if raw_d > 1e-6 else Vector((0.0, 0.0, -1.0))

    cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)))
    x_dist = l1 * cos_a
    h = math.sqrt(max(0.0, l1 * l1 - x_dist * x_dist))

    bend_dir = pole_dir - dir_w * pole_dir.dot(dir_w)
    if bend_dir.length < 1e-5:
        bend_dir = Vector((0.0, 1.0, 0.0)) - dir_w * dir_w.y
    bend_dir.normalize()

    elbow = s + dir_w * x_dist + bend_dir * h
    wrist_reached = s + dir_w * d
    aim_bone_toward(arm, upper_bone, elbow)
    aim_bone_toward(arm, fore_bone, wrist_reached)
    return elbow, wrist_reached


def hand_curl_axis(arm: bpy.types.Object, side: str) -> Vector:
    """World-space axis that curls fingers strictly inward toward the palm (derived from palm plane, never curled phalanx)."""
    p = f"mixamorig:{side}Hand"
    wrist = bone_head_world(arm, p)
    idx1 = bone_head_world(arm, f"{p}Index1")
    mid1 = bone_head_world(arm, f"{p}Middle1")
    pnk1 = bone_head_world(arm, f"{p}Pinky1")
    palm_fwd = (mid1 - wrist).normalized()
    across = (pnk1 - idx1).normalized()
    # Derive outward thumb direction in palm plane from wrist->Thumb1
    thumb1 = bone_head_world(arm, f"{p}Thumb1")
    # For both hands, curling around `across` moves palm_fwd toward one side; pick the side matching thumb base/palm
    n_pos = palm_fwd.cross(across).normalized()
    # Left/Right handedness of Mixamo rest palm:
    # Right hand: across = Pinky - Index (+X), palm_fwd = down (-Z), palm faces +X (inward),
    # palm_fwd x across = (-Z) x (+X) = -Y (forward). Check curl_axis = -across vs +across explicitly:
    # Right-hand rule: rotating palm_fwd (+ang) around `ax` moves it toward `ax x palm_fwd`.
    # We want `ax x palm_fwd` to point INWARD toward the palm!
    # Right hand: palm inward is (+X or +Y? wait in rest pose RightHand faces +X inward toward thigh, Thumb is -Y front).
    # Test cross directly against rest-pose signed side using side flag:
    axis = across if side == "Left" else -across
    _ = (thumb1, n_pos)
    return axis.normalized()


def hand_palm_normal(arm: bpy.types.Object, side: str) -> Vector:
    """Outward palm normal pointing straight out from the palm surface (uses rigid metacarpal triangle)."""
    p = f"mixamorig:{side}Hand"
    wrist = bone_head_world(arm, p)
    idx1 = bone_head_world(arm, f"{p}Index1")
    mid1 = bone_head_world(arm, f"{p}Middle1")
    pnk1 = bone_head_world(arm, f"{p}Pinky1")
    palm_fwd = (mid1 - wrist).normalized()
    c_ax = hand_curl_axis(arm, side)
    # Direction fingers move when curled inward = c_ax x palm_fwd
    return c_ax.cross(palm_fwd).normalized()


def align_palm_with_split_roll(
    arm: bpy.types.Object, side: str, desired_n: Vector, forearm_share: float = 0.45
) -> None:
    """Align palm normal splitting twist between ForeArm (roll) and Hand to avoid candy-wrapper pinch."""
    p = f"mixamorig:{side}Hand"
    fore_b = f"mixamorig:{side}ForeArm"
    cur_n = hand_palm_normal(arm, side)
    fwd = (bone_head_world(arm, f"{p}Middle1") - bone_head_world(arm, p)).normalized()
    cn = cur_n - fwd * cur_n.dot(fwd)
    dn = desired_n - fwd * desired_n.dot(fwd)
    if cn.length < 1e-4 or dn.length < 1e-4:
        return
    cn.normalize()
    dn.normalize()
    ang = math.degrees(cn.angle(dn))
    sign = 1.0 if cn.cross(dn).dot(fwd) >= 0.0 else -1.0
    total_deg = sign * ang

    if forearm_share > 0.0:
        fore_axis = (bone_tail_world(arm, fore_b) - bone_head_world(arm, fore_b)).normalized()
        rotate_bone_world(arm, fore_b, fore_axis, total_deg * forearm_share)

    # Exact remaining alignment on the Hand bone
    cur_n = hand_palm_normal(arm, side)
    fwd = (bone_head_world(arm, f"{p}Middle1") - bone_head_world(arm, p)).normalized()
    cn = cur_n - fwd * cur_n.dot(fwd)
    dn = desired_n - fwd * desired_n.dot(fwd)
    if cn.length > 1e-4 and dn.length > 1e-4:
        cn.normalize()
        dn.normalize()
        rem_ang = math.degrees(cn.angle(dn))
        rem_sign = 1.0 if cn.cross(dn).dot(fwd) >= 0.0 else -1.0
        rotate_bone_world(arm, p, fwd, rem_sign * rem_ang)


def orient_hand_basis(
    arm: bpy.types.Object, side: str, desired_fwd: Vector, desired_palm_n: Vector, forearm_share: float = 0.45
) -> None:
    """Aim wrist->middle along desired_fwd and twist palm normal to desired_palm_n cleanly."""
    p = f"mixamorig:{side}Hand"
    wrist = bone_head_world(arm, p)
    mid1 = bone_head_world(arm, f"{p}Middle1")
    cur_fwd = (mid1 - wrist).normalized()
    dst_fwd = desired_fwd.normalized()
    q_delta_w = cur_fwd.rotation_difference(dst_fwd)
    arm_r = arm.matrix_world.to_3x3()
    r_arm = arm_r.inverted() @ q_delta_w.to_matrix() @ arm_r
    pb = arm.pose.bones[p]
    cur_m = pb.matrix.copy()
    new_m = (r_arm @ cur_m.to_3x3()).to_4x4()
    new_m.translation = cur_m.translation
    pb.matrix = new_m
    bpy.context.view_layer.update()
    align_palm_with_split_roll(arm, side, desired_palm_n, forearm_share=forearm_share)


def cyl_signed_dist(pt: Vector, p_low: Vector, axis: Vector, radius: float) -> float:
    rel = pt - p_low
    t = rel.dot(axis)
    radial = rel - axis * t
    return radial.length - radius


def min_cyl_clearance_np(
    pts: np.ndarray, p_low: Vector, axis: Vector, length: float, radius: float, t_min: float = -0.02, t_max: float | None = None
) -> float:
    if len(pts) == 0:
        return 999.0
    if t_max is None:
        t_max = length + 0.02
    a = np.array(p_low, dtype=np.float32)
    b = np.array(axis, dtype=np.float32)
    rel = pts - a
    t = rel @ b
    m = (t >= t_min) & (t <= t_max)
    if not np.any(m):
        return 999.0
    rad = rel[m] - t[m][:, None] * b
    return float(np.linalg.norm(rad, axis=1).min()) - radius


# ---------------------------------------------------------------------------
# Import & Weight Transfer
# ---------------------------------------------------------------------------
def get_mat_indices(mesh_obj: bpy.types.Object) -> tuple[set[int], set[int]]:
    body_mats, hand_mats = set(), set()
    for i, mat in enumerate(mesh_obj.data.materials):
        if "hand" in (mat.name if mat else "").lower():
            hand_mats.add(i)
        else:
            body_mats.add(i)
    return body_mats, hand_mats


def import_and_align(
    rig_fbx: Path, master_glb: Path
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(rig_fbx))
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    fbx_mesh = next(o for o in bpy.context.scene.objects if o.type == "MESH")

    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(master_glb))
    glb_meshes = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    if len(glb_meshes) != 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in glb_meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = glb_meshes[0]
        bpy.ops.object.join()
    master = glb_meshes[0]
    master.name = "LaurentHD"

    bpy.ops.object.select_all(action="DESELECT")
    master.select_set(True)
    bpy.context.view_layer.objects.active = master
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    n_v = len(master.data.vertices)
    coords = np.empty(n_v * 3, dtype=np.float32)
    master.data.vertices.foreach_get("co", coords)
    coords = coords.reshape(-1, 3)
    mn = coords.min(axis=0)
    mx = coords.max(axis=0)
    scale = TARGET_HEIGHT_M / max(float(mx[2] - mn[2]), 1e-6)
    cx = 0.5 * float(mn[0] + mx[0])
    cy = 0.5 * float(mn[1] + mx[1])
    z0 = float(mn[2])
    coords[:, 0] = (coords[:, 0] - cx) * scale
    coords[:, 1] = (coords[:, 1] - cy) * scale
    coords[:, 2] = (coords[:, 2] - z0) * scale
    master.data.vertices.foreach_set("co", coords.ravel())
    master.data.update()

    print(
        f"[Align] Master '{master.name}': {n_v:,} verts, {len(master.data.polygons):,} polys, "
        f"bbox=[{coords.min(axis=0).round(4).tolist()} .. {coords.max(axis=0).round(4).tolist()}]"
    )
    return arm, fbx_mesh, master


def transfer_and_clean_weights(
    arm: bpy.types.Object, fbx_mesh: bpy.types.Object, master: bpy.types.Object
) -> dict[str, np.ndarray]:
    mod = master.modifiers.new(name="MixamoWeightTransfer", type="DATA_TRANSFER")
    mod.object = fbx_mesh
    mod.use_object_transform = True
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"

    bpy.ops.object.select_all(action="DESELECT")
    master.select_set(True)
    bpy.context.view_layer.objects.active = master
    bpy.ops.object.datalayout_transfer(modifier=mod.name)
    bpy.ops.object.modifier_apply(modifier=mod.name)

    unweighted = sum(1 for v in master.data.vertices if sum(g.weight for g in v.groups) < 0.5)
    print(
        f"[Weights] Transferred {len(master.vertex_groups)} groups (src={len(fbx_mesh.vertex_groups)}); "
        f"unweighted={unweighted} ({100.0*unweighted/max(len(master.data.vertices),1):.3f}%)"
    )

    _, hand_mats = get_mat_indices(master)
    hand_verts: set[int] = set()
    for poly in master.data.polygons:
        if poly.material_index in hand_mats:
            hand_verts.update(poly.vertices)

    head_vg = master.vertex_groups.get("mixamorig:Head")
    all_vgs = list(master.vertex_groups)
    arm_vg_indices = {
        vg.index
        for vg in all_vgs
        if any(k in vg.name for k in ("LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"))
    }
    head_locked = 0
    blazer_cleaned = 0
    for v in master.data.vertices:
        p = v.co
        if head_vg is not None and p.z > 1.535:
            for g in list(v.groups):
                if g.group != head_vg.index:
                    all_vgs[g.group].remove([v.index])
            head_vg.add([v.index], 1.0, "REPLACE")
            head_locked += 1
            continue
        if v.index not in hand_verts and abs(p.x) < 0.19 and 0.65 < p.z < 1.05:
            for g in list(v.groups):
                if g.group in arm_vg_indices and g.weight < 0.15:
                    all_vgs[g.group].remove([v.index])
                    blazer_cleaned += 1

    print(f"[Weights] Head rigid-locked={head_locked:,}; Lower-blazer stray cleaned={blazer_cleaned:,}")
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

    # Cache semantic vertex masks (computed once before posing)
    n_v = len(master.data.vertices)
    masks = {
        "is_hand": np.zeros(n_v, dtype=bool),
        "is_left_sleeve": np.zeros(n_v, dtype=bool),
        "is_right_hand": np.zeros(n_v, dtype=bool),
        "is_left_hand": np.zeros(n_v, dtype=bool),
        "is_right_foot": np.zeros(n_v, dtype=bool),
        "is_left_foot": np.zeros(n_v, dtype=bool),
        "is_torso_core": np.zeros(n_v, dtype=bool),
    }
    lf_vg = master.vertex_groups.get("mixamorig:LeftForeArm")
    la_vg = master.vertex_groups.get("mixamorig:LeftArm")
    lfi = lf_vg.index if lf_vg else -1
    lai = la_vg.index if la_vg else -1

    for v in master.data.vertices:
        idx = v.index
        p = v.co
        if idx in hand_verts:
            masks["is_hand"][idx] = True
            if p.x < 0.0:
                masks["is_right_hand"][idx] = True
            else:
                masks["is_left_hand"][idx] = True
        else:
            if abs(p.x) < 0.195 and 0.78 < p.z < 1.32:
                masks["is_torso_core"][idx] = True
            if p.z < 0.10:
                if p.x < 0.0:
                    masks["is_right_foot"][idx] = True
                else:
                    masks["is_left_foot"][idx] = True
            # Sleeve weight check (LeftForeArm predominant)
            w_lf = sum(g.weight for g in v.groups if g.group == lfi)
            w_la = sum(g.weight for g in v.groups if g.group == lai)
            if w_lf > 0.30 or (w_la > 0.35 and p.z < 1.18):
                masks["is_left_sleeve"][idx] = True

    arm_mod = master.modifiers.new(name="MixamoArmature", type="ARMATURE")
    arm_mod.object = arm
    arm_mod.use_deform_preserve_volume = True

    bpy.data.objects.remove(fbx_mesh, do_unlink=True)
    return masks


def get_evaluated_verts(master: bpy.types.Object) -> np.ndarray:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = master.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    n_v = len(eval_mesh.vertices)
    coords = np.empty(n_v * 3, dtype=np.float32)
    eval_mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape(-1, 3)
    mw = np.array(eval_obj.matrix_world, dtype=np.float32)
    coords_w = coords @ mw[:3, :3].T + mw[:3, 3]
    eval_obj.to_mesh_clear()
    return coords_w


# ---------------------------------------------------------------------------
# Stage A: Lower Body Contrapposto, Sole Leveling & Head
# ---------------------------------------------------------------------------
def pose_lower_body_and_head(
    arm: bpy.types.Object, master: bpy.types.Object, masks: dict[str, np.ndarray]
) -> tuple[Vector, Vector, Vector]:
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    WZ = Vector((0.0, 0.0, 1.0))
    rad = math.radians(abs(HIP_YAW_DEG))
    out_n = Vector((-math.sin(rad), -math.cos(rad), 0.0)).normalized()
    left = Vector((math.cos(rad), -math.sin(rad), 0.0)).normalized()

    # Contrapposto pelvis (-30 deg yaw matches reference 3/4 stance)
    rotate_bone_world(arm, "mixamorig:Hips", WZ, HIP_YAW_DEG)
    rotate_bone_world(arm, "mixamorig:Hips", out_n, -2.0)

    # Back supporting right leg (viewer's left, straight column)
    rotate_bone_world(arm, "mixamorig:RightUpLeg", left, 2.5)
    rotate_bone_world(arm, "mixamorig:RightUpLeg", out_n, 2.0)
    rotate_bone_world(arm, "mixamorig:RightUpLeg", WZ, -10.0)
    rotate_bone_world(arm, "mixamorig:RightLeg", left, -2.5)

    # Front relaxed left leg (viewer's right, stepped forward with natural knee bend)
    rotate_bone_world(arm, "mixamorig:LeftUpLeg", left, -10.5)
    rotate_bone_world(arm, "mixamorig:LeftUpLeg", out_n, 1.0)
    rotate_bone_world(arm, "mixamorig:LeftUpLeg", WZ, 8.0)
    rotate_bone_world(arm, "mixamorig:LeftLeg", left, 10.5)

    # Spine poise & head gazing back softly toward camera / viewer-right
    rotate_bone_world(arm, "mixamorig:Spine", out_n, 1.2)
    rotate_bone_world(arm, "mixamorig:Spine1", out_n, 0.8)
    rotate_bone_world(arm, "mixamorig:Spine2", left, -1.5)
    rotate_bone_world(arm, "mixamorig:Neck", WZ, 11.0)
    rotate_bone_world(arm, "mixamorig:Head", WZ, 23.0)
    rotate_bone_world(arm, "mixamorig:Head", left, -1.0)

    # Auto-level both shoe soles flat on horizontal ground plane
    for side, foot_b, knee_b, hip_b in (
        ("Right", "mixamorig:RightFoot", "mixamorig:RightLeg", "mixamorig:RightUpLeg"),
        ("Left", "mixamorig:LeftFoot", "mixamorig:LeftLeg", "mixamorig:LeftUpLeg"),
    ):
        _ = (knee_b, hip_b)
        mask = masks["is_right_foot"] if side == "Right" else masks["is_left_foot"]
        for _ in range(4):
            v_w = get_evaluated_verts(master)
            fp = v_w[mask]
            # Project onto foot forward axis to measure heel vs toe Z slope
            f_head = bone_head_world(arm, foot_b)
            f_tail = bone_tail_world(arm, foot_b)
            f_dir = Vector((f_tail.x - f_head.x, f_tail.y - f_head.y, 0.0)).normalized()
            f_right = f_dir.cross(WZ).normalized()
            proj = (fp[:, 0] - f_head.x) * f_dir.x + (fp[:, 1] - f_head.y) * f_dir.y
            z_heel = float(fp[proj < np.percentile(proj, 25), 2].min())
            z_toe = float(fp[proj > np.percentile(proj, 75), 2].min())
            pitch_err = math.degrees(math.atan2(z_toe - z_heel, 0.17))
            if abs(pitch_err) < 0.8:
                break
            rotate_bone_world(arm, foot_b, f_right, pitch_err)

    # Balance left vs right foot minimum Z by adjusting front left knee bend slightly
    for _ in range(5):
        v_w = get_evaluated_verts(master)
        rz = float(v_w[masks["is_right_foot"], 2].min())
        lz = float(v_w[masks["is_left_foot"], 2].min())
        dz = lz - rz
        if abs(dz) < 0.0025:
            break
        # Straightening front knee slightly lowers left foot; bending slightly raises it
        adj = max(-3.0, min(3.0, dz * 120.0))
        rotate_bone_world(arm, "mixamorig:LeftUpLeg", left, adj * 0.5)
        rotate_bone_world(arm, "mixamorig:LeftLeg", left, -adj)
        rotate_bone_world(arm, "mixamorig:LeftFoot", left, adj * 0.5)

    return out_n, left, WZ


# ---------------------------------------------------------------------------
# Stage B: Position Left Arm Pocket/Cradle FIRST, then Seat Blueprint Flush Against Blazer & Left Forearm
# ---------------------------------------------------------------------------
def pose_left_arm_cradle_frame(
    arm: bpy.types.Object,
    master: bpy.types.Object,
    masks: dict[str, np.ndarray],
    out_n: Vector,
    left: Vector,
    up: Vector,
) -> Vector:
    """Pose left arm into reference V-cradle with hand softly resting at left pocket; return inner elbow-crook anchor."""
    hips_p = bone_head_world(arm, "mixamorig:Hips")
    # Place left wrist right at the left blazer/trouser front pocket line (closer than v7, clear of thigh)
    w_l = hips_p + left * 0.215 + out_n * 0.032 - up * 0.075
    # Classic tailored elbow V-silhouette matching ref_left_pocket_cradle.png
    pole_l = (left * 0.94 - out_n * 0.22 + up * 0.12).normalized()
    elbow_l, _ = solve_two_bone_ik(arm, "mixamorig:LeftArm", "mixamorig:LeftForeArm", w_l, pole_l)

    # Relaxed downward left hand beside left patch pocket (ZERO crab-claw, ZERO broken thumb!)
    for bn in (pb.name for pb in arm.pose.bones if "LeftHand" in pb.name):
        arm.pose.bones[bn].rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    hand_fwd = (-up * 0.96 - left * 0.14 + out_n * 0.10).normalized()
    palm_in = (-left * 0.94 - out_n * 0.30).normalized()
    orient_hand_basis(arm, "Left", hand_fwd, palm_in, forearm_share=0.25)

    # Flip adduction sign so Index, Ring & Pinky tuck neatly TOGETHER side-by-side (closes A-pose fan!)
    adduct_fingers(arm, "Left", {"Index": -10.0, "Middle": -2.0, "Ring": 6.0, "Pinky": 14.0})
    l_curl = hand_curl_axis(arm, "Left")
    for finger, (d1, d2, d3) in {
        "Index": (10.0, 12.0, 8.0),
        "Middle": (12.0, 14.0, 10.0),
        "Ring": (14.0, 16.0, 10.0),
        "Pinky": (16.0, 18.0, 12.0),
    }.items():
        for seg, deg in enumerate((d1, d2, d3), start=1):
            rotate_bone_world(arm, f"mixamorig:LeftHand{finger}{seg}", l_curl, deg)
            l_curl = hand_curl_axis(arm, "Left")

    # Point Left thumb smoothly DOWNWARD & softly forward alongside the index knuckle (never backward toward fly!)
    thumb_dst = (-up * 0.85 + out_n * 0.45 - left * 0.25).normalized()
    t1_h = bone_head_world(arm, "mixamorig:LeftHandThumb1")
    aim_bone_toward(arm, "mixamorig:LeftHandThumb1", t1_h + thumb_dst * 0.04)
    t2_h = bone_head_world(arm, "mixamorig:LeftHandThumb2")
    aim_bone_toward(arm, "mixamorig:LeftHandThumb2", t2_h + (-up * 0.92 + out_n * 0.30 - left * 0.24).normalized() * 0.04)
    t3_h = bone_head_world(arm, "mixamorig:LeftHandThumb3")
    aim_bone_toward(arm, "mixamorig:LeftHandThumb3", t3_h + (-up * 0.95 + out_n * 0.20 - left * 0.24).normalized() * 0.04)

    # Return elbow crook point on the inner/front of the bent left forearm
    return elbow_l.lerp(w_l, 0.24)


def seat_blueprint_flush_on_blazer(
    arm: bpy.types.Object,
    master: bpy.types.Object,
    masks: dict[str, np.ndarray],
    l_crook: Vector,
    out_n: Vector,
    left: Vector,
    up: Vector,
) -> tuple[Vector, Vector, Vector]:
    v_w = get_evaluated_verts(master)
    torso_pts = v_w[masks["is_torso_core"]]
    sleeve_pts = v_w[masks["is_left_sleeve"]]

    hips_p = bone_head_world(arm, "mixamorig:Hips")
    # Anchor upper roll slightly higher/closer into the inner bent left elbow crook (~27-29 deg slope)
    p_hi_target = l_crook + out_n * (ROLL_OUTER_R + 0.004) + left * 0.015 + up * 0.032
    p_lo_target = hips_p - left * 0.210 - up * 0.088 + out_n * 0.165
    axis = (p_hi_target - p_lo_target).normalized()

    mid_base = p_lo_target.lerp(p_hi_target, 0.50)
    p_low = mid_base - axis * (ROLL_LENGTH_M * 0.50)
    p_high = mid_base + axis * (ROLL_LENGTH_M * 0.50)

    support_pts = np.vstack([torso_pts, sleeve_pts])
    target_clr = 0.003
    lo, hi = -0.14, 0.14
    for _ in range(20):
        s = 0.5 * (lo + hi)
        clr = min_cyl_clearance_np(support_pts, p_low + out_n * s, axis, ROLL_LENGTH_M, ROLL_OUTER_R, t_min=0.0, t_max=ROLL_LENGTH_M)
        if clr < target_clr:
            lo = s
        else:
            hi = s
    shift = 0.5 * (lo + hi)
    p_low = p_low + out_n * shift
    p_high = p_high + out_n * shift
    b_clr = min_cyl_clearance_np(torso_pts, p_low, axis, ROLL_LENGTH_M, ROLL_OUTER_R, t_min=0.0, t_max=ROLL_LENGTH_M)
    s_clr = min_cyl_clearance_np(sleeve_pts, p_low, axis, ROLL_LENGTH_M, ROLL_OUTER_R, t_min=0.33, t_max=ROLL_LENGTH_M + 0.02)
    print(f"[Blueprint] Flush-seated: shift={shift*1000:+.1f} mm, blazer_clr={b_clr*1000:+.1f} mm, sleeve_clr={s_clr*1000:+.1f} mm, slope={math.degrees(math.asin(axis.z)):.1f} deg")
    return p_low, p_high, axis


# ---------------------------------------------------------------------------
# Stage C: 2-Bone IK Right Overhand Grip & Left Forearm Cradle + Pocket Hand
# ---------------------------------------------------------------------------
def adduct_fingers(arm: bpy.types.Object, side: str, spread_deg: dict[str, float]) -> None:
    """Rotate proximal phalanges gently around palm normal to close wide A-pose splay."""
    pn = hand_palm_normal(arm, side)
    for finger, deg in spread_deg.items():
        bname = f"mixamorig:{side}Hand{finger}1"
        if bname in arm.pose.bones:
            rotate_bone_world(arm, bname, pn, deg)


def wrap_right_fingers_around_roll(
    arm: bpy.types.Object, p_low: Vector, axis: Vector
) -> None:
    """Binary-search per-phalanx flexion so inner finger surfaces wrap tangentially around the cylinder."""
    curl_ax = hand_curl_axis(arm, "Right")
    phalanx_radii = {1: 0.012, 2: 0.010, 3: 0.0085}

    for finger in ("Index", "Middle", "Ring", "Pinky"):
        for seg in (1, 2, 3):
            bname = f"mixamorig:RightHand{finger}{seg}"
            target_r = ROLL_OUTER_R + phalanx_radii[seg]
            pb = arm.pose.bones[bname]
            base_m = pb.matrix.copy()

            best_deg = 22.0
            best_err = 1e9
            # Coarse sweep [6..66 deg] keeping midpoint outside roll surface
            for deg in np.linspace(6.0, 66.0, 21):
                pb.matrix = base_m
                bpy.context.view_layer.update()
                rotate_bone_world(arm, bname, curl_ax, float(deg))
                h = bone_head_world(arm, bname)
                t = bone_tail_world(arm, bname)
                m = h.lerp(t, 0.55)
                dt = cyl_signed_dist(t, p_low, axis, 0.0)
                dm = cyl_signed_dist(m, p_low, axis, 0.0)
                # Penalize penetration heavily so fingers stay cleanly outside paper
                pen = max(0.0, (ROLL_OUTER_R + 0.002) - dm) * 8.0 + max(0.0, (ROLL_OUTER_R + 0.002) - dt) * 8.0
                err = abs(dt - target_r) + pen
                if err < best_err:
                    best_err = err
                    best_deg = float(deg)

            pb.matrix = base_m
            bpy.context.view_layer.update()
            rotate_bone_world(arm, bname, curl_ax, best_deg)
            curl_ax = hand_curl_axis(arm, "Right")


def solve_right_arm_overhand_grip(
    arm: bpy.types.Object,
    master: bpy.types.Object,
    masks: dict[str, np.ndarray],
    p_low: Vector,
    axis: Vector,
    out_n: Vector,
    left: Vector,
    up: Vector,
) -> None:
    rad_front = (out_n - axis * out_n.dot(axis)).normalized()
    rad_top = axis.cross(rad_front).normalized()
    if rad_top.z < 0.0:
        rad_top = -rad_top

    # Grip lower third of roll (t=0.20, ~4-5 cm protruding past pinky matching ref_right_hand.png)
    roll_c = p_low + axis * (0.20 * ROLL_LENGTH_M)

    # Save exact wrist radial-back-top offset and iterate minimally if any skin vertex penetrates paper
    base_wrist = roll_c + rad_top * (ROLL_OUTER_R + 0.024) + rad_front * (-0.008) - axis * 0.012
    push_dir = (rad_top * 0.65 + rad_front * 0.76).normalized()
    pole_r = (-left * 0.85 - out_n * 0.45 - up * 0.15).normalized()

    desired_fwd = (rad_front * 0.85 - rad_top * 0.52).normalized()
    desired_palm_n = -(rad_top * 0.65 + rad_front * 0.76).normalized()

    best_nudge = 0.0
    for attempt in range(8):
        w_r = base_wrist + push_dir * (attempt * 0.003)
        solve_two_bone_ik(arm, "mixamorig:RightArm", "mixamorig:RightForeArm", w_r, pole_r)
        # Reset hand & finger pose before orienting
        for bn in (pb.name for pb in arm.pose.bones if "RightHand" in pb.name):
            arm.pose.bones[bn].rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        bpy.context.view_layer.update()

        orient_hand_basis(arm, "Right", desired_fwd, desired_palm_n, forearm_share=0.45)
        pn_dot = hand_palm_normal(arm, "Right").dot(desired_palm_n)
        if attempt == 0:
            print(f"[RightIK] palm_n alignment dot={pn_dot:+.3f} (target > +0.95)")
        # Flip adduction sign so all 4 fingers rest neatly side-by-side across the paper front
        adduct_fingers(arm, "Right", {"Index": 8.0, "Middle": 1.5, "Ring": -5.0, "Pinky": -11.0})
        wrap_right_fingers_around_roll(arm, p_low, axis)

        # Aim right thumb softly DOWN & ALONG the front-upper edge of the paper roll (matching ref_right_hand.png!)
        t_dir1 = (rad_front * 0.55 - rad_top * 0.25 + axis * 0.80).normalized()
        t_dir2 = (rad_front * 0.65 - rad_top * 0.45 + axis * 0.61).normalized()
        t_dir3 = (rad_front * 0.62 - rad_top * 0.62 + axis * 0.48).normalized()
        aim_bone_toward(arm, "mixamorig:RightHandThumb1", bone_head_world(arm, "mixamorig:RightHandThumb1") + t_dir1 * 0.04)
        aim_bone_toward(arm, "mixamorig:RightHandThumb2", bone_head_world(arm, "mixamorig:RightHandThumb2") + t_dir2 * 0.04)
        aim_bone_toward(arm, "mixamorig:RightHandThumb3", bone_head_world(arm, "mixamorig:RightHandThumb3") + t_dir3 * 0.04)

        v_w = get_evaluated_verts(master)
        r_clr = min_cyl_clearance_np(v_w[masks["is_right_hand"]], p_low, axis, ROLL_LENGTH_M, ROLL_OUTER_R)
        best_nudge = attempt * 0.003
        if r_clr >= -0.0015:
            break

    # Back off thumb slightly if it alone is the penetrating vertex
    for _ in range(5):
        v_w = get_evaluated_verts(master)
        r_clr = min_cyl_clearance_np(v_w[masks["is_right_hand"]], p_low, axis, ROLL_LENGTH_M, ROLL_OUTER_R)
        if r_clr >= -0.0015:
            break
        t_curl_ax = hand_curl_axis(arm, "Right")
        rotate_bone_world(arm, "mixamorig:RightHandThumb1", t_curl_ax, -10.0)

    print(f"[RightIK] Overhand grip solved (wrist nudge={best_nudge*1000:.1f} mm, final r_clr={r_clr*1000:+.1f} mm)")


    # ---------------------------------------------------------------------------
# Procedural Spiral Blueprint & Navy/Gold Belly-Band
# ---------------------------------------------------------------------------
def create_vellum_blueprint_image(plan_tex_path: Path) -> bpy.types.Image:
    src = bpy.data.images.load(str(plan_tex_path))
    w, h = src.size
    px = np.empty(w * h * 4, dtype=np.float32)
    src.pixels.foreach_get(px)
    rgb = px.reshape(h, w, 4)[:, :, :3]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    ink = np.clip((0.90 - lum) / 0.65, 0.0, 1.0)
    vellum = np.array([0.89, 0.85, 0.77], dtype=np.float32)
    ink_col = np.array([0.21, 0.19, 0.17], dtype=np.float32)
    out_rgb = vellum[None, None, :] * (1.0 - ink[:, :, None] * 0.78) + ink_col[None, None, :] * (ink[:, :, None] * 0.78)
    rng = np.random.default_rng(42)
    out_rgb = np.clip(out_rgb + rng.normal(0.0, 0.010, size=(h, w, 1)).astype(np.float32), 0.0, 1.0)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = out_rgb
    img = bpy.data.images.new("blueprint_paper_vellum", width=w, height=h, alpha=False)
    img.pixels.foreach_set(rgba.ravel())
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp = tf.name
    img.filepath_raw = tmp
    img.file_format = "PNG"
    img.save()
    img.pack()
    bpy.data.images.remove(src)
    Path(tmp).unlink(missing_ok=True)
    return img


def create_band_images() -> tuple[bpy.types.Image, bpy.types.Image]:
    w, h = 1024, 512
    navy = np.array([0.055, 0.082, 0.145], dtype=np.float32)
    gold = np.array([0.74, 0.60, 0.36], dtype=np.float32)
    rgb = np.broadcast_to(navy, (h, w, 3)).copy()
    rough = np.full((h, w), 0.84, dtype=np.float32)
    for y0, y1 in ((28, 36), (48, 52), (h - 36, h - 28), (h - 52, h - 48)):
        rgb[y0:y1, :, :] = gold
        rough[y0:y1, :] = 0.34
    for cx in (int(w * 0.25), int(w * 0.75)):
        rgb[h // 2 - 4 : h // 2 + 4, cx - 72 : cx + 72, :] = gold * 0.90 + navy * 0.10
        rough[h // 2 - 4 : h // 2 + 4, cx - 72 : cx + 72] = 0.38
        rgb[h // 2 - 42 : h // 2 + 42, cx - 3 : cx + 3, :] = gold * 0.88 + navy * 0.12
        rough[h // 2 - 42 : h // 2 + 42, cx - 3 : cx + 3] = 0.38
    rng = np.random.default_rng(7)
    rgb = np.clip(rgb + rng.normal(0.0, 0.008, size=(h, w, 1)).astype(np.float32), 0.0, 1.0)

    rgba_c = np.ones((h, w, 4), dtype=np.float32)
    rgba_c[:, :, :3] = rgb
    col_img = bpy.data.images.new("blueprint_band_albedo", width=w, height=h, alpha=False)
    col_img.pixels.foreach_set(rgba_c.ravel())
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as t1:
        p1 = t1.name
    col_img.filepath_raw = p1
    col_img.file_format = "PNG"
    col_img.save()
    col_img.pack()
    Path(p1).unlink(missing_ok=True)

    rgba_r = np.ones((h, w, 4), dtype=np.float32)
    rgba_r[:, :, :3] = rough[:, :, None]
    r_img = bpy.data.images.new("blueprint_band_rough", width=w, height=h, alpha=False)
    r_img.colorspace_settings.name = "Non-Color"
    r_img.pixels.foreach_set(rgba_r.ravel())
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as t2:
        p2 = t2.name
    r_img.filepath_raw = p2
    r_img.file_format = "PNG"
    r_img.save()
    r_img.pack()
    Path(p2).unlink(missing_ok=True)
    return col_img, r_img


def make_frame(p_low: Vector, p_high: Vector, out_n: Vector) -> Matrix:
    axis = (p_high - p_low).normalized()
    x_dir = (out_n - axis * out_n.dot(axis)).normalized()
    y_dir = axis.cross(x_dir).normalized()
    m = Matrix.Identity(4)
    m[0][0], m[1][0], m[2][0] = x_dir.x, x_dir.y, x_dir.z
    m[0][1], m[1][1], m[2][1] = y_dir.x, y_dir.y, y_dir.z
    m[0][2], m[1][2], m[2][2] = axis.x, axis.y, axis.z
    m.translation = p_low
    return m


def build_spiral_blueprint_mesh(
    p_low: Vector, p_high: Vector, out_n: Vector, plan_tex: Path
) -> tuple[bpy.types.Object, bpy.types.Object]:
    frame = make_frame(p_low, p_high, out_n)
    n_ang = int(round(64 * ROLL_TURNS)) + 1
    thetas = np.linspace(0.0, ROLL_TURNS * 2.0 * math.pi, n_ang)
    radii_in = np.linspace(ROLL_INNER_R, ROLL_OUTER_R - PAPER_THICKNESS_M, n_ang)
    radii_out = radii_in + PAPER_THICKNESS_M

    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int, int]] = []

    def add_ring(pa, pb, ua, ub):
        base = len(verts)
        m = len(pa)
        for p, uv in zip(pa, ua):
            verts.append((p.x, p.y, p.z))
            uvs.append(uv)
        for p, uv in zip(pb, ub):
            verts.append((p.x, p.y, p.z))
            uvs.append(uv)
        for i in range(m - 1):
            faces.append((base + i, base + i + 1, base + m + i + 1, base + m + i))

    o0 = [Vector((r * math.cos(t), r * math.sin(t), 0.0)) for r, t in zip(radii_out, thetas)]
    o1 = [Vector((r * math.cos(t), r * math.sin(t), ROLL_LENGTH_M)) for r, t in zip(radii_out, thetas)]
    i0 = [Vector((r * math.cos(t), r * math.sin(t), 0.0)) for r, t in zip(radii_in, thetas)]
    i1 = [Vector((r * math.cos(t), r * math.sin(t), ROLL_LENGTH_M)) for r, t in zip(radii_in, thetas)]
    u_lin = np.linspace(0.0, ROLL_TURNS, n_ang)
    uv0 = [(float(u), 0.0) for u in u_lin]
    uv1 = [(float(u), 1.0) for u in u_lin]

    add_ring(o0, o1, uv0, uv1)
    add_ring(i1, i0, uv1, uv0)
    add_ring(i0, o0, uv0, uv0)
    add_ring(o1, i1, uv1, uv1)
    for idx in (0, n_ang - 1):
        base = len(verts)
        for p in (o0[idx], o1[idx], i1[idx], i0[idx]):
            verts.append((p.x, p.y, p.z))
            uvs.append((0.02, 0.02))
        faces.append((base, base + 3, base + 2, base + 1) if idx == 0 else (base, base + 1, base + 2, base + 3))

    pm = bpy.data.meshes.new("BlueprintPaperMesh")
    pm.from_pydata(verts, [], faces)
    pm.update()
    uv_l = pm.uv_layers.new(name="UVMap")
    for poly in pm.polygons:
        poly.use_smooth = True
        for li in poly.loop_indices:
            uv_l.data[li].uv = uvs[pm.loops[li].vertex_index]
    paper_obj = bpy.data.objects.new("BlueprintPaper", pm)
    paper_obj.matrix_world = frame
    bpy.context.scene.collection.objects.link(paper_obj)

    mat_p = bpy.data.materials.new("blueprint_paper")
    nt = mat_p.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.86
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = create_vellum_blueprint_image(plan_tex)
    nt.links.new(tx.outputs["Color"], bsdf.inputs["Base Color"])
    paper_obj.data.materials.append(mat_p)

    # Belly-band
    bz0 = ROLL_LENGTH_M * BAND_T_POS - BAND_WIDTH_M * 0.5
    bz1 = bz0 + BAND_WIDTH_M
    br_in, br_out = ROLL_OUTER_R + 0.0004, ROLL_OUTER_R + 0.0010
    bt = np.linspace(0.0, 2.0 * math.pi, 65)
    bv, buv, bf = [], [], []

    def add_b(pa, pb, ua, ub):
        base = len(bv)
        m = len(pa)
        for p, uv in zip(pa, ua):
            bv.append((p.x, p.y, p.z))
            buv.append(uv)
        for p, uv in zip(pb, ub):
            bv.append((p.x, p.y, p.z))
            buv.append(uv)
        for i in range(m - 1):
            bf.append((base + i, base + i + 1, base + m + i + 1, base + m + i))

    bo0 = [Vector((br_out * math.cos(t), br_out * math.sin(t), bz0)) for t in bt]
    bo1 = [Vector((br_out * math.cos(t), br_out * math.sin(t), bz1)) for t in bt]
    bi0 = [Vector((br_in * math.cos(t), br_in * math.sin(t), bz0)) for t in bt]
    bi1 = [Vector((br_in * math.cos(t), br_in * math.sin(t), bz1)) for t in bt]
    u0 = [(i / 64.0, 0.0) for i in range(65)]
    u1 = [(i / 64.0, 1.0) for i in range(65)]
    add_b(bo0, bo1, u0, u1)
    add_b(bi1, bi0, u1, u0)
    add_b(bi0, bo0, u0, u0)
    add_b(bo1, bi1, u1, u1)

    bm = bpy.data.meshes.new("BlueprintBandMesh")
    bm.from_pydata(bv, [], bf)
    bm.update()
    buv_l = bm.uv_layers.new(name="UVMap")
    for poly in bm.polygons:
        poly.use_smooth = True
        for li in poly.loop_indices:
            buv_l.data[li].uv = buv[bm.loops[li].vertex_index]
    band_obj = bpy.data.objects.new("BlueprintBand", bm)
    band_obj.matrix_world = frame
    bpy.context.scene.collection.objects.link(band_obj)

    col_img, r_img = create_band_images()
    mat_b = bpy.data.materials.new("blueprint_band")
    nt_b = mat_b.node_tree
    bsdf_b = nt_b.nodes["Principled BSDF"]
    if "Specular IOR Level" in bsdf_b.inputs:
        bsdf_b.inputs["Specular IOR Level"].default_value = 0.35
    tc = nt_b.nodes.new("ShaderNodeTexImage")
    tc.image = col_img
    tr = nt_b.nodes.new("ShaderNodeTexImage")
    tr.image = r_img
    nt_b.links.new(tc.outputs["Color"], bsdf_b.inputs["Base Color"])
    nt_b.links.new(tr.outputs["Color"], bsdf_b.inputs["Roughness"])
    band_obj.data.materials.append(mat_b)
    return paper_obj, band_obj


# ---------------------------------------------------------------------------
# Diagnostics, Grounding & Export
# ---------------------------------------------------------------------------
def report_diagnostics(
    arm: bpy.types.Object,
    master: bpy.types.Object,
    masks: dict[str, np.ndarray],
    p_low: Vector,
    axis: Vector,
) -> None:
    v_w = get_evaluated_verts(master)
    r_fz = float(v_w[masks["is_right_foot"], 2].min())
    l_fz = float(v_w[masks["is_left_foot"], 2].min())
    blazer_clr = min_cyl_clearance_np(v_w[masks["is_torso_core"]], p_low, axis, ROLL_LENGTH_M, ROLL_OUTER_R, t_min=0.0, t_max=ROLL_LENGTH_M)
    sleeve_clr = min_cyl_clearance_np(v_w[masks["is_left_sleeve"]], p_low, axis, ROLL_LENGTH_M, ROLL_OUTER_R, t_min=0.33, t_max=ROLL_LENGTH_M + 0.02)
    rhand_clr = min_cyl_clearance_np(v_w[masks["is_right_hand"]], p_low, axis, ROLL_LENGTH_M, ROLL_OUTER_R)
    tip_dists = [
        cyl_signed_dist(bone_tail_world(arm, f"mixamorig:RightHand{f}3"), p_low, axis, ROLL_OUTER_R) * 1000.0
        for f in ("Index", "Middle", "Ring", "Pinky")
    ]

    lh = v_w[masks["is_left_hand"]]
    hip = v_w[masks["is_torso_core"]]
    hip_l = hip[(hip[:, 2] > 0.72) & (hip[:, 2] < 0.96) & (hip[:, 0] > 0.04)]
    lh_clr = 999.0
    if len(lh) > 0 and len(hip_l) > 0:
        d2 = np.sum((lh[:: max(1, len(lh) // 300), None, :] - hip_l[None, :: max(1, len(hip_l) // 1200), :]) ** 2, axis=2)
        lh_clr = float(np.sqrt(d2.min()))

    print("=== PHYSICS-FIRST POSE DIAGNOSTICS ===")
    print(f"  Foot min Z:          right={r_fz*1000:+.1f} mm, left={l_fz*1000:+.1f} mm (diff={abs(r_fz-l_fz)*1000:.1f} mm)")
    print(f"  Blueprint angle:     {math.degrees(math.asin(axis.z)):.1f} deg from horizontal")
    print(f"  Roll->Blazer clr:    {blazer_clr*1000:+.1f} mm (target +2..+6 mm flush)")
    print(f"  Roll->LeftSleeve clr:{sleeve_clr*1000:+.1f} mm (target +0.5..+6 mm cradle)")
    print(f"  R-Hand->Roll clr:    min={rhand_clr*1000:+.1f} mm; fingertips={[round(x,1) for x in tip_dists]} mm")
    print(f"  L-Hand->Hip/Leg clr: {lh_clr*1000:+.1f} mm (target >= +2 mm)")


def bake_ground_and_export(
    arm: bpy.types.Object,
    master: bpy.types.Object,
    paper: bpy.types.Object,
    band: bpy.types.Object,
    out_glb: Path,
) -> None:
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    master.select_set(True)
    bpy.context.view_layer.objects.active = master
    bpy.ops.object.modifier_apply(modifier="MixamoArmature")
    bpy.data.objects.remove(arm, do_unlink=True)

    coords = np.empty(len(master.data.vertices) * 3, dtype=np.float32)
    master.data.vertices.foreach_get("co", coords)
    coords = coords.reshape(-1, 3)
    min_z = float(coords[:, 2].min())
    cx = float(0.5 * (coords[:, 0].min() + coords[:, 0].max()))
    cy = float(0.5 * (coords[:, 1].min() + coords[:, 1].max()))

    shift = Vector((-cx, -cy, -min_z))
    for obj in (master, paper, band):
        obj.location += shift
    bpy.context.view_layer.update()

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        export_image_format="AUTO",
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
    )
    print(f"[Export] Wrote {out_glb} ({out_glb.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    args = parse_args()
    arm, fbx_mesh, master = import_and_align(args.rig_fbx, args.master_glb)
    masks = transfer_and_clean_weights(arm, fbx_mesh, master)
    out_n, left, up = pose_lower_body_and_head(arm, master, masks)
    l_crook = pose_left_arm_cradle_frame(arm, master, masks, out_n, left, up)
    p_low, p_high, axis = seat_blueprint_flush_on_blazer(arm, master, masks, l_crook, out_n, left, up)
    solve_right_arm_overhand_grip(arm, master, masks, p_low, axis, out_n, left, up)
    paper, band = build_spiral_blueprint_mesh(p_low, p_high, out_n, args.plan_tex)
    report_diagnostics(arm, master, masks, p_low, axis)
    bake_ground_and_export(arm, master, paper, band, args.out_glb)


if __name__ == "__main__":
    main()
