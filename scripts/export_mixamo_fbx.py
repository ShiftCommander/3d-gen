#!/usr/bin/env python3
"""Blender 5.2.2 LTS script: export a clean ~100k-tri Mixamo-ready FBX from Laurent v7 GLB."""
import sys
from pathlib import Path
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
in_glb = Path(argv[0]) if len(argv) > 0 else Path("/Users/tim/code_environments/3d-gen/outputs/laurent_hy3d_v31_1m_pbr_hd.glb")
out_fbx = Path(argv[1]) if len(argv) > 1 else Path("/Users/tim/code_environments/3d-gen/outputs/laurent_mixamo_ready.fbx")

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(in_glb))

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
print(f"[Blender] Imported {len(meshes)} mesh objects")

# Bake world transforms and compute combined bounding box
bpy.ops.object.select_all(action="DESELECT")
for obj in meshes:
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

min_co = Vector((1e9, 1e9, 1e9))
max_co = Vector((-1e9, -1e9, -1e9))
for obj in meshes:
    for v in obj.data.vertices:
        for i in range(3):
            if v.co[i] < min_co[i]:
                min_co[i] = v.co[i]
            if v.co[i] > max_co[i]:
                max_co[i] = v.co[i]

height = max_co.z - min_co.z
scale_to_175 = 1.75 / max(height, 1e-6)
cx = 0.5 * (min_co.x + max_co.x)
cy = 0.5 * (min_co.y + max_co.y)
z0 = min_co.z

# Ground at Z=0, center X/Y at 0, scale to 1.75m
for obj in meshes:
    for v in obj.data.vertices:
        v.co.x = (v.co.x - cx) * scale_to_175
        v.co.y = (v.co.y - cy) * scale_to_175
        v.co.z = (v.co.z - z0) * scale_to_175
    obj.data.update()

# Decimate heavy body mesh cleanly to ~95k tris while preserving UVs and all sculpted hands (~15k tris)
total_tris = 0
for obj in meshes:
    n_polys = len(obj.data.polygons)
    if n_polys > 150000:
        target_ratio = 90000.0 / n_polys
        mod = obj.modifiers.new(name="DecimateMixamo", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = target_ratio
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
    elif n_polys > 20000:
        target_ratio = 15000.0 / n_polys
        mod = obj.modifiers.new(name="DecimateHands", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = target_ratio
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
    total_tris += len(obj.data.polygons)
    print(f"  Mesh '{obj.name}': {len(obj.data.polygons):,} polys")

print(f"[Blender] Total polys for Mixamo: {total_tris:,}")

# Join into a single multi-material mesh (Mixamo handles single multi-material mesh most reliably!)
bpy.ops.object.select_all(action="DESELECT")
for obj in meshes:
    obj.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
meshes[0].name = "Laurent"

out_fbx.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.export_scene.fbx(
    filepath=str(out_fbx),
    use_selection=False,
    apply_scale_options="FBX_SCALE_ALL",
    path_mode="COPY",
    embed_textures=True,
    mesh_smooth_type="FACE",
)
print(f"[Blender] Exported Mixamo-ready FBX: {out_fbx} ({out_fbx.stat().st_size / 1e6:.2f} MB)")
