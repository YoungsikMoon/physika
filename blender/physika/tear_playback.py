# SPDX-License-Identifier: GPL-3.0-or-later
"""Import a committed tear take as discrete Blender mesh samples."""
import bpy
import numpy as np
from .dynamics import frame_position, go_to


def install(path, name, start=1, source=None):
    """Samples use world coordinates. An optional source supplies per-triangle materials."""
    scene = bpy.context.scene
    group = bpy.data.collections.new(name)
    try:
        with np.load(path, allow_pickle=False) as cache:
            origin = cache["origin"]
            if origin.shape != (3,) or not np.isfinite(origin).all():
                raise ValueError("Invalid cache origin. Re-export the take.")
            frames = int(cache["frames"])
            for tick in range(frames):
                points, faces = cache[f"p{tick}"], cache[f"f{tick}"]
                if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                        or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
                        or faces.min() < 0 or faces.max() >= len(points)):
                    raise ValueError(f"Invalid tear mesh at tick {tick}. Re-export the take.")
                mesh = bpy.data.meshes.new(f"{name}.{tick:05d}")
                obj = bpy.data.objects.new(mesh.name, mesh)
                group.objects.link(obj)
                obj.location = origin
                mesh.from_pydata(points.tolist(), [], faces.tolist())
                mesh.update()
                if source is not None:
                    if len(source.data.loop_triangles) != len(faces):
                        raise ValueError("Supply the original mesh in bake triangle order")
                    for slot in source.material_slots:
                        mesh.materials.append(slot.material)
                    for poly, tri in zip(mesh.polygons, source.data.loop_triangles):
                        poly.material_index = tri.material_index
                        poly.use_smooth = source.data.polygons[tri.polygon_index].use_smooth
                for offset in (-1, 0, 1):
                    if not 0 <= tick+offset < frames:
                        continue
                    obj.hide_render = obj.hide_viewport = bool(offset)
                    for prop in ("hide_render", "hide_viewport"):
                        obj.keyframe_insert(prop, frame=start+tick+offset)
        scene.collection.children.link(group)
        frame, fraction = frame_position(scene)
        go_to(scene, frame, subframe=fraction)
        return group
    except Exception:
        for obj in list(group.objects):
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(data)
        bpy.data.collections.remove(group)
        raise
