# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake-local impact meshes and native Blender playback."""
from array import array
from collections import Counter
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Vector, Quaternion
from bpy_extras.anim_utils import action_get_channelbag_for_slot

from .cache import key_transforms
from .export import action_bindings
from .fracture import geometry, surface
from .intent_v2 import impact_samples as samples, impact_column

CACHE = "physika_impact_playback"


def impact_geometry(obj):
    scene = bpy.context.scene
    generated = any(entry["root"] and entry["object"] == obj and obj.animation_data
                    and entry.get("visibility") == obj.animation_data.action
                    for entry in scene.get(CACHE, {}).values())
    if (not generated and (obj.animation_data or obj.hide_viewport or obj.hide_render)) or obj.parent or obj.children:
        raise ValueError(f"{obj.name}: use a visible standalone unanimated impact mesh")
    _, points = geometry(obj)
    return points, [tuple(t.vertices) for t in obj.data.loop_triangles]


def clear(scene):
    if CACHE not in scene:
        return
    pieces = {}
    for entry in scene[CACHE].values():
        obj = entry["object"]
        if not obj:
            continue
        action = obj.animation_data and obj.animation_data.action
        if entry["root"]:
            ad = obj.animation_data
            generated = entry.get("visibility")
            # A generated action may now live on an NLA strip. Find its
            # original slot independently of the currently active action.
            if generated:
                handle = entry.get("slot")
                slot = next((s for s in generated.slots if handle is None or s.handle == handle), None)
                if slot and any(user != obj for user in slot.users()):
                    # Clear only this object's bindings, keeping edits on its other channels.
                    bindings = [b for b in action_bindings(ad) if b.action == generated and b.action_slot == slot] if ad else []
                    if bindings:
                        generated = generated.copy()
                        slot = next(s for s in generated.slots if s.handle == slot.handle)
                        for binding in bindings:
                            binding.action = generated
                            binding.action_slot = slot
                        action = ad.action
                    else:
                        slot = None
                bag = action_get_channelbag_for_slot(generated, slot) if slot else None
                if bag:
                    for curve in list(bag.fcurves):
                        if curve.data_path in {"hide_render", "hide_viewport"}:
                            bag.fcurves.remove(curve)
                    if (not bag.fcurves and action == generated and ad.action_slot == slot
                            and not ad.drivers and not ad.nla_tracks):
                        obj.animation_data_clear()
                del entry["visibility"]
                action = generated
            obj.hide_render = obj.hide_viewport = False
        else:
            links = set(entry.get("links", {}).values())
            if entry.get("master"):
                links.add(scene.collection)
            # 0.4.2 recorded no placements. Only links local to this scene can belong to that bake.
            pieces[obj] = links if "links" in entry else None
            continue
        if action and not action.users:
            bpy.data.actions.remove(action)
    del scene[CACHE]
    if pieces:
        clear_pieces(scene, pieces)


def clear_pieces(scene, pieces):
    """Only a fragment used exclusively by this bake can go. Count weak ID references too."""
    from . import shared_collections
    local, shared = shared_collections(scene)
    owned = local - shared
    for layer in scene.view_layers:
        layer.update()
    bases = Counter(obj for layer in scene.view_layers for obj in layer.objects)
    keep, detached = set(), {}
    dependencies = {obj: [] for obj in pieces}
    for obj, users in bpy.data.user_map(subset=pieces).items():
        links = set(obj.users_collection)
        ours = owned.intersection(links)
        if pieces[obj] is not None:
            ours.intersection_update(pieces[obj])
        if links - ours:
            detached[obj] = ours
        # Blender reports the master collection and the view-layer bases as
        # references from the scene. Any additional reference belongs to the artist.
        if scene.user_of_id(obj) == bases[obj] + (scene.collection in ours):
            users.discard(scene)
        for collection in ours:
            if collection.user_of_id(obj) == 1:
                users.discard(collection)
        if obj.use_fake_user or links - ours or users - pieces.keys():
            keep.add(obj)
        for user in pieces.keys() & users:
            dependencies[user].append(obj)
    # An adopted fragment may itself refer to other fragments.
    pending = list(keep)
    while pending:
        for obj in dependencies[pending.pop()]:
            if obj not in keep:
                keep.add(obj)
                pending.append(obj)
    for obj, collections in detached.items():
        for collection in collections:
            collection.objects.unlink(obj)
    for obj in pieces.keys() - keep:
        mesh = obj.data
        action = obj.animation_data and obj.animation_data.action
        bpy.data.objects.remove(obj, do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        if action and not action.users:
            bpy.data.actions.remove(action)


def visibility(obj, frame, hidden):
    for path in ("hide_render", "hide_viewport"):
        setattr(obj, path, not hidden)
        obj.keyframe_insert(path, frame=frame - 1)
        setattr(obj, path, hidden)
        obj.keyframe_insert(path, frame=frame)


def placements(scene, reader, additions):
    """Resolve fragment links before any visibility keys or slots change."""
    if reader is None or "impact.births" not in reader.manifest["schemas"]:
        return {}
    from . import shared_collections
    local, shared = shared_collections(scene)
    names = {int(o["piece"]): o["name"] for o in reader.manifest["objects"] if o["piece"] != "0"}
    links = {}
    for tick in reader.ticks():
        for i, parent in zip(impact_column(reader, tick, "births", "id"),
                             impact_column(reader, tick, "births", "parent"), strict=True):
            if parent not in links:
                src = scene.objects[names[parent]]
                groups = [c for c in src.users_collection if c in local]
                if shared.intersection(groups):
                    raise ValueError(f"{src.name}: put the impact source in a single-scene, non-instanced collection.")
                links[parent] = src, groups
            links[i] = links[parent]
            for group in additions:
                if group in links[i][1]:
                    additions[group] += 1
                    break
    return links


@contextmanager
def install(scene, reader, first, links):
    if not links:
        yield
        return
    scene[CACHE] = {}
    roots, objects, retired, previous = {}, {}, set(), {}
    tracks = {}
    try:
        for i, frame, birth, pose in samples(reader, first):
            if pose:
                x, y, z, a, b, c, w = pose
                obj = objects[i]
                q = Quaternion((w, a, b, c))
                if i in previous and q.dot(previous[i]) < 0:
                    q.negate()
                previous[i] = q
                track = tracks[i]
                if frame != obj["physika_birth"] + len(track) // 7:
                    raise ValueError("Nonconsecutive impact poses")
                track.extend((x, y, z, *q))
                continue
            parent, mass, vertices, faces = birth
            if parent not in objects:
                src, collections = links[parent]
                objects[parent] = src
                roots[parent] = src, geometry(src)[1], collections
                scene[CACHE][str(parent)] = dict(object=src, root=True)
            if parent not in retired:
                if objects[parent].get("physika_birth") == frame:
                    # A whole generation can pass between adjacent samples.
                    unused = objects[parent].animation_data.action
                    objects[parent].animation_data_clear()
                    if not unused.users:
                        bpy.data.actions.remove(unused)
                    objects[parent].hide_render = objects[parent].hide_viewport = True
                else:
                    visibility(objects[parent], frame, True)
                    if parent not in tracks:
                        ad = objects[parent].animation_data
                        entry = scene[CACHE][str(parent)]
                        entry["slot"] = ad.action_slot.handle
                        entry["visibility"] = ad.action
                retired.add(parent)
            src, positions, collections = roots[i] = roots[parent]
            mesh = bpy.data.meshes.new(src.name + " fragment")
            obj = objects[i] = bpy.data.objects.new(mesh.name, mesh)
            # The scene master is embedded and cannot be stored as an ID property.
            groups = {str(j): c for j, c in enumerate(collections) if c != scene.collection}
            scene[CACHE][str(i)] = dict(object=obj, root=False, links=groups, master=scene.collection in collections)
            mesh.from_pydata(vertices, [], [f[1:] for f in faces])
            surface(src, mesh, Vector(), faces, positions)
            for collection in collections:
                collection.objects.link(obj)
            obj.rotation_mode = 'QUATERNION'
            obj["physika_mass"] = mass
            obj["physika_parent"] = objects[parent]
            obj["physika_birth"] = frame
            tracks[i] = array("f")
            visibility(obj, frame, False)
        for i, track in tracks.items():
            if track:
                obj = objects[i]
                key_transforms(obj, obj["physika_birth"], np.frombuffer(track, dtype=np.float32).reshape(-1, 7),
                               {"location": 0, "rotation_quaternion": 3})
        # RNA keeps the last values written during insertion until time
        # advances. Evaluate just our curves to preserve unrelated edits.
        for obj in objects.values():
            ad = obj.animation_data
            if not ad or not ad.action:
                continue
            bag = action_get_channelbag_for_slot(ad.action, ad.action_slot)
            for curve in bag.fcurves:
                value = curve.evaluate(scene.frame_current_final)
                if curve.data_path in {"hide_render", "hide_viewport"}:
                    setattr(obj, curve.data_path, bool(value))
                else:
                    getattr(obj, curve.data_path)[curve.array_index] = value
        if not roots:
            del scene[CACHE]
        scene.update_tag()
        bpy.context.view_layer.update()
        yield
    except BaseException:
        clear(scene)
        raise
