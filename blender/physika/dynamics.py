# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene's clock, and Blender's own Hair Dynamics node group."""

from contextlib import ExitStack
import math
from uuid import uuid4

import bpy
import numpy as np


def frame_position(scene):
    """Return the unremapped time as arguments accepted by Scene.frame_set."""
    # Blender stores negative times with a signed fraction, but frame_set
    # clamps its subframe argument to [0, 1].
    frame, fraction = scene.frame_current, scene.frame_subframe
    return (frame - 1, fraction + 1) if fraction < 0 else (frame, fraction)


def filter_locked(world):
    """A linked scene's field filter can't be changed, so its rebuild can't be delayed."""
    weights = world.effector_weights
    return bool(weights.collection) and weights.is_property_readonly('collection')


def orders_rebuild(scene, worlds, cleanup, filtered):
    """Make the rigid world wait for the parallel mesh evaluations.

    Blender 4.5 and 5.2 wait for geometry at simulation, but already read
    it at world rebuild. Rebuild *does* wait for field transforms. Blender
    evaluates metaball objects and their dependents in a serial pass after
    the parallel work. Give it an empty one with no influence for this step.
    """
    data = bpy.data.metaballs.new('.Physika')
    cleanup.callback(bpy.data.metaballs.remove, data)
    data.update_method = 'NEVER'
    # A distinct family, even if the scene already has metaballs.
    obj = bpy.data.objects.new('.Physika-' + uuid4().hex, data)
    cleanup.callback(bpy.data.objects.remove, obj, do_unlink=False)
    with bpy.context.temp_override(object=obj, active_object=obj):
        bpy.ops.object.forcefield_toggle()
    obj.field.strength = 0.
    scene.collection.objects.link(obj)
    # Deleting a linked field resets the other bodies' point caches.
    cleanup.callback(scene.collection.objects.unlink, obj)

    # Scene.frame_set invokes the handlers for each view layer. Bracket
    # only the evaluation so scripts still see and can edit their filter.
    sync_layers(scene)

    def before(current):
        if current != scene:
            return
        for world in worlds:
            weights = world.effector_weights
            if not weights.collection:
                continue
            # The original collection can be linked from another file.
            group = bpy.data.collections.new('.Physika')
            # Post handlers can still read this ID from the evaluated
            # graph. Restore the pointer first, free only after frame_set.
            cleanup.callback(bpy.data.collections.remove, group, do_unlink=False)
            group.children.link(weights.collection)
            group.objects.link(obj)
            cleanup.callback(group.objects.unlink, obj)
            filtered.callback(setattr, weights, 'collection', weights.collection)
            weights.collection = group
            sync_layers(scene)

    def after(current):
        if current == scene:
            filtered.close()

    handlers = bpy.app.handlers
    handlers.frame_change_pre.append(before)
    cleanup.callback(handlers.frame_change_pre.remove, before)
    handlers.frame_change_post.insert(0, after)
    cleanup.callback(handlers.frame_change_post.remove, after)


def sync_layers(scene):
    if bpy.app.version[:2] == (4, 5):
        # After a collection is created, two particle systems can rebuild
        # the same object list at once. Have Blender sync it here first.
        for layer in scene.view_layers:
            layer.objects.active


def rigid_worlds(scene):
    while scene:
        world = scene.rigidbody_world
        # Handlers can enable a world during the frame change.
        if world and world.collection and any(o.type == 'MESH' for o in world.collection.all_objects):
            yield world
        scene = scene.background_set


def mapped_time(scene, frame, subframe):
    # Blender applies Time Stretching using two binary32 operands.
    r = scene.render
    return np.float32(frame + subframe) * np.float32(r.frame_map_old / r.frame_map_new)


def go_to(scene, frame, subframe=0.):
    """Advance a bake after syncing Blender 4.5's view layers."""
    sync_layers(scene)
    # Background scenes share this graph and its clock. Rebuild is on
    # the second cache frame even when the rigid simulation is baked.
    worlds = list(rigid_worlds(scene))
    if worlds:
        time = mapped_time(scene, frame, subframe)
        rebuilds = [world for world in worlds
                    if time == world.point_cache.frame_start + 1 and not filter_locked(world)]
        if rebuilds:
            with ExitStack() as cleanup, ExitStack() as filtered:
                orders_rebuild(scene, rebuilds, cleanup, filtered)
                return scene.frame_set(frame, subframe=subframe)
    scene.frame_set(frame, subframe=subframe)


def key_position(scene, time):
    # Cache keys are in final scene time. frame_set
    # accepts timeline coordinates and applies the mapping itself.
    render = scene.render
    timeline = float(time)*render.frame_map_new/render.frame_map_old
    # Blender multiplies two binary32 values. When the nearest timeline
    # value maps just below the key, take the first value on its right.
    scale = np.float32(render.frame_map_old/render.frame_map_new)
    timeline = np.float32(timeline)
    if timeline*scale < np.float32(time):
        timeline = np.nextafter(timeline, np.float32(np.inf))
    timeline = float(timeline)
    frame = math.floor(timeline)
    return frame, timeline-frame


def sample_frame(scene, frame, previous):
    """Visit a timeline frame, filling gaps in rigid cache time."""
    if previous is not None:
        previous = math.floor(mapped_time(scene, previous, 0.))
    sample_cache(scene, mapped_time(scene, frame, 0.), previous, (frame, 0.))


def sample_cache(scene, frame, previous, position):
    """Visit missing native keys, then the caller's exact timeline position."""
    def step_to(at, fraction):
        time = mapped_time(scene, at, fraction)
        # Only sampling refuses. go_to also restores the user's frame.
        for world in rigid_worlds(scene):
            if world.enabled and time == world.point_cache.frame_start + 1 and filter_locked(world):
                raise RuntimeError(
                    f"Cannot protect the rigid bodies in scene {world.id_data.name!r} while baking. "
                    "Make that scene local or clear its force-field collection in the source file.")
        go_to(scene, at, subframe=fraction)

    ranges = sorted((cache.frame_start, cache.frame_end) for world in rigid_worlds(scene)
                    if world.enabled and not (cache := world.point_cache).is_baked)
    for start, end in ranges:
        if previous is not None:
            start = max(start, previous + 1)
        for step in range(start, min(math.ceil(frame), end + 1)):
            step_to(*key_position(scene, step))
            previous = step
    step_to(*position)


def is_hair(group):
    return any(s.item_type == 'SOCKET' and s.in_out == 'INPUT' and
               s.name == 'Hair' and s.socket_type == 'NodeSocketGeometry'
               for s in group.interface.items_tree) and has_solver(group)


def has_solver(group, seen=None):
    if seen is None:
        seen = set()
    if not group or group in seen:
        return False
    seen.add(group)
    return any(node.bl_idname == 'GeometryNodeXPBDSolver' or
               node.type == 'GROUP' and has_solver(node.node_tree, seen) for node in group.nodes)


def frame_range(scene):
    # Blender remaps depsgraph time AND native cache lookups. Scaling dt
    # alone would still sample the wrong frames on PC2 playback.
    if scene.render.frame_map_old != scene.render.frame_map_new:
        raise ValueError("Disable time remapping. Set Time Stretching Old and New to the same value.")
    return range(scene.frame_start, scene.frame_end + 1)
