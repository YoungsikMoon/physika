# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene's clock, and Blender's own Hair Dynamics node group."""

import bpy


def frame_position(scene):
    """Return the unremapped time as arguments accepted by Scene.frame_set."""
    # Blender stores negative times with a signed fraction, but frame_set
    # clamps its subframe argument to [0, 1].
    frame, fraction = scene.frame_current, scene.frame_subframe
    return (frame - 1, fraction + 1) if fraction < 0 else (frame, fraction)


def go_to(scene, frame, subframe=0.):
    """Advance a bake after syncing Blender 4.5's view layers."""
    if bpy.app.version[:2] == (4, 5):
        # After a collection is created, two particle systems can rebuild
        # the same object list at once. Have Blender sync it here first.
        for layer in scene.view_layers:
            layer.objects.active
    scene.frame_set(frame, subframe=subframe)


def sample_frame(scene, frame, previous, subframe=0.):
    """Unbaked rigid worlds only advance through consecutive frames, even for a sparse reader."""
    world = scene.rigidbody_world
    if world and world.enabled and not world.point_cache.is_baked:
        point = world.point_cache
        start = point.frame_start
        if previous is not None:
            start = max(start, previous + 1)
        for step in range(start, min(frame, point.frame_end + 1)):
            go_to(scene, step)
    go_to(scene, frame, subframe)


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
