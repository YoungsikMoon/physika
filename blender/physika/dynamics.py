# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene's clock, and Blender's own Hair Dynamics node group."""


def frame_position(scene):
    """Return the unremapped time as arguments accepted by Scene.frame_set."""
    # Blender stores negative times with a signed fraction, but frame_set
    # clamps its subframe argument to [0, 1].
    frame, fraction = scene.frame_current, scene.frame_subframe
    return (frame - 1, fraction + 1) if fraction < 0 else (frame, fraction)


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
