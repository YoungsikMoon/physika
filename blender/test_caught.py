# SPDX-License-Identifier: GPL-3.0-or-later
"""Feed known counts into real hair bakes, independently of the contact solver."""
from unittest.mock import patch

import bpy
import numpy as np


def caught(addon, obj, seen, points):
    scene = bpy.context.scene
    scene.unit_settings.system, scene.unit_settings.scale_length = 'METRIC', .01
    scene.frame_start, scene.frame_end = 10, 12
    obj.delta_location = (12, -7, 3)
    if obj.type == 'MESH':
        cache = obj.particle_systems[0].point_cache
        cache.frame_start, cache.frame_end = 10, 12
    scene.frame_set(10)
    expected = seen(obj, (11, 12)) if obj.type == 'CURVES' else None
    solver = addon.strands.Locks.solver
    counts = iter((1, 2))

    def controlled(take, made):
        hair = solver(take, made)
        step = hair.step

        def report(**motion):
            result = step(**motion)
            count = next(counts)
            return dict(result, caught=count, caught_hair=count - 1)
        hair.step = report
        return hair

    with patch.object(addon.strands.Locks, 'solver', controlled):
        result = addon.bake_hair(obj)
    if expected is None:  # particle roots in Blender's own playback of the completed cache
        expected = seen(obj, (11, 12))
    found = result['caught']
    assert result['frames'] == 3 and set(found) == {11, 12}, result
    for i, frame in enumerate((11, 12)):
        count, root = found[frame]
        assert count == i + 1 and np.allclose(root, expected[i][points * i], atol=1e-5, rtol=0), (frame, root, expected[i][points * i])
    message = addon.cloth_panel.told(3, result['seconds'], result['device'], result['why'], caught=found)
    assert 'Hair caught in 2 frames. Check frame 12 for clipping' in message, message
    print('PASS caught', obj.type, flush=True)
