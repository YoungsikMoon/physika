# SPDX-License-Identifier: MIT OR Apache-2.0
"""A curtain of 46,000 points whose folds start inside the front of a window sill, between two walls: it is baked, soon, and no
launch keeps a graphics card for long. Run with the installed extension; after --: the last frame, if not 4.

On 27 December the sill was sent metres through walls and curtain, until no two faces met: frame 2 never ended, or the card was lost."""
from functools import partial
from pathlib import Path
import sys
import tempfile
import time

import bpy
import numpy as np
from physika import _addon as addon

LAUNCH = 1  # s for the longest launch: Windows takes a card with a screen away after 2
last = int((sys.argv[sys.argv.index('--') + 1:] or ['4'])[0]) if '--' in sys.argv else 4
# The full shot took 12 minutes on the Windows T4. Keep the short hang test's deadline.
SOON = 3600 if addon.sheets.chosen() == 'cpu' else 1800 if last >= 144 else 600
bpy.ops.wm.read_homefile(use_empty=True)
wide, high = 241, 191  # points
u, v = np.meshgrid(np.linspace(-1, 1, wide), np.linspace(0, 1, high))
folds = .085 * np.cos(13 * np.pi * u) * (.55 + .45 * (1 - v))
points = np.stack([1.13 * u, folds, .07 + 2.86 * v], -1).reshape(-1, 3)
at = np.arange(wide * high).reshape(high, wide)
faces = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], -1).reshape(-1, 4)
mesh = bpy.data.meshes.new('Curtain')
mesh.from_pydata(points.tolist(), [], faces.tolist())
curtain = bpy.data.objects.new('Curtain', mesh)
bpy.context.collection.objects.link(curtain)
curtain.vertex_groups.new(name='Pin').add(at[-1].tolist(), 1, 'REPLACE')
cloth = curtain.modifiers.new('Cloth', 'CLOTH')
cloth.settings.vertex_group_mass = 'Pin'
cloth.settings.mass, cloth.settings.time_scale, cloth.settings.bending_stiffness = .45, .5, .15
cloth.collision_settings.use_self_collision = True
cloth.point_cache.frame_end = bpy.context.scene.frame_end = last


def slab(name, low, top, bevel=0):
    low, top = np.array(low), np.array(top)
    bpy.ops.mesh.primitive_cube_add(size=1, location=tuple((low + top) / 2))
    o = bpy.context.object
    o.name, o.scale = name, tuple(top - low)
    bpy.ops.object.transform_apply(location=False)
    if bevel:
        m = o.modifiers.new('Bevel', 'BEVEL')
        m.width, m.segments = bevel, 2
    o.modifiers.new('Collision', 'COLLISION')
    return o


slab('Floor', (-3.4, -4, -.05), (3.6, 3, 0))
slab('Sill', (-.9, .055, .345), (.9, .43, .392), .004)  # the folds reach .085
for name, low, top in ('Wall', -3.4, -.82), ('Wall.001', .82, 3.6):  # the window is between them
    slab(name, (low, .155, 0), (top, .435, 3.3))
sheets, waits, begin = addon.sheets, [0.], time.monotonic()


def watched(make, *args, go_on=None, **k):
    """The solver, timed from one question whether to go on to the next: a card is asked between two launches. Ended when it takes too long."""
    last, done = [None], []

    def ask():
        now = time.monotonic()
        if last[0] and done:  # the first step compiles
            waits.append(now - last[0])
        last[0] = now
        return now - begin < SOON and (not go_on or bool(go_on.value if hasattr(go_on, 'value') else go_on()))
    it = make(*args, go_on=ask, **k)
    step = it.step

    def one(*args, **k):
        last[0] = time.monotonic()
        got = step(*args, **k)
        ask()
        done.append(1)
        return got
    it.step = one
    return it


library = sheets.library()
library.cloth = partial(watched, library.cloth)
bpy.ops.object.select_all(action='DESELECT')
curtain.select_set(True)
bpy.context.view_layer.objects.active = curtain
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp) / 'through.blend'))
    begin = time.monotonic()
    got = bpy.ops.physika.bake_cloth()
    taken = time.monotonic() - begin
    assert taken < SOON, f'ended after {taken:.0f} s'
    assert got == {'FINISHED'}, got
    assert cloth.point_cache.is_baked and f'{last} frames' in cloth.point_cache.info, cloth.point_cache.info
    done = []
    for frame in range(1, last + 1):
        bpy.context.scene.frame_set(frame)
        got = curtain.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        now = np.empty(3 * len(got.vertices), np.float32)
        got.vertices.foreach_get('co', now)
        assert np.isfinite(now).all(), frame
        done.append(now.reshape(-1, 3))
    far = float(np.abs(done[-1] - done[0]).max())
    assert 0 < far < .5, far  # it hangs on, and isn't thrown about
    longest = max(waits)
    print(f'through: {len(points)} points, {last} frames in {taken:.1f} s on {sheets.chosen()}, farthest from the start {far:.3f} m, '
          f'longest from one launch to the next {1e3 * longest:.0f} ms')
    assert sheets.chosen() == 'cpu' or longest < LAUNCH, longest
if sys.platform == 'win32':
    import ctypes as ct

    class Counters(ct.Structure):
        _fields_ = [('size', ct.c_uint32), ('faults', ct.c_uint32), ('peak', ct.c_size_t),
                    ('remaining', ct.c_size_t * 7)]

    memory = Counters()
    memory.size = ct.sizeof(memory)
    if not ct.windll.kernel32.K32GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(memory), memory.size):
        raise ct.WinError()
    print(f'through: peak process working set {memory.peak / 2**20:.0f} MiB')
print('PASS through', flush=True)
