# SPDX-License-Identifier: MIT OR Apache-2.0
"""Cloth cut with Boolean, which leaves triangles of a few micrometres and points next to nothing apart: it is baked, soon, and solved.
Run with the installed extension.

On 27 December a sheet with three holes ended in frame 2: 'The cloth can't be solved here'. Others took ten times as long, unsolved."""
from pathlib import Path
import random
import tempfile
import time

import bpy
import numpy as np
from physika import _addon as addon

sheets = addon.sheets
SOON = 60 if sheets.chosen() != 'cpu' else 3600  # s for all frames
last = 8 if sheets.chosen() != 'cpu' else 3


def height(x, t):
    p = x[t]
    side = np.linalg.norm(p - np.roll(p, 1, 1), axis=2).max(1)
    return np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / side ** 2


def mended(x, t, group=None, sewn=None, own=None, near=3e-4, start=None):
    none = np.zeros(len(x), bool)
    return sheets.mended([x] if start is None else [x, start], t, np.zeros(len(x), int) if group is None else group, none if sewn is None else sewn,
                         none if own is None else own, near)


def faces(x, t):
    """Of a flat sheet: all look up, none is there twice, it is as large as it was, and how flat the flattest is."""
    double = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])[:, 2]
    sides = np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0, return_counts=True)[1]
    assert (double > 0).all() and sides.max() <= 2, (double.min(), sides.max())
    return double.sum() / 2, height(x, t).min()


def meshes():
    """What becomes of flat triangles and near points before anything is solved."""
    one = lambda *which: np.isin(np.arange(6), which)
    # A point, 4, a micrometre above the side from 0 to 1, with the triangle 0 1 5 on the other side of that.
    x = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (.4, 1e-6, 0), (.5, -1, 0)], float)
    t = np.array([(0, 1, 4), (1, 0, 5), (0, 4, 2), (4, 3, 2), (4, 1, 3)], 'i4')
    new, same, many = mended(x, t)
    size, flat = faces(x, new)
    assert same is None and many == 1 and len(new) == 5 and flat > .1 and abs(size - faces(x, t)[0]) < 1e-9 and np.array_equal(new[2:], t[2:]), new
    assert mended(x, new)[0] is new, 'a mesh without flat ones stays what it is'
    for what in dict(group=one(5) * 1), dict(sewn=one(4)), dict(sewn=one(5)), dict(start=x + one(4)[:, None] * (0, .3, 0) - one(5)[:, None] * (.9, 0, 0)):
        assert np.array_equal(mended(x, t, **what)[0], t), f'changed in spite of {what}'
    turned = t.copy()
    turned[1] = 0, 1, 5 # the other way round: no side in common
    assert np.array_equal(mended(x, turned)[0], turned)
    fold = x.copy()
    fold[4] = .4, -.01, .01 # back over the triangle on the other side
    assert np.array_equal(mended(fold, t)[0], t)
    rim = np.delete(t, 1, 0) # its long side is the border now
    assert np.array_equal(mended(x, rim)[0], t[2:]) and np.array_equal(mended(x, rim, sewn=one(0))[0], rim) and np.array_equal(mended(x, rim, own=one(1))[0], rim)
    # Flat at rest, but a large piece of cloth where it starts
    assert np.array_equal(mended(x, rim, start=x + one(4)[:, None] * (0, .5, 0))[0], rim)
    # Many in a row along one side
    n = 30
    x = np.vstack([[(0, 0, 0), (1, 0, 0), (.5, -1, 0)], np.stack([np.linspace(0, 1, n + 2)[1:-1], 1e-5 * np.sin(np.linspace(0, np.pi, n + 2)[1:-1]), np.zeros(n)], 1)])
    row = [0, *range(3, n + 3), 1]
    t = np.array([(1, 0, 2), *((0, row[k], row[k + 1])[::-1] for k in range(1, n + 1))], 'i4')
    new, _, many = mended(x, t)
    assert many >= n and set(new.ravel()) == set(range(n + 3)) and faces(x, new)[1] > .02 and abs(faces(x, new)[0] - faces(x, t)[0]) < 1e-9, faces(x, new)
    # Two points .1 mm apart in the middle of a sheet with sides of 10 mm
    x = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (.5, .495, 0), (.5, .505, 0)], float) * .01
    t = np.array([(0, 1, 4), (1, 5, 4), (1, 2, 5), (2, 3, 5), (3, 4, 5), (3, 0, 4)], 'i4')
    new, same, _ = mended(x, t)
    assert same.tolist() == [0, 1, 2, 3, 4, 4] and len(new) == 4 and 5 not in new and abs(faces(x, new)[0] - 1e-4) < 1e-12, (same, new)
    apart = x + one(5)[:, None] * (0, .001, 0)
    for what in dict(group=one(5) * 1), dict(own=one(4)), dict(near=9e-5), dict(start=apart):
        assert mended(x, t, **what)[1] is None, f'joined in spite of {what}'
    assert mended(x, t[[1, 5]])[1] is None, 'a corner has lost its only triangle'
    ribbon = np.array([(0, 0, 0), (2e-4, 0, 0), (2e-4, .01, 0), (0, .01, 0)])
    assert set(mended(ribbon, np.array([(0, 1, 2), (0, 2, 3)], 'i4'))[0].ravel()) >= {0, 2}, 'a ribbon is gone'
    spike = np.array([(0, 0, 0), (1e-4, 0, 0), (0, .01, 0), (1e-3, .01, .001)]) # closed at its end: folded onto itself two faces would be one
    t = np.array([(0, 1, 3), (1, 0, 2), (0, 3, 2), (1, 2, 3)], 'i4')
    assert mended(spike, t)[1] is None
    # A strip whose cross lines are .1 mm apart doesn't shrink into a point
    n = 200
    x = np.array([(k * 1e-4, y, 0) for k in range(n) for y in (0, .01)])
    t = np.array([q for k in range(0, 2 * n - 2, 2) for q in ((k, k + 2, k + 3), (k, k + 3, k + 1))], 'i4')
    new, same, _ = mended(x, t)
    assert np.linalg.norm(x - x[same], axis=1).max() < 3e-4 and np.array_equal(same[same], same) and abs(faces(x, new)[0] - faces(x, t)[0]) < 3e-6
    print('PASS cut meshes')


def sheet():
    """Three holes in a sheet above a ball."""
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.context.scene.frame_end = last
    r = random.Random(1)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=90, y_subdivisions=90, size=1, location=(0, 0, .32))
    o = bpy.context.object
    for _ in range(3):
        at = r.uniform(-.35, .35), r.uniform(-.35, .35), .32
        bpy.ops.mesh.primitive_cube_add(size=.112, location=at, rotation=(0, 0, r.uniform(0, 1)))
        c = bpy.context.object
        bpy.context.view_layer.objects.active = o
        m = o.modifiers.new('Boolean', 'BOOLEAN')
        m.object, m.operation, m.solver = c, 'DIFFERENCE', 'EXACT'
        bpy.ops.object.modifier_apply(modifier=m.name)
        bpy.data.objects.remove(c)
    cloth = o.modifiers.new('Cloth', 'CLOTH')
    cloth.collision_settings.use_self_collision = True
    cloth.point_cache.frame_end = last
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=.3)
    bpy.context.object.modifiers.new('Collision', 'COLLISION')
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    return o, cloth


def bake(name, o, cloth):
    """Bakes it: solved, soon, nothing torn off or drawn out. Gives where the points are at the end."""
    o.data.calc_loop_triangles()
    x, t = np.array([v.co for v in o.data.vertices]), np.array([k.vertices for k in o.data.loop_triangles])
    flat = (height(x, t) < sheets.FLAT).sum()
    assert flat, 'Boolean cuts well now: this needs another mesh'
    did, make = [], sheets.mended

    def noted(*args):
        did.append(make(*args))
        return did[-1]
    sheets.mended = noted
    try:
        begin = time.monotonic()
        got = bpy.ops.physika.bake_cloth()
        taken = time.monotonic() - begin
    finally:
        sheets.mended = make
    assert got == {'FINISHED'} and cloth.point_cache.is_baked, (got, cloth.point_cache.info)
    take = max(sheets.takes.values(), key=lambda k: k.names == [o.name] and k.done)
    assert len(take.found) == last - 1, take.found # each frame was judged
    (_, same, many), = did
    joined = 0 if same is None else int((same != np.arange(len(same))).sum())
    bpy.context.scene.frame_set(last)
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    now = np.array([v.co for v in e.vertices])
    assert len(now) == len(x) and np.isfinite(now).all(), len(now)
    sides = np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    longer = (np.linalg.norm(now[sides[:, 0]] - now[sides[:, 1]], axis=1) - np.linalg.norm(x[sides[:, 0]] - x[sides[:, 1]], axis=1)).max()
    print(f'cut: {name}, {len(x)} points, {flat} flat triangles, {joined} points joined, {many} diagonals changed, {last} frames in {taken:.1f} s on '
          f'{sheets.chosen()}, {take.unsolved} unsolved, no edge more than {1e3 * longer:.2f} mm longer', flush=True)
    # Blender numbers the faces of a new UV sphere otherwise each time, and the cloth folds otherwise with that. In 80 such scenes on an L4 five had one
    # inexact frame, the last, none had two; the panel names it.
    bad = [f for f, (inexact, _) in take.found.items() if inexact]
    said = sheets.doubted(cloth.point_cache)
    assert len(bad) <= 1 and all(f'Frame {f} is not exact' in said for f in bad), (bad, said)
    assert taken < SOON and joined and many, (taken, joined, many)
    return x, now, longer


def drawn(points, faces):
    """A cloth of these in an empty scene."""
    bpy.ops.wm.read_homefile(use_empty=True)
    mesh = bpy.data.meshes.new('Cloth')
    mesh.from_pydata(points, [], faces)
    o = bpy.data.objects.new('Cloth', mesh)
    bpy.context.collection.objects.link(o)
    return o, o.modifiers.new('Cloth', 'CLOTH')


def beside(root):
    """A cloth with a flat triangle falls on a soft body, both computed together."""
    o, cloth = drawn([(-.15, .1, .32), (.15, .1, .32), (0, .103, .32), (0, -.15, .32)], [(0, 1, 2), (1, 0, 3)])
    bpy.ops.mesh.primitive_cube_add(size=.3, location=(0, 0, .165))
    jelly = bpy.context.object
    soft = jelly.modifiers.new('Softbody', 'SOFT_BODY')
    soft.settings.use_goal = False
    soft.point_cache.frame_end = cloth.point_cache.frame_end = bpy.context.scene.frame_end = 4
    for k in jelly, o:
        k.modifiers.new('Collision', 'COLLISION')
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'beside.blend'))
    did, make = [], sheets.mended
    sheets.mended = lambda *args: did.append(make(*args)) or did[-1]
    try:
        addon.bake_cloth(o)
    finally:
        sheets.mended = make
    (_, same, many), = did
    assert many == 1 and same is None and cloth.point_cache.is_baked and soft.point_cache.is_baked, (many, same, cloth.point_cache.info, soft.point_cache.info)
    print('PASS cut beside a soft body')


def goes_on(root):
    """Which triangles are mended hangs on the pins: a bake doesn't go on with others."""
    o, cloth = drawn([(-1, -.04, 0), (1, -.04, 0), (1, .04, 0), (-1, .04, 0), (0, 0, 0)], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
    cloth.settings.shrink_min = .05
    cloth.point_cache.frame_end = bpy.context.scene.frame_end = 6
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'goes_on.blend'))
    addon.bake_cloth(o)
    bpy.context.scene.frame_set(3)
    addon.bake_cloth(o, from_this_frame=True) # nothing has changed
    o.vertex_groups.new(name='Pin').add([2], 1, 'REPLACE')
    cloth.settings.vertex_group_mass = 'Pin'
    bpy.context.scene.frame_set(3)
    try:
        addon.bake_cloth(o, from_this_frame=True)
    except Exception as exc:
        assert 'has other pins or groups than in this bake' in str(exc), exc
    else:
        raise AssertionError('it went on')
    print('PASS cut goes on')


meshes()
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    o, cloth = sheet()
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp) / 'cut.blend'))
    x, now, longer = bake('a sheet', o, cloth)
    assert longer < .003, longer # a diagonal of the drawn squares, 11 mm wide, as the cloth shears over the ball: at most 2.14 mm in those 80 bakes
    beside(Path(tmp))
    goes_on(Path(tmp))
print('PASS cut', flush=True)
