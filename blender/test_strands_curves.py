# SPDX-License-Identifier: GPL-3.0-or-later
"""Curves hair through the add-on: as it is installed, or with PHYSIKA_ADDON=folder PHYSIKA_CLOTH=library. blender -b --factory-startup --python-exit-code 1 -P test_strands_curves.py"""
import importlib
import os
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

sys.path.append(str(Path(__file__).parent)) # after the extension, whose name is that of a folder here
import cores  # noqa: E402
from test_caught import caught  # noqa: E402

cores.few()

os.environ['PHYSIKA_PROCESSOR'] = '1' # also where there is no card

if os.environ.get('PHYSIKA_ADDON'):
    sys.path.insert(0, os.environ['PHYSIKA_ADDON'])
physika = importlib.import_module('physika' if os.environ.get('PHYSIKA_ADDON') else 'bl_ext.user_default.physika')

if not hasattr(bpy.types.ParticleSettings, 'physika_hair'):
    physika.register()
strands, strands_curves = (importlib.import_module(f'{physika.__name__}.{m}') for m in ('strands', 'strands_curves'))

cloth = strands.cloth
scratch = tempfile.TemporaryDirectory()
work, bad = Path(scratch.name), 0
N, P, FRAMES = 60, 8, 30


def check(name, ok, *more):
    global bad
    bad += not ok
    print('ok    ' if ok else 'FAILED', name, *more, flush=True)


def asset_file(name): # assets/nodes in 5.2, assets/geometry_nodes in 4.5
    return next(Path(bpy.utils.system_resource('DATAFILES'), 'assets').glob(f'*/{name}'), None)


def asset(file, name):
    with bpy.data.libraries.load(str(asset_file(file))) as (_, b):
        b.node_groups = [name]
    return b.node_groups[0]


def scene(name, dynamics=False, skin=True):
    """A ball with combed Curves hair, on a skin that moves, turns and stretches, and children by Blender's own nodes."""
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    sc.frame_end = FRAMES
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.1, location=(.3, -.2, 1.5), rotation=(.3, .2, 1))
    o = bpy.context.object
    o.scale = 1, 1.2, .9
    o.add_rest_position_attribute = True
    data = bpy.data.hair_curves.new('Groom')
    data.add_curves([P] * N)
    way = np.random.default_rng(1).normal(size=(N, 3))
    way /= np.linalg.norm(way, axis=1)[:, None]
    k = np.arange(P)[None, :, None]
    x = way[:, None] * (.1 + .02 * k) + (0, 0, .003) * k ** 2
    data.position_data.foreach_set('vector', x.astype('f4').ravel())
    groom = bpy.data.objects.new('Groom', data)
    sc.collection.objects.link(groom)
    groom.parent = o
    if skin:
        data.surface, data.surface_uv_map = o, o.data.uv_layers[0].name
    bpy.ops.object.select_all(action='DESELECT')
    groom.select_set(True)
    bpy.context.view_layer.objects.active = groom
    if skin:
        bpy.ops.curves.snap_curves_to_surface(attach_mode='NEAREST')
        o.shape_key_add(name='Basis')
        q = o.shape_key_add(name='Wide')
        for v in q.data:
            v.co.y *= 1.3
        for f, v in (1, 0), (15, 1):
            q.value = v
            q.keyframe_insert('value', frame=f)
        m = groom.modifiers.new('Attach', 'NODES')
        t = m.node_group = bpy.data.node_groups.new('Attach', 'GeometryNodeTree')
        for d in 'INPUT', 'OUTPUT':
            t.interface.new_socket(name='Geometry', in_out=d, socket_type='NodeSocketGeometry')
        a, b, c = (t.nodes.new(n) for n in ('NodeGroupInput', 'GeometryNodeDeformCurvesOnSurface', 'NodeGroupOutput'))
        t.links.new(a.outputs[0], b.inputs[0])
        t.links.new(b.outputs[0], c.inputs[0])
    if dynamics:
        m = groom.modifiers.new('Hair Dynamics', 'NODES')
        m.node_group = asset('geometry_nodes_dynamics_assets.blend', 'Hair Dynamics')
    m = groom.modifiers.new('Children', 'NODES')
    m.node_group = asset('procedural_hair_node_assets.blend', 'Duplicate Hair Curves')
    for f, x, a in (1, .3, 1), (10, .5, 1.8), (20, .3, .4):
        o.location.x, o.rotation_euler.z = x, a
        o.keyframe_insert('location', frame=f)
        o.keyframe_insert('rotation_euler', frame=f)
    bpy.ops.wm.save_as_mainfile(filepath=str(work / f'{name}.blend'))
    return groom


def seen(o, frames, until=None):
    """Points in the world, all or as they leave the modifier `until`."""
    was = [m.show_viewport for m in o.modifiers]
    if until is not None:
        for m in list(o.modifiers)[until + 1:]:
            m.show_viewport = False
    got = []
    for f in frames:
        bpy.context.scene.frame_set(int(f), subframe=f % 1)
        e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        x, _ = strands_curves.shape(e)
        m = np.array(e.matrix_world)
        got.append(x @ m[:3, :3].T + m[:3, 3])
    for m, on in zip(o.modifiers, was):
        m.show_viewport = on
    return got


def quick_fur():
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.frame_end = 4
    bpy.ops.mesh.primitive_uv_sphere_add()
    assert bpy.ops.object.quick_fur() == {'FINISHED'}
    groom = bpy.context.object
    interpolate = 'Interpolate Hair Curves'
    bpy.ops.wm.save_as_mainfile(filepath=str(work / 'quick-fur.blend'))

    def count():
        return len(groom.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.curves)

    hairs = count()
    assert hairs > len(groom.data.curves)
    if asset_file('geometry_nodes_dynamics_assets.blend'):
        assert groom.modifiers['Hair Dynamics'].use_pin_to_last
        try:
            bpy.ops.physika.bake_strands()
        except RuntimeError as exc:
            check('Quick Fur: says to remove Hair Dynamics',
                  f'{interpolate} changes how many hairs or points there are. Remove the Hair Dynamics modifier and bake again.' in str(exc), exc)
        else:
            check('Quick Fur: says to remove Hair Dynamics', False)
        assert bpy.ops.object.modifier_remove(modifier='Hair Dynamics') == {'FINISHED'}

    assert bpy.ops.physika.bake_strands() == {'FINISHED'}
    player = strands_curves.modifier(groom)
    check('Quick Fur: baked before interpolation',
          player is not None and groom.modifiers.find(player.name) < groom.modifiers.find(interpolate))
    scene.frame_set(scene.frame_end)
    check('Quick Fur: all children still visible', count() == hairs, count(), hairs)


quick_fur()
NEAR = .01 # m: on the processor two bakes aren't always the same to the last bit, see docs/hair.md
frames = 1, 5, 13, 22, FRAMES
for name, disk, dynamics in ('in the file', False, False), ('on disk', True, False), ("instead of Blender's own", False, True):
    if dynamics and not asset_file('geometry_nodes_dynamics_assets.blend'):
        print("SKIP Hair Dynamics: this Blender has no Hair Dynamics of its own", flush=True)
        continue
    o = scene(name.replace("'", ''), dynamics)
    o.physika_strands.disk = disk
    groom = np.array(seen(o, frames, 0))
    got = strands.bake(o)
    mod = strands_curves.modifier(o)
    at = o.modifiers.find(mod.name)
    check(f'{name}: every frame', got['frames'] == FRAMES and got['unsolved'] <= 1 and got['hairs'] == N, got)
    check(f'{name}: stands before the children', at == 1 and [m.name for m in o.modifiers][-1] == 'Children', [m.name for m in o.modifiers])
    ours = np.array(seen(o, frames, at))
    check(f'{name}: starts as combed', np.abs(ours[0] - groom[0]).max() < 1e-5, np.abs(ours[0] - groom[0]).max())
    off = np.linalg.norm((ours - groom).reshape(len(frames), N, P, 3)[:, :, 0], axis=2).max()
    check(f'{name}: roots stay on the skin', off < 1e-4, off)
    length = [np.linalg.norm(np.diff(k.reshape(N, P, 3), axis=1), axis=2) for k in ours]
    check(f'{name}: as long as ever', max(np.abs(k / length[0] - 1).max() for k in length) < 1e-3, max(np.abs(k / length[0] - 1).max() for k in length))
    check(f'{name}: it moves', np.linalg.norm(ours[2] - groom[2], axis=1).max() > .01, np.linalg.norm(ours[2] - groom[2], axis=1).max())
    every = seen(o, frames)
    check(f'{name}: with its children', len(every[0]) > len(groom[0]), len(every[0]) // P)
    a, b, c = (k for k in seen(o, (5, 5.5, 6), at))
    check(f'{name}: between frames', np.abs(b - (a + c) / 2).max() < .005 and np.abs(a - c).max() > 1e-3, np.abs(b - (a + c) / 2).max())
    bpy.ops.wm.save_mainfile()
    size, left = os.path.getsize(bpy.data.filepath), sorted(p.name for p in Path(bpy.data.filepath).parent.glob('blendcache*'))
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    o = bpy.data.objects['Groom']
    off = np.abs(np.array(seen(o, frames, at)) - ours).max()
    check(f'{name}: and after the file was opened again', off < 1e-6, off, size, left)
    bpy.context.view_layer.objects.active = o
    again = strands.bake(o)
    off = np.abs(np.array(seen(o, frames, at)) - ours).max()
    check(f'{name}: baked once more, nearly the same', off < NEAR, off, [m.name for m in o.modifiers])
    if dynamics: # taken away by its X, not by the bin
        o.modifiers.remove(strands_curves.modifier(o))
        strands.bake(o)
    strands_curves.free(o)
    off = np.abs(np.array(seen(o, frames, 0)) - groom).max()
    check(f'{name}: deleted, all is as before', off < 1e-6 and strands_curves.modifier(o) is None and all(m.show_viewport and m.show_render for m in o.modifiers), [m.name for m in o.modifiers])
# On a skin that stands still, with nothing else in it that changes with time: only the wind moves it.
o = scene('still', skin=False)
o.modifiers.clear()
o.parent.animation_data_clear()
bpy.ops.object.effector_add(type='WIND', rotation=(0, 1.57, 0))
bpy.context.object.field.strength = 5
bpy.context.view_layer.objects.active = o
bpy.context.scene.frame_set(1)
strands.bake(o)
k = seen(o, (1, 12))
check('still but for the wind: it moves at once', np.abs(k[1] - k[0]).max() > .01, np.abs(k[1] - k[0]).max())

o = scene('no skin', skin=False)
groom = np.array(seen(o, frames, -1))
got = strands.bake(o)
ours = np.array(seen(o, frames, o.modifiers.find(strands_curves.modifier(o).name)))
off = np.linalg.norm((ours - groom).reshape(len(frames), N, P, 3)[:, :, 0], axis=2).max()
check('on no skin: roots go with the object', got['frames'] == FRAMES and off < 1e-4, off)


def tuft(name, scale=1., wind=0, far=0, gap=0, spoil=None, sizes=(P,) * 20):
    """Level hair that hangs on nothing but its object, moved to and fro, in a scene of this Unit Scale."""
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    sc.frame_end, sc.unit_settings.scale_length, sc.gravity = 16, scale, (0, 0, -9.81 / scale)
    x = np.concatenate([np.stack((.02 * np.arange(n), np.full(n, .01 * i), np.zeros(n)), 1) for i, n in enumerate(sizes)])
    if spoil:
        x[spoil] = x[spoil - 1]
    data = bpy.data.hair_curves.new('Tuft')
    data.add_curves(list(sizes))
    data.position_data.foreach_set('vector', (x / scale).astype('f4').ravel())
    o = bpy.data.objects.new('Tuft', data)
    sc.collection.objects.link(o)
    for f, z in (1, 0), (8, .05), (16, 0):
        o.location.z = z / scale
        o.keyframe_insert('location', frame=f)
    bpy.ops.mesh.primitive_plane_add(size=1 / scale, location=(0, 0, -.03 / scale))
    bpy.ops.object.modifier_add(type='COLLISION')
    if wind:
        bpy.ops.object.effector_add(type='WIND', rotation=(0, 1.57, .5))
        field = bpy.context.object.field
        field.strength, field.use_max_distance, field.distance_max = wind, far > 0, far
    o.physika_strands.hold, o.physika_strands.gap = 0, gap / scale
    bpy.context.view_layer.objects.active = o
    bpy.ops.wm.save_as_mainfile(filepath=str(work / f'{name}.blend'))
    return o


caught(physika, tuft('caught', .01), seen, P)


def moved(o):
    scale = bpy.context.scene.unit_settings.scale_length
    got = strands.bake(o)
    return got, np.array(seen(o, (1, 8, 16), o.modifiers.find(strands_curves.modifier(o).name))) * scale


got, metres = moved(tuft('metres', gap=.004))
_, centimetres = moved(tuft('centimetres', .01, gap=.004))
check('the same in metres and centimetres', got['unsolved'] == 0 and np.abs(metres - centimetres).max() < NEAR, np.abs(metres - centimetres).max(), np.abs(metres[1] - metres[0]).max())
_, calm = moved(tuft('calm'))
_, even = moved(tuft('even', wind=8))
_, ends = moved(tuft('ends', wind=8, far=1e4))
_, small = moved(tuft('small', .01, wind=800, far=1e6))
check('wind: the same with an end far away', np.abs(even - ends).max() < NEAR < np.abs(even - calm).max(), np.abs(even - ends).max(), np.abs(even - calm).max())
check('wind: the same in centimetres', np.abs(ends - small).max() < NEAR, np.abs(ends - small).max())
# Hairs of one point, and points on each other: the others move as if those weren't there.
sizes = (P, 1, 5, P, 2)
o = tuft('odd', sizes=sizes, spoil=P + 1 + 5 + 3)
got, odd = moved(o)
want = moved(tuft('odd ones out', sizes=(P, 5, P - 1, 2)))[1]
first = np.cumsum((0,) + sizes)
check('a hair of one point stays at its root', got['frames'] == 16 and np.abs(odd[:, P] - odd[:1, P] - np.array([[0, 0, 0], [0, 0, .05], [0, 0, 0]])).max() < 1e-5)
check('two points at one place stay together', np.abs(odd[:, first[3] + 3] - odd[:, first[3] + 2]).max() < 1e-6 and np.abs(odd[1, first[3]:first[4]] - odd[0, first[3]:first[4]]).max() > .01)
check('its neighbours are as ever', np.abs(odd[:, :P] - want[:, :P]).max() < NEAR, np.abs(odd[:, :P] - want[:, :P]).max())
o = tuft('stretched')
bpy.context.scene.render.frame_map_new = 200
try:
    strands.bake(o)
    check('Time Stretching is refused', False)
except Exception as e:
    check('Time Stretching is refused', 'Time Stretching' in str(e), e)
print('FAILED' if bad else 'all is well', bad)
scratch.cleanup()
if bad:
    raise AssertionError(f'{bad} hair checks failed')
