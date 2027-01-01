# SPDX-License-Identifier: GPL-3.0-or-later
"""Curves hair through the add-on: as it is installed, or with PHYSIKA_ADDON=folder PHYSIKA_CLOTH=library. blender -b --factory-startup --python-exit-code 1 -P test_strands_curves.py"""
import importlib
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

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

    def stack():
        return [(m.name, m.persistent_uid, m.use_pin_to_last, m.show_viewport, m.show_render)
                for m in groom.modifiers if m != strands_curves.modifier(groom)]

    original = stack()
    guides = len(groom.data.curves)
    if asset_file('geometry_nodes_dynamics_assets.blend'):
        assert strands_curves.stock(groom).use_pin_to_last

    def playback():
        player = strands_curves.modifier(groom)
        at = groom.modifiers.find(player.name)
        assert at + 1 == groom.modifiers.find(interpolate)
        assert stack() == [(name, uid, pin, view and name != 'Hair Dynamics', render and name != 'Hair Dynamics')
                           for name, uid, pin, view, render in original]
        assert len(seen(groom, [1], at)[0]) == len(groom.data.points)
        start, end = seen(groom, [1, 4])
        assert count() == hairs and np.abs(end - start).max() > 1e-6
        return end

    assert bpy.ops.physika.bake_strands() == {'FINISHED'}
    end = playback()
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    groom = bpy.context.object
    assert np.allclose(playback(), end, atol=1e-6)
    assert strands.bake(groom)['hairs'] == guides
    end = playback()
    at = groom.modifiers.find(interpolate)
    groom.modifiers.move(at, at - 1)
    try:
        strands.bake(groom)
    except cloth.Refused as error:
        assert 'Move it behind Physika Hair' in str(error)
    else:
        raise AssertionError('Replaced a bake whose input changed')
    groom.modifiers.move(at - 1, at)
    assert np.allclose(playback(), end, atol=1e-6)
    bpy.ops.ed.undo_push(message='baked')
    assert bpy.ops.physika.free_strands() == {'FINISHED'}
    assert stack() == original and strands_curves.modifier(groom) is None
    bpy.ops.ed.undo_push(message='cleared')
    bpy.ops.ed.undo()
    groom = bpy.context.object
    assert np.allclose(playback(), end, atol=1e-6)
    assert bpy.ops.physika.free_strands() == {'FINISHED'}
    check('Quick Fur: guides before interpolation, children follow, original stack restored', stack() == original, guides, hairs)

    groom.modifiers[interpolate].show_viewport = False
    job = strands_curves.CurvesJob(bpy.context, groom)
    try:
        assert job.reader.stands == hairs / guides, (job.reader.stands, hairs / guides)
    finally:
        job.finish()
    assert strands.bake(groom)['hairs'] == guides
    assert not groom.modifiers[interpolate].show_viewport
    groom.modifiers[interpolate].show_viewport = True
    playback()
    strands_curves.free(groom)

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_uv_sphere_add()
    bpy.ops.object.quick_fur(apply_hair_guides=False)
    try:
        strands.bake(bpy.context.object)
    except cloth.Refused as error:
        assert 'Apply Hair Guides' in str(error), str(error)
    else:
        raise AssertionError('Baked without applied guides')


def one_guide():
    o = scene('lock', skin=False)
    o.modifiers.clear()
    o.data = bpy.data.hair_curves.new('Single')
    o.data.add_curves([2])
    o.data.position_data.foreach_set('vector', np.array([0, 0, 0, 0, 0, .2], 'f4'))
    m = o.modifiers.new('One child', 'NODES')
    m.show_viewport = False
    t = m.node_group = bpy.data.node_groups.new('One child', 'GeometryNodeTree')
    for d in 'INPUT', 'OUTPUT':
        t.interface.new_socket(name='Geometry', in_out=d, socket_type='NodeSocketGeometry')
    a, offset, join, b = (t.nodes.new(n) for n in ('NodeGroupInput', 'GeometryNodeSetPosition', 'GeometryNodeJoinGeometry', 'NodeGroupOutput'))
    t.links.new(a.outputs[0], offset.inputs[0])
    t.links.new(a.outputs[0], join.inputs[0])
    t.links.new(offset.outputs[0], join.inputs[0])
    t.links.new(join.outputs[0], b.inputs[0])

    def air(count=2):
        job = strands_curves.CurvesJob(bpy.context, o)
        try:
            made, _ = job.reader.frame(job.reader.first)
            assert made['stands_for'][0] == count, made['stands_for']
            return made['fibres'][0]['air']
        finally:
            job.finish()

    offset.inputs['Offset'].default_value = (.001, 0, 0)
    assert air() == 1.
    offset.inputs['Offset'].default_value = (.15, 0, 0)
    assert air() < .5

    # Move the child away only when the guide swings away from X = 0.
    # Rebaking from frame 15 must ignore the earlier swing at that frame.
    position = t.nodes.new('GeometryNodeInputPosition')
    split = t.nodes.new('ShaderNodeSeparateXYZ')
    t.links.new(position.outputs[0], split.inputs[0])
    t.links.new(split.outputs['X'], offset.inputs['Offset'])
    o.physika_strands.hold = 0.
    strands.bake(o)
    bpy.context.scene.frame_start = 15
    bpy.context.scene.frame_set(15)
    replacement = air()
    strands_curves.free(o)
    assert replacement == air() == 1.

    # The stock node chooses the amount with Is Viewport. Sample
    # its render output even when it shows no duplicates in the editor.
    o.modifiers.clear()
    t = asset('procedural_hair_node_assets.blend', 'Duplicate Hair Curves')
    groups = set(bpy.data.node_groups)
    m = o.modifiers.new('Children', 'NODES')
    m.node_group = t
    for amount in (0., 1.):
        for name, value in (('Amount', 100), ('Viewport Amount', amount), ('Radius', .001)):
            key = t.interface.items_tree[name].identifier
            if hasattr(m, 'properties'):
                getattr(m.properties.inputs, key).value = value
            else:
                m[key] = value
        o.update_tag()
        assert air(101) == 1.
        assert m.node_group == t and set(bpy.data.node_groups) == groups
        assert len(strands_curves.shape(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))[1]) == 1 + 100 * amount


def order_size():
    """Eight render prefixes retain fingerprints, independent of the number of guides."""
    import tracemalloc
    data = bpy.data.hair_curves.new('Large')
    data.add_curves([10] * 10000)
    obj = bpy.data.objects.new('Large', data)
    labels = strands_curves.label_guides(obj)
    points, _ = strands_curves.shape(obj)
    tracemalloc.start()
    orders = [strands_curves.fingerprint(obj, labels, points) for _ in range(8)]
    held = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    assert orders[0] is not None and held < 100000, held
    ids = obj.data.attributes[labels['POINT']].data
    ids[0].value = ids[1].value
    assert strands_curves.fingerprint(obj, labels, points) is None
    marked = obj.data
    bpy.data.objects.remove(obj)
    bpy.data.hair_curves.remove(marked)
    bpy.data.hair_curves.remove(data)


def render_order():
    """A render-only reorder must move the bake with each guide and each point."""
    o = scene('order', skin=False)
    bpy.context.scene.frame_end = 3
    o.modifiers.clear()
    o.data = bpy.data.hair_curves.new('Pair')
    o.data.add_curves([2, 2])
    o.data.position_data.foreach_set('vector', np.array([-.2, 0, 0, -.2, 0, .1, .2, 0, 0, .2, 0, .1], 'f4'))
    o.data.attributes.new('radius', 'FLOAT', 'POINT').data.foreach_set('value', np.array([.01, .008, .004, .002], 'f4'))
    m = o.modifiers.new('Order', 'NODES')
    t = m.node_group = bpy.data.node_groups.new('Order', 'GeometryNodeTree')
    for d in 'INPUT', 'OUTPUT':
        t.interface.new_socket(name='Geometry', in_out=d, socket_type='NodeSocketGeometry')
    new, link = t.nodes.new, t.links.new
    a, b = new('NodeGroupInput'), new('NodeGroupOutput')
    view, switch = new('GeometryNodeIsViewport'), new('GeometryNodeSwitch')
    switch.input_type = 'GEOMETRY'
    link(view.outputs[0], switch.inputs['Switch'])
    link(a.outputs[0], switch.inputs['True'])
    link(switch.outputs[0], b.inputs[0])
    sort, reverse = new('GeometryNodeSortElements'), new('GeometryNodeReverseCurve')
    sort.domain = 'CURVE'
    weight = new('ShaderNodeMath')
    weight.operation = 'SUBTRACT'
    weight.inputs[0].default_value = 1.
    link(new('GeometryNodeInputIndex').outputs[0], weight.inputs[1])
    link(weight.outputs[0], sort.inputs['Sort Weight'])
    curves, names = set(bpy.data.hair_curves), o.data.attributes.keys()
    for node, order in ((sort, [2, 3, 0, 1]), (reverse, [1, 0, 3, 2])):
        link(a.outputs[0], node.inputs[0])
        link(node.outputs[0], switch.inputs['False'])
        strands.bake(o)
        assert set(bpy.data.hair_curves) == curves and o.data.attributes.keys() == names
        x = seen(o, [3])[0]
        view.mute = True
        y = seen(o, [3])[0]
        view.mute = False
        check(f'Render order follows {node.name}', np.allclose(y, x[order], atol=1e-6), np.max(np.abs(y - x[order])))
        # Old files have the player after the reorder. A failed repair
        # must leave that bake playable, a successful one must move it.
        o.modifiers.move(0, 1)
        old = o.modifiers[1].persistent_uid
        preview = strands_curves.Curled(bpy.context, o)
        preview.room()
        o.modifiers.remove(preview.of_uid(preview.ours))
        preview.room()
        preview.leave()
        assert o.modifiers[1].show_viewport and o.modifiers[1].show_render
        with patch.object(strands_curves, '_bake', return_value=False) as packing:
            try:
                strands.bake(o)
            except cloth.Refused:
                assert packing.called
            else:
                raise AssertionError('Replaced a bake after packing failed')
        assert len(o.modifiers) == 2 and o.modifiers[1].persistent_uid == old
        assert o.modifiers[1].show_viewport and o.modifiers[1].show_render
        np.testing.assert_allclose(seen(o, [3])[0], x, atol=1e-6)
        strands.bake(o)
        # Deleting the finished preview by hand must not lose either bake.
        real = strands_curves.Curled.settle

        def removed(self, take):
            self.show(take)
            o.modifiers.remove(self.of_uid(self.ours))
            real(self, take)
        with patch.object(strands_curves.Curled, 'settle', removed):
            strands.bake(o)
        z = seen(o, [3])[0]
        check(f'Bake survives a removed preview after {node.name}', np.allclose(z, x, atol=1e-6), np.max(np.abs(z - x)))
        assert len(o.modifiers) == 2 and o.modifiers[0] == strands_curves.modifier(o)
        view.mute = True
        np.testing.assert_allclose(seen(o, [3])[0], y, atol=1e-6)
        view.mute = False
        strands_curves.free(o)

    # A named attribute query must see only the artist's attributes.
    exists, offset = new('GeometryNodeInputNamedAttribute'), new('GeometryNodeSetPosition')
    exists.inputs['Name'].default_value = 'physika_order'
    offset.inputs['Offset'].default_value = (0, .3, 0)
    link(a.outputs[0], offset.inputs[0])
    link(exists.outputs['Exists'], offset.inputs['Selection'])
    link(offset.outputs[0], switch.inputs['True'])
    link(offset.outputs[0], switch.inputs['False'])
    expected = seen(o, [1])[0]
    job = strands_curves.CurvesJob(bpy.context, o)
    try:
        check('Order labels do not affect the groom', np.allclose(job.reader.drawn, expected, atol=1e-6))
    finally:
        job.finish()

    # Render styling that keeps every ID still belongs after the bake.
    tips = new('GeometryNodeCurveEndpointSelection')
    tips.inputs['Start Size'].default_value = 0
    link(tips.outputs[0], offset.inputs['Selection'])
    link(a.outputs[0], switch.inputs['True'])
    plain = seen(o, [3])[0]
    view.mute = True
    shift = seen(o, [3])[0] - plain
    assert np.linalg.norm(shift) > .1
    view.mute = False
    strands.bake(o)
    baked = seen(o, [3])[0]
    view.mute = True
    np.testing.assert_allclose(seen(o, [3])[0] - baked, shift, atol=1e-6)
    view.mute = False
    strands_curves.free(o)

    # A later group with no switch of its own can sort by an attribute
    # that an earlier group sets only in render.
    key = new('GeometryNodeStoreNamedAttribute')
    key.domain, key.data_type = 'CURVE', 'FLOAT'
    key.inputs['Name'].default_value = 'weight'
    link(a.outputs[0], key.inputs['Geometry'])
    link(weight.outputs[0], key.inputs['Value'])
    link(key.outputs[0], switch.inputs['False'])
    later = o.modifiers.new('Sort', 'NODES')
    tree = later.node_group = bpy.data.node_groups.new('Sort', 'GeometryNodeTree')
    for d in 'INPUT', 'OUTPUT':
        tree.interface.new_socket(name='Geometry', in_out=d, socket_type='NodeSocketGeometry')
    a, b, sort, attr = (tree.nodes.new(n) for n in ('NodeGroupInput', 'NodeGroupOutput', 'GeometryNodeSortElements', 'GeometryNodeInputNamedAttribute'))
    sort.domain = 'CURVE'
    attr.data_type = 'FLOAT'
    attr.inputs['Name'].default_value = 'weight'
    tree.links.new(a.outputs[0], sort.inputs[0])
    tree.links.new(attr.outputs['Attribute'], sort.inputs['Sort Weight'])
    tree.links.new(sort.outputs[0], b.inputs[0])
    strands.bake(o)
    x = seen(o, [3])[0]
    view.mute = True
    y = seen(o, [3])[0]
    check('Render order follows a later sort', np.allclose(y, x[[2, 3, 0, 1]], atol=1e-6))
    strands_curves.free(o)

    # A sort can start in drawn order and swap equal-size guides later,
    # in both viewport and render. The widths must follow the baked motion.
    o.modifiers.remove(o.modifiers['Order'])
    scale = tree.nodes.new('ShaderNodeMath')
    scale.operation = 'MULTIPLY'
    tree.links.new(tree.nodes.new('GeometryNodeInputIndex').outputs[0], scale.inputs[0])
    tree.links.new(scale.outputs[0], sort.inputs['Sort Weight'])
    for frame, factor in ((1, 1), (3, -1)):
        scale.inputs[1].default_value = factor
        scale.inputs[1].keyframe_insert('default_value', frame=frame)
    strands.bake(o)
    sorted_points = seen(o, [3])[0]
    sort.mute = True
    original = seen(o, [3])[0]
    np.testing.assert_allclose(sorted_points, original[[2, 3, 0, 1]], atol=1e-6)


def pinned():
    o = scene('pinned', skin=False)
    o.modifiers.clear()
    mod = o.modifiers.new('Offset', 'NODES')
    mod.use_pin_to_last = True
    tree = mod.node_group = bpy.data.node_groups.new('Offset', 'GeometryNodeTree')
    for d in 'INPUT', 'OUTPUT':
        tree.interface.new_socket(name='Geometry', in_out=d, socket_type='NodeSocketGeometry')
    a, b, c = (tree.nodes.new(n) for n in ('NodeGroupInput', 'GeometryNodeSetPosition', 'NodeGroupOutput'))
    tree.links.new(a.outputs[0], b.inputs[0])
    tree.links.new(b.outputs[0], c.inputs[0])
    b.inputs['Offset'].default_value = (.3, 0, 0)
    before = seen(o, [1])
    strands.bake(o)
    check('Pinned offset is applied once', np.allclose(seen(o, [1]), before, atol=1e-6))
    assert o.modifiers[-1].name == 'Offset' and o.modifiers[-1].use_pin_to_last


def double_skin():
    o = scene('double-skin')
    mod = o.modifiers.new('Viewport radius', 'NODES')
    mod.show_render = False
    tree = mod.node_group = bpy.data.node_groups.new('Radius', 'GeometryNodeTree')
    for d in 'INPUT', 'OUTPUT':
        tree.interface.new_socket(name='Geometry', in_out=d, socket_type='NodeSocketGeometry')
    a, b, c = (tree.nodes.new(n) for n in ('NodeGroupInput', 'GeometryNodeSetCurveRadius', 'NodeGroupOutput'))
    tree.links.new(a.outputs[0], b.inputs[0])
    tree.links.new(b.outputs[0], c.inputs[0])
    o.modifiers.move(2, 0)
    try:
        strands.bake(o)
    except cloth.Refused as error:
        assert 'Attach' in str(error) and 'Viewport radius' in str(error)
    else:
        raise AssertionError('Applied skin deformation twice')
    assert strands_curves.modifier(o) is None
    tree = o.modifiers['Attach'].node_group
    start, deform, end = tree.nodes
    deform.mute = True
    strands_curves.CurvesJob(bpy.context, o).finish()
    deform.mute = False
    tree.links.new(start.outputs[0], end.inputs[0])
    strands_curves.CurvesJob(bpy.context, o).finish()
    tree.links.new(deform.outputs[0], end.inputs[0])
    tree.interface.new_socket(name='Untouched', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    tree.links.new(start.outputs[0], end.inputs[1])
    outer = bpy.data.node_groups.new('Style', 'GeometryNodeTree')
    for direction in 'INPUT', 'OUTPUT':
        outer.interface.new_socket(name='Geometry', in_out=direction, socket_type='NodeSocketGeometry')
    a, nested, c = (outer.nodes.new(n) for n in ('NodeGroupInput', 'GeometryNodeGroup', 'NodeGroupOutput'))
    nested.node_tree = tree
    outer.links.new(a.outputs[0], nested.inputs[0])
    outer.links.new(nested.outputs[1], c.inputs[0])
    assert not strands_curves.attaches(outer)
    outer.links.new(nested.outputs[0], c.inputs[0])
    assert strands_curves.attaches(outer)
    o.modifiers.move(1, 0)
    # A sort on an unused switch input must not move the active attachment.
    switch, sort = tree.nodes.new('GeometryNodeSwitch'), tree.nodes.new('GeometryNodeSortElements')
    switch.input_type, sort.domain = 'GEOMETRY', 'CURVE'
    switch.inputs['Switch'].default_value = False
    tree.links.new(start.outputs[0], sort.inputs[0])
    tree.links.new(sort.outputs[0], switch.inputs['True'])
    tree.links.new(deform.outputs[0], switch.inputs['False'])
    tree.links.new(switch.outputs[0], end.inputs[0])
    roots = seen(o, [15], 0)[0][::P]
    strands.bake(o)
    check('Skin moves once ahead of viewport-only styling', np.allclose(seen(o, [15], 1)[0][::P], roots, atol=1e-5))


quick_fur()
one_guide()
order_size()
render_order()
pinned()
double_skin()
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
    if disk:
        path = bpy.data.filepath
        directory = Path(bpy.path.abspath(strands_curves.modifier(o).bakes[0].directory))
        files = {p: p.read_bytes() for p in directory.rglob('*') if p.is_file()}
        assert len(files) >= FRAMES
        bpy.ops.ed.undo_push(message='on disk')
        assert bpy.ops.physika.free_strands() == {'FINISHED'}
        bpy.ops.ed.undo_push(message='detached')
        bpy.ops.ed.undo()
        o = bpy.context.object
        assert np.allclose(seen(o, frames, at), ours, atol=1e-6)
    again = strands.bake(o)
    off = np.abs(np.array(seen(o, frames, at)) - ours).max()
    check(f'{name}: baked once more, nearly the same', off < NEAR, off, [m.name for m in o.modifiers])
    if dynamics: # taken away by its X, not by the bin
        o.modifiers.remove(strands_curves.modifier(o))
        strands.bake(o)
    strands_curves.free(o)
    off = np.abs(np.array(seen(o, frames, 0)) - groom).max()
    check(f'{name}: deleted, all is as before', off < 1e-6 and strands_curves.modifier(o) is None and all(m.show_viewport and m.show_render for m in o.modifiers), [m.name for m in o.modifiers])
    if disk:
        assert all(p.read_bytes() == data for p, data in files.items())
        bpy.ops.wm.read_homefile(use_empty=True)
        with bpy.data.libraries.load(path, link=True) as (_, lib):
            lib.objects = ['Groom']
        o = lib.objects[0]
        bpy.context.scene.collection.objects.link(o)
        bpy.context.view_layer.objects.active = o
        assert strands_curves.modifier(o) and not bpy.ops.physika.free_strands.poll()
        try:
            strands_curves.free(o)
        except cloth.Refused:
            pass
        else:
            raise AssertionError('Cleared a library bake')
        check('Disk frames survive undo, replacement and linking', all(p.read_bytes() == data for p, data in files.items()))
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
