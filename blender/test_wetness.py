# SPDX-License-Identifier: GPL-3.0-or-later
"""Run in a disposable background Blender with Physika installed."""
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

if '--' in sys.argv:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import physika as v

if '--' in sys.argv:
    v.ENGINE = Path(sys.argv[-1]).resolve()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    v.register()
else:
    bpy.ops.wm.read_homefile(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 72
scene.render.fps = 24
bpy.ops.mesh.primitive_cube_add(size=1)
board = bpy.context.object
material = bpy.data.materials.new('Wood')
material.use_nodes = True
board.data.materials.append(material)
tree = material.node_tree
texture = tree.nodes.new('ShaderNodeTexNoise')
tree.links.new(texture.outputs['Color'], tree.nodes.get('Principled BSDF').inputs['Base Color'])
bump = tree.nodes.new('ShaderNodeBump')
tree.links.new(texture.outputs['Fac'], bump.inputs['Height'])
tree.links.new(bump.outputs[0], tree.nodes.get('Principled BSDF').inputs['Normal'])
board.dimensions = (.08, .002, .12)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
board.rotation_euler.x = .2
for frame in (1, 2):
    if frame == 2:
        board.location.x = 1
        board.rotation_euler.y = np.pi/2
    board.keyframe_insert(data_path='location', frame=frame)
    board.keyframe_insert(data_path='rotation_euler', frame=frame)

# The thin board turns after the hit. Gravity now points along local X.
scene.frame_set(1)
mesh = bpy.data.meshes.new('Mixed water')
mesh.from_pydata([board.matrix_world @ Vector(p) for p in (
    (-.02, -.0011, .03), (0, -.002, -.03), (0, -.002, 0), (.02, -.009, 0))], [], [])
for name, values in [('phase', [0, 1, 2, 0]), ('radius', [0, .002, .002, 0])]:
    mesh.attributes.new('liquid.' + name, 'FLOAT', 'POINT').data.foreach_set('value', np.array(values, 'f'))
water = bpy.data.objects.new('Water', mesh)
scene.collection.objects.link(water)
water['physika_liquid'] = 'Pool'
water['physika_liquid_clock'] = dict(first=1, steps=[1/24]*71)
for frame in (1, 2):
    water.hide_render = frame == 2
    water.keyframe_insert(data_path='hide_render', frame=frame)


def sample(frame, name='Cube'):
    bpy.context.scene.frame_set(frame)
    mesh = bpy.context.scene.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    a = mesh.attributes['liquid.wetness']
    result = np.empty((len(a.data), 4), 'f')
    a.data.foreach_get('color', result.ravel())
    xyz = np.empty((len(mesh.vertices), 3), 'f')
    mesh.vertices.foreach_get('co', xyz.ravel())
    return xyz, result[:, :3]


scene.frame_set(6, subframe=.25)
assert bpy.ops.physika.bake_wetness() == {'FINISHED'}
assert scene.frame_current == 6 and scene.frame_subframe == .25
assert len(board.data.vertices) == 8
p, hit = sample(1)
front = p[:, 1] < -.00099
assert hit[p[:, 1] > .00099].max() == 0
assert hit[front & (p[:, 2] > .02), 2].max() > .9
assert hit[front & (p[:, 2] < -.02), 0].max() > .1
assert hit[np.abs(p[:, 2]) < .01].max() == 0
assert np.any((hit[:, 0] > .05) & (hit[:, 1] == 0))  # porous margin outside free water
_, trail = sample(9)
assert trail[front & (p[:, 0] > -.01) & (p[:, 2] > .02), 0].max() > .05
assert trail[:, 2].max() == 0
_, dry = sample(72)
assert dry[:, 1].max() < .02 < dry[:, 0].max() < hit[:, 0].max()
np.testing.assert_array_equal(sample(1)[1], hit)
assert bpy.ops.physika.bake_wetness() == {'FINISHED'}
assert len(board.modifiers) == 1
assert len([o for o in bpy.data.objects if o.name.startswith('Runoff')]) == 1
wet = board.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.materials[0].original
group, = [n for n in wet.node_tree.nodes if n.type == 'GROUP']
assert group.inputs['Base Color'].links[0].from_node.name == texture.name
assert group.inputs['Surface Normal'].links[0].from_node.name == bump.name
assert group.inputs['Height'].links[0].from_node.name == texture.name
assert group.node_tree.nodes.get('Attribute').attribute_name == 'liquid.wetness'
np.testing.assert_array_equal(sample(9)[1], trail)
with tempfile.TemporaryDirectory() as tmp:
    path = str(Path(tmp) / 'seek.blend')
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    np.testing.assert_array_equal(sample(9)[1], trail)

    # Slowed playback still looks up the frame actually sampled at bake time.
    scene = bpy.context.scene
    scene.render.frame_map_old = 50
    scene.render.frame_map_new = 100
    v.bake_wetness([scene.objects['Cube']])
    np.testing.assert_array_equal(sample(2)[1][:, 2], hit[:, 2])
    assert not sample(4)[1][:, 2].any()

# Impact shards use the original's scaled local coordinates. The exterior
# inherits yesterday's stain even when the piece is already far from the pool.
bpy.ops.wm.read_homefile(use_empty=True)
scene = bpy.context.scene
scene.frame_end = 3
bpy.ops.mesh.primitive_cube_add(size=.1)
original = bpy.context.object
water = bpy.data.meshes.new('Pool')
water.from_pydata([(x*.004, y*.004, .0502) for x in range(-12, 13) for y in range(-12, 13)], [], [])
source = bpy.data.objects.new('Flow', water)
scene.collection.objects.link(source)
source['physika_liquid'] = 'Demo'
source['physika_liquid_clock'] = dict(first=1, steps=[1/24]*2)
piece = bpy.data.objects.new('Shard', original.data.copy())
for vertex in piece.data.vertices:
    vertex.co.x = .5 * vertex.co.x + .025
scene.collection.objects.link(piece)
piece['physika_parent'] = original
piece['physika_birth'] = 2
for obj, hidden in ((piece, False), (original, True)):
    for frame in (1, 2):
        obj.hide_viewport = obj.hide_render = hidden if frame == 2 else not hidden
        for key in ('hide_viewport', 'hide_render'):
            obj.keyframe_insert(data_path=key, frame=frame)
scene.frame_set(1)
original.select_set(True)
piece.location.x = 1
assert bpy.ops.physika.bake_wetness() == {'FINISHED'}
p, split = sample(3, piece.name)
assert split[p[:, 2] > .049, 0].max() > .8
assert split[np.abs(p[:, 2]) < .015].max() == 0
piece.animation_data_clear()
original.animation_data_clear()
piece.hide_viewport = original.hide_viewport = False
original.hide_render = False
assert not sample(1, piece.name)[1].any()
assert not sample(3, original.name)[1].any()
wet = original.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.materials[0].original
assert wet.use_nodes and not original.active_material
plain, = [n for n in wet.node_tree.nodes if n.type == 'GROUP']
assert plain.inputs['Film roughness'].default_value >= .15
bpy.data.objects.remove(piece, do_unlink=True)
original.modifiers.clear()

# Pre-cut timber with detailed faces. Animation exposes new cut faces.
v.fracture(original, count=2, material='wood', detail=1)
pieces = [o for o in scene.objects if o.get('physika_origin') == original]
assert len(pieces) == 2
for o in pieces:
    o.rigid_body.kinematic = True
    o.modifiers['Fracture surface'].show_viewport = True
    o.keyframe_insert(data_path='location', frame=1)
    o.location.x += 1 if o == pieces[0] else -1
    o.keyframe_insert(data_path='location', frame=2)
scene.frame_set(1)
v.bake_wetness([original])
for i in (1, 3, 2):
    for o in pieces:
        _, values = sample(i, o.name)
        assert values[:, 0].max() > .5 and values[:, 2].max() == (1 if i == 1 else 0)
source['physika_first'] = True
v.clear(source)
assert not any(o.get('physika_liquid') for o in scene.objects)
assert not any(o.modifiers.get('Wetness') for o in bpy.data.objects)
print('Wetness passed')
