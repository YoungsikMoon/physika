# SPDX-License-Identifier: MIT OR Apache-2.0
"""Blender -b --factory-startup --python-exit-code 1 -P test_diagonals.py -- ADDON_DIR"""
import sys
from tempfile import TemporaryDirectory

import bmesh
import bpy
import numpy as np

sys.path.insert(0, sys.argv[sys.argv.index('--') + 1])
import physika  # noqa: E402
from physika import diagonals as cuts  # noqa: E402


def make(n, mode):
    x = [(a, b, 0) for b in range(n + 1) for a in range(n + 1)]
    q = [(i, i + 1, i + n + 2, i + n + 1) for i in range(n * (n + 1)) if i % (n + 1) < n]
    if mode == 'triangles':
        q = [f[:3] for f in q] + [(a, c, d) for a, b, c, d in q]
    if mode == 'reversed':
        q = [f[1:] + f[:1] for f in q[::-1]]
    mesh = bpy.data.meshes.new(mode)
    mesh.from_pydata(x, [], q)
    uv = mesh.uv_layers.new()
    uv.uv.foreach_set('vector', np.arange(len(mesh.loops) * 2, dtype='f4') / 128)
    paint = mesh.color_attributes.new('Paint', 'BYTE_COLOR', 'CORNER')
    paint.data.foreach_set('color_srgb', np.random.default_rng(3).random(len(mesh.loops) * 4).astype('f4'))
    return mesh


def state(m):
    return (cuts.array(m.loops, 'vertex_index'), cuts.array(m.loops, 'edge_index'),
            cuts.array(m.uv_layers[0].uv, 'vector', 2, 'f4').reshape(-1, 2),
            cuts.array(m.color_attributes['Paint'].data, 'color_srgb', 4, 'f4').reshape(-1, 4),
            cuts.array(m.loop_triangles, 'vertices', 3))


def unchanged(m, a):
    assert cuts.ORDER not in m.attributes and cuts.NUMBER not in m.attributes
    assert all(x.tobytes() == y.tobytes() for x, y in zip(a, state(m)))


def turned(m, a):
    assert cuts.ORDER in m.attributes
    assert not m.validate(clean_customdata=False)
    b = state(m)
    assert not np.array_equal(a[-1], b[-1])

    def order(v):
        return np.argsort(np.arange(len(m.loops)) // 4 * len(m.vertices) + v[0])

    for i in range(4):
        assert np.array_equal(a[i][order(a)], b[i][order(b)])
    t = np.sort(b[-1].reshape(-1, 3), axis=1)
    return t[np.lexsort(t.T)]


for size in (7, 16):
    for name in ('grid', 'reversed', 'triangles'):
        mesh = make(size, name)
        before = state(mesh)
        assert cuts.rotate(mesh) == (name != 'triangles')
        assert not cuts.rotate(mesh)
        if name != 'triangles':
            tri = turned(mesh, before)
            if name == 'grid':
                expected = tri
            else:
                assert np.array_equal(expected, tri)
            assert cuts.rotate(mesh, back=True)
        unchanged(mesh, before)

mesh = make(6, 'shaped')
mesh.vertices[5].co.z = .1
mesh.update()
before = state(mesh)
assert not cuts.rotate(mesh)
unchanged(mesh, before)

# Removing the first vertex takes only one face with it, even though
# Blender renumbers every surviving vertex.
mesh = make(8, 'renumbered')
before = state(mesh)
assert cuts.rotate(mesh)
bm = bmesh.new()
bm.from_mesh(mesh)
bm.verts.ensure_lookup_table()
bm.verts.remove(bm.verts[0])
bm.to_mesh(mesh)
bm.free()
cuts.restore([mesh])
assert np.array_equal(state(mesh)[0], before[0][4:] - 1)
assert cuts.ORDER not in mesh.attributes and cuts.NUMBER not in mesh.attributes

physika.register()
bpy.ops.wm.read_homefile(use_empty=True)
mesh = make(8, 'already balanced')
obj = bpy.data.objects.new('Balanced', mesh)
assert cuts.rotate(mesh) and cuts.balanced(obj)
cuts.unmark(mesh)
assert not cuts.rotate(mesh) and cuts.balanced(obj)
bpy.data.objects.remove(obj)
mesh = make(6, 'bake')
obj = bpy.data.objects.new('Sheet', mesh)
bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
# A flat basis can be curved when the cloth modifier reads the points.
before = state(mesh)
hook = obj.modifiers.new('Pull', 'HOOK')
hook.vertex_indices_set([5])
physika.cloth(obj, 'cotton')
assert not cuts.change(obj)
obj.modifiers.remove(hook)
unchanged(mesh, before)
obj.shape_key_add(name='Basis')
key = obj.shape_key_add(name='Fold')
key.data[5].co.z = .1
key.value = 1
assert not cuts.change(obj)
obj.shape_key_clear()
unchanged(mesh, before)
cache = physika.sheets.modifier(obj).point_cache
cache.frame_end = 4
before = state(mesh)
with TemporaryDirectory() as folder:
    # Save before the first step, then recover that file after the job
    # is gone. A mesh copy may outlive its object too.
    path = folder + '/interrupted.blend'
    job = physika.sheets.Job(bpy.context, obj)
    try:
        turned(mesh, before)
        duplicate = mesh.copy()
        duplicate.name = 'Copy'
        duplicate.use_fake_user = True
        bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        turned(mesh, before)
    finally:
        job.finish()
    # Loading just the mesh bypasses the add-on's file-open handler.
    with bpy.data.libraries.load(path) as (_, saved):
        saved.meshes = [mesh.name, duplicate.name]
    for stored in saved.meshes:
        unchanged(stored, before)
        bpy.data.meshes.remove(stored)
    # Recovery files can bypass the save handler as well.
    assert cuts.rotate(mesh) and cuts.rotate(duplicate)
    path = folder + '/recovered.blend'
    bpy.data.libraries.write(path, {bpy.context.scene, duplicate})
    bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects['Sheet']
    mesh = obj.data
    cache = physika.sheets.modifier(obj).point_cache
    assert not cache.is_baked
    unchanged(mesh, before)
    unchanged(bpy.data.meshes['Copy'], before)

physika.bake_cloth(obj)
assert cache.is_baked
physika.sheets.restack()
turned(mesh, before)
with TemporaryDirectory() as folder:
    path = folder + '/baked.blend'
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects['Sheet']
    mesh = obj.data
    cache = physika.sheets.modifier(obj).point_cache
    assert cache.is_baked
    turned(mesh, before)
mesh.use_fake_user = True
linked = bpy.data.objects.new('Linked after baking', mesh)
bpy.context.collection.objects.link(linked)
physika.sheets.restack([linked])
turned(mesh, before)
sculpt = bpy.data.objects.new('Sculpted copy', mesh.copy())
bpy.context.collection.objects.link(sculpt)
sculpt.modifiers.new('Sculpt', 'MULTIRES')
fixed = state(sculpt.data)
physika.sheets.restack([sculpt])
unchanged(sculpt.data, fixed)
with bpy.context.temp_override(point_cache=cache):
    bpy.ops.ptcache.free_bake()
duplicate = mesh.copy()
duplicate.use_fake_user = True
with TemporaryDirectory() as folder:
    bpy.ops.wm.save_as_mainfile(filepath=folder + '/unbaked.blend')
unchanged(mesh, before)
unchanged(duplicate, before)

# An edited copy keeps its new triangle and changed face. Every other
# quad gets its original loops back along with the UVs and paint.
assert cuts.rotate(mesh)
edited = mesh.copy()
copy = bpy.data.objects.new('Edited copy', edited)
bpy.context.collection.objects.link(copy)
bm = bmesh.new()
bm.from_mesh(edited)
bm.faces.ensure_lookup_table()
bm.faces[0].normal_flip()
bm.faces.new([bm.verts.new(x) for x in ((8, 0, 0), (9, 0, 0), (8, 1, 0))])
bm.to_mesh(edited)
bm.free()
changed = state(edited)
physika.sheets.restack([copy])
assert cuts.ORDER not in edited.attributes and cuts.NUMBER not in edited.attributes
for got, old, new in zip(state(edited)[:4], before[:4], changed[:4]):
    assert np.array_equal(got[4:-3], old[4:])
    assert np.array_equal(got[:4], new[:4]) and np.array_equal(got[-3:], new[-3:])
assert cuts.rotate(mesh, back=True)

# The first per-corner bakes used the vertex indices directly.
assert cuts.rotate(mesh)
mesh.attributes.remove(mesh.attributes[cuts.NUMBER])
physika.sheets.restack()
unchanged(mesh, before)

# A bake from before the per-corner record stored just the first vertex.
assert cuts.rotate(mesh)
old = before[0].reshape(-1, 4)[:, 0]
saved = np.where(old != state(mesh)[0].reshape(-1, 4)[:, 0], old + 1, 0)
cuts.unmark(mesh)
mesh.attributes.new(cuts.ORDER, 'INT', 'FACE').data.foreach_set('value', saved)
physika.sheets.restack()
unchanged(mesh, before)

# A user can save an unbaked copy while editing it. The file and the
# edit mesh must agree, including the selection after saving.
edit = bpy.data.objects.new('In Edit Mode', mesh.copy())
bpy.context.collection.objects.link(edit)
bpy.ops.object.select_all(action='DESELECT')
edit.select_set(True)
bpy.context.view_layer.objects.active = edit
assert cuts.rotate(edit.data)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='DESELECT')
bm = bmesh.from_edit_mesh(edit.data)
bm.verts.ensure_lookup_table()
bm.verts[4].select = True
with TemporaryDirectory() as folder:
    bpy.ops.wm.save_as_mainfile(filepath=folder + '/editing.blend', copy=True)
assert edit.mode == 'EDIT'
bm = bmesh.from_edit_mesh(edit.data)
assert not bm.loops.layers.int.get(cuts.ORDER)
assert not bm.verts.layers.int.get(cuts.NUMBER)
assert [v.index for v in bm.verts if v.select] == [4]
bpy.ops.object.mode_set(mode='OBJECT')
unchanged(edit.data, before)
print('Quad cuts, loop data, bake and delete passed')
