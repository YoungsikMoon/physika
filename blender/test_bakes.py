# SPDX-License-Identifier: GPL-3.0-or-later
"""Nobody's bake is lost, and none is left halfway. Run with the installed extension in a factory-startup Blender.
Names after -- run these tests alone. All of them run, also after one that fails."""
import base64
import ctypes
import importlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import traceback
from unittest.mock import patch

import bmesh
import bpy
import numpy as np

sys.path.append(str(Path(__file__).parent)) # after the extension, whose name is that of a folder here
import test_cloth as base  # noqa: E402
from test_cloth import addon, apart, cloth, panel, save, shown  # noqa: E402

from test_soft import block as soft_block, chain, cube as soft_cube, net as soft_net, woven  # noqa: E402

strands, curves = (importlib.import_module(f'{addon.__name__}.{k}') for k in ('strands', 'strands_curves'))
END = 12


def grid(name, z, size, n=8, end=END, fabric='cotton'):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=n, y_subdivisions=n, size=size, location=(0, 0, z))
    obj = bpy.context.object
    obj.name = name
    addon.cloth(obj, fabric)
    cloth.modifier(obj).point_cache.frame_end = end
    return obj


def pair(end=END, n=8):
    """Two cloths that heed each other: Low is held at two sides, Top falls on it."""
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.frame_end = end
    low = grid('Low', .72, 1, n, end)
    low.vertex_groups.new(name='Pin').add([v.index for v in low.data.vertices if abs(v.co.x) > .49], 1, 'REPLACE')
    cloth.modifier(low).settings.vertex_group_mass = 'Pin'
    top = grid('Top', .75, .6, n, end, 'denim')
    for obj in low, top:
        obj.modifiers.new('Collision', 'COLLISION')
    return scene, low, top


def stock(obj, name='bake'):
    """The buttons of Blender's own cache panel."""
    c = cloth.computed(obj).point_cache
    with bpy.context.temp_override(point_cache=c, object=obj, active_object=obj):
        bpy.ops.ptcache.bake(bake=True) if name == 'bake' else getattr(bpy.ops.ptcache, name)()


def frames(obj, last=END):
    return [shown(obj, f) for f in range(1, last + 1)]


def same(a, b):
    return len(a) == len(b) and max(map(apart, a, b)) < 1e-6


def again(a, b):
    """The same bake computed twice, on a card as well, see test_cloth."""
    d = [apart(*k) for k in zip(a, b)]
    if max(d):
        base.far(d)
    return len(a) == len(b) and max(d) < 1e-6


def moving(obj, last=END):
    """Its last frame that isn't as the one before."""
    x = frames(obj, last)
    return max([f + 1 for f in range(1, last) if apart(x[f - 1], x[f]) > 1e-7], default=1)


def played(scene, a, b):
    scene.frame_set(a)
    panel._play(scene)
    for f in range(a + 1, b + 1):
        scene.frame_set(f)
    panel._rest(scene)


def no_worker():
    left = [t for t in threading.enumerate() if t.name.startswith('physika')]
    for t in left:
        t.join(3)
    return not any(t.is_alive() for t in left)


def left_over():
    return [p.name for p in Path(bpy.app.tempdir).glob('physika-*')]


class Window(base.Window):
    """The button in a window, with any of the jobs."""

    def press(self, here=False, start=None):
        self.job, self.timer, self.timers = start() if start else cloth.Job(self, self.object, here), 1, 1

    def until(self, right, seconds=60):
        """As there, but not for ever: so long without a frame being read or done. A slow computer may take its time for all of them."""
        at = end = late = None

        def ends():
            nonlocal at, end, late
            now = self.job.next, self.job.take and self.job.take.done
            if now != at:
                at, end = now, time.monotonic() + seconds
            late = not right() and time.monotonic() > end
            return late or right()
        got = super().until(ends)
        assert not late, f'the button never ends, frame read and done: {at}'
        return got


def opened(path, names, scene=None):
    """The same objects as they are in a file."""
    with bpy.data.libraries.load(str(path)) as (_, new):
        new.objects = names
    for o in new.objects:
        bpy.context.scene.collection.objects.link(o)
    return new.objects


# Whose bake it is


def others_play(root):
    """Playing one cloth leaves the bake of another that it touches alone, and meets it as it was baked."""
    scene, low, top = pair()
    save(root, 'others')
    stock(low)
    want, free = frames(low), None
    top.physika_cloth.live = True
    played(scene, 1, END)
    assert cloth.modifier(low).point_cache.is_baked and same(want, frames(low)), cloth.modifier(low).point_cache.info
    this = cloth.lives[0]
    assert not this.wrong and this.take.done == END and this.objs == [top], this.wrong
    assert [o for o, *_ in this.reader.bodies] == [low] if this.reader else True


def others_bake(root):
    """Nor does baking it: neither one that Blender has baked, nor another one of ours. What one press has baked, one press bakes again."""
    scene, low, top = pair()
    save(root, 'others')
    stock(low)
    want = frames(low)
    got = addon.bake_cloth(top)
    assert got['objects'] == ['Top'] and same(want, frames(low)), got
    assert frames(top)[-1][:, 2].min() > want[-1][:, 2].min() - .002 # it lies on it
    stock(low, 'free_bake')
    addon.clear()
    assert set(addon.bake_cloth(top)['objects']) == {'Low', 'Top'}
    assert set(addon.bake_cloth(low)['objects']) == {'Low', 'Top'}
    # In the file opened again, too.
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    low, top = (bpy.data.objects[k] for k in ('Low', 'Top'))
    assert set(addon.bake_cloth(low)['objects']) == {'Low', 'Top'}
    # And when Blender has baked one of the two since.
    stock(low, 'free_bake')
    stock(low)
    want = frames(low)
    assert addon.bake_cloth(top)['objects'] == ['Top'] and same(want, frames(low))


def met_as_baked(root):
    """A baked cloth is met where its bake has it, also if modifiers follow its Collision."""
    scene, low, top = pair()
    cloth.modifier(low).settings.vertex_group_mass = ''
    low.location.z = .9
    low.modifiers.new('Subdivision', 'SUBSURF')
    save(root, 'met')
    stock(low) # it falls through where Top is
    scene.gravity = 0, 0, 0
    assert frames(low)[-1][:, 2].mean() < .6
    addon.bake_cloth(top)
    assert frames(top)[-1][:, 2].mean() < .7, frames(top)[-1][:, 2].mean()
    assert low.modifiers[-1].show_viewport


def one_of_two(root):
    """Whoever changes one of two that touch sees both anew, however they were baked. Blender's own bake stays, and the user is told."""
    held = lambda o: cloth.bake_of(cloth.modifier(o).point_cache)
    scene, low, top = pair(n=16)
    save(root, 'one')
    assert set(addon.bake_cloth(low)['objects']) == {'Low', 'Top'}
    was = frames(top)
    stock(low, 'free_bake') # what Blender asks for before a setting can be changed
    cloth.modifier(low).settings.vertex_group_mass = ''
    w = Window(low)
    assert 'Baked together with Top' in w.draw(), w.lines
    assert set(addon.bake_cloth(low)['objects']) == {'Low', 'Top'} and held(low) == held(top)
    assert apart(was[-1], frames(top)[-1]) > .01 # it falls with the other
    # Baked one after the other: Top against Low as it was. Top again leaves Low, Low again takes Top along.
    for o in low, top:
        stock(o, 'free_bake')
    top.modifiers.remove(top.modifiers['Collision'])
    assert addon.bake_cloth(low)['objects'] == ['Low']
    top.modifiers.new('Collision', 'COLLISION')
    first = held(low)
    assert addon.bake_cloth(top)['objects'] == ['Top'] and addon.bake_cloth(top)['objects'] == ['Top'] and held(low) == first
    assert "Low keeps its bake and doesn't feel this one" in ' '.join(Window(top).draw()), Window(top).draw()
    assert 'Baked together with Top' in Window(low).draw()
    assert set(addon.bake_cloth(low)['objects']) == {'Low', 'Top'} and held(low) == held(top) != first
    # A copy was in no bake: the two stay.
    third = low.copy()
    third.data = low.data.copy()
    scene.collection.objects.link(third)
    third.location.z += .3
    assert addon.bake_cloth(third)['objects'] == [third.name] and held(low) == held(top)
    said = ' '.join(Window(third).draw())
    assert "Low and Top keep their bakes and don't feel this one. To let all move" in said, said
    bpy.data.objects.remove(third)
    # Blender's own.
    for o in low, top:
        stock(o, 'free_bake')
    stock(top)
    w = Window(low)
    assert "Top keeps its bake and doesn't feel this one" in ' '.join(w.draw()), w.lines
    w.press()
    assert w.until(lambda: False) == 'FINISHED' and w.said[-1][0] == 'WARNING' and 'Top kept the earlier bake and did not feel this one' in w.said[-1][1], w.said


def bake_name(obj):
    return cloth.bake_of(cloth.computed(obj).point_cache)


def rebaked(obj, other, was):
    """The button on obj. Whatever else is in the other's cache stays, and the panel has said so."""
    said = ' '.join(Window(obj).draw())
    assert f"{other.name} keeps its bake and doesn't feel this one" in said, said
    got = addon.bake_cloth(obj)
    assert got['objects'] == [obj.name] and got['stay'] == [other.name] and same(was, frames(other)), got


def blenders_came(root):
    """Two of ours, one of them baked by Blender since: what is Blender's stays that in another file, however it gets there."""
    for disk in False, True:
        scene, low, top = pair()
        for o in low, top:
            cloth.modifier(o).point_cache.use_disk_cache = disk and o == low
        path = save(root, f'from{disk}')
        addon.bake_cloth(low)
        first = frames(top)
        stock(top, 'free_bake')
        stock(top)
        was = frames(top)
        assert not same(first, was)
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.context.scene.frame_end = END
        save(root, f'to{disk}')
        for _ in range(2): # another state of the same file has nothing to do with the first
            a, b = opened(path, ['Low', 'Top'])
            assert bake_name(a) and not bake_name(b) and same(was, frames(b))
            stock(a, 'free_bake')
            rebaked(a, b, was)
            for o in a, b:
                bpy.context.scene.collection.objects.unlink(o)


def came_twice(root):
    """The same two from the same file twice: those that came together are one bake, the others another. Also from a copy of a file without a name."""
    for named, disk in (True, False), (True, True), (False, False):
        scene, low, top = pair()
        for o in low, top:
            cloth.modifier(o).point_cache.use_disk_cache = disk
        path = str(root / f'twice{named}{disk}.blend')
        if named:
            bpy.ops.wm.save_as_mainfile(filepath=path)
        addon.bake_cloth(low)
        if named:
            bpy.ops.wm.save_mainfile()
        else:
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.context.scene.frame_end = END
        save(root, f'into{named}{disk}')
        some = [o for _ in range(2) for o in opened(path, ['Low', 'Top'])]
        names = [bake_name(o) for o in some]
        assert all(names) and names[0] == names[1] != names[2] == names[3], names
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
        some = [bpy.data.objects[k] for k in ('Low', 'Top', 'Low.001', 'Top.001')]
        assert names == [bake_name(o) for o in some], [bake_name(o) for o in some]
        stock(some[0], 'free_bake')
        assert set(o.name for o in cloth.together(bpy.context, some[0])) == {'Low', 'Top'}


def second_cache(root):
    """What a bake was made against belongs to that bake, not to another one in the next cache of the same modifier."""
    scene, low, top = pair()
    for o in low, top:
        o.modifiers.remove(o.modifiers['Collision'])
    save(root, 'second')
    addon.bake_cloth(low)
    first = frames(low)
    for o in low, top:
        o.modifiers.new('Collision', 'COLLISION')
    assert addon.bake_cloth(top)['objects'] == ['Top']
    stock(low, 'add')
    c = cloth.modifier(low).point_cache
    c.frame_end = END
    assert addon.bake_cloth(low)['objects'] == ['Low']
    assert set(o.name for o in cloth.together(bpy.context, top)) == {'Low', 'Top'} # that one was made against Top
    c.point_caches.active_index = 0
    assert same(first, frames(low))
    scene.gravity.z = -4
    rebaked(top, low, first)
    c.point_caches.active_index = 1
    assert bake_name(low) and moving(low) > 1


def copy_left(root):
    """A copy was in no bake, also when the original is gone, takes its name, or the file is opened again."""
    for how in 'gone', 'named', 'opened', 'unsaved':
        scene, low, top = pair()
        if how != 'unsaved':
            save(root, how)
        addon.bake_cloth(low)
        was = frames(top)
        new = low.copy()
        new.data = low.data.copy()
        scene.collection.objects.link(new)
        bpy.data.objects.remove(low)
        if how != 'gone':
            new.name = 'Low'
        if how == 'opened':
            bpy.ops.wm.save_mainfile()
            bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
            new, top = bpy.data.objects['Low'], bpy.data.objects['Top']
        bpy.context.scene.gravity.z = -4
        rebaked(new, top, was)
    # The original itself takes the other along after Delete Bake, also in the file opened again and under another name.
    scene, low, top = pair()
    save(root, 'original')
    addon.bake_cloth(low)
    stock(low, 'free_bake')
    low.name = 'Under'
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    assert set(addon.bake_cloth(bpy.data.objects['Under'])['objects']) == {'Under', 'Top'}


def own_mesh(root):
    """While we read, each of the user's objects has an evaluated mesh of its own: the one that a mesh keeps for all its users may be freed under
    objects in a dependency cycle, see cloth.keeps_own(). Afterwards their modifiers are as they were, however the reading ends."""
    look, seen = cloth.Read.look, []
    stack = lambda *objs: [([(m.name, m.type, m.show_viewport, m.show_render) for m in o.modifiers], o.modifiers.active and o.modifiers.active.name) for o in objs]

    def looks(self, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        for p in self.parts: # nothing on our copy takes effect: it shows the mesh that all share
            own, shared = (o.evaluated_get(graph).data.as_pointer() for o in (p.obj, p.sheet))
            assert own != shared, f'{kind}: {p.obj.name} shares its evaluated mesh'
        for o in {o for o, *_ in self.changes if isinstance(o, bpy.types.Object)}:
            mesh, points = o.evaluated_get(graph).data, np.empty(3 * len(o.data.vertices), 'f4')
            assert len(mesh.vertices) == len(o.data.vertices)
            mesh.vertices.foreach_get('co', points)
            want = np.empty_like(points)
            o.data.vertices.foreach_get('co', want)
            assert np.array_equal(points, want), f"{o.name} shows other points in frame {frame}"
            seen.append(o.name)
        return look(self, frame)

    def full(self, frame):
        raise OSError(28, 'No space left on device')
    try:
        for kind in 'cloth', 'soft', 'SURFACE', 'POINTS', 'idle', 'no target':
            scene, low, top = pair()
            for o in (low, top) if kind in ('idle', 'no target') else (): # on, but Blender passes over them
                m = o.modifiers.new('Idle', 'DISPLACE' if kind == 'idle' else 'SHRINKWRAP')
                if kind == 'idle':
                    m.strength = 0
                o.modifiers.move(len(o.modifiers) - 1, 0)
            if kind == 'soft':
                top.modifiers.clear()
                m = top.modifiers.new('Soft', 'SOFT_BODY')
                m.settings.use_goal, m.point_cache.frame_end = False, END
                top.modifiers.new('Collision', 'COLLISION')
            elif kind in ('SURFACE', 'POINTS'):
                for o in low, top:
                    o.modifiers.remove(o.modifiers['Collision'])
                    o.field.type, o.field.shape, o.field.strength = 'FORCE', kind, .1
            low.modifiers.active = cloth.modifier(low)
            save(root, kind)
            was = stack(low, top)
            cloth.Read.look = looks
            addon.bake_cloth(low)
            assert set(seen) == ({'Low'} if kind in ('SURFACE', 'POINTS') else {'Low', 'Top'}) and stack(low, top) == was, (kind, seen, stack(low, top))
            # One of them anew, while the other one keeps its bake: this is where Blender crashed.
            name, new = low.name, low.copy()
            new.data = low.data.copy()
            scene.collection.objects.link(new)
            bpy.data.objects.remove(low)
            new.name, scene.gravity.z = name, -4
            was = stack(new, top)
            assert addon.bake_cloth(new)['objects'] == [name] and stack(new, top) == was, kind
            seen.clear()
        for end in 'esc', 'error', 'saved', 'undo':
            scene, low, top = pair(end=30)
            path, was = save(root, end), stack(low, top)
            for step in 'as it was', 'edit':
                bpy.ops.ed.undo_push(message=step)
            cloth.Read.look = looks
            w = Window(low)
            w.press()
            assert w.job.reader and stack(low, top) != was and len(low.modifiers) == 3
            if end == 'esc':
                esc(w)
            elif end == 'error':
                cloth.Read.look = full
                w.until(lambda: False)
            elif end == 'undo':
                bpy.ops.ed.undo()
                low, top = bpy.data.objects['Low'], bpy.data.objects['Top']
            else:
                bpy.ops.wm.save_as_mainfile(filepath=str(root / 'middle.blend'), copy=True)
                assert stack(*opened(root / 'middle.blend', ['Low', 'Top'])) == was
                assert len(low.modifiers) == 3 # and it goes on with it
                w.until(lambda: False)
            assert cloth.job is None and stack(low, top) == was, (end, stack(low, top))
    finally:
        cloth.Read.look = look


def blenders_beside(root):
    """Where Blender's own bake is, ours goes beside it: in the cache that is chosen, on disk, for hair, and however Blender has come to its frames."""
    for disk in False, True:
        scene, obj, mod = base.sheet(ball=False)
        save(root, f'beside{disk}')
        c = mod.point_cache
        c.use_disk_cache = disk
        stock(obj)
        was = frames(obj)
        said = ' '.join(Window(obj).draw())
        assert "This bake isn't Physika's and stays. A new one goes into a cache of its own" in said, said
        for n in 2, 2: # ours itself is replaced
            addon.bake_cloth(obj)
            c = mod.point_cache
            assert bake_name(obj) and len(c.point_caches) == n and "isn't Physika's" not in ' '.join(Window(obj).draw())
            assert not same(was, frames(obj)) and moving(obj) == END
        name = obj.name
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
        obj = bpy.data.objects[name]
        c = cloth.modifier(obj).point_cache
        assert bake_name(obj)
        c.point_caches.active_index = 0
        assert c.is_baked and not bake_name(obj) and same(was, frames(obj))
    # Delete Bake, then Blender computes while the timeline plays or while it renders, and Cache to Bake.
    for how in 'plays', 'renders':
        scene, low, top = pair()
        save(root, how)
        addon.bake_cloth(low)
        stock(top, 'free_bake')
        cloth.modifier(top).settings.mass *= 2 # these frames are Blender's
        if how == 'plays':
            panel._play(scene)
        else:
            cloth.render()
        for f in range(1, END + 1):
            scene.frame_set(f)
        if how == 'plays':
            panel._rest(scene)
        stock(top, 'bake_from_cache')
        assert not bake_name(top), how
        was = frames(top)
        rebaked(low, top, was)
    # Hair.
    _, obj, system = hair(root, 'beside', END)
    addon.bake_hair(obj)
    cache = system.point_cache
    with bpy.context.temp_override(point_cache=cache, object=obj, active_object=obj):
        bpy.ops.ptcache.free_bake()
        bpy.ops.ptcache.bake(bake=True)
    assert cache.is_baked and not cloth.bake_of(cache)
    was = strand(obj, END)
    addon.bake_hair(obj)
    cache = obj.particle_systems[0].point_cache
    assert len(cache.point_caches) == 2 and cloth.bake_of(cache) and not same(was, strand(obj, END))
    cache.point_caches.active_index = 0
    cache = obj.particle_systems[0].point_cache
    assert cache.is_baked and not cloth.bake_of(cache) and same(was, strand(obj, END))


def finer_live(root):
    """Compute while Playing after the mesh has got more points, with something of ours changed or not: it begins anew and says so."""
    for toggled in False, True:
        bpy.ops.wm.read_homefile(use_empty=True)
        scene = bpy.context.scene
        scene.frame_end = END
        obj = grid('One', .7, 1, 1)
        save(root, f'finer{toggled}')
        obj.physika_cloth.live = True
        played(scene, 1, 6)
        edit = bmesh.new()
        edit.from_mesh(obj.data)
        bmesh.ops.subdivide_edges(edit, edges=edit.edges, cuts=1, use_grid_fill=True)
        edit.to_mesh(obj.data)
        edit.free()
        obj.data.update()
        if toggled:
            obj.physika_cloth.distance = True
        played(scene, 6, 8)
        this = cloth.lives[0]
        assert 'fault' not in this.wrong and 'from frame 1' in this.wrong + this.waits, (this.wrong, this.waits)
        played(scene, 1, 6)
        assert not this.wrong and not this.waits and this.take.done == 6 and len(frames(obj, 6)[-1]) == 9, (this.wrong, this.waits)


def live_between(root):
    """Two that were baked together are so after Delete Bake on one, whatever was computed there meanwhile: by playing, or a bake that Esc has ended.
    Playing leaves the other's bake alone."""
    for how in 'plays', 'stopped', 'unsaved':
        scene, low, top = pair()
        if how != 'unsaved':
            save(root, how)
        addon.bake_cloth(low)
        was = frames(top)
        stock(low, 'free_bake')
        if how == 'plays':
            low.physika_cloth.live = True
            played(scene, 1, 6)
            this = cloth.lives[0]
            assert this.objs == [low] and not this.wrong and this.take.done == 6 and same(was, frames(top)), (this.objs, this.wrong)
            played(scene, 1, 6)
            low.physika_cloth.live = False
            stock(low, 'bake_from_cache') # that is no bake of ours that Top was in
            assert not bake_name(low) and [o.name for o in cloth.together(bpy.context, top)] == ['Top']
            stock(low, 'free_bake')
        else:
            w = Window(low)
            w.press()
            assert w.job.objs == [low, top] or w.job.objs == [top, low]
            esc(w)
            assert not cloth.modifier(low).point_cache.is_baked and same(was, frames(top))
        assert set(addon.bake_cloth(low)['objects']) == {'Low', 'Top'}, how


def hair_beside(root):
    """A bake of the hair on a cloth says nothing about the cloth's own bake."""
    scene, low, top = pair()
    top.modifiers.remove(top.modifiers['Collision'])
    save(root, 'hair')
    addon.bake_cloth(low)
    top.modifiers.new('Collision', 'COLLISION')
    addon.bake_cloth(top)
    bpy.context.view_layer.objects.active = top
    bpy.ops.object.particle_system_add()
    system = top.particle_systems[0]
    system.settings.type, system.settings.count, system.settings.hair_step, system.use_hair_dynamics = 'HAIR', 5, 3, True
    system.point_cache.frame_end = END
    both = lambda: set(o.name for o in cloth.together(bpy.context, low)) == {'Low', 'Top'}
    assert both()
    addon.bake_hair(top)
    assert both()
    c = cloth.modifier(top).point_cache
    cloth.note(c).inexact = '2 3 1.0 2'
    said = cloth.doubted(c)
    addon.bake_hair(top)
    assert both() and said and cloth.doubted(c) == said


def stays_no_more(root):
    """What kept its bake is deleted while another bakes: the button ends as always and names it."""
    scene, low, top = pair(n=24)
    save(root, 'stays')
    stock(low)
    w = Window(top)
    w.press()
    w.until(lambda: w.job.reader is None and w.job.take.done > 2)
    bpy.data.objects.remove(low)
    assert w.until(lambda: False) == 'FINISHED' and w.timer is None and 'Low kept the earlier bake' in w.said[-1][1], w.said
    assert moving(top) == END and cloth.job is None


def otherwise(obj, last=END):
    """How many triangles are drawn along another diagonal than Physika computes, from the first corner of a face to its third, in all frames."""
    known, some = {frozenset(t) for t in cloth.shape_of(obj.data)[2].tolist()}, 0
    for f in range(1, last + 1):
        bpy.context.scene.frame_set(f)
        e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = e.to_mesh()
        mesh.calc_loop_triangles()
        some += sum(frozenset(t.vertices) not in known for t in mesh.loop_triangles)
        e.to_mesh_clear()
    return some


def slots_drawn(root):
    """There is one Physika Triangulate for all bakes of an object: one that doesn't need it leaves it to another that does. By a script, without
    a window, so nobody gets another turn when the cache changes."""
    scene, obj, mod = base.held(100)
    save(root, 'slots_drawn')
    addon.bake_cloth(obj)
    assert len(cloth.cuts_of(obj)) == 1 and not otherwise(obj)
    stock(obj, 'add')
    mod.point_cache.frame_end = 3 # not folded far until then
    addon.bake_cloth(obj)
    path = save(root, 'slots_drawn')
    for opened in False, True:
        if opened:
            bpy.ops.wm.open_mainfile(filepath=path)
            obj = bpy.data.objects['Sheet']
            mod = cloth.modifier(obj)
        for i in 0, 1, 0: # always the list of the cache that is active: another one is of no use
            mod.point_cache.point_caches.active_index = i
            assert not otherwise(obj, 3 if i else END), (opened, i, otherwise(obj))
    # An external cache that finds no files holds none.
    cloth.free(obj)
    mod.point_cache.use_external = True
    assert [(c.is_baked, c.use_external) for c in mod.point_cache.point_caches] == [(False, True), (True, False)]
    # Once it is the only bake, it goes with it. A copy that the user has changed, or put further down, stays.
    obj.modifiers.new('Solidify', 'SOLIDIFY')
    names = []
    for quads, polygons in ('SHORTEST_DIAGONAL', 'BEAUTY'), ('FIXED', 'CLIP'):
        copy = obj.modifiers.new(cloth.CUT, 'TRIANGULATE')
        copy.quad_method, copy.ngon_method = quads, polygons
        assert copy in cloth.cuts_of(obj)
        names.append(copy.name)
    mod.point_cache.point_caches.active_index = 1
    addon.bake_cloth(obj)
    assert [m.name for m in cloth.cuts_of(obj)] == names, list(obj.modifiers)
    # Folded again none is added beside them.
    mod.point_cache.frame_end = END
    addon.bake_cloth(obj)
    assert [m.name for m in cloth.cuts_of(obj)] == names, list(obj.modifiers)
    addon.clear(obj)
    assert [m.name for m in obj.modifiers][-3:] == ['Solidify', *names]
    assert obj.modifiers[names[0]].quad_method == 'SHORTEST_DIAGONAL'
    # Nor beside ours, once the user has moved it behind a Solidify.
    for name in names:
        obj.modifiers.remove(obj.modifiers[name])
    addon.bake_cloth(obj)
    assert [m.type for m in obj.modifiers] == ['CLOTH', 'TRIANGULATE', 'SOLIDIFY']
    obj.modifiers[1].show_render = False
    addon.clear(obj)
    assert obj.modifiers[1].type == 'TRIANGULATE' and not obj.modifiers[1].show_render
    obj.modifiers[1].keyframe_insert('show_render', frame=2)
    obj.modifiers[1].show_render = True
    obj.modifiers[1].keyframe_insert('show_render', frame=1)
    scene = bpy.context.scene
    scene.frame_set(1)
    addon.bake_cloth(obj)
    addon.clear(obj)
    scene.frame_set(2)
    assert obj.modifiers[1].type == 'TRIANGULATE' and not obj.modifiers[1].show_render
    obj.modifiers.move(1, 2)
    for _ in range(2):
        addon.bake_cloth(obj)
        assert [m.type for m in obj.modifiers] == ['CLOTH', 'SOLIDIFY', 'TRIANGULATE'] and obj.modifiers['Solidify'].show_viewport, list(obj.modifiers)


def three():
    """A pinned cloth of three quads. One is odd from the start, cut from its second corner, the two others are folded in frame 21."""
    bpy.ops.wm.read_homefile(use_empty=True)
    scene, flat = bpy.context.scene, [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    over = lambda x, k: (k * 2 + .4, .6, .1) if x == 1 else (flat[x][0] + 2 * k, *flat[x][1:]) # its second corner lies over the diagonal between its neighbours
    mesh = bpy.data.meshes.new('Three')
    mesh.from_pydata([over(x, k) if k == 0 else (flat[x][0] + 2 * k, *flat[x][1:]) for k in range(3) for x in range(4)], [], [range(4 * k, 4 * k + 4) for k in range(3)])
    obj = bpy.data.objects.new('Three', mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    addon.cloth(obj)
    mod = cloth.modifier(obj)
    obj.vertex_groups.new(name='Pin').add(range(12), 1, 'REPLACE')
    mod.settings.vertex_group_mass = 'Pin'
    obj.shape_key_add(name='Basis')
    fold = obj.shape_key_add(name='Fold') # one quad is odd from the start, the two others are folded in the last frame
    for i, k in enumerate(fold.data):
        k.co = over(i % 4, i // 4)
    for f, value in (20, 0), (21, 1):
        fold.value = value
        fold.keyframe_insert('value', frame=f)
    return scene, obj, mod


def odd_drawn(root):
    """With odd quads nothing is changed by a bake that goes on, nor by one beside another: what is baked keeps its look."""
    scene, obj, mod = three()
    mod.point_cache.frame_end = scene.frame_end = 21
    save(root, 'odd_drawn')
    addon.bake_cloth(obj)
    assert list(cloth.takes.values())[-1].turns == [[2, 21]] and not cloth.cuts_of(obj), list(cloth.takes.values())[-1].turns
    want = otherwise(obj, 21)
    scene.frame_set(20)
    addon.bake_cloth(obj, from_this_frame=True) # two wrong without and one with it, from here on
    assert not cloth.cuts_of(obj) and otherwise(obj, 21) == want
    cloth.free(obj)
    n = cut_short(obj, 13).job.take.done # stopped, saved, opened, gone on
    assert 12 < n < 21 and cloth.reach(cloth.computed(obj).point_cache) == n
    path = save(root, 'odd_drawn')
    bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects['Three']
    mod = cloth.modifier(obj)
    addon.bake_cloth(obj, from_this_frame=True)
    assert not cloth.cuts_of(obj) and otherwise(obj, 21) == want
    stock(obj, 'add')
    mod.point_cache.frame_end = 44 # folded for more than half of it
    addon.bake_cloth(obj)
    alone, cut = list(cloth.takes.values())[-1].turns[0]
    assert alone > cut and not cloth.cuts_of(obj), (alone, cut)
    mod.point_cache.point_caches.active_index = 0
    assert otherwise(obj, 21) == want
    # Alone it gets what makes fewer wrong.
    cloth.free(obj)
    mod.point_cache.point_caches.active_index = 1
    addon.bake_cloth(obj)
    assert len(cloth.cuts_of(obj)) == 1


def first_save(root, scene, obj, mod, count):
    """After a first save and a new session each cache must still play its own frames."""
    name, want = obj.name, []
    for i in range(count):
        if i:
            stock(obj, 'add')
            mod.point_cache.frame_end = END
        scene.gravity.z = -9.81 * (1 + i)
        addon.bake_cloth(obj)
        want.append(frames(obj))
        assert apart(want[i][0], want[i][-1]) > 1e-6
        if i:
            assert not same(want[i - 1], want[i])
    if count == 1:
        mod.point_cache.name = 'Take'
    else:
        mod.point_cache.point_caches.active_index = 1
    path = save(root, name)
    bpy.ops.wm.read_homefile(use_empty=True) # drops the session's temporary files
    bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects[name]
    mod = cloth.computed(obj)
    assert mod.point_cache.point_caches.active_index == count // 2
    assert len(mod.point_cache.point_caches) == count
    for i in reversed(range(count)):
        mod.point_cache.point_caches.active_index = i
        assert waits(obj) == (False, True) and same(want[i], frames(obj)), (name, i, waits(obj))
    if count == 1:
        assert mod.point_cache.name == 'Take'


def nameless_slots(root):
    first_save(root, *base.sheet(ball=False), 3)


def soft_slots(root):
    first_save(root, *soft_cube(end=END, n=3), 3)


def renamed_waiting(root):
    first_save(root, *base.sheet(ball=False), 1)


def soft_renamed(root):
    first_save(root, *soft_cube(end=END, n=3), 1)


def disk_slots(root):
    """Two caches without a name on disk have files of one name, and a number each. Going on takes the right ones."""
    scene, obj, mod = base.sheet(end=24, ball=False)
    path = save(root, 'disk_slots')
    want = []
    for i in range(2):
        if i:
            stock(obj, 'add')
            mod.point_cache.frame_end = 24
        mod.point_cache.use_disk_cache = True
        scene.gravity.z = -9.81 * (1 + 2 * i)
        addon.bake_cloth(obj)
        want.append(frames(obj, 24))
    some = [(c.name, c.index) for c in mod.point_cache.point_caches]
    assert some[0][0] == some[1][0] == '' and some[0][1] != some[1][1], some
    cloth.free(obj)
    n = cut_short(obj, 8).job.take.done
    assert n < 24 and cloth.reach(cloth.computed(obj).point_cache) == n
    save(root, 'disk_slots')
    bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects['Sheet']
    addon.bake_cloth(obj, from_this_frame=True)
    assert again(want[1], frames(obj, 24)), [round(apart(a, b), 5) for a, b in zip(want[1], frames(obj, 24))]
    cloth.modifier(obj).point_cache.point_caches.active_index = 0
    assert same(want[0], frames(obj, 24))


def renamed_during(root):
    """The cache is renamed while the bake shows its first frames in it, in a file with a name and in one without."""
    for how in 'named', 'nameless', 'disk':
        scene, obj, mod = base.sheet(end=30, ball=False)
        if how != 'nameless':
            save(root, how)
        c = mod.point_cache
        if how == 'disk': # A rename must never redirect writes into another bake.
            c.name, c.use_disk_cache = 'Coat', True
            other = grid('Other', 2, .5, end=30)
            theirs = cloth.computed(other).point_cache
            theirs.name, theirs.use_disk_cache = 'Skirt', True
            addon.bake_cloth(other)
            files = {f: f.read_bytes() for f in cloth.cache_folder().glob('Skirt_*.bphys')}
            assert len(files) >= 30
            bpy.context.view_layer.objects.active = obj
        step = cloth.Take.step
        cloth.Take.step = lambda *a: time.sleep(.05) or step(*a)
        w = Window(obj)
        try:
            w.press()
            w.until(lambda: w.job.reader is None and w.job.take.done > 3 and w.job.playbacks[0].shows)
            c.name = 'Skirt'
            bpy.context.view_layer.update()
            w.until(lambda: False)
        finally:
            cloth.Take.step = step
        assert w.said[-1][0] != 'ERROR' and waits(obj) == (how == 'nameless', True), (how, w.said, waits(obj))
        want = frames(obj, 30)
        assert moving(obj, 30) == 30, (how, moving(obj, 30))
        path = save(root, how)
        if how == 'disk':
            assert c.use_disk_cache and all(f.read_bytes() == data for f, data in files.items())
        assert c.name == ('Coat' if how == 'disk' else 'Skirt') and same(want, frames(obj, 30)), (how, c.name)
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.ops.wm.open_mainfile(filepath=path)
        assert same(want, frames(bpy.data.objects['Sheet'], 30)), how


def slots(root):
    """Two caches in one modifier: each keeps its own, and going on is offered where the bake is that it goes on from."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'slots')
    addon.bake_cloth(obj)
    first = frames(obj)
    stock(obj, 'add')
    mod.point_cache.frame_end = END
    scene.gravity.z = -30
    addon.bake_cloth(obj)
    second = frames(obj)
    assert not same(first, second)
    mod.point_cache.point_caches.active_index = 0
    assert same(first, frames(obj))
    scene.frame_set(8)
    try:
        addon.bake_cloth(obj, from_this_frame=True)
    except addon.Error:
        pass # nothing to go on from is fine
    assert same(first[:8], frames(obj, 8))
    mod.point_cache.point_caches.active_index = 1
    assert same(second, frames(obj))
    # The user turns to another one while it is baked: before its first frames are seen, or after. Esc, or it gets whole.
    step = cloth.Take.step
    cloth.Take.step = lambda *a: time.sleep(.05) or step(*a)
    try:
        for i, (seen, stops) in enumerate(((False, True), (True, True), (False, False), (True, False)), 2):
            stock(obj, 'add')
            mod.point_cache.frame_end = END
            w = Window(obj)
            w.press()
            w.job.told = 0 if seen else math.inf
            w.until(lambda: w.job.reader is None and w.job.take.done > 3 and (w.job.playbacks[0].shows or not seen))
            w.job.told = 0
            mod.point_cache.point_caches.active_index = 1
            w.event()
            esc(w) if stops else w.until(lambda: False)
            assert len(mod.point_cache.point_caches) == i + 1, w.said
            mod.point_cache.point_caches.active_index = 1
            assert mod.point_cache.is_baked and same(second, frames(obj)), (seen, stops, w.said)
            mod.point_cache.point_caches.active_index = i
            n = moving(obj)
            assert mod.point_cache.is_baked and (3 < n < END if stops else n == END), (n, w.said)
    finally:
        cloth.Take.step = step


def stranger(root):
    """After Delete Bake and a bake of Blender's own there is nothing of ours to go on from, and nothing to clear."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'stranger')
    addon.bake_cloth(obj)
    stock(obj, 'free_bake')
    scene.gravity.z = -30
    stock(obj)
    scene.frame_set(6)
    assert not cloth.resumable(obj, mod) and not list(cloth.baked(scene))


def calm(root):
    """While a soft body plays our bake Blender has no springs to build: Edges is off then, which takes a minute off each look at a large one. As soon as
    Blender may compute again it is what the user has set, however the bake went away, and we read that at any time."""
    def hung(edges=True):
        bpy.ops.wm.read_homefile(use_empty=True)
        n = 7
        points = [(x / 10, y / 10, 1) for x in range(n) for y in range(n)]
        lines = [(n * i + j, n * i + j + 1) for i in range(n) for j in range(n - 1)] + [(n * i + j, n * i + j + n) for i in range(n - 1) for j in range(n)]
        obj = soft_net('Net', points, lines, end=END, use_goal=True, goal_default=1, use_edges=edges)
        obj.vertex_groups.new(name='Pin').add(list(range(n)), 1, 'REPLACE')
        obj.modifiers[0].settings.vertex_group_goal = 'Pin'
        bpy.context.scene.frame_end = END
        return obj, obj.modifiers[0]

    def there():
        obj = bpy.data.objects['Net']
        return obj, obj.modifiers[0], (obj.modifiers[0].settings.use_edges, cloth.edges(obj), obj.modifiers[0].point_cache.is_baked)
    plays, own = (False, True, True), (True, True, False)

    obj, mod = hung()
    stock(obj) # what Blender does with it, with springs and without
    blenders = frames(obj)
    stock(obj, 'free_bake')
    mod.settings.use_edges = False
    stock(obj)
    assert not same(blenders, frames(obj))

    for name in 'named', '':
        obj, mod = hung()
        if name:
            save(root, name)
        bpy.ops.ed.undo_push(message='as it was')
        addon.bake_cloth(obj)
        first = frames(obj)
        assert there()[2] == plays, there()
        bpy.ops.ed.undo_push(message='baked')
        obj.location.x += 1 # anything that evaluates it
        bpy.context.view_layer.update()
        obj.location.x -= 1
        assert there()[2] == plays and same(first, frames(obj))
        addon.bake_cloth(obj) # reads what the user has set
        assert there()[2] == plays and again(first, frames(obj))
        stock(obj, 'free_bake')
        bpy.context.scene.frame_set(1)
        assert there()[2] == own and same(blenders, frames(obj)), there()
        bpy.ops.ed.undo_push(message='deleted')
        bpy.ops.ed.undo()
        obj, mod, now = there()
        assert now == plays and same(first, frames(obj)), now
        bpy.ops.ed.undo()
        assert there()[2] == own, there()
        bpy.ops.ed.redo()
        obj, mod, now = there()
        assert now == plays and same(first, frames(obj)), now
        stock(obj, 'free_bake')
        stock(obj) # at once: nothing was evaluated between them
        assert there()[2] == (True, True, True) and same(blenders, frames(obj)), there()

    # What the panel does when it is drawn after Delete Bake: Blender still has all frames.
    obj, mod = hung()
    save(root, 'slots')
    addon.bake_cloth(obj)
    first = frames(obj)
    bpy.context.scene.frame_set(5)
    stock(obj, 'free_bake')
    cloth.respring()
    assert there()[2] == own and not mod.point_cache.is_outdated and cloth.resumable(obj, mod) and bpy.context.scene.frame_current == 5, there()
    assert same(first, frames(obj))
    stock(obj, 'bake_from_cache')
    assert same(first, frames(obj))

    # Another cache of the same modifier. Nobody can tell any more whose frames the last button has baked, so they stay and ours are beside them.
    kept = frames(obj)
    addon.bake_cloth(obj)
    first, mine = frames(obj), mod.point_cache.point_caches.active_index
    assert mine == 1 and bake_name(obj)
    stock(obj, 'add')
    mod.point_cache.frame_end = END
    bpy.context.view_layer.update()
    assert there()[2] == own, there()
    assert same(blenders, frames(obj))
    mod.point_cache.point_caches.active_index = 0
    assert not bake_name(obj) and same(kept, frames(obj))
    mod.point_cache.point_caches.active_index = mine
    bpy.context.view_layer.update()
    assert there()[2] == plays and same(first, frames(obj)), there()

    # Rendered at once after Delete Bake, by a script.
    camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera, bpy.context.scene.render.engine = camera, 'CYCLES'
    bpy.context.scene.cycles.samples, bpy.context.scene.render.resolution_percentage = 1, 2
    stock(obj, 'free_bake')
    bpy.ops.render.render()
    assert there()[2] == own, there()
    addon.bake_cloth(obj)
    first = frames(obj)

    # A copy, the file, and the file after the bake is gone from it.
    new = obj.copy()
    bpy.context.scene.collection.objects.link(new)
    bpy.context.view_layer.update()
    assert cloth.edges(new) and new.modifiers[0].settings.use_edges != new.modifiers[0].point_cache.is_baked
    bpy.data.objects.remove(new)
    save(root, 'kept')
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    obj, mod, now = there()
    assert now == plays and same(first, frames(obj)), now
    stock(obj, 'free_bake')
    bpy.context.scene.frame_set(1)
    assert there()[2] == own and same(blenders, frames(obj)), there()

    # Stopped before there is anything, in the middle, and undone in the middle.
    bpy.ops.ed.undo_push(message='before')
    bpy.ops.ed.undo_push(message='something')
    w = Window(obj)
    w.press()
    esc(w)
    assert there()[2] == own, there()
    w = cut_short(obj, 4)
    assert there()[2] == plays, there()
    step = cloth.Take.step
    cloth.Take.step = lambda *a: time.sleep(.1) or step(*a)
    try:
        stock(obj, 'free_bake')
        w = Window(obj)
        w.press()
        w.until(lambda: w.job.reader is None and w.job.take.done > 2)
        bpy.ops.ed.undo()
    finally:
        cloth.Take.step = step
    assert cloth.job is None and there()[2] == own, there()

    # Who has turned it off keeps that, and it is no net then.
    obj, mod = hung(edges=False)
    save(root, 'off')
    addon.bake_cloth(obj)
    assert there()[2] == (False, False, True) and not same(first, frames(obj)), there()
    stock(obj, 'free_bake')
    bpy.context.scene.frame_set(1)
    assert there()[2] == (False, False, False), there()


def asked(root):
    """A file with nothing of ours pays nothing for us in a frame, so nobody looks there. Ours are found again whichever way they come."""
    bpy.ops.wm.read_homefile(use_empty=True)
    obj = soft_net('Net', *chain(8, .1), end=END, at=(0, 0, 1))
    bpy.context.scene.frame_end = END
    path = save(root, 'asked')
    addon.bake_cloth(obj)
    bpy.ops.wm.save_mainfile()

    def empty():
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.ops.mesh.primitive_cube_add()
        unasked()

    def unasked():
        bpy.context.scene.frame_set(3)
        bpy.context.object.location.x += 1
        bpy.context.view_layer.update()
        assert not cloth.maybe & {'baked', 'edges'}, cloth.maybe

    def opened_():
        bpy.ops.wm.open_mainfile(filepath=path)

    def appended(link=False):
        with bpy.data.libraries.load(path, link=link) as (there, here):
            here.objects = there.objects
        for o in here.objects:
            bpy.context.collection.objects.link(o)

    def linked():
        appended(True)
        bpy.context.scene.frame_set(4)
        bpy.data.objects['Net'].make_local()
        bpy.data.objects['Net'].data.make_local()

    def undone_():
        opened_()
        bpy.ops.ed.undo_push(message='there')
        bpy.data.objects.remove(bpy.data.objects['Net'])
        bpy.ops.mesh.primitive_cube_add()
        bpy.ops.ed.undo_push(message='gone')
        unasked()
        bpy.ops.ed.undo()

    def copied_():
        opened_()
        obj = bpy.data.objects['Net']
        new = obj.copy()
        bpy.context.collection.objects.link(new)
        bpy.data.objects.remove(obj)
        new.name = 'Net'

    def enabled():
        """The file came while the extension was off."""
        panel.unregister()
        opened_()
        panel.register()

    def baked_():
        addon.bake_cloth(soft_net('Net', *chain(8, .1), end=END, at=(0, 0, 1)))

    for way in opened_, appended, linked, undone_, copied_, enabled, baked_:
        empty()
        way()
        obj = bpy.data.objects['Net']
        s = obj.modifiers[0].settings
        assert cloth.edges(obj) and s.use_edges != obj.modifiers[0].point_cache.is_baked or way is copied_, (way.__name__, s.use_edges)
        if obj.modifiers[0].point_cache.is_baked:
            stock(obj, 'free_bake')
        stock(obj) # at once: Blender computes, with the springs that the user wants
        assert s.use_edges, way.__name__
        print('  ', way.__name__)
    empty()
    bpy.context.object.physika_cloth.live = True
    assert cloth.having('live', bpy.context.scene) == [bpy.context.object]


def without_us(root):
    """A file with our bakes in a Blender that doesn't have the extension, as on a render farm: every frame is the same to the bit, on the screen and in a
    render from the command line, in memory and on disk. Saved there and back here, everything is what the user had set."""
    (root / 'nobody').mkdir()
    bare = {k: v for k, v in os.environ.items() if not k.startswith('PHYSIKA')} | dict(BLENDER_USER_RESOURCES=str(root / 'nobody'))

    def run(*args, env=bare):
        got = subprocess.run([bpy.app.binary_path, '-b', *(['--factory-startup'] if env is bare else []), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        assert got.returncode == 0, got.stdout[-3000:]

    look = '''
import bpy, sys, numpy as np
def look(frame):
    if frame is not None:
        bpy.context.scene.frame_set(int(frame), subframe=frame % 1)
    graph, out = bpy.context.evaluated_depsgraph_get(), []
    for name in NAMES:
        e = bpy.data.objects[name].evaluated_get(graph)
        mesh = e.to_mesh()
        x = np.empty(3 * len(mesh.vertices), 'f4')
        mesh.vertices.foreach_get('co', x)
        out += [x, np.array(e.matrix_world, 'f4').ravel()]
        e.to_mesh_clear()
    return np.concatenate(out)
def all_():
    return np.array([look(f) for f in (None, *range(-1, END + 4), 5, 1, END, 3, 4.5, 1, 2)]) # as it was saved, in turn, about, and by the first frame again
'''
    there = '''
assert not hasattr(bpy.types.Object, 'physika_cloth'), 'the extension is here'
np.save(sys.argv[-1], all_())
bpy.context.scene.frame_set(4)
bpy.ops.wm.save_mainfile()
'''
    names = 'Cloth', 'Jelly', 'Held', 'Net', 'Loose'
    head = look.replace('NAMES', repr(names)).replace('END', str(END))
    here = {}
    exec(head, here)
    for on_disk in False, True:
        name = 'disk' if on_disk else 'memory'
        scene, jelly, mod = soft_cube(end=END, n=3, z=.5)
        sheet = grid('Cloth', .9, .5)
        sheet.location.x = 1
        held = soft_block('Held', 3, .3, (-1, 0, 1), END, use_goal=True, goal_default=.6) # it follows its place, which moves
        for f, x in (1, -1), (END, -.6):
            held.location.x = x
            held.keyframe_insert('location', frame=f)
        net = soft_net('Net', *woven(6, .5), end=END, at=(0, 1, .4), mass=.05, bend=.5)
        loose = soft_net('Loose', *chain(8, .06), end=END, at=(1, 1, .3), use_edges=False)
        objs = [bpy.data.objects[k] for k in names]
        for o in objs[1:]:
            assert o.modifiers[0].settings.use_edges == (o != loose)
        bpy.ops.object.light_add(type='SUN')
        bpy.ops.object.camera_add(location=(0, -5, 2), rotation=(1.25, 0, 0))
        scene.camera = bpy.context.object
        scene.render.engine, scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = 'CYCLES', 'CPU', 1, False
        scene.render.resolution_x = scene.render.resolution_y = 96
        path = save(root, name)
        for o in objs:
            cloth.computed(o).point_cache.use_disk_cache = on_disk
        for o in objs:
            if not cloth.computed(o).point_cache.is_baked:
                addon.bake_cloth(o)
        assert not any(o.modifiers[0].settings.use_edges for o in objs[1:])
        scene.frame_set(7)
        bpy.ops.wm.save_mainfile()
        want = here['all_']()
        assert all(apart(want[k], want[k + 1]) > 1e-4 for k in range(4, END)), 'nothing moves'
        files = list((root / f'blendcache_{name}').glob('*.bphys')) if on_disk else []
        assert len(files) >= END * len(objs) if on_disk else not (root / f'blendcache_{name}').exists(), len(files)
        for who, env in ('ours', dict(os.environ)), ('bare', bare):
            run(path, '-o', root / f'{name}-{who}-##', '-F', 'PNG', '-a', env=env)
        ours, others = ([pixels(root / f'{name}-{who}-{f:02}.png') for f in range(1, END + 1)] for who in ('ours', 'bare'))
        assert ours == others and len(set(ours)) == END, f'{name}: rendered otherwise'
        run(path, '--python-exit-code', 1, '--python-expr', head + there, '--', root / f'{name}.npy')
        got = np.load(root / f'{name}.npy')
        d = np.abs(got - want).max(1)
        print(f'   {name}: {len(want)} looks, {1e3 * d.max():.2g} mm apart, the same to the bit: {got.tobytes() == want.tobytes()}')
        assert got.tobytes() == want.tobytes(), d
        bpy.ops.wm.open_mainfile(filepath=path)
        assert here['all_']()[1:].tobytes() == want[1:].tobytes(), 'saved there it plays otherwise'
        for k in names[1:]:
            o = bpy.data.objects[k]
            s = o.modifiers[0].settings
            assert not s.use_edges and cloth.edges(o) == (k != 'Loose') and o.modifiers[0].point_cache.is_baked, k
            stock(o, 'free_bake')
            bpy.context.scene.frame_set(1)
            assert s.use_edges == cloth.edges(o) == (k != 'Loose'), k


def pixels(path):
    """Not the file itself: that has the time in it."""
    image = bpy.data.images.load(str(path))
    x = np.empty(len(image.pixels), 'f4')
    image.pixels.foreach_get(x)
    bpy.data.images.remove(image)
    return x.tobytes()


def undone(root):
    """Undo brings a bake back that another took the place of, and Go On doesn't take the other one's frames."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'undone')
    addon.bake_cloth(obj)
    first = frames(obj)
    bpy.ops.ed.undo_push(message='first')
    mod.settings.bending_stiffness *= 50
    scene.gravity.z = -30
    bpy.ops.ed.undo_push(message='changed')
    addon.bake_cloth(obj)
    bpy.ops.ed.undo_push(message='second')
    bpy.ops.ed.undo()
    bpy.ops.ed.undo()
    scene, obj = bpy.context.scene, bpy.data.objects['Sheet']
    mod = cloth.modifier(obj)
    assert mod.point_cache.is_baked and same(first, frames(obj))
    scene.frame_set(8)
    if cloth.resumable(obj, mod):
        addon.bake_cloth(obj, from_this_frame=True)
    assert same(first[:8], frames(obj, 8))


def copied_cut(root):
    """A copy of a bake that waits for the file's name and carries our Triangulate: that is taken from it in the middle of the look at its modifiers."""
    scene, obj, mod = base.sheet()
    addon.bake_cloth(obj)
    if not cloth.cuts_of(obj):
        obj.modifiers.new(cloth.CUT, 'TRIANGULATE')
    new = obj.copy()
    new.data = obj.data.copy()
    scene.collection.objects.link(new)
    for _ in range(3):
        bpy.context.view_layer.update()
    assert not cloth.computed(new).point_cache.is_baked and waits(obj) == (True, True)


def undone_during(root):
    """Undo in the middle of a bake ends it. Redo brings back what was done."""
    scene, obj, mod = base.sheet(end=40, n=12, ball=False)
    save(root, 'undone_during')
    for k in 'as it was', 'edit':
        bpy.ops.ed.undo_push(message=k)
    w = Window(obj)
    w.press()
    w.until(lambda: w.job.reader is None and w.job.take.done > 6)
    bpy.ops.ed.undo()
    assert cloth.job is None and not cloth.modifier(bpy.data.objects['Sheet']).point_cache.is_baked
    bpy.ops.ed.redo()
    n = moving(bpy.data.objects['Sheet'], 40)
    assert 6 < n < 40 and cloth.resumable(bpy.data.objects['Sheet'], cloth.modifier(bpy.data.objects['Sheet'])), n


def redone(root):
    """Redo in the middle of a bake ends it and brings back the user's own steps, all of them."""
    scene, obj, mod = base.sheet(end=40, n=12, ball=False)
    save(root, 'redone')
    at = lambda: round(bpy.data.objects['Ground'].location.x)
    bpy.ops.object.empty_add()
    bpy.context.object.name = 'Ground'
    for x in 0, 1, 2, 3:
        bpy.data.objects['Ground'].location.x = x
        bpy.ops.ed.undo_push(message=f'at {x}')
    bpy.ops.ed.undo()
    bpy.ops.ed.undo()
    assert at() == 1
    w = Window(bpy.data.objects['Sheet'])
    w.press()
    w.until(lambda: w.job.reader is None and w.job.take.done > 6)
    bpy.ops.ed.redo()
    assert cloth.job is None and at() == 2
    w.event()
    assert w.said[-1][1].startswith('Redo has stopped the bake'), w.said
    bpy.ops.ed.redo()
    assert at() == 3 and no_worker()
    n = moving(bpy.data.objects['Sheet'], 40)
    print('   baked to frame', n) # what a step doesn't change Blender leaves as it is
    assert 6 < n < 40


def undone_live(root):
    """Undo without a bake ends live cloth, whose objects are others afterwards."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'undone_live')
    obj.physika_cloth.live = True
    for k in 'as it was', 'edit':
        bpy.ops.ed.undo_push(message=k)
    for step in bpy.ops.ed.undo, bpy.ops.ed.redo:
        scene = bpy.context.scene
        played(scene, 1, 6)
        assert cloth.lives and left_over()
        panel._play(scene) # in the middle of it
        step()
        assert not cloth.lives and not left_over() and not cloth.playing and not bpy.data.collections.get('.Physika'), (cloth.lives, left_over())
    played(bpy.context.scene, 1, END)
    assert moving(bpy.data.objects['Sheet']) == END


def render_while_read(root):
    """A render that starts while the scene is still being read doesn't wait for frames: none would come."""
    scene, obj, mod = base.sheet(end=60, ball=False)
    save(root, 'render_while_read')
    w = Window(obj)
    w.press()
    while w.job.next < 20:
        w.job.look(1e-4)
    assert w.job.reader and w.job.take
    scene.frame_set(50) # one that isn't read yet
    at_once(w, lambda: panel._pictured(scene))
    w.until(lambda: False)
    assert moving(obj, 60) == 60 and mod.point_cache.is_baked


def at_once(w, what):
    """This doesn't wait for a frame of the bake. If it does, not for ever."""
    late = threading.Timer(5, lambda: setattr(w.job, 'asked', None))
    late.start()
    try:
        t = time.monotonic()
        what()
        assert time.monotonic() - t < 2, 'it waited'
    finally:
        late.cancel()


def no_film(root):
    """A render that can't begin its film says that it begins, and nothing after that. The timeline doesn't take what comes then for its pictures."""
    scene, obj, mod = base.sheet(end=60, n=12, ball=False)
    scene.camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    scene.collection.objects.link(scene.camera)
    save(root, 'no_film')
    r, begun = scene.render, []

    def begins(*_):
        begun.append(1)

    def film():
        if hasattr(r.image_settings, 'media_type'):
            r.image_settings.media_type = 'VIDEO'
        r.image_settings.file_format, r.ffmpeg.format, r.ffmpeg.codec = 'FFMPEG', 'MPEG4', 'H264'
        r.engine, r.resolution_x, r.resolution_y, r.filepath = 'CYCLES', 17, 17, str(root / 'film') # sides that this codec refuses
        begun.clear()
        bpy.app.handlers.render_init.append(begins)
        try:
            bpy.ops.render.render(animation=True)
        except RuntimeError as exc:
            assert 'not divisible' in str(exc), exc
        finally:
            bpy.app.handlers.render_init.remove(begins)
        assert begun and not list(root.glob('film*')), 'it made one'
    film()
    w, given, gate = Window(obj), cloth.Take.given, cloth.cloth_fields.gate

    def slow(take, frame):
        """Nothing beyond frame 12."""
        turn = gate.cloth_gate_turn()
        while frame > 12 and take.wanted():
            gate.cloth_gate_rest(turn, .1)
            turn = gate.cloth_gate_turn()
        return given(take, frame)
    cloth.Take.given = slow
    try:
        w.press()
        w.until(lambda: w.job.reader is None and w.job.playbacks[0].shows)
        at_once(w, lambda: scene.frame_set(50))
        esc(w)
    finally:
        cloth.Take.given = given
    # What Blender bakes after a Delete Bake is Blender's.
    stock(obj, 'free_bake')
    scene.frame_set(1)
    scene.frame_set(2)
    stock(obj)
    assert mod.point_cache.is_baked and not bake_name(obj)
    # Compute while Playing.
    stock(obj, 'free_bake')
    obj.physika_cloth.live = True
    film()
    played(scene, 1, 8)
    assert cloth.lives and cloth.lives[0].take and cloth.lives[0].take.done == 8


def early(root):
    """An error ends the reading, too, and doesn't wait for the last frame of the timeline."""
    scene, obj, mod = base.sheet(end=200, ball=False)
    save(root, 'early')
    step, frame, read = cloth.Take.step, cloth.Read.frame, []

    def fails(*_):
        raise RuntimeError('the graphics card is gone')

    def slowly(self, f):
        """As with a heavy scene: the solver is done with a frame before the next is read."""
        read.append(f)
        end = time.monotonic() + 10
        while cloth.job.working and cloth.job.take.done < f - 1 and time.monotonic() < end:
            cloth.cloth_fields.serve(.01)
        return frame(self, f)
    cloth.Take.step, cloth.Read.frame = fails, slowly
    try:
        addon.bake_cloth(obj)
    except addon.Error as exc:
        assert str(exc).startswith('Frame 2: '), exc
    else:
        raise AssertionError('it said nothing')
    finally:
        cloth.Take.step, cloth.Read.frame = step, frame
    assert max(read) < 6, f'{max(read)} frames were read'
    assert cloth.job is None and no_worker() and scene.frame_current == 1


def cleared(root):
    """v.clear(obj) takes away the bake of just this object, of whatever kind, and says so. v.clear() takes none of these."""
    def one(obj, kind):
        bpy.ops.object.select_all(action='DESELECT')
        assert addon.clear() == dict(ok=True, cleared=[])
        got = addon.clear(obj)
        assert got['ok'] and [(o['kind'], o['object']) for o in got['cleared']] == [(kind, obj.name)], got
        assert addon.clear(obj) == dict(ok=True, cleared=[])
    _, obj, mod = base.sheet(ball=False)
    save(root, 'cleared')
    addon.bake_cloth(obj)
    one(obj, 'cloth')
    assert not mod.point_cache.is_baked
    _, obj, mod = soft_cube(end=END, floor=False)
    save(root, 'cleared_soft')
    addon.bake_cloth(obj)
    one(obj, 'soft_body')
    assert not mod.point_cache.is_baked
    _, obj, system = hair(root, 'cleared_hair', END)
    addon.bake_hair(obj)
    one(obj, 'hair')
    assert system.point_cache.frame_end == END and not system.point_cache.is_baked
    _, obj = groom(root, 'cleared_curves', END)
    addon.bake_hair(obj)
    one(obj, 'hair')
    assert curves.modifier(obj) is None


def rests(root):
    """At the first frame Blender isn't told of new ones. They are there when the timeline moves, and a render waits for its own."""
    scene, obj, mod = base.sheet(end=60, n=12, ball=False)
    scene.camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    scene.collection.objects.link(scene.camera)
    scene.render.engine, scene.render.resolution_x, scene.render.resolution_y, scene.cycles.samples = 'CYCLES', 8, 8, 1
    save(root, 'rests')
    addon.bake_cloth(obj)
    whole = frames(obj, 60)
    cloth.free(obj)
    w = Window(obj)
    given, gate = cloth.Take.given, cloth.cloth_fields.gate

    def asked(take, frame):
        """Beyond frame 4 only when Blender has some, or it might have all that are looked at, and beyond 12 only as far as a render asks for,
        or a fast card would have the next ones, too, and the bake would be over first where Blender is slow."""
        turn = gate.cloth_gate_turn()
        while frame > max(w.job.asked or 0, 12 if w.job.playbacks[0].shows else 4) and take.wanted():
            gate.cloth_gate_rest(turn, .1)
            turn = gate.cloth_gate_turn()
        return given(take, frame)
    cloth.Take.given = asked
    try:
        w.press()
        w.until(lambda: w.job.reader is None and w.job.playbacks[0].shows)
        w.job.told = math.inf # Blender hears of no more by itself
        w.until(lambda: w.job.take.done == 12)
        n = 12
        assert w.job.playbacks[0].shows <= 4
        assert apart(whole[n - 1], shown(obj, n)) == 0 == apart(whole[2], shown(obj, 3))
        scene.frame_set(n + 10)
        assert w.job.take.done < n + 10
        bpy.ops.render.render()
        assert w.job.playbacks[0].shows >= n + 10 and apart(whole[n + 9], shown(obj, n + 10)) == 0
        scene.render.use_motion_blur = True # the picture looks at the frame behind it, too
        scene.frame_set(n + 14)
        assert w.job.take.done < n + 14
        bpy.ops.render.render()
        assert w.job.playbacks[0].shows >= n + 15
        w.rendered = time.perf_counter() # the Esc that ends a render comes here, too
        assert w.event('ESC', 'PRESS') == 'PASS_THROUGH' and not w.job.stopping
        w.rendered = 0.
        scene.frame_set(1)
        esc(w)
    finally:
        cloth.Take.given = given
    n = w.job.take.done
    assert n < 60 and cloth.resumable(obj, mod)[0] == n # though nobody has moved the timeline


def closed(root):
    """Recover Last Session after Blender was closed in the middle: the cache is the user's own, not one that plays files that are gone."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'closed')
    addon.bake_cloth(obj)
    whole = frames(obj)
    stock(obj, 'add')
    c = mod.point_cache
    c.use_external, c.filepath, c.name = True, str(root / 'physika-cloth-gone' / '0') + os.sep, 'physika'
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'closed.blend'))
    bpy.ops.wm.open_mainfile(filepath=str(root / 'closed.blend'))
    obj = bpy.data.objects['Sheet']
    c = cloth.modifier(obj).point_cache
    assert len(c.point_caches) == 1 and c.is_baked and not c.use_external and same(whole, frames(obj)), (len(c.point_caches), c.info)


def external(root):
    """The user's own files, shown as an external cache, stay where they are."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'external')
    mod.point_cache.use_disk_cache = True
    mod.point_cache.name = 'Mine'
    stock(obj)
    mine = root / 'mine'
    (root / 'blendcache_external').rename(mine)
    c = mod.point_cache
    c.use_disk_cache = False
    c.use_external, c.filepath, c.index = True, str(mine) + os.sep, 0
    want, files = frames(obj), {p.name: p.read_bytes() for p in mine.iterdir()}
    assert moving(obj) == END
    mod.settings.mass *= 2
    addon.bake_cloth(obj)
    assert {p.name: p.read_bytes() for p in mine.iterdir()} == files, len(list(mine.iterdir()))
    assert mod.point_cache.is_baked and not same(want, frames(obj))
    assert any(k.use_external and k.filepath == str(mine) + os.sep for k in mod.point_cache.point_caches), 'the way to them is gone'


def disk(root):
    """The same for a bake of Blender's own on disk, if ours is stopped. Our copies of an object have its cache's name."""
    scene, obj, mod = base.sheet(ball=False, n=12, end=40)
    save(root, 'disk')
    mod.point_cache.use_disk_cache, mod.point_cache.name = True, 'Mine'
    stock(obj)
    folder = root / 'blendcache_disk'
    files = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert len(files) >= 40
    mod.settings.mass *= 2
    scene.frame_set(1)
    w = Window(obj)
    w.press()
    w.until(lambda: w.job.take and w.job.take.done > 3)
    esc(w)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == files, len(list(folder.iterdir()))
    assert mod.point_cache.is_baked and moving(obj, 40) == 40


def halfway(root):
    """Esc, an error or an object that is gone: a whole bake stays until another is whole."""
    scene, obj, mod = base.sheet(end=40, n=12, ball=False)
    save(root, 'halfway')
    addon.bake_cloth(obj)
    whole = frames(obj, 40)
    scene.gravity.z = -30
    w = Window(obj)
    # Esc in the middle of the next one, that had shown frames already. A card would be done before.
    step = cloth.Take.step
    cloth.Take.step = lambda *a: time.sleep(.1) or step(*a)
    try:
        scene.frame_set(2)
        w.press()
        w.until(lambda: w.job.take and w.job.take.done > 6 and (w.job.playbacks[0].shows or 0) > 3)
        esc(w)
    finally:
        cloth.Take.step = step
    assert w.said[-1][1].startswith('Stopped.'), w.said
    assert same(whole, frames(obj, 40)) and len(mod.point_cache.point_caches) == 1 and mod.point_cache.is_baked, (moving(obj, 40), w.said)
    # Esc while it still takes over the frames that it goes on from.
    scene.frame_set(30)
    w.press(True)
    w.event()
    esc(w)
    assert same(whole, frames(obj, 40)), moving(obj, 40)
    # A Go On that fails before its first frame. After both, going on without a change is as if nothing had been.
    scene.frame_set(30)
    broken(w, 31, True)
    assert same(whole, frames(obj, 40)) and w.said[-1][0] == 'ERROR', (moving(obj, 40), w.said)
    scene.gravity.z = -9.81
    scene.frame_set(30)
    addon.bake_cloth(obj, from_this_frame=True)
    assert again(whole, frames(obj, 40))
    whole = frames(obj, 40)
    scene.gravity.z = -30
    # The computer has no thread left.
    was, cloth.threading.Thread.start = cloth.threading.Thread.start, no_thread
    try:
        addon.bake_cloth(obj)
        raise AssertionError('it had a thread')
    except addon.Error:
        pass
    finally:
        cloth.threading.Thread.start = was
    assert cloth.job is None and same(whole, frames(obj, 40))
    # The disk is full.
    broken(w, 9)
    assert same(whole, frames(obj, 40)) and w.said[-1][0] == 'ERROR', (moving(obj, 40), w.said)
    # Where there was nothing the frames so far stay, and so they do after more of them.
    cloth.free(obj)
    broken(w, 9)
    assert 2 <= moving(obj, 40) <= 8 and mod.point_cache.is_baked, moving(obj, 40)
    # And with a whole one behind it the new one is there.
    addon.bake_cloth(obj)
    new = frames(obj, 40)
    assert moving(obj, 40) == 40 and not same(new, whole)


def esc(w):
    now = w.event('ESC', 'PRESS')
    if now in ('RUNNING_MODAL', 'PASS_THROUGH'): # it may take until the step is done
        w.until(lambda: False)
    assert cloth.job is None and not w.timers and no_worker(), w.said


def no_thread(self):
    raise RuntimeError("can't start new thread")


def broken(w, at, here=False):
    """A bake for which the disk is full from this frame on."""
    was = cloth.Take.file

    def file(self, sheet, frame):
        if frame == at and threading.current_thread() is self.thread:
            raise OSError(28, 'No space left on device')
        return was(self, sheet, frame)
    cloth.Take.file = file
    try:
        w.press(here)
        w.until(lambda: False)
    finally:
        cloth.Take.file = was
    assert cloth.job is None and no_worker()


def together(root):
    """All that is baked together ends at the same frame, whatever happens to one of the files."""
    scene, low, top = pair(end=30)
    save(root, 'together')
    was = cloth.Take.file

    def file(self, sheet, frame):
        if frame == 9 and sheet == 1 and threading.current_thread() is self.thread:
            raise OSError(28, 'No space left on device')
        return was(self, sheet, frame)
    cloth.Take.file = file
    try:
        addon.bake_cloth(low)
    except (addon.Error, RuntimeError, OSError):
        pass
    finally:
        cloth.Take.file = was
    assert moving(low, 30) == moving(top, 30) == 8, (moving(low, 30), moving(top, 30))


def slow(half):
    """A disk that takes its time. `half` is set as soon as one of several files of a frame is there."""
    was = os.replace

    def replace(a, b):
        was(a, b)
        if Path(b).parent.name == '0' and threading.current_thread() is not threading.main_thread():
            half.set()
            time.sleep(.5)
    return was, replace


def saved(root):
    """Save in the middle of a joint bake: the file has all of them up to one frame, and a whole bake that is being replaced as it was."""
    scene, low, top = pair(end=30, n=5)
    save(root, 'saved')
    w = Window(low)
    half, late = threading.Event(), {}
    was, os.replace = slow(half)
    try:
        w.press()
        w.until(lambda: w.job.reader is None and w.job.take.done > 5)
        for i in range(4):
            half.clear()
            end = time.time() + 20
            while not half.is_set() and time.time() < end:
                cloth.cloth_fields.serve(.01)
            bpy.ops.wm.save_as_mainfile(filepath=str(root / f'part{i}.blend'), copy=True)
            w.event()
        # Twice without a turn of the window in between, as with frames that Blender hasn't shown yet.
        for name in 'late0', 'late1':
            n = w.job.take.done
            while w.job.take.done < n + 2:
                cloth.cloth_fields.serve(.05)
            late[name] = w.job.take.done
            bpy.ops.wm.save_as_mainfile(filepath=str(root / f'{name}.blend'), copy=True)
    finally:
        os.replace = was
    w.until(lambda: False)
    assert moving(low, 30) == moving(top, 30) == 30, w.said
    whole = frames(low, 30)
    # Again, over the whole one.
    scene.gravity.z = -20
    w.press()
    w.until(lambda: w.job.reader is None and w.job.take.done > 8 and w.job.playbacks[0].shows)
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'over.blend'), copy=True)
    w.until(lambda: False)
    assert not same(whole, frames(low, 30))
    for name in 'part0', 'part1', 'part2', 'part3', *late, 'over':
        bpy.ops.wm.open_mainfile(filepath=str(root / f'{name}.blend'))
        a, b = (bpy.data.objects[k] for k in ('Low', 'Top'))
        n = moving(a, 30), moving(b, 30)
        assert n[0] == n[1] > 1 and not any(cloth.modifier(o).point_cache.use_external for o in (a, b)) and n[0] >= late.get(name, 0), (name, n, late)
    assert same(whole, frames(a, 30)) and len(cloth.modifier(a).point_cache.point_caches) == 1, n


def unseen(root):
    """While the scene is read the user sees what they have made and nothing of ours, and the object stays selected."""
    def looked():
        layer = bpy.context.view_layer
        return ([o.name for o in layer.objects], [o.name for o in layer.objects if o.visible_get()], [o.name for o in layer.objects if o.select_get()],
                layer.objects.active, [k.name for k in bpy.data.scenes[0].collection.children_recursive], sum(i.object.type == 'MESH' for i in bpy.context.evaluated_depsgraph_get().object_instances))
    def left():
        return [k.name for k in bpy.data.collections if k.name.startswith('.')], [k for k in bpy.context.scene.keys() if k.startswith('physika')]

    def groomed():
        obj = hair(root)[1]
        return strands.Job(bpy.context, obj, strands.systems(obj)[0][0])

    def curled():
        return curves.CurvesJob(bpy.context, groom(root)[1])

    def cloths():
        scene, low, top = pair(n=5)
        for obj in low, top:
            obj.select_set(True)
        low.modifiers.new('Subdivision', 'SUBSURF')
        low.physika_cloth.finer = 1
        return cloth.Job(bpy.context, low)
    for start in cloths, groomed, curled:
        was = []
        init = cloth.Read.aside
        cloth.Read.aside = lambda self: was.append(looked()) or init(self)
        try:
            job = start()
        finally:
            cloth.Read.aside = init
        for _ in range(3):
            job.look(1e-3)
        assert job.reader and job.reader.copies and looked() == was[0], (start.__name__, was[0], looked())
        job.look()
        job.take.wait()
        assert looked()[:5] == was[0][:5] and left() == ([], []), (start.__name__, looked(), left())
        job.finish()
        assert looked()[2:4] == was[0][2:4] and left() == ([], []), (start.__name__, looked(), left())
    # A bake of Blender's own is still there after Esc. Frames that aren't baked it computes anew.
    scene, obj, mod = base.sheet()
    stock(obj)
    want = frames(obj)
    assert moving(obj) == END
    w = Window(obj)
    w.press()
    w.job.look(1e-3)
    esc(w)
    assert mod.point_cache.is_baked and same(want, frames(obj))
    stock(obj, 'free_bake')
    # While it plays.
    save(root, 'unseen')
    obj.physika_cloth.live, was = True, looked()
    scene.frame_set(1)
    panel._play(scene)
    for f in range(2, 6):
        scene.frame_set(f)
        assert cloth.lives[0].reader.copies and looked() == was, looked()
    panel._rest(scene)
    assert left() == ([], [])


def marks(c):
    """The blue marks that the timeline draws, from the frames of the cache and the list for them, as they lie in Blender's PointCache."""
    number = lambda at: ctypes.c_int.from_address(c.as_pointer() + at).value
    some, first, last, count = ctypes.c_void_p.from_address(c.as_pointer() + 1344).value, number(28), number(32), number(1352)
    assert (first, last) == (c.frame_start, c.frame_end), 'Blender has another PointCache now'
    assert not some or count == last - first + 1, f'{count} marks for the frames {first} to {last}'
    return [first + i for i, k in enumerate(ctypes.string_at(some, count)) if k] if some else []


def marked(root):
    """The timeline marks the frames that are computed and no others, while it plays and while a bake goes on."""
    scene, obj, mod = base.sheet(end=24, ball=False)
    save(root, 'marked')
    c, until = mod.point_cache, lambda n: list(range(1, n + 1))
    obj.physika_cloth.live = True
    for some in range(1, 9), range(8, 13):
        scene.frame_set(some[0])
        panel._play(scene)
        for f in some[1:]:
            scene.frame_set(f)
            assert marks(c) == until(f), (f, marks(c))
        panel._rest(scene)
        assert marks(c) == until(f), (f, marks(c))
    obj.physika_cloth.live = False
    w = Window(obj)
    w.press()
    seen = []
    def right():
        if (n := w.job.playbacks[0].shows) and w.job.reader is None and n > 0:
            seen.append(n)
            assert marks(c) == until(n), (n, marks(c))
    w.until(right)
    print('  ', sorted(set(seen)), len(marks(c)))
    assert seen and marks(c) == until(24)


def reading(root):
    """Save while the scene is still being read: the file has the scene as the user made it."""
    scene, low, top = pair(end=20, n=5)
    low.modifiers.new('Subdivision', 'SUBSURF')
    path = save(root, 'reading')
    scene.frame_set(4)
    count = len(bpy.data.objects)
    addon.bake_cloth(low)
    want = frames(low, 20)
    for obj in low, top:
        cloth.free(obj)
    scene.frame_set(4)
    job = cloth.Job(bpy.context, low)
    for _ in range(3):
        job.look(1e-3)
    assert job.reader and len(bpy.data.objects) > count
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'read.blend'), copy=True)
    job.look()
    job.take.wait()
    job.finish()
    assert again(want, frames(low, 20)) and scene.frame_current == 20
    bpy.ops.wm.open_mainfile(filepath=str(root / 'read.blend'))
    assert sorted(o.name for o in bpy.data.objects) == ['Low', 'Top'], [o.name for o in bpy.data.objects]
    assert not any(o.hide_viewport for o in bpy.data.objects) and bpy.context.scene.frame_current == 4
    assert all(m.show_viewport for o in bpy.data.objects for m in o.modifiers)
    assert not bpy.data.collections.get('.Physika') and cloth.ASIDE not in bpy.context.scene


def emitters_together(root):
    """Two emitters and a new collection before each frame: Blender's particle systems remake its list of objects both at once and free it twice, see dynamics.go_to().

    In a Blender of its own, as that crashes without the mend: 12 of 12 times in 4.5.18 with plain frame_set."""
    code = f"""
import bpy
from importlib import import_module
go_to = import_module({addon.__name__!r} + '.dynamics').go_to
bpy.ops.wm.read_homefile(use_empty=True)
scene = bpy.context.scene
for i in range(2):
    bpy.ops.mesh.primitive_plane_add(location=(3 * i, 0, 0))
    o = bpy.context.object
    o.modifiers.new('It', 'PARTICLE_SYSTEM')
    o.particle_systems[0].settings.count = 9
for k in range(1000):
    bpy.data.collections.new('x')
    go_to(scene, k % 9 + 1)
print('all of them')
"""
    ran = subprocess.run([bpy.app.binary_path, '-b', '-t', '8', '--python-exit-code', '1', '--python-expr', code], capture_output=True, text=True, errors='replace')
    assert ran.returncode == 0 and 'all of them' in ran.stdout, (ran.returncode, ran.stdout[-300:], ran.stderr[-600:])


def object_switch(root):
    heights = []
    for at in (1, 4):
        scene, obj, mod = base.sheet(end=12, n=4, z=.35, ball=False)
        bpy.ops.mesh.primitive_plane_add(size=4)
        bpy.context.object.modifiers.new('Floor', 'COLLISION')
        for frame, value in ((1, False), (3, True)):
            mod.collision_settings.use_collision = value
            mod.collision_settings.keyframe_insert('use_collision', frame=frame)
        scene.frame_set(at)
        addon.bake_cloth(obj)
        heights.append(shown(obj, 12)[:, 2].min())
    assert min(heights) > -.001 and abs(heights[0] - heights[1]) < 1e-6, heights


def late_body(root):
    for particles in False, True:
        scene, obj, mod = base.sheet(n=3, ball=False)
        mod.point_cache.frame_start = 8
        bpy.ops.mesh.primitive_cube_add(size=.2, location=(2, 0, 2))
        body = bpy.context.object
        body.modifiers.new('Collision', 'COLLISION')
        bpy.ops.rigidbody.object_add()
        body.rigid_body.mesh_source = 'BASE'
        scene.rigidbody_world.point_cache.frame_end = END
        if particles:
            height = addon.particles.world(bpy.context, body, 8).translation.z
        else:
            reader = cloth.Read(bpy.context, [obj])
            try:
                height = reader.frame(8)[1]['body'][:, 2].mean() + reader.place[2]
            finally:
                reader.close()
        for f in range(1, 9):
            scene.frame_set(f)
        expected = body.matrix_world.translation.z
        assert expected < 1.8 and abs(height - expected) < 1e-5, (particles, height, expected)

    # Particle keys are in cache time. Frame 5 can land at timeline
    # 7.5 or 2.5, neither visited by stepping whole timeline frames.
    for scale in 150, 50:
        scene, obj, mod = base.sheet(n=3, ball=False)
        scene.render.frame_map_old, scene.render.frame_map_new = 100, scale
        bpy.ops.mesh.primitive_cube_add(size=.2, location=(2, 0, 2))
        body = bpy.context.object
        bpy.ops.rigidbody.object_add()
        scene.rigidbody_world.point_cache.frame_start = 4
        addon.particles.world(bpy.context, body, 8.5)
        height = addon.particles.world(bpy.context, body, 9).translation.z
        for f in range(4, 10):
            at = f * scale / 100
            scene.frame_set(int(at), subframe=at % 1)
        expected = body.matrix_world.translation.z
        assert expected < 2 and abs(height - expected) < 1e-5, (scale, height, expected)


    # A foreground emitter can inherit the motion of a background rigid body.
    # The foreground scene has no rigid world of its own.
    bpy.ops.wm.read_homefile(use_empty=True)
    background = bpy.context.scene
    bpy.ops.mesh.primitive_cube_add(size=.2, location=(2, 0, 2))
    body = bpy.context.object
    bpy.ops.rigidbody.object_add()
    background.rigidbody_world.point_cache.frame_end = END
    scene = bpy.data.scenes.new('Foreground')
    bpy.context.window.scene = scene
    scene.background_set = background
    bpy.ops.mesh.primitive_plane_add(size=.1)
    emitter = bpy.context.object
    emitter.parent = body
    ps = emitter.modifiers.new('Drops', 'PARTICLE_SYSTEM').particle_system
    ps.settings.frame_start = ps.settings.frame_end = 8
    height = addon.particles.world(bpy.context, emitter, 8).translation.z
    for f in range(1, 9):
        scene.frame_set(f)
    expected = emitter.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation.z
    assert expected < 2 and abs(height - expected) < 1e-5, (height, expected)


def linked_rigid_filter(root):
    for bodies in (True, False):
        bpy.ops.wm.read_homefile(use_empty=True)
        background = bpy.context.scene
        background.name = 'Linked Background'
        bpy.ops.mesh.primitive_cube_add(size=.2, location=(2, 0, 2))
        box = bpy.context.object
        box.modifiers.new('Collision', 'COLLISION')
        bpy.ops.rigidbody.object_add()
        if not bodies: # as a deleted setup leaves it
            background.rigidbody_world.collection.objects.unlink(box)
        fields = bpy.data.collections.new('Filtered Fields')
        background.collection.children.link(fields)
        background.rigidbody_world.effector_weights.collection = fields
        library = root / f'background-{bodies}.blend'
        bpy.data.libraries.write(str(library), {background})

        scene, obj, mod = base.sheet(end=4, n=3, ball=False)
        with bpy.data.libraries.load(str(library), link=True) as (_, loaded):
            loaded.scenes = ['Linked Background']
        scene.background_set = loaded.scenes[0]
        weights = scene.background_set.rigidbody_world.effector_weights
        assert weights.is_property_readonly('collection') and weights.collection.name == 'Filtered Fields'
        save(root, f'foreground-{bodies}')
        scene.frame_set(2)
        before = set(bpy.data.metaballs), set(bpy.data.collections), set(bpy.data.objects)
        try:
            addon.bake_cloth(obj)
        except RuntimeError as exc:
            assert bodies and 'Cannot protect the rigid bodies' in str(exc) and 'Linked Background' in str(exc), exc
        else:
            assert not bodies, 'A linked rigid world with a read-only field filter must stop the bake.'
        assert scene.frame_current == 2, scene.frame_current
        assert mod.point_cache.is_baked == (not bodies) and weights.collection.name == 'Filtered Fields'
        if bodies:
            assert before == (set(bpy.data.metaballs), set(bpy.data.collections), set(bpy.data.objects))


def active_hair(root):
    scene, obj, first = hair(root, frames_=4)
    second = obj.modifiers.new('Other', 'PARTICLE_SYSTEM').particle_system
    second.settings.type, second.settings.count = 'HAIR', 10
    second.use_hair_dynamics = True
    second.point_cache.frame_end = 4
    obj.particle_systems.active_index = 1
    addon.bake_hair(obj)
    assert second.point_cache.is_baked and not first.point_cache.is_baked


def cache_units(root):
    class Points(np.ndarray):
        converted = 0

        def __truediv__(self, scale):
            Points.converted += self.size
            return np.asarray(self) / scale

    x = np.arange(48, dtype=float).reshape(-1, 3).view(Points)
    for count in 1, 4, 16:
        take = object.__new__(cloth.Take)
        take.metres, take.place = .01, np.array([1., 2., 3.])
        take.cuts, take.rows = range(0, 17, 16 // count), [(2, 0x16)] * count
        take.file = lambda i, f: i
        Points.converted = 0
        for i, data in take.files(1, x, x, x):
            a = np.asarray(x)[take.cuts[i]:take.cuts[i+1]] / take.metres
            assert data[20:] == b''.join(bytes(1) + q.astype('<f4').tobytes() for q in (a + take.place, a, a + take.place))
        assert Points.converted == 3 * x.size, (count, Points.converted)


def one_body(root):
    """What we copy of a rigid body to read from is no second one in Blender's world: they would throw each other apart. The copy is where the body is, and in no file that is saved meanwhile."""
    def world_with(kind, what):
        """A box falls on a floor, both with a modifier behind Collision, so that we read copies that end before it. Source is Base, or Blender itself may go wrong."""
        if what == 'sheet':
            scene, o, _ = base.sheet(end=END, ball=False)
        elif what == 'soft':
            scene, o, _ = soft_cube(end=END, floor=False)
        else:
            scene, o, _ = hair(root, 'one', END)

        def body(name, at, size, active, turn=(0, 0, 0), behind=True):
            bpy.ops.mesh.primitive_cube_add(size=size, location=at, rotation=turn)
            b = bpy.context.object
            b.name = name
            b.modifiers.new('Collision', 'COLLISION')
            if behind:
                b.modifiers.new('Bevel', 'BEVEL').width = .01
            bpy.ops.rigidbody.object_add(type='ACTIVE' if active else 'PASSIVE')
            b.rigid_body.mesh_source = 'BASE'
            return b
        box = body('Box', (2, 0, .45), .2, True, (.3, .2, 0))
        ground = body('Ground', (2, 0, -.3), 1, False)
        world = scene.rigidbody_world
        world.point_cache.frame_end = END
        if kind == 'scaled':
            box.scale = 1, 1.5, .7
        elif kind == 'parent':
            bpy.ops.object.empty_add(location=(.3, 0, .1), rotation=(0, .2, .4))
            box.parent = bpy.context.object
            box.parent.scale = 1.2, 1.2, 1.2
        elif kind == 'compound':
            for i in 0, 1:
                part = body(f'Part{i}', (2 + .2 * i, 0, .8), .2, True)
                part.parent, part.matrix_parent_inverse = box, box.matrix_world.inverted()
            box.rigid_body.collision_shape = 'COMPOUND'
        elif kind == 'driven': # by keyframes, and the box lies on it
            ground.rigid_body.kinematic = True
            for f, z in (1, -.3), (END, 0):
                ground.location.z = z
                ground.keyframe_insert('location', frame=f)
        elif kind == 'joined':
            # Free the joint before either body when Blender clears the scene.
            ground.name = 'Anchor'
            bpy.context.view_layer.objects.active = ground
            bpy.ops.rigidbody.constraint_add(type='FIXED') # of a mesh that is a body, too
            ground.rigid_body_constraint.object1, ground.rigid_body_constraint.object2 = box, body('Other', (2.5, 0, .6), .2, True)
        elif kind == 'scenes':
            other = bpy.data.scenes.new('Other')
            bpy.context.window.scene = other
            bpy.ops.rigidbody.world_add()
            other.rigidbody_world.collection = world.collection
            bpy.context.window.scene = scene
        elif kind == 'skin': # hair on a body reads a copy of it always
            o.animation_data_clear()
            o.location = 0, 0, 1
            bpy.context.view_layer.objects.active = o
            bpy.ops.rigidbody.object_add(type='ACTIVE')
            o.rigid_body.mesh_source = 'BASE'
        elif kind == 'baked':
            with bpy.context.temp_override(point_cache=world.point_cache):
                bpy.ops.ptcache.bake(bake=True)
        scene.frame_set(1)
        return scene, o

    members = lambda: [[k.name for g in (s.rigidbody_world.collection, s.rigidbody_world.constraints) if g for k in g.all_objects] for s in bpy.data.scenes if s.rigidbody_world]
    points = cloth.Read.points
    for kind, what in (*(('plain', k) for k in ('sheet', 'soft', 'hair')), *((k, 'sheet') for k in ('scaled', 'parent', 'compound', 'driven', 'joined', 'scenes', 'baked')), ('skin', 'hair')):
        scene, o = world_with(kind, what)
        path, name, was, all_were = save(root, f'one_{kind}_{what}'), o.name, members(), len(bpy.data.objects)
        if kind == 'scenes':
            quit_after(path, 'Shared rigid bodies: Blender quit after baking', f"""
import bpy
from physika import _addon as addon
obj = bpy.data.objects[{name!r}]
addon.bake_cloth(obj)
assert addon.sheets.modifier(obj).point_cache.is_baked
""")
        names = {k.name for k in scene.rigidbody_world.collection.all_objects}
        place = lambda graph: {k: np.array(bpy.data.objects[k].evaluated_get(graph).matrix_world) for k in names}
        want, got, off, inside = {}, {}, {k: {} for k in names}, []
        for f in range(1, END + 1): # Blender alone
            scene.frame_set(f)
            want[f] = place(bpy.context.evaluated_depsgraph_get())
        bpy.ops.wm.open_mainfile(filepath=path)

        def seen(self, obj, graph, *args, **named):
            now = got[self.scene.frame_current] = place(graph)
            of = next((k for k in names if obj.name.startswith(k + '.')), None)
            if of:
                off[of][self.scene.frame_current] = float(abs(np.array(obj.evaluated_get(graph).matrix_world) - now[of]).max())
            inside.append(members())
            return points(self, obj, graph, *args, **named)
        cloth.Read.points = seen
        try:
            (addon.bake_hair if what == 'hair' else addon.bake_cloth)(bpy.data.objects[name])
        finally:
            cloth.Read.points = points
        far = max(float(abs(got[f][k] - want[f][k]).max()) for f in want for k in names)
        print('  ', kind, what, 'bodies off by', far, 'copies off by', {k: max(v.values(), default=None) for k, v in off.items()})
        assert all(sorted(v) == list(range(1, END + 1)) and not any(v.values()) for v in off.values()), (kind, what, off) # one of each body, at each frame
        assert far == 0 and all(k == was for k in (*inside, members())) and len(bpy.data.objects) == all_were, (kind, what)
        assert max(float(abs(want[1][k] - want[END][k]).max()) for k in names) > .1
        # And saved in the middle of reading.
        job = (strands.Job(bpy.context, bpy.data.objects[name], bpy.data.objects[name].modifiers[0]) if what == 'hair' else cloth.Job(bpy.context, bpy.data.objects[name]))
        while job.next < job.first + 2:
            job.look(1e-5)
        bpy.ops.wm.save_as_mainfile(filepath=str(root / 'one_mid.blend'), copy=True)
        cloth.stop()
        bpy.ops.wm.open_mainfile(filepath=str(root / 'one_mid.blend'))
        assert members() == was and len(bpy.data.objects) == all_were, (kind, what, members(), was)

    # A linked body in a world of this file: Blender may give the copy the very name of the original.
    export = importlib.import_module(f'{addon.__name__}.export')
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    box = bpy.context.object
    box.name = 'Box'
    bpy.ops.rigidbody.object_add(type='ACTIVE')
    bpy.data.libraries.write(str(root / 'one_library.blend'), {box})
    bpy.ops.wm.read_homefile(use_empty=True)
    with bpy.data.libraries.load(str(root / 'one_library.blend'), link=True) as (_, new):
        new.objects = ['Box']
    box = new.objects[0]
    scene = bpy.context.scene
    bpy.ops.rigidbody.world_add()
    group = scene.rigidbody_world.collection = bpy.data.collections.new('Bodies')
    group.objects.link(box)
    scene.collection.objects.link(box)
    copy = export.copied(box, follows=True)
    print('  ', 'a linked body', box.name, 'and its copy', copy.name, [k.library for k in group.objects])
    assert box.library and list(group.objects) == [box] and not copy.users_collection and copy.constraints[0].target == box


def emitter_body(root):
    """The copy of an emitter that is a rigid body is where the body is, also between two frames, and is no second one in the world."""
    particles = importlib.import_module(f'{addon.__name__}.particles')
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.frame_end = END
    bpy.ops.mesh.primitive_cube_add(size=.4, location=(0, 0, 3), rotation=(.3, .2, .1))
    obj = bpy.context.object
    obj.name = 'Emitter'
    obj.modifiers.new('Collision', 'COLLISION')
    bpy.ops.rigidbody.object_add(type='ACTIVE')
    obj.rigid_body.mesh_source = 'BASE'
    scene.rigidbody_world.point_cache.frame_end = END
    with bpy.context.temp_override(point_cache=scene.rigidbody_world.point_cache): # or it stands still, as the bake goes from birth to birth
        bpy.ops.ptcache.bake(bake=True)
    system = obj.modifiers.new('Drops', 'PARTICLE_SYSTEM').particle_system
    s = system.settings
    s.count, s.frame_start, s.frame_end, s.lifetime, system.point_cache.frame_end = 30, 1, 8, 20, END
    texture = bpy.data.textures.new('Where', 'CLOUDS')
    slot = s.texture_slots.add()
    slot.texture, slot.texture_coords, slot.use_map_time, slot.use_map_life = texture, 'GLOBAL', False, True
    save(root, 'emitter')
    want, off, times, many = {}, [], set(), set()
    for f in (*range(1, END + 1), *range(1, END + 1)): # the first time after a bake Blender shows its second frame as the first
        scene.frame_set(f)
        want[f] = np.array(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world)
    set_time = particles.set_time

    def looked(scene, time):
        set_time(scene, time)
        graph = bpy.context.evaluated_depsgraph_get()
        for o in bpy.context.scene.objects:
            if o.name.startswith('Emitter.'):
                a, b = (np.array(k.evaluated_get(graph).matrix_world) for k in (o, obj))
                off.append(float(abs(a - b).max()))
                times.add(float(time))
        many.add(len(bpy.context.scene.rigidbody_world.collection.all_objects))
        if float(time).is_integer() and int(time) in want:
            assert abs(np.array(obj.evaluated_get(graph).matrix_world) - want[int(time)]).max() == 0, time
    particles.set_time = looked
    try:
        particles.bake(bpy.context, obj, addon.executable(), root)
    finally:
        particles.set_time = set_time
    print('  ', 'the copy off by', max(off), 'at', len(times), 'times, between frames', sum(not t.is_integer() for t in times), 'bodies', many)
    assert max(off) == 0 and any(not t.is_integer() for t in times) and many == {1} and abs(want[1] - want[END]).max() > .3


# Who ends it


def alone(root):
    """While our thread computes anybody may press an operator under an override, as add-ons do. Python 3.11 can't tell Blender whose turn it is, see cloth_fields.APART."""
    scene, obj, mod = base.sheet(end=400, n=6, ball=False)
    bpy.ops.mesh.primitive_cube_add(location=(9, 0, 0))
    cube = bpy.context.object
    cube.modifiers.new('Cloth', 'CLOTH')
    save(root, 'alone')
    w = Window(obj)
    w.press()
    times, n = 0, 0
    w.until(lambda: w.job.reader is None)
    began = time.time()
    while cloth.job:
        for _ in range(50):
            with bpy.context.temp_override(point_cache=cube.modifiers[0].point_cache, object=cube, active_object=cube):
                bpy.ops.ptcache.add()
                bpy.ops.ptcache.remove()
            n += 1
        w.event()
    print('  ', n, 'times,', w.job.take.done, 'frames in', round(time.time() - began, 1), 's')
    assert w.job.take.done == 400 and moving(obj, 400) > 390


def ends(root):
    """Whatever happens to the button, the scene or the reader: the worker ends, the next bake can begin, nothing is left behind."""
    def begin():
        scene, obj, mod = base.sheet(end=60, n=12)
        save(root, 'ends')
        w = Window(obj)
        w.press()
        while w.job.next < 5:
            w.job.look(1e-4)
        while w.job.take.done < 2:
            cloth.cloth_fields.serve(.01)
        assert w.job.reader and w.job.next < 58
        return scene, obj, w

    def over(w, count=2):
        assert cloth.job is None and no_worker() and not cloth.busy, 'the job is still there' if cloth.job else 'the worker still waits'
        assert len(bpy.data.objects) == count, bpy.data.objects.keys()
        w.object = None

    # The object is deleted while the scene is read. What we have changed of it is put back only if it is still there: of a modifier or a scene's
    # render settings Blender doesn't say that they are gone, and one in five times it crashed. So only what it does say it of is kept.
    scene, obj, w = begin()
    assert w.job.reader.changes and all(isinstance(of, bpy.types.ID) for of, *_ in w.job.reader.changes)
    bpy.data.objects.remove(obj)
    try:
        w.until(lambda: False)
    except ReferenceError as exc: # Blender drops a button that raises, without a word to it
        print('   raised', exc)
    over(w, 1)
    # Only the modifier.
    scene, obj, w = begin()
    obj.modifiers.remove(cloth.modifier(obj))
    w.until(lambda: False)
    assert 'modifier was removed' in w.said[-1][1], w.said
    over(w)
    # Not enough memory for a frame.
    scene, obj, w = begin()

    def full(*_):
        raise MemoryError
    w.job.reader.look = full
    try:
        w.until(lambda: False)
    except MemoryError:
        print('   raised MemoryError')
    over(w)
    assert not obj.hide_viewport
    # The window is closed: Blender calls cancel() of what runs in it.
    scene, obj, w = begin()
    panel.PHYSIKA_OT_bake_cloth.cancel(w, w)
    over(w)
    # The scene is deleted.
    scene, obj, w = begin()
    other = bpy.data.scenes.new('Other')
    try:
        bpy.data.scenes.remove(scene)
        w.scene, w.view_layer = other, other.view_layers[0]
        w.until(lambda: False)
    except ReferenceError as exc:
        print('   raised', exc)
    assert cloth.job is None and no_worker(), 'after the scene was deleted'
    # Undo.
    scene, obj, w = begin()
    panel._stop()
    over(w)
    assert w.event() == 'CANCELLED'


def quit_after(path, name, code):
    """Let Blender itself close the file and shut down, with a deadline."""
    t = time.monotonic()
    try:
        run = subprocess.run([bpy.app.binary_path, '-b', path, '--python-exit-code', '1', '--python-expr',
                              code + "\nprint('ENDS', flush=True)"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors='replace', timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(f'{name}: Blender hung. {(exc.output or b"")[-300:]}') from None
    assert 'ENDS' in run.stdout.splitlines() and run.returncode == 0, (name, run.returncode, run.stdout[-1500:])
    print(f'   {name}: {time.monotonic() - t:.1f} s')


def quits(root):
    """Blender ends in the middle of a bake, however it was begun."""
    scene, obj, mod = base.sheet(end=60, n=12)
    path = save(root, 'quits')
    code = '''
import bpy, sys, time
from physika import _addon as addon
job = addon.sheets.Job(bpy.context, bpy.data.objects['Sheet'])
while job.next < ENOUGH:
    job.look(1e-4)
while job.take.done < 2:
    addon.sheets.cloth_fields.serve(.01)
%s
'''
    deaf = "import atexit; atexit._clear(); [h.clear() for h in (bpy.app.handlers.load_pre, getattr(bpy.app.handlers, 'exit_pre', []))]"
    for name, enough, more in (('while the scene is read', 5, ''), ('while it solves', 61, ''), ('without the add-on noticing', 5, deaf), ('and while it solves', 61, deaf)):
        quit_after(path, name, code.replace('ENOUGH', str(enough)) % more)


# Going on


def as_if(root):
    """Going on without a change is the same bake, from any frame, any number of times."""
    def shrunk():
        scene, obj, mod = base.sheet(ball=False)
        mod.settings.shrink_min = .2
        return scene, obj

    def jelly():
        scene, obj = solid()
        obj.modifiers[-1].settings.spring_length = 80
        return scene, obj

    def blown():
        """In a wind, with a friction that grows."""
        scene, obj = solid()
        s = obj.modifiers[-1].settings
        for f, k in (1, .5), (END, 5):
            s.friction = k
            s.keyframe_insert('friction', frame=f)
        bpy.ops.object.effector_add(type='VORTEX', location=(0, 0, 0))
        bpy.context.object.field.strength = 3
        return scene, obj

    def solid():
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.context.scene.frame_end = END
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=.2, location=(.3, 0, .5))
        obj = bpy.context.object
        mod = obj.modifiers.new('Softbody', 'SOFT_BODY')
        mod.point_cache.frame_end, mod.settings.use_goal = END, False
        return bpy.context.scene, obj
    wrong = []
    for make in shrunk, jelly, blown:
        scene, obj = make()
        save(root, 'as_if')
        addon.bake_cloth(obj)
        want = frames(obj)
        for at in 2, 7, 3, 11:
            scene.frame_set(at)
            addon.bake_cloth(obj, from_this_frame=True)
            if not again(want, frames(obj)):
                wrong.append((make.__name__, at, max(map(apart, want, frames(obj)))))
                break
    assert not wrong, wrong


def changed(root):
    """What is changed counts from the frame on that it goes on from: the past is replayed with what it was made of."""
    scene, obj, mod = base.sheet(ball=False)
    bpy.ops.object.effector_add(type='VORTEX', location=(.2, 0, 0))
    field = bpy.context.object.field
    field.strength = 5
    save(root, 'changed')
    addon.bake_cloth(obj)
    want = frames(obj)
    # Another mass, which fields feel, and back: frame 9 follows from 8 as if the mass had been the new one only from there.
    mass = mod.settings.mass
    scene.frame_set(8)
    mod.settings.mass = 3 * mass
    addon.bake_cloth(obj, from_this_frame=True)
    heavy = frames(obj)
    assert same(want[:8], heavy[:8]) and not same(want, heavy)
    scene.frame_set(8)
    addon.bake_cloth(obj, from_this_frame=True)
    assert again(heavy, frames(obj)), [round(apart(a, b), 7) for a, b in zip(heavy, frames(obj))]
    scene.frame_set(5)
    mod.settings.mass = mass
    addon.bake_cloth(obj, from_this_frame=True)
    assert again(want, frames(obj)), [round(apart(a, b), 7) for a, b in zip(want, frames(obj))]


# While the timeline plays


def replayed(root):
    """From a frame in the middle on again, and with a mesh of another shape from the first."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'replayed')
    obj.physika_cloth.live = True
    played(scene, 1, END)
    first = frames(obj)
    scene.frame_set(6)
    scene.gravity.z = -30
    mod.settings.mass *= 2
    bpy.context.view_layer.update()
    panel._play(scene)
    scene.frame_set(7)
    e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    seventh = np.array([e.matrix_world @ v.co for v in e.to_mesh().vertices])
    panel._rest(scene)
    assert .0001 < apart(seventh, first[6]) < .1 and apart(seventh, first[0]) > .01, (apart(seventh, first[6]), apart(seventh, first[0]))
    scene.gravity.z = -9.81
    for v in obj.data.vertices:
        v.co *= .5
    obj.data.update()
    bpy.context.view_layer.update()
    played(scene, 1, END)
    new = frames(obj)
    assert abs(np.ptp(new[0][:, 0]) - .5) < 1e-3 and abs(np.ptp(new[-1][:, 0]) - .5) < .02, [np.ptp(x[:, 0]) for x in (new[0], new[-1])]
    obj.scale = 2, 2, 2
    bpy.context.view_layer.update()
    played(scene, 1, END)
    new = frames(obj)
    assert abs(np.ptp(new[-1][:, 0]) - 1) < .04, np.ptp(new[-1][:, 0])


def two_scenes(root):
    """One object in two scenes with another gravity: each plays its own."""
    scene, obj, mod = base.sheet(ball=False)
    other = bpy.data.scenes.new('Other')
    other.collection.objects.link(obj)
    other.frame_end, other.gravity = END, (0, 0, 9.81)
    save(root, 'scenes')
    obj.physika_cloth.live = True
    played(scene, 1, END)
    assert frames(obj)[-1][:, 2].mean() < .7
    bpy.context.window.scene = other
    played(other, 1, END)
    assert frames(obj)[-1][:, 2].mean() > .74, frames(obj)[-1][:, 2].mean()


def other_scene(root):
    """Another scene is chosen in the window while this one is read: it is read on as it is, with all that moves in it."""
    scene, obj, mod = base.sheet(end=20)
    ball = bpy.data.objects['Ball']
    swells = ball.modifiers.new('Swells', 'DISPLACE') # the graph of another scene knows nothing of this
    ball.modifiers.move(1, 0)
    swells.mid_level = 0
    for f, x in (1, 0), (20, .15):
        swells.strength = x
        swells.keyframe_insert('strength', frame=f)
    save(root, 'other_scene')
    addon.bake_cloth(obj)
    want = frames(obj, 20)
    stock(obj, 'free_bake')
    other = bpy.data.scenes.new('Other')
    scene.frame_set(1)
    w = Window(obj)
    w.press()
    while w.job.next < 5:
        w.job.look(1e-4)
    assert w.job.reader
    bpy.context.window.scene = other
    w.until(lambda: False)
    assert other.frame_current == 1 and w.said[-1][0] != 'ERROR', w.said
    bpy.context.window.scene = scene
    assert again(want, frames(obj, 20)) and moving(obj, 20) == 20


def other_bodies(root):
    """Going on meets the bodies that are there now: one that was deleted no longer, and one that is new, or elsewhere, from where it is."""
    def floor(z):
        bpy.ops.mesh.primitive_plane_add(size=3, location=(0, 0, z))
        o = bpy.context.object
        o.modifiers.new('Collision', 'COLLISION')
        return o

    def bed(z=None):
        scene, obj, mod = base.sheet(end=24, z=.7, ball=False)
        floor(z) if z else None
        bpy.context.view_layer.objects.active = obj
        return scene, obj, save(root, 'floor')
    low = lambda obj: frames(obj, 24)[-1][:, 2].min()

    def deletes():
        bpy.data.objects.remove(bpy.data.objects['Plane'])

    def swaps():
        deletes()
        floor(.2)

    def moves():
        bpy.data.objects['Plane'].location.z = .2
    cases = ('deleted', .5, deletes, None), ('new', None, lambda: floor(.4), .4), ('exchanged', .5, swaps, .2), ('moved', .5, moves, .2)
    for name, z, change, want in cases:
        for live in False, True:
            scene, obj, _ = bed(z)
            if live:
                obj.physika_cloth.live = True
                played(scene, 1, 4)
                change()
                bpy.context.view_layer.update()
                played(scene, 4, 24)
                assert not cloth.lives[0].wrong, (name, cloth.lives[0].wrong)
            else:
                addon.bake_cloth(obj)
                scene.frame_set(4)
                change()
                got = addon.bake_cloth(obj, from_this_frame=True)
                assert got['frames'] == 24, (name, got)
            x = frames(obj, 24)
            end = x[-1][:, 2].min()
            print('  ', name, 'live' if live else 'baked', end)
            assert end < 0 if want is None else abs(end - want) < .01, (name, live, end)
            assert max(np.linalg.norm(b - a, axis=1).max() for a, b in zip(x, x[1:])) < .5, (name, live) # as fast as it falls


def live_slots(root):
    """Playing computes in the cache that the user looks at, frees no bake and doesn't turn to another one."""
    scene, obj, mod = base.sheet(ball=False)
    choose = lambda i: setattr(mod.point_cache.point_caches, 'active_index', i) # a list from another one of them neither tells nor sets
    at = lambda: (mod.point_cache.point_caches.active_index, len(mod.point_cache.point_caches))
    save(root, 'slots')
    obj.physika_cloth.live = True
    played(scene, 1, END)
    for baked in False, True:
        choose(0)
        scene.gravity.z = -3
        if baked:
            obj.physika_cloth.live = False
            stock(obj)
            obj.physika_cloth.live = True
        want, n = frames(obj), at()[1]
        stock(obj, 'add')
        mod.point_cache.frame_end = END
        scene.gravity.z = -9.81
        played(scene, 5, 8) # in the middle, where nothing is
        assert at() == (n, n + 1), (baked, at())
        played(scene, 1, END)
        assert at() == (n, n + 1) and moving(obj) == END, (baked, at(), moving(obj))
        choose(0)
        assert mod.point_cache.is_baked == baked and (not baked or same(want, frames(obj))), baked
    # Frame by frame after a change.
    choose(1)
    scene.gravity.z = -20
    bpy.context.view_layer.update()
    x = frames(obj)
    assert moving(obj) == END and cloth.lives[0].take.done == END and apart(x[-1], frames(obj)[-1]) == 0
    # While it plays, to one that is baked.
    choose(1)
    scene.frame_set(1)
    panel._play(scene)
    for f in range(2, END + 1):
        scene.frame_set(f)
        if f == 5:
            choose(0)
    panel._rest(scene)
    assert at() == (0, 3) and mod.point_cache.is_baked and same(want, frames(obj))
    choose(1)
    assert not mod.point_cache.use_external and not mod.point_cache.is_baked, mod.point_cache.filepath
    # One of another's files is not ours to compute in.
    c = mod.point_cache
    c.use_external, c.filepath = True, str(root / 'mine')
    played(scene, 1, END)
    assert at() == (1, 3) and c.use_external and c.filepath == str(root / 'mine')


def copied(root):
    """A copy is a thing of its own. It takes nothing from the original, whether made here or come from another file."""
    scene, low, top = pair()
    here = save(root, 'here')
    addon.bake_cloth(low)
    want = frames(low), frames(top)
    bpy.ops.wm.save_mainfile()
    there = str(root / 'there.blend')
    bpy.ops.wm.save_as_mainfile(filepath=there, copy=True)

    def double(obj):
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.duplicate()
        return bpy.context.object
    new = double(low)
    new.modifiers.remove(new.modifiers['Collision']) # or it is one of them from now on
    scene.frame_set(3)
    scene.frame_set(6)
    assert set(cloth.baked(scene)) == {low, top} and cloth.resumable(low, cloth.modifier(low))
    bpy.ops.wm.save_mainfile()
    assert set(cloth.baked(scene)) == {low, top}
    assert set(addon.bake_cloth(low)['objects']) == {'Low', 'Top'} # and Blender's own bake of the copy isn't one of ours
    stock(new)
    theirs = frames(new)
    assert set(addon.bake_cloth(low)['objects']) == {'Low', 'Top'} and same(theirs, frames(new))
    bpy.data.objects.remove(new)
    # The same bake from another file: it stays, whichever of them is baked again. What came together is one bake.
    scene.gravity.z = -5
    came = opened(there, ['Low', 'Top'])
    a, b = came
    assert same(want[0], frames(a)) and same(want[1], frames(b))
    for o in low, top: # a baked one stays in its place in the world, wherever its object is
        o.location.x -= 5
    for o in low, top:
        assert set(addon.bake_cloth(o)['objects']) == {'Low', 'Top'}
        assert same(want[0], frames(a)) and same(want[1], frames(b)), o.name
    assert set(addon.bake_cloth(b)['objects']) == {a.name, b.name, 'Low', 'Top'} # these two were baked against the others as they stood
    # A copy made while a bake shows its frames doesn't hang on the files of that.
    w = Window(low)
    step = cloth.Take.step
    cloth.Take.step = lambda *a: time.sleep(.1) or step(*a)
    try:
        w.press()
        w.until(lambda: w.job.reader is None and w.job.take.done > 3 and w.job.playbacks[0].shows)
        new = double(low)
    finally:
        cloth.Take.step = step
    w.until(lambda: False)
    some = cloth.modifier(new).point_cache.point_caches
    assert not any(c.use_external or 'physika-' in c.filepath and not c.filepath.startswith(cloth.OURS) for c in some) and len(some) == 1, [(c.filepath, c.use_external) for c in some]


def forgotten(root):
    """Delete Bake, a look at another frame, undo: it is our bake again."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'forgotten')
    addon.bake_cloth(obj)
    want = frames(obj)
    bpy.ops.ed.undo_push(message='baked')
    stock(obj, 'free_bake')
    scene.frame_set(5)
    scene.frame_set(6)
    bpy.ops.ed.undo_push(message='freed')
    bpy.ops.ed.undo()
    scene, obj = bpy.context.scene, bpy.data.objects['Sheet']
    assert list(cloth.baked(scene)) == [obj] and same(want, frames(obj))
    scene.frame_set(6)
    assert cloth.resumable(obj, cloth.modifier(obj))
    assert addon.bake_cloth(obj, from_this_frame=True)['frames'] == END and again(want, frames(obj))


def cut_short(obj, n, here=False):
    """Esc after frame n or a little later. The bake begins when the scene is read, or a few points would be computed as fast as they are read."""
    step, given = cloth.Take.step, cloth.Take.given
    cloth.Take.step = lambda *a: time.sleep(.1) or step(*a)
    cloth.Take.given = lambda take, frame: given(take, frame if cloth.job.fields.domains else take.last)
    w = Window(obj)
    try:
        w.press(here)
        w.until(lambda: (w.job.reader is None or w.job.fields.domains) and w.job.take.done >= n) # beside a smoke domain the reader is there until just before the end
        esc(w)
    finally:
        cloth.Take.step, cloth.Take.given = step, given
    return w


def reopened(root):
    """A bake that was stopped says so in the file that is opened again, and goes on there as it would have."""
    for case in 'memory', 'disk', 'others':
        if case == 'others':
            scene, obj, top = pair(24)
        else:
            scene, obj, mod = base.sheet(end=24, n=12)
            top = None
        name = obj.name
        path = save(root, 'reopened-' + case)
        cloth.modifier(obj).point_cache.use_disk_cache = case == 'disk'
        addon.bake_cloth(obj)
        want = frames(obj, 24), top and frames(top, 24)
        stock(obj, 'free_bake')
        top and stock(top, 'free_bake')
        w = cut_short(top or obj, 13)
        n = w.job.take.done
        assert 13 <= n < 23, n
        part = frames(obj, 24)
        assert again(want[0][:n], part[:n])
        bpy.ops.wm.save_mainfile()
        files = sorted(k.name for k in root.rglob('*.bphys'))
        for again_ in range(2): # what goes on from it may be stopped, too
            bpy.ops.wm.open_mainfile(filepath=path)
            scene, obj = bpy.context.scene, bpy.data.objects[name]
            top = top and bpy.data.objects['Top']
            assert not cloth.takes
            scene.frame_set(3)
            w = Window(obj)
            w.draw()
            assert w.lines[1:3] == [f'Go On from Frame {n}', f'Stopped at frame {n} of 24'], w.lines
            assert same(part, frames(obj, 24)) and sorted(k.name for k in root.rglob('*.bphys')) == files
            if not again_:
                w = cut_short(obj, n + 2, True)
                assert w.job.take.done > n, w.said
                n = w.job.take.done
                part = frames(obj, 24)
                bpy.ops.wm.save_mainfile()
                files = sorted(k.name for k in root.rglob('*.bphys'))
        kept = lambda: [len(known.kept) for o in bpy.data.objects for known in o.physika_cloth.bakes]
        kb = [k // 1024 for k in kept()]
        got = addon.bake_cloth(obj, from_this_frame=True)
        assert got['frames'] == 24 and not any(kept()), got
        x = frames(obj, 24), top and frames(top, 24)
        print('  ', case, 'stopped at', n, 'kept', kb, 'KB, apart', max(map(apart, want[0], x[0])), top and max(map(apart, want[1], x[1])))
        assert again(want[0], x[0]) and (not top or again(want[1], x[1])), case
        scene.frame_set(6)
        assert Window(obj).draw()[1].startswith('Go On') and 'Stopped' not in ' '.join(Window(obj).draw())
        bpy.ops.wm.save_mainfile()


def damaged(root):
    """What somebody has written there instead is refused, and the frames stay."""
    scene, obj, mod = base.sheet(end=24, ball=False)
    path = save(root, 'damaged')
    n = cut_short(obj, 8).job.take.done
    part = frames(obj, 24)
    own = cloth.note(mod.point_cache)
    good = own.kept
    cloth.forget()
    for bad in '', 'abc', good[:len(good) // 2], good[:200] + 'A' * 50 + good[250:]:
        own.kept = bad
        try:
            addon.bake_cloth(obj, from_this_frame=True)
        except addon.Error as exc:
            assert str(exc) == cloth.DAMAGED, exc
        else:
            raise AssertionError('taken')
        assert mod.point_cache.is_baked and same(part, frames(obj, 24)) and not left_over() and cloth.job is None, left_over()
    own.kept = good
    # Nothing can be written beside the file.
    there = root / 'blendcache_damaged'
    there.write_text('')
    try:
        addon.bake_cloth(obj, from_this_frame=True)
    except addon.Error as exc:
        print('  ', exc)
    else:
        raise AssertionError('taken')
    c = mod.point_cache
    assert c.is_baked and not c.use_disk_cache and same(part, frames(obj, 24)) and not left_over() and cloth.job is None, c.info
    there.unlink()
    # Whole, but by another version: its state is laid out otherwise, or its notes lack what we need by now.
    with np.load(io.BytesIO(base64.b64decode(good))) as some:
        rows = {k: some[k] for k in some.files}
    state, about = rows['state'].copy(), json.loads(rows['about'].tobytes())
    assert not state[0]
    state[1] ^= 64 # a byte says whether the points had jumped, then the library's own begins with the number of its layout
    del about['meshes']
    for other in dict(state=state), dict(about=np.frombuffer(json.dumps(about).encode(), 'u1')):
        out = io.BytesIO()
        np.savez_compressed(out, **{**rows, **other})
        own.kept = base64.b64encode(out.getvalue()).decode()
        try:
            addon.bake_cloth(obj, from_this_frame=True)
        except addon.Error as exc:
            assert str(exc) == cloth.OTHER, exc
        else:
            raise AssertionError('taken')
        assert mod.point_cache.is_baked and same(part, frames(obj, 24)) and cloth.job is None, moving(obj, 24)
        cloth.forget()
        assert not left_over(), left_over()
    own.kept = good
    assert addon.bake_cloth(obj, from_this_frame=True)['frames'] == 24


def shorter(root):
    """A bake that was stopped stays until another goes as far."""
    scene, obj, mod = base.sheet(end=24, ball=False)
    save(root, 'shorter')
    n = cut_short(obj, 12).job.take.done
    part = frames(obj, 24)
    scene.gravity.z = -5
    w = cut_short(obj, 4)
    assert w.job.take.done < n and same(part, frames(obj, 24)) and 'still there' in w.said[-1][1], w.said


def unlocked(root):
    """Delete Bake, for the settings are locked before, and go on from a frame with others."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'unlocked')
    addon.bake_cloth(obj)
    want = frames(obj)
    scene.frame_set(6)
    stock(obj, 'free_bake')
    scene.frame_set(5)
    scene.frame_set(6)
    mod.settings.air_damping = 40
    mod.settings.bending_stiffness *= 4
    bpy.context.view_layer.update()
    assert 'Go On from Frame 6' in Window(obj).draw()
    assert addon.bake_cloth(obj, from_this_frame=True)['frames'] == END
    x = frames(obj)
    assert same(want[:6], x[:6]) and apart(want[-1], x[-1]) > .01, apart(want[-1], x[-1])


def live_says(root):
    """Playing from the middle or past a frame that was left out: the panel says why nothing moves. What is set of our own counts as a change."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'says')
    obj.physika_cloth.live = True
    said = lambda: ' '.join(Window(obj).draw())
    played(scene, 5, 8)
    assert 'Play from frame 1' in said(), said()
    played(scene, 1, 4)
    assert 'Computed to frame 4' in said(), said()
    scene.frame_set(4)
    panel._play(scene)
    for f in 6, 7:
        scene.frame_set(f)
    assert 'Frames after 4 were left out' in said(), said()
    panel._rest(scene)
    played(scene, 4, END)
    assert f'Computed to frame {END}' in said() and moving(obj) == END, said()
    take = cloth.lives[0].take
    played(scene, 1, END)
    assert cloth.lives[0].take is take
    obj.physika_cloth.distance = True
    played(scene, 1, END)
    assert cloth.lives[0].take is not take and cloth.lives[0].take.done == END


def live_fails(root):
    """What went wrong while it played is tried again, and what was good before stays."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'fails')
    obj.physika_cloth.live = True
    played(scene, 1, END)
    want, step = frames(obj), cloth.Take.step

    def full(*_):
        raise OSError(28, 'No space left on device')
    for change in False, True:
        if change:
            played(scene, 1, END)
            scene.frame_set(6)
            scene.gravity.z = -5
            bpy.context.view_layer.update()
        else:
            scene.gravity.z = -9.8
            bpy.context.view_layer.update()
            played(scene, 1, 6)
        cloth.Take.step = full
        try:
            played(scene, 6, 9)
        finally:
            cloth.Take.step = step
        this = cloth.lives[0]
        assert 'No space' in this.wrong and this.take.done == (END if change else 6), (change, this.wrong, this.take.done)
        played(scene, 6, END)
        assert not this.wrong and this.take.done == END, (change, this.wrong, this.take.done)
        x = frames(obj)
        assert moving(obj) == END and max(map(apart, want[:6], x[:6])) < .001, change
    assert apart(want[-1], x[-1]) > .02
    assert not [k for k in left_over() if k != this.take.folder.name], left_over()


def textures(root):
    """Blender's textures are asked on Blender's own thread only, and nobody waits for an answer for ever."""
    scene, obj, mod = base.sheet(end=24, ball=False)
    bpy.ops.object.effector_add(type='TEXTURE', location=(0, 0, 0))
    field = bpy.context.object.field
    field.texture, field.strength = bpy.data.textures.new('Clouds', 'CLOUDS'), 40
    save(root, 'textures')
    real, seen = cloth.cloth_fields.texture_sampler, set()

    def told(*a):
        f = real(*a)
        return lambda p: (seen.add(threading.current_thread() is threading.main_thread()), f(p))[1]
    cloth.cloth_fields.texture_sampler = told
    try:
        addon.bake_cloth(obj)
        want = frames(obj, 24)
        w = Window(obj)
        w.press()
        w.until(lambda: False)
        assert again(want, frames(obj, 24)) and seen == {True}, seen
        assert w.job.take.done == 24
        w = Window(obj)
        w.press()
        w.until(lambda: w.job.take and w.job.take.done > 3)
        t = time.time()
        w.job.finish()
        assert time.time() - t < 3 and no_worker()
        stock(obj, 'free_bake')
        obj.physika_cloth.live = True
        played(scene, 1, 6)
        assert cloth.lives[0].take.done == 6 and not cloth.lives[0].wrong and seen == {True}, (cloth.lives[0].wrong, seen)
        cloth.unplug()
        o = hair(root, 'textured', 12)
        bpy.ops.object.effector_add(type='TEXTURE', location=(0, 0, 0))
        field = bpy.context.object.field
        field.texture, field.strength = bpy.data.textures.new('Clouds', 'CLOUDS'), 40
        seen.clear()
        addon.bake_hair(o[1] if isinstance(o, tuple) else o)
        assert seen <= {True}, seen
    finally:
        cloth.cloth_fields.texture_sampler = real


def counted(root):
    """The numbers at the end are of the whole bake: what was found before it went on counts, and what nobody looked at isn't called good."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'counted')
    own, step = obj.physika_cloth, cloth.Take.step
    cloth.Take.step = lambda *a: {**step(*a), 'crossed': 2, 'unsolved': 1}
    try:
        own.count = True
        got = addon.bake_cloth(obj)
        assert (got['crossed'], got['unsolved']) == (END - 1, END - 1), got
    finally:
        cloth.Take.step = step
    scene.frame_set(6)
    got = addon.bake_cloth(obj, from_this_frame=True)
    assert (got['crossed'], got['unsolved']) == (5, 5), got
    own.count = False
    assert addon.bake_cloth(obj)['crossed'] is None
    own.count = True
    scene.frame_set(6)
    assert addon.bake_cloth(obj, from_this_frame=True)['crossed'] is None
    # It stands from the first frame on: nobody has looked.
    mod.settings.time_scale = 0
    assert addon.bake_cloth(obj)['crossed'] is None


def from_nought(root):
    """A cache that begins at frame 0 has all its frames, and goes on."""
    scene, obj, mod = base.sheet(ball=False)
    scene.frame_start = 0
    mod.point_cache.frame_start = 0
    save(root, 'nought')
    c = mod.point_cache
    got = addon.bake_cloth(obj)
    x = [shown(obj, f) for f in range(0, END + 1)]
    fell = [float((x[0] - k)[:, 2].mean()) for k in x]
    print('  ', c.frame_start, c.frame_end, got['frames'], [round(k, 4) for k in fell[:4]])
    assert (c.frame_start, c.frame_end) == (0, END) and got['frames'] == END + 1
    want = [.5 * 9.81 * (f / scene.render.fps) ** 2 for f in range(4)]
    assert all(abs(a - b) < .4 * b + 1e-6 for a, b in zip(fell, want)), (fell[:4], want)
    scene.frame_set(6)
    assert addon.bake_cloth(obj, from_this_frame=True)['frames'] == END + 1
    assert again(x, [shown(obj, f) for f in range(0, END + 1)])


# Hair


def hair(root, name='hair', frames_=40, disk=False):
    strand = base.sheet(ball=False)[0]
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.frame_end = frames_
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.1)
    o = bpy.context.object
    for f, x in (1, 0), (8, .15), (16, 0), (40, .4):
        o.location.x = x
        o.keyframe_insert('location', frame=f)
    o.modifiers.new('Hair', 'PARTICLE_SYSTEM')
    ps = o.particle_systems[0]
    ps.settings.type, ps.settings.count, ps.settings.hair_length, ps.settings.hair_step = 'HAIR', 50, .15, 6
    ps.use_hair_dynamics, ps.point_cache.frame_start, ps.point_cache.frame_end = True, 1, frames_
    save(root, name)
    return scene, o, ps


def strand(o, last=40):
    got = []
    for f in range(1, last + 1):
        bpy.context.scene.frame_set(f)
        e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = np.array(e.matrix_world)
        got.append(np.array([k.co[:] for p in e.particle_systems[0].particles for k in p.hair_keys]) @ m[:3, :3].T + m[:3, 3])
    return got[1:] # the first Blender draws as it likes


def sparse_hair(root):
    """Local air resistance follows the drawn density even when fewer guides are simulated."""
    fibre = dict(density=1320, diameter=74e-6)

    def air(points, n, length=.03):
        x = np.stack((points, points + [0, 0, length]), axis=1).reshape(-1, 3)
        return strands.air_factor(fibre, x, np.arange(0, len(x) + 1, 2), n)

    # A remote patch of close fur mustn't drag on the sparse one.
    pair = np.array([[0., 0., 0.], [.055, 0., 0.]])
    mixed = np.vstack((pair, [[1., 0., 0.], [1.001, 0., 0.]]))
    factors = air(mixed, 101)
    np.testing.assert_array_equal(factors[:2], air(pair, 101))
    np.testing.assert_array_equal(factors[2:], 1.)
    np.testing.assert_array_equal(factors, air(mixed[::-1], 101)[::-1])
    np.testing.assert_array_equal(air(pair[:1], 101), air(pair[:1], 1))
    assert np.all(air(pair * (.035 / .055), 101) == 1.)

    # A tuft at one point can fan out, even beside another such tuft.
    roots = np.repeat(pair, 3, axis=0)
    tips = roots + np.tile([[0., -.09, .2], [0., 0., .2], [0., .09, .2]], (2, 1))
    x = np.stack((roots, tips), axis=1).reshape(-1, 3)
    assert np.all(strands.air_factor(fibre, x, np.arange(0, len(x) + 1, 2), 1) < .5)
    np.testing.assert_array_equal(air(roots, 1), 1.)

    # Same 10,000 parallel fibres, on a 5 mm square grid. For one
    # in ten, the guide lattice is rotated (3, 1) and (-1, 3).
    i, j = np.indices((100, 100)).reshape(2, -1)
    patch = np.column_stack((i, j, np.zeros_like(i))) * .005
    for n, keep in ((1, i >= 0), (10, (i - 3*j) % 10 == 0), (100, (i % 10 == 0) & (j % 10 == 0))):
        a = air(patch[keep], n)
        assert len(a) * n == len(patch)
        assert abs(a.mean() - .86931) < .001 and np.allclose(np.median(a), .86931, atol=1e-5), (a.min(), a.mean(), a.max())

    # A jittered grid has different local spacings. Reversing the rows
    # should only reverse the answers, including at tied neighbours.
    jitter = patch[::10].copy()
    jitter[::3, 1] += .001
    a = air(jitter, 1)
    assert np.ptp(a) > .01
    np.testing.assert_allclose(a, air(jitter[::-1], 1)[::-1], rtol=1e-6)

    # The same 35 mm guide spacing on a unit sphere makes dense short
    # fur. Four-metre hair fans out away from the surface.
    roots = patch[(i % 10 == 0) & (j % 10 == 0)] * .7 + [-.1575, -.1575, 1.]
    roots /= np.linalg.norm(roots, axis=1)[:, None]
    for length in (.03, 4.):
        x = np.stack([roots, roots * 1.001, roots * (1 + length)], axis=1).reshape(-1, 3)
        a = strands.air_factor(fibre, x, np.arange(0, len(x) + 1, 3), 101)
        assert (np.all(a == 1.) if length == .03 else np.max(a) < .57), a

    scene, o, ps = hair(root, 'sparse', 2)
    ps.settings.count, ps.settings.hair_step, ps.settings.hair_length = 16, 5, .001
    scene.frame_set(1)
    for scale, isolated in ((5., True), (.01, False)):
        o.scale = (scale,) * 3
        for children in (False, True):
            ps.settings.child_type = 'INTERPOLATED' if children else 'NONE'
            ps.settings.rendered_child_count = 100
            bpy.context.view_layer.update()
            job = strands.Job(bpy.context, o, o.modifiers[0])
            try:
                made, _ = job.reader.frame(1)
                drag = np.array([f['air'] * strands.DRAG for f in made['fibres']])
                assert len(drag) == len(made['first']) - 1
                assert (7.3e-5 < np.median(drag) < 8e-5 if isolated else np.median(drag) == strands.DRAG), drag
                assert np.all(made['stands_for'] == (101 if children else 1))
                if not children and isolated:
                    # These neighbours are only points. Their solver stubs
                    # mustn't turn one 20 mm strand into a dense lock.
                    reader = job.reader
                    points = np.repeat(patch[:9] * .2, 2, axis=0)
                    points[9, 2] = .02
                    reader.pins = 0.
                    reader.combed(points, np.full(9, 2), np.eye(4))
                    made = reader.make(None, [], [])
                    assert len(made['fibres']) == 9
                    assert 7.3e-5 < made['fibres'][4]['air'] * strands.DRAG < 7.4e-5
            finally:
                job.finish()

    # With one particle guide, use the children themselves. Hiding
    # them for the viewport must not change the resistance of the lock.
    o.scale = (1.,) * 3
    settings = ps.settings
    settings.count, settings.hair_length, settings.child_type = 1, .2, 'SIMPLE'
    existing = set(bpy.data.particles)
    o.location.z = 8.
    for radius in (.001, .15):
        settings.child_radius = radius
        values = []
        for shown, display, length in ((0, 100, 1.), (10, 100, 1.), (0, 0, 1.), (10, 100, .25)):
            settings.child_percent, settings.display_percentage = shown, display
            settings.child_length, settings.child_length_threshold = length, 0.
            settings.display_method = 'RENDER' if shown else 'NONE'
            scene.frame_set(1)
            job = strands.Job(bpy.context, o, o.modifiers[0])
            try:
                made, _ = job.reader.frame(1)
                assert not job.reader.stub[0] and job.reader.lock_air is not None, (shown, display)
                values.append(made['fibres'][0]['air'])
            finally:
                job.finish()
            assert settings.child_percent == shown and ps.use_hair_dynamics
            assert settings.display_percentage == display and settings.child_length == length
            assert set(bpy.data.particles) == existing
        assert values[0] == values[1] == values[2], values
        # With short children the lone long guide can move in clearer air.
        assert (values[0] == 1. and values[3] > .99 if radius < .01 else max(values) < .7), values
    assert strands.bake(o)['hairs'] == 1


def hidden_guides(root):
    """Reduced display still gives all guide keys without building render paths."""
    scene, o, ps = hair(root, 'hidden', 2)
    guides = 2048
    settings = ps.settings
    settings.count, settings.display_percentage = guides, 10
    settings.display_step = settings.render_step = 9
    settings.display_method = 'NONE'
    scene.frame_set(1)
    read, paths = strands.Groom.guides, []

    def inspect(reader, e):
        system = e.particle_systems[0]
        paths.append(tuple(system.co_hair(object=e, particle_no=0, step=1)))
        read(reader, e)

    with patch.object(strands.Groom, 'guides', inspect):
        job = strands.Job(bpy.context, o, o.modifiers[0])
        try:
            assert len(job.reader.stub) == guides and not job.reader.stub.any()
            assert paths == [(0., 0., 0.)], paths
        finally:
            job.finish()


def uncombed(root):
    """Long hair falls without a groom. Short fur still stands on its own."""
    for length in .28, .03:
        bpy.ops.wm.read_homefile(use_empty=True)
        scene = bpy.context.scene
        scene.frame_end = 72
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.12)
        o = bpy.context.object
        scalp = o.vertex_groups.new(name='Scalp')
        scalp.add([v.index for v in o.data.vertices if v.co.z > .03], 1, 'REPLACE')
        o.modifiers.new('Hair', 'PARTICLE_SYSTEM')
        ps = o.particle_systems[0]
        ps.settings.type, ps.settings.count, ps.settings.hair_length = 'HAIR', 100, length
        ps.vertex_group_density, ps.use_hair_dynamics, ps.point_cache.frame_end = scalp.name, True, 72
        save(root, f'plain_{length}')
        assert not ps.is_edited and ps.settings.physika_hair.hold == 1
        strands.bake(o)
        scene.frame_set(72)
        hairs = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).particle_systems[0].particles
        height = np.mean([(p.hair_keys[-1].co.z - p.hair_keys[0].co.z) / length for p in hairs])
        assert ps.settings.physika_hair.hold == 1
        assert (-.90 < height < -.50 if length == .28 else height > .45), (length, height)


def close_keys(root):
    """Blender's cache still has a row for each key merged by the solver."""
    scene, o, ps = hair(root, 'close', 3)
    ps.settings.count = 2
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode='PARTICLE_EDIT')
    guide, mod = ps.particles[0], o.modifiers[0]
    a, b = guide.hair_keys[2:4]
    point = a.co_object(o, mod, guide)
    point.x += .5e-6
    b.co_object_set(o, mod, guide, point)
    bpy.ops.object.mode_set(mode='OBJECT')
    scene.frame_set(1)
    job = strands.Job(bpy.context, o, mod)
    try:
        assert job.reader.of[2] == job.reader.of[3]
        count = job.reader.first_of[-1]
    finally:
        job.finish()
    assert strands.bake(o)['frames'] == 3
    for x in strand(o, 3):
        assert len(x) == count
        np.testing.assert_array_equal(x[2], x[3])
        assert np.linalg.norm(x[-1] - x[count // 2]) > .1


def combed(root):
    """A combed lock bakes byte for byte as when the slider always went straight to the solver."""
    _, skin, ps = hair(root, 'combed', END)
    ps.settings.count = 1
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode='PARTICLE_EDIT')
    p, mod = ps.particles[0], skin.modifiers[0]
    tip = p.hair_keys[-1]
    point = tip.co_object(skin, mod, p)
    point.x += .01
    tip.co_object_set(skin, mod, p, point)
    bpy.ops.object.mode_set(mode='OBJECT')
    assert ps.is_edited
    for display in (100, 0):
        ps.settings.display_percentage = display
        bpy.context.scene.frame_set(1)
        job = strands.Job(bpy.context, skin, mod)
        try:
            if display:
                comb = job.reader.drawn
            else:
                np.testing.assert_array_equal(job.reader.drawn, comb)
        finally:
            job.finish()
    ps.settings.display_percentage = 100
    hold = ps.settings.physika_hair.hold = .625
    solver = strands.Locks.solver

    def previous(take, made):
        return solver(take, dict(made, hold=hold))

    with patch.object(strands.Locks, 'solver', previous):
        strands.bake(skin)
    expected = np.array(strand(skin, END)).tobytes()
    strands.bake(skin)
    assert np.array(strand(skin, END)).tobytes() == expected


def half_bake():
    """Let the reader finish, but stop the worker at frame 20 until Esc.
    On a busy machine it can finish all 40 before the window gets another turn."""
    given, gate = cloth.Take.given, cloth.cloth_fields.gate

    def half(take, frame):
        turn = gate.cloth_gate_turn()
        while frame > 20 and take.wanted():
            gate.cloth_gate_rest(turn, .1)
            turn = gate.cloth_gate_turn()
        return given(take, frame)

    return patch.object(cloth.Take, 'given', half)


def hair_halfway(root):
    """A whole bake of particle hair stays until another is whole, and nothing stays in memory or on disk after it."""
    scene, o, ps = hair(root)
    before = len(left_over())
    got = strands.bake(o)
    assert got['frames'] == 40
    whole = strand(o)
    ps.settings.physika_hair.fibre = 'wool' if 'wool' in ps.settings.physika_hair.bl_rna.properties['fibre'].enum_items else ps.settings.physika_hair.fibre
    ps.settings.physika_hair.damping *= 5
    ps.cloth.settings.mass *= 3
    w = Window(o, addon.strands_panel.draw if hasattr(addon, 'strands_panel') else (lambda *_: None))
    w.draw = lambda: None
    start = lambda: strands.Job(bpy.context, o, o.modifiers[0])
    with half_bake():
        w.press(start=start)
        w.until(lambda: w.job.take and w.job.take.done > 5 and w.job.playbacks[0].shows)
        esc(w)
    assert 5 < w.job.take.done <= 20
    assert same(whole, strand(o)) and ps.point_cache.is_baked, max(map(apart, whole, strand(o)))
    strands.bake(o)
    assert not same(whole, strand(o)) and moved_until(strand(o)) == 40
    assert len(left_over()) == before, left_over()


def moved_until(x):
    return max([f + 2 for f in range(1, len(x)) if apart(x[f - 1], x[f]) > 1e-7], default=1)


def groom(root, name='groom', last=40):
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.frame_end = last
    data = bpy.data.hair_curves.new('Groom')
    data.add_curves([6] * 30)
    k, i = np.meshgrid(np.arange(6), np.arange(30))
    data.position_data.foreach_set('vector', np.stack([.02 * k, .01 * i, 1 + 0 * k], 2).astype('f4').ravel())
    o = bpy.data.objects.new('Groom', data)
    scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o
    for f, x in (1, 0), (8, .15), (16, 0), (40, .4):
        o.location.z = x
        o.keyframe_insert('location', frame=f)
    save(root, name)
    return scene, o


def curled(o, last=40):
    got = []
    for f in range(1, last + 1):
        bpy.context.scene.frame_set(f)
        got.append(curves.shape(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))[0])
    return got


def curl_until(x):
    return max([f + 1 for f in range(1, len(x)) if apart(x[f - 1], x[f]) > 1e-7], default=1)


def curves_halfway(root):
    """The same for Curves, whose frames a node keeps, and a file that is saved in the middle has as many frames as were done."""
    scene, o = groom(root)
    strands.bake(o)
    whole, count = curled(o), len(o.modifiers)
    assert curl_until(whole) == 40
    o.physika_strands.gravity = 3
    w = Window(o, lambda *_: None)
    w.draw = lambda: None
    start = lambda: curves.CurvesJob(bpy.context, o)
    with half_bake():
        w.press(start=start)
        try:
            w.until(lambda: (w.job.playbacks[0].shows or 0) >= 6)
            # Check what Blender actually draws while the new bake is incomplete.
            preview = curled(o, 6)
            assert curl_until(preview) == 6 and apart(preview[-1], whole[5]) > 1e-6
        finally:
            esc(w)
    assert 5 < w.job.take.done <= 20
    assert w.said[-1][1].startswith('Stopped.'), w.said
    assert same(whole, curled(o)) and len(o.modifiers) == count, (len(curled(o)), o.modifiers.keys())
    # The object is deleted, after the scene was read.
    w.press(start=start)
    w.until(lambda: w.job.reader is None and w.job.take.done > 3)
    bpy.data.objects.remove(o)
    try:
        w.until(lambda: False)
    except ReferenceError as exc:
        print('   raised', exc)
    assert cloth.job is None and no_worker() and not left_over(), left_over()


def curves_disk(root):
    """A save must keep its own frames. A short write must leave a playable packed bake."""
    scene, o = groom(root, last=12)
    o.physika_strands.disk = True
    job = curves.CurvesJob(bpy.context, o)
    pending = []
    add = curves.Curls.add

    def prefix(take, got):
        if len(take.read) < 5:
            add(take, got)
        else:
            pending.append(got)

    def directory():
        return Path(bpy.path.abspath(curves.modifier(o).bakes[0].directory))

    try:
        with patch.object(curves.Curls, 'add', prefix):
            job.look()
        while job.take.working and job.take.done < 5:
            cloth.cloth_fields.serve(.001)
        bpy.ops.wm.save_mainfile()
        folder = directory()
        assert next(strands.baked(scene))[-3:] == (1, 5, 12)
        assert len(list((folder / 'blobs').iterdir())) == 5
    finally:
        for got in pending:
            job.take.add(got)
        job.take.wait()
        job.finish()
    assert folder != directory() and len(list((folder / 'blobs').iterdir())) == 5
    assert len(list((directory() / 'blobs').iterdir())) == 12
    was, previous = curves._bake, directory()
    with patch.object(curves, '_bake', return_value=True): # Blender finished without packing
        try:
            strands.bake(o)
        except cloth.Refused:
            pass
        else:
            raise AssertionError('Replaced a bake without packing the frames')
    assert directory() == previous and len(o.modifiers) == 1

    def cancel(obj, mod, what, **options):
        return False if 'method' in options else was(obj, mod, what)

    for failed in (patch.object(curves, '_bake', cancel),
                   patch.object(shutil, 'disk_usage', return_value=shutil.disk_usage(root)._replace(free=0)),
                   patch.object(shutil, 'copyfileobj', lambda src, dst: dst.write(src.read(1)))):
        with failed, patch.object(cloth, 'told') as warning:
            strands.bake(o)
        assert warning.called and not curves.modifier(o).bakes[0].use_custom_path
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
        o = bpy.context.object
        assert curl_until(curled(o, 12)) == 12
        assert len(list(folder.parent.glob('physika-hair-*'))) == 2


def curves_packed(root):
    """Frames that come while Blender packs are not counted as packed."""
    scene, o = groom(root)
    job = curves.CurvesJob(bpy.context, o)
    job.look()
    was = curves._bake

    def late(obj, mod, what):
        got = was(obj, mod, what)
        if what == bpy.ops.object.geometry_node_bake_pack_single or 'pack' in str(what):
            end = time.time() + 3
            while job.take.working and time.time() < end: # it goes on meanwhile where it may
                time.sleep(.01)
        return got
    while job.take.done < 3:
        cloth.cloth_fields.serve(.001)
    curves._bake = late
    try:
        job.tell()
    finally:
        curves._bake = was
    job.take.wait()
    job.finish()
    assert curl_until(curled(o)) == 40, curl_until(curled(o))


# From the command line


def cli_in_place(root):
    scene, low, top = pair(4, 3)
    other = bpy.data.scenes.new('Other')
    sheet = grid('Curtain', 2, .3)
    other.collection.objects.link(sheet)
    scene.collection.objects.unlink(sheet)
    extra = grid('Sleeve', 3, .4, 3, 4)
    source = save(root, 'project')
    sleeve = cloth.modifier(extra)
    sleeve.point_cache.use_disk_cache = True
    stock(extra)
    stock(extra, 'free_bake')
    scene.frame_set(3)
    sleeve.settings.mass *= 2
    folder = root / 'blendcache_project'
    cache = cloth.modifier(sheet).point_cache
    cache.use_disk_cache = True
    original = cache.filepath
    bpy.ops.wm.save_mainfile()
    files = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert files
    bridge = Path(os.environ.get('PHYSIKA_BRIDGE') or Path(__file__).parents[1] / 'python/physika_cli/bridge.py')
    report = root / 'report.json'
    subprocess.run([bpy.app.binary_path, '-b', '--python-exit-code', '1', '--python', bridge, '--',
                    report, 'bake', source, source, '--cloth', 'Top', '--overwrite'], check=True)
    result = json.loads(report.read_text())
    assert result['ok'], result
    bpy.ops.wm.open_mainfile(filepath=source)
    assert files == {p.name: p.read_bytes() for p in folder.iterdir()}
    assert cloth.modifier(bpy.data.objects['Sleeve']).point_cache.use_disk_cache
    assert moving(bpy.data.objects['Top'], 4) == 4
    cache = cloth.modifier(bpy.data.objects['Curtain']).point_cache
    assert cache.use_disk_cache and cache.filepath == original, (cache.use_disk_cache, cache.filepath)


def cli(root):
    """The output holds the frames of all that were baked, and the project's own cache files are left alone, baked or not."""
    scene, low, top = pair()
    third, fourth = grid('Third', 3, .3), grid('Fourth', 4, .3)
    source = save(root, 'source')
    for obj in low, third, fourth:
        cloth.modifier(obj).point_cache.use_disk_cache = True
    for obj in third, fourth, low:
        stock(obj)
    stock(third, 'add') # and the baked one isn't the one that is seen
    for obj in fourth, low: # its frames stay, not protected
        stock(obj, 'free_bake')
    scene.frame_set(5)
    cloth.modifier(fourth).settings.mass *= 2 # outdated: at the first frame Blender deletes them
    bpy.ops.wm.save_mainfile()
    folder = root / 'blendcache_source'
    files = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert len(files) > 2 * END, len(files)
    bridge = Path(os.environ.get('PHYSIKA_BRIDGE') or Path(__file__).parents[1] / 'python/physika_cli/bridge.py')
    away = root / 'away'
    away.mkdir()
    subprocess.run([bpy.app.binary_path, '-b', '--python-exit-code', '1', '--python', bridge, '--', root / 'report.json', 'bake', source, away / 'delivery.blend', '--cloth', 'Top'],
                   check=True, stdout=subprocess.DEVNULL)
    now = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert now == files, [k for k in files if now.get(k) != files[k]]
    said = json.loads((root / 'report.json').read_text())
    assert said['ok'] and set(said['objects']) == {'Low', 'Top'} and 'stay as they were' in said['note'], said
    (away / 'delivery.blend').rename(root / 'sent.blend') # the file alone
    bpy.ops.wm.open_mainfile(filepath=str(root / 'sent.blend'))
    slots = cloth.modifier(bpy.data.objects['Third']).point_cache.point_caches
    assert slots.active_index == 1
    slots.active_index = 0
    got = {k: moving(bpy.data.objects[k]) for k in ('Low', 'Top', 'Third')}
    assert got == dict(Low=END, Top=END, Third=END), got


def looks(scene, f):
    """This frame rendered, small."""
    path = Path(bpy.app.tempdir) / 'looks.png'
    scene.render.engine, scene.cycles.samples, scene.cycles.seed = 'CYCLES', 4, 1
    scene.render.resolution_x = scene.render.resolution_y = 48
    scene.render.filepath, scene.render.image_settings.file_format = str(path), 'PNG'
    scene.frame_set(f)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    x = np.array(image.pixels[:])
    bpy.data.images.remove(image)
    path.unlink()
    return x


def waits(obj):
    """Whether its bake waits for the file's name, and whether it is there."""
    c = cloth.computed(obj).point_cache
    return bool(cloth.waiting(c)) and c.use_external, c.is_baked and cloth.bake_of(c) is not None


def waiting_full(root):
    """The last sheet runs out of space writing its metadata. Both old bakes still play."""
    scene, low, top = pair(4, 3)
    addon.bake_cloth(top)
    before = [(obj, cloth.modifier(obj).point_cache.filepath, frames(obj, 4)) for obj in (low, top)]
    scene.gravity.z = -30
    folders = set(left_over())
    write, count = Path.write_text, 0

    def quota(path, *args, **kwargs):
        nonlocal count
        if path.name == 'bake':
            count += 1
            if count == 2:
                raise OSError('disk quota exceeded')
        return write(path, *args, **kwargs)

    with patch.object(Path, 'write_text', quota):
        try:
            addon.bake_cloth(top)
        except addon.Error as exc:
            assert 'disk quota exceeded' in str(exc), exc
        else:
            assert False, 'missing disk error'
    assert set(left_over()) == folders
    for obj, path, first in before:
        c = cloth.modifier(obj).point_cache
        assert len(c.point_caches) == 1 and c.filepath == path and waits(obj) == (True, True), (obj.name, c.filepath)
        assert same(first, frames(obj, 4))


def independent_undo(root):
    bpy.ops.wm.read_homefile(use_empty=True)
    a, b = (grid(name, z, .4, 3, 4) for z, name in enumerate(('A', 'B')))
    edit = bpy.context.preferences.edit
    steps, edit.undo_steps = edit.undo_steps, 4
    try:
        addon.bake_cloth(a)
        first = frames(a, 4)
        folder = Path(cloth.modifier(a).point_cache.filepath)
        for i in range(5):
            addon.bake_cloth(b)
            bpy.ops.ed.undo_push(message=f'B {i}')
        bpy.context.scene.gravity.z = -30
        bpy.ops.ed.undo_push(message='before A')
        addon.bake_cloth(a)
        bpy.ops.ed.undo_push(message='rebake A')
        assert folder.is_dir(), folder
        bpy.ops.ed.undo()
        a = bpy.data.objects['A']
        assert waits(a) == (True, True) and same(first, frames(a, 4))
    finally:
        edit.undo_steps = steps


def group_undo(root):
    scene, low, top = pair(4, 3)
    for i in range(2):
        grid(f'Extra{i}', 1 + i, .4, 3, 4).modifiers.new('Collision', 'COLLISION')
    edit = bpy.context.preferences.edit
    steps, edit.undo_steps = edit.undo_steps, 4
    try:
        names = addon.bake_cloth(top)['objects']
        assert len(names) == 4
        first = {n: frames(scene.objects[n], 4) for n in names}
        folders = [Path(cloth.modifier(scene.objects[n]).point_cache.filepath) for n in names]
        bpy.ops.ed.undo_push(message='four sheets')
        scene.gravity.z = -30
        bpy.ops.ed.undo_push(message='changed gravity')
        addon.bake_cloth(top)
        bpy.ops.ed.undo_push(message='second bake')
        assert all(p.is_dir() for p in folders), folders
        bpy.ops.ed.undo()
        for n in names:
            obj = bpy.context.scene.objects[n]
            assert waits(obj) == (True, True) and same(first[n], frames(obj, 4)), n
    finally:
        edit.undo_steps = steps


def nameless(root):
    """Open Blender, a cloth, the button. The bake is one like others, and saving the file takes it along."""
    scene, obj, mod = base.sheet()
    bpy.ops.object.camera_add(location=(0, -3, .6), rotation=(math.pi / 2, 0, 0))
    scene.camera = bpy.context.object
    bpy.ops.object.light_add(type='SUN', rotation=(.5, 0, 0))
    bpy.context.view_layer.objects.active = obj
    w = Window(obj)
    w.press()
    w.until(lambda: False)
    assert w.said[-1][0] != 'ERROR' and waits(obj) == (True, True), w.said
    assert any('no name yet' in str(k) for k in w.draw()), w.lines
    first = frames(obj)
    assert moving(obj) == END and same(first[::-1], [shown(obj, f) for f in range(END, 0, -1)])
    seen = looks(scene, 9)
    assert abs(seen - looks(scene, 1)).max() > .05
    bpy.ops.ed.undo_push(message='first')
    # Another bake, and back.
    scene.gravity.z = -30
    bpy.ops.ed.undo_push(message='changed')
    addon.bake_cloth(obj)
    second = frames(obj)
    assert not same(first, second) and len(mod.point_cache.point_caches) == 1
    bpy.ops.ed.undo_push(message='second')
    for want in first, first, second:
        bpy.ops.ed.undo() if want is first else (bpy.ops.ed.redo(), bpy.ops.ed.redo())
        obj = bpy.data.objects['Sheet']
        assert waits(obj) == (True, True) and same(want, frames(obj))
    bpy.ops.ed.undo()
    bpy.ops.ed.undo()
    # A copy has no bake, and takes none.
    scene, obj = bpy.context.scene, bpy.data.objects['Sheet']
    new = obj.copy()
    new.data = obj.data.copy()
    scene.collection.objects.link(new)
    bpy.context.view_layer.update()
    bpy.context.view_layer.update()
    c = cloth.computed(new).point_cache
    assert not c.use_external and not c.is_baked and cloth.bake_of(c) is None and waits(obj) == (True, True) and same(first, frames(obj))
    bpy.data.objects.remove(new)
    # Blender's own Delete Bake, and Go On after it.
    bpy.ops.ed.undo_push(message='there')
    stock(obj, 'free_bake')
    scene.frame_set(3)
    c = cloth.computed(obj).point_cache
    assert not c.use_external and not c.is_baked
    bpy.ops.ed.undo_push(message='freed')
    bpy.ops.ed.undo()
    scene, obj = bpy.context.scene, bpy.data.objects['Sheet']
    assert waits(obj) == (True, True) and same(first, frames(obj))
    addon.bake_cloth(obj)
    first = frames(obj)
    scene.gravity.z = -20
    scene.frame_set(6)
    addon.bake_cloth(obj, from_this_frame=True)
    on = frames(obj)
    assert same(first[:6], on[:6]) and not same(first, on) and waits(obj) == (True, True)
    # A copy of the file, that is moved with its folder.
    seen = looks(scene, 9)
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'copy.blend'), copy=True)
    assert not bpy.data.filepath and waits(obj) == (True, True) and same(on, frames(obj))
    # The first save, over an older file: that is the backup afterwards.
    (root / 'first.blend').write_bytes(b'older')
    (root / 'first.blend').rename(root / 'first.blend1')
    versions = bpy.context.preferences.filepaths.save_version
    path = save(root, 'first')
    assert bpy.context.preferences.filepaths.save_version == versions
    assert waits(obj) == (False, True) and same(on, frames(obj)) and abs(seen - looks(scene, 9)).max() < 1e-3
    assert (root / 'first.blend1').read_bytes() == b'older' or versions == 0, versions
    scene.gravity.z = -9.81
    scene.frame_set(6)
    assert cloth.resumable(obj, cloth.modifier(obj))
    addon.bake_cloth(obj, from_this_frame=True)
    assert again(first, frames(obj))
    bpy.ops.ed.undo_push(message='on')
    save(root, 'other')
    assert waits(obj) == (False, True)
    bpy.ops.wm.read_homefile(use_empty=True)
    assert not left_over(), left_over()
    (root / 'moved').mkdir()
    for name in 'copy.blend', 'blendcache_copy':
        (root / name).rename(root / 'moved' / name)
    for file, want in (path, on), (root / 'other.blend', first), (root / 'moved' / 'copy.blend', on):
        bpy.ops.wm.open_mainfile(filepath=str(file))
        obj = bpy.data.objects['Sheet']
        assert waits(obj)[1] and again(want, frames(obj)), file
    # That one, saved, is a file like others.
    bpy.ops.wm.save_mainfile()
    assert waits(obj) == (False, True) and same(on, frames(obj))
    # A file that Blender has kept to recover, whose frames are gone.
    scene, obj, mod = base.sheet()
    addon.bake_cloth(obj)
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'kept.blend'), copy=True)
    shutil.rmtree(root / 'blendcache_kept')
    bpy.ops.wm.open_mainfile(filepath=str(root / 'kept.blend'))
    c = cloth.computed(bpy.data.objects['Sheet']).point_cache
    assert not c.use_external and not c.is_baked and not left_over(), left_over()


def nameless_range(root):
    """Start and End that are changed after a bake are those of the next one, also while the file has no name, and stay when it gets one."""
    for made in lambda: base.sheet(end=END, n=6, ball=False), lambda: soft_cube(end=END, n=3):
        for how in 'again', 'deleted', 'deleted and looked at', 'looked at', 'saved':
            scene, obj, mod = made()
            scene.frame_end = 30
            addon.bake_cloth(obj)
            c = mod.point_cache
            if 'deleted' in how:
                stock(obj, 'free_bake')
            if how == 'deleted and looked at':
                scene.frame_set(4)
            c.frame_start, c.frame_end = 3, 18
            if how == 'looked at':
                scene.frame_set(9)
            if how == 'saved':
                save(root, f'range-{mod.type}')
                assert (c.frame_start, c.frame_end) == (3, 18) and c.is_baked and not c.use_external
            got = addon.bake_cloth(obj)
            assert (c.frame_start, c.frame_end, got['frames']) == (3, 18, 16), (how, c.frame_start, c.frame_end, got)
            assert moving(obj, 20) == 18, (how, moving(obj, 20))


def nameless_halfway(root):
    """The first save while two are baked, a bake that was stopped before it, and Disk Cache in a file without a name."""
    scene, low, top = pair(end=30, n=5)
    w = Window(low)
    half = threading.Event()
    was, os.replace = slow(half)
    try:
        w.press()
        w.until(lambda: w.job.reader is None and w.job.take.done > 5 and w.job.playbacks[0].shows)
        bpy.ops.wm.save_as_mainfile(filepath=str(root / 'copy.blend'), copy=True)
        w.event()
        save(root, 'part')
        w.event()
    finally:
        os.replace = was
    w.until(lambda: False)
    assert moving(low, 30) == moving(top, 30) == 30 and waits(low) == waits(top) == (False, True), w.said
    for name in 'part', 'copy':
        bpy.ops.wm.open_mainfile(filepath=str(root / f'{name}.blend'))
        n = [moving(bpy.data.objects[k], 30) for k in ('Low', 'Top')]
        assert n[0] == n[1] > 1, (name, n)
    # Stopped, saved, opened, gone on.
    scene, obj, mod = base.sheet(end=24, n=12)
    addon.bake_cloth(obj)
    want = frames(obj, 24)
    cloth.free(obj)
    n = cut_short(obj, 10).job.take.done
    assert n < 24 and cloth.reach(cloth.computed(obj).point_cache) == n and waits(obj) == (True, True)
    path = save(root, 'stopped')
    bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects['Sheet']
    assert cloth.reach(cloth.computed(obj).point_cache) == n
    addon.bake_cloth(obj, from_this_frame=True)
    assert again(want, frames(obj, 24))
    # Disk Cache, which only an object from another file has here.
    cloth.computed(obj).point_cache.use_disk_cache = True
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.read_homefile(use_empty=True)
    obj, = opened(path, ['Sheet'])
    c = cloth.computed(obj).point_cache
    if c.is_baked:
        cloth.free(obj)
    print('   an appended Disk Cache:', c.use_disk_cache)
    if c.use_disk_cache:
        try:
            addon.bake_cloth(obj)
            raise AssertionError('not refused')
        except addon.Error as exc:
            assert 'Save it first, or turn Disk Cache off' in str(exc), exc
        c.use_disk_cache = False
    addon.bake_cloth(obj)
    assert waits(obj) == (True, True)


def nameless_hair(root):
    """Particle hair and Curves in a file without a name."""
    for kind, make, last in ('hair', hair, strand), ('curves', groom, curled):
        save_, globals()['save'] = save, lambda *_: None
        try:
            o = make(root)[1]
        finally:
            globals()['save'] = save_
        assert not bpy.data.filepath
        if kind == 'hair':
            cache = o.particle_systems[0].point_cache
            cache.frame_end = 120
            strands.bake(o)
            cache.frame_end = 40
        assert strands.bake(o)['frames'] == 40
        if kind == 'hair':
            assert cache.frame_end == cloth.GROWN
        want = last(o)
        assert not same(want, [want[0]] * len(want))
        bpy.ops.ed.undo_push(message='baked')
        o.location.y += 1
        bpy.ops.ed.undo_push(message='moved')
        bpy.ops.ed.undo()
        o = bpy.data.objects[-1] if kind == 'curves' else next(k for k in bpy.data.objects if k.particle_systems)
        assert same(want, last(o)), (kind, 'undo')
        bpy.ops.wm.save_as_mainfile(filepath=str(root / f'{kind}-copy.blend'), copy=True)
        assert same(want, last(o)), (kind, 'a copy saved')
        path = save(root, kind)
        assert same(want, last(o)), (kind, 'saved', max(map(apart, want, last(o))), max(map(apart, want, last(o))))
        bpy.ops.wm.read_homefile(use_empty=True)
        assert not left_over(), left_over()
        for file in path, str(root / f'{kind}-copy.blend'):
            bpy.ops.wm.open_mainfile(filepath=file)
            o = next(k for k in bpy.data.objects if k.type == 'CURVES' or k.particle_systems)
            assert same(want, last(o)), file


def renamed(root):
    """Save As leaves a Disk Cache behind, as with Blender's own bake. The panel says so, and the folder copied under the new name plays."""
    scene, obj, mod = base.sheet(ball=False)
    save(root, 'old')
    mod.point_cache.use_disk_cache = True
    addon.bake_cloth(obj)
    want = frames(obj)
    lost = lambda: 'not in blendcache_new' in ' '.join(map(str, Window(obj).draw()))
    assert not lost()
    path = save(root, 'new')
    assert lost()
    shutil.copytree(root / 'blendcache_old', root / 'blendcache_new')
    assert not lost()
    bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects['Sheet']
    assert not lost() and same(want, frames(obj))


def words(root):
    """What the library and the disk say reaches the user as a sentence that helps, or as a fault of ours."""
    import re
    source, bare = Path(__file__).parents[1] / 'cloth' / 'src', []
    for file in source.rglob('*'):
        for text in re.findall(r'runtime_error\((?:std::string\()?"([^"]+)"', file.read_text(errors='replace')) if file.is_file() else ():
            said = cloth.ending(cloth.library() and RuntimeError(text))
            assert said[0].isupper() and said.endswith(('.', ')')), said
            if 'fault in Physika' in said:
                bare.append(text)
    print('   faults of ours:', *sorted(set(bare)), sep='\n      ')
    scene, obj, mod = base.sheet(ball=False)
    build = obj.modifiers.new('Build', 'BUILD')
    obj.modifiers.move(1, 0)
    for start in 1, -5:
        build.frame_start, build.frame_duration = start, 10
        try:
            addon.bake_cloth(obj)
            raise AssertionError('not refused')
        except addon.Error as exc:
            assert 'behind the simulation' in str(exc), exc


def editing(root):
    """The button in Edit Mode: the bake is that of the mesh as it was edited, and one is in Edit Mode again afterwards."""
    for name in '', 'editing':
        scene, obj, mod = base.sheet(ball=False)
        name and save(root, name)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.transform.translate(value=(.5, 0, 0))
        w = Window(obj)
        assert panel.PHYSIKA_OT_bake_cloth.poll(bpy.context) or panel.cloth.missing()
        w.press()
        w.until(lambda: False)
        assert obj.mode == 'EDIT' and w.said[-1][0] != 'ERROR', w.said
        bpy.ops.object.mode_set(mode='OBJECT')
        x = frames(obj)
        assert abs(x[0][:, 0].mean() - .5) < .01 and moving(obj) == END
        # Refused, stopped: there again, too.
        bpy.ops.object.mode_set(mode='EDIT')
        end, mod.point_cache.frame_end = mod.point_cache.frame_end, 1
        cloth.free(obj)
        mod.point_cache.frame_end = 1
        try:
            w.press()
            raise AssertionError('not refused')
        except cloth.Refused:
            pass
        assert obj.mode == 'EDIT' and cloth.job is None
        mod.point_cache.frame_end = end
        w.press()
        w.event()
        esc(w)
        assert obj.mode == 'EDIT'
        bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
        addon.bake_cloth(obj)
        assert obj.mode == 'WEIGHT_PAINT'
        bpy.ops.object.mode_set(mode='OBJECT')


def no_go_on(obj, says):
    """Go On is refused with these words, and nothing is lost by it."""
    c = cloth.computed(obj).point_cache
    was = c.is_baked, frames(obj, c.frame_end)
    bpy.context.scene.frame_set(6)
    try:
        addon.bake_cloth(obj, from_this_frame=True)
    except addon.Error as exc:
        assert says in str(exc), exc
    else:
        raise AssertionError('went on')
    assert cloth.job is None and c.is_baked == was[0] and (not c.is_baked or same(was[1], frames(obj, c.frame_end)))


def mirrored(obj):
    """Every point where the one across the middle was: the same shape with other points."""
    for v in obj.data.vertices:
        v.co.x, v.co.y = -v.co.x, -v.co.y
    obj.data.update()


def other_mesh(root):
    """A state fits the mesh that it is of. Another one with as many points is refused, and the first one goes on again."""
    def fresh(kind, end=END):
        if kind == 'cloth':
            return base.sheet(ball=False, end=end)[1]
        bpy.ops.wm.read_homefile(use_empty=True)
        if kind == 'solid':
            bpy.ops.mesh.primitive_cube_add(size=.4, location=(0, 0, 1))
            obj = bpy.context.object
            obj.physika_model = 'volumetric'
            obj.modifiers.new('Softbody', 'SOFT_BODY').settings.use_goal = False
        else:
            obj = soft_net('Wire', [(i * .1, 0, 0) for i in range(8)], [(i, i + 1) for i in range(7)])
        cloth.computed(obj).point_cache.frame_end = end
        return obj

    for kind in 'cloth', 'solid', 'wire':
        obj = fresh(kind)
        save(root, 'other-' + kind)
        addon.bake_cloth(obj)
        want = frames(obj)
        for deleted in False, True: # Blender lets one into Edit Mode with a bake, too
            if deleted:
                stock(obj, 'free_bake')
                cloth.restack() # the next timer tick gives the artist the original loops
                assert not cloth.diagonals.rotated(obj)
            mirrored(obj)
            no_go_on(obj, 'has another mesh')
            mirrored(obj)
        bpy.context.scene.frame_set(6)
        assert addon.bake_cloth(obj, from_this_frame=True)['frames'] == END and again(want, frames(obj)), kind
        assert cloth.diagonals.rotated(obj) == (kind == 'cloth')
        # In the file that is opened again.
        obj, name = fresh(kind, 24), None
        name, path = obj.name, save(root, 'opened-' + kind)
        n = cut_short(obj, 8).job.take.done
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=path)
        obj = bpy.data.objects[name]
        mirrored(obj)
        no_go_on(obj, 'has another mesh')
        mirrored(obj)
        assert addon.bake_cloth(obj, from_this_frame=True)['frames'] == 24, (kind, n)
        # While it plays it begins anew.
        obj = fresh(kind)
        scene = bpy.context.scene
        save(root, 'plays-' + kind)
        obj.physika_cloth.live = True
        played(scene, 1, 6)
        assert cloth.lives[0].take.done == 6
        mirrored(obj)
        bpy.context.view_layer.update()
        played(scene, 6, 8)
        assert cloth.lives[0].take is None and 'Play from frame 1' in cloth.lives[0].waits, (kind, cloth.lives[0].waits)
        played(scene, 1, END)
        assert cloth.lives[0].take.done == END and moving(obj) == END, kind

    # A shared grid was baked as drawn, like a bake from 0.4.2. Becoming
    # eligible for alternating diagonals does not change that bake.
    obj = fresh('cloth')
    copy = bpy.data.objects.new('Linked', obj.data)
    bpy.context.collection.objects.link(copy)
    save(root, 'original-loops')
    addon.bake_cloth(obj)
    want = frames(obj)
    assert not cloth.diagonals.rotated(obj)
    bpy.data.objects.remove(copy, do_unlink=True)
    stock(obj, 'free_bake')
    cloth.restack()
    bpy.context.scene.frame_set(6)
    assert addon.bake_cloth(obj, from_this_frame=True)['frames'] == END and again(want, frames(obj))
    assert not cloth.diagonals.rotated(obj)

    # A duplicate gets no bake. A linked one shares the original's
    # loops, including the turn restored when the original goes on.
    for linked in False, True:
        obj = fresh('cloth', 24)
        save(root, 'duplicate')
        cut_short(obj, 9)
        bpy.ops.object.duplicate(linked=linked)
        duplicate = bpy.context.object
        cloth.restack()
        assert not cloth.resumable(duplicate, cloth.modifier(duplicate))
        assert cloth.diagonals.rotated(duplicate) == linked
        stock(obj, 'free_bake')
        cloth.restack()
        assert not cloth.diagonals.rotated(duplicate) and not cloth.diagonals.rotated(obj)
        bpy.context.scene.frame_set(6)
        assert addon.bake_cloth(obj, from_this_frame=True)['frames'] == 24
        assert cloth.diagonals.rotated(obj) and cloth.diagonals.rotated(duplicate) == linked


def other_edges(root):
    """A thread at a cloth whose points Geometry Nodes join otherwise on the way is refused, as other faces are."""
    scene, obj, mod = base.sheet(ball=False)
    n, points = len(obj.data.vertices), [(.5 + i * .1, 0, 0) for i in range(1, 5)]
    other = obj.data.copy()
    for mesh, turns in (obj.data, [(0, 1), (1, 2), (2, 3)]), (other, [(0, 2), (2, 1), (1, 3)]):
        edit = bmesh.new()
        edit.from_mesh(mesh)
        some = [edit.verts.new(p) for p in points]
        for a, b in turns:
            edit.edges.new((some[a], some[b]))
        edit.to_mesh(mesh)
        edit.free()
    there = bpy.data.objects.new('Other', other)
    scene.collection.objects.link(there)
    there.location.z = -5
    tree = bpy.data.node_groups.new('Turns', 'GeometryNodeTree')
    for way in 'INPUT', 'OUTPUT':
        tree.interface.new_socket('Geometry', in_out=way, socket_type='NodeSocketGeometry')
    come, go, switch, info = (tree.nodes.new(k) for k in ('NodeGroupInput', 'NodeGroupOutput', 'GeometryNodeSwitch', 'GeometryNodeObjectInfo'))
    switch.input_type, info.inputs['Object'].default_value = 'GEOMETRY', there
    tree.links.new(come.outputs[0], switch.inputs['False'])
    tree.links.new(info.outputs['Geometry'], switch.inputs['True'])
    tree.links.new(switch.outputs[0], go.inputs[0])
    obj.modifiers.new('Nodes', 'NODES').node_group = tree
    obj.modifiers.move(1, 0)
    turn = switch.inputs['Switch']
    for at, on in (1, False), (4, False), (5, True):
        turn.default_value = on
        turn.keyframe_insert('default_value', frame=at)
    save(root, 'edges')
    try:
        addon.bake_cloth(obj)
    except addon.Error as exc:
        assert 'other points, edges or faces from frame 5 on' in str(exc), exc
    else:
        raise AssertionError('taken')


def large_faces(root):
    """Faces of more than four corners are cut in front of the cloth while there is a bake. After Delete Bake it goes on with the same cut."""
    bpy.ops.wm.read_homefile(use_empty=True)
    scene, n = bpy.context.scene, 5
    mesh = bpy.data.meshes.new('Hexes')
    x = lambda i, j: (i * .1, j * .1 + .03 * (i % 2), .7)
    mesh.from_pydata([x(i, j) for j in range(n) for i in range(n)], [],
                     [(j * n + i, j * n + i + 1, j * n + i + 2, j * n + n + i + 2, j * n + n + i + 1, j * n + n + i) for j in range(n - 1) for i in (0, 2)])
    obj = bpy.data.objects.new('Hexes', mesh)
    scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    addon.cloth(obj)
    obj.vertex_groups.new(name='Pin').add([0, n - 1], 1, 'REPLACE')
    mod = cloth.modifier(obj)
    mod.settings.vertex_group_mass, mod.point_cache.frame_end = 'Pin', END
    save(root, 'hexes')
    addon.bake_cloth(obj)
    want = frames(obj)
    assert cloth.cuts_of(obj)
    stock(obj, 'free_bake')
    cloth.restack()
    assert not cloth.cuts_of(obj)
    scene.frame_set(6)
    assert addon.bake_cloth(obj, from_this_frame=True)['frames'] == END and cloth.cuts_of(obj) and again(want, frames(obj))


def smoke(root):
    """A bake in the wind of a smoke domain, of which only a few frames are read ahead, goes on from its middle, also in the file that is opened again."""
    end = 24
    scene, obj, mod = base.sheet(ball=False, end=end)
    name = obj.name
    bpy.ops.mesh.primitive_cube_add(size=.3, location=(0, 0, .3))
    bpy.ops.object.quick_smoke()
    domain = bpy.context.object
    settings = domain.modifiers[0].domain_settings
    settings.resolution_max, settings.cache_directory, settings.cache_frame_end, settings.cache_type = 16, str(root / 'cache'), end, 'MODULAR'
    bpy.ops.object.effector_add(type='FLUID')
    bpy.context.object.field.source_object, bpy.context.object.field.strength = domain, 20
    path = save(root, 'smoke')
    bpy.context.view_layer.objects.active = domain
    assert bpy.ops.fluid.bake_data() == {'FINISHED'}
    addon.bake_cloth(obj)
    want = frames(obj, end)
    stock(obj, 'free_bake')
    assert same(want, [addon.bake_cloth(obj), frames(obj, end)][1])
    scene.frame_set(9)
    for reopened in False, True:
        if reopened:
            stock(obj, 'free_bake')
            assert cut_short(obj, 9).job.take.done < end
            bpy.ops.wm.save_mainfile()
            bpy.ops.wm.open_mainfile(filepath=path)
            obj = bpy.data.objects[name]
        w = Window(obj)
        w.press(True)
        assert w.job.fields.domains
        w.until(lambda: False, 20)
        x = frames(obj, end)
        print('  ', 'opened again' if reopened else 'the same session', w.job.at, max(map(apart, want, x)))
        assert w.said[-1][0] != 'ERROR' and again(want, x), w.said


TESTS = (waiting_full, independent_undo, group_undo, nameless, copied_cut, nameless_halfway, nameless_range, nameless_hair, renamed, words, editing,
         others_play, others_bake, met_as_baked, one_of_two, blenders_came, came_twice, second_cache, copy_left, own_mesh, blenders_beside, finer_live, live_between, hair_beside, stays_no_more, slots, nameless_slots, soft_slots, renamed_waiting, soft_renamed, disk_slots, renamed_during,
         slots_drawn, odd_drawn, calm, asked, without_us, stranger, undone, undone_during, redone, undone_live, render_while_read, no_film, early, cleared, unseen, marked, rests, closed, external, disk, halfway, together, saved, reading, ends, quits, as_if, changed, replayed, two_scenes,
         alone, other_scene, other_bodies, live_slots, copied, forgotten,
         other_mesh, other_edges, large_faces, object_switch, late_body, linked_rigid_filter, active_hair, cache_units, one_body, emitter_body, emitters_together, smoke, reopened, damaged, shorter, unlocked, live_says, live_fails, textures, counted, from_nought,
         sparse_hair, hidden_guides, uncombed, close_keys, combed, hair_halfway, curves_halfway, curves_disk, curves_packed, cli_in_place, cli)

if __name__ == '__main__':
    chosen = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    assert set(chosen) <= {t.__name__ for t in TESTS}, chosen
    failed = []
    cloth.chosen = lambda: base.device
    with TemporaryDirectory() as folder:
        for base.device, test in ((d, t) for d in reversed(base.half(cloth.library().devices)) for t in TESTS): # the processor first, then the cards
            if chosen and test.__name__ not in chosen:
                continue
            t, place = time.time(), Path(folder) / base.device / test.__name__
            place.mkdir(parents=True)
            print(f'BEGIN bakes {test.__name__} on {base.device}', flush=True)
            try:
                test(place)
                print(f'PASS bakes {test.__name__} on {base.device} {time.time() - t:.1f} s', flush=True)
            except Exception:
                failed.append(f'{test.__name__} on {base.device}')
                print(f'FAIL bakes {test.__name__} on {base.device} {time.time() - t:.1f} s\n{traceback.format_exc()}', flush=True)
                try:
                    cloth.stop()
                except Exception as exc:
                    print('   and stop() raised', repr(exc))
                    if cloth.job and cloth.job.take:
                        cloth.job.take.stop()
                    cloth.job, cloth.busy = None, False
    print('FAILED ' + ', '.join(failed) if failed else 'all is well', flush=True)
    sys.stdout.flush()
    os._exit(bool(failed))
