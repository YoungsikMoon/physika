"""Soft bodies in Blender. Run with the installed extension in a factory-startup Blender.
Names after -- run these tests alone, so that several Blenders can share them out."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import time

import bmesh
import bpy
from mathutils import Vector
import numpy as np

sys.path.append(str(Path(__file__).parent)) # after the extension, whose name is that of a folder here
import test_cloth as base  # noqa: E402
from test_cloth import addon, again, apart, cloth, save, shown  # noqa: E402

soft, panel = addon.soft, addon.soft_panel


def cube(end=16, n=5, size=.4, z=.5, floor=True, **sliders):
    """A jelly cube above a floor. Its sliders are Blender's own but for what is given."""
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.frame_end = end
    if floor:
        bpy.ops.mesh.primitive_plane_add(size=10 * size)
        bpy.context.object.modifiers.new('Collision', 'COLLISION')
        bpy.context.object.name = 'Floor'
    obj = block('Jelly', n, size, (0, 0, z), end, **sliders)
    return scene, obj, soft.modifier(obj)


def block(name, n, size, at, end, **sliders):
    bpy.ops.mesh.primitive_cube_add(size=size, location=at)
    obj = bpy.context.object
    obj.name = name
    if n > 1: # Blender cuts once at least
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.subdivide(number_cuts=n - 1)
        bpy.ops.object.mode_set(mode='OBJECT')
    mod = obj.modifiers.new('Softbody', 'SOFT_BODY')
    mod.point_cache.frame_end = end
    for key, value in (dict(use_goal=False) | sliders).items():
        setattr(mod.settings, key, value)
    return obj


def volume(obj, x):
    obj.data.calc_loop_triangles()
    a, b, c = (x[[t.vertices[k] for t in obj.data.loop_triangles]] for k in range(3))
    return float(np.einsum('ij,ij->', a, np.cross(b, c))) / 6


def frames(obj, last):
    return [shown(obj, f) for f in range(1, last + 1)]


def bakes(root):
    scene, obj, mod = cube()
    count, was = len(bpy.data.objects), volume(obj, shown(obj, 1))
    obj.physika_cloth.count = True
    path = save(root, 'jelly')
    scene.frame_set(7)
    got = addon.bake_cloth(obj)
    assert got['ok'] and got['frames'] == 16 and not got['unsolved'] and got['crossed'] == 0, got
    # The modifier stays, nothing is added, and the user is left where they were.
    assert scene.frame_current == 7 and len(bpy.data.objects) == count and [m.type for m in obj.modifiers] == ['SOFT_BODY']
    c = mod.point_cache
    assert c.is_baked and not c.is_outdated and not c.use_external and c.name == '', c.info
    want = frames(obj, 16)
    share = [volume(obj, x) / was for x in want]
    # It falls, lands on the floor, is squashed and stays solid.
    assert apart(want[0], want[1]) < .02 and min(x[:, 2].min() for x in want) > 0 and min(np.ptp(x[:, 2]) for x in want) < .38, [np.ptp(x[:, 2]) for x in want]
    assert .95 < min(share) and max(share) < 1.02, share
    # The same in the file opened again.
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects['Jelly']
    assert soft.modifier(obj).point_cache.is_baked and max(map(apart, want, frames(obj, 16))) < 1e-6
    # And on disk, where the user has asked for that.
    cloth.free(obj)
    c = soft.modifier(obj).point_cache
    c.use_disk_cache = True
    addon.bake_cloth(obj)
    files = list(Path(path).with_name('blendcache_jelly').glob('*.bphys'))
    assert len(files) >= 16 and c.use_disk_cache and c.is_baked and again(*map(apart, want, frames(obj, 16))), (len(files), c.info)


def halfway(root):
    scene, obj, mod = cube(end=12)
    save(root, 'halfway')
    addon.bake_cloth(obj)
    first = frames(obj, 12)
    mod.settings.pull = mod.settings.push = .99
    scene.frame_set(8)
    addon.bake_cloth(obj, from_this_frame=True)
    second = frames(obj, 12)
    assert max(map(apart, first[:8], second[:8])) == 0 and apart(first[11], second[11]) > 1e-3, [apart(*k) for k in zip(first, second)]
    mod.settings.pull = mod.settings.push = .5
    scene.frame_set(8)
    addon.bake_cloth(obj, from_this_frame=True)
    assert again(*map(apart, first, frames(obj, 12)))
    scene.frame_set(8)
    obj.physika_cell_size = .04
    try:
        addon.bake_cloth(obj, from_this_frame=True)
    except addon.Error as exc:
        assert 'Cell Size' in str(exc) and 'Bake from the start' in str(exc), exc
    else:
        raise AssertionError("Loaded the old grid into one with other corners")
    assert again(*map(apart, first, frames(obj, 12)))


def held(root):
    """Goals: held at 1, on a spring below it, by group and as the default says, on an object that moves."""
    def hung(top, **sliders):
        scene, obj, mod = cube(end=30, n=4, floor=False, friction=20, damping=20, **sliders)
        group = obj.vertex_groups.new(name='Top')
        group.add([v.index for v in obj.data.vertices if v.co.z > .199], top, 'REPLACE')
        s = mod.settings
        s.use_goal, s.vertex_group_goal, s.goal_min, s.goal_max, s.goal_default = True, 'Top', 0, 1, 1
        obj.keyframe_insert('location', frame=1)
        obj.location.x = .3
        obj.keyframe_insert('location', frame=12)
        save(root, 'held')
        addon.bake_cloth(obj)
        x, rest = shown(obj, 30), np.array([v.co for v in obj.data.vertices]) + (.3, 0, .5)
        return (x - rest)[rest[:, 2] > .699], obj, x
    off, obj, x = hung(1)
    assert abs(off).max() < 1e-6, abs(off).max()
    assert np.ptp(x[:, 2]) > .401 # the rest of it hangs
    mean = [hung(top)[0][:, 2].mean() for top in (.9, .7)]
    # Springs of 1000 s / (1 - s) at each of the 25 points on top carry 98 kg, a kilogram for each of its points.
    for got, w in zip(mean, (.9, .7)):
        s = .5 * w ** 4
        want = -98 * 9.81 / 25 / (1000 * s / (1 - s))
        assert abs(got / want - 1) < .05, (w, got, want)


def let_go(root):
    """What is held may change in the middle of a bake, by keys and by the user who goes on: the points stay the same ones, with few faces, too."""
    def hold(obj, key, *at):
        s = soft.modifier(obj).settings
        for f, value in at:
            setattr(s, key, value)
            s.keyframe_insert(key, frame=f)
    def baked(*objs, last=12, **how):
        got = addon.bake_cloth(objs[0], **how)
        assert got['ok'] and not got['unsolved'], got
        x = [frames(o, last) for o in objs]
        for o, own in zip(objs, x):
            v = [volume(o, k) / volume(o, own[0]) for k in own]
            assert .9 < min(v) and max(v) < 1.1, (o.name, v)
        return x if len(x) > 1 else x[0]
    held = dict(use_goal=True, goal_min=0, goal_max=1, goal_default=1)
    for n in 1, 2, 3:
        # Let go, and held from the middle on: then it is where it is drawn.
        scene, obj, mod = cube(12, n, z=2, floor=False, **held)
        hold(obj, 'goal_max', (3, 1), (4, 0))
        save(root, 'let_go')
        x = baked(obj)
        assert apart(x[0], x[2]) < 1e-6 and x[2][:, 2].mean() - x[11][:, 2].mean() > .3, [k[:, 2].mean() for k in x]
        # Going on over the change, from a frame before it and from the file.
        scene.frame_set(2)
        addon.bake_cloth(obj, from_this_frame=True)
        assert again(*map(apart, x, frames(obj, 12)))
        scene, obj, mod = cube(40, n, z=4, floor=False, **held)
        hold(obj, 'goal_max', (31, 1), (32, 0))
        path = save(root, 'let_go_later')
        x = baked(obj, last=40)
        cloth.free(obj)
        w = base.Window(obj)
        w.press()
        w.until(lambda: w.job.take.done >= 2)
        w.event('ESC', 'PRESS')
        w.until(lambda: False)
        assert cloth.reach(cloth.computed(obj).point_cache) < 31, w.said
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=path)
        obj = bpy.data.objects['Jelly']
        addon.bake_cloth(obj, from_this_frame=True)
        assert again(*(off := [apart(*k) for k in zip(x, frames(obj, 40))])), off
        assert x[30][:, 2].mean() - x[39][:, 2].mean() > .3
        for low, key in (0, 'goal_max'), (.7, 'goal_max'), (0, 'goal_min'):
            scene, obj, mod = cube(12, n, z=2, floor=False, **held | dict(goal_default=key == 'goal_max'))
            hold(obj, key, (3, low), (4, 1))
            save(root, 'held_again')
            x = baked(obj)
            assert apart(x[0], x[2]) > 1e-3 and max(apart(x[0], k) for k in x[3:]) < 1e-6, [apart(x[0], k) for k in x]
        # Two at once, the one let go and the other held: each stays itself.
        scene, obj, mod = cube(12, n, z=2, floor=False, **held)
        other = block('Other', n, .4, (1, 0, 2), 12, **held)
        for o in obj, other:
            o.modifiers.new('Collision', 'COLLISION')
        hold(obj, 'goal_max', (3, 1), (4, 0))
        hold(other, 'goal_max', (3, 0), (4, 1))
        save(root, 'swapped')
        x, y = baked(obj, other)
        assert apart(x[0], x[2]) < 1e-6 and x[2][:, 2].mean() - x[11][:, 2].mean() > .3 and abs(x[11][:, 0].mean()) < .01
        assert apart(y[0], y[2]) > 1e-3 and max(apart(y[0], k) for k in y[3:]) < 1e-6
        # And by the user, who switches Goal off, or moves the object, and goes on.
        scene, obj, mod = cube(12, n, z=2, floor=False, **held)
        save(root, 'goes_on')
        x = baked(obj)
        assert max(apart(x[0], k) for k in x) < 1e-6
        scene.frame_set(5)
        mod.settings.use_goal = False
        x = baked(obj, from_this_frame=True)
        assert apart(x[0], x[4]) < 1e-6 and x[4][:, 2].mean() - x[11][:, 2].mean() > .2, [k[:, 2].mean() for k in x]
        scene.frame_set(8)
        mod.settings.use_goal, obj.location = True, (7.3, -4.1, 3.7)
        x = baked(obj, from_this_frame=True)
        assert abs(x[11].mean(0) - (7.3, -4.1, 3.7)).max() < 1e-5, x[11].mean(0)


def sliders(root):
    """What Blender's sliders make of the solid, and what is given instead of them."""
    def made(change=lambda o, s: None, size=.4, scale=1, n=4):
        scene, obj, mod = cube(n=n, size=size / scale, floor=False)
        if scale != 1:
            scene.unit_settings.scale_length = scale
        change(obj, mod.settings)
        read = cloth.Read(bpy.context, [obj])
        try:
            q, motion = read.frame(1)
        finally:
            read.close()
        return q['solid'][0], q, motion

    def near(a, b, off=1e-6):
        assert abs(a / b - 1) < off, (a, b)
    first, q, motion = made()
    # .3 kg a square metre of skin, and Blender's net of 1000 points, however finely it is drawn.
    near(first['density'], .3 * 6 / .4)
    compact = (6 ** 3 / (36 * np.pi) / 3.5) ** 2 # a cube's
    near(first['young'], 400 * (6 * .4 ** 2 / 1000) ** .5 * first['density'], 1e-4)
    near(made(n=8)[0]['density'], first['density'], 1e-4)
    near(made(n=8)[0]['young'], first['young'], 1e-4)
    near(made(lambda o, s: setattr(s, 'bend', 2))[0]['young'] / first['young'], 1 + 8 * compact / .4, 1e-3)
    near(made(lambda o, s: (setattr(s, 'bend', 1), setattr(s, 'shear', 1), setattr(s, 'use_stiff_quads', True)))[0]['young'] / first['young'], 1 + 13 * compact / .4, 1e-3)
    firmer = [made(lambda o, s: (setattr(s, 'bend', b), setattr(s, 'use_stiff_quads', q > 0), setattr(s, 'shear', q)))[0]['young'] for b, q in ((0, 0), (.02, 0), (.1, 0), (.1, .3), (.1, 1), (1, 1))]
    assert (np.diff(firmer) > 1e-3 * firmer[0]).all(), firmer # no slider does nothing
    near(made(lambda o, s: setattr(o, 'physika_density', 45))[0]['young'] / first['young'], 10, 1e-4) # hangs as far, ten times as heavy
    assert .48 < first['poisson'] <= .49 and made(lambda o, s: (setattr(s, 'pull', .98), setattr(s, 'push', .98), setattr(s, 'bend', 10)))[0]['poisson'] < .47 and q['hold'] is None and motion['gravity'][2] < -9.8
    near(made(lambda o, s: setattr(s, 'mass', 2))[0]['density'] / first['density'], 2)
    near(made(lambda o, s: setattr(s, 'pull', .9))[0]['young'] / first['young'], (9 + 1) / 2)
    group = lambda w, key: lambda o, s: (o.vertex_groups.new(name='G').add(range(98), w, 'REPLACE'), setattr(s, key, 'G'))
    near(made(group(.5, 'vertex_group_spring'))[0]['young'] / first['young'], 1 / 16)
    near(made(group(.5, 'vertex_group_mass'))[0]['density'] / first['density'], .5)
    # Held at a point it is what it was; held all over, a compact one gives way to Goal.
    goal = lambda k: lambda o, s: (o.vertex_groups.new(name='G').add(range(k), 1, 'REPLACE'), setattr(s, 'use_goal', True), setattr(s, 'goal_default', 1), setattr(s, 'vertex_group_goal', 'G'))
    near(made(goal(1))[0]['young'], first['young'], .03)
    near(made(goal(98))[0]['young'] / first['young'], compact / .4, 1e-3)
    # A rope is as firm however it is cut and wherever it lies, two of them as one; a plate has nothing of that.
    def firm(size, cuts, count=1, turn=0):
        bpy.ops.wm.read_homefile(use_empty=True)
        for k in range(count):
            bpy.ops.mesh.primitive_cube_add(size=1, location=(0, k, 0), rotation=(0, turn, turn))
            bpy.context.object.scale = size
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.subdivide(number_cuts=cuts)
            bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='SELECT')
        if count > 1:
            bpy.ops.object.join()
        bpy.context.object.modifiers.new('Softbody', 'SOFT_BODY').settings.use_goal = False
        read = cloth.Read(bpy.context, [bpy.context.object])
        try:
            solid = read.frame(1)[0]['solid'][0]
        finally:
            read.close()
        area = 2 * (size[0] * size[1] + size[1] * size[2] + size[2] * size[0])
        return solid['young'] / solid['density'] / 1000 / (count * area / 1000) ** .5
    rope = firm((2, .04, .04), 3)
    assert 5 < rope < 9, rope
    near(firm((2, .04, .04), 9), rope, 1e-3)
    near(firm((2, .04, .04), 3, turn=.7), rope, 1e-3)
    near(firm((2, .04, .04), 3, count=2) * 2 ** .5, rope, 1e-3)
    near(firm((1, 1, .02), 3), 1.42, 1e-3)
    # What is joined in one mesh is what it is alone. What overlaps, as eyes in a head, is one.
    def joined(*things):
        bpy.ops.wm.read_homefile(use_empty=True)
        for size, at in things:
            bpy.ops.mesh.primitive_cube_add(size=1, location=(at, 0, 0))
            bpy.context.object.scale = size
        bpy.ops.object.select_all(action='SELECT')
        if len(things) > 1:
            bpy.ops.object.join()
        bpy.context.object.modifiers.new('Softbody', 'SOFT_BODY').settings.use_goal = False
        read = cloth.Read(bpy.context, [bpy.context.object])
        try:
            q = read.frame(1)[0]
        finally:
            read.close()
        return [(k['young'], k['density']) for k in q['solid']], q['solid_of'].reshape(-1, 12)
    box, rod = ((.4, .4, .4), 0), ((.04, .04, 2), 2)
    alone = [joined(k)[0][0] for k in (box, rod)]
    got, of = joined(box, rod, (box[0], 4)) # Blender joins them in an order of its own
    got.sort()
    assert np.allclose(got, alone, rtol=1e-3) and sorted(of.tolist()) == [[k] * 12 for k in (0, 0, 1)], (got, alone, of)
    assert len(joined(box, (box[0], .2))[0]) == 1
    given = made(lambda o, s: (setattr(o, 'physika_young', 5000), setattr(o, 'physika_poisson', .2), setattr(o, 'physika_density', 30)))[0]
    assert [round(given[k], 6) for k in ('young', 'poisson', 'density')] == [5000, .2, 30], given
    # The same jelly drawn in centimetres.
    small = made(scale=.01)
    near(small[0]['density'], first['density'], 1e-4)
    near(np.ptp(small[1]['rest'][:, 0]), np.ptp(q['rest'][:, 0]), 1e-4)
    near(made(lambda o, s: setattr(o, 'physika_cell_size', 2), scale=.01)[0]['size'], .02)
    short = made(lambda o, s: setattr(s, 'spring_length', 80)) # the same shape and weight, and .8 the size at rest
    assert short[0]['density'] == first['density'] and np.array_equal(short[1]['rest'], q['rest']) and set(short[1]['shrink']) == {.8}
    for given in False, True: # Blender's Distances: half of it is the body's
        def floored(o, s):
            bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, -1))
            bpy.context.object.modifiers.new('Collision', 'COLLISION')
            bpy.context.object.collision.thickness_outer = .02
            o.physika_cloth.distance = given
        assert abs(made(floored)[1]['body_thickness'] - .04 * given) < 1e-6
    # The number in the panel is the library's own: given or not, it does the same.
    ends = []
    for given in False, True:
        scene, obj, mod = cube(end=10, n=4, z=.25)
        if given:
            obj.physika_poisson = obj.physika_poisson
        save(root, 'poisson')
        addon.bake_cloth(obj)
        ends.append(shown(obj, 10))
    assert again(apart(*ends))


def springs_shrink(root):
    scene, obj, mod = cube(end=30, n=4, floor=False, spring_length=80, damping=10, friction=20)
    scene.gravity = 0, 0, 0
    save(root, 'shrinks')
    addon.bake_cloth(obj)
    x = frames(obj, 30)
    was = volume(obj, x[0])
    assert abs(was / .4 ** 3 - 1) < 1e-5 and abs(volume(obj, x[-1]) / was - .8 ** 3) < .01, volume(obj, x[-1]) / was


def keyed(root):
    """Sliders with keyframes: it goes on with the new ones."""
    scene, obj, mod = cube(end=14, n=4, z=.22)
    save(root, 'plain')
    addon.bake_cloth(obj)
    first = frames(obj, 14)
    s = mod.settings
    for f, k in (6, .5), (7, .1):
        s.pull = s.push = k
        s.keyframe_insert('pull', frame=f)
        s.keyframe_insert('push', frame=f)
    got = addon.bake_cloth(obj)
    second = frames(obj, 14)
    assert again(*map(apart, first[:6], second[:6])) and np.ptp(second[13][:, 2]) < np.ptp(first[13][:, 2]) - .01 and not got['unsolved'], got


def windy(root):
    """Wind and a force from a point, against Blender's own soft body. At its frame rate, or it isn't the same time."""
    for kind, turn in ('WIND', .7), ('FORCE', 0):
        scene, obj, mod = cube(end=8, n=4, floor=False, friction=2, pull=.99, push=.99)
        base.blenders_time()
        scene.gravity = 0, 0, -2
        bpy.ops.object.effector_add(type=kind, location=(0, -4, -3), rotation=(turn, 0, 0))
        bpy.context.object.field.strength = 5
        bpy.context.object.field.flow = .3 if kind == 'WIND' else 0
        save(root, 'windy')
        theirs = [x.mean(0) for x in frames(obj, 8)]
        addon.bake_cloth(obj)
        ours = [x.mean(0) for x in frames(obj, 8)]
        way = np.linalg.norm(theirs[-1] - theirs[0])
        assert way > .1 and np.linalg.norm(ours[-1] - theirs[-1]) < .03 * way, (kind, theirs[-1] - theirs[0], ours[-1] - ours[0])


def paired(root):
    """Two solids and a cloth that heed each other are one computation: the lower one is pressed, the cloth lies on top."""
    end = 16
    scene, low, mod = cube(end=end, z=.21)
    save(root, 'alone')
    addon.bake_cloth(low)
    middle = np.linalg.norm(shown(low, 1) - (0, 0, .41), axis=1).argmin()
    alone = np.mean([x[middle, 2] for x in frames(low, end)[10:]])
    cloth.free(low)
    top = block('Top', 3, .3, (.02, 0, .57), end)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10, size=.8, location=(0, 0, .75))
    sheet = bpy.context.object
    sheet.name = 'Sheet'
    addon.cloth(sheet)
    cloth.modifier(sheet).point_cache.frame_end = end
    objs = low, top, sheet
    for o in objs:
        o.modifiers.new('Collision', 'COLLISION')
    assert set(cloth.together(bpy.context, low)) == set(objs)
    sheet.physika_cloth.count = True
    save(root, 'paired')
    got = addon.bake_cloth(top)
    assert set(got['objects']) == {'Jelly', 'Top', 'Sheet'} and all(cloth.computed(o).point_cache.is_baked for o in objs) and got['crossed'] == 0, got
    a, b, c = (shown(o, end) for o in objs)
    pressed = np.mean([x[middle, 2] for x in frames(low, end)[10:]])
    assert pressed < alone - .005 and a[:, 2].min() > 0, (pressed, alone)
    assert b[:, 2].min() > a[middle, 2] - .03 and c[:, 2].max() > b[:, 2].max() and c[:, 2].min() < b[:, 2].max() - .05, (b[:, 2].min(), c[:, 2].min(), c[:, 2].max())
    # A solid that nobody heeds is a body to the cloth, and nothing pushes it.
    mod.settings.collision_collection = bpy.data.collections.new('Nobody')
    assert cloth.together(bpy.context, low) == [low] and set(cloth.together(bpy.context, top)) == {top, sheet}


def which(root):
    """What is solid, what is a net of springs."""
    scene, obj, mod = cube(end=4)
    assert soft.solid(obj) and cloth.computed(obj) == mod
    obj.physika_model = 'springs'
    assert not soft.solid(obj) and cloth.computed(obj) == mod
    obj.physika_model = 'volumetric'
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=.5, location=(0, 0, 1))
    sheet = bpy.context.object
    sheet.modifiers.new('Softbody', 'SOFT_BODY').point_cache.frame_end = 4
    assert not soft.solid(sheet) and cloth.computed(sheet)
    # As soon as its hole is closed it is a solid.
    b = bmesh.new()
    b.from_mesh(sheet.data)
    b.verts.ensure_lookup_table()
    tip = b.verts.new((0, 0, .2))
    for e in [e for e in b.edges if e.is_boundary]:
        b.faces.new((*e.verts, tip))
    b.to_mesh(sheet.data)
    b.free()
    assert soft.solid(sheet)
    # A rope of edges alone has no inside.
    mesh = bpy.data.meshes.new('Rope')
    mesh.from_pydata([(0, 0, k / 10) for k in range(9)], [(k, k + 1) for k in range(8)], [])
    rope = bpy.data.objects.new('Rope', mesh)
    scene.collection.objects.link(rope)
    rope.modifiers.new('Softbody', 'SOFT_BODY')
    assert not soft.solid(rope)


def net(name, points, edges=(), faces=(), end=16, at=(0, 0, 0), **sliders):
    """A Soft Body of springs. Its sliders are Blender's own but for what is given."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, edges, faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.location = at
    mod = obj.modifiers.new('Softbody', 'SOFT_BODY')
    mod.point_cache.frame_end = end
    for key, value in (dict(use_goal=False) | sliders).items():
        setattr(mod.settings, key, value)
    return obj


def woven(n, size):
    """Points and faces of a square of n x n points."""
    return ([(size * (i / (n - 1) - .5), size * (j / (n - 1) - .5), 0) for j in range(n) for i in range(n)], (),
            [(j * n + i, j * n + i + 1, j * n + n + i + 1, j * n + n + i) for j in range(n - 1) for i in range(n - 1)])


def chain(n, step):
    return [(i * step, 0, 0) for i in range(n)], [(i, i + 1) for i in range(n - 1)]


def alike(root):
    """A net does what it does in Blender, one slider after another. Blender computes with small steps here."""
    tight = dict(error_threshold=.001, step_min=50, step_max=300, friction=.04, mass=.1, damping=5, pull=.7, push=.7, use_self_collision=False)
    held = dict(use_goal=True, goal_min=0, goal_max=1, goal_default=1, goal_spring=.9, goal_friction=0)
    side = lambda x: float(x[0] < -.499)
    for name, share, given in (
            ('bend', .01, dict(goal=side, bend=1)), ('stiff quads', .01, dict(goal=side, use_stiff_quads=True, shear=.5)), ('push', .01, dict(goal=side, push=.1)),
            ('friction', .01, dict(goal=side, friction=5)), ('mass', .01, dict(goal=side, mass=lambda x: .3 + .7 * (x[1] > 0))),
            ('springs', .01, dict(goal=side, spring=lambda x: .5 + .5 * (x[1] > 0))), ('scale', .01, dict(goal=side, scale=2)),
            ('speed', .02, dict(goal=side, speed=2)), ('goal damping', .01, dict(goal=lambda x: .6, goal_friction=5, move=1)),
            # Our wind on a net is some 8 % weaker. It lifts against the weight here, which makes more of that.
            ('wind', .15, dict(goal=side, friction=.2, wind=2)), ('aero', .1, dict(goal=side, aero=300)), ('wire', .01, dict(goal=side, bend=2, wire=True))):
        bpy.ops.wm.read_homefile(use_empty=True)
        scene, end = bpy.context.scene, 20
        scene.frame_end = end
        base.blenders_time()
        groups = {k: given.pop(k, None) for k in ('goal', 'mass' if callable(given.get('mass')) else 'none', 'spring')}
        scale, move, wind, wire = (given.pop(k, 0) for k in ('scale', 'move', 'wind', 'wire'))
        parts = ([(x - .5, 0, 0) for x in np.linspace(0, 1, 6)], [(i, i + 1) for i in range(5)]) if wire else woven(6, 1)
        obj = net('Net', *parts, end=end, **tight | held | given)
        obj.scale = (scale or 1,) * 3
        for key, w in groups.items():
            if w:
                group = obj.vertex_groups.new(name=key)
                for i, x in enumerate(parts[0]):
                    group.add([i], w(x), 'REPLACE')
                setattr(obj.modifiers[0].settings, 'vertex_group_' + key, key)
        if move:
            obj.keyframe_insert('location', frame=1)
            obj.location.x = move
            obj.keyframe_insert('location', frame=end)
        if wind:
            bpy.ops.object.effector_add(type='WIND', location=(0, 0, -3))
            bpy.context.object.field.strength = wind
        want = np.array(frames(obj, end))
        save(root, 'alike')
        addon.bake_cloth(obj)
        got = np.array(frames(obj, end))
        off = np.linalg.norm(got - want, axis=2).max() / np.linalg.norm(want - want[0], axis=2).max()
        print(f'     {name}: {100 * off:.2f} % of the way', flush=True)
        assert off < share, (name, off)


def nets(root):
    """A net, a wire and loose points fall on a body and each other, with cloth and a solid, and nothing crosses."""
    scene, jelly, mod = cube(end=14, n=3, z=.25)
    ball = net('Ring', [(.3 * np.cos(a), .3 * np.sin(a), 0) for a in np.linspace(0, 2 * np.pi, 16, False)], [(i, (i + 1) % 16) for i in range(16)], end=14, at=(.05, 0, .52), mass=.01, bend=1)
    sheet = net('Net', *woven(9, .7), end=14, at=(0, .03, .56), mass=.004, bend=.5)
    drops = net('Drops', [(.1 * i, .07 * j, 0) for i in range(-1, 2) for j in range(-1, 2)], end=14, at=(.013, .021, .6), mass=.01)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10, size=.8, location=(0, 0, .64))
    top = bpy.context.object
    addon.cloth(top)
    cloth.modifier(top).point_cache.frame_end = 14
    objs = [jelly, ball, sheet, drops, top]
    for o in objs:
        o.modifiers.new('Collision', 'COLLISION')
    top.physika_cloth.count = True
    save(root, 'nets')
    got = addon.bake_cloth(sheet)
    assert len(got['objects']) == 5 and got['crossed'] == 0 and not got['unsolved'], got
    x = [shown(o, 14) for o in objs]
    assert min(k[:, 2].min() for k in x) > 0 and x[4][:, 2].max() > x[0][:, 2].max(), [(k[:, 2].min(), k[:, 2].max()) for k in x]
    middle = [np.abs(k[:, :2]).max(1) < .15 for k in x]
    assert x[2][middle[2], 2].min() > x[0][:, 2].max() - .06, (x[2][middle[2], 2].min(), x[0][:, 2].max())
    # A closed mesh as springs is empty: it falls in on itself, still without crossing.
    scene, obj, mod = cube(end=24, n=4, z=.25, mass=.02)
    obj.physika_model, obj.physika_cloth.count = 'springs', True
    save(root, 'empty')
    got = addon.bake_cloth(obj)
    end = shown(obj, 24)
    assert got['crossed'] == 0 and volume(obj, end) < .8 * volume(obj, shown(obj, 1)) and end[:, 2].min() > 0, (got, volume(obj, end))


def springs(root):
    """Springs that come and go while it is baked or before it goes on, one without length, and a net that another file owns."""
    line = [(0, 0, 0), (.1, 0, 0), (.2, 0, 0), (.2, 0, 0)], [(0, 1), (1, 2), (2, 3)] # the last edge has no length
    def hung(end=14):
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.context.scene.frame_end = end
        obj = net('Wire', *line, end=end, at=(0, 0, 1), use_goal=True, goal_min=0, goal_max=1, goal_default=1, mass=.1, bend=0)
        obj.vertex_groups.new(name='Top').add([0], 1, 'REPLACE')
        obj.modifiers[0].settings.vertex_group_goal = 'Top'
        return obj, obj.modifiers[0].settings
    obj, s = hung()
    s.keyframe_insert('bend', frame=6)
    s.bend = 5
    s.keyframe_insert('bend', frame=7)
    save(root, 'keyed')
    assert not addon.bake_cloth(obj)['unsolved']
    obj, s = hung()
    save(root, 'edges')
    addon.bake_cloth(obj)
    first = frames(obj, 14)
    for on in False, True: # let go, and caught again
        s.use_edges = obj.physika_cloth.edges = on # it is baked: see cloth.sprung
        bpy.context.scene.frame_set(8 if not on else 11)
        addon.bake_cloth(obj, from_this_frame=True)
        now = frames(obj, 14)
        assert max(map(apart, first[:8], now[:8])) == 0 and now[10][1, 2] < first[10][1, 2] - .02, (now[10], first[10])
    # A sheet that is linked from another file moves nothing here, and stops nothing.
    bpy.ops.wm.read_homefile(use_empty=True)
    far = net('Far', *woven(4, .4), at=(0, 0, .3))
    far.modifiers.new('Collision', 'COLLISION')
    path = root / 'far.blend'
    bpy.data.libraries.write(str(path), {far})
    bpy.ops.wm.read_homefile(use_empty=True)
    with bpy.data.libraries.load(str(path), link=True) as (_, to):
        to.objects = ['Far']
    bpy.context.collection.objects.link(to.objects[0])
    near = net('Near', *woven(4, .4), end=6, at=(0, 0, .5))
    near.modifiers.new('Collision', 'COLLISION')
    bpy.context.scene.frame_end = 6
    save(root, 'linked')
    assert addon.bake_cloth(near)['objects'] == ['Near']


def monkey(root):
    """Blender's own: open at the eyes, eyes that are only half balls inside, and here a whisker and a loose point, too."""
    bpy.ops.wm.read_homefile(use_empty=True)
    scene, end = bpy.context.scene, 6
    scene.frame_end = end
    bpy.ops.mesh.primitive_plane_add(size=5)
    bpy.context.object.modifiers.new('Collision', 'COLLISION')
    bpy.ops.mesh.primitive_monkey_add(size=.5, location=(0, 0, .32))
    obj = bpy.context.object
    bpy.ops.object.transform_apply(location=False)
    n, low = len(obj.data.vertices), min(range(len(obj.data.vertices)), key=lambda i: obj.data.vertices[i].co.y)
    obj.data.vertices.add(3)
    for i in range(3):
        obj.data.vertices[n + i].co = obj.data.vertices[low].co + Vector((.02, -.05, 0)) * (i + 1)
    obj.data.edges.add(2)
    obj.data.edges[-2].vertices, obj.data.edges[-1].vertices = (low, n), (n, n + 1)
    mod = obj.modifiers.new('Softbody', 'SOFT_BODY')
    mod.settings.use_goal, mod.settings.mass, mod.point_cache.frame_end = False, .3, end
    obj.physika_cloth.count = True
    save(root, 'monkey')
    assert soft.solid(obj)
    got = addon.bake_cloth(obj)
    was, x = shown(obj, 1), shown(obj, end)
    # The head keeps its size, its eyes stay in it, the whisker stays on it and the point falls by itself.
    assert not got['unsolved'] and x[:, 2].min() > 0, got
    assert np.ptp(x[:n], axis=0).min() > .8 * np.ptp(was[:n], axis=0).min(), (np.ptp(was[:n], axis=0), np.ptp(x[:n], axis=0))
    assert abs(np.linalg.norm(x[n] - x[low]) / np.linalg.norm(was[n] - was[low]) - 1) < .1 and x[n + 2, 2] < max(.01, was[n + 2, 2] - .1), (was[n:], x[n:])


def turned(root):
    """Faces that look the wrong way make no difference."""
    ends = []
    for wrong in False, True:
        scene, obj, mod = cube(end=8, n=4, z=.22)
        if wrong:
            for p in list(obj.data.polygons)[::3]:
                p.flip()
        save(root, 'turned')
        addon.bake_cloth(obj)
        ends.append(shown(obj, 8))
    assert apart(*ends) < 1e-3, apart(*ends)


def pressed(root):
    """The button: the panel, a bake that is stopped, and going on from there."""
    scene, obj, mod = cube(end=40, n=12)
    save(root, 'pressed')
    w = base.Window(obj, panel.draw)
    cloth.library().trouble = ''
    first = ['physika.bake_soft', 'closed', 'Physika', 'Compute while Playing', "Blender's Distances", 'Self, Edge, Face Collision: always on', 'Material Model', 'Cell Size']
    assert w.draw() == [*first, "Set by a measured value:", 'Stiffness', 'Volume', 'Density'], w.lines
    obj.physika_young = 9000
    assert w.draw() == [*first, 'Stiffness (Pa)', 'physika.material_value', "Set by a measured value:", 'Volume', 'Density'], w.lines
    w.press()
    assert w.until(lambda: w.job.take and w.job.take.done >= 5) in {'PASS_THROUGH', 'RUNNING_MODAL'}
    assert w.event('ESC', 'PRESS') == 'RUNNING_MODAL' and w.until(lambda: False) == 'FINISHED' and cloth.job is None and not w.timers
    done = w.job.take.done
    before = frames(obj, done)
    assert 5 <= done < 40 and mod.point_cache.is_baked and apart(before[0], before[-1]) > .01
    scene.frame_set(done - 1)
    assert w.draw()[1] == f'Go On from Frame {done - 1}'
    mod.point_cache.frame_end = scene.frame_end = done + 3
    w.press(True)
    assert w.until(lambda: False) == 'FINISHED' and (w.said[-1][0] == 'INFO' or 'not exact' in w.said[-1][1]) and w.job.take.done == done + 3, w.said
    assert again(*map(apart, before, frames(obj, done)))
    # As an operator, and undone.
    bpy.context.view_layer.objects.active = obj
    bpy.ops.ed.undo_push(message='start')
    assert bpy.ops.physika.bake_soft() == {'FINISHED'}
    assert bpy.ops.physika.material_value(key='physika_young') == {'FINISHED'} and not obj.is_property_set('physika_young')


def capped(root):
    """A cylinder has ends of many corners. What is done for the drawing once it is baked fits there, and never costs the bake."""
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.context.scene.frame_end = 5
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=.2, depth=.3, location=(0, 0, 1))
    obj = bpy.context.object
    mod = obj.modifiers.new('Softbody', 'SOFT_BODY')
    mod.point_cache.frame_end, mod.settings.use_goal = 5, False
    judge, cut, take = cloth.Take.judge, cloth.cut_at, cloth.Take
    try:
        take.judge = lambda self, *_: self.folded.setdefault(0, self.stands) # as if a quad was bent far
        assert addon.bake_cloth(obj)['ok'] and mod.point_cache.is_baked
        assert [m.type for m in obj.modifiers] == ['SOFT_BODY', 'TRIANGULATE'], list(obj.modifiers)
        cloth.free(obj)
        cloth.restack()

        def broken(*_, **__):
            raise RuntimeError('Not there')
        cloth.cut_at = broken
        assert addon.bake_cloth(obj)['ok'] and mod.point_cache.is_baked and cloth.job is None and [m.type for m in obj.modifiers] == ['SOFT_BODY']
    finally:
        take.judge, cloth.cut_at = judge, cut
    assert apart(shown(obj, 1), shown(obj, 5)) > .01


def pieces(root):
    """Two cubes in one mesh, one of them inside out, a hollow one, a loose edge and a point alone: as Blender takes them."""
    scene, obj, mod = cube(end=10, n=3, floor=False)
    old = obj.data
    points, n = np.array([v.co for v in old.vertices]), len(old.vertices)
    faces = [tuple(p.vertices) for p in old.polygons]
    mesh = bpy.data.meshes.new('Several')
    mesh.from_pydata([*points, *(points + (1, 0, 0)), (.2, .2, .5), (2, 0, 0)], [(int(np.argmax(points @ (1, 1, 1))), 2 * n)],
                     faces + [tuple(n + k for k in f[::-1]) for f in faces])
    obj.data = mesh
    save(root, 'pieces')
    got = addon.bake_cloth(obj)
    assert got['ok'] and not got['unsolved'], got
    a, b = shown(obj, 1), shown(obj, 10)
    fall = a[:, 2] - b[:, 2]
    assert abs(fall - fall[-1]).max() < .02 and fall[-1] > .3, fall # all of it falls alike
    for part in (slice(0, n), slice(n, 2 * n)):
        assert abs(np.ptp(b[part], 0) - np.ptp(a[part], 0)).max() < .01


def plays(root):
    """Computed as the timeline plays: the same as the bake."""
    scene, obj, mod = cube(end=10, n=4, z=.25)
    save(root, 'plays')
    addon.bake_cloth(obj)
    want = frames(obj, 10)
    cloth.free(obj)
    obj.physika_cloth.live = True
    scene.frame_set(1)
    addon.cloth_panel._play(scene)
    got = []
    for f in range(1, 11):
        scene.frame_set(f)
        e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        got.append(np.array([e.matrix_world @ v.co for v in e.to_mesh().vertices]))
    addon.cloth_panel._rest(scene)
    assert not cloth.lives[0].wrong and again(*(apart(*k) for k in zip(want[1:], got[1:]))), cloth.lives[0].wrong
    scene.frame_set(6)
    obj.physika_cell_size = .04
    addon.cloth_panel._play(scene)
    scene.frame_set(7)
    addon.cloth_panel._rest(scene)
    assert not cloth.lives[0].wrong and cloth.lives[0].take is None, cloth.lives[0].wrong


def lettered(root):
    """Blender lets texts and curves be soft, too. The panel offers to make a mesh of them, with all that was set."""
    for kind in 'FONT', 'CURVE':
        bpy.ops.wm.read_homefile(use_empty=True)
        if kind == 'FONT':
            bpy.ops.object.text_add(location=(0, 0, 1))
        else:
            bpy.ops.curve.primitive_bezier_circle_add(location=(0, 0, 1))
            bpy.context.object.data.dimensions = '2D'
        obj = bpy.context.object
        obj.data.extrude = .1
        obj.modifiers.new('Softbody', 'SOFT_BODY')
        obj.modifiers.new('Edges', 'EDGE_SPLIT').split_angle = .5
        mod = obj.modifiers['Softbody']
        mod.point_cache.frame_end, mod.settings.pull, mod.settings.use_goal, mod.settings.effector_weights.gravity = 5, .77, False, .4
        mod.settings.keyframe_insert('mass', frame=1)
        bpy.ops.object.empty_add()
        other = bpy.context.object
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        w = base.Window(obj, panel.draw)
        word = 'text' if kind == 'FONT' else 'curve'
        assert w.draw() == [f'Physika bakes meshes. Make a mesh of this {word} first, then bake it', 'physika.to_mesh'], w.lines
        count = len(bpy.data.objects)
        assert bpy.ops.physika.to_mesh() == {'FINISHED'} and obj.type == 'MESH' and len(bpy.data.objects) == count
        assert bpy.context.object == obj and set(bpy.context.selected_objects) == {obj, other}
        mod = soft.modifier(obj)
        assert [m.name for m in obj.modifiers] == ['Softbody', 'Edges'] and abs(obj.modifiers['Edges'].split_angle - .5) < 1e-6, [(m.name, m.type) for m in obj.modifiers]
        assert (mod.point_cache.frame_end, round(mod.settings.pull, 2), round(mod.settings.effector_weights.gravity, 2), mod.settings.use_goal) == (5, .77, .4, False)
        assert obj.animation_data.action and w.draw()[0] == 'physika.bake_soft', w.lines
        save(root, word)
        got = addon.bake_cloth(obj)
        assert got['frames'] == 5 and frames(obj, 5)[-1][:, 2].mean() < frames(obj, 5)[0][:, 2].mean() - .001, got
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.object.add(type='LATTICE')
    bpy.context.object.modifiers.new('Softbody', 'SOFT_BODY')
    assert "Blender's own Bake" in base.Window(bpy.context.object, panel.draw).draw()[0]


def teeth(root):
    """The sides that a Solidify draws are judged at the size of the object, mirrored ones as well: a cut only where one is folded past a right angle."""
    for scale in (1, 1, 1), (.1, .1, .1), (-1, 1, 1), (.1, -.1, .1):
        # The second side is folded by 114 degrees, by less than the first, and by a little more: in the world's lengths that one would look like 114 at a tenth.
        for fold, thick, many in (-70, .06, 1), (70, .06, 0), (-70, .006, 0):
            scene, obj, sheet = base.held(fold, thick, -1, scale)
            obj.modifiers.remove(sheet)
            mod = obj.modifiers.new('Softbody', 'SOFT_BODY') # Blender puts it in front of the Solidify
            assert [m.type for m in obj.modifiers] == ['SOFT_BODY', 'SOLIDIFY']
            mod.point_cache.frame_end = 12
            s = mod.settings
            s.use_goal, s.vertex_group_goal, s.goal_min, s.goal_max, s.goal_default = True, 'Pin', 0, 1, 1
            save(root, 'teeth')
            addon.bake_cloth(obj)
            known, n, wrong = {frozenset(t) for t in list(cloth.takes.values())[-1].read[0][0]['triangle'].tolist()}, len(obj.data.vertices), 0
            for f in range(1, 13):
                scene.frame_set(f)
                e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                mesh = e.to_mesh()
                mesh.calc_loop_triangles()
                some = [frozenset(k % n for k in t.vertices) for t in mesh.loop_triangles]
                wrong += sum(len(k) == 3 and k not in known for k in some) # its rim has faces of its own
                e.to_mesh_clear()
            assert len(cloth.cuts_of(obj)) == many and not wrong, (scale, fold, thick, list(obj.modifiers), wrong)


def foam(root):
    """The automatic grid misses the neck, but every skin point can still hang on a block."""
    scene, obj, mod = cube(end=2, n=1, floor=False)
    obj.name = 'Foam prop'
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=8, use_grid_fill=True)
    along = [e for e in bm.edges if abs(e.verts[0].co.x - e.verts[1].co.x) > .05]
    bmesh.ops.subdivide_edges(bm, edges=along, cuts=1, use_grid_fill=True)
    for v in bm.verts:
        i = round((v.co.x + .5) * 18)
        if 7 < i < 11:
            v.co = ((i - 9) * .05, .006 * v.co.y, .006 * v.co.z)
        else:
            v.co.x = -.5 + i * .45 / 7 if i <= 7 else .5 - (18 - i) * .45 / 7
    bm.to_mesh(obj.data)
    bm.free()
    block('Left', 3, .4, (-2, 0, 0), 2)
    block('Right', 3, .4, (2, 0, 0), 2)
    save(root, 'foam')
    got = addon.bake_cloth(obj)
    assert got['frames'] == 2 and got['loose'] == ['Foam prop'], got
    warning = cloth.doubted(mod.point_cache)
    assert 'Foam prop' in warning and 'Cell Size' in warning, warning
    assert warning in addon.cloth_panel.told(2, got['seconds'], got['device'], got['why'], loose=got['loose'])


def refused(root):
    def no(text, change, **sliders):
        scene, obj, mod = cube(end=4, n=2, **sliders)
        save(root, 'refused')
        change(obj, mod.settings)
        count = len(bpy.data.objects)
        try:
            addon.bake_cloth(obj)
        except addon.Error as exc:
            assert text in str(exc), exc
        else:
            raise AssertionError(f'Accepted: {text}')
        assert cloth.job is None and len(bpy.data.objects) == count and not obj.hide_viewport
    no("doesn't know physika_strength", lambda o, s: o.vertex_groups.new(name='physika_strength'))
    no('two frames', lambda o, s: setattr(soft.modifier(o).point_cache, 'frame_end', 1))
    no('Jelly — Cell Size 0.003 m', lambda o, s: setattr(o, 'physika_cell_size', .003), size=1, floor=False)

    def thin(obj, settings):
        obj.name = 'Rubber handle'
        # The automatic grid reaches the middle from either block. At
        # 4 cm the neck is still missed and the middle is out of reach.
        obj.physika_cell_size = .04
        bm = bmesh.new()
        for x, size in ((-.325, (.35, .5, .5)), (.325, (.35, .5, .5)), (0, (.4, .001, .001))):
            for v in bmesh.ops.create_cube(bm, size=1)['verts']:
                v.co = (x + size[0] * v.co.x, size[1] * v.co.y, size[2] * v.co.z)
        bm.to_mesh(obj.data)
        bm.free()
    no('Rubber handle', thin)


TESTS = bakes, halfway, held, let_go, sliders, springs_shrink, keyed, windy, paired, which, turned, alike, nets, springs, monkey, pressed, capped, pieces, lettered, plays, teeth, foam, refused

if __name__ == '__main__':
    names = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    assert set(names) <= {t.__name__ for t in TESTS}, names
    devices = base.half(cloth.library().devices)
    cloth.chosen = lambda: base.device
    with TemporaryDirectory() as folder:
        for base.device in reversed(devices): # the processor first, then the cards
            for test in TESTS:
                if names and test.__name__ not in names:
                    continue
                t = time.time()
                test(Path(folder))
                print(f'PASS soft {test.__name__} on {base.device} {time.time() - t:.1f} s', flush=True)
    print('PASS soft suite', flush=True)
