# SPDX-License-Identifier: GPL-3.0-or-later
"""Particle hair through the add-on: as it is installed, or with PHYSIKA_ADDON=folder PHYSIKA_CLOTH=library. blender -b --factory-startup --python-exit-code 1 -P test_strands.py"""
import importlib
import math
import os
import struct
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

np.set_printoptions(linewidth=300, precision=2)

if os.environ.get('PHYSIKA_ADDON'):
    sys.path.insert(0, os.environ['PHYSIKA_ADDON'])
physika = importlib.import_module('physika' if os.environ.get('PHYSIKA_ADDON') else 'bl_ext.user_default.physika')

if not hasattr(bpy.types.ParticleSettings, 'physika_hair'):
    physika.register()
strands = importlib.import_module(physika.__name__ + '.strands')

cloth = strands.cloth # physika.cloth is the public function

scratch = tempfile.TemporaryDirectory()
work, bad, done = Path(scratch.name), 0, []
drop = strands.Locks.drop
strands.Locks.drop = lambda take: done.append(take) # keep what the solver wrote, to compare


def check(name, ok, *more):
    global bad
    bad += not ok
    print('ok    ' if ok else 'FAILED', name, *more, flush=True)


def scene(name, disk=False, frames=30):
    """A ball with hair that is pushed about, stretched and turned."""
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    sc.frame_end = frames
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.1, location=(.3, -.2, 1.5), rotation=(.3, .2, 1))
    o = bpy.context.object
    o.scale = 1, 1.2, .9
    for f, x, a in (1, .3, 1), (10, .5, 1.8), (20, .3, .4):
        o.location.x, o.rotation_euler.z = x, a
        o.keyframe_insert('location', frame=f)
        o.keyframe_insert('rotation_euler', frame=f)
    o.shape_key_add(name='Basis')
    k = o.shape_key_add(name='Wide')
    for v in k.data:
        v.co.y *= 1.3
    for f, v in (1, 0), (15, 1):
        k.value = v
        k.keyframe_insert('value', frame=f)
    # Combed, or Blender grows it anew when it likes, and only a part of it: after a file is opened its own bakes show that, too.
    way = np.random.default_rng(1).normal(size=(60, 3))
    way /= np.linalg.norm(way, axis=1)[:, None]
    x = way[:, None] * (.1 + .02 * np.arange(7)[None, :, None]) + (0, 0, .004) * np.arange(7)[None, :, None] ** 2
    data = bpy.data.hair_curves.new('Groom')
    data.add_curves([7] * 60)
    data.position_data.foreach_set('vector', x.astype('f4').ravel())
    data.surface, data.surface_uv_map = o, o.data.uv_layers[0].name
    groom = bpy.data.objects.new('Groom', data)
    sc.collection.objects.link(groom)
    groom.parent = o
    bpy.ops.object.select_all(action='DESELECT')
    groom.select_set(True)
    bpy.context.view_layer.objects.active = groom
    bpy.ops.curves.convert_to_particle_system()
    bpy.data.objects.remove(groom)
    ps = o.particle_systems[0]
    ps.use_hair_dynamics = True
    c = ps.point_cache
    c.frame_start, c.frame_end = 1, frames
    bpy.ops.wm.save_as_mainfile(filepath=str(work / f'{name}.blend'))
    c.use_disk_cache = disk
    return o


def seen(o, frames):
    got = []
    for f in frames:
        bpy.context.scene.frame_set(f)
        e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = np.array(e.matrix_world)
        x = np.array([k.co[:] for p in e.particle_systems[0].particles for k in p.hair_keys])
        got.append(x @ m[:3, :3].T + m[:3, 3])
    return np.array(got)


def kept(folder, frames, n):
    """What the solver wrote, without the point that Blender adds."""
    got = []
    for f in frames:
        q = (folder / '0' / f'physika_{f:06d}_00.bphys').read_bytes()
        count = struct.unpack('<I', q[12:16])[0]
        got.append(np.frombuffer(q[21:21 + 12 * count], '<f4').reshape(-1, n + 1, 3)[:, 1:].reshape(-1, 3))
    return np.array(got)


caught(physika, scene('caught', frames=12), seen, 7)


NEAR = .02 # m: on the processor two bakes aren't always the same to the last bit, see docs/hair.md
frames, twice = (1, 5, 13, 22, 30), []
for disk in False, True:
    o = scene(f'keep{disk:d}', disk)
    began = seen(o, [1])[0]
    got = strands.bake(o)
    take = done[-1]
    ours = kept(take.folder, frames, 7)
    twice.append(ours)
    where = 'on disk' if disk else 'in the file'
    # The sphere has 60 guides of seven points, above the automatic card cutoff.
    expected = cloth.chosen()
    check(f'{where}: reports the solver device', take.on == expected and got['device'] == cloth.library().devices[expected], take.on, got['device'])
    check(f'{where}: every frame', got['frames'] == 30 and got['unsolved'] <= 1, got)
    check(f'{where}: starts as combed', np.abs(ours[0] - began).max() < 1e-5, np.abs(ours[0] - began).max())
    off = np.abs(seen(o, frames) - ours).max()
    check(f'{where}: Blender plays what was computed', off < 1e-5, off)
    check(f'{where}: it moves', np.linalg.norm(ours[2] - ours[0], axis=1).max() > .1)
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    o = next(o for o in bpy.context.scene.objects if o.type == 'MESH')
    c = o.particle_systems[0].point_cache
    off = np.abs(seen(o, frames) - ours).max()
    check(f'{where}: and after the file was opened again', off < 1e-5 and c.is_baked and c.use_disk_cache == disk, off, c.info)
off = np.abs(twice[0] - twice[1]).max()
check('two bakes, nearly the same', off < NEAR, off)

# The roots go with a skin that moves, turns and is stretched, where Blender itself puts them.
o = scene('roots')
ps = o.particle_systems[0]
ps.use_hair_dynamics = False
want = seen(o, frames).reshape(len(frames), -1, 7, 3)
ps.use_hair_dynamics = True
strands.bake(o)
got = seen(o, frames).reshape(len(frames), -1, 7, 3)
off = np.linalg.norm(want[:, :, 0] - got[:, :, 0], axis=2).max()
check('roots stay on the skin', off < 1e-4, off)

# Keyframes on a setting count as at the first frame, wherever the timeline stands.
parked = []
for f in 1, 30:
    o = scene('parked')
    own = o.particle_systems[0].cloth.settings
    for k, v in (1, .5), (30, 50):
        own.bending_stiffness = v
        o.keyframe_insert('particle_systems[0].cloth.settings.bending_stiffness', frame=k) # 4.5 finds no path from the settings themselves
    bpy.context.scene.frame_set(f)
    strands.bake(o)
    parked.append(kept(done[-1].folder, frames, 7))
off = np.abs(parked[0] - parked[1]).max()
check('the same wherever the timeline stands', off < NEAR, off)

# Hair that nobody combed, baked again and again. As long as there is a bake Blender itself shows only a part of it at the first frame, see Groom.draw().
bpy.ops.wm.read_homefile(use_empty=True)
bpy.context.scene.frame_end = 24
bpy.ops.mesh.primitive_uv_sphere_add(radius=.1)
o = bpy.context.object
for f, x in (1, 0), (8, .15), (16, 0):
    o.location.x = x
    o.keyframe_insert('location', frame=f)
o.modifiers.new('Hair', 'PARTICLE_SYSTEM')
ps = o.particle_systems[0]
ps.settings.type, ps.settings.count, ps.settings.hair_length, ps.settings.hair_step = 'HAIR', 50, .15, 6
ps.use_hair_dynamics, ps.point_cache.frame_end = True, 24
bpy.ops.wm.save_as_mainfile(filepath=str(work / 'plain.blend'))
groom, first = seen(o, [1])[0], None
for turn in 'once', 'twice', 'after the file was opened again':
    if first is not None and turn != 'twice':
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
        o = next(o for o in bpy.context.scene.objects if o.type == 'MESH')
    bpy.context.scene.frame_set(12)
    got = strands.bake(o)
    take = done[-1]
    ours, played = kept(take.folder, (1, 12, 24), 7), seen(o, (12, 24))
    off = np.abs(ours[0] - groom).max(), np.abs(ours[1:] - played).max()
    check(f'uncombed, {turn}', got['frames'] == 24 and max(off) < 1e-5 and np.abs(ours[1] - ours[0]).max() > .02, *off)
    first = ours if first is None else first
    off = np.abs(ours - first).max()
    check(f'uncombed, {turn}: nearly the same', off < NEAR, off)


# What is drawn. Hair can have all its keys right and be drawn nowhere.
def drawn(o, frames):
    """How far the ends of the strands that are drawn are from the last keys, and how long the shortest strand is, over some frames."""
    off, short = 0, math.inf
    for f in frames:
        x = seen(o, [f])[0]
        e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        ps = e.particle_systems[0]
        n, steps = len(ps.particles), 2 ** ps.settings.display_step
        line = np.array([[ps.co_hair(e, particle_no=i, step=k)[:] for k in range(steps + 1)] for i in range(n)])
        off = max(off, np.abs(line[:, -1] - x.reshape(n, -1, 3)[:, -1]).max())
        short = min(short, np.linalg.norm(np.diff(line, axis=1), axis=2).sum(1).min())
    return off, short


def plain(end):
    """A ball that is pushed about, with hair as Blender grows it: 15 cm."""
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.context.scene.frame_end = end
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.1)
    o = bpy.context.object
    for f, x in (1, 0), (8, .15), (16, 0):
        o.location.x = x
        o.keyframe_insert('location', frame=f)
    o.modifiers.new('Hair', 'PARTICLE_SYSTEM')
    ps = o.particle_systems[0]
    ps.settings.type, ps.settings.count, ps.settings.hair_length, ps.settings.hair_step = 'HAIR', 50, .15, 6
    ps.use_hair_dynamics, ps.point_cache.frame_end = True, end
    return o


def whole(o, frames, long):
    off, short = drawn(o, frames)
    return off < 1e-5 and short > .7 * long, off, short # a strand is drawn as a curve through its keys, a little shorter


def opened(o):
    name = o.name
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    return bpy.data.objects[name]


for end in 30, 48, 60, 99, 250:
    for combed in False, True:
        what = f"{'combed' if combed else 'uncombed'}, cache to {end}"
        if combed:
            o = scene(f'c{end}', frames=end)
            o.particle_systems[0].point_cache.frame_end = end
        else:
            o = plain(end)
            bpy.ops.wm.save_as_mainfile(filepath=str(work / f'p{end}.blend'))
        assert o.particle_systems[0].is_edited == combed
        long, frames, own = drawn(o, [1])[1], (1, 2, 12, end - 1, end), lambda: o.particle_systems[0].point_cache
        this = strands.Job(bpy.context, o, strands.systems(o)[0][0]) # as the button does it, step by step
        this.look()
        this.take.wait()
        this.tell()
        check(f'{what}: drawn while it is baked', *whole(o, frames, long))
        this.finish()
        check(f'{what}: drawn when it is done', *whole(o, frames, long))
        a, b = seen(o, [end, end + 1])
        check(f'{what}: it stands still behind the end', np.abs(b - a).max() < 1e-5, np.abs(b - a).max())
        o = opened(o)
        o.update_tag(refresh={'DATA'}) # any change in a panel does that
        check(f'{what}: drawn after the file was opened again', *whole(o, frames, long))
        if combed or end >= 100:
            check(f'{what}: the cache is as it was', own().frame_end == end and f'{end} frames' in own().info, own().frame_end, own().info)
        again = strands.bake(o)
        check(f'{what}: baked again, as many frames', again['frames'] == end and own().is_baked, again['frames'])
        check(f'{what}: and drawn', *whole(o, frames, long))
        with bpy.context.temp_override(point_cache=own(), object=o, active_object=o):
            bpy.ops.ptcache.free_bake()
        bpy.context.scene.frame_set(1)
        check(f"{what}: after Delete Bake it ends where the user's does", own().frame_end == end and not own().is_baked, own().frame_end)
        check(f'{what}: and Blender draws it', drawn(o, [1])[1] > .7 * long)

for end in 30, 250: # the file has no name yet, then it gets one
    o = plain(end)
    assert not bpy.data.filepath
    got = strands.bake(o)['frames']
    check(f'no name, cache to {end}: drawn', *whole(o, (1, 12, end), .15), got == end)
    bpy.ops.wm.save_as_mainfile(filepath=str(work / f'named{end}.blend'))
    check(f'saved, cache to {end}: drawn', *whole(o, (1, 12, end), .15))
    o = opened(o)
    check(f'saved and opened, cache to {end}: drawn', *whole(o, (1, 12, end), .15))
    with bpy.context.temp_override(point_cache=o.particle_systems[0].point_cache, object=o, active_object=o):
        bpy.ops.ptcache.free_bake()
    bpy.context.scene.frame_set(1)
    check(f'saved, cache to {end}: it ends there again', o.particle_systems[0].point_cache.frame_end == end)
    o = plain(end)
    strands.bake(o)
    with bpy.context.temp_override(point_cache=o.particle_systems[0].point_cache, object=o, active_object=o):
        bpy.ops.ptcache.free_bake()
    bpy.context.scene.frame_set(1)
    c = o.particle_systems[0].point_cache
    check(f'no name, cache to {end}: deleted it ends there again and is drawn', c.frame_end == end and not c.is_baked and drawn(o, [1])[1] > .1, c.frame_end)

for disk in False, True: # stopped, and another end
    o = plain(48)
    bpy.ops.wm.save_as_mainfile(filepath=str(work / f'stopped{disk}.blend'))
    o.particle_systems[0].point_cache.use_disk_cache = disk
    this = strands.Job(bpy.context, o, strands.systems(o)[0][0])
    while this.next <= 12:
        this.look(.001)
    while this.take.done < 10:
        cloth.cloth_fields.serve(.01) # the solver waits for this thread now and then
    this.finish()
    at, o = this.take.done, opened(o)
    check(f'stopped at {at}, disk {disk}: drawn', *whole(o, (1, at, at + 1, 30, 48), .15))
    a, b, c = seen(o, [at, at + 1, 48])
    check(f'stopped at {at}, disk {disk}: it stands still from there', max(np.abs(b - a).max(), np.abs(c - a).max()) < .3)
    with bpy.context.temp_override(point_cache=o.particle_systems[0].point_cache, object=o, active_object=o):
        bpy.ops.ptcache.free_bake()
    bpy.context.scene.frame_set(2)
    o.particle_systems[0].point_cache.frame_end = 100 # chosen by the user, and no longer ours to put back
    bpy.context.scene.frame_set(1)
    got = strands.bake(o)['frames']
    check(f'stopped, disk {disk}: another end is taken', got == 100 and o.particle_systems[0].point_cache.frame_end == 100, got)

o = plain(30) # the first thing that the user does after Delete Bake is to choose another end
bpy.ops.wm.save_as_mainfile(filepath=str(work / 'chosen.blend'))
strands.bake(o)
c = o.particle_systems[0].point_cache
with bpy.context.temp_override(point_cache=c, object=o, active_object=o):
    bpy.ops.ptcache.free_bake()
c.frame_end = 40
bpy.context.view_layer.update()
bpy.context.scene.frame_set(3)
check('an end chosen right after Delete Bake stays', c.frame_end == 40, c.frame_end)
got = strands.bake(o)['frames']
check('and is baked and drawn', got == 40 and whole(o, (1, 12, 40), .15)[0], got)
# Or changes the end of the bake that is there, which Blender allows.
for ends in 60, 40, 120:
    c.frame_end = ends
    bpy.context.view_layer.update()
    got = strands.bake(o)['frames']
    c = o.particle_systems[0].point_cache
    check(f'the end of a bake changed to {ends}: baked and drawn', got == ends and whole(o, (1, 12, ends), .15)[0], got)
with bpy.context.temp_override(point_cache=c, object=o, active_object=o):
    bpy.ops.ptcache.free_bake()
bpy.context.scene.frame_set(3)
check('and stays when that is deleted', c.frame_end == 120, c.frame_end)

# A texture under Density takes hairs out, which stay in Blender's list: the others keep their places all the same.
bpy.ops.wm.read_homefile(use_empty=True)
bpy.context.scene.frame_end = 24
bpy.ops.mesh.primitive_uv_sphere_add(radius=.2, location=(0, 0, 1))
o = bpy.context.object
o.modifiers.new('Hair', 'PARTICLE_SYSTEM')
ps = o.particle_systems[0]
p = ps.settings
p.type, p.count, p.hair_length = 'HAIR', 400, .15
ps.use_hair_dynamics, ps.point_cache.frame_end = True, 24
t = bpy.data.textures.new('Thin', 'CLOUDS')
t.noise_scale, t.contrast, t.intensity = .1, 5, .6
slot = p.texture_slots.add()
slot.texture, slot.texture_coords, slot.blend_type, slot.use_map_time, slot.use_map_density = t, 'ORCO', 'MULTIPLY', False, True
p.count = 401 # or it stays as it was before the texture
for f, x in (1, 0), (10, .1), (20, 0):
    o.location.x = x
    o.keyframe_insert('location', frame=f)


def there(f):
    """Roots on the ball and lengths, of those that exist."""
    bpy.context.scene.frame_set(f)
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    some = [np.array([k.co[:] for k in h.hair_keys]) for h in e.particle_systems[0].particles if h.is_exist]
    return np.array([k[0] for k in some]), np.array([np.linalg.norm(np.diff(k, axis=0), axis=1).sum() for k in some])


bpy.context.scene.frame_set(1)
among = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).particle_systems[0].particles
some, all_ = sum(h.is_exist for h in among), len(among)
check('the texture takes hairs out that stay in the list', 0 < some < all_, some, all_)
roots, long = there(1)
got = strands.bake(o)
check('those that exist are baked', got['hairs'] == some, got['hairs'], some)
for f in 2, 10, 24:
    now, lengths = there(f)
    if len(now) != some:
        check(f'thinned by a texture, frame {f}: the same hairs', False, len(now), some)
        continue
    off = np.linalg.norm(now - roots, axis=1).max()
    check(f'thinned by a texture, frame {f}: each root where it grows, each hair as long as it was', off < 1e-4 and abs(lengths / long - 1).max() < .01, off, abs(lengths / long - 1).max())
strands.Locks.drop = drop
for take in done:
    take.drop()
print('FAILED' if bad else 'all is well', bad)
scratch.cleanup()
if bad:
    raise AssertionError(f'{bad} hair checks failed')
