"""Cloth in Blender. Run with the installed extension in a factory-startup Blender.
Names after -- run these tests alone, so that several Blenders can share them out."""
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from collections import UserString
import gc
import os
import sys
import time

import blf
import bpy
import numpy as np
from mathutils import Vector
from physika import _addon as addon
sys.path.append(str(Path(__file__).parent)) # after the extension, whose name is that of a folder here
import cores  # noqa: E402

cores.few()

cloth, panel = addon.sheets, addon.cloth_panel
device = 'cpu' # what the tests run on now
os.environ['PHYSIKA_PROCESSOR'] = '1' # also where there is no card


def shown(obj, frame):
    """The points in the world as they are drawn."""
    bpy.context.scene.frame_set(frame)
    e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = e.to_mesh()
    q = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get('co', q)
    e.to_mesh_clear()
    m = np.array(e.matrix_world)
    return q.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def apart(a, b):
    return float(abs(a - b).max())


def far(d):
    """How far two bakes are apart that should be the same, for whoever reads a red test. `d`: m, a frame or a cloth each."""
    first, most = next(i for i, k in enumerate(d) if k), max(range(len(d)), key=lambda i: d[i])
    print(f'NOT THE SAME AGAIN on {device}, {bpy.path.basename(bpy.data.filepath)}: {1e3 * d[most]:.3g} mm at most, in comparison {most + 1} of {len(d)}, '
          f'the first that differs is {first + 1} with {1e3 * d[first]:.3g} mm, {sum(map(bool, d))} differ', flush=True)


def again(*d):
    """The same bake twice, or gone on from one of its frames: to the bit, on a processor and on a card alike."""
    if max(d):
        far(d)
    return max(d) == 0


def blenders_time():
    """Blender's cloth and soft bodies go on by 1/31.6 s in a frame at any frame rate, ours by a frame."""
    r = bpy.context.scene.render
    r.fps, r.fps_base = 32, 32 * cloth.CLOCK


def sheet(end=12, n=8, size=1., z=.72, ball=True):
    """A small cotton sheet, .02 m above a ball."""
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.frame_end = end
    if ball:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.3 * size, location=(0, 0, .4 * size))
        bpy.context.object.modifiers.new('Collision', 'COLLISION')
        bpy.context.object.name = 'Ball'
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=n, y_subdivisions=n, size=size, location=(0, 0, z * size))
    obj = bpy.context.object
    obj.name = 'Sheet'
    addon.cloth(obj)
    mod = cloth.modifier(obj)
    mod.point_cache.frame_end = end
    return scene, obj, mod


def save(root, name):
    path = str(root / f'{name}.blend')
    bpy.ops.wm.save_as_mainfile(filepath=path)
    return path


def bakes(root):
    scene, obj, mod = sheet()
    count = len(bpy.data.objects)
    path = save(root, 'table')
    scene.frame_set(7)
    got = addon.bake_cloth(obj)
    assert got['ok'] and got['frames'] == 12 and not got['unsolved'], got
    # The modifier stays, nothing is added but what keeps a bent face as it was computed, and the user is left where they were.
    assert scene.frame_current == 7 and len(bpy.data.objects) == count and [m.type for m in obj.modifiers if m not in cloth.cuts_of(obj)] == ['CLOTH']
    c = mod.point_cache
    assert c.is_baked and not c.is_outdated and not c.use_external and c.name == '', c.info
    frames = {f: shown(obj, f) for f in range(1, 13)}
    r = np.linalg.norm(frames[12] - (0, 0, .4), axis=1)
    assert r.min() > .3 - .002 and frames[12][:, 2].min() < frames[1][:, 2].min() - .05
    for f in 12, 3, 9, 1, 7:
        assert apart(frames[f], shown(obj, f)) == 0
    assert apart(frames[12], shown(obj, 20)) == 0 # after its last frame it stands still
    assert [o['object'] for o in addon.inspect()['outputs']] == ['Sheet']
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects['Sheet']
    assert max(apart(frames[f], shown(obj, f)) for f in (1, 6, 12)) < 1e-6
    bpy.ops.object.select_all(action='DESELECT') # a script doesn't go by that
    assert addon.clear()['cleared'] == [] and cloth.modifier(obj).point_cache.is_baked
    assert [o['object'] for o in addon.clear(obj)['cleared']] == ['Sheet']
    assert not cloth.modifier(obj).point_cache.is_baked and not addon.inspect()['outputs']


def halfway(root):
    scene, obj, mod = sheet()
    save(root, 'halfway')
    addon.bake_cloth(obj)
    first = [shown(obj, f) for f in range(1, 13)]
    mod.settings.bending_stiffness *= 100
    scene.frame_set(5)
    addon.bake_cloth(obj, from_this_frame=True)
    second = [shown(obj, f) for f in range(1, 13)]
    assert max(map(apart, first[:5], second[:5])) == 0 and apart(first[11], second[11]) > 1e-3
    mod.settings.bending_stiffness /= 100
    scene.frame_set(5)
    addon.bake_cloth(obj, from_this_frame=True)
    assert again(*(apart(a, shown(obj, f)) for f, a in enumerate(first, 1)))

    # The first checkpoint after the start has a new rest length but
    # no elapsed time. Its pending settle must survive resuming once.
    scene, obj, mod = sheet(end=15, ball=False)
    for frame, scale, shrink in ((10, 1, 0), (11, 0, .1), (12, 1, .1)):
        mod.settings.time_scale, mod.settings.shrink_min = scale, shrink
        for prop in ('time_scale', 'shrink_min'):
            mod.settings.keyframe_insert(prop, frame=frame)
    scene.frame_set(1)
    save(root, 'paused_resize')
    addon.bake_cloth(obj)
    first = [shown(obj, f) for f in range(12, 16)]
    scene.frame_set(11)
    addon.bake_cloth(obj, from_this_frame=True)
    assert again(*(apart(a, shown(obj, f)) for f, a in enumerate(first, 12)))


def between(root):
    """Half way between two frames, as motion blur asks for it, cloth is where it falls through, at any pace."""
    for fps, speed in (24, 1), (60, 1), (24, .5):
        scene, obj, mod = sheet(ball=False)
        scene.render.fps = fps
        mod.settings.air_damping, mod.settings.time_scale = 0, speed
        save(root, 'between')
        addon.bake_cloth(obj)
        a, b = shown(obj, 8), shown(obj, 9)
        scene.frame_set(8, subframe=.5)
        e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        half = np.array(e.matrix_world @ e.data.vertices[0].co)
        fall = 9.81 * (speed / fps) ** 2 / 8 # of what falls freely above the middle of its way
        off = half - (a[0] + b[0]) / 2
        assert abs(off - (0, 0, fall)).max() < 2e-4, (fps, speed, off, fall)


def stopped(root):
    """What Esc does: the frames so far stay, and it goes on from there."""
    scene, obj, mod = sheet(end=60, n=16)
    save(root, 'stopped')
    job = cloth.Job(bpy.context, obj, False)
    job.look()
    while job.take.done < 5:
        cloth.cloth_fields.serve(.01)
    job.finish()
    done = job.take.done
    assert cloth.job is None and 5 <= done < 60 and mod.point_cache.is_baked, done
    before = [shown(obj, f) for f in range(1, done + 1)]
    assert apart(before[0], before[-1]) > 1e-4
    mod.point_cache.frame_end = scene.frame_end = done + 4
    scene.frame_set(done)
    got = addon.bake_cloth(obj, from_this_frame=True)
    assert got['frames'] == done + 4 and again(*(apart(a, shown(obj, f)) for f, a in enumerate(before, 1)))


def fails(root):
    """Whatever goes wrong while it computes ends the bake with a sentence, and the frames so far stay."""
    scene, obj, mod = sheet(end=30)
    save(root, 'fails')
    step = cloth.Take.step
    for error in RuntimeError('the graphics card is gone'), MemoryError():
        def broken(self, *args):
            if self.done == 5:
                raise error
            return step(self, *args)
        cloth.Take.step = broken
        try:
            addon.bake_cloth(obj)
        except RuntimeError as exc:
            assert str(exc).startswith('Frame 6: ') and len(str(exc)) > 12, exc
        else:
            raise AssertionError('it said nothing')
        finally:
            cloth.Take.step = step
        assert cloth.job is None and mod.point_cache.is_baked and apart(shown(obj, 1), shown(obj, 5)) > 1e-6
        window = Window(obj) # and the button
        cloth.Take.step = broken
        try:
            window.press()
            assert window.until(lambda: False) in {'FINISHED', 'CANCELLED'}
        finally:
            cloth.Take.step = step
        assert 'Frame 6: ' in window.said[-1][1] and cloth.job is None and not window.timers, window.said


class Window:
    """What Blender's window does for the button, without one: a timer, the user's keys, the panel drawn again and again."""

    def __init__(self, obj, drawn=panel.draw):
        self.timers, self.said, self.lines, self.drawn = 0, [], [], drawn
        self.object, self.scene, self.view_layer = obj, bpy.context.scene, bpy.context.view_layer
        self.window, self.screen, self.window_manager = None, SimpleNamespace(areas=[]), self
        self.evaluated_depsgraph_get = lambda: bpy.context.evaluated_depsgraph_get()
        self.timer, self.job, self.rendered = None, None, 0.
        self.finish, self.end = (getattr(panel.PHYSIKA_OT_bake_cloth, k).__get__(self) for k in ('finish', 'end'))

    def event_timer_remove(self, timer):
        self.timers -= 1

    def report(self, kind, text):
        self.said.append((*kind, text))

    def press(self, here=False):
        self.job, self.timer, self.timers = cloth.Job(self, self.object, here), 1, 1

    def event(self, type='TIMER', value='NOTHING'):
        return next(iter(panel.PHYSIKA_OT_bake_cloth.modal(self, self, SimpleNamespace(type=type, value=value, is_repeat=False))))

    def until(self, right):
        """Time goes by until right(), or until the button is done."""
        while (now := self.event()) in {'RUNNING_MODAL', 'PASS_THROUGH'} and not right():
            self.draw()
            time.sleep(.02)
        return now

    def draw(self):
        lines = self.lines = []

        class Layout:
            operator = lambda self, name, text='', **_: lines.append(text or name) or SimpleNamespace()
            progress = lambda self, factor, text: lines.append((round(factor, 3), text))

            def label(self, text, icon='NONE'):
                ui = bpy.context.preferences
                unit = ui.system.ui_scale or 1
                blf.size(0, ui.ui_styles[0].widget.points * unit)
                assert blf.dimensions(0, text)[0] <= (panel.ROOM + 20 * (icon == 'NONE')) * unit, text # Blender would cut it off
                if icon == 'BLANK1': # it goes on
                    lines[-1] += ' ' + text
                else:
                    lines.append(text)
            prop = lambda self, data, name: lines.append(data.bl_rna.properties[name].name)
            column = lambda self, **_: Layout()
            row = column
            panel = lambda self, name, default_closed: (lines.append('closed' if default_closed else 'open'), (Layout(), Layout()))[1]
        try:
            getattr(self.object, 'name', None)
        except ReferenceError: # Blender shows no panel of what was deleted
            return lines
        self.drawn(SimpleNamespace(layout=Layout()), self)
        return lines


def pressed(root):
    """The button in Blender's window, and what a user does while it works."""
    scene, obj, mod = sheet(end=40, n=16 if device == 'cpu' else 90) # long enough to do something meanwhile
    path = save(root, 'pressed')
    w = Window(obj)
    cloth.library().trouble = ''
    coarse = ['The mesh is coarse, folds will look angular', 'Subdivide Twice'] if device == 'cpu' else []
    rest = ['closed', 'Physika', 'Compute while Playing', "Blender's Distances", 'Self Collision: always on', 'Tear Strength']
    assert w.draw() == ['physika.bake_cloth', 'Finer Cloth', *coarse, *rest], w.lines
    mod.settings.bending_model = 'LINEAR'
    assert w.draw() == ['physika.bake_cloth', 'Finer Cloth', *coarse, 'Not used as in Blender: Bending Model', *rest[:4], 'Bending Model: always Angular', *rest[4:]], w.lines
    mod.settings.bending_model = 'ANGULAR'
    bpy.data.objects['Ball'].collision.thickness_outer = .1
    assert 'Not used as in Blender: Thickness Outer of Ball' in ' '.join(w.draw()) and 'Ball: as thick as the fabric' in ' '.join(w.lines), w.lines
    obj.physika_cloth.distance = True
    assert w.draw() == ['physika.bake_cloth', 'Finer Cloth', *coarse, *rest], w.lines
    obj.physika_cloth.distance, bpy.data.objects['Ball'].collision.thickness_outer = False, .02
    scene.frame_set(2) # at the first frame new ones change nothing that is seen, and Blender isn't told
    w.press()
    assert w.event('A', 'PRESS') == 'RUNNING_MODAL' # nothing gets through while the scene is read
    assert 'Reading the scene' in w.draw()[0][1]
    assert w.until(lambda: w.job.take.done >= 8 and (w.job.playbacks[0].shows or 0) > 3) == 'PASS_THROUGH'
    assert w.event('A', 'PRESS') == 'PASS_THROUGH'
    assert 'Esc stops' in w.draw()[0][1] and 0 < w.lines[0][0] < 1 and not any('Preparing' in str(k) for k in w.lines), w.lines
    cloth.library().preparing = lambda: True # as on a card that is newer than the library
    assert 'Preparing the graphics card, only the first time' in w.draw(), w.lines
    del cloth.library().preparing
    # Scrub over what is there, save, and look again.
    first = shown(obj, 1)
    seen = [shown(obj, f) for f in range(1, w.job.playbacks[0].shows + 1)]
    assert len(seen) > 3 and apart(seen[0], seen[-1]) > 1e-3
    bpy.ops.wm.save_mainfile()
    assert not mod.point_cache.use_external
    n, w.job.told = w.job.take.done, 0 # Blender gets them at once, and newer ones soon after, however long its cache took to set up
    assert w.until(lambda: w.job.playbacks[0].shows and w.job.playbacks[0].shows > n) == 'PASS_THROUGH'
    # Esc in the middle of it: soon, and what is done stays.
    t = time.time()
    assert w.event('ESC', 'PRESS') == 'RUNNING_MODAL' and w.draw()[0][1] == 'Stopping' and time.time() - t < .3, 'Blender waited'
    assert w.until(lambda: False) == 'FINISHED' and time.time() - t < 3 and cloth.job is None and not w.timers
    done = w.job.take.done
    assert mod.point_cache.frame_end == 40 and mod.point_cache.is_baked and not mod.point_cache.is_outdated, mod.point_cache.info
    assert n < done < 40 and w.said[-1][1].startswith(f'Stopped. {done} frames'), w.said
    assert again(*(apart(a, shown(obj, f)) for f, a in enumerate(seen, 1))) and apart(first, shown(obj, 1)) == 0
    # After the last one it stands still, also in the file opened again.
    last = shown(obj, done)
    assert apart(last, shown(obj, done - 1)) > 0 and apart(last, shown(obj, done + 1)) == apart(last, shown(obj, 40)) == 0
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'part.blend'), copy=True)
    with bpy.data.libraries.load(str(root / 'part.blend')) as (_, new):
        new.objects = ['Sheet']
    scene.collection.objects.link(new.objects[0])
    assert max(apart(shown(obj, f), shown(new.objects[0], f)) for f in (1, done - 1, done, 40)) < 1e-6
    bpy.data.objects.remove(new.objects[0])
    scene.frame_set(done - 1)
    assert w.draw()[1] == f'Go On from Frame {done - 1}'
    # The rest of it, to the end.
    mod.point_cache.frame_end = scene.frame_end = done + 3
    w.press(True)
    assert w.until(lambda: False) == 'FINISHED' and (w.said[-1][0] == 'INFO' or 'not exact' in w.said[-1][1]) and not w.timers and cloth.job is None, w.said
    assert again(*(apart(a, shown(obj, f)) for f, a in enumerate(seen, 1))) and w.job.take.done == done + 3
    # Another file in the middle of it.
    w.press()
    w.until(lambda: w.job.take and w.job.take.done > 3)
    bpy.ops.wm.open_mainfile(filepath=path)
    assert cloth.job is None and w.event() == 'CANCELLED' and not w.timers
    # The modifier or the object taken away in the middle of it.
    for take_away in lambda o: o.modifiers.remove(cloth.modifier(o)), lambda o: bpy.data.objects.remove(o):
        bpy.ops.wm.open_mainfile(filepath=path)
        obj = bpy.data.objects['Sheet']
        w = Window(obj)
        w.press()
        w.until(lambda: w.job.reader is None and w.job.take.done > 3)
        take_away(obj)
        w.object = None
        assert w.until(lambda: False) == 'CANCELLED' and w.said[-1][0] == 'WARNING' and cloth.job is None and not w.timers, w.said
        assert not list(Path(bpy.app.tempdir).glob('physika-cloth-*')), 'left behind'


def needs(root):
    """A computer without a supported card: a grey button that says why, and the same words from Python."""
    scene, obj, mod = sheet(end=3)
    save(root, 'needs')
    lib, had, name = cloth.library(), (cloth.library().devices, cloth.library().trouble), cloth._drawn_by
    allowed = os.environ.pop('PHYSIKA_PROCESSOR')
    try:
        for trouble, drawn, begins in (('', 'AMD Radeon RX 7900 XTX', 'AMD Radeon RX 7900 XTX is not supported.'), ('', '', 'No supported graphics card was found.'),
                                    ('the NVIDIA driver 517.88 is too old. Install version 520 or later from nvidia.com/drivers', 'NVIDIA GeForce RTX 3060',
                                     'The NVIDIA driver 517.88 is too old. Install version 520 or later from nvidia.com/drivers.')):
            lib.devices, lib.trouble, cloth._drawn_by = {'cpu': 'the processor'}, trouble, lambda: drawn
            text = cloth.missing()
            assert text.startswith(f'{begins} Cloth, soft bodies and hair need an NVIDIA'), text
            assert ' '.join(Window(obj).draw()).startswith(f'{text} physika.bake_cloth'), Window(obj).draw()
            assert not bpy.ops.physika.bake_cloth.poll()
            for bake in bpy.ops.physika.bake_cloth, lambda: addon.bake_cloth(obj):
                try:
                    bake()
                except (RuntimeError, ValueError) as exc:
                    assert text[:200] in str(exc), exc # Blender cuts an operator's off
                else:
                    raise AssertionError('it baked')
        lib.devices = {'cuda': 'a card', 'cpu': 'the processor'}
        assert cloth.missing() == '' and bpy.ops.physika.bake_cloth.poll()
    finally:
        (lib.devices, lib.trouble), cloth._drawn_by = had, name
        os.environ['PHYSIKA_PROCESSOR'] = allowed


def ends(root):
    """What the card can't do, or a card that fails: the bake ends at once and says what helps. Nothing goes on on the processor."""
    scene, obj, mod = sheet(end=10)
    save(root, 'ends')
    lib, physika_cloth = cloth.library(), import_module(f'{cloth.__package__}.physika_cloth')
    part = obj.vertex_groups.new(name='Part')
    part.add(range(20), .5, 'REPLACE')
    mod.settings.use_pressure, mod.settings.uniform_pressure_force, mod.settings.vertex_group_pressure = True, 1, 'Part'
    w = Window(obj)
    if device != 'cpu':
        w.press()
        said = w.until(lambda: False), w.said[-1]
        assert said == ('CANCELLED', ('ERROR', f"Frame 1: {cloth.ENDS['pressure on a part']}")) and not mod.point_cache.is_baked, said
    mod.settings.use_pressure = False
    make = lib.cloth
    for wrong, words in (('the card failed: not enough memory on the card', 'too little free memory'), ('the card failed: CUDA error 700', 'stopped working (CUDA error 700)')):
        def fails(**k):
            it, n = make(**k), []
            step = it.step

            def one(**q):
                n.append(1)
                if len(n) == 5:
                    raise physika_cloth.Error(wrong)
                return step(**q)
            it.step = one
            return it
        lib.cloth = fails
        if mod.point_cache.is_baked: # or a whole bake would stay instead
            cloth.free(obj)
        w.press()
        try:
            now = w.until(lambda: False)
        finally:
            lib.cloth = make
        kind, text = w.said[-1]
        assert now == 'FINISHED' and kind == 'ERROR' and text.startswith('Frame 6: ') and words in text, w.said
        assert mod.point_cache.is_baked and apart(shown(obj, 5), shown(obj, 1)) > .01 and apart(shown(obj, 5), shown(obj, 10)) == 0
        assert not any(isinstance(o, physika_cloth.Cloth) and o.solver for o in gc.get_objects()), 'still on the card'
    assert cloth.job is None and addon.bake_cloth(obj)['frames'] == 10


def undone(root):
    scene, obj, mod = sheet(end=6)
    save(root, 'undone')
    bpy.ops.ed.undo_push(message='start')
    assert bpy.ops.physika.bake_cloth() == {'FINISHED'}
    want = shown(obj, 6)
    bpy.ops.ed.undo_push(message='bake')
    bpy.ops.ed.undo()
    assert not cloth.modifier(bpy.data.objects['Sheet']).point_cache.is_baked
    bpy.ops.ed.redo()
    obj = bpy.data.objects['Sheet']
    assert cloth.modifier(obj).point_cache.is_baked and again(apart(want, shown(obj, 6)))


def above(root):
    """Modifiers after the cloth work on it, and a disk cache stays one."""
    scene, obj, mod = sheet()
    obj.modifiers.new('Subdivision', 'SUBSURF').levels = 2
    path = save(root, 'above')
    mod.point_cache.use_disk_cache = True
    addon.bake_cloth(obj)
    want = shown(obj, 12)
    assert len(want) == (8 * 4 + 1) ** 2 and mod.point_cache.use_disk_cache
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=path)
    assert apart(want, shown(bpy.data.objects['Sheet'], 12)) < 1e-6


def triangles(*objs):
    """The triangles that Blender draws of these, as one mesh in the world, and which object each belongs to."""
    points, faces, of, graph = [], [], [], bpy.context.evaluated_depsgraph_get()
    for i, obj in enumerate(objs):
        e = obj.evaluated_get(graph)
        mesh = e.to_mesh()
        mesh.calc_loop_triangles()
        faces.append(np.array([k.vertices for k in mesh.loop_triangles], 'i4') + sum(map(len, points)))
        points.append(np.array([e.matrix_world @ k.co for k in mesh.vertices]))
        of += [i] * len(faces[-1])
        e.to_mesh_clear()
    return np.vstack(points), np.vstack(faces), np.array(of)


def clear(root):
    """What the modifiers after the cloth draw doesn't go through a body either, nor do bent faces, however Blender cuts them."""
    def dropped(change, n=14, **own):
        scene, obj, mod = sheet(24, n, 1., .56, ball=False)
        bpy.ops.mesh.primitive_cube_add(size=.5, location=(0, 0, .25), rotation=(0, 0, .3))
        cube = bpy.context.object
        cube.modifiers.new('Collision', 'COLLISION')
        change(obj)
        for k, v in own.items():
            setattr(obj.physika_cloth, k, v)
        save(root, 'clear')
        assert addon.bake_cloth(obj)['ok'] and mod.point_cache.is_baked
        through, near = 0, 1.
        for frame in range(1, 25):
            scene.frame_set(frame)
            x, t, of = triangles(obj, *(o for o in bpy.data.objects if o.collision and o.collision.use))
            through += cloth.library().crossed(x, t[of == 0], t[of > 0])
            if frame > 12:
                near = min(near, x[np.unique(t[of == 0])][:, 2][np.abs(x[np.unique(t[of == 0])][:, :2]).max(1) < .15].min() - .5)
        assert not through, through
        return obj, near

    def subdivided(obj):
        obj.modifiers.new('Subdivision', 'SUBSURF').levels = 2

    def pressed(obj):
        """A book that is set down on it, 3 mm above the cube: no room between them for what its edges ask for."""
        subdivided(obj)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, .6), scale=(.24, .17, .03))
        book = bpy.context.object
        book.modifiers.new('Collision', 'COLLISION')
        for frame, z in (12, .6), (18, .518):
            book.location.z = z
            book.keyframe_insert('location', frame=frame)

    def shell(obj):
        m = obj.modifiers.new('Solidify', 'SOLIDIFY')
        m.thickness = .01
        m.offset = -1
        obj.scale = 1, 1.2, 2

    def large(obj):
        """Two rows of squares become faces of six corners."""
        mesh, n = obj.data, 14
        points = [k.co.copy() for k in mesh.vertices]
        w = n + 1
        faces = [(a, a + 1, a + 2, a + w + 2, a + w + 1, a + w) for j in range(n) for a in range(j * w, j * w + n, 2)]
        mesh.clear_geometry()
        mesh.from_pydata(points, [], faces)

    def far(obj):
        c = cloth.modifier(obj).collision_settings
        c.distance_min, c.self_distance_min = .015, .005
        bpy.data.objects['Cube'].collision.thickness_outer = .02

    dropped(subdivided)
    dropped(pressed, 45)
    assert dropped(shell)[1] > 0
    obj, near = dropped(large)
    first = obj.modifiers[0]
    assert first.name == 'Physika Triangulate' and first.min_vertices == 5 and near < .002, near
    cloth.free(obj) # Delete Bake
    assert cloth.outlived(obj)
    Window(obj).draw() # the panel, which Blender draws anew then
    assert bpy.app.timers.is_registered(cloth.restack)
    cloth.restack()
    assert [m.type for m in obj.modifiers] == ['CLOTH'], list(obj.modifiers)
    assert addon.bake_cloth(obj)['ok'] and obj.modifiers[0].type == 'TRIANGULATE'
    want, frame = shown(obj, 20), cloth.modifier(obj).point_cache
    obj.modifiers.new('Subdivision', 'SUBSURF').levels = 0
    for m in obj.modifiers: # what goes through them meanwhile, here as in Blender, finds all of them
        bpy.context.view_layer.update()
    assert len(obj.modifiers) == 3 and bpy.app.timers.is_registered(cloth.restack)
    cloth.restack()
    assert [m.type for m in obj.modifiers] == ['CLOTH', 'SUBSURF'] and frame.is_baked
    assert apart(want, shown(obj, 20)) < 1e-6 # and its frames are still there
    # A flag held 2 mm from a pole that it is smoothed around: there the pole asks for no more room than the pins have.
    x = np.array([(a, b, c) for c in (-1, 1) for a in (0, .06) for b in (-.03, .03)], 'f8')
    t = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    free = cloth.room(x, t, np.array([(.062, 0, 0), (.062, 0, .5)]), .012)
    assert abs(free[2] - .002) < 1e-6 and free.max() <= .012 and abs(free[0] - .0095) < 1e-6, free
    assert (cloth.room(x, t, x[:0], .012) == .012).all()
    near = dropped(far, distance=True)[1]
    assert .02 < near < .04, near # Distance 15 mm and Thickness Outer 20 mm

    # Four kilometres out, rounding world coordinates into the cache can
    # use up more than half the thickness of cotton. Only the body gap grows.
    scene, obj, mod = sheet()
    for x, explicit in ((4000, False), (4095.75, False), (4000, True)):
        for o in (obj, scene.objects['Ball']):
            o.location.x, o.location.y = x, -2500
        obj.physika_cloth.distance = explicit
        mod.collision_settings.distance_min = .003
        read = cloth.Read(bpy.context, [obj])
        try:
            made = read.frame(read.first)[0]
            gap = made['away'][0, 0]
            if explicit:
                assert abs(gap - .003) < 1e-8
            elif x > 4095:
                assert .00027 < gap * cloth.LIES < .00028
            else:
                assert made['fabric'][0]['thickness'] / 2 < .00017 <= gap * cloth.LIES < .00018
        finally:
            read.close()


def folds(root):
    """Blender cuts a face the other way once it is folded. Neither a body nor the cloth has other faces then."""
    scene, obj, mod = sheet(ball=False)
    mesh = bpy.data.meshes.new('Leaf')
    mesh.from_pydata([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1)], [], [(0, 1, 2, 3)])
    leaf = bpy.data.objects.new('Leaf', mesh)
    scene.collection.objects.link(leaf)
    leaf.shape_key_add(name='Basis')
    up = leaf.shape_key_add(name='Up')
    for i in 1, 3: # folded along 0 2, past a right angle
        up.data[i].co = -.1 * mesh.vertices[i].co.x, -.1 * mesh.vertices[i].co.y, .5
    for frame, value in (3, 0), (8, 1):
        up.value = value
        up.keyframe_insert('value', frame=frame)
    leaf.modifiers.new('Collision', 'COLLISION')
    cuts = set()
    for frame in 1, 8:
        scene.frame_set(frame)
        e = leaf.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        e.calc_loop_triangles()
        cuts.add(tuple(tuple(k.vertices) for k in e.loop_triangles))
    assert len(cuts) == 2, cuts
    save(root, 'folds')
    assert addon.bake_cloth(obj)['ok']


def held(degrees, thick=0., offset=-1, scale=(1, 1, 1)):
    """A sheet that is held everywhere and folded by a shape key along the diagonal from the first corner of each face to its third, so its points
    are the same on every device. Upwards, or down if below zero. With a Solidify if `thick`, as Blender makes it, not centred, or with this Offset."""
    scene, obj, mod = sheet(n=14, ball=False)
    obj.scale = scale
    if thick:
        solid = obj.modifiers.new('Solidify', 'SOLIDIFY')
        solid.thickness = thick
        assert solid.offset == -1
        solid.offset = offset
    obj.vertex_groups.new(name='Pin').add([v.index for v in obj.data.vertices], 1, 'REPLACE')
    mod.settings.vertex_group_mass = 'Pin'
    obj.shape_key_add(name='Basis')
    fold, half = obj.shape_key_add(name='Fold'), np.radians(degrees / 2)
    for k, v in zip(fold.data, obj.data.vertices):
        along, across = (v.co.x + v.co.y) / 2, (v.co.x - v.co.y) / 2
        out = across * np.cos(half)
        k.co = along + out, along - out, v.co.z + abs(across) * 2 ** .5 * np.sin(half)
    for frame, value in (1, 0), (12, 1):
        fold.value = value
        fold.keyframe_insert('value', frame=frame)
    return scene, obj, mod


def teeth(root):
    """A narrow fold is drawn along the diagonals that were computed, also where it goes through nothing: else its edge is a saw."""
    def other():
        """How many triangles are drawn along another diagonal, in all frames."""
        known = {frozenset(t) for t in list(cloth.takes.values())[-1].read[0][0]['triangle'].tolist()}
        some = 0
        for f in range(1, 13):
            scene.frame_set(f)
            mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
            mesh.calc_loop_triangles()
            for t in mesh.loop_triangles: # the points of a Solidify's other side come behind all of the first; its rim has faces of its own
                own = frozenset(k % len(obj.data.vertices) for k in t.vertices)
                some += len(own) == 3 and own not in known
        return some

    def bent():
        """Whether the cloth itself has a quad that Blender turns."""
        ours, = cloth.cuts_of(obj)
        ours.show_viewport = False
        some = other()
        ours.show_viewport = True
        return some

    def needed():
        """The modifier is there, with it all is drawn as computed, and without it something isn't."""
        ours, = cloth.cuts_of(obj)
        assert not other(), other()
        ours.show_viewport = False
        assert other(), 'this has to be folded past a right angle, where Blender turns a quad'
        ours.show_viewport = True
    scene, obj, mod = held(100)
    save(root, 'teeth')
    addon.bake_cloth(obj)
    needed()
    # Another bake over this one and a part that goes on keep that one, and Delete Bake takes it away.
    addon.bake_cloth(obj)
    needed()
    scene.frame_set(6)
    addon.bake_cloth(obj, from_this_frame=True)
    needed()
    cloth.free(obj)
    cloth.restack() # what Blender's timer does
    assert not cloth.cuts_of(obj)
    # What is subdivided behind the cloth is smooth whatever the cut, and would look worse for it.
    obj.modifiers.new('Subdivision', 'SUBSURF')
    addon.bake_cloth(obj)
    assert [m.type for m in obj.modifiers] == ['CLOTH', 'SUBSURF']
    # The only sharp fold is in the frames that Go On copies. Blender's
    # Free Bake took the modifier away while the sheet lay flat again.
    scene, obj, mod = held(120)
    fold = obj.data.shape_keys.key_blocks['Fold']
    for frame, value in ((4, 1), (8, 0), (12, 0)):
        fold.value = value
        fold.keyframe_insert('value', frame=frame)
    save(root, 'early-fold')
    addon.bake_cloth(obj)
    needed()
    cloth.unbake(obj, mod.point_cache)
    cloth.restack()
    assert not cloth.cuts_of(obj)
    scene.frame_set(10)
    addon.bake_cloth(obj, from_this_frame=True)
    needed()
    # Nothing is folded far: none comes.
    scene, obj, mod = held(80)
    save(root, 'teeth')
    addon.bake_cloth(obj)
    assert not cloth.cuts_of(obj) and not other()
    # What counts is the side that is drawn, not the middle of the fabric: this one's is folded by 100 degrees, its middle by some 83.
    scene, obj, mod = held(100, .06)
    save(root, 'teeth')
    addon.bake_cloth(obj)
    needed()
    # Its other side counts as well: here the first is folded by 70 degrees, the second by 114, or 104 with Even Thickness. Also where the object is
    # mirrored, turned inside out or scaled unevenly, and with Offset above -1, up to a cloth that isn't drawn itself, only a shell around it.
    for fold, offset, scale, even in ((-70, -1, (1, 1, 1), False), (-70, -1, (1, 1, 1), True), (-70, -1, (-1, 1, 1), False), (-70, -1, (-1, -1, -1), True), (70, 1, (1, 1, 1), False),
                                      (70, 1, (1, -1, 1), False), (80, 0, (1, 1, 1), False), (80, 0, (1, 1, -1), False), (80, .4, (-1, 1, 1), False), (-70, -1, (-1, .8, 1.3), False)):
        scene, obj, mod = held(fold, .06, offset, scale)
        solid = obj.modifiers['Solidify']
        solid.use_even_offset = even
        save(root, 'teeth')
        addon.bake_cloth(obj)
        try:
            needed()
            solid.show_viewport = False
            assert obj.modifiers['Physika Triangulate'] and not bent(), 'the cloth itself is folded far here, this shows nothing'
        except (AssertionError, ValueError) as exc:
            raise AssertionError(fold, offset, scale, even, str(exc)) from exc
        solid.show_viewport = True
    # Two sides, none folded far: none comes, mirrored or not. With the wrong sign the second of these would get one.
    for scale in (1, 1, 1), (-1, 1, 1):
        scene, obj, mod = held(70, .06, -1, scale)
        save(root, 'teeth')
        addon.bake_cloth(obj)
        assert not cloth.cuts_of(obj) and not other(), (scale, other())
    # An object whose scale is keyed is judged by that of each frame: Blender cuts by its own lengths, and there this is folded by 80 degrees only.
    for scale in (1, 1, 1.4), (-1, 1, 1.4):
        scene, obj, mod = held(80)
        for frame, now in (1, (1, 1, 1)), (12, scale):
            obj.scale = now if frame > 1 else (scale[0], 1, 1)
            obj.keyframe_insert('scale', frame=frame)
        save(root, 'teeth')
        addon.bake_cloth(obj)
        assert not cloth.cuts_of(obj) and not other(), (scale, other())
    # With the cut for large faces missing in front, the one behind is still found: it isn't put there twice, and is taken away.
    scene, obj, mod = held(100)
    obj.shape_key_clear()
    obj.data.clear_geometry()
    obj.data.from_pydata([(0, 0, 0), (1, 0, 0), (1.5, 1, 0), (.5, 1.5, 0), (-.5, 1, 0)], [], [(0, 1, 2, 3, 4)])
    for folded, want in (True, ['TRIANGULATE', 'CLOTH', 'TRIANGULATE']), (False, ['TRIANGULATE', 'CLOTH']):
        cloth.uncut(obj)
        cloth.cut_at(obj, 1, quad_method='FIXED', ngon_method='CLIP')
        cloth.as_computed(obj, mod, folded)
        assert [m.type for m in obj.modifiers] == want, (folded, [m.type for m in obj.modifiers])
    # What we take for these sides is what Blender draws, whatever Offset says.
    scene, obj, mod = held(-70, .06)
    solid = obj.modifiers['Solidify']
    shape = [np.array(k, 'i4') for k in ([v for p in obj.data.polygons for v in p.vertices], [p.loop_start for p in obj.data.polygons])]
    part, reader = SimpleNamespace(obj=obj, mod=mod), SimpleNamespace(off=(), metres=1.)
    mod.show_viewport = False # its shape key alone
    for f in 6, 12:
        scene.frame_set(f)
        for solid.offset, solid.thickness, solid.use_even_offset in (-1, .06, False), (-1, .06, True), (.4, .06, False), (0, .06, False), (1, .06, True), (1, -.06, False):
            solid.show_viewport = False
            x = np.array([v.co for v in obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices], float)
            solid.show_viewport = True
            y = np.array([v.co for v in obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices], float)
            *_, ends, even = cloth.solid(part, shape, reader)
            sides = cloth.shells(x, *shape, ends, even)
            off = min(abs(np.vstack(k) - y).max() for k in (sides, sides[::-1]))
            assert off < (2e-3 if even else 1e-5), (f, solid.offset, solid.thickness, even, off) # of 60 mm
    # Where that can't be told the cloth itself is judged, as without a Solidify.
    assert cloth.solid(part, shape, reader)
    for key, value, back in ('vertex_group', 'Pin', ''), ('thickness_clamp', 1, 0), ('solidify_mode', 'NON_MANIFOLD', 'EXTRUDE'), ('use_quality_normals', True, False), ('use_rim_only', True, False):
        setattr(solid, key, value)
        assert cloth.solid(part, shape, reader) is None, key
        setattr(solid, key, back)
    second = obj.modifiers.new('Second', 'SOLIDIFY')
    assert cloth.solid(part, shape, reader) is None
    obj.modifiers.remove(second)
    assert cloth.solid(part, shape, reader)
    solid.keyframe_insert('thickness', frame=1)
    assert cloth.solid(part, shape, reader) is None
    # One that falls and folds as it likes, with a Solidify as most have it.
    scene, obj, mod = sheet(n=40)
    obj.modifiers.new('Solidify', 'SOLIDIFY').thickness = .005
    save(root, 'teeth')
    addon.bake_cloth(obj)
    assert not other(), other()


def creased(root):
    """Quads that Blender cuts from their second corner on the first frame: the others keep their guard, as long as that draws fewer wrong in all.
    When a fold counts, and a second bake."""
    def judged(at_first, now, scale=(1, 1, 1)):
        mesh = bpy.data.meshes.new('Quads')
        mesh.from_pydata(at_first, [], [(0, 1, 2, 3), (4, 5, 6, 7)])
        shape = cloth.shape_of(mesh)
        take = SimpleNamespace(quads=[cloth.quads((*shape, 8), shape[2])], cuts=[0, 8], solid=[None], folded={}, stands=1, turns=[[0, 0]])
        cloth.Take.judge(take, np.array(now, 'f8') * scale, None, dict(turned=[np.diag(scale)]))
        return int((~take.quads[0][1]).sum()), bool(take.folded)
    flat = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (3, 0, 0), (4, 0, 0), (4, 1, 0), (3, 1, 0)]
    over = lambda x, h: (*x, h)
    bent = [flat[0], over((.4, .6), .1), *flat[2:]] # its second corner lies over the diagonal between the first and the third
    both = [*bent[:5], over((3.4, .6), .1), *flat[6:]]
    assert judged(flat, flat) == (2, False) and judged(flat, bent) == (2, True)
    assert judged(bent, bent) == (1, False) and judged(bent, both) == (1, False) and judged(bent, [*flat[:4], *both[4:]]) == (1, True) # none, one and two wrong by itself, one with it
    steep = [(0, 0, 0), (1, 0, .7), (1, 1, 0), (0, 1, .7), *flat[4:]] # just short of a right angle, and beyond it in the world
    assert not judged(flat, steep)[1] and not judged(flat, steep, (1, 1, 3))[1] and judged(flat, [(a, b, 1.1 * c) for a, b, c in steep], (1, 1, .3))[1]

    # What was counted during the bake is what Blender draws, and the better of the two is there.
    chosen = []
    for many, thick in (0, 0), (1, 0), (6, 0), (30, 0), (6, .02), (30, .02): # the last two mirrored and with a Solidify, whose both sides count
        scene, obj, mod = sheet(n=16)
        x, faces = [v.co.copy() for v in obj.data.vertices], [tuple(p.vertices) for p in obj.data.polygons]
        for k in np.random.default_rng(many).choice(len(faces), many, replace=False):
            a, b, c, d = faces[k]
            faces[k] = b, c, d, a
            x[a] = x[c] + .3 * (x[a] - x[c]) + Vector((0, 0, .01)) # over the diagonal between its neighbours
        obj.data.clear_geometry()
        obj.data.from_pydata(x, [], faces)
        if thick:
            obj.scale.x = -1
            obj.modifiers.new('Solidify', 'SOLIDIFY').thickness = thick
        save(root, 'creased')
        addon.bake_cloth(obj)
        take = list(cloth.takes.values())[-1]
        known, ours = {tuple(sorted(t)) for t in take.read[0][0]['triangle'].tolist()}, cloth.cuts_of(obj)

        def wrong():
            some = 0
            for f in range(1, 13):
                scene.frame_set(f)
                e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                mesh = e.to_mesh()
                mesh.calc_loop_triangles()
                n = len(obj.data.vertices)
                some += len({k for k in ((min(t.vertices) // n, tuple(sorted({v % n for v in t.vertices}))) for t in mesh.loop_triangles) if len(k[1]) == 3 and k[1] not in known}) // 2
                e.to_mesh_clear()
            return some
        with_it = wrong() if ours else None
        for m in ours:
            m.show_viewport = False
        assert not many or take.turns[0][0] == wrong(), (many, take.turns, wrong()) # without any odd one it stops at the first fold
        assert not ours or take.turns[0][1] == with_it, (many, take.turns, with_it)
        assert bool(ours) == (take.turns[0][0] > take.turns[0][1]), (many, take.turns)
        chosen.append(bool(ours))
    assert chosen[0] and not chosen[3], chosen

    scene, obj, mod = sheet()
    judge = cloth.Take.judge
    for fold in True, False: # over the first bake, without Delete Bake
        cloth.Take.judge = (lambda self, *_: self.folded.setdefault(0, self.stands)) if fold else (lambda self, *_: None)
        try:
            addon.bake_cloth(obj)
        finally:
            cloth.Take.judge = judge
        assert bool(cloth.cuts_of(obj)) == fold, list(obj.modifiers)


def pinned(root):
    scene, obj, mod = sheet(ball=False)
    obj.vertex_groups.new(name='Hem').add([v.index for v in obj.data.vertices if v.co.x < -.49], 1, 'REPLACE')
    addon.cloth(obj, 'denim', pins='Hem')
    assert cloth.fabric(mod.settings)[0] == 'denim'
    obj.keyframe_insert('location', frame=1)
    obj.location.y = .2
    obj.keyframe_insert('location', frame=12)
    save(root, 'pinned')
    addon.bake_cloth(obj)
    a, b = shown(obj, 1), shown(obj, 12)
    hem = a[:, 0] < -.49
    assert abs(b[hem] - a[hem] - (0, .2, 0)).max() < 1e-6 and b[~hem, 2].min() < a[0, 2] - .02


def rest(root):
    """Shrink takes the sheet to its size in one frame and leaves it there, as Blender's does."""
    scene, obj, mod = sheet(ball=False)
    scene.gravity = 0, 0, 0
    mod.settings.shrink_min = .1
    save(root, 'rest')
    addon.bake_cloth(obj)
    for f in 2, 6, 12:
        assert abs(np.ptp(shown(obj, f), axis=0)[:2] - .9).max() < .005, (f, np.ptp(shown(obj, f), axis=0))

    # Same metre-wide cotton hinge as the standalone rest_shape test.
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.gravity, scene.frame_end, scene.render.fps = (0, 0, 0), 12, 24
    mesh = bpy.data.meshes.new('Hinge')
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0)], [], [(0, 1, 2), (1, 0, 3)])
    obj = bpy.data.objects.new('Hinge', mesh)
    scene.collection.objects.link(obj)
    obj.vertex_groups.new(name='Held').add([0, 1, 2], 1., 'REPLACE')
    obj.shape_key_add(name='Basis')
    key = obj.shape_key_add(name='Fold')
    key.data[3].co = (0, -.8, .6)
    for frame in range(1, 9):
        key.value = (frame - 1) / 7
        key.keyframe_insert('value', frame=frame)
    addon.cloth(obj, pins='Held')
    mod = cloth.modifier(obj)
    mod.settings.use_dynamic_mesh = True
    mod.point_cache.frame_end = 12
    scene.frame_set(1)
    save(root, 'hinge')
    addon.bake_cloth(obj)
    height = shown(obj, 12)[3, 2]
    assert abs(height - .7331e-6) < .05e-6, height


def shrinks(root):
    """A cloth whose Shrink is animated takes no speed from one that is baked with it, nor much from itself, and turning a rest shape is no change."""
    def bake(two):
        scene, obj, mod = sheet(ball=False)
        scene.gravity = 0, 0, 0
        bpy.ops.object.effector_add(type='WIND', location=(0, 0, -3))
        bpy.context.object.field.strength = 300
        obj.modifiers.new('Collision', 'COLLISION')
        if two:
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=1, location=(3, 0, .72))
            other = bpy.context.object
            addon.cloth(other)
            other.modifiers.new('Collision', 'COLLISION')
            m = cloth.modifier(other)
            m.point_cache.frame_end = 12
            for f, v in (1, 0), (12, .3):
                m.settings.shrink_min = v
                m.settings.keyframe_insert('shrink_min', frame=f)
            assert len(cloth.together(bpy.context, obj)) == 2
        save(root, f'shrinks{two}')
        addon.bake_cloth(obj)
        return [shown(o, 12)[:, 2].mean() - .72 for o in ((obj, other) if two else (obj,))], shown(other, 12) if two else None

    (alone,), _ = bake(0)
    (beside, itself), small = bake(1)
    assert alone > .05 and abs(beside - alone) < .02 * alone and itself > .5 * alone, (alone, beside, itself)
    assert np.ptp(small[:, 0]) < .8, np.ptp(small[:, 0])
    x = np.random.default_rng(1).random((4, 3))
    a = dict(rest=x, triangle=np.array([[0, 1, 2], [1, 2, 3]]))
    turned = dict(a, rest=x[:, [1, 2, 0]] + 5)
    assert cloth.jumped(a, turned) is None and list(cloth.jumped(a, dict(a, shrink=np.array([1, .9])))) == [0, 1, 1, 1]
    wires = dict(a, triangle=np.zeros((0, 3), 'i4'), strut=np.array([[0, 1], [2, 3]]), strut_length=np.ones(2))
    assert cloth.jumped(wires, wires) is None and list(cloth.jumped(wires, dict(wires, strut_length=np.array([1, 1.1])))) == [0, 0, 1, 1]


def sewn(root):
    scene, obj, mod = sheet(ball=False)
    scene.gravity = 0, 0, 0
    mesh = bpy.data.meshes.new('Panels')
    mesh.from_pydata([(x, y, 0) for x in (-.15, -.05, .05, .15) for y in (0, .1)], [(2, 4), (3, 5)],
                     [(0, 2, 3, 1), (4, 6, 7, 5)])
    obj.data = mesh
    mod.settings.use_sewing_springs = True
    save(root, 'sewn')
    addon.bake_cloth(obj)
    p = shown(obj, 12)
    assert np.linalg.norm(p[2:4] - p[4:6], axis=1).max() < .001


    # With a limit a thread lifts what it can carry in Blender: 1000 N for 1, against a point's mass.
    def lifted(share):
        scene, obj, mod = sheet(ball=False)
        mesh = bpy.data.meshes.new('Panels')
        mesh.from_pydata([(x, y, z) for z in (0, -.03) for y in (0, .1) for x in (0, .1)], [(i, i + 4) for i in range(4)],
                         [(0, 1, 3, 2), (4, 5, 7, 6)])
        obj.data = mesh
        obj.vertex_groups.new(name='Pin').add([0, 1, 2, 3], 1, 'REPLACE')
        mod.settings.vertex_group_mass, mod.settings.use_sewing_springs = 'Pin', True
        mod.settings.sewing_force_max = share * mod.settings.mass * 9.81 / 1000
        save(root, 'lifted')
        addon.bake_cloth(obj)
        p = shown(obj, 12)[:, 2]
        return p[4:].mean() - p[:4].mean()
    assert lifted(.8) < -.05 and lifted(1.5) > -.005, (lifted(.8), lifted(1.5))

    # Only the two stitch ends draw together. An unrelated loose point
    # still lands on the floor when Sewing is on.
    scene, obj, mod = sheet(end=9, z=.12, ball=False)
    mesh = bpy.data.meshes.new('Stitch and stray point')
    mesh.from_pydata([(0, 0, 0), (.1, 0, 0), (0, .1, 0), (-.02, 0, 0), (-.2, .04, 0)],
                     [(0, 3)], [(0, 1, 2)])
    obj.data = mesh
    obj.vertex_groups.new(name='Pin').add([0, 1, 2], 1, 'REPLACE')
    mod.settings.vertex_group_mass, mod.settings.use_sewing_springs = 'Pin', True
    bpy.ops.mesh.primitive_plane_add()
    bpy.context.object.modifiers.new('Floor', 'COLLISION')
    save(root, 'sewn_stray')
    addon.bake_cloth(obj)
    p = shown(obj, 9)
    assert np.linalg.norm(p[3] - p[0]) < .001 and -.001 < p[4, 2] < .02, p


def windy(root):
    """A sheet hit square on by the wind goes at once as the traction and its weight say."""
    scene, obj, mod = sheet(end=3, ball=False)
    scene.gravity = 0, 0, 0
    bpy.ops.object.effector_add(type='WIND', location=(0, 0, 0))
    bpy.context.object.field.strength = 100
    bpy.context.object.field.flow = 0
    save(root, 'windy')
    addon.bake_cloth(obj)
    up = shown(obj, 2)[:, 2].mean() - shown(obj, 1)[:, 2].mean()
    # 20 S / fps in N/m2, against the weight that Blender's cloth has.
    heavy = mod.settings.mass * len(obj.data.vertices)
    want = 20 * 100 / 24 / heavy / 24 ** 2 / 2
    assert .9 * want < up < 1.1 * want, (up, want)


def fielded(root):
    """Grids and textures are gone after the bake, and a bake goes on without them. An error while the scene is read puts it back."""
    scene, obj, mod = sheet(end=8, ball=False)
    tex = bpy.data.textures.new('Clouds', 'CLOUDS')
    bpy.ops.object.effector_add(type='TEXTURE', location=(0, 0, 0))
    field = bpy.context.object.field
    field.texture, field.strength, field.texture_mode, field.texture_nabla = tex, 300, 'GRADIENT', .025
    save(root, 'fielded')
    addon.bake_cloth(obj)
    want = shown(obj, 8)
    assert np.ptp(want[:, 2]) > 1e-3 and set(bpy.data.textures) == {tex}, (np.ptp(want[:, 2]), list(bpy.data.textures))
    scene.frame_set(4)
    addon.bake_cloth(obj, from_this_frame=True)
    assert np.array_equal(want, shown(obj, 8)) and set(bpy.data.textures) == {tex}

    class Pressed(panel.Baking):
        report = staticmethod(lambda kind, text: said.append(text))
        here = False
    said, real, whole = [], cloth.cloth_fields.Fields.sample, set(bpy.data.objects)
    bpy.context.view_layer.objects.active = obj
    this = Pressed()
    this.job = this.start(bpy.context)
    try:
        cloth.cloth_fields.Fields.sample = lambda *_: {}[1]
        assert this.modal(bpy.context, SimpleNamespace(type='TIMER', value='')) == {'CANCELLED'}
    finally:
        cloth.cloth_fields.Fields.sample = real
    assert said and cloth.job is None and not obj.hide_viewport and set(bpy.data.objects) == whole, said

    # A switched-off body holds no wind back, one in a hidden collection holds no cloth.
    reach = []
    for on in True, False:
        scene, obj, mod = sheet(end=8, ball=False)
        bpy.ops.object.effector_add(type='WIND', location=(0, 0, -2))
        bpy.context.object.field.strength, bpy.context.object.field.use_absorption = 1000, True
        bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, -1))
        wall = bpy.context.object
        wall.modifiers.new('Collision', 'COLLISION')
        wall.collision.absorption, wall.collision.use = 1, on
        save(root, 'fielded')
        addon.bake_cloth(obj)
        reach.append(shown(obj, 8)[:, 2].mean())
    assert reach[1] > reach[0] + .1, reach
    # What holds wind back is read only if a wind heeds it, and a baked garment from its bake: Blender would compute a copy anew.
    wall.collision.use = True
    wall.modifiers.new('Smooth', 'SUBSURF')
    wind = next(o for o in bpy.data.objects if o.field and o.field.type == 'WIND')
    def copies():
        read = cloth.Read(bpy.context, [obj])
        some = [o.name.partition('.')[0] for o in read.copies]
        read.close()
        return some.count(wall.name.partition('.')[0]), some
    assert copies()[0] == 2, copies()
    wind.field.use_absorption = False
    assert copies()[0] == 1, copies()
    wind.field.use_absorption = True
    wall.modifiers.move(wall.modifiers.find(wall.modifiers.new('Cloth', 'CLOTH').name), 0)
    save(root, 'fielded')
    with bpy.context.temp_override(point_cache=wall.modifiers[0].point_cache, object=wall, active_object=wall):
        bpy.ops.ptcache.bake(bake=True)
    assert wall.modifiers[0].point_cache.is_baked and copies()[0] == 0, copies()
    for hidden in False, True:
        scene, obj, mod = sheet(end=12)
        ball, outer, inner = bpy.data.objects['Ball'], bpy.data.collections.new('Outer'), bpy.data.collections.new('Inner')
        scene.collection.objects.unlink(ball)
        outer.children.link(inner)
        inner.objects.link(ball)
        inner.hide_viewport = hidden
        shows = bpy.data.objects.new('Shows', None)
        shows.instance_type, shows.instance_collection = 'COLLECTION', outer
        scene.collection.objects.link(shows)
        save(root, 'fielded')
        addon.bake_cloth(obj)
        assert (shown(obj, 12)[40, 2] > .68) != hidden


def pairs(root):
    """Among cloths that are baked together who meets whom, and how close to a body each comes, is as it is without the others."""
    def cloths(*places):
        scene, first, mod = sheet(end=16, ball=False)
        scene.collection.objects.unlink(first)
        some = []
        for name, x, z, size in places:
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=size, location=(x, 0, z))
            obj = bpy.context.object
            obj.name = name
            addon.cloth(obj)
            cloth.modifier(obj).point_cache.frame_end = 16
            obj.modifiers.new('Collision', 'COLLISION')
            some.append(obj)
        return scene, some

    def only(obj, *others):
        c = bpy.data.collections.new('Of ' + obj.name)
        for o in others:
            c.objects.link(o)
        cloth.modifier(obj).collision_settings.collection = c
    # The one above and the one below heed only a third, far away, which heeds both.
    scene, (low, top, far) = cloths(('Low', 0, .72, 1), ('Top', 0, .75, .6), ('Far', 5, .75, .5))
    low.vertex_groups.new(name='Pin').add([v.index for v in low.data.vertices if abs(v.co.x) > .49], 1, 'REPLACE')
    cloth.modifier(low).settings.vertex_group_mass = 'Pin'
    only(low, far), only(top, far)
    save(root, 'chain')
    assert set(addon.bake_cloth(low)['objects']) == {'Low', 'Top', 'Far'}
    assert shown(top, 16)[:, 2].max() < -.5, shown(top, 16)[:, 2].max()
    only(low, far, top) # now one of the two heeds the other
    addon.bake_cloth(low)
    assert shown(top, 16)[:, 2].min() > .3, shown(top, 16)[:, 2].min()
    # Two on one floor, each with a distance of its own, and points that only one of them leaves out of Self Collision.
    scene, some = cloths(('Near', 0, .11, .5), ('High', 3, .11, .5))
    bpy.ops.mesh.primitive_plane_add(size=20)
    bpy.context.object.modifiers.new('Collision', 'COLLISION')
    bpy.context.object.collision.thickness_outer = .002
    for obj, far in zip(some, (.005, .1)):
        c = cloth.modifier(obj).collision_settings
        obj.physika_cloth.distance, c.self_distance_min, c.distance_min = True, .03, far
    some[0].vertex_groups.new(name='Out').add([0, 1], 1, 'REPLACE')
    cloth.modifier(some[0]).collision_settings.vertex_group_self_collisions = 'Out'
    save(root, 'floor')
    addon.bake_cloth(some[0])
    z = [shown(o, 16)[:, 2].min() for o in some]
    assert abs(z[0] - .007) < 1e-3 and abs(z[1] - .102) < 2e-3, z


def excluded(root):
    """A row of faces that is painted lets a body through, though all faces around it aren't. The next row doesn't."""
    for row, far in (4, 0), (6, .01):
        scene, obj, mod = sheet(n=8, ball=False)
        scene.use_gravity = False
        ys = np.unique(np.round([v.co.y for v in obj.data.vertices], 5))
        obj.vertex_groups.new(name='Out').add([v.index for v in obj.data.vertices if ys[4] - 1e-4 < v.co.y < ys[5] + 1e-4], 1, 'REPLACE')
        mod.collision_settings.vertex_group_object_collisions = 'Out'
        bpy.ops.mesh.primitive_cone_add(vertices=6, radius1=.02, depth=.1, location=(.03, (ys[row] + ys[row + 1]) / 2, .6))
        thorn = bpy.context.object
        thorn.modifiers.new('Collision', 'COLLISION')
        thorn.keyframe_insert('location', frame=1)
        thorn.location.z = .74
        thorn.keyframe_insert('location', frame=12)
        save(root, f'row{row}')
        addon.bake_cloth(obj)
        moved = apart(shown(obj, 12), shown(obj, 1))
        assert moved > far if far else moved < 1e-5, (row, moved)

    # A point meets its own sheet first, then a separate floor. The two
    # exclusion groups must let it through just the surface they name.
    scene, obj, mod = sheet(end=10, z=.12, ball=False)
    mesh = bpy.data.meshes.new('Sheet and loose points')
    mesh.from_pydata([(-.3, -.2, 0), (.3, -.2, 0), (.3, .2, 0), (-.3, .2, 0)] +
                     [(x, .04, .05) for x in (-.2, -.1, .15, .2)], [], [(0, 1, 2, 3)])
    obj.data = mesh
    obj.vertex_groups.new(name='Pin').add([0, 1, 2, 3], 1, 'REPLACE')
    obj.vertex_groups.new(name='Self').add([5, 7], 1, 'REPLACE')
    obj.vertex_groups.new(name='Other').add([6, 7], 1, 'REPLACE')
    mod.settings.vertex_group_mass = 'Pin'
    mod.collision_settings.vertex_group_self_collisions = 'Self'
    mod.collision_settings.vertex_group_object_collisions = 'Other'
    bpy.ops.mesh.primitive_plane_add()
    bpy.context.object.modifiers.new('Floor', 'COLLISION')
    save(root, 'loose_exclusions')
    addon.bake_cloth(obj)
    z = shown(obj, 10)[4:, 2]
    assert abs(z[[0, 2]] - .12).max() < .01 and -.001 < z[1] < .02 and z[3] < -.05, z


def filled(root):
    """Custom Volume is a matter of what is closed, by its faces or by sewing. An open piece of the same mesh stays where it is."""
    scene, obj, mod = sheet(end=6, z=0, ball=False)
    bpy.ops.mesh.primitive_cube_add(size=.3)
    cube = bpy.context.object
    p, t = [tuple(v.co) for v in cube.data.vertices], [tuple(f.vertices) for f in cube.data.polygons]
    bpy.data.objects.remove(cube)
    mesh = bpy.data.meshes.new('Both')
    mesh.from_pydata(p + [(1, 0, 0), (1.2, 0, 0), (1.1, .2, 0)], [], t + [(8, 9, 10)])
    obj.data, scene.use_gravity = mesh, False
    mod.settings.use_pressure = mod.settings.use_pressure_volume = True
    mod.settings.uniform_pressure_force, mod.settings.target_volume = 0, .054
    save(root, 'filled')
    addon.bake_cloth(obj)
    x = shown(obj, 6)
    assert np.abs(x[:8]).max() > .151 and apart(x[8:], shown(obj, 1)[8:]) < 1e-4, (np.abs(x[:8]).max(), x[8:])

    # Two sheets that sewing makes a cushion of are closed as well, one of them alone isn't.
    n = 6
    p = [(.4 * i / n, .4 * j / n, .03 * k) for k in (1, 0) for j in range(n + 1) for i in range(n + 1)]
    top = [(a, a + 1, a + n + 2, a + n + 1) for a in range(n * (n + 1)) if a % (n + 1) < n]
    m = (n + 1) ** 2
    def held(rim):
        scene, obj, mod = sheet(end=12, z=0, ball=False)
        mesh = bpy.data.meshes.new('Cushion')
        mesh.from_pydata(p, [(k, k + m) for k in rim], top + [tuple(a + m for a in f[::-1]) for f in top])
        obj.data, scene.use_gravity = mesh, False
        s = mod.settings
        s.use_sewing_springs = s.use_pressure = s.use_pressure_volume = True
        s.uniform_pressure_force, s.pressure_factor, s.target_volume = 0, 50, .0096
        save(root, 'cushion')
        addon.bake_cloth(obj)
        x, f = shown(obj, 12), np.array([f.vertices for f in obj.data.polygons])
        t = np.vstack([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
        return np.einsum('ij,ij->', x[t[:, 0]], np.cross(x[t[:, 1]], x[t[:, 2]])) / 6
    rim = [k for k in range(m) if k % (n + 1) in (0, n) or k // (n + 1) in (0, n)]
    full, open_ = held(rim), held([k for k in rim if k % (n + 1) < n])
    assert abs(full / .0096 - 1) < .15 and open_ < .006, (full, open_)

    # Sewing alone closes nothing: only what threads join all round can be told which pressure lifts it.
    def lifts(faces, threads):
        scene, obj, mod = sheet(end=12, z=0, ball=False)
        mesh = bpy.data.meshes.new('Cushion')
        mesh.from_pydata(p, threads, faces)
        obj.data, s = mesh, mod.settings
        s.use_sewing_springs = s.use_pressure = True
        s.uniform_pressure_force, s.mass = 0, 1
        return cloth.lift(obj)
    under = [tuple(a + m for a in f[::-1]) for f in top]
    assert lifts(top + under, [(k, k + m) for k in rim]) > 0
    assert lifts(top + under, []) is None and lifts(top, []) is None
    assert lifts(top + under, [(k, k + m) for k in rim if k % (n + 1) < n]) is None


def carried(root):
    """How far pressure moves the wide sides of a flat box is no matter of how often its walls are cut. The panel says when it can't lift them."""
    def moved(rows, n=16):
        scene, obj, mod = sheet(end=3, z=0, ball=False)
        ring = [(i, 0) for i in range(n)] + [(n, i) for i in range(n)] + [(i, n) for i in range(n, 0, -1)] + [(0, i) for i in range(n, 0, -1)]
        at = {}
        def point(i, j, k):
            return at.setdefault((i, j, k), len(at))
        faces = [q if k else q[::-1] for k in (rows, 0) for i in range(n) for j in range(n) for q in [[point(i + a, j + b, k) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]]]
        faces += [[point(*a, k), point(*b, k), point(*b, k + 1), point(*a, k + 1)] for a, b in zip(ring, ring[1:] + ring[:1]) for k in range(rows)]
        mesh = bpy.data.meshes.new('Slab')
        mesh.from_pydata([(.8 * i / n, .8 * j / n, .06 * k / rows) for i, j, k in at], [], faces)
        obj.data, scene.use_gravity = mesh, False
        mod.settings.use_pressure, mod.settings.uniform_pressure_force = True, 10
        save(root, 'slab')
        addon.bake_cloth(obj)
        x, middle = shown(obj, 3), at[n // 2, n // 2, rows]
        assert cloth.lift(obj) is None
        scene.use_gravity = True
        mod.settings.uniform_pressure_force = 0
        need = cloth.lift(obj)
        assert not bpy.ops.physika.lift_cloth.poll() # baked
        with bpy.context.temp_override(point_cache=mod.point_cache, object=obj, active_object=obj):
            bpy.ops.ptcache.free_bake()
        assert bpy.ops.physika.lift_cloth() == {'FINISHED'} and mod.settings.uniform_pressure_force == np.ceil(2 * need) and cloth.lift(obj) is None
        mod.settings.uniform_pressure_force = 0
        mod.settings.keyframe_insert('uniform_pressure_force', frame=1)
        assert cloth.lift(obj) is None
        return x[middle, 2] - .06, need
    (one, need), (many, same) = moved(1), moved(16)
    assert one > .01 and abs(many / one - 1) < .1 and abs(same / need - 1) < .1 and abs(need / (.3 / .05**2 * 9.81 / 1000) - 1) < .1, (one, many, need, same)


def painted(root):
    """Stiffness painted in all shades is one fabric, alone and beside another cloth. Where it is the slider's highest it is as with the slider there,
    but for what the slider also takes from the presets that it comes nearer to."""
    ends = []
    for how in 'soft', 'stiff', 'painted', 'shades':
        scene, obj, mod = sheet(ball=False)
        s, soft = mod.settings, mod.settings.tension_stiffness
        obj.vertex_groups.new(name='Pin').add([v.index for v in obj.data.vertices if v.co.y > .49], 1, 'REPLACE')
        s.vertex_group_mass, s.mass = 'Pin', 40 * s.mass
        s.bending_stiffness_max, s.shear_stiffness_max = s.bending_stiffness, s.shear_stiffness
        if how == 'stiff':
            s.tension_stiffness = 5 * soft
        s.tension_stiffness_max = 5 * soft
        if how in ('painted', 'shades'):
            group = obj.vertex_groups.new(name='Firm')
            for v in obj.data.vertices:
                group.add([v.index], 1 if how == 'painted' else v.index / len(obj.data.vertices), 'REPLACE')
            s.vertex_group_structural_stiffness = 'Firm'
        if how == 'shades': # and a cloth that heeds it
            obj.modifiers.new('Collision', 'COLLISION')
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=.3, location=(0, 0, 1.5))
            addon.cloth(bpy.context.object)
            cloth.modifier(bpy.context.object).point_cache.frame_end = scene.frame_end
            bpy.context.object.modifiers.new('Collision', 'COLLISION')
        save(root, how)
        addon.bake_cloth(obj)
        ends.append(shown(obj, 12))
    soft, stiff, all_over, shades = ends
    assert apart(stiff, all_over) < .05 * apart(soft, stiff) and apart(soft, stiff) > 1e-3 and np.isfinite(shades).all(), (apart(stiff, all_over), apart(soft, stiff))


def paired(root):
    """Two cloths that heed each other are baked together: the one that hangs gives way under the one that falls on it."""
    def scene_of(two):
        scene, low, mod = sheet(n=12, ball=False)
        group = low.vertex_groups.new(name='Pin')
        group.add([v.index for v in low.data.vertices if abs(v.co.x) > .49], 1, 'REPLACE')
        mod.settings.vertex_group_mass = 'Pin'
        low.modifiers.new('Collision', 'COLLISION')
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=9, y_subdivisions=9, size=.6, location=(0, 0, .75))
        top = bpy.context.object
        top.name = 'Top'
        addon.cloth(top, 'denim')
        cloth.modifier(top).point_cache.frame_end = 12
        if two:
            top.modifiers.new('Collision', 'COLLISION')
        return scene, low, top

    scene, low, top = scene_of(False)
    assert cloth.together(bpy.context, low) == [low]
    save(root, 'alone')
    addon.bake_cloth(low)
    alone = shown(low, 12)
    scene, low, top = scene_of(True)
    assert set(cloth.together(bpy.context, top)) == {low, top}
    save(root, 'paired')
    got = addon.bake_cloth(top)
    assert set(got['objects']) == {'Sheet', 'Top'} and all(cloth.modifier(o).point_cache.is_baked for o in (low, top)), got
    a, b = shown(low, 12), shown(top, 12)
    middle = np.linalg.norm(a[:, :2], axis=1).argmin()
    assert a[middle, 2] < alone[middle, 2] - .001, (a[middle], alone[middle]) # 1.5 mm: cotton's warp, along which it hangs, hardly stretches
    assert b[:, 2].min() > a[:, 2].min() and b[:, 2].max() < .72, (b[:, 2].min(), b[:, 2].max())
    assert apart(shown(low, 1)[:, 2], .72) < 1e-6 and apart(shown(top, 1)[:, 2], .75) < 1e-6
    # From frame 6 on again, with nothing changed, and then with another fabric for one of them.
    scene.frame_set(6)
    addon.bake_cloth(low, from_this_frame=True)
    assert again(apart(a, shown(low, 12)), apart(b, shown(top, 12)))
    cloth.modifier(top).settings.mass *= 3
    scene.frame_set(6)
    addon.bake_cloth(low, from_this_frame=True)
    assert shown(low, 12)[middle, 2] < a[middle, 2] - 1e-3
    # What can't be the same for both is refused by name.
    bpy.ops.mesh.primitive_plane_add(size=4)
    bpy.context.object.modifiers.new('Collision', 'COLLISION')
    def differ(of, name, value, what):
        was = getattr(of, name)
        setattr(of, name, value)
        try:
            addon.bake_cloth(top)
        except addon.Error as exc:
            assert what in str(exc) and 'Top' in str(exc) and 'Sheet' in str(exc), exc
        else:
            raise AssertionError(f'Two of {what} in one computation')
        setattr(of, name, was)
    differ(cloth.modifier(top).settings, 'time_scale', .5, 'Speed Multiplier')
    assert not low.hide_viewport and not top.hide_viewport
    # One that isn't heeded in return is a body, as in Blender.
    cloth.modifier(low).collision_settings.use_collision = False
    assert cloth.together(bpy.context, top) == [top]


def tangled(root):
    """What still goes through something at the end, as it did at the start, is named when the bake ends."""
    scene, low, mod = sheet(n=12, ball=False)
    low.vertex_groups.new(name='Pin').add([v.index for v in low.data.vertices if abs(v.co.y) > .1], 1, 'REPLACE')
    mod.settings.vertex_group_mass = 'Pin'
    low.modifiers.new('Collision', 'COLLISION')
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=9, y_subdivisions=9, size=.6, location=(0, 0, .72), rotation=(np.pi / 2, 0, 0))
    up = bpy.context.object
    up.name = 'Upright'
    addon.cloth(up, 'denim')
    up.vertex_groups.new(name='Pin').add([v.index for v in up.data.vertices if abs(v.co.y) > .1], 1, 'REPLACE') # over and under the other, close to it
    cloth.modifier(up).settings.vertex_group_mass = 'Pin'
    cloth.modifier(up).point_cache.frame_end = mod.point_cache.frame_end = 3
    up.modifiers.new('Collision', 'COLLISION')
    save(root, 'tangled')
    got = addon.bake_cloth(up)
    text = panel.told(got['frames'], got['seconds'], got['device'], got['why'], still=got['still'])
    assert set(got['still']) == {'Sheet', 'Upright'} and 'still go through something as on the first frame' in text, (got, text)
    print(text)
    # The panel says it while the bake runs, from the second frame on.
    knew, step = [], cloth.Take.step
    def stepped(take, *args):
        knew.append(list(take.still))
        return step(take, *args)
    cloth.Take.step = stepped
    try:
        addon.bake_cloth(up)
    finally:
        cloth.Take.step = step
    assert len(knew) == 2 and not knew[0] and set(knew[1]) == {'Sheet', 'Upright'}, knew
    # While it bakes and after it that line stands alone, also beside frames that aren't exact, and in a file that is opened again.
    judge = cloth.Take.judge
    def doubtful(take, *args):
        for f in take.found:
            take.found[f], take.pulled[f] = (True, None), 2.
        # Until the panel was drawn. Outside of Python, as our worker waits: in 4.5 Blender's thread draws nothing while one is in it, see cloth_fields.
        while take.still and not any('Until it comes free' in line for line in map(str, w.lines)) and time.monotonic() < late:
            cloth.cloth_fields.gate.cloth_gate_rest(cloth.cloth_fields.gate.cloth_gate_turn(), .01)
        during.append(' '.join(map(str, w.lines)))
        return judge(take, *args)
    cloth.Take.judge, w, late, during = doubtful, Window(up), time.monotonic() + 60, []
    try:
        w.press()
        assert w.until(lambda: False) == 'FINISHED'
    finally:
        cloth.Take.judge = judge
    caught, hint = 'still go through something as on the first frame', 'its length there'
    assert any(caught in k for k in during) and not any(caught in k and hint in k for k in during), during
    assert hint in w.said[-1][1] and caught in w.said[-1][1] and 'The panel says' not in w.said[-1][1], w.said
    path = save(root, 'tangled')
    for _ in range(2):
        drawn = ' '.join(map(str, Window(bpy.data.objects['Upright']).draw()))
        assert caught in drawn and 'exact' not in drawn, drawn
        bpy.ops.wm.open_mainfile(filepath=path)
    scene, up = bpy.context.scene, bpy.data.objects['Upright']
    addon.bake_cloth(up)
    # A part of that bake that goes on knows it, too.
    scene.frame_set(2)
    assert len(addon.bake_cloth(up, from_this_frame=True)['still']) == 2
    # Beside each other nothing is said.
    up.location.z = 1.5
    assert not addon.bake_cloth(up)['still']


def doubted(root):
    """Frames that aren't exact: nothing is said of a few that nobody sees, of others the panel says for good which and what to look for."""
    scene, obj, mod = sheet(end=30, ball=False)
    save(root, 'doubted')
    add = cloth.Take.judge

    def bake(bad, far):
        def judge(self, x, scene, motion):
            f = max(self.found, default=0)
            if f in bad:
                self.found[f], self.pulled[f] = (True, None), far
            return add(self, x, scene, motion)
        cloth.Take.judge = judge
        w = Window(obj)
        try:
            w.press()
            assert w.until(lambda: False) == 'FINISHED'
        finally:
            cloth.Take.judge = add
        return w.said[-1], ' '.join(w.draw()), cloth.note(mod.point_cache).inexact
    said, drawn, kept = bake((7, 9), 1.1)
    assert said[0] == 'INFO' and 'exact' not in said[1] + drawn and not kept, (said, drawn)
    said, drawn, kept = bake((7,), 2.44)
    assert said[0] == 'WARNING' and 'times its length there. The panel says where to look' in said[1] and 'Frame 7 is not exact: the cloth is pulled to 2.4 times its length there' in drawn, (said, drawn)
    said, drawn, kept = bake(range(10, 31), 1.2)
    assert 'Frames 10 to 30 are not exact' in said[1] and 'Look there for what is squeezed' in drawn, (said, drawn)
    path = save(root, 'doubted')
    bpy.ops.wm.open_mainfile(filepath=path)
    obj = bpy.data.objects['Sheet']
    assert 'Frames 10 to 30 are not exact' in ' '.join(Window(obj).draw())
    cloth.free(obj)
    assert 'exact' not in ' '.join(Window(obj).draw())
    # A cloth that is really pulled apart, by its pins.
    scene, obj, mod = sheet(end=6, ball=False)
    x = np.array([v.co for v in obj.data.vertices])
    made = dict(triangle=np.array([(0, 1, 9)]), rest=x)
    assert cloth.pull(x, made) == 1 and abs(cloth.pull(x * 3, made) - 3) < 1e-5 and cloth.pull(x * 3, dict(made, solid_of=np.array([0]))) == 1


def later(root):
    """Blender doesn't call a bake outdated that begins after the frame that is shown."""
    scene, obj, mod = sheet(end=16)
    mod.point_cache.frame_start = 10
    for path in None, 'later':
        if path:
            save(root, path)
        for _ in range(2):
            assert addon.bake_cloth(obj)['frames'] == 7 and scene.frame_current == 1
            assert mod.point_cache.is_baked and not mod.point_cache.is_outdated, mod.point_cache.info


def comes(root):
    """A body whose Collision is switched on under a falling sheet, and off again."""
    scene, obj, mod = sheet(end=16, z=.9)
    ball = bpy.data.objects['Ball']
    ball.location.z = .25
    for frame, use in (1, False), (8, True), (13, False):
        ball.collision.use = use
        ball.collision.keyframe_insert('use', frame=frame)
    assert cloth.switched(ball)
    save(root, 'comes')
    addon.bake_cloth(obj)
    seen = [shown(obj, f) for f in range(1, 17)]
    low = [q[np.linalg.norm(q[:, :2], axis=1).argmin(), 2] for q in seen]
    assert low[6] > .55 and min(low[7:12]) > .548 and low[15] < .54, low
    # Going on from frame 10 is the same bake.
    scene.frame_set(10)
    addon.bake_cloth(obj, from_this_frame=True)
    assert again(*(apart(a, shown(obj, f)) for f, a in enumerate(seen, 1)))
    # One that comes where the cloth is lets it out and the bake goes on.
    ball.location.z = .4
    obj.physika_cloth.count = True
    got = addon.bake_cloth(obj)
    assert got['frames'] == 16 and got['crossed'] < 4, got
    print('comes inside the cloth:', got['crossed'], 'frames with crossings')
    # A body scaled to nothing isn't there. The solver would never end with one.
    ends = []
    for at_first, later in (0, 0), (0, 1), (1, 0):
        scene, obj, mod = sheet()
        ball = bpy.data.objects['Ball']
        for frame, size in (4, at_first), (8, later):
            ball.scale = [size] * 3
            ball.keyframe_insert('scale', frame=frame)
        assert addon.bake_cloth(obj)['frames'] == 12
        ends.append(shown(obj, 12)[:, 2].min())
    assert ends[1] > ends[0] + .1 and ends[2] < 0, ends


def finer(root):
    """Cutting the mesh in front of the cloth changes how it folds, not what it weighs, how it is held or what blows."""
    # What the panel advises: by the fabric, the size of the faces and what cuts them already.
    scene, obj, mod = sheet(ball=False)
    advised = cloth.advice(obj)
    assert advised > 1 and bpy.ops.physika.finer_cloth() == {'FINISHED'} and obj.physika_cloth.finer == advised == cloth.advice(obj), advised
    try:
        bpy.ops.physika.finer_cloth()
    except RuntimeError:
        pass
    assert obj.physika_cloth.finer == advised
    window = Window(obj)
    assert 'Subdivide' not in ' '.join(window.draw())
    obj.physika_cloth.finer = 0
    assert 'folds will look angular' in ' '.join(window.draw())
    obj.scale = .5, .5, .5
    bpy.context.view_layer.update()
    assert cloth.advice(obj) == advised - 1
    obj.scale = 1, 1, 1
    bpy.context.view_layer.update()
    mod.settings.bending_stiffness *= 64 # folds four times as long
    assert cloth.advice(obj) == advised - 2, cloth.advice(obj)
    mod.settings.bending_stiffness /= 64
    other = obj.modifiers.new('Subdivision', 'SUBSURF')
    other.levels = 1
    obj.modifiers.move(1, 0)
    assert cloth.advice(obj) == advised - 1
    obj.modifiers.remove(other)
    other = obj.modifiers.new('Remesh', 'REMESH')
    obj.modifiers.move(1, 0)
    assert cloth.advice(obj) is None

    def hung(times, wind=0):
        scene, obj, mod = sheet(end=3 if wind else 12, ball=False)
        own = obj.physika_cloth
        own.finer = 1
        assert [m.type for m in obj.modifiers] == ['SUBSURF', 'CLOTH'] and own.finer == 1
        own.finer = 0
        assert [m.type for m in obj.modifiers] == ['CLOTH'] and own.finer == 0
        own.finer, own.count = times, True
        if wind:
            scene.gravity = 0, 0, 0
            bpy.ops.object.effector_add(type='WIND', location=(0, 0, 0))
            bpy.context.object.field.strength, bpy.context.object.field.flow = wind, 0
        else:
            group = obj.vertex_groups.new(name='Pin')
            group.add([v.index for v in obj.data.vertices if v.co.x < -.49], 1, 'REPLACE')
            mod.settings.vertex_group_mass = 'Pin'
        save(root, 'finer')
        got = addon.bake_cloth(obj)
        assert got['crossed'] == 0, got
        return shown(obj, 1), shown(obj, mod.point_cache.frame_end)
    once = [b[:, 2].mean() - a[:, 2].mean() for a, b in (hung(times, 100) for times in (0, 1, 2))]
    assert max(once) < 1.03 * min(once), once
    a, b = hung(2)
    assert len(a) == 32 * 32 + 2 * 32 + 1, len(a)
    hem = a[:, 0] < -.4999
    assert hem.sum() == 33 and abs(b[hem] - a[hem]).max() < 1e-6
    assert np.linalg.norm(b[~hem] - a[~hem], axis=1).min() > 1e-5 # the next row is free
    assert apart(b[:81], hung(0)[1]) < .1

    # Bent quads are drawn as they were computed there, too.
    scene, obj, mod = sheet(end=3, ball=False)
    obj.physika_cloth.finer = 1
    save(root, 'finer')
    judge = cloth.Take.judge
    cloth.Take.judge = lambda self, *_: self.folded.setdefault(0, self.stands) # as if one was bent far
    try:
        addon.bake_cloth(obj)
    finally:
        cloth.Take.judge = judge
    for _ in range(2):
        assert [m.type for m in obj.modifiers] == ['SUBSURF', 'CLOTH', 'TRIANGULATE'], list(obj.modifiers)
        cloth.restack()

    # A rest shape is cut as well.
    scene, obj, mod = sheet(end=4, ball=False)
    scene.gravity = 0, 0, 0
    obj.shape_key_add(name='Basis')
    small = obj.shape_key_add(name='Small')
    for k in small.data:
        k.co *= .9
    small.value = 0. # keep the starting sheet a metre wide
    mod.settings.rest_shape_key = small
    obj.physika_cloth.finer = 1
    save(root, 'finer')
    count = len(bpy.data.meshes), len(bpy.data.objects)
    solver = cloth.Take.solver
    def weigh(take, made):
        assert abs(made['mass_area'].sum() - 1.) < 1e-6
        return solver(take, made)
    cloth.Take.solver = weigh
    try:
        addon.bake_cloth(obj)
    finally:
        cloth.Take.solver = solver
    assert count == (len(bpy.data.meshes), len(bpy.data.objects))
    assert abs(np.ptp(shown(obj, 4), axis=0)[:2] - .9).max() < .005


def torn(root):
    """A curtain that tears across along its sharp edges, glue that lets go, and struts from attributes."""
    def hung(strength, each=None):
        scene, obj, mod = sheet(end=16, ball=False)
        mesh = obj.data
        obj.rotation_euler.x = 1.5707963
        obj.vertex_groups.new(name='Pin').add([v.index for v in mesh.vertices if v.co.y > .49], 1, 'REPLACE')
        mod.settings.vertex_group_mass = 'Pin'
        line = [k for k in mesh.edges if all(abs(mesh.vertices[i].co.y) < .01 for i in k.vertices)]
        for k in line:
            k.use_edge_sharp = True
        if each:
            a = mesh.attributes.new('physika_tear_strength', 'FLOAT', 'EDGE')
            for k in line:
                a.data[k.index].value = each
        obj.physika_cloth.tear = strength
        obj.physika_cloth.count = True
        assert [m.type for m in obj.modifiers] == ['EDGE_SPLIT', 'CLOTH', 'WELD'], obj.modifiers.keys()
        save(root, 'torn')
        got = addon.bake_cloth(obj)
        assert got['crossed'] == 0, got
        return obj, shown(obj, 1), shown(obj, 16), len(line)
    weight = .15 * 9.81 / 2 # N/m at the line, of half a metre of cotton, roughly
    obj, a, b, line = hung(10 * weight)
    assert len(a) == len(b) == 81 and b[:, 2].min() > a[:, 2].min() - .01, (len(a), len(b))
    for strength, each in (.3 * weight, None), (10 * weight, .3 * weight):
        obj, a, b, line = hung(strength, each)
        assert len(a) == 81 and len(b) == 81 + line + 1 and b[:, 2].min() < a[:, 2].min() - .3, (len(a), len(b), b[:, 2].min())
    obj.physika_cloth.tear = 0
    assert [m.type for m in obj.modifiers] == ['CLOTH']

    # A bag that could tear and doesn't is as closed as one that can't.
    ends = []
    for strength in 0, 1e6:
        scene, obj, mod = sheet(end=6, z=0, ball=False)
        bpy.ops.mesh.primitive_cube_add(size=.3)
        cube = bpy.context.object
        for k in cube.data.edges:
            k.use_edge_sharp = all(cube.data.vertices[i].co.z > 0 for i in k.vertices)
        obj.data, scene.use_gravity = cube.data, False
        bpy.data.objects.remove(cube)
        mod.settings.use_pressure = mod.settings.use_pressure_volume = True
        mod.settings.uniform_pressure_force, mod.settings.target_volume = 0, .054
        obj.physika_cloth.finer, obj.physika_cloth.tear = 2, strength
        save(root, 'bag')
        addon.bake_cloth(obj)
        ends.append(shown(obj, 6)[:98])
    grown = np.abs(ends[0]).max() - .15
    assert grown > .003 and apart(*ends) < .1 * grown, (grown, apart(*ends))

    # Whichever is set first, the mesh is cut finer and then open. Simplify may cut it less fine than asked for.
    ends = []
    for first in 'finer', 'tear':
        scene, obj, mod = sheet(end=3, ball=False)
        obj.vertex_groups.new(name='Pin').add([v.index for v in obj.data.vertices if v.co.y > .49], 1, 'REPLACE')
        mod.settings.vertex_group_mass = 'Pin'
        for k in obj.data.edges:
            k.use_edge_sharp = all(abs(obj.data.vertices[i].co.y) < .01 for i in k.vertices)
        for name in (first, 'tear' if first == 'finer' else 'finer'):
            setattr(obj.physika_cloth, name, 2 if name == 'finer' else 1000)
        assert [m.type for m in obj.modifiers] == ['SUBSURF', 'EDGE_SPLIT', 'CLOTH', 'WELD'], (first, obj.modifiers.keys())
        scene.render.use_simplify, scene.render.simplify_subdivision = first == 'tear', 1
        save(root, first)
        addon.bake_cloth(obj)
        ends.append(len(shown(obj, 3)))
    assert ends == [33 * 33, 17 * 17], ends

    # Pins that let go: three hold, at the fourth the glue is too weak.
    scene, obj, mod = sheet(end=12, ball=False)
    corner = [v.index for v in obj.data.vertices if abs(v.co.x) > .49 and abs(v.co.y) > .49]
    obj.vertex_groups.new(name='Pin').add(corner, 1, 'REPLACE')
    mod.settings.vertex_group_mass = 'Pin'
    glue = obj.data.attributes.new('physika_break_force', 'FLOAT', 'POINT')
    glue.data[corner[0]].value, glue.data[corner[1]].value = .02, 50
    save(root, 'glued')
    addon.bake_cloth(obj)
    a, b = shown(obj, 1), shown(obj, 12)
    d = np.linalg.norm(b - a, axis=1)[corner]
    assert d[0] > .1 and d[1] < .001 and d[2:].max() < 1e-6, d

    # Two plates, the lower on struts of .1 m that were drawn .05 m long. One pair of them is too weak.
    scene, obj, mod = sheet(end=16, ball=False)
    mesh = bpy.data.meshes.new('Plates')
    mesh.from_pydata([(x + y * 0, y, z) for z in (0, -.05) for y in (0, .1) for x in (0, .1)] + [(x, y, -.05) for y in (.3, .4) for x in (0, .1)]
                     + [(x, y, 0) for y in (.3, .4) for x in (0, .1)],
                     [(0, 4), (1, 5), (2, 6), (3, 7), (8, 12), (9, 13), (10, 14), (11, 15)], [(0, 1, 3, 2), (4, 5, 7, 6), (8, 9, 11, 10), (12, 13, 15, 14)])
    obj.data = mesh
    obj.vertex_groups.new(name='Pin').add([0, 1, 2, 3, 12, 13, 14, 15], 1, 'REPLACE')
    mod.settings.vertex_group_mass = 'Pin'
    obj['physika_stiffness'] = 100.
    share, long, limit = (mesh.attributes.new(k, 'FLOAT', 'EDGE') for k in ('physika_edge_strength', 'physika_rest_length', 'physika_break_strain'))
    for k in mesh.edges:
        if k.is_loose:
            share.data[k.index].value, long.data[k.index].value = .5, .1
            limit.data[k.index].value = 0 if k.vertices[0] < 8 else 2e-5 # 1e-4 N
    save(root, 'struts')
    addon.bake_cloth(obj)
    b = shown(obj, 16)
    assert abs(b[4:8, 2].mean() - (b[0, 2] - .1)) < .005, (b[4:8, 2], b[0, 2])
    assert b[8:12, 2].mean() < b[0, 2] - .3, b[8:12, 2]


def plays(root):
    """Computed as the timeline plays: the same cloth as the bake, and what is changed on the way counts from there."""
    scene, obj, mod = sheet()
    ball = bpy.data.objects['Ball']
    ball.keyframe_insert('location', frame=1)
    ball.location.x = .05
    ball.keyframe_insert('location', frame=12)
    path = save(root, 'plays')
    addon.bake_cloth(obj)
    want = [shown(obj, f) for f in range(1, 13)]
    cloth.free(obj)
    obj.physika_cloth.live = True
    count, c = len(bpy.data.objects), mod.point_cache

    def now():
        e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return np.array([e.matrix_world @ v.co for v in e.to_mesh().vertices])

    def through(a, b):
        """As Blender does when the timeline plays from a to b."""
        scene.frame_set(a)
        panel._play(scene)
        got = [now()]
        for f in range(a + 1, b + 1):
            scene.frame_set(f)
            got.append(now())
            assert not obj.hide_viewport and obj.visible_get()
        panel._rest(scene)
        assert len(bpy.data.objects) == count and not c.is_baked and scene.frame_current == b and c.frame_end == 12
        return got
    got = through(1, 8)
    this = cloth.lives[0]
    assert not this.wrong and this.take.done == 8, (this.wrong, this.take.done)
    assert again(*map(apart, want, got))
    # The rest of it, then all from the cache.
    assert again(*map(apart, want[7:], through(8, 12))) and this.take.done == 12 and not this.stale
    first = this.take
    got = through(1, 12)
    assert again(*map(apart, want, got)) and this.take is first
    # Stiffer from frame 6 on. The next time from the start.
    sixth = got[5]
    scene.frame_set(6)
    mod.settings.bending_stiffness *= 100
    bpy.context.view_layer.update()
    assert c.is_outdated
    got = through(6, 12)
    assert this.take is not first and this.take.done == 12 and not this.wrong, this.wrong
    assert apart(got[0], sixth) < 1e-6 and apart(got[-1], want[11]) > 1e-3
    through(1, 2)
    assert this.take.done == 2
    # Step by step, saving on the way.
    for f in 3, 4, 5:
        scene.frame_set(f)
        assert this.take.done == f and apart(now(), got[0]) > 0
    scene.frame_set(1)
    panel._play(scene)
    path = str(root / 'played.blend')
    cloth.restack() # a pending cleanup timer fires while the sheet plays
    assert cloth.diagonals.rotated(obj)
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    with bpy.data.libraries.load(path) as (_, new):
        new.objects = ['Sheet']
    assert not cloth.modifier(new.objects[0]).point_cache.use_external and c.use_external
    bpy.data.objects.remove(new.objects[0])
    for f in range(2, 8):
        scene.frame_set(f)
    assert this.take.done == 7 and not this.wrong
    # A body that is moved while it plays.
    assert not this.stale
    ball.location.z += .01
    bpy.context.view_layer.update()
    assert this.stale
    panel._rest(scene)
    # A bake takes over, another file ends it.
    addon.bake_cloth(obj)
    assert not cloth.lives and c.is_baked, (cloth.lives, c.info)
    bpy.ops.wm.open_mainfile(filepath=path)
    assert len(bpy.data.objects) == count and not cloth.lives, (bpy.data.objects.keys(), count, cloth.lives)


def everyday(root):
    """What drawn files have in them and Blender bakes: loose points and edges, faces without area,
    shape keys that nobody chose as rest shape, bodies whose points change."""
    def bake(obj, may=0, **sliders):
        blenders_time()
        for k, v in sliders.items():
            setattr(cloth.modifier(obj).settings, k, v)
        save(root, 'everyday')
        got = addon.bake_cloth(obj)
        assert got['ok'] and got['unsolved'] <= may, got
        return [shown(obj, k) for k in range(1, cloth.modifier(obj).point_cache.frame_end + 1)]

    # A tassel of loose edges at a corner, a point alone and a face without area.
    scene, obj, mod = sheet(end=10, ball=False)
    old = obj.data
    points, n = [v.co[:] for v in old.vertices], len(old.vertices)
    mesh = bpy.data.meshes.new('Odd')
    middle = tuple((np.array(points[0]) + points[1]) / 2)
    mesh.from_pydata(points + [(.5 + .1 * i, -.5, 0) for i in (1, 2, 3)] + [(0, 0, 1), middle], [(8, n), (n, n + 1), (n + 1, n + 2)],
                     [tuple(p.vertices) for p in old.polygons] + [(0, 1, n + 4)])
    obj.data = mesh
    obj.vertex_groups.new(name='Pin').add([v.index for v in mesh.vertices[:n] if v.co.y > .49], 1, 'REPLACE')
    x = bake(obj, vertex_group_mass='Pin')
    fell = x[0] - x[-1]
    assert abs(fell[n + 3, 2] - .5 * 9.81 * 81 * .001) < .05, fell[n + 3] # alone, slowed by air
    assert np.linalg.norm(np.diff(x[-1][[8, n, n + 1, n + 2]], axis=0), axis=1).max() < .12 and fell[n + 2, 2] > .1
    assert np.linalg.norm(x[-1][n + 4] - x[-1][[0, 1]], axis=1).max() < .08
    # A rest key carries material area for the faces. The tassel has only
    # point mass, including when its contacts are in the same scene.
    obj.shape_key_add(name='Basis')
    key = obj.shape_key_add(name='Wider')
    for point in key.data:
        point.co.x *= 1.01
    mod.settings.rest_shape_key = key
    keys = len(bpy.data.shape_keys)
    x = bake(obj)
    assert len(bpy.data.shape_keys) == keys and mod.settings.rest_shape_key == key
    assert x[0][n + 3, 2] - x[-1][n + 3, 2] > .3
    mod.settings.rest_shape_key = None
    # The same, cut finer. What lies on the loose edges goes with them.
    obj.physika_cloth.finer = 1
    x = bake(obj)
    assert np.linalg.norm(x[-1][n + 2] - x[-1][8]) < .33 and x[0][n + 2, 2] - x[-1][n + 2, 2] > .1

    # An end without a face can hit the ball. Its mass alone would fall through.
    scene, obj, mod = sheet(end=10)
    mesh = bpy.data.meshes.new('Two loose ends')
    mesh.from_pydata([(-.02, 0, 0), (.02, 0, 0)], [(0, 1)], [])
    obj.data = mesh
    x = bake(obj)
    assert min(p[:, 2].min() for p in x) > .69 and x[-1][:, 2].max() < .715
    rest = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [2., 0., 0.]])
    with np.errstate(invalid='raise', divide='raise'):
        assert cloth.pull(2 * rest, dict(rest=rest, triangle=[[0, 1, 2], [3, 3, 3]])) == 2.

    # A rope of edges alone, held at one end, is a pendulum.
    scene, obj, mod = sheet(end=14, ball=False)
    mesh = bpy.data.meshes.new('Rope')
    mesh.from_pydata([(.05 * i, 0, 0) for i in range(11)], [(i, i + 1) for i in range(10)], [])
    obj.data = mesh
    obj.vertex_groups.new(name='Pin').add([0], 1, 'REPLACE')
    x = bake(obj, vertex_group_mass='Pin')
    assert apart(x[0][:1], x[-1][:1]) < 1e-6 and x[-1][-1, 2] < x[0][-1, 2] - .3
    assert abs(np.linalg.norm(np.diff(x[-1], axis=0), axis=1).sum() - .5) < .02

    # Rims that threads join are sewn between them when they are cut finer.
    scene, obj, mod = sheet(end=16, ball=False)
    scene.gravity = 0, 0, 0
    grid = [(.1 * i, .1 * j, z) for z in (0, .05) for j in range(4) for i in range(4)]
    mesh = bpy.data.meshes.new('Case')
    mesh.from_pydata(grid, [(k, k + 16) for k in range(4)], [(a, a + 1, a + 5, a + 4) for b in (0, 16) for a in (b + i + 4 * j for j in range(3) for i in range(3))])
    obj.data = mesh
    obj.physika_cloth.finer = 1
    x = bake(obj, use_sewing_springs=True)[-1]
    number = {tuple(sorted(e.vertices)): 32 + e.index for e in mesh.edges}
    rims = [[number[k + b, k + b + 1] for k in range(3)] for b in (0, 16)]
    assert np.linalg.norm(x[rims[0]] - x[rims[1]], axis=1).max() < .003, x[rims[0]] - x[rims[1]]

    # Shape keys: nobody chose a Rest Shape Key, so the cloth is as large as its keys draw it. One that is chosen goes
    # through the modifiers in front of the cloth, and doesn't keep it from tearing.
    for chosen in (False, True):
        scene, obj, mod = sheet(end=12, ball=False)
        scene.gravity = 0, 0, 0
        obj.shape_key_add(name='Basis')
        wide = obj.shape_key_add(name='Wide')
        for k in wide.data:
            k.co.x *= 1.2
        if chosen:
            mod.settings.rest_shape_key = wide
            for e in obj.data.edges:
                e.use_edge_sharp = all(abs(obj.data.vertices[i].co.y) < .01 for i in e.vertices)
            obj.physika_cloth.tear = 1000
            mirror = obj.modifiers.new('Two', 'ARRAY')
            mirror.relative_offset_displace = 0, 2, 0
            obj.modifiers.move(len(obj.modifiers) - 1, 0)
        wide.value = not chosen # a new one has 1 in Blender 5 and 0 before
        x = bake(obj)
        assert abs(np.ptp(x[-1], 0)[0] - 1.2) < .02 and abs(np.ptp(x[0], 0)[0] - (1 if chosen else 1.2)) < 1e-4, (np.ptp(x[0], 0), np.ptp(x[-1], 0))

    # A body that has other points from frame to frame still carries the cloth.
    scene, obj, mod = sheet(end=16, z=.71)
    fewer = bpy.data.objects['Ball'].modifiers.new('Fewer', 'DECIMATE')
    bpy.data.objects['Ball'].modifiers.move(1, 0)
    for frame, ratio in (6, 1), (12, .5):
        fewer.ratio = ratio
        fewer.keyframe_insert('ratio', frame=frame)
    obj.physika_cloth.count = True
    x = bake(obj, may=1) # where the body changes the cloth is a little inside it
    assert x[-1][40, 2] > .66, x[-1][40]


def changing(root):
    """Weights that a Data Transfer lets go, a corner in the group that meets nothing, and Time Stretching."""
    scene, obj, mod = sheet(end=12, ball=False)
    obj.vertex_groups.new(name='Pin')
    other = obj.copy()
    other.data = obj.data.copy()
    other.modifiers.clear()
    other.hide_viewport = False
    scene.collection.objects.link(other)
    other.vertex_groups[0].add([v.index for v in obj.data.vertices if v.co.y > .49], 1, 'REPLACE')
    give = obj.modifiers.new('Give', 'DATA_TRANSFER')
    give.object, give.use_vert_data, give.data_types_verts, give.vert_mapping = other, True, {'VGROUP_WEIGHTS'}, 'TOPOLOGY'
    obj.modifiers.move(1, 0)
    mod.settings.vertex_group_mass = 'Pin'
    for frame, share in (6, 1), (7, 0):
        give.mix_factor = share
        give.keyframe_insert('mix_factor', frame=frame)
    save(root, 'changing')
    addon.bake_cloth(obj)
    hem = [v.index for v in obj.data.vertices if v.co.y > .49]
    x = [shown(obj, k) for k in (1, 6, 12)]
    assert apart(x[0][hem], x[1][hem]) < 1e-6 and (x[1][hem, 2] - x[2][hem, 2]).min() > .05, x[2][hem, 2]

    # One corner in the group: its faces still have two that are not.
    for part, holds in (lambda v: v.co.x + v.co.y > .99, True), (lambda v: True, False):
        scene, obj, mod = sheet(end=14)
        obj.vertex_groups.new(name='Out').add([v.index for v in obj.data.vertices if part(v)], 1, 'REPLACE')
        mod.collision_settings.vertex_group_object_collisions = 'Out'
        save(root, 'changing')
        addon.bake_cloth(obj)
        assert (shown(obj, 14)[40, 2] > .68) == holds

    # Twice as slow is the same bake, played at half the speed.
    want = [shown(obj, k) for k in range(1, 8)]
    cloth.free(obj)
    scene.render.frame_map_old, scene.render.frame_map_new = 100, 200
    addon.bake_cloth(obj)
    assert (scene.render.frame_map_old, scene.render.frame_map_new) == (100, 200)
    assert max(apart(w, shown(obj, 2 * k)) for k, w in enumerate(want, 1)) < 1e-5
    # Going on from what is seen: frame 8 shows the fourth of the cache.
    scene.gravity.z *= -1
    scene.frame_set(8)
    addon.bake_cloth(obj, from_this_frame=True)
    now = [shown(obj, 2 * k) for k in range(1, 8)]
    assert max(map(apart, want[:4], now)) < 1e-5 and all(apart(a, b) > 1e-4 for a, b in zip(want[4:], now[4:]))


def repinned(root):
    """Another fabric leaves the pins, and pins='' takes them off."""
    scene, obj, mod = sheet(end=3, ball=False)
    obj.vertex_groups.new(name='Pin').add([v.index for v in obj.data.vertices if v.co.y > .49], 1, 'REPLACE')
    assert addon.cloth(obj, 'silk')['pins'] is None and addon.cloth(obj, 'silk', pins='Pin')['pins'] == 'Pin'
    assert addon.cloth(obj, 'denim')['pins'] == 'Pin' == mod.settings.vertex_group_mass
    assert addon.cloth(obj, 'denim', pins='')['pins'] is None and not mod.settings.vertex_group_mass
    s = mod.settings
    s.mass, s.vertex_group_mass = .777, 'Pin'
    for wrong in 'Pim', False, 0, True, 3, UserString(''):
        was = s.mass, s.tension_stiffness, s.vertex_group_mass
        try:
            addon.cloth(obj, 'leather', pins=wrong)
        except addon.Error:
            assert (s.mass, s.tension_stiffness, s.vertex_group_mass) == was, wrong
        else:
            raise AssertionError(f'{wrong!r} is no group')


def dressed(root):
    """Finer Cloth and Tear Strength do the same whether they are set before the Cloth modifier is there or after."""
    scene, obj, mod = sheet(end=3, ball=False)

    def types():
        return [m.type for m in obj.modifiers if m not in cloth.cuts_of(obj)]
    own, all_ = obj.physika_cloth, ['SUBSURF', 'EDGE_SPLIT', 'CLOTH', 'WELD']
    for k in obj.data.edges:
        k.use_edge_sharp = all(abs(obj.data.vertices[i].co.y) < .01 for i in k.vertices)
    save(root, 'dressed')
    for how in 'dress', 'bake', 'play':
        obj.modifiers.clear()
        own.finer, own.tear = 0, 0
        own.finer, own.tear = 1, 500
        assert (own.finer, own.tear, types()) == (1, 500, []), types()
        if how == 'dress':
            addon.cloth(obj)
        else:
            obj.modifiers.new('Cloth', 'CLOTH').point_cache.frame_end = 3
            assert own.finer == 1 # what the panel says is what comes
            if how == 'bake':
                addon.bake_cloth(obj)
            else:
                own.live = True
                scene.frame_set(1)
                panel._play(scene)
                panel._rest(scene)
                own.live = False
        assert types() == all_ and own.finer == 1 and cloth.modifier(obj).settings, (how, types())
    # The modifier taken away and added again, alone and with the one that opens the edges.
    for gone in ('CLOTH',), ('CLOTH', 'EDGE_SPLIT'):
        for m in [m for m in obj.modifiers if m.type in gone]:
            obj.modifiers.remove(m)
        addon.cloth(obj)
        assert types() == all_ and own.finer == 1, (gone, types())
    own.finer = own.tear = 0
    assert types() == ['CLOTH']
    obj.modifiers.clear()
    addon.cloth(obj)
    assert types() == ['CLOTH'], types()


def walked(root):
    """Each slider from each preset and from a new modifier, two powers of ten down and up: its own property goes with it all the way,
    nothing jumps, and a preset is the measured fabric. Only the weight stops at the lightest fabric."""
    FABRICS = import_module(cloth.__package__ + '.physika_fabrics').FABRICS
    names = 'mass', 'tension_stiffness', 'shear_stiffness', 'bending_stiffness'
    step, steepest = 1.05, 0

    def noted(name, values):
        scene, obj, mod = sheet()
        cloth.dress(obj, name, None)
        for k, v in zip(names, values):
            setattr(mod.settings, k, v)
        return list(cloth.notes(mod))

    for name, start in [*((k, v[:4]) for k, v in cloth.PRESETS.items()), ('cotton', (.3, 15, 5, .5))]:
        got, f = cloth.fabric(SimpleNamespace(**dict(zip(names, start))))
        off = {k: f[k] / v / (start[2] / cloth.PRESETS[name][2] if k == 'shear' else 1) - 1 for k, v in FABRICS[name].items()}
        assert got == name and max(map(abs, off.values())) < 1e-6, (name, got, off)
        assert not any('Mass' in n for n in noted(name, start)), name
        for i, slider in enumerate(names):
            old = None
            for k in range(-94, 95):
                values = [v * step ** k if j == i else v for j, v in enumerate(start)]
                f = cloth.fabric(SimpleNamespace(**dict(zip(names, values))))[1]
                if old and values[i] / step > cloth.LEAST.get(slider.partition('_')[0], 0):
                    for key, by in cloth.SLIDER.items():
                        rate = np.log(f[key] / old[key]) / np.log(step)
                        steepest = max(steepest, abs(rate))
                        held = key == 'density' and f[key] == cloth.lightest()
                        assert abs(rate) < 1.6 and (by != i or rate > 0 or held), (name, slider, values[i], key, rate)
                    assert f['density'] >= cloth.lightest(), (name, slider, values[i])
                    assert abs(f['friction'] - old['friction']) < .02 and abs(f['thickness'] / old['thickness'] - 1) < .05, (name, slider, values[i])
                old = f
    # Cut finer once and twice, with the mass that Blender needs then: the same cotton, and the panel says so.
    drawn, *finer = (cloth.fabric(SimpleNamespace(**dict(zip(names, (mass, 15, 15, .5)))))[1] for mass in (.3, .0769, .0199))
    assert all(abs(f[k] / v - 1) < 1e-6 for f in finer for k, v in drawn.items()) and any('Mass' in n for n in noted('cotton', (.0199, 15, 15, .5)))
    print(f'a slider moved by 1 % changes nothing by more than {steepest:.2f} %')


def refused(root):
    def no(text):
        count, at = len(bpy.data.objects), bpy.context.scene.frame_current
        try:
            addon.bake_cloth(bpy.data.objects['Sheet'])
        except addon.Error as exc:
            assert text in str(exc), exc
        else:
            raise AssertionError(f'Not refused: {text}')
        assert cloth.job is None and len(bpy.data.objects) == count and bpy.context.scene.frame_current == at
        assert not cloth.modifier(bpy.data.objects['Sheet']).point_cache.is_baked

    scene, obj, mod = sheet(end=3)
    mod.point_cache.frame_end = mod.point_cache.frame_start
    save(root, 'refused')
    no('at least two frames')
    for call in (lambda: addon.cloth(obj, 'paper'), lambda: addon.cloth(obj, pins='None')):
        try:
            call()
        except addon.Error as exc:
            assert exc.code == 'cloth.unsupported'
        else:
            raise AssertionError('Accepted')


def springs():
    """Internal Springs join the pairs that Blender's do."""
    internal_springs = import_module('.cloth_springs', addon.__name__).internal_springs
    scene, obj, mod = sheet()
    s = mod.settings
    s.internal_spring_max_diversion = 0
    mesh = bpy.data.meshes.new('Opposed')

    def pairs(points, faces):
        mesh.clear_geometry()
        mesh.from_pydata(points, [], faces)
        mesh.update()
        got = internal_springs(mesh, s)
        assert got == internal_springs(mesh, s)
        return set(got)

    corners = (0, 0), (1, 0), (0, 1)
    two = [(x, y, z) for z in (0, 1) for x, y in corners], [(0, 2, 1), (3, 4, 5)]
    assert (0, 3) in pairs(*two) and len(pairs(*two)) == 5
    # The height of the pair doesn't matter, not even far from the origin.
    for height in 2, 10000, -5:
        assert len(pairs([(x, y, z + height) for x, y, z in two[0]], two[1])) == 5
    s.internal_spring_max_length = .5
    assert not pairs(*two)
    s.internal_spring_max_length = 0
    assert not pairs(two[0], [(0, 2, 1), (3, 5, 4)])
    s.internal_spring_normal_check = False
    assert pairs(two[0], [(0, 2, 1), (3, 5, 4)])
    # Layers a single float32 step apart are not a tie.
    got = pairs([(x, y, z) for z in (1, 1 + 2**-23) for x, y in corners] + [(.25, .25, 2), (.5, .25, 2), (.25, .5, 2)],
                [(0, 2, 1), (3, 5, 4), (7, 8, 6)])
    assert (3, 6) in got and (0, 6) not in got, got
    # A far island doesn't blur the gap between two near layers.
    assert (3, 6) in pairs([(x, y, z) for z in (-10000, 0, .0001) for x, y in corners], [(0, 2, 1), (3, 5, 4), (6, 7, 8)])


def presets():
    """Blender lists our fabric among its own, and it is the one that is meant."""
    found = [k for k in (Path(d) / 'Cotton_Jersey.py' for d in bpy.utils.preset_paths('cloth')) if k.exists()]
    assert len(found) == 1, bpy.utils.preset_paths('cloth')
    mod = sheet()[2]
    with bpy.context.temp_override(cloth=mod):
        exec(found[0].read_text(), {})
    assert cloth.fabric(mod.settings)[0] == 'jersey', cloth.fabric(mod.settings)


TESTS = bakes, halfway, between, stopped, fails, pressed, needs, ends, undone, above, clear, folds, teeth, creased, pinned, rest, shrinks, sewn, windy, fielded, painted, pairs, excluded, filled, carried, paired, tangled, doubted, later, comes, finer, torn, repinned, dressed, plays, everyday, changing, walked, refused

def half(devices):
    """All, or with PHYSIKA_HALF=card or processor only those: where another computer runs the other half on the same files."""
    want = os.environ.get('PHYSIKA_HALF')
    assert want in (None, 'card', 'processor'), want
    chosen = {k: v for k, v in devices.items() if want is None or (k == 'cpu') == (want == 'processor')}
    assert chosen, f'no {want} here'
    return chosen


if __name__ == '__main__':
    names = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    assert set(names) <= {t.__name__ for t in (*TESTS, presets, springs)}, names
    devices = half(cloth.library().devices)
    cloth.chosen = lambda: device
    with TemporaryDirectory() as folder:
        for device in reversed(devices): # the processor first, then the cards
            for test in TESTS:
                if names and test.__name__ not in names:
                    continue
                t = time.time()
                test(Path(folder))
                print(f'PASS cloth {test.__name__} on {device} {time.time() - t:.1f} s', flush=True)
        if not names or 'presets' in names:
            presets()
            print('PASS cloth presets')
        if not names or 'springs' in names:
            springs()
            print('PASS cloth springs')
    print('PASS cloth suite', flush=True)
