# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's particle hair, computed by Physika's hair library.

Hair Dynamics stays what it is, with its panel and its cache. Groom reads the drawn hair once and then, frame by frame, where the skin
is, what the hair meets and what blows. Locks solves it in a thread and writes each frame as a file of Blender's own hair cache, and
Shown hands these files to Blender, which from then on plays, saves and frees them as if it had made them. Read, Take, Playback and Job of
cloth.py do the rest.

What Blender's numbers mean was measured from outside, on single hairs (5.2.1). It counts 1/31.6 s a frame at any frame rate, like its
cloth. By that clock, and with `mass` the slider:

  wind, force S    10 S / (fps mass) m/s2
  Air Damping D    takes .316 D / mass of the speed per second
  Stiffness B      EI / (weight per length) is .0153 B m4/s2: the default, .5, is that of a hair .2 mm thick
  Pin Stiffness P  pulls a point back to its groom with about 1000 P w / mass a second squared, w from 1 at the root to 0 at the tip

Here a hair has the thickness, stiffness and weight of the real fibre, and a slider that was moved away from Blender's default moves
those by the same factor. Wind is air that moves: as fast as pushes a hair of 80 um as hard as Blender would."""
import math
import struct

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import cloth, cloth_fields
from .cloth import Refused
from .dynamics import go_to
from .export import before_modifier

DEFAULT = dict(mass=.3, bending_stiffness=.5, air_damping=1.) # Blender's, of which our fibres are the measure
DRAG = 1.5e-4 # N s/m2 on each metre of a thin fibre across the air, as in the library
REFERENCE = DRAG / (math.pi * 40e-6 ** 2 * 1300) # 1/s: how fast air takes along a hair of 80 um
WIND = 10 / DEFAULT['mass'] / REFERENCE # m/s for a wind of strength 1 at one frame a second

_library = None


def library():
    global _library
    if _library is None:
        from .physika_hair import Library
        _library = Library(cloth.library().q._name) # they are in one file
    return _library


def systems(obj):
    """Hair with dynamics, with the modifiers that hold them."""
    return [(m, m.particle_system) for m in obj.modifiers if m.type == 'PARTICLE_SYSTEM' and m.particle_system.settings.type == 'HAIR'
            and m.particle_system.use_hair_dynamics] if obj and obj.type == 'MESH' else []


def selected(obj, system=None):
    """The dynamic hair system in the panel or active on the supplied object."""
    system = system or (obj and obj.type == 'MESH' and obj.particle_systems.active)
    return next(((m, s) for m, s in systems(obj) if s == system), (None, None))


def modifier(obj, uid):
    return next((m for m in obj.modifiers if m.persistent_uid == uid), None)


def fibre(own, mass=1., stiff=1., air=1.):
    """The fibre of our panel. The factors are how far Blender's sliders are from their defaults."""
    from .physika_fibres import FIBRES, RUB
    f = {k: v for k, v in FIBRES[own.fibre].items() if k != 'name'}
    if own.diameter > 0:
        f['diameter'] = own.diameter * 1e-6
    if min(mass, stiff) <= 0:
        raise Refused('Vertex Mass and Stiffness have to be above zero.')
    f['density'] *= mass
    f['young'] *= stiff
    f.update(RUB, friction=own.friction, grip=own.grip, cling=own.cling, damping=own.damping, air=air)
    return f


def air_factor(f, roots, stands):
    """Interpolate from a single fibre to the groom calibration as the roots get closer."""
    single = .5 * 8.13 * 1.8e-5 # Kida's transverse resistance at Reynolds number 1
    if len(roots) == 1:
        return single / DRAG if stands == 1 else 1.
    tree = KDTree(len(roots))
    for i, p in enumerate(roots):
        tree.insert(p, i)
    tree.balance()
    apart = math.fsum(tree.find_n(p, 2)[1][2] for p in roots) / len(roots)
    # Over a fibre response time tau, momentum diffuses about sqrt(4 nu tau)
    # on either side in air. Estimate how much of the root patch that covers.
    tau = f['density'] * math.pi * (.5 * f['diameter']) ** 2 / single
    area = 16 * 1.5e-5 * tau * stands
    if area >= apart ** 2:
        return 1.
    return (single + (DRAG - single) * area / apart ** 2) / DRAG


def turned(a, b, c):
    """Frames that go with triangles: rows are the first edge, square to it in the triangle, and the normal."""
    x = b - a
    z = np.cross(x, c - a)
    x /= np.linalg.norm(x, axis=1)[:, None] + 1e-30
    z /= np.linalg.norm(z, axis=1)[:, None] + 1e-30
    return np.stack((x, np.cross(z, x), z), 1)


def quaternions(m):
    """Of rotation matrices, x y z w, the largest part first found so that none is lost in rounding."""
    t = np.stack((m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2], m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1], m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]), 1)
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    d, e, f = m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] + m[:, 1, 2]
    k = np.stack([np.stack(r, 1) for r in ((1 + t[:, 0], d, e, a), (d, 1 + t[:, 1], f, b), (e, f, 1 + t[:, 2], c), (a, b, c, 1 + t[:, 3]))], 1)
    q = k[np.arange(len(m)), t.argmax(1)]
    return q / np.linalg.norm(q, axis=1)[:, None]


class Skin:
    """Where hairs grow: the triangle under each root and the place in it."""

    def __init__(self, root, x, triangle):
        self.triangle = triangle[self.under(root, x, triangle)]
        a, b, c = (x[self.triangle[:, k]] for k in range(3))
        u, v, w = b - a, c - a, root - a
        uu, uv, vv, wu, wv = ((p * q).sum(1) for p, q in ((u, u), (u, v), (v, v), (w, u), (w, v)))
        det = uu * vv - uv * uv
        s, t = (vv * wu - uv * wv) / det, (uu * wv - uv * wu) / det
        self.weight = np.stack((1 - s - t, s, t), 1)
        self.frame = turned(a, b, c)
        self.off = np.einsum('nij,nj->ni', self.frame, root - self.place(x)) # above the skin

    @staticmethod
    def under(root, x, triangle):
        size = np.linalg.norm(np.cross(x[triangle[:, 1]] - x[triangle[:, 0]], x[triangle[:, 2]] - x[triangle[:, 0]]), axis=1)
        full = np.flatnonzero(size > 0)
        if not len(full):
            raise Refused('The mesh that the hair grows on has no faces.')
        tree = BVHTree.FromPolygons([Vector(p) for p in x], triangle[full].tolist())
        return full[[tree.find_nearest(Vector(p))[2] for p in root]]

    def place(self, x):
        return (x[self.triangle] * self.weight[:, :, None]).sum(1)

    def at(self, x):
        """Roots, and how their skin has turned since the start."""
        now = turned(*(x[self.triangle[:, k]] for k in range(3)))
        return self.place(x) + np.einsum('nji,nj->ni', now, self.off), quaternions(np.einsum('nki,nkj->nij', now, self.frame))


class Groom(cloth.Read):
    """The scene, frame by frame, as (what the solver is made of, what happens until this frame)."""

    def __init__(self, context, obj, mod):
        self.place, self.live, self.scene, self.layer = None, False, context.scene, context.view_layer.name
        self.saved, self.copies, self.meshes, self.changes, self.parts, self.shapes = cloth.frame_position(self.scene), [], [], [], [], None
        self.fps = self.scene.render.fps / self.scene.render.fps_base
        self.metres = self.scene.unit_settings.scale_length if self.scene.unit_settings.system != 'NONE' else 1.
        self.obj, self.uid = obj, mod and mod.persistent_uid
        if obj.mode != 'OBJECT' or not obj.is_editable:
            raise Refused('Bake an object of this file, not a linked one.' if obj.mode == 'OBJECT' else 'Go to Object Mode first.')
        if self.scene.render.frame_map_old != self.scene.render.frame_map_new:
            raise Refused("Hair can't follow Time Stretching. Set its Old and New to the same value.")
        self.even()
        self.begin, self.solid = None, None
        self.aside()
        try:
            self.about()
            if self.last <= self.first:
                raise Refused('The cache needs at least two frames.')
            self.seek(self.first)
            self.about() # with keyframes the settings are those of the first frame, wherever the timeline stands
            self.seconds = (cloth.CLOCK if self.own.clock else 1 / self.fps) * self.speed
            self.draw()
            enabled = [o for o in dict.fromkeys(cloth.shown(context.view_layer.layer_collection)) if not o.hide_viewport]
            self.bodies = [(o, self.met(o), by) for o, by in cloth.bodies([o for o in enabled if o not in self.grown()], self.only)] if self.meets else []
            if any(cloth.switched(o) for o, _, _ in self.bodies):
                raise Refused("A body's Collision is switched by keyframes. Hair can't follow that yet: clear them.")
            self.fields = cloth_fields.Fields(enabled, self, self.copies, self.walls)
            self.under()
            self.rests(obj, mod) # or Blender's own hair is computed on the way
        except BaseException:
            self.close()
            raise

    mod = property(lambda self: cloth.found(self.obj, self.uid)) # nobody keeps these, see there
    own, heeds = property(lambda self: self.settings.physika_hair), property(lambda self: self.settings.effector_weights)

    def about(self):
        """What the panel of Hair Dynamics says."""
        system = self.mod.particle_system
        s, c, p = system.cloth.settings, system.cloth.collision_settings, system.settings
        self.first, self.last = system.point_cache.frame_start, end(system.point_cache)
        self.settings, self.speed, self.mass = p, s.time_scale, s.mass
        self.meets, self.only, self.pins = c.use_collision, c.collection, 1000 * s.pin_stiffness / s.mass
        self.stands = 1. + (p.rendered_child_count if p.child_type != 'NONE' else 0)
        self.fibre = fibre(self.own, s.mass / DEFAULT['mass'], s.bending_stiffness / DEFAULT['bending_stiffness'], s.air_damping / DEFAULT['air_damping'])

    def key(self):
        return cloth.key(self.obj, self.mod)

    def grown(self):
        """Objects that are no body to the hair but, perhaps, its skin."""
        return self.obj,

    def under(self):
        """The object whose mesh is the skin."""
        self.skin = before_modifier(self.obj, self.obj.modifiers.find(self.mod.name), self, self.copies)
        for m in [m for m in self.skin.modifiers if m.type == 'PARTICLE_SYSTEM']:
            self.skin.modifiers.remove(m)
        self.skin.hide_viewport = False

    def draw(self):
        """The hair as it was combed, in the world at the first frame: there Blender shows it so, dynamics or not."""
        go_to(self.scene, self.first)
        e = self.obj.evaluated_get(self.evaluated())
        # A texture under Density takes hairs out that stay in the list all the same. Blender's hair cache has no rows for them.
        hairs = [p for p in e.modifiers[self.mod.name].particle_system.particles if p.is_exist]
        count = np.array([len(p.hair_keys) for p in hairs], 'i4')
        if not len(count):
            raise Refused(f'{self.obj.name} has no hair in {self.mod.particle_system.name}.')
        x, w, at, pins = np.empty((count.sum(), 3), 'f4'), np.empty(count.sum(), 'f4'), 0, self.pins > 0
        for p, n in zip(hairs, count):
            part, heavy = np.empty(3 * n, 'f4'), np.empty(n, 'f4')
            p.hair_keys.foreach_get('co', part)
            if pins:
                p.hair_keys.foreach_get('weight', heavy)
            x[at:at + n], w[at:at + n], at = part.reshape(-1, 3), heavy, at + n
        self.combed(x, count, np.array(e.matrix_world))
        self.weight = w

    def combed(self, x, count, m):
        self.drawn, self.first_of = x @ m[:3, :3].T + m[:3, 3], np.concatenate(([0], np.cumsum(count))).astype('i4')
        if not np.isfinite(self.drawn).all():
            raise Refused('A hair has a point that is nowhere.')
        # The solver gets no points that lie on each other: `of` says for each drawn point which of its points shows it. A hair of one
        # place only is a stub there, and all that is drawn stays at its root.
        first, x = self.first_of, self.drawn
        step = np.linalg.norm(np.diff(x, axis=0, prepend=x[:1]), axis=1) * self.metres
        new = step > 1e-6
        new[first[:-1]] = True
        n = np.add.reduceat(new, first[:-1])
        end = np.cumsum(n + (n < 2)) # with the stubs' tips
        begin = np.concatenate(([0], end[:-1]))
        self.of = np.cumsum(new) - 1 + np.repeat(begin - np.concatenate(([0], np.cumsum(n)[:-1])), np.diff(first))
        self.point, self.solved = np.empty((end[-1], 3)), np.concatenate(([0], end)).astype('i4')
        self.point[self.of[new]] = x[new]
        self.point[begin[n < 2] + 1] = x[first[:-1][n < 2]] + np.array([0, 0, .001 / self.metres])

    def look(self, frame):
        self.graph = graph = self.evaluated()
        some = [*([(self.skin, ())] if self.skin else []), *((o, by) for _, o, by in self.bodies)]
        got = [self.points(o, graph, k, by=by) for (o, by), k in zip(some, self.shapes or [None] * len(some))]
        if self.shapes is None:
            self.shapes = [k for _, k in got]
            self.place = np.round(self.drawn.mean(0))
            self.roots = self.rooted(self.drawn[self.first_of[:-1]], got)
        root, turn = self.roots.at(self.holds(got))
        solid = got if self.own.skin or not self.skin else got[1:]
        body = self.local(np.vstack([x for x, _ in solid])) if solid else None
        if self.begin is None:
            self.begin = self.make(body, [k[2] for _, k in solid], [len(x) for x, _ in solid])
        fields = self.fields.sample(graph, self.heeds, self.fps, frame)
        wind = sum((f['axis'] * f['strength'] * f['weight'] / f['fps'] for f in fields if cloth_fields.steady(f)), np.zeros(3)) * WIND * self.metres
        return self.begin, dict(seconds=self.seconds, root=self.local(root), turn=turn, body=body, wind=wind, fields=[f for f in fields if not cloth_fields.steady(f)], mass=self.mass,
                                gravity=np.array(self.scene.gravity) * self.heeds.gravity * self.metres * self.scene.use_gravity)

    def rooted(self, root, got):
        return Skin(root, got[0][0], got[0][1][2])

    def holds(self, got):
        """What the roots are held by at this frame."""
        return got[0][0]

    def make(self, body, triangles, sizes):
        first, own = self.solved, self.own
        hold = own.hold if self.obj.type == 'CURVES' or self.mod.particle_system.is_edited else 0.
        q = dict(first=first, point=self.local(self.point), fibre=self.fibre, hold=hold, gap=own.gap * self.metres,
                 gravity=np.array(self.scene.gravity) * self.heeds.gravity * self.metres * self.scene.use_gravity)
        q['stands_for'] = np.full(len(first) - 1, float(self.stands))
        if self.fibre['air']:
            factor = air_factor(self.fibre, q['point'][first[:-1]], self.stands)
            q['fibre'] = dict(self.fibre, air=self.fibre['air'] * factor)
        if self.pins > 0:
            q['stay'] = np.zeros(first[-1])
            q['stay'][self.of] = self.pins * self.weight
        if body is not None:
            q.update(body=body, body_triangle=np.vstack([t + a for t, a in zip(triangles, np.cumsum([0] + sizes[:-1]))]))
        return q


class Locks(cloth.Take):
    """One bake of hair: the frames on disk, and the thread that computes them."""

    resumes = False
    slow = ''

    def __init__(self, reader):
        first, self.of = reader.first_of, reader.of
        self.first, self.last, self.place, self.metres = reader.first, reader.last, reader.place, reader.metres
        self.keys = [reader.key()]
        self.folder = cloth.Path(cloth.tempfile.mkdtemp(prefix='physika-hair-', dir=bpy.app.tempdir))
        self.read, self.more, self.done, self.wrong, self.going, self.ended = [], cloth.threading.RLock(), reader.first - 1, None, cloth.ctypes.c_int(1), False
        self.through, self.count, self.found, self.pulled, self.seconds, self.on, self.before, self.at, self.thread = 0, False, {}, {}, 0., '', None, None, None
        self.jumped, self.caught = None, {}
        # Blender's hair has a point more, on the other side of the skin, across from the second.
        n, row = np.diff(first), np.arange(first[-1])
        self.rows = row + np.repeat(np.arange(len(n)), n) + 1
        self.extra, self.root, self.hairs = first[:-1] + np.arange(len(n)), first[:-1], len(n)

    def files(self, frame, x, v, held):
        rows = []
        for k, off in (x, self.place), (v, 0):
            a = np.empty((len(x) + len(self.root), 3), '<f4')
            k = k[self.of] / self.metres + off
            a[self.rows], a[self.extra] = k, 2 * k[self.root] - k[self.root + 1]
            rows.append(a.tobytes())
        yield self.file(0, frame), struct.pack('<8sIII', b'BPHYSICS', 2 | 1 << 16, len(a), 0x16) + b''.join(b'\0' + k for k in (*rows, rows[0]))

    def solver(self, made):
        cores = len(cloth.os.sched_getaffinity(0)) if hasattr(cloth.os, 'sched_getaffinity') else cloth.os.cpu_count() or 1
        # Let hair_new choose from the actual solver rows. Take reports hair.device() in the panel.
        return library().hair(threads=max(1, cores - 1), go_on=self.going, **made)

    def step(self, hair, motion):
        q = {k: v for k, v in motion.items() if k not in ('fields', 'mass')}
        if motion['fields']:
            x, v = hair.read()
            pull, slow, wind = np.zeros_like(x), np.zeros(len(x)), np.zeros_like(x)
            for f in motion['fields']:
                force, drag = cloth_fields._force(f, x / self.metres + self.place, v / self.metres * cloth.CLOCK)
                if f['kind'] == 'WIND': # air that moves, of which hair within hair feels less. It slows the hair by itself
                    wind = wind + force
                else:
                    pull, slow = pull + force, slow + drag
            q['breeze'] = wind * WIND * self.metres
            slow = slow * 10 * cloth.CLOCK / motion['mass']
            q['pull'] = (pull * 10 / motion['mass'] * self.metres - slow[:, None] * v) / (1 + slow * q['seconds'])[:, None]
            motion['fields'] = [] # smoke takes much memory
        r = hair.step(**q)
        self.through += r['through']
        if r['caught']:
            self.caught[self.done + 1] = r['caught'], tuple(q['root'][r['caught_hair']] / self.metres + self.place)
        return r

    def changed(self, hair, made, scene):
        return hair, scene

    def solve(self):
        self.clock = cloth.time.perf_counter()
        super().solve()


PARTICLES, CLOTH = 1, 2 # what a cache file says that it is of


def stamp(path, kind):
    with open(path, 'r+b') as f:
        f.seek(8)
        old = struct.unpack('<I', f.read(4))[0]
        f.seek(8)
        f.write(struct.pack('<I', old & ~0xffff | kind))


def end(cache):
    """Where the user's cache ends, also while our bake makes it longer."""
    return cache.frame_end == cloth.GROWN and cloth.bake_of(cache) and cloth.note(cache).ends or cache.frame_end


class Shown(cloth.Playback):
    after = () # frames behind the last that is computed, in which it stands still

    def __init__(self, context, obj, uid):
        super().__init__(context, obj, uid=uid)

    def again(self, take):
        last, self.after = take.last, ()
        if take.last < cloth.GROWN and not modifier(self.obj, self.uid).particle_system.is_edited:
            q = bytearray(take.file(0, take.done).read_bytes())
            n = (len(q) - 20) // 3 # places, speeds, places, each behind one byte
            q[21 + n:20 + 2 * n] = bytes(n - 1) # at rest, or Blender swings on between two frames
            last, self.after = cloth.GROWN, sorted({take.last + 1, cloth.GROWN} | (set() if take.working else {take.done + 1}))
            for f in self.after:
                (take.folder / 'after').write_bytes(q)
                cloth.os.replace(take.folder / 'after', take.file(0, f))
        self.own = *self.own[:4], last
        super().again(take)
        if self.after:
            self.obj.update_tag(refresh={'DATA'})

    def frames(self, take):
        return *super().frames(take), *self.after

    def settle(self, take, bake=True):
        self.shows = self.shows and -1 # look again: the bake may have been stopped
        super().settle(take, bake)
        if not bake:
            self.cache.frame_end = take.last

    def know(self, take, against):
        known = super().know(take, against)
        known.ends = take.last if self.after else 0
        return known

    @property
    def cache(self):
        try:
            return modifier(self.obj, self.uid).particle_system.point_cache
        except (ReferenceError, AttributeError):
            raise Refused('The hair was removed while it was baked.') from None

    def move(self, own, name):
        """Blender takes hair for particles while it moves its frames between files and memory, and for cloth while it plays them."""
        chosen = any(o == self.obj for o in self.layer.objects.selected) # what is hidden no longer is
        hidden, self.obj.hide_viewport = self.obj.hide_viewport, True # or all hair is drawn at every turn
        frames = [*cloth.Path(bpy.path.abspath(self.cache.filepath)).glob('physika_*.bphys')]
        try:
            for f in frames:
                stamp(f, PARTICLES)
            super().move(own, name)
        finally: # the bake may go on
            self.obj.hide_viewport = hidden
            if chosen:
                self.layer.update()
                self.obj.select_set(True, view_layer=self.layer)
            for f in frames:
                stamp(f, CLOTH)
        c = self.cache
        if c.use_disk_cache:
            name = c.name or self.obj.name.encode().hex().upper()
            for f in cloth.cache_folder().glob(f'{name}_*_{max(0, c.index):02d}.bphys'):
                if int(f.name[len(name) + 1:][:6]): # the one of frame 0 only says which there are
                    stamp(f, CLOTH)

    def room(self):
        last = end(self.cache)
        super().room()
        if self.ours: # hair that nobody combed Blender grows anew when it likes, and as long as a cache is baked only 1/100 of it for every frame there
            self.cache.frame_end = last
            self.obj.update_tag(refresh={'DATA'})

    def leave(self):
        super().leave()
        self.obj.update_tag(refresh={'DATA'})

    def unbake(self):
        super().unbake()
        self.obj.update_tag(refresh={'DATA'}) # or it keeps the part of the hair


cloth.PLAYS['PARTICLE_SYSTEM'] = Shown


class Job(cloth.Job):
    def __init__(self, context, obj, mod):
        if cloth.job:
            raise Refused('A bake is running already.')
        cloth.ready()
        cloth.unplug()
        cloth.named(obj.physika_strands.disk if mod is None else mod.particle_system.point_cache.use_disk_cache and not mod.particle_system.point_cache.use_external)
        self.objs, self.before, self.at, self.take, self.told = [obj], None, None, None, 0.
        self.playbacks, self.modes = [self.player(context, obj, mod)], cloth.leave_modes([obj])
        try:
            self.reader = self.groom(context, obj, mod)
        except BaseException:
            self.playbacks[0].leave()
            cloth.enter_modes(self.modes)
            raise
        self.fields = self.reader.fields
        self.first, self.last, self.next = self.reader.first, self.reader.last, self.reader.first
        cloth.job = self

    def player(self, context, obj, mod):
        shown = Shown(context, obj, mod.persistent_uid)
        if not mod.particle_system.is_edited:
            shown.room() # before the hair is read, see there
        return shown

    def groom(self, context, obj, mod):
        return Groom(context, obj, mod)

    def begin(self):
        return Locks(self.reader)


def baked(scene):
    """Hair of this scene that plays our frames: the object, the name of its system, its first frame, the last that is done and the last that was wanted."""
    from . import strands_curves
    for obj in scene.objects:
        for _, system in systems(obj):
            if cloth.bake_of(c := system.point_cache):
                yield obj, system.name, c.frame_start, min(cloth.reach(c), end(c)), end(c)
        if obj.type == 'CURVES' and (mod := strands_curves.modifier(obj)):
            b = mod.bakes[0]
            yield obj, obj.name, b.frame_start, min(cloth.end_of(b.directory), b.frame_end), b.frame_end


def free(obj):
    """Deletes the frames that we have baked of its hair."""
    if obj.type == 'CURVES':
        from . import strands_curves
        return strands_curves.free(obj)
    for _, system in systems(obj):
        if cloth.bake_of(c := system.point_cache):
            known = cloth.note(c)
            cloth.free(obj, c)
            cloth.shorter(c, known)
            obj.update_tag(refresh={'DATA'}) # or it keeps the part of the hair


def bake(obj, mod=None):
    """Bake a hair system with dynamics, or Curves, and wait for it."""
    began = cloth.time.perf_counter()
    if obj.type == 'CURVES':
        from .strands_curves import CurvesJob
        this = CurvesJob(bpy.context, obj)
    else:
        if mod is None:
            mod, _ = selected(obj)
        if mod is None:
            raise Refused('Turn on Hair Dynamics for this hair.')
        this = Job(bpy.context, obj, mod)
    try:
        this.look()
        read = cloth.time.perf_counter() - began
        this.take.wait()
    finally:
        this.finish()
    take = this.take
    return dict(ok=True, object=obj.name, hairs=take.hairs, frames=take.done - take.first + 1, seconds=take.seconds, reading=read, whole=cloth.time.perf_counter() - began,
                unsolved=take.unsolved, doubts=take.doubts(), through=take.through, caught=dict(take.caught), device=take.device()[0], why=take.device()[1])
