# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's force fields where the points of a cloth are.

What each field does was measured on free sheets in Blender 5.2.1, from outside. In Blender's units:
lengths, and speeds as length per frame of its cloth's clock. A result of 1 presses with 20 N/m2."""
import queue
import sys
import threading
import time
import weakref

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from .export import animated, before_modifier
from .field_data import PERMUTATION
from .fields import active_weight, effectors, fluid_sampler, settings_for, texture_sampler

NOTHING = {'NONE', 'BOID', 'CHARGE', 'LENNARDJ'} # these don't move cloth in Blender either


class Fields:
    """The force fields among some objects, their own and those of their particles."""

    def __init__(self, objs, read, copies, walls):
        self.some, self.textures, self.domains, self.grids = list(effectors(objs, read, copies, False)), {}, {}, {}
        for source, surface, _, _ in self.some:
            if surface not in (source, None):
                surface.field.type = 'NONE' # one of them is enough
            domain = source.field and source.field.type == 'FLUID_FLOW' and source.field.source_object
            if domain:
                at = next((i for i, m in enumerate(domain.modifiers) if m.type == 'FLUID'), 0)
                self.domains[domain] = before_modifier(domain, at, read, copies) if at else None
        absorbs = any(settings_for(o, system, slot).use_absorption or animated(o.particle_systems[system].settings if system else o, lambda path: path.endswith('use_absorption'))
                      for o, _, system, slot in self.some)
        self.walls = walls(objs) if absorbs else []

    def sample(self, graph, weights, fps, frame):
        """All that is needed of them at this frame. Nothing in it belongs to Blender, so that a thread can go on with it."""
        got, walls = [], None
        for source, surface, system, slot in self.some:
            obj = source.evaluated_get(graph)
            f = settings_for(obj, system, slot)
            weight = 0 if f.type in NOTHING else active_weight(graph, obj, f, weights, system)
            if not weight:
                continue
            m = np.array(obj.matrix_world)
            axis = m[:3, 2] / (np.linalg.norm(m[:3, 2]) or 1)
            q = dict(kind=f.type, shape=f.shape, origin=m[:3, 3], axis=axis, fps=fps, weight=weight,
                     strength=f.strength, damping=f.harmonic_damping, flow=f.flow, size=f.size, noise=f.noise, seed=(f.seed, frame),
                     near=f.distance_min if f.use_min_distance else 0, far=f.distance_max if f.use_max_distance else -1,
                     power=f.falloff_power, falloff=f.falloff_type, side={'BOTH': 0, 'POSITIVE': 1, 'NEGATIVE': -1}[f.z_direction],
                     around=(f.radial_min if f.use_radial_min else 0, f.radial_max if f.use_radial_max else -1, f.radial_falloff),
                     gravity=f.use_gravity_falloff, world=f.use_global_coords, square=f.wind_factor)
            q.update(self.placed(graph, obj, f, surface, system))
            if q['shape'] is None:
                continue
            if f.type == 'TEXTURE':
                q.update(noise=0, look=athome(texture_sampler(obj, f, self.texture(f.texture.original, frame))), flat=f.use_2d_force, drop=f.use_2d_force and not f.use_object_coords)
            elif f.type == 'FLUID_FLOW':
                domain = f.source_object.original
                base = self.domains[domain]
                dense, had = f.use_smoke_density, self.grids.get('frame') == frame and self.grids
                self.grids = had or dict(frame=frame) # those of this frame alone: they are large
                if (domain, dense) not in self.grids:
                    self.grids[domain, dense] = fluid_sampler(domain.evaluated_get(graph), frame, dense, base.evaluated_get(graph).data if base else domain.data)
                q['look'] = lambda p, look=self.grids[domain, dense], dense=dense: look(p, dense)
            if f.use_absorption:
                if walls is None:
                    walls = [(o, tree(*faces(k.evaluated_get(graph)))) for o, k in self.walls if o.evaluated_get(graph).collision.use]
                q['walls'] = [(k, o.evaluated_get(graph).collision.absorption) for o, k in walls if o is not source]
            got.append(q)
        return got

    def placed(self, graph, obj, f, surface, system):
        """Where it comes from, if that is more than one place: many points, or the nearest one of a surface or a curve."""
        many = dict(several=f.use_multiple_springs)
        if system:
            system = obj.particle_systems[system]
            amount = system.settings.effector_amount
            data = system.particles
            some = [data[i] for i in range(0, len(data), max(1, (len(data) + amount - 1) // amount) if amount else 1)] # Blender's lists take no steps
            x = np.array([p.location for p in some]).reshape(-1, 3)
            n = np.array([p.rotation.to_matrix().col[0] for p in some]).reshape(-1, 3)
            return dict(many, shape=f.shape if len(x) else None, each=(x, n, np.array([p.alive_state == 'ALIVE' for p in some], bool)))
        if f.shape == 'POINTS':
            mesh, m = obj.to_mesh(), np.array(obj.matrix_world)
            x, n = np.empty((2, 3 * len(mesh.vertices)))
            mesh.vertices.foreach_get('co', x)
            mesh.vertices.foreach_get('normal', n)
            obj.to_mesh_clear()
            x, n = x.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], _unit(n.reshape(-1, 3) @ m[:3, :3].T)
            return dict(many, shape='POINTS' if len(x) else None, each=(x, n, np.ones(len(x), bool)))
        if f.shape == 'SURFACE':
            if f.type == 'GUIDE' or not any(k.type == 'SURFACE' and k.show_viewport for k in obj.modifiers):
                return dict(shape='POINT')
            x, t = faces(surface.evaluated_get(graph))
            return dict(shape='CURVE' if obj.type == 'CURVE' else 'SURFACE' if len(t) else None, surface=(tree(x, t), x, t))
        return {}

    def texture(self, tex, frame):
        """One of our own, for the thread. It has no user, so that it isn't saved with the file. See clear()."""
        nodes, image = tex.use_nodes and tex.node_tree, getattr(tex, 'image', None)
        moves = tex.animation_data or nodes and nodes.animation_data or image and image.source in {'SEQUENCE', 'MOVIE'}
        key = tex, frame if moves else None
        if key not in self.textures:
            self.textures[key] = tex.copy()
            self.textures[key].name = f'.Physika {tex.name}'
            self.textures[key].use_fake_user = False
        return self.textures[key]

    def clear(self):
        """The thread needs none of it any more."""
        for tex in self.textures.values():
            try:
                bpy.data.textures.remove(tex)
            except ReferenceError: # undo, or another file
                pass
        self.textures, self.grids = {}, {}


# Workers and Blender's thread.
#
# Before 3.12 Python can't tell Blender which thread has it. Blender 4.5 then reads the context of an operator that we call under an
# override without waiting for its turn, if a worker is at work in Python at that moment, and is gone. The same goes for operators of
# others, whenever they are pressed. So there a worker comes back from the library only while Blender's thread is in serve().
APART = sys.version_info < (3, 12)
gate = None # the library, once it is there
_asked = queue.SimpleQueue()
_workers = weakref.WeakSet()


def launch(take):
    """Starts take.thread, which calls the library's gate_worker() first and gate_last() last."""
    gate.cloth_gate_expect(1)
    _workers.add(take)
    try:
        take.thread.start()
    except BaseException:
        gate.cloth_gate_expect(-1)
        raise
    serve()


def land(take):
    """Waits for the end of a worker that was told to end."""
    gate.cloth_gate_open()
    take.thread.join()
    gate.cloth_gate_expect(-1)
    _workers.discard(take)
    serve()


def pause():
    """A thread of Blender's own that renders lets go of Python until the next serve(). False if none came: Blender's thread may be waiting for this one."""
    was = gate.cloth_gate_turn()
    gate.cloth_gate_expect(1)
    try:
        gate.cloth_gate_pause(5)
    finally:
        gate.cloth_gate_expect(-1)
    return gate.cloth_gate_turn() != was


def leaving():
    """Python ends, with or without a word to us, and waits for all threads."""
    global APART
    APART = False
    for take in list(_workers):
        take.going.value = 2
    if gate:
        gate.cloth_gate_open()


threading._register_atexit(leaving) # an ordinary atexit comes after the waiting


def athome(f):
    """The same function, for a worker, too: Blender's data is only for Blender's own thread, which does it when it comes to serve()."""
    def ask(*args):
        me = threading.current_thread()
        if me is threading.main_thread():
            return f(*args)
        got, there = [], threading.Event()
        _asked.put((f, args, got, there))
        while not there.wait(.1):
            if not me.wanted():
                from .physika_cloth import Stopped
                raise Stopped('stopped')
        if isinstance(got[0], Exception):
            raise got[0]
        return got[0]
    return ask


def serve(seconds=0.):
    """Blender's thread lets the workers come to Python, does what they ask for, and waits so long for more, or until one ends."""
    end = time.perf_counter() + seconds
    if gate:
        gate.cloth_gate_open()
    while _answer(end - time.perf_counter()):
        pass
    if gate and APART:
        while not gate.cloth_gate_shut(.002):
            _answer(0)


def _answer(seconds):
    try:
        f, args, got, there = _asked.get(timeout=max(0., seconds))
    except queue.Empty:
        return False
    if f is None:
        return False
    try:
        got.append(f(*args))
    except Exception as exc:
        got.append(exc)
    there.set()
    return True


def ends():
    """A worker says that it ends."""
    _asked.put((None,) * 4)


def faces(e):
    """The points in the world and the triangles of an evaluated object. If it has none its edges, as triangles without width."""
    mesh, m = e.to_mesh(), np.array(e.matrix_world)
    try:
        x = np.empty(3 * len(mesh.vertices))
        mesh.vertices.foreach_get('co', x)
        some = mesh.loop_triangles
        t = np.array([(*k.vertices, k.vertices[1])[:3] for k in (some if len(some) else mesh.edges)], int).reshape(-1, 3)
        return x.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], t
    finally:
        e.to_mesh_clear()


def tree(x, t):
    return BVHTree.FromPolygons(x.tolist(), t.tolist(), all_triangles=True)


def steady(f):
    """A wind that is the same everywhere."""
    return ((f['kind'], f['falloff'], f['side'], f['power'], f['noise'], f['near']) == ('WIND', 'SPHERE', 0, 0, 0, 0)
            and f['far'] < 0 and not {'each', 'surface', 'walls'} & f.keys())


def even(f):
    """A wind that is the same everywhere and presses square to the cloth: what it is, or nothing."""
    if steady(f) and f['square'] == 1:
        return f['axis'] * (f['strength'] * f['weight'] / f['fps'])


def _fades(near, far, power, x):
    w = (1 + np.maximum(0, x - near)) ** -power
    return np.where(x > far, 0, w) if far >= 0 else w


def _unit(v):
    size = np.linalg.norm(v, axis=1)[:, None]
    return np.divide(v, size, out=np.zeros_like(v), where=size > 0)


_TABLE = np.array(PERMUTATION[:256])


def _noise(p):
    base = np.floor(p)
    d, base, total = p - base, base.astype(np.int64), 0
    fade = d ** 3 * (10 + d * (6 * d - 15))
    for corner in range(8):
        bit = np.array([corner >> k & 1 for k in range(3)])
        h = 0
        for k in range(3):
            h = _TABLE[h + base[:, k] + bit[k] & 255]
        q, h = d - bit, h & 15
        u = np.where(h < 8, q[:, 0], q[:, 1])
        v = np.where(h < 4, q[:, 1], np.where((h == 12) | (h == 14), q[:, 0], q[:, 2]))
        total += np.where(bit, fade, 1 - fade).prod(1) * (np.where(h & 1, -u, u) + np.where(h & 2, -v, v))
    return total


def _force(f, p, v):
    force, drag = field(f, p, v)
    return (np.cross(v, force) if f['kind'] == 'MAGNET' else force), drag


def field(f, p, v):
    """Force (magnetic induction for MAGNET) and drag at each point."""
    offset = p - f['origin']
    if 'surface' in f: # the nearest place on it to where the point will be
        find, x, t = f['surface']
        near = [find.find_nearest(q) for q in (p + v).tolist()]
        way, k = p - np.array([q[0] for q in near]), t[[q[2] for q in near]]
        n = np.cross(x[k[:, 1]] - x[k[:, 0]], x[k[:, 2]] - x[k[:, 0]])
        n = _unit(np.where((k[:, 1] == k[:, 2])[:, None], x[k[:, 0]] - x[k[:, 1]], n))
        return _from(f, p, v, n, way if f['shape'] == 'CURVE' else offset, way)
    if 'each' in f:
        x, n, lives = f['each']
        if f['kind'] == 'HARMONIC' and not f['several']: # each point has its own
            at = np.arange(len(p)) % len(x)
            force, drag = _from(f, p, v, n[at], offset, p - x[at])
            return force * lives[at, None], drag * lives[at]
        x, n = x[lives], n[lives]
        force, drag, some = np.zeros_like(p), np.zeros(len(p)), max(1, 2 ** 18 // max(1, len(p)))
        for i in range(0, len(x), some): # all pairs, not too many at once
            a, b = x[i:i + some], n[i:i + some]
            q = np.repeat(p, len(a), 0)
            got = _from(f, q, np.repeat(v, len(a), 0), np.tile(b, (len(p), 1)), np.repeat(offset, len(a), 0), q - np.tile(a, (len(p), 1)))
            force, drag = force + got[0].reshape(len(p), -1, 3).sum(1), drag + got[1].reshape(len(p), -1).sum(1)
        return force, drag
    n, way = f['axis'], offset
    if f['shape'] == 'LINE' or f['shape'] == 'PLANE' and f['kind'] == 'VORTEX':
        way = offset - np.outer(offset @ n, n)
    elif f['shape'] == 'PLANE':
        way = np.outer(offset @ n, n)
    return _from(f, p, v, np.broadcast_to(n, p.shape), offset, way)


def _from(f, p, v, n, offset, delta):
    """The same of one place for each point: the field's direction there, the way from the middle of the field and from that place."""
    kind, shape = f['kind'], f['shape']
    z, far = (offset * n).sum(1), np.linalg.norm(delta, axis=1)
    w = f['weight'] * _fades(f['near'], f['far'], f['power'], far if f['falloff'] == 'SPHERE' else abs(z))
    if f['falloff'] == 'TUBE':
        w = w * _fades(*f['around'], np.linalg.norm(offset - z[:, None] * n, axis=1))
    if f['falloff'] == 'CONE':
        w = w * _fades(*f['around'], np.degrees(np.arccos(np.clip((_unit(offset) * n).sum(1), -1, 1))))
    w = np.where(z * f['side'] < 0, 0, w)
    for wall, takes in f.get('walls', ()):
        if takes:
            w = w * [1 - takes * (d > 0 and wall.ray_cast(q, k, d)[0] is not None) for q, k, d in zip(p.tolist(), (-delta).tolist(), far.tolist())]
    strength, damping = f['strength'], f['damping']
    if 'look' in f:
        s = f['look'](p - (p * n).sum(1)[:, None] * n if f.get('drop') else p)
        force, drag = s[:, :3] * (w * strength)[:, None], np.zeros(len(p))
        if kind == 'FLUID_FLOW':
            force, drag = force * s[:, 3:] / f['fps'], w * strength * s[:, 3] * f['flow']
        elif f['flat']:
            force = force - (force * n).sum(1)[:, None] * n
        return force, drag
    if f['noise'] > 0: # as wide as Blender's, not the same draws
        draw = np.random.default_rng([abs(k) for k in f['seed']])
        def jitter():
            step = draw.integers(0, 128, len(p))
            return np.where(step > 64, step, -step) / (1 + draw.random(len(p))) * f['noise'] / 128
        strength = strength + jitter()
        damping = damping + jitter()
    k, drag = strength * w / f['fps'], w * f['flow']
    if kind == 'WIND':
        force = k[:, None] * n
    elif kind == 'GUIDE':
        force = delta * (w > 0)[:, None] / f['fps']
    elif kind == 'FORCE':
        if f['gravity']:
            k = np.divide(k, far * far, out=np.zeros_like(k), where=far > 1e-7)
        force = _unit(delta) * k[:, None]
    elif kind == 'VORTEX':
        if shape == 'POINT':
            force = _unit(np.cross(n, delta)) * (k * far)[:, None]
        else:
            a = n if shape == 'CURVE' else f['axis']
            along = np.cross(a, offset)
            force, drag = along * k[:, None] + np.cross(a, along) * (k * strength * w)[:, None], drag + (w > 0)
    elif kind == 'MAGNET':
        way = _unit(np.cross(n, delta)) if shape in {'POINT', 'LINE'} else n
        force = way * (strength * w)[:, None]
    elif kind == 'HARMONIC':
        force, drag = (_unit(delta) * f['size'] - delta) * k[:, None], 2 * damping * np.sqrt(abs(strength)) * (w > 0)
    elif kind == 'DRAG':
        force = np.zeros_like(p)
        drag = np.maximum(0, w * (np.minimum(strength, 2) * np.linalg.norm(v, axis=1) * f['fps'] + np.minimum(damping, 2)))
    else: # TURBULENCE
        a = (p if f['world'] else offset + (n if shape == 'CURVE' else f['axis'])) / (f['size'] or 1)
        force = np.stack([(4 * _noise(b) + 2 * _noise(2 * b) + _noise(4 * b)) / 7 for b in (a, a[:, [1, 2, 0]], a[:, [2, 0, 1]])], 1) * k[:, None]
    return force, np.broadcast_to(drag, len(p))


def pull(fields, p, v, sheet, area, count):
    """Force and loss of speed per area, for each point what the triangles around it hand to it."""
    total, slow = np.zeros_like(p), np.zeros(len(p))
    way = magnetic = None
    for f in fields:
        force, drag = field(f, p, v)
        slow += drag
        if f['kind'] == 'MAGNET':
            # A velocity belongs to its vertex. Averaging v cross B over
            # neighbours would let a turning force do work on that vertex.
            magnetic = force if magnetic is None else magnetic + force
            continue
        force = force[sheet]
        force = (force.sum(1, keepdims=True) + force) / 4 # what is even in between, handed to the corners
        if f['square']:
            if way is None:
                way = _unit(np.cross(p[sheet[:, 1]] - p[sheet[:, 0]], p[sheet[:, 2]] - p[sheet[:, 0]]))[:, None]
            force = force + f['square'] * ((force * way).sum(2, keepdims=True) * way - force)
        for k in range(3):
            for axis in range(3):
                total[:, axis] += np.bincount(sheet[:, k], force[:, k, axis] * area, len(p))
    if magnetic is not None:
        magnetic[count == 0] = 0
    return np.divide(total, count[:, None], out=total, where=count[:, None] > 0), slow, magnetic
