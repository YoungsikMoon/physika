# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's Soft Body modifier, computed by Physika's cloth library.

A mesh that has an inside is the skin of something that is filled: jelly, rubber, foam, flesh. It keeps its volume. That goes
for one that is almost closed, too, as Blender's monkey is or text turned into a mesh; the library says which faces have
something behind them. The rest, a sheet, a bowl, wires and points, is what it is in Blender: a net of points and springs.
Both push and are pushed by cloth and each other in one computation. Reading, solving, playing: cloth.py.

What Blender's numbers mean was measured from outside (5.2.1, 4.5.18; design notes, soft-bodies.md, "What Blender's
sliders are"). It has a clock that goes on by 1/31.6 s a frame, and:

  mass          kg per point, times its Mass Group
  pull, push p  an edge of length L holds with 1000 p / (1 - p) / L N/m, times the fourth power of its Spring Group
  damping       along an edge, .316 kg/s
  bending b     springs of b 1000 p / (1 - p) / L between points two springs apart, over the diagonals of Stiff Quads, too
  shear s       springs of s^2 1000 p / (1 - p) / L across a face of four corners
  friction f    no friction but air: takes .316 f / mass of the speed per second
  aero a        brakes an edge across itself, see braked()
  fields        what they press with, times 10 (25 f - 1) / mass: it is friction that hands them on
  goal          a spring of 1000 s / (1 - s) N/m, s = Stiffness (Min + Default weight (Max - Min))^4, held at 1
  goal damping  .316 kg/s against moving otherwise than the goal

A net has all of that, with one weight and one firmness for all of it, so that it moves as Blender's and weighs what cloth
does. In Blender such a net weighs more and gives way more the finer it is drawn. A solid is what it is with 1000 points, whatever the
mesh: Mass is the weight of its skin, as with cloth, and stiffness for its weight goes with the edge such a net would have."""
import functools
import math

import numpy as np

from . import cloth, cloth_fields
from .cloth import CLOCK, Refused, weights

SKIN = .3 # kg a square metre of skin for one of Blender's a point, as cotton, denim, jersey and rubber have it
THICK = .001 # m, how far the skin stays from what it lies on
GRIP = dict(friction=.5, grip=.1) # as cotton's: a body's Friction of 5 is .5

DRAG = .01 / CLOCK # kg/s, one of Blender's units

_solid = {} # by object: the mesh that was looked at, and whether it has an inside


def modifier(obj):
    """The Soft Body modifier of a mesh."""
    return next((m for m in obj.modifiers if m.type == 'SOFT_BODY'), None) if obj and obj.type == 'MESH' else None


def solid(obj):
    """Whether it, or a part of it, is filled. As its mesh is drawn: the bake looks again."""
    mesh = obj.data
    if obj.physika_model != 'volumetric' or not mesh.polygons:
        return False
    state = mesh.session_uid, len(mesh.vertices), len(mesh.edges), len(mesh.loops), len(mesh.polygons)
    if _solid.get(obj.session_uid, (0,))[0] != state:
        x = np.empty(3 * len(mesh.vertices))
        mesh.vertices.foreach_get('co', x)
        mesh.calc_loop_triangles()
        t = np.empty(3 * len(mesh.loop_triangles), 'i4')
        mesh.loop_triangles.foreach_get('vertices', t)
        _solid[obj.session_uid] = state, bool(cloth.library().full(x, t)[0].any())
    return _solid[obj.session_uid][1]


def springs(edges, faces, x, share, s):
    """Blender's springs between points at x: (point, point), length, N/m pulled, N/m pushed, N s/m. Several between the same two are one.

    `share`: the Spring Group's weight of each point. `faces`: those with four corners."""
    ratio = (s.spring_length or 100) / 100
    n = len(x)

    def one(pairs, times, count):
        """Each pair once, with the sums over all its springs."""
        keys, which = np.unique(np.sort(np.vstack(pairs), 1).astype('i8') @ (n, 1), return_inverse=True)
        return np.stack([keys // n, keys % n], 1), *(np.bincount(which, np.concatenate(k), len(keys)) for k in (times, count))
    across = np.vstack([faces[:, [0, 2]], faces[:, [1, 3]]]) if s.use_stiff_quads else faces[:0, :2]
    both = [np.ones(len(edges)), np.ones(len(across))]
    pairs, times, count = one([edges, across], [both[0], s.shear ** 2 * both[1]], both)
    if s.bend > 1e-7 and len(pairs):
        # From each point every two of its neighbours.
        middle, end = pairs.T.ravel(), pairs[:, ::-1].T.ravel()
        order, size = np.argsort(middle, kind='stable'), np.bincount(middle, minlength=n)
        end, many = end[order], np.tile(count, 2)[order]
        after = np.repeat(np.cumsum(size), size) - np.arange(len(end)) - 1 # neighbours of the same point that come after this one
        if after.sum() > 2e7:
            raise ValueError
        first = np.repeat(np.arange(len(end)), after)
        second = first + 1 + np.arange(len(first)) - np.repeat(np.cumsum(after) - after, after)
        ways, over = many[first] * many[second], np.stack([end[first], end[second]], 1)
        apart = np.linalg.norm(x[over[:, 0]] - x[over[:, 1]], axis=1) > 0
        ways, over = ways[apart], over[apart]
        pairs, times, count = one([pairs, over], [times, s.bend * ways], [count, ways])
    length = np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1) * ratio
    k = 1000 * times * share[pairs].mean(1) ** 4 / np.maximum(length, 1e-3 * length.mean() if length.any() else 1)
    pull, push = (k * p / (1 - min(p, .999)) for p in (s.pull, s.push))
    return pairs.astype('i4'), length, pull, push, DRAG * s.damping * count


def blown(place, metres, mass, edges, fields, x, v, seconds):
    """What fields and still air do to the points, m/s2."""
    x, total = x / metres + place, np.zeros_like(x)
    force, slow, magnetic = np.zeros_like(x), np.zeros(len(x)), None
    for f in fields:
        if f['kind'] == 'AERO':
            total += braked(f['strength'], mass, edges, x, v / metres, seconds) * metres
            continue
        k = np.maximum(0, 10 * (25 * f['friction'] - 1) / mass)
        more, drag = cloth_fields.field(f, x, v / metres * CLOCK)
        slow = slow + drag * k * CLOCK
        if f['kind'] == 'MAGNET':
            turn = more * k[:, None] * CLOCK
            magnetic = turn if magnetic is None else magnetic + turn
        else:
            force = force + more * k[:, None]
    pull = total + (force * metres - slow[:, None] * v) * cloth.lasting(slow * seconds)
    return pull if magnetic is None else np.hstack((pull, magnetic))


def braked(k, mass, edges, x, v, seconds):
    """What Aerodynamics takes of the speed: each edge brakes its two points across itself, by .0001 k times the square of
    their speeds' sum. Both types do the same in Blender."""
    way = x[edges[:, 1]] - x[edges[:, 0]]
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-20)[:, None]
    air = v[edges[:, 0]] + v[edges[:, 1]]
    across = air - (air * way).sum(1)[:, None] * way
    size = np.linalg.norm(across, axis=1)
    push = -.0001 * k * np.divide((air ** 2).sum(1), size, out=np.zeros_like(size), where=size > 1e-7)[:, None] * across
    force = np.stack([np.bincount(edges.ravel(), np.repeat(push[:, i], 2), len(x)) for i in range(3)], 1) / mass[:, None]
    # It fades with the speed in the meantime: v / (1 + rate t).
    speed = np.linalg.norm(v, axis=1)
    rate = np.divide(np.linalg.norm(force, axis=1), speed, out=np.zeros_like(speed), where=speed > 1e-9)
    return force / (1 + rate * seconds)[:, None]


def bent(x, sheet):
    """How far a closed skin bends in all, over its edges: pi times the length of a rope, coiled or not. What is flat adds nothing, however it is cut."""
    a, b, c = (x[sheet[:, k]] for k in range(3))
    way = np.cross(b - a, c - a)
    turn = np.sign(np.einsum('ij,ij->', a, way))
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-300)[:, None]
    edge, of = sheet[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), np.repeat(np.arange(len(sheet)), 3)
    _, where, count = np.unique(np.sort(edge, axis=1), axis=0, return_inverse=True, return_counts=True)
    where = where.ravel()
    order = np.argsort(where, kind='stable')
    p, q = order[count[where[order]] == 2].reshape(-1, 2).T
    along = x[edge[p, 1]] - x[edge[p, 0]]
    long = np.linalg.norm(along, axis=1)
    m, n = way[of[p]], way[of[q]]
    angle = np.arctan2(np.einsum('ij,ij->i', along, np.cross(m, n)) / np.maximum(long, 1e-300), np.einsum('ij,ij->i', m, n))
    return max(0, turn * (long * angle).sum() / 2)


class Lump:
    """What of a mesh is one kind of solid: a part of it, or several of the same shape."""

    def __init__(self, x, sheet, faces, room):
        """`faces`: which of the triangles, `room`: their volume."""
        self.faces, self.sheet, self.room, self.points = faces, sheet[faces], room, np.unique(sheet[faces])
        a, b, c = x[self.sheet].transpose(1, 0, 2)
        self.skin = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        self.area = self.skin.sum()
        self.deep = room / self.area
        each = np.bincount(cloth.pieces(len(x), self.sheet)[self.sheet[:, 0]], self.skin)
        many = self.area ** 2 / (each ** 2).sum() # as many equal pieces: each as if it were alone. Of a head with its eyes it is about one
        self.one = self.area / many
        # Both are 1 for a ball. How slim: 1.9 for a cube, 3.9 for a bar seven times as long as thick, large for a mat. How long: pi / 2 for a plate.
        self.slim = self.area ** 3 / (36 * math.pi * room ** 2) / many
        self.long = max(1, bent(x, self.sheet) ** 2 / (4 * math.pi * self.area) / many / (math.pi / 2))

    def like(self, other):
        return all(abs(math.log(getattr(self, k) / getattr(other, k))) < .05 for k in ('deep', 'one', 'slim', 'long'))


def lumps(x, sheet, room, gap):
    """The parts of a filled skin, those of one shape together. What is within each other's box stays one: a head and its eyes."""
    piece = cloth.pieces(len(x), sheet)[sheet[:, 0]]
    names, piece = np.unique(piece, return_inverse=True)
    if not 1 < len(names) <= 2000:
        return [Lump(x, sheet, np.arange(len(sheet)), room)]
    low, high = np.full((len(names), 3), np.inf), np.full((len(names), 3), -np.inf)
    np.minimum.at(low, piece, x[sheet].min(1))
    np.maximum.at(high, piece, x[sheet].max(1))
    a, b = np.nonzero(np.triu((low[:, None] <= high[None] + gap).all(2) & (high[:, None] >= low[None] - gap).all(2), 1))
    group, found = cloth.pieces(len(names), np.stack([a, b, b], 1))[piece], []
    if (group == group[0]).all():
        return [Lump(x, sheet, np.arange(len(sheet)), room)]
    for k in np.unique(group):
        faces = np.flatnonzero(group == k)
        own, t = np.unique(sheet[faces], return_inverse=True)
        inside = cloth.library().full(x[own], t.reshape(-1, 3))[1]
        if not inside > 0: # filled only together with the others
            return [Lump(x, sheet, np.arange(len(sheet)), room)]
        lump = Lump(x, sheet, faces, inside)
        same = next((i for i, k in enumerate(found) if k[0].like(lump)), None)
        found.append([lump]) if same is None else found[same].append(lump)
    return [k[0] if len(k) == 1 else Lump(x, sheet, np.sort(np.concatenate([p.faces for p in k])), sum(p.room for p in k)) for k in found]


class Body(cloth.Part):
    """One Soft Body modifier."""

    rows = 0, 0x6 # what a file of Blender's cache is of, and what is in it: places and speeds
    modifier = staticmethod(modifier)

    @staticmethod
    def meets(mod):
        return True, mod.settings.collision_collection

    @staticmethod
    def speed(s):
        return s.speed

    @staticmethod
    def wanted(s):
        return s.vertex_group_goal, s.vertex_group_mass, s.vertex_group_spring

    def sample(self, graph, s, frame):
        """Fields as Friction hands them on, and the air."""
        some = [dict(f, friction=s.friction) for f in super().sample(graph, s.effector_weights, frame)]
        return some + [dict(kind='AERO', strength=s.aero)] * (s.aero > 0 and cloth.edges(s.id_data))

    def about(self, e, mesh):
        for name in 'physika_strength', 'physika_break_force', 'physika_rest_length', 'physika_edge_strength', 'physika_break_strain', cloth.BREAK:
            if name in mesh.attributes or name in self.obj.vertex_groups:
                raise Refused(f"{self.obj.name}: a soft body doesn't know {name}. Remove it.")
        old, groups = getattr(self, 'groups', None), [weights(e, mesh, name) for name in self.wanted(e.modifiers[-1].settings)]
        self.groups, (self.goal, self.mass, self.spring) = groups, groups
        if old: # what joins which points stays as in the first frame
            self.fresh = any(not np.array_equal(*(0 if w is None else w for w in both)) for both in zip(old, groups))
            return
        self.edges, corner, side = np.empty(2 * len(mesh.edges), 'i4'), *np.empty((2, len(mesh.loops)), 'i4')
        mesh.edges.foreach_get('vertices', self.edges)
        mesh.loops.foreach_get('vertex_index', corner)
        mesh.loops.foreach_get('edge_index', side)
        first, self.corners = np.empty((2, len(mesh.polygons)), 'i4')
        mesh.polygons.foreach_get('loop_start', first)
        mesh.polygons.foreach_get('loop_total', self.corners)
        self.edges, self.fresh = self.edges.reshape(-1, 2), True
        self.quads = corner[first[self.corners == 4][:, None] + np.arange(4)]
        bare, alone = np.ones(len(self.edges), bool), np.ones(len(mesh.vertices), bool)
        bare[side] = alone[self.edges] = False
        # It touches with its faces, with edges that have none and with points that have no edge.
        self.slim = np.vstack([self.edges[bare][:, [0, 1, 1]], np.repeat(np.flatnonzero(alone), 3).reshape(-1, 3)]).astype('i4')

    def look(self, e, x, t):
        """What is a solid and what a net, from the first frame."""
        full, room = cloth.library().full(self.read.local(x), t) if self.obj.physika_model == 'volumetric' and len(t) else (np.zeros(len(t), bool), 0)
        self.triangle, self.full = np.vstack([t, self.slim]), np.append(full, np.zeros(len(self.slim), bool))
        inner = t[full]
        self.within = np.zeros(len(x), bool)
        self.within[inner] = True
        # Which solid each triangle is of. By the shape alone, so that sliders that move leave it.
        self.lumps, self.part = lumps(self.read.local(x), inner, room, 2 * THICK / self.read.metres) if full.any() else [], np.full(len(self.triangle), -1, 'i4')
        for k, lump in enumerate(self.lumps):
            self.part[np.flatnonzero(full)[lump.faces]] = k
        key = lambda pairs: np.sort(pairs, 1).astype('i8') @ (len(x), 1)
        self.skin = np.isin(key(self.edges), key(np.vstack([inner[:, [0, 1]], inner[:, [1, 2]], inner[:, [2, 0]]]))) # edges of the solid
        at = np.cumsum(self.corners - 2)[self.corners == 4] - 1 # the last triangle of each face of four
        self.quads = self.quads[~full[at]]
        # Springs are as long as the edges of the mesh itself, whatever other modifiers do to it.
        own, m = np.empty(3 * len(self.obj.data.vertices)), np.array(e.matrix_world)
        self.obj.data.vertices.foreach_get('co', own)
        self.drawn = own.reshape(-1, 3) @ m[:3, :3].T if len(own) == x.size else x

    def frame(self, graph, frame, x, t):
        e, own, obj = self.sheet.evaluated_get(graph), self.own, self.obj
        s = e.modifiers[-1].settings
        self.away = THICK / 2 / self.read.metres if own.distance else 0. # with Blender's Distances as far from bodies as their Outer Thickness says
        if self.begin is None:
            self.begin = x
        if self.key is None:
            self.look(e, self.begin, t)
        # The panel keeps single precision: what the user has typed is meant.
        given = [float(f'{getattr(obj, k):.6g}') if obj.is_property_set(k) else None for k in ('physika_density', 'physika_young', 'physika_poisson', 'physika_cell_size')]
        key = [getattr(s, k) for k in ('mass pull push friction damping bend shear use_stiff_quads spring_length '
                                       'use_goal goal_default goal_min goal_max goal_spring goal_friction').split()] + [cloth.edges(e)] + given
        if self.key != key or self.fresh:
            self.key, self.fresh = key, False
            self.made = self.make(s, *given)
        return self.made, dict(gravity=self.weight(s.effector_weights), fields=self.sample(graph, s, frame), press=None,
                               target=self.read.local(x), pinned=s.use_goal)

    def make(self, s, density, young, poisson, cell):
        x, sheet, n, metres = self.read.local(self.begin), self.triangle, len(self.begin), self.read.metres
        # kg a point in Blender. One without weight stands still there, here it is so light that it goes where the others pull it.
        self.heavy = max(1e-9, s.mass) * (np.ones(n) if self.mass is None else np.maximum(1e-3, self.mass))
        size = (s.spring_length or 100) / 100 # of a solid at rest. A net has it in its springs
        ours = np.empty(n) # of our kg, and N/m, for one of Blender's
        g = s.goal_min + s.goal_default * (np.ones(n) if self.goal is None else self.goal) * (s.goal_max - s.goal_min) if s.use_goal else np.zeros(n)
        q = dict(rest=x, triangle=sheet, grain=np.broadcast_to((1., 0, 0), (len(sheet), 3)), fabric=[], fabric_of=np.zeros(len(sheet), 'i4'),
                 start=None, shrink=np.where(self.full, size, 1.) if size != 1 and self.full.any() else None, part=self.part, solid=[])
        for lump in self.lumps:
            own, deep = lump.points, lump.deep
            heavy = self.heavy[own] = self.heavy[own].mean()
            dense = SKIN * heavy / deep if density is None else density
            inside = np.zeros(n, bool)
            inside[own] = True
            firm = max(.01, sum(p / (1 - min(p, .999)) for p in (s.pull, s.push)) / 2 * (1 if self.spring is None else (self.spring[self.edges[self.skin & inside[self.edges[:, 0]]]].mean(1) ** 4).mean()))
            # Blender's net as if it always had 1000 points, and as a share of its weight: it hangs as far whatever it is given to weigh. That holds
            # where it is pulled along; the solid gives way like rubber then, a net doesn't, so it gets 1.42 times as much: alike at half again its
            # length. A rope's cells are as long as people cut them, some twentieth of it: so what is long beside its skin gets more than a plate.
            # What is compact is dented, which a net resists far less: so by the shape. What Goal doesn't hold of the skin has to carry itself.
            edge, quads = math.sqrt(lump.one / 1000), s.shear ** 2 * s.use_stiff_quads
            share = min((lump.slim / 3.5) ** 2, 1.42 * lump.long ** .75) # 1 / 12 for a ball, 1.27 for a bar seven times as long as thick
            held = min(1, max(0, (lump.skin * g[lump.sheet].mean(1)).sum() / lump.area))
            net = max(.4 * (1 - held), share) + (quads + (4 + 8 * quads) * s.bend) * share # on top, so that each slider does something from 0 on
            stiff = 1000 * firm * net * edge * metres * dense / heavy if young is None else young
            squeezed = 2 * math.sqrt(9.81 * metres * dense * 6 * deep / stiff)
            # It keeps its volume to about .3 % in a fall from twice its height. A firm one hardly gives, so it does with less.
            narrow = .5 - min(max(.003 / squeezed, .02), .4) / 2 if poisson is None else poisson
            q['solid'].append(dict(GRIP, density=dense, young=stiff, poisson=max(narrow, 1e-6), thickness=THICK, size=(cell or 0) * metres,
                                   drag=DRAG * s.friction / heavy, damping=.001 + DRAG * s.damping * edge / metres / (1000 * firm)))
            ours[own] = dense * lump.room / len(own) / heavy
        if not self.full.all():
            free = ~self.within
            edges, on = self.edges[~self.skin], cloth.edges(s.id_data)
            try:
                pairs, length, pull, push, calm = springs(edges if on else edges[:0], self.quads if on else self.quads[:0], self.drawn, np.ones(n) if self.spring is None else self.spring, s)
            except ValueError:
                raise Refused(f'{self.obj.name}: Bending would make more than 20 million springs. Set it to 0, or use a mesh with fewer edges at a point.') from None
            # As heavy as cloth of such cells.
            wide = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1) if len(edges) else np.zeros(1)
            ours[free] = one = SKIN * max(1e-4, (wide ** 2).mean())
            q.update(fabric=[dict(GRIP, density=0, warp=0, weft=0, shear=0, bend_warp=0, bend_weft=0, thickness=THICK, drag=0)],
                     mass=np.where(free, self.heavy * one, 0), drag=DRAG * s.friction / self.heavy)
            if len(pairs):
                q.update(strut=pairs, strut_length=length * metres, strut_pull=pull * one, strut_push=push * one, strut_damping=calm * one)
        if s.use_goal:
            soft = s.goal_spring * np.maximum(0, g) ** 4
            # Goal Friction acts where there is no Goal, too, as in Blender. The library asks for a spring there, however weak.
            tie = np.maximum(1000 * soft / (1 - np.minimum(soft, .999)), 1e-6 * (s.goal_friction > 0))
            q.update(hold=np.where(g >= .999, -1, tie * ours), hold_damping=DRAG * s.goal_friction * ours)
        return q

    def feel(self):
        return functools.partial(blown, self.read.place, self.read.metres, self.heavy, self.edges)


cloth.PARTS['SOFT_BODY'] = Body


def notes(mod):
    """What of the panel means nothing here or something else, if it is set."""
    s = mod.settings
    if solid(mod.id_data):
        if not cloth.edges(mod.id_data):
            yield 'Edges: a solid always holds together'
        if s.vertex_group_mass or s.vertex_group_spring:
            yield 'Mass and Spring Group: a solid is alike all through, as their mean'
    if s.plastic > 0:
        yield 'Plasticity: not yet, it goes back to its shape'
    if off := [k for k, on in (('Self', s.use_self_collision), ('Edge', s.use_edge_collision), ('Face', s.use_face_collision)) if not on]:
        yield f"{', '.join(off)} Collision: always on"
    if s.use_self_collision and (s.collision_type != 'AVERAGE' or any(abs(getattr(s, k) - v) > 1e-6 for k, v in (('ball_size', .49), ('ball_stiff', 1), ('ball_damp', .5)))):
        yield 'Ball Size, Stiffness and Dampening: not needed, the skin itself meets'
    yield from cloth.of_bodies(mod)
    if (s.step_min, s.step_max, s.use_auto_step) != (10, 300, True) or abs(s.error_threshold - .1) > 1e-6: # Blender's description has 0 for them
        yield 'Solver: not needed, steps are taken as they are needed'
