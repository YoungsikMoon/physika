# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's Curves hair, computed by Physika's hair library.

The groom is what the modifiers make of the drawn curves as long as each still has the points that it was drawn with: attached to the skin,
combed, curled. The rest of the modifiers, which grow children, clump and trim, work on the hair as it moves. Between the two stands a
modifier of ours, `Physika Hair`: a Bake node of Blender's with our places, that moves the points there. It plays, saves, packs and is
rendered without this add-on, and between two frames Blender goes from one to the other, so motion blur follows the hair.

Blender's own Hair Dynamics modifier, if there is one, is where ours comes, and rests until our bake is deleted."""
import json
from types import SimpleNamespace

import bpy
import numpy as np

from . import cloth, strands
from .cloth import Refused
from .dynamics import go_to
from .export import before_modifier

NAME = 'Physika Hair'
EVEN = SimpleNamespace(collection=None, **{k: 1. for k in ('all force vortex magnetic harmonic charge lennardjones wind curve_guide texture smokeflow turbulence drag boid').split()})


def modifier(obj):
    return next((m for m in obj.modifiers if m.type == 'NODES' and m.node_group and m.node_group.get('physika_hair')), None)


def stock(obj):
    """Blender's own dynamics, if it is on."""
    from . import dynamics
    return next((m for m in obj.modifiers if m.type == 'NODES' and m.node_group and dynamics.is_hair(m.node_group)), None)


def player():
    """The nodes that put each point where a bake has it, if the bake has as many."""
    for tree in bpy.data.node_groups:
        if tree.get('physika_hair') and tree.library is None:
            return tree
    tree = bpy.data.node_groups.new(NAME, 'GeometryNodeTree')
    tree['physika_hair'] = 1
    tree.is_modifier = True
    for way in 'INPUT', 'OUTPUT':
        tree.interface.new_socket(name='Hair', in_out=way, socket_type='NodeSocketGeometry')

    def node(kind, x, y, **more):
        n = tree.nodes.new(kind)
        n.location = x, y
        for k, v in more.items():
            setattr(n, k, v)
        return n
    link = tree.links.new
    hair, out = node('NodeGroupInput', -800, 100), node('NodeGroupOutput', 500, 100)
    bake = node('GeometryNodeBake', -800, -100)
    if not len(bake.bake_items):
        bake.bake_items.new('GEOMETRY', 'Geometry')
    there, here = node('GeometryNodeAttributeDomainSize', -400, -300, component='POINTCLOUD'), node('GeometryNodeAttributeDomainSize', -400, 300, component='CURVE')
    alike = node('FunctionNodeCompare', -100, 300, data_type='INT', operation='EQUAL')
    place = node('GeometryNodeSampleIndex', -100, -100, data_type='FLOAT_VECTOR', domain='POINT')
    move = node('GeometryNodeSetPosition', 250, 100)
    link(hair.outputs[0], here.inputs[0])
    link(bake.outputs[0], there.inputs[0])
    a, b = [s for s in alike.inputs if s.enabled and s.type == 'INT'][:2]
    link(here.outputs['Point Count'], a)
    link(there.outputs['Point Count'], b)
    link(bake.outputs[0], place.inputs['Geometry'])
    link(node('GeometryNodeInputPosition', -400, -500).outputs[0], place.inputs['Value'])
    link(node('GeometryNodeInputIndex', -400, -600).outputs[0], place.inputs['Index'])
    link(hair.outputs[0], move.inputs['Geometry'])
    link(alike.outputs[0], move.inputs['Selection'])
    link(place.outputs[0], move.inputs['Position'])
    link(move.outputs[0], out.inputs[0])
    return tree


def shape(e):
    """Points, and how many each curve has, of an evaluated object."""
    c = e.data
    if e.type != 'CURVES' or not len(c.points):
        return np.empty((0, 3), 'f4'), np.empty(0, 'i4')
    x, first = np.empty(3 * len(c.points), 'f4'), np.empty(len(c.curves) + 1, 'i4')
    c.position_data.foreach_get('vector', x)
    c.curve_offset_data.foreach_get('value', first)
    return x.reshape(-1, 3), np.diff(first)


class Rigid:
    """Roots of hair that grows on no mesh: they go with the object."""

    def __init__(self, root, m):
        self.root, self.begin = (root - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T, self.turn(m)

    @staticmethod
    def turn(m):
        a = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)
        u, _, v = np.linalg.svd(a)
        return u @ v

    def at(self, m):
        q = strands.quaternions((self.turn(m) @ self.begin.T)[None])
        return self.root @ m[:3, :3].T + m[:3, 3], np.repeat(q, len(self.root), 0)


class CurvesGroom(strands.Groom):
    own, heeds = property(lambda self: self.obj.physika_strands), None

    def about(self):
        own = self.own
        self.first, self.last = (own.start, own.end) if own.range else (self.scene.frame_start, self.scene.frame_end)
        self.speed, self.mass, self.pins, self.meets, self.only = own.speed, strands.DEFAULT['mass'], 0, True, own.bodies
        self.heeds = SimpleNamespace(gravity=own.gravity, **vars(EVEN))
        self.fibre = strands.fibre(own, air=own.air)
        self.surface, self.back, self.weight = self.obj.data.surface, {}, None

    def key(self):
        return self.obj.session_uid, 0

    def grown(self):
        return self.obj, self.surface

    def under(self):
        self.skin = self.surface

    def rests(self, obj, mod):
        if ours := modifier(obj) or stock(obj):
            super().rests(obj, ours)

    def draw(self):
        """The hair in front of our modifier, at the first frame, and the place for that modifier."""
        go_to(self.scene, self.first)
        self.copy = copy = before_modifier(self.obj, len(self.obj.modifiers), self, self.copies)
        copy.hide_viewport = False
        drawn, ours, there = shape(copy), modifier(self.obj), stock(self.obj)
        until = self.obj.modifiers.find((ours or there).name) if ours or there else len(self.obj.modifiers)
        mods, shown = list(copy.modifiers), [m.show_viewport for m in copy.modifiers]
        everything = shape(self.now(copy))[1]
        for m in mods:
            m.show_viewport = False
        got, self.boundary = shape(self.now(copy)), 0
        if not len(got[1]):
            raise Refused(f'{self.obj.name} has no hair.')
        for i, (m, on) in enumerate(zip(mods[:until], shown)):
            m.show_viewport = on
            new = shape(self.now(copy)) if on else got
            if not np.array_equal(new[1], drawn[1]):
                break
            got, self.boundary = new, i + 1
        if (ours or there) and self.boundary < until:
            changed = mods[self.boundary].name
            if not ours and there.use_pin_to_last:
                raise Refused(f'{changed} changes how many hairs or points there are. Remove the {there.name} modifier and bake again.')
            raise Refused(f'{changed} changes how many hairs or points there are. Move it behind {(ours or there).name}.')
        self.stands = max(1., (len(everything) or len(got[1])) / len(got[1]))
        self.combed(got[0], got[1], np.array(self.now(copy).matrix_world))
        for m in list(copy.modifiers):
            copy.modifiers.remove(m) # from here on it only says where the object is

    def now(self, o):
        return o.evaluated_get(self.evaluated())

    def look(self, frame):
        self.matrix = np.array(self.now(self.copy).matrix_world)
        self.back[frame] = np.linalg.inv(self.matrix)
        return super().look(frame)

    def rooted(self, root, got):
        return super().rooted(root, got) if self.skin else Rigid(root, self.matrix)

    def holds(self, got):
        return super().holds(got) if self.skin else self.matrix


class Curls(strands.Locks):
    """The frames as Blender's Bake node keeps them, as the object sees them."""

    def __init__(self, reader):
        super().__init__(reader)
        self.back, self.first_points = reader.back, reader.first_of
        for k in 'meta', 'blobs':
            (self.place_of(0) / k).mkdir()

    def file(self, sheet, frame):
        return self.place_of(sheet) / 'blobs' / f'{frame:05d}_00000.blob'

    def files(self, frame, x, v, held):
        m = self.back[frame]
        x = ((x[self.of] / self.metres + self.place) @ m[:3, :3].T + m[:3, 3]).astype('<f4').tobytes()
        yield self.file(0, frame), x
        place = dict(name='position', domain='POINT', type='FLOAT_VECTOR', data=dict(name=self.file(0, frame).name, start=0, size=len(x)))
        points = dict(num_points=len(x) // 12, materials=[], attributes=[place])
        yield self.place_of(0) / 'meta' / f'{frame:05d}_00000.json', json.dumps(
            dict(version=3, items={'0': dict(value_name='Geometry', type='GEOMETRY', data=dict(pointcloud=points))})).encode()


def _bake(obj, mod, what):
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
        return what(session_uid=obj.session_uid, modifier_name=mod.name, bake_id=mod.bakes[0].bake_id) == {'FINISHED'}


class Curled(cloth.Playback):
    """Our modifier with the frames of a take, behind one with an earlier bake until this one is whole: the last one has its way.
    Blender looks at a folder again only when it packs it."""

    def __init__(self, context, obj, boundary=0):
        super().__init__(context, obj)
        self.boundary = boundary

    def held(self):
        mod = modifier(self.obj)
        return cloth.end_of(mod.bakes[0].directory) if mod else -cloth.math.inf # one that was stopped says so there, see settle()

    def of_uid(self, uid):
        return uid and strands.modifier(self.obj, uid)

    def room(self):
        """Our modifier, put where it belongs."""
        obj, there = self.obj, modifier(self.obj)
        mod = obj.modifiers.new(NAME, 'NODES')
        mod.node_group, mod.show_group_selector = player(), False
        if there:
            at = obj.modifiers.find(there.name) + 1
        else:
            at = self.boundary
            blenders = stock(obj)
            # One that rests already, as ours was removed by hand, has its note: what it says now is not what the user had.
            if blenders and (blenders.show_viewport or blenders.show_render or obj.get('physika_rests', [0])[0] != blenders.persistent_uid):
                obj['physika_rests'] = [blenders.persistent_uid, int(blenders.show_viewport), int(blenders.show_render)]
                blenders.show_viewport = blenders.show_render = False
        obj.modifiers.move(len(obj.modifiers) - 1, at)
        self.theirs, self.ours = there and there.persistent_uid, mod.persistent_uid

    def show(self, take):
        if self.obj.name not in self.scene.objects:
            raise Refused('The hair was removed while it was baked.')
        if not self.of_uid(self.ours):
            self.room()
        mod, ops = self.of_uid(self.ours), bpy.ops.object
        b = mod.bakes[0]
        b.use_custom_path, b.directory = False, '' # or the take's files are deleted
        _bake(self.obj, mod, ops.geometry_node_bake_delete_single)
        b.bake_mode, b.bake_target, b.use_custom_path, b.directory = 'ANIMATION', 'DISK', True, str(take.place_of(0))
        b.use_custom_simulation_frame_range, b.frame_start, b.frame_end = True, take.first, take.last
        if not _bake(self.obj, mod, ops.geometry_node_bake_pack_single):
            raise Refused("Blender didn't take the frames.")
        mod.node_group = mod.node_group # or Blender doesn't look at the hair again in every frame, if nothing else in it moves
        self.shows, self.of = take.done, take

    def settle(self, take):
        if self.shows != take.done:
            self.show(take)
        mod, name = self.of_uid(self.ours), NAME
        if there := self.of_uid(self.theirs):
            name = there.name
            _bake(self.obj, there, bpy.ops.object.geometry_node_bake_delete_single)
            self.obj.modifiers.remove(there)
        mod.name = name
        b = mod.bakes[0]
        b.use_custom_path, b.directory = False, cloth.name_of(take)
        if self.obj.physika_strands.disk: # if the disk is full it stays in the file
            with bpy.context.temp_override(object=self.obj, active_object=self.obj):
                bpy.ops.object.geometry_node_bake_unpack_single(session_uid=self.obj.session_uid, modifier_name=mod.name, bake_id=b.bake_id, method='WRITE_LOCAL')
        self.theirs = self.ours = self.shows = None

    def know(self, *_):
        """The modifier is ours as it is, nobody else computes in it."""

    def leave(self):
        if mod := self.of_uid(self.ours):
            if self.theirs:
                _bake(self.obj, mod, bpy.ops.object.geometry_node_bake_delete_single)
                self.obj.modifiers.remove(mod)
            else:
                self.free()
        self.theirs = self.ours = self.shows = None

    def free(self):
        free(self.obj)


def free(obj):
    """Deletes our bake and gives Blender's own dynamics back as it was."""
    if mod := modifier(obj):
        _bake(obj, mod, bpy.ops.object.geometry_node_bake_delete_single)
        obj.modifiers.remove(mod)
    if 'physika_rests' in obj:
        uid, viewport, render = obj['physika_rests']
        if there := strands.modifier(obj, uid):
            there.show_viewport, there.show_render = bool(viewport), bool(render)
        del obj['physika_rests']


class CurvesJob(strands.Job):
    quiet = False # a node takes the frames by an operator

    def __init__(self, context, obj):
        super().__init__(context, obj, None)

    def player(self, context, obj, mod):
        return Curled(context, obj)

    def groom(self, context, obj, mod):
        reader = CurvesGroom(context, obj, None)
        self.playbacks[0].boundary = reader.boundary
        return reader

    def begin(self):
        return Curls(self.reader)
