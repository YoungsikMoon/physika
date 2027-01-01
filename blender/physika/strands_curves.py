# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's Curves hair, computed by Physika's hair library.

The groom is what the modifiers make of the drawn curves as long as each still has the points that it was drawn with: attached to the skin,
combed, curled. The rest of the modifiers, which grow children, clump and trim, work on the hair as it moves. Between the two stands a
modifier of ours, `Physika Hair`: a Bake node of Blender's with our places, that moves the points there. It plays, saves, packs and is
rendered without this add-on, and between two frames Blender goes from one to the other, so motion blur follows the hair.

Blender's own Hair Dynamics modifier, if present, rests until our bake is deleted. It can be pinned after the children."""
import hashlib
import json
import os
import shutil
import tempfile
from types import SimpleNamespace
from uuid import uuid4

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


def through(mod):
    """Last complete frame of a stopped take. Older packed bakes carry it in the directory."""
    b = mod.bakes[0]
    if b.use_custom_path:
        # Blender's // prefix is relative to the blend file. A Windows
        # path parser takes the cache folder for a network share.
        folder = bpy.path.basename(bpy.path.native_pathsep(b.directory).rstrip(os.sep))
        name, _, last = folder.rpartition('-through-')
        if name.startswith('physika-hair-') and last.isdecimal():
            return int(last)
    return cloth.end_of(b.directory)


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


def upstream(group):
    """Trace only geometry that feeds the modifier, through group sockets and muted nodes."""
    def output(tree, key=None):
        if tree:
            return next((s for n in tree.nodes if n.type == 'GROUP_OUTPUT' and n.is_active_output
                         for s in n.inputs if s.type == 'GEOMETRY' and (key is None or s.identifier == key)), None)

    seen, todo = set(), [((), output(group))]
    while todo:
        stack, socket = todo.pop()
        if not socket or (stack, socket) in seen:
            continue
        seen.add((stack, socket))
        for link in socket.links:
            if not link.is_valid or link.is_muted:
                continue
            node, source = link.from_node, link.from_socket
            if node.mute:
                todo.extend((stack, l.from_socket) for l in node.internal_links if l.to_socket == source)
                continue
            yield node
            if node.bl_idname == 'GeometryNodeSwitch' and not node.inputs['Switch'].is_linked and not node.id_data.animation_data:
                side = 'True' if node.inputs['Switch'].default_value else 'False'
                todo.append((stack, node.inputs[side]))
            elif node.type == 'GROUP':
                todo.append((stack + (node,), output(node.node_tree, source.identifier)))
            elif node.type == 'GROUP_INPUT' and stack:
                todo.extend((stack[:-1], s) for s in stack[-1].inputs if s.identifier == source.identifier)
            else:
                todo.extend((stack, s) for s in node.inputs if s.type == 'GEOMETRY' and s.enabled)


def attaches(group):
    return any(n.bl_idname == 'GeometryNodeDeformCurvesOnSurface' for n in upstream(group))


def sorts_guides(mod):
    # Sort weights can change after the first frame, even if the
    # viewport and render agree. Sort the moving guides with their widths.
    return mod.type == 'NODES' and any(n.bl_idname == 'GeometryNodeSortElements' and n.domain == 'CURVE'
                                     for n in upstream(mod.node_group))


def render_group(group, groups):
    """On the sampling copy, Is Viewport is false. Copy only the
    node trees that read it, including through a nested group."""
    if group in groups:
        return groups[group]
    nested = {n.name: render_group(n.node_tree, groups) for n in group.nodes if n.type == 'GROUP' and n.node_tree}
    viewport = [n.name for n in group.nodes if n.bl_idname == 'GeometryNodeIsViewport' and not n.mute]
    if not viewport and all(group.nodes[k].node_tree == v for k, v in nested.items()):
        groups[group] = group
        return group
    tree = groups[group] = group.copy()
    for name, child in nested.items():
        if tree.nodes[name].node_tree != child:
            tree.nodes[name].node_tree = child
    # This source has no inputs. Muting it sends false down all
    # its links, so switches take the render branch.
    for name in viewport:
        tree.nodes[name].mute = True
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


def label_guides(copy):
    """Give only the sampling copy an index on each curve and point."""
    copy.data = copy.data.copy()
    labels = {}
    for domain in 'CURVE', 'POINT':
        attr = copy.data.attributes.new(uuid4().hex, 'INT', domain)
        attr.data.foreach_set('value', np.arange(1, len(attr.data) + 1, dtype='i4'))
        labels[domain] = attr.name
    return labels


def fingerprint(e, labels, positions):
    """Verify the permutation and include styling that moves points without reordering them."""
    result = hashlib.sha256(positions)
    for domain, name in labels.items():
        attr = e.data.attributes.get(name)
        if not attr or attr.domain != domain or attr.data_type != 'INT':
            return None
        ids = np.empty(len(attr.data), 'i4')
        attr.data.foreach_get('value', ids)
        if not len(ids) or ids.min() < 1 or ids.max() > len(ids):
            return None
        seen = np.zeros(len(ids) + 1, bool)
        seen[ids] = True
        if not seen[1:].all():
            return None
        result.update(ids)
    return result.digest()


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

    def rests(self, obj, mod):
        if ours := modifier(obj) or stock(obj):
            super().rests(obj, ours)

    def draw(self):
        """The hair in front of our modifier, at the first frame, and the place for that modifier."""
        go_to(self.scene, self.first)
        self.skin = self.surface
        self.copy = copy = before_modifier(self.obj, len(self.obj.modifiers), self, self.copies)
        copy.hide_viewport = False
        original = copy.data
        try:
            self.sample_guides(copy)
        finally:
            if copy.data != original:
                marked = copy.data
                copy.data = original
                bpy.data.hair_curves.remove(marked)

    def sample_guides(self, copy):
        drawn, ours, there = shape(copy), modifier(self.obj), stock(self.obj)
        until = self.obj.modifiers.find((ours or there).name) if ours or there else len(self.obj.modifiers)
        mods, shown = list(copy.modifiers), [m.show_viewport for m in copy.modifiers]
        # Measure render children on the starting groom. A replacement
        # can begin partway through an earlier bake of this object.
        groups, changed, limit = {}, {}, until
        labels, orders = {}, {}
        for m in mods:
            m.show_viewport = False
        try:
            for i, m in enumerate(mods):
                if not m.show_render or i == until:
                    continue
                m.show_viewport = True
                if m.type == 'NODES' and m.node_group:
                    group = render_group(m.node_group, groups)
                    if group != m.node_group:
                        changed[m] = m.node_group
                        m.node_group = group
                if i < limit and (labels or m in changed):
                    # After a render switch, even an ordinary modifier can
                    # reorder the guides by a render-only attribute.
                    if not labels:
                        labels = label_guides(copy)
                    e = self.now(copy)
                    x, sizes = shape(e)
                    orders[i] = fingerprint(e, labels, x) if np.array_equal(sizes, drawn[1]) else None
                    del x, sizes
                    if orders[i] is None:
                        limit = i
            grown, everything = shape(self.now(copy))
        finally:
            for m in mods:
                m.show_viewport = False
            for m, group in changed.items():
                m.node_group = group
            for original, group in reversed(groups.items()):
                if group != original:
                    bpy.data.node_groups.remove(group)
        got, self.boundary = shape(self.now(copy)), 0
        if not len(got[1]):
            raise Refused(f'{self.obj.name} has no guide curves. For Quick Fur, turn on Apply Hair Guides.')
        repair, checked = False, 0
        for i, (m, on) in enumerate(zip(mods[:limit], shown)):
            # The same guides must reach the player in viewport and render.
            # A pinned modifier necessarily runs after our unpinned player.
            if m.use_pin_to_last or on != m.show_render:
                break
            m.show_viewport = on
            if on:
                e = self.now(copy)
                new = shape(e)
                if not np.array_equal(new[1], drawn[1]):
                    break
                if not repair and (sorts_guides(m) or (i in orders and orders[i] != fingerprint(e, labels, new[0]))):
                    if not ours:
                        break
                    repair = True
            else:
                new = got
            checked = i + 1
            if not repair:
                got, self.boundary = new, checked
        # Older players could follow a render-only reorder. Stage the
        # replacement ahead of it, but still refuse a changed topology.
        if ours and checked < until:
            changed = mods[checked].name
            raise Refused(f'{changed} cannot precede this bake. Move it behind {ours.name} or delete the bake first.')
        # The bake already carries skin deformation. Quick Fur in 4.5
        # leaves a surface modifier at the end even on an undeformed skin.
        if self.surface and any(self.surface.is_deform_modified(self.scene, mode) for mode in ('PREVIEW', 'RENDER')):
            for m in list(self.obj.modifiers)[self.boundary:]:
                if m != there and m.type == 'NODES' and (m.show_viewport or m.show_render) and attaches(m.node_group):
                    first = mods[self.boundary].name
                    where = f'before {first}' if m.name != first else 'ahead of the bake'
                    raise Refused(f'{m.name} would deform the hair a second time. Put it {where}, unpinned and enabled in both viewport and render.')
        self.stands = max(1., (len(everything) or len(got[1])) / len(got[1]))
        matrix = np.array(self.now(copy).matrix_world)
        self.combed(got[0], got[1], matrix)
        if self.fibre['air'] and len(got[1]) == 1 and self.stands > 1:
            self.measure_lock(grown @ matrix[:3, :3].T, everything)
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

    def meta(self, frame):
        return self.place_of(0) / 'meta' / f'{frame:05d}_00000.json'

    def files(self, frame, x, v, held):
        m = self.back[frame]
        x = ((x[self.of] / self.metres + self.place) @ m[:3, :3].T + m[:3, 3]).astype('<f4').tobytes()
        yield self.file(0, frame), x
        place = dict(name='position', domain='POINT', type='FLOAT_VECTOR', data=dict(name=self.file(0, frame).name, start=0, size=len(x)))
        points = dict(num_points=len(x) // 12, materials=[], attributes=[place])
        yield self.meta(frame), json.dumps(
            dict(version=3, items={'0': dict(value_name='Geometry', type='GEOMETRY', data=dict(pointcloud=points))})).encode()


def snapshot(take, through):
    """Copy only completed frames. Saving during a bake publishes a separate snapshot."""
    root = cloth.cache_folder()
    root.mkdir(exist_ok=True)
    files = [(p, p.stat().st_size) for frame in range(take.first, through + 1) for p in (take.file(0, frame), take.meta(frame))]
    if shutil.disk_usage(root).free < sum(size for _, size in files):
        raise OSError('Not enough free space')
    suffix = f'-through-{through}' if through < take.last else ''
    folder = cloth.Path(tempfile.mkdtemp(prefix='physika-hair-', suffix=suffix, dir=root))
    try:
        for part in ('meta', 'blobs'):
            (folder / part).mkdir()
        for source, size in files:
            dest = folder / source.parent.name / source.name
            with source.open('rb') as src, dest.open('xb') as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
            if dest.stat().st_size != size:
                raise OSError('Incomplete frame')
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder


def _bake(obj, mod, what, **options):
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
        return what(session_uid=obj.session_uid, modifier_name=mod.name, bake_id=mod.bakes[0].bake_id, **options) == {'FINISHED'}


class Curled(cloth.Playback):
    """Keep the earlier bake while staging the new one.
    Blender looks at a folder again only when it packs it."""

    def __init__(self, context, obj, boundary=0):
        super().__init__(context, obj)
        self.boundary = boundary

    def held(self):
        mod = modifier(self.obj)
        return through(mod) if mod else -cloth.math.inf

    def of_uid(self, uid):
        return uid and strands.modifier(self.obj, uid)

    def room(self):
        """Our modifier, put where it belongs."""
        if self.ours: # a preview was removed by hand
            self.leave()
        obj, there = self.obj, modifier(self.obj)
        previous = obj.modifiers.find(there.name) if there else -1
        earlier = self.boundary < previous
        at = self.boundary if earlier or not there else previous + 1
        mod = obj.modifiers.new(NAME, 'NODES')
        try:
            mod.node_group, mod.show_group_selector = player(), False
            obj.modifiers.move(obj.modifiers.find(mod.name), at)
            if obj.modifiers.find(mod.name) != at:
                raise Refused('Cannot position Physika Hair. Check which modifiers are pinned to the end.')
        except Exception:
            obj.modifiers.remove(mod)
            raise
        self.restore = None
        if earlier:
            # Otherwise the old player would overwrite the preview.
            self.restore = there.show_viewport, there.show_render
            there.show_viewport = there.show_render = False
        if not there:
            blenders = stock(obj)
            # One that rests already, as ours was removed by hand, has its note: what it says now is not what the user had.
            if blenders and (blenders.show_viewport or blenders.show_render or obj.get('physika_rests', [0])[0] != blenders.persistent_uid):
                obj['physika_rests'] = [blenders.persistent_uid, int(blenders.show_viewport), int(blenders.show_render)]
                blenders.show_viewport = blenders.show_render = False
        self.theirs, self.ours = there and there.persistent_uid, mod.persistent_uid

    def show(self, take):
        if self.obj.name not in self.scene.objects:
            raise Refused('The hair was removed while it was baked.')
        if not self.of_uid(self.ours):
            self.room()
        mod, ops = self.of_uid(self.ours), bpy.ops.object
        b = mod.bakes[0]
        if self.shows is not None:
            # Release the packed preview. Blender also deletes the files at
            # this path, so point it inside the take, away from all frames.
            b.use_custom_path, b.directory = True, str(take.folder / 'preview')
            _bake(self.obj, mod, ops.geometry_node_bake_delete_single)
        b.bake_mode, b.bake_target, b.use_custom_path, b.directory = 'ANIMATION', 'DISK', True, str(take.place_of(0))
        b.use_custom_simulation_frame_range, b.frame_start, b.frame_end = True, take.first, take.last
        through = take.done
        try:
            if not _bake(self.obj, mod, ops.geometry_node_bake_pack_single) or b.bake_target != 'PACKED':
                raise Refused("Blender didn't take the frames.")
        except Exception:
            self.leave()
            raise
        mod.node_group = mod.node_group # or Blender doesn't look at the hair again in every frame, if nothing else in it moves
        self.shows, self.of = through, take

    def settle(self, take):
        if self.shows != take.done or not self.of_uid(self.ours): # or the preview was removed by hand
            self.show(take)
        mod, name = self.of_uid(self.ours), NAME
        if there := self.of_uid(self.theirs):
            name = there.name
            self.obj.modifiers.remove(there)
        mod.name = name
        b = mod.bakes[0]
        b.use_custom_path, b.directory = False, cloth.name_of(take)
        if self.obj.physika_strands.disk and bpy.data.filepath:
            folder = None
            try:
                folder = snapshot(take, self.shows)
                b.use_custom_path, b.directory = True, bpy.path.relpath(str(folder))
                if not _bake(self.obj, mod, bpy.ops.object.geometry_node_bake_unpack_single, method='USE_ORIGINAL'):
                    raise OSError("Blender couldn't use the cache")
            except (OSError, RuntimeError) as error:
                if b.bake_target != 'PACKED':
                    raise
                if folder:
                    shutil.rmtree(folder, ignore_errors=True)
                b.use_custom_path, b.directory = False, cloth.name_of(take)
                cloth.told(f'Disk Cache failed ({error}). The bake is packed. Save the blend file to keep it.')
        self.theirs = self.ours = self.shows = None

    def know(self, *_):
        """The modifier is ours as it is, nobody else computes in it."""

    def leave(self):
        if self.theirs and self.restore and (old := self.of_uid(self.theirs)):
            old.show_viewport, old.show_render = self.restore
        if mod := self.of_uid(self.ours):
            if self.theirs:
                self.obj.modifiers.remove(mod)
            else:
                self.free()
        self.theirs = self.ours = self.shows = None

    def free(self):
        free(self.obj)


def free(obj):
    """Detach the bake. Disk frames may still belong to a library or an undo step."""
    if not obj.is_editable:
        raise Refused('Delete the bake in the file the groom belongs to.')
    if mod := modifier(obj):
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
