# SPDX-License-Identifier: GPL-3.0-or-later
"""Runoff in receiver coordinates, sampled back onto the live modifier stack."""
import math
import shutil

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import export, liquid_playback as playback
from .dynamics import frame_position, go_to
from .records import PARENT
from .wet_material import NAME, coat


def _read(items, field, width, dtype='f'):
    data = np.empty((len(items), width), dtype)
    items.foreach_get(field, data.ravel())
    return data


def _points(mesh):
    return _read(mesh.vertices, 'co', 3)


def _world(obj, points):
    m = np.array(obj.matrix_world)
    return points @ m[:3, :3].T + m[:3, 3]


def _water(obj):
    mesh = obj.data
    if playback.TICK in mesh:
        playback.ensure(mesh)
    points = _points(mesh)

    def field(name):
        attr = mesh.attributes.get(name)
        if attr:
            return _read(attr.data, 'value', 1).ravel()
        return np.zeros(len(points), 'f')

    phase = field('liquid.phase')
    radius = field('liquid.radius')
    bulk = (phase == 0) & (radius == 0) & (field('liquid.cap') == 0)
    # New bakes carry the drawn spheres alongside their original parcels.
    if 'liquid.size' in mesh.attributes:
        size = field('liquid.size')
        if 'liquid.mist' in mesh.attributes:
            from .liquid import _ids
            from .liquid_surface import drop_batches, mist_share

            # Singletons already carry their size. For split parcels only
            # the undrawn volume makes contact at the original centre.
            mist = _read(mesh.attributes['liquid.mist'].data, 'value', 1, '?').ravel()
            split = mist & (phase == 1) & (size == 0)
            if split.any() and {'liquid.id0', 'liquid.id32'} <= set(mesh.attributes.keys()):
                parents = np.flatnonzero(split)
                for rows, draw in drop_batches(_ids(mesh, split), radius[split], field('liquid.count')[split]):
                    size[parents[rows]] = mist_share(draw)[1]
        radius = size
    spray = (phase == 1) & (radius > 0)
    return _world(obj, points[bulk]), _world(obj, points[spray]), radius[spray]


class Film:
    """One mobile layer. Absorbed moisture stays at the material point."""
    def __init__(self, mesh):
        self.edges = _read(mesh.edges, 'vertices', 2, 'i')
        self.local = None
        self.positions = None
        self.depth = np.zeros(len(mesh.vertices), 'f')
        self.damp = self.depth.copy()
        self.deform(mesh)

    def deform(self, mesh):
        if (len(mesh.vertices) != len(self.depth) or
                not np.array_equal(self.edges, _read(mesh.edges, 'vertices', 2, 'i'))):
            raise ValueError("Wetness needs the same mesh topology throughout the bake")
        # Unchanged positions and face corners give the same tessellation
        # on rigid bodies. A shape key can change a quad's diagonal.
        local = _points(mesh)
        corners = _read(mesh.loops, 'vertex_index', 1, 'i').ravel()
        if np.array_equal(local, self.local) and np.array_equal(corners, self.corners):
            return
        self.local, self.corners = local, corners
        self.normals = _read(mesh.vertices, 'normal', 3)
        self.positions = None
        self.triangle_loops = _read(mesh.loop_triangles, 'loops', 3, 'i')
        self.triangles = self.corners[self.triangle_loops]
        self.faces = _read(mesh.loop_triangles, 'polygon_index', 1, 'i').ravel()
        starts = _read(mesh.polygons, 'loop_start', 1, 'i').ravel()
        self.offsets = np.append(starts, np.int32(len(corners)))
        self.sizes = np.diff(self.offsets)

    def inherit(self, parent, transform, reach):
        """Impact meshes share the root's local basis with scale applied."""
        points = parent.local @ transform.T
        normals = parent.normals @ np.linalg.inv(transform)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.e-12)
        tree = KDTree(len(points))
        for i, point in enumerate(points):
            tree.insert(point, i)
        tree.balance()
        idx = np.fromiter((tree.find(p)[1] for p in self.local), np.intp, count=len(self.local))
        outside = (np.linalg.norm(self.local - points[idx], axis=1) <= reach)
        outside &= np.einsum('ij,ij->i', self.normals, normals[idx]) > .8
        self.depth[outside] = parent.depth[idx[outside]]
        self.damp[outside] = parent.damp[idx[outside]]

    def _hit(self, xyz, matrix, water, reach, radii=None):
        hits = np.zeros(len(xyz), 'f')
        if not len(water):
            return hits
        pad = reach if radii is None else float(radii.max())
        origin = matrix[:3, 3]
        lo, hi = origin + xyz.min(0) - pad, origin + xyz.max(0) + pad
        mask = np.ones(len(water), bool)
        for k in range(3):
            mask &= (water[:, k] >= lo[k]) & (water[:, k] <= hi[k])
        if not mask.any():
            return hits

        # Strip the orthogonal part of the transform (including reflection).
        # Distances retain scale and shear in scene units. A rigid turn can
        # reuse the same index despite roundoff in Blender's float matrices.
        u, _, vh = np.linalg.svd(matrix[:3, :3])
        axes = u @ vh
        positions = xyz @ axes
        points = (water[mask] - origin) @ axes
        if radii is not None:
            self._spray(hits, positions, np.column_stack((points, radii[mask])), reach)
            return hits
        if self.positions is None or not np.allclose(
                self.positions, positions, rtol=0, atol=min(1.e-6, reach*1.e-4)):
            self.surface = BVHTree.FromPolygons(positions.tolist(), self.triangles.tolist(),
                                                all_triangles=True)
            self.positions = positions
        # Group nearby samples so consecutive queries reuse the same BVH
        # nodes. Quantization affects only order, never contact positions.
        order = np.lexsort(np.floor(points.T * (4/reach)))
        points = points[order]
        # Bound the temporary contact and corner arrays on large takes.
        for i in range(0, len(points), 8192):
            self._deposit(hits, points[i:i+8192], reach)
        return hits

    def _spray(self, hits, positions, drops, reach):
        """Intersect all facing triangles with the actual drop spheres."""
        import ctypes
        from .physika_vsim import _native

        array = np.ctypeslib.ndpointer
        real = array(dtype=np.float64, ndim=2, flags='C_CONTIGUOUS')
        indices = array(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS')
        triangles = array(dtype=np.int32, ndim=2, flags='C_CONTIGUOUS')
        film = array(dtype=np.float32, ndim=1, flags='C_CONTIGUOUS')
        spray = _native()['physika_liquid_wet_spray']
        spray.argtypes = (real, triangles, ctypes.c_size_t, indices, indices, indices,
                          real, ctypes.c_size_t, ctypes.c_double, film)
        spray.restype = ctypes.c_bool
        if not spray(np.ascontiguousarray(positions, dtype='d'), self.triangle_loops,
                     len(self.triangles), self.faces, self.offsets, self.corners,
                     np.ascontiguousarray(drops, dtype='d'), len(drops), reach, hits):
            raise MemoryError("Could not compute spray contact")

    def _deposit(self, hits, points, reach):
        # Find the nearest facing contact, then just the faces incident
        # there. Searching a full reach on a fine mesh can return thousands
        # of triangles for one sample.
        nearest = self.surface.find_nearest
        nearby = self.surface.find_nearest_range
        contacts, triangles, weights = [], [], []
        for point in points.tolist():
            point = Vector(point)
            closest, normal, tri, distance = nearest(point, reach)
            if tri is None:
                continue
            if normal.dot(point - closest) < -1.e-6:
                # A closer back face can't hide an exposed rim.
                front = (hit for hit in nearby(point, reach)
                         if hit[1].dot(point - hit[0]) >= -1.e-6)
                contact = min(front, key=lambda hit: hit[3], default=None)
                if contact is None:
                    continue
                closest, normal, tri, distance = contact
            weight = min(1., 2 - 2*(distance/reach)**2)
            contacts.append(closest[:])
            triangles.append(tri)
            weights.append(weight)
            for corner, side, other, _ in nearby(closest, 1.e-6):
                if other == tri or self.faces[other] == self.faces[tri]:
                    continue
                if side.dot(point - corner) >= -1.e-6:
                    contacts.append(corner[:])
                    triangles.append(other)
                    weights.append(weight)
        if not contacts:
            return
        contacts = np.asarray(contacts)
        weights = np.asarray(weights)
        faces = self.faces[triangles]
        sizes = self.sizes[faces]
        # Group by corner count to vectorize ordinary quads without
        # padding them all to the size of the largest n-gon.
        for size in np.unique(sizes):
            group = np.flatnonzero(sizes == size)
            batch = max(1, 65536 // size)
            for start in range(0, len(group), batch):
                idx = group[start:start+batch]
                loops = self.offsets[faces[idx], None] + np.arange(size)
                self._spread(hits, self.corners[loops], contacts[idx], weights[idx])

    def _spread(self, hits, vertices, contacts, weights):
        # Find the closest polygon corner independently of internal diagonals.
        xyz = self.positions[vertices]
        delta = xyz - contacts[:, None]
        d2 = np.einsum('ijk,ijk->ij', delta, delta)
        row = np.arange(len(vertices))
        anchor = d2.argmin(axis=1)
        # The two incident edges set the footprint. On a rectangular grid
        # this is one cell diagonal, including the opposite corner.
        adjacent = (anchor[:, None] + [-1, 1]) % vertices.shape[1]
        edges = xyz[row[:, None], adjacent] - xyz[row, anchor][:, None]
        span2 = np.einsum('ijk,ijk->i', edges, edges)
        close = d2 <= span2[:, None]*1.000001
        close[row, anchor] = True
        np.maximum.at(hits, vertices, weights[:, None]*close)

    def stain(self, matrix):
        """Short capillary spread in the substrate, confined to connected faces."""
        a, b = self.edges.T
        delta = (self.local[a] - self.local[b]) @ np.asarray(matrix)[:3, :3].T
        distance2 = np.einsum('ij,ij->i', delta, delta)
        aligned = np.einsum('ij,ij->i', self.normals[a], self.normals[b])
        weight = np.exp(-distance2 / (2*.006**2)) * np.maximum(0., aligned)**4
        n = len(self.damp)
        total = 1 + np.bincount(a, weight, n) + np.bincount(b, weight, n)
        # Filter the measured saturation, never feed it back into the next
        # frame. This keeps the porous edge independent of playback rate.
        wet = self.damp
        for _ in range(4):
            wet = (wet + np.bincount(a, weight*wet[b], n) +
                   np.bincount(b, weight*wet[a], n)) / total
        return wet.astype('f')

    def step(self, matrix, sources, gravity, dt, reach):
        m = np.asarray(matrix)
        xyz = self.local @ m[:3, :3].T
        film = self.depth
        # Drain along connected edges only. Recompute downhill after a turn.
        if film.any():
            potential = xyz @ gravity
            a, b = self.edges.T
            slope = potential[b] - potential[a]
            high = np.where(slope > 0, a, b)
            low = np.where(slope > 0, b, a)
            length = np.linalg.norm(xyz[b] - xyz[a], axis=1)
            rate = .12 * np.abs(slope) / np.maximum(length, .001)**2 / 9.81
            # Split the available film among exits. Thin residue pins sooner.
            total = np.bincount(high, rate, minlength=len(film))
            steps = max(1, math.ceil(dt * min(240, total.max(initial=0))))
            share = rate / np.maximum(1.e-12, total[high])
            for _ in range(steps):
                out = film * np.minimum(1, total * dt / steps * np.minimum(film, 1))
                film -= out
                film += np.bincount(low, out[high] * share, minlength=len(film))
            film *= math.exp(-dt/.38)
        contact = np.zeros_like(film)
        for bulk, drops, radii in sources:
            np.maximum(contact, self._hit(xyz, m, bulk, reach), out=contact)
            np.maximum(film, self._hit(xyz, m, drops, reach, radii), out=film)
        np.maximum(film, contact, out=film)
        self.damp *= math.exp(-dt/8.)
        np.maximum(self.damp, np.minimum(1, film*2), out=self.damp)
        return np.column_stack((self.stain(matrix), np.minimum(1, film), contact, np.ones_like(film)))


_MAX_QUADS = 200000


def _resolution(mesh, scale, reach):
    a, b = _read(mesh.edges, 'vertices', 2, 'i').T
    points = _points(mesh)
    size = np.linalg.norm((points[a] - points[b]) * scale, axis=1).max(initial=0)
    level = max(0, math.ceil(math.log2(max(1., size / reach))))
    # Limit added subdivision. Count all existing geometry in preflight.
    while level and len(mesh.loops)*4**(level-1) > _MAX_QUADS:
        level -= 1
    v, e, f, loops = len(points), len(a), len(mesh.polygons), len(mesh.loops)
    for _ in range(level):
        v, e, f, loops = v+e+f, 2*e+loops, loops, 4*loops
    return level, v


def _geometry(level):
    """Subdivide only the modifier output, leaving the collision mesh intact."""
    tree = bpy.data.node_groups.new('Wet surface', 'GeometryNodeTree')
    tree[NAME] = True
    for side in ('INPUT', 'OUTPUT'):
        tree.interface.new_socket(name='Geometry', in_out=side, socket_type='NodeSocketGeometry')
    start = tree.nodes.new('NodeGroupInput')
    start.location = (-1480, 540)
    sub = tree.nodes.new('GeometryNodeSubdivideMesh')
    sub.location = (0, 300)
    # One pass turns each face corner into a quad. Each further pass
    # quadruples that count. The live input can be denser in a render.
    size = tree.nodes.new('GeometryNodeAttributeDomainSize')
    size.name = 'Input size'
    size.location = (-1260, 440)
    tree.links.new(start.outputs[0], size.inputs['Geometry'])
    previous = size.outputs['Face Corner Count']
    for i, (op, value) in enumerate((('MAXIMUM', 1), ('DIVIDE', 4*_MAX_QUADS),
                                     ('LOGARITHM', 4), ('FLOOR', 0), ('MINIMUM', level),
                                     ('MAXIMUM', 0))):
        math_node = tree.nodes.new('ShaderNodeMath')
        math_node.location = (-1080 + 175*i, 490)
        math_node.operation = op
        reverse = int(op == 'DIVIDE')
        math_node.inputs[1-reverse].default_value = value
        tree.links.new(previous, math_node.inputs[reverse])
        previous = math_node.outputs[0]
    tree.links.new(previous, sub.inputs['Level'])
    tree.links.new(start.outputs[0], sub.inputs[0])
    end = tree.nodes.new('NodeGroupOutput')
    end.location = (840, 300)
    tree.links.new(sub.outputs[0], end.inputs[0])
    return tree


def _modifier(obj):
    return next((m for m in obj.modifiers if m.type == 'NODES' and m.node_group
                 and m.node_group.get(NAME)), None)


def _detail(body):
    # Physika's detailed cuts live on an unlinked object. Sample there, before
    # Fracture surface removes closed faces and their indices change on opening.
    if body.get(PARENT):
        for surface in (body, *body.children):
            for mod in surface.modifiers:
                if mod.type != 'NODES' or not mod.node_group:
                    continue
                socket = mod.node_group.interface.items_tree.get('Surface')
                if socket and getattr(socket, 'socket_type', None) == 'NodeSocketObject':
                    key = socket.identifier
                    if hasattr(mod, 'properties'):
                        return getattr(mod.properties.inputs, key).value or body
                    return mod[key] or body
    return body


def _receivers(scene, objects):
    """Resolve pre-cut pieces and impact lineages in parent-first order."""
    selected = set(objects)
    pieces = [o for o in scene.objects if o.get(PARENT) in selected]
    selected.difference_update(o[PARENT] for o in pieces)
    selected.update(pieces)
    children = {}
    for o in scene.objects:
        parent = o.get('physika_parent')
        if parent and 'physika_birth' in o:
            children.setdefault(parent, []).append(o)
    roots = set()
    for o in selected:
        seen = set()
        while o.get('physika_parent') in children:
            if o in seen:
                raise ValueError("Invalid fracture ancestry")
            seen.add(o)
            o = o['physika_parent']
        if o.type == 'MESH' and not o.get('physika_liquid'):
            roots.add(o)
    bodies = list(roots)
    for parent in bodies:
        bodies.extend(children.get(parent, ()))
    retired = {o: min(c['physika_birth'] for c in group) for o, group in children.items()}
    return bodies, retired


def _assignments(tree, slots=()):
    """Source and receiver materials stay paired by ID, even after renames."""
    if tree:
        for node in tree.nodes:
            if node.bl_idname == 'GeometryNodeReplaceMaterial':
                yield node.inputs['Old'].default_value, node.inputs['New'].default_value
            elif node.bl_idname == 'GeometryNodeSetMaterial' and node.inputs['Material'].default_value:
                original = node.get('source') or None
                # Existing Set Material nodes can identify the slot by their
                # selection link alone. A single slot has no selector.
                if 'source' not in node and slots:
                    links = node.inputs['Selection'].links
                    index = links[0].from_node.inputs.get('B') if links else None
                    slot = index.default_value if index else 0
                    if 0 <= slot < len(slots) and slots[slot][1]:
                        original = slots[slot][0]
                yield original, node.inputs['Material'].default_value


def _play(tree, cache, target, slots, old, scale, reach, input_size):
    """Transfer one field to the live stack, including render-only subdivision."""
    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = (x, y)
        return n

    link = tree.links.new
    output = next(n for n in tree.nodes if n.type == 'GROUP_OUTPUT')
    live = output.inputs[0].links[0].from_socket
    source = node('GeometryNodeObjectInfo', -840, 30)
    source.name = 'Runoff'
    source.inputs['Object'].default_value = cache
    points = source.outputs['Geometry']
    # Deformation preserves point identity, including at shutter subframes.
    # Interpolate spatially only when a render modifier resamples the mesh.
    # Compare *before* the subdivision cap. A finer render input can
    # yield the same final point count with an entirely different order.
    changed = node('FunctionNodeBooleanMath', -370, -200)
    changed.operation = 'OR'
    size = tree.nodes['Input size']
    for i, name in enumerate(('Point Count', 'Face Corner Count')):
        count = node('FunctionNodeCompare', -610, -240-i*220)
        count.data_type = 'INT'
        count.operation = 'NOT_EQUAL'
        link(size.outputs[name], count.inputs['A'])
        count.inputs['B'].default_value = input_size[i]
        link(count.outputs[0], changed.inputs[i])
    # The connectivity is fixed for the take. Refit it to the current
    # samples only on a resampled render. Measure distance to faces, so
    # gaps between sparse points on the same panel stay covered.
    index = node('GeometryNodeInputIndex', -820, -310)

    def field(socket, y):
        sample = node('GeometryNodeSampleIndex', -570, y)
        sample.data_type = 'FLOAT_VECTOR'
        sample.clamp = False
        link(points, sample.inputs['Geometry'])
        link(index.outputs[0], sample.inputs['Index'])
        link(socket, sample.inputs['Value'])
        return sample.outputs['Value']

    def scaled(socket, x, y):
        world = node('ShaderNodeVectorMath', x, y)
        world.operation = 'MULTIPLY'
        world.inputs[1].default_value = scale
        link(socket, world.inputs[0])
        return world.outputs[0]

    color = node('GeometryNodeInputNamedAttribute', -820, 250)
    color.data_type = 'FLOAT_VECTOR'
    color.inputs['Name'].default_value = NAME
    values = field(color.outputs[0], 250)
    position = node('GeometryNodeInputPosition', -820, -650).outputs[0]
    reference = node('GeometryNodeObjectInfo', -340, -510)
    reference.inputs['Object'].default_value = cache['physika_wet_surface']
    surface = node('GeometryNodeSetPosition', -100, -450)
    link(reference.outputs['Geometry'], surface.inputs['Geometry'])
    link(scaled(field(position, -760), -340, -820), surface.inputs['Position'])
    # Nearest Surface evaluates its field on face corners. Resolve the
    # point indices before interpolation on this triangulated mesh.
    painted = node('GeometryNodeFieldOnDomain', 110, -140)
    painted.data_type = 'FLOAT_VECTOR'
    painted.domain = 'POINT'
    link(values, painted.inputs['Value'])
    query = scaled(position, -100, -750)
    near = node('GeometryNodeProximity', 120, -420)
    near.target_element = 'FACES'
    sample = node('GeometryNodeSampleNearestSurface', 335, -80)
    sample.data_type = 'FLOAT_VECTOR'
    link(surface.outputs[0], near.inputs['Geometry'])
    link(surface.outputs[0], sample.inputs['Mesh'])
    link(query, near.inputs['Sample Position'])
    link(query, sample.inputs['Sample Position'])
    link(painted.outputs[0], sample.inputs['Value'])
    within = node('ShaderNodeMath', 350, -400)
    within.operation = 'LESS_THAN'
    link(near.outputs['Distance'], within.inputs[0])
    within.inputs[1].default_value = reach
    match = node('GeometryNodeSwitch', 565, -150)
    match.input_type = 'VECTOR'
    link(within.outputs[0], match.inputs['Switch'])
    link(sample.outputs['Value'], match.inputs['True'])
    result = node('GeometryNodeSwitch', 820, 120)
    result.input_type = 'VECTOR'
    link(changed.outputs[0], result.inputs['Switch'])
    link(values, result.inputs['False'])
    link(match.outputs[0], result.inputs['True'])
    store = node('GeometryNodeStoreNamedAttribute', 1040, 300)
    store.data_type = 'FLOAT_COLOR'
    store.inputs['Name'].default_value = NAME
    link(result.outputs[0], store.inputs['Value'])
    link(live, store.inputs[0])
    geometry = store.outputs[0]
    # Replace slots on evaluated geometry only. The original data and object
    # assignments (including empty slots) never need to be reconstructed.
    previous = dict(_assignments(old, slots))
    copies = {}
    x = 1050
    for i, (original, override) in enumerate(slots):
        if not original and not override:
            # Give a bare mesh a null slot without assigning over any faces
            # that received a material in the render stack.
            x += 230
            blank = node('GeometryNodeSetMaterial', x, 300)
            blank.inputs['Selection'].default_value = False
            link(geometry, blank.inputs[0])
            geometry = blank.outputs[0]
        x += 230
        if not override:
            assign = node('GeometryNodeReplaceMaterial', x, 300)
            assign.inputs['Old'].default_value = original
            socket = assign.inputs['New']
        else:
            # An OBJECT slot overrides the corresponding mesh material.
            # Route those faces to a fresh index on the evaluated mesh.
            assign = node('GeometryNodeSetMaterial', x, 300)
            socket = assign.inputs['Material']
            # Record an empty source too. Filling a previously blank slot
            # must start from the newly assigned material on rebake.
            assign['source'] = original or ''
            index = node('GeometryNodeInputMaterialIndex', x, -260)
            equal = node('FunctionNodeCompare', x, 40)
            equal.data_type = 'INT'
            equal.operation = 'EQUAL'
            link(index.outputs[0], equal.inputs['A'])
            equal.inputs['B'].default_value = i
            link(equal.outputs[0], assign.inputs['Selection'])
        link(geometry, assign.inputs[0])
        geometry = assign.outputs[0]
        if copies.get(original):
            socket.default_value = copies[original]
            continue
        edited = previous.get(original)
        if edited and old.users == 1:
            # Reuse the exact datablock, including custom nodes, links and animation.
            material = edited
        else:
            source = edited or original
            material = source.copy() if source else bpy.data.materials.new(target.name + ' surface')
            material.use_fake_user = False
            material[NAME] = True
        socket.default_value = material
        if not edited:
            if not original:
                material.use_nodes = True
            coat(material)
        copies[original] = material
    output.location.x = x + 230
    link(geometry, output.inputs[0])


def _release(tree, cache=None):
    if tree.users:
        return
    materials = {material for _, material in _assignments(tree)}
    cache = _cache(tree) or cache
    bpy.data.node_groups.remove(tree)
    for material in materials:
        if material and not material.users and material.get(NAME):
            groups = {n.node_tree for n in material.node_tree.nodes if n.type == 'GROUP'
                      and n.node_tree and n.node_tree.get(NAME)} if material.node_tree else set()
            bpy.data.materials.remove(material)
            for group in groups:
                if not group.users:
                    bpy.data.node_groups.remove(group)
    if cache and not cache.users and cache.get(NAME):
        data = cache.data
        surface = cache.get('physika_wet_surface')
        bpy.data.objects.remove(cache)
        if surface and not surface.users and surface.get(NAME):
            topology = surface.data
            bpy.data.objects.remove(surface)
            if not topology.users:
                bpy.data.meshes.remove(topology)
        if not data.users:
            text = data.get(playback.INDEX)
            bpy.data.meshes.remove(data)
            if text and not text.users:
                bpy.data.texts.remove(text)


def _cache(tree):
    for node in tree.nodes:
        if node.bl_idname == 'GeometryNodeObjectInfo':
            obj = node.inputs['Object'].default_value
            if obj and obj.get(NAME) and playback.RUNOFF in obj.data:
                return obj


def caches(objects, *, render=False):
    hidden = {}
    for body in objects:
        if body.type != 'MESH' or body.get('physika_liquid'):
            continue
        target = _detail(body)
        mod = _modifier(target)
        if not mod:
            continue
        cache = _cache(mod.node_group)
        if not cache:
            continue
        if render:
            if not mod.show_render and not export.animated(
                    target, lambda path: path == mod.path_from_id('show_render')):
                continue
            if (target == body and body.hide_render and
                    not export.animated(body, lambda path: path == 'hide_render')):
                hidden[body] = cache.data
                continue
        yield cache.data

    # A hidden receiver can still feed Object Info or a modifier input.
    # Inspect references once at render preflight. Collection membership
    # (including a scene's root collection) and parenting alone do not
    # consume the wet geometry.
    if hidden:
        for body, users in bpy.data.user_map(subset=set(hidden)).items():
            for user in users:
                if isinstance(user, (bpy.types.Scene, bpy.types.Collection)):
                    continue
                if (isinstance(user, bpy.types.Object) and user.parent == body and
                        user.user_of_id(body) == 1):
                    continue
                yield hidden[body]
                break


def seek(mesh, scene):
    # Cache keys count frame_set calls, even on remapped timelines.
    tick = math.floor(scene.frame_current + scene.frame_subframe + .5)
    if mesh.get(playback.TICK) != tick:
        mesh.clear_geometry()
        mesh[playback.TICK] = tick
    first, last = mesh[playback.RUNOFF]
    return first <= tick <= last


def selected(scene, objects):
    if not any(g.type == 'GEOMETRY' and g.get(NAME) for g in bpy.data.node_groups):
        return set()
    bodies, _ = _receivers(scene, objects)
    return {o.name for o in bodies if _modifier(_detail(o))}


def clear(scene, names=None):
    """Remove only the selected receivers, or all when the last water goes."""
    gone = []
    if not any(g.type == 'GEOMETRY' and g.get(NAME) for g in bpy.data.node_groups):
        return gone
    for body in scene.objects:
        if names is not None and body.name not in names:
            continue
        if body.type != 'MESH' or not body.is_editable or len(body.users_scene) > 1:
            continue
        target = _detail(body)
        mod = _modifier(target)
        if mod and (body == target or target.users == 1):
            tree = mod.node_group
            target.modifiers.remove(mod)
            _release(tree)
            gone.append(dict(kind="wetness", name=body.name, object=body.name))
    playback.refresh()
    return gone


def _clock(water):
    takes = [o.get('physika_liquid_clock') for o in water
             if o.get('physika_first') or 'physika_liquid_clock' in o]
    if not takes or not all(takes):
        raise ValueError("Bake liquid again to record its tick durations")
    first = takes[0]['first']
    steps = np.array(takes[0]['steps'], dtype=float)
    if any(c['first'] != first or not np.array_equal(steps, c['steps']) for c in takes):
        raise ValueError("Bake the liquid domains together so they share a clock")
    if not np.isfinite(steps).all() or (steps < 0).any():
        raise ValueError("Invalid liquid tick durations")
    elapsed = np.r_[0., steps.cumsum()]

    def seconds(frame):
        t = max(0., frame-first)
        if not t:
            return 0.
        if not len(steps):
            raise ValueError("Bake at least two liquid frames to extend drying")
        i = min(int(t), len(steps)-1)
        return elapsed[i] + (t-i)*steps[i]

    return seconds


class Receiver:
    def __init__(self, scene, body, reach):
        self.body = body
        self.target = target = _detail(body)
        if not scene.is_editable or any(
                o.library or o.override_library or not o.is_editable or o.mode != 'OBJECT'
                for o in (body, target)):
            raise ValueError(f"Make {body.name} local and editable in Object Mode first")
        if len(body.users_scene) != 1 or scene.objects.get(body.name) != body:
            raise ValueError(f"Make {body.name} independent of other scenes before baking")
        if target != body and (target.users != 1 or target.users_scene or
                               any(len(o.users_scene) > 1 for o in body.children)):
            raise ValueError(f"The fracture surface of {body.name} is shared. Make it independent first")
        self.old = _modifier(target)
        if self.old and target.modifiers[-1] != self.old:
            raise ValueError(f"Move Wetness to the end of the modifier stack on {target.name}")
        if self.old:
            visible = self.old.show_viewport
            self.old.show_viewport = False
        try:
            graph = bpy.context.evaluated_depsgraph_get()
            evaluated = target.evaluated_get(graph) if body == target else target
            if (body == target and target.visible_get() and
                    evaluated.evaluated_geometry().instances_pointcloud()):
                raise ValueError(f"Realize instances on {body.name} before baking wetness")
            mesh = evaluated.data
            if not len(mesh.polygons):
                raise ValueError(f"Choose a mesh with faces for {body.name}")
            scale = np.linalg.norm(np.array(body.matrix_world)[:3, :3], axis=0)
            self.input_size = len(mesh.vertices), len(mesh.loops)
            self.level, self.count = _resolution(mesh, scale, reach)
            self.scale, self.reach = scale, reach
        finally:
            if self.old:
                self.old.show_viewport = visible
        self.tree = self.sample = self.cache = self.folder = None

    def prepare(self, scene, first, last):
        self.tree = _geometry(self.level)
        self.sample = sample = self.target.copy()
        if self.old:
            sample.modifiers.remove(_modifier(sample))
        sample.modifiers.new('Wetness', 'NODES').node_group = self.tree
        sample.hide_render = True
        sample.hide_viewport = False
        scene.collection.objects.link(sample)
        evaluated = sample.evaluated_get(bpy.context.evaluated_depsgraph_get())
        if evaluated.evaluated_geometry().instances_pointcloud():
            raise ValueError(f"Realize instances on {self.body.name} before baking wetness")
        self.film = Film(evaluated.data)
        self.slots = [(slot.material.original if slot.material else None, slot.link == 'OBJECT')
                      for slot in evaluated.material_slots] or [(None, False)]
        self.folder = playback.directory(None)
        data = bpy.data.meshes.new('Wet samples')
        self.cache = bpy.data.objects.new('Runoff', data)
        self.cache[NAME] = True
        topology = bpy.data.meshes.new('Wet connectivity')
        surface = bpy.data.objects.new('Wet connectivity', topology)
        self.cache['physika_wet_surface'] = surface
        surface[NAME] = True
        playback.geometry(topology, self.film.local, self.film.triangles)
        data[playback.RUNOFF] = [first, last]
        data[playback.INDEX] = playback.index(self.folder)

    def write(self, frame, values):
        mesh = self.cache.data
        mesh.vertices.add(len(values))
        mesh.vertices.foreach_set('co', self.film.local.ravel())
        attr = mesh.attributes.new(NAME, 'FLOAT_VECTOR', 'POINT')
        attr.data.foreach_set('vector', values[:, :3].ravel())
        playback.store(mesh, self.folder, frame)

    def finish(self, scene):
        bpy.data.objects.remove(self.sample, do_unlink=True)
        self.sample = None
        if seek(self.cache.data, scene):
            playback.ensure(self.cache.data)
        _play(self.tree, self.cache, self.target, self.slots,
              self.old.node_group if self.old else None, self.scale, self.reach, self.input_size)

    def discard(self):
        if self.sample:
            bpy.data.objects.remove(self.sample, do_unlink=True)
        if self.tree:
            _release(self.tree, self.cache)
        if self.folder:
            shutil.rmtree(self.folder, ignore_errors=True)


def _swap(receivers):
    changed = []
    try:
        for r in receivers:
            mod = r.old or r.target.modifiers.new('Wetness', 'NODES')
            changed.append((r.target, mod, mod.node_group))
            mod.node_group = r.tree
        playback.refresh()
    except BaseException:
        for target, mod, old in reversed(changed):
            if old:
                mod.node_group = old
            else:
                target.modifiers.remove(mod)
        raise
    return {old for _, _, old in changed if old}


class Bake:
    completed = 0
    going_on = None
    timer = None

    def __init__(self, objects, reach=.005):
        self.scene = scene = bpy.context.scene
        self.first, self.last = scene.frame_start, scene.frame_end
        if not np.isfinite(reach) or reach <= 0:
            raise ValueError("Contact distance must be positive and finite")
        self.reach = reach
        self.water = [o for o in scene.objects if o.type == 'MESH' and o.get('physika_liquid')]
        if not self.water:
            raise ValueError("Bake liquid first")
        self.seconds = _clock(self.water)
        objects = list(objects)
        if any(o.instance_type == 'COLLECTION' for o in objects):
            raise ValueError("Make collection instances real before baking wetness")
        bodies, self.retired = _receivers(scene, objects)
        if not bodies:
            raise ValueError("Select a mesh in Object Mode")
        self.receivers = {o: Receiver(scene, o, reach) for o in bodies}
        counts = [r.count for r in self.receivers.values()]
        frames = self.last - self.first + 1
        # XYZ and three fields on disk. Film, connectivity and evaluated geometry
        # scale with all receivers. Edge transport scratch is reused per body.
        self.report = dict(disk_bytes=frames*(24*sum(counts)+4096*len(counts)),
                           working_bytes=384*sum(counts)+480*max(counts),
                           seconds=frames*(sum(counts)*.000002 + len(counts)*.002))
        export.check_memory(self.report['working_bytes'])
        export.check_disk(playback.parent_directory(None)/'frame', self.report['disk_bytes'], 0)

    def estimate(self):
        r = self.report
        return (f"About {export.mib(r['working_bytes'])} MiB working memory, "
                f"{export.mib(r['disk_bytes'])} MiB on disk and {math.ceil(r['seconds'])} s")

    def run(self):
        scene = self.scene
        previous = frame_position(scene)
        committed = False
        try:
            go_to(scene, self.first)
            for obj, r in self.receivers.items():
                r.prepare(scene, max(self.first, obj.get('physika_birth', self.first)),
                          min(self.last, self.retired.get(obj, self.last+1)-1))
                yield
            before = self.seconds(scene.frame_current_final)
            for frame in range(self.first, self.last+1):
                go_to(scene, frame)
                now = self.seconds(scene.frame_current_final)
                sources = [_water(o) for o in self.water if not o.hide_render]
                gravity = np.array(scene.gravity) if scene.use_gravity else np.zeros(3)
                graph = bpy.context.evaluated_depsgraph_get()
                for obj, r in self.receivers.items():
                    first, last = r.cache.data[playback.RUNOFF]
                    if first <= frame <= last:
                        r.film.deform(r.sample.evaluated_get(graph).data)
                        if frame == obj.get('physika_birth'):
                            parent = obj['physika_parent']
                            matrix = parent.matrix_world
                            transform = matrix.to_quaternion().to_matrix().inverted() @ matrix.to_3x3()
                            r.film.inherit(self.receivers[parent].film, np.array(transform), self.reach)
                        values = r.film.step(obj.matrix_world, sources, gravity, now-before, self.reach)
                        r.write(frame, values)
                        yield
                self.completed += 1
                before = now
            go_to(scene, *previous)
            for r in self.receivers.values():
                r.finish(scene)
                yield
            old = _swap(self.receivers.values())
            committed = True
            for tree in old:
                _release(tree)
        finally:
            if not committed:
                for r in self.receivers.values():
                    r.discard()
                go_to(scene, *previous)
                playback.refresh()


def bake(objects, reach=.005):
    """Bake selected surfaces using the recorded clock of the liquid take."""
    job = Bake(objects, reach)
    print(job.estimate(), flush=True)
    for _ in job.run():
        pass
    return job.report
