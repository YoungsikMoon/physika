# SPDX-License-Identifier: MIT OR Apache-2.0
"""Give a rectangular quad lattice a fixed, balanced triangulation.

Cut to alternate points along each side. Face winding, point and edge
numbers and all per-corner data are unchanged when indexed by face and point.
"""
import numpy as np


def distances(start, ends, offset):
    """Topological distance on the sides of the quads, a ring at a time."""
    d = np.full(len(offset) - 1, -1, dtype=np.int32)
    ring = np.array([start])
    depth = 0
    while len(ring):
        d[ring] = depth
        count = offset[ring + 1] - offset[ring]
        before = count.cumsum() - count
        neighbours = ends[np.repeat(offset[ring] - before, count) + np.arange(count.sum())]
        ring = np.unique(neighbours[d[neighbours] < 0])
        depth += 1
    return d


def lattice(points, faces):
    """Find integer warp and weft coordinates without relying on face order."""
    n = len(points)
    if not len(faces):
        return
    degree = np.bincount(faces.ravel(), minlength=n)
    corners = np.flatnonzero(degree == 1)
    if len(corners) != 4 or not np.isin(degree, (1, 2, 4)).all():
        return
    a, b = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    directed = np.stack((np.r_[a, b], np.r_[b, a]), axis=1)
    edges = np.unique(directed, axis=0)
    offset = np.r_[0, np.bincount(edges[:, 0], minlength=n).cumsum()]
    # Adjacent corners define an axis. Use geometry only to break symmetry.
    order = corners[np.lexsort(points[corners].T[::-1])]
    d = distances(order[0], edges[:, 1], offset)
    if d.min() < 0:
        return
    other = order[1:][np.argmin(d[order[1:]])]
    e = distances(other, edges[:, 1], offset)
    u = (d - e + d[other]) // 2
    v = d - u
    w, h = int(u.max()) + 1, int(v.max()) + 1
    if w * h != n or (w - 1) * (h - 1) != len(faces) or min(u.min(), v.min()) < 0:
        return
    if np.unique(u * h + v).size != n:
        return
    i, j = edges.T
    if not (np.abs(u[i] - u[j]) + np.abs(v[i] - v[j]) == 1).all():
        return
    return u, v


def alternating(points, faces):
    # A loose edge or point outside the cloth has no surface to cut.
    used, compact = np.unique(faces.ravel(), return_inverse=True)
    f = compact.reshape(faces.shape)
    uv = lattice(points[used], f)
    if uv is None:
        return
    # In a shaped rest mesh the artist's diagonals already define a curved
    # surface. Recut only flat patterns, where the two surfaces coincide.
    x = points[used].astype(float)
    u, v = uv
    a, b, d = x[[np.argmin(u + v), np.argmax(u - v), np.argmax(v - u)]]
    normal = np.cross(b - a, d - a)
    scale = np.linalg.norm(normal)
    if scale == 0 or np.abs((x - a) @ normal).max() > 8 * np.finfo('f4').eps * scale * np.abs(x).max():
        return
    first = f[:, 0]
    return (u[first] + v[first]) % 2 == 0


# Each turned corner remembers the vertex before it, plus one. Negate
# the original first vertex to remember where the face started. Zero
# means unchanged. An edit must leave all four corners intact to undo.
ORDER = '.physika_quad_start'
NUMBER = '.physika_quad_vertex'
KINDS = {'INT': ('value', 1, 'i4'), 'INT8': ('value', 1, 'i4'), 'FLOAT': ('value', 1, 'f4'),
         'BOOLEAN': ('value', 1, '?'), 'FLOAT2': ('vector', 2, 'f4'), 'FLOAT_VECTOR': ('vector', 3, 'f4'),
         'BYTE_COLOR': ('color_srgb', 4, 'f4'), 'FLOAT_COLOR': ('color', 4, 'f4')}


def array(source, key, width=1, dtype='i4'):
    data = np.empty(len(source) * width, dtype)
    source.foreach_get(key, data)
    return data


def marked(a):
    return a is not None and a.data_type == 'INT' and a.domain in {'FACE', 'CORNER'}


def marks(faces):
    values = faces + 1
    values[:, 0] *= -1
    return values


def unmark(mesh):
    marker = mesh.attributes[ORDER]
    numbered = marker.domain == 'CORNER'
    mesh.attributes.remove(marker)
    if numbered:
        numbers = mesh.attributes.get(NUMBER)
        if numbers is not None and numbers.domain == 'POINT' and numbers.data_type == 'INT':
            mesh.attributes.remove(numbers)


def rotate(mesh, back=False):
    """Cyclically permute complete loop records, preserving point and edge order."""
    marker = mesh.attributes.get(ORDER)
    if (marker is not None) != back:
        return False
    if mesh.is_editmode or not mesh.is_editable or mesh.has_custom_normals:
        return False
    sizes = array(mesh.polygons, 'loop_total')
    vertices = array(mesh.loops, 'vertex_index')
    if back:
        if not marked(marker):
            return False
        quads = sizes == 4
        loops = array(mesh.polygons, 'loop_start')[quads, None] + np.arange(4)
        original = np.roll(vertices[loops], 1, axis=1)
        old = array(marker.data, 'value')
        if marker.domain == 'FACE': # Earlier bakes recorded only the first vertex.
            targets = loops[old[quads] == original[:, 0] + 1]
        else:
            # Deleting a single vertex can renumber the rest of the mesh.
            # Compare the corner records with the numbers at bake time.
            numbers = mesh.attributes.get(NUMBER)
            if numbers is not None: # The first corner records used the indices directly.
                if numbers.domain != 'POINT' or numbers.data_type != 'INT':
                    return False
                original = array(numbers.data, 'value')[original] - 1
            targets = loops[((original >= 0) & (old[loops] == marks(original))).all(axis=1)]
        if not len(targets):
            unmark(mesh)
            return True
    else:
        if NUMBER in mesh.attributes or not len(sizes) or (sizes != 4).any():
            return False
        faces = vertices.reshape(-1, 4)
        x = array(mesh.vertices, 'co', 3, 'f4').reshape(-1, 3)
        change = alternating(x, faces)
        if change is None or not change.any():
            return False
        # Don't turn a concave or degenerate face onto its outside diagonal.
        a, b, c, d = x[faces[change]].astype(float).transpose(1, 0, 2)
        n = np.cross(c - b, d - b)
        m = np.cross(d - b, a - b)
        if ((n * m).sum(1) <= 0).any():
            return False
        targets = np.arange(vertices.size).reshape(-1, 4)[change]
    order = np.arange(vertices.size)
    order[targets] = np.roll(targets, 1 if back else -1, axis=1)
    data = []
    for layer in mesh.attributes:
        if layer.domain == 'CORNER' and layer.name != ORDER:
            if layer.data_type not in KINDS:
                return False
            key, width, kind = KINDS[layer.data_type]
            data.append((layer.name, key, array(layer.data, key, width, kind).reshape(-1, width)))
    if not {'.corner_vert', '.corner_edge'} <= {name for name, _, _ in data}:
        return False
    # Creating an attribute invalidates references to existing layers.
    done = []
    try:
        if not back:
            marker = mesh.attributes.new(ORDER, 'INT', 'CORNER')
            values = np.zeros_like(faces)
            values[change] = marks(faces[change])
            marker.data.foreach_set('value', values.ravel())
            numbers = mesh.attributes.new(NUMBER, 'INT', 'POINT')
            numbers.data.foreach_set('value', np.arange(1, len(mesh.vertices) + 1, dtype='i4'))
        for name, key, values in data:
            done.append((name, key, values))
            mesh.attributes[name].data.foreach_set(key, values[order].ravel())
        mesh.update()
        mesh.calc_loop_triangles()
        if back:
            unmark(mesh)
    except BaseException:
        for name, key, values in reversed(done):
            mesh.attributes[name].data.foreach_set(key, values.ravel())
        if not back and marker is not None:
            unmark(mesh)
        mesh.update()
        raise
    return True


def rotated(obj):
    if obj.type != 'MESH':
        return False
    return marked(obj.data.attributes.get(ORDER))


def balanced(obj):
    """A sheet already cut in turns weighs the same as one we just turned."""
    if rotated(obj):
        return True
    mesh = obj.data
    if not len(mesh.polygons) or len(mesh.loops) != 4 * len(mesh.polygons) or (array(mesh.polygons, 'loop_total') != 4).any():
        return False
    faces = array(mesh.loops, 'vertex_index').reshape(-1, 4)
    change = alternating(array(mesh.vertices, 'co', 3, 'f4').reshape(-1, 3), faces)
    return change is not None and not change.any()


def cached(obj):
    return any(c.is_baked for m in obj.modifiers if m.type in {'CLOTH', 'SOFT_BODY'}
               for c in (m.point_cache, *m.point_cache.point_caches))


def attached(obj):
    # Displacement grids and particle attachments aren't exposed as
    # corner attributes. Never move the loops out from under them.
    return obj.particle_systems or any(m.type == 'MULTIRES' for m in obj.modifiers)


def save_edits():
    """Only Object Mode exposes a writable array of loop records."""
    import bpy
    if bpy.context.mode != 'EDIT_MESH':
        return
    meshes = {o.data for o in bpy.context.objects_in_mode_unique_data if rotated(o)}
    if meshes:
        meshes.difference_update(o.data for o in bpy.data.objects if o.type == 'MESH' and o.data in meshes and cached(o))
    if meshes and bpy.ops.object.mode_set.poll():
        bpy.ops.object.mode_set(mode='OBJECT')
        try:
            restore(meshes)
        finally:
            bpy.ops.object.mode_set(mode='EDIT')


def restore(meshes, held=()):
    """Only a live reader or a bake on this exact mesh still needs its cut."""
    import bpy
    pending = {m for m in meshes if m not in held and m.is_editable and not m.override_library
               and not m.is_editmode and marked(m.attributes.get(ORDER))}
    if not pending:
        return pending
    fixed = set()
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.data in pending:
            if cached(obj):
                pending.discard(obj.data)
            elif attached(obj):
                fixed.add(obj.data)
    for mesh in pending:
        # If new corner data can't be moved, leave the user's edits in
        # place. Don't retry a stale rotation on every subsequent save.
        if mesh in fixed or not rotate(mesh, back=True):
            unmark(mesh)
            fixed.add(mesh)
    return pending - fixed


def change(obj, users=()):
    """Only Go On can restore a previous turn shared with a later linked copy."""
    if obj.type != 'MESH' or not obj.is_editable or obj.override_library or cached(obj) or attached(obj):
        return False
    count = obj.data.users - int(obj.data.use_fake_user)
    if count > 1:
        linked = [o for o in users if o != obj and o.type == 'MESH' and o.data == obj.data]
        if len(linked) != count - 1 or any(not o.is_editable or o.override_library or cached(o) or attached(o) for o in linked):
            return False
    # We inspect the base mesh before the first frame is evaluated.
    # Its flatness says nothing about the surface that keys or earlier
    # modifiers feed to the solver, even when they keep all the loops.
    if obj.data.shape_keys:
        return False
    for m in obj.modifiers:
        if m.type in {'CLOTH', 'SOFT_BODY'}:
            break
        if m.show_viewport or m.show_render:
            return False
    else:
        return False
    return rotate(obj.data)
