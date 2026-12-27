# SPDX-License-Identifier: GPL-3.0-or-later
"""Where Blender's cloth has its internal springs."""
from math import sin

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


def internal_springs(mesh, settings):
    """Pairs of points that Blender's Internal Springs join: each point with the one opposite.

    Cast in modifier space, with Blender's own draws, so that the pairs are the same."""
    coords = [v.co for v in mesh.vertices]
    triangles = [tuple(t.vertices) for t in mesh.loop_triangles]
    tree = BVHTree.FromPolygons(coords, triangles, all_triangles=True)
    incident = [[] for _ in coords]
    for index, tri in enumerate(triangles):
        for i in tri:
            incident[i].append(index)

    def tied_faces(tri, origin, direction):
        # Project along the ray onto the two axes transverse to its largest
        # component. The ray is (0, 0) in this projection. Every binary32
        # coordinate is a multiple of 2^-149, so integer determinants give
        # exact edge/vertex ties without a depth- or mesh-dependent epsilon.
        def grid(v):
            return tuple(int(float(x) * 2.0**149) for x in v)

        # BVHTree.ray_cast renormalizes in float32. Vector.normalized()
        # accumulates in double and can change which projected edges tie.
        ray = np.asarray(direction, dtype=np.float32)
        x, y, z = ray
        d = grid(ray * (np.float32(1) / np.sqrt(x*x + y*y + z*z)))
        axis = max(range(3), key=lambda k: abs(d[k]))
        u, w = (axis + 1) % 3, (axis + 2) % 3
        o = grid(origin)
        projected = []
        for i in tri:
            p = grid(coords[i])
            depth = p[axis] - o[axis]
            x = (p[u] - o[u]) * d[axis] - depth * d[u]
            y = (p[w] - o[w]) * d[axis] - depth * d[w]
            if x == y == 0:
                return incident[i]
            projected.append((x, y))
        for k, (x, y) in enumerate(projected):
            a, b = projected[k - 1]
            if x*b == y*a and x*a + y*b < 0:
                i, j = tri[k], tri[k - 1]
                if len(incident[i]) > len(incident[j]):
                    i, j = j, i
                return (t for t in incident[i] if j in triangles[t])
        return ()

    spread = sin(settings.internal_spring_max_diversion)
    limit = settings.internal_spring_max_length or np.finfo(np.float32).max
    # Blender's seed_random(0) after the three seed scrambles, then lrand48.
    state = 0x05A8553D330E

    def sample():
        nonlocal state
        state = (state * 0x5DEECE66D + 11) & ((1 << 48) - 1)
        return .5 - (state >> 17) / 2**31

    pairs = set()
    for v in mesh.vertices:
        jitter = Vector((sample(), sample(), sample())).normalized()
        direction = (jitter * spread - v.normal).normalized()
        if not direction.length_squared:
            continue
        # Leave the source face by a single representable step on the
        # dominant axis. Translating the whole BVH can merge distant layers.
        start = coords[v.index]
        axis = max(range(3), key=lambda k: abs(direction[k]))
        x = np.float32(start[axis])
        toward = np.float32(np.inf if direction[axis] > 0 else -np.inf)
        step = (float(np.nextafter(x, toward)) - x.item()) / direction[axis]
        # Near zero keep the offset normal in float32, including its
        # products with the triangle edges in the ray test.
        origin = start + direction * max(step, 2**-100)
        hit, normal, face, _ = tree.ray_cast(origin, direction, limit)
        # The authored cap starts at the vertex, not the displaced ray.
        if hit is None or (hit - start).length > limit:
            continue
        # At a shared edge/vertex use loop triangle order, independent of BVH traversal.
        for index in tied_faces(triangles[face], origin, direction):
            if index >= face:
                break
            a, b, c = (coords[i] for i in triangles[index])
            candidate = (b - a).cross(c - a)
            if candidate.dot(direction) != 0:
                normal, face = candidate, index
                break
        tri = triangles[face]
        if v.index in tri or (settings.internal_spring_normal_check and normal.dot(direction) < 0):
            continue
        # Blender's target loop compares the same hit distance for all
        # corners, so the first corner wins even on an off-centre hit.
        pairs.add(tuple(sorted((v.index, tri[0]))))

    return sorted(pairs)
