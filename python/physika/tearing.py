# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tear triangle fans by authored welds or independent, stress-driven fronts."""
from collections import defaultdict

import numpy as np


def _groups(fan, joins, cut):
    neighbors = defaultdict(list)
    for i, j, edge in joins:
        if edge not in cut:
            neighbors[i].append(j)
            neighbors[j].append(i)
    unseen = set(fan)
    components = []
    while unseen:
        queue = [min(unseen)]
        group = []
        while queue:
            i = queue.pop()
            if i in unseen:
                unseen.remove(i)
                group.append(i)
                queue.extend(neighbors[i])
        components.append(group)
    return components


def split(vertices, triangles, edges):
    """Return source point per solver point, expanded faces and weld tributary widths."""
    p, f, cuts = np.asarray(vertices, float), np.asarray(triangles), np.asarray(edges)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or
            any(a.ndim != 2 or a.shape[1] != width or a.dtype.kind not in "iu" or
                not len(a) or a.min() < 0 or a.max() >= len(p) for a, width in ((f, 3), (cuts, 2)))):
        raise ValueError("Use finite XYZ points, triangle triples and in-range tear edge pairs")
    cuts = [tuple(sorted(map(int, edge))) for edge in cuts]
    if len(set(cuts)) != len(cuts):
        raise ValueError("List each tear edge once")
    sides = defaultdict(list)
    fans = defaultdict(list)
    for face, tri in enumerate(f.tolist()):
        for i, a in enumerate(tri):
            b = tri[(i+1) % 3]
            if a == b:
                raise ValueError("Remove collapsed triangles")
            fans[a].append(face)
            sides[min(a, b), max(a, b)].append((face, a))
    width = defaultdict(float)
    for edge in cuts:
        if len(sides[edge]) != 2:
            raise ValueError("Select interior mesh edges with two incident faces")
        a, b = edge
        half = float(np.linalg.norm(p[a]-p[b])) / 2
        if not 0 < half < np.inf:
            raise ValueError("Remove zero-length tear edges")
        width[a] += half
        width[b] += half
    joins = defaultdict(list)
    for edge, pair in sides.items():
        if len(pair) == 1:
            continue
        if len(pair) != 2 or pair[0][1] == pair[1][1]:
            raise ValueError("Use a consistently oriented manifold surface")
        for a in edge:
            if a in width:
                joins[a].append((pair[0][0], pair[1][0], edge))
    original = list(range(len(p)))
    result = f.astype(np.int64)
    welds = []
    cut = set(cuts)
    for a in sorted(width):
        components = _groups(fans[a], joins[a], cut)
        if len(components) > 2:
            raise ValueError("Use nonbranching tear paths on a manifold mesh")
        if len(components) == 2:
            second = len(original)
            original.append(a)
            for i in components[1]:
                result[i, f[i] == a] = second
            welds.append((a, second, width[a]))
    split_points = {a for a, _, _ in welds}
    if any(a not in split_points and b not in split_points for a, b in cuts):
        raise ValueError("Extend the tear path to split at least one fan on each edge")
    return np.array(original), result, welds


def cloth(scene, name, vertices, triangles, edges, *, strength=None, strain=None,
          gauge=0, seam_stiffness=None, pins=(), **material):
    """Strength is N/m of seam. Strain needs a gauge in m and seam_stiffness in N/m."""
    from .constraints import number

    if strength is None and strain is None:
        raise ValueError("Provide a measured line strength or break strain")
    if strength is not None:
        strength = number(strength, "strength", True)
    if seam_stiffness is not None:
        seam_stiffness = number(seam_stiffness, "seam_stiffness", True)
    if strain is not None:
        if seam_stiffness is None:
            raise ValueError("Supply seam_stiffness in N/m for strain, or use strength for a hard weld")
        strain = number(strain, "strain", True)
        gauge = number(gauge, "gauge", True)
    source, faces, welds = split(vertices, triangles, edges)
    pins = list(pins)
    if any(type(i) is bool or not isinstance(i, (int, np.integer)) or not 0 <= i < len(vertices) for i in pins):
        raise ValueError("Use pin IDs from the original mesh")
    if set(pins).intersection(a for a, _, _ in welds):
        raise ValueError("Place pins off the opening seam")
    if np.size(material.get("seams", ())) or material.get("pressure"):
        raise ValueError("Remove sewing and pressure from the tearable surface")
    for key in ("stretch_scale", "bend_scale", "shrink"):
        if key in material and np.ndim(material[key]):
            material[key] = np.asarray(material[key])[source]
    if strength is not None:
        for _, _, width in welds:
            number(strength*width, "weld force", True)
    mesh = scene.mesh(name, np.asarray(vertices)[source], faces)
    row = scene.cloth(mesh, pins=pins, **material)
    rows = []
    for a, b, width in welds:
        force = None if strength is None else strength*width
        link = scene.constraint("weld", (mesh, a), (mesh, b), break_force=force,
                                break_strain=strain, gauge=gauge, stiffness=seam_stiffness)
        rows.append([a, b, link])
    scene._cloth[row["name"]]["tear_welds"] = rows
    return mesh


def surface(points, faces, welds, causes):
    """Compact unbroken pairs in original ID order. No dependence on seek order."""
    index = np.arange(len(points))
    for a, b, row in welds:
        if not causes[row]:
            index[b] = a
    keep = index == np.arange(len(points))
    return points[keep], (keep.cumsum()-1)[index[faces]]


def _cage_law(stiffness, density, damping=0, plastic=0):
    from .constraints import number

    law = dict(stiffness=number(stiffness, "stiffness", True), density=number(density, "density", True),
               damping=number(damping, "damping"), plastic=number(plastic, "plastic"))
    if plastic > 1:
        raise ValueError("Use plastic in [0,1]")
    return law


def soft_body(scene, name, vertices, triangles, edges, *, stiffness, density,
              damping=0, plastic=0, pins=(), pin_targets=None, strength=None, strain=None, gauge=0, seam_stiffness=None):
    """Triangular spring cage. Use N/m per edge, kg/m² and N s/m."""
    law = _cage_law(stiffness, density, damping, plastic)
    mesh = cloth(scene, name, vertices, triangles, edges, pins=pins, strength=strength,
                 strain=strain, gauge=gauge, seam_stiffness=seam_stiffness,
                 **({} if pin_targets is None else dict(pin_targets=pin_targets)))
    scene._cloth[scene.records[-1]["name"]]["spring_cage"] = law
    return mesh


def lip_shares(faces, area, welds):
    """Share each original edge law among its copies by incident area."""
    original = {b: a for a,b,_ in welds}
    split_ids = original.keys() | set(original.values())
    groups = defaultdict(dict)
    for (a, b, c), size in zip(faces, area):
        for i, j in ((a, b), (b, c), (c, a)):
            if i not in split_ids and j not in split_ids:
                continue
            key = tuple(sorted((original.get(i, i), original.get(j, j))))
            pair = tuple(sorted((i, j)))
            group = groups[key]
            group[pair] = group.get(pair, 0.) + size
    return {pair: size/sum(group.values()) for group in groups.values() if len(group) > 1
            for pair, size in group.items()}


def cage_springs(points, faces, row):
    """Mass by rest area. Each original spring is shared among its split copies."""
    law = row["spring_cage"]
    a, b, c = points[faces].transpose(1, 0, 2)
    area = .5*np.linalg.norm(np.cross(b-a, c-a), axis=1)
    mass = np.bincount(faces.ravel(), np.repeat(area * law["density"]/3, 3), minlength=len(points))
    if not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("Give every split point positive area and finite density")
    edges = np.unique(np.sort(np.vstack([faces[:, [i, (i+1) % 3]] for i in range(3)]), axis=1), axis=0)
    shares = lip_shares(faces, area, row["tear_welds"])
    share = np.array([shares.get(tuple(edge), 1.) for edge in edges])
    length = np.linalg.norm(points[edges[:,0]] - points[edges[:,1]], axis=1)
    return mass, edges, length, law["stiffness"] * share, law["damping"] * share


def write_cage(stream, mesh, row, frames, fps, origin=0):
    """Build structural springs only on the expanded surface, never across a cut."""
    law = row["spring_cage"]
    from .scene import rotate
    if np.any(mesh.velocity) or np.any(mesh.angular_velocity):
        raise ValueError("Use a stationary initial spring cage")
    points = rotate(mesh.orient, mesh.vertices) + mesh.position - origin
    faces = mesh.faces
    mass, edges, lengths, stiffness, damping = cage_springs(points, faces, row)
    frequency = np.sqrt(2 * law["stiffness"] * np.bincount(edges.ravel()) / mass)
    steps = max(1, int(np.ceil(4 * frequency.max()/fps)))
    if steps > 512:
        raise ValueError("Reduce spring stiffness or increase cage mass")
    print("B4", 1, len(points), len(faces), len(edges), frames, fps, steps, 512, law["plastic"], file=stream)
    print(len(points), 1e-6, 0, 0, 0, file=stream)
    pins = set(row["pins"])
    for i, p in enumerate(points):
        print(*p, mass[i], int(i in pins), 0, 0, file=stream)
    np.savetxt(stream, faces, fmt="%d")
    for (i, j), rest, k, loss in zip(edges, lengths, stiffness, damping):
        print(i, j, rest, k, k, loss, file=stream)


def write_samples(path, samples, origin=(0, 0, 0)):
    from pathlib import Path
    from zipfile import ZipFile, ZIP_DEFLATED
    with Path(path).open("xb") as dest:
        try:
            with ZipFile(dest, "w", compression=ZIP_DEFLATED) as cache:
                def save(key, data):
                    with cache.open(key+".npy", "w", force_zip64=True) as stream:
                        np.save(stream, data, allow_pickle=False)

                count = 0
                for tick, (points, faces) in enumerate(samples):
                    save(f"p{tick}", points)
                    save(f"f{tick}", faces)
                    count += 1
                save("frames", count)
                save("origin", origin)
            dest.flush()
        except BaseException:
            dest.close()
            Path(path).unlink(missing_ok=True)
            raise


def _front(rest, triangles, faces, points, previous, tip, fan, sides, blocked, modulus, width):
    """Area-weight the right stretch metric in the material tip plane."""
    a, b, c = rest[triangles[fan]].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a).sum(axis=0)
    forward = rest[tip]-rest[previous]
    transverse = np.cross(normal, forward)
    if not np.linalg.norm(transverse):
        raise ValueError("Use a nondegenerate crack tip fan")
    transverse /= np.linalg.norm(transverse)
    forward = np.cross(transverse, normal)
    forward /= np.linalg.norm(forward)
    basis = np.stack((forward, transverse), axis=1)
    bind = np.stack((b-a, c-a), axis=1) @ basis
    area = np.linalg.det(bind)
    if np.any(area <= 0):
        raise ValueError("Refine the folded or degenerate material fan at the crack tip")
    a, b, c = points[faces[fan]].astype(float).transpose(1, 0, 2)
    gradient = np.linalg.solve(bind, np.stack((b-a, c-a), axis=1))
    metric = np.average(gradient @ gradient.transpose(0, 2, 1), weights=area, axis=0)
    # Isotropic membrane with zero Poisson ratio. The most tensile
    # principal stress is normal to the local mode-I crack.
    values, axes = np.linalg.eigh(metric)
    # Two tensile principal modes can feed two independent new surfaces.
    # Never spend the same mode on both daughters.
    choices = []
    for j in sorted(set(triangles[fan].flat).difference(blocked)):
        if len(sides[tuple(sorted((tip, j)))]) != 2:
            continue
        delta = rest[j] - rest[tip]
        axis = delta @ basis
        axis /= np.linalg.norm(axis)
        if axis[0] >= -1e-10:
            choices.append((int(j), axis, np.linalg.norm(delta)))
    if values[1]-values[0] <= 1e-10:
        axes = np.eye(2)
    for mode in (1, 0):
        strain = max(0., np.sqrt(values[mode])-1)
        if not strain or not choices:
            break
        tangent = axes[:, 1-mode]
        if tangent[0] < 0:
            tangent = -tangent
        score, _, j, length = max((float(axis @ tangent), float(axis[0]), -j, length)
                                  for j, axis, length in choices)
        if score > 1e-10:
            yield -j, length, .5 * modulus * width * strain**2 * score**2
            choices = [c for c in choices if c[0] != -j]


def _crack_origin(rest, targets):
    # Keep one frame across all splits, even after the tip disconnects
    # the first material component. The solver publishes binary32 points.
    # Remove large translations before handing it the bind mesh or grips.
    span = np.ptp(rest, axis=0).max()
    cell = np.exp2(np.ceil(np.log2(span)))
    origin = np.rint((.5*rest.min(axis=0)+.5*rest.max(axis=0))/cell)*cell
    # A patch near zero can share a sheet with a distant patch.
    # Compare actual rounding error, including exactly representable grips.
    for points in (rest, targets):
        if points is not None:
            xyz = points.reshape(-1, 3)
            shifted = (xyz-origin).astype(np.float32).astype(float)+origin
            origin[np.any(abs(shifted-xyz) > abs(xyz.astype(np.float32)-xyz), axis=0)] = 0
    return origin


def propagate(path, vertices, triangles, notch, *, frames, fps, modulus, width, toughness,
              rayleigh, pins=(), pin_targets=None, gravity=(0, 0, -9.81), cage=None, colliders=(), **material):
    """Bake one boundary notch or a list of disjoint notches to a Blender NPZ.

    modulus is membrane stiffness (N/m), width the unloading band (m),
    toughness work per crack length (J/m), rayleigh the wave speed (m/s).
    Return the ordered advance events. See docs/tearing.md for assumptions.
    """
    import subprocess
    from contextlib import closing
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from . import fabric
    from .constraints import number
    from .scene import Scene, executable

    modulus, width, toughness, rayleigh, fps = (
        number(v, k, True) for k, v in (("modulus", modulus), ("width", width),
                                       ("toughness", toughness), ("rayleigh", rayleigh), ("fps", fps)))
    if type(frames) is not int or frames < 2 or not 1 <= fps <= 1e6:
        raise ValueError("Use at least two frames and a supported frame rate")
    if any(k in material for k in ("shrink", "seams", "pressure", "crease_yield",
                                   "fields", "pin_springs", "stretch_scale", "bend_scale")):
        raise ValueError("Use an elastic homogeneous surface with hard pins")
    colliders = list(colliders)
    if any(not obj.static for obj in colliders) or (colliders and cage is not None):
        raise ValueError("Use static colliders with cloth only")
    if cage is not None and (material or set(cage)-{"density", "stiffness", "damping"}):
        raise ValueError("Use only density, stiffness and damping for a spring cage")
    rest, tri = np.asarray(vertices, float), np.asarray(triangles)
    notch, pins = list(notch), list(pins)
    if not notch:
        raise ValueError("Supply at least one boundary notch")
    cracks = [notch] if np.ndim(notch[0]) == 0 else [list(c) for c in notch]
    if any(len(c) < 2 for c in cracks):
        raise ValueError("Supply a boundary notch with at least two vertices")
    crack = [v for c in cracks for v in c]
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or
           not 0 <= i < len(rest) for i in pins+crack):
        raise ValueError("Use original vertex IDs for pins and the notch")
    cuts = [(a, b) for c in cracks for a, b in zip(c, c[1:])]
    source, faces, welds = split(rest, tri, cuts)
    targets = None if pin_targets is None else np.asarray(pin_targets, float)
    if targets is not None and targets.shape != (frames, len(pins), 3):
        raise ValueError("Supply pin targets for every frame")
    origin = _crack_origin(rest, targets)
    rest = rest-origin
    sides, fans, joins = defaultdict(list), defaultdict(list), defaultdict(list)
    for t, face in enumerate(tri.tolist()):
        for a, b in zip(face, face[1:]+face[:1]):
            fans[a].append(t)
            sides[min(a, b), max(a, b)].append(t)
    boundary = set()
    for edge, pair in sides.items():
        if len(pair) == 1:
            boundary.update(edge)
        else:
            for a in edge:
                joins[a].append((*pair, edge))
    if any(len(_groups(fan, joins[v], ())) != 1 for v, fan in fans.items()):
        raise ValueError("Use a manifold sheet with a connected fan at every vertex")
    if (len(set(crack)) != len(crack) or set(crack).intersection(pins) or
            any(c[0] not in boundary or boundary.intersection(c[1:]) for c in cracks)):
        raise ValueError("Use disjoint notches starting at a boundary and ending inside, away from pins")
    events = []
    cut = {tuple(sorted(edge)) for edge in cuts}
    blocked = set(crack).union(pins)
    progress = defaultdict(float)

    def travel(previous, tip, dt, points, changed=False):
        if tip in boundary:
            return []
        hits = []
        for j, length, release in _front(rest, tri, faces, points, previous, tip, fans[tip],
                                         sides, blocked, modulus, width):
            if release <= toughness:
                continue
            speed = rayleigh*(1-toughness/release)
            crossing = (length-progress[tip, j])/speed
            if crossing <= dt:
                if changed:
                    raise ValueError("Increase fps to resolve crack travel within one edge per tick")
                hits.append((crossing, j, speed, release, length))
            else:
                progress[tip, j] += speed*dt
        return hits

    def samples():
        scene = Scene(fps=fps, gravity=gravity)
        mesh = scene.mesh("Sheet", rest[source], faces)
        for index, obj in enumerate(colliders):
            scene._body(f"Collider {index}", obj.vertices, obj.faces, obj.kind, obj.data,
                        position=obj.position-origin, orient=obj.orient, static=True)
        if targets is not None:
            material["pin_targets"] = targets-origin
        row = scene.cloth(mesh, pins=pins, **material)
        if cage is not None:
            scene._cloth[row["name"]]["spring_cage"] = _cage_law(**cage)
        scene._cloth[row["name"]]["tear_welds"] = [
            [a, b, scene.constraint("weld", (mesh, a), (mesh, b), release_frame=1)]
            for a, b, _ in welds]
        tips = {int(c[-1]): int(c[-2]) for c in cracks}
        yield rest[source].astype('<f4'), faces
        with TemporaryDirectory() as tmp, executable("physika_cloth") as engine:
            root = Path(tmp)
            with (root/"input").open("w") as stream:
                print("T", cage["density"] if cage else 1, file=stream)
                fabric.prepare(scene, root/"scene.vsim", frames, stream)
            count = len(source)
            # Drain backend diagnostics independently of the binary point
            # stream. A full stderr pipe could otherwise stall both peers.
            with (open(root/"diagnostics", "w+b") as log,
                  subprocess.Popen([engine, root/"input", root/"scratch"],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=log) as worker):
                def failure():
                    worker.wait()
                    log.seek(0)
                    return fabric.failure(worker.returncode, log.read())

                try:
                    for tick in range(1, frames):
                        data = worker.stdout.read(count*12)
                        if len(data) != count*12:
                            raise failure()
                        points = np.frombuffer(data, dtype="<f4").reshape(-1, 3)
                        pending = []
                        for tip, previous in sorted(tips.items()):
                            for hit in travel(previous, tip, 1/fps, points):
                                pending.append((*hit, tip))
                        # A shared destination arrests both fronts at their junction.
                        arrivals = defaultdict(list)
                        changed = set()
                        for crossing, j, speed, release, length, tip in sorted(pending):
                            tips.pop(tip, None)
                            blocked.add(j)
                            cut.add(tuple(sorted((tip, j))))
                            arrivals[j].append((tip, 1/fps-crossing))
                            changed.update((tip, j))
                            events.append(dict(tick=tick, edge=(tip, j), speed=speed,
                                               release=release, work=toughness*length))
                        edits, parents = [], []
                        for a in sorted(changed):
                            groups = _groups(fans[a], joins[a], cut)
                            for group in groups[1:]:
                                edits.extend([a, len(group), *group])
                                for t in group:
                                    faces[t, tri[t] == a] = len(points)+len(parents)
                                parents.append(a)
                        message = " ".join(map(str, [len(parents), *edits]))+"\n"
                        worker.stdin.write(message.encode("ascii"))
                        worker.stdin.flush()
                        count += len(parents)
                        if parents:
                            points = np.vstack((points, points[parents]))
                        for j, incoming in arrivals.items():
                            if len(incoming) == 1 and j not in boundary:
                                tip, leftover = incoming[0]
                                travel(tip, j, leftover, points, True)
                                tips[j] = tip
                        yield points, faces
                    if worker.wait():
                        raise failure()
                finally:
                    if worker.poll() is None:
                        worker.kill()

    with closing(samples()) as stream:
        write_samples(path, stream, origin)
    return events
