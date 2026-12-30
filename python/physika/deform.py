# SPDX-License-Identifier: MIT OR Apache-2.0
"""SI scene declarations to the cloth library and the shared take format."""
from functools import cache
import json
import shutil
from pathlib import Path
import sys

import numpy as np
import physika_vsim as codec

from . import intent_v2, physika_cloth, physika_fabrics, physika_hair
from .fabric import retain, thread_count
from .publish import _export
from .scene import Writer, rotate
from .schema import Error
from .take import Take
from .surface_fields import acceleration


@cache
def library_path():
    name = {"darwin": "libphysika_cloth.dylib", "win32": "physika_cloth.dll",
            "linux": "libphysika_cloth.so"}[sys.platform]
    return Path(__file__).with_name(name)


@cache
def library():
    lib = physika_cloth.Library(library_path())
    lib.reported = False
    return lib


def device_for(setup, saved=None, missing=None):
    lib = library()
    if saved is None:
        if set(lib.devices) != {"cpu"}:
            return None
    else:
        requested = saved if isinstance(saved, list) else [saved]
        if all(d in lib.devices and d != missing for d in requested):
            return saved
        # Hair checkpoints store rows of 32 on the card and 8 on CPU.
        if ("groom" in setup or "fibre" in setup) and (
                requested[-1] not in lib.devices or requested[-1] == missing):
            raise ValueError(f"Cannot resume {requested[-1]} hair on the CPU. "
                             "Restore the card or bake the groom again.")
    return ["cpu", saved[1] if saved else "cpu"] if "groom" in setup else "cpu"


def report_cpu(lib, saved=None):
    if not lib.reported and (saved or lib.trouble and set(lib.devices) == {"cpu"}):
        reason = lib.trouble or f"Saved device {saved} unavailable."
        print("Physika:", " ".join(reason.split()), "Using the CPU.", file=sys.stderr)
        lib.reported = True


def world(obj):
    return rotate(obj.orient, obj.vertices) + obj.position


def geometry(objects):
    offsets = np.cumsum([0] + [len(o.vertices) for o in objects])
    return np.vstack([world(o) for o in objects]), np.vstack([o.faces + i for o, i in zip(objects, offsets)])


def check_precision(x, faces):
    """The take stores one double origin and local float32 positions."""
    packed = x.astype("<f4")
    for i in range(3):
        a, b = faces[:,i], faces[:,i-1]
        lost = (a != b) & (a >= 0) & (b >= 0) & np.all(packed[a] == packed[b], axis=1)
        if lost.any() and np.any(x[a[lost]] != x[b[lost]]):
            raise ValueError("A mesh edge disappears at float32 precision in this shared take. "
                             "Move distant objects closer together or bake them separately.")


def material(row, x, t):
    if row["material"] == "sail":
        raise ValueError("No measured material named sail. Write material='cotton' or supply an SI profile.")
    if row.get("damping", 0):
        raise ValueError("Remove damping. Use air_drag in 1/s for drag against air.")
    if row.get("entrainment", 1) != 1:
        raise ValueError("Remove entrainment. Supply wind as the air velocity in m/s.")
    if row.get("backface_cull"):
        raise ValueError("Remove backface_cull. Use closed colliders for two-sided contact.")
    f = row["profile"].copy()
    cross = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    twice = np.linalg.norm(cross, axis=1)
    if not twice.all():
        raise ValueError(f"Remove zero-area faces from {row['name']}.")
    grain = physika_fabrics.grain(cross / twice[:, None])
    if row["material"] != "custom":
        controls = list(map(float, np.float32(physika_fabrics.PRESETS[row["material"]][:4])))
        mass, tension = controls[:2]
        _, f = physika_fabrics.from_controls(*controls)
        f["density"] = max(f["density"], min(v["density"] for v in physika_fabrics.FABRICS.values()))
        physika_fabrics.contact(f, mass)
        edges = np.unique(np.sort(np.vstack((t[:, :2], t[:, 1:], t[:, ::2])), axis=1), axis=0)
        length = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1).mean()
        heavy = mass * len(x) / physika_fabrics.effective_area(x, t)
        physika_fabrics.stretch(f, tension, heavy, length)
    f["drag"] = row.get("air_drag", f.get("drag", 0))
    f["friction"] = row.get("self_friction", f["friction"])
    f["grip"] = row.get("friction", f.get("grip", row["profile"]["friction"]))
    f["thickness"] = row.get("thickness", f["thickness"])
    return f, grain


def chambers_of(points, faces, control, frames, fps):
    """One material load per shell. Every vertex must have one closed triangle fan."""
    problem = "Use rest_volume on closed, consistently wound shells with disjoint vertices."
    fans = {}
    for i, (a, b, c) in enumerate(faces.tolist()):
        for v, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            ring = fans.setdefault(v, {})
            if j in ring:
                raise ValueError(problem)
            ring[j] = (k, i)
    channel, scale = control
    targets = np.array([channel(i+1, fps) for i in range(frames)])
    if not fans or np.any(targets <= 1e-6):
        raise ValueError("Enclose a volume and use rest_volume targets above 1e-6 m³.")
    while fans:
        stack = [next(iter(fans))]
        indices = []
        while stack:
            v = stack.pop()
            if v not in fans:
                continue
            ring = fans.pop(v)
            first = j = next(iter(ring))
            while True:
                if j not in ring:
                    raise ValueError(problem)
                stack.append(j)
                j, i = ring.pop(j)
                if faces[i, 0] == v:
                    indices.append(i)
                if j == first:
                    break
            if ring:
                raise ValueError(problem)
        shell = faces[indices]
        a, b, c = (points[shell] - points[shell[0, 0]]).transpose(1, 0, 2)
        initial = abs(np.einsum("ij,ij->", a, np.cross(b, c))) / 6
        if initial <= 0:
            raise ValueError(problem)
        yield indices, physika_fabrics.chamber(scale, targets, initial)


def check_joined_faces(setup, counts, pairs):
    """At coincident lips contact has no side. Only the boundary may be shared."""
    x, triangles = setup["rest"], setup["triangle"]
    lips = [(a, b) for a, b in pairs if np.array_equal(x[a], x[b])]
    if not lips:
        return
    # Test the two angular sectors at the joint. In a common plane the
    # interiors are disjoint iff a bounding ray separates the sectors.
    fans = {i: [] for pair in lips for i in pair}
    for face, ghost in zip(triangles, setup["ghost"]):
        for j, i in enumerate(face):
            if i in fans:
                edges = x[face[[(j+1) % 3, (j+2) % 3]]] - x[i]
                rays = edges / np.linalg.norm(edges, axis=1)[:, None]
                normal = np.cross(*rays)
                normal /= np.linalg.norm(normal)
                inward = np.cross(normal, rays) * [[1], [-1]]
                fans[i].append((rays, normal, inward, ghost))
    eps = 64*np.finfo(float).eps
    ends = np.cumsum(counts)
    for a, b in lips:
        # A chamber may have its own material ID, but self_distance=0
        # disables contact across the entire authored sheet.
        same = ends.searchsorted(a, "right") == ends.searchsorted(b, "right")
        for u, normal, left, g in fans[a]:
            for v, _, right, h in fans[b]:
                if same and (g | h) & 1:
                    continue
                if np.max(np.abs(v @ normal)) > eps:
                    continue
                if (left @ v.T <= eps).all(axis=1).any() or (right @ u.T <= eps).all(axis=1).any():
                    continue
                raise Error("cloth", "overlap", "Faces overlap at a linked corner.",
                            "Separate their interiors before joining the lips.")


def elastic(group, setup, drive, frames, fps):
    """Build compliant links from native struts, with massless held points for world targets."""
    from .constraints import NONE

    if not group:
        return
    # Accumulate parallel springs in endpoint and compliance order. Keep
    # the caller's row IDs for reports, breaks and checkpoint playback.
    group = sorted(group, key=lambda link: link[1])
    n = len(setup["point"] if "fibre" in setup else setup["rest"])
    pairs, headers, targets, lengths, stiffness, stitch = [], [], [], [], [], []
    force, strain = [], []
    for _, header, channels in group:
        a, b, kind, release, compliance, gauge = header
        headers.append(header)
        if b == NONE:
            b = n + len(targets)
            targets.append(np.stack([channels[4](k+1, fps) for k in range(frames)]) - drive["origin"])
        pairs.append((a, b))
        lengths.append([channels[1](k+1, fps) for k in range(frames)])
        stiffness.append([channels[0](k+1, fps)/compliance if release and k <= release else 0. for k in range(frames)])
        force.append([channels[2](k+1, fps) for k in range(frames)] if release else [0.]*frames)
        strain.append([channels[3](k+1, fps) for k in range(frames)] if release else [0.]*frames)
        if any(e and not (l or gauge) for e, l in zip(strain[-1], lengths[-1])):
            raise ValueError("Supply gauge in metres for break_strain with zero rest length.")
        stitch.append(kind == 3)
    if "fibre" not in setup:
        # Released lips keep their contact identity, but only a live link
        # forces the two corners together and needs disjoint interiors.
        check_joined_faces(setup, drive["counts"],
                           [(a, b) for (a, b), k, length in zip(pairs, stiffness, lengths)
                            if b < n and k[0] and not length[0]])
    if targets and "fibre" not in setup:
        paths = np.stack(targets, axis=1)
        setup["rest"] = np.vstack([setup["rest"], paths[0]])
        setup["hold"] = np.concatenate([setup["hold"], -np.ones(len(targets))])
        if setup["interior"] is not None:
            setup["interior"] = np.pad(setup["interior"], (0, len(targets)), constant_values=-1)
        if setup["velocity"] is not None:
            setup["velocity"] = np.pad(setup["velocity"], ((0, len(targets)), (0, 0)))
        drive["pins"].append((np.arange(n, n+len(targets)), paths))
    setup["strut"] = np.asarray(pairs, int)
    drive["links"] = dict(indices=[i for i,_,_ in group], force=np.array(force).T.copy(), strain=np.array(strain).T.copy(), n=n, headers=headers, length=np.array(lengths).T.copy(),
                          stiffness=np.array(stiffness).T.copy(), stitch=np.array(stitch))
    if "fibre" in setup:
        links = drive["links"]
        links["targets"] = np.stack(targets, axis=1)


def releases(tick, release):
    """All declarations retain their event slots, including inactive links."""
    release = np.asarray(release)
    return dict(load=np.zeros(len(release), "<f4"), strain=np.zeros(len(release), "<f4"),
                cause=(tick >= release).astype("<u4"), tick=np.where(tick >= release, release, 0).astype("<i8"),
                fraction=((tick >= release) & (release > 0)).astype("<f4"),
                substep=np.zeros(len(release), "<u4"), steps=np.zeros(len(release), "<u4"))


def prescribed_crossing(links, i, tick, before, after):
    """Refine a detected break between two prescribed endpoints. Both paths
    and the control samples are known on the whole frame, even after release.
    A mobile endpoint instead needs the solver's trial displacement.
    """
    from numpy.polynomial import Polynomial

    def channel(key):
        a, b = links[key][tick-1:tick+1, i]
        return Polynomial([a, b-a])

    rest, k = channel("length"), channel("stiffness")
    force, stretch = channel("force"), channel("strain")
    stitch = links["stitch"][i]
    if stretch.coef.any() and (rest(0) == 0) != (rest(1) == 0):
        # Strain switches between the explicit gauge and the natural length.
        # At this discontinuity only the measured native trial is meaningful.
        return None
    gauge = rest if rest.coef.any() else Polynomial([links["headers"][i][5]])
    delta = after-before
    square = Polynomial([before @ before, 2 * (before @ delta), delta @ delta])
    # A load can rise above its limit and come back before a second
    # limit is reached. Partition at every possible crossing, including
    # compression. Test inside each interval to exclude spurious roots
    # introduced by squaring or by contact with no crossing.
    limits = []
    if force.coef.any():
        limits.append(square*k*k - (k*rest + force)**2)
        if not stitch:
            limits.append(square*k*k - (k*rest - force)**2)
    if stretch.coef.any():
        limits.append(square - (rest + gauge*stretch)**2)
    cuts = sorted({0., 1., *(z.real for poly in limits for z in poly.roots()
                              if abs(z.imag) < 1e-9 and 0 < z.real < 1)})

    def reaction(t):
        d = np.linalg.norm(before + t*delta) - rest(t)
        load = k(t) * (max(0., d) if stitch else abs(d))
        strain = max(0., d)/gauge(t) if gauge(t) else 0.
        return load, strain

    for start, end in zip(cuts, cuts[1:]):
        mid = (start+end)/2
        load, strain = reaction(mid)
        if force(mid) and load > force(mid):
            return start, 2, *reaction(start)
        if stretch(mid) and strain > stretch(mid):
            return start, 3, *reaction(start)
    return None


def link_data(setup, links, tick, x, previous, trial, steps, pins):
    """Last elastic reactions, kept at the declared release boundary."""
    header = links["headers"]
    a, b = setup["strut"][:len(header)].T
    release = np.array([h[3] for h in header])
    gauge = np.array([h[5] for h in header])
    stiffness = links["stiffness"][tick]
    rest = links["length"][tick]
    diff = np.linalg.norm(x[a]-x[b], axis=1) - rest
    if trial is not None:
        broken = trial[:,0] > 0
        diff[broken] = trial[broken,2]
    tension = np.maximum(diff, 0)
    load = np.where(links["stitch"], tension, np.abs(diff)) * stiffness
    divisor = np.where(rest > 0, rest, gauge)
    strain = np.divide(tension, divisor, out=np.zeros_like(load), where=(divisor > 0) & (stiffness > 0))
    if tick == 0:
        load.fill(0)
        strain.fill(0)
    data = releases(tick, release)
    data["load"][:] = load
    data["strain"][:] = strain
    if trial is not None:
        limit = links["force"][tick]
        data["cause"][broken] = np.where((limit > 0) & (load > limit), 2, 3)[broken]
        data["tick"][broken] = tick
        data["steps"][broken] = steps
        data["substep"][broken] = trial[broken,0]
        data["fraction"][broken] = trial[broken,1]
        if "targets" not in links and broken.any():
            held = setup["hold"] < 0
            fixed = np.flatnonzero(broken & held[a] & held[b])
            if fixed.size:
                start = targets(setup, pins, tick-1)
                for i in fixed:
                    crossing = prescribed_crossing(links, i, tick, start[a[i]]-start[b[i]], x[a[i]]-x[b[i]])
                    if crossing is not None:
                        # Keep the actual trial substep. Native steps may be unequal.
                        data["fraction"][i], data["cause"][i], data["load"][i], data["strain"][i] = crossing
    if previous:
        frozen = previous["cause"] != 0
        for key, values in data.items():
            values[frozen] = previous[key][frozen]
    return data


def arrays(scene, sheets, rows, bodies, frames, fps, groups=None):
    if groups is None:
        from .constraints import Network
        groups = Network(scene, sheets, rows, fps).partition(sheets, rows, frames)
        if groups is None:
            raise ValueError("Supply finite links with a prescribed endpoint for guides.")
    if not scene._shapes.keys() <= {o for o, r in zip(sheets, rows) if "element" not in r and "spring_cage" not in r}:
        raise ValueError("Use rest_shape on a cloth surface.")
    if not scene._volumes.keys() <= {o for o, r in zip(sheets, rows) if r.get("element") not in ("solid", "hair") and "spring_cage" not in r}:
        raise ValueError("Use rest_volume on a closed cloth surface.")
    hair = [r.get("element") == "hair" for r in rows]
    if any(hair) and not all(hair):
        surfaces = [i for i, flag in enumerate(hair) if not flag]
        locks = [i for i, flag in enumerate(hair) if flag]
        setup, drive = arrays(scene, [sheets[i] for i in surfaces], [rows[i] for i in surfaces], bodies, frames, fps, groups)
        owners = [sheets[i] for i in locks]
        points, segments = geometry(owners)
        points -= drive["origin"]
        check_precision(points, segments)
        groom = guides(owners, [rows[i] for i in locks], points, scene.gravity)
        # Prescribed bodies and the simulated skins together form the obstacle
        # track for unattached guides. Keep one copy of each sampled path.
        body = setup.get("body", np.empty((0, 3)))
        faces = setup.get("body_triangle", np.empty((0, 3), dtype=int))
        skin = sum(drive["counts"])
        groom.update(body=np.vstack([body, setup["rest"][:skin]]),
                     body_triangle=np.vstack([faces, setup["triangle"] + len(body)]))
        offsets = np.cumsum([0] + [len(o.vertices) for o in sheets])
        order = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in surfaces + locks])
        if groups[1]:
            extra = dict(origin=drive["origin"])
            elastic(groups[1], groom, extra, frames, fps)
            drive["guide_links"] = extra["links"]
        return dict(setup, groom=groom, order=order), drive
    x, tri = geometry(sheets)
    origin = x.mean(axis=0).round()
    x -= origin
    check_precision(x, tri)
    if rows[0].get("element") == "hair":
        setup = guides(sheets, rows, x, scene.gravity)
        moving = colliders(scene, setup, bodies, frames, fps, origin, groups)
        drive = dict(origin=origin, moving=moving, pins=[], wind=None, pressure=None,
                     gravity=scene.gravity, seconds=1/fps)
        elastic(groups[1], setup, drive, frames, fps)
        return setup, drive
    hold = np.zeros(len(x))
    interior = np.full(len(x), -1, dtype=np.int32)
    velocity = np.zeros_like(x)
    fabrics, solids, seams, tracks, winds, pressure = [], [], [], [], [], []
    chambers, siblings, shapes, cages, spacing = [], [], [], [], []
    kinds, parts, grain, shrink, scales, ghost = [], [], [], [], [], []
    start = 0
    for obj, row in zip(sheets, rows):
        n, t = len(obj.vertices), obj.faces
        row.update(vertices=n, triangles=len(t))
        points = x[start:start+n]
        velocity[start:start+n] = obj.velocity + np.cross(obj.angular_velocity, points + origin - obj.position)
        pins = np.asarray(row["pins"], int)
        springs = np.broadcast_to(row.get("pin_springs", 0), len(pins))
        hold[start+pins] = np.where(springs > 0, springs, -1)
        if "pin_targets" in row:
            path = np.asarray(row.pop("pin_targets")) - origin
            if path.shape != (frames, len(pins), 3) or not np.allclose(path[0], points[pins], rtol=0, atol=1e-6):
                raise ValueError("Match pin_targets to the frame count and start at the mesh positions.")
            fixed = np.flatnonzero(springs == 0)
            if len(fixed) > 1:
                # Check the edges with two prescribed ends in the same
                # local frame as the take, even far from their bind pose.
                at = np.full(n, -1)
                at[pins[fixed]] = fixed
                faces = at[t]
                faces = faces[(faces >= 0).sum(axis=1) >= 2]
                if len(faces):
                    for pose in path[1:]:
                        check_precision(pose, faces)
            tracks.append((start+pins, path))
        if row.get("seams"):
            seams.append(np.asarray(row["seams"]) + start)

        def mean(name, default=1):
            return np.broadcast_to(row.get(name, default), n)[t].mean(axis=1)

        shrink.append(1 - mean("shrink", 0))
        scales.append(np.column_stack((mean("stretch_scale"), mean("stretch_scale"), mean("bend_scale"))))
        ghost.append(np.full(len(t), int(row.get("self_distance") == 0), "u1"))
        if row.get("element") == "solid":
            if row["poisson"] <= 0:
                raise ValueError("Use a positive poisson ratio below .5 for the solid skin.")
            inside = np.ones(n, bool)
            inside[t] = False
            interior[start:start+n][inside] = len(solids)
            winds.append(np.zeros((frames, 3)))
            parts.append(np.full(len(t), len(solids)))
            kinds.append(np.zeros(len(t), int))
            grain.append(np.tile((1., 0., 0.), (len(t), 1)))
            solids.append(dict(density=row["density"], poisson=row["poisson"], young=row["young"],
                               thickness=row["thickness"], friction=row.get("self_friction", row["friction"]),
                               grip=row["friction"],
                               drag=row["air_drag"], damping=row["viscosity"]))
            if row.get("cell_size"):
                solids[-1].update(size=row["cell_size"], name=obj.name)
        elif "spring_cage" in row:
            from .tearing import cage_springs
            mass, edges, length, k, loss = cage_springs(points, t, row)
            cages.append((start, mass, edges + start, length, k, loss))
            parts.append(np.full(len(t), -1))
            grain.append(np.tile((1.,0.,0.), (len(t),1)))
            kinds.append(np.full(len(t), len(fabrics)))
            fabrics.append(dict(thickness=1e-6, friction=0., grip=0.))
            winds.append(np.zeros((frames,3)))
            pressure.append(dict(pressure=0.))
        else:
            parts.append(np.full(len(t), -1))
            fabric, directions = material(row, points, t)
            grain.append(directions)
            ids = np.empty(len(t), int)
            first = len(fabrics)
            loads = (chambers_of(points, t, scene._volumes[obj], frames, fps)
                     if obj in scene._volumes else [(slice(None), None)])
            for indices, coefficients in loads:
                ids[indices] = len(fabrics)
                fabrics.append(fabric)
                if coefficients is not None:
                    chambers.append((len(pressure), coefficients))
                pressure.append(dict(pressure=row.get("pressure", 0)))
            kinds.append(ids)
            if obj in scene._shapes:
                if np.any(row.get("shrink", 0)):
                    raise ValueError("Include shrink directly in the driven rest shape.")
                sample = scene._shapes[obj]
                path = np.stack([sample(frame+1, fps) for frame in range(frames)]) - origin
                shapes.append((start, first, len(fabrics)-first, row, path))
            if row.get("self_distance"):
                spacing.append((first, len(fabrics), row["self_distance"]))
            if row.get("self_distance") == 0 and len(fabrics) > first + 1:
                siblings.append(slice(first, len(fabrics)))
            drive = scene._winds.get(row["name"])
            initial = [row["wind_" + axis] for axis in "xyz"]
            winds.append(np.array([initial] + [drive(i, fps) if drive else initial for i in range(2, frames+1)]))
        start += n
    if any(np.max(np.abs(w)) > 100 for w in winds):
        raise ValueError("Keep wind components within ±100 m/s.")
    uniform = all(np.array_equal(w, winds[0]) for w in winds)
    wind = winds[0] if uniform else np.stack(winds, axis=1)
    fields = [field for row in rows for field in row.get("fields", ())]
    if fields and solids:
        raise ValueError("Use gravity instead of surface fields in a scene with a volume.")
    density = np.asarray([f["density"] for f in fabrics])[np.concatenate(kinds)] if fields else None
    velocity[hold < 0] = 0
    mobile_skin = (hold >= 0) & (interior < 0)
    if len(sheets) > 1 and mobile_skin.any() and (hold < 0).any():
        query = x[mobile_skin]
        start = 0
        for obj in sheets:
            end = start + len(obj.vertices)
            if not mobile_skin[start:end].any() and library().enclosed(x[start:end], obj.faces, query):
                raise Error("cloth", "overlap", f"Initial geometry inside pinned shell {obj.name}.",
                            "Move the cloth outside the closed shell before baking.")
            start = end
    setup = dict(rest=x, triangle=tri, hold=hold, fabric=fabrics, grain=np.vstack(grain),
                 velocity=velocity if velocity.any() else None, interior=interior if (interior >= 0).any() else None,
                 body_grip=[m["grip"] for m in fabrics + solids],
                 fabric_of=np.concatenate(kinds), solid=solids or None, solid_of=np.concatenate(parts) if solids else None,
                 steps=max(r.get("steps", 0) for r in rows), seam=np.vstack(seams) if seams else None,
                 shrink=np.concatenate(shrink), times=np.vstack(scales), ghost=np.concatenate(ghost))
    if shapes:
        setup["mass_area"] = physika_fabrics.material_area(x, tri)
    if spacing:
        setup["self_contact"] = np.zeros((len(fabrics) + len(solids), 2))
        for first, end, distance in spacing:
            setup["self_contact"][first:end] = (first + 1, distance)
    if siblings:
        # Different chamber loads require distinct material IDs. Keep the same
        # contact rules as a single ID without disabling other sheets or solids.
        friction = [m["friction"] for m in fabrics + solids]
        between = np.sqrt(np.multiply.outer(friction, friction))
        for group in siblings:
            between[group, group] = -1
        setup["between"] = between
    moving = colliders(scene, setup, bodies, frames, fps, origin, groups)
    drive = dict(origin=origin, moving=moving, pins=tracks, wind=wind if wind.any() else None,
                       counts=[len(o.vertices) for o in sheets], fields=fields, density=density, shapes=shapes,
                       pressure=pressure or None, chambers=chambers, gravity=scene.gravity, seconds=1/fps)
    elastic(groups[0], setup, drive, frames, fps)
    if cages:
        # Structural springs follow user links and have no event rows.
        setup["mass"] = np.zeros(len(setup["rest"]))
        for start, mass, *_ in cages:
            setup["mass"][start:start+len(mass)] = mass
        _, _, edges, lengths, stiffness, loss = zip(*cages)
        count = len(setup["strut"])
        setup.update(strut=np.vstack([setup["strut"], *edges]), strut_length=np.concatenate(lengths),
                     strut_pull=np.concatenate(stiffness), strut_damping=np.concatenate([np.zeros(count), *loss]))
    return setup, drive


def anchor_tracks(obj, path, links, origin):
    """A vertex follows even a deforming mesh. Other offsets need a rigid pose."""
    rotation = None
    for offset, drives in links:
        vertices = np.flatnonzero((obj.vertices == offset).all(axis=1))
        if len(vertices) == 1:
            target = path[:, vertices[0]]
        else:
            if rotation is None:
                centre = obj.vertices.mean(axis=0)
                local = obj.vertices - centre
                middle = path.mean(axis=1)
                relative = path - middle[:, None]
                u, _, vt = np.linalg.svd(local.T @ relative)
                u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
                rotation = u @ vt
                if np.linalg.matrix_rank(local) < 2 or not np.allclose(
                        local @ rotation, relative, atol=1e-6, rtol=0):
                    raise ValueError("For a deforming collider, set anchor to a unique local vertex "
                                     "or supply target with the world path instead.")
            target = middle + (offset - centre) @ rotation
        drives[4] = lambda frame, fps, track=target: track[frame-1] + origin


def colliders(scene, setup, bodies, frames, fps, origin, groups):
    moving = []
    if scene._colliders.keys() - set(bodies):
        raise ValueError("Use a distinct static collider for scene.collider.")
    if bodies:
        setup["body"], setup["body_triangle"] = geometry(bodies)
        if "fibre" not in setup:
            setup["body_friction"] = np.concatenate([np.full(len(o.vertices), o.material.friction) for o in bodies])
        setup["body"] -= origin
        anchors = {}
        for group in groups:
            for index, _, drives in group:
                rigid = scene._links[index][3]
                if rigid is not None:
                    anchors.setdefault(rigid[0], []).append((rigid[1], drives))
        offset = 0
        for obj in bodies:
            if obj in scene._colliders:
                sample = scene._colliders[obj]
                path = np.stack([sample(i, fps) - origin for i in range(1, frames+1)])
                if not np.allclose(path[0], world(obj) - origin, atol=1e-6, rtol=0):
                    raise ValueError("Start collider motion at the original world positions.")
                anchor_tracks(obj, path, anchors.get(obj, ()), origin)
                moving.append((offset, path))
            offset += len(obj.vertices)
    return moving


def guides(sheets, rows, points, gravity):
    first, fibres, roots = [0], [], []
    for obj, row in zip(sheets, rows):
        row.update(vertices=len(obj.vertices), triangles=len(obj.faces))
        offset = first[-1]
        first.extend(offset + i for i in row["offsets"][1:])
        radius = row["radius"]
        if not 1e-6 < 2*radius < .1:
            raise ValueError("Choose a hair radius between .5 micrometres and 5 cm, exclusive.")
        fibre = dict(diameter=2*radius, density=row["density"], young=row["young"],
                     twist=2*row["shear"]/row["young"], friction=row["friction"], grip=row["friction"],
                     air=row["drag"] * 1.2 * radius / 1.5e-4)
        count = len(row["offsets"])-1
        fibres.extend([fibre] * count)
        roots.extend([1+row["root_pins"]] * count)
    return dict(first=first, point=points, fibre=fibres[0], gravity=gravity, hold=0,
                fibres=fibres if any(f != fibres[0] for f in fibres) else None,
                conditions=roots if len(set(roots)) > 1 else None,
                root_condition=roots[0], steps=max(r["steps"] for r in rows))


class Mixed:
    """One surface solve and one groom, with state published at the same ticks."""

    def __init__(self, setup, threads, device, drive, tick):
        surface, hair = device if device is not None else (None, None)
        self.order = setup["order"]
        self.skin = len(self.order) - len(setup["groom"]["point"])
        self.body = setup.get("body", np.empty((0, 3)))
        self.surface = create({k: v for k, v in setup.items() if k not in ("groom", "order")}, threads, surface, drive, tick)
        try:
            self.hair = create(setup["groom"], threads, hair)
        except BaseException:
            self.surface.free()
            raise

    def device(self):
        return [self.surface.device(), self.hair.device()]

    def step(self, **motion):
        spring = motion.pop("spring", None)
        report = self.surface.step(**motion)
        body = np.vstack([motion.get("body", self.body), self.surface.read()[0][:self.skin]])
        hair = self.hair.step(seconds=motion["seconds"], gravity=motion["gravity"], body=body, spring=spring)
        report.update(guide_breaks=hair.get("guide_breaks"), guide_steps=hair["steps"])
        report["unsolved"] += hair["unsolved"]
        return report

    def read(self):
        out = np.empty((2, len(self.order), 3))
        for a, b, combined in zip(self.surface.read(), self.hair.read(), out):
            combined[self.order[:self.skin]] = a[:self.skin]
            combined[self.order[self.skin:]] = b
        return out

    def save(self):
        skin = self.surface.save()
        return len(skin).to_bytes(8, "little") + skin + self.hair.save()

    def load(self, data):
        at = 8 + int.from_bytes(data[:8], "little")
        if not 8 < at < len(data):
            raise ValueError("Invalid mixed checkpoint. Select another tick.")
        self.surface.load(data[8:at])
        self.hair.load(data[at:])

    def free(self):
        self.hair.free()
        self.surface.free()


class Driven:
    """Carry the committed native state across changes in the intrinsic geometry."""

    def __init__(self, setup, drive, tick, threads, device):
        shapes = drive.get("shapes", ())
        self.links = drive.get("links")
        self.closed = None
        if self.links:
            self.closed = np.maximum.accumulate((self.links["stiffness"] > 0) &
                                                (self.links["length"] == 0), axis=0)
            self.closed[:, [h[3] == 0 for h in self.links["headers"]]] = True
        self.base, self.shapes, self.tick, self.threads = setup, shapes, tick, threads
        self.current = self.at(tick)
        self.native = create(self.current, threads, device)
        # An interval starts with the last key's rate and ends with the next.
        # Include a stop at the final key, where the imposed rate returns to zero.
        self.arriving = physika_fabrics.resized(self.at(tick-1) if tick else setup, self.current) if shapes else None

    def at(self, tick):
        base = self.base
        rest, grain = base["rest"].copy(), base["grain"].copy()
        for start, index, count, row, path in self.shapes:
            mask = (base["fabric_of"] >= index) & (base["fabric_of"] < index + count)
            if base["solid_of"] is not None:
                mask &= base["solid_of"] < 0
            rest[start:start+len(path[tick])] = path[tick]
            if not physika_fabrics.material_area(rest, base["triangle"][mask]).all():
                raise ValueError(f"Remove zero-area faces from {row['name']}.")
            grain[mask] = physika_fabrics.carry_grain(base["rest"], rest, base["triangle"][mask],
                                                      base["grain"][mask])
        out = dict(base, start=base["rest"], rest=rest, grain=grain)
        if self.links:
            k = self.links["stiffness"][tick]
            length = self.links["length"][tick]
            extra = len(base["strut"]) - len(k)
            lips = self.closed[max(0, tick-1)]
            if lips.any():
                out["strut_lip"] = np.pad(lips, (0, extra))
            if "force" in self.links:
                force, strain = self.links["force"][tick], self.links["strain"][tick]
                # Keep the same breakable rows in saved states even when their
                # sampled stiffness goes to zero or a scheduled release passes.
                gauge = np.where(length > 0, length, [h[5] for h in self.links["headers"]])
                tension = np.where(strain > 0, np.where(k > 0, strain*gauge*k, 1.), 0.)
                limit = np.where((tension > 0) & (force > 0), np.minimum(tension, force), tension + force)
                if limit.any():
                    out.update(strut_break=np.pad(limit, (0, extra)), strut_crush=np.pad(force, (0, extra)))
            structural = base.get("strut_pull", [])
            out.update(strut_length=np.concatenate([length, base.get("strut_length", [])]),
                       strut_pull=np.concatenate([k, structural]),
                       strut_push=np.concatenate([np.where(self.links["stitch"], 0., k), structural]))
        return out

    def step(self, **motion):
        self.tick += 1
        previous = self.current
        def changes(path):
            return not np.array_equal(path[self.tick], path[self.tick-1])
        if (any(changes(p) for _, _, _, _, p in self.shapes) or
                self.links and any(changes(self.links[k]) for k in ("length", "stiffness", "force", "strain") if k in self.links)):
            updated = self.at(self.tick)
            new = create(updated, self.threads, self.native.device())
            try:
                new.load(self.native.save())
            except BaseException:
                new.free()
                raise
            self.native.free()
            self.native, self.current = new, updated
        leaving = physika_fabrics.resized(previous, self.current) if self.shapes and previous is not self.current else None
        if leaving is not None or self.arriving is not None:
            motion["settle"] = physika_fabrics.settling(self.arriving, leaving)
        self.arriving = leaving
        return self.native.step(**motion)

    def __getattr__(self, name):
        return getattr(self.native, name)


def create(setup, threads, device=None, drive=None, tick=0):
    if "groom" in setup:
        return Mixed(setup, threads, device, drive, tick)
    if "fibre" in setup:
        hair = dict(setup)
        hair.pop("strut", None)
        return physika_hair.Library(library_path()).hair(threads=thread_count(threads, 0), device=device, **hair)
    if drive and (drive.get("shapes") or drive.get("links")):
        return Driven(setup, drive, tick, threads, device)
    return library().cloth(threads=thread_count(threads, 0), device=device, **setup)


def targets(setup, pins, tick):
    x = setup["rest"].copy()
    for indices, path in pins:
        x[indices] = path[tick]
    return x


def motion(setup, drive, tick, previous=None):
    q = dict(seconds=drive["seconds"], gravity=drive["gravity"])
    rows = drive.get("links" if "fibre" in setup else "guide_links")
    if rows:
        part = setup.get("groom", setup)
        ids, k = part["strut"][:,0], rows["stiffness"][tick].copy()
        if previous:
            active = previous["cause"][rows.get("indices", range(len(ids)))] == 0
            k[~active] = 0
        force, strain = rows["force"][tick], rows["strain"][tick]
        length = rows["length"][tick]
        limits = None
        if force.any() or strain.any():
            stretch = strain * np.where(length > 0, length, [h[5] for h in rows["headers"]])
            limits = np.column_stack((force, stretch))
        start, end = rows["targets"][tick-1:tick+1]
        q["spring"] = ids, np.column_stack((k, np.where(rows["stitch"], 0, k), length, start, end)), limits
    if drive["pressure"]:
        q["press"] = list(drive["pressure"])
        for index, coefficients in drive.get("chambers", ()):
            q["press"][index] = dict(q["press"][index], **{k: v[tick] for k, v in coefficients.items()})
    if drive["wind"] is not None:
        flow = drive["wind"][tick]
        q["air"] = 1.225
        if flow.ndim == 1:
            q["wind"] = flow
        else:
            q["stream"] = np.repeat(flow, drive["counts"], axis=0)
    if drive["pins"]:
        q["target"] = targets(setup, drive["pins"], tick)
    if drive["moving"]:
        q["body"] = setup["body"].copy()
        for start, path in drive["moving"]:
            q["body"][start:start+len(path[tick])] = path[tick]
    return q


def bake(scene, path, frames, sheets, rows, bodies, threads, checkpoint_every, groups, headers):
    interval(checkpoint_every)
    def run(scene, dest):
        writer = Writer(scene._registry, sheets, [], [], [], 1, frames)
        writer.world(1, scene.gravity, 1, scene.stepping)
        setup, drive = arrays(scene, sheets, rows, bodies, frames, float(writer.render.fps), groups)
        active = {i for group in groups for i, _, _ in group}
        if len(active) != len(headers):
            drive["inactive"] = [(i, h[3]) for i, h in enumerate(headers) if i not in active]
        lib = library()
        solver = create(setup, threads, device_for(setup), drive)
        try:
            report_cpu(lib)
            schemas = {"cloth": intent_v2.columns(3, "P:f32x3:m v:f32x3:m/s"),
                       "cloth.faces": intent_v2.columns(0, "vertices:u32x3")}
            if scene._links:
                schemas["constraints"] = intent_v2.columns(1, "cause:u32 tick:i64:tick fraction:f32 load:f32:N strain:f32 substep:u32 steps:u32")
                writer.manifest["constraints"] = headers
            writer.manifest.update(schemas=schemas, cloth=rows, cloth_device=solver.device(),
                                   clock=intent_v2.clock(writer.render, writer.scales, frames-1))
            writer.manifest["engine"]["build"] = "cloth-" + lib.version
            if np.any(drive["origin"]):
                writer.manifest["cloth_origin"] = drive["origin"].tolist()
            faces = (geometry(sheets)[1] if "fibre" in setup or "groom" in setup else setup["triangle"]).astype("<u4")
            writer.codec.write(dest, writer.manifest, {"cloth.faces": {"vertices": faces}}, {}, [])
            if checkpoint_every:
                store_inputs(dest, setup, drive, frames)
            advance(dest, path, solver, setup, drive, frames, checkpoint_every)
        finally:
            solver.free()
    return Take(_export(scene, path, run))


def boundary(mesh, tetrahedra):
    cells = np.asarray(tetrahedra)
    if (cells.ndim != 2 or cells.shape[1] != 4 or cells.dtype.kind not in "iu" or
            not 0 < len(cells) <= 1000000 or cells.min() < 0 or cells.max() >= len(mesh.vertices)):
        raise ValueError("Supply tetrahedra as four in-range point indices per cell.")
    v = mesh.vertices[cells]
    if len(np.unique(cells)) != len(mesh.vertices):
        raise ValueError("Include every solid vertex in the tetrahedra.")
    if np.any(np.linalg.det(v[:, 1:] - v[:, :1]) <= 0):
        raise ValueError("Use positively oriented tetrahedra.")

    def oriented(faces):
        first = np.argmin(faces, axis=1)
        return np.take_along_axis(faces, (first[:, None] + np.arange(3)) % 3, axis=1)

    facets = oriented(cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3))
    # Each cell face cancels either its neighbour or a reversed boundary face.
    all_faces = np.vstack([facets, oriented(mesh.faces[:, ::-1])])
    a, b, c = all_faces.T
    _, labels, count = np.unique(np.sort(all_faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(count != 2) or np.any(np.bincount(labels.ravel(), np.sign(b.astype("i8") - c.astype("i8")))):
        raise ValueError("Match the outward mesh triangles to the boundary of the tetrahedra.")
    return cells.tolist()


def interval(value):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("Use a positive integer for checkpoint_every.")


def store_inputs(dest, setup, drive, frames):
    """Persist numeric samples once per take. Never pickle callbacks or native pointers."""
    folder = dest / "checkpoints"
    folder.mkdir()
    arrays = {}

    def encode(value):
        if isinstance(value, np.ndarray):
            key = f"a{len(arrays)}"
            arrays[key] = value
            return {"array": key}
        raise TypeError(type(value))

    record = json.dumps([setup, drive, frames], default=encode, allow_nan=False)
    np.savez(folder / "inputs.npz", record=record, **arrays)


def advance(dest, path, solver, setup, drive, frames, every):
    try:
        write_ticks(dest, solver, setup, drive, frames, every)
    except Error as error:
        retain(dest, path, error)
        raise
    except (physika_cloth.Error, physika_hair.Error) as exc:
        error = Error("cloth", "solve", str(exc), "Check the motion and contact geometry at the failed frame.")
        retain(dest, path, error)
        raise error from exc


def input_digest(dest):
    return codec.digest((dest / "checkpoints" / "inputs.npz").read_bytes())


def write_ticks(dest, solver, setup, drive, frames, every):
    inputs = input_digest(dest) if every else None
    ticks = codec.TickWriter(dest)
    links, previous = drive.get("links"), None
    guides = drive.get("guide_links")
    inactive = drive.get("inactive")
    if (links or guides) and ticks.next:
        old = Take(dest)
        previous = {key: old.array(ticks.next-1, "constraints", key, dtype)
                    for key, dtype in zip(("load", "strain", "cause", "tick", "fraction", "substep", "steps"),
                                          ("<f4", "<f4", "<u4", "<i8", "<f4", "<u4", "<u4"))}
    for k in range(ticks.next, frames):
        warnings = []
        if k:
            step = motion(setup, drive, k, previous)
            if drive.get("fields"):
                surface = solver.surface if "groom" in setup else solver
                step.update(acceleration(setup, drive, k, *surface.read()))
            if links and "stream" in step:
                step["stream"] = np.pad(step["stream"], ((0, len(setup["rest"])-links["n"]), (0, 0)))
            report = solver.step(**step)
            if report.get("conflict"):
                raise Error("cloth", "pin_conflict", f"Prescribed surfaces cross in frame {k+1}.",
                            "Change the motion or release conflicting pins.")
            if report["unsolved"]:
                warnings.append(f"Frame {k+1}: {report['unsolved']} unsolved steps.")
        x, v = solver.read()
        tables = {}
        if links or guides or inactive:
            groups = []
            if inactive:
                ids, release = zip(*inactive)
                groups.append((ids, releases(k, release)))
            for rows, part in ((links, setup), (guides, setup.get("groom"))):
                if not rows:
                    continue
                native = solver if "groom" not in setup else solver.hair if rows is guides else solver.surface
                points = native.read()[0] if "groom" in setup else x
                trial = None
                steps = report["steps"] if k else 0
                if "targets" in rows:
                    if k:
                        trial = report.get("guide_breaks")
                        steps = report.get("guide_steps", steps)
                    points = np.vstack([points, rows["targets"][k]])
                elif k and "force" in rows:
                    trial = native.breaks()[:len(rows["headers"])]
                ids = rows.get("indices", range(len(rows["headers"])))
                prior = {key: values[ids] for key, values in previous.items()} if previous else None
                groups.append((ids, link_data(part, rows, k, points, prior, trial, steps, drive["pins"])))
            order = np.argsort(np.concatenate([ids for ids, _ in groups]))
            previous = tables["constraints"] = {
                key: np.concatenate([data[key] for _, data in groups])[order] for key in groups[0][1]}
            if links and "groom" not in setup:
                x, v = x[:links["n"]], v[:links["n"]]
        tables["cloth"] = dict(P=x.astype("<f4"), v=v.astype("<f4"))
        ticks.append(tables, warnings)
        if every and k % every == 0:
            data = solver.save()
            base = dest / "checkpoints" / f"{k:06d}"
            base.with_suffix(".bin").write_bytes(data)
            base.with_suffix(".json").write_text(json.dumps(dict(tick=k, hash=codec.digest(data), inputs=inputs)))
    Take(dest)


def resume(source, path, tick, threads, checkpoint_every):
    interval(checkpoint_every)
    take = Take(source)
    folder = take.path / "checkpoints"
    lib = library()
    if tick not in take.ticks() or take.manifest["engine"]["build"] != "cloth-" + lib.version:
        raise ValueError("Select a published checkpoint from this cloth library version.")
    data = (folder / f"{tick:06d}.bin").read_bytes()
    if json.loads((folder / f"{tick:06d}.json").read_bytes()) != dict(
            tick=tick, hash=codec.digest(data), inputs=input_digest(take.path)):
        raise ValueError("Damaged cloth checkpoint. Use another saved tick.")

    with np.load(folder / "inputs.npz", allow_pickle=False) as archive:
        setup, drive, frames = json.loads(str(archive["record"]), object_hook=lambda obj:
                                         archive[obj["array"]] if obj.keys() == {"array"} else obj)

    def run(src, dest):
        for directory in ("packs", "ticks", "checkpoints"):
            (dest / directory).mkdir(parents=True)
        for file in ("manifest.json", "scene.json", "packs/scene.pack", "checkpoints/inputs.npz"):
            shutil.copyfile(src / file, dest / file)
        for k in range(tick+1):
            for file in (f"ticks/{k:06d}.json", f"packs/{k:06d}.pack"):
                shutil.copyfile(src / file, dest / file)
            if (folder / f"{k:06d}.json").is_file():
                for suffix in ("bin", "json"):
                    file = f"checkpoints/{k:06d}.{suffix}"
                    shutil.copyfile(src / file, dest / file)
        saved = take.manifest["cloth_device"]
        device = device_for(setup, saved)
        try:
            solver = create(setup, threads, device, drive, tick)
        except physika_cloth.Error as exc:
            # The constructor enumerates cards again. Only a missing device
            # can invalidate the cached list. Never retry a failed solve.
            surface = device[0] if isinstance(device, list) else device
            if surface == "cpu" or str(exc) != f"no device {surface}":
                raise
            solver = create(setup, threads, device_for(setup, saved, surface), drive, tick)
        try:
            solver.load(data)
            if solver.device() != saved:
                report_cpu(lib, saved[0] if isinstance(saved, list) else saved)
                manifest = dict(take.manifest, cloth_device=solver.device())
                (dest / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
            advance(dest, path, solver, setup, drive, frames, checkpoint_every)
        finally:
            solver.free()
    return Take(_export(take.path, path, run))
