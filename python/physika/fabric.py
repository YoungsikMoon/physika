# SPDX-License-Identifier: MIT OR Apache-2.0
"""Adapt standalone meshes to the cloth engine's batched scene stream."""
from hashlib import sha256
import json
import subprocess

import numpy as np

from . import intent_v2
from .publish import _export, _publish
from .schema import Error, MODULES
from .scene import Writer, executable, rotate, vector
from .take import Take


from .physika_fabrics import FABRICS

# Compliance units of the remaining constrained and plastic scenes.
_LEGACY = dict(cotton=(.18, .00008, .08, .45, .006), silk=(.065, .00015, .3, .22, .004),
               denim=(.42, .00003, .012, .55, .008), leather=(.8, .00006, .004, .62, .009),
               rubber=(1.1, .003, .05, .85, .006), sail=(.25, .000012, .02, .3, .006))
fabric_units = dict(density="kg/m²", warp="N/m", weft="N/m", shear="N/m", linearity="ratio",
                    bend_warp="N m", bend_weft="N m", friction="ratio", thickness="m")
MODULES["cloth"] = dict(
    output="A cloth stream in the take.",
    material="cotton", default_source="Cotton unless specified.",
    example='scene.cloth(banner, material="cotton", pins=[0, 1], wind=(5, 0, 0))',
    targets="One triangle or polygon mesh. Pins are vertex indices.",
    units=fabric_units,
    parameters=dict(pins=dict(unit="vertex group", type="string"),
                    **{"wind_"+axis: dict(unit="m/s", min=-100, max=100) for axis in "xyz"}),
    presets={key: dict(profile=values.copy(), pins="", wind_x=0., wind_y=0., wind_z=0.)
             for key, values in FABRICS.items()})

# Values are in the units consumed by the mapped cloth batch. Per-vertex
# multipliers affect the same edge constraints as imported vertex groups.
FIELD_KINDS = ("FORCE", "VORTEX", "MAGNET", "HARMONIC", "DRAG", "TURBULENCE")
OPTIONS = dict(
    fields=dict(type="scene-wide analytic fields", choices=list(FIELD_KINDS)),
    thickness=dict(unit="m"),
    friction=dict(unit="ratio", min=0),
    pin_targets=dict(type="frames × pins × 3", unit="world m"),
    pin_springs=dict(type="scalar or per pin", unit="N/m", min=0, default=0),
    crease_yield=dict(unit="rad"),
    crease_hardening=dict(unit="H/E", min=0, default=0),
    seams=dict(type="vertex index pairs", unit="zero-based"),
    shrink=dict(type="scalar or per vertex", unit="fraction", default=0),
    stretch_scale=dict(type="scalar or per vertex", unit="ratio", default=1),
    bend_scale=dict(type="scalar or per vertex", unit="ratio", default=1),
    pressure=dict(unit="Pa", default=0),
    self_distance=dict(unit="m", min=0),
    self_friction=dict(unit="ratio", min=0, default=0),
    damping=dict(unit="1/s", min=0, default=150),
    air_drag=dict(unit="1/s", min=0, default=0),
    entrainment=dict(unit="ratio", min=0, default=1),
    backface_cull=dict(type="boolean", default=False),
)


def field(kind, *, strength, origin=(0, 0, 0), axis=(0, 0, 1), shape="POINT",
          falloff="SPHERE", side=0, inverse_square=False, global_coords=False,
          distance=(0, -1, 0), radial=(0, -1, 0), seed=0, weight=1,
          damping=0, flow=0, size=0, noise=0):
    if (kind not in FIELD_KINDS or shape not in ("POINT", "LINE", "PLANE")
            or falloff not in ("SPHERE", "TUBE", "CONE") or side not in (-1, 0, 1)
            or type(seed) is not int or not 0 <= seed <= 0xffffffff
            or type(inverse_square) is not bool or type(global_coords) is not bool):
        raise ValueError("Invalid analytic cloth field")
    axis = vector(axis)
    length = np.linalg.norm(axis)
    if length == 0:
        raise ValueError("Expected a nonzero field axis")
    scalars = vector([weight, strength, damping, flow, size, noise], 6)
    return dict(kind=kind, shape=shape, falloff=falloff, side=int(side), seed=seed,
                inverse_square=inverse_square, global_coords=global_coords,
                origin=vector(origin).tolist(), axis=(axis / length).tolist(),
                distance=vector(distance).tolist(), radial=vector(radial).tolist(),
                **dict(zip(("weight", "strength", "damping", "flow", "size", "noise"), scalars.tolist())))


# A stable, independent gradient lattice for the mapped cloth stream.
SEED = "Physika turbulence 1"  # another one changes every bake with Turbulence
PERMUTATION = tuple(sorted(range(256), key=lambda i: sha256(f"{SEED} {i}".encode()).digest()))


def write_field(stream, f, fps, frame):
    # The mapped cloth stream takes an absolute destination-frame seed.
    seed = (f["seed"] + frame) & 0xffffffff if f["noise"] > 0 else 0
    print(f["kind"], f["shape"], f["falloff"], f["side"], int(f["inverse_square"]),
          int(f["global_coords"]), seed, *f["origin"], *f["axis"], *f["distance"],
          *f["radial"], fps, f["weight"], f["strength"], f["damping"], f["flow"], f["size"],
          f["noise"], *(PERMUTATION if f["kind"] == "TURBULENCE" else ()), file=stream)


def controls(count, indices, overrides):
    indices = list(map(int, indices))
    if len(indices) != len(set(indices)):
        raise ValueError("Pin indices must be unique")
    result = dict(pins=indices)
    for key, spec in OPTIONS.items():
        if key not in overrides:
            continue
        value = overrides.pop(key)
        if key == "fields":
            result[key] = [field(**f) for f in value]
            continue
        if key == "backface_cull":
            if type(value) is not bool:
                raise ValueError("Expected a boolean for backface_cull")
            result[key] = value
            continue
        a = np.asarray(value)
        if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError(f"Expected finite numbers for {key}")
        if key == "seams":
            if a.size == 0:
                continue
            if (a.ndim != 2 or a.shape[1] != 2 or a.dtype.kind not in "iu"
                    or a.min() < 0 or a.max() >= count or (a[:, 0] == a[:, 1]).any()):
                raise ValueError("Use pairs of distinct in-range seam vertices")
        elif key == "pin_targets":
            if not indices or a.ndim != 3 or a.shape[1:] != (len(indices), 3):
                raise ValueError("Supply one XYZ per pin per frame")
        else:
            size = len(indices) if key == "pin_springs" else count
            mapped = key in ("pin_springs", "stretch_scale", "bend_scale", "shrink")
            if a.ndim and (not mapped or a.shape != (size,)):
                raise ValueError(f"Invalid dimensions for {key}")
            if (("min" in spec and (a < spec["min"]).any())
                    or (key == "shrink" and (a >= 1).any())
                    or ((key.endswith("_scale") or key in ("thickness", "crease_yield")) and (a <= 0).any())):
                raise ValueError(f"Invalid {key}")
        if key in ("pin_springs", "crease_yield", "crease_hardening"):
            # A nonzero spring consumes a target each frame. Keep that
            # decision identical to the engine's binary32 comparison.
            with np.errstate(over="ignore", under="ignore"):
                springs = a.astype("<f4")
            if not np.isfinite(springs).all() or ((a > 0) & (springs == 0)).any():
                raise ValueError(f"Use {key} values representable as float32")
            a = springs
        result[key] = a.tolist()
    if "crease_hardening" in result and "crease_yield" not in result:
        raise ValueError("Specify crease_yield with crease_hardening")
    return result


def collider(o):
    if o.kind in ("BOX", "SPHERE"):
        return " ".join(map(str, (o.kind, *o.data)))
    edges = np.sort(np.vstack([o.faces[:, [i, (i+1) % 3]] for i in range(3)]), axis=1)
    closed = np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    return ("MESH" if closed else "SHELL") + " " + str(len(o.faces))


def element_rest(stream, obj, row, frames, fps, directors, origin):
    points = rotate(obj.orient, obj.vertices) + obj.position - origin
    n = len(points)
    if obj.velocity.any() or obj.angular_velocity.any():
        raise ValueError("Start guides and solids at rest and drive them with sampled attachments")
    if row["element"] == "hair":
        offsets = row["offsets"]
        count = len(offsets)-1
        print("H4", count, n, frames, fps, row["steps"], 0, 0,
              row["radius"], row["density"], row["young"], row["shear"], row["drag"],
              *([0]*12), file=stream, flush=True)
        roots = np.asarray(offsets[:-1])
        tangent = points[roots+1] - points[roots]
        normal = np.cross(tangent, np.eye(3)[np.argmin(np.abs(tangent), axis=1)])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        directors.extend(normal)
        # Only the H4 rest block uses packed columns. M1 motion samples
        # retain scene-wide target order followed by all directors.
        for column in (np.diff(offsets).astype("<u4"), np.full(count, row["root_pins"], "<u4"),
                       normal.astype("<f4"), np.tile(np.array([1, 1, 0], "<f4"), (count, 1)),
                       points.astype("<f4")):
            stream.buffer.write(column.tobytes())
    else:
        print("B3", 1, n, len(obj.faces), len(row["cells"]), frames, fps, row["steps"], 512, 0, file=stream)
        print(n, row["thickness"], 0, 0, 0, 0, file=stream)
        hard = np.zeros(n, int)
        hard[row["pins"]] = 1
        np.savetxt(stream, np.column_stack((points, hard)), fmt="%.9g %.9g %.9g %d 0 0")
        np.savetxt(stream, obj.faces, fmt="%d")
        print(row["young"], row["poisson"], row["density"], file=stream)
        np.savetxt(stream, row["cells"], fmt="%d")
    row.update(vertices=n, triangles=len(obj.faces))
    return points[sorted(row["pins"])][None]


def cloth_rest(scene, sheets, records, frames, stream, network, fps, fields, bodies, fixed):
    faces = []
    count = sum(len(o.vertices) for o in sheets)
    seams = []
    cage = any("spring_cage" in row for row in records)
    if cage:
        from .tearing import write_cage
        if len(records) != 1 or bodies:
            raise ValueError("Bake a single tearable Soft Body cage per take")
        write_cage(stream, sheets[0], records[0], frames, fps, network.origin)
    else:
        # Zero requests the scripted solver clock, sweeping every elastic step.
        print(0, 0, len(sheets), count, sum(len(r.get("seams", [])) for r in records), fields,
              sum(len(o.faces) for o in sheets), frames, bodies, fps, 0, file=stream)
        if fields and np.any(network.origin):
            print("O", *network.origin, file=stream)
        for o, row in zip(sheets, records):
            material = row["material"]
            if material not in _LEGACY:
                raise ValueError(f"material={material!r} is unavailable with legacy constraints. Use cotton.")
            profile = row["profile"] = dict(zip(("density", "stretch", "bend", "friction", "shell"),
                                                _LEGACY[material]))
            profile["shell"] = row.get("thickness", profile["shell"])
            profile["friction"] = row.get("friction", profile["friction"])
            # Material pressure is in Pa, a closed shell's in units of its scale.
            pressure = row.get("pressure", 0) / network.volumes.get(o, 1)
            if (o in network.volumes and pressure and
                    not float(np.finfo("f4").tiny) <= abs(pressure) <= float(np.finfo("f4").max)):
                raise Error("constraint", "pressure_range", f"Pressure offset out of range on {o.name}.",
                            "Use a pressure to scale ratio representable as a normal float32 value.")
            print(len(o.vertices), *(profile[k] for k in ("density", "stretch", "bend", "friction", "shell")),
                  row.get("self_distance", 2*profile["shell"]), row.get("self_friction", 0),
                  row.get("entrainment", 1), pressure, *scene.gravity,
                  row.get("damping", 150), int(row.get("backface_cull", False)), row.get("air_drag", 0),
                  file=stream)
            if "crease_yield" in row:
                print("Y", row["crease_yield"], row.get("crease_hardening", 0), file=stream)
            if o in network.volumes:
                print("P", -1, network.volumes[o], file=stream)
    offset = 0
    for o, row in zip(sheets, records):
        local = rotate(o.orient, o.vertices)
        points = local + o.position - network.origin
        velocity = o.velocity + np.cross(o.angular_velocity, local)
        pins = row["pins"]
        spring = np.zeros(len(points), dtype="<f4")
        spring[pins] = row.get("pin_springs", 0)
        hard = np.zeros(len(points), bool)
        hard[pins] = spring[pins] == 0
        velocity[hard] = 0
        targets = points[sorted(pins)][None].astype("<f4")
        if "pin_targets" in row:
            animated = np.asarray(row.pop("pin_targets")) - network.origin
            if animated.shape != (frames, len(pins), 3) or not np.allclose(
                    animated[0].astype(points.dtype), points[pins], rtol=0, atol=1e-6):
                raise ValueError("Match the frame count and start pin targets at the mesh positions")
            # The solver consumes goals in ascending vertex order.
            # Round once before decimal formatting. Nine significant
            # digits preserve a binary32 value, but formatting a double
            # first can push a near-midpoint sample to the other side.
            targets = animated[:, np.argsort(pins)].astype("<f4")
        fixed.append(targets)
        scales = np.broadcast_arrays(np.ones(len(points)), 1. - np.asarray(row.get("shrink", 0)),
                                     row.get("stretch_scale", 1), row.get("bend_scale", 1))
        if not cage:
            np.savetxt(stream, np.column_stack((points.astype("<f4"), velocity, hard, spring, *scales[1:])),
                   fmt="%.9g " * 6 + "%d" + " %.9g" * 4)
        seams.extend((a+offset, b+offset) for a, b in row.get("seams", []))
        faces.append(o.faces + offset)
        offset += len(points)
        row.update(vertices=len(points), triangles=len(o.faces))
    triangles = np.vstack(faces).astype("<u4")
    if not cage:
        np.savetxt(stream, triangles, fmt="%d")
    for seam in seams:
        print(*seam, file=stream)
    return triangles


def prepare(scene, path, frames, stream, network=None):
    records = scene.intent()
    objects = {o.key: o for o in scene.bodies}
    sheets = []
    for row in records:
        obj = objects.pop(row["targets"][0], None)
        if obj is None:
            raise ValueError("Use a distinct unfractured mesh for each cloth record")
        sheets.append(obj)
    writer = Writer(scene._registry, sheets, [], [], [], 1, frames)
    writer.world(1, scene.gravity, 1, scene.stepping)
    from .constraints import Network
    if network is None:
        network = Network(scene, sheets, records, float(writer.render.fps))
    network.earlier(scene, sheets, records, writer)
    # Localize before the worker sees binary32 bind positions or targets.
    # A single translation keeps links and rigid contacts in the same frame.
    if any("element" not in row for row in records):
        from .tearing import _crack_origin
        rest = np.vstack([rotate(o.orient, o.vertices)+o.position for o in sheets+list(objects.values())])
        grips = [np.asarray(r["pin_targets"]).reshape(-1,3) for r in records if "pin_targets" in r]
        origin = _crack_origin(rest, np.vstack(grips) if grips else None)
        # Leave already well-resolved takes in world coordinates.
        if np.any(np.abs(origin) > np.ptp(rest, axis=0).max()):
            network.origin = origin
            writer.manifest["cloth_origin"] = origin.tolist()
    for obj in network.bodies:
        if not obj.static:
            objects.pop(obj.key)
    faces, fixed = [], []
    fields = [f for row in records for f in row.get("fields", [])]
    fps = float(writer.render.fps)
    directors = []
    if any("element" in row for row in records):
        print("M1", len(records), len(objects), len(fields), file=stream)
        offset = 0
        for obj, row in zip(sheets, records):
            if "element" in row:
                if obj in scene._volumes or obj in scene._shapes:
                    raise ValueError("Animated rest shapes and pressure chambers require a cloth surface")
                print("F", row["friction"], file=stream)
                fixed.append(element_rest(stream, obj, row, frames, fps, directors, network.origin))
            else:
                cloth_rest(scene, [obj], [row], frames, stream, network, fps, 0, 0, fixed)
            faces.append(obj.faces + offset)
            offset += len(obj.vertices)
        triangles = np.vstack(faces).astype("<u4")
    else:
        triangles = cloth_rest(scene, sheets, records, frames, stream, network, fps, len(fields), len(objects), fixed)
    network.write(stream, 1)
    for frame in range(frames):
        if frame:
            for row in records:
                wind = (scene._winds[row["name"]](frame + 1, fps) if row["name"] in scene._winds
                        else [row["wind_" + axis] for axis in "xyz"])
                if np.max(np.abs(wind)) > 100:
                    raise ValueError("Keep wind components within ±100 m/s")
                print(*wind, *scene.gravity, file=stream)
            for f in fields:
                write_field(stream, f, float(writer.render.fps), frame + 1)
            for points in fixed:
                if points.shape[1]:
                    np.savetxt(stream, points[frame if len(points) > 1 else 0], fmt="%.9g")
            for director in directors:
                print(*director, file=stream)
        for o in objects.values():
            if not frame:
                print(collider(o), file=stream)
                if o.kind not in ("BOX", "SPHERE"):
                    np.savetxt(stream, o.vertices[o.faces].reshape(-1, 3), fmt="%.9g")
            print(*(o.position-network.origin), *o.orient, file=stream)
        if frame:
            network.write(stream, frame + 1)
    schemas = {"cloth": intent_v2.columns(3, "P:f32x3:m v:f32x3:m/s"),
               "cloth.faces": intent_v2.columns(0, "vertices:u32x3")}
    if network.bodies:
        schemas["anchors"] = intent_v2.columns(3, f"{intent_v2.POSE} {intent_v2.VELOCITY}")
        writer.manifest["anchors"] = [dict(name=o.name, kind=o.kind, mass=o.mass, margin=o.margin,
                                           vertices=o.vertices.tolist(), faces=o.faces.tolist())
                                      for o in network.bodies]
        writer.manifest["rigid_links"] = {str(i): list(a) for i, a in network.anchors.items() if i not in network.rays}
        writer.manifest["rigid_surfaces"] = {
            str(i): [*network.anchors[i], *end.tolist()] for i, end in network.rays.items()
        }
    if network.rows:
        schemas["constraints"] = intent_v2.columns(1, "cause:u32 tick:i64:tick fraction:f32 load:f32:N strain:f32 substep:u32 steps:u32")
        writer.manifest["constraints"] = [list(header) for header, _ in network.rows]
    writer.manifest.update(schemas=schemas, cloth=records,
                           clock=intent_v2.clock(writer.render, writer.scales, frames-1))
    writer.codec.write(path, writer.manifest, {"cloth.faces": {"vertices": triangles}}, {}, [])


def failure(status, stderr):
    message = stderr.decode(errors="replace").strip()
    terminal = message.splitlines()[-1] if message else ""
    needs_gpu = "This cloth bake needs a usable Metal or Vulkan GPU."
    if terminal.startswith("ERROR {"):
        detail = json.loads(terminal[6:])
        if status == 77:
            detail.update(module="cloth", code="cloth.gpu", message=f'{needs_gpu} {detail["message"]}')
        return Error.from_engine(detail, f'{detail["message"]} {detail["fix"]}')
    if status == 77:
        return Error("cloth", "gpu", f"{needs_gpu} {message}".rstrip(),
                     "Install a supported graphics driver or use a computer with a supported GPU.")
    return Error("cloth", "solve", message or f"Cloth worker exited with status {status}",
                 "Check the worker message, mesh topology and bake limits.")


def retain(dest, path, error):
    if (dest/"ticks"/"000000.json").exists():
        # Preserve the verified prefix without occupying the requested
        # final path or replacing an earlier failed attempt.
        from uuid import uuid4
        from pathlib import Path
        target = Path(path).absolute()
        partial = target.with_name(f"partial-{uuid4().hex}.vsim")
        try:
            frames_kept = sum(1 for _ in Take(dest).ticks())
            _publish(dest, partial)
        except (OSError, ValueError) as exc:
            error.args = (f"{error} Could not retain the partial bake. {exc}",)
            raise error from exc
        error.report.update(partial=str(partial), frames=frames_kept)
        error.args = (f"{error} Good frames kept in {partial}.",)


def thread_count(threads, default):
    if threads is None:
        return default
    if type(threads) is not int or not 1 <= threads <= 2**31-1:
        raise ValueError("Use a positive integer for threads.")
    return threads


def bake(scene, path, frames, threads=None, checkpoint_every=None):
    rows = scene.intent()
    objects = {o.key: o for o in scene.bodies}
    sheets = []
    for row in rows:
        obj = objects.pop(row["targets"][0], None)
        if obj is None:
            raise ValueError("Use a distinct unfractured mesh for each cloth record")
        sheets.append(obj)
    network = None
    coupled = scene.joints or any(not o.static for o in objects.values())
    if not coupled and not any("crease_yield" in r or r.get("spring_cage", {}).get("plastic") for r in rows):
        from . import deform
        from .constraints import Network
        network = Network(scene, sheets, rows, float(scene._registry.render.fps))
        groups = network.partition(sheets, rows, frames) if network.rows else ([], [])
        if groups is not None:
            return deform.bake(scene, path, frames, sheets, rows, list(objects.values()), threads,
                               checkpoint_every, groups, [h for h,_ in network.rows])
    for row in rows:
        if row.get("element") == "solid" and row.get("cell_size"):
            raise ValueError(f"{row['name']} uses tetrahedra on the earlier solver. Remove cell_size for this bake.")
    if any(r.get("element") == "solid" and r.get("self_friction") for r in rows):
        raise ValueError("Solid self_friction is unavailable on the earlier solver. "
                         "Remove self_friction or bake without free rigid bodies, hard links and plasticity.")
    if scene._colliders or checkpoint_every is not None:
        raise ValueError("Remove scene.collider and checkpoint_every for coupled, tearing or plastic bakes.")
    if any(r.get("element") == "solid" and ("cells" not in r or r["viscosity"] or r["air_drag"]
           or "pin_targets" in r or "pin_springs" in r) for r in rows):
        raise ValueError("For coupled solids supply tetrahedra and use constraints for motion without damping or air_drag.")

    def run(scene, dest):
        with executable("physika_cloth") as engine:
            source = engine.parent / "scene"
            with source.open("w", newline="\n") as stream:
                prepare(scene, dest, frames, stream, network)
            # The last three arguments are the checkpoint folder, last tick
            # (UINT32_MAX means the whole take) and processor worker count.
            args = [engine, source, dest, "", str(2**32-1), str(thread_count(threads, 1))]
            result = subprocess.run(args, capture_output=True)
            if result.returncode:
                error = failure(result.returncode, result.stderr)
                retain(dest, path, error)
                raise error
            Take(dest)
    return Take(_export(scene, path, run))
