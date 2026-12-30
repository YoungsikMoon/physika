# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compile authored links into the deformable solver's sampled input stream."""
from bisect import bisect_right
from functools import cache
from math import isfinite

import numpy as np

from .schema import Error

KINDS = ("attach", "weld", "glue", "stitch", "strut", "volume")
NONE = 2**32 - 1


def number(value, key, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not isfinite(value) or not 0 <= value <= 3.4e38 or (positive and value == 0)
            or 0 < value < 1.18e-38):
        raise ValueError(f"Invalid {key}. Use finite {'positive' if positive else 'nonnegative'} float32 values.")
    return float(value)


def channel(data, key, *, xyz=False, positive=False, shape=None):
    def checked(value):
        if shape is not None:
            v = np.asarray(value)
            if v.shape != shape or v.dtype.kind not in "iuf" or not np.all(np.abs(v.astype(float)) <= 3.4e38):
                raise ValueError(f"Use finite world XYZ per rest vertex for {key}")
            return v.astype(float)
        if not xyz:
            return number(value, key, positive)
        v = np.asarray(value)
        if v.shape != (3,) or v.dtype.kind not in "iuf" or not np.all(np.abs(v.astype(float)) <= 3.4e38):
            raise ValueError(f"Use three finite world coordinates for {key}")
        return v.astype(float)

    if callable(data):
        return lambda frame, fps: checked(data((frame - 1) / fps))
    if not isinstance(data, dict):
        value = checked(data)
        return lambda frame, fps: value
    if not data or any(type(i) is not int or i < 1 for i in data):
        raise ValueError(f"Use positive integer frame keys for {key}")
    keys = sorted(data)
    values = [checked(data[i]) for i in keys]

    def evaluate(frame, fps):
        j = bisect_right(keys, frame)
        if not j or j == len(keys):
            return values[-1 if j else 0]
        t = (frame - keys[j-1]) / (keys[j] - keys[j-1])
        return values[j-1] * (1-t) + values[j] * t
    return evaluate


def point(scene, endpoint):
    if (not isinstance(endpoint, (list, tuple)) or len(endpoint) != 2
            or isinstance(endpoint[1], (tuple, list, dict, np.ndarray))):
        raise Error("constraint", "endpoint", "Weighted deformable faces are unsupported.",
                    "Use (mesh, vertex_index) for each deformable endpoint.")
    obj, index = endpoint
    if obj not in scene.bodies or not any(r["kind"] == "cloth" and r["targets"] == [obj.key]
                                          for r in scene.records):
        raise ValueError("Declare both meshes with scene.cloth first. Use world targets for prescribed motion.")
    if (isinstance(index, bool) or not isinstance(index, (int, np.integer))
            or not 0 <= index < len(obj.vertices)):
        raise ValueError(f"Invalid point on {obj.name}")
    return obj, int(index)


def rigid_anchor(scene, body, offset):
    from .scene import rotate
    if body not in scene.bodies or any(
            row["kind"] == "cloth" and row["targets"] == [body.key] for row in scene.records):
        raise Error("constraint", "rigid", "A rigid anchor needs a separate body in this scene.",
                    "Declare the rigid body separately from the deformable meshes.")
    if not body.static and not 0 <= body.material.linear_damping <= np.nextafter(np.float32(1), np.float32(0)):
        raise Error("constraint", "rigid", "Full linear damping cancels the rigid reaction.",
                    "Set linear_damping below one or use a static anchor.")
    return rotate(body.orient, offset) + body.position


def declare(scene, kind, a, b=None, *, target=None, anchor=None, surface=None, stiffness=None, strength=1,
            rest=None, break_force=None, break_strain=None, gauge=0, release_frame=None, damping=None):
    if damping is not None:
        raise Error("constraint", "damping", "Per-link damping is unsupported.",
                    "Remove damping from the link. Set material damping on the deformable if appropriate.")
    if kind not in KINDS[:-1] or (b is None) == (target is None):
        raise ValueError("Choose attach, weld, glue, stitch or strut and exactly one endpoint or target")
    a = point(scene, a)
    from .scene import Item, vector
    rigid = None
    if surface is not None:
        if not isinstance(b, Item) or b.static or anchor is not None:
            raise ValueError("Choose a dynamic rigid endpoint and supply surface instead of anchor")
        start, end = map(vector, surface)
        if np.array_equal(start, end):
            raise ValueError("Cast a nonzero local segment through the rigid surface")
        if kind in ("strut", "glue") and rest is None:
            raise ValueError("Specify rest for a surface strut or glue")
        surface = end.copy()
        anchor = start
    if isinstance(b, Item):
        rigid = b, vector((0, 0, 0) if anchor is None else anchor).copy()
        rigid_anchor(scene, *rigid)
        b = None
    elif anchor is not None:
        raise ValueError("An anchor is a local offset on a rigid body")
    elif b is not None:
        b = point(scene, b)
        if a == b:
            raise ValueError("Choose distinct points")
    if release_frame is not None and (type(release_frame) is not int or not 1 <= release_frame < NONE):
        raise ValueError("Use a positive integer release frame")
    if kind in ("weld", "attach") and rest is not None:
        raise ValueError("Weld and attach have zero rest length")
    bind = rest is None and kind in ("strut", "glue")
    if bind and b is None and rigid is None:
        raise ValueError("Give a rest length for a strut or glue to a world target")
    compliance = 0 if stiffness is None else number(1 / number(stiffness, "stiffness", True), "compliance", True)
    drives = (channel(strength, "strength"), None if bind else channel(0 if rest is None else rest, "rest"),
              None if break_force is None else channel(break_force, "break_force", positive=True),
              None if break_strain is None else channel(break_strain, "break_strain", positive=True),
              channel((0, 0, 0) if target is None else target, "target", xyz=True))
    scene._links.append((kind, a, b, rigid, surface, NONE if release_frame is None else release_frame-1,
                         compliance, number(gauge, "gauge"), drives))
    return len(scene._links)-1


def shape_channel(mesh, positions):
    return channel(positions, "rest_shape", shape=mesh.vertices.shape)


class Network:
    def __init__(self, scene, sheets, records, fps):
        self.rows, self.volumes = [], {}
        self.fps = fps
        self.shapes = {}
        self.bodies, self.anchors = {}, {}
        self.gravity = scene.gravity
        self.rays = {}
        offsets, self.fixed = {}, set()
        offset = 0
        for obj, row in zip(sheets, records):
            offsets[obj] = offset
            for i, k in zip(row["pins"], np.broadcast_to(row.get("pin_springs", 0), len(row["pins"]))):
                if k == 0:
                    self.fixed.add(offset+i)
            offset += len(obj.vertices)

        def index(p):
            if p[0] not in offsets:
                raise ValueError("Restore the constraint's cloth record or remove its links")
            return offsets[p[0]] + p[1]

        def world(p):
            from .scene import rotate
            obj, i = p
            return rotate(obj.orient, obj.vertices[i]) + obj.position

        for kind, a, b, rigid, surface, release, compliance, gauge, channels in scene._links:
            i, j = index(a), NONE if b is None else index(b)
            drives = list(channels)
            for slot in (2, 3):
                if drives[slot] is None:
                    drives[slot] = channel(0, "threshold")
            if rigid is not None:
                position = rigid_anchor(scene, *rigid)
                if rigid[0].static:
                    drives[4] = channel(position, "target", xyz=True)
                else:
                    body, local = rigid
                    if surface is not None:
                        self.rays[len(self.rows)] = surface
                    self.anchors[len(self.rows)] = (self.bodies.setdefault(body, len(self.bodies)), *local.tolist())
            if drives[1] is None:
                gap = np.linalg.norm(world(a) - (world(b) if b is not None else position))
                drives[1] = channel(gap, "rest")
            self.rows.append(((i, j, KINDS.index(kind), release, compliance, gauge), drives))
        self.index = index

    def earlier(self, scene, sheets, records, writer):
        """The earlier solver also takes volumes, rest shapes and rigid bodies here."""
        index = self.index
        for obj, (volume, scale) in scene._volumes.items():
            i = index((obj, 0))
            self.volumes[obj] = scale
            self.rows.append(((i, NONE, 5, NONE, 0, 0), (channel(1, "strength"), volume,
                              channel(0, "force"), channel(0, "strain"), channel((0, 0, 0), "target", xyz=True))))

        self.origin = np.zeros(3)
        self.joints = []
        # Passive supports also belong to the rigid world when free bodies
        # are present. They still supply the prescribed deformable surface.
        others = [o for o in scene.bodies if o not in sheets]
        if any(not o.static for o in others):
            for obj in others:
                self.bodies.setdefault(obj, len(self.bodies))
        elif scene.joints:
            raise ValueError("Use a dynamic joint endpoint")
        for joint in scene.joints:
            if np.isfinite(joint.settings[0]) or joint.break_torque is not None:
                raise ValueError("Use permanent joints and put release thresholds on the deformable link")
            for obj in joint.ends:
                if obj in sheets or obj not in scene.bodies:
                    raise ValueError("Use rigid endpoints on joints")
                self.bodies.setdefault(obj, len(self.bodies))
        self.shape_ids = {}
        if self.bodies:
            for obj in self.bodies:
                self.shape_ids[obj] = writer.collision_shape(obj)
            self.assets = writer.assets
            for joint in scene.joints:
                data = [joint.kind, *(self.bodies[o] for o in joint.ends), int(joint.settings[2])]
                for o in joint.ends:
                    p, q = writer.relative_frame(o.position, o.orient, joint.anchor)
                    data.extend((*p, *q))
                self.joints.append(data)

        for mesh, drive in scene._shapes.items():
            index((mesh, 0))
            if np.any(next(row for o, row in zip(sheets, records) if o is mesh).get("shrink", 0)):
                raise ValueError("Include shrink directly in the driven rest shape")
            start = len(self.rows)
            self.shapes[start] = mesh, drive
            for i in range(len(mesh.vertices)):
                self.rows.append(((index((mesh, i)), NONE, 6, NONE, 0, 0), None))

    def partition(self, sheets, records, frames):
        """Keep each native solve in its own index space. A fixed endpoint
        supplies its authored track and consumes no response from the other solve.
        Return None when both endpoints must participate in a coupled step.
        """
        from .scene import rotate

        groups = [[], []]
        count = [0, 0]
        local, guide, pins = [], [], {}
        for obj, row in zip(sheets, records):
            hair = row.get("element") == "hair"
            n = len(obj.vertices)
            for j, point in enumerate(row["pins"]):
                if len(local) + point not in self.fixed:
                    continue
                if "pin_targets" in row:
                    path = np.asarray(row["pin_targets"])
                    if path.shape != (frames, len(row["pins"]), 3):
                        raise ValueError("Match pin_targets to the frame count.")
                    pins[len(local)+point] = lambda frame, fps, track=path[:,j]: track[frame-1]
                else:
                    pins[len(local)+point] = channel(rotate(obj.orient, obj.vertices[point])+obj.position,
                                                     "target", xyz=True)
            local.extend(range(count[hair], count[hair]+n))
            guide.extend([hair]*n)
            count[hair] += n
        for index, ((a,b,kind,release,compliance,gauge), drives) in enumerate(self.rows):
            # No step precedes tick zero. A link released there, or with
            # zero strength throughout its lifetime, contributes only events.
            # Reuse sampled values when writing either solver's input.
            drives[0] = cache(drives[0])
            if release == 0:
                # A split corner still needs its contact identity at the start.
                # No force or solver requirement survives this release.
                if (kind != KINDS.index("weld") or b == NONE or guide[a] or guide[b]
                        or not drives[0](1, self.fps)):
                    continue
            elif not any(drives[0](k+1, self.fps) for k in range(min(frames, release+1))):
                continue
            elif not compliance:
                return None
            if b != NONE and (guide[a] or guide[b]):
                if b not in pins:
                    if a not in pins:
                        return None
                    a,b = b,a
                drives = [*drives[:4], pins[b]]
                b = NONE
            header = (local[a], NONE if b == NONE else local[b], kind, release, compliance, gauge)
            groups[guide[a]].append((index, header, drives))
        return groups

    def write(self, stream, frame):
        if not self.rows and not self.bodies:
            return
        if frame == 1:
            if self.bodies:
                print("R", len(self.bodies), *self.gravity, len(self.assets), len(self.joints), file=stream)
                indices = {}
                for key, asset in self.assets.items():
                    indices[key] = len(indices)
                    print(asset.hex(), file=stream)
                for obj in self.bodies:
                    m = obj.material
                    print(indices[self.shape_ids[obj]], int(not obj.static), obj.margin, obj.mass,
                          m.linear_damping, m.angular_damping, "M", m.friction, m.restitution,
                          *(obj.position-self.origin), *obj.orient, *obj.velocity, *obj.angular_velocity, file=stream)
                for joint in self.joints:
                    print(*joint, file=stream)
            if not self.rows:
                return
            print("L", len(self.rows), file=stream)
        for i, (header, drives) in enumerate(self.rows):
            try:
                if drives is None:
                    if i in self.shapes:
                        mesh, drive = self.shapes[i]
                        points = drive(frame, self.fps)
                        a, b, c = points[mesh.faces].transpose(1, 0, 2)
                        if np.any(np.linalg.norm(np.cross(b-a, c-a), axis=1) == 0):
                            raise ValueError("Remove collapsed triangles in the rest shape")
                        vertices = iter(points)
                    strength, rest, force, strain, xyz = 1, 0, 0, 0, next(vertices)
                else:
                    strength, rest, force, strain, xyz = (f(frame, self.fps) for f in drives)
                a, b, kind, release, compliance, gauge = header
                if (kind < 5 and i not in self.anchors and strength and not compliance and a in self.fixed
                        and (b == NONE or b in self.fixed)):
                    if release and frame-1 <= release:
                        raise ValueError("Remove the overlapping hard pin or provide a finite stiffness")
                    # Only a redundant hard pin needs a zero sample. A released
                    # notch weld still identifies the shared initial corner.
                    strength = 0
                if strain and not (rest or gauge):
                    raise ValueError("Specify a positive gauge for strain at zero rest length")
                if header[2] == 5 and rest <= 1e-6:
                    raise ValueError("Use a rest volume above 1e-6 m³")
                if frame == 1:
                    print(*header, file=stream)
                    if i in self.anchors:
                        print("R", *self.anchors[i], file=stream)
                        if i in self.rays:
                            print("S", *self.rays[i], file=stream)
                print(strength, rest, force, strain, *(xyz-self.origin), file=stream)
            except Exception as exc:
                raise Error("constraint", "sample", f"Frame {frame}: {exc}",
                            "Check the keyed values and function outputs in SI units.",
                            path=f"constraints[{i}]") from exc
