# SPDX-License-Identifier: MIT OR Apache-2.0
from functools import cached_property
from pathlib import Path

from physika_vsim import Reader, inspect as inspect_indexes
from .publish import _export, _publish
from .schema import Error, public


@public("resume", "Use a saved tick of a trusted take from the same build.")
def resume(source, path, *, tick, threads=None, checkpoint_every=None):
    from .scene import solve

    if type(tick) is not int or tick < 0 or not (Path(source) / "checkpoints" / f"{tick:06d}.json").is_file():
        raise Error("cli", "resume", "Missing checkpoint.", "Select a saved tick.", path="tick")
    if (Path(source) / "checkpoints" / "inputs.npz").is_file():
        from .deform import resume as resume_cloth
        return resume_cloth(source, path, tick, threads, checkpoint_every)
    return solve(source, path, threads, checkpoint_every, tick)


def inspect_take(path):
    """Read indexes once, including standalone cloth declarations when present."""
    import json

    report = inspect_indexes(path)
    if "cloth" in report["schemas"]:
        manifest = json.loads((Path(path) / "manifest.json").read_bytes())
        if "cloth" in manifest:
            report.update(modules=["cloth"], intent=manifest["cloth"],
                          warnings=[w for tick in report["ticks"] for w in tick["warnings"]])
    return report


class Take(Reader):
    @cached_property
    def warnings(self):
        """Messages on published samples, including their one-based frame numbers."""
        return [w for k in self.ticks() for w in self.index(k)["warnings"]]

    def inspect(self):
        return inspect_take(self.path)

    def constraint_events(self, tick):
        """First transitions through tick, ordered by time then declaration ID."""
        if "constraints" not in self.manifest:
            return []
        columns = {key: self.array(tick, "constraints", key, dtype)
                   for key, dtype in (("cause", "<u4"), ("tick", "<i8"), ("fraction", "<f4"),
                                      ("load", "<f4"), ("strain", "<f4"),
                                      ("substep", "<u4"), ("steps", "<u4"))}
        events = []
        for i, cause in enumerate(columns["cause"]):
            if cause:
                event = {k: v[i].item() for k, v in columns.items()}
                event.update(id=i, cause=("active", "release", "force", "strain")[cause])
                events.append(event)
        return sorted(events, key=lambda e: (e["tick"], e["fraction"], e["id"]))

    def poses(self, tick):
        """Map visible piece IDs to (XYZ position, XYZW quaternion)."""
        if "cloth" in self.manifest:
            return {}
        poses = {
            int(i): (p, q)
            for i, p, q, flags in zip(
                self.array(tick, "pieces", "id", "<u8"),
                self.array(tick, "pieces", "P", width=3),
                self.array(tick, "pieces", "orient", width=4),
                self.array(tick, "pieces", "flags", "<u4"),
                strict=True,
            )
            if flags & 1 and int(i) not in self._domains
        }
        if "impact.poses" in self.manifest["schemas"]:
            poses.update(
                {
                    int(i): (p, q)
                    for i, p, q in zip(
                        self.array(tick, "impact.poses", "id", "<u8"),
                        self.array(tick, "impact.poses", "P", width=3),
                        self.array(tick, "impact.poses", "orient", width=4),
                        strict=True,
                    )
                }
            )
        return poses

    @property
    def fps(self):
        from fractions import Fraction

        (span,) = self.manifest["clock"]["spans"]
        return float(1 / Fraction(span["dt"]))

    def array(self, tick, table, name, dtype="<f4", width=1):
        import numpy as np

        if name == "P" and table in ("cloth", "anchors") and "cloth_origin" in self.manifest:
            values = self._world_points(tick, table).astype(dtype, copy=False).ravel()
        else:
            values = np.frombuffer(self.column(tick, table, name), dtype)
        return values.reshape(-1, width) if width > 1 else values

    def _world_points(self, tick, table):
        # Surfaces retain the double precision translation. Only array()
        # converts back to the requested column dtype.
        import numpy as np

        points = np.frombuffer(self.column(tick, table, "P"), "<f4").reshape(-1, 3)
        if "cloth_origin" in self.manifest:
            points = points + self.manifest["cloth_origin"]
        return points

    def meshes(self):
        import numpy as np
        import struct
        from functools import lru_cache

        @lru_cache(None)
        def geometry(index):
            key = self.manifest["prototypes"][index]["mesh"]
            if not key:
                raise ValueError("Export requires render meshes from a standalone scene")
            raw = self.asset(key)
            n, t = struct.unpack_from("<II", raw)
            return (
                np.frombuffer(raw, "<f4", 3 * n, 8).reshape(-1, 3),
                np.frombuffer(raw, "<u4", 3 * t, 8 + 12 * n).reshape(-1, 3),
            )

        if "cloth" in self.manifest:
            return
        names = {int(o["piece"]): o["name"] for o in self.manifest["objects"]}
        for i, proto, flags in zip(
            self.array(0, "pieces", "id", "<u8"),
            self.array(0, "pieces", "proto", "<u4"),
            self.array(0, "pieces", "flags", "<u4"),
            strict=True,
        ):
            if flags & 1 and int(i) not in self._domains:
                yield int(i), (names[int(i)], *geometry(proto))

    @cached_property
    def _cloth_faces(self):
        """Triangle indices into the concatenated cloth position column."""
        import numpy as np

        refs = self.scene["tables"]["cloth.faces"]["columns"]["vertices"]
        return np.frombuffer(self._read(refs, -1), "<u4").reshape(-1, 3)

    def cloth_faces(self):
        return self._cloth_faces

    def export_tear(self, path, sheet=0):
        """Write discrete mesh samples for Blender without retaining all ticks in RAM."""
        from .tearing import write_samples
        origin = self.manifest.get("cloth_origin", (0., 0., 0.))

        def samples():
            for tick in self.ticks():
                points, faces = self.cloth_surface(tick, sheet)
                yield (points-origin).astype("<f4"), faces

        write_samples(path, samples(), origin)

    def cloth_surface(self, tick, sheet=0):
        """World points and local triangle indices after all breaks through tick."""
        if not 0 <= sheet < len(self.manifest["cloth"]):
            raise IndexError("Choose a cloth sheet in declaration order")
        return next(self._cloth_surfaces(tick, sheet))[1:]

    def _cloth_surfaces(self, tick, sheet=None):
        """Read the combined columns once, then join each sheet's intact welds."""
        from .tearing import surface

        points, faces = self._world_points(tick, "cloth"), self.cloth_faces()
        causes = None
        v = f = 0
        for i, row in enumerate(self.manifest["cloth"]):
            nv, nf = row["vertices"], row["triangles"]
            if sheet is None or i == sheet:
                x, t = points[v:v+nv], faces[f:f+nf] - v
                if "tear_welds" in row:
                    if causes is None:
                        causes = self.array(tick, "constraints", "cause", "<u4")
                    x, t = surface(x, t, row["tear_welds"], causes)
                yield row["name"], x, t
            v += nv
            f += nf

    @cached_property
    def liquids(self):
        return [r for r in self.manifest["intent"] if r["kind"] == "liquid"]

    @cached_property
    def _domains(self):
        return self._liquid_exclusions

    def _phase(self, tick, table):
        if any(c["name"] == "liquid.phase" for c in self.manifest["schemas"][table]):
            return self.array(tick, table, "liquid.phase", "<u4")

    @cached_property
    def _flights(self):
        return {}

    @cached_property
    def _liquid_spans(self):
        from fractions import Fraction

        return [(s["ticks"], float(Fraction(s["dt"]))) for s in self.manifest["clock"]["spans"]]

    def _liquid_interval(self, tick):
        """Duration and last running pose, skipping any pause in one pass."""
        start = previous = 0
        for count, dt in self._liquid_spans:
            end = start + count
            if tick <= end:
                if dt and tick > start + 1:
                    previous = tick - 1
                return dt, previous
            if dt:
                previous = end
            start = end
        raise ValueError("Liquid tick outside the simulation clock.")

    def _spray(self, tick, table, row):
        # Sequential exports need one extra frame of state. On a seek,
        # replay the flight clock so a past wind split stays in force.
        import numpy as np
        from .liquid_surface import (spray_cloud, particle_radii, drop_batches, drop_ids, _offset,
                                     frame_cuts, _project, mist_share, MIST_SLOT)
        last, flight = self._flights.get(table,(-1,None))
        if tick<=last:
            last, flight = -1,None
        h = row["voxel"]
        specific = row.get("profile",{}).get("density",1000)*np.linalg.norm(self.manifest.get("gravity",(0,0,-9.81)))
        for k in range(last+1,tick+1):
            phase = self._phase(k,table)
            mask = (phase==1)|(phase==4)
            ids = self.array(k,table,"liquid.id","<u8")[mask]
            p = np.column_stack((self.array(k,table,"P",width=3)[mask], self.array(k,table,"liquid.weight")[mask],
                                 self.array(k,table,"v",width=3)[mask], self.array(k,table,"liquid.age")[mask]))
            dt = self._liquid_interval(k)[0] if flight is not None else None
            flight = spray_cloud(p,h,ids,flight,dt,specific)
        self._flights[table] = tick,flight
        counts = flight.counts.astype(int)
        r = particle_radii(p[:,3],h).astype("f")
        # Keep only the exported samples between batches. All slots
        # contribute to sizing, but only coarse drops need offsets.
        parts = []
        bounds = row.get("bounds")
        if bounds is not None:
            bounds = np.asarray(bounds,dtype=float)
        if len(counts):
            _, boxes, bodies = frame_cuts(self,tick,row)
        for rows, draw in drop_batches(ids,r,counts):
            small, mist, number = mist_share(draw)
            i, slot = np.nonzero(~small)
            parent = rows[i]
            offset = _offset(ids[parent],slot,counts[parent])
            xyz = p[parent,:3]+offset*(1.75*r[parent]+flight.travel[parent])[:,None]
            _project(xyz,bounds,boxes,bodies=bodies)
            velocity = p[parent,4:7]+offset*flight.recoil[parent,None]
            parts.append((xyz.astype("f"),velocity.astype("f"),draw[i,slot].astype("f"),
                          drop_ids(ids[parent],slot),np.ones(len(i),"i")))
            fine = number>0
            parent = rows[fine]
            parts.append((p[parent,:3],p[parent,4:7],mist[fine].astype("f"),
                          drop_ids(ids[parent],np.uint64(MIST_SLOT)),number[fine]))
        if not parts:
            return p[:,:3],p[:,4:7],r,ids,counts.astype("i")
        return tuple(map(np.concatenate,zip(*parts)))

    def liquid_points(self, tick):
        """Yield (name, phase, positions, velocities, radii, IDs, counts) for each particle layer."""
        import numpy as np
        from .liquid_surface import particle_radii

        for i, row in enumerate(self.liquids):
            table = f"liquid.{i}"
            phase = self._phase(tick, table)
            if phase is None:
                continue
            yield row["name"], "spray", *self._spray(tick,table,row)
            xyz = self.array(tick, table, "P", width=3)
            velocity = self.array(tick, table, "v", width=3)
            ids = self.array(tick, table, "liquid.id", "<u8")
            area = self.array(tick, table, "liquid.area")
            for value, label in enumerate(("foam", "bubbles"), 2):
                mask = phase == value
                radii = particle_radii(-area[mask], row["voxel"])
                yield row["name"], label, xyz[mask], velocity[mask], radii, ids[mask], np.ones(len(radii),"i")

    @cached_property
    def _material_rows(self):
        return {}

    @cached_property
    def _receivers(self):
        return {}

    def surfaces(self, tick):
        """Named world-space triangle meshes, in declaration order."""
        import numpy as np
        from .liquid_surface import Receivers, material_rows, surface_frame, wet_contacts

        for i, row in enumerate(self.liquids):
            table = f"liquid.{i}"
            xyz = self.array(tick, table, "P", width=3)
            weight = self.array(tick, table, "liquid.weight")
            phase = self._phase(tick, table)
            if phase is not None:
                bulk = phase == 0
                xyz, weight = xyz[bulk], weight[bulk]
            if not len(xyz):
                yield row["name"], xyz, np.empty((0, 3), "<i4")
                continue
            cuts = Receivers(self, tick, row)
            contacts = None
            columns = (xyz, weight)
            if cuts.solids or len(cuts.bodies):
                dt, prior = self._liquid_interval(tick) if tick else (None, None)
                last, previous = self._receivers.get(table, (None, None))
                if dt and last != prior:
                    previous = Receivers(self, prior, row).history()
                motion, body_motion = cuts.motion(previous if tick else None, dt)
                if dt != 0:
                    self._receivers[table] = tick, cuts.history()
                gravity = np.linalg.norm(self.manifest.get("gravity", (0, 0, -9.81)))
                contacts = wet_contacts(cuts.boxes, cuts.frames, motion, body_motion, row["voxel"], gravity)
                velocity = self.array(tick, table, "v", width=3)
                columns += (velocity[bulk] if phase is not None else velocity,)
            rows = ids = None
            if tick and any(c["name"] == "liquid.id" for c in self.manifest["schemas"][table]):
                # Index tick zero even when the first requested frame is a seek.
                if table not in self._material_rows:
                    seed = self.array(0, table, "P", width=3)
                    keys = self.array(0, table, "liquid.id", "<u8")
                    self._material_rows[table] = material_rows(seed, keys, row["voxel"])
                rows = self._material_rows[table]
                if rows is not None:
                    ids = self.array(tick, table, "liquid.id", "<u8")
                    if phase is not None:
                        ids = ids[bulk]
            points, faces, *_ = surface_frame(
                np.column_stack(columns), row["voxel"], row.get("smoothing", 4),
                row.get("samples", 3), row.get("bounds"), cuts.solids, cuts.bodies, contacts, rows, ids, transfer=None)
            yield row["name"], points, faces
        if "cloth" in self.manifest:
            yield from self._cloth_surfaces(tick)
            if self.manifest.get("anchors"):
                from .scene import Scene, rotate
                positions = self._world_points(tick, "anchors")
                rotations = self.array(tick, "anchors", "orient", width=4)
                shapes = Scene()
                for i, body in enumerate(self.manifest["anchors"]):
                    name = body["name"]
                    if "vertices" in body:
                        yield name, positions[i] + rotate(rotations[i], np.array(body["vertices"])), np.array(body["faces"])
                        continue
                    size = body["size"]
                    obj = (shapes.box(name, size=2*np.asarray(size)) if body["kind"] == "BOX"
                           else shapes.sphere(name, radius=size[0]))
                    yield name, positions[i] + rotate(rotations[i], obj.vertices), obj.faces

    def frames(self):
        """Stream births, visible transforms and live chips including settled chips."""
        import numpy as np
        from .intent_v2 import impact_births

        chips = {}
        for k in self.ticks():

            def read(table, name, dtype="<f4", width=3):
                return self.array(k, table, name, dtype, width)

            if "cloth" in self.manifest:
                yield k, {}, {}, {}
                continue
            births = dict(self.meshes()) if not k else {}
            poses = self.poses(k)
            if "impact.births" in self.manifest["schemas"]:
                for i, (_, _, vertices, faces) in impact_births(self, k):
                    if i in poses:  # A shard can retire in its birth tick.
                        births[i] = ("Shard", vertices, faces[:, 1:].copy())
            for i, p, angles, scale, material in zip(
                read("debris", "id", "<u8", 1),
                read("debris", "P"),
                read("debris", "rigid.euler"),
                read("debris", "scale"),
                read("debris", "material", "<u4", 1),
            ):
                chips[int(i)] = (p, angles, scale, int(material))
            yield k, births, poses, chips.copy()

    @public("export", "Choose a fresh directory and a volume take.")
    def export_vdb(self, path):
        """Export one numbered VDB sequence per smoke or fire grid."""
        from tempfile import TemporaryDirectory
        import re
        from physika_vsim import digest

        target = Path(path).absolute()
        grids = [name for name in self.manifest["grids"] if re.fullmatch(r"(dust|fire)[.][0-9]+", name)]
        if not grids:
            raise ValueError("No volume grids in this take")
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / "vdb"
            for name in grids:
                folder = staged / name
                folder.mkdir(parents=True)
                for k in self.ticks():
                    expected = self.index(k).get("vdb", {}).get(name)
                    if expected is None:
                        raise Error("export", "unverified_volume",
                                    "Physika cannot verify this volume. Bake again to export VDB files.",
                                    "You can still play the existing bake in Blender.")
                    source = self.path / "vdb" / name / f"{k:06}.vdb"
                    hashes = bytearray()
                    with source.open("rb") as src, (folder / f"{k+1:07}.vdb").open("wb") as dst:
                        while block := src.read(1 << 20):
                            hashes.extend(digest(block).encode("ascii"))
                            dst.write(block)
                    if digest(hashes) != expected:
                        raise ValueError(f"Damaged volume frame {source}")
            _publish(staged, target)
        return target

    @public("export", "Use a standalone take, install the format dependencies and choose a fresh path.")
    def export(self, path):
        from . import formats, gltf, vat

        suffix = Path(path).suffix
        if suffix not in (".usd", ".usda", ".usdc", ".abc", ".glb", ".vat"):
            raise ValueError("Choose .usd, .usda, .usdc, .abc, .glb or .vat. "
                             "For volumes use take.export_vdb(directory).")
        if suffix in (".glb", ".vat") and self.liquids:
            raise ValueError("Choose Alembic or USD for changing liquid topology")
        if suffix in (".glb", ".vat") and self.manifest.get("anchors"):
            raise ValueError("Choose Alembic or USD to include rigid bodies with cloth.")
        if suffix == ".glb" and "cloth" in self.manifest:
            raise ValueError("GLB animation tracks are rigid only. "
                             "Use take.export('flag.vat') or --vat flag.vat for cloth. "
                             "Play mesh.glb with the textures and a VAT shader.")
        if suffix == ".vat" and "cloth" in self.manifest:
            return _export(self, path, vat.write_sheet)
        writer = {".abc": formats.alembic, ".glb": gltf.write, ".vat": vat.write}.get(suffix, formats.usd)
        return _export(self, path, writer)
