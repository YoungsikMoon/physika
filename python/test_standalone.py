# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run with the installed wheel, in isolated mode."""

from pathlib import Path
import os
import tempfile
import json
import sys
import numpy as np
import physika as pk


def seam_surfaces():
    """USD and Alembic consume the same topology as discrete tear playback."""
    take = object.__new__(pk.Take)
    row = dict(name="Banner", vertices=8, triangles=4, tear_welds=[(2, 6, 0), (3, 7, 1)])
    take.manifest = dict(intent=[], cloth=[row])
    take._cloth_faces = np.array([(0, 2, 1), (1, 2, 3), (6, 4, 7), (7, 4, 5)])
    points = np.array([(i, j, 0) for i in range(3) for j in range(2)], dtype='<f4')
    expanded = np.vstack((points, points[2:4]))
    take.column = lambda tick, table, key: expanded.tobytes() if key == "P" else np.full(2, tick, '<u4').tobytes()
    for tick, count in enumerate((6, 8)):
        (name, vertices, faces), = take.surfaces(tick)
        assert name == "Banner" and len(vertices) == count
        expected = take.cloth_surface(tick)
        np.testing.assert_array_equal(vertices, expected[0])
        np.testing.assert_array_equal(faces, expected[1])


def reusable_arrays():
    scene = pk.Scene()
    p = np.zeros(3)
    a = scene.box("A", position=p, velocity=p, angular_velocity=p)
    p[0] = 2
    scene.box("B", position=p)
    assert not any(v.any() for v in (a.position, a.velocity, a.angular_velocity))
    vertices = np.eye(3)
    faces = np.array([[0, 1, 2]])
    floor = scene.mesh("Floor", vertices, faces, static=True, convex=False)
    vertices += 1
    faces[:] = 0
    np.testing.assert_array_equal(floor.vertices[floor.faces].ravel(), floor.data)


def free_spin(root):
    """A free sphere turns by angular speed times elapsed time, including across whole turns."""
    fps, rate = 24, 7.0
    time = np.arange(40 * fps + 1) / fps
    half = rate * time / 2
    expected = np.zeros((len(time), 4))
    expected[:, 2], expected[:, 3] = np.sin(half), np.cos(half)
    for steps in (1, 4, 16):
        scene = pk.Scene(fps=fps, gravity=(0, 0, 0), substeps=steps)
        scene.sphere("Spin", angular_velocity=(0, 0, rate), material=pk.Material(linear_damping=0, angular_damping=0))
        take = scene.bake(root / f"spin-{steps}.vsim", frames=len(time), threads=1)
        actual = np.array([take.array(i, "pieces", "orient", width=4)[0] for i in range(len(time))], dtype=float)
        actual /= np.linalg.norm(actual, axis=1, keepdims=True)
        # Choose the nearer sign of the quaternion. Chord length resolves tiny errors near zero.
        actual[(actual * expected).sum(axis=1) < 0] *= -1
        error = 4 * np.arcsin(np.linalg.norm(actual - expected, axis=1) / 2)
        assert error.max() < 2e-4, (steps, time[error.argmax()], error.max())  # 0.4 pixels at a 2000 px radius


def force_programs(root):
    assert "scene.bake(" in pk.help("bake")["example"]
    for module in ("rigid", "box", "float_box", "force", "fire", "smoke", "fracture", "debris", "cloth", "liquid"):
        assert pk.help(module)["example"].startswith("scene.")
    assert "export_vdb" in pk.help("export-vdb")["example"]
    assert "gas_skipped" in pk.help("fire")["export"]
    assert pk.help("fire")["status"] == "Preview" and pk.help("fire")["known_differences"]
    cloth = pk.help("cloth")
    assert "mesh.glb" in cloth["export"]
    assert "Constant normal load" in cloth["parameters"]["pressure"]["description"]
    scene = pk.Scene(gravity=(0, 0, 0), fps=10, substeps=2)
    material = pk.Material(linear_damping=0, angular_damping=0)
    a = scene.box("a", position=(0, 0, 0), velocity=(1, 0, 0), material=material)
    b = scene.box("b", position=(4, 0, 0), velocity=(-1, 0, 0), material=material)
    scene.force([a, b], "-p.velocity", name="drag")
    scene.force(a, "inputs.center - p.position", inputs={"center": (0, 2, 0)}, name="attract")
    scene.force(a, "float3(0, 0, max(0, inputs.height - p.position.z))",
                inputs={"height": 3}, name="buoyancy")
    scene.force([a, b], "p.id == bodies.a.id ? bodies.b.position-p.position : bodies.a.position-p.position",
                name="spring", bodies={"a": a, "b": b})
    scene.force(b, "cross(float3(0,0,1), p.velocity) * length(p.velocity)",
                torque="float3(0,0,p.dt + p.time)", name="vortex")
    one = scene.bake(root / "forces.vsim", frames=5, threads=1, checkpoint_every=2)
    many = scene.bake(root / "parallel.vsim", frames=5, threads=4)
    restart = pk.resume(root / "forces.vsim", root / "continued.vsim", tick=2, threads=3)
    v = one.array(1, "pieces", "v", width=3)
    assert v[0, 0] > 1 and v[0, 1] > 0 and v[0, 2] > 0
    assert v[1, 0] < -1 and v[1, 1] < 0 and one.array(1, "pieces", "w", width=3)[1, 2] > 0
    for tick in range(5):
        for col in ("v", "w", "P", "orient"):
            expected = one.column(tick, "pieces", col)
            assert expected == many.column(tick, "pieces", col) == restart.column(tick, "pieces", col)
    assert scene.remove("force", "drag")
    for hinge in (False, True):
        scene = pk.Scene(fps=120, substeps=1)
        top = scene.box("Top", position=(0, 0, .5), mass=1)
        support = scene.box("Base", position=(0, 0, -.5), static=True)
        scene.joint("Bond", top, support, break_force=1)
        if hinge:
            a = scene.box("A", position=(10, 0, 0))
            b = scene.box("B", position=(12, 0, 0))
            scene.joint("Hinge", a, b, kind="HINGE", break_torque=10)
        take = scene.bake(root / f"compressed-{hinge}.vsim", frames=3, threads=1)
        assert take.array(2, "links", "broken", "<i8")[0] < 0

    joint = pk.Scene(gravity=(0, 0, 0))
    support = joint.box("support", static=True, position=(0, 0, -2))
    rotor = joint.box("rotor", angular_velocity=(0, 0, 2))
    joint.joint("bearing", support, rotor, position=(0, 0, 0), break_torque=1)
    joint.debris(rotor)
    take = joint.bake(root / "torque.vsim", frames=2, threads=1)
    assert take.array(1, "links", "broken", "<i8")[0] == 1
    assert abs(take.array(1, "events", "angular_impulse", width=3)[0,2]) > .3
    assert np.max(np.abs(take.array(1, "events", "linear_impulse", width=3))) < 1e-5


def read_glb(path):
    import json
    import struct

    raw = path.read_bytes()
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", raw)
    assert (magic, version, size, kind) == (b"glTF", 2, len(raw), b"JSON")
    doc = json.loads(raw[20:20 + length])
    assert struct.unpack_from("<I4s", raw, 20 + length) == (len(raw) - 28 - length, b"BIN\0")

    def values(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = {5126: "<f4", 5125: "<u4"}[a["componentType"]]
        offset = 28 + length + view["byteOffset"]
        return np.frombuffer(raw, dtype, view["byteLength"] // 4, offset).reshape(a["count"], -1)

    return doc, values


def check_normals(root):
    from physika import gltf, vat

    for size in (1e-12, 1e10):
        vertices = np.array([[0, 0, 0], [size, 0, 0], [0, size, 0]], "f")
        assert np.allclose(gltf._normals(vertices, np.array([[0, 1, 2]])), [0, 0, 1])

    class Crease:
        fps = 24

        def frames(self):
            # Two triangles meet at a shallow angle, a third at a right angle.
            points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .2], [0, 0, 1]], "f")
            faces = np.array([[0, 1, 2], [2, 1, 3], [1, 0, 4]])
            yield 0, {1: ("Piece", points, faces)}, {1: ((0, 0, 0), (0, 0, 0, 1))}, {}

    gltf.write(Crease(), root / "crease.glb")
    vat.write(Crease(), root / "crease.vat")
    for path in (root / "crease.glb", root / "crease.vat/mesh.glb"):
        doc, values = read_glb(path)
        primitive = doc["meshes"][0]["primitives"][0]
        attrs = primitive["attributes"]
        normals = values(attrs["NORMAL"])
        assert normals.shape == values(attrs["POSITION"]).shape == (7, 3)
        assert np.allclose(np.linalg.norm(normals, axis=1), 1)
        n = normals[values(primitive["indices"]).ravel()]
        assert np.allclose(n[6:], [0, 0, -1])
        assert np.allclose(n[0], [0, 1, 0])
        average = np.array([-.2, 2, .2])
        assert np.allclose(n[1:5], average / np.linalg.norm(average))
        if "TEXCOORD_0" in attrs:
            assert np.allclose(values(attrs["TEXCOORD_0"]), np.full((7, 2), .5))


def check_glb(take, path):
    import subprocess
    import json

    command = "import sys, physika_cli; sys.exit(physika_cli.main())"
    args = [sys.executable, "-I", "-c", command, "export", str(take.path), "--gltf", str(path), "--json"]
    assert json.loads(subprocess.check_output(args))["ok"]
    doc, values = read_glb(path)
    assert "extensionsRequired" not in doc
    animation, = doc["animations"]
    tracks = {}
    for channel in animation["channels"]:
        target = channel["target"]
        sampler = animation["samplers"][channel["sampler"]]
        ticks = values(sampler["input"]).ravel() * take.fps
        assert np.allclose(ticks, ticks.round())
        tracks[target["node"], target["path"]] = ticks.round(), values(sampler["output"])
    nodes = {n["name"]: i for i, n in enumerate(doc["nodes"])}

    def sample(node, prop, k):
        if (node, prop) not in tracks:
            return np.asarray(doc["nodes"][node][prop])
        times, samples = tracks[node, prop]
        return samples[max(0, np.searchsorted(times, k, side="right") - 1)]

    labels = {}
    for k, births, poses, chips in take.frames():
        labels.update({i: f"{name}_{i}" for i, (name, _, _) in births.items()})
        for i, label in labels.items():
            node = nodes[label]
            assert (sample(node, "scale", k).max() > 0.5) == (i in poses)
            if i in poses:
                (x, y, z), (a, b, c, w) = poses[i]
                assert np.allclose(sample(node, "translation", k), [x, z, -y])
                assert np.isclose(abs(sample(node, "rotation", k) @ [a, c, -b, w]), 1)
        for i, (p, _, _, _) in chips.items():
            node = nodes[f"Chip_{i}"]
            assert np.allclose(sample(node, "translation", k), [p[0], p[2], -p[1]])


def check_instances(path):
    from physika.gltf import write

    class Static:
        fps = 24

        def frames(self):
            chips = {i: (np.array([i, 2, 3]), np.zeros(3), np.ones(3), 0) for i in range(100)}
            for k in range(3):
                yield k, {}, {}, chips

    write(Static(), path)
    doc, values = read_glb(path)
    animation, = doc["animations"]
    assert animation["name"] == "Physika"
    assert np.allclose(values(animation["samplers"][0]["input"]).ravel(), [0, 2 / Static.fps])
    node, = doc["nodes"]
    attrs = node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]
    assert np.array_equal(values(attrs["TRANSLATION"]), [[i, 3, -2] for i in range(100)])


def check_flipbook(root):
    from physika.flipbook import export, project, timeline
    from types import SimpleNamespace
    from unittest.mock import patch
    import json

    # A single voxel moving right and up, with an empty first frame.
    def field(k, name, key):
        data = np.zeros((512, 3), "<f4")
        data[0] = (2, 0, 1)
        return {"keys": np.zeros(3, "<i4"), "density": data[:, 0].copy() * k,
                "vel": data}[key].tobytes()

    grids = {"dust.0": {"h": 1.}}
    take = SimpleNamespace(manifest={"grids": grids, "clock": {"spans": [{"dt": "1/24"}]}},
                           field=field, ticks=lambda: iter(range(4)), path=root)
    assert list(timeline(3, 3, 2, 1)) == [[(5, 1.)], [(7, 1.)], [(9, .5), (3, .5)]]
    p = project(take, 1, {"dust.0": 1.}, np.zeros(3), 5, 5, False)
    np.testing.assert_allclose(p[2, 2], [2, 4, 2, 0, 0])

    def render(args, **kwargs):
        job = args[-1]
        spec = json.loads(job.read_text())
        assert spec["spacing"] == {"dust.0": 1.}
        for k in spec["sources"]:
            np.save(job.parent / k, np.zeros((16, 16, 4), np.float32))
        return SimpleNamespace(returncode=0)

    with patch("physika.flipbook.subprocess.run", render):
        path = export(take, root / "atlas", "blender", grid="2x1", size=32, stride=2, depth=True)
    meta = json.loads((path / "flipbook.json").read_text())
    assert meta["frames"] == 2 and meta["fps"] == 12 and meta["motion_scale"] > 0
    for sheet in ("beauty", "motion", "normal", "depth"):
        assert (path / (sheet + ".png")).read_bytes().startswith(b"\x89PNG")


    # An isolated half-strength sheet has the same optical depth at both pitches.
    def fire_field(k, name, key):
        if key == "front":
            return np.array([.5] + [0.] * 511, "<f4").tobytes()
        return field(0, name, key)

    take.field = fire_field
    for h in (.01, .02):
        grids["fire.0"] = {"h": h, "fields": [{"name": "front"}]}
        p = project(take, 0, {"fire.0": h}, np.zeros(3), 5*h, 5, False)
        np.testing.assert_allclose(p[2, 2], [.03, .06, .03, 0, 0], rtol=1e-6)


def check_vat(take, root):
    import json
    import subprocess
    from physika.vat import Atlas

    def export(source, name):
        path = root / name
        cmd = "import sys,physika_cli;sys.exit(physika_cli.main())"
        args = [sys.executable, "-I", "-c", cmd, "export", str(source), "--vat", str(path), "--json"]
        assert json.loads(subprocess.check_output(args))["ok"]
        meta = json.loads((path / "vat.json").read_text())
        doc, values = read_glb(path / "mesh.glb")
        attrs = doc["meshes"][0]["primitives"][0]["attributes"]
        assert len(values(attrs["POSITION"])) == len(values(attrs["TEXCOORD_0"]))

        def pixels(name):
            raw = (path / name).read_bytes()
            assert raw[:4] == bytes.fromhex("762f3101")
            h = meta["frames"] * meta["rows"]
            w = meta["width"]
            data = np.frombuffer(raw, "<f4", offset=len(raw) - h * (8 + 16 * w))
            return data.reshape(h, -1)[:, 2:].reshape(h, 4, w)[:, ::-1].transpose(0, 2, 1)

        return meta, pixels("position.exr"), pixels("direction.exr")

    meta, p, q = export(take.path, "impact.vat")
    ids = {}
    for k, births, poses, chips in take.frames():
        for key in [*births, *(("chip", i) for i in chips)]:
            ids.setdefault(key, len(ids))
        assert np.count_nonzero(p[k, :, 3]) == len(poses) + len(chips)
        for key, ((x, y, z), (a, b, c, d)) in poses.items():
            i = ids[key]
            assert np.array_equal(p[k, i], [x, z, -y, 1])
            assert abs(abs(q[k, i] @ [a, c, -b, d]) - 1) < 1e-5
    assert meta["count"] == len(ids)
    points = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype="f")
    source = root / "cloth.npz"
    np.savez(source, positions=np.vstack([points, points + 1]), faces=[[0, 1, 2]], fps=30)
    meta, p, q = export(source, "cloth.vat")
    assert meta["soft"] and np.array_equal(p[1, 2], [1, 1, -2, 1])
    assert np.array_equal(q[1, 0, :3], [0, 1, 0])
    # A 0.2 mm edge would collapse if translated to 4096 m before float32 storage.
    from physika.vat import write

    class Distant:
        fps = 24

        def frames(self):
            mesh = ("Tiny", points[0] * 0.0002, np.array([[0, 1, 2]]))
            yield 0, {1: mesh}, {1: ((4096, 0, 0), (0, 0, 0, 1))}, {}

    path = root / "tiny.vat"
    write(Distant(), path)
    doc, values = read_glb(path / "mesh.glb")
    vertices = values(doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    assert vertices[1, 0] - vertices[0, 0] == np.float32(0.0002)
    atlas = Atlas(20181, 2, 24, False)
    assert atlas.meta["rows"] == 3 and np.allclose(atlas.uv[-1] * (6727, 3), [6726.5, 2.5])


def check_old_volume(take, root):
    for operation, run in (
        ("resume", lambda path: pk.resume(take.path, path, tick=2)),
        ("export", take.export_vdb),
    ):
        destination = root / f"old-{operation}"
        try:
            run(destination)
        except pk.Error as error:
            assert "bake again" in str(error).lower(), error.report
        else:
            raise AssertionError(f"Accepted {operation} of an incompatible take")
        assert not destination.exists()


def test(root):
    free_spin(root)
    force_programs(root)
    # A one-metre box can sit a long way from its local origin. Its two
    # x coordinates coincide in float32 until the local offset is removed.
    unit = pk.Scene().box("unit")
    offset = np.array([2**24 + .5, 0, 0])
    hulls = []
    for level in (0, 2):
        shifted = pk.Scene()
        solid = shifted.mesh("box", unit.vertices + offset, unit.faces, position=-offset)
        shifted.fracture(solid, count=6, seed=17, detail=level)
        hulls.append([o.data for o in shifted.bodies])
        assert len(shifted.bodies) == 6
        for part in shifted.bodies:
            assert np.max(np.abs(part.vertices + part.position)) <= .500001
    for flat, detailed in zip(*hulls, strict=True):
        np.testing.assert_array_equal(flat, detailed)
    assert "bpy" not in sys.modules
    scene = pk.Scene(fps=23.976)
    for describe in (pk.help, scene.help):
        assert describe("smoke")["ok"]
        for args in [(), ("missing",)]:
            try:
                describe(*args)
            except pk.Error as exc:
                assert exc.code.endswith(".unsupported")
            else:
                raise AssertionError("Invalid standalone help request accepted")
        assert describe("cloth")["parameters"]["pins"]["unit"] == "zero-based"
    # A fire outlet needs a rigid body, but no fracture or breakable joint.
    fire = pk.Scene(gravity=(0, 0, 0))
    wick = fire.box("Wick", (.04, .04, .04))
    assert "heat_rate_k_s" in pk.help("smoke")["heating"]
    try:
        fire.fire(wick, heat_rate=120000, heat_rate_k_s=100)
    except pk.Error as exc:
        assert exc.code == "fire.unsupported" and exc.report["path"] == "heat_rate_k_s"
        assert "W/m³" in exc.report["fix"] and "K/s" in exc.report["fix"]
    else:
        raise AssertionError("Accepted two heat rate units")
    fire.fire(wick, material="campfire", voxel=.05, heat_rate=120000)
    assert fire.intent()[0]["heat_rate"] == 120000
    flame = fire.bake(root / "fire.vsim", frames=4, threads=1)
    report = json.loads((flame.path / "report.json").read_text())
    if report.get("gas_skipped"):
        assert any("Metal or Vulkan GPU" in w for w in report["warnings"])
    else:
        assert flame.field(3, "fire.0", "density")
    scene.box("floor", (10, 10, 0.2), position=(0, 0, -0.1), static=True)
    body = scene.box("block", position=(0, 0, 1.4))
    scene.bake(root / "uncut.vsim", frames=2, threads=1)
    assert scene.fracture(body, count=8, strength=0.00001)["bonds"]
    scene.debris(body)
    scene.smoke(body, voxel=0.2)
    assert scene.intent()[1]["voxel"] == 0.2
    assert scene.remove("smoke", "block") and not scene.remove("smoke", "block")
    try:
        scene.debris(body, amont=1)
    except pk.Error as e:
        assert e.code == "debris.unknown_key" and "amount" in str(e)
    else:
        raise AssertionError("Unknown key accepted")
    take = scene.bake(root / "full.vsim", frames=24, checkpoint_every=12, threads=2)
    assert take.fps == 23.976
    assert len(take.poses(0)) == len(dict(take.meshes())) == len(scene.bodies)
    assert take.inspect()["report"]["chips"] > 0
    try:
        pk.resume(take.path, root / "resume.vsim", tick=11)
    except pk.Error as exc:
        assert exc.code == "cli.resume" and not (root / "resume.vsim").exists()
    else:
        raise AssertionError("Resumed without a checkpoint")
    resumed = pk.resume(take.path, root / "resume.vsim", tick=12, threads=1)
    for k in take.ticks():
        assert resumed.index(k) == take.index(k)
    assert min(p[2] for p, _ in take.poses(23).values() if p[2] > 0) < 1.4
    scene.smoke(body, voxel=0.2)
    # The engine can reject arguments before reading the live export pipe.
    try:
        scene.bake(root / "bad-threads.vsim", frames=2, threads=0)
    except pk.Error as exc:
        assert exc.code == "cli.arguments", exc.report
    else:
        raise AssertionError("Accepted zero engine threads")
    dust = scene.bake(root / "dust.vsim", frames=18, threads=1, checkpoint_every=2)
    report = json.loads((root / "dust.vsim" / "report.json").read_text())
    if report.get("gas_skipped"):
        assert any("Metal or Vulkan GPU" in w for w in report["warnings"])
        assert not dust.field(17, "dust.0", "density")
    else:
        assert dust.field(17, "dust.0", "density")
        volumes = dust.export_vdb(root / "volumes")
        assert len(list((volumes / "dust.0").glob("*.vdb"))) == 18
        assert (volumes / "dust.0/0000018.vdb").read_bytes() == (dust.path / "vdb/dust.0/000017.vdb").read_bytes()
    assert len(dust.field(17, "dust.0", "vel")) == 3 * len(dust.field(17, "dust.0", "density"))
    # Releases before VDB checksums also have a different checkpoint key.
    index = dust.path / "ticks/000000.json"
    checkpoint = dust.path / "checkpoints/000002.json"
    original = index.read_bytes()
    unsigned = json.loads(original)
    del unsigned["vdb"]
    index.write_text(json.dumps(unsigned))
    checkpoint.write_text(json.dumps(dict(json.loads(checkpoint.read_bytes()), key="0" * 32)))
    check_old_volume(pk.Take(dust.path), root)
    index.write_bytes(original)
    frame = dust.path / "vdb/dust.0/000000.vdb"
    frame.write_bytes(frame.read_bytes()[:64])
    try:
        dust.export_vdb(root / "truncated")
    except pk.Error as error:
        assert "Damaged volume frame" in str(error)
    else:
        raise AssertionError("Exported truncated VDB")
    assert not (root / "truncated").exists()
    archive = resumed.export(root / "cut.abc")
    with archive.open("rb") as stream:
        assert stream.read(6) == b"Ogawa\xff"
    check_normals(root)
    check_instances(root / "chips.glb")
    check_glb(resumed, root / "cut.glb")
    check_usd(resumed, root / "cut.usdc")
    check_concurrent_publish(resumed, root / "race.usdc")
    scene = pk.Scene(gravity=(0,0,0), fps=24, substeps=1)
    wall = scene.box("Target", (2, .25, 1), mass=12)
    scene.sphere("Ball", radius=.15, position=(.35, -1, 0), velocity=(0, 30, 0), mass=3)
    scene.fracture(wall, material="stone", mode="impact", strength=.001, min_size=.2)
    scene.debris(wall, amount=.25)
    take = scene.bake(root / "moving.vsim", frames=2, threads=1)
    masses = take.array(1, "impact.births", "mass")
    v = take.array(1, "impact.motion", "v", width=3)
    w = take.array(1, "impact.motion", "w", width=3)
    # The root has start and end samples, then the children appear at the cut.
    assert len(masses) > 1 and len(v) == 2 + len(masses)
    assert np.linalg.norm(w[1]) > 1
    np.testing.assert_allclose(v[1], np.average(v[2:], axis=0, weights=masses), atol=1e-4)

    scene = pk.Scene()
    scene.box("Floor", (12, 12, 0.25), static=True, position=(0, 0, -0.125))
    wall = scene.box("Wall", (2, 0.25, 1), position=(0, 0, 0.5), mass=1200)
    scene.sphere("Ball", radius=0.4, position=(0, 0, 3), mass=300)
    scene.fracture(wall, material="stone", mode="impact", strength=0.1, min_size=0.2)
    scene.debris(wall, amount=0.25)
    impact = scene.bake(root / "impact.vsim", frames=36, threads=1, checkpoint_every=20)
    assert len(impact.poses(35)) > 3
    for name in ("v", "w"):
        velocities = impact.array(35, "impact.poses", name, width=3)
        assert len(velocities) > 1 and np.isfinite(velocities).all() and np.any(velocities)
    restored = pk.resume(impact.path, root / "restored.vsim", tick=20, threads=2)
    assert restored.index(35) == impact.index(35)
    check_flipbook(root)
    check_vat(restored, root)
    check_glb(restored, root / "impact.glb")
    check_usd(restored, root / "impact.usda")
    print("Standalone bake, effects, resume, Alembic, GLB and USD passed")


def check_concurrent_publish(take, target):
    from unittest.mock import patch

    def competing_writer(take, staged):
        staged.write_bytes(b"complete")
        target.write_bytes(b"other writer")

    with patch("physika.formats.usd", competing_writer):
        try:
            take.export(target)
        except pk.Error as exc:
            assert isinstance(exc.__cause__, FileExistsError)
        else:
            raise AssertionError("Replaced a concurrent export")
    assert target.read_bytes() == b"other writer"


def check_usd(take, path):
    from pxr import Usd, UsdGeom

    take.export(path)
    try:
        take.export(path)
    except pk.Error as exc:
        assert isinstance(exc.__cause__, FileExistsError)
    else:
        raise AssertionError("Overwrote an existing export")
    stage = Usd.Stage.Open(str(path))
    assert stage.GetTimeCodesPerSecond() == take.fps
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
    meshes = {
        int(p.GetName().rsplit("_", 1)[1]): UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)
    }
    for k, _, poses, chips in take.frames():
        visible = {i for i, m in meshes.items() if m.ComputeVisibility(k + 1) != "invisible"}
        assert poses.keys() == visible
        for i, (p, q) in poses.items():
            ops = meshes[i].GetOrderedXformOps()
            assert np.allclose(ops[0].Get(k + 1), p)
            quat = ops[1].Get(k + 1)
            assert np.allclose([*quat.GetImaginary(), quat.GetReal()], q)
        if chips:
            inst = UsdGeom.PointInstancer.Get(stage, "/World/Chips")
            assert list(inst.GetIdsAttr().Get(k + 1)) == list(chips)
            assert np.allclose(inst.GetPositionsAttr().Get(k + 1), [c[0] for c in chips.values()])


def liquid_regions():
    # Two adjacent samples must stay distinct far along a tiled jet.
    from physika.liquid_surface import _Raster, _contour
    field = np.zeros((5,5,5), "<f4")
    field[2,2,2] = 1
    base = 2**25
    grid = _Raster((base+5,)*3, [(field,(base,)*3,(0,0,0),field.shape)])
    (v,_,_),vol = _contour(grid, .5)
    (local,_,_),reference = _contour(field, .5)
    np.testing.assert_allclose(v-base,local,atol=1e-7)
    np.testing.assert_allclose(vol,reference,rtol=1e-6)

    # Diagonally touching droplets have separate contour fans.
    grid = np.zeros((4, 4, 4), "<f4")
    grid[1, 1, 1] = grid[2, 2, 1] = 1
    for rejoin in (False, True):
        if rejoin:  # Both cubes connect around the ambiguous face.
            grid[1:3, 1:3, 0] = grid[1:3, 1:3, 2] = 1
        (_, _, quads), _ = _contour(grid, .5)
        edges = np.stack((quads, np.roll(quads, 1, axis=1)), axis=-1).reshape(-1, 2)
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        assert np.all(counts == 2), counts

    grid = np.ones((2, 2, 2), "<f4")
    grid[0, 0, 0] = grid[1, 1, 1] = 0
    (vertices, _, quads), _ = _contour(grid, .5)
    # The two dry corners have separate cycles in the central cell.
    assert np.count_nonzero(((vertices > 0) & (vertices < 1)).all(axis=1)) == 2, vertices

    from physika.liquid_surface import _density
    # Neighbours in all six directions give a weak density in an
    # expanding cloud, but no sheet normal or thread axis. Do not add a
    # spherical cap in its middle. The same sample alone is a drop.
    def sparse(offsets):
        points = np.vstack((np.zeros(3), offsets))*2.25+8
        return _density(points, np.ones(len(points)), np.zeros(len(points), bool),
                        1.5, 4, (18,)*3, [], np.zeros(3))
    axes = np.vstack((np.eye(3), -np.eye(3)))
    cloud = sparse(axes)
    assert 0 < cloud[8, 8, 8] < .28
    ball = sparse(axes[:0])
    tip = sparse(axes[:1])
    assert ball[7, 8, 8] == ball[8, 7, 8] > 0
    assert tip[7, 8, 8] > ball[7, 8, 8] > tip[8, 7, 8]
    assert sparse(axes[axes[:, 2] == 0])[8, 8, 8] > .28

    # Cross the 3-pitch search boundary. An infinitesimal neighbour
    # contribution must not extinguish a full drop and then relight it.
    approach = [sparse(axes[:1]*(d/2.25))[8, 8, 8]
                for d in (4.501, 4.500, 4.499, 4.45, 4.40, 4.35, 4.30)]
    np.testing.assert_allclose(approach[:3], ball[8, 8, 8], atol=1e-4)
    assert min(approach) > .9*ball[8, 8, 8], approach

    # Two perpendicular offsets establish a plane. A third marker
    # just entering reach has vanishing weight, even out of plane.
    corner = sparse(axes[:2])
    assert corner[8, 8, 8] > .28
    for d in (4.501, 4.500, 4.499):
        cross = sparse(np.vstack((axes[:2], axes[2]*(d/2.25))))
        np.testing.assert_allclose(cross[7:10, 7:10, 8], corner[7:10, 7:10, 8], atol=1e-4)

    # The axis becomes thread-like across a 4:1 moment ratio.
    # A supported plane cannot vanish as that ratio crosses four.
    points = np.vstack((np.zeros(3), axes[:2]))*2.25+8
    near = [_density(points, np.array([1., 1., w]), np.zeros(3, bool),
                     1.5, 4, (18,)*3, [], np.zeros(3))
            for w in (.249999, .250001)]
    np.testing.assert_allclose(near[0], near[1], atol=1e-4)
    assert near[0][8, 8, 8] > .28

    def wall_tile(start):
        origin = np.array([start, 0, 0])
        q = np.array([[4.5, 4., 4.]]) - origin
        wall = (np.array([4.4, 0, 0]), np.array([4.6, 9, 9]))
        return _density(q, np.ones(1), np.zeros(1, bool),
                        1, 0, (10, 10, 10), [wall], origin)
    assert np.array_equal(wall_tile(0)[1:], wall_tile(1)[:-1])

    # A narrow jet crosses several raster cuts. No open seams.
    from physika.liquid_surface import surface
    jet = np.repeat((np.arange(241)*.01)[:, None], 3, axis=1)
    for smoothing in (1, 4):
        vertices, faces = surface(jet, .02, smoothing=smoothing)
        assert np.all(np.ptp(vertices, axis=0) > 2.39) and len(faces)
        edges = np.stack((faces, np.roll(faces, 1, axis=1)), axis=-1).reshape(-1, 2)
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        assert np.all(counts == 2), counts
        # A chain of closed beads can also span both tips and pass the
        # edge check. The diagonal jet should be one connected surface.
        neighbours = [set() for _ in vertices]
        for a, b in edges:
            neighbours[a].add(b)
        seen, stack = {0}, [0]
        while stack:
            new = neighbours[stack.pop()] - seen
            seen.update(new)
            stack.extend(new)
        assert len(seen) == len(vertices)

    # The combined gate adds a rim moment and an area opening. Compare
    # with the unsplit field at the same pitch, including both jet tips.
    from unittest.mock import patch
    from physika import liquid_surface
    # Do not carry marker storage over to the next reconstruction,
    # even when cyclic collection is delayed during a long bake.
    import gc
    import weakref
    enabled = gc.isenabled()
    gc.disable()
    try:
        weighted = np.column_stack((jet[:81], np.ones(81)))
        markers = weakref.ref(weighted)
        whole, original = surface(weighted, .02)
        del weighted
        assert markers() is None
    finally:
        if enabled:
            gc.enable()

    with patch.object(liquid_surface, "_REGION_SAMPLES", 1_300_000):
        parts, split = surface(jet[:81], .02)
    assert original.shape == split.shape
    np.testing.assert_allclose(np.sort(whole, axis=0), np.sort(parts, axis=0), atol=1e-6)

    # At upres 8 the area cutoff is 512 samples. A 512-sample
    # halo would duplicate every marker in both children of every cut.
    fill = np.indices((20,)*3).reshape(3,-1).T*.5+.25
    whole, original = surface(fill, 1., samples=8, smoothing=1)
    with patch.object(liquid_surface, "_REGION_SAMPLES", 600_000):
        parts, split = surface(fill, 1., samples=8, smoothing=1)
    assert original.shape == split.shape
    np.testing.assert_allclose(np.sort(whole, axis=0), np.sort(parts, axis=0), atol=1e-6)

    spray = np.column_stack((jet, np.full(len(jet), .001)))
    assert len(surface(spray, .02)[0]) == 6*len(spray)


def stretched_fill():
    """Upres tiles and whole-pool rasterization recover the same geometry."""
    from physika import liquid_surface as surface
    from unittest.mock import patch

    i,j,k = np.mgrid[:20,:20,:20].reshape(3,-1)
    seed = np.stack((i,j,k),axis=1).astype("f")*.5
    end = seed.copy()
    end[:,0] += .25*np.sin(.6*seed[:,0])
    ids = np.arange(1,len(seed)+1,dtype="<u8")
    live = np.column_stack((end,np.ones(len(end),"f"),np.zeros_like(end)))
    rows = surface.material_rows(seed,ids,1.)
    chords = surface.material_chords(rows,ids,live,1.,np.zeros(len(ids),"i"))
    assert chords is not None

    # The extra six cells for the pressure filter cannot be charged to
    # every fine tile. This small sample budget reproduces Upres 16.
    def mesh():
        return surface.surface_frame(live,1.,1,8,None,[],[],material=rows,ids=ids)[:2]
    whole,original = mesh()
    with patch.object(surface,"_REGION_SAMPLES",600_000):
        parts,split = mesh()
    assert original.shape==split.shape
    np.testing.assert_allclose(whole[np.lexsort(whole.T)],parts[np.lexsort(parts.T)],atol=1.e-6)

    # Split the pressure grid as well. Compare support by donor, including
    # overlap across the cut and an origin off the pressure lattice.
    markers = live[:,:3].astype(float)*8+4
    markers = np.vstack([markers+[i*80,0,0] for i in range(4)])
    def support():
        return surface._backing(markers,np.ones(len(markers)),np.zeros(len(markers),bool),np.array([3,1,7]),8)
    full = support()
    with patch.object(surface,"_REGION_SAMPLES",4_000):
        np.testing.assert_array_equal(full,support())


def separate_banks():
    """Moderate spacing errors can still cross a whole unoccupied bin."""
    from physika import liquid_surface as surface

    i,j,k = np.mgrid[:30,:24,:24].reshape(3,-1)
    seed = .5*np.stack((i,j,k),axis=1).astype("f")
    ids = np.arange(1,len(i)+1,dtype="<u8")
    markers = seed.copy()
    markers[:,0] = (i-14)-.1+(i>=15)*.2
    markers[:,1:] *= .5
    live = np.column_stack((markers,np.ones(len(i),"f")))
    rows = surface.material_rows(seed,ids,1.)
    def fit(mask):
        return surface.surface_frame(live[mask],1.,4,3,None,[],[],material=rows,ids=ids[mask])[:2]
    vertices,faces = fit(i>=0)
    left,a = fit(i<15)
    right,b = fit(i>=15)
    np.testing.assert_array_equal(vertices,np.vstack((left,right)))
    np.testing.assert_array_equal(faces,np.vstack((a,b+len(left))))


def export_rows():
    """Playback and the surface stream used by USD and Alembic agree on a seek."""
    from physika import liquid_surface as surface
    i,j,k = np.mgrid[:30,:16,:42].reshape(3,-1)
    seed = np.stack((i,j,k),axis=1).astype("f")*.5
    end = np.stack((1.6*i+.68*k,.5*j,10-k*.25/1.6),axis=1).astype("f")
    ids = np.arange(1,len(seed)+1,dtype="<u8")
    row = dict(kind="liquid",name="Dam",voxel=1.,solids=[[],[]])
    class Dam(pk.Take):
        def __init__(self):
            self.manifest = dict(intent=[row],schemas={"liquid.0":[dict(name="liquid."+key)
                                 for key in ("phase","weight","id","area")]})
        def column(self,tick,table,key):
            if key=="P":
                return (seed,end)[tick]
            if key=="liquid.id":
                return ids
            if key=="v":
                return np.zeros_like(seed)
            return np.full(len(seed),int(key=="liquid.weight"),"<f4")
    live = np.column_stack((end,np.ones(len(end),"f"),np.zeros_like(end)))
    rows = surface.material_rows(seed,ids,1.)
    expected = surface.surface_frame(live,1.,4,3,None,[],[],material=rows,ids=ids)
    take = Dam()
    for tick in (1,0,1):
        name,points,faces = next(take.surfaces(tick))
        assert name=="Dam"
        if tick:
            np.testing.assert_array_equal(points,expected[0])
            np.testing.assert_array_equal(faces,expected[1])


def export_contacts():
    """A moving bed can carry a wet layer or let it go at the same world speed."""
    from unittest.mock import Mock, patch
    from physika import liquid_surface

    grid = np.indices((18,12,8)).reshape(3,-1).T*.05
    heights = (-.097,-.0485,0.)

    class Bed(tuple):
        key = 7

    class Lift(pk.Take):
        def __init__(self):
            self.manifest = dict(intent=[dict(kind="liquid",name="Lift",voxel=.1)],
                                 clock=dict(spans=[dict(ticks=1,dt="1/10"),dict(ticks=1,dt="1/20")]),
                                 schemas={"liquid.0":[dict(name="v")]})

        def collider_instances(self,tick):
            yield Bed(((0,0,heights[tick]-.5),(0,0,0,1),(1,1,1),(2,2,.5),None))

        def array(self,tick,table,column,dtype="<f4",width=1):
            if column=="P":
                return (grid+[0.,0.,.037+heights[tick]]).astype(dtype)
            if column=="v":
                return np.tile([0.,0.,1.],(len(grid),1)).astype(dtype)
            assert column=="liquid.weight"
            return np.ones(len(grid),dtype)

    take = Lift()
    # The same displacement takes half as long in the second interval.
    # At 0.485 m/s the bed falls behind. At 0.97 m/s the residual speed
    # cannot lift the water through the 0.1 mm optical overlap.
    # The export needs marker motion for contact, but no vertex velocity field.
    transfer = Mock(side_effect=AssertionError("Unused vertex velocity transfer"))
    for tick in (1,2,1,2):
        with patch.dict(liquid_surface._kernels(), velocity=transfer):
            _,xyz,_ = next(take.surfaces(tick))
        x,y,z = xyz.T
        gap = z[(.25<x)&(x<.6)&(.15<y)&(y<.4)].min()-heights[tick]
        if tick==1:
            assert gap>.001, gap  # clear of the bed even allowing for float rounding
        else:
            np.testing.assert_allclose(gap,-.0001,rtol=0,atol=1.e-8)

    # The bed passes the intermediate pose while the clock is stopped.
    # Measure the full rise over the first running interval, even on a seek.
    for slabs in (False,True):
        paused = Lift()
        paused.manifest["clock"]["spans"] = [dict(ticks=1,dt="0"),dict(ticks=1,dt="1/10")]
        if slabs:
            paused.liquids[0]["solids"] = [[[[-2,-2,h-1],[2,2,h]]] for h in heights]
        with np.errstate(divide="raise",invalid="raise"):
            for tick in (1,2,0,2):
                _,xyz,_ = next(paused.surfaces(tick))
                if tick==2:
                    np.testing.assert_allclose(xyz[:,2].min(),-.0001,rtol=0,atol=1.e-8)
                else:
                    assert xyz[:,2].min()-heights[tick]>.001


def liquid_layers(root):
    """Exercise particle birth and retirement even on a machine without a GPU."""
    from physika import formats
    from pxr import Usd, UsdGeom

    liquid_regions()
    stretched_fill()
    separate_banks()
    export_rows()
    export_contacts()
    # Decimal voxel widths must keep the same surface raster after
    # translating by the native pressure hierarchy pitch.
    from physika.liquid_surface import surface
    markers = np.array([[.25,.25,.25,1], [.25,.25,.3125,1]])
    shift = 4096*float(np.float32(.1))
    local, faces, *_ = surface(markers, .1)
    markers[:,0] += shift
    world, moved, *_ = surface(markers, .1)
    np.testing.assert_array_equal(faces, moved)
    np.testing.assert_array_equal((local+[shift,0,0]).astype("f"), world)

    # A square jet two cells across. Each marker represents a quarter
    # by quarter by half cell prism. The corners of this uniform shaft
    # must not sprout separate drop caps as layers cross raster samples.
    h = 1/16
    jet = np.array([((i-3.5)*h/4, (j-3.5)*h/4, k*h/2, .25)
                    for i in range(8) for j in range(8) for k in range(32)])
    xyz, *_ = surface(jet, h)
    shaft = xyz[(xyz[:, 2] > 3*h) & (xyz[:, 2] < 12*h)]
    assert np.linalg.norm(shaft[:, :2], axis=1).max() <= np.sqrt(2)*h

    # A curved, one-marker-thick sheet under tension. A sub-cell shift
    # in the pressure grid should not split it into disconnected islands.
    i, j = np.mgrid[0:16, 0:16].reshape(2, -1)
    x, y = i*.008, j*.008
    for dz in (0, .001, .002):
        z = .106 + dz + .008*np.sin(55*x)
        sheet = np.column_stack((x, y, z, np.ones_like(x)))
        xyz, faces = surface(sheet, .01)
        neighbours = [set() for _ in xyz]
        for a, b, c in faces:
            neighbours[a].update((b, c))
            neighbours[b].update((a, c))
            neighbours[c].update((a, b))
        seen, stack = {0}, [0]
        while stack:
            new = neighbours[stack.pop()]-seen
            seen.update(new)
            stack.extend(new)
        assert len(seen)==len(xyz)
        a, b, c = xyz[faces].astype(float).transpose(1,0,2)
        volume = np.sum(a*np.cross(b,c))/6
        assert abs(volume/(len(sheet)*.005**3)-1)<.003
        assert np.ptp(xyz[:,2])>.014  # Retain the bend.

    # At high sample counts a flat rim extends past the spherical
    # padding. Clipping the contour at that boundary leaves open edges.
    patch = sheet[(x<.04)&(y<.04)]
    _, faces = surface(patch, .01, samples=20)
    edges = np.sort(np.vstack([faces[:,[0,1]], faces[:,[1,2]], faces[:,[2,0]]]),axis=1)
    assert np.unique(edges,axis=0,return_counts=True)[1].min()==2

    # Standalone mesh export must honour the same rounded drum as playback.
    class Cargo(pk.Take):
        def __init__(self):
            self.manifest=dict(intent=[dict(kind='liquid',name='pool',voxel=.03)],
                               schemas={'liquid.0':[dict(name='liquid.phase')]})
        def collider_instances(self,tick):
            yield (0,0,0),(0,0,0,1),(1.,1.,1.),(.08,.13),2
        def array(self, tick, table, column, dtype="<f4", width=1):
            q=np.mgrid[0:3,0:9,0:9].reshape(3,-1).T*.015+[.081,-.06,-.06]
            values = {"P":q, "v":np.zeros_like(q), "liquid.phase":np.zeros(len(q)), "liquid.weight":np.ones(len(q))}
            return np.asarray(values[column],dtype=dtype)
    _,x,f=next(Cargo().surfaces(0))
    # A wet drum has the same optical overlap as a flat wall.
    np.testing.assert_allclose(np.linalg.norm(x[:,:2],axis=1).min(), .08-.001*.03, rtol=0, atol=1.e-8)

    class Markers(pk.Take):
        def __init__(self, voxel=.1, weight=1, key=2**40):
            self.weight = weight
            self.key = key
            self.manifest = dict(intent=[dict(kind="liquid", name="Tank", voxel=voxel, solids=[[],[],[]],
                                              bounds=[[1,0,0],[6,6,6]])],
                                 clock=dict(spans=[dict(ticks=2,dt="1/24")]),
                                 schemas={"liquid.0": [dict(name="liquid.phase")]})

        @property
        def fps(self):
            return 24

        def frames(self):
            for k in range(3):
                yield k, {}, {}, {}

        def array(self, tick, table, column, dtype="<f4", width=1):
            values = {"P": [[1,2,3], [2,3,4], [3,4,5]], "v": [[1,0,0]]*3,
                      "liquid.age": [.01,.01,.01], "liquid.phase": [1,2,3], "liquid.weight": [self.weight,0,0],
                      "liquid.area": [0,.02,.03], "liquid.id": [self.key,2,3]}
            return np.asarray(values[column], dtype=dtype)[:3 if tick == 1 else 0]

    take = Markers()
    formats.alembic(take, root / "layers.abc")
    formats.usd(take, root / "layers.usdc")
    stage = Usd.Stage.Open(str(root / "layers.usdc"))
    for i, (_, label, xyz, v, radii, ids, counts) in enumerate(take.liquid_points(1)):
        layer = UsdGeom.Points.Get(stage, f"/World/Particles/{label}_{i}_Tank")
        if label=="spray":
            assert len(radii)==len(np.unique(ids))==512 and np.ptp(radii)>.001
            assert xyz[:,0].min()==1 and xyz[:,0].max()>1
            assert (counts==1).all()
            np.testing.assert_allclose((4*np.pi/3)*np.sum(radii.astype(float)**3),.05**3,rtol=1.e-6)
        assert [len(layer.GetPointsAttr().Get(k)) for k in (1,2,3)] == [0,len(radii),0]
        np.testing.assert_array_equal(layer.GetIdsAttr().Get(2), ids)
        np.testing.assert_array_equal(layer.GetPointsAttr().Get(2), xyz)
        np.testing.assert_array_equal(layer.GetVelocitiesAttr().Get(2), v)
        np.testing.assert_allclose(layer.GetWidthsAttr().Get(2), 2*radii)

    # A mixed spray parcel. Its fine point uses the carrier's motion
    # and has its own ID even if slot zero happens to be coarse.
    from physika.liquid_surface import drop_ids, drop_radii, MIST_SLOT, particle_radii
    key = np.array([2**62+1], "u8")
    take = Markers(.01,.001,key[0])
    formats.alembic(take, root / "mixed.abc")
    path = root / "mixed.usda"
    layer_path = root / "mixed.usda.usdc"
    layer_path.write_bytes(b"other writer")
    try:
        take.export(path)
    except pk.Error as exc:
        assert isinstance(exc.__cause__, FileExistsError)
    else:
        raise AssertionError("Replaced a companion layer")
    assert layer_path.read_bytes()==b"other writer" and not path.exists()
    layer_path.unlink()
    take.export(path)
    stage = Usd.Stage.Open(str(path))
    assert stage.GetEndTimeCode()==3
    assert stage.GetRootLayer().subLayerPaths==["./mixed.usda.usdc"]
    layer = UsdGeom.Points.Get(stage, "/World/Particles/spray_0_Tank")
    count = UsdGeom.PrimvarsAPI(layer).GetPrimvar("count")
    assert count.GetInterpolation()=="vertex"
    assert [len(count.Get(k)) for k in (1,3)] == [0,0]
    _, _, xyz, v, radii, ids, counts = next(take.liquid_points(1))
    carrier = particle_radii(np.array([.001],"f"),.01).astype("f")
    sizes = drop_radii(key,carrier,np.array([18]))
    small = sizes<=.0001
    assert small.sum()>1 and not small.all()
    np.testing.assert_array_equal(counts, [1]*(~small).sum()+[small.sum()])
    np.testing.assert_array_equal(count.Get(2),counts)
    np.testing.assert_array_equal(ids,drop_ids(key,np.append(np.flatnonzero(~small),MIST_SLOT)))
    np.testing.assert_array_equal(xyz[-1],[1,2,3])
    np.testing.assert_array_equal(v[-1],[1,0,0])
    np.testing.assert_array_equal(radii[:-1],sizes[~small].astype("f"))
    np.testing.assert_allclose(radii[-1],np.cbrt(np.sum(sizes[small]**3)),rtol=1.e-6)
    np.testing.assert_allclose(layer.GetWidthsAttr().Get(2),2*radii)


def liquid_take(root):
    from pxr import Usd, UsdGeom

    assert {"velocity", "flows"} <= pk.help("liquid")["parameters"].keys()
    distant = pk.Scene()
    angle = np.pi/8
    tilted = distant.box("Tilt", position=(90000,)*3, orient=(0,0,np.sin(angle),np.cos(angle)))
    try:
        distant.liquid(tilted)
    except pk.Error as exc:
        assert exc.code.startswith("liquid.")
    else:
        raise AssertionError("tilted liquid source")
    scene = pk.Scene(substeps=2)
    pool = scene.box("Pool", (.5,)*3, position=(0, 0, .5), orient=(0, 0, 2**-.5, 2**-.5))
    try:
        scene.liquid(pool, voxel=.125, inflow=1)
    except pk.Error as exc:
        assert exc.code.startswith("liquid.") and not json.loads(json.dumps(exc.report))["ok"]
    else:
        raise AssertionError("stationary inflow")
    scene.liquid(pool, voxel=.125, inflow=1, velocity=(0, 0, -2))
    scene.fire(pool, name="Conflict", material="campfire", voxel=.05)
    try:
        scene.bake(root / "conflict.vsim", frames=2)
    except pk.Error as exc:
        assert exc.code == "fire.bad_target"
    else:
        raise AssertionError("liquid source emitted fire")
    assert scene.remove("fire", "Conflict")
    try:
        inlet = scene.bake(root / "inlet.vsim", frames=3)
    except pk.Error as exc:
        if exc.code != "gpu.absent":
            raise
        print("Skipping liquid device test", exc)
        return
    assert not inlet.poses(0) and not len(next(inlet.surfaces(0))[1])
    assert len(next(inlet.surfaces(2))[1])
    inlet.export(root / "inlet.abc")
    inlet.export(root / "inlet.usdc")
    scene.liquid(pool, voxel=.125)
    scene.box("Floor", (2,)*3, position=(0, 0, -1), static=True)
    box = scene.float_box(scene.box("Boat", (.25,)*3, position=(0,0,.75)), density=500)
    assert box.mass == 500*.25**3
    take = scene.bake(root / "water.vsim", frames=4)
    take.export(root / "water.abc")
    take.export(root / "water.usdc")
    stage = Usd.Stage.Open(str(root / "water.usdc"))
    mesh = UsdGeom.Mesh.Get(stage, "/World/Surfaces/Surface_0_Pool")
    frames = {}
    for k in take.ticks():
        _, xyz, faces = next(take.surfaces(k))
        a, b, c = xyz[faces].transpose(1, 0, 2)
        # Half the boat occupies the initial pool. Buried seeds are excluded.
        assert abs(np.sum(a*np.cross(b, c))/6 - (.5**3 - .25**3/2)) < .001
        np.testing.assert_array_equal(mesh.GetPointsAttr().Get(k+1), xyz)
        frames[str(k)] = xyz
    np.savez(root / "water.npz", **frames)
    assert len(take.poses(2)) == 2
    # A native collision-only prototype has no optional display geometry.
    for proto in take.manifest["prototypes"]:
        proto["mesh"] = None
    np.testing.assert_array_equal(next(take.surfaces(2))[1], frames["2"])

    # Every module contributes in receiver order even if one domain drains dry.
    empty = scene.box("Empty", position=(2,0,0))
    seed = scene.box("Seed", (.25,)*3, position=(2,0,0))
    sink = scene.box("Sink", (.5,)*3, position=(2,0,0))
    scene.liquid(empty, voxel=.125, flows=[dict(source=seed), dict(source=sink, behavior="outflow")])
    for i in range(2):
        if i:
            scene.remove("liquid", "Pool")
            scene.liquid(pool, voxel=.125)
        mixed = scene.bake(root / f"mixed-{i}.vsim", frames=4)
        for key, (position, _) in take.poses(3).items():
            np.testing.assert_allclose(mixed.poses(3)[key][0], position, atol=1e-6, rtol=0)

    open_scene = pk.Scene(substeps=1, iterations=1)
    cage = open_scene.box("Open", (2,)*3, position=(.03125,0,.5))
    fill = open_scene.box("Fill", (.5,)*3, position=(.125,0,.75))
    open_scene.liquid(cage, voxel=.125, flows=[dict(source=fill)])
    offset = open_scene.bake(root / "offset.vsim", frames=3)
    np.savez(root / "offset.npz", **{str(k): next(offset.surfaces(k))[1] for k in offset.ticks()})

    tank = pk.Scene(substeps=2)
    water = tank.box("Water", (.5,)*3, position=(0,0,.5))
    domain = tank.box("Tank", (2,)*3, position=(0,0,1))
    tap = tank.box("Tap", (.25,)*3, position=(0,0,1.5))
    drain = tank.box("Drain", (.75,.75,.25), position=(0,0,.375))
    flows = [dict(source=water), dict(source=tap, behavior="inflow", velocity=(0,0,-2)),
             dict(source=drain, behavior="outflow")]
    tank.liquid(domain, voxel=.125, flows=flows)
    assert [b["behavior"] for b in tank.intent()[0]["boxes"]] == ["FLUX", "GEOMETRY", "OUTFLOW"]
    result = tank.bake(root / "domain.vsim", frames=6)
    assert not result.poses(0) and not list(result.meshes())
    # Half the pool drains on initialization. The tap replenishes over time.
    initial = result.array(0, "liquid.0", "P", width=3)
    assert len(initial) == 256 + 64 and initial[:,2].min() >= .5
    assert result.array(5, "liquid.0", "P", width=3)[:,2].max() > 1.375
    assert tank.remove("liquid", "Tank") and not tank.intent()


def compare_liquid(root):
    import bpy

    if not (root / "water.npz").exists():
        return
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    bpy.ops.mesh.primitive_cube_add(location=(0,0,-1))
    bpy.ops.rigidbody.object_add()
    rb = bpy.context.object.rigid_body
    rb.type, rb.collision_shape = "PASSIVE", "BOX"
    rb.use_margin, rb.collision_margin = True, 0
    bpy.ops.mesh.primitive_cube_add(size=.25, location=(0,0,.75))
    bpy.ops.rigidbody.object_add()
    rb = bpy.context.object.rigid_body
    rb.collision_shape, rb.mass = "BOX", 500*.25**3
    rb.use_margin, rb.collision_margin = True, 0
    scene.rigidbody_world.substeps_per_frame = 2
    scene.rigidbody_world.point_cache.frame_end = 4
    bpy.ops.mesh.primitive_cube_add(size=.5, location=(0,0,.5))
    bpy.app.handlers.frame_change_post.append(lambda *_: None) # somebody else's: the scene is then sampled frame by frame
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "water.blend"))
    pk.liquid(bpy.context.object, voxel=.125)
    pk.bake()
    bpy.ops.wm.alembic_import(filepath=str(root / "water.abc"), as_background_job=False)
    imported, = [o for o in scene.objects if o.name.startswith("Surface_Pool_")]
    data = np.load(root / "water.npz")
    for k in range(4):
        scene.frame_set(k+1)
        obj, = [o for o in scene.objects if o.get("physika_liquid") and not o.hide_render]
        actual = np.array([v.co[:] for v in obj.data.vertices])
        print("Liquid parity", k, np.max(np.abs(actual-data[str(k)])), flush=True)
        np.testing.assert_allclose(actual, data[str(k)], rtol=0, atol=1e-6)
        cached = imported.evaluated_get(bpy.context.evaluated_depsgraph_get())
        xyz = np.array([cached.matrix_world @ v.co for v in cached.data.vertices])
        np.testing.assert_allclose(xyz, data[str(k)], rtol=0, atol=1e-6)


    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    bpy.ops.mesh.primitive_cube_add(size=.5, location=(.125,0,.75))
    flow = bpy.context.object.modifiers.new("Flow", "FLUID")
    flow.fluid_type = "FLOW"
    bpy.context.view_layer.update()
    flow.flow_settings.flow_type = "LIQUID"
    flow.flow_settings.flow_behavior = "GEOMETRY"
    bpy.ops.mesh.primitive_cube_add(size=2, location=(.03125,0,.5))
    cage = bpy.context.object
    mod = cage.modifiers.new("Domain", "FLUID")
    mod.fluid_type = "DOMAIN"
    bpy.context.view_layer.update()
    d = mod.domain_settings
    d.domain_type = "LIQUID"
    d.cache_type, d.cache_frame_end, d.resolution_max = "MODULAR", 3, 16
    d.use_diffusion, d.viscosity_base, d.viscosity_exponent = True, 1, 6
    d.mesh_scale, d.mesh_particle_radius = 2, 1
    # With unit particle radius the importer uses (positive + negative) / 4. Match standalone’s four passes.
    d.mesh_smoothen_pos = d.mesh_smoothen_neg = 8
    for side in ("left", "right", "front", "back", "bottom", "top"):
        setattr(d, "use_collision_border_"+side, False)
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "offset.blend"))
    pk._addon.manta_import.bake_domain(bpy.context, cage, pk._addon.ENGINE)
    data = np.load(root / "offset.npz")
    for k in range(3):
        scene.frame_set(k+1)
        obj, = [o for o in scene.objects if o.get("physika_liquid") and not o.hide_render]
        xyz = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
        print("Open domain parity", k, np.max(np.abs(xyz-data[str(k)])), flush=True)
        np.testing.assert_allclose(xyz, data[str(k)], rtol=0, atol=1e-6)


def cloth_take(root):
    import runpy
    tear = runpy.run_path(str(Path(__file__).with_name("test_tearing.py")))
    tear["coupon"](root, tear["soft_body"])
    tear["notched"](root, tear["soft_body"])
    constraints = runpy.run_path(str(Path(__file__).with_name("test_constraints.py")))
    constraints["mixed"](root)
    constraints["free_contacts"](root)
    constraints["rigid_feedback"](root)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        constraints["surfaces_and_joints"](Path(tmp))
    from pxr import Usd, UsdGeom

    scene = pk.Scene()
    mesh = scene.mesh("Banner", [(0, 0, 1), (.2, 0, 1), (0, .2, 1), (.2, .2, 1)],
                      [(0, 1, 2), (1, 3, 2)])
    for options in [dict(pins=[4]), dict(wind=(101, 0, 0)), dict(material="missing"),
                    dict(pins=[0], pin_springs=1e-50)]:
        try:
            scene.cloth(mesh, **options)
        except pk.Error as exc:
            assert exc.code.startswith("cloth.") and not json.loads(json.dumps(exc.report))["ok"]
        else:
            raise AssertionError(options)
    for wind in ({1: (1, 2)}, lambda t: (0, float("nan"), 0)):
        try:
            scene.cloth(mesh, wind=wind)
        except pk.Error as exc:
            assert "coordinates for wind" in str(exc) and "target" not in str(exc), exc
        else:
            raise AssertionError("Invalid wind sample accepted")
    scene.cloth(mesh, pins=[0, 1], wind=(1, 2, 3))
    assert scene.intent()[0]["pins"] == [0, 1]
    # An ordinary sheet is a required processor check on hosts without a card.
    scene.bake(root / "banner.vsim", frames=5)
    tear["coupon"](root, tear["cloth"])
    for case in ("supported_joints", "static_rail"):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            try:
                constraints[case](Path(tmp))
            except pk.Error as exc:
                if exc.code != "cloth.gpu":
                    raise
                print(f"SKIP {case} (device unavailable)", flush=True)
    constraints["checks"](root)
    take = pk.Take(root / "banner.vsim")
    report = take.inspect()
    assert report["modules"] == ["cloth"] and report["engine"]["build"]
    assert report["objects"][0]["key"] == report["intent"][0]["targets"][0]
    points = np.stack([take.array(k, "cloth", "P", width=3) for k in take.ticks()])
    assert points.shape == (5, 4, 3) and points[-1, 2, 2] > 1
    assert np.all(points[:, :2] == points[0, :2])
    np.testing.assert_array_equal(take.cloth_faces(), mesh.faces)
    take.export(root / "banner.abc")
    take.export(root / "banner.usdc")
    stage = Usd.Stage.Open(str(root / "banner.usdc"))
    surface = next(UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
    for k, frame in enumerate(points):
        np.testing.assert_array_equal(surface.GetPointsAttr().Get(k + 1), frame)
    try:
        take.export(root / "banner.glb")
    except pk.Error as exc:
        assert "--vat" in exc.report["message"]
    else:
        raise AssertionError("Cloth requires vertex animation")
    take.export(root / "banner.vat")
    info = json.loads((root / "banner.vat/vat.json").read_text())
    assert info["soft"] and info["frames"] == 5 and info["count"] == 4

    # Mapped solver input uses mesh order, even when targets are authored
    # in reverse order. Pressure on another sheet must not affect the pins.
    batch = pk.Scene(gravity=(0, 0, 0))
    left = batch.mesh("Left", mesh.vertices, mesh.faces)
    right = batch.mesh("Right", mesh.vertices, mesh.faces, position=(1, 0, 0))
    targets = [[[.2, 0, 1+.01*k], [0, 0, 1]] for k in (0, 1, 1, 0)]
    batch.cloth(left, pins=[1, 0], pin_springs=[0, 100], pin_targets=targets,
                shrink=.01, stretch_scale=[1, 1, .9, 1])
    batch.cloth(right, pressure=1, fields=[dict(kind="FORCE", strength=.001),
                                          dict(kind="TURBULENCE", strength=.0001)])
    batch.box("Floor", (5, 5, .1), static=True)
    pair = batch.bake(root / "pair.vsim", frames=4)
    (a, first, faces), (b, second, other) = pair.surfaces(3)
    assert (a, b) == ("Left", "Right") and second[2, 2] > 1
    np.testing.assert_array_equal(faces, other)
    np.testing.assert_allclose(first[1], targets[-1][0], rtol=0, atol=1e-6)
    for tick, vz in enumerate((.24, 0, -.24), 1):
        np.testing.assert_allclose(pair.array(tick, "cloth", "v", width=3)[1],
                                   [0, 0, vz], rtol=0, atol=1e-6)
    assert batch.remove("cloth", "Left")
    assert batch.intent()[0]["name"] == "Right"


def parity(root):
    """Compare the installed hosts using identical input triangles and exposed cuts."""
    import subprocess
    import physika_cli

    blender = os.environ["BLENDER"]
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(root / "profile"))
    subprocess.run([blender, "--command", "extension", "install-file", "-r", "user_default", "-e",
                    physika_cli.HERE / "extension.zip"], check=True, env=env)
    for material in ("concrete", "stone", "wood", "glass"):
        scene = pk.Scene()
        shape = pk.Scene().box("shape", (3, 2, 1))
        # The offset and corners fit in Blender floats, but the cut does not.
        offset = np.array([0, 2**23 if material == "wood" else 0, 0])
        block = scene.mesh("Block", shape.vertices + offset, shape.faces, position=-offset)
        scene.fracture(block, material=material, count=12, seed=17, detail=3, relief=.8)
        parts = sorted(scene.bodies, key=lambda o: o.position[0])
        arrays = dict(vertices=block.vertices, faces=block.faces, position=block.position)
        for i, part in enumerate(parts):
            assert len(part.vertices) > len(part.data) // 3
            arrays[f"v{i}"] = part.position + part.vertices
            arrays[f"f{i}"] = part.faces
        np.savez(root / (material + ".npz"), **arrays)
        if material == "concrete":
            take = scene.bake(root / "detail.vsim", frames=2)
            take.export(root / "detail.abc")
            for _, (name, xyz, faces) in take.meshes():
                part = next(o for o in parts if o.name == name)
                np.testing.assert_array_equal(faces, part.faces)
                np.testing.assert_allclose(xyz, part.vertices, rtol=0, atol=1e-6)
    subprocess.run([blender, "-b", "--disable-autoexec", "--python-exit-code", "1",
                    "--python", Path(__file__).resolve(), "--", root], check=True, env=env)


def compare_blender(root):
    import bpy

    compare_liquid(root)
    for material in ("concrete", "stone", "wood", "glass"):
        bpy.ops.wm.read_homefile(use_empty=True)
        with np.load(root / (material + ".npz")) as data:
            mesh = bpy.data.meshes.new("Block")
            mesh.from_pydata(data["vertices"].tolist(), [], data["faces"].tolist())
            src = bpy.data.objects.new("Block", mesh)
            src.location = data["position"]
            bpy.context.scene.collection.objects.link(src)
            pk.fracture(src, material=material, count=12, seed=17, detail=3, relief=.8)
            bodies = bpy.context.scene.rigidbody_world.collection.all_objects
            parts = sorted(bodies, key=lambda o: o.location.x)
            assert len(parts) == 12
            centres = [np.array(o.location) for o in parts]
            surfaces = []
            for i, body in enumerate(parts):
                surface = body.children[0] if material == "glass" else body
                surface.hide_viewport = False
                surface.modifiers[0].show_viewport = True
                body.location.x += i * .1  # open every glass interface
                surfaces.append(surface)
            graph = bpy.context.evaluated_depsgraph_get()
            peak = 0.
            for i, obj in enumerate(surfaces):
                result = obj.evaluated_get(graph).data
                xyz = np.array([v.co[:] for v in result.vertices]) + centres[i]
                faces = np.array([t.vertices[:] for t in result.loop_triangles])
                np.testing.assert_array_equal(faces, data[f"f{i}"])
                peak = max(peak, np.max(np.abs(xyz - data[f"v{i}"])))
            print("Surface parity", material, peak, flush=True)
            assert peak <= 1e-6  # float32 local coordinates and object translations
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.alembic_import(filepath=str(root / "detail.abc"), as_background_job=False)
    imported = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    assert len(imported) == 12
    with np.load(root / "concrete.npz") as data:
        assert sorted(len(o.data.polygons) for o in imported) == sorted(len(data[f"f{i}"]) for i in range(12))


def licences():
    """What ran above is ours to give under MIT or Apache-2.0, and the pattern of Turbulence hasn't changed."""
    from physika.fabric import PERMUTATION

    assert PERMUTATION[:8] == (207, 3, 229, 226, 40, 31, 176, 75) and sorted(PERMUTATION) == list(range(256))
    loaded = {Path(m.__file__) for name, m in sys.modules.items() if name.partition(".")[0] in ("physika", "physika_cli", "physika_vsim")}
    assert len(loaded) > 12
    for path in loaded:
        assert path.read_text(encoding="utf8").startswith("# SPDX-License-Identifier: MIT OR Apache-2.0\n"), path


if "bpy" in sys.modules:
    compare_blender(Path(sys.argv[-1]))
else:
    with tempfile.TemporaryDirectory() as tmp:
        seam_surfaces()
        reusable_arrays()
        liquid_layers(Path(tmp))
        liquid_take(Path(tmp))
        cloth_take(Path(tmp))
        if os.environ.get("BLENDER"):
            parity(Path(tmp))
        test(Path(tmp))
        licences()
    print("PASS standalone", flush=True)
