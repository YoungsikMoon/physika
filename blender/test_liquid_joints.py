# SPDX-License-Identifier: MIT OR Apache-2.0
"""Check rigid constraints in Blender with the installed extension."""
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

import bpy
import numpy as np
from physika import _addon as physika


def box(name, p, size, body=None, wet=False):
    bpy.ops.mesh.primitive_cube_add(size=1, location=p)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if body:
        bpy.ops.rigidbody.object_add(type=body)
        rb = obj.rigid_body
        rb.collision_shape = 'BOX'
        rb.linear_damping = rb.angular_damping = 0
        rb.mass = 2
    if wet:
        obj.modifiers.new("Water", "FLUID").fluid_type = "EFFECTOR"
    return obj


def joint(kind, a, b, p):
    bpy.ops.object.empty_add(location=p)
    obj = bpy.context.object
    if kind == 'MOTOR':
        obj.rotation_euler.z = math.pi / 2  # motor X along Y
    else:
        obj.rotation_euler.x = -math.pi / 2  # hinge Z along Y
    bpy.ops.rigidbody.constraint_add(type=kind)
    c = obj.rigid_body_constraint
    c.object1, c.object2 = a, b
    c.disable_collisions = True
    return c


def release_joints():
    # Playback itself can build Bullet joints even for a baked cache.
    # Release them while both bodies still exist in the outgoing fixture.
    objects = bpy.context.view_layer.objects
    for joint in [o for o in objects if o.rigid_body_constraint]:
        objects.active = joint
        bpy.ops.rigidbody.constraint_remove()
        assert not joint.rigid_body_constraint


def empty_scene():
    release_joints()
    bpy.ops.wm.read_homefile(use_empty=True)


def scene(case, water):
    empty_scene()
    sc = bpy.context.scene
    gate = case == 'gate'
    sc.frame_end = 21 if gate else 8
    sc.render.fps = 24
    if not gate:
        sc.gravity = (0, 0, 0)
    pivot = (0, 0, .76 if gate else .5)
    paddle = box("Paddle", (0, 0, .5), (.06, .24, .52), 'ACTIVE', water)
    if case == 'wheel':
        box("Cross blade", (0, 0, .5), (.52, .24, .06))
        paddle.select_set(True)
        bpy.context.view_layer.objects.active = paddle
        bpy.ops.object.join()
        paddle.rigid_body.collision_shape = 'CONVEX_HULL'
    if case == 'block':
        # Its rigid shape crosses the jet. Making this a fluid obstacle
        # would remove some of the initial 3.84 litres.
        block = box("Block", (0, .06, .5), (.30, .15, .4), 'ACTIVE')
    else:
        block = box("Block", (0, .18, pivot[2]), (.08, .08, .08),
                    'ACTIVE' if case in ('driver', 'base', 'frozen') else 'PASSIVE', water and case in ('gate', 'moving'))
    if case == 'frozen':
        block.rigid_body.enabled = False
    if case == 'base':
        block.rigid_body.collision_shape = 'COMPOUND'
        block.lock_location = block.lock_rotation = (True, True, True)
        for dx in (-.02, .02):
            leaf = box("Foot", (dx, 0, 0), (.04, .08, .08), 'ACTIVE')
            leaf.parent = block
    world = sc.rigidbody_world
    world.point_cache.frame_end = sc.frame_end
    world.substeps_per_frame = 4
    if case in ('moving', 'driver', 'bearing'):
        block.rigid_body.kinematic = True
        block.keyframe_insert("location", frame=1)
        block.location.x = .07
        block.keyframe_insert("location", frame=sc.frame_end)
    if case == 'break':
        c = joint('FIXED', paddle, block, pivot)
        c.use_breaking = True
        c.breaking_threshold = .1
    else:
        a, b = (paddle, block) if case == 'block' else (block, paddle)
        c = joint('HINGE', a, b, pivot)
        if gate:
            c.use_limit_ang_z = True
            c.limit_ang_z_lower, c.limit_ang_z_upper = 0, .48
        if case in ('motor', 'block', 'base'):
            motor = joint('MOTOR', paddle, block, pivot)
            motor.use_motor_ang = True
            motor.motor_ang_target_velocity = 3
            motor.motor_ang_max_impulse = 10
    if water:
        source = box("Jet", (-.19 if water == "jet" else -.48, 0, .35), (.20, .16, .12))
        m = source.modifiers.new("Jet", "FLUID")
        m.fluid_type = "FLOW"
        f = m.flow_settings
        f.flow_type, f.flow_behavior = "LIQUID", "GEOMETRY"
        f.use_initial_velocity, f.velocity_coord = water == "jet", (2, 0, 0)
        d = physika.liquid_domain(box("Tank", (0, 0, .5), (1.4, .52, 1.)), quality="Fast")
        d.resolution_max = 32
        d.cache_type = "MODULAR"
        d.cache_frame_end = sc.frame_end
    sc.frame_set(1)
    return sc


def poses(sc):
    assert sc.rigidbody_world.point_cache.is_baked
    p, b = sc.objects["Paddle"], sc.objects["Block"]
    rows = []
    for i in range(1, sc.frame_end+1):
        sc.frame_set(i)
        a, end = p.matrix_world, b.matrix_world
        relative = end.inverted() @ a
        rows.append((*a.translation, math.atan2(a[0][2], a[2][2]), *end.translation,
                     math.atan2(relative[0][2], relative[2][2]), *a.col[1].xyz))
    return np.array(rows)


def measured(reader, *args):
    mass = []
    momentum = []
    for k in reader.ticks():
        w = np.frombuffer(reader.column(k, "liquid.0", "liquid.weight"), "<f4")
        v = np.frombuffer(reader.column(k, "liquid.0", "v"), "<f4").reshape(-1, 3)
        kg = w.astype(float) * 1000 * (1.4/32/2)**3
        mass.append(kg.sum())
        momentum.append(kg @ v)
    print("Water kg", min(mass), max(mass), "x momentum", momentum[0][0], momentum[-1][0])
    if momentum[0][0] > 0:
        np.testing.assert_allclose(momentum[0], [7.68, 0, 0], rtol=1e-5)
        assert momentum[-1][0] < momentum[0][0]
    np.testing.assert_allclose(mass, 3.84, rtol=1e-5)
    return motion(reader, *args)


motion = physika.take.motion


def run(case, path, water):
    sc = scene(case, water)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    if water:
        bpy.ops.ed.undo_push(message="Before water")
        with patch.object(physika.take, "motion", measured):
            physika.bake_domain(sc.objects["Tank"])
    else:
        physika.bake()
    data = poses(sc)
    if case == 'wheel' and water == "jet":
        # Record the cleanup in the outgoing state so Undo restores the
        # hinge and its collection membership along with the unbaked scene.
        release_joints()
        bpy.ops.ed.undo_push(message="Baked")
        bpy.ops.ed.undo()
        sc = bpy.context.scene
        assert not sc.rigidbody_world.point_cache.is_baked
        assert any(o.rigid_body_constraint for o in sc.rigidbody_world.constraints.all_objects)
        physika.bake_domain(sc.objects["Tank"])
        np.testing.assert_allclose(poses(sc), data, atol=1e-5)
    return data


def check(case):
    with tempfile.TemporaryDirectory() as tmp:
        dry = run(case, Path(tmp)/"dry.blend", False)
        wet = run(case, Path(tmp)/"wet.blend", "jet")
        untouched = run(case, Path(tmp)/"still.blend", "still")
        np.testing.assert_allclose(untouched, dry, atol=2.e-5)
    print(case, "min/max/final angle", wet[:, 3].min(), wet[:, 3].max(), wet[-1, 3],
          "final x", wet[-1, 0], "dry difference", abs(untouched-dry).max())
    if case in ('base', 'frozen'):
        np.testing.assert_allclose(wet[:, 4:7], dry[:, 4:7], atol=.0001)
        assert abs(wet[-1, 3]) > .2
    if case == 'wheel':
        assert abs(wet[-1, 3]) > .2 and abs(dry[-1, 3]) < 1e-5
        # Measure both ends of the axle. A stationary centre alone
        # would also pass if the rotor tilted around the pin.
        drift = max(np.linalg.norm(wet[:, :3] - (0, 0, .5) + arm*(wet[:, 8:] - (0, 1, 0)),
                                   axis=1).max() for arm in (-.12, .12))
        print("Peak axle drift (mm)", 1000*drift)
        assert drift < .0001
    if case == 'gate':
        angle = -wet[:, 3]
        assert .42 < angle.max() < .52 and angle[-1] < .2
    if case == 'break':
        assert wet[-1, 0] > .05 and abs(dry[-1, 0]) < 1e-5
    if case in ('moving', 'driver', 'bearing'):
        np.testing.assert_allclose(wet[:, 0], wet[:, 4], atol=.0001)
        assert abs(wet[-1, 0]-.07) < .0001
    if case in ('motor', 'block', 'base'):
        assert abs(wet[-1, 7] - 3*7/24) < .02
        print("Relative turn (rad)", wet[-1, 7])
    if case == 'block':
        assert wet[-1, 4] > .05 and abs(dry[-1, 4]) < 1e-5
    print("PASS", case, flush=True)


def follower():
    """An obstacle following a falling body needs the native preview."""
    sc = scene('wheel', 'jet')
    sc.gravity = (0, 0, -9.81)
    body = box("Falling", (.45, 0, .7), (.08, .08, .08), 'ACTIVE', True)
    obstacle = box("Follower", (0, .15, 0), (.08, .08, .08), wet=True)
    follow = obstacle.constraints.new("COPY_LOCATION")
    follow.target = body
    follow.use_offset = True
    heights = []

    def record(scene, graph):
        if scene == sc and scene.frame_current == sc.frame_end:
            heights.append(obstacle.evaluated_get(graph).matrix_world.translation.z)

    with tempfile.TemporaryDirectory() as tmp:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"test.blend"))
        hooks = bpy.app.handlers.frame_change_post
        hooks.append(record)
        try:
            physika.bake_domain(sc.objects["Tank"])
        finally:
            hooks.remove(record)
    assert heights and .2 < heights[0] < .35, heights
    print("PASS following obstacle", flush=True)


def prescribed(case):
    import importlib

    liquid = importlib.import_module(physika.__name__ + ".manta_liquid")
    sc = scene('driver', 'still')
    domain, block = sc.objects["Tank"], sc.objects["Block"]
    link = next(o for o in sc.objects if o.rigid_body_constraint)
    if case == 'handler':
        link.rigid_body_constraint.enabled = False
    elif case in ('disabled', 'late'):
        c = link.rigid_body_constraint
        c.disable_collisions = False
        c.enabled = False
        c.keyframe_insert("enabled", frame=1)
        c.enabled = case == 'late'
        c.keyframe_insert("enabled", frame=4)
    elif case != 'support':
        bpy.data.objects.remove(link, do_unlink=True)
    block.rigid_body.enabled = False
    if case == 'domain':
        bpy.context.view_layer.objects.active = domain
        bpy.ops.rigidbody.object_add()
        domain.rigid_body.enabled = False
        sc.collection.children.link(sc.rigidbody_world.collection)
    elif case == 'switch':
        block.modifiers.new("Water", "FLUID").fluid_type = 'EFFECTOR'
        for frame, animated in [(1, False), (3, True), (6, False)]:
            block.rigid_body.kinematic = animated
            block.keyframe_insert("rigid_body.kinematic", frame=frame)
    else:
        block.keyframe_insert("scale", frame=1)
        if case == 'support':
            block.scale.z = 0
            block.keyframe_insert("scale", frame=4)
        block.scale.z = 1.5
        block.keyframe_insert("scale", frame=sc.frame_end)

    expected = []
    for frame in range(1, sc.frame_end+1):
        sc.frame_set(frame)
        expected.append(tuple(block.matrix_world.translation))
    sc.frame_set(1)
    export = liquid.export_colliders

    def inspect(*args, **kwargs):
        receivers, tracks = export(*args, **kwargs)
        if case == 'domain':
            assert domain in tracks
            np.testing.assert_allclose(tracks[domain][0][:7], [0, 0, .5, 0, 0, 0, 1])
        np.testing.assert_allclose([tracks[block][i][:3] for i in range(sc.frame_end)], expected)
        reader = physika.physika_vsim.Reader(args[5])
        if case == 'support':
            resize = {r["tick"]: r for r in reader.scene["tracks"] if r["table"] == "rigid.resize"}
            for tick, z in [(3, 0), (7, 1.5)]:
                size = reader._read(resize[tick]["columns"]["scale"], -1)
                np.testing.assert_allclose(np.frombuffer(size, "<f4"), [1, 1, z])
        elif case == 'handler':
            assert [r["tick"] for r in reader.scene["tracks"] if r["table"] == "rigid.joint"] == [1]
        elif case in ('unrelated', 'disabled', 'late'):
            # A cache slot alone must not make a disabled box a collider.
            entry = next(o for o in reader.manifest["objects"] if o["key"] == block["physika_source"])
            assert (entry["piece"] != "0") == (case == "late")
        return receivers, tracks

    def engage(scene, graph):
        if scene == sc and link.rigid_body_constraint.enabled != (scene.frame_current >= 2):
            link.rigid_body_constraint.enabled = scene.frame_current >= 2

    with tempfile.TemporaryDirectory() as tmp, patch.object(liquid, "export_colliders", inspect):
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"test.blend"))
        hooks = bpy.app.handlers.depsgraph_update_post
        if case == 'handler':
            hooks.append(engage)
        try:
            physika.bake_domain(domain)
            if case == 'handler':
                physika.bake_domain(domain)
        finally:
            if case == 'handler':
                hooks.remove(engage)
        assert sc.rigidbody_world.point_cache.is_baked
    print("PASS prescribed", case, flush=True)


def sampled(case):
    import importlib

    liquid = importlib.import_module(physika.__name__ + ".manta_liquid")
    sc = scene('driver', 'still')
    link = next(o for o in sc.objects if o.rigid_body_constraint)
    block = sc.objects["Block"]
    visits = []
    paddle = sc.objects["Paddle"]
    paddle.rigid_body.collision_margin = .003

    def record(scene, graph):
        if scene == sc:
            visits.append(scene.frame_current)
            block.location.y += .001
            # The export must read the margin of frame 1. Write another one
            # only on the last frame. Blender rebuilds the shape on the frame
            # after a write and doesn't wait for its mesh there.
            if scene.frame_current in (1, scene.frame_end):
                margin = .003 if scene.frame_current == 1 else .01
                if not math.isclose(paddle.rigid_body.collision_margin, margin, rel_tol=1e-5):
                    paddle.rigid_body.collision_margin = margin

    if case == 'once':
        link.rigid_body_constraint.enabled = False
        block.rigid_body.enabled = False
    else:
        bpy.data.objects.remove(link, do_unlink=True)
        block.rigid_body.type = 'PASSIVE'
        if case == 'sphere':
            block.rigid_body.collision_shape = 'SPHERE'
        else:
            block.shape_key_add(name="Basis")
            key = block.shape_key_add(name="Narrow")
            for p in key.data:
                p.co.x *= 0 if case == "expand" else .5
            key.value = int(case == "expand")
            key.keyframe_insert("value", frame=3)
            key.value = int(case != "expand")
            key.keyframe_insert("value", frame=4)
        block.keyframe_insert("scale", frame=3)
        if case == 'sphere':
            block.scale.x = block.scale.z = 0
        elif case == "width":
            block.scale.x = 2
        block.keyframe_insert("scale", frame=4)
    sc.frame_set(1)
    export = liquid.export_colliders

    def inspect(*args, **kwargs):
        visits.clear()
        result = export(*args, **kwargs)
        assert [f for f in visits if f > 1] == list(range(2, sc.frame_end+1)), visits
        reader = physika.physika_vsim.Reader(args[5])
        column = reader.scene["tables"]["pieces"]["columns"]["rigid.margin"]
        margins = np.frombuffer(reader._read(column, -1), "<f4")
        assert np.float32(.003) in margins, margins
        if case == "expand":
            assert any(r["table"] == "rigid.resize" and r["tick"] == 3 for r in reader.scene["tracks"])
        for row in reader.scene["tracks"]:
            if row["table"] == "rigid.resize":
                size = reader._read(row["columns"]["scale"], -1)
                x = (.04 if row["tick"] else 0) if case == "expand" else 1
                np.testing.assert_allclose(np.frombuffer(size, "<f4"), [x, 1, 1])
        return result

    with tempfile.TemporaryDirectory() as tmp, patch.object(liquid, "export_colliders", inspect):
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"test.blend"))
        hooks = bpy.app.handlers.frame_change_post
        hooks.append(record)
        try:
            physika.bake_domain(sc.objects["Tank"])
        finally:
            hooks.remove(record)
    print("PASS sampled", case, flush=True)


def clear_study():
    """Keep a separate world take when Clear starts at a later study frame."""
    import shutil
    recovery = physika.liquid_recovery
    sc = scene("wheel", "jet")
    pool = sc.objects["Jet"]
    with tempfile.TemporaryDirectory() as tmp:
        bpy.ops.wm.save_as_mainfile(filepath=tmp + "/scope.blend")
        for root in (recovery.directory(sc, pool, "Pool"), recovery.directory(sc, None)):
            folder = root / "take-abcdefgh"
            (folder / "result.vsim/ticks").mkdir(parents=True)
            (folder / "input.sha256").write_bytes(root.name.encode() + b"\n" + b"0"*64 + b"\nGPU")
            (folder / "result.vsim/ticks/000000.json").write_bytes(b"{}")
        frames = [box(f"Water {i}", (0, 0, i), (.1, .1, .1)) for i in range(2)]
        for frame in frames:
            frame["physika_liquid"] = "Pool"
        head = frames[0]
        head["physika_first"] = True
        head["physika_water_source"] = pool
        # World records can use a custom name unrelated to the source object.
        head["physika_take_owner"] = pool["physika_source"]
        old = recovery.directory(sc, pool, "Pool")
        assert list(recovery.attempts(old)) and old != recovery.directory(sc, pool)
        pool.name = "Renamed"
        other = box("Other water", (0, 1, 1), (.1, .1, .1))
        other["physika_liquid"] = "Other"
        with patch.object(physika, "_partial_world", return_value=True):
            physika.clear(frames[-1])
        assert sc.objects.get("Other water"), "Study Clear deleted a partial world"
        assert not list(recovery.attempts(old))
        assert recovery.pending(sc, None)
        bpy.ops.object.select_all(action="DESELECT")
        with patch.object(shutil, "rmtree", side_effect=PermissionError("Read-only drive")):
            try:
                physika.clear()
            except (RuntimeError, OSError) as exc:
                assert "Clear" in str(exc), exc
            else:
                raise AssertionError("Clear silently left a take on disk")
        assert recovery.pending(sc, None)
        physika.clear()
        assert not recovery.pending(sc, None)
    print("PASS scoped study Clear", flush=True)


def retention(case):
    import importlib
    import json
    from contextlib import ExitStack
    import runpy

    recovery = physika.liquid_recovery
    worker = physika.worker
    cache = physika.cache
    original = worker.Request.__iter__

    def stop(request):
        for line in original(request):
            if line.startswith(b"PROGRESS 4 "):
                request.child.kill()
            yield line

    def water():
        return {o.name: o.as_pointer() for o in physika.liquid_objects(sc) if o.get("physika_liquid")}

    with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
        cleanup.callback(empty_scene)
        if case in ("native", "parents"):
            bpy.ops.wm.read_homefile(use_empty=True)
            sc = bpy.context.scene
            sc.frame_end = 10
            base = box("Block", (0, 0, .2), (.12, .15, .2), "ACTIVE")
            box("Floor", (0, 0, -.1), (1., 1., .2), "PASSIVE")
            if case == "parents":
                child = box("Child", (.3, 0, .1), (.1, .1, .1), "PASSIVE")
                child.parent = base
            pool = box("Pool", (-.12, 0, .5), (.4, .32, .25))
            point = sc.rigidbody_world.point_cache
            point.frame_end = sc.frame_end
            physika.liquid(pool, voxel=.07)
            bpy.ops.wm.save_as_mainfile(filepath=tmp + "/world.blend")
            with patch.object(worker.Request, "__iter__", stop):
                try:
                    physika.bake()
                except RuntimeError as exc:
                    assert "Incomplete" in str(exc), exc
                else:
                    raise AssertionError("Worker should have stopped")
            assert point.is_baked and 4 <= point.frame_end == len(water()) < sc.frame_end
            if case == "parents":
                assert child.parent != base
                physika.bake()
                assert point.is_baked and point.frame_end == sc.frame_end
                return
            with bpy.context.temp_override(point_cache=point):
                assert 'FINISHED' in bpy.ops.ptcache.free_bake()
                assert 'FINISHED' in bpy.ops.ptcache.bake(bake=True)
            assert point.is_baked and not physika._partial_world(sc), "Native cache mistaken for our partial"
            try:
                physika._check_scene(sc)
            except RuntimeError as exc:
                assert "Free" in str(exc)
            else:
                raise AssertionError("Retry would free a native bake")
            assert point.frame_end == sc.frame_end
            return

        sc = scene("wheel", "jet")
        sc.objects["Paddle"].rigid_body.type = 'PASSIVE'
        tank = sc.objects["Tank"]
        bpy.context.view_layer.objects.active = tank
        bpy.ops.wm.save_as_mainfile(filepath=tmp + "/tank.blend")
        root = recovery.directory(sc, tank)
        if case in ("complete", "lock"):
            if case == "complete":
                physika.bake_domain(tank)
                before = water()
                assert len(before) == sc.frame_end
            job = physika._LiquidBake(bpy.context, None)
            work = job.run()
            try:
                next(work)
                if case == "lock":
                    check = runpy.run_path(str(Path(__file__).with_name("test_liquid_lock.py")),
                                           run_name="probe")["check"]
                    check(root, busy=True)
                    work.close()
                    check(root, busy=False)
                    return
                import time
                for ready in work:
                    if job.completed >= 3:
                        job.cancelled = True
                    time.sleep(.001)
            except ValueError as exc:
                assert water() == before, "Interrupted rebake replaced complete playback"
                assert "complete bake" in str(exc).lower() and "on disk" in str(exc), exc
            else:
                raise AssertionError("Expected cancellation")
            finally:
                work.close()
            size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and p.name != "lock")
            assert recovery.pending(sc, tank) == size > 0
            # The complete result changes only after the explicit switch.
            assert 'FINISHED' in bpy.ops.physika.recover_liquid()
            assert water() != before
            if len(water()) < sc.frame_end:
                assert recovery.pending(sc, tank)
            _, path = physika.bake_domain(tank)
            assert "resume_tick" in json.loads(path.read_text()) or job.completed == sc.frame_end
            assert len(water()) == sc.frame_end and not recovery.pending(sc, tank)
            return

        if case == "metadata":
            # A previous version could leave an empty quality file on a full drive.
            with patch.object(worker.Request, "__iter__", stop):
                for name in ("Tank", "Renamed"):
                    tank.name = name
                    try:
                        physika.bake_domain(tank)
                    except ValueError as exc:
                        assert "Incomplete" in str(exc)
                    assert recovery.pending(sc, tank), "Lost the take after renaming and stopping again"
            folder, = recovery.attempts(root)
            (folder / "quality.json").write_bytes(b"")
            assert recovery.requested(sc, tank) is None
            physika.bake_domain(tank)
            assert len(water()) == sc.frame_end and not list(recovery.attempts(root))
            return

        playback = importlib.import_module(physika.__name__ + ".liquid_playback")
        for i in range(3):
            with (patch.object(worker.Request, "__iter__", stop),
                  patch.object(playback, "store", side_effect=OSError("Full mesh drive"))):
                try:
                    physika.bake_domain(tank)
                except ValueError as exc:
                    assert "Full mesh drive" in str(exc), exc
                else:
                    raise AssertionError("Expected a mesh write failure")
        attempts = list(recovery.attempts(root))
        assert len(attempts) == 1, f"{len(attempts)} takes after three failures"
        assert max(recovery.count(d/"result.vsim") for d in attempts) >= 4
        assert max(recovery.checkpoint(d/"result.vsim") for d in attempts) >= 1
        physika.clear(tank)
        assert not list(recovery.attempts(root)), "Clear left the take behind"


def publication(case):
    from contextlib import ExitStack
    import shutil
    import time
    recovery, worker = physika.liquid_recovery, physika.worker
    original = worker.Request.__iter__

    def stop(request):
        for line in original(request):
            if line.startswith(b"PROGRESS 10 " if case == "impact" else b"PROGRESS 4 "):
                request.child.kill()
            yield line

    with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
        cleanup.callback(empty_scene)
        path = Path(tmp)
        if case == "impact":
            bpy.ops.wm.read_homefile(use_empty=True)
            sc = bpy.context.scene
            box("Floor", (0, 0, -.2), (4, 4, .4), "PASSIVE")
            src = box("Drop", (0, 0, .75), (1, 1, 1), "ACTIVE")
            src.rigid_body.mass = 1000
            physika.fracture(src, mode="impact", strength=.02, min_size=.32)
            physika.liquid(box("Pool", (1.45, 0, .4), (.4, .4, .4)), voxel=.1)
            point = sc.rigidbody_world.point_cache
            point.frame_end = sc.frame_end = 14
            bpy.ops.wm.save_as_mainfile(filepath=str(path/"impact.blend"))
            with patch.object(worker.Request, "__iter__", stop):
                try:
                    physika.bake()
                except RuntimeError as exc:
                    assert "Incomplete" in str(exc), exc
            assert sc.get(physika.impact.CACHE) and point.frame_end < 14
            end = point.frame_end
            with patch.object(physika.cache, "populate", side_effect=OSError("Disk full")):
                try:
                    bpy.ops.physika.recover_liquid(world=True)
                except RuntimeError as exc:
                    assert "Disk full" in str(exc), exc
            assert point.is_baked and point.frame_end == end and sc.get(physika.impact.CACHE)
            report = physika.bake()
            assert "resume_tick" in report and point.frame_end == 14 and point.is_baked
            assert sc.get(physika.impact.CACHE) and not recovery.pending(sc, None)
            return

        sc = scene("wheel", "jet")
        tank = sc.objects["Tank"]
        bpy.context.view_layer.objects.active = tank
        bpy.ops.wm.save_as_mainfile(filepath=str(path/"tank.blend"))
        point = sc.rigidbody_world.point_cache
        if case in ("filter", "write"):
            physika.bake_domain(tank)
            before = poses(sc)
            sc.frame_set(1)
            if case == "write":
                with patch.object(physika.cache, "populate", side_effect=OSError("Disk full")):
                    try:
                        physika.bake_domain(tank)
                    except (RuntimeError, ValueError) as exc:
                        assert "Disk full" in str(exc) and "on disk" in str(exc), exc
                assert point.is_baked, "The old cache was freed before writing replacement frames"
                np.testing.assert_array_equal(poses(sc), before)
                return
            group = bpy.data.collections.new("Filter")
            link = str(path/"filter.blend")
            bpy.data.libraries.write(link, {group})
            with bpy.data.libraries.load(link, link=True) as (_, dest):
                dest.collections = ["Filter"]
            sc.rigidbody_world.effector_weights.collection = dest.collections[0]
            sc.objects["Block"].modifiers.new("Modified", "TRIANGULATE")
            assert point.is_baked
            with patch.object(worker, "Request", side_effect=AssertionError("Launch before validation")):
                try:
                    physika.bake_domain(tank)
                except (RuntimeError, ValueError) as exc:
                    assert "local" in str(exc), exc
                else:
                    raise AssertionError("Expected linked filter rejection")
            assert point.is_baked, "Lost the installed rigid cache"
            np.testing.assert_array_equal(poses(sc), before)
            return

        if case == "cancel":
            job = physika._LiquidBake(bpy.context, None)
            def cancel(request):
                for line in original(request):
                    if line.startswith(b"PROGRESS 4 "):
                        job.cancelled = True
                    yield line
            with patch.object(worker.Request, "__iter__", cancel):
                try:
                    for _ in job.run():
                        time.sleep(.002)
                except ValueError as exc:
                    assert "cancelled" in str(exc), exc
                else:
                    raise AssertionError("Expected cancellation during solve")
            assert point.is_baked and point.frame_end >= 4, point.frame_end
            return

        if case == "copy":
            copy = str(path/"copy.blend")
            visible = tank.modifiers[0].show_viewport
            job = physika._LiquidBake(bpy.context, None)
            work = job.run()
            try:
                for ready in work:
                    if ready:
                        bpy.ops.wm.save_as_mainfile(filepath=copy, copy=True)
                        break
                    time.sleep(.002)
            finally:
                work.close()
            bpy.ops.wm.open_mainfile(filepath=copy)
            assert not list(physika.liquid_objects(bpy.context.scene)), "Save Copy included staged water"
            assert bpy.context.scene.objects["Tank"].modifiers[0].show_viewport == visible
            return

        root = recovery.directory(sc, tank)
        with patch.object(worker.Request, "__iter__", stop):
            try:
                physika.bake_domain(tank)
            except ValueError as exc:
                assert "Incomplete" in str(exc), exc
        folder, = recovery.attempts(root)
        if case == "identity":
            tank.name = "Renamed"
            duplicate = tank.copy()
            sc.collection.objects.link(duplicate)
            duplicate.name = "Tank"
            physika.clear(duplicate)
            assert folder.exists() and recovery.pending(sc, tank), "Duplicate cleared original"
            assert not recovery.pending(sc, duplicate)
            bpy.ops.object.select_all(action="DESELECT")
            duplicate.hide_viewport = False
            bpy.context.view_layer.update()
            duplicate.hide_set(False)
            duplicate.select_set(True)
            bpy.context.view_layer.objects.active = duplicate
            assert set(bpy.context.selected_objects) == {duplicate}, bpy.context.selected_objects
            bpy.ops.physika.clear()
            assert folder.exists(), "Clearing the selected duplicate removed the original take"
            physika.clear(tank)
            assert not folder.exists()
            return

        # Crashes leave the generations on disk without running Python cleanup.
        for i in range(3):
            shutil.copytree(folder, root/f"take-crashed{i}")
        launch = recovery.Saved.launch
        def check(saved, engine):
            assert len(list(recovery.attempts(root))) == 1, "Abandoned generations survived to launch"
            return launch(saved, engine)
        with patch.object(recovery.Saved, "launch", check):
            physika.bake_domain(tank)
        assert not recovery.pending(sc, tank)


def ownership(case):
    """A failed publication cannot claim another output or another scene."""
    from contextlib import ExitStack
    recovery, worker = physika.liquid_recovery, physika.worker
    original = worker.Request.__iter__

    def stop(request):
        for line in original(request):
            if line.startswith(b"PROGRESS 4 "):
                request.child.kill()
            yield line

    with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
        cleanup.callback(empty_scene)
        project = Path(tmp)/"project.blend"
        if case in ("study", "names"):
            bpy.ops.wm.read_homefile(use_empty=True)
            sc = bpy.context.scene
            sc.frame_end = 10
            floor = box("Floor", (0, 0, -.1), (1., 1., .2), "PASSIVE")
            box("Crate", (.4, 0, .3), (.1, .1, .1), "ACTIVE")
            sc.rigidbody_world.point_cache.frame_end = sc.frame_end
            source = box("Study", (0, 0, .45), (.32, .32, .24))
            row = physika.liquid(source, name="A", voxel=.08)
            if case == "names":
                physika.liquid(source, name="B", voxel=.08)
            bpy.ops.wm.save_as_mainfile(filepath=str(project))
            if case == "names":
                with patch.object(worker.Request, "__iter__", stop):
                    try:
                        physika.bake_liquid("A", colliders=[floor])
                    except RuntimeError as exc:
                        assert "on disk" in str(exc), exc
                root, = recovery.roots(sc)
                interrupted, = recovery.attempts(root)
                physika.bake_liquid("B", colliders=[floor])
                assert interrupted.is_dir(), "B removed A's checkpoint"
                assert "resume_tick" in physika.bake_liquid("A", colliders=[floor])
                assert not interrupted.exists()
                return
            physika.bake_liquid(row["name"], colliders=[floor])
            prior = {o.as_pointer() for o in physika.liquid_objects(sc)}
            assert prior
            with patch.object(worker.Request, "__iter__", stop):
                try:
                    physika.bake()
                except RuntimeError as exc:
                    assert "complete" in str(exc).lower(), exc
                else:
                    raise AssertionError("Expected an interrupted world")
            assert prior <= {o.as_pointer() for o in physika.liquid_objects(sc)}, "Lost the standalone study"
            assert recovery.pending(sc, None)
            try:
                bpy.ops.physika.recover_liquid(world=True)
            except RuntimeError as exc:
                assert "other playback" in str(exc), exc
            else:
                raise AssertionError("Show world claimed a different bake")
            assert prior == {o.as_pointer() for o in physika.liquid_objects(sc)}
            physika.bake()
            prior = {o.as_pointer() for o in physika.liquid_objects(sc)}
            assert prior and sc.rigidbody_world.point_cache.is_baked
            with patch.object(worker.Request, "__iter__", stop):
                try:
                    physika.bake_liquid(row["name"], colliders=[floor])
                except RuntimeError as exc:
                    assert "complete bake" in str(exc), exc
                else:
                    raise AssertionError("Expected an interrupted study")
            assert prior == {o.as_pointer() for o in physika.liquid_objects(sc)}
            return

        sc = scene("wheel", "jet")
        tank = sc.objects["Tank"]
        bpy.context.view_layer.objects.active = tank
        bpy.ops.wm.save_as_mainfile(filepath=str(project))
        root = recovery.directory(sc, tank)
        if case == "scene":
            folder = root/"take-test"
            (folder/"result.vsim/ticks").mkdir(parents=True)
            (folder/"input.sha256").write_bytes(root.name.encode()+b"\n"+b"x"*64+b"\nGPU")
            (folder/"result.vsim/ticks/000000.json").write_bytes(b"{}")
            name = sc.name
            sc.name = "Renamed"
            other = sc.copy()
            other.use_fake_user = True
            other.name = name
            bpy.context.window.scene = other
            bpy.ops.object.select_all(action="DESELECT")
            physika.clear()
            assert folder.exists(), "Clear on the copy deleted the original scene's take"
            assert recovery.directory(sc, tank) == root != recovery.directory(other, tank)
            bpy.ops.wm.save_as_mainfile(filepath=str(project))
            bpy.ops.wm.open_mainfile(filepath=str(project))
            sc = bpy.data.scenes["Renamed"]
            assert recovery.directory(sc, sc.objects["Tank"]) == root
            assert not list(recovery.roots(bpy.data.scenes[name]))
            return

        point = sc.rigidbody_world.point_cache
        if case == "links":
            physika.bake_domain(tank)
            before = poses(sc)
            sc.frame_set(1)
            frame = next(iter(physika.liquid_objects(sc)))
            shared = bpy.data.collections.new("Instanced")
            sc.collection.children.link(shared)
            shared.objects.link(frame)
            sc.collection.objects.unlink(frame)
            instance = bpy.data.objects.new("Instance", None)
            sc.collection.objects.link(instance)
            instance.instance_type = 'COLLECTION'
            instance.instance_collection = shared
            bpy.context.view_layer.update()
            assert point.is_baked
            try:
                physika.bake_domain(tank)
            except (RuntimeError, ValueError) as exc:
                assert "shared collection" in str(exc), exc
            else:
                raise AssertionError("Expected a shared collection refusal")
            assert point.is_baked, "Freed the old rigid cache before checking all old water links"
            np.testing.assert_array_equal(poses(sc), before)
            return

        with patch.object(worker.Request, "__iter__", stop):
            try:
                physika.bake_domain(tank)
            except ValueError as exc:
                assert "Incomplete" in str(exc), exc
        folder, = recovery.attempts(root)
        if case == "read":
            manifest = folder/"result.vsim/manifest.json"
            hidden = manifest.rename(manifest.with_suffix(".offline"))
            try:
                bpy.ops.physika.recover_liquid()
            except RuntimeError:
                pass
            assert hidden.exists(), "A native read error deleted the only take"
            _, report = physika.bake_domain(tank)
            assert hidden.exists() and "resume_tick" not in report.read_text()
            hidden.rename(manifest)
            import shutil
            offline = shutil.copytree(folder, root/"take-offline")
            (offline/"result.vsim/manifest.json").unlink()
            corrupt = shutil.copytree(folder, root/"take-corrupt")
            (corrupt/"result.vsim/manifest.json").write_bytes(b"{}")
            assert 'FINISHED' in bpy.ops.physika.recover_liquid()
            assert folder.exists() and offline.exists() and not corrupt.exists()
            return

        bpy.ops.ed.undo_push(message="Partial water")
        physika.bake_domain(tank)
        assert not folder.exists()
        bpy.ops.ed.undo_push(message="Rebaked water")
        bpy.ops.ed.undo()
        sc = bpy.context.scene
        frames = [o for o in physika.liquid_objects(sc) if o.type == "MESH"]
        assert next(o for o in frames if o.get("physika_first"))["physika_incomplete"] == 1+len(frames)
        for frame in frames:
            sc.frame_set(frame.data[physika.liquid_playback.TICK])
            with physika.liquid_playback.export_frame(frame.data) as mesh:
                assert mesh.vertices, "Undo lost a finished water frame"


def interrupted():
    """The worker can vanish after publishing a tick and before reporting it."""
    import json
    import importlib
    import hashlib

    worker = importlib.import_module(physika.__name__ + ".worker")
    sc = scene('wheel', 'jet')
    original = worker.Request.__iter__

    cut = 4

    def fail(request):
        for line in original(request):
            if line.startswith(f"PROGRESS {cut} ".encode()):
                request.child.kill()
                request.child.wait()
                yield b'ERROR {"module":"world","code":"world.liquid.interval","message":"Liquid motion requires too many subdivisions","fix":"Reduce the frame interval."}\n'
                request.returncode = 1
                return
            yield line

    def water(sc):
        return [o for o in physika.liquid_objects(sc) if o.get("physika_liquid")]

    def stop(sc, **kwargs):
        with patch.object(worker.Request, "__iter__", fail):
            try:
                physika.bake_domain(sc.objects["Tank"], **kwargs)
            except (ValueError, RuntimeError) as exc:
                message = str(exc)
            else:
                raise AssertionError("Lost the refusal")
        point = sc.rigidbody_world.point_cache
        assert point.is_baked and 4 <= point.frame_end < sc.frame_end, message
        end = point.frame_end
        assert len(water(sc)) == end, (len(water(sc)), end)
        head = next(o for o in water(sc) if o["physika_first"])
        assert len(head["physika_liquid_clock"]["steps"]) == end - 1
        assert head["physika_incomplete"] == end+1
        assert "on disk" in message and f"frame {end+1}" in message and "Tank" in message and "[world.liquid.interval" in message, message
        print("PASS incomplete", message, flush=True)
        return end

    # Compare the raw marker tables as well as the installed rigid cache.
    hashes = []

    replace = Path.replace

    def publish(path, target):
        # The Blender cache can be mounted on a different volume.
        if Path(target).suffix == ".bphys":
            assert path.is_relative_to(Path(target).parent)
        return replace(path, target)

    def capture(reader, *args):
        # No Bullet preview before the first result. A native wheel
        # hinge would outlive its bodies when we reopen the file.
        if not hashes:
            point = sc.rigidbody_world.point_cache
            assert not physika.cache.frame_count(point), point.info
        h = hashlib.sha256()
        for k in reader.ticks():
            for key in ("P", "v", "liquid.id", "liquid.weight"):
                h.update(reader.column(k, "liquid.0", key))
        hashes.append(h.digest())
        return motion(reader, *args)

    quality = physika.liquid_quality
    # A temporary override was never saved to the file on disk.
    with (tempfile.TemporaryDirectory() as tmp, patch.object(physika.take, "motion", capture),
          patch.object(Path, "replace", publish), patch.dict(quality.LEVELS, Fast=(32, *quality.LEVELS["Fast"][1:]))):
        quality.modifier(sc.objects["Tank"]).domain_settings.resolution_max = 40
        project = str(Path(tmp)/"retry.blend")
        bpy.ops.wm.save_as_mainfile(filepath=project)
        stop(sc, quality="Fast")
        # A second stop can replace the first take before the next save.
        cut = 6
        end = stop(sc)
        assert end >= cut
        cut = 4
        # The .blend predates the take, including Blender's source UUIDs.
        bpy.ops.wm.open_mainfile(filepath=project)
        sc = bpy.context.scene
        tank = sc.objects["Tank"]
        bpy.context.view_layer.objects.active = tank
        assert 'FINISHED' in bpy.ops.physika.recover_liquid()
        assert quality.modifier(tank).domain_settings.resolution_max == 32
        assert len(water(sc)) == end == sc.rigidbody_world.point_cache.frame_end
        # A rejected retry must leave the previous prefix playable.
        bpy.ops.wm.save_as_mainfile(filepath=project)
        bpy.ops.wm.open_mainfile(filepath=project)
        sc = bpy.context.scene
        tank = sc.objects["Tank"]
        before = poses(sc)[:end]
        sc.frame_set(1)
        sc.rigidbody_world.time_scale = 1.5
        try:
            physika.bake_domain(tank)
        except ValueError as exc:
            assert "time scales" in str(exc), exc
        else:
            raise AssertionError("Expected a clock mismatch")
        sc.rigidbody_world.time_scale = 1
        assert len(water(sc)) == end == sc.rigidbody_world.point_cache.frame_end
        np.testing.assert_array_equal(poses(sc)[:end], before)
        sc.frame_set(1)
        _, path = physika.bake_domain(tank)
        report = json.loads(path.read_text())
        assert 1 <= report["resume_tick"] < end, report
        assert len(water(sc)) == sc.frame_end == sc.rigidbody_world.point_cache.frame_end
        assert not any("physika_incomplete" in o for o in water(sc))
        resumed = poses(sc)
        markers = hashes[-1]
        physika.clear()
        stop(sc)
        source = sc.objects["Jet"].modifiers["Jet"].flow_settings
        source.velocity_coord.x = 1.
        _, path = physika.bake_domain(tank)
        assert "resume_tick" not in json.loads(path.read_text())
        assert len(water(sc)) == sc.frame_end
        assert not np.allclose(poses(sc), resumed)
        physika.clear()
        source.velocity_coord.x = 2.
        # A scanner can keep the last pack open after playback commits.
        import shutil
        recovery = physika.liquid_recovery
        remove = shutil.rmtree
        def busy(path, *args, **kwargs):
            if Path(path).name == "result.vsim":
                (path / "manifest.json").unlink(missing_ok=True)
                raise PermissionError("Pack in use")
            return remove(path, *args, **kwargs)

        bpy.context.view_layer.objects.active = tank
        with patch.object(shutil, "rmtree", busy):
            assert 'FINISHED' in bpy.ops.physika.bake_gas()
        root = recovery.directory(sc, tank)
        leftover, = recovery.attempts(root)
        assert (leftover / "input.sha256").is_file()
        np.testing.assert_array_equal(poses(sc), resumed)
        assert markers == hashes[-1]
        physika.clear()
        assert not leftover.exists() and not list(recovery.attempts(root))
        # Surface construction may run out of memory with several
        # more solver ticks already published on disk.
        surface = importlib.import_module(physika.__name__ + ".liquid")
        build = surface._mesh
        calls = 0

        def exhausted(*args):
            nonlocal calls
            calls += 1
            if calls == 4:
                raise MemoryError("Surface allocation failed")
            return build(*args)

        with patch.object(surface, "_mesh", exhausted):
            try:
                physika.bake_domain(tank)
            except (ValueError, RuntimeError) as exc:
                assert "frame 4" in str(exc) and "memory" in str(exc), exc
            else:
                raise AssertionError("Expected a surface allocation failure")
        assert len(water(sc)) == sc.rigidbody_world.point_cache.frame_end == 3
        # Esc can arrive while meshing, after the engine has exited.
        bpy.context.view_layer.objects.active = tank
        job = physika._LiquidBake(bpy.context, None)
        work = job.run()
        next(work)
        if worker._active:
            worker._active.reader.join()
        try:
            for ready in work:
                if ready:
                    job.cancelled = True
        except ValueError as exc:
            assert "cancelled" in str(exc), exc
        else:
            raise AssertionError("Esc ignored during surface construction")
        assert 0 < len(water(sc)) == sc.rigidbody_world.point_cache.frame_end < sc.frame_end
        with patch.object(physika.liquid_recovery.Saved, "launch", side_effect=AssertionError("Repeated solve")):
            physika.bake_domain(tank)
        assert len(water(sc)) == sc.rigidbody_world.point_cache.frame_end == sc.frame_end
        physika.clear()
        sc.render.fps = 5
        try:
            physika.bake_domain(tank)
        except physika.Error as exc:
            assert "frame 2" in str(exc) and "0.1 seconds" in str(exc), exc
            assert exc.code.endswith("liquid.interval"), exc.report
        else:
            raise AssertionError("Expected the engine to refuse a 0.2 s frame")
        assert len(water(sc)) == sc.rigidbody_world.point_cache.frame_end == 1
        physika.clear()
        assert sc.rigidbody_world.point_cache.frame_end == sc.frame_end
    print("PASS interrupted liquid", flush=True)


interrupted()

clear_study()
follower()

for case in ("links", "study", "names", "read", "scene", "undo"):
    ownership(case)
    print("PASS ownership", case, flush=True)

for case in ("filter", "identity", "copy", "impact", "crash", "write", "cancel"):
    publication(case)
    print("PASS publication", case, flush=True)

for case in ("complete", "lock", "native", "parents", "prune", "metadata"):
    retention(case)
    print("PASS retention", case, flush=True)

for case in ('once', 'sphere', 'width', 'expand'):
    sampled(case)

for case in ('switch', 'domain', 'unrelated', 'support', 'disabled', 'late', 'handler'):
    prescribed(case)

for name in ('wheel', 'gate', 'break', 'motor', 'block', 'moving', 'driver', 'bearing', 'frozen', 'base'):
    check(name)
release_joints()
print("PASS liquid joints")
