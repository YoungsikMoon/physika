# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run from a fresh installation with python -I python/test_new_cloth.py."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import physika as pk


def _solid_budget(order):
    import os
    import resource
    import physika_vsim
    from physika import deform

    load = {"cloth": deform.library, "vsim": physika_vsim._native}
    for name in order:
        load[name]()
    cube = pk.Scene().box("Jelly")
    solid = dict(name="Jelly", density=1000, young=10000, thickness=.001, size=.003)
    check = unittest.TestCase()
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    # Control free memory without allocating it. At 12 KiB per point, 64 and 112 MiB
    # fit the eight skin points and grids of 17^3 and 21^3 corners (16 and 20 cells across).
    for _ in range(25):
        for mib, minimum in ((64, "0.0625"), (112, "0.05")):
            pages = int(Path("/proc/self/statm").read_text().split()[0])
            limit = pages * os.sysconf("SC_PAGE_SIZE") + (mib << 20)
            resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
            with check.assertRaises(deform.physika_cloth.Error) as refused:
                deform.library().cloth(fabric=None, device="cpu", threads=1, rest=cube.vertices,
                                       triangle=cube.faces, solid=solid, solid_of=[0] * len(cube.faces))
            check.assertEqual(str(refused.exception), "Jelly — Cell Size 0.003 m exceeds the grid budget. "
                              f"Use at least {minimum} m for each manual Cell Size.")


class Standalone(unittest.TestCase):
    def test_no_card(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from physika import deform

        lib = deform.library()
        deform.library.cache_clear()
        self.addCleanup(deform.library.cache_clear)
        stderr = StringIO()
        with patch.object(deform.physika_cloth, "Library", return_value=lib), \
                patch.object(lib, "trouble", "Old driver\nupgrade it"), \
                patch.object(lib, "devices", {"cpu": "Processor"}), \
                redirect_stderr(stderr), tempfile.TemporaryDirectory() as tmp:
            for hair in (False, True):
                scene = pk.Scene()
                if hair:
                    scene.hair("guide", [[(0,0,0), (0,0,.1)]])
                else:
                    scene.cloth(scene.mesh("sheet", np.eye(3), [(0,1,2)]))
                take = scene.bake(Path(tmp)/str(hair), frames=2)
                self.assertEqual(take.manifest["cloth_device"], "cpu")
        self.assertEqual(len(stderr.getvalue().splitlines()), 1)
        self.assertRegex(stderr.getvalue(), "Old driver.*CPU")

    def test_resume_without_card(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from physika import deform

        lib = deform.library()
        self.addCleanup(deform.library.cache_clear)
        for mixed in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                scene = pk.Scene()
                scene.cloth(scene.mesh("sheet", np.eye(3), [(0,1,2)]), air_drag=0)
                if mixed:
                    scene.hair("lock", [[(2,0,0), (2,0,-.1)]])
                # Exercise the same selection on hosts that only have a CPU.
                with patch.object(deform.physika_cloth.Cloth, "device", return_value="cuda"):
                    take = scene.bake(Path(tmp)/"first", frames=4, checkpoint_every=1)
                stderr = StringIO()
                deform.library.cache_clear()
                with patch.object(deform.physika_cloth, "Library", return_value=lib), \
                        patch.object(lib, "devices", {"cpu": "Processor"}), \
                        patch.object(lib, "trouble", "Old driver"), redirect_stderr(stderr):
                    if mixed and take.manifest["cloth_device"][1] != "cpu":
                        with self.assertRaisesRegex(pk.Error, "hair.*CPU"):
                            pk.resume(take.path, Path(tmp)/"again", tick=1)
                        self.assertEqual(stderr.getvalue(), "")
                        continue
                    again = pk.resume(take.path, Path(tmp)/"again", tick=1)
                self.assertEqual(len(stderr.getvalue().splitlines()), 1)
                self.assertRegex(stderr.getvalue(), "Old driver.*CPU")
                self.assertEqual(again.manifest["cloth_device"], ["cpu","cpu"] if mixed else "cpu")
                self.assertEqual(take.column(1, "cloth", "P"), again.column(1, "cloth", "P"))
                self.assertLess(again.array(3, "cloth", "P", width=3)[0,2],
                                again.array(1, "cloth", "P", width=3)[0,2])

    def test_stale_card_list(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from physika import deform

        lib = deform.library()
        scene = pk.Scene()
        scene.cloth(scene.mesh("sheet", np.eye(3), [(0,1,2)]))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(deform.physika_cloth.Cloth, "device", return_value="cuda"):
                take = scene.bake(Path(tmp)/"first", frames=2, checkpoint_every=1)
            create = deform.create
            def changed(setup, threads, device, drive, tick):
                if device == "cuda":
                    raise deform.physika_cloth.Error("no device cuda")
                return create(setup, threads, device, drive, tick)
            with patch.object(lib, "devices", {"cpu":"Processor", "cuda":"Card"}), \
                    patch.object(deform, "create", changed), redirect_stderr(StringIO()):
                take = pk.resume(take.path, Path(tmp)/"again", tick=0)
            self.assertEqual(take.manifest["cloth_device"], "cpu")

    def test_remaining_card(self):
        from unittest.mock import patch
        from physika import deform
        with patch.object(deform.library(), "devices", {"cpu":"Processor", "cuda":"Card"}):
            self.assertEqual(deform.device_for({"groom":{}}, ["cuda:1","cuda"]), ["cpu","cuda"])

    def test_unavailable_hair_layout(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from physika import deform

        scene = pk.Scene()
        scene.hair("lock", [[(0,0,0), (0,0,-.1)]])
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(deform.physika_hair.Hair, "device", return_value="cuda"):
                take = scene.bake(Path(tmp)/"hair", frames=2, checkpoint_every=1)
            stderr = StringIO()
            with patch.object(deform.library(), "devices", {"cpu":"Processor"}), redirect_stderr(stderr):
                with self.assertRaisesRegex(pk.Error, "hair.*CPU"):
                    pk.resume(take.path, Path(tmp)/"again", tick=0)
            self.assertEqual(stderr.getvalue(), "")

    def test_cloth_threads(self):
        from unittest.mock import patch
        from physika import deform

        class ReachedEngine(Exception):
            pass

        for plastic in (False, True):
            scene = pk.Scene()
            panel = scene.mesh("panel", np.eye(3), [(0, 1, 2)])
            scene.cloth(panel, **({"crease_yield": .01} if plastic else {}))
            with tempfile.TemporaryDirectory() as tmp:
                call = (patch("physika.fabric.subprocess.run", side_effect=ReachedEngine) if plastic else
                        patch.object(deform.library(), "cloth", side_effect=ReachedEngine))
                with call as engine:
                    with self.assertRaisesRegex(pk.Error, "ReachedEngine"):
                        scene.bake(Path(tmp)/"two", frames=2, threads=2)
                    if plastic:
                        self.assertEqual(engine.call_args.args[0][3:], ["", "4294967295", "2"])
                    else:
                        self.assertEqual(engine.call_args.kwargs["threads"], 2)
                    with self.assertRaisesRegex(pk.Error, "threads"):
                        scene.bake(Path(tmp)/"bad", frames=2, threads=0)
                    engine.assert_called_once()

    def test_mass_help(self):
        help = pk.help("cloth")
        self.assertIn("0.3", help["blender_mass"])
        self.assertIn(str(help["presets"]["cotton"]["profile"]["density"]), help["blender_mass"])

    def test_chamber(self):
        scene = pk.Scene(gravity=(0, 0, 0), fps=30)
        faces = [(i, (i+1)%4, 4) for i in range(4)] + [((i+1)%4, i, 5) for i in range(4)]
        shell = scene.mesh("balloon", [(1,0,0), (0,1,0), (-1,0,0), (0,-1,0), (0,0,1), (0,0,-1)], faces)
        profile = pk.help("cloth")["presets"]["rubber"]["profile"]
        scene.cloth(shell, material=profile, pressure=1, self_distance=0)
        scene.rest_volume(shell, {1: 4/3, 8: 2}, pressure_scale=200)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "inflated", frames=10, checkpoint_every=2)
            xyz = take.array(9, "cloth", "P", width=3)
            radius = np.linalg.norm(xyz, axis=1).mean()
            self.assertTrue(1.01 < radius < 1.3, radius)
            again = pk.resume(take.path, Path(tmp) / "again", tick=4)
            np.testing.assert_allclose(again.array(9, "cloth", "P", width=3), xyz, rtol=0, atol=1e-6)

    def test_chamber_shells(self):
        scene = pk.Scene(gravity=(0, 0, 0))
        a = np.vstack([np.zeros(3), np.eye(3)])
        faces = np.array([(1,2,3), (0,3,2), (0,1,3), (0,2,1)])
        pair = scene.mesh("pair", np.vstack([a, .8*a+(2,0,0)]), np.vstack([faces, faces+4]))
        scene.cloth(pair)
        scene.rest_volume(pair, 1/6, pressure_scale=500)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "pair", frames=6, checkpoint_every=2)
            xyz = take.array(5, "cloth", "P", width=3)
            np.testing.assert_allclose(xyz[:4], a, atol=1e-5)
            self.assertGreater(np.linalg.det(xyz[5:] - xyz[4]), .8**3)

            scene = pk.Scene()
            index = np.array([0,4,5,6])
            bad = scene.mesh("pinch", np.vstack([a, -a[1:]]), np.vstack([faces, index[faces]]))
            scene.cloth(bad)
            scene.rest_volume(bad, 1/6, pressure_scale=500)
            with self.assertRaisesRegex(pk.Error, "rest_volume"):
                scene.bake(Path(tmp) / "pinch", frames=2)

    def test_chamber_contacts(self):
        from physika import deform
        scene = pk.Scene()
        x = np.vstack([np.zeros(3), np.eye(3)])
        tri = np.array([(1,2,3), (0,3,2), (0,1,3), (0,2,1)])
        pair = scene.mesh("pair", np.vstack([x, x+2]), np.vstack([tri, tri+4]))
        scene.cloth(pair, self_distance=0, self_friction=.25)
        scene.rest_volume(pair, .1, pressure_scale=500)
        other = scene.mesh("other", x+4, tri)
        scene.cloth(other, self_friction=1.)
        setup, _ = deform.arrays(scene, [pair, other], scene.intent(), [], 2, 24)
        self.assertLess(setup["between"][0, 1], 0)
        self.assertEqual(setup["between"][1, 2], .5)

    def test_distant_sheets(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = pk.Scene()
            def triangle(name, x, size):
                mesh = scene.mesh(name, [(0,0,0), (size,0,0), (0,size,0)], [(0,1,2)], position=(x,0,0))
                scene.cloth(mesh, pins=range(3))
            triangle("small", 0, .01)
            triangle("far", 10_000_000, 1)
            with self.assertRaisesRegex(pk.Error, "float32"):
                scene.bake(Path(tmp)/"wide", frames=2)
            scene = pk.Scene()
            triangle("small", 10_000_000, .01)
            take = scene.bake(Path(tmp)/"local", frames=2)
            x, _ = take.cloth_surface(0)
            self.assertAlmostEqual(x[1,0]-x[0,0], .01, places=7)
            scene = pk.Scene()
            xyz = .01*np.eye(3)
            mesh = scene.mesh("driven", xyz, [(0,1,2)])
            scene.cloth(mesh, pins=range(3), pin_targets=[xyz, xyz+1e7])
            with self.assertRaisesRegex(pk.Error, "float32"):
                scene.bake(Path(tmp)/"motion", frames=2)
            scene = pk.Scene()
            mesh = scene.mesh("weak", xyz, [(0,1,2)])
            scene.cloth(mesh, pins=range(3), pin_targets=[xyz, xyz+1e7], pin_springs=1.e-16)
            take = scene.bake(Path(tmp)/"springs", frames=2)
            x, _ = take.cloth_surface(1)
            self.assertGreater(np.linalg.norm(x[1]-x[0]), .01)

    def test_clearance(self):
        def drop(path, other):
            scene = pk.Scene()
            x = [(0,0,.05), (.15,0,.05), (0,.15,.05)]
            floor = [(-.3,-.3,0), (.9,-.3,0), (-.3,.9,0)]
            if other == "self":
                panel = scene.mesh("fold", x+floor, [(0,1,2), (3,4,5)])
                scene.cloth(panel, thickness=.001, self_distance=.04, pins=[3,4,5])
            else:
                panel = scene.mesh("panel", x, [(0,1,2)])
                scene.cloth(panel, thickness=.001, self_distance=.04)
                bed = scene.mesh("bed", floor, [(0,1,2)], static=other == "body")
                if other == "sheet":
                    scene.cloth(bed, thickness=.001, pins=[0,1,2])
            take = scene.bake(path, frames=9)
            return take.array(8, "cloth", "P", width=3)[:3,2]

        with tempfile.TemporaryDirectory() as tmp:
            # Two half-layers, one against a bare plane. Contact yields
            # slightly under the falling panel's weight (under 1 percent).
            for other, gap in (("body", .0005), ("sheet", .001), ("self", .04)):
                np.testing.assert_allclose(drop(Path(tmp)/other, other), gap, rtol=.01)

    def test_rest_mass(self):
        # The three equal springs see just the weight of the sheet in Z.
        # Changing its natural lengths in XY cannot change that translation.
        def fall(folder, ratio):
            scene = pk.Scene(fps=60)
            x = np.array([(0.,0,0), (1.,0,0), (0,1.,0)])
            panel = scene.mesh("panel", x, [(0,1,2)])
            profile = dict(pk.help("cloth")["presets"]["cotton"]["profile"], density=.2)
            scene.cloth(panel, material=profile, pins=[0,1,2], pin_springs=20., air_drag=0)
            scene.rest_shape(panel, {1: x, 2: ratio*x})
            take = scene.bake(folder, frames=3)
            z = [take.array(i, "cloth", "P", width=3)[:,2].mean() for i in (0, 2)]
            return z[1] - z[0]
        with tempfile.TemporaryDirectory() as tmp:
            # First full frame at the new size. Allow 2 um for the iterative
            # spring solve at metre scale (a quarter-mass panel misses by mm).
            self.assertAlmostEqual(fall(Path(tmp)/"half", .5), fall(Path(tmp)/"full", 1.), delta=2e-6)

    def test_rest_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = pk.Scene(gravity=(0, 0, 0))
            sheet = scene.mesh("panel", [(0,0,0), (1,0,0), (0,1,0)], [(0,1,2)])
            scene.cloth(sheet, self_distance=0)
            scene.rest_shape(sheet, {1: sheet.vertices, 10: .8*sheet.vertices})
            take = scene.bake(Path(tmp) / "shrunk", frames=16, checkpoint_every=4)
            xyz = take.array(15, "cloth", "P", width=3)
            self.assertLess(abs(np.linalg.norm(xyz[1]-xyz[0])-.8), .01)
            again = pk.resume(take.path, Path(tmp) / "resume", tick=4)
            for k in range(5, 16):
                np.testing.assert_allclose(again.array(k, "cloth", "P"), take.array(k, "cloth", "P"),
                                           atol=1e-6, rtol=0)

            scene = pk.Scene(gravity=(0, 0, 0))
            sheet = scene.mesh("fold", .01*np.array([(0,0,0), (1,0,0), (0,1,0), (0,-1,0)]), [(0,1,2), (1,0,3)])
            scene.cloth(sheet, pins=[0, 1, 2], self_distance=0)
            folded = sheet.vertices.copy()
            folded[3] = (0, -.008, .006)
            scene.rest_shape(sheet, {1: sheet.vertices, 8: folded})
            take = scene.bake(Path(tmp) / "fold", frames=12)
            self.assertAlmostEqual(take.array(11, "cloth", "P", width=3)[3, 2], .006, delta=.0001)

    def test_spring_cage_controls(self):
        from physika.tearing import soft_body
        points = [(x,0,-j) for x in (0.,.1,.2) for j in range(2)]
        for control in ("rest_shape","rest_volume"):
            scene = pk.Scene()
            mesh = soft_body(scene, "strip", points, [(0,2,1),(1,2,3),(2,4,3),(3,4,5)], [(2,3)],
                             stiffness=100, density=1, strength=10, seam_stiffness=50)
            if control == "rest_shape":
                scene.rest_shape(mesh, mesh.vertices)
            else:
                scene.rest_volume(mesh, 1, pressure_scale=2)
            with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(pk.Error, control):
                scene.bake(Path(tmp)/"strip", frames=2)

    def test_spring_cage(self):
        from physika.tearing import soft_body
        points = np.array([(10000+x, 0, -.1*j) for x in (0,.0123,.0369) for j in range(2)])
        faces = [(0,2,1), (1,2,3), (2,4,3), (3,4,5)]
        scene = pk.Scene(gravity=(0,0,0))
        path = np.repeat(points[None,[0,1,4,5]], 8, axis=0)
        path[2:,2:,0] += .02
        soft_body(scene, "strip", points, faces, [(2,3)], stiffness=9, damping=.03,
                  strain=.02, gauge=.01, seam_stiffness=50, density=1, pins=[0,1,4,5], pin_targets=path)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"cage", frames=8, checkpoint_every=1)
            again = pk.resume(take.path, Path(tmp)/"again", tick=1)
            np.testing.assert_allclose(take.cloth_surface(1)[0], points, atol=1e-7, rtol=0)
            self.assertEqual(len(take.cloth_surface(7)[0]), 8)
            self.assertEqual([e["cause"] for e in take.constraint_events(7)], ["strain", "strain"])
            self.assertEqual(take.constraint_events(7), again.constraint_events(7))
            np.testing.assert_allclose(again.cloth_surface(7)[0], take.cloth_surface(7)[0], atol=1e-6, rtol=0)

    def test_equal_force_limit(self):
        scene = pk.Scene(gravity=(0,0,0))
        a = scene.mesh("sheet", [(0,0,0), (.1,0,0), (0,.1,0)], [(0,1,2)])
        scene.cloth(a, pins=[0,1,2])
        scene.constraint("attach", (a,0), target=(0,0,.125), stiffness=8,
                         break_force=1, break_strain=.5, gauge=.125)
        with tempfile.TemporaryDirectory() as tmp:
            event, = scene.bake(Path(tmp)/"equal", frames=2).constraint_events(1)
            self.assertEqual(event["cause"], "strain")

    def test_welded_layers(self):
        for split in (True, False):
            scene = pk.Scene(gravity=(0, 0, 0))
            v = [(0,0,0), (.1,0,0), (0,.1,0)]
            if split:
                a, b = [scene.mesh(name, v, [(0,1,2)]) for name in ("left", "right")]
                for panel in (a, b):
                    scene.cloth(panel, pins=[0,1,2], self_distance=0)
            else:
                a = b = scene.mesh("layers", v+v, [(0,1,2), (3,4,5)])
                scene.cloth(a, pins=range(6), self_distance=0)
            scene.constraint("weld", (a,0), (b,0 if split else 3), stiffness=1)
            with tempfile.TemporaryDirectory() as tmp:
                if split:
                    with self.assertRaisesRegex(pk.Error, "overlap"):
                        scene.bake(Path(tmp)/"cross", frames=2)
                else:
                    take = scene.bake(Path(tmp)/"pass", frames=2)
                    np.testing.assert_allclose(take.array(1, "cloth", "P", width=3), v+v, atol=1e-7)

    def test_released_layers(self):
        # The overlap is forbidden for a live weld (test_welded_layers).
        for stiffness in (None, 1):
            scene = pk.Scene(gravity=(0,0,0))
            v = [(0,0,0), (.1,0,0), (0,.1,0)]
            a, b = [scene.mesh(name, v, [(0,1,2)]) for name in ("left", "right")]
            for panel in (a, b):
                scene.cloth(panel, pins=[0,1,2])
            scene.constraint("weld", (a,0), (b,0), stiffness=stiffness, release_frame=1)
            with tempfile.TemporaryDirectory() as tmp:
                take = scene.bake(Path(tmp)/"released", frames=2, checkpoint_every=1)
                event, = take.constraint_events(1)
                self.assertEqual((event["cause"], event["tick"], event["load"]), ("release", 0, 0))
                np.testing.assert_allclose(take.array(1, "cloth", "P", width=3), v+v, atol=1e-7)

    def test_prescribed_crossings(self):
        scene = pk.Scene(fps=24, gravity=(0,0,0))
        sheet = scene.mesh("panel", [(0,0,0), (1,0,0), (0,1,0)], [(0,1,2)])
        scene.cloth(sheet, pins=[0,1,2])
        a, b = (sheet,0), (sheet,1)
        scene.constraint("weld", a, target=lambda t: (0,t,0), stiffness=100, break_force=10)
        scene.constraint("glue", a, b, stiffness=50, rest={1:1, 5:.8}, break_strain=.12)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"break", frames=5, checkpoint_every=1)
            again = pk.resume(take.path, Path(tmp)/"resume", tick=2)
            self.assertEqual(take.constraint_events(4), again.constraint_events(4))
            glue, weld = take.constraint_events(4)
            self.assertAlmostEqual(glue["strain"], .12, places=6)
            self.assertAlmostEqual(glue["fraction"], (.9-1/1.12)/.05, places=6)
            self.assertAlmostEqual(weld["load"], 10, places=5)
            self.assertAlmostEqual(weld["fraction"], .4, places=6)

    def test_discontinuous_gauge(self):
        # Rest switches from a separate gauge to a positive natural length.
        # There is no continuous strain to interpolate across the switch.
        scene = pk.Scene(gravity=(0,0,0))
        sheet = scene.mesh("panel", [(0,0,0), (1,0,0), (0,1,0)], [(0,1,2)])
        scene.cloth(sheet, pins=[0,1,2])
        scene.constraint("glue", (sheet,0), target={1:(0,0,.2), 2:(0,0,5.)}, stiffness=1,
                         rest={1:0, 2:1}, break_strain=3, gauge=.1)
        with tempfile.TemporaryDirectory() as tmp:
            event, = scene.bake(Path(tmp)/"gauge", frames=2).constraint_events(1)
            self.assertEqual(event["cause"], "strain")
            self.assertGreaterEqual(event["strain"], 3)

    def test_first_prescribed_crossing(self):
        # The force rises above .63 and falls below it again before the
        # strain limit is crossed. A search assuming monotonic load misses it.
        scene = pk.Scene(gravity=(0,0,0))
        sheet = scene.mesh("panel", [(0,0,0), (1,0,0), (0,1,0)], [(0,1,2)])
        scene.cloth(sheet, pins=[0,1,2])
        scene.constraint("attach", (sheet,0), target={1:(0,0,.6), 2:(0,0,1.6)},
                         stiffness=1, strength={1:1, 2:.01}, break_force=.63, break_strain=1.4, gauge=1)
        with tempfile.TemporaryDirectory() as tmp:
            event, = scene.bake(Path(tmp)/"cross", frames=2).constraint_events(1)
            self.assertEqual(event["cause"], "force")
            self.assertAlmostEqual(event["fraction"], min(np.roots([-.99,.406,-.03])), places=6)

    def test_inactive_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mixed in (False, True):
                scene = pk.Scene(gravity=(0,0,0))
                panel = scene.mesh("panel", np.eye(3), [(0,1,2)])
                scene.cloth(panel)
                a = (panel, 0)
                scene.constraint("attach", a, target=(0,0,0), strength=0, release_frame=1)
                if mixed:
                    scene.constraint("attach", a, target=(1,0,.1), stiffness=10)
                scene.constraint("attach", a, target=(0,0,0), release_frame=1)
                scene.constraint("weld", a, (panel,1), strength={1:0, 3:0, 4:1}, release_frame=3)
                calls = []
                def strength(t):
                    calls.append(t)
                    return 0
                scene.constraint("attach", a, target=(0,0,0), strength=strength)
                take = scene.bake(Path(tmp)/str(mixed), frames=4, checkpoint_every=1)
                self.assertEqual(calls, [0, 1/24, 2/24, 3/24])
                again = pk.resume(take.path, Path(tmp)/("resume"+str(mixed)), tick=1)
                for read in (take, again):
                    events = read.constraint_events(3)
                    self.assertEqual([(e["id"], e["tick"]) for e in events], [(0,0), (1+mixed,0), (2+mixed,2)])
                    load = read.array(3, "constraints", "load")
                    self.assertEqual(np.count_nonzero(load), int(mixed))
                    if mixed:
                        self.assertGreater(load[1], 0)

    def test_released_lips(self):
        for release, stiffness in ((2, 1000), (1, 1000), (1, None)):
            with self.subTest(release=release, stiffness=stiffness):
                self.released_lips(release, stiffness)

    def released_lips(self, release, stiffness):
        scene = pk.Scene(gravity=(0,0,0))
        v = [(x,y,-j) for x,y in [(0,0),(1,0),(1,0),(1.5,.866)] for j in range(2)]
        mesh = scene.mesh("strip", v, [(0,2,1),(1,2,3),(4,6,5),(5,6,7)])
        scene.cloth(mesh)
        for i in (2,3):
            scene.constraint("weld", (mesh,i), (mesh,i+2), stiffness=stiffness, release_frame=release,
                             break_strain=.1 if release == 1 else None)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"lips", frames=4, checkpoint_every=1)
            np.testing.assert_allclose(take.array(3,"cloth","P",width=3), v, atol=1e-6)
            if release == 2:
                self.assertEqual(take.constraint_events(0), [])
            self.assertEqual([(e["id"], e["tick"], e["cause"]) for e in take.constraint_events(1)],
                             [(0, release-1, "release"), (1, release-1, "release")])
            for tick in (0, 1, 2):
                resumed = pk.resume(take.path, Path(tmp)/f"again{tick}", tick=tick)
                np.testing.assert_allclose(resumed.array(3,"cloth","P",width=3), v, atol=1e-6)
                self.assertEqual(resumed.constraint_events(3),take.constraint_events(3))

    def test_strut_limit(self):
        scene = pk.Scene(gravity=(0,0,0))
        panel = scene.mesh("sheet", [(0,0,0), (1,0,0), (0,1,0)], [(0,1,2)])
        scene.cloth(panel, pins=[0,1,2])
        # Both distances round to 0.5 in float32. Only the shorter breaks.
        for z in (.5 - 2**-27, .5 + 2**-27):
            scene.constraint("strut", (panel,0), target=(0,0,z), rest=1, stiffness=100, break_force=50)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"limit", frames=2)
            event, = take.constraint_events(1)
            self.assertEqual((event["id"], event["cause"]), (0, "force"))

    def test_break_inside_frame(self):
        # The endpoints are unloaded at both frame boundaries. In between,
        # the struts reach 50 and 75 N at 1/4 and 3/8 of the frame.
        scene = pk.Scene(gravity=(0,0,0), fps=24)
        panel = scene.mesh("sheet", [(0,0,0), (1,0,0), (0,1,0)], [(0,1,2)])
        scene.cloth(panel, pins=[0,1,2])
        for strength in (75, 50, 100, 50):
            scene.constraint("strut", (panel,0), target={1:(0,0,-1), 2:(0,0,1)},
                             rest=1, stiffness=100, break_force=strength)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"pass", frames=3, checkpoint_every=1)
            events = take.constraint_events(1)
            self.assertEqual([e["id"] for e in events], [1,3,0])
            for e in events:
                self.assertEqual(e["cause"], "force")
                self.assertEqual(e["fraction"], e["load"]/200)
                self.assertTrue(1 < e["substep"] <= e["steps"])
            again = pk.resume(take.path, Path(tmp)/"again", tick=0)
            self.assertEqual(again.constraint_events(2), events)

    def test_breaking_links(self):
        scene = pk.Scene(gravity=(0,0,0), fps=24)
        a = scene.mesh("sheet", [(0,0,0), (.1,0,0), (0,.1,0)], [(0,1,2)])
        scene.cloth(a, pins=[0,1,2])
        scene.constraint("attach", (a,0), target=(0,0,.02), stiffness=100,
                         break_force={1: 3, 3: 1}, release_frame=5)
        scene.constraint("strut", (a,1), target=(.1,0,0), rest=.04, stiffness=10, break_force=.3)
        scene.constraint("stitch", (a,2), target=(0,.1,.3), rest=.2, stiffness=10, break_strain=.45)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"break", frames=6, checkpoint_every=1)
            again = pk.resume(take.path, Path(tmp)/"again", tick=1)
            events = take.constraint_events(5)
            self.assertEqual(events, again.constraint_events(5))
            self.assertEqual([(e["id"],e["cause"]) for e in events], [(1,"force"),(2,"strain"),(0,"force")])
            np.testing.assert_allclose([e["load"] for e in events], [.4,1.,2.], atol=1e-6)
            self.assertEqual(events[0]["tick"], 1)
            self.assertAlmostEqual(events[1]["strain"], .5, places=5)
            for event in events:
                self.assertTrue(0 < event["substep"] <= event["steps"])

    def test_elastic_links(self):
        scene = pk.Scene(gravity=(0, 0, 0))
        v = [(0,0,0), (.1,0,0), (0,.1,0)]
        t = [(0,1,2)]
        a = scene.mesh("sheet", v, t)
        scene.cloth(a, pins=[0,1,2])
        b = scene.mesh("solid", np.vstack([np.zeros(3), .1*np.eye(3)]),
                       [(1,2,3), (0,3,2), (0,1,3), (0,2,1)], position=(0,0,1))
        scene.volumetric(b, pins=[0,1,2,3])
        scene.constraint("glue", (a,0), (b,0), stiffness=100, rest={1:1., 5:.8})
        scene.constraint("attach", (a,1), target={1:(.1,0,0), 5:(.1,0,.4)}, stiffness=10, release_frame=3)
        scene.constraint("stitch", (a,2), (b,2), stiffness=10, rest=2)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "ties", frames=5, checkpoint_every=2)
            again = pk.resume(take.path, Path(tmp) / "again", tick=2)
            for k in range(5):
                p = take.array(k, "cloth", "P", width=3)
                self.assertEqual(p.shape, (7, 3))
                np.testing.assert_allclose(take.array(k, "constraints", "load"),
                                           [5*k, min(k,2), 0], atol=1e-5)
                self.assertEqual(take.column(k, "constraints", "load"), again.column(k, "constraints", "load"))
            event, = again.constraint_events(4)
            self.assertEqual((event["tick"], event["id"], event["cause"]), (2, 1, "release"))

        scene = pk.Scene(gravity=(0,0,0))
        a = scene.mesh("sheet", v, t)
        scene.cloth(a)
        scene.constraint("attach", (a,0), target=(0,0,.04), stiffness=50)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "tow", frames=4, checkpoint_every=1)
            self.assertGreater(take.array(3, "cloth", "P", width=3)[0,2], .01)

    def test_grain_follows_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            def pull(rotate):
                scene = pk.Scene(gravity=(0,-75,0))
                x = np.array([(0.,0,0), (.1,0,0), (0,.1,0)])
                sheet = scene.mesh("panel", x, [(0,1,2)])
                path = np.repeat(x[None,:2], 6, axis=0)
                path[1:,1,0] += .005
                scene.cloth(sheet, pins=[0,1], pin_targets=path)
                turned = x[:, [1,0,2]] * [-1,1,1] if rotate else x
                scene.rest_shape(sheet, {1: x, 2: turned})
                take = scene.bake(Path(tmp) / str(rotate), frames=6)
                return np.stack([take.array(k, "cloth", "P") for k in range(6)])
            np.testing.assert_allclose(pull(True), pull(False), atol=1e-6, rtol=0)

    def test_materials(self):
        from physika.physika_fabrics import FABRICS
        self.assertNotIn("bpy", sys.modules)
        profiles = pk.help("cloth")["presets"]
        self.assertEqual({k: v["profile"] for k, v in profiles.items()}, FABRICS)
        for name in ("LICENSE-MIT", "LICENSE-APACHE"):
            self.assertTrue(Path(pk.__file__).with_name(name).is_file())

    def test_preset_mapping(self):
        from physika import deform, physika_fabrics as fabrics
        for name, controls in fabrics.PRESETS.items():
            target = fabrics.FABRICS[name]
            got, profile = fabrics.from_controls(*map(float, np.float32(controls[:4])))
            self.assertEqual(got, name)
            for key, value in target.items():
                self.assertAlmostEqual(profile[key], value)
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        row = dict(name="shirt", profile=fabrics.FABRICS["cotton"], material="cotton")
        values, _ = deform.material(row, x, np.array([[0, 1, 2]]))
        self.assertAlmostEqual(values["drag"], 1.0540925115035866)
        self.assertAlmostEqual(values["grip"], .09)

    def test_guide_compression(self):
        scene = pk.Scene(gravity=(0,0,0))
        hair = scene.hair("pair", [[(0,0,0),(0,0,.0625)]], radius=.0005)
        for i in range(2):
            scene.constraint("strut", (hair,i), target=(0,0,.0625*i), rest=.02, stiffness=.01)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"push", frames=2)
            self.assertGreater(take.array(1,"cloth","P")[0],.001)
            self.assertTrue(np.all(take.array(1,"constraints","load") < .0002))

    def test_guide_guard(self):
        def slide(path, limit):
            scene = pk.Scene()
            hair = scene.hair("guide", [[(.01*i,0,.01) for i in range(9)]], root_pins=1)
            wall = scene.box("wall", (.01,.05,.05), static=True, position=(.10,0,.01))
            scene.collider(wall,lambda t: wall.vertices + (.10-.6*t,0,.01))
            scene.constraint("attach", (hair,8), target=(.08,0,.01), stiffness=.001, break_force=limit)
            take = scene.bake(path, frames=5)
            self.assertFalse(take.constraint_events(4))
            return np.array([take.array(i,"cloth","P") for i in range(5)])
        with tempfile.TemporaryDirectory() as tmp:
            np.testing.assert_allclose(slide(Path(tmp)/"plain",None), slide(Path(tmp)/"limit",100),
                                       atol=1e-6,rtol=0)

    def test_guide_lengths(self):
        scene = pk.Scene(gravity=(0,0,0))
        hair = scene.hair("pair", [[(0,0,0),(.05,0,0)]], root_pins=2)
        # A loose stitch exerts no push. Glue at the same point does.
        scene.constraint("stitch", (hair,1), target=(.05,0,.01), rest=.02, stiffness=10)
        scene.constraint("glue", (hair,1), target=(.05,0,.01), rest=.02, stiffness=10, break_force=.05)
        scene.constraint("strut", (hair,0), target=(0,0,.03), rest=.02, stiffness=10, break_strain=.25)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"links", frames=3, checkpoint_every=1)
            np.testing.assert_allclose(take.array(2,"constraints","load"),[0,.1,.1],atol=1e-6)
            self.assertEqual([(e["id"],e["cause"]) for e in take.constraint_events(2)],
                             [(1,"force"),(2,"strain")])
        scene = pk.Scene(gravity=(0,0,0))
        hair = scene.hair("pair", [[(0,0,0),(.05,0,0)]], radius=.0005)
        for i in range(2):
            scene.constraint("stitch", (hair,i), target=(.05*i,0,.03), rest=.02, stiffness=.01)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"stretch", frames=2)
            z = take.array(1,"cloth","P",width=3)[:,2]
            self.assertTrue(np.all((0 < z) & (z < .01)), z)
            np.testing.assert_allclose(take.array(1,"constraints","load"),(.01-z)*.01,atol=1e-7)

    def test_guide_breaks(self):
        scene = pk.Scene(gravity=(0,0,0))
        hair = scene.hair("pair", [[(0,0,0),(.05,0,0)]], steps=24, radius=.0005)
        scene.constraint("attach", (hair,0), target={1:(0,0,0), 2:(0,0,.024)}, stiffness=.01,
                         break_force=5e-6, release_frame=3)
        scene.constraint("weld", (hair,1), target={1:(.05,0,0), 2:(.05,0,.024)}, stiffness=.01,
                         break_strain=.005, gauge=.1)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"broken", frames=5, checkpoint_every=1)
            for k in (0,1):
                again = pk.resume(take.path,Path(tmp)/str(k),tick=k)
                events = again.constraint_events(4)
                self.assertEqual(events, take.constraint_events(4))
                self.assertEqual([(e["id"],e["cause"],e["substep"],e["steps"]) for e in events],
                                 [(0,"force",1,24),(1,"strain",1,24)])
                np.testing.assert_allclose([e["load"] for e in events],1e-5,rtol=.005)
                np.testing.assert_allclose(again.array(4,"cloth","P"),[0,0,0,.05,0,0],atol=1e-6)

    def test_guide_ramp(self):
        # The same trajectory, once with substeps and once sampled at every step.
        def ramp(tmp, fps, steps):
            scene = pk.Scene(gravity=(0,0,0), fps=fps)
            hair = scene.hair("pair", [[(0,0,0), (.05,0,0)]], steps=steps, radius=.0005)
            for i in range(2):
                scene.constraint("attach", (hair,i), target=lambda t, i=i: (.05*i+min(t*24,1)*.01,0,0),
                                 stiffness=.01)
            end = 2*fps//24
            take = scene.bake(Path(tmp)/str(fps), frames=end+1)
            return np.stack([take.array(k, "cloth", "P") for k in (end//2, end)])
        with tempfile.TemporaryDirectory() as tmp:
            np.testing.assert_allclose(ramp(tmp,24,16), ramp(tmp,384,1), atol=1e-6, rtol=0)

    def test_guide_target(self):
        scene = pk.Scene(gravity=(0,0,0))
        hair = scene.hair("fibre", [[(0,0,0),(0,0,-.05),(0,0,-.1)]], root_pins=0)
        scene.constraint("attach", (hair,0), target={1:(0,0,0), 4:(.015,0,0)},
                         stiffness=1., release_frame=5)
        scene.constraint("attach", (hair,2), target=(0,0,-.1), stiffness=.5)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"grip", frames=7, checkpoint_every=2)
            again = pk.resume(take.path,Path(tmp)/"resume",tick=2)
            pos = take.array(3,"cloth","P",width=3)
            self.assertGreater(pos[0,0],.005)
            np.testing.assert_allclose(take.array(3,"constraints","load"),
                np.linalg.norm(pos[[0,2]]-[(.015,0,0),(0,0,-.1)],axis=1)*[1,.5],atol=1e-7)
            np.testing.assert_allclose(take.array(6,"cloth","P"),again.array(6,"cloth","P"),atol=1e-6)
            event, = again.constraint_events(6)
            self.assertEqual((event["tick"],event["cause"]), (4,"release"))

    def test_collider_anchor(self):
        scene = pk.Scene(fps=24, gravity=(0,0,0))
        x = np.array([(0.,0,0),(.05,0,0),(0,.05,0)])
        sheet = scene.mesh("sheet", x + [0,0,.2], [(0,1,2)])
        scene.cloth(sheet, pins=[0,1,2])
        rail = scene.mesh("rail", x, [(0,1,2)], static=True)
        calls = []

        def path(t):
            calls.append(t)
            return x + [0,0,t*.12]

        scene.collider(rail, path)
        scene.constraint("glue", (sheet,0), rail, anchor=x[0], stiffness=10)
        scene.constraint("strut", (sheet,1), rail, anchor=x[1], stiffness=20)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"rail", frames=3, checkpoint_every=1)
            again = pk.resume(take.path, Path(tmp)/"resume", tick=1)
            for read in (take, again):
                np.testing.assert_allclose(read.array(2,"constraints","load"), [.1,.2], atol=1e-6)
            np.testing.assert_allclose(calls, np.arange(3)/24)

        # A local anchor between vertices rotates with the rail. Once the
        # rail deforms only its individual vertex paths are unambiguous.
        scene.constraint("attach", (sheet,0), rail, anchor=(0,.025,0), stiffness=4)
        turned = x[:, [0,2,1]]
        scene.collider(rail, {1:x, 2:turned})
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"turned", frames=2)
            self.assertAlmostEqual(take.array(1,"constraints","load")[2], .7, places=6)
            scene.collider(rail, {1:x, 2:turned*2})
            with self.assertRaisesRegex(pk.Error, "anchor.*target"):
                scene.bake(Path(tmp)/"stretched", frames=2)

    def test_guide_pin_link(self):
        scene = pk.Scene(gravity=(0,0,0))
        hair = scene.hair("pair", [[(0,0,.2),(.05,0,.2)]], radius=.0005)
        x = np.array([(0.,0,0),(.05,0,0),(0,.05,0)])
        sheet = scene.mesh("rail", x, [(0,1,2)])
        path = x[None] + np.arange(5)[:,None,None]*[0.,0.,.002]
        scene.cloth(sheet,pins=[0,1,2],pin_targets=path)
        scene.constraint("glue", (sheet,0), (hair,0), stiffness=.1)
        scene.constraint("strut", (hair,1), (sheet,1), stiffness=.1)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"pins", frames=5, checkpoint_every=1)
            self.assertEqual([h[:2] for h in take.manifest["constraints"]],[[2,0],[1,3]])
            xyz = take.array(4,"cloth","P",width=3)
            self.assertTrue((xyz[:2,2] > .203).all(), xyz)
            np.testing.assert_allclose(take.array(4,"constraints","load"),
                np.abs(np.linalg.norm(xyz[:2]-xyz[2:4],axis=1)-.2)*.1, atol=1e-8)
            again = pk.resume(take.path,Path(tmp)/"again",tick=2)
            np.testing.assert_allclose(again.array(4,"cloth","P",width=3),xyz,atol=1e-6)

    def test_mixed_targets(self):
        scene = pk.Scene(gravity=(0,0,0))
        hair = scene.hair("pair", [[(0,0,.1),(.05,0,.1)]])
        a = scene.mesh("sheet", [(0,0,0),(.2,0,0),(0,.2,0)], [(0,1,2)])
        scene.cloth(a, pins=[0,1,2])
        scene.constraint("weld", (hair,0), target=(0,0,.11), stiffness=1, release_frame=4)
        scene.constraint("attach", (a,1), target=(.2,0,.1), stiffness=100, break_force=5)
        scene.constraint("attach", (hair,1), target=(.05,0,.11), stiffness=1)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"mixed", frames=6, checkpoint_every=1)
            again = pk.resume(take.path,Path(tmp)/"resume",tick=2)
            self.assertEqual([h[0] for h in take.manifest["constraints"]], [0,3,1])
            self.assertGreater(take.array(2,"cloth","P")[2], .105)
            self.assertEqual(again.constraint_events(5), take.constraint_events(5))
            self.assertEqual([(e["id"],e["cause"]) for e in again.constraint_events(5)],
                             [(1,"force"),(0,"release")])
            np.testing.assert_allclose(again.array(5,"cloth","P"),take.array(5,"cloth","P"),atol=1e-6)

    def test_link_beside_guides(self):
        scene = pk.Scene(gravity=(0,0,0))
        scene.hair("fixed", [[(.1,0,.2), (.15,0,.2)]], root_pins=2)
        a = scene.mesh("floor", [(0,0,0),(.2,0,0),(0,.2,0)], [(0,1,2)])
        scene.cloth(a, pins=[0,1,2])
        scene.constraint("attach", (a,0), target=(0,0,.1), stiffness=100, break_force=5)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"linked", frames=4, checkpoint_every=1)
            again = pk.resume(take.path,Path(tmp)/"resume",tick=1)
            np.testing.assert_allclose(again.array(3,"cloth","P",width=3)[:,2],[.2,.2,0,0,0],atol=1e-7)
            event, = again.constraint_events(3)
            self.assertAlmostEqual(event["load"],10,places=5)
            self.assertEqual(event["cause"], "force")
            self.assertEqual(again.constraint_events(3),take.constraint_events(3))

    def test_inside_support(self):
        scene = pk.Scene()
        skin = scene.mesh("skin", [(-2,-2,-2),(6,-2,-2),(-2,6,-2),(-2,-2,6)],
                          [(1,2,3),(0,3,2),(0,1,3),(0,2,1)])
        scene.cloth(skin, pins=[0,1,2,3])
        sheet = scene.mesh("sheet", [(0,0,0),(1,0,0),(0,1,0)], [(0,1,2)])
        scene.cloth(sheet)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(pk.Error) as error:
            scene.bake(Path(tmp)/"inside", frames=2)
        self.assertEqual(error.exception.code, "cloth.overlap")

    def test_inside_solid_skin(self):
        for inside in (False, True):
            scene = pk.Scene()
            points = .1*np.vstack((np.zeros(3), np.eye(3), [.25,.25,.25]))
            shell = scene.mesh("shell", points, [(1,2,3),(0,3,2),(0,1,3),(0,2,1)])
            scene.volumetric(shell, pins=[0,1,2,3])
            patch = scene.mesh("patch", .01*np.eye(3) + (.01 if inside else .2), [(0,1,2)])
            scene.cloth(patch)
            with tempfile.TemporaryDirectory() as tmp:
                if inside:
                    with self.assertRaisesRegex(pk.Error, "inside pinned shell"):
                        scene.bake(Path(tmp)/"inside", frames=2)
                else:
                    scene.bake(Path(tmp)/"outside", frames=2)

    def test_target_through_sheet(self):
        scene = pk.Scene()
        wall = scene.mesh("wall", [(-1,-1,0),(2,-1,0),(-1,2,0)], [(0,1,2)])
        scene.cloth(wall, pins=[0,1,2])
        scene.constraint("attach", (wall,0), stiffness=2, target={1:(0,0,.1), 2:(0,0,-.1)})
        with tempfile.TemporaryDirectory() as tmp:
            scene.bake(Path(tmp)/"target", frames=2)

    def test_pinned_sweep(self):
        scene = pk.Scene(fps=60)
        wall = scene.mesh("wall", [(-1,-1,0),(2,-1,0),(-1,2,0)], [(0,1,2)])
        scene.cloth(wall, pins=[0,1,2])
        start = np.array([(0,0,.05),(.2,0,.05),(0,.2,.05)])
        panel = scene.mesh("panel", start, [(0,1,2)])
        scene.cloth(panel, pins=[0,1,2], pin_targets=np.stack([start, start-(0,0,.1)]))
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(pk.Error) as error:
            scene.bake(Path(tmp)/"sweep", frames=2)
        self.assertEqual(error.exception.code, "cloth.pin_conflict")

    def test_mixed_guides(self):
        scene = pk.Scene()
        scene.hair("loose", [[(.02, .02, .03), (.04, .02, .03), (.06, .02, .03)]])
        cloth = scene.mesh("floor", [(0,0,0), (.2,0,0), (0,.2,0)], [(0,1,2)])
        path = [cloth.vertices + (0, 0, .004*k) for k in range(5)]
        scene.cloth(cloth, pins=[0,1,2], pin_targets=path)
        scene.hair("fixed", [[(.1,0,.2), (.15,0,.2)]], root_pins=2)
        skin = scene.mesh("jelly", .1*np.vstack((np.zeros(3), np.eye(3))),
                          [(1,2,3), (0,3,2), (0,1,3), (0,2,1)], position=(1,0,0))
        scene.volumetric(skin, steps=2)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "mixed", frames=5, checkpoint_every=2)
            self.assertEqual([s[0] for s in take.surfaces(4)], ["loose", "floor", "fixed", "jelly"])
            xyz = take.array(4, "cloth", "P", width=3)
            self.assertTrue(np.all((xyz[:3, 2] >= .016) & (xyz[:3, 2] < .026)), xyz)
            np.testing.assert_allclose(xyz[3:6], path[-1], atol=1e-7)
            np.testing.assert_allclose(xyz[6:8, 2], .2, atol=1e-7)
            self.assertLess(xyz[8, 2], -.1)
            again = pk.resume(take.path, Path(tmp) / "again", tick=2)
            np.testing.assert_allclose(again.array(4, "cloth", "P", width=3), xyz, rtol=0, atol=1e-6)

    def test_mixed(self):
        scene = pk.Scene()
        tetra = [(0, 0, 0), (.1, 0, 0), (0, .1, 0), (0, 0, .1)]
        faces = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]
        jelly = scene.mesh("jelly", tetra, faces)
        scene.volumetric(jelly, [(0, 1, 2, 3)], pins=[0])
        flag = scene.mesh("flag", tetra[:3], [(0, 1, 2)], position=(1, 0, 0))
        scene.cloth(flag, pins=[1], pin_targets=[[[1.1, 0, k*.001]] for k in range(4)])
        plate = scene.box("plate", static=True, position=(0, 0, -1))
        scene.collider(plate, lambda t: plate.vertices + (0, 0, -1+t))
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "mixed", frames=4, checkpoint_every=2)
            self.assertEqual([s[0] for s in take.surfaces(3)], ["jelly", "flag"])
            self.assertAlmostEqual(take.array(3, "cloth", "P", width=3)[5, 2], .003, places=6)
            again = pk.resume(take.path, Path(tmp) / "again", tick=2)
            for k in range(4):
                np.testing.assert_allclose(again.array(k, "cloth", "P"), take.array(k, "cloth", "P"),
                                           atol=1e-6, rtol=0)

    def test_solid_cell_size(self):
        scene = pk.Scene()
        scene.volumetric(scene.box("Jelly", size=(1, 1, 1)), cell_size=.003)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(pk.Error, r"Jelly — Cell Size 0\.003 m.*at least [0-9.]+ m"):
            scene.bake(Path(tmp)/"jelly", frames=2)

    if sys.platform == "linux":
        def test_solid_runtime(self):
            import multiprocessing

            # A fork would inherit the libraries already loaded by the other tests.
            context = multiprocessing.get_context("spawn")
            for order in (("cloth", "vsim"), ("vsim", "cloth")):
                with self.subTest(order=order):
                    child = context.Process(target=_solid_budget, args=(order,))
                    child.start()
                    child.join()
                    self.assertEqual(child.exitcode, 0)

    def test_solid_spin(self):
        scene = pk.Scene(fps=1000, gravity=(0,0,0))
        box = scene.box("cube", size=(.1,.1,.1), angular_velocity=(0,0,10))
        scene.volumetric(box)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"spin", frames=2)
            x, y = [take.array(i,"cloth","P",width=3).astype(float) for i in (0,1)]
            # In 1 ms the first-order displacement is omega cross x times dt.
            # At .01 rad the sine term differs by 1.7e-5 relative. Allow
            # 1e-4 in total for elastic motion and two float32 samples.
            rate = np.cross(x, y-x)[:,2] * 1000 / (.05**2 + .05**2)
            np.testing.assert_allclose(rate, 10, rtol=1e-4, atol=0)

    def test_solid_grip(self):
        scene = pk.Scene()
        mesh = scene.mesh("body", np.vstack((np.zeros(3), np.eye(3))),
                          [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)])
        row = scene.volumetric(mesh, [(0,1,2,3)], friction=.1, self_friction=.5)
        self.assertEqual(row["self_friction"], .5)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp)/"native", frames=2)
            self.assertEqual(take.manifest["cloth"][0]["self_friction"], .5)
            scene.box("free", position=(3,0,1))
            with self.assertRaisesRegex(pk.Error, "self_friction"):
                scene.bake(Path(tmp)/"coupled", frames=2)

    def test_interior_solid(self):
        faces = [(1,2,3), (0,3,2), (0,1,3), (0,2,1)]
        cells = [(4, *face) for face in faces]
        points = .1*np.vstack((np.zeros(3), np.eye(3), [.25, .25, .25]))
        with tempfile.TemporaryDirectory() as tmp:
            for fixed in (False, True):
                scene = pk.Scene(fps=60)
                jelly = scene.mesh("jelly", points, faces)
                scene.volumetric(jelly, cells, pins=[4] if fixed else [])
                take = scene.bake(Path(tmp) / str(fixed), frames=5, checkpoint_every=2)
                xyz = take.array(4, "cloth", "P", width=3)
                self.assertEqual(xyz.shape, (5, 3))
                if fixed:
                    np.testing.assert_allclose(xyz[4], points[4], atol=1e-7)
                    self.assertLess(abs((xyz-points)[:4, 2].mean()), .01)
                else:
                    np.testing.assert_allclose(xyz[4], xyz[:4].mean(axis=0), atol=1e-5)
                    self.assertLess(xyz[4, 2], .006)
                again = pk.resume(take.path, Path(tmp) / ("again"+str(fixed)), tick=2)
                np.testing.assert_allclose(again.array(4, "cloth", "P", width=3), xyz, rtol=0, atol=1e-6)
            scene = pk.Scene()
            points[4] = [.09, .09, .09]  # Inside the bounding box, outside the tetrahedron.
            scene.volumetric(scene.mesh("outside", points, faces))
            with self.assertRaisesRegex(pk.Error, "outside its solid"):
                scene.bake(Path(tmp) / "bad", frames=2)

    def test_bad_solid(self):
        scene = pk.Scene()
        mesh = scene.mesh("body", np.vstack((np.zeros(3), np.eye(3))),
                          [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)])
        with self.assertRaisesRegex(pk.Error, "tetrahedra"):
            scene.volumetric(mesh, [(0, 2, 1, 3)])

    def test_partial(self):
        from unittest.mock import patch
        from physika import physika_cloth
        scene = pk.Scene()
        flag = scene.mesh("flag", [(0., 0., 0.), (.1, 0., 0.), (0., .1, 0.)], [(0, 1, 2)])
        scene.cloth(flag)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "take"
            with patch.object(physika_cloth.Cloth, "step", side_effect=physika_cloth.Error("stopped")):
                with self.assertRaisesRegex(pk.Error, "stopped") as exc:
                    scene.bake(dest, frames=3, checkpoint_every=1)
            self.assertFalse(dest.exists())
            partial = Path(exc.exception.report["partial"])
            self.assertEqual(list(pk.Take(partial).ticks()), [0])
            again = pk.resume(partial, dest, tick=0)
            self.assertEqual(list(again.ticks()), [0, 1, 2])
            path = partial / "checkpoints" / "inputs.npz"
            with path.open("ab") as f:
                f.write(b"corruption")
            with self.assertRaisesRegex(pk.Error, "Damaged"):
                pk.resume(partial, Path(tmp)/"bad", tick=0)

    def test_hair_air(self):
        # The groom's Air control is linear in the full relative velocity.
        # Backward Euler for a freely translating guide, 24 steps per frame.
        radius, density = 37e-6, 1300.
        rate = 1.2*radius / (density*np.pi*radius**2)
        expected = -9.81/rate * (1 - (1 + rate/(24*24))**-48)
        with tempfile.TemporaryDirectory() as tmp:
            for axis in (0, 2):
                scene = pk.Scene(fps=24)
                scene.hair("free", [[(0,0,0), .1*np.eye(3)[axis]]], radius=radius, density=density,
                           drag=1, root_pins=0, steps=24)
                take = scene.bake(Path(tmp)/str(axis), frames=3)
                np.testing.assert_allclose(take.array(2, "cloth", "v", width=3)[:,2], expected, atol=2e-6)

    def test_guides(self):
        for fixed in (0, 1, 2):
            scene = pk.Scene()
            guide = [(0., 0., 0.), (.05, 0., 0.), (.1, 0., 0.)]
            scene.hair("guide", [guide], root_pins=fixed)
            with tempfile.TemporaryDirectory() as tmp:
                take = scene.bake(Path(tmp) / "hair", frames=3, checkpoint_every=1)
                self.assertIn("cloth_device", take.manifest)
                xyz = take.array(2, "cloth", "P", width=3)
                np.testing.assert_allclose(xyz[:fixed], guide[:fixed] if fixed else xyz[:0], atol=1e-7)
                if fixed == 0:
                    np.testing.assert_allclose(xyz[:, 2], -9.81 * (2/24)**2 / 2, atol=.001)
                if fixed == 1:
                    self.assertLess(xyz[1, 2], -.001)
                again = pk.resume(take.path, Path(tmp) / "again", tick=1)
                np.testing.assert_allclose(again.array(2, "cloth", "P", width=3), xyz, atol=1e-6)

    def test_guide_materials(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = pk.Scene()
            # Distinct lengths force the solver to reorder the guides internally.
            for i, (radius, young, pins) in enumerate(((.0002, 1e6, 2), (.002, 4e9, 2), (.0008, 3e9, 0))):
                x = [(j*.02, i*.1, 0.) for j in range(4+i)]
                scene.hair(str(i), [x], radius=radius, young=young, shear=young*.4, root_pins=pins)
            take = scene.bake(Path(tmp) / "locks", frames=4, checkpoint_every=1)
            xyz = take.array(3, "cloth", "P", width=3)
            np.testing.assert_allclose(xyz[[0,1,4,5], 2], 0., atol=1e-7)
            self.assertLess(xyz[3, 2], xyz[8, 2]-.01)
            # The native integrator advances by the end-of-step velocity.
            steps = 3 * 24
            fall = -9.81 * (1/(24*24))**2 * steps*(steps+1)/2
            np.testing.assert_allclose(xyz[9:, 2], fall, rtol=0, atol=5e-6)
            again = pk.resume(take.path, Path(tmp) / "again", tick=2)
            np.testing.assert_allclose(again.array(3, "cloth", "P", width=3), xyz, rtol=0, atol=1e-6)

    def test_guide_against_wall(self):
        scene = pk.Scene()
        guide = [(0., 0., 0.), (.05, 0., 0.)]
        scene.hair("guide", [guide], root_pins=2)
        wall = scene.box("wall", (.01, .1, .1), static=True, position=(.08, 0, 0))
        scene.collider(wall, lambda t: wall.vertices + (.08-t, 0, 0))
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "wall", frames=3)
            np.testing.assert_allclose(take.array(2, "cloth", "P", width=3), guide, atol=1e-7)

    def test_seam(self):
        scene = pk.Scene(gravity=(0, 0, 0))
        points = [(0, 0, 0), (.1, 0, 0), (0, .1, 0), (.1, 0, 0), (.1, .1, 0), (0, .1, 0)]
        flag = scene.mesh("sewn", points, [(0, 1, 2), (3, 4, 5)])
        scene.cloth(flag, pins=[0], seams=[(1, 3), (2, 5)], pressure=1)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "sewn", frames=3)
            xyz = take.array(2, "cloth", "P", width=3)
            np.testing.assert_allclose(xyz[[1, 2]], xyz[[3, 5]], atol=1.e-7, rtol=0)
            self.assertGreater(xyz[4, 2], 0.)

    def test_opposite_winds(self):
        scene = pk.Scene(gravity=(0, 0, 0))
        for i, wind in enumerate((3, -3)):
            flag = scene.mesh(str(i), [(i, 0, 0), (i+.2, 0, 0), (i, .2, 0)], [(0, 1, 2)])
            scene.cloth(flag, wind=(0, 0, wind))
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "winds", frames=2)
            a, b = take.surfaces(1)
            self.assertGreater(a[1][0, 2], .001)
            self.assertLess(b[1][0, 2], -.001)

    def test_field_load(self):
        from physika import deform, fabric
        x = np.array([[1., 0., 0.], [2., 0., 0.], [1., 1., 0.]])
        setup = dict(rest=x, triangle=np.array([[0, 1, 2]]))
        drive = dict(fields=[fabric.field("FORCE", strength=24)], density=np.array([.5]),
                     seconds=1/24, origin=np.zeros(3))
        # Doubling both sides gives four times the area at the same mass.
        load = deform.acceleration(setup, drive, 1, 2*x, np.zeros_like(x))
        np.testing.assert_allclose(load["pull"][0], [8, 0, 0])

    def test_magnet(self):
        scene = pk.Scene(gravity=(0, 0, 0))
        flag = scene.mesh("flag", [(0, 0, 0), (.2, 0, 0), (0, .2, 0)], [(0, 1, 2)], velocity=(1, 0, 0))
        scene.cloth(flag, air_drag=0, fields=[dict(kind="MAGNET", shape="PLANE", axis=(0, 0, 1), strength=8)])
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "turn", frames=7)
            # v cross B turns clockwise and does no work, even after several frames.
            for k in range(1, 7):
                v = take.array(k, "cloth", "v", width=3)
                np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)
                self.assertLess(v[:,1].max(), -.1)

    def test_velocity(self):
        scene = pk.Scene(gravity=(0, 0, 0))
        flag = scene.mesh("flag", [(0, 0, 0), (.2, 0, 0), (0, .2, 0)], [(0, 1, 2)], velocity=(1, 0, 0))
        scene.cloth(flag, air_drag=0)
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "moving", frames=2)
            for k in range(2):
                np.testing.assert_allclose(take.array(k, "cloth", "P", width=3),
                                           flag.vertices + (k/24, 0, 0), atol=1e-6)

    def test_obsolete(self):
        for key, value in dict(entrainment=.5, damping=1, backface_cull=True).items():
            scene = pk.Scene()
            flag = scene.mesh("flag", [(0, 0, 0), (.2, 0, 0), (0, .2, 0)], [(0, 1, 2)])
            scene.cloth(flag, **{key: value})
            with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(pk.Error, key):
                scene.bake(Path(tmp) / "flag", frames=2)

    def test_si(self):
        scene = pk.Scene()
        flag = scene.mesh("flag", [(0, 0, 1), (.2, 0, 1), (0, .2, 1)], [(0, 1, 2)])
        values = pk.help("cloth")["presets"]["cotton"]["profile"]
        row = scene.cloth(flag, material=dict(values, shear=40.))
        self.assertEqual(row["profile"]["shear"], 40.)

    def test_sheet(self):
        scene = pk.Scene()
        flag = scene.mesh("flag", [(0, 0, 1), (.2, 0, 1), (0, .2, 1)], [(0, 1, 2)])
        scene.cloth(flag, material="jersey", pins=[1, 0])
        with tempfile.TemporaryDirectory() as tmp:
            take = scene.bake(Path(tmp) / "flag.vsim", frames=3)
            print(take.manifest["cloth_device"], take.manifest["engine"]["build"])
            self.assertEqual(take.manifest["cloth"][0]["profile"]["density"], .1255)
            xyz = take.array(2, "cloth", "P", width=3)
            np.testing.assert_array_equal(xyz[:2], flag.vertices[:2].astype("f4"))
            self.assertLess(xyz[2, 2], 1)


if __name__ == "__main__":
    unittest.main()
