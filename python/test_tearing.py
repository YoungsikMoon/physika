# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run with the standalone wheel and a Metal or Vulkan device."""
import sys
from pathlib import Path
import tempfile

import numpy as np
from physika import Scene
from physika.tearing import cloth, soft_body, split

# Applied Lab 24-000941, TwillWool 2001, D5034 warp average, 1 inch jaws.
LOAD = 170 * 4.4482216152605
WIDTH = .0254
FACES = [[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5]]


def seam(root):
    import io
    from physika.tearing import write_cage

    # Unequal adjacent areas. Even the smaller fan has a valid positive
    # mass below 10 g. Its share of both stiffness and damping is 1/3.
    scene = Scene(gravity=(0,0,0))
    points = np.array([(10000 + x, 0, -.1*j) for x in (0, .0123, .0369) for j in range(2)])
    mesh = soft_body(scene, "strip", points, FACES, [(2,3)], stiffness=9, damping=.03,
                     strength=1000, density=1)
    stream = io.StringIO()
    write_cage(stream, mesh, scene.intent()[0], 2, 24)
    springs = np.loadtxt(io.StringIO(stream.getvalue()), skiprows=14)
    lips = springs[np.isin(springs[:,0], [2,6])]
    np.testing.assert_allclose(lips[:,3:6], [[3,3,.01], [6,6,.02]])
    take = scene.bake(root/"seam-precision.vsim", frames=2)
    take.export_tear(root/"seam-precision.npz")
    with np.load(root/"seam-precision.npz") as data:
        assert data["origin"][0] == 10000
        for tick in (0,1):
            world = take.cloth_surface(tick)[0]
            column = take.array(tick, "cloth", "P", width=3)
            assert column.dtype == np.float32
            np.testing.assert_array_equal(column, take.array(tick, "cloth", "P", "<f8", 3).astype("<f4"))
            np.testing.assert_allclose(world, points, rtol=0, atol=1e-7)
            np.testing.assert_allclose(data[f"p{tick}"] + data["origin"], points, rtol=0, atol=1e-7)


def elastic_fold(root):
    # Coincident lips on a folded sheet share a corner before release.
    # Self contact cannot do work or break the seam at rest.
    scene = Scene(gravity=(0,0,0))
    points = [(x,y,-j) for x,y in [(0,0),(1,0),(1.5,.866)] for j in range(2)]
    mesh = cloth(scene, "fold", points, FACES, [(2,3)], strain=.5, gauge=.1, seam_stiffness=1000)
    take = scene.bake(root/"elastic-fold.vsim", frames=2)
    assert not take.constraint_events(1)
    for tick in (0,1):
        np.testing.assert_allclose(take.array(tick, "cloth", "P", width=3), mesh.vertices, atol=1e-6)


def coupon(root, make, output=None):
    scene = Scene(fps=60000 if make is cloth else 24, gravity=(0, 0, 0))
    points = np.array([[1.5*i, j, 0] for i in range(3) for j in range(2)])*WIDTH
    pins = [0, 1, 4, 5]
    targets = points[pins][None].repeat(41, axis=0)
    targets[:, 2:, 0] += np.linspace(0, .018, len(targets))[:, None]
    material = (dict(stiffness=100000, density=300, damping=10) if make is soft_body else
                dict(stretch_scale=20, thickness=.0002))
    make(scene, "coupon", points, FACES, [(2, 3)], strength=LOAD/WIDTH,
         pins=pins, pin_targets=targets, **material)
    if make is cloth:
        static = Scene()
        make(static, "bind", points, FACES, [(2, 3)], strength=LOAD/WIDTH)
        bind = static.bake(root/"bind.vsim", frames=2)
        assert "cloth_device" not in bind.manifest  # hard weld, even before it carries a load
        np.testing.assert_array_equal(bind.cloth_surface(0)[1], FACES)
    take, repeat = [scene.bake(root/f"{make.__name__}{i}.vsim", frames=len(targets)) for i in range(2)]
    assert "cloth_device" not in take.manifest and "cloth_device" not in repeat.manifest
    events = take.constraint_events(40)
    print(make.__name__, events)
    assert len(events) == 2 and all(e["cause"] == "force" for e in events)
    assert LOAD <= 2*events[0]["load"] < 1.03*LOAD
    for t in reversed(range(len(targets))):
        for a, b in zip(take.cloth_surface(t), repeat.cloth_surface(t)):
            assert a.tobytes() == b.tobytes()
        assert take.constraint_events(t) == repeat.constraint_events(t)
    np.testing.assert_array_equal(take.cloth_surface(0)[1], FACES)
    p, f = take.cloth_surface(40)
    assert len(p) == 8 and not set(f[:2].flat).intersection(f[2:].flat)
    assert p[6, 0] - p[2, 0] > .01
    if output is not None:
        take.export_tear(output)


def notched(root, make):
    from physika.tearing import _crack_origin, propagate
    mixed = np.array([[.01, 2**23, 0], [.02, 2**23, 0], [2**20, 2**23+1, 0]])
    np.testing.assert_array_equal(_crack_origin(mixed, None), [0, 2**23, 0])
    np.testing.assert_array_equal(_crack_origin(mixed, np.zeros((1, 1, 3))), [0, 2**23, 0])
    np.testing.assert_array_equal(_crack_origin(mixed, np.full((1, 1, 3), .01)), [0, 0, 0])
    points = np.array([(i*.1, (j-2)*.1, 0) for j in range(5) for i in range(9)])
    faces = []
    for j in range(4):
        for i in range(8):
            a = j*9+i
            faces.extend([[a, a+1, a+9], [a+9, a+1, a+10]])
    pins = [i for i, p in enumerate(points) if abs(p[1]) > .19]
    targets = points[pins][None].repeat(41, axis=0)
    targets[:, :, 1] *= 1+np.minimum(np.arange(41)[:, None]/6, 1)*.1
    material = (dict(cage=dict(stiffness=2000, density=10, damping=1.5)) if make is soft_body
                else dict(thickness=.001))
    paths = [root/f"notch-{make.__name__}{i}.npz" for i in range(2)]
    runs = [propagate(path, points, faces, [18, 19], frames=41, fps=100, modulus=2000,
                      width=.4, toughness=1., rayleigh=5., pins=pins, pin_targets=targets,
                      gravity=(0, 0, 0), **material) for path in paths]
    events = runs[0]
    assert events == runs[1]
    assert [e["edge"] for e in events] == [(i, i+1) for i in range(19, 26)]
    # Pure shear strip, 10% remote strain. W H = 4 J/m, Gamma = 1 J/m.
    # Exclude the start and the far boundary from the steady-speed estimate.
    speed = .4*100/(events[-2]["tick"]-events[1]["tick"])
    assert abs(speed-3.75) < .75, speed
    np.testing.assert_allclose(sum(e["work"] for e in events), .7)
    print(make.__name__, "notched coupon", speed, [e["tick"] for e in events])
    with np.load(paths[0]) as a, np.load(paths[1]) as b:
        for tick in reversed(range(41)):
            f, p = a[f"f{tick}"], a[f"p{tick}"]
            assert f.tobytes() == b[f"f{tick}"].tobytes()
            assert p.tobytes() == b[f"p{tick}"].tobytes()
            assert f.max() < len(p) and len(f) == len(faces)
            assert np.all(p[45:, 1] >= p[18:len(p)-27, 1]-1e-6)
        assert len(a["p40"]) == 54 and np.min(a["p40"][45:, 1]-a["p40"][18:27, 1]) > .01
    if make is cloth:
        # Rounding the rest pose differently from its targets can
        # move a stationary grip by a complete binary32 step.
        fixed = Scene(gravity=(0, 0, 0))
        triangle = points[[0, 1, 9]].copy()
        triangle[:, 2] = 100.00000381
        fixed.cloth(fixed.mesh("Fixed", triangle, [(0, 1, 2)]), pins=[0, 1, 2],
                    pin_targets=np.stack([triangle, triangle]))
        take = fixed.bake(root/"fixed.vsim", frames=2)
        np.testing.assert_array_equal(take.array(0, "cloth", "P"), take.array(1, "cloth", "P"))
        floor = Scene().box("Floor", size=(2, 2, .1), position=(.4, 0, -.06), static=True)
        grounded = root/"grounded.npz"
        hits = propagate(grounded, points, faces, [18, 19], frames=41, fps=100, modulus=2000,
                         width=.4, toughness=1., rayleigh=5., pins=pins, pin_targets=targets,
                         colliders=[floor], **material)
        assert len(hits) == 7
        with np.load(grounded) as data:
            low = min(data[f"p{i}"][:, 2].min() for i in range(hits[0]["tick"], 41))
            assert -.00901 <= low <= -.0089, low
    else:
        # A translated, sheared coupon must kink, then transfer both
        # lips and all the float32 pins onto the next mesh.
        shift = np.array([1e6, -1e6, 1e6])
        distant = root/"distant.npz"
        moved = propagate(distant, points+shift, faces, [18, 19], frames=41, fps=100,
                          modulus=2000, width=.4, toughness=1., rayleigh=5., pins=pins,
                          pin_targets=targets+shift, gravity=(0, 0, 0), **material)
        assert [(e["tick"], e["edge"]) for e in moved] == [(e["tick"], e["edge"]) for e in events]
        with np.load(distant) as far, np.load(paths[0]) as near:
            np.testing.assert_array_equal(far["origin"], shift)
            np.testing.assert_allclose(far["p40"], near["p40"], rtol=0, atol=1e-6)
        points[:, 0] += 100.03
        points[:, 2] = targets[:, :, 2] = 100.00000381
        targets[:, :, 0] += 100.03 + np.minimum(np.arange(41)[:, None]/6, 1)*.04*np.sign(targets[:, :, 1])
        bend = propagate(root/"shear.npz", points, faces, [18, 19], frames=16, fps=100, modulus=2000,
                         width=.4, toughness=1., rayleigh=5., pins=pins, pin_targets=targets[:16],
                         gravity=(0, 0, 0), **material)
        assert bend[0]["edge"] == (19, 11) and len(bend) >= 2
        coarse = root/"coarse.npz"
        try:
            propagate(coarse, points, faces, [18, 19], frames=16, fps=100, modulus=2000,
                      width=.4, toughness=.01, rayleigh=100., pins=pins, pin_targets=targets[:16],
                      gravity=(0, 0, 0), **material)
        except ValueError as error:
            assert "Increase fps" in str(error) and not coarse.exists()
        else:
            raise AssertionError("Two advances in one tick require finer sampling")


def branching(root, make):
    from collections import Counter
    from physika.tearing import propagate
    w, h = 10, 8
    p = np.array([(i*.1, j*.1, 0) for j in range(h+1) for i in range(w+1)])
    f = []
    for j in range(h):
        for i in range(w):
            a = j*(w+1)+i
            f.extend([[a, a+1, a+w+1], [a+w+1, a+1, a+w+2]])
    pins = [i for i, (x, y, z) in enumerate(p)
            if y == 0 or y == .8 or x == 1 or (x == 0 and i not in (22, 66))]
    t = p[pins][None].repeat(41, axis=0)
    t[:, :, :2] *= 1+np.minimum(np.arange(41)[:, None, None]/10, 1)*.2
    opts = (dict(thickness=.001) if make is cloth else
            dict(cage=dict(stiffness=2000, density=10, damping=1.5)))
    paths = [root/f"branch-{make.__name__}{i}.npz" for i in range(2)]
    runs = [propagate(path, p, f, [[22, 23, 24], [66, 67, 68]], frames=41, fps=100,
                      modulus=2000, width=.4, toughness=.01, rayleigh=9, pins=pins,
                      pin_targets=t, gravity=(0, 0, 0), **opts) for path in paths]
    assert runs[0] == runs[1]
    outgoing = Counter(e["edge"][0] for e in runs[0])
    assert outgoing[24] and outgoing[68] and max(outgoing.values()) == 2
    assert any(len({e["edge"][0] for e in runs[0] if e["tick"] == tick}) >= 2
               for tick in range(41))
    cuts = {(22, 23), (23, 24), (66, 67), (67, 68)}
    sides = {}
    for i, tri in enumerate(f):
        for j, k in zip(tri, tri[1:]+tri[:1]):
            sides.setdefault(tuple(sorted((j, k))), []).append(i)
    with np.load(paths[0]) as a, np.load(paths[1]) as b:
        for tick in range(41):
            cuts.update(tuple(sorted(e["edge"])) for e in runs[0] if e["tick"] == tick)
            faces, points = a[f"f{tick}"], a[f"p{tick}"]
            assert np.isfinite(points).all()
            assert len(np.unique(faces)) == len(points)
            assert faces.tobytes() == b[f"f{tick}"].tobytes()
            assert points.tobytes() == b[f"p{tick}"].tobytes()
            for edge, pair in sides.items():
                if len(pair) == 2:
                    shared = set(faces[pair[0]]).intersection(faces[pair[1]])
                    assert (len(shared) < 2) == (edge in cuts)
    print(make.__name__, len(runs[0]), "advances,", sum(n == 2 for n in outgoing.values()), "forks")


def interrupted(root):
    import subprocess
    from unittest.mock import patch
    from physika.tearing import propagate

    original = subprocess.Popen
    started = []

    def spawn(*args, **kwargs):
        child = original(*args, **kwargs)
        started.append(child)
        return child

    def fail(path, samples, origin):
        next(samples)
        next(samples)
        raise OSError("cache full")

    points = [(i*.1, j*.1, 0) for j in range(3) for i in range(3)]
    faces = []
    for a in (0, 1, 3, 4):
        faces.extend([[a, a+1, a+3], [a+3, a+1, a+4]])
    options = dict(frames=41, fps=100, modulus=2000, width=.2, toughness=1, rayleigh=5,
                   cage=dict(stiffness=2000, density=10))
    with patch("subprocess.Popen", spawn), patch("physika.tearing.write_samples", fail):
        try:
            propagate(root/"error.npz", points, faces, [3, 4], **options)
        except OSError as error:
            assert str(error) == "cache full"
            assert started and all(p.poll() is not None for p in started)
        else:
            raise AssertionError("Expected a cache failure")

    try:
        propagate(root/"fan.npz", points+[(.2,.1,.1), (.1,.2,.1)], faces+[[4, 9, 10]],
                  [3, 4], **options)
    except ValueError as error:
        assert "connected fan" in str(error)
    else:
        raise AssertionError("A bow-tie vertex must be refused")


def cotton(root):
    # Triki (2012), Figs. 2.10 and 2.8. Fit on the central slit and
    # compare against independent trouser data over 10 square mm.
    from physika.tearing import propagate
    cell = .025/7
    p = np.array([(i*cell, (j-2)*cell, 0.) for j in range(5) for i in range(9)])
    f = []
    for j in range(4):
        for i in range(8):
            a = j*9+i
            f.extend([[a, a+1, a+9], [a+9, a+1, a+10]])
    pins = [i for i in range(45) if i < 9 or i >= 36]
    t = p[pins][None].repeat(41, axis=0)
    t[:, :, 1] *= 1+np.minimum(np.arange(41)[:, None]/6, 1)*.25
    events = propagate(root/"energy.npz", p, f, [18, 19], frames=41, fps=1400,
                       modulus=1e6, width=cell*4, toughness=68.199*.4, rayleigh=2.5,
                       pins=pins, pin_targets=t, gravity=(0, 0, 0), thickness=.00004)
    assert [e["edge"] for e in events] == [(i, i+1) for i in range(19, 26)]
    work = sum(e["work"] for e in events)
    measured = 67.212*10/1000
    assert abs(work/measured-1) < .02
    print("Cotton surface work (J)", work, "trouser fit", measured)


if __name__ == "__main__":
    try:
        split(np.eye(4, 3), [[0, 1, 2], [1, 0, 3], [0, 2, 3], [2, 1, 3]], [[0, 1]])
    except ValueError as e:
        assert "Extend" in str(e)
    else:
        raise AssertionError("Isolated interior cut cannot open")
    with tempfile.TemporaryDirectory() as tmp:
        elastic_fold(Path(tmp))
        seam(Path(tmp))
        interrupted(Path(tmp))
        cotton(Path(tmp))
        for make in (soft_body, cloth):
            branching(Path(tmp), make)
            notched(Path(tmp), make)
            coupon(Path(tmp), make, sys.argv[1] if make is cloth and len(sys.argv) == 2 else None)
