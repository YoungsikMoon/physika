# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run with the standalone wheel. No Blender process required."""
from pathlib import Path
import tempfile

import numpy as np
import physika as pk


def triangle(scene, fixed=False):
    mesh = scene.mesh("sheet", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
    scene.cloth(mesh, pins=[0, 1, 2] if fixed else [], damping=0, self_distance=0)
    return mesh


def face_contacts(root):
    dry = pk.Material(linear_damping=0, angular_damping=0, friction=0)
    rng = np.random.default_rng(4040)
    face = [(-1., -1., 0.), (1., -1., 0.), (0., 2., 0.)]
    # Only the tip reaches the centre of a single moving mesh leaf.
    for i in range(9):
        x, y = rng.uniform(-.3, .3, 2) if i else (0., 0.)
        sign = (-1)**i
        speed = rng.uniform(12, 24)
        scene = pk.Scene(fps=60, gravity=(0, 0, 0))
        tip = scene.mesh("tip", [(x,y,.08*sign), (x+.2,y,.6*sign), (x,y+.2,.6*sign)],
                         [(0,1,2)], velocity=(0,0,-speed*sign))
        scene.cloth(tip, damping=0, self_distance=0, thickness=.005, friction=0)
        scene.mesh("wall", face, [(0,1,2)], convex=False, mass=1000, material=dry)
        take = scene.bake(root/f"tip-{i}.vsim", frames=2)
        p = take.array(1,"cloth","P",width=3)[0]
        _, (_, xyz, _) = take.surfaces(1)
        normal = np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])
        assert sign*np.dot(p-xyz[0], normal)/np.linalg.norm(normal) >= .0045

    # The sphere misses every edge of the coarse face. Reverse the
    # approach, change the triangulation and vary the impact barycentrics.
    for i in range(18):
        scene = pk.Scene(fps=60, gravity=(0, 0, 0))
        points, faces = face, [(0,1,2)]
        if i % 3 == 1:
            points = face + [(0,-1,0), (.5,.5,0), (-.5,.5,0)]
            faces = [(0,3,5),(1,4,3),(2,5,4),(3,4,5)]
        panel = scene.mesh("panel", points, faces)
        scene.cloth(panel, pins=list(range(len(points))), self_distance=0, thickness=.005)
        sign = (-1)**i
        x, y = rng.uniform(-.25,.25,2) if i >= 2 else (0.,0.)
        scene.sphere("shot", radius=.03, position=(x,y,sign*.12), material=dry,
                     velocity=(0,0,-sign*rng.uniform(15,30)))
        take = scene.bake(root/f"shot-{i}.vsim", frames=2)
        assert .0345 <= sign*take.array(1,"anchors","P")[2] <= .036

    # A barycentric weight of 5e-6 is still a face hit. The nearest
    # edge is five times farther away than the combined contact radius.
    scene = pk.Scene(fps=60, gravity=(0,0,0))
    plate = scene.mesh("large", [(-100,0,0),(100,0,0),(0,200,0)], [(0,1,2)])
    scene.cloth(plate, pins=[0,1,2], self_distance=0, thickness=.0001)
    scene.sphere("small", radius=.0001, position=(0,.001,.001), velocity=(0,0,-.1), material=dry)
    take = scene.bake(root/"near-edge.vsim", frames=2)
    np.testing.assert_allclose(take.array(1,"anchors","P")[2], .0002, atol=.00002)

    # The link root is outside. A touching opposite edge cannot inherit
    # a blanket exemption from a primitive or a one-child compound.
    for compound in (False, True):
        scene = pk.Scene(fps=60, gravity=(0,0,0))
        panel = triangle(scene, True)
        other = pk.Scene() if compound else scene
        sphere = other.sphere("bead", radius=.04, position=(.5,.5,0))
        body = scene.compound("fixture", [sphere]) if compound else sphere
        scene.constraint("strut", (panel,0), body, rest=np.sqrt(.5))
        try:
            scene.bake(root/f"outside-{compound}.vsim", frames=2)
        except pk.Error as exc:
            assert "Separate initial geometry" in str(exc), exc
        else:
            raise AssertionError("Outside root exempted the opposite edge")

    # Centroid hit on a tet boundary. Only the face interior can
    # transfer momentum to these three equal masses in the first step.
    scene = pk.Scene(fps=600, gravity=(0,0,0))
    cage = scene.mesh("tet", [(0,0,0),(.1,0,0),(0,.1,0),(0,0,.1)],
                      [(1,2,3),(0,3,2),(0,1,3),(0,2,1)])
    scene.volumetric(cage, [(0,1,2,3)], thickness=.005, steps=1)
    scene.sphere("shot", radius=.01, mass=.1, position=(1/30,1/30,-.015),
                 velocity=(0,0,1), material=dry)
    take = scene.bake(root/"tet-face.vsim", frames=2)
    speed = take.array(1,"anchors","v")[2]
    v = take.array(1,"cloth","v",width=3)[:,2]
    np.testing.assert_allclose(speed, 4/9, atol=.0001)
    np.testing.assert_allclose(v, [speed]*3+[0], atol=.0001)
    np.testing.assert_allclose(.1*speed + v.sum()/24, .1, atol=1e-6)

    # A pinned strand has its own coefficient. The rough rigid alone
    # cannot slow a frictionless strand's sliding contact.
    for mu in (0., .4):
        scene = pk.Scene(fps=60)
        scene.hair("guide", [[(-1,0,0),(1,0,0)]], radius=.005, root_pins=2, friction=mu)
        scene.sphere("slider", radius=.1, position=(0,0,.105), velocity=(1,0,0),
                     material=pk.Material(linear_damping=0, angular_damping=0, friction=.4))
        take = scene.bake(root/f"strand-{mu}.vsim", frames=2)
        np.testing.assert_allclose(take.array(1,"anchors","v")[0], 1-mu*9.81/60, atol=.0002)

    # With I=2mr²/5 an initially sliding sphere reaches pure rolling
    # at 5/7 of its initial speed. Zero friction leaves the spin at zero.
    for mu in (0., .4):
        for damping in (0., 1e-6):
            scene = pk.Scene(fps=60)
            panel = scene.mesh("floor", face, [(0,1,2)])
            scene.cloth(panel, pins=[0,1,2], self_distance=0, thickness=.005, friction=mu)
            scene.sphere("ball", radius=.1, position=(0,0,.105), velocity=(1,0,0),
                         material=pk.Material(linear_damping=0, angular_damping=damping, friction=.4))
            take = scene.bake(root/f"roll-{mu}-{damping}.vsim", frames=10)
            vx = take.array(9,"anchors","v")[0]
            spin = take.array(9,"anchors","w")[1]
            np.testing.assert_allclose([vx,.1*spin], [5/7,5/7] if mu else [1,0], atol=.001)


def free_contacts(root):
    face_contacts(root)
    # Rigid contact has its own sweep even with cloth self-contact off.
    scene = pk.Scene(fps=60, gravity=(0,0,0))
    patch = scene.mesh("fast", [(0,0,0),(.01,0,0),(0,.01,0)], [(0,1,2)], velocity=(0,0,60))
    scene.cloth(patch, self_distance=0, thickness=.001)
    scene.sphere("shot", radius=.01, position=(0,0,.5))
    try:
        scene.bake(root/"fast-contact.vsim", frames=2)
    except pk.Error as exc:
        assert exc.code == "deformable.steps" and "requires 667 substeps" in str(exc), exc
        assert "Reduce stiffness" in exc.report["fix"]
        assert "Frame 2" in str(exc) and exc.report["frames"] == 1
        partial = pk.Take(exc.report["partial"])
        assert list(partial.ticks()) == [0] and not partial.inspect()["complete"]
    else:
        raise AssertionError("Rigid sweep exceeded the contact budget")
    # A panel dimple passes through a pinned sheet. Both the authored
    # and repaired centers clear the small box, but the repair crosses it.
    points, panels = [], []
    for layer in range(2):
        for j in range(9):
            for i in range(9):
                x, y = (i-4)*.1, (j-4)*.1
                z = 0 if layer else .04-.1*np.exp(-(x*x+y*y)/.025)
                k = len(points)
                points.append((x, y, z))
                if i and j:
                    panels.extend([(k-10,k-9,k), (k-10,k,k-1)])
    for blocked in (False, True):
        scene = pk.Scene()
        mesh = scene.mesh("drape", points, panels)
        scene.cloth(mesh, pins=[*range(9), *range(81,162)], self_distance=.008, thickness=.003)
        scene.box("load", size=(.012,)*3, position=(0, 0, -.03 if blocked else -.2))
        try:
            take = scene.bake(root/f"repair-{blocked}.vsim", frames=2)
        except pk.Error as exc:
            assert blocked and "garment repair clearance" in str(exc) and exc.report["fix"], exc
        else:
            assert not blocked and take.array(0,"cloth","P",width=3)[40,2] > 0
            assert "Frame 1" in take.warnings[0] and take.inspect()["warnings"] == take.warnings

    dry = pk.Material(linear_damping=0, angular_damping=0, friction=0)
    corners = np.array([(x, y, 0.) for x in (-.1, .1) for y in (-.1, .1)])
    faces = [(0, 1, 2), (1, 3, 2)]
    # Two triangles at 180 g/m². The diagonal endpoints carry twice the mass.
    mass = .0012*np.array([1, 2, 2, 1])
    for kg in (.09, .00001, 1000.):
        scene = pk.Scene(fps=60, gravity=(0, 0, 0))
        mesh = scene.mesh("sheet", corners + (0, 0, .111), faces, velocity=(0, 0, -1))
        scene.cloth(mesh, damping=0, self_distance=0, thickness=.005, friction=0)
        scene.box("load", size=(.4, .4, .2), mass=kg, material=dry)
        take, repeat = [scene.bake(root/f"impact-{kg}-{run}.vsim", frames=5) for run in range(2)]
        for tick in range(5):
            for table, fields in (("cloth", ("P", "v")), ("anchors", ("P", "orient", "v", "w"))):
                for field in fields:
                    assert take.column(tick, table, field) == repeat.column(tick, table, field)
            velocity = take.array(tick, "cloth", "v", width=3)
            body = take.array(tick, "anchors", "v").astype(float)
            np.testing.assert_allclose(mass @ velocity + kg*body, [0, 0, -mass.sum()], atol=2e-7)
            if tick:
                np.testing.assert_allclose(body[2], -mass.sum()/(kg+mass.sum()), atol=2e-4)
                assert min(take.array(tick, "cloth", "P", width=3)[:, 2]) > take.array(tick, "anchors", "P")[2]+.1

    # Piecewise-linear target samples give a velocity jump of a/fps
    # at each boundary. Static friction can supply at most mu*g/fps.
    mu = .4
    for ratio in (.98, 1.02, 2.):
        scene = pk.Scene(fps=60)
        mesh = scene.mesh("runner", corners, faces)
        acceleration = ratio*mu*9.81
        targets = corners[None] + np.outer(.5*acceleration*(np.arange(7)/60)**2, [1, 0, 0])[:, None]
        scene.cloth(mesh, pins=list(range(4)), pin_targets=targets, damping=0,
                    self_distance=0, thickness=.005, friction=mu)
        scene.box("load", size=(.5, .5, .1), position=(0, 0, .055), mass=.1,
                  material=pk.Material(friction=mu, linear_damping=0, angular_damping=0))
        take = scene.bake(root/f"pull-{ratio}.vsim", frames=7)
        v = [take.array(k, "anchors", "v")[0] for k in range(1, 7)]
        np.testing.assert_allclose(60*np.diff(v), min(acceleration, mu*9.81), atol=.005)

    # A passing runner must not kick up the rounded rim of a dish.
    scene = pk.Scene(fps=30)
    points = np.array([(.08*i, .08*j, 0.) for i in range(-5, 6) for j in range(-3, 4)])
    tris = [face for a in range(70) if a % 7 != 6 for face in ((a,a+7,a+8),(a,a+8,a+1))]
    panel = scene.mesh("runner", points, tris)
    path = points[None]+np.outer([0,0,.3125,.9375,1.25],[1,0,0])[:,None]
    scene.cloth(panel, pins=list(range(len(points))), pin_targets=path,
                friction=.45, thickness=.006, self_distance=0)
    scene.cylinder("plate", radius=.14, height=.048, position=(.14,-.06,.03), mass=.15,
                   material=pk.Material(friction=.45, linear_damping=0, angular_damping=0))
    take = scene.bake(root/"dish.vsim", frames=5)
    for k in range(1,5):
        x, y, z = take.array(k, "anchors", "P")
        assert x < .18 and z < .031, (x, y, z)

    # At the first projection three of four equal tet masses take
    # a centred impulse. The fourth responds on the next elastic step.
    scene = pk.Scene(fps=600, gravity=(0, 0, 0))
    jelly = scene.mesh("jelly", [(0, 0, 0), (.1, 0, 0), (0, .1, 0), (0, 0, .1)],
                       [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)])
    scene.volumetric(jelly, [(0, 1, 2, 3)], thickness=.005, steps=1)
    scene.box("block", size=(.3, .3, .1), position=(1/30, 1/30, -.055), mass=.1,
              velocity=(0, 0, 1), material=dry)
    take = scene.bake(root/"tet-impact.vsim", frames=2)
    speed = .1/(.1 + .75*1000*.1**3/6)
    np.testing.assert_allclose(take.array(1, "anchors", "v")[2], speed, atol=1e-4)
    np.testing.assert_allclose(take.array(1, "cloth", "v", width=3)[:, 2], [speed]*3+[0], atol=1e-4)

    # Both guide endpoints miss every shape. Only the edge interior can stop it.
    template = pk.Scene()
    cube = template.box("cube", size=(.2, .2, .2))
    for kind in ("box", "sphere", "capsule", "cylinder", "mesh", "hull", "compound"):
        scene = pk.Scene(fps=60, gravity=(0, 0, 0))
        scene.hair("thread", [[(-.5, 0, 0), (.5, 0, 0)]], root_pins=2, radius=.005, steps=8)
        kw = dict(position=(0, 0, -.111), velocity=(0, 0, 1), material=dry)
        if kind == "box":
            scene.box(kind, size=(.2, .2, .2), **kw)
        elif kind == "sphere":
            scene.sphere(kind, radius=.1, **kw)
        elif kind in ("mesh", "hull"):
            scene.mesh(kind, cube.vertices, cube.faces, convex=kind == "hull", **kw)
        elif kind == "compound":
            scene.compound(kind, [cube, template.sphere("tail", radius=.02, position=(.2, 0, 0))], **kw)
        else:
            getattr(scene, kind)(kind, radius=.08, height=.2, **kw)
        take = scene.bake(root/f"thread-{kind}.vsim", frames=4)
        assert take.array(3, "anchors", "P")[2] < -.1, kind
        assert abs(take.array(3, "anchors", "v")[2]) < .3, kind

    # A whole turn has the same endpoint quaternion up to sign. The
    # intervening arc hits the guide and must transfer angular momentum.
    scene = pk.Scene(fps=30, gravity=(0, 0, 0))
    scene.hair("thread", [[(0, .3, -.5), (0, .3, .5)]], radius=.005, steps=1, root_pins=2)
    scene.box("beam", size=(1, .05, .08), angular_velocity=(0, 0, 2*np.pi*30), material=dry)
    take = scene.bake(root/"turn.vsim", frames=2)
    assert take.array(1, "anchors", "P")[0] > .1
    assert abs(take.array(1, "anchors", "w")[2]) < 150

    # An offset open mesh sweeps about its authored origin. Its AABB
    # diagonal alone would miss the guide halfway around the arc.
    scene = pk.Scene(fps=30, gravity=(0, 0, 0))
    scene.hair("guide", [[(1, 0, -.4), (1, 0, .4)]], radius=.005, steps=1, root_pins=2)
    scene.mesh("blade", [(.95, 0, -.05), (1.05, 0, -.05), (1, 0, .05)], [(0, 1, 2)],
               convex=False, orient=(0, 0, -np.sin(.2), np.cos(.2)), angular_velocity=(0, 0, 24),
               material=dry, margin=.005)
    # A fast spinner outside the swept bounds must not exhaust retries.
    scene.box("distant", position=(-5, 0, 0), size=(1, .05, .08), angular_velocity=(0, 0, 30000), material=dry)
    take = scene.bake(root/"offset-arc.vsim", frames=2)
    assert take.array(1, "anchors", "P", width=3)[0, 1] < -.05

    # A strand bound inside a much larger rotating body can stay there.
    # Its radius alone must not force the walk to subdivide indefinitely.
    scene = pk.Scene(fps=30, gravity=(0, 0, 0))
    strand = scene.hair("axial", [[(0, 0, 0), (0, 0, 2)]], radius=1e-7, steps=1, root_pins=1)
    spinner = scene.box("spinner", size=(2, 2, 2), angular_velocity=(0, 0, 60), material=dry)
    scene.constraint("attach", (strand, 0), spinner)
    take = scene.bake(root/"bound.vsim", frames=2)
    np.testing.assert_allclose(take.array(1, "anchors", "w"), [0, 0, 60], atol=1e-4)

    # One child contains the bound endpoint. A second child approaches
    # the segment interior, so its off-centre hit must spin the body.
    scene = pk.Scene(fps=60, gravity=(0, 0, 0))
    guide = scene.hair("guide", [[(0, 0, 0), (.7, 0, 0)]], radius=.004, steps=4, root_pins=2)
    parts = [template.sphere("hub", radius=.08),
             template.sphere("tip", radius=.025, position=(.35, 0, -.05))]
    arm = scene.compound("arm", parts, velocity=(0, 0, 1), material=dry)
    scene.constraint("attach", (guide, 0), arm, release_frame=1)
    take = scene.bake(root/"bound-compound.vsim", frames=5)
    assert take.array(4, "anchors", "w")[1] > 2
    assert list(take.surfaces(4))[1][1][-1, 2] < 0

    # Starting inside the second child is invalid even with the hub bound.
    scene = pk.Scene(fps=60, gravity=(0, 0, 0))
    guide = scene.hair("guide", [[(0, 0, 0), (.7, 0, 0)]], radius=.004, steps=4, root_pins=2)
    parts[1] = template.sphere("overlap", radius=.025, position=(.35, 0, 0))
    arm = scene.compound("arm", parts, material=dry)
    scene.constraint("attach", (guide, 0), arm)
    try:
        scene.bake(root/"overlap.vsim", frames=2)
    except pk.Error as exc:
        assert "Separate initial geometry" in str(exc)
    else:
        raise AssertionError("A hub attachment cannot exclude other compound children")

    # All three edges of a bound face can intersect its own hub.
    scene = pk.Scene(fps=60, gravity=(0, 0, 0))
    panel = scene.mesh("panel", [(0, 0, 0), (.05, -.3, 0), (.05, .3, 0)], [(0, 1, 2)])
    scene.cloth(panel, pins=[0], self_distance=0)
    arm = scene.compound("arm", [template.sphere("pivot", radius=.15),
                                 template.sphere("end", radius=.05, position=(1, 0, 0))])
    scene.constraint("attach", (panel, 0), arm)
    take = scene.bake(root/"bound-face.vsim", frames=2)
    np.testing.assert_allclose(take.array(1, "anchors", "v"), 0, atol=1e-5)

    # The released body travels twenty times its thickness in one
    # nominal step. Its old attachment cannot mask the swept crossing.
    scene = pk.Scene(fps=30, gravity=(0, 0, 0))
    thread = scene.hair("thread", [[(-.5, 0, 0), (.5, 0, 0)]], radius=.002, steps=1, root_pins=2)
    beam = scene.box("beam", size=(.2, .2, .02), position=(0, 0, -.13), velocity=(0, 0, 12), material=dry)
    scene.constraint("attach", (thread, 0), beam, release_frame=1)
    take = scene.bake(root/"released.vsim", frames=4)
    np.testing.assert_allclose(take.array(3, "anchors", "P")[2], -.012, atol=.0001)


def slider_contact(root):
    gaps = []
    for disabled in True, False:
        scene = pk.Scene(fps=30, gravity=(0, 0, 0))
        triangle(scene, fixed=True)
        a = scene.box("A", position=(0, 0, 3), velocity=(1, 0, 0))
        b = scene.box("B", position=(1.1, 0, 3), velocity=(-1, 0, 0))
        scene.joint("slide", a, b, kind="SLIDER", disable_collisions=disabled)
        take = scene.bake(root / f"slide-{disabled}.vsim", frames=6)
        x = take.array(5, "anchors", "P", width=3)[:, 0]
        gaps.append(x[1] - x[0])
    assert gaps[0] < .85 and gaps[1] > .98, gaps


def mixed_vat(root):
    scene = pk.Scene(gravity=(0, 0, 0))
    triangle(scene)
    scene.box("weight", position=(0, 0, 3))
    take = scene.bake(root / "mixed-vat.vsim", frames=3)
    assert take.manifest["anchors"]
    try:
        take.export(root / "mixed.vat")
    except pk.Error as error:
        assert "Alembic" in str(error) and "USD" in str(error)
    else:
        raise AssertionError("VAT dropped the rigid body")


def rigid_feedback(root):
    # The triangle weighs 90 g with 30 g at the attached corner.
    # The box weighs 90 g. The initial impulse at its centre gives
    # both endpoints 1/4 m/s. At the edge Iyy = 0.0006 kg m².
    for arm, limit in ((0., None), (.1, None), (.1, 1.)):
        scene = pk.Scene(fps=60, gravity=(0, 0, 0))
        cloth = scene.mesh("pull", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)],
                           velocity=(0, 0, 1))
        scene.cloth(cloth, damping=0, self_distance=0)
        material = pk.Material(linear_damping=0, angular_damping=0)
        weight = (scene.box("weight", size=(.2, .2, .2), mass=.09, position=(-arm, 0, 0), material=material)
                  if arm else scene.sphere("weight", radius=.1, mass=.09, material=material))
        scene.constraint("attach", (cloth, 0), weight, anchor=(arm, 0, 0), break_force=limit)
        name = f"pull-{arm}-{limit}"
        take = scene.bake(root/(name+".vsim"), frames=5)
        repeat = scene.bake(root/(name+"-again.vsim"), frames=5)
        for tick in range(5):
            for col in ("P", "v", "w", "orient"):
                assert take.column(tick, "anchors", col) == repeat.column(tick, "anchors", col)
            v = take.array(tick, "cloth", "v", width=3)
            u = take.array(tick, "anchors", "v", width=3)[0]
            np.testing.assert_allclose(.03*v.sum(axis=0)+.09*u, [0, 0, .09], atol=1e-6)
        (_, _, _), (body, vertices, _) = take.surfaces(1)
        assert body == "weight"
        np.testing.assert_allclose(vertices.mean(axis=0), take.array(1, "anchors", "P"), atol=1e-7)
        spin = take.array(1, "anchors", "w")
        speed = take.array(1, "anchors", "v")
        if limit:
            event, = take.constraint_events(4)
            assert event["substep"] == 1 and event["cause"] == "force"
            expected = 60*event["steps"]/(1/.03+1/.09+arm**2/.0006)
            assert abs(event["load"]-expected) < .001
            assert not u.any() and not spin.any()
        elif arm:
            assert abs(speed[2] - 2/11) < .001 and abs(spin[1] + 30/11) < .01
        else:
            assert abs(speed[2] - .25) < .001 and not spin.any()


    # The endpoints meet exactly after the first undamped prediction.
    # Preserve the previous separation axis as both move downwards.
    for offset, drag, spin_drag in ((0, 0, 0), (0, .999, 0), (1000, 0, 0), (0, 1, 0), (10, .999, 1),
                                    (4, 0, 0)):
        scene = pk.Scene(fps=60, gravity=(0, 0, 0))
        cloth = scene.mesh("fall", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)],
                           velocity=(0, 0, -.703125))
        scene.cloth(cloth, damping=0, self_distance=0)
        body = scene.box("weight", size=(.2, .2, .2), mass=.09, position=(-offset, -offset, 1/1024),
                         velocity=(0, 0, -1.40625), material=pk.Material(linear_damping=drag, angular_damping=spin_drag))
        try:
            scene.constraint("strut", (cloth, 0), body, anchor=(offset, offset, 0), rest=1/1024,
                             break_force=.001 if drag or offset else None)
            take = scene.bake(root/f"fall-{offset}-{drag}.vsim", frames=2)
        except pk.Error as exc:
            assert (offset == 1000 or drag == 1) and exc.report["fix"]
            continue
        assert offset != 1000 and drag < 1
        if drag or offset:
            event, = take.constraint_events(1)
            rate = 60*event["steps"]
            keep = (1-drag)**(1/rate)
            spin = 2*offset**2*(1-spin_drag)/.0006
            expected = .703125*(2*keep-1)*rate/(1/.03+keep/.09+spin)
            assert abs(event["load"]-expected) < .001
        else:
            assert abs(take.array(1, "anchors", "v")[2] + 1.23046875) < .001


def surfaces_and_joints(root):
    templates = pk.Scene()
    box = templates.box("off centre", size=(.5,.5,.5), position=(.3,0,0), margin=.04)
    tail = templates.sphere("tail", radius=.1, position=(-.25,0,0))
    points = box.vertices + box.position
    # First hit on +X, including the shell. An AABB or origin-based radius
    # gives the wrong answer on the end cap and the recessed compound.
    for kind, x, z in (("box",.29,0), ("sphere",.29,0), ("capsule",.21,.45),
                       ("cylinder",.29,.2), ("hull",.59,0), ("mesh",.59,0),
                       ("compound",.59,0)):
        scene = pk.Scene(fps=60, gravity=(0,0,0))
        mesh = triangle(scene, True)
        kw = dict(position=(-x,0,-z), margin=.04)
        if kind == "compound":
            body = scene.compound(kind, [box,tail], position=(-x,0,-z))
        elif kind in ("mesh","hull"):
            body = scene.mesh(kind, points, box.faces, convex=kind=="hull", **kw)
        elif kind == "box":
            body = scene.box(kind, size=(.5,.5,.5), **kw)
        elif kind == "sphere":
            body = scene.sphere(kind, radius=.25, **kw)
        else:
            body = getattr(scene, kind)(kind, radius=.25, height=1, **kw)
        scene.constraint("attach", (mesh,0), body, surface=((1,0,z),(0,0,z)), stiffness=100)
        take = scene.bake(root/(kind+".vsim"), frames=3)
        load = take.array(1,"constraints","load")[0]
        print(kind, load)
        assert load < .02, (kind,load)
        _, (_, vertices, faces) = take.surfaces(1)
        assert len(vertices) == len(body.vertices) and np.array_equal(faces,body.faces)

    # A ray through the empty part of a compound's bounds must miss.
    for release in (None, 1):
        scene = pk.Scene()
        cloth = triangle(scene)
        body = scene.compound("gap", [box,tail])
        scene.constraint("attach", (cloth,0), body, surface=((-0.05,1,0),(-0.05,-1,0)),
                         release_frame=release)
        try:
            scene.bake(root/f"miss-{release}.vsim", frames=2)
        except pk.Error as exc:
            assert "surface" in str(exc) and exc.report["fix"]
        else:
            raise AssertionError("Attached in the gap between compound leaves")

    # A much heavier free partner reduces mobility uniformly, without
    # blocking any axis. The load must reflect both masses.
    scene = pk.Scene(fps=60, gravity=(0,0,0))
    light = scene.box("light", mass=1, velocity=(0,0,1))
    heavy = scene.box("heavy", mass=1000, velocity=(0,0,1))
    scene.joint("coupler", light, heavy)
    scene.constraint("attach", (triangle(scene, True),0), light, break_force=.1)
    take = scene.bake(root/"heavy.vsim", frames=2)
    event, = take.constraint_events(1)
    np.testing.assert_allclose(event["load"], 1001*60*event["steps"], rtol=.001)


def supported_joints(root):
    # Static supports also participate in cloth contact, which needs a device.
    # A pivot blocks vertical travel. The first impulse stops the whole
    # 30 g corner regardless of the door mass, including at a hinge.
    for kind in ("FIXED", "HINGE"):
        scene = pk.Scene(fps=60, gravity=(0,0,0))
        post = scene.box("post", static=True, position=(-2,0,0))
        door = scene.box("door", position=(-.5,0,0), mass=.01)
        scene.joint("pivot", post, door, kind=kind, position=(-1,0,0))
        panel = scene.mesh("pull", [(0,0,0),(1,0,0),(0,1,0)], [(0,1,2)], velocity=(0,0,1))
        scene.cloth(panel, damping=0, self_distance=0)
        scene.constraint("attach", (panel,0), door, anchor=(.5,0,0), break_force=.1)
        take = scene.bake(root/(kind+"-blocked.vsim"), frames=2)
        event, = take.constraint_events(1)
        assert event["substep"] == 1
        np.testing.assert_allclose(event["load"], .03*60*event["steps"], rtol=.001)

    # A hard scalar link only needs mobility along its line of action.
    scene = pk.Scene(fps=60, gravity=(0,0,0))
    post = scene.box("post", static=True, position=(-3,0,0))
    door = scene.box("door", size=(1,.1,1), position=(-.5,1,0),
                     material=pk.Material(linear_damping=0, angular_damping=0))
    scene.joint("pivot", post, door, kind="HINGE", position=(-1,1,0))
    # Keep the opposite edge clear of the door at y=1.
    panel = scene.mesh("sheet", [(0,0,0),(1,0,0),(0,-1,0)], [(0,1,2)])
    scene.cloth(panel, pins=[0,1,2], damping=0, self_distance=0)
    scene.constraint("strut", (panel,0), door, anchor=(.5,0,0),
                     rest=.999, break_force=.1)
    take = scene.bake(root/"tangent.vsim", frames=2)
    event, = take.constraint_events(1)
    inertia = (1+.1**2)/12+.5**2
    np.testing.assert_allclose(event["load"], inertia*.001*(60*event["steps"])**2, rtol=.001)

    # The two blocked directions see only compliance. Along the third
    # direction, the lever can move despite a very stiff attachment.
    scene = pk.Scene(fps=60, gravity=(0,0,0))
    post = scene.box("post", static=True, position=(-3,0,0))
    door = scene.box("door", size=(1,.1,1), position=(-.5,.001,0),
                     material=pk.Material(linear_damping=0, angular_damping=0))
    scene.joint("pivot", post, door, kind="HINGE", position=(-1,.001,0))
    scene.constraint("attach", (triangle(scene, True),0), door, anchor=(.5,0,0),
                     stiffness=5e11, break_force=.1)
    take = scene.bake(root/"stiff.vsim", frames=2)
    event, = take.constraint_events(1)
    np.testing.assert_allclose(event["load"], inertia*.001*(60*event["steps"])**2, rtol=.001)

    for kind in ("HINGE", "FIXED", "SLIDER", "POINT", "PISTON"):
        scene = pk.Scene(fps=60, gravity=(0,0,0))
        frame = scene.box("frame", size=(.1,.1,1), position=(-.06,0,0), static=True)
        door = scene.box("door", size=(1,.1,1), position=(.5,0,0))
        scene.joint("pivot", frame, door, kind=kind, position=(0,0,0))
        cape = scene.mesh("cape", [(1,0,0),(2,0,0),(1,0,-1)], [(0,1,2)], velocity=(0,2,0))
        scene.cloth(cape, damping=0, self_distance=0)
        scene.constraint("attach", (cape,0), door, surface=((1,0,0),(0,0,0)))
        take = scene.bake(root/(kind+".vsim"), frames=12)
        repeat = scene.bake(root/(kind+"2.vsim"), frames=12)
        for tick in range(12):
            for col in ("P","orient","v","w"):
                assert take.column(tick,"anchors",col) == repeat.column(tick,"anchors",col)
            assert take.column(tick,"cloth","P") == repeat.column(tick,"cloth","P")
            _, (_, v, _), _ = take.surfaces(tick)
            if kind in ("HINGE","POINT","FIXED"):
                np.testing.assert_allclose(v[[0,3,4,7]].mean(0),0,atol=1e-4)
        print(kind,v[[1,2,5,6]].mean(0))
        if kind=="HINGE":
            assert v[[1,2,5,6],1].mean() > .01
        if kind=="FIXED":
            np.testing.assert_allclose(v,door.vertices+door.position,atol=1e-4)


def mixed(root):
    def guide(scene):
        scene.hair("far", [[(10,0,0),(10,0,.1),(10,0,.2)]])

    def shell(scene):
        body = scene.mesh("closed", [(-2,-2,-2),(6,-2,-2),(-2,6,-2),(-2,-2,6)],
                          [(1,2,3),(0,3,2),(0,1,3),(0,2,1)])
        scene.cloth(body, pins=[0,1,2,3])

    def wall(scene):
        body = scene.mesh("wall", [(-1,-1,0),(2,-1,0),(-1,2,0)], [(0,1,2)])
        scene.cloth(body, pins=[0,1,2])

    # The free corner swings about the diagonal. At tick 34, refining from
    # 128 to 256 steps/frame changes its height by 0.15 micrometres.
    # The card's 16/32/64-step phase errors are 3.13/1.63/0.84 mm.
    # Bound that integration error and separately check modifier parity.
    for first in (False, True):
        heights = []
        for plastic in (False, True):
            scene = pk.Scene(fps=60)
            if first:
                guide(scene)
            panel = scene.mesh("fold", [(0,0,0),(.2,0,0),(0,.2,0),(.2,.2,0)], [(0,1,2),(2,1,3)])
            scene.cloth(panel, pins=[0,1,2], **({"crease_yield":1e-7} if plastic else {}))
            if not first:
                guide(scene)
            take = scene.bake(root/f"crease-{first}-{plastic}.vsim",frames=35)
            if not plastic:
                surface, _ = take.manifest["cloth_device"]
            heights.append(take.array(34,"cloth","P",width=3)[6 if first else 3,2])
        np.testing.assert_allclose(heights[0], -.11059908, atol=.0035, rtol=0)
        # The remote guide cannot move the sheet. Blender stores the rest
        # points and gravity as floats, costing less than a micrometre here.
        expected = -.11054192 if surface == "cpu" else -.11372663
        np.testing.assert_allclose(heights[0], expected, atol=1e-6, rtol=0)
        assert heights[1] < -.0001, heights

        # A fully prescribed shell remains a collider in either order.
        scene = pk.Scene(fps=60)
        if first:
            shell(scene)
        triangle(scene)
        if not first:
            shell(scene)
        guide(scene)
        try:
            scene.bake(root/f"inside-{first}.vsim",frames=3)
        except pk.Error as exc:
            assert exc.code == "cloth.overlap" and "outside" in exc.report["fix"], exc
        else:
            raise AssertionError("Mixed scene lost closed-shell containment")
        # Both endpoints clear the wall. Only the pin sweep sees contact.
        scene = pk.Scene(fps=60)
        if first:
            wall(scene)
        start = np.array([(0,0,.05),(.2,0,.05),(0,.2,.05)])
        panel = scene.mesh("moving", start, [(0,1,2)])
        scene.cloth(panel, pins=[0,1,2], pin_targets=np.stack([start, start-(0,0,.1)]))
        if not first:
            wall(scene)
        guide(scene)
        try:
            scene.bake(root/f"sweep-{first}.vsim", frames=2)
        except pk.Error as exc:
            assert exc.code == "cloth.pin_conflict" and "release" in exc.report["fix"], exc
        else:
            raise AssertionError("Prescribed panel passed through a pinned wall")


    scene = pk.Scene(fps=60)
    hair = scene.hair("guide", [[(0, 0, 1), (0, 0, 1.1), (0, 0, 1.2)]])
    body = scene.mesh("scalp", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
                      [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)])
    scene.volumetric(body, [(0, 1, 2, 3)], pins=[1, 2])
    cape = scene.mesh("cape", [(0, 0, 0), (-.5, 0, 0), (-.5, -.5, 0)], [(0, 1, 2)])
    scene.cloth(cape)
    scene.constraint("glue", (hair, 0), (body, 3))
    scene.constraint("weld", (cape, 0), (body, 0))
    scene.constraint("attach", (hair, 2), target=(0, 0, 1.2), break_force=.00001)
    take = scene.bake(root/"guide-cape.vsim", frames=6)
    repeat = scene.bake(root/"guide-cape-repeat.vsim", frames=6)
    for tick in range(6):
        for table, col in (("cloth", "P"), ("cloth", "v"), ("constraints", "load")):
            assert take.column(tick, table, col) == repeat.column(tick, table, col)
        points = take.array(tick, "cloth", "P", width=3)
        np.testing.assert_allclose(points[[0, 7]], points[[6, 3]], atol=1e-6)
    assert points[0, 2] < .99 and points[7, 2] < -.01
    assert [e["id"] for e in take.constraint_events(5)] == [2]
    assert take.constraint_events(5) == repeat.constraint_events(5)


def reactions(root):
    # A two-key guide gives explicit control of the deformable clock.
    for fps, steps in ((24, 1), (24, 24), (60, 1)):
        scene = pk.Scene(fps=fps)
        guide = scene.hair("guide", [[(0,0,0), (.2,0,0)]], radius=.0005, steps=steps)
        scene.constraint("strut", (guide,0), target=(0,0,.1), rest=.1, break_strain=.05)
        take = scene.bake(root/f"strain-{fps}-{steps}.vsim", frames=2)
        assert not take.constraint_events(1)
        assert take.array(1, "constraints", "strain")[0] == 0
        assert take.array(1, "constraints", "load")[0] > 0

    # Each endpoint carries half of the rod mass. The first implicit
    # step has an exact scalar solution for parallel springs.
    mass = .1 * 1300 * np.pi * .0005**2
    weight = mass*9.81

    def pair(k, fps, frames):
        scene = pk.Scene(fps=fps)
        guide = scene.hair("pair", [[(0,0,0), (.2,0,0)]], radius=.0005, steps=1)
        for limit in (.6, .7):
            scene.constraint("attach", (guide,0), target=(0,0,0), stiffness=k, break_force=limit*weight)
        take = scene.bake(root/f"reaction-{k}-{fps}.vsim", frames=frames)
        assert not take.constraint_events(frames-1)
        return take

    hard = pair(None, 24, 2)
    np.testing.assert_allclose(hard.array(1, "constraints", "load"), weight/2, rtol=2e-5)
    # Finite guide springs take at least 384 steps/s. Resolve the first
    # step analytically, then compare the two recordings at exactly 1/24 s.
    fine = pair(400, 384, 17)
    expected = weight / (2 + mass*384**2/400)
    np.testing.assert_allclose(fine.array(1, "constraints", "load"), expected, rtol=2e-5)
    frame = pair(400, 24, 2)
    np.testing.assert_allclose(frame.array(1, "constraints", "load"),
                               fine.array(16, "constraints", "load"), rtol=2e-5)

    for reverse in (False, True):
        scene = pk.Scene()
        guide = scene.hair("support", [[(0,0,0), (.2,0,0)]], radius=.0005, steps=1)
        for k in [None, mass*24**2/2][::-1 if reverse else 1]:
            scene.constraint("attach", (guide,0), target=(0,0,0), stiffness=k, gauge=.1, break_strain=.05)
        scene.constraint("stitch", (guide,0), target=(0,0,0), rest=.1)
        take = scene.bake(root/f"parallel-{reverse}.vsim", frames=2)
        assert not take.constraint_events(1)
        np.testing.assert_array_equal(take.array(1, "cloth", "P", width=3)[0], 0)
        np.testing.assert_allclose(take.array(1, "constraints", "load"),
                                   [0, weight, 0] if reverse else [weight, 0, 0], rtol=2e-5)

        scene = pk.Scene()
        guide = scene.hair("cascade", [[(0,0,0), (.2,0,0)]], radius=.0005, steps=1)
        for limit in [.4, .7][::-1 if reverse else 1]:
            scene.constraint("attach", (guide,0), target=(0,0,0), break_force=limit*weight)
        take = scene.bake(root/f"release-{reverse}.vsim", frames=2)
        assert len(take.constraint_events(1)) == 2
        np.testing.assert_allclose(np.sort(take.array(1, "constraints", "load")),
                                   [.5*weight, weight], rtol=2e-5)
        np.testing.assert_allclose(take.array(1, "cloth", "P")[2], -9.81/24**2, rtol=2e-5)

    scene = pk.Scene()
    guide = scene.hair("chain", [[(0,0,z), (.2,0,z)] for z in (0, -.1)], radius=.0005, steps=1)
    scene.constraint("attach", (guide,0), target=(0,0,0))
    scene.constraint("strut", (guide,0), (guide,2), rest=.1)
    take = scene.bake(root/"chain.vsim", frames=2)
    np.testing.assert_allclose(take.array(1, "cloth", "P", width=3)[::2,2], [0, -.1], atol=1e-7)
    np.testing.assert_allclose(take.array(1, "constraints", "load"), [2*weight, weight], rtol=2e-5)

    # Release changes the predictor at both ends of the strut.
    scene = pk.Scene()
    guide = scene.hair("chain", [[(0,0,z), (.2,0,z)] for z in (0, -.1)], radius=.0005, steps=1)
    scene.constraint("attach", (guide,0), target=(0,0,0), break_force=1.5*weight)
    scene.constraint("strut", (guide,0), (guide,2), rest=.1)
    take = scene.bake(root/"fall.vsim", frames=2)
    np.testing.assert_allclose(take.array(1, "cloth", "P", width=3)[::2,2],
                               np.array([0, -.1])-9.81/24**2, atol=1e-7)
    np.testing.assert_allclose(take.array(1, "constraints", "load"), [2*weight, 0], atol=1e-8)

    # The opposing impulses dwarf the ten millimetre correction.
    scene = pk.Scene()
    upper = scene.hair("upper", [[(0,0,0), (.2,0,0)]], radius=.0005, steps=1)
    lower = scene.hair("lower", [[(0,0,-.1), (.2,0,-.1)]], radius=.0005, steps=1, root_pins=1)
    scene.constraint("attach", (upper,0), target=(0,0,0), stiffness=1e12)
    scene.constraint("strut", (upper,0), (lower,0), rest=.11)
    take = scene.bake(root/"opposing.vsim", frames=2)
    np.testing.assert_allclose(take.array(1, "cloth", "P")[2], .01, atol=1e-7)

    # An axial force accelerates the whole inextensible rod. Even when
    # its tip moves by less than one float ulp, both ends carry momentum.
    m = .25*1300*np.pi*.001**2
    for fps in (384, 24):
        scene = pk.Scene(fps=fps, gravity=(0,0,0))
        guide = scene.hair("weak", [[(1,0,0), (1.25,0,0)]], radius=.001, steps=1)
        for _ in range(2):
            scene.constraint("attach", (guide,0), target=(0,0,0), stiffness=5e-9)
        take = scene.bake(root/f"subulp-{fps}.vsim", frames=2)
        x, v, h = 1., 0., 1/384
        for _ in range(384//fps):
            v = (m*v - h*1e-8*x)/(m + h*h*1e-8)
            x += h*v
        np.testing.assert_allclose(take.array(1, "cloth", "v", width=3)[:,0], v, rtol=2e-5)

    # The hard support must take the opposite impulse. The product of
    # stiffness and initial extension overflows, but the solved load is finite.
    scene = pk.Scene(gravity=(0,0,0))
    guide = scene.hair("translation", [[(0,0,0), (.25,0,0)]], radius=.1, steps=1)
    support = scene.hair("reaction", [[(25.5,0,0), (25.75,0,0)]], radius=.001, steps=1)
    for i in range(2):
        for _ in range(2):
            scene.constraint("strut", (guide,i), (support,i), rest=.5,
                             stiffness=1e30, strength=1e10)
    for i in range(2):
        scene.constraint("attach", (support,i), target=(25.5+.25*i,0,0))
    take = scene.bake(root/"translate.vsim", frames=2)
    np.testing.assert_allclose(take.array(1, "cloth", "v", width=3)[:,0], [600,600,0,0], rtol=2e-5)
    reaction = .125*1300*np.pi*.1**2*600*24
    np.testing.assert_allclose(take.array(1, "constraints", "load"), [reaction/2]*4 + [reaction]*2, rtol=2e-5)

    def network(reverse):
        scene = pk.Scene()
        mesh = triangle(scene)
        for k in ([400, 1000] if reverse else [1000, 400]):
            scene.constraint("attach", (mesh,0), target=(0,0,0), stiffness=k)
        take = scene.bake(root/f"order-{reverse}.vsim", frames=3)
        return take.array(2, "constraints", "load")[::-1 if reverse else 1], take.array(2, "cloth", "P")
    for a, b in zip(network(False), network(True)):
        np.testing.assert_array_equal(a, b)

    scene = pk.Scene()
    panel = triangle(scene, True)
    scene.box("support", static=True, position=(5,0,0))
    scene.box("free", position=(7,0,0))
    linked = scene.box("linked", position=(9,0,0))
    scene.constraint("strut", (panel,0), linked, rest=9)
    take = scene.bake(root/"anchor-order.vsim", frames=2)
    assert [o["name"] for o in take.manifest["anchors"]] == ["linked", "support", "free"]


def static_rail(root):
    scene = pk.Scene(gravity=(0, 0, 0))
    mesh = triangle(scene)
    rail = scene.box("rail", static=True, position=(0, 0, 3))
    scene.constraint("attach", (mesh, 0), rail, anchor=(0, 0, -2))
    scene.constraint("stitch", (mesh, 1), target={1: (0, 0, 0), 2: (1000, 0, 0)}, rest=2000)
    other = scene.mesh("other", mesh.vertices, mesh.faces, position=(0, 0, -1))
    scene.cloth(other, self_distance=0)
    scene.constraint("glue", (mesh, 2), (other, 2), stiffness=100, rest=.95)
    scene.constraint("strut", (mesh, 1), rail, stiffness=20)
    rail.position[2] = 2
    take = scene.bake(root/"mixed.vsim", frames=3)
    loads = take.array(1, "constraints", "load")
    assert loads[1] == 0 and loads[2] > 0
    assert loads[3] < 1
    np.testing.assert_allclose(take.array(2, "cloth", "P", width=3)[0], 0, atol=1e-6)


def checks(root):
    from physika.fabric import failure
    absent = failure(77, b'ERROR {"module":"gpu","code":"gpu.absent","message":"No device","fix":"Install a driver"}')
    assert absent.code == "cloth.gpu" and absent.report["fix"] == "Install a driver"
    requirement = "This cloth bake needs a usable Metal or Vulkan GPU."
    assert absent.report["message"] == f"{requirement} No device"
    assert str(absent) == f"{requirement} No device Install a driver"
    assert str(failure(77, b"")) == requirement
    scene = pk.Scene(fps=30)
    sheet = triangle(scene)
    centroid = (sheet, (0, 1, 2), (1/3,)*3)
    for a,b,options,code in ((centroid, (sheet, 0), {}, "endpoint"),
                             ((sheet, 0), centroid, {}, "endpoint"),
                             ((sheet, 0), (sheet, 1), {"damping": 1}, "damping")):
        try:
            scene.constraint("weld", a, b, release_frame=3, **options)
        except pk.Error as error:
            assert error.code == "constraint."+code and error.report["fix"]
        else:
            raise AssertionError("Unsupported link accepted")

    scene = pk.Scene(gravity=(0,0,0))
    panel = triangle(scene)
    scene.cloth(panel, wind={1:(0,0,0), 2:(0,0,8)})
    scene.cloth(panel, wind=(0,0,0))
    calm = scene.bake(root/"calm.vsim", frames=3)
    np.testing.assert_allclose(calm.array(2, "cloth", "P", width=3), panel.vertices, atol=1e-6)

    scene = pk.Scene(gravity=(0, 0, 0))
    mesh = triangle(scene, True)
    a, b = (mesh, 0), (mesh, 1)
    for bad in (dict(stiffness=-1), dict(strength=float("nan")), dict(target=(0, 0, 1))):
        try:
            scene.constraint("strut", a, b, **bad)
        except pk.Error as exc:
            assert exc.report["fix"]
        else:
            raise AssertionError(bad)
    scene.constraint("strut", a, b, rest={1: 1, 5: .8}, stiffness=100)
    scene.constraint("weld", a, target=lambda t: (0, t, 0), stiffness=100, break_force=10)
    scene.constraint("glue", a, b, stiffness=50, rest={1: 1, 5: .8}, break_strain=.12)
    scene.constraint("stitch", a, b, stiffness=100, rest=1.5)
    scene.constraint("attach", a, target=(0, .25, 0), stiffness=80, strength={1: 0, 5: 1}, release_frame=4)
    scene.constraint("strut", a, target=(0, 0, 0), rest=.2, stiffness=100)
    scene.constraint("attach", a, target=(0, 0, 0), strength=0, release_frame=6)
    scene.constraint("attach", b, target=(1, 0, 0), strength=0, release_frame=1)
    take = scene.bake(root/"links.vsim", frames=6)
    repeat = scene.bake(root/"repeat.vsim", frames=6)
    for tick in range(6):
        for table, columns in (("cloth", ("P", "v")), ("constraints", ("cause", "tick", "load", "fraction", "strain"))):
            for col in columns:
                assert take.column(tick, table, col) == repeat.column(tick, table, col)
        load = take.array(tick, "constraints", "load")
        assert abs(load[0] - 5 * min(tick, 4)) < 1e-4
        assert load[3] == 0
        if tick:
            assert abs(load[5] - 20) < 1e-4
        assert abs(load[4] - 5 * min(tick, 3)) < 1e-4
    np.testing.assert_array_equal(take.array(5, "constraints", "cause", "<u4"), [0, 2, 3, 0, 1, 0, 1, 1])
    assert take.constraint_events(5) == repeat.constraint_events(5)
    assert sorted(e["id"] for e in take.constraint_events(5)) == [1, 2, 4, 6, 7]
    assert [e["id"] for e in take.constraint_events(0)] == [7]
    assert take.constraint_events(5)[-1]["tick"] == 5
    assert any(e["id"] == 4 for e in take.constraint_events(3))
    load = take.array(5, "constraints", "load")[1]
    assert 10 <= load <= 10 + 100/720 + 1e-5
    assert .12 <= take.array(5, "constraints", "strain")[2] < .123
    print("Weld crossing", load, "N")
    scene = pk.Scene()
    mesh = triangle(scene)
    for i, p in enumerate(mesh.vertices):
        scene.constraint("attach", (mesh, i), target=p)
    held = scene.bake(root/"held.vsim", frames=4)
    weight = .5 * .18 * 9.81
    support = held.array(3, "constraints", "load").sum()
    print("Static load", support, "N, expected", weight)
    assert abs(support-weight) < weight * .001
    np.testing.assert_allclose(held.array(3, "cloth", "P", width=3), mesh.vertices, atol=1e-6)

    # At frame one the notch is still a shared corner for clearance, but
    # there is no weld force keeping the lips together on the first step.
    from physika.tearing import propagate
    points = np.array([(i*.1, (j-1)*.1, 0) for j in range(3) for i in range(3)])
    faces = [face for a in (0,1,3,4) for face in ([a,a+1,a+3], [a+3,a+1,a+4])]
    pins = [0,1,2,6,7,8]
    targets = np.stack([points[pins], points[pins]*(1,1.02,1)])
    propagate(root/"notch.npz", points, faces, [3,4], frames=2, fps=100, modulus=2000,
              width=.2, toughness=1, rayleigh=5, pins=pins, pin_targets=targets,
              gravity=(0,0,0), thickness=.001)
    with np.load(root/"notch.npz") as data:
        assert data["p1"][9,1] > data["p1"][3,1]

    # A frame-one release cannot conflict with a pin even if another hard link is active.
    scene = pk.Scene(gravity=(0,0,0))
    mesh = scene.mesh("panel", [(0,0,0), (1,0,0), (0,1,0)], [(0,1,2)])
    scene.cloth(mesh, pins=[0])
    scene.constraint("attach", (mesh,0), target=(0,0,5), release_frame=1)
    scene.constraint("attach", (mesh,1), target=(1,0,0))
    take = scene.bake(root/"inactive.vsim", frames=2)
    assert [e["id"] for e in take.constraint_events(1)] == [0]

    scene = pk.Scene(gravity=(0, 0, 0))
    mesh = triangle(scene)
    scene.rest_shape(mesh, {1: mesh.vertices, 10: mesh.vertices*.8})
    shrunk = scene.bake(root/"shape.vsim", frames=16)
    xyz = shrunk.array(15, "cloth", "P", width=3)
    assert abs(np.linalg.norm(xyz[1]-xyz[0])-.8) < .01

    scene = pk.Scene(gravity=(0, 0, 0))
    panel = scene.mesh("fold", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0)],
                       [(0, 1, 2), (1, 0, 3)])
    scene.cloth(panel, pins=[0, 1, 2], self_distance=0)
    folded = panel.vertices.copy()
    folded[3] = (0, -.8, .6)
    scene.rest_shape(panel, {1: panel.vertices, 8: folded})
    take = scene.bake(root/"fold.vsim", frames=12)
    # A metre of cotton responds slowly to its measured bending moment.
    # 128 and 256 steps/frame give .7330 and .7331 um. The default
    # integration moves the tip up to .04 um further on either device.
    np.testing.assert_allclose(take.array(11, "cloth", "P", width=3)[3, 2],
                               .7331e-6, atol=.05e-6, rtol=0)

    # Two triangles share a split edge. Their linked corners must not
    # repel one another, while unrelated overlapping faces still fail.
    scene = pk.Scene(gravity=(0, 0, 0))
    left = triangle(scene)
    right = scene.mesh("right", [(1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2)])
    scene.cloth(right)
    scene.constraint("weld", (left, 1), (right, 0))
    scene.constraint("weld", (left, 2), (right, 2))
    take = scene.bake(root/"welded.vsim", frames=3)
    np.testing.assert_allclose(take.array(2, "cloth", "P", width=3),
                               np.vstack((left.vertices, right.vertices)), atol=1e-6)

    # A hard weld approaching from above must be able to close through
    # the contact shell without getting stuck at the thickness.
    scene = pk.Scene(gravity=(0, 0, 0))
    left = triangle(scene)
    right = scene.mesh("closing", [(1, 0, .025), (1, 1, .025), (0, 1, .025)], [(0, 1, 2)])
    scene.cloth(right, self_distance=0)
    scene.constraint("weld", (left, 1), (right, 0))
    scene.constraint("weld", (left, 2), (right, 2))
    take = scene.bake(root/"closing.vsim", frames=4)
    xyz = take.array(3, "cloth", "P", width=3)
    np.testing.assert_allclose(xyz[[1, 2]], xyz[[3, 5]], atol=1e-6)

    for stiffness in (None, 1.):
        scene = pk.Scene(gravity=(0, 0, 0))
        left = triangle(scene)
        right = scene.mesh("overlap", left.vertices, left.faces)
        scene.cloth(right)
        scene.constraint("weld", (left, 0), (right, 0), stiffness=stiffness)
        try:
            scene.bake(root/"overlap.vsim", frames=2)
        except pk.Error as exc:
            assert exc.report["fix"] and "overlap" in str(exc).lower(), exc
        else:
            raise AssertionError("One linked corner hid two coincident faces")

    for z in (-1, 1):
        scene = pk.Scene(gravity=(0, 0, 0))
        base = [(0, 0, 0), (1, 0, 0)]
        left = scene.mesh("left", base+[(-2, 1, 0)], [(0, 1, 2)])
        right = scene.mesh("right", base+[(3, z, 0)], [(0, 1, 2)])
        scene.cloth(left, pins=[0, 1, 2])
        scene.cloth(right, pins=[2])
        for i in (0, 1):
            scene.constraint("weld", (left, i), (right, i))
        try:
            pinned = scene.bake(root/f"pinned-{z}.vsim", frames=3)
        except pk.Error as exc:
            assert z == 1 and "overlap" in str(exc).lower(), exc
        else:
            assert z == -1, "Coplanar faces overlapped along a welded edge"
            for tick in range(3):
                xyz = pinned.array(tick, "cloth", "P", width=3)
                np.testing.assert_array_equal(xyz[:2], xyz[3:5])

    # A uniform offset in Pa can coexist with the volume feedback term.
    scene = pk.Scene(gravity=(0, 0, 0), fps=30)
    shell = scene.mesh("balloon", [(1,0,0), (0,1,0), (-1,0,0), (0,-1,0), (0,0,1), (0,0,-1)],
                       [(i, (i+1)%4, 4) for i in range(4)] + [((i+1)%4, i, 5) for i in range(4)])
    scene.cloth(shell, material="rubber_sheet", pressure=1, self_distance=0)
    scene.rest_volume(shell, {1: 4/3, 8: 2}, pressure_scale=200)
    inflated = scene.bake(root/"inflate.vsim", frames=10)
    # At equilibrium pressure work P dV balances the two yarn directions
    # on the eight faces. The modifier gives K = 4490.73 N/m on this mesh.
    equilibrium = 1.
    for _ in range(8):
        pressure = 1 + 200*(1.5/equilibrium**3 - 1)
        equilibrium = 1 + 4*equilibrium**2*pressure/(8*np.sqrt(3)*4490.73)
    radii = np.array([np.linalg.norm(inflated.array(i, "cloth", "P", width=3), axis=1)
                      for i in (8, 9)])
    # The last two samples bracket equilibrium. At 128 and 256 steps
    # the crest is 1.007043 and 1.007047 m. Default damping takes up to
    # .45 mm off that crest. The midpoint stays within .05 mm.
    assert np.all(radii[0] < equilibrium) and np.all(radii[1] > equilibrium)
    np.testing.assert_allclose(radii.mean(0), equilibrium, atol=.00005, rtol=0)
    np.testing.assert_allclose(radii[1], 1.007047, atol=.0005, rtol=0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        reactions(Path(tmp))
        surfaces_and_joints(Path(tmp))
        supported_joints(Path(tmp))
        static_rail(Path(tmp))
        free_contacts(Path(tmp))
        slider_contact(Path(tmp))
        mixed_vat(Path(tmp))
        rigid_feedback(Path(tmp))
        mixed(Path(tmp))
        checks(Path(tmp))
