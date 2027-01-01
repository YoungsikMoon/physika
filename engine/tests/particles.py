# SPDX-License-Identifier: MIT OR Apache-2.0
"""Physical and replay references for the particle CLI."""
from itertools import permutations
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import particle_flight
from refusal import refused


def run(path, *, p=(0, 0, 1), positions=(), velocities=(), v=(0, 0, 0), g=0, mass=1, drag=0, damping=0, wall=None, wind=None,
        brownian=0, steps=1, radius=.01, refusal=None, floor=0, frames=2, mode=1, targets=(), count=1, birth=1, neighbors=(), rule=2, ceiling=None, target=(100, 0, 1), distance=0, velocity=(0, 0, 0), motion=(), mesh=(), dt=.04):
    if positions:
        count = len(positions)
    if neighbors:
        count = len(neighbors)+1
    with (path/"input").open("wb") as f:
        f.write(struct.pack("<9I8f", 0x50303439, count, frames, steps, 42, mode, 1, 0, 1,
                            dt, mass, drag, damping, brownian, 10, 5, 5))
        life = 10 if targets else 50
        for index, values in enumerate((p, v, (radius,), (birth, birth+life, life))):
            if (index == 0 and positions) or (index == 1 and velocities):
                for xyz in (positions if index == 0 else velocities):
                    f.write(struct.pack("<3f", *xyz))
                continue
            fmt = "<"+"f"*len(values)
            f.write(struct.pack(fmt, *values)*(count-len(neighbors)))
            for x, first, last in neighbors:
                row = ((x, 0, 1), v, (.01,), (first, last, last-first))[index]
                f.write(struct.pack(fmt, *row))
        f.write(struct.pack("<I", len(motion)))
        for row in motion:
            f.write(struct.pack("<9f", *row))
        f.write(struct.pack("<I", len(targets)))
        for t, hold, *_ in targets:
            f.write(struct.pack("<ff", t, hold))
        if mode == 2:
            f.write(struct.pack("<I5f", 0, .5, math.pi, 1, 1, 0))
            f.write(struct.pack("<13f", 1, 0, 0, 0, 1, *([0]*8))*count)
        for frame in range(frames):
            if mode == 0:
                f.write(struct.pack("<6f", frame, 0, 1, *v))
            for _, _, x, vx in targets:
                f.write(struct.pack("<I6f", 1, x, 0, 0, vx, 0, 0))
            if mode in (0, 3):
                continue
            f.write(struct.pack("<3f", *(g if isinstance(g, tuple) else (0, 0, g))))
            if brownian or mode == 2:
                f.write(struct.pack("<I", 42+frame))
            f.write(struct.pack("<I", len(mesh)+(wall is not None)+(ceiling is not None)))
            for triangle in mesh:
                f.write(struct.pack("<21f", *triangle))
            if wall is not None:
                speed, bounce, friction, stick = wall
                speeds = speed if isinstance(speed, tuple) else (speed,)*3
                velocities = speeds if len(speeds)==9 else tuple(value for z in speeds for value in (0, 0, z))
                f.write(struct.pack("<21f", -10, -10, floor, 10, -10, floor, 0, 10, floor,
                                    *velocities, bounce, friction, stick))
            if ceiling is not None:
                f.write(struct.pack("<21f", -10, -10, ceiling, 10, -10, ceiling, 0, 10, ceiling,
                                    *([0]*9), 1, 0, 0))
            f.write(struct.pack("<I", wind is not None))
            if wind is not None:
                strength, flow, reach = wind
                f.write(f"WIND PLANE SPHERE 0 0 0 0 1 1 {strength} 0 {flow} 1 0 0 0 0 0 0 1 0 {reach} 0 0 -1 0\n".encode())
            f.write(struct.pack("<I", mode == 2))
            if mode == 2:
                f.write(struct.pack("<I7f", rule, *target, distance, *velocity))
    with tempfile.TemporaryDirectory(dir=path) as temp:
        folder = Path(temp)/"take"
        command = [sys.argv[1], "--particles", path/"input", folder]+sys.argv[2:]
        if refusal:
            result = subprocess.run(command, capture_output=True)
            assert result.returncode and refusal in result.stderr, result.stderr
            if refusal == b"increase subframes":
                error = json.loads(result.stderr.split(b"ERROR ")[1])
                assert error["code"] == "particles.contact" and "increase subframes" in error["fix"]
            assert not (folder/f"Physika_{frames:06}_00.bphys").exists()
            return
        result = subprocess.run(command, stderr=subprocess.PIPE)
        if result.returncode:
            sys.stderr.buffer.write(result.stderr)
            if b'"gpu.absent"' in result.stderr and "gpu" in command:
                sys.exit(77)
            result.check_returncode()
        data = (folder/f"Physika_{frames:06}_00.bphys").read_bytes()
        assert struct.unpack_from("<8sIII", data) == (b"BPHYSICS", 65537, count, 14 if mode == 2 else 6)
        mid = 21+12*count
        assert data[20] == data[mid] == 0
        return [p+v for p, v in zip(struct.iter_unpack("<3f", data[21:mid]),
                                    struct.iter_unpack("<3f", data[mid+1:mid+1+12*count]))]


def close(x, y, tol=1e-5):
    assert abs(x-y) < tol, (x, y)


plate_failed = False
with tempfile.TemporaryDirectory() as root:
    folder = Path(root)
    assert run(folder, mode=0, v=(1, 2, 3))[0] == (1, 0, 1, 1, 2, 3)
    # Damp takes the same share a second however a frame is cut.
    whole, parts = (run(folder, v=(2, 0, 0), damping=.1, steps=steps, frames=8)[0] for steps in (1, 4))
    assert 0 < whole[3] < 2 and 0 < whole[0] < .56
    close(whole[3], parts[3], 1e-4)
    # Half a step of flight loses less than a whole one.
    assert run(folder, v=(2, 0, 0), damping=.1)[0][3] < run(folder, birth=1.5, v=(2, 0, 0), damping=.1)[0][3] < 2
    # A moving support contributes its full velocity after damping.
    row = run(folder, p=(0, 0, .03), v=(2, 0, 0), damping=.1, wall=(1, 0, 0, 0))[0]
    assert 0 < row[3] < 2
    close(row[5], 1)
    particle_flight.impacts(run, folder)
    particle_flight.shots(run, folder, 0)
    # Quadratic drag: 1/v grows evenly, and the way is the logarithm of that. A large
    # single step distinguishes midpoint from Euler. The coefficient goes with the
    # setting and with the cross section.
    def coefficient(drag, radius):
        x, _, _, vx, _, _ = run(folder, v=(2, 0, 0), radius=radius, drag=drag, steps=8, frames=26)[0]
        c = 1/vx-.5
        close(x, math.log1p(2*c)/c if c else 2, 1e-4)
        return c
    assert coefficient(0, .5) == 0
    c = coefficient(.75, .5)
    assert c > 0
    close(coefficient(1.5, .5)/c, 2, 1e-2)
    close(coefficient(.75, 1)/c, 4, 1e-2)
    x, _, _, vx, _, _ = run(folder, v=(2, 0, 0), radius=.5, drag=.75, dt=.1)[0]
    close(x, .2-.02*c, 1e-4)
    close(vx, 2-.1*c*(2-.2*c)**2, 1e-4)
    close(run(folder, birth=1.5, v=(1, 0, 0))[0][0], .02)
    emitted = run(folder, birth=1.5, motion=[(0,)*9, (1, 0, 0, 2, 0, 0, 3, 0, 0)])[0]
    close(emitted[0], 2.06)
    close(emitted[3], 3)
    for speed in (100, 500, 1000):
        for moving in (False, True):
            wall = speed if moving else 0
            rows = run(folder, v=(8, 0, wall-speed), wall=(wall, .6, .25, 0), count=100)
            for _, _, z, vx, _, vz in rows:
                close(vz, wall+speed*.6, 2e-4)
                close(vx, 6, 2e-4)
                close(z, wall*.04+.01+(.04*speed-.99)*.6, 2e-4)
    # Sweep through the diagonal of a translating, stretching square.
    # Reverse the BVH inputs, including a later plane with zero restitution.
    points = [(-6, -6), (6, -6), (6, 6), (-6, 6)]
    def triangle(ids, height=0, bounce=1):
        return (*[c for i in ids for c in (*points[i], height)],
                *[c for i in ids for c in (points[i][0], 0, 2)], bounce, 0, 0)
    sheet = (triangle((0, 1, 2)), triangle((0, 2, 3)))
    mesh = (*sheet, triangle((0, 1, 2), -.2, 0), triangle((0, 2, 3), -.2, 0))
    for r, offset, steps in ((0, 0, 1), (0, 1e-6, 4), (.001, -1e-5, 1), (.01, 0, 8)):
        rows = [run(folder, mesh=order, p=(0, offset, .75+r), v=(0, 0, -30),
                    radius=r, steps=steps)[0] for order in (mesh, mesh[::-1])]
        assert rows[0] == rows[1]
        assert math.dist(rows[0], (0, offset, .61+r, 0, 0, 34)) < 1e-5, rows
    # An exact end-of-step rebound between oblique sheets stays on the
    # lower sheet even when the world origin is many gap widths away.
    for c, span in ((2**20, 2), (0, 2**20)):
        plates = [(c-span, -2, h+span, c+span, -2, h-span, c, 2, h, *([0]*9), 1, 0, 0)
                  for h in (c, c+.5)]
        row = run(folder, p=(c+.125, 0, c+.125), v=(-4, 0, -4), radius=0,
                  mesh=plates, dt=1/32)[0]
        assert math.dist(row, (c, 0, c, 4, 0, 4)) < 1e-5, row
    # The response must retain the sweep's plane origin. At the distant
    # corner the rounded normal creates more penetration than the gap.
    plates = [(4*s, -2, h-3*s, -4*s, -2, h+3*s, 0, 2, h, *([0]*9), 1, 0, 0)
              for s, h in ((500001, 0), (1, .0625))]
    row = run(folder, p=(1/32, 0, 1/32), v=(-1, 0, -1), radius=0,
              mesh=plates, dt=1/32)[0]
    assert math.dist(row, (0, 0, 0, .68, 0, 1.24)) < 1e-5, row
    # Fractional birth above a pinned sheet. Position rounding at the
    # rebound must not trigger a second impulse on the adjacent face.
    panel = tuple((*face[:9], *([0]*9), 1, 0, 0) for face in sheet)
    for order in (panel, panel[::-1]):
        row = run(folder, mesh=order, frames=6, birth=4.386624336242676,
                  p=(-.5397254824638367, -.5201056003570557, 2),
                  v=(.2819003760814667, -.290438711643219, -58.1804084777832),
                  radius=0, g=-9.81)[0]
        assert math.dist(row, (-.521533, -.538849, 1.766121, .2819, -.290439, 58.21983)) < .0001, row
    # A real open edge deflects a sphere, but a point outside must miss.
    for r in (0, .1):
        row = run(folder, p=(0, -10.06, .5), v=(0, 0, -20), wall=(0, 1, 0, 0), radius=r)[0]
        assert math.dist(row[3:], (0, -19.2, 5.6) if r else (0, 0, -20)) < .001, row
    # A remote corner cannot turn a tangent or a positive clearance
    # into an elastic rim hit. Test both windings and every first vertex.
    vertices = [(-512, -512, 0), (0, -512, 0), (0, 0, 0)]
    for order in permutations(vertices):
        face = (*order[0], *order[1], *order[2], *([0]*9), 1, 0, 0)
        for gap in (0, 2**-17):
            x = 2**-9 + gap
            row = run(folder, p=(x, -256, 1), v=(0, 0, -64), radius=2**-9,
                      mesh=[face], dt=1/32)[0]
            assert row == (x, -256, -1, 0, 0, -64), row
    # Diagonal edges keep the particle inside the swept AABB. The
    # first tangent has an exactly representable 3:4:5 projection.
    for vertices, radius, x, y in (
        (((-128, 96, 0), (128, -96, 0), (-256, -256, 0)), 5/2048, 3/2048, 4/2048),
        (((-128, 96, 0), (128, -96, 0), (-256, -256, 0)), 5/2048,
         .6*(5/2048+2**-14), .8*(5/2048+2**-14)),
        (((-1, -1, 0), (-512, 512, 0), (512, -512, 0)), .01, .0073, .0073),
    ):
        for order in permutations(vertices):
            face = (*order[0], *order[1], *order[2], *([0]*9), 1, 0, 0)
            row = run(folder, p=(x, y, 1), v=(0, 0, -64), radius=radius,
                      mesh=[face], dt=1/32)[0]
            assert math.dist(row, (x, y, -1, 0, 0, -64)) < 1e-7, row
    # A common boost cancels even for a tangent. At a loaded rim
    # use the velocity at closest approach, including acceleration.
    vertices = (-128, 96, 0, 128, -96, 0, -256, -256, 0)
    for wall, g, vz in (((.1, .1, 0), 0, -64), ((0, 0, 0), -4096, 0)):
        face = (*vertices, *(wall*3), 1, 0, 0)
        row = run(folder, p=(3/2048, 4/2048, 1), v=(*wall[:2], vz), g=g,
                  radius=5/2048, mesh=[face], dt=1/32)[0]
        assert math.dist(row[3:], (*wall[:2], vz+g/32)) < 1e-5, row
    face = (*vertices, *([0]*6), 0, 0, 1, 1, 0, 0)
    x = 5/2048+2**-14
    row = run(folder, p=(.6*x, .8*x, 1), v=(0, 0, -64), radius=5/2048, mesh=[face], dt=1/32)[0]
    assert row[3:] == (0, 0, -64), row
    # The far corner enters the separating slab at .025, after
    # the particle is already below the entire triangle.
    face = (*vertices[:6], -128.125, 95.875, .1, *([0]*6), 5, 5, 0, 1, 0, 0)
    row = run(folder, p=(.6*x, .8*x, 1), v=(0, 0, -64), radius=5/2048, mesh=[face], dt=1/32)[0]
    assert row[3:] == (0, 0, -64), row
    wall = (.3, .3, 0)
    face = (*vertices, *(wall*3), 1, 0, 0)
    row = run(folder, p=(3/2048, 4/2048, 1.5), v=(.3, .3, -64), radius=5/2048,
              mesh=[face], steps=2, dt=1/32)[0]
    assert math.dist(row[3:], (.3, .3, -64)) < 1e-5, row
    face = (0, -1, 0, 0, 1, 0, 0, 0, -1, *([0]*9), 1, 0, 0)
    row = run(folder, p=(1, 0, .1875), v=(-32, 0, 0), g=-128, radius=.125,
              mesh=[face], dt=1/32)[0]
    close(row[5], 4, .002)
    # After an odd number of plate spacings the point has mirrored
    # position and velocity, including rebounds at substep boundaries.
    for speed, boost, z, steps in ((-184, 8, 1/32, 8), (-184, 128, 1/32, 8), (200, 128, 1/32, 8),
                                   (232, 128, -1/32, 8), (-72, 8, 0, 4), (56, 128, -1/16, 4)):
        plates = [(-2, -2, h, 2, -2, h, 0, 2, h, *((0, 0, boost)*3), 1, 0, 0)
                  for h in (-.125, .125)]
        row = run(folder, p=(0, 0, z), v=(0, 0, boost+speed), radius=0,
                  mesh=plates, steps=steps, dt=1/32)[0]
        assert math.dist(row, (0, 0, boost/32-z, 0, 0, boost-speed)) < 1e-5, row
    # Contact 2^-25 s after birth rounds back to the birth time on
    # the absolute clock. A frictionless floor must preserve x travel.
    row = run(folder, p=(-.5, 0, -.5+2**-25), v=(1, 0, -1), radius=0, birth=1.5,
              wall=(0, 1, 0, 0), floor=-.5, steps=2, dt=1)[0]
    assert row[0] == 0 and row[5] == 1, row
    # A particle sticks to a rising floor just before the end of the
    # step. Both finish at z=0, below the ceiling.
    row = run(folder, p=(0, 0, -7*2**-15), v=(0, 0, 0), radius=0, birth=1.5,
              wall=(1024, 0, 0, 0), floor=-1024, ceiling=2**-16, steps=2, dt=1)[0]
    assert row[2] == 0 and row[5] == 1024, row
    # An elastic impact from below at twice the plate speed leaves
    # the point stopped. Further wall travel must not move it.
    row = run(folder, p=(0, 0, -2**-13), v=(0, 0, 8192), radius=0,
              wall=(4096, 1, 0, 0), dt=1)[0]
    assert row[2] == 2**-13 and row[5] == 0, row
    # The floor kills tangential speed after 1/8 s. The high part
    # of x is identical in all three shots, but only the first sphere
    # has travelled 2^-25 into the rim's path.
    rim = (1, -1, .5, 1, 1, .5, 0, 0, .5, *([0]*9), 1, 0, 0)
    for vx in (-2**-22, 0, 2**-22):
        row = run(folder, p=(1.125, 0, .25), v=(vx, 0, -1), radius=.125,
                  wall=(0, 1, 1, 0), mesh=[rim], dt=.625)[0]
        assert row[3] > 0 if vx < 0 else row[3] == 0, row
    # A resting grain is smaller than the plate's rounding error.
    # A fractional speed or height puts the plate between floats.
    grain = 2**-16
    for lift, base in ((6144 + 3*2**-11, 0), (6144, 2**-14)):
        row = run(folder, p=(0, 0, base+grain), v=(0, 0, lift), radius=grain,
                  g=-16, wall=(lift, 0, 0, 0), floor=base, steps=4, dt=1)[0]
        assert lift+base <= row[2] <= lift+2**-11 and row[5] == lift, row
    # On a slope the larger normal component may have far too
    # fine a position spacing to put the centre back above the plate.
    base = 2**-14
    slope = (-3, -5, 4+base, 3, -5, -4+base, 0, 5, base, *((0, 0, 6144)*3), 0, 0, 0)
    row = run(folder, p=(0, 0, base+grain/.6), v=(0, 0, 6144), radius=grain,
              g=(-12, 0, -9), mesh=[slope], steps=4, dt=1)[0]
    assert math.dist(row, (0, 0, 6144, 0, 0, 6144)) < .001, row
    # With a large x, rounding up in x instead of z would jump .125.
    # Upward travel needs one z increment. Horizontal travel needs
    # 1.75 increments, which already rounds to the first clear value.
    x = 2**20
    for drift, steps in (((0, 0, 2**-25), 1), ((21*2**-27, 0, 0), 2)):
        slope = (x, 1, 1, x-3, -1, 5, x+3, -1, -3, *(drift*3), 0, 0, 0)
        row = run(folder, p=(x, 0, 1), v=drift, radius=2**-30, g=(-4, 0, -3),
                  mesh=[slope], dt=1)[0]
        assert row[0] == x and row[2] == 1+steps*2**-23, row
    # A tiny lateral drift rounds out of the required correction
    # but survives in the next sweep. A rounded dot product alone
    # would put the grain on the underside for the second step.
    drift = (9*2**-49, 0, 4*2**-23)
    slope = (1, 1, x, 4, -1, x-4, -2, -1, x+4, *(drift*3), 0, 0, 0)
    row = run(folder, p=(1, 0, x), v=drift, radius=2**-30, g=(-4, 0, -3),
              mesh=[slope], steps=2, dt=2)[0]
    assert math.dist(row, (1, 0, x, *drift)) < 2**-18, row
    # After the rebound at t=3/8 the exact endpoint at t=1/2
    # rounds below the floor. Do not bounce off its underside.
    row = run(folder, p=(0, 0, 1+3*2**-23), v=(0, 0, -15*2**-24), radius=0,
              wall=(2**-24, .125, 0, 0), floor=1, steps=2, dt=1)[0]
    assert row[5] == 3*2**-24, row
    # With sideways travel the point leaves that triangle. A
    # descending ceiling beyond the edge must catch the rebound.
    u = 2**-24
    floor = (0, -1, 1, 0, 1, 1, -2, 0, 1, *((0, 0, u)*3), .125, 0, 0)
    z = 1+2*u
    ceiling = (0, -1, z, 0, 1, z, 2, 0, z, *((0, 0, -u)*3), 1, 0, 0)
    row = run(folder, p=(-7/16, 0, 1+6*u), v=(1, 0, -15*u), radius=0,
              mesh=[floor, ceiling], steps=2, dt=1)[0]
    assert row[5] == -5*u, row
    # A coplanar continuation still supports the departing point
    # after it crosses the shared edge.
    extension = (0, -1, 1, 0, 1, 1, 2, 0, 1, *((0, 0, u)*3), .125, 0, 0)
    row = run(folder, p=(-7/16, 0, 1+6*u), v=(1, 0, -15*u), radius=0,
              mesh=[floor, extension], steps=2, dt=1)[0]
    assert row[5] == 3*u, row
    # The plate ends at 127.875. Adding .125 to the stored point
    # first can round away the one-float clearance at the endpoint.
    for gap, expected in ((2**-17, 4095.75), (0, 4096.25)):
        row = run(folder, p=(0, 0, -.1171875+gap), v=(0, 0, 4095.75), radius=0,
                  wall=(4096, 1, 0, 0), floor=-.125, dt=1/32)[0]
        assert row[5] == expected, (gap, row)
    # Non-binary substeps. The first shot rebounds five times and
    # stops 10 micrometres short of the sixth. The second misses too.
    for z, boost, speed, steps, dt, expected in (
        (-.02347804605960846, 4096, 4140.7509765625, 3, 1/32, 4051.2490234375),
        (-.002462751930579543, 1024, 1020.93701171875, 31, .04, 1020.93701171875),
    ):
        plates = [(-2, -2, h, 2, -2, h, 0, 2, h, *((0, 0, boost)*3), 1, 0, 0)
                  for h in (-.125, .125)]
        row = run(folder, p=(0, 0, z), v=(0, 0, speed), radius=0,
                  mesh=plates, steps=steps, dt=dt)[0]
        ok = row[5] == expected
        plate_failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} moving plate {boost} m/s velocity error "
              f"{row[5] - expected!r} 0.0", flush=True)
        if not ok:
            print(f"Moving plate {boost} m/s measured {row[5]!r} m/s, expected {expected!r} m/s", flush=True)
    # Common translation must cancel before projection. Both shots hit
    # inside the face. Check the full trajectory in the wall frame.
    normal = (.6, .8, 0)
    wall = (-102.4, 76.8, 16)
    for steps, restitution, p, relative in (
        (2, .5, (.048578842, .042862955, -.150424956), (-10.185107316, -11.702577625, 3.410768195)),
        (1, .875, (.023421309, .025800563, -.484603321), (-6.624464218, -5.436271642, .743498689)),
    ):
        face = (6.4, -4.8, -5, -6.4, 4.8, -5, 0, 0, 8, *(wall*3), restitution, 0, 0)
        v = tuple(a+b for a, b in zip(wall, relative))
        approach = -sum(a*b for a, b in zip(normal, relative))
        t = sum(a*b for a, b in zip(normal, p))/approach
        impulse = tuple((1+restitution)*approach*a for a in normal)
        row = run(folder, p=p, v=v, radius=0, steps=steps, mesh=[face], dt=1/32)[0]
        expected = tuple(x+y/32+z*(1/32-t) for x, y, z in zip(p, v, impulse))
        expected += tuple(y+z for y, z in zip(v, impulse))
        assert math.dist(row, expected) < .0001, row
    # Outside a finite triangle, coplanar points can fall freely. Fast
    # tangential travel must not mask a subsequent normal crossing.
    row = run(folder, p=(9, 9, 0), radius=0, wall=(0, 1, 0, 0), g=-9.81)[0]
    close(row[5], -.3924)
    row = run(folder, p=(0, -10.0005, .01), v=(0, 1000, -1), radius=0, g=.02,
              mesh=[(-10, 0, 0, 10, 0, 0, 0, 10, 0, *([0]*9), 1, 0, 0)])[0]
    close(row[5], 1.0004)
    # Relative speed is 1 m/s even though the sheet travels 40 m.
    # At t=.01 the particle is just outside. It enters before impact.
    row = run(folder, p=(0, -10.0025, .01), v=(0, 1000, 999), radius=0, g=.1,
              mesh=[(-10, 0, 0, 10, 0, 0, 0, 10, 0, *((0, 0, 1000)*3), 1, 0, 0)])[0]
    close(row[5], 1001.002, .0001)
    # A tangent to an accelerating trajectory can cross the sheet
    # while the particle itself turns around above it.
    row = run(folder, p=(0, -.03925, 8.6171875), v=(0, 1, 31999588), radius=0,
              steps=4, dt=.0625, g=10000,
              mesh=[(-10, 0, 0, 10, 0, 0, 0, 10, 0, *((0, 0, 32000000)*3), 1, 0, 0)])[0]
    close(row[5], 32000212, 4)
    # A near-parallel panel sharing only a distant vertex leaves the
    # exposed rim of the first triangle 50 microns above the second.
    rim = (0, 0, 0, 100, 0, 0, 0, .01, 0, *([0]*9), 1, 0, 0)
    lower = (0, 0, 0, 100, 0, -.0001, 100, -.01, -.0001, *([0]*9), 1, 0, 0)
    row = run(folder, p=(50, -.00006, .0001), v=(0, 0, -.001), radius=.0001, mesh=[rim, lower])[0]
    close(row[5], .00028, 1e-7)
    # After the earlier rebound the collapsing surface is out of reach.
    row = run(folder, p=(0, 0, .16), v=(0, 0, -10), ceiling=.1,
              wall=((0, 500, -1, 0, 500, -1, 0, -500, 1), 0, 0, 0))[0]
    close(row[5], 10)
    # Simultaneous contacts on nearly parallel planes. The rising
    # face's remote vertex must not contribute a tangential displacement.
    stop = (0, -1, 0, 1, 1, 0, -1, 1, 0, *([0]*12))
    ramp = (1024, -2, .984375, -1024, -2, -1.015625, 0, 2, -.015625,
            *((0, 0, 1)*3), 0, 0, 0)
    rows = [run(folder, p=(0, 0, .015625), v=(0, 0, -1), radius=0, mesh=order)[0]
            for order in [(stop, ramp), (ramp, stop)]]
    assert rows[0] == rows[1]
    close(rows[0][2], .04-.015625)
    close(rows[0][3], -1/1024)
    # At rest and initially separating within sweep tolerance. Both
    # trajectories return to the sheet before the end of the interval.
    radius = struct.unpack("<f", struct.pack("<f", .01))[0]
    for vertical in (0, .08):
        x, _, z, vx, _, vz = run(folder, p=(0, 0, .010005), v=(1, 0, vertical),
                                  g=-9.81, wall=(0, .5, 0, 0))[0]
        assert radius <= z < .011 and abs(vz) < .1
        close(vx, 1)
    close(run(folder, p=(0, 0, .0100075), v=(1, 0, 0), wall=(0, 1, 0, 0),
              ceiling=.020015)[0][2], .0100075, 1e-8)
    # Boid 180, frame 298. Both pillar triangles see the rounded
    # centre 41 nm inside their shared rim, already departing.
    a, b = (1.17, 1, .350000024), (1.17, 1, 2.94999981)
    elastic = (*([0]*9), 1, 0, 0)
    pillar = ((*a, *b, 1.43, 1, b[2], *elastic), (1.17, -1, a[2], *b, *a, *elastic))
    row = run(folder, p=(1.15811288, 1.00164211, 2.50047445), v=(-.01, 0, 0),
              radius=.012, mesh=pillar)[0]
    close(row[0], 1.15811288-.0004, 2e-7)
    close(row[3], -.01)
    # The same rounding on a flat seam must keep the elastic return.
    a, b, c, d = [(1.17, y, z) for y, z in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    row = run(folder, p=(1.1578, 0, 0), v=(.01, 0, 0), radius=.012,
              mesh=[(*a, *b, *c, *elastic), (*a, *c, *d, *elastic)])[0]
    close(row[0], 1.1578, 2e-7)
    close(row[3], -.01)
    # Rain into a box corner, two steep troughs, a lift and a channel
    # closing to one diameter plus 20 micrometres.
    dead = (0,)*12
    box = [(0, -3, -3, 0, 3, -3, 0, 0, 3, *dead), (-3, 0, -3, 3, 0, -3, 0, 0, 3, *dead)]
    rain = [(.02+i*.01, .02+j*.01, .08+(i+j)*.01) for i in range(12) for j in range(12)]
    for row in run(folder, positions=rain, v=(-1, -1, -1), g=-10, wall=(0,)*4, dt=.3, mesh=box):
        assert math.dist(row, (.01, .01, .01, 0, 0, 0)) < 1e-6, row
    for slope in (2, 4):
        trough = [(0, -3, 0, 0, 3, 0, x, 0, slope, *dead) for x in (-1, 1)]
        rain = [(.005*(i-6), .01*j, .2+.01*j) for i in range(13) for j in range(12)]
        rows = run(folder, positions=rain, v=(0, 1, -1), g=-10, mesh=trough, dt=.35)
        for row, (_, y, _) in zip(rows, rain):
            assert math.dist(row, (0, y+.35, .01*math.hypot(1, slope), 0, 1, 0)) < 1e-5, row
    rain = [(i*.01, 0, .1+i*.002) for i in range(144)]
    for row in run(folder, positions=rain, wall=(1, 0, 0, 0), v=(0, 0, -1), dt=.3, g=-10):
        close(row[2], .31, 1e-6)
        close(row[5], 1)
    closing = [(x, -3, -3, x, 3, -3, x, 0, 3, *((-x/abs(x), 0, 0)*3), 0, 0, 0)
               for x in (-.21001, .21001)]
    rain = [(i*.002-.143, 0, 1) for i in range(144)]
    for row in run(folder, positions=rain, mesh=closing, v=(0, 0, -1), g=-10, dt=.2):
        assert abs(row[0]) < .0000101, row
        close(row[2], .6)
    # At the origin even a point has a finite settling time. The
    # tangent travels for the entire step after the rebounds decay.
    damped = (*([0]*9), .9, 0, 0)
    square = [(-10, -10, 0, 10, -10, 0, 10, 10, 0, *damped),
              (-10, -10, 0, 10, 10, 0, -10, 10, 0, *damped)]
    point = run(folder, p=(0, -1, .0001), v=(1, 0, -.01), radius=0,
                mesh=square, g=-10, dt=.2)[0]
    close(point[0], .2)
    close(point[2], 0, 1e-8)
    close(point[5], 0)
    # Repeated damped rebounds from the instanced burst used to leave
    # sub-ULP return times on Vulkan after the resting projection.
    settled = run(folder, p=(-.033762768, -.03759785, .76735121),
                  v=(-1.047061, -.6303729, .23159242), radius=.0454811, g=-9.81,
                  wall=(0, .45, .15, 0), frames=32)[0]
    close(settled[2], .0454811, 1e-6)
    close(settled[5], 0, 1e-6)
    # A point resting exactly on a sheet has no separation vector in the
    # next substep. The triangle still defines its supporting plane.
    point = run(folder, p=(0, 0, .015625), v=(0, 0, -1), steps=2, radius=0,
                wall=(0, 0, 0, 0))[0]
    assert point[2] == point[5] == 0
    # Opposing vertex velocities cancel at this witness. Their maximum
    # is a bound on closing speed, not the velocity of a supporting wall.
    tilted = run(folder, p=(0, 0, radius), wall=((.0001, .0001, -.0001), 0, 0, 0))[0]
    close(tilted[2], radius, 1e-8)
    close(tilted[5], 0, 1e-8)
    edge = run(folder, p=(0, -10, radius), wall=((.0001, -.0001, 0), 0, 0, 0))[0]
    close(edge[2], radius, 1e-8)
    close(edge[5], 0, 1e-8)
    retreat = run(folder, p=(0, -10, radius), wall=((0, 0, -200), 0, 0, 0))[0]
    assert retreat[5] == 0
    # Nearly collapsing support rotates rapidly late in the frame. A
    # tangent extrapolation would publish a centre inside the clearance.
    shrink = (0, 240, -10, 0, 240, -10, 0, -240, 10)
    for speed in (0, .01):
        run(folder, p=(0, 0, radius), v=(0, 0, speed), wall=(shrink, 0, 0, 0),
            refusal=b"increase subframes")
    # A boundary witness can become interior as the apex approaches.
    run(folder, p=(0, -10, radius), wall=((0, 0, 0, 0, 0, 0, 0, -480, 20), 0, 0, 0),
        refusal=b"increase subframes")
    for y, velocities in ((-10, (0, 0, 1)), (0, (200, 200, -.1, -200, 200, -.1, 0, -200, .1))):
        row = run(folder, p=(0, y, radius), v=(0, 0, .1), wall=(velocities, 0, 0, 0))[0]
        close(row[2], .014)
    # Stretch in y while rotating about x. The witness stays fixed and
    # the normal rotates at 1 rad/s, requiring a_n = radius, not the
    # maximum rate of approach of the distant vertices.
    stretch = (0, -10, -10, 0, -10, -10, 0, 10, 10)
    for r in (0, radius):
        row = run(folder, p=(0, 0, r), radius=r, wall=(stretch, 0, 0, 0))[0]
        close(row[5], .04*r, 1e-7)
    # Inelastic normal impact in the same channel must not launch the
    # particle into the opposite wall. A real small rebound must survive.
    for floor in (0, 8):
        row = run(folder, p=(0, 0, floor+.0100075), v=(0, 0, -1), floor=floor,
                  g=-9.81, wall=(0, 0, 0, 0), ceiling=floor+.020015)[0]
        close(row[2], floor+radius, 6e-7)
        close(row[5], 0)
    row = run(folder, p=(0, 0, radius), v=(0, 0, -.02), g=-9.81,
              wall=(0, 1, 0, 0), birth=1.975)[0]
    close(row[5], .02-.001*9.81)
    # A bird turns up from a wall that it would reach within Look Ahead, not from one that it wouldn't.
    near, far = (run(folder, mode=2, rule=4, target=(1, 0, 0), distance=ahead,
                     v=(1, 0, -1), p=(0, 0, .5), wall=(0, 0, 0, 0))[0][5] for ahead in (2, 0))
    assert near > far
    # At frame 32768 the native channel cannot distinguish these endpoints.
    run(folder, neighbors=[(0, 32768, 32768.001)], steps=1024, refusal=b"native cache")
    # A sticky wall holds a slow particle. A fast one gets off it, no faster than without.
    slow = run(folder, p=(0, 0, .0101), v=(0, 0, -.01), wall=(0, 1, 0, 10), frames=26)[0]
    close(slow[2], .01, 1e-5)
    assert 0 < run(folder, v=(0, 0, -100), wall=(0, 1, 0, 1))[0][5] <= 100
    # A Wind of 1 pushes a particle with 1 N. With Flow it ends up carrying it along at Strength over Flow.
    close(run(folder, wind=(2, 0, -1))[0][5], .08)
    close(run(folder, wind=(2, 4, -1), frames=50)[0][5], .5, 1e-2)
    # A positive clock can round to zero after substepping.
    frozen = run(folder, dt=2**-149, steps=4, p=(0, 0, .005), v=(0, 0, -1), wall=(0, 1, 0, 0))[0]
    close(frozen[2], .005)
    close(frozen[5], -1)
    # Wind flow opposes the approaching particle. After a resting contact,
    # the midpoint correction must not restore inward velocity.
    rest = run(folder, wind=(2, 1, -1), g=-9.81, p=(0, 0, .01), v=(0, 0, -1), wall=(0, 0, 0, 0))[0]
    close(rest[2], .01)
    close(rest[5], 0)
    # The incoming path stops before the narrow wind layer at the floor.
    for dt, drag in ((.04, 0), (.08, 1), (.08, 60)):
        flight = dict(p=(0, 0, .025), v=(0, 0, -1), wall=(0, 0, 0, 0), dt=dt, drag=drag)
        stopped = run(folder, wind=(200, 0, .007), **flight)[0]
        # Drag is a quadratic load carried through the rest of the step.
        # A field beyond the wall must have no effect on that trajectory.
        assert stopped == run(folder, **flight)[0]
        if not drag:
            close(stopped[2], .01)
            close(stopped[5], 0)
    # Gravity bends the incoming arc into the field at half the time to
    # impact. The launch tangent would still be outside its .022 m reach.
    hit = (math.sqrt(2.6)-1)/40
    curved = run(folder, wind=(10, 0, .022), g=-40, p=(0, 0, .03), v=(0, 0, -1),
                 wall=(0, 1, 0, 0))[0]
    close(curved[5], 1+30*hit-30*(.04-hit))
    # At a near-tangent hit the launch tangent enters the wind layer
    # before the swept midpoint. Only the latter can sample the field.
    flight = dict(p=(0, 0, .025), v=(0, 0, -1), wall=(0, 0, 0, 0), dt=.04, g=33)
    assert run(folder, wind=(200, 0, .012), **flight) == run(folder, **flight)
    assert run(folder, brownian=3, count=5000) == run(folder, brownian=3, count=5000)
    for frame, expected in ((1, 0), (3, 0), (5, 1.5625), (7, 5), (11, 10)):
        close(run(folder, mode=3, frames=frame, targets=[(0, .2, 0, 0), (1, 0, 10, 0)])[0][0], expected)
    for frame, vx in ((1, 3), (2, 3), (3, 3), (11, -2)):
        close(run(folder, mode=3, frames=frame, targets=[(0, .2, 0, 3), (1, 0, 10, -2)])[0][3], vx)
    # Birds. The unborn don't count. Away from who is too near, towards the flock, never faster than allowed.
    close(run(folder, mode=2, rule=0, neighbors=[(.05, 1.99, 52)])[0][3], 0)
    assert run(folder, mode=2, p=(0, 0, 1), rule=0, neighbors=[(-.05, 1, 50)])[0][3] > 0
    assert run(folder, mode=2, rule=1, neighbors=[(2, 1, 50), (1, 1, 50)])[0][3] > 0
    start, later = (run(folder, mode=2, frames=frames)[0][3] for frames in (2, 50))
    assert 0 < start < later <= 10+1e-3
    # Level Speed: half of the greatest, and level.
    cruise = run(folder, mode=2, rule=5, target=(.5, 1, 0), g=-9.81, v=(5, 0, 1), frames=50)[0]
    close(math.hypot(*cruise[3:]), 5, .05)
    assert abs(cruise[5]) < .25
    # Away from a threat, sideways if it comes from there. With Predict from where it will be.
    assert run(folder, mode=2, rule=3, target=(0, 10, 1), distance=0)[0][4] < 0
    assert run(folder, mode=2, rule=3, target=(0, 10, 1), velocity=(0, -20, 0))[0][4] > 0

    # The two vertical paths intersect in half a second. Their dodges must be opposite.
    pair = run(folder, mode=2, rule=4, target=(0, 1, 0), distance=1,
               positions=[(0, 0, 0), (0, 0, 1)], velocities=[(0, 0, 1), (0, 0, -1)])
    assert math.hypot(*pair[0][3:5]) > 0
    for k in (3, 4):
        close(pair[0][k], -pair[1][k])

    # Simulate a crash between the last file write and its index commit.
    run(folder, count=512, frames=8, brownian=.15, g=-9.8, v=(0, 0, -10), wall=(0, .6, .25, 0))
    source = folder/"input"
    source.write_bytes(struct.pack("<I", 0x5030343A)+source.read_bytes()[4:])
    cache = folder/"resume"
    command = [sys.argv[1], "--particles", source, cache]+sys.argv[2:]
    subprocess.run(command, check=True)
    expected = {p.name: p.read_bytes() for p in cache.iterdir()}
    assert expected["Physika_000004_00.bphys"][20] == 3
    index = cache/"checkpoint"
    index.write_bytes(expected["checkpoint"].splitlines(True)[0])
    (cache/"Physika_000000_00.bphys").write_bytes(b"partial")
    subprocess.run(command, check=True)
    assert expected == {p.name: p.read_bytes() for p in cache.iterdir()}
    index.write_bytes(b"".join(expected["checkpoint"].splitlines(True)[:6])+b"abc")
    (cache/"Physika_000005_00.bphys").write_bytes(b"partial")
    subprocess.run(command, check=True)
    assert expected == {p.name: p.read_bytes() for p in cache.iterdir()}
    # A changed seed must refuse, even when all frame files are intact.
    original = source.read_bytes()
    source.write_bytes(original[:16]+struct.pack("<I", 123)+original[20:])
    refused(command, b"Particle checkpoint differs or is damaged.", cache)
    source.write_bytes(original)
    (cache/"Physika_000002_00.bphys").write_bytes(b"corrupt")
    refused(command, b"Particle checkpoint differs or is damaged.", cache)
if plate_failed:
    sys.exit(1)
