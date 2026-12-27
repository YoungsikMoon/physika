# SPDX-License-Identifier: MIT OR Apache-2.0
"""Exercise the real device, from rest mesh through readback."""
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def solve(text, valid=True, remedy=None):
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/"scene", Path(tmp)/"frames"
        src.write_text(text)
        result = subprocess.run([sys.argv[1], src, dst], stderr=subprocess.PIPE if remedy else None)
        rc = result.returncode
        if remedy:
            assert remedy in result.stderr, result.stderr
        if rc == 77:
            sys.exit(rc)
        assert (rc == 0) == valid
        if valid:
            data = list(struct.iter_unpack("<3f", dst.read_bytes()))
            assert all(math.isfinite(x) for p in data for x in p)
            return data


# A triangle fan needs one distinct distance colour per spoke. Every
# vertex, including the 600-way hub, must follow the same free fall.
spokes = 600
fan = f"0 0 1 {spokes+1} 0 0 {spokes} 2 0 60 1\n"
fan += f"{spokes+1} 1 .01 .1 .5 .0001 0 0 0 0 0 0 -9 0 0 0\n"
fan += "0 0 0 0 0 0 0 0 1 1 1\n"
for i in range(spokes):
    angle = math.tau*i/spokes
    fan += f"{math.cos(angle)} {math.sin(angle)} 0 0 0 0 0 0 1 1 1\n"
fan += "".join(f"0 {i+1} {(i+1)%spokes+1}\n" for i in range(spokes))
fan += "0 0 0 0 0 -9\n"
fall = solve(fan)
assert len(fall) == 2*(spokes+1) and fall == solve(fan)
assert all(-.00251 < z < -.00124 for _, _, z in fall[spokes+1:])


# Translating a skew quad does not strain its short shear diagonal.
# Use gravity to observe the integration clock independently of x motion.
def skew_quad(vx, other):
    text = "0 0 1 4 0 0 2 2 0 60 2\n4 1 .01 .1 0 .0001 .0002 0 0 0 0 0 -9 0 0 0\n"
    for x, y, speed in [(-.5, 0, vx), (0, -.005, vx), (.5, 0, vx), (0, .005, other)]:
        text += f"{x} {y} 0 {speed} 0 0 0 0 1 1 1\n"
    return text + "Q 0 1 2 3 .01\n0 0 0 0 0 -9\n"


stationary = solve(skew_quad(0, 0))
translated = solve(skew_quad(3, 3))
shearing = solve(skew_quad(3, -3))
assert abs(translated[-1][0] - .05) < 1e-6
assert abs(translated[-1][2] - stationary[-1][2]) < 1e-7
# Opposing velocities do require finer steps, reducing gravity's overshoot.
assert shearing[-1][2] > translated[-1][2] + 1e-5


# A full pleat of a three-metre curtain, hung from the top edge. A
# structural projection near the pins used to lose its correction to
# later rows, leaving the yarn under half length in the first gust.
def hanging_pleat():
    cols, rows, frames = 15, 71, 80
    count = rows * cols
    panel = [f"{2.4*x/70} {.12*math.sin(math.tau*x/14)} {3.3-3*y/70}"
             for y in range(rows) for x in range(cols)]
    lines = [f"0 0 1 {count} 0 0 {2*(rows-1)*(cols-1)} {frames} 0 36 5",
             f"{count} .18 .00008 .08 .3 .004 .004 0 1 0 0 0 -9.81 150 0 0"]
    lines.extend(f"{p} 0 0 0 {int(i < cols)} 0 1 1 1" for i, p in enumerate(panel))
    cells = [i for i in range(count-cols) if i % cols != cols-1]
    lines.extend(f"{i} {i+cols} {i+1}" for i in cells)
    lines.extend(f"{i+1} {i+cols} {i+cols+1}" for i in cells)
    for k in range(1, frames):
        t = k / 36
        gust = min(1, t) * (1 + 9 * math.exp(-((t-2)/.35)**2))
        lines.append(f"0 {gust} 0 0 0 -9.81")
        lines.extend(panel[:cols])
    points = solve("\n".join(lines) + "\n")
    assert len(points) == count * frames
    shortest = min(math.dist(points[i], points[i+cols])
                   for start in range(0, len(points), count)
                   for i in range(start, start+count-cols))
    assert shortest > .5 * 3 / (rows-1), shortest


hanging_pleat()


# Two free panels start 8 mm apart and close by 2/3 mm per frame.
# The 1.5 mm bind spacing must not certify an empty walk at impact.
def closing_panels(bind):
    patch = [(0, 0), (.02, 0), (0, .02)]
    text = "0 0 1 6 0 0 2 16 0 60 2\n6 1 .01 .1 .5 .0005 .001 0 0 0 0 0 0 0 0 0\n"
    for i in (0, 1):
        for x, y in patch:
            text += f"{x} {y} {i*bind} 0 0 0 0 0 1 1 1\n"
    text += "0 1 2\n3 4 5\nX\n"
    for i in (0, 1):
        for x, y in patch:
            text += f"{x} {y} {i*.008} 0 0 {-i*.04}\n"
    return text + "0 0 0 0 0 0\n"*15


panels = solve(closing_panels(.0015))
assert len(panels) == 96 and panels == solve(closing_panels(.0015))
for frame in range(16):
    for j in range(3):
        i = frame*6+j
        gap = panels[i+3][2] - panels[i][2]
        assert abs(gap - max(.001, .008-frame*.04/60)) < 1e-7, (frame, gap)


# A continuation pose can be far from the bind origin. An untouched
# frame-zero sample must retain the authored float through localization.
assert solve("B2 1 1 1 0 1 30 10 50 0\n1 .001 0 0 0 0 0 0\n"
             "1024 0 0 1 0 0 0 0\n0 0 0\nX 1e-5 0 0 0 0 0\n") == [
                 struct.unpack("<3f", struct.pack("<3f", 1e-5, 0, 0))]

# A fixed plane clips the apex of a shallow tet. Separating the
# surface alone would push the apex through its pinned base.
solve("""B3 2 7 5 1 1 60 4 32 0
4 .001 0 0 0 0 0 0
3 .001 0 0
0 0 0 1 0 0
1 0 0 1 0 0
0 1 0 1 0 0
.3 .3 .0001 0 0 0
-1 -1 .00005
3 -1 .00005
-1 3 .00005
1 2 3
0 3 2
0 1 3
0 2 1
4 5 6
30000 .45 1000
0 1 2 3
""", valid=False, remedy=b"would move solid vertex")

# Tiny positive strength must leave a hard attachment hard. Its product
# with dt squared underflows in binary32 at this sampling rate.
assert solve("B2 1 1 1 0 2 1920 32 512 0\n1 .000001 0 0 0 0 0 0\n"
             "0 0 0 1 0 0 0 0\n0 0 0\nL 1\n0 4294967295 0 4294967295 0 0\n"
             "1e-37 0 0 0 0 0 0\n0 0 0 0 0 -9.81\n1e-37 0 0 0 0 0 0\n") == [(0, 0, 0)] * 2


# A welded B2 singleton has one shared point, despite three index slots.
assert solve("""B2 2 2 2 0 2 30 10 50 0
1 .001 0 0 0 0 0 0
1 .001 0 0
0 0 0 1 0 0 0 0
0 0 0
0 0 0
1 1 1
L 1
0 1 1 4294967295 0 0
1 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0
0 0 0
1 0 0 0 0 0 0
""") == [(0, 0, 0)] * 4


# Touching free layers fall together until the lower one is projected
# onto the support. Even when both hit that support in the same sweep,
# each interface must retain its own clearance (within float precision).
patch = [(0, 0), (.1, 0), (0, .1)]
gap = 80e-6
for middle, upper, speed in (
    (1, 1, 0), (.001, .001, .019132645464297764), (.002, .1, 6.508486474012067),
    (.001, .05, 1), (.005, 5, 10), (.001, 100, .1),
):
    stack = "0 0 3 9 0 0 3 5 0 720 1\n"
    for density in (1, middle, upper):
        stack += f"3 {density} .001 .1 0 {gap/2} 0 0 0 0 0 0 -9.81 0 0 0\n"
    for i in range(3):
        for x, y in patch:
            stack += f"{x} {y} {i*gap} 0 0 0 {int(i == 0)} 0 1 1 1\n"
    stack += "0 1 2\n3 4 5\n6 7 8\n"
    for tick in range(1, 5):
        stack += "0 0 0 0 0 -9.81\n"*3 + "".join(f"{x} {y} {speed*tick/720}\n" for x, y in patch)
    points = solve(stack)
    assert len(points) == 45
    for tick in range(1, 5):
        layer = points[9*tick:9*tick+9]
        assert all(layer[i+3][2] - layer[i][2] >= gap - 1e-7 for i in range(6)), (middle, upper, speed, tick, layer)
    assert all(abs(p[2] - (speed*4/720 + 2*gap)) < 1e-6 for p in points[-3:]), points[-3:]


# A single upper triangle spans two mobile patches. Lift just one and
# withdraw the tool. Face order must not hide either patch's reaction.
halves = [[(0, 0), (.049, 0), (0, .1)], [(.051, 0), (.1, 0), (.051, .049)]]
for side, tool in enumerate(halves):
    traces = []
    for middle in ("3 4 5\n6 7 8\n", "6 7 8\n3 4 5\n"):
        stack = "0 0 3 12 0 0 4 3 0 720 1\n"
        for count in (3, 6, 3):
            stack += f"{count} .001 .001 .1 0 .00004 0 0 0 0 0 0 0 0 0 0\n"
        for i, vertices in enumerate((tool, halves[0]+halves[1], patch)):
            for x, y in vertices:
                stack += f"{x} {y} {i*gap} 0 0 0 {int(i == 0)} 0 1 1 1\n"
        stack += "0 1 2\n" + middle + "9 10 11\n"
        for z in (.00005, 0):
            stack += "0 0 0 0 0 0\n"*3 + "".join(f"{x} {y} {z}\n" for x, y in tool)
        points = solve(stack)
        trace = []
        for tick in (1, 2):
            layer = points[12*tick:12*tick+12]
            for corner, below in enumerate((3, 7, 5)):
                height = layer[9+corner][2]
                assert height - layer[below][2] >= gap - 1e-7, layer
                if (corner == 1) == side:
                    assert height - layer[corner][2] >= 2*gap - 1e-7, layer
                trace.append(height)
        traces.append(trace)
    assert max(abs(a-b) for a, b in zip(*traces)) < 1e-7, traces


# The tip of a mobile panel pierces another mobile sheet. There is
# no authored side and no force. Contact must not move either sheet.
crossed = """0 0 2 6 0 0 2 3 0 60 1
3 .001 .001 .1 0 .00004 0 0 0 0 0 0 0 0 0 0
3 .001 .001 .1 0 .00004 0 0 0 0 0 0 0 0 0 0
-.1 0 .02 0 0 0 0 0 1 1 1
.1 0 .02 0 0 0 0 0 1 1 1
0 .1 -.01 0 0 0 0 0 1 1 1
-1 -1 0 0 0 0 0 0 1 1 1
1 -1 0 0 0 0 0 0 1 1 1
0 2 0 0 0 0 0 0 1 1 1
0 1 2
3 4 5
""" + "0 0 0 0 0 0\n"*4
still = solve(crossed, remedy=b"Frame 3. Check cloth for clipping")
assert still[:6]*3 == still and abs(still[2][2]+.01) < 1e-7, still


# Refine only the submerged edge of a planar panel. Most of its material
# is above the pinned sheet in both meshes, even with 17 vertices below.
for count in (1, 16):
    panel = [(-.1, 0, .02), (.1, 0, .02), (0, .1, -.01)]
    panel += [(i*.01/count, .1, -.01) for i in range(1, count+1)]
    body = [(-1, -1, 0), (1, -1, 0), (0, 2, 0)]
    n = len(panel)
    scene = f"0 0 2 {n+3} 0 0 {2+count} 2 0 720 1\n"
    for m in (n, 3):
        scene += f"{m} .001 .001 .1 0 .00004 0 0 0 0 0 0 0 0 0 0\n"
    for i, (x, y, z) in enumerate(panel+body):
        scene += f"{x} {y} {z} 0 0 0 {int(i >= n)} 0 1 1 1\n"
    scene += "0 1 2\n" + "".join(f"1 {j+1} {j}\n" for j in range(2, n-1)) + f"{n} {n+1} {n+2}\n"
    scene += "0 0 0 0 0 0\n"*2 + "".join(f"{x} {y} {z}\n" for x, y, z in body)
    repaired = solve(scene)[:n+3]
    assert repaired[n:] == body and min(z for _, _, z in repaired[:n]) > 0, repaired
    for i, j in [(0, 1), (0, 2)] + [(1, k) for k in range(2, n)]:
        strain = math.dist(repaired[i], repaired[j]) / math.dist(panel[i], panel[j]) - 1
        assert abs(strain) < .05, strain


# A sidewall hits the upper patch at the same time as a lift through
# the middle patch. On withdrawal the free layer keeps the lift speed.
wall = [(-gap, -.1, 2*gap), (-gap, .2, 2*gap), (-gap, 0, .1)]
stack = "0 0 4 12 0 0 4 3 0 720 1\n" + "3 .001 .001 .1 0 .00004 0 0 0 0 0 0 0 0 0 0\n"*4
for i in range(3):
    for x, y in patch:
        stack += f"{x} {y} {gap*i} 0 0 0 {int(i == 0)} 0 1 1 1\n"
for x, y, z in wall:
    stack += f"{x} {y} {z} 0 0 0 1 0 1 1 1\n"
stack += "0 1 2\n3 4 5\n6 7 8\n9 10 11\n"
for lift in (.00003, 0):
    stack += "0 0 0 0 0 0\n"*4
    stack += "".join(f"{x} {y} {lift}\n" for x, y in patch)
    stack += "".join(f"{x+.00002} {y} {z}\n" for x, y, z in wall)
points = solve(stack)
assert all(points[j][0] >= .00002-1e-7 for j in (18, 20)), points
assert all(abs(z - (2*gap+.00006)) < 1e-7 for _, _, z in points[30:33]), points


# Opening along the normal still leaves a reaction if the support
# catches up. Sliding entirely off the same patch must release it.
for offset, vx, vz, expected in ((0, 0, .02, .00021), (.099999, 1, 0, .00016)):
    slide = "0 0 3 9 0 0 3 2 0 720 1\n" + "3 1 .001 .1 0 .00004 0 0 0 0 0 0 0 0 0 0\n"*3
    for i in range(3):
        for x, y in patch:
            u, dx, dz = (x + offset, vx, vz) if i == 2 else (x, 0, 0)
            slide += f"{u} {y} {i*gap} {dx} 0 {dz} {int(i == 0)} 0 1 1 1\n"
    slide += "0 1 2\n3 4 5\n6 7 8\n" + "0 0 0 0 0 0\n"*3
    slide += "".join(f"{x} {y} .00005\n" for x, y in patch)
    layer = solve(slide)[-3:]
    assert all(abs(z - expected) < 1e-7 for _, _, z in layer), layer


# Only one edge touches the middle sheet. Its far corner is clear
# even after the lift. The supported edge must carry the upper layer.
tilted = "0 0 3 9 0 0 3 2 0 720 1\n" + "3 1 .001 .1 0 .00004 0 0 0 0 0 0 0 0 0 0\n"*3
for i in range(3):
    for x, y in patch:
        z = i*gap + (.002*y if i == 2 else 0)
        tilted += f"{x} {y} {z} 0 0 0 {int(i == 0)} 0 1 1 1\n"
tilted += "0 1 2\n3 4 5\n6 7 8\n" + "0 0 0 0 0 0\n"*3
tilted += "".join(f"{x} {y} .00005\n" for x, y in patch)
layer = solve(tilted)[-9:]
assert all(abs(layer[i+3][2] - layer[i][2] - gap) < 1e-7 for i in (3, 4)), layer
assert abs(layer[8][2] - .00036) < 1e-7, layer


# An 8:1 oblique lift carries the middle edge sideways. Closest
# approach is height*8/sqrt(65), straddling the 550 micrometre shell.
# Rotate the setup to exercise overlapping AABBs.
def rotated(x, y, z):
    return .8*x + .6*z, y, .8*z - .6*x


def wedge(travel):
    u = (travel - .00055) / math.sqrt(65)
    return [rotated(8*u-v, y, u+8*v) for y, v in ((-.3, -.0125), (.3, -.0125), (0, .025))]


rim = [(0, -.05), (.1, 0), (0, .05)]
middle = [rotated(x, y, 0) for x, y in rim]
for height in (.000558, .000553):
    upper = [rotated(x, y, height + .2*x) for x, y in rim]
    oblique = "0 0 3 9 0 0 3 2 0 720 1\n"
    for radius in (.00005, .0005, .00005):
        oblique += f"3 1 .001 .1 0 {radius} 0 0 0 0 0 0 0 0 0 0\n"
    for i, (x, y, z) in enumerate(wedge(0) + middle + upper):
        oblique += f"{x} {y} {z} 0 0 0 {int(i < 3)} 0 1 1 1\n"
    oblique += "0 1 2\n3 4 5\n6 7 8\n" + "0 0 0 0 0 0\n"*3
    oblique += "".join(f"{x} {y} {z}\n" for x, y, z in wedge(.00008))
    layer = solve(oblique)[-9:]
    assert math.dist(layer[3], middle[0]) > .000079, layer
    if height == .000558:
        assert all(math.dist(a, b) < 1e-7 for a, b in zip(layer[6:], upper)), layer
    else:
        for i in (0, 2):
            assert abs(math.dist(layer[3+i], layer[6+i]) - .00055) < 1e-7, layer


# Equal impacts on opposite sides of a free patch cancel. A one-sided
# solve moves the middle patch 5 mm into its neighbour, then crosses it.
# Check the next sweep too, so a leftover normal impulse cannot hide.
squeeze = "0 0 3 9 0 0 3 3 0 720 1\n" + "3 1 .001 .1 0 .005 0 0 0 0 0 0 0 0 0 0\n"*3
for side in (-1, 0, 1):
    for x, y in patch:
        squeeze += f"{x} {y} {side*.01} 0 0 {-side*7.2} 0 0 1 1 1\n"
squeeze += "0 1 2\n3 4 5\n6 7 8\n" + "0 0 0 0 0 0\n"*6
points = solve(squeeze)
for tick in (1, 2):
    for i in range(9*tick, 9*tick+3):
        low, mid, high = (points[i+k][2] for k in (0, 3, 6))
        assert low < mid < high and abs(mid) < 1e-6 and abs(low+high) < 1e-6, (low, mid, high)


# Opposing impacts within ONE sheet. The outer patches drive the inner
# two together. Stopping the position correction alone leaves the inner
# pair closing on the next step. Check order, momentum and recovery.
def fold_impact(width=1, pin=False):
    folds = "0 0 1 12 0 0 4 60 0 720 1\n12 1 .001 .1 0 .005 .01 0 0 0 0 0 0 0 0 0\n"
    for layer, speed in enumerate((8, 0, 0, -8)):
        side = width if layer == 1 else 1
        for x, y in ((0, 0), (side, 0), (0, side)):
            fixed = int(pin and layer == 1 and x == y == 0)
            folds += f"{x} {y} {layer*.01} 0 0 {speed} {fixed} 0 1 1 1\n"
    folds += "0 1 2\n3 4 5\n6 7 8\n9 10 11\n"
    return solve(folds + ("0 0 0 0 0 0\n" + ("0 0 .01\n" if pin else ""))*59)


points = fold_impact()
for tick in range(60):
    for corner in range(3):
        z = [points[12*tick + 3*j + corner][2] for j in range(4)]
        assert abs(sum(z) / 4 - .015) < 1e-6, (tick, z)
        assert min(b-a for a, b in zip(z, z[1:])) > (0 if tick < 59 else .0099), (tick, z)


# A small opposing patch covers only the origin. The distant tips
# must move freely through its plane while the near tip is held.
points = fold_impact(width=.1)
assert points[24+6][2] > .015 > points[24+7][2]
assert points[24+8][2] < .015

# One pin on the opposing patch must not disable the impulse at its
# free corners. The pinned corner stays still as the faces separate.
points = fold_impact(pin=True)
assert abs(points[24+3][2] - .01) < 1e-7
for corner in (1, 2):
    assert points[24+6+corner][2] > points[24+3+corner][2]


# Touching folds in free fall have no normal approach. A frozen support
# speed would let the top layer resist gravity between contact sweeps.
def falling_layers(count):
    scene = f"0 0 1 {4*count} 0 0 {2*count} 61 0 120 12\n"
    scene += f"{4*count} .14 4e-7 4 0 .0015 .003 0 0 0 0 0 -9.81 0 0 0\n"
    for layer in range(count):
        for x, y in ((0, 0), (.015, 0), (.015, .015), (0, .015)):
            scene += f"{x} {y} {layer*.003} 0 0 0 0 0 1 1 .0004\n"
    for j in range(0, 4*count, 4):
        scene += f"Q {j} {j+1} {j+2} {j+3} .0002\n"
    return solve(scene + "0 0 0 0 0 -9.81\n"*60)


single = falling_layers(1)
for layers in (2, 3):
    for i, (_, _, z) in enumerate(falling_layers(layers)):
        tick, vertex = divmod(i, 4*layers)
        expected = single[4*tick+vertex%4][2] + .003*(vertex//4)
        assert abs(z-expected) < 2e-6, (layers, tick, vertex, z, expected)


# An oblique mobile patch strikes a supported corner on the second tick.
# Its unit normal is (.6, 0, -.8). Simply removing the downward correction
# would retain only 36% of the corner's share of the required separation.
floor_patch = [(-1, -1, 0), (2, -1, 0), (-1, 2, 0)]
supported = [(0, 0, .01), (.1, -.05, .01), (.1, .05, .01)]
striker = [(x, y, .029 + .75*x) for x, y in ((-.01, -.1), (.096, 0), (-.01, .1))]


def strike(lower, upper, mass, vx, vz, friction):
    impact = "0 0 3 9 0 0 3 3 0 720 1\n"
    for density in (1, .05, mass):
        impact += f"3 {density} .001 .1 {friction} .005 0 0 0 0 0 0 -9.81 0 0 0\n"
    for i, triangle in enumerate((floor_patch, lower, upper)):
        for x, y, z in triangle:
            impact += f"{x} {y} {z} {vx if i == 2 else 0} 0 {vz if i == 2 else 0} {int(i == 0)} 0 1 1 1\n"
    impact += "0 1 2\n3 4 5\n6 7 8\n"
    impact += ("0 0 0 0 0 -9.81\n"*3 + "".join(f"{x} {y} {z}\n" for x, y, z in floor_patch))*2
    return solve(impact)[-9:]


for mass in (.05, .5, 5, 50, 500):
    # Equal normal travel. Sliding friction must not undo separation.
    for vx, vz, friction in ((0, -3, 0), (-1, -3.75, 1)):
        final = strike(supported, striker, mass, vx, vz, friction)
        x, _, z = final[3]
        for u, _, w in final[6:]:
            separation = .6*(x-u) - .8*(z-w)
            assert abs(z - .01) < 1e-6 and abs(separation - .01) < 1e-6, (mass, final)


# A shallow ramp has two supported corners and a free third corner.
# The striker hits halfway across it. Equal nodal masses and half the
# target mobility give the striker 2/3 of the correction. Allow for the
# small tilt and second-tick sag of the unsupported end.
ramp = [(0, 0, .01), (.1, 0, .012), (0, .1, .01)]
tip = [(.05, .02, .027), (.15, .02, .077), (.05, .12, .077)]
final = strike(ramp, tip, .05*math.sqrt(1.0004/1.5), 0, -3, 0)
free_z = .027 - 6/720 - 3*9.81/720**2
share = (final[6][2] - free_z) / (.011 + .01 - free_z)
assert abs(share - 2/3) < .02, (share, final)


# Imported cloth must run on a CPU-only host, including a restart with a
# different worker count. The patches travel twice the distance to the
# floor in a single contact interval.
def imported(count):
    n = 3*count
    text = f"0 0 2 {n+3} 0 0 {count+1} 4 0 30 5\n"
    text += f"{n} 2 .00008 .08 .5 .006 .01 .5 0 0 0 0 0 0 0 0\n"
    text += "3 1 1 1 .5 .004 0 0 0 0 0 0 0 0 1 0\n"
    for i in range(count):
        for x,y in [(0,0), (.2,0), (0,.2)]:
            text += f"{i+x} {y} .05 0 0 -15 0 0 1 1 1\n"
    floor = [(-2,-2), (2*count+4,-2), (-2,4)]
    for x,y in floor:
        text += f"{x} {y} 0 0 0 0 1 0 1 1 1\n"
    text += "".join(f"{i} {i+1} {i+2}\n" for i in range(0,n+3,3))
    text += ("0 0 0 0 0 0 0 0 0 0 0 0\n" + "".join(f"{x} {y} 0\n" for x,y in floor))*3
    return text


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = root/"input"
    # Leave moving triangles in the final partial range. Their through-hits
    # must be processed even when several workers finish ahead of them.
    patches = 259
    vertices = 3 * (patches + 1)

    def bake(name, tick, threads):
        raw = root/name
        result = subprocess.run([sys.argv[1], src, raw, root/(name+"-restart"), str(tick), str(threads)],
                                capture_output=True, check=True)
        assert b"Slang CPU" in result.stderr
        return raw.read_bytes()

    # The tip opens under its own velocity and falls back under gravity.
    # A restart while clear must keep the newly acquired side.
    rising = crossed.splitlines()
    rising[0] = "0 0 2 6 0 0 2 7 0 60 5"
    for i in (3, 4, 5):
        row = rising[i].split()
        row[5] = "1.5"
        rising[i] = " ".join(row)
    src.write_text("\n".join(rising[:11])+"\n"+"0 0 0 0 0 -60\n0 0 0 0 0 0\n"*6)
    full = bake("opening", 6, 1)
    assert bake("opening-split", 2, 1) == full[:3*6*12]
    assert bake("opening-split", 6, 2) == full
    points = list(struct.iter_unpack("<3f", full))
    assert points[8][2] > .006
    for i in range(6, len(points), 6):
        assert points[i+2][2] > max(z for _, _, z in points[i+3:i+6])

    # Translate one metre of yarn at 2699 m/s. Travel asks for 600
    # sweeps. Gravity's semi-implicit error independently counts them.
    fast = ("0 0 1 3 0 0 1 3 0 30 5\n3 1 .00001 .08 .5 .006 .003 0 0 0 0 0 0 0 0 0\n"
            + "".join(f"{x} {y} 0 2699 0 0 0 0 1 1 1\n" for x,y in ((0,0),(1,0),(0,1)))
            + "0 1 2\n" + "0 0 0 0 0 -9.81\n"*2)
    src.write_text(fast)
    reference = bake("fast", 2, 1)
    z = struct.unpack_from("<f", reference, 3*12+8)[0]
    assert abs(z + 9.81 * 601 / (2 * 600 * 30**2)) < 1e-7, z
    assert bake("fast-split", 1, 2) == reference[:6*12]
    assert bake("fast-split", 2, 4) == reference
    # Two sides of a free strip pull apart while translating along Z.
    # Repeatedly launching the overstretched middle rows folds the strip
    # back on itself. Internal impulses must preserve its centre of mass.
    strip = ("0 0 1 10 0 0 8 2 0 30 5\n10 100 4e-7 .08 .5 .006 .003 0 0 0 0 0 0 -1 0 0\n"
             + "".join(f"{x} {y} 0 {-2699 if x < 2 else 2699*2/3} 0 30 0 0 1 1 1\n"
                       for x in range(5) for y in (0, 1))
             + "".join(f"Q {i} {i+2} {i+3} {i+1} .0001\n" for i in range(0, 8, 2))
             + "0 0 0 0 0 0\n")
    end = solve(strip)[-10:]
    for axis, target in enumerate((2, .5, 1)):
        assert abs(sum(v[axis] for v in end)/10 - target) < 1e-4, end
    assert all(end[i+2][0] - end[i][0] > .9 for i in range(8)), end
    # The accelerated trial needs more sweeps at exit. Replay at the
    # measured rate, or reject before publishing an unresolvable frame.
    accelerated = fast.replace("0 0 0 0 0 -9.81", "0 0 0 9000 0 -9.81")
    replay = solve(accelerated)
    assert replay == solve(accelerated)
    # 300 m/s gained across the frame raises the demand to 667.
    assert abs(replay[3][2] + 9.81 * 668 / (2 * 667 * 30**2)) < 1e-7
    # A single long frame fits, but there is no room to repeat its
    # 8,445 sweeps at a still finer rate in the same frame budget.
    solve(fast.replace("2699", "38000"))
    solve(accelerated.replace("2699", "38000"), False, b"repeated attempts")
    impulse = accelerated.replace("9000", "3000000")
    # At sweep 96 the first poll beyond one whole yarn per sweep
    # asks for 4156. Waiting until frame end would report over 22000.
    solve(impulse, False, b"(4156 ")
    # At 601 sweeps the whole-yarn boundary is 4006 2/3. A demand
    # of 4006.4 at sweep 96 must reach the next poll at 112.
    boundary = impulse.replace("2699", "2701").replace("3000000", "2878752")
    solve(boundary, False, b"(4575 ")
    # A distant free sphere switches on rigid coupling without changing
    # the cloth trajectory. The guard must still run at the same sweep.
    sphere = struct.pack("<4I3df", 2, 2, 1, 0, -1, -1, -1, .1).hex()
    rigid = f"R 1 0 0 0 1 0 {sphere} 0 1 0 1 0 0 0 0 10 0 0 0 1 0 0 0 0 0 0\n"
    solve(impulse.replace("0 1 2\n", "0 1 2\n"+rigid), False, b"(4156 ")
    # A launch from rest starts on the ordinary material schedule.
    # Detect whole-yarn travel at the first poll, before the frame
    # exceeds the absolute budget at the end of the step.
    last = impulse.replace("2699", "0").replace("1 3 0 30 5", "1 2 0 30 5")
    last = last.rsplit("\n", 2)[0]+"\n"
    solve(last, False, b"(14815 ")
    # The ordinary predictor uses only 24 steps. Demand 200 fits
    # the material clock even if it exceeds that coarse estimate.
    solve(last.replace("3000000", "27000"))
    # At sweep 16 demand is 2469. The final sweep reaches 3704,
    # beyond one yarn even on the full 512-step material clock.
    solve(last.replace("3000000", "500000"), False, b"(3704 ")
    solve(fast.replace("2699", "90000"), False, b"Slow the motion")

    # Enough hinge rows to favor NVIDIA, but the bending spectrum of
    # this pinned sheet is outside the single-precision recurrence.
    side = 32
    stiff = f"0 0 1 {side**2} 0 0 {2*(side-1)**2} 2 0 30 5\n"
    stiff += f"{side**2} 1 .00008 1e-12 .5 .001 0 0 0 0 0 0 0 0 0 0\n"
    for i in range(side**2):
        stiff += f"{i%side} {i//side} 0 0 0 0 {int(i==0)} 0 1 1 1\n"
    for y in range(side-1):
        for x in range(side-1):
            i = y*side+x
            stiff += f"Q {i} {i+1} {i+side+1} {i+side} .0001\n"
    src.write_text(stiff + "0 0 0 0 0 0\n0 0 0\n")
    flat = bake("stiff", 1, 4)
    assert flat[:12*side**2] == flat[12*side**2:]

    # Exercise partial contact groups and the host cutoffs for prediction,
    # bounds, response and independent edge colours (one floor face).
    for faces in (53, 54, 63, 64, 65, 85, 86, 95, 96, 97, 159, 160, 192, 193):
        src.write_text(imported(faces - 1))
        serial = bake(f"serial{faces}", 3, 1)
        for threads in (2, 3, 32):
            assert bake(f"parallel{faces}-{threads}", 3, threads) == serial, (faces, threads)
    src.write_text(imported(patches))
    reference = bake("one", 3, 1)
    assert bake("split", 1, 4) == reference[:2*vertices*12]
    assert bake("split", 3, 2) == reference
    assert bake("full", 3, 8) == reference
    points = list(struct.iter_unpack("<3f", reference))
    assert len(points) == 4*vertices
    for i in range(vertices, len(points), vertices):
        assert min(z for _,_,z in points[i:i+vertices-3]) > .009
        assert points[i+vertices-3:i+vertices] == points[vertices-3:vertices]

    # A single sheet with two disconnected triangles. Early sweeps
    # have spare clearance, then the mobile triangle reaches the pinned
    # one. A restart after tick one has no cached rest separation.
    scene = "0 0 1 6 0 0 2 9 0 30 5\n6 1 .00001 .08 .5 .006 .01 .5 0 0 0 0 0 0 0 0\n"
    for fixed in (0, 1):
        for x, y in ((0, 0), (1, 0), (0, 1)):
            scene += f"{x} {y} {0 if fixed else .15} 0 0 {fixed-1} {fixed} 0 1 1 1\n"
    src.write_text(scene + "0 1 2\n3 4 5\n" + "0 0 0 0 0 0\n0 0 0\n1 0 0\n0 1 0\n"*8)
    full = bake("approach", 8, 4)
    assert bake("resume", 1, 1) == full[:2*6*12]
    assert bake("resume", 8, 2) == full
    assert all(.009 <= z <= .012 for x, y, z in list(struct.iter_unpack("<3f", full))[-6:-3])

# Soft Body point, segment and face queries against a tiny prescribed
# triangle. Segment endpoints and the face perimeter miss it entirely.
def drop(points, query):
    n = len(points)
    text = f"B2 2 {n+3} 2 0 5 10 10 300 0\n{n} .001 0 0 0 0 0 0\n3 .005 0 0\n"
    text += "".join(f"{a} {b} .08 1 0 0 0 0\n" for a,b in points)
    floor = "-.1 -.1 0\n.1 -.1 0\n0 .1 0\n"
    text += floor + f"{query}\n{n} {n+1} {n+2}\n"
    return text + ("0 0 0 0 0 -9.81 0 0 0 0 0 0\n" + floor)*4


for points, query in [([(0,0)], "0 0 0"), ([(-1,0),(1,0)], "0 1 1"),
                      ([(-1,-1),(1,-1),(0,1)], "0 1 2")]:
    shot = drop(points, query)
    result = solve(shot)
    assert min(z for i,(_,_,z) in enumerate(result) if i % (len(points)+3) < len(points)) > 0, result
    assert result == solve(shot)


# Swing the driven half through 0.7 radians. The free half should
# follow it elastically or retain the signed crease after settling.
def fold(law, direction):
    src="0 0 1 4 0 0 2 81 0 60 4\n4 .18 .0001 .05 0 .001 0 0 0 0 0 0 0 1 0 10\n"+law
    for x,y,pin in [(0,0,1),(1,0,1),(.5,1,1),(.5,-1,0)]:
        src+=f"{x} {y} 0 0 0 0 {pin} 0 1 1 1\n"
    src+='0 1 2\n1 0 3\n'
    for i in range(1,81):
        a=direction*.7*min(i/4,1)
        src+=f"0 0 0 0 0 0\n0 0 0\n1 0 0\n.5 {math.cos(a)} {math.sin(a)}\n"
    return src


for direction in (-1, 1):
    elastic = solve(fold("", direction))[-1]
    creased = solve(fold("Y .05 .1\n", direction))[-1]
    assert abs(elastic[2] + direction * math.sin(.7)) < .002
    assert -.24 < direction * creased[2] < -.16
    mixed = solve("M1 1 0 0\n" + fold("Y .05 .1\n", direction))[-1]
    assert math.dist(mixed, creased) < 1e-5


# A touching point can separate along the prescribed triangle normal.
touch = drop([(0,0)], "0 0 0").replace(".08 1 ", "0 1 ")
floor = "-.1 -.1 0\n.1 -.1 0\n0 .1 0\n"
head, tail = touch.split(floor, 1)
solve(touch, False, b"Initial overlap")
solve(head + floor + tail.replace(floor, floor.replace(" 0\n", " -.1\n")))


def pair(plastic=0, mass=1, damping=0, k=1000):
    return (f"B2 1 2 1 1 31 30 12 100 {plastic}\n2 .001 0 0 0 0 0 0\n"
            f"0 0 0 1 1 0 0 0\n1 0 0 {mass} 0 0 0 0\n0 1 1\n0 1 .7 {k} {k} {damping} 1\n" +
            "".join(f"0 0 0 0 0 0 {min(i,8)*.01} 0 0\n" for i in range(1,31)))


assert solve(pair(mass=2))[3][0] > solve(pair())[3][0]
assert solve(pair(k=0, damping=10))[3][0] > solve(pair(k=0))[3][0]
assert solve(pair(.6)) != solve(pair())
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = root/"input"
    src.write_text(pair(.6))
    full = bake("full", 30, 1)
    assert bake("split", 7, 4) == full[:8*24]
    assert bake("split", 30, 2) == full

def pulse(rate, plastic):
    # Each frame covers an integral number of fixed elastic steps.
    text = (f"B2 1 2 1 1 {rate+1} {rate} {360//rate} 100 {plastic}\n2 .001 0 0 0 0 0 0\n"
            "0 0 0 1 1 0 0 0\n1 0 0 1 0 0 0 0\n0 1 1\n0 1 1 10000 10000 10 1\n")
    for i in range(rate):
        text += f"0 0 0 {1100 if i<rate//30 else 0} 0 0 0 0 0\n"
    return solve(text)[1::2]


# Same force pulse, 360 Hz elastic clock and two output cadences.
assert pulse(30, .6) == pulse(60, .6)[::2]
assert pulse(30, .6)[-1][0] > 1.1 and abs(pulse(30, 0)[-1][0]-1) < 1e-5

# A Soft Body weld breaks before the checkpoint. On restart the same
# constraint stays disabled, including when the prescribed load goes away.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = root/"input"
    lines = pair().splitlines()
    text = "\n".join(lines[:6]) + "\nL 1\n1 4294967295 1 4294967295 .001 0\n"
    text += "1 0 10 0 1 0 0\n"
    for frame, line in enumerate(lines[6:], 1):
        text += line + f"\n1 0 10 0 {1 + .01*min(frame, 10)} 0 0\n"
    src.write_text(text)
    full = bake("linked", 30, 1)
    events = (root/"linked-restart"/"constraints.txt").read_bytes()
    assert events.startswith(b"0 2 ")
    assert bake("linked-split", 12, 4) == full[:13*24]
    assert bake("linked-split", 30, 2) == full
    assert (root/"linked-split-restart"/"constraints.txt").read_bytes() == events


# Substeps much smaller than a world-coordinate ULP still accumulate.
fall = ("B2 1 1 1 0 11 30 256 512 0\n1 .000001 0 0 0 0 0 0\n"
        "0 0 10000 1 0 0 0 0\n0 0 0\n" + "0 0 0 0 0 -9.81\n"*10)
assert abs(10000-solve(fall)[-1][2]-9.81/18) < .001
for mass in (.001, .009998, .009999, .01, .010001):
    assert solve(fall.replace("10000 1 ", f"10000 {mass} ")) == solve(fall)
solve(fall.replace("10000 1 ", "10000 0 "), False, b"positive mass")

# Free translation without a contact surface needs no collision sweeps.
flight = ("B2 1 2 1 1 3 30 1 512 0\n2 .001 0 0 0 0 0 0\n"
          "0 0 0 1 0 0 0 0\n.001 0 0 1 0 0 0 0\n0 1 1\n0 1 .001 10 10 0 1\n"
          + "0 0 0 0 0 100\n"*2)
assert abs(solve(flight)[-1][2] - 1/3) < 1e-6

# The integral of the radial spring force bounds the kinetic energy
# even at deep overlap. Damping cannot shift the centre of mass.
for damping in (0, 7.9):
    balls = ("B2 1 2 2 0 6 30 10 512 0\n"
             f"2 .000001 0 0 0 0 500 {damping}\n"
             "0 0 0 1 0 0 0 .5\n.001 0 0 100 0 0 0 .5\n0 0 0\n1 1 1\n"
             + "0 0 0 0 0 0\n"*5)
    points = solve(balls)
    potential = 500*(math.log(1000)-1.5+.002-.0000005)
    assert points[2][0] < 0
    for i in range(2, len(points), 2):
        a, b = points[i][0], points[i+1][0]
        assert abs(a+100*(b-.001)) < .001
        assert 450*((a-points[i-2][0])**2+100*(b-points[i-1][0])**2) <= potential*1.01


# The remaining compression is smaller than one ULP of the radius.
for r, gap, stiffness in ((2**-25, 2**-25, 512), (.5, .99, 1e38)):
    stiff = (f"B2 1 2 2 0 2 1 1 512 0\n2 .000001 0 0 0 0 {stiffness} 0\n"
             f"0 0 0 1 0 0 0 {r}\n{gap} 0 0 1 0 0 0 {r}\n0 0 0\n1 1 1\n0 0 0 0 0 0\n")
    opened = solve(stiff)
    assert abs(opened[-1][0]-opened[-2][0]-2*r) < 1e-5*r

# After one acceleration pulse, ten stationary balls give total drag
# 15/s. Backward Euler should retain 1/(1+15/10) of each displacement.
pins = "1 0 0\n"*10
cluster = ("B2 1 11 11 0 6 10 1 512 0\n11 .000001 0 0 0 0 0 1.5\n"
           "0 0 0 1 0 0 0 1\n" + "1 0 0 1 1 0 0 1\n"*10 +
           "".join(f"{i} {i} {i}\n" for i in range(11)) +
           "0 0 0 0 0 1\n" + pins + ("0 0 0 0 0 0\n" + pins)*4)
heights = [x[2] for x in solve(cluster)[::11]]
for k, (z0, z1) in enumerate(zip(heights, heights[1:])):
    assert abs(z1-z0-.01*.4**k) < 1e-7


# A step in goal position excites the free mode at sqrt(k/m)/(2*pi).
# Interpolate successive upward crossings to remove the frame quantization.
for mass, k in ((1, 400), (2, 100)):
    fps = 120
    shot = (f"B2 1 1 1 0 481 {fps} 4 100 0\n1 .001 0 0 0 0 0 0\n"
            f"0 0 0 {mass} 0 {k} 0 0\n0 0 0\n" + "0 0 0 0 0 0 .1 0 0\n"*480)
    x = [point[0]-.1 for point in solve(shot)]
    crossings = [i-a/(b-a) for i,(a,b) in enumerate(zip(x,x[1:])) if a < 0 <= b]
    frequency = fps*(len(crossings)-1)/(crossings[-1]-crossings[0])
    expected = math.sqrt(k/mass)/math.tau
    print("goal Hz", frequency, expected)
    assert abs(frequency/expected-1) < .001

# Compress a 1 m spring with an instantaneous 20 cm platen stroke. The
# dashpot acts only after the stroke (initial rest geometry is compressed).
# The first sample yields only beyond 5% recoverable compression. At
# critical damping the small release velocity cannot trigger a second yield.
def dent(depth, plastic):
    return (f"B2 1 2 1 1 181 120 1 100 {plastic}\n2 .001 0 0 0 0 0 0\n"
            f"0 0 0 1 1 0 0 0\n{1-depth} 0 0 1 0 0 0 0\n0 1 1\n"
            "0 1 1 100 100 20 1\n" + "0 0 0 0 0 0 0 0 0\n"*180)


for depth, plastic in ((.2, 1), (.2, .5), (.04, 1), (.2, 0)):
    residual = 1-solve(dent(depth, plastic))[-1][0]
    # One implicit step with unit mass, k=100 N/m and c=20 Ns/m.
    peak = depth*(1-100/(120**2+20*120+100))
    expected = plastic*max(0, peak-.05)
    print("dent m", residual, expected)
    assert abs(residual-expected) < .0001


# Self balls repel non-neighbors only. Overlap at rest is intentional.
balls = ("B2 1 2 1 0 2 30 10 50 0\n2 .001 0 0 0 0 100 1\n"
         "0 0 0 1 0 0 0 .5\n.9 0 0 1 0 0 0 .5\n0 1 1\n0 0 0 0 0 0\n")
assert solve(balls)[2][0] < 0
assert solve(balls.replace("2 1 0 2", "2 1 1 2").replace("0 1 1\n", "0 1 1\n0 1 .9 1 1 0 1\n"))[2][0] == 0
# Transverse drag acts only on structural edges. A generated chord
# joining the same points has no independent wind exposure.
def moving_edge(aero, structural):
    return (f"B2 1 2 1 1 10 30 12 100 0\n2 .001 0 0 0 {aero} 0 0\n"
            "0 0 0 1 0 0 0 0\n1 0 0 1 0 0 0 0\n0 1 1\n"
            f"0 1 1 500 500 1 {structural}\n" + "0 0 0 0 0 -9.81\n"*9)


free = solve(moving_edge(0, 1))
assert free == solve(moving_edge(.1, 0))
assert solve(moving_edge(.1, 1))[-1][2] > free[-1][2]
solve(pair().replace("B2", "B1"), False, b"Re-export")
solve("B2", False, b"Invalid Soft Body")
solve(pair().split("0 1 .7")[0], False, b"spring")
solve(pair().replace("12 100", "12 11"), False, b"substep limits")
solve(pair().replace("0 1 .7", "0 2 .7"), False, b"spring")


# Many interior rays can share a single target on a coarse opposite face.
fan = imported(180)
links = "".join(f"0 {i} 1 1\n" for i in range(3, 540))
fan = fan.replace("540 541 542\n", "540 541 542\nI 537 0 0\n" + links)
assert len(solve(fan)) == 543 * 4

solve(imported(1).replace("30 5\n", "30 513\n"), False)


# Each pair of triangles has one hinge. With self contact disabled the
# patches can share a rest pose, but their different velocities must give
# the exact same trajectory alone and in full and partial hinge batches.
def folded_rows(speeds):
    n = len(speeds)
    scene = f"0 0 1 {4*n} 0 0 {2*n} 5 0 30 5\n"
    scene += f"{4*n} 1 .00001 .08 .5 .006 0 0 0 0 0 0 0 0 0 0\n"
    for speed in speeds:
        for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)):
            scene += f"{x} {y} 0 0 0 {speed if x and not y else 0} 0 0 1 1 1\n"
    for i in range(0, 4*n, 4):
        scene += f"{i} {i+1} {i+2}\n{i+2} {i+3} {i}\n"
    return solve(scene + "0 0 0 0 0 0\n"*4)


individual = [folded_rows([s]) for s in range(-3, 4)]
for count in (5, 6, 7):
    together = folded_rows(range(-3, count-3))
    assert together == [v for i in range(0, 20, 4) for patch in individual[:count] for v in patch[i:i+4]]


# An oblique, light sheet takes many elastic steps. Rounding the two
# ends of an internal impulse independently must not propel the sheet.
fall = solve("""0 0 1 3 0 0 1 9 0 31.6227766 50
3 .000002 .0000004 360000 .5 .015 0 .5 0 0 0 0 -9.81 150 0 0
46 -28 62 0 0 0 0 0 1 1 1
49 -63 119 0 0 0 0 0 1 1 1
32 -84 28 0 0 0 0 0 1 1 1
0 1 2
""" + "0 0 0 0 0 -9.81\n"*8)
assert len(fall) == 27
for i, (x, y, z) in enumerate(fall):
    a, b, c = fall[i % 3]
    assert max(abs(x-a), abs(y-b), abs(z-c + .004905*(i//3)**2)) < .001


# Regular octahedral membrane. Each edge owns 2 sqrt(3)/3 of area.
# Stretch length is sqrt(2) R. The hinge lever is sqrt(3/8), gap
# R/sqrt(2), and compliance .1 * 3 sqrt(3)/16. Balance the twelve
# pairs' elastic energy derivative against P d(4 R^3 / 3)/dR.
def membrane(target=-1, uniform=1, scale=30, density=0, quality=1,
             frames=90, gravity=0, second=False, opened=False, drag=8, radius=1):
    points = [(1,0,0), (0,1,0), (-1,0,0), (0,-1,0), (0,0,1), (0,0,-1)]
    faces = [(i, (i+1)%4, 4) for i in range(4)] + [((i+1)%4, i, 5) for i in range(4)]
    points = [(radius*x, radius*y, radius*z) for x,y,z in points]
    if second:
        points += [(8+x/2,y/2,z/2) for x,y,z in points]
        faces += [(a+6,c+6,b+6) for a,b,c in faces]
    if opened:
        faces.pop()
    text = f"0 0 1 {len(points)} 0 0 {len(faces)} {frames} 0 30 {quality}\n"
    text += f"{len(points)} 1 .01 .1 .5 .006 0 0 0 {uniform} 0 0 {gravity} 0 0 {drag}\n"
    text += f"P {target} {scale} {density}\n"
    text += "".join(f"{x} {y} {z} 0 0 0 0 0 1 1 1\n" for x,y,z in points)
    text += "".join(f"{a} {b} {c}\n" for a,b,c in faces)
    return text + f"0 0 0 0 0 {gravity}\n"*(frames-1)


# One axial step per 1/104 frame resolves this stiff six-point shell.
# Every frame must then retain the pressure sign, including after restart.
# At the default clock, sequential edge projections can move its volume
# up to .3% against the load, as in 0.3.0.
for sign in (-1, 0, 1):
    shell = membrane(uniform=sign, scale=1000, quality=104, frames=12).replace(
        "6 1 .01 .1", "6 .26 .0000004 .143").replace(" 0 0 8\n", " 150 0 8\n")
    points = solve(shell)
    for frame in range(1, 12):
        sample = points[6*frame:6*frame+6]
        axes = [[sample[i][k]-sample[j][k] for k in range(3)] for i,j in ((0,2),(1,3),(4,5))]
        a, b, c = axes
        change = sum(a[k]*(b[k-2]*c[k-1]-b[k-1]*c[k-2]) for k in range(3))/8 - 1
        assert (0 < sign*change < .001 if sign else abs(change) < 1e-6), change
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root/"input"
        src.write_text(shell)
        reference = bake("one", 11, 1)
        assert bake("split", 4, 4) == reference[:5*6*12]
        assert bake("split", 11, 8) == reference


# Mixed streams only encode uniform chamber loads. A hydrostatic
# chamber must report a remedy before remapping its face indices.
solve("M1 1 0 0\n" + membrane(density=1, frames=2, gravity=-9), False,
      b'"fix":"Set Fluid Density to zero or bake the inflatable separately."')


# An unloaded flap touches the chamber at the opposite corner of its
# curved hinge. Reversing face order exchanges the hinge's two arms.
for reverse in (False,True):
    rows = membrane(frames=2).splitlines()
    rows[0] = "0 0 1 9 0 0 10 2 0 30 1"
    rows[1] = rows[1].replace("6 1 .01 .1", "9 1 .01 1e-6")
    flap = ["6 7 8","7 6 0"]
    rows[9:9] = [f"{p} 0 0 0 0 0 1 1 1" for p in ("1.01 0 0","1.01 .01 0","1.01 .01 .01")]
    rows[12:12] = ["W 1 1 1 1 1 1 0 0 0", "F"]
    rows[-1:-1] = flap[::-1] if reverse else flap
    solve("\n".join(rows)+"\n", False, b"requires 760 substeps")


# A stiff implicit membrane can use the remaining mixed budget. Its
# preferred axial step count must not reject a lower cap on another owner.
shell = membrane(frames=2, uniform=0).rsplit("0 0 0 0 0 0\n", 1)[0]
shell = shell.replace("6 1 .01 .1", "6 1 4e-7 .1")
rest = solve("M1 2 0 0\nB2 1 1 1 0 2 30 1 32 0\n1 .001 0 0 0 0 0 0\n"
             "5 0 0 1 0 0 0 0\n0 0 0\n" + shell + "0 0 0 0 0 0\n"*2 + "5 0 0\n")
assert rest[:7] == rest[7:]


# Even fully prescribed motion must stop at the minimum owner step cap.
# Reverse the chamber through its equator beside a distant B2 singleton.
shell = membrane(frames=2, uniform=0).rsplit("0 0 0 0 0 0\n", 1)[0]
shell = shell.replace(".006 ", ".1 ").replace(" 0 0 0 0 0 1 1 1\n", " 0 0 0 1 0 1 1 1\n")
solve("M1 2 0 0\nB2 1 1 1 0 2 30 1 32 0\n1 .001 0 0 0 0 0 0\n"
      "5 0 0 1 0 0 0 0\n0 0 0\n" + shell + "0 0 0 0 0 0\n"*2 +
      "1 0 0 0 1 0 -1 0 0 0 -1 0 0 0 -1 0 0 1\n", False, b"Pressure chamber inverted")


def sprung(text, tension, compression, damping="0 0"):
    return text.replace("0 3 5\n", f"0 3 5\nI 1 {damping}\n4 5 {tension} {compression}\n")


# A single axial link in a pressurized membrane. Both pressure signs
# exercise the same link. Zero stiffness must do no work on that side.
for sign in (1, -1):
    small = membrane(uniform=sign, quality=24, frames=2, drag=0, radius=.01)
    sample = solve(sprung(small.replace(".006 ", ".00001 "), 500, 125, "40 20"))[6:]
    # The triple product of the three diagonals is six times volume.
    a, b, c = [[sample[i][k]-sample[j][k] for k in range(3)] for i,j in ((0,2),(1,3),(4,5))]
    volume6 = sum(a[k]*(b[k-2]*c[k-1]-b[k-1]*c[k-2]) for k in range(3))
    assert sign*(volume6-.02**3) > 0, volume6
    source = membrane(uniform=sign, frames=3)
    free = solve(source)
    stiff = solve(sprung(source, 5000, 5000))
    assert solve(sprung(source, 5000 if sign < 0 else 0, 5000 if sign > 0 else 0)) == free
    assert solve(sprung(source, 5000 if sign > 0 else 0, 5000 if sign < 0 else 0)) == stiff
    assert sign * (free[-2][2] - stiff[-2][2]) > .001
    assert stiff == solve(sprung(source, 5000, 5000))
    damped = solve(sprung(source, 5000, 5000, "50 50"))
    assert sign * (stiff[10][2] - damped[10][2]) > 0
for row in ("4 6 1 1", "5 5 1 1", "4 5 -1 1", "4 5 1 1\n4 5 1 1"):
    count = len(row.splitlines())
    solve(membrane().replace("0 3 5\n", f"0 3 5\nI {count} 0 0\n{row}\n"), False)


# Unit octahedron with areal density one. The volume kick divided by
# rest volume is sqrt(3) P dt². The local edge kick alone fits easily.
load = .01*(512.75*30)**2/math.sqrt(3)
solve(membrane(scale=load, frames=2), False, b"requires 513 substeps")
# The same kick can arrive via a volume drive after a neutral start.
driven = membrane(uniform=0, scale=load, frames=2).splitlines()
driven[-1:-1] = ["L 1", "0 4294967295 5 4294967295 0 0", "1 1.33333333 0 0 0 0 0"]
driven.append("1 2.66666667 0 0 0 0 0")
solve("\n".join(driven)+"\n", False, b"requires 513 substeps")

# A conservative pressure budget above the clock capacity is not
# an inversion. A resting chamber still has zero gauge pressure.
resting = solve(membrane(uniform=0, scale=5000000, frames=2))
assert resting[:6] == resting[6:]
# Both targets keep the gas on the constant-pressure plateau throughout.
assert solve(membrane(target=1e12, frames=2)) == solve(membrane(target=1e15, frames=2))
# Zero ambient pressure also removes the offset. Compare a deformed
# shell, not just a motionless equilibrium, with the feature off.
for opened in (True, False):
    active = membrane(uniform=4, scale=0, opened=opened, frames=6).replace(
        "1 0 0 0 0 0 0 0 1 1 1\n", "1 0 0 2 0 0 0 0 1 1 1\n", 1)
    off = active.replace("P -1 0 0\n", "").replace("0 4 0 0 0 0 0 8", "0 0 0 0 0 0 0 8")
    unloaded = solve(off)
    assert unloaded[:6] != unloaded[-6:]
    assert solve(active) == solve(active.replace("P -1 0 0", "P -1 0 1e-8")) == unloaded
# Custom volume at Blender's cutoff leaves prescribed normal pressure.
constant = membrane(target=1e-6, uniform=4, scale=3, opened=True, frames=3)
assert solve(constant) == solve(constant.replace("P 1e-06 3 0\n", "").replace(
    "0 4 0 0 0 0 0 8", "0 12 0 0 0 0 0 8"))
solve(membrane(opened=True), False, b"Seal open edges")
solve(membrane().replace("0 1 4\n", "1 0 4\n"), False)
for target, uniform in [(-1,1), (0,1), (2,0)]:
    sample = solve(membrane(target, uniform))
    lo, hi = 1., 1.2
    for _ in range(40):
        r = (lo+hi)/2
        pressure = 30*(uniform + ((1 if target < 0 else target*.75)/r**3-1 if target else 0))
        if (800*math.sqrt(3) + 320/math.sqrt(3))*(r-1) > 4*pressure*r*r:
            hi = r
        else:
            lo = r
    assert max(abs(math.hypot(*p)-r) for p in sample[-6:]) < .002
    assert max(math.dist(a,b) for a,b in zip(sample[-12:-6], sample[-6:])) < .0001

# Translated 2 m cube. Each corner receives 1 m² from each adjacent
# panel, regardless of the collision diagonal. The target doubles the
# rest volume, so 300 Pa on a 3 kg corner gives 100 m/s² per axis.
def box_input(rotation, density, kick=False, panel=False):
    points = [(x, y, z) for z in (-1, 1) for x, y in
              [(-1,-1), (1,-1), (1,1), (-1,1)]]
    panels = [(3,2,1,0), (4,5,6,7)] + [
        (i, (i+1)%4, (i+1)%4+4, i+4) for i in range(4)]
    n = 11 if panel else 8
    text = f"0 0 1 {n} 0 0 {12 + int(panel)} 2 0 720 1\n"
    if kick:
        text += f"{n} 1 .00001 .001 0 .006 0 0 0 0 0 0 0 0 0 0\n"
    else:
        text += f"{n} 1 1 1 0 .006 0 0 0 0 0 0 0 0 0 0 P 16 300 {density}\n"
    for i,(x,y,z) in enumerate(points):
        text += f"{x+3} {y-2} {z} {75 if kick and i == 0 else 0} 0 0 0 0 1 1 1\n"
    if panel:
        text += "".join(f"{x} {y} 0 0 0 0 0 0 1 1 1\n" for x,y in [(10,0),(13,0),(10,6)])
    for q in panels:
        text += "Q " + " ".join(map(str, q[rotation:]+q[:rotation])) + (" .00001\n" if kick else " 1\n")
    if panel:
        text += "8 9 10\n"
    return text, points


def box(rotation, density):
    text, points = box_input(rotation, density)
    sample = solve(text + "0 0 0 0 0 0\n")
    for start, end, direction in zip(sample, sample[8:], points):
        target = [v + d*100/720**2 for v,d in zip(start,direction)]
        assert math.dist(end, target) < 5e-7
    return sample


# A collision diagonal shared by two existing triangles needs the
# same non-manifold diagnosis as a third ordinary face.
invalid, _ = box_input(0, 0)
invalid = invalid.replace("12 2 0 720", "14 2 0 720").replace(
    "Q 3 2 1 0", "3 1 4\n1 3 5\nQ 3 2 1 0")
solve(invalid + "0 0 0 0 0 0\n", False, b"Split non-manifold edges")

# With no gravity, the first hydrostatic step has the same uniform load.
assert box(0, 0) == box(1, 0) == box(0, 1)


# Add a disconnected open panel with the same area per vertex.
# Kicking one corner must still exercise the same closed-shell rows.
def kick_box(panel):
    text, _ = box_input(0, 0, kick=True, panel=panel)
    n = 11 if panel else 8
    return solve(text + "0 0 0 0 0 0\n")[n:n+8]


assert kick_box(False) == kick_box(True)


# A shared frame must retain the metre-wide patch even though float
# spacing at the first patch is eight metres.
wide = """0 0 1 6 0 0 2 2 0 720 1
6 1 1 1 0 .006 0 0 0 0 0 0 0 0 0 0
100000000 100000000 100000000 0 0 0 0 0 1 1 1
100000032 100000000 100000000 0 0 0 0 0 1 1 1
100000000 100000032 100000000 0 0 0 0 0 1 1 1
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
0 1 0 0 0 0 0 0 1 1 1
0 1 2
3 4 5
0 0 0 0 0 0
"""
assert solve(wide)[-3:] == [(0,0,0), (1,0,0), (0,1,0)]


# A pair of quad fans joined around a staggered rim. Each pole shares
# one shear row and two generated hinge rows with each sector. The
# original mesh fits 256 colours even though those rows alone need 288.
def quad_fans(sectors):
    rim = 2 * sectors
    text = f"0 0 1 {rim+2} 0 0 {2*rim} 2 0 30 5\n"
    text += f"{rim+2} 1 .01 .1 0 .006 0 0 0 1 0 0 0 0 0 0 P -1 1 0\n"
    for i in range(rim):
        t = math.tau*i/rim
        text += f"{math.cos(t)} {math.sin(t)} 0 0 0 0 0 0 1 1 1\n"
    for z in (-1, 1):
        text += f"0 0 {z} 0 0 0 0 0 1 1 1\n"
    for i in range(0, rim, 2):
        text += f"Q {rim+1} {i} {i+1} {(i+2)%rim} .01\n"
        text += f"Q {rim} {(i+3)%rim} {(i+2)%rim} {i+1} .01\n"
    return text + "0 0 0 0 0 0\n"


fan = solve(quad_fans(96))
assert len(fan) == 388
# A small pressure kick can widen the ring while shortening the poles.
# Its maximum displacement must stay below free motion of an apex.
assert 0 < max(math.dist(a,b) for a,b in zip(fan, fan[194:])) < .01
assert abs(fan[-2][2] + fan[-1][2]) < 1e-5


# An explicit target equals the first shell's rest volume. Only the
# smaller, reversed shell should expand. A seam-free shell cannot leak
# its volume error to its neighbour.
pair = solve(membrane(4/3, 0, 5, second=True))
assert max(math.dist(p,q) for p,q in zip(pair[:6],pair[-12:-6])) < 1e-5
assert math.dist(pair[-6],pair[-4]) > 1.01
assert solve(membrane(scale=0))[-6:] == pair[:6]

# Water in free fall has no weight relative to its shell, even at high mass ratios.
def fall(density, quality=24):
    return solve(membrane(uniform=0, scale=0, density=density, gravity=-9.81,
                          frames=10, quality=quality, drag=0))


def pinned_bipyramid():
    # Only the top apex can move. It receives 1/4 of the hydrostatic
    # force, despite accounting for only 1/12 of the surface points.
    ring = [(math.cos(i*math.pi/5), math.sin(i*math.pi/5), 0) for i in range(10)]
    points = ring + [(0, 0, 1), (0, 0, -1)]
    faces = [(i, (i+1)%10, 10) for i in range(10)] + [((i+1)%10, i, 11) for i in range(10)]
    text = "0 0 1 12 0 0 20 20 0 30 24\n12 .1 .01 .1 .5 .006 0 0 0 0 0 0 0 0 0 0\nP -1 0 1000\n"
    text += "".join(f"{x} {y} {z} 0 0 0 {int(i != 10)} 0 1 1 1\n" for i, (x,y,z) in enumerate(points))
    text += "".join(f"{a} {b} {c}\n" for a,b,c in faces)
    pins = "".join(f"{x} {y} {z}\n" for x,y,z in ring + [points[-1]])
    return text + ("0 0 0 0 0 -.0001\n" + pins)*19


apex = solve(pinned_bipyramid())[10::12]
assert min(z for x,y,z in apex) > .999 and max(z for x,y,z in apex) <= 1.
empty = fall(0)
water = fall(1000)
assert max(math.dist(p, q) for p, q in zip(empty, water)) < .002
# The octahedron has area 4 sqrt(3) and volume 4/3. External fluid
# at the same bulk density must balance gravity in the mean.
neutral_fluid = fall(-3*math.sqrt(3))
assert abs(sum(z for _,_,z in neutral_fluid[-6:])/6) < .002

plain = membrane(density=.5, gravity=-1, frames=12)
for fixture in (plain, sprung(plain, 500, 250, "40 20")):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root/"input"
        src.write_text(fixture)
        reference = bake("one", 11, 1)
        assert bake("split", 4, 4) == reference[:5*6*12]
        assert bake("split", 11, 2) == reference
        assert bake("full", 11, 8) == reference


# Extended material input. Pressure is force per area, so a density of
# 2 kg/m² under 8 Pa accelerates at 4 m/s² regardless of triangle area.
pressure_patch = """0 0 1 3 0 0 1 2 0 720 1
3 2 .00008 .08 .5 .01 0 0 0 8 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
0 1 0 0 0 0 0 0 1 1 1
0 1 2
0 0 0 2 0 0
"""
def painted(text, face, weights):
    return text.replace("\n"+face+"\n", "\nW "+weights+"\nF\n"+face+"\n", 1)


# Half a square metre times 2 kg/m² divided over three equal masses.
for count in (511, 512, 513):
    compliance = 3/(100*(720*(count-.25))**2)
    case = pressure_patch.replace(".00008", str(compliance))
    if count <= 512:
        assert len(solve(case)) == 6
    else:
        solve(case, False, b"requires 513 substeps")

# A passive, nearly inextensible patch in free translation has no axial
# motion. Its acoustic rate is above capacity but its metric stays exact.
passive = pressure_patch.replace(".00008", str(3/(100*(720*512.75)**2))).replace("0 8 0", "0 0 0")
drift = passive.replace("0 0 0 0 0 1 1 1\n", "0 0 1 0 0 1 1 1\n")
moved = solve(drift)
assert moved == solve(drift)
assert all(abs(z - 1/720) < 1e-7 for _, _, z in moved[-3:]), moved
# Pull the two pinned ends apart beyond the total span of the free
# vertex's two incident yarns. Each pin remains within the travel budget.
rows = passive.splitlines()
for j in (3, 4):
    parts = rows[j].split()
    parts[6] = "1"
    rows[j] = " ".join(parts)
solve("\n".join(rows) + "\n2 0 0\n0 2 0\n", False, b"Membrane strain")


# A disconnected prescribed island can change its metric freely. It has
# no inverse mass, even though the other half of this owner is dynamic.
islands = passive.splitlines()
islands[0] = "0 0 1 6 0 0 2 2 0 720 0"
islands[1] = "6" + islands[1][1:]
islands[5:5] = [f"{x} {y} 4 0 0 0 1 0 1 1 1" for x,y in [(0,0),(1,0),(0,1)]]
islands.insert(-1, "3 4 5")
moved = solve("\n".join(islands)+"\n0 0 4\n2 0 4\n0 2 4\n")
assert moved[-3:] == [(0,0,4),(2,0,4),(0,2,4)]


for weights in ("1 .5 .25", "1 0 1"):
    heights = [x[2] for x in solve(painted(pressure_patch, "0 1 2", weights))[-3:]]
    expected = [4, 2, 1] if weights == "1 .5 .25" else [0, 0, 0]
    assert all(abs(h*720**2-a)<1e-4 for h,a in zip(heights, expected)), heights
solve(painted(pressure_patch, "0 1 2", "1 1 2"), False, b"pressure weight")
solve(painted(pressure_patch, "0 1 2", "1 1 1 2"), False, b"pressure weight count")
for rho in (0, 1):
    shell = sprung(membrane(frames=4, density=rho), 12, 12)
    assert solve(painted(shell, "0 1 4", "1 "*6)) == solve(shell)
    assert solve(painted(shell, "0 1 4", ".5 "*6)) != solve(shell)
    solve(painted(shell, "0 1 4", "0 1 1 1 1 1"), False, b"closed manifold")
    off = solve(painted(shell, "0 1 4", "0 "*6))
    assert off[:6] == off[-6:]


# Signed pressure on an open sheet must survive without volume feedback.
# Repeat on CPU-only hosts too, before the first device-only case.
for winding, sign in (("0 1 2", 1), ("0 2 1", -1)):
    for load in (-4, 0, 4):
        case = pressure_patch.replace("\n0 1 2\n", f"\n{winding}\n").replace("0 8 0", f"0 {load} 0")
        sample = solve(case)
        assert len(sample) == 6 and sample == solve(case)
        for _, _, height in sample[3:]:
            assert abs(height - sign * load / (2 * 720**2)) < 1e-8


# Two parallel half-square-metre patches, 1 kg per vertex. Each of
# three stitches initially saturates at 1 N. The free patch must move
# by the symplectic Euler sum of 1 m/s² at either substep duration.
def stitched(quality, force):
    text = f"0 0 1 6 3 0 2 2 0 30 {quality}\n"
    text += "6 6 4e-7 .08 .5 .006 .015 0 0 0 0 0 0 0 0 0\n"
    for z, pin in [(0, 0), (.1, 1)]:
        for x, y in [(0, 0), (1, 0), (0, 1)]:
            text += f"{x} {y} {z} 0 0 0 {pin} 0 1 1 1\n"
    text += "0 1 2\n3 4 5\n"
    cap = f"S {force} " if force else ""
    for i in range(3):
        text += f"{cap}{i} {i+3}\n"
    return text + "0 0 0 0 0 0\n0 0 .1\n1 0 .1\n0 1 .1\n"


for steps in (24, 48):
    capped = stitched(steps, 1)
    sample = solve(capped)
    assert sample == solve(capped)
    expected = (steps + 1) / (2 * steps * 30**2)
    for _, _, height in sample[6:9]:
        assert abs(height - expected) < 1e-6, (height, expected)
    assert solve(stitched(steps, 0))[6][2] > 4 * expected
solve(stitched(24, -1), False)


# The pinned panel's second face starts 4 mm behind the stitch.
# A 15 mm shell there would hold the free tip 11 mm short.
def narrow_seam(joined):
    right = [(0,0),(.004,-1),(.004,1),(1,0)]
    if not joined:
        right = [(0,0),(.002,-1),(.002,1),(1,0),(.004,-1),(.004,1)]
    n = 3 + len(right)
    text = f"0 0 1 {n} 1 0 3 21 0 30 5\n{n} 1 4e-7 .08 .5 .006 .015 0 0 0 0 0 0 0 0 0\n"
    for i,(x,y) in enumerate([(-.1,0),(-.6,.5),(-.6,-.5)] + right):
        text += f"{x} {y} 0 0 0 0 {int(i>=3)} 0 1 1 1\n"
    text += "0 1 2\n3 4 5\n" + ("5 4 6" if joined else "8 7 6") + "\n0 3\n"
    return text + ("0 0 0 0 0 0\n" + "".join(f"{x} {y} 0\n" for x,y in right))*20


tip = solve(narrow_seam(True))[-7]
assert -.001 < tip[0] < 0 and math.dist(tip, (0, 0, 0)) < .001, tip
# The same obstacle on a separate panel keeps its full clearance.
assert solve(narrow_seam(False))[-9][0] < -.0109


# One tip enters the 10 mm floor shell. The raised corners must
# continue their free flight, even though they share the swept face.
tilt = """0 0 2 6 0 0 2 2 0 720 1
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
3 1 1 1 .5 .004 0 0 0 0 0 0 0 0 1 0
0 0 .011 0 0 -2.16 0 0 1 1 1
.2 0 .05 0 0 -2.16 0 0 1 1 1
0 .2 .05 0 0 -2.16 0 0 1 1 1
-1 -1 0 0 0 0 1 0 1 1 1
2 -1 0 0 0 0 1 0 1 1 1
-1 2 0 0 0 0 1 0 1 1 1
0 1 2
3 4 5
0 0 0 0 0 0 0 0 0 0 0 0
-1 -1 0
2 -1 0
-1 2 0
"""
tips = solve(tilt)[6:9]
assert abs(tips[0][2] - .01) < 1e-6
assert all(abs(z - .047) < 1e-6 for _, _, z in tips[1:]), tips


# Stretch the prescribed triangle about the stationary contact tip.
# Its centroid travels, but friction must not tow the cloth with it.
pivot = tilt.replace("-1 -1 0", "0 0 0").replace("2 -1 0", "2 0 0").replace("-1 2 0", "0 2 0")
pivot = pivot.replace("\n2 0 0\n", "\n2.009 0 0\n")
assert abs(solve(pivot)[6][0]) < 1e-6

# Two tips land together. The second lies at the fixed point of a
# stretching floor, while the first sees tangential motion.
pair = tilt.replace("0 0 .011", "-.2 0 .011").replace(".2 0 .05", "0 0 .011")
pair = pair.replace("\n-1 -1 0\n2 -1 0\n", "\n-1.003 -1 0\n2.003 -1 0\n")
landed = solve(pair)
assert landed[6][0] < -.2001 and abs(landed[7][0]) < 1e-6, landed[6:8]

# The tip would finish near the moving bottom layer, but the stationary
# upper layer of the same collider stops it first.
layers = tilt.splitlines()
layers[0] = "0 0 2 9 0 0 3 2 0 720 1"
layers[2] = "6" + layers[2][1:]
layers[3] = layers[3].replace("-2.16", "-19.44")
layers[9:9] = [f"{x} {y} -.018 0 0 0 1 0 1 1 1" for x, y in [(-1,-1), (2,-1), (-1,2)]]
layers.insert(14, "6 7 8")
layers.extend(["-.997 -1 -.018", "2.003 -1 -.018", "-.997 2 -.018"])
tip = solve("\n".join(layers) + "\n")[9]
assert abs(tip[2] - .01) < 1e-6 and abs(tip[0]) < 1e-6, tip

# Authored rest clearances make both layers project to the same height.
# The top face still blocks friction from the lower one.
close = "\n".join(layers).replace("-.018", "-.0009765625").replace(".011", ".0078125")
close = close.replace("-2.16", "-11.25").replace("-19.44", "-11.25")
tip = solve(close + "\n")[9]
assert abs(tip[0]) < 1e-6, tip

reordered = close.replace("3 4 5\n6 7 8", "6 7 8\n3 4 5")
assert solve(reordered + "\n")[9] == tip

# The larger region starts behind the plane. A pin or the collider's
# authored front side requires lifting the two free corners instead.
for pin, cull, sign in ((1, 0, 1), (0, 1, 1), (0, 0, -1)):
    cut = f"""0 0 2 6 0 0 2 1 0 24 5
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
3 1 1 1 0 .004 0 0 0 0 0 0 0 0 {cull} 0
0 0 .01 0 0 0 {pin} 0 1 1 1
.1 0 -.08 0 0 0 0 0 1 1 1
0 .1 -.08 0 0 0 0 0 1 1 1
-1 -1 0 0 0 0 1 0 1 1 1
3 -1 0 0 0 0 1 0 1 1 1
-1 3 0 0 0 0 1 0 1 1 1
0 1 2
3 4 5
"""
    points = solve(cut)
    assert all(sign * z > 0 for x, y, z in points[:3]), points
    if pin:
        assert abs(points[0][2] - .01) < 1e-8


# Far from the origin, the midpoint is the only representable height
# between these planes. Test both a sub-ulp nominal gap and one near
# a full ulp. The free corner starts below the channel.
for span in (.1, .4):
    channel = f"""0 0 2 9 0 0 3 1 0 24 5
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
6 1 1 1 0 .004 0 0 0 0 0 0 0 0 1 0
0 0 999999.9375 0 0 0 0 0 1 1 1
{span} 0 1000000.0625 0 0 0 1 0 1 1 1
0 {span} 1000000.0625 0 0 0 0 0 1 1 1
"""
    for z in (1000000, 1000000.125):
        for x, y in ((-1, -1), (3, -1), (-1, 3)):
            channel += f"{x} {y} {z} 0 0 0 1 0 1 1 1\n"
    points = solve(channel + "0 1 2\n3 4 5\n6 8 7\n")
    assert all(z == 1000000.0625 for _, _, z in points[:3]), points

# A point touch on a diagonal plane must survive rounding in three
# coordinates. The other corners are pinned almost tangent to it.
diagonal = """0 0 2 6 0 0 2 1 0 24 5
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
3 1 1 1 0 .004 0 0 0 0 0 0 0 0 1 0
1000000 1000000 1000000 0 0 0 0 0 1 1 1
1000002 999998 1000000.0625 0 0 0 1 0 1 1 1
1000000 1000002 999998.0625 0 0 0 1 0 1 1 1
999999.9375 999999.9375 1000000.125 0 0 0 1 0 1 1 1
1000000.0625 1000000 999999.9375 0 0 0 1 0 1 1 1
1000000 1000000.0625 999999.9375 0 0 0 1 0 1 1 1
0 1 2
3 4 5
"""
assert sum(solve(diagonal)[0]) > 3000000


# When almost the entire movement goes to the lighter layer,
# two float steps would collapse its tip onto the pinned edge.
unequal = """0 0 2 6 0 0 2 1 0 24 5
3 .00008 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
3 1 1 1 0 .004 0 0 0 0 0 0 0 0 0 0
0 0 1000000 0 0 0 0 0 1 1 1
-1 0 1000000.125 0 0 0 1 0 1 1 1
1 0 1000000.125 0 0 0 1 0 1 1 1
-.1 -.1 1000000 0 0 0 0 0 1 1 1
.1 -.1 1000000 0 0 0 1 0 1 1 1
0 .1 1000000 0 0 0 1 0 1 1 1
0 1 2
3 4 5
"""
assert solve(unequal)[0][2] == 1000000.0625


# All three corners are outside the cube, but one edge cuts through
# two adjacent faces. Both windings must recover above the top.
for reverse in (False, True):
    corner = """0 0 2 11 0 0 13 1 0 24 5
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
8 1 1 1 0 .004 0 0 0 0 0 0 0 0 0 0
-.1 -.1 .01 0 0 0 0 0 1 1 1
.1 -.1 .01 0 0 0 0 0 1 1 1
1.05 .1 -.09 0 0 0 0 0 1 1 1
"""
    for z in (-1, 0):
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            corner += f"{x} {y} {z} 0 0 0 1 0 1 1 1\n"
    corner += "0 1 2\n"
    for face in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
                 (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        corner += "Q " + " ".join(str(i + 3) for i in (face[::-1] if reverse else face)) + " 1\n"
    assert all(z > 0 for _, _, z in solve(corner)[:3])


# Only the interior of the pinned edge crosses this small paddle.
# Both endpoints and both frame samples are clear. A prescribed through-hit
# must stop the bake even when the cloth has no mobile vertices.
def paddle(pin, center, start=-.1, end=.1, cull=0):
    return f"""0 0 2 6 0 0 2 2 0 24 5
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
3 1 1 1 0 .004 0 0 0 0 0 0 0 0 {cull} 0
-1 0 0 0 0 0 1 0 1 1 1
1 0 0 0 0 0 1 0 1 1 1
0 1 0 0 0 0 {pin} 0 1 1 1
{center-.1} -.1 {start} 0 0 0 1 0 1 1 1
{center+.1} -.1 {start} 0 0 0 1 0 1 1 1
{center} .1 {start} 0 0 0 1 0 1 1 1
0 1 2
3 4 5
0 0 0 0 0 0 0 0 0 0 0 0
-1 0 0 1 0 0 {"0 1 0" if pin else ""}
{center-.1} -.1 {end} {center+.1} -.1 {end} {center} .1 {end}
"""


for pin in (0, 1):
    solve(paddle(pin, 0), False, b"cloth.pin_conflict")
    solve(paddle(pin, 2))  # Beyond the pin span.
    solve(paddle(pin, 0, 0, -.1))  # Authored separation at t=0.
    solve(paddle(pin, 0, .1, -.1, cull=1))  # Back of a one-sided face.
    solve(paddle(pin, 0, cull=1), False)


# A paddle pushes a free corner through the floor on the first trial.
# The pinned edge stays 5 mm above the floor. A finer replay resolves
# the contact without moving either pin or accepting the crossing.
panel = [(-.05, 0, .005), (.05, 0, .005), (0, .1, .005)]
floor = [(-.2, -.2, 0), (.4, -.2, 0), (-.2, .4, 0)]
press = [(.02, .02), (.04, .06), (.06, .02)]
squeeze = """0 0 2 9 0 0 3 2 0 200 1
3 2 .00008 .08 .5 .001 0 0 0 0 0 0 0 0 0 0
6 1 1 1 0 .001 0 0 0 0 0 0 0 0 0 0
"""
for i, (x, y, z) in enumerate(panel + floor + [(x, y, .017) for x, y in press]):
    squeeze += f"{x} {y} {z} 0 0 0 {int(i != 2)} 0 1 1 1\n"
squeeze += "0 1 2\n3 4 5\n6 7 8\n" + "0 0 0 0 0 0\n"*2
for x, y, z in panel[:2] + floor + [(x, y, .006) for x, y in press]:
    squeeze += f"{x} {y} {z}\n"
result = solve(squeeze)
assert result[9:11] == result[:2] and abs(result[11][2] - .002) < 1e-6, result


# Two clearances share the available space, even when the walls
# cross and culling hides both. Releasing the press must not launch
# the patch. Check every corner, including the two tangential axes.
def press_sheet(cull, heights, extra, edge=0, centred=False, speed=0):
    cloth = [(0, 0), (.1, 0), (0, .1)]
    wall = [(-.2, -.2), (.6, -.2), (-.2, .6)]
    if centred:
        wall = [(.07, -.2), (.07, .5), (-.5, -.2)]

    def planes(h, frame):
        low = .006-h/2+speed*frame/60 if centred else 0
        return ((wall, low), (roof, low+h))

    text = f"0 0 3 9 0 0 3 {len(heights)} 0 60 5\n"
    for backface, shell in ((0, .003), (cull, .003), (cull, .003+extra)):
        text += f"3 1 .00008 .08 0 {shell} 0 0 0 0 0 0 0 0 {backface} 0\n"
    roof = [(-edge, -.2), (-edge, .4), (-.3, -.2)] if edge else wall
    for points, z in ((cloth, .006), *planes(heights[0], 0)):
        for x, y in points:
            text += f"{x} {y} {z} 0 0 {speed if points is cloth else 0} {int(points is not cloth)} 0 1 1 1\n"
    text += "0 1 2\n3 4 5\n6 8 7\n"
    for frame, h in enumerate(heights[1:], 1):
        text += ("0 0 0 0 0 -90\n" if edge else "0 0 0 0 0 0\n") + "0 0 0 0 0 0\n"*2
        for points, z in planes(h, frame):
            for x, y in points:
                text += f"{x} {y} {z}\n"
    return text


heights = [.020, .012, .011, .008, .003, .001, -.001, -.005, -.005, -.002,
           .002, .007, .012, .020, .020]
for cull, extra in ((0, 0), (1, 0), (0, .004), (1, .004)):
    scene = press_sheet(cull, heights, extra)
    frames = solve(scene)
    for j, h in enumerate(heights):
        # The smaller margin bottoms out first. Once the walls
        # overlap only the geometric midpoint matters.
        z = h/2 if h < 0 else min(.006, max(0, (h-extra)/2))
        for k, (x, y, _) in enumerate(frames[:3]):
            assert math.dist(frames[9*j+k], (x, y, z)) < 1e-6, (j, k, frames[9*j+k])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root/"input"
        src.write_text(scene)
        full = bake("press", len(heights)-1, 1)
        assert bake("split", 7, 2) == full[:8*9*12]
        assert bake("split", len(heights)-1, 1) == full


# A lateral plate is nearer than the second jaw, but its own
# 1.5 mm margin never reaches either patch across the 3 mm gap.
def side_press(direction, sheets):
    sign = -1 if direction<0 else 1
    patches = [(sign*x, y + .15*j, .006) for j in range(sheets)
               for x,y in [(0,0),(.1,0),(0,.1)]]
    wall = [(-.6,-.6),(1.2,-.6),(-.6,1.2)]
    heights = [.020,.012,.011,.009,.008,.008,.009,.012,.020,.020]

    def walls(h):
        if abs(direction)==2:
            # Tilt the near plate and stop its edge below the patch.
            side = [(-sign*(.003+.01*z),y,z) for y,z in [(-.6,.002),(1.2,.002),(-.6,-.6)]]
        else:
            side = [(-sign*.003,y,z) for y,z in wall] if direction else []
        return [(x,y,0) for x,y in wall] + [(x,y,h) for x,y in wall] + side

    shells = [.001]*sheets + [.005,.005] + ([.0005] if direction else [])
    n = len(shells)
    text = f"0 0 {n} {3*n} 0 0 {n} {len(heights)} 0 60 5\n"
    for shell in shells:
        text += f"3 1 .00008 .08 0 {shell} 0 0 0 0 0 0 0 0 0 0\n"
    for i,(x,y,z) in enumerate(patches + walls(heights[0])):
        text += f"{x} {y} {z} 0 0 0 {int(i>=len(patches))} 0 1 1 1\n"
    for j in range(n):
        a = j*3
        text += f"{a} {a+2} {a+1}\n" if j==sheets+1 else f"{a} {a+1} {a+2}\n"
    for h in heights[1:]:
        text += "0 0 0 0 0 0\n"*n
        for x,y,z in walls(h):
            text += f"{x} {y} {z}\n"
    return text, heights, patches, n*3


for direction in (0, -1, 1, -2, 2):
    for sheets in (1, 2):
        text, gaps, patches, stride = side_press(direction, sheets)
        frames = solve(text)
        for j, gap in enumerate(gaps):
            for k, (x,y,_) in enumerate(patches):
                actual = frames[j*stride+k]
                assert math.dist(actual, (x,y,min(.006,gap/2))) < 1e-6, (direction,sheets,j,k,actual)


# The triangle is caught, but its second corner is 30 mm beyond
# both jaws. Its normal velocity must survive the interior hit.
for speed, gaps in ((0, [.020, .012, .006, 0, -.002, .010, .020]),
                    (.06, [.020, .012, .010, .010, .010, .012, .020])):
    bridge = solve(press_sheet(1, gaps, 0, centred=True, speed=speed))
    for j in range(len(gaps)):
        for k, (x, y, z) in enumerate(bridge[:3]):
            assert math.dist(bridge[9*j+k], (x, y, z+speed*j/60)) < 1e-6


# A rising shelf catches the interior against the bottom edge of a
# vertical plate. The wall normals are perpendicular. Only the two
# corners over the shelf should follow its 0.5 mm rise.
bevel = "0 0 3 9 0 0 3 2 0 60 1\n"
bevel += "3 1 .00008 .08 0 .003 0 0 0 0 0 0 0 0 0 0\n"*3
for x, y in ((0, 0), (.1, 0), (0, .1)):
    bevel += f"{x} {y} .006 0 0 0 0 0 1 1 1\n"
for rise in (0, .0005):
    if rise:
        bevel += "0 1 2\n3 4 5\n6 8 7\n" + "0 0 0 0 0 0\n"*3
    for x, y, z in ((.07, -.2, rise), (.07, .5, rise), (-.5, -.2, rise),
                    (.07, -.2, .012-rise), (.07, .5, .012-rise), (.07, -.2, .3)):
        bevel += f"{x} {y} {z}" + ("\n" if rise else " 0 0 0 1 0 1 1 1\n")
frames = solve(bevel)
for k, (x, y, z) in enumerate(frames[:3]):
    assert math.dist(frames[9+k], (x, y, z if k == 1 else z+.0005)) < 2e-6


# The underside of an upward-facing one-sided roof cannot trap the
# patch. The whole triangle is free to follow the rising shelf.
back = press_sheet(1, [.012, .011], 0, centred=True).replace("6 8 7\n", "6 7 8\n")
frames = solve(back)
for k, (x, y, z) in enumerate(frames[:3]):
    assert math.dist(frames[9+k], (x, y, z+.0005)) < 1e-6


# A one-sided roof reopens through the cloth as the shelf rises.
# A vertical flange is nearer the outboard tip than the shelf, but
# does not change the opposed faces at the interior contact.
reopen = """0 0 3 12 0 0 4 2 0 60 5
3 1 .00008 .08 0 .003 0 0 0 0 0 0 0 0 1 0
6 1 .00008 .08 0 .003 0 0 0 0 0 0 0 0 1 0
3 1 .00008 .08 0 .003 0 0 0 0 0 0 0 0 1 0
"""
shelf = [(.07,-.2), (.07,.5), (-.5,-.2)]
flange = [(.09,-.2,-.004), (.09,.5,-.004), (.09,-.2,-.2)]


def opening(low, high):
    return [(x,y,low) for x,y in shelf] + flange + [(x,y,high) for x,y in shelf]


patch = [(0,0,.006), (.1,0,.006), (0,.1,.006)]
for k, (x,y,z) in enumerate(patch + opening(0, .005)):
    reopen += f"{x} {y} {z} 0 0 0 {int(k>=3)} 0 1 1 1\n"
reopen += "0 1 2\n3 4 5\n6 7 8\n9 11 10\n" + "0 0 0 0 0 0\n"*3
for x,y,z in opening(.0005, .0115):
    reopen += f"{x} {y} {z}\n"
frames = solve(reopen)
assert abs(frames[13][2] - patch[1][2]) < 1e-6, frames[13]


# A press beside the patch misses the 6 mm edge capsule on
# either side of its plane. The floor still carries the full load.
for edge, path in ((.010, [.020, .003, .003]), (.0061, [.0061]*3)):
    beside = solve(press_sheet(1, path, 0, edge))
    assert all(abs(beside[9*j+k][2]-.006) < 1e-6 for j in (1, 2) for k in range(3))


# A trial breaks a weld before the paddle pushes the tip through the
# floor. The accepted trial must record the break on its own clock.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = root/"input"
    drive = "1 0 .01 0 0 0 0\n"
    linked = squeeze.replace("6 7 8\n", "6 7 8\nL 1\n2 3 1 4294967295 .01 0\n" + drive) + drive
    src.write_text(linked)
    replayed = bake("replayed", 1, 1)
    events = (root/"replayed-restart"/"constraints.txt").read_bytes()
    assert events.startswith(b"0 2 1 "), events
    steps = int(events.split()[4])
    src.write_text(linked.replace("200 1\n", f"200 {steps}\n"))
    assert bake("direct", 1, 1) == replayed
    assert (root/"direct-restart"/"constraints.txt").read_bytes() == events


# The free tip and the prescribed corner coincide. They share a seam
# only until its scheduled release, including at the final boundary.
joined = """0 0 2 6 0 0 2 2 0 200 1
3 2 .00008 .08 .5 .001 0 0 0 0 0 0 0 0 0 0
3 1 1 1 0 .001 0 0 0 0 0 0 0 0 0 0
-1 0 0 0 0 0 1 0 1 1 1
1 0 0 0 0 0 1 0 1 1 1
0 1 0 0 0 0 0 0 1 1 1
0 1 0 0 0 0 1 0 1 1 1
1 2 0 0 0 0 1 0 1 1 1
-1 2 0 0 0 0 1 0 1 1 1
0 1 2
3 4 5
L 1
2 3 1 {release} 0 0
1 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0
-1 0 0 1 0 0
0 1 0 1 2 0 -1 2 0
1 0 0 0 0 0 0
"""
solve(joined.format(release=2))
solve(joined.format(release=1), False, b"0, 1, 2 (free vertex IDs 2) intersects prescribed face 3, 4, 5")


# A one-sided paddle translates and tilts over a pinned patch. At the
# origin the signed side is .1 - (t-.5)^2. The first crossing is from
# behind. The second one must block, even though both endpoints are clear.
returning = """0 0 2 6 0 0 2 2 0 24 5
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
3 1 1 1 0 .004 0 0 0 0 0 0 0 0 1 0
0 0 0 0 0 0 1 0 1 1 1
.01 0 0 0 0 0 1 0 1 1 1
0 .01 0 0 0 0 1 0 1 1 1
-1.5 -2 .9 0 0 0 1 0 1 1 1
4.5 -2 -2.1 0 0 0 1 0 1 1 1
-1.5 4 .9 0 0 0 1 0 1 1 1
0 1 2
3 4 5
0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 .01 0 0 0 .01 0
-2.5 -2 -1.1 3.5 -2 1.9 -2.5 4 -1.1
"""
solve(returning, False)

# A back-to-front tilt exactly at the subdivision boundary. At t=.5
# the next interval starts coplanar and the paddle rotates away.
opening = returning.split("-1.5 -2 .9")[0] + """-1 -1 1.5 0 0 0 1 0 1 1 1
1 -1 -.5 0 0 0 1 0 1 1 1
0 1 .5 0 0 0 1 0 1 1 1
0 1 2
3 4 5
0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 .01 0 0 0 .01 0
-1 -1 -1.5 1 -1 .5 0 1 -.5
"""
solve(opening)

# Hard attachments permit the entire expanding rest metric.
expand = """0 0 1 3 0 0 1 41 0 30 5
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 1 0 1.5 1 1
1 0 0 0 0 0 0 0 1.5 1 1
0 1 0 0 0 0 0 0 1.5 1 1
0 1 2
""" + "0 0 0 0 0 0 0 0 0\n" * 40
a, b, c = solve(expand)[-3:]
assert abs(math.dist(a, b) - 1.5) < 1e-4
assert abs(math.dist(a, c) - 1.5) < 1e-4

# Three circular fans share one rim point. The original edges fit
# into 256 colours, while their two-segment paths need more.
fans = ["0 0 1 601 0 0 600 1 0 30 5", "601 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0",
        "0 0 0 0 0 0 0 0 1 1 1"]
triangles = []
for sheet in range(3):
    center = 1 + 200*sheet
    radius = sheet + 1
    fans.append(f"{radius} 0 0 0 0 0 0 0 1 1 1")
    ring = [0] + list(range(center + 1, center + 200)) + [0]
    for k in range(1, 200):
        angle = k*math.pi/100
        x, y = radius*(1-math.cos(angle)), radius*math.sin(angle)
        fans.append(f"{x} {y} 0 0 0 0 {int(k == 100)} 0 1 1 1")
    triangles.extend(f"{center} {a} {b}" for a,b in zip(ring, ring[1:]))
assert len(solve("\n".join(fans + triangles) + "\n")) == 601

# The centre of this quad fan participates in 200 membrane rows.
# Both samples on each spoke and one on each outer triangle's
# hinge involve the centre, so the hinge schedule needs 300 colours.
fan = ["0 0 1 301 0 0 300 1 0 30 5", "301 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0",
       "0 0 0 0 0 0 0 0 1 1 1"]
faces = []
for k in range(100):
    for radius, offset in ((1, 0), (1.1, .5), (1.2, 0)):
        angle = (k + offset) * math.pi / 50
        fan.append(f"{radius*math.cos(angle)} {radius*math.sin(angle)} 0 0 0 0 0 0 1 1 1")
    a, b = 3*k + 1, 3*((k+1) % 100) + 1
    faces.extend((f"Q {a} {a+1} {b} 0 .001", f"{a+1} {a} {a+2}"))
assert len(solve("\n".join(fan + faces) + "\n")) == 301

# The free corner shares a hinge vertex with the prescribed face.
# A whole-face exclusion would let it cross through the interior.
hinge = """0 0 1 5 0 0 2 2 0 720 1
5 2 .00008 .08 .5 .006 .01 0 0 0 0 0 0 0 0 0
0 0 .02 0 0 -36 0 0 1 1 1
.2 0 .3 0 0 -36 0 0 1 1 1
-1 -1 0 0 0 0 1 0 1 1 1
2 -1 0 0 0 0 1 0 1 1 1
-1 2 0 0 0 0 1 0 1 1 1
0 1 2
2 3 4
0 0 0 0 0 0
-1 -1 0
2 -1 0
-1 2 0
"""
assert abs(solve(hinge)[5][2] - .01) < 1e-6

# Two perpendicular prescribed surfaces. A single corner crosses both
# in one tick, ending outside either proximity query.
walls = ["-2 -2 0", "6 -2 0", "-2 6 0", "0 -2 -2", "0 6 -2", "0 -2 6"]
for order in ("3 4 5\n6 7 8", "6 7 8\n3 4 5"):
    text = """0 0 2 9 0 0 3 2 0 720 1
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
6 1 1 1 0 .004 0 0 0 0 0 0 0 0 1 0
.02 0 .02 -36 0 -36 0 0 1 1 1
1.02 0 .02 -36 0 -36 0 0 1 1 1
.02 1 1.02 -36 0 -36 0 0 1 1 1
"""
    text += "".join(p + " 0 0 0 1 0 1 1 1\n" for p in walls)
    text += "0 1 2\n" + order + "\n" + "0 " * 12 + "\n" + "\n".join(walls) + "\n"
    a, b, c = solve(text)[9:12]
    assert math.dist(a, (.01, 0, .01)) < 1e-6
    assert math.dist(b, (.97, 0, .01)) < 1e-6
    assert math.dist(c, (.01, 1, .97)) < 1e-6

# Across a shared edge both tips reach the same plane, but only the
# right-hand half of the floor stretches.
seam = pair.splitlines()
seam[0] = "0 0 2 7 0 0 3 2 0 720 1"
seam[2] = "4" + seam[2][1:]
seam[4] = seam[4].replace("0 0 .011", ".2 0 .011")
floor = ["0 -1 0", "0 1 0", "-1 0 0", "1 0 0"]
seam[6:9] = [p + " 0 0 0 1 0 1 1 1" for p in floor]
seam.insert(12, "4 3 6")
seam[-3:] = floor[:3] + ["1.003 0 0"]
tips = solve("\n".join(seam) + "\n")[7:9]
assert abs(tips[0][0] + .2) < 1e-6 and tips[1][0] > .2001, tips


# A stiff patch at 23 fps needs 512 elastic steps. The initial 103
# sweeps of five would overflow the budget, so use 128 sweeps of four.
stiff = imported(1).replace("30 5\n", "23 5\n").replace("3 2 .00008", "3 .015 .0000008")
assert len(solve(stiff)) == 24

# A fully prescribed animation has no dynamic surface to collide with.
prescribed = """0 0 1 3 0 0 1 2 0 24 5
3 1 .00008 .08 .5 .01 0 0 0 0 0 0 0 0 0 0
1000 0 0 0 0 0 1 0 1 1 1
1000 1 0 0 0 0 1 0 1 1 1
1000 0 1 0 0 0 1 0 1 1 1
0 1 2
0 0 0 0 0 0
0.00000762939453125 0 0
0.00000762939453125 1 0
0.00000762939453125 0 1
"""
# The destination is exact in float32 but lost in start + (end - start).
assert solve(prescribed)[-3:] == [(2**-17, y, z) for y,z in [(0,0), (1,0), (0,1)]]


mesh = """0 0 .15 0 0 0 0
.2 0 .15 0 0 0 0
0 .2 .15 0 0 0 0
.2 .2 .15 0 0 0 0
0 1 2
1 3 2
"""
scene = "4 2 9 1 24 .18 .00008 .08 .45 .006\n" + mesh
scene += "BOX 25 25 .1 0 0 -.1 0 0 0 1\n"
scene += "0 0 0 0 0 -.1 0 0 0 1\n"*8
points = solve(scene)
assert len(points) == 36
assert abs(points[4][2] - (.15 - 9.81*31/(60*24*24))) < .0001
assert all(.0059 < z < .0061 for x,y,z in points[-4:])
assert points == solve(scene)


def chamber_and_soft_body():
    # The symmetric, area-lumped octahedron has equal point masses on
    # both clocks. Exercise the same chamber on the actual device.
    for density in (0, -.1, .1):
        for springs in (False, True):
            def fixture(quality):
                plain = membrane(density=density, gravity=-1, frames=12, quality=quality)
                return sprung(plain, 500, 250, "40 20") if springs else plain
            cpu, gpu = solve(fixture(24)), solve(fixture(0))
            assert max(math.dist(p,q) for p,q in zip(cpu,gpu)) < 1e-4
            assert solve(fixture(0)) == gpu

    assert max(math.dist(p,q) for p,q in zip(water,fall(1000, 0))) < .002

    # Odd heap, sparse overlaps, and a pair spanning the old point ceiling.
    nball = 4097
    large = f"B2 1 {nball} {nball} 0 3 30 2 50 0\n{nball} .001 0 0 0 0 100 1\n"
    large += "".join(f"{2*(i%64)} {2*(i//64)} 0 1 0 0 0 .5\n" for i in range(nball-1))
    large += ".9 0 0 1 0 0 0 .5\n"
    large += "".join(f"{i} {i} {i}\n" for i in range(nball)) + "0 0 0 0 0 0\n"*2
    result = solve(large)
    assert result == solve(large)
    assert result[-nball][0] < 0 and result[-1][0] > .9 and result[-nball+1][0] == 2

    # One free query visits all 8193 nodes, spanning three traversal rounds.
    # The last leaf alone contributes force. Restart must rebuild the heap.
    same = "0 0 0\n"*(nball-2) + ".9 0 0\n"
    dense = (f"B2 1 {nball} {nball} 0 3 30 1 50 0\n{nball} .001 0 0 0 0 1 0\n"
             "0 0 0 1 0 0 0 .5\n" + "0 0 0 1 1 0 0 .5\n"*(nball-2) +
             ".9 0 0 1 1 0 0 .5\n" + "".join(f"{i} {i} {i}\n" for i in range(nball)) +
             ("0 0 0 0 0 0\n" + same)*2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src, raw = root/"input", root/"positions"
        src.write_text(dense)
        subprocess.run([sys.argv[1], src, raw], check=True)
        full = raw.read_bytes()
        assert struct.unpack_from("<f", full, nball*12)[0] < 0
        for tick in (1, 2):
            subprocess.run([sys.argv[1], src, root/"split", root/"checkpoint", str(tick), str(tick)], check=True)
            assert (root/"split").read_bytes() == full[:(tick+1)*nball*12]


# The first device bake above handles unsupported hosts. Overlap independent
# processes on software Vulkan, keeping each replay and restart in order.
pool = ThreadPoolExecutor(max_workers=1)
device_checks = pool.submit(chamber_and_soft_body)

solve(scene.replace("1 3 2", "1 4 2"), False)
pinned = "4 2 2 0 24 .18 .00008 .08 .45 .006\n" + mesh.replace("0 0 0 0\n","0 0 0 1\n",1)
result = solve(pinned+"0 0 0 .02 0 .15\n")
assert math.dist(result[4], (.02, 0, .15)) < 1e-6
assert math.dist(result[4], result[5]) < .21
# A flat patch whose entire span is inside the contact offset must remain flat.
fine = """4 2 2 0 24 .18 .00008 .08 .45 .006
.007 0 0 0 0 0 0
.008 0 0 0 0 0 0
.007 .001 0 0 0 0 0
.008 .001 0 0 0 0 0
0 1 2
1 3 2
0 0 0
"""
result = solve(fine)
for a,b in zip(result,result[4:]):
    assert math.dist(a[:2],b[:2]) < 1e-6

# A short edge cannot resolve a large relative impulse. Use compliant
# edges to isolate velocity diffusion and compare with uniform translation.
def impulse(other):
    scene = f"""3 1 2 0 720 .18 1e8 1e8 .45 .006
0 0 0 30 0 0 0
.01 0 0 {other} 0 0 0
0 .01 0 {other} 0 0 0
0 1 2
0 0 0
"""
    return solve(scene)[3][0]

assert abs(impulse(0) - .0015) < 1e-5
assert abs(impulse(30) - 30/720) < 1e-6

# Two parallel layers inside their combined shell should fall together.
# Starting in compression must not supply an outward velocity proportional
# to the inverse timestep.
layers = """0 2 6 2 3 0 720
3 .18 .00008 .08 .45 .006
3 .18 .00008 .08 .45 .006
0 0 0 0 0 0 0
1 0 0 0 0 0 0
0 1 0 0 0 0 0
0 0 .01 0 0 0 0
1 0 .01 0 0 0 0
0 1 .01 0 0 0 0
0 1 2
3 4 5
0 0 0 0 0 0
0 0 0 0 0 0
"""
for gap in (.01, .00005):
    points = solve(layers.replace(".01 ", f"{gap} "))
    for i in (6,12):
        for j in range(i,i+3):
            assert abs(points[j+3][2] - points[j][2] - gap) < 1e-6

# A prescribed lower layer must respect the same authored separation.
fixed = layers.splitlines()
for j in range(3,6):
    fixed[j] = fixed[j][:-1] + "1"
for j in range(11,13):
    fixed[j] += " 0 0 0 1 0 0 0 1 0"
held = solve("\n".join(fixed)+"\n")
assert all(abs(held[j][2]-.01) < 1e-6 for j in (9,10,11,15,16,17))

# A tiny purely normal approach is real compression, even within the
# grazing projection tolerance. A supported layer must stop immediately.
for u, w in ((0, 8), (2, 7)):
    # These slopes have exact binary offsets. Independent normalization
    # can still leave a small cross product on the tilted face.
    length = math.hypot(u, w)
    patch = [(0, 0, 0), (w/128, 0, -u/128), (0, 1/128, 0)]
    normal = ["0 0 2 6 0 0 2 3 0 720 1"] + [f"3 .18 .00008 .08 .45 {length/2048} 0 0 0 0 0 0 0 0 0 0"]*2
    for i in (0, 1):
        speed = -i*1e-5/length
        for x, y, z in patch:
            normal.append(f"{x+i*u/1024} {y} {z+i*w/1024} {u*speed} 0 {w*speed} {1-i} 0 1 1 1")
    pins = " ".join(str(x) for point in patch for x in point)
    normal += ["0 1 2", "3 4 5"] + ["0 0 0 0 0 0 0 0 0 0 0 0 " + pins]*2
    supported = solve("\n".join(normal)+"\n")
    for x, _, z in supported[9::6]:
        assert abs((x*u+z*w)/length - length/1024) < 1e-9

# Nearby material in the same rest sheet can move in plane within
# the shell. A 6 mm slit can narrow by 1 mm without a through-hit.
slit = """6 2 2 0 720 .18 .00008 .08 .45 .006
-1 0 0 .72 0 0 0
0 0 0 .72 0 0 0
0 1 0 .72 0 0 0
.006 0 0 0 0 0 0
1 0 0 0 0 0 0
.006 1 0 0 0 0 0
0 1 2
3 4 5
0 0 0
"""
narrowed = solve(slit)
assert abs(narrowed[9][0]-narrowed[7][0]-.005) < 1e-6

# When both layers gather the same corner pair, share closure once.
closing = layers.replace(".01 0 0 0", ".006 0 0 -.72")
points = solve(closing)
assert all(abs(points[j+3][2]-points[j][2]-.006) < 1e-6 for j in range(6,9))

# Only the small triangle sees the other face within the shell. Its
# correction must restore the whole clearance without a reciprocal gather.
patch = layers.split("0 0 .01")[0] + """.2 .2 .006 0 0 -.72 0
.3 .2 .006 0 0 -.72 0
.2 .3 .006 0 0 -.72 0
0 1 2
3 4 5
0 0 0 0 0 0
0 0 0 0 0 0
"""
points = solve(patch)
assert all(abs(points[j][2] - points[6][2] - .006) < 1e-6 for j in range(9,12))

# Two interlocking triangles of one sheet. Only edge interiors meet,
# so corner proximity cannot restore the 12 mm self-collision distance.
star = """6 2 2 0 720 .18 .00008 .08 .45 .006
0 1 .02 0 0 -14.4 0
-.866 -.5 .02 0 0 -14.4 0
.866 -.5 .02 0 0 -14.4 0
0 -1 0 0 0 0 0
.866 .5 0 0 0 0 0
-.866 .5 0 0 0 0 0
0 1 2
3 4 5
0 0 0
"""
crossing = solve(star)[6:]
assert min(z for _,_,z in crossing[:3]) - max(z for _,_,z in crossing[3:]) > .0119

# Two folds authored inside the shell retain their normal spacing.
stack = star.replace(".02 0 0 -14.4", ".006 0 0 -.72")
fold = solve(stack)[6:]
assert min(z for _,_,z in fold[:3]) - max(z for _,_,z in fold[3:]) > .00599

# Coincident authored faces separate, then the prescribed face crosses
# back through the mobile one. The sweep must stop the crossing.
touching = fixed.copy()
for j,z in ((11,-.01),(12,.01)):
    touching[j] = f"0 0 0 0 0 0 0 0 {z} 1 0 {z} 0 1 {z}"
# The numerical stopping tolerance must not enlarge a thin layer.
for initial in (0, .000002, .000025):
    text = "\n".join(touching).replace(".01 0 0 0 0", f"{initial} 0 0 0 0")
    separated = solve(text+"\n")
    for vertex in separated[15:18]:
        spacing = vertex[2]-separated[12][2]
        if initial:
            assert abs(spacing-initial) < 1e-6
        else:
            assert 0 < spacing < .000101

# A ray through an open sheet must not classify the half-space as interior.
sheet = fine.replace("4 2 2 0", "4 2 2 1").rsplit("0 0 0\n",1)[0]
sheet += "SHELL 1 1 -1 -1 1 1 -1 1 0 1 0 0 0 0 0 0 1\n"
sheet += "0 0 0 0 0 0 0 0 0 1\n"
assert solve(sheet) == result

# The shared world's STATE columns and the animated input cursor survive restart.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = root/"scene"
    src.write_text(scene)
    def run(name, tick, threads, folder, valid=True):
        dst = root/name
        rc = subprocess.run([sys.argv[1], src, dst, root/folder, str(tick), str(threads)]).returncode
        assert (rc == 0) == valid
        if valid:
            return dst.read_bytes()
    uninterrupted = run("all",8,1,"one")
    first = run("partial",4,8,"many")
    assert first == uninterrupted[:len(first)]
    (root/"partial").write_bytes(first+b"interrupted")
    assert run("partial",8,2,"many") == uninterrupted
    (root/"partial").write_bytes(bytes(len(uninterrupted)))
    run("partial",8,2,"many",False)
    assert (root/"one/checkpoint.json").read_bytes() == (root/"many/checkpoint.json").read_bytes()
    src.write_text(scene.replace(".18 ", ".19 "))
    run("bad",8,1,"many",False)

# The interiors of two perpendicular edges meet halfway through a step.
# All six vertices and both endpoints of the sweep miss the opposing face.
strip = """-.5 0 .05 0 0 -72 0
.5 0 .05 0 0 -72 0
.5 .02 .05 0 0 -72 0
"""
rail = """.123 -.5 0 0 0 0 1
.123 .5 0 0 0 0 1
.13 .5 0 0 0 0 1
"""
targets = ".123 -.5 0 .123 .5 0 .13 .5 0\n"
pair = "0 2 6 2 2 0 720\n3 .18 .00008 .08 .45 .006\n3 .065 .00015 .3 .22 .004\n"
pair += strip + rail + "0 1 2\n3 4 5\n0 0 0 0 0 0\n" + targets
assert min(z for _,_,z in solve(pair)[6:9]) > .009
fold = "6 2 2 0 720 .18 .00008 .08 .45 .006\n" + strip + rail
fold += "0 1 2\n3 4 5\n0 0 0\n" + targets
assert min(z for _,_,z in solve(fold)[6:9]) > .011

# An uneven tree must still find the same interior edge hit across subtrees.
# Put unrelated faces on either side of the pair in rest space.
isolated = solve(fold)[6:9]
for count in (1, 63, 129):
    n = 6 + 3*count
    text = f"{n} {2+count} 2 0 720 .18 .00008 .08 .45 .006\n" + strip + rail
    for i in range(count):
        x = (i+2)*(-1 if i%2 else 1)
        text += f"{x} 0 0 0 0 0 0\n{x} 1 0 0 0 0 0\n{x} 0 1 0 0 0 0\n"
    text += "".join(f"{i} {i+1} {i+2}\n" for i in range(0,n,3))
    assert solve(text + "0 0 0\n" + targets)[n:n+3] == isolated

# The decoys' boxes overlap the moving strip, but their edges miss it.
# Keep the only true through-hit beyond the first 4096-node traversal.
count = 4094
n = 6 + 3*count
decoy = "-1 -1 0 0 0 0 1\n-1 .1 0 0 0 0 1\n-.4 -1 0 0 0 0 1\n"
late = f"{n} {count+2} 2 0 720 .18 .00008 .08 .45 .006\n" + strip + rail
late += decoy*count
late += "".join(f"{i} {i+1} {i+2}\n" for i in range(0,n,3))
late += "0 0 0\n" + targets + "-1 -1 0 -1 .1 0 -.4 -1 0\n"*count
assert solve(late)[n:n+3] == isolated

# The decoy bounds enter the loaded spring's sweep after it has yielded.
# The larger tree needs a continuation, so replay must restore plastic history.
def retry(count):
    tri = [(-1,-1),(.1,-1),(-1,.1)]
    rows = [f"B2 2 {2+3*count} {1+count} 1 2 30 12 100 .6",
            "2 .001 0 0 0 0 0 0", f"{3*count} .001 0 0",
            "0 0 0 1 1 0 0 0","1 0 0 1 0 0 0 0"]
    rows += [f"{x} {y} -.006" for x,y in tri]*count
    rows += ["0 1 1"]+[f"{i} {i+1} {i+2}" for i in range(2,2+3*count,3)]
    rows += ["0 1 1 10000 10000 10 1","0 0 0 1100 0 0","0 0 0 0 0 0","0 0 0"]
    rows += [f"{x} {y} 0" for x,y in tri]*count
    return solve("\n".join(rows)+"\n")[3+3*count]


assert retry(1024) == retry(4097)


# A second traversal overflow on a later substep must also have no
# effect on time sampling, even if travel exceeds the shell.
def falling_strip(count, fps=360):
    n = 3 + 3*count
    text = f"{n} {1+count} 2 0 {fps} .18 .00008 .08 .45 .00003\n"
    text += strip.replace(".05 0 0 -72", "0 0 0 0") + decoy*count
    text += "".join(f"{i} {i+1} {i+2}\n" for i in range(0,n,3))
    text += "0 0 0\n" + "-1 -1 0 -1 .1 0 -.4 -1 0\n"*count
    return solve(text)[n:n+3]

assert falling_strip(2048) == falling_strip(0)
# A long frame polls the unfinished walk before its last sweep. Replay
# must produce the same final coordinates as the unobstructed strip.
assert falling_strip(2048, 40) == falling_strip(0, 40)

wall = "3 1 2 1 720 .18 .00008 .08 .45 .006\n" + strip + "0 1 2\n"
for shape in ("BOX .004 .5 .0005 .127 0 0", "SHELL 1 .123 -.5 0 .123 .5 0 .13 .5 0 0 0 0"):
    scene = wall + shape + " 0 0 0 1\n0 0 0 " + " ".join(shape.split()[-3:]) + " 0 0 0 1\n"
    assert min(z for _,_,z in solve(scene)[3:]) > .005

# A decaying curve passes through values below the normal float range in the
# bind pose, the sampled pose, the wind and the cloth itself. They act as zero,
# but a device that keeps subnormals can carry one into the result.
def decayed(x):
    text = wall.replace(" 0 0 -72 ", f" {x} {x} -72 ") + f"BOX .004 .5 .0005 .127 {x} 0 {x} 0 {x} 1\n"
    return text + f"{x} 0 {x} .127 {x} 0 0 {x} 0 1\n"

still = solve(decayed("0"))
for x in ("1e-40", "-3.25e-42", "1.4e-45", "1e-60", "-2.5e-310", "5e-324"):
    points = solve(decayed(x))
    assert len(points) == len(still) and all(
        abs(a-b) < 2**-126 for p, q in zip(points, still) for a, b in zip(p, q)), x
for x in ("1e39", "-1e400", "1e-", "x"):
    solve(decayed(x), False)

# The swept bounds must cover travel many times the triangle size.
fast = """3 1 2 1 720 .18 .00008 .08 .45 .006
0 0 .1 0 0 -144 0
.02 0 .1 0 0 -144 0
0 .02 .1 0 0 -144 0
0 1 2
BOX .5 .5 .0005 0 0 0 0 0 0 1
0 0 0 0 0 0 0 0 0 1
"""
assert min(z for _,_,z in solve(fast)[3:]) > .006

# A curved obstacle and a mesh subtree whose only nearby triangle is last.
rail = ".123 -.5 0 .123 .5 0 .13 .5 0 "
remote = "1 0 0 1 1 0 1 0 1 "
for shape in ("SPHERE .004 .127 0 0", "SHELL 17 "+remote*16+rail+"0 0 0"):
    hit = wall + shape + " 0 0 0 1\n0 0 0 " + " ".join(shape.split()[-3:]) + " 0 0 0 1\n"
    assert min(z for _,_,z in solve(hit)[3:]) > .005

# A distant sheet with a larger shell must leave the first patch bit-identical.
wide = fast.replace("3 1 2 1 720 .18", "0 2 6 2 2 1 720\n3 .18")
wide = wide.replace(".45 .006\n", ".45 .006\n3 .42 .00003 .012 .55 .008\n")
wide = wide.replace("0 1 2\n", """8 0 1 0 0 0 0
9 0 1 0 0 0 0
8 1 1 0 0 0 0
0 1 2
3 4 5
""").replace("0 0 0 0 0 0 0 0 0 1\n", "0 0 0 0 0 0 0 0 0 0 0 0 1\n")
assert solve(fast)[3:] == solve(wide)[6:9]

# Rotate the mesh, pins and wind together around gravity. This exercises
# negative coordinates and both halves of the coordinate transform.
def twin(rotated):
    def turn(x,y,z):
        return (-y,x,z) if rotated else (x,y,z)
    def emit(*args):
        return " ".join(map(str,args))+"\n"
    text = "4 2 4 0 24 .18 .00008 .08 .45 .006\n"
    for x,y in [(0,0),(.2,0),(0,.2),(.2,.2)]:
        text += emit(*turn(x,y,.15),0,0,0,int(x==0))
    text += "0 1 2\n1 3 2\n"
    for k in range(1,4):
        text += emit(*turn(1,2,3),*turn(.01*k,0,.15),*turn(.01*k,.2,.15))
    return solve(text)

for (x,y,z),p in zip(twin(False),twin(True)):
    assert math.dist((-y,x,z),p) < 1e-4

# A long rotating shell must transfer local motion near the pivot, not the
# velocity at the triangle centroid, which would launch the patch on tick 2.
pivot = """3 1 3 1 720 .18 .00008 .08 .45 .006
.003 -.19 .0009 0 0 -1 0
.004 -.19 .0009 0 0 -1 0
.003 -.189 .0009 0 0 -1 0
0 1 2
SHELL 1 -.02 -.2 0 .3 -.2 0 .3 .2 0 0 0 0 0 0 0 1
"""
pivot += f"0 0 0 0 0 0 0 {math.sin(-.015)} 0 {math.cos(.015)}\n"*2
track = solve(pivot)
assert all(.005 < z < .008 for x,y,z in track[3:])

# A coincident stack has no initial side. Keep the full multi-round
# walk and replay check on a stack separated by positive clearances
# entirely within the 12 mm self shell.
duplicates = 3100
stack_header = f"{3*duplicates} {duplicates} 2 0 720 .18 .00008 .08 .45 .006\n"


def stack_input(gap):
    rows = "".join(f"{x} {y} {i*gap} 0 0 0 0\n" for i in range(duplicates)
                   for x,y in ((0,0),(1,0),(0,1)))
    faces = "".join(f"{i} {i+1} {i+2}\n" for i in range(0,3*duplicates,3))
    return stack_header + rows + faces + "0 0 0\n"


solve(stack_input(0), False)
dense = stack_input(1e-6)
result = solve(dense)
assert len(result) == 6*duplicates and result == solve(dense)

patch = pressure_patch
points = solve(patch)
for start, end in zip(points[:3], points[3:]):
    assert abs(end[0]-start[0]-2/720**2) < 1e-7
    assert abs(end[2]-4/720**2) < 1e-8
# A step change of 20% would launch the patch in its first millisecond.
# Check both the start of the ramp and convergence to the actual rest length.
contract = patch.replace("0 1 1 1\n", "0 .8 1 1\n")
assert .999 < math.dist(*solve(contract)[3:5]) < 1
contract = contract.replace("2 0 720 1", "31 0 30 5") + "0 0 0 2 0 0\n"*29
shrunk = solve(contract)
assert abs(math.dist(*shrunk[-3:-1]) - .8) < .001
solve(patch.replace("0 1 1 1\n","0 -1 1 1\n"), False)

# One step at 720 Hz. Each vertex has mass 1/3 regardless of area.
# A constant traction gives A/3 per vertex. A radial traction also
# distinguishes the consistent load from a lumped one at each corner.
def field_triangle(side, kind, strength, frames=2, speed=0, units="", shape="PLANE"):
    text = (f"0 0 1 3 0 1 1 {frames} 0 720 1\n"
            f"3 {2/side**2} 1 1 .5 .001 {units} 0 0 0 0 0 0 0 0 0 0\n")
    for x, y in ((0, 0), (side, 0), (0, side)):
        text += f"{x} {y} 0 {speed} 0 0 0 0 1 1 1\n"
    sample = (f"0 0 0 0 0 0\n{kind} {shape} SPHERE 0 0 0 0 "
              f"0 0 -1 0 0 1 0 -1 0 0 -1 0 1 1 {strength} 0 0 0 0\n")
    return text + "0 1 2\n" + sample * (frames-1)


for side in (.2, 1., 2.):
    for x, y, z in solve(field_triangle(side, "FORCE", 10, units="T 3 .25"))[-3:]:
        assert math.isclose(z, 30 * side**2 / (2 * 720**2), rel_tol=1e-5)
sample = solve(field_triangle(1, "FORCE", 10, shape="POINT"))
normal = [1, 1/math.sqrt(2), 1/math.sqrt(2)]
for (_, _, z), a in zip(sample[-3:], normal):
    assert math.isclose(z, 5 * (sum(normal)+a) / (4 * 720**2), rel_tol=1e-5)

# For uniform transverse motion, choose B so the implicit midpoint
# rotation has tan(theta/2) = 1. An explicit kick gains energy here.
spin = field_triangle(1, "MAGNET", 5760, 17, 1, "T 2 .25")
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = root/"input"
    src.write_text(spin)
    def turn(name, tick):
        raw = root/name
        subprocess.run([sys.argv[1], src, raw, root/(name+"-restart"), str(tick), "1"], check=True)
        return raw.read_bytes()

    full = turn("spin", 16)
    assert turn("again", 16) == full
    assert turn("split", 7) == full[:8*3*12]
    assert turn("split", 16) == full
    track = list(struct.iter_unpack("<3f", full))[::3]
    assert abs(720*track[1][1]+1) < 1e-4
    for a, b in zip(track, track[1:]):
        assert abs(720*math.dist(a, b)-1) < 1e-4


# Very large finite turns approach a half turn without overflowing.
solve(field_triangle(1, "MAGNET", 1, units="T 1e30 1e20"), False)
for width in (1, 10, 100):
    reverse = solve(field_triangle(width, "MAGNET", 1e38, speed=1))
    assert abs(720*reverse[3][0]+1) < 1e-4

# Opposite samples on prescribed vertices of a large triangle cancel
# before multiplication by area. The free vertex must remain stationary.
opposed = """0 0 1 3 0 2 1 2 0 720 1
3 1 1 1 .5 .001 0 0 0 0 0 0 0 0 0 0
0 8 0 0 0 0 0 0 1 1 1
16 0 0 0 0 0 1 0 1 1 1
-16 0 0 0 0 0 1 0 1 1 1
0 1 2
0 0 0 0 0 0
MAGNET PLANE SPHERE 0 0 0 0 16 0 0 1 0 0 0 .1 0 0 -1 0 1 1 4e37 0 0 0 0
MAGNET PLANE SPHERE 0 0 0 0 -16 0 0 1 0 0 0 .1 0 0 -1 0 1 1 -4e37 0 0 0 0
16 0 0
-16 0 0
"""
assert solve(opposed)[3] == (0, 8, 0)

# Only the origin sees linear Drag. Interpolating the sampled forces
# would do positive work on the two corners moving the other way.
cutoff = field_triangle(1, "DRAG", 0, shape="POINT").splitlines()
for j, speed in enumerate((1, -2, -2), 2):
    row = cutoff[j].split()
    row[5] = str(speed)
    cutoff[j] = " ".join(row)
cutoff[-1] = cutoff[-1].replace("0 -1 0", "0 1.1 0", 1).replace("1 1 0 0 0 0 0", "1 1 0 1 0 0 0")
dragged = solve("\n".join(cutoff) + "\n")[-3:]
assert sum((720*z)**2 for _, _, z in dragged) < 9 - 1e-4

# A point force at the origin accelerates the other two corners radially.
radial = patch.replace("1 3 0 0 1", "1 3 0 1 1")
radial += "FORCE POINT SPHERE 0 0 0 0  0 0 0  0 0 1  0 -1 0  0 -1 0  1 1 10 0 0 0 0\n"
# A motionless, zero-strength analytic field routes the same patch through
# the device kernel. Compare the multirate result to the CPU kernel.
free = patch.replace("2 0 720 1", "2 0 30 5")
neutral = radial.replace("2 0 720 1", "2 0 30 5").replace("1 1 10 0 0 0 0", "1 1 0 0 0 0 0")
for cpu, gpu in zip(solve(free), solve(neutral)):
    assert math.dist(cpu, gpu) < 1e-5
moved = solve(radial)
assert moved[4][0] > points[4][0] and moved[5][1] > points[5][1]

# Moving the point force with its receivers preserves the radial load.
# The field evaluator needs world positions even though integration is local.
translated = radial.splitlines()
translated.insert(1, "O 2 0 0")
for i in (3, 4, 5):
    x, rest = translated[i].split(" ", 1)
    translated[i] = f"{int(x) + 8} {rest}"
translated[-1] = translated[-1].replace("  0 0 0  ", "  10 0 0  ")
for (x, y, z), expected in zip(solve("\n".join(translated) + "\n"), moved):
    assert math.dist((x - 8, y, z), expected) < 1e-6

# Isotropic air resistance also damps in-plane motion. The backward Euler
# factor for a unit substep times the drag rate is one half.
damped = solve(patch.replace("8 0 0 0 0 0 0\n", "8 0 0 0 0 0 720\n"))
assert abs(damped[3][0] - points[3][0]/2) < 1e-7
assert abs(damped[3][2] - points[3][2]/2) < 1e-9

# Zero incident pressure cannot act as a second air damper. A moving
# sheet without viscosity retains exactly its normal speed.
coast = patch.replace("0 8 0 0 0 0 0 0", "0 0 0 0 0 0 0 0")
coast = coast.replace("0 0 0 0 0 1 1 1\n", "0 0 10 0 0 1 1 1\n")
assert all(abs(z - 10/720) < 1e-7 for _, _, z in solve(coast)[3:])


# At a closed fold the incident area vectors cancel, but the two
# pressure reactions add. The shared corners carry two half-triangles
# at equal vertex mass. Reversing winding must not reverse the load.
folded = """0 0 1 4 0 0 2 2 0 720 1
4 2 1e8 1e8 .5 .01 0 0 1 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
0 1 0 0 0 0 0 0 1 1 1
0 1 0 0 0 0 0 0 1 1 1
0 1 2
1 0 3
0 0 10 0 0 0
"""
for i, (_, _, z) in enumerate(solve(folded)[4:]):
    assert abs(z - (2 if i < 2 else 1) * 61 / (3 * 720**2)) < 1e-8

# Uniform translation with the incident flow removes all relative load.
advected = folded.replace("0 0 0 0 0 1 1 1\n", "0 0 10 0 0 1 1 1\n")
assert all(abs(z - 10/720) < 1e-7 for _, _, z in solve(advected)[4:])
# A fractional velocity coefficient leaves 5 m/s relative speed.
partial = advected.replace(".01 0 0 1 ", ".01 0 0 .5 ")
assert abs(solve(partial)[4][2] - 10/720 - 2*.61*25/(3*720**2)) < 1e-8
# Turning off Wind must also turn off its velocity-dependent load.
calm = advected.replace("2 2 0 720", "2 3 0 720") + "0 0 0 0 0 0\n"
assert all(abs(z - 20/720) < 1e-7 for _, _, z in solve(calm)[8:])

# A small normal kick on a flat hinge has a first-order restoring
# moment. A chord spring cannot resist it to first order. The hinge
# must conserve momentum while giving both shared endpoints a reaction.
def kick(bend, velocity="0 0 .072"):
    data = f"""0 0 1 4 0 0 2 2 0 720 1
4 1 .00008 {bend} .5 .006 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
.5 1 0 {velocity} 0 0 1 1 1
.5 -1 0 0 0 0 0 0 1 1 1
0 1 2
1 0 3
0 0 0 0 0 0
"""
    return solve(data)[-4:]


assert kick(1, "0 .72 0") == kick(1e-6, "0 .72 0")
soft, stiff = ([z for _, _, z in kick(bend)] for bend in (1, 1e-6))
assert soft[2] > .000099 and stiff[2] < .00008
assert min(stiff[:2]) > .00002 and stiff[3] < -.00002
assert abs(sum(stiff) - .0001) < 1e-9

# A shallow pair closes in one step. Cancelling face normals at
# the closed fold must not erase the restoring force.
closed = """0 0 1 4 0 0 2 2 0 1024 1
4 1 .00008 .000001 .5 .006 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
.25 .015625 0 0 -32 0 0 0 1 1 1
.75 -.015625 0 0 0 0 0 0 1 1 1
0 1 2
1 0 3
0 0 0 0 0 0
"""
assert solve(closed)[-4][1] < -1e-4
assert solve(closed.replace("-32 0", "-24 0"))[-4][1] < -1e-4

pool.shutdown()
device_checks.result()
