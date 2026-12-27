# SPDX-License-Identifier: MIT OR Apache-2.0
"""Small physical references and a fresh-process restart of the strand worker."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def encode(scene):
    header, *rows = scene.strip().splitlines()
    guides = int(header.split()[1])
    if len(header.split()) == 13:
        header += " 0 0 0 0 0 0 0 0 0 0 0 0"
    data = bytearray((header+"\n").encode())
    sizes, clamps, normals, keys = [], [], [], []
    words = iter(" ".join(rows).split())
    for _ in range(guides):
        n, pins = next(words), next(words)
        values = [next(words) for _ in range(3+3*int(n))]
        sizes.append(int(n))
        clamps.append(int(pins))
        normals.extend(map(float, values[:3]))
        keys.extend(map(float, values[3:]))
    normals.extend([1., 1., 0.]*guides)
    data.extend(struct.pack(f"<{2*guides}I{len(normals)+len(keys)}f", *sizes, *clamps, *normals, *keys))
    for _ in range(int(header.split()[3])-1):
        values = [next(words) for _ in range(6+3*(sum(clamps)+guides))]
        data.extend((" ".join(values[:6])+"\n").encode())
        data.extend(struct.pack(f"<{len(values)-6}f", *map(float, values[6:])))
    assert not list(words)
    return data


def solve(scene, resume=None):
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        src, raw = folder/"input", folder/"positions"
        src.write_bytes(scene if isinstance(scene, bytes) else encode(scene))
        command = [sys.argv[1], src, raw]
        subprocess.run(command, check=True)
        result = raw.read_bytes()
        if resume:
            (folder/"packs").mkdir()
            for target, threads in ((7, 1), (resume-1, 4)):
                subprocess.run(command+[folder, str(target), str(threads)], check=True)
            assert raw.read_bytes() == result
        points = list(struct.iter_unpack("<3f", result))
        assert all(math.isfinite(x) for row in points for x in row)
        return points


# A free pair starts with translation and a separating velocity large
# enough to cross the old 1% clip in one millisecond. With mass rho*A*L/2
# per end the implicit relative step divides by 1+4*E*dt²/(rho*L²).
for reverse in (False, True):
    xs = [0., .1][::(-1 if reverse else 1)]
    data = encode(f"H4 1 2 1 1000 1 0 0 .00004 1000 1e5 1e5 0\n"
                  f"2 0 0 1 0 {xs[0]} 0 0 {xs[1]} 0 0")
    data = b"M1 1 0 0\n"+data.replace(b"2 1 1000", b"2 2 1000", 1)
    data += ("X "+" ".join(f"{x} 0 0 {1.2 if x else -.4} 0 0" for x in xs)
             +" 0 0 0 0 0 0 0 1 0\n").encode()
    a,b,c,d = solve(data)
    speed = ((c[0]-a[0])+(d[0]-b[0]))*500
    print("free strand centre velocity", reverse, speed)
    assert abs(speed-.4) < 1e-5
    assert abs(math.dist(c,d)-(.1+.0016/1.04)) < 2e-8


# A hinged hook swings through the original director. Its material
# curvature must keep its sign, including after a checkpoint restart.
hook = ("H4 1 4 60 60 24 0 0 .0005 1300 4e9 1.5e9 0\n"
        "4 1 0 0 1 0 0 0 .05 0 0 .1 0 .02 .15 0 .06\n"
        + "0 0 0 0 0 -9.81 0 0 0 0 0 1\n"*59)
points = solve(hook, resume=60)
assert min(p[0] for p in points[1::4]) < 0
for a, b, c in zip(points[::4], points[1::4], points[2::4]):
    assert (b[0]-a[0])*(c[2]-b[2]) - (b[2]-a[2])*(c[0]-b[0]) > .00075


# A vertically loaded half-cell has tension rho*A*L*g/2. Reconstruct
# the clamp reaction from EA*strain after the axial mode has settled.
for steps in (1, 4):
    for angular, cell in ((0, 0), (1e-7, .001), (100, .05)):
        scene = (f"H4 1 2 81 100 {steps} 0 0 .00004 1000 1e5 1e5 0 "
                 f"0 {angular} 0 0 {cell} 0 0 0 0 0 0 0\n"
                 "2 1 0 1 0 0 0 0 0 0 -.1\n"+"0 0 0 0 0 -10 0 0 0 0 1 0\n"*80)
        tip = solve(scene)[-1]
        assert abs(1e5*(-tip[2]/.1-1)-500) < 1, tip


def period(signal, fps):
    peaks = [i for i in range(1, len(signal)-1) if signal[i-1] < signal[i] >= signal[i+1]]
    assert len(peaks) >= 3, peaks
    return (peaks[-1]-peaks[0])/fps/(len(peaks)-1)


def cantilever(steps, drag):
    # Uniform transverse load. The clamp is at the centre of the
    # prescribed first cell. The free end carries half a cell of mass.
    length, radius, density, young, gravity = .03, 40e-6, 1300, 4e9, .05
    n, fps, frames = 8, 500, 360
    h = length/(n-.5)
    scene = f"H4 1 {n+1} {frames} {fps} {steps} 0 0 {radius} {density} {young} 1.5e9 {drag}\n"
    scene += f"{n+1} 2 0 1 0\n" + "".join(f"{h*i} 0 0\n" for i in range(n+1))
    scene += f"0 0 0 0 0 {-gravity} 0 0 0 {h} 0 0 0 1 0\n"*(frames-1)
    points = solve(scene)
    assert len(points) == frames*(n+1)
    tip = [-z for x, y, z in points[n::n+1]]
    rigidity = young*math.pi*radius**4/4
    mass_per_length = density*math.pi*radius**2
    if drag:
        expected = mass_per_length*gravity*length**4/(8*rigidity)
        measured = sum(tip[-50:])/50
    else:
        expected = 1.875104**2/(2*math.pi*length**2)*math.sqrt(rigidity/mass_per_length)
        measured = 1/period(tip, fps)
    print("cantilever", steps, drag, measured, expected)
    assert abs(measured/expected-1) < .03
    return measured


for drag in (0, 1):
    coarse, fine = (cantilever(steps, drag) for steps in (64, 128))
    assert abs(coarse/fine-1) < .01

# Single hinged segment with mass lumped at the free end.
length, gravity, fps, frames = .1, 9.81, 120, 520
scene = f"H4 1 2 {frames} {fps} 16 0 0 .00004 1300 4e9 1.5e9 0\n"
scene += f"2 1 0 1 0 0 0 0 {length*math.sin(.05)} 0 {-length*math.cos(.05)}\n"
scene += f"0 0 0 0 0 {-gravity} 0 0 0 0 1 0\n"*(frames-1)
points = solve(scene)
actual = period([p[0] for p in points[1::2]], fps)
reference = 2*math.pi*math.sqrt(length/gravity)
print("pendulum", actual, reference)
assert abs(actual/reference-1) < .01

# Two unequal guides, a rotating clamp director and nonzero intrinsic curvature.
scene = "H4 2 7 32 60 12 0 0 .00004 1300 4e9 1.5e9 1\n"
scene += "4 2 0 1 0 0 0 0 .01 0 0 .02 .002 0 .029 .004 .003\n"
scene += "3 2 0 1 0 0 1 0 .01 1 0 .02 1 0\n"
for i in range(1, 32):
    scene += f"0 0 1 0 0 -9.81 0 0 0 .01 0 0 0 1 0 .01 1 0 0 {math.cos(i/30)} {math.sin(i/30)} 0 1 0\n"
points = solve(scene, 32)
assert points[3] != points[-4]
for i in range(0, len(points), 7):
    assert points[i] == (0, 0, 0)
    for j in (0, 1, 2, 4, 5):
        assert math.dist(points[i+j], points[i+j+1]) < 1.02*math.dist(points[j], points[j+1])

# Two parallel fibres. Pressure vanishes at rest. Moving both clamps
# together should leave the tips farther apart than the clamps.
for compression in (0., .002):
    scene = "H4 2 6 12 100 16 0 0 .00004 1300 4e9 1.5e9 0\n"
    for x in (-.003, .003):
        scene += f"3 2 0 1 0 {x} 0 0 {x} 0 .01 {x} 0 .02\n"
    for i in range(1, 12):
        r = .003-min(i/6, 1)*compression
        scene += f"0 0 0 0 0 0 {-r} 0 0 {-r} 0 .01 {r} 0 0 {r} 0 .01 0 1 0 0 1 0\n"
    points = solve(scene)
    gaps = [b[0]-a[0] for a, b in zip(points[2::6], points[5::6])]
    if compression:
        assert 2*r < gaps[-1] < gaps[0]
    else:
        assert max(gaps) == min(gaps)

# The comb contains crossing rest guides. They must neither fail initial
# shell clearance nor inflate under the rest-density term.
crossing = """H4 2 6 2 60 16 0 0 .00004 1300 4e9 1.5e9 1
3 2 0 0 1 -.015 0 0 -.005 0 0 .005 0 0
3 2 0 0 1 0 -.015 0 0 -.005 0 0 .005 0
0 0 0 0 0 0 -.015 0 0 -.005 0 0 0 -.015 0 0 -.005 0 0 0 1 0 0 1
"""
samples = solve(crossing)
assert max(math.dist(a, b) for a, b in zip(samples, samples[6:])) < 1e-7
# Cross the first guide's mobile tip with the other's clamped edge.
clamped = """H4 2 6 2 60 16 0 0 .00004 1300 4e9 1.5e9 1
3 2 0 0 1 -.015 0 0 -.005 0 0 .005 0 0
3 2 0 0 1 0 -.005 0 0 .005 0 0 .015 0
0 0 0 0 0 0 -.015 0 0 -.005 0 0 0 -.005 0 0 .005 0 0 0 1 0 0 1
"""
samples = solve(clamped)
assert max(math.dist(a, b) for a, b in zip(samples, samples[6:])) < 1e-7

# The tip's initial crossing must not authorize dragging its pinned
# endpoint through the same clamped edge later.
driven = clamped.replace("0 0 0 0 0 0 -.015 0 0 -.005", "0 0 0 0 0 0 -.005 0 0 .005")
with tempfile.TemporaryDirectory() as directory:
    src = Path(directory)/"pin"
    src.write_bytes(encode(driven))
    conflict = subprocess.run([sys.argv[1], src, src.with_suffix(".raw")], capture_output=True)
    assert conflict.returncode and b"Pin conflict" in conflict.stderr, conflict

# Coincident authored pins in the comb are already attached to each other.
shared = """H4 2 6 2 60 16 0 0 .00004 1300 4e9 1.5e9 1
3 2 0 0 1 -.01 0 0 0 0 0 .01 0 0
3 2 0 0 1 0 -.005 0 0 .005 0 0 .015 0
0 0 0 0 0 0 -.01 0 0 0 0 0 0 -.005 0 0 .005 0 0 0 1 0 0 1
"""
samples = solve(shared)
assert max(math.dist(a, b) for a, b in zip(samples, samples[6:])) < 1e-7

# A root touching the midpoint at t=0 leaves and crosses the rotating
# clamp again at t=1/3. The end of the sweep is clear.
recross = shared.replace("-.01 0 0 0 0 0 0 -.005 0 0 .005 0 0 0 1 0 0 1",
                         "-.01 -.01 0 0 -.01 0 0 0 0 .01 0 0 0 0 1 0 0 1")
with tempfile.TemporaryDirectory() as directory:
    src = Path(directory)/"recross"
    src.write_bytes(encode(recross))
    conflict = subprocess.run([sys.argv[1], src, src.with_suffix(".raw")], capture_output=True)
    assert conflict.returncode and b"Pin conflict" in conflict.stderr, conflict

# A distant first guide must not collapse a millimetre segment near zero.
remote = solve("H4 2 4 1 60 12 0 0 .0001 1300 4e9 1.5e9 0\n"
               "2 1 0 0 1\n65536 0 0\n65536 1 0\n"
               "2 1 0 0 1\n0 0 0\n.001 0 0\n")
assert abs(remote[-1][0] - .001) < 1e-9
# A supported style is in equilibrium in its bind gravity. Releasing
# gravity exposes the stored reaction. Restoring from disk must retain it.
scene = "H4 1 4 24 60 32 0 0 .00004 1300 4e9 1.5e9 1 0 0 0 0 0 0 0 0 0 0 0 -9.81\n"
scene += "4 2 0 1 0 0 0 0 .01 0 0 .02 0 0 .03 0 0\n"
for tick in range(1, 24):
    scene += f"0 0 0 0 0 {-9.81 if tick < 12 else 0} 0 0 0 .01 0 0 0 1 0\n"
tips = solve(scene, 24)[3::4]
assert max(abs(p[2]) for p in tips[:12]) < 1e-7
assert max(p[2] for p in tips[12:]) > 1e-5

# Density is a sum over neighboring guides. A threshold above one
# distinguishes an overloaded bundle from a single close pair.
def bundle(target, viscosity=0, strength=3, cell=.012):
    scene = f"H4 5 15 12 100 16 0 0 .00004 1300 4e9 1 0 0 0 0 0 {cell} {target} {strength} {viscosity} 0 0 0 0\n"
    for i in range(-2, 3):
        x = .002*i
        scene += f"3 2 0 1 0 {x} 0 0 {x} 0 .01 {x} 0 .02\n"
    for tick in range(1, 12):
        scene += "0 0 0 0 0 0 "
        for i in range(-2, 3):
            x = i*(.002-.001*min(tick/6,1))
            scene += f"{x} 0 0 {x} 0 .01 "
        scene += "0 1 0 "*5+"\n"
    return solve(scene, 12)[14::15]


# Changing the voxel radius alone must not create a restoring force.
assert bundle(0, strength=0, cell=.001) == bundle(0, strength=0, cell=.012)
assert bundle(1.1)[-1][0] > bundle(10.)[-1][0]
assert max(abs(p[0]) for p in bundle(1.1, 1e5)) < .01

# Cross the small-host threshold. Include crowded leaves (>15 candidates)
# next to sparse ones and move the clamps beyond the reuse margin.
count = 704
scene = f"H4 {count} {3*count} 9 100 12 0 0 .00004 1300 4e9 1.5e9 1 0 0 0 0 .01 0 1 .1 0 0 0 0\n"
roots = [i*.0004 if i<32 else i*.007 for i in range(count)]
for x in roots:
    scene += f"3 2 0 1 0 {x} 0 0 {x} 0 .01 {x} 0 .02\n"
for frame in range(1, 9):
    scene += "0 0 0 0 0 -9.81 "
    for x in roots:
        y = .002*math.sin(frame*.7+x)
        scene += f"{x} {y} 0 {x} {y} .01 "
    scene += "0 1 0 "*count+"\n"
assert len(solve(scene, 9)) == 3*count*9

# An initially bent tip crosses its stress-free direction in one step.
# Damping must oppose the motion even at zero predicted bend or when the
# two unsigned angles happen to be equal.
def crossing_tip(rate, speed):
    data = encode(f"H4 1 3 1 1000 1 0 0 .00004 1000 1e6 1e6 0 0 {rate} 0 0 0 0 0 0 0 0 0 0\n"
                  "3 2 0 1 0 0 0 0 .1 0 0 .2 0 0")
    data = data.replace(b"3 1 1000", b"3 2 1000", 1)
    data += (f"X 0 0 0 0 0 0 .1 0 0 0 0 0 .2 .001 0 0 {speed} 0 0 0 0 0 0 0\n").encode()
    data += struct.pack("<9f", 0,0,0,.1,0,0,0,1,0)
    return solve(bytes(data))[-1][1]


for speed in (-1, -2):
    free = crossing_tip(0, speed)
    damped = crossing_tip(1000, speed)
    assert abs(damped-(.001+(free-.001)*math.exp(-1))) < 1e-6


# A horizontal free strand slides across a fixed strand. Friction acts
# only after contact in the first step and throughout the next step.
def slide(angular, cell, mu, closing=.5, speed=1):
    data = encode(f"H4 2 4 1 1000 1 0 0 .001 1000 1e6 1e6 0 0 {angular} 0 {mu} {cell} 0 0 0 0 0 0 0\n"
                  "2 2 1 0 0 0 -.1 0 0 .1 0\n2 0 0 1 0 -.05 0 .0021 .05 0 .0021")
    data = b"M1 1 0 0\n"+data.replace(b"4 1 1000", b"4 3 1000", 1)
    data += (f"X 0 -.1 0 0 0 0 0 .1 0 0 0 0 -.05 0 .0021 0 {speed} {-closing} "
             f".05 0 .0021 0 {speed} {-closing} ").encode()
    data += b"0 0 0 0 0 0 0 -.1 0 0 .1 0 1 0 0 0 1 0 "*2
    return solve(data)[-1]


for mu in (0., .1, .4):
    for rate, cell in ((0, .001), (1e-7, .001), (1e-7, .005)):
        assert math.dist(slide(rate, cell, mu), (.05, .002-.0009*mu, .002)) < 1e-8


# The first 0.1 mm closes the gap. Only the remaining compression
# generates a normal correction. Unloaded sliding loses no speed.
for closing in (0., .25, .75):
    depth = max(0., closing*.001-.0001)
    expected = (.05, .002-.1*(depth+closing*.001), .0021 if closing == 0 else .002)
    assert math.dist(slide(0., .001, .1, closing), expected) < 1e-8


# A sticking hit halfway through the first step keeps only free flight.
# Even below the search tolerance a free strand has no elastic load.
for speed in (.1, .001):
    assert math.dist(slide(0., .001, 1., .2, speed), (.05, speed*.0005, .002)) < 1e-8


# A vertical strand hits halfway through the step. A small axial
# compression changes the normal load but leaves tangential flight free.
data = encode("H4 2 4 1 1000 1 0 0 .001 1000 1e6 1e6 0 0 0 0 .0075 .001 0 0 0 0 0 0 0\n"
              "2 2 1 0 0 0 -.1 0 0 .1 0\n2 0 0 1 0 0 0 .0021 0 0 .1021")
data = b"M1 1 0 0\n"+data.replace(b"4 1 1000", b"4 3 1000", 1)
data += (b"X 0 -.1 0 0 0 0 0 .1 0 0 0 0 0 0 .0021 0 .001 -.2 "
         b"0 0 .1021 0 .001 -.2001 ")
data += b"0 0 0 0 0 0 0 -.1 0 0 .1 0 1 0 0 0 1 0 "*2
for point in solve(data)[6::4]:
    assert abs(point[1] - .0000005) < 1e-8


# A clamped joint rolling about its first edge keeps its signed bend.
# The outgoing velocity lands the free tip at the rotated position.
def roll_tip(rate, angle=2*math.pi/3, rotate=True):
    c, s = math.cos(angle), math.sin(angle)
    data = encode(f"H4 1 3 1 1000 1 0 0 .00004 1000 1e6 1e6 0 0 {rate} 0 0 0 0 0 0 0 0 0 0\n"
                  "3 2 0 1 0 0 0 0 .1 0 0 .2 .003 0")
    data = data.replace(b"3 1 1000", b"3 2 1000", 1)
    vy, vz = (3*(c-1), 3*s) if rotate else (0., 0.)
    data += (f"X 0 0 0 0 0 0 .1 0 0 0 0 0 .2 .003 0 0 {vy} {vz} 0 0 0 0 0 0\n").encode()
    data += struct.pack("<9f", 0,0,0,.1,0,0,0,c,s)
    return solve(bytes(data))[-1]


assert math.dist(roll_tip(1000), roll_tip(0)) < 1e-7
# With the tip left behind, director motion is relative. The response
# must remain continuous as the two bend planes pass through 90 degrees.
lo, hi = (roll_tip(1000, math.pi/2+offset, False) for offset in (-1e-5, 1e-5))
assert math.dist(lo, hi) < 1e-6


# Opposite outgoing tangents relative to the incoming frame have a
# well-defined bend difference at a right-angle joint. Turn the frame
# 179 degrees and the tip -1 degree. The correction points along +x.
def opposite_tip(rate, angle=math.pi, tip=math.pi/180):
    c, s = math.cos(tip), math.sin(tip)
    data = encode(f"H4 1 3 1 1000 1 0 0 .00004 1000 1e6 1e6 0 0 {rate} 0 0 0 0 0 0 0 0 0 0\n"
                  "3 2 0 1 0 0 0 0 .1 0 0 .1 .1 0")
    data = data.replace(b"3 1 1000", b"3 2 1000", 1)
    data += (f"X 0 0 0 0 0 0 .1 0 0 0 0 0 .1 .1 0 0 {100*(c-1)} {-100*s} 0 0 0 0 0 0\n").encode()
    data += struct.pack("<9f", 0,0,0,.1,0,0,0,math.cos(angle-tip),math.sin(angle-tip))
    return solve(bytes(data))[-1]


assert opposite_tip(10)[0] > opposite_tip(0)[0] + .002

# A small roll at a right angle rotates the tip proportionally to the
# roll. A polar-only gradient would give a finite axial displacement.
for angle in (.001, .01):
    tip = opposite_tip(1000, angle, 0)
    assert abs(tip[0]-.1) < .1*angle**2
    assert abs(tip[2]-.1*angle*(1-math.exp(-1))) < 1e-6


# Implicit force from projected diameter times dual length. Re = 1 and
# 3 also check Taylor's measured crossflow correlation independently.
for radius in (25e-6, 40e-6):
    for reynolds in (1, 3):
        speed = reynolds*1.5e-5/(2*radius)
        for length in (.05, .1):
            data = encode(f"H4 1 2 1 1000 1 0 0 {radius} 1300 4e9 1e9 1\n"
                          f"2 0 0 1 0 0 0 0 {length} 0 0")
            data = b"M1 1 0 0\n"+data.replace(b"2 1 1000", b"2 2 1000", 1)
            data += (f"X 0 0 0 .1 {speed} 0 {length} 0 0 .1 {speed} 0 0 0 0 0 0 0 0 1 0\n").encode()
            a, b, c, d = solve(data)
            assert abs((d[0]+c[0]-b[0]-a[0])*500-.1) < 1e-5
            transverse = (c[1]+d[1])*500
            mass = 1300*math.pi*radius**2*length
            cd = (speed/transverse-1)*1000*mass/(.6*speed*2*radius*length)
            assert abs(cd-(1.2+9/reynolds)) < .002
            assert abs(cd/(10.8/reynolds**.876)-1) < .06


# The common predictor for a falling straight chain loads every segment.
# Bound the displacement by the static response. One sweep of alternating
# edges cannot transmit the reaction from the root to the tip.
n = 8
data = f"H4 1 {n+1} 2 1000 1 0 0 .00004 1000 4e9 1e9 0\n"
data += f"{n+1} 1 0 1 0 " + " ".join(f"0 0 {-i/32}" for i in range(n+1))
points = solve(data+"\n0 0 0 0 0 -10 0 0 0 0 1 0\n")
for j, point in enumerate(points[n+1:]):
    # Extension bounded above by static weight for this first implicit step.
    static = 1000*10/4e9*j*(2*n-j)/(2*32**2)
    assert abs(point[2]+j/32) <= static+2e-8


# A common boost must not switch off friction between mobile strands.
def boosted_slide(boost, mu):
    header = f"H4 2 4 1 1000 1 0 0 .001 1000 1e6 1e6 0 0 0 0 {mu} " + "0 "*8
    data = encode(header.rstrip()+"\n2 0 1 0 0 0 -.1 0 0 .1 0\n2 0 0 1 0 -.05 0 .0021 .05 0 .0021")
    data = b"M1 1 0 0\n"+data.replace(b"4 1 1000", b"4 2 1000", 1)
    data += (f"X 0 -.1 0 0 {boost} 0 0 .1 0 0 {boost} 0 -.05 0 .0021 0 {boost+1} -.5 "
             f".05 0 .0021 0 {boost+1} -.5 0 0 0 0 0 0 1 0 0 0 1 0\n").encode()
    return solve(data)[-1][1] - boost*.001


assert boosted_slide(0, .1) < boosted_slide(0, 0)
assert abs(boosted_slide(-2, .1)-boosted_slide(0, .1)) < 1e-8


# Displaced clamps share a translation whose rounded frame increments
# differ. The limiting frame must follow both without substep drift.
def moving_clamps(boost):
    header = "H4 2 4 1 1000 1 0 0 .001 1000 1e5 1e5 0 0 0 0 .4 0 0 0 0 0 0 0 0"
    data = encode(header+"\n2 1 0 0 1 -.1 -.03 0 0 0 0\n2 1 0 0 1 .1 0 .0021 0 0 .0021")
    data = b"M1 1 0 0\n"+data.replace(b"4 1 1000", b"4 2 1000", 1)
    data += (f"X -.1 -.03 0 0 {boost} 0 0 0 0 0 {boost+1} 0 "
             f".1 0 .0021 0 {boost} 0 0 0 .0021 0 {boost+2} -.5 "
             f"0 0 0 0 0 0 -.1 {-.03+boost*.001} 0 .1 {boost*.001} .0021 0 0 1 0 0 1\n").encode()
    return solve(data)[-3][1] - boost*.001


assert abs(moving_clamps(0.)-moving_clamps(1.)) < 1e-8
