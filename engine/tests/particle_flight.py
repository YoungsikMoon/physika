# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare spray against small independent steps, including exactly simultaneous hits."""
from itertools import product
from math import dist, hypot, sqrt
from random import Random


def reference(p, v, drag):
    # Elastic, axis-aligned corner. Integrate speed by implicit midpoint in
    # small steps, then fold the straight ray at each wall. Reflection changes
    # direction alone, so speed is independent of when the crossings occur.
    speed = launch = hypot(*v)
    length = 0
    dt = .04 / 4096
    for _ in range(4096):
        mean = 2*speed/(1+sqrt(1+2*drag*dt*speed))
        length += dt*mean
        speed = 2*mean-speed
    end = [a+b*length/launch for a, b in zip(p, v)]
    return (*(.125+abs(x-.125) if i != 1 else x for i, x in enumerate(end)),
            *(a*speed/launch*(-1 if i != 1 and x < .125 else 1)
              for i, (x, a) in enumerate(zip(end, v))))


def shots(run, folder, k):
    rng = Random(19017)
    # Include zero-time impacts, glancing hits, two consecutive hits and misses.
    positions = [(.125 if i%3 == 0 else rng.uniform(.13, .6), 0,
                  .125 if i%4 == 0 else rng.uniform(.13, .6)) for i in range(96)]
    velocities = [(-rng.uniform(.01, 20), rng.uniform(-3, 3), -rng.uniform(.01, 20))
                  for _ in positions]
    expected = [reference(p, v, k) for p, v in zip(positions, velocities)]
    for cells in (1, 3, 7):
        faces = []
        for vertical in (False, True):
            for i, j in product(range(cells), repeat=2):
                def point(u, v):
                    x, y = 4*(i+u)/cells-2, 4*(j+v)/cells-2
                    return (0, y, x) if vertical else (x, y, 0)
                a, b, c, d = point(0, 0), point(0, 1), point(1, 1), point(1, 0)
                if rng.randrange(2):
                    a, b, c, d = b, c, d, a
                for tip in (b, d):
                    corners = [a, tip, c]
                    rng.shuffle(corners)
                    faces.append((*sum(corners, ()), *(0,)*9, 1, 0, 0))
        rng.shuffle(faces)
        rows = run(folder, positions=positions, velocities=velocities, mesh=faces,
                   radius=.125, mass=.125**2, drag=k)
        for i, (v, ref, row) in enumerate(zip(velocities, expected, rows)):
            assert hypot(*row[3:]) <= hypot(*v)+2e-5, (i, cells, k, row)
            assert min(row[0], row[2]) >= .125-1e-6, (i, cells, k, row)
            assert dist(row, ref) < 5e-5, (i, cells, k, row, ref)
def impacts(run, folder):
    # Departure close to the origin still takes finite time. After four
    # flights of 0.26 ms the fourth would end just past this step.
    row = run(folder, p=(0, 0, 0), v=(0, 0, -.0013), wall=(0, 1, 0, 0),
              floor=-.125, radius=.125, g=-10, dt=.001)[0]
    assert abs(row[5]+.0009) < 1e-6, row
    # Two stationary, frictionless faces cannot supply energy.
    for order in ((-1, 1), (1, -1)):
        faces = [(0, -2, 0, 0, 2, 0, a, 0, 4, *(0,)*9, 1, 0, 0) for a in order]
        row = run(folder, p=(0, 0, .125), v=(-1, 0, 0), radius=.125/sqrt(17), mesh=faces)[0]
        assert abs(hypot(*row[3:])-1) < 1e-5, row
    # Rotate vertices together with their velocities on a deforming face.
    wall = (0, 1, -1, 0, -1, -1, 0, 0, 2)
    floor = (0, 0, 0, 2, -2, 0, 2, 2, 0)
    motion = (0, 0, 0, .1, 0, 0, 0, 0, 0)
    for i in (0, 3, 6):
        faces = [(*floor[i:], *floor[:i], *motion[i:], *motion[:i], 1, 0, 0),
                 (*wall, *(0, 0, .25)*3, 0, 1, 0)]
        row = run(folder, p=(.125, 0, .125), radius=.125, v=(-1, 0, -1), mesh=faces)[0]
        assert abs(row[5]-.25) < 1e-5, row
    # Sliding friction at a moving wall cannot depend on the floor diagonal.
    a, b, c, d = (-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)
    for _ in range(2):
        faces = [(*a, *tip, *c, *(0,)*9, 0, 1, 0) for tip in (b, d)]
        faces.append((*wall, *(0, 3, 0)*3, 0, 1, 0))
        row = run(folder, p=(.125, .125, .125), v=(-1, 0, -1), radius=.125, mesh=faces)[0]
        assert abs(row[4]-3) < 1e-5, row
        a, b, c, d = b, c, d, a
    # Tangential acceleration cannot suppress a resolved normal rebound.
    row = run(folder, p=(0, 0, 128.125), radius=.125, v=(0, 0, -.03),
              wall=(0, 1, 0, 0), floor=128, g=(9.8, 0, -.1))[0]
    assert abs(row[5]-.026) < 1e-6, row

    # Drag cannot pull a grain through its rising support.
    for speed in (-1, 1):
        row = run(folder, p=(0, 0, .125), radius=.125, v=(0, 0, speed),
                  wall=(speed, 0, 0, 0), g=-10, drag=10, mass=.125**2)[0]
        assert abs(row[5]-speed) < 1e-5 and abs(row[2]-(.125+.04*speed)) < 1e-6, row
