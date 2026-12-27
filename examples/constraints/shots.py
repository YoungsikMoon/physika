# SPDX-License-Identifier: MIT
"""Run with plain Python and an installed Physika wheel in a fresh directory."""
from math import cos, pi, sin
from pathlib import Path

import numpy as np

FRAMES = 60
FPS = 30


def panel(width, height, nx, ny, pleat):
    points = [(width*(x/nx-.5), pleat*sin(6*pi*x/nx), -height*y/ny)
              for y in range(ny+1) for x in range(nx+1)]
    faces = []
    for y in range(ny):
        for x in range(nx):
            a = (nx+1)*y+x
            b = a+nx+1
            faces.extend([(a, b, b+1), (a, b+1, a+1)])
    return np.array(points), np.array(faces)


def sphere():
    vertices = [np.array(v, float) for v in ((1,0,0), (0,1,0), (-1,0,0), (0,-1,0), (0,0,1), (0,0,-1))]
    faces = [(i, (i+1)%4, 4) for i in range(4)] + [((i+1)%4, i, 5) for i in range(4)]
    for _ in range(2):
        cache = {}
        def mid(i, j):
            key = tuple(sorted((i, j)))
            if key not in cache:
                m = vertices[i]+vertices[j]
                cache[key] = len(vertices)
                vertices.append(m / np.linalg.norm(m))
            return cache[key]
        refined = []
        for i, j, k in faces:
            a, b, c = mid(i, j), mid(j, k), mid(k, i)
            refined.extend([(i, a, c), (a, j, b), (c, b, k), (a, b, c)])
        faces = refined
    return np.array(vertices)*.45, np.array(faces)


def shoulder(t, x):
    phase = 2*pi*t
    angle = .42*sin(phase)
    return (.44*sin(phase) + x*cos(angle), .16*sin(2*phase), .12*(1-cos(2*phase)) + x*sin(angle))


GUST = {1: (0,0,0), 10: (0,0,0), 21: (6,9,0), 28: (6,9,0), 40: (0,0,0)}
# Leave 20 mm between the cloth and the crate for the contact shell.
CRATE_Z = .27 + .02
LIFT = {1: 0, 8: 0, 38: 1.25, 60: 1.25}


def geometry(name):
    if name == "sling":
        p, f = panel(2, .56, 20, 6, 0)
        x, _, y = p.T.copy()
        return np.column_stack((np.clip(x, -.4, .4) + .35*np.sign(x)*np.maximum(abs(x)-.4, 0),
                                y+.28, np.maximum(abs(x)-.4, 0))), f
    if name == "balloon":
        return sphere()
    if name == "cape":
        p, faces = panel(.68, 1.05, 10, 14, .045)
        p[:, 0] *= 1 - .75*p[:, 2]
        p[:11, 1] = 0
        return p, faces
    return panel(2.4, 1.6, 20, 14, .06)


def bake(name):
    import physika as pk
    scene = pk.Scene(fps=FPS, gravity=(0, 0, 0) if name == "balloon" else (0, 0, -9.81))
    p, f = geometry(name)
    mesh = scene.mesh(name, p, f)
    if name == "balloon":
        scene.cloth(mesh, material="rubber_sheet", air_drag=6, self_distance=0)
        a, b, c = p[f].transpose(1, 0, 2)
        volume = np.sum(np.cross(a, b)*c) / 6
        scene.rest_volume(mesh, {1: volume, 12: volume, 50: 5*volume}, pressure_scale=900)
    elif name == "cape":
        scene.cloth(mesh, air_drag=2, self_distance=0)
        for i in (0, 5, 10):
            scene.constraint("attach", (mesh, i), target=lambda t, x=p[i, 0]: shoulder(t, x))
    elif name == "sling":
        scene.cloth(mesh, air_drag=2, self_distance=0)
        crate = scene.box("crate", size=(.8,.62,.54), position=(0,0,CRATE_Z), mass=.45)
        for i in range(len(p)):
            if i%21 in (0,20):
                scene.constraint("attach", (mesh,i), target={k: p[i]+[0,0,z] for k,z in LIFT.items()})
            if i%21 in (6,14) and i//21 in (0,6):
                scene.constraint("attach", (mesh,i), crate, anchor=p[i]-crate.position)
    else:
        scene.cloth(mesh, wind=GUST, air_drag=1.5, self_distance=0)
        for i in range(0, 21, 2):
            # The last hook is reinforced.
            scene.constraint("glue", (mesh, i), target=p[i], rest=0, stiffness=1800,
                             break_force=1.6+i*.08 if i < 20 else None)
    take = scene.bake(Path(name + ".vsim"), frames=FRAMES)
    xyz = np.stack([take.array(i, "cloth", "P", width=3) for i in range(FRAMES)])
    events = take.array(FRAMES-1, "constraints", "cause", "<u4")
    print(name, "bounds", xyz.min((0, 1)), xyz.max((0, 1)), "breaks", np.count_nonzero(events))
    if name == "sling":
        pose = np.array([np.r_[take.array(i,"anchors","P"),take.array(i,"anchors","orient")] for i in range(FRAMES)])
        np.save("crate.npy", pose)
        print(pose[::10])
    if name == "curtain":
        print(take.constraint_events(FRAMES-1))
    np.save(name + ".npy", xyz)


if __name__ == "__main__":
    for shot in ("curtain", "balloon", "cape", "sling"):
        bake(shot)
