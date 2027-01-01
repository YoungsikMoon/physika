"""Shared rigid workloads for the timing and fresh-process tests."""
import math
import random

from scenarios import Link, Piece, World, write


def body(i, x, y, z, size, angle=0, kind="ACTIVE"):
    shape = "BOX" if " " in size else "SPHERE"
    pose = f"{x} {y} {z} 0 {math.sin(angle / 2)} 0 {math.cos(angle / 2)} 1 1 1"
    scene.append(Piece(str(i), kind == "ACTIVE", 0, shape, "1 .5 0 .04 .1 1 0 1 .0005 1 .4 .5", pose, size))


def pile():
    rng = random.Random(9)
    for i in range(10000):
        body(
            i,
            i % 25 * 0.125 + rng.uniform(-0.01, 0.01),
            i // 25 % 25 * 0.125,
            0.2 + i // 625 * 0.14,
            ".05" if i % 2 else ".05 .05 .05",
            rng.random() * 0.2,
        )


def glued():
    for i in range(1000):
        x, y, z = i % 10, i // 10 % 10, i // 100
        body(i, x * 0.1, y * 0.1, 0.25 + z * 0.1, ".05 .05 .05")
        for step, coord in [(1, x), (10, y), (100, z)]:
            if coord:
                pose = f"{x * 0.1} {y * 0.1} {0.25 + z * 0.1} 0 0 0 1 1 1 1"
                scene.append(Link(f"c{i}_{step}", "FIXED", str(i-step), str(i), 1, 1, 1, 4, pose))


def dominoes():
    for i in range(10000):
        body(i, i % 100 * 0.065, i // 100 * 0.2, 0.1, ".01 .04 .1", 0.22 if i % 100 == 0 else 0)


def rain():
    body("plate", 0, 0, 1, "3 3 .005", kind="PASSIVE")
    rng = random.Random(3)
    for i in range(2000):
        body(
            i,
            -2.5 + i % 45 / 9,
            -2.5 + i // 45 / 9,
            rng.uniform(3, 81),
            ".01" if i % 2 else ".01 .01 .01",
            rng.random() * 6,
        )


def dense():
    # A 0.5 m face can overlap hundreds of triangles. Keep all 480
    # solver ticks so this also exercises pose reuse as the boxes settle.
    settings = "1 .5 0 0 0 1 0 0 0 1 .4 .5"
    for i in range(111):
        x, z = 0.65 * (i % 11 - 5), 0.65 * (i // 11 - 5)
        pose = f"{x} {1 + 0.003*i} {z} 0 0 0 1 1 1 1"
        scene.append(Piece(str(i), True, 0, "BOX", settings, pose, ".25 .25 .25"))

    def vertex(i, j):
        x, z = i / 20, j / 20
        height = 0.1 + 0.04 * math.cos(2*x) * math.sin(2*z)
        return f"{x} {height} {z}"

    points = {(i, j): vertex(i, j) for i in range(-90, 91) for j in range(-90, 91)}
    triangles = []
    for i in range(-90, 90):
        for j in range(-90, 90):
            a, b = points[i, j], points[i, j+1]
            c, d = points[i+1, j+1], points[i+1, j]
            triangles.extend((a, b, c, a, c, d))
    scene.append(Piece("floor", False, 0, "MESH", settings, "0 -.1 0 0 0 0 1 1 1 1", " ".join(triangles)))


CASES = [
    (pile, 60, 10000),
    (glued, 72, 1000),
    (dominoes, 96, 10000),
    (rain, 144, 2000),
    (dense, 481, 111),
]


def generate_input(source, generate, frames):
    global scene
    scene = []
    if generate is dense:
        dense()
        return write(source, World((0, -9.81, 0), 240, 1, 10, 1, 1, frames), *scene,
                     ("contact", "geometric_mean", "max"))
    body("floor", 0, 0, -0.5, "50 50 .5", kind="PASSIVE")
    generate()
    return write(source, World((0, 0, -9.81), 24, 10, 10, 1, 1, frames), *scene)
