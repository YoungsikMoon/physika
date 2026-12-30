# SPDX-License-Identifier: MIT OR Apache-2.0
"""Sample analytic forces in world coordinates and distribute them by triangle area."""
from itertools import product

import numpy as np

from .physika_fabrics import material_area


def unit(x):
    magnitude = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, magnitude, out=np.zeros_like(x), where=magnitude > 0)


def attenuation(bounds, x):
    low, high, power = bounds
    return np.where((high >= 0) & (high < x), 0., (1 + np.maximum(x-low, 0))**-power)


# Use an independent, repeatable lattice for the standalone turbulence field.
_lattice = np.random.default_rng(0).permutation(256)
_gradients = np.array([np.roll([a, b, 0], k) for k in range(3) for a, b in product((-1, 1), repeat=2)])


def noise(x):
    cell = np.floor(x)
    offset = x-cell
    cell = (cell % 256).astype(int)
    blend = offset**3 * (10 + offset * (6*offset - 15))
    value = np.zeros(len(x))
    for corner in product((0, 1), repeat=3):
        index = 0
        for i, step in enumerate(corner):
            index = _lattice[(index + cell[:, i] + step) % 256]
        direction = _gradients[index % len(_gradients)]
        weight = np.where(corner, blend, 1-blend).prod(axis=1)
        value += weight * ((offset-corner) * direction).sum(axis=1)
    return value


def sample(f, x, v, dt, frame):
    axis, kind = np.asarray(f["axis"]), f["kind"]
    offset = x - f["origin"]
    height = offset @ axis
    along = height[:, None] * axis
    across = offset - along
    point = f["shape"] == "POINT"
    delta = offset if point else across if f["shape"] == "LINE" or kind == "VORTEX" else along
    dist = np.linalg.norm(delta, axis=1)
    fall = f["falloff"]
    weight = f["weight"] * attenuation(f["distance"], dist if fall == "SPHERE" else abs(height))
    if fall == "TUBE":
        weight *= attenuation(f["radial"], np.linalg.norm(across, axis=1))
    if fall == "CONE":
        angle = np.degrees(np.arccos(np.clip(unit(offset) @ axis, -1, 1)))
        weight *= attenuation(f["radial"], angle)
    enabled = ((height*f["side"] >= 0) & (weight > 0))[:, None]
    strength, damping = f["strength"], f["damping"]
    if f["noise"] > 0:
        rng = np.random.default_rng((f["seed"] + frame) % 2**32)
        perturb = rng.uniform(-1, 1, 2) / (1 + rng.random(2)) * f["noise"]
        strength += perturb[0]
        damping += perturb[1]
    scale = weight[:, None] * strength
    if kind == "FORCE":
        load = unit(delta)*scale*dt
        if f["inverse_square"]:
            load /= np.where(dist < np.finfo("f4").eps, np.inf, dist**2)[:, None]
    elif kind == "VORTEX":
        tangent = np.cross(axis, delta)
        load = (unit(tangent)*dist[:, None]*scale*dt if point else
                (tangent + np.cross(axis, tangent)*scale)*scale*dt - v)
    elif kind == "MAGNET":
        direction = axis if f["shape"] == "PLANE" else unit(np.cross(axis, delta))
        # v here is displacement per frame. Hand the rate to the integrator
        # so each substep uses its own velocity, including after contact.
        return (np.where(enabled, -v * weight[:, None] * f["flow"], 0.),
                np.where(enabled, direction*scale*dt, 0.))
    elif kind == "HARMONIC":
        spring = (f["size"]*unit(delta)-delta)*scale*dt
        return np.where(enabled, spring - 2*damping*np.sqrt(abs(strength))*v, 0.)
    elif kind == "DRAG":
        speed = np.linalg.norm(v, axis=1) / dt
        rate = (min(strength, 2)*speed + min(damping, 2))*weight
        return np.where(enabled, -v*rate[:, None], 0.)
    elif kind == "TURBULENCE":
        q = (x if f["global_coords"] else offset + axis) / (f["size"] or 1)
        def octaves(p):
            return (4*noise(p) + 2*noise(2*p) + noise(4*p)) / 7
        load = np.column_stack([octaves(np.roll(q, -i, axis=1)) for i in range(3)]) * scale*dt
    else:
        raise ValueError(f"Unknown field kind {kind}. Use FORCE for a radial load.")
    return np.where(enabled, load - v * weight[:, None] * f["flow"], 0.)


def acceleration(setup, drive, tick, x, v):
    faces = setup["triangle"]

    def shares(area, density):
        lumped = area * density / 3
        return np.bincount(faces.ravel(), np.repeat(lumped, 3), minlength=len(x))

    original = setup.get("mass_area")
    mass = shares(original if original is not None else material_area(setup["rest"], faces), drive["density"])
    area = shares(material_area(x, faces), 1.)
    dt = drive["seconds"]
    scale = np.divide(area, mass, out=np.zeros_like(area), where=mass > 0)[:, None]
    pull, magnetic = np.zeros_like(v), None
    for f in drive["fields"]:
        load = sample(f, x + drive["origin"], v*dt, dt, tick+1)
        if f["kind"] == "MAGNET":
            load, field = load
            magnetic = field if magnetic is None else magnetic + field
        pull += load
    return dict(pull=pull*scale, magnetic=None if magnetic is None else magnetic*scale)
