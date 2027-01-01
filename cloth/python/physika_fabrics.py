# SPDX-License-Identifier: MIT OR Apache-2.0
"""Real fabrics by name, each as the `fabric` of physika_cloth. Measured, nothing fitted.
Of leather and rubber only what is said there is measured. kg/m2; warp, weft, shear in N/m; bending in N m;
thickness in m."""


def _fabric(density, warp, shear, bend, friction, thickness, linearity=1.):
    """warp and bend: one number for both ways, or (warp, weft)."""
    (warp, weft), (along, across) = (q if isinstance(q, tuple) else (q, q) for q in (warp, bend))
    return dict(density=density, warp=warp, weft=weft, shear=shear, linearity=linearity, bend_warp=along,
                bend_weft=across, friction=friction, thickness=thickness)


FABRICS = {
    # Soft plain cotton, C5 of Kuijpers, thesis, University of Manchester 2017, tables 3.1 and 5.1, bending
    # by Kawabata's tester, appendix 7. Drape 56 % measured, 56 % computed.
    'cotton': _fabric(.081, (3726, 1557), 31.538, (5.492e-6, 2.158e-6), .45, .285e-3),
    # A finished denim, the one 18 judges liked best of 49: Soni, Kolhatkar, Laddha, Fiber Fabric & Fashion Research
    # Journal 1(2), 2021, tables 2 and 3. One value for warp and weft. Extension from WT 15.8 and LT .749 at 500 gf/cm,
    # G 3.51 gf/cm degree, B .273 gf cm2/cm, MIU .207. No drape was measured.
    'denim': _fabric(.3536, 5810, 197.2, 26.77e-6, .207, .803e-3, .749),
    # T-shirt cloth: plain single jersey, all cotton, sample A of Ramaiah, Radhalakshmi, Nachane, Comparative Analysis of
    # Low-Stress Mechanical Properties of Woven and Knitted Apparel Fabrics, fibre2fashion 5963, tables 2 and 3, before
    # finishing. One value for both ways. WT 32.78, LT .632 at 500 gf/cm, G .47, B .0066, MIU .205. No drape was
    # measured. A knit's edges curl; that is not in here.
    'jersey': _fabric(.1255, 2363, 26.4, .6472e-6, .205, .919e-3, .632),
    # S2 of Kuijpers, the same way. Drape 31 % measured, 41 % computed.
    'silk': _fabric(.088, (2582, 1762), 13.717, (3.432e-6, 1.177e-6), .22, .223e-3),
    # Sheep garment leather. Bending and thickness are measured: L4 of Study on Effect of Leather Rigidity and Thickness
    # on Drapability of Sheep Garment Leather, Materials 14, 4553 (2021), table of samples, 124.55 mN mm. Weight, stretch,
    # shear and friction are ordinary values and nobody's measurement: no source with all of them was open.
    'leather': _fabric(.65, 5000, 1700, 124.55e-6, .4, .96e-3),
    # A sheet of soft rubber, 1 mm: reckoned from Young's modulus 2 MPa, Poisson's ratio .5 and 1100 kg/m3, not measured.
    'rubber': _fabric(1.1, 2000, 667, 222e-6, .8, 1e-3),
}


# Coordinates of the named materials on the modifier controls (kg per
# point, tension, shear, bending, damping). The SI values live above.
PRESETS = dict(cotton=(.3, 15, 15, .5, 5), denim=(1, 40, 40, 10, 25),
               leather=(.4, 80, 80, 150, 25), rubber=(3, 15, 15, 25, 25),
               silk=(.15, 5, 5, .05, 0), jersey=(.45, 14, 10, .1, 5))


def grain(normals):
    """Warp along the projected vertical, along X for near-horizontal faces."""
    import numpy as np

    vertical = np.array([0., 0., 1.])
    tangent = vertical - normals[:, 2:3] * normals
    tangent[np.linalg.norm(tangent, axis=1) <= .3] = (1., 0., 0.)
    tangent -= normals * np.sum(normals * tangent, axis=1, keepdims=True)
    return tangent / np.linalg.norm(tangent, axis=1, keepdims=True)


def stretch(fabric, tension, area_mass, edge, metres=1.):
    """Convert the modifier spring scale to N/m and retain the measured stiffness floor."""
    spring = 1000 / edge * (fabric['density'] / area_mass * metres**2)
    for direction in ('warp', 'weft'):
        fabric[direction] = max(fabric[direction], max(.01, tension) * spring)
    return spring


SLIDER = {'density': 0, 'warp': 1, 'weft': 1, 'shear': 2, 'bend_warp': 3, 'bend_weft': 3}


def from_controls(mass, tension, shear, bending):
    """Log-space interpolation calibrated at the six presets and the initial modifier settings."""
    import math
    import numpy as np

    if mass <= 0:
        raise ValueError("Use a positive vertex mass.")
    # NumPy's scalar and SIMD paths can round the same inputs differently.
    # Keep this small calibration in scalar arithmetic so a resume gets the same fabric.
    controls = mass, max(.01, tension), max(.01, shear), max(.0001, bending)
    knobs = [math.log(value) for value in controls]
    labels = list(PRESETS) + ['cotton']
    # Modifier properties are stored in binary32. Keep the new modifier's
    # reduced shear out of the calibration of the physical units.
    presets = np.array([PRESETS[k][:4] for k in labels], np.float32).tolist()
    units = [[math.log(value) for value in row] for row in presets]
    centres = units.copy()
    centres[-1] = units[-1].copy()
    centres[-1][2] = math.log(5)
    query = knobs.copy()
    low = min(row[0] for row in units)
    if knobs[0] < low:
        light = math.log(.08)
        cotton = units[-1][0]
        query[0] = cotton + (low - cotton) / (low - light) * max(0., knobs[0] - light)
    distance = [math.fsum(abs(a - b) for a, b in zip(row, query)) for row in centres]
    weights = [max(d, 1.e-12) ** -2 for d in distance]
    total = math.fsum(weights)
    weights = [w / total for w in weights]
    result = {}
    for key in FABRICS['cotton']:
        values = [FABRICS[k][key] for k in labels]
        if key in SLIDER:
            column = SLIDER[key]
            values = [math.log(value) - row[column] for value, row in zip(values, units)]
            result[key] = math.exp(math.fsum(v * w for v, w in zip(values, weights)) + knobs[column])
        else:
            result[key] = math.fsum(v * w for v, w in zip(values, weights))
    return labels[min(range(len(labels)), key=distance.__getitem__)], result


def material_area(x, faces):
    """Square metres of fabric before a new rest shape imposes strain."""
    import numpy as np

    a, b, c = x[faces].transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b-a, c-a), axis=1) / 2


def effective_area(x, faces):
    """Infer the area represented by the middle half of a mesh, weighted by face area."""
    import numpy as np

    points, indices = np.unique(faces, return_inverse=True)
    compact = indices.reshape(-1, 3)
    xyz = x[faces]
    left, right = (np.roll(xyz, k, axis=1) - xyz for k in (-1, 1))
    magnitude = np.linalg.norm(np.cross(left, right), axis=2)
    areas = .5 * magnitude[:, 0]
    total = areas.sum()
    if not total:
        return total
    wedges = np.arctan2(magnitude, (left * right).sum(axis=-1))
    angles = np.bincount(indices.ravel(), weights=wedges.ravel())
    shares = np.bincount(indices.ravel(), weights=np.repeat(areas / 3, 3))
    links = np.sort(np.stack((compact, np.roll(compact, 1, axis=1)), axis=-1).reshape(-1, 2))
    links, multiplicity = np.unique(links, axis=0, return_counts=True)
    boundary = np.unique(links[multiplicity == 1])
    shares[boundary] *= 2 * np.pi / np.maximum(.5, angles[boundary])
    size = shares[compact].mean(axis=1)
    rank = np.argsort(size)
    bounds = np.clip(np.cumsum(areas[rank]) / total, .25, .75)
    middle = np.average(size[rank], weights=np.diff(bounds, prepend=.25))
    return middle * len(points) * total / shares.sum()


def contact(fabric, mass, air=1., self_friction=5.):
    """A modifier's default collider friction is five. Air resistance is per second."""
    fabric['grip'] = fabric['friction'] / 5
    fabric['friction'] *= self_friction / 5
    fabric['drag'] = .01 / .001**.5 * air / mass


def chamber(scale, target, initial):
    """Pressure coefficients in Pa for scale * (target / current - 1).

    The library uses gas * (initial / current - 1) + more. Keep uniform
    pressure separate so that opening the shell removes only the feedback.
    """
    return dict(gas=scale * target / initial, more=scale * (target / initial - 1))


def carry_grain(initial, rest, triangles, warp):
    """Advect the initial warp tangent by the triangle's deformation gradient."""
    import numpy as np

    a, b, c = initial[triangles].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    across = np.cross(normal, warp)
    # Barycentric tangent coordinates, up to the common squared area.
    u = np.sum(across * (c-a), axis=1)
    v = np.sum(across * (a-b), axis=1)
    a, b, c = rest[triangles].transpose(1, 0, 2)
    tangent = (b-a)*u[:, None] + (c-a)*v[:, None]
    return tangent / np.linalg.norm(tangent, axis=1, keepdims=True)


def settling(arriving, leaving):
    """Settle changed lengths on both sides of a key, including where the motion stops."""
    if arriving is None:
        return leaving
    return arriving if leaving is None else arriving | leaving


def resized(before, after):
    """Vertices incident to a changed intrinsic length. A rigid transform has no effect."""
    import numpy as np

    n = len(after["rest"])
    if len(before["rest"]) != n:
        return np.ones(n, bool)
    mask = np.zeros(n, bool)
    tolerance = 1.e-6 * np.abs(after["rest"]).max()

    def lengths(scene, ids, field):
        values = scene.get(field)
        lines = scene["rest"][ids]
        if field == "strut_length":
            return values if values is not None else np.linalg.norm(lines[:, 0] - lines[:, 1], axis=-1)
        size = np.linalg.norm(lines - np.roll(lines, 1, axis=1), axis=-1)
        return size if values is None else size * values[:, None]

    for name, field in (("triangle", "shrink"), ("strut", "strut_length")):
        ids = after.get(name)
        if ids is None or name == "strut" and not np.array_equal(ids, before.get(name)):
            continue
        old, new = (lengths(q, ids, field) for q in (before, after))
        changed = ~np.isclose(old, new, rtol=1.e-6, atol=tolerance)
        mask[ids[changed.any(axis=1) if changed.ndim == 2 else changed]] = True
    return mask if mask.any() else None
