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
