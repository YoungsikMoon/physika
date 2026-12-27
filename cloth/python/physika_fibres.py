# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fibres for physika_hair: what one hair is. SI units.

A hair's own stiffness and weight follow from its diameter, Young's modulus and density: keratin is much the same in all of them, so what
makes fur fur and bristle bristle is how thick it is and how long."""

# Diameters. Human: means of 72 um (Caucasian) and 77 (Asian), density 1320 to 1340 kg/m3 (Treeby et al. 2007, J. Acoust. Soc. Am.); fine and coarse
# are ends of the usual range, not a standard. Rabbit: guard hair 50 to 60 um and 3 to 4 cm, awn 25 to 30, down 15 and 2.5 to 3 cm (review in
# Applied Sciences 11(1) 373, 2021). Horse tail: 75 to 280 um. Bristle: hog, a round number. Known from summaries of these, the papers were not read in full.
# Young's modulus: 4 GPa, the usual round number for dry keratin fibres.
FIBRES = {
    'fine': dict(name='Fine Hair', diameter=55e-6, young=4e9, density=1320.),
    'human': dict(name='Human Hair', diameter=74e-6, young=4e9, density=1320.),
    'coarse': dict(name='Coarse Hair', diameter=100e-6, young=4e9, density=1320.),
    'down': dict(name='Soft Underfur', diameter=15e-6, young=4e9, density=1320.),
    'awn': dict(name='Fur', diameter=28e-6, young=4e9, density=1320.),
    'guard': dict(name='Guard Hair', diameter=55e-6, young=4e9, density=1320.),
    'mane': dict(name='Mane and Tail', diameter=150e-6, young=4e9, density=1320.),
    'bristle': dict(name='Bristle', diameter=250e-6, young=4e9, density=1320.),
}

# How hairs of a groom rub: along each other, along skin and other bodies, how much they cling, and what their own bending loses.
RUB = dict(friction=.3, grip=.3, cling=2., damping=.003, air=1.)
