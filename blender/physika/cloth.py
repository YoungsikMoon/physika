# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's Cloth modifier, computed by Physika's cloth library. Soft bodies (soft.py) are read, solved and played by the same code.

The modifier stays what it is, with its panel and its place in the stack. Read turns the scene into what the
library takes, frame by frame, with all cloths that push each other. Take solves it in a thread and writes each frame as a file of Blender's own cloth
cache. Playback hands these files to Blender, which from then on plays, saves and frees them as if it had made them.

What Blender's numbers mean was measured from outside, on free sheets (5.2.1; design notes, cloth-new.md, "Blender's
clock, wind and pressure"). Its cloth has a clock of its own that goes on by 1/31.6 s a frame at any frame rate, and
a weight per point, so that a default table cloth weighs 350 kg/m2. Its forces only make sense against that weight:
they are taken as accelerations here, and the cloth gets the weight of the real fabric. By its own clock:

  mass         kg per point of the mesh
  wind S       presses with 20 S / fps N/m2 (w.n) n
  pressure     1000 N/m2 times scale (pressure + V0 / V - 1). Here only in a closed piece or one sewn all round, else scale times pressure
  air damping  D takes .316 D / mass of the speed per second
  pin weight   w below 1 is a spring of 1000 N/m times pin stiffness times w^4, by the mean length of an edge
  shrink       .2 makes the rest shape .8 as wide

Fabrics: Blender's presets stand for the fabrics that they are named after, which have measured values. A slider
moved away from its preset moves the measured value by the same factor."""
import base64
import collections
import contextlib
import ctypes
import functools
import hashlib
import heapq
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
import traceback
import types
import uuid

import bpy
from mathutils import Matrix
from mathutils.bvhtree import BVHTree
import numpy as np

from . import cloth_fields, diagonals, supported
from .cloth_springs import internal_springs
from .dynamics import frame_position, go_to, sample_frame
from .export import animated, before_modifier, own_cache

BREAK = 'physika_tear_strength' # attribute of an edge that is sharp or sewn, N/m. The others are those of Soft Body
HARD = 1e4 # N/m, a strut without a stiffness: 1 N pulls it a tenth of a millimetre longer
CLOCK = math.sqrt(.001) # seconds a frame in Blender's cloth
EVERY = 10              # frames between saved states
FLAT = .03 # height of a triangle over its longest side, below which it is made anew, see mended()
NEAR = 3e-4 # m, as thick as cotton: two points that are further apart, or a tenth of the other sides there, are never made one

from .physika_fabrics import PRESETS, SLIDER as SLIDER, grain as warp_direction, stretch, from_controls, effective_area, contact, chamber, resized as jumped
from .physika_fabrics import carry_grain, settling, material_area


def dress(obj, material, pins):
    """A Cloth modifier with a fabric's preset. The modifier is all there is, nothing is noted elsewhere. Pins None: as they are, '': none."""
    if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH' or not obj.is_editable:
        raise ValueError('Pass a local mesh.')
    if material not in PRESETS:
        raise ValueError(f'Choose a material from {", ".join(PRESETS)}.')
    if pins is not None and (not isinstance(pins, str) or pins and pins not in obj.vertex_groups):
        raise ValueError(f'{obj.name} has no vertex group {pins!r}.')
    mod = modifier(obj) or obj.modifiers.new('Cloth', 'CLOTH')
    s = mod.settings
    s.mass, s.tension_stiffness, s.shear_stiffness, s.bending_stiffness, s.tension_damping = PRESETS[material]
    s.compression_stiffness, s.compression_damping, s.shear_damping = s.tension_stiffness, s.tension_damping, s.tension_damping
    if pins is not None:
        s.vertex_group_mass = pins
    fitted(obj)
    return dict(ok=True, object=obj.name, modifier=mod.name, material=material, pins=s.vertex_group_mass or None)


# Sliders at zero: a hanging sheet gets about as long as Blender's, whose springs still hold a little there.
LEAST = dict(tension=.01, shear=.01, bending=.0001)


class Refused(ValueError):
    """Something in the scene that the new cloth can't do. The text says what and what to do instead."""


_library = None


@functools.cache
def able():
    """Whether this processor knows what the library is compiled for. One without AVX2 (before 2013, and some cheap ones after)
    would end Blender in the middle of a word."""
    if platform.machine().lower() not in ('x86_64', 'amd64'):
        return True
    if sys.platform == 'win32':
        import ctypes
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40)) # PF_AVX2_INSTRUCTIONS_AVAILABLE
    try:
        return ' avx2 ' in Path('/proc/cpuinfo').read_text()
    except OSError:
        return True


def library():
    global _library
    if _library is None:
        if not able():
            raise RuntimeError("Physika's cloth needs a processor with AVX2, and this one has none.")
        from .physika_cloth import Library
        host = {'darwin': 'macos-arm64', 'win32': 'windows-x64'}.get(sys.platform, 'linux-x64')
        folder = Path(__file__).parent / 'bin' / host
        found = [Path(p)] if (p := os.environ.get('PHYSIKA_CLOTH')) else list(folder.glob('*physika_cloth-*')) # with its contents' number: build.py
        if len(found) != 1 or not found[0].is_file():
            raise RuntimeError(f'There has to be one cloth library in the extension, in {folder}: {[p.name for p in found]}')
        _library = Library(found[0])
        cloth_fields.gate = _library.q
    return _library


def _drawn_by():
    """The graphics that Blender itself uses, by name. Without a window it knows none."""
    import gpu
    try:
        name = gpu.platform.renderer_get()
    except Exception: # SystemError in the background
        return ''
    return '' if 'llvmpipe' in name or 'Basic Render' in name else name.split('/PCIe')[0].strip()


def missing():
    """Why nothing is computed on this computer, in words for the user, or ''. PHYSIKA_PROCESSOR=1 in the environment lets the
    processor do it where there is no supported card: for tests and as a reference. It takes many times longer."""
    if os.environ.get('PHYSIKA_PROCESSOR'):
        return ''
    try:
        lib = library()
    except (RuntimeError, OSError) as exc: # no library for this machine
        return str(exc)
    return '' if set(lib.devices) - {'cpu'} else supported.sentence(lib.trouble, _drawn_by())


def chosen():
    """Cloth and solids use the first available card. Without one, see missing(), the processor."""
    return next(iter(library().devices))


def ready():
    if text := missing():
        raise Refused(text)


# What the library says when a scene can't go on, and what that means to somebody at the panel. Nothing goes on elsewhere.
CARD = "The graphics card stopped working ({}). Restart Blender and bake again. If it comes back, update the graphics driver."
DAMAGED = 'What this bake could go on from is damaged. Bake from the start.'
OTHER = "This bake was started with another version of Physika and can't go on. Its frames stay. Bake from the start."
ENDS = {
    'more than a million points': "This is more than a million points, too many for the graphics card. Use a coarser mesh, and put Subdivision Surface after the simulation.",
    'has to come out': "Something starts inside something else, and the graphics card can't pull that apart yet. Move them apart on the first frame.",
    'damping in the fabric': "The graphics card can't do this much damping yet. Lower Tension under Damping, or raise Tension under Stiffness.",
    'pressure on a part': "The graphics card can't put pressure on a part of the cloth yet. Clear the Vertex Group under Pressure.",
    'filling with weight': "The graphics card can't fill cloth with something heavy yet. Set Fluid Density under Pressure to 0.",
    'not enough memory on the card': "The graphics card has too little free memory. Close other programs that use it, or use a coarser mesh.",
    'not enough memory': "The computer has too little free memory. Close other programs, or use a coarser mesh.",
    'CUDA_ERROR_OUT_OF_MEMORY': "The graphics card has too little free memory. Close other programs that use it, or use a coarser mesh.",
    'No space left': "No space is left on the disk. Make some, and bake again.",
    'no agreement': "The cloth can't get out of a tight place here. Look for a body or pinned points that go through each other on this frame.",
    'no way out': "The cloth can't get out of a tight place here. Look for a body or pinned points that go through each other on this frame.",
    'could not reach': "A body or pinned points can't get to their place here: cloth is in between or pulled too far. Look for what closes on it or jumps on this frame.",
    'ran away': "The cloth can't be solved here. Look for a body or pinned points that jump or go through each other on this frame, or for very thin, flat triangles in the cloth's mesh.",
    'is not finite': "The cloth can't be solved here. Look for a body or pinned points that jump or go through each other on this frame, or for very thin, flat triangles in the cloth's mesh.",
    'no longer a number': "The hair can't be solved here. Look for a body or an emitter that jumps on this frame.",
    'has no minimum': "This can't be solved here. Look for a part that is squeezed flat or turned inside out on this frame.",
    'than it is thick': "Too many layers of cloth lie closer together than they are thick. Spread them out on the first frame, or use a coarser mesh.",
    'more comes together': "Too much touches at once here for the graphics card's memory. Look for parts that lie inside each other, or use a coarser mesh.",
    'solids start in each other': "Too many soft bodies start inside each other. Move them apart on the first frame.",
    'wholly inside a soft body': "Something starts wholly inside a soft body. Move the two apart where that begins.",
    'partly inside a collision object': "Something is partly inside a collision object that begins here, and can't come out. Move the two apart on this frame.",
    'has no inside': "This soft body has no inside to fill. Give it some thickness, or choose Springs.",
    'skin is open': "This soft body has a hole. Close the mesh, or choose Springs.",
    'nothing inside next to it': "A part of this soft body is too thin to fill. Make it thicker, or choose Springs.",
    'too small for its size': "This soft body is too long for how thin it is. Make it thicker, or choose Springs.",
    'too much hair': "This is too much hair for one bake. Lower the Number of hairs, and use Children for more.",
    'A hair needs two points': "A hair has a single point, or more than 4096. Give each at least two.",
    'of a hair lie at one place': "Two points of a hair lie at one place. Comb that hair, or remove it.",
    '16 million triangles': "What the hair touches has more than 16 million triangles. Choose fewer bodies, or coarser ones.",
    'state of another version': OTHER,
    'saved state': DAMAGED,
    'the card failed': CARD,
    'CUDA': CARD,
    'the card': CARD,
    'this card': CARD,
    'no kernel': CARD,
}


def ending(exc):
    """The error in words for the user. What nobody has words for is a fault of ours, and says so."""
    text = str(exc) or ('not enough memory' if isinstance(exc, MemoryError) else type(exc).__name__)
    if isinstance(exc, Refused):
        return text
    said = next((words.format(text.split(': ', 1)[-1]) for part, words in ENDS.items() if part in text), None)
    return said or (text if isinstance(exc, OSError) else f"This is a fault in Physika, not in your scene ({text.rstrip('.')}). Please report it with these words.")


# Reading the scene


MOVE = 'If a modifier such as Build does that, move it behind the simulation.'


def switched(obj):
    """Whether keyframes or a driver turn this object's Collision on and off."""
    return animated(obj, lambda path: path == 'collision.use' or path.startswith('modifiers[') and path.endswith('.settings.use'))


def switches_bodies(mod):
    if mod.type != 'CLOTH':
        return False
    switch = mod.collision_settings.path_from_id('use_collision')
    return animated(mod.id_data, lambda path: path == switch)


def collider(obj):
    """Where in the stack this object's Collision modifier is, if cloth meets it, be it only at times."""
    if obj.type != 'MESH' or not obj.collision or not (obj.collision.use or switched(obj)):
        return None
    return next((i for i, m in enumerate(obj.modifiers) if m.type == 'COLLISION' and m.show_viewport), None)


def shown(layer):
    """Objects that Blender evaluates. An eye only hides."""
    if not layer.exclude and not layer.collection.hide_viewport:
        yield from layer.collection.objects
        for child in layer.children:
            yield from shown(child)


def within(collection):
    """Objects of an instanced collection that are seen, as Blender takes them."""
    if not collection.hide_viewport:
        yield from (o for o in collection.objects if not o.hide_viewport)
        for child in collection.children:
            yield from within(child)


def placed(objs):
    """These objects and those of the collections that some of them show as instances, each with the objects that show it.
    Blender's cloth meets such a body where its collection has it, ours where it is seen."""
    for o in objs:
        yield o, ()
        if o.instance_type == 'COLLECTION' and o.instance_collection:
            for k, by in placed(dict.fromkeys(within(o.instance_collection))):
                yield k, (o, *by)


def bodies(objs, only):
    """What cloth meets among them, of that collection if there is one."""
    return [(o, by) for o, by in placed(objs) if collider(o) is not None and (not only or not {o, *by}.isdisjoint(only.all_objects))]


def weights(obj, mesh, name):
    """Of a vertex group for each point, nothing if there is no group."""
    group = obj.vertex_groups.get(name) if name else None
    if group is None:
        return None
    w, index = np.zeros(len(mesh.vertices)), group.index
    for v in mesh.vertices:
        for g in v.groups:
            if g.group == index:
                w[v.index] = g.weight
    return w


def cuts(obj):
    """Our Subdivision modifier in front of the cloth, if it has one. The object knows it by its number."""
    own = obj.physika_cloth.cut_by
    return next((m for m in obj.modifiers if own and m.type == 'SUBSURF' and m.persistent_uid == own), None)


def finer(obj):
    """How often the mesh is cut in front of the cloth, or will be as soon as there is one."""
    by = cuts(obj)
    return (by.levels if by.show_viewport else 0) if by else obj.physika_cloth.cut_later


def cut(obj, times):
    """Cut the mesh finer in front of the cloth, every edge in half so many times. The shape stays the same."""
    mod, by = modifier(obj), cuts(obj)
    obj.physika_cloth.cut_later = 0 if mod or by else times
    if by and not times:
        obj.modifiers.remove(by)
        obj.physika_cloth.cut_by = 0
    elif times and (mod or by):
        if by is None:
            by = obj.modifiers.new('Finer Cloth', 'SUBSURF')
            by.subdivision_type, by.uv_smooth, by.boundary_smooth = 'SIMPLE', 'NONE', 'PRESERVE_CORNERS'
            obj.physika_cloth.cut_by = by.persistent_uid
            split = tears(obj)[0]
            obj.modifiers.move(len(obj.modifiers) - 1, obj.modifiers.find((split or mod).name)) # cut finer first, then open: see after_cut()
        by.levels = by.render_levels = times
        by.show_viewport = by.show_render = True


# Modifiers in front of the cloth that leave its faces as large as they are.
KEEP = {'ARMATURE', 'HOOK', 'LATTICE', 'MESH_DEFORM', 'SURFACE_DEFORM', 'SHRINKWRAP', 'SIMPLE_DEFORM', 'SMOOTH', 'CORRECTIVE_SMOOTH', 'LAPLACIANSMOOTH',
        'LAPLACIANDEFORM', 'CAST', 'CURVE', 'DISPLACE', 'WARP', 'WAVE', 'MIRROR', 'ARRAY', 'EDGE_SPLIT', 'TRIANGULATE', 'SOLIDIFY', 'WELD', 'MASK',
        'VERTEX_WEIGHT_EDIT', 'VERTEX_WEIGHT_MIX', 'VERTEX_WEIGHT_PROXIMITY', 'UV_PROJECT', 'UV_WARP', 'NORMAL_EDIT', 'WEIGHTED_NORMAL',
        'DATA_TRANSFER', 'COLLISION'}
_asked = {} # by object and question: what it was asked for, and the answer


ACROSS = 40 # squares from one side of a cloth to the other. With fewer, folds and corners have edges that one sees, whatever its size


def drawn(obj, why, more, answer):
    """How often a modifier in front of the cloth cuts the mesh finer, and answer(points in metres, triangles) for the mesh as it is
    drawn, kept until it changes or `more` does. None if other modifiers in front change its faces."""
    mod, mesh, scale = modifier(obj), obj.data, bpy.context.scene.unit_settings
    done = 0
    for m in itertools.takewhile(lambda m: m != mod, obj.modifiers):
        if not m.show_viewport or m == cuts(obj):
            continue
        if m.type in ('SUBSURF', 'MULTIRES'):
            done += m.levels
        elif m.type not in KEEP:
            return None
    size = np.array(obj.matrix_world.to_scale()) * (scale.scale_length if scale.system != 'NONE' else 1)
    asked = (mesh.session_uid, len(mesh.vertices), len(mesh.loops), mesh.polygons[0].area, *mesh.vertices[-1].co, *np.round(size, 5), *more)
    if _asked.get((obj.session_uid, why), (0,))[0] != asked:
        mesh.calc_loop_triangles()
        x, t = np.empty(3 * len(mesh.vertices), 'f4'), np.empty(3 * len(mesh.loop_triangles), 'i4')
        mesh.vertices.foreach_get('co', x)
        mesh.loop_triangles.foreach_get('vertices', t)
        _asked[obj.session_uid, why] = asked, answer(x.reshape(-1, 3) * size, t.reshape(-1, 3))
    return done, _asked[obj.session_uid, why][1]


def advice(obj):
    """How often to cut the drawn mesh so that its folds look round: not if it has squares enough for that, nor finer than its
    fabric folds. None if that isn't known, or can't be done."""
    mod = modifier(obj)
    if mod is None or not obj.data.polygons or mod.settings.use_sewing_springs:
        return None
    _, f = fabric(mod.settings)
    def times(x, t):
        area = np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1)
        looks = math.ceil(math.log2(ACROSS / math.sqrt(area.sum() / max(2 * np.median(area), 1e-30)))) if area.any() else 0
        return min(looks, library().cuts(f, rest=x, triangle=t))
    got = drawn(obj, 'finer', sorted(f.items()), times)
    return got and min(4, max(0, got[1] - got[0]))


def lift(obj):
    """The Pressure that carries the weight of closed or sewn cloth, if with the one that is set less than half its air stays in it, by Blender's
    law: air at the start over air now is that much more than what is set, and 1. Its weight is per point: the finer the cut, the heavier.
    None, too, if Pressure has keyframes."""
    mod, scene = modifier(obj), bpy.context.scene
    s = mod.settings
    if not s.use_pressure or s.use_pressure_volume or not scene.use_gravity or not obj.data.polygons or not s.pressure_factor > 0:
        return None
    if animated(obj, lambda path: path.endswith('uniform_pressure_force')):
        return None
    edges = obj.data.edges
    def loose():
        ends, free = np.empty(2 * len(edges), 'i4'), np.empty(len(edges), bool)
        edges.foreach_get('vertices', ends), edges.foreach_get('is_loose', free)
        return ends.reshape(-1, 2)[free]
    def dense(x, t): # points for an area, 0 if it is open
        sides, times = np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0, return_counts=True)
        double = np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1)
        if not double.all() or (times != 2).any() and not (s.use_sewing_springs and holds(x, t, loose())[1]):
            return 0.
        return (len(x) - bare(len(x), t).sum()) / spread(x, t, np.empty((0, 2), int))
    got = drawn(obj, 'lift', (s.use_sewing_springs, len(edges)), dense)
    if not got or not got[1]:
        return None
    metres = scene.unit_settings.scale_length if scene.unit_settings.system != 'NONE' else 1
    heavy = s.mass * got[1] * metres**2 * 4**got[0] / max(.01, 1 - s.shrink_min)**2
    need = heavy * np.linalg.norm(scene.gravity) * abs(s.effector_weights.gravity) / (1000 * s.pressure_factor)
    return need if need > s.uniform_pressure_force + 1 else None


def tears(obj):
    """Our modifier that cuts the sharp edges in front of the cloth, and the one that joins behind it what is still whole."""
    own = obj.physika_cloth
    return [next((m for m in obj.modifiers if uid and m.type == kind and m.persistent_uid == uid), None)
            for kind, uid in (('EDGE_SPLIT', own.split_by), ('WELD', own.weld_by))]


def tear(obj):
    """Let the cloth tear along its sharp edges, or no longer, as its Tear Strength says."""
    mod, own, (split, weld), at = modifier(obj), obj.physika_cloth, tears(obj), obj.modifiers.find
    if own.tear and mod:
        if split is None:
            split = obj.modifiers.new('Tear', 'EDGE_SPLIT')
            split.use_edge_angle, split.use_edge_sharp = False, True
            own.split_by = split.persistent_uid
        if at(split.name) > at(mod.name):
            obj.modifiers.move(at(split.name), at(mod.name))
        if weld is None: # rims that are open are twice a twentieth of the fabric's thickness apart, or more
            weld = obj.modifiers.new('Tear, still whole', 'WELD')
            weld.merge_threshold = 1e-5 / (bpy.context.scene.unit_settings.scale_length or 1)
            own.weld_by = weld.persistent_uid
            obj.modifiers.move(at(weld.name), at(mod.name) + 1)
        elif at(weld.name) < at(mod.name): # the Cloth modifier is a new one, and those that were there come first
            obj.modifiers.move(at(weld.name), at(mod.name))
    else:
        for m in split, weld:
            if m:
                obj.modifiers.remove(m)
        own.split_by = own.weld_by = 0


def fitted(obj):
    """The modifiers that Finer Cloth and Tear Strength ask for are there and in their places, whatever was set or added first."""
    if modifier(obj) and obj.is_editable and not obj.override_library: # an override has them from its own file, and can put none between those
        if later := obj.physika_cloth.cut_later:
            cut(obj, later)
        tear(obj)


# A smoothed point goes to (a + 4 p + b) / 6 along each direction of the mesh. Where cloth lies around an edge of 90 degrees that is
# .24 cells if the mesh runs along the edge, and .33 if it runs across at 45 degrees.
SINKS = .33
LIES = .7 # of the distance between two layers or from a body is left where cloth presses, and more elsewhere


def behind(obj, mod, off=()):
    """The modifiers after it, as long as they show somewhere. `off`: those that we have turned off, see Read.rests."""
    return [m for m in list(obj.modifiers)[obj.modifiers.find(mod.name) + 1:] if m.show_viewport or m.show_render or m.persistent_uid in off]


def smooths(m):
    return m.type == 'SUBSURF' and m.subdivision_type == 'CATMULL_CLARK' and max(m.levels, m.render_levels) > 0


CUT = 'Physika Triangulate'


def cuts_of(obj):
    return [m for m in obj.modifiers if m.type == 'TRIANGULATE' and m.name.split('.')[0] == CUT]


def generated_cut(obj, m):
    """Only cuts still where and as Physika placed them belong to the bake."""
    mod = computed(obj)
    if not mod or not m.show_render or not m.show_viewport or m.keep_custom_normals:
        return False
    prefix = m.path_from_id() + '.'
    if animated(obj, lambda path: path.startswith(prefix)):
        return False
    i = obj.modifiers.find(m.name)
    methods = m.quad_method, m.ngon_method, m.min_vertices
    return (i == 0 and methods == ('SHORTEST_DIAGONAL', 'BEAUTY', 5) or
            i == obj.modifiers.find(mod.name) + 1 and methods == ('FIXED', 'CLIP', 4))


def cut_at(obj, at, **how):
    """Such a modifier at this place, if Blender allows one there."""
    m = obj.modifiers.new(CUT, 'TRIANGULATE')
    for k, v in how.items():
        setattr(m, k, v)
    try:
        obj.modifiers.move(len(obj.modifiers) - 1, at)
    except RuntimeError:
        obj.modifiers.remove(m)


def as_computed(obj, mod, folded=None):
    """Blender cuts a bent face into triangles anew in every frame, and not always into those that were computed. A Triangulate modifier
    keeps them, as long as the cloth has its frames: in front for faces of more than four corners, those alone, and right behind the cloth if
    `folded`, a bent quad would be drawn along its other diagonal. Nothing goes in front of a soft body, Blender wants its mesh as it is. Never
    where a surface is subdivided behind the cloth, that is smooth whatever the cut. In front, as by Finer Cloth, there are no large faces then."""
    at, ours = obj.modifiers.find(mod.name), cuts_of(obj)
    others = [i for i, m in enumerate(obj.modifiers) if m.type in ('SUBSURF', 'MULTIRES', 'REMESH', 'TRIANGULATE') and m not in ours]
    if any(i > at for i in others):
        return uncut(obj)
    if others:
        uncut(obj, ours[:sum(obj.modifiers.find(m.name) < at for m in ours)])
        ours = cuts_of(obj)
    at = obj.modifiers.find(mod.name)
    # What is taken away is ours only where and as we put it. Changed or moved by hand, or a copy further down, it's the user's, and we add none then.
    after = [m for m in ours if obj.modifiers.find(m.name) > at]
    whole = any(m.type == 'SOFT_BODY' for m in list(obj.modifiers)[:at + 1])
    if not whole and not others and any(k.loop_total > 4 for k in obj.data.polygons) and not obj.data.shape_keys and not any(obj.modifiers.find(m.name) < at for m in ours):
        cut_at(obj, 0, min_vertices=5)
    if folded is False: # after a bake: what is there is of an earlier one
        uncut(obj, after)
    if folded and not any(obj.modifiers.find(m.name) > at for m in ours):
        cut_at(obj, obj.modifiers.find(mod.name) + 1, quad_method='FIXED', ngon_method='CLIP') # larger ones as Blender cuts them without it


def outlived(obj):
    """Whether it has cuts and no bake that they belong to."""
    return not job and bool(cuts_of(obj)) and not ((mod := computed(obj)) and any(c.is_baked for c in (mod.point_cache, *mod.point_cache.point_caches)))


def restack(objs=None):
    """After Delete Bake, or once there is a Subdivision Surface, the modifiers are again those that the user made."""
    # A timer from a previous bake can fire during live playback. Its
    # cache isn't baked, but the reader still uses these exact loops.
    held = set()
    if playing:
        for group in lives:
            for o in group.objs:
                with contextlib.suppress(ReferenceError):
                    held.add(o.data)
    if objs is not None:
        objs = list(objs)
    if not job:
        diagonals.restore(bpy.data.meshes if objs is None else (o.data for o in objs if o.type == 'MESH'), held)
    for obj in bpy.data.objects if objs is None else objs:
        if held and obj.data in held:
            continue
        if outlived(obj):
            uncut(obj)
        elif not job and cuts_of(obj) and obj.is_editable and computed(obj):
            as_computed(obj, computed(obj))


def restack_soon(objs):
    """The same for these from Blender's next turn on. In the middle of an update, or of a panel, somebody further up may be going
    through the modifiers, Blender itself or a script, and would read one that is gone. Without a window there are no such turns."""
    if not bpy.app.timers.is_registered(restack) and any(cuts_of(o) or (not job and diagonals.rotated(o) and not diagonals.cached(o)) for o in objs):
        bpy.app.timers.register(restack)


def uncut(obj, those=None):
    if obj.is_editable:
        for m in cuts_of(obj) if those is None else those:
            if generated_cut(obj, m):
                obj.modifiers.remove(m)


def drawn_as(some):
    """What these modifiers behind the cloth draw instead of the surface that is computed: how thick a shell, in the object's lengths,
    where its middle lies along the normals, and how many cells deep smoothing takes it into an edge that it lies around."""
    low = high = smooth = 0.
    for m in some:
        if m.type == 'SOLIDIFY':
            ends = m.thickness * (m.offset - 1) / 2, m.thickness * (m.offset + 1) / 2
            low, high = low + min(ends), high + max(ends)
        elif smooths(m):
            smooth += SINKS
        elif m.type == 'SMOOTH':
            smooth += SINKS * abs(m.factor) * m.iterations ** .5
    return high - low, (low + high) / 2, smooth


def normals(x, sheet, turned):
    """At each point the vector that is the normal of length 1 in the object, whose axes are the columns of `turned`."""
    n = np.zeros_like(x)
    x = x @ np.linalg.pinv(turned).T
    a, b, c = (x[sheet[:, k]] for k in range(3))
    each = np.cross(b - a, c - a)
    for k in range(3):
        for j in range(3):
            n[:, j] += np.bincount(sheet[:, k], each[:, j], len(x))
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None] @ turned.T


def shells(x, corner, first, far, even):
    """The sides that a Solidify draws: `x` moved this far along the normals, in which each face counts by its angle at the point. With Even
    Thickness as much further as the faces lean away from the normal there, so that they are as far apart as it says."""
    sides = np.diff(np.append(first, len(corner)))
    face, at = np.repeat(np.arange(len(first)), sides), np.arange(len(corner))
    after, before = at + 1, at - 1
    after[first + sides - 1], before[first] = first, first + sides - 1
    p, q, o = x[corner], x[corner[after]], x[corner[before]]
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1), 1e-300)[:, None]
    gather = lambda where, v, n: np.stack([np.bincount(where, v[:, k], n) for k in range(3)], 1)
    normal = unit(gather(face, np.cross(p - x[corner[first]][face], q - x[corner[first]][face]), len(first)))[face]
    angle = np.arccos((unit(q - p) * unit(o - p)).sum(1).clip(-1, 1))
    n = unit(gather(corner, normal * angle[:, None], len(x)))
    if even:
        lean = np.maximum(abs((n[corner] * normal).sum(1)), 1e-3)
        n *= (np.bincount(corner, angle / lean, len(x)) / np.maximum(np.bincount(corner, angle, len(x)), 1e-300))[:, None]
    return [x + n * k for k in far]


def turn(x, triangle, cell, size):
    """By how much a body's surface turns around each of its points within one cell of the cloth, in radians and at most one: flat things 0,
    a ball about cell / radius, a sharp edge 1. It fades out over some cells, and the rim of a sheet counts if the cloth can hang over it."""
    a, b, c = (x[triangle[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    n, wide = np.zeros((len(x), 3)), np.zeros(len(x)) # normals weighted by the angle at the point, however large the faces are
    for k in range(3):
        p, q, o = (x[triangle[:, (k + j) % 3]] for j in range(3))
        angle = np.arctan2(np.linalg.norm(np.cross(q - p, o - p), axis=1), ((q - p) * (o - p)).sum(1))
        wide += np.bincount(triangle[:, k], angle, len(x))
        for j in range(3):
            n[:, j] += np.bincount(triangle[:, k], angle * normal[:, j], len(x))
    side = np.sort(np.vstack([triangle[:, [0, 1]], triangle[:, [1, 2]], triangle[:, [2, 0]]]), 1).astype('i8')
    name, times = np.unique(side[:, 0] * len(x) + side[:, 1], return_counts=True)
    i, j = name // len(x), name % len(x)
    length = np.linalg.norm(x[i] - x[j], axis=1)
    near = length < cell / 2 # what lies within half a cell counts together
    for _ in range(min(20, round((cell / 2 / max(np.median(length[near]), 1e-300)) ** 2)) if near.any() else 0):
        i_, j_ = i[near], j[near]
        n, wide = (np.stack([q[:, k] + np.bincount(i_, q[j_, k], len(x)) + np.bincount(j_, q[i_, k], len(x)) for k in range(q.shape[1])], 1) for q in (n, wide[:, None]))
        n, wide = n / np.maximum(wide, 1e-300), np.ones(len(x))
    much = np.minimum(1, 2 * np.arccos(np.clip(np.linalg.norm(n, axis=1) / np.maximum(wide, 1e-300), 0, 1)))
    much[wide == 0] = 0
    if np.linalg.norm(np.ptp(x, axis=0)) < size:
        much[np.concatenate([i[times == 1], j[times == 1]])] = 1
    while True: # by a quarter over the length of a cell, or cloth that slides over it would be pushed off in jumps
        more = much.copy()
        less = length / (4 * cell)
        np.maximum.at(more, i, much[j] - less)
        np.maximum.at(more, j, much[i] - less)
        if np.abs(more - much).max(initial=0) < .01:
            return more
        much = more


def room(x, triangle, held, far):
    """How far cloth can stay from a body at each of its points, at most `far`, where points of the cloth are held close to it: as far as
    these are, and a quarter of a length more for each length away from them."""
    free = np.full(len(x), far)
    if len(held) and len(triangle):
        tree = BVHTree.FromPolygons(x.tolist(), triangle.tolist(), all_triangles=True)
        for p in held.tolist():
            near = tree.find_nearest(p, far)[3]
            if near is not None:
                _, _, those, away = zip(*tree.find_nearest_range(p, 4 * far))
                beside = np.sqrt(np.maximum(0, np.square(away) - near ** 2))
                np.minimum.at(free, triangle[list(those)], (near + beside / 4)[:, None])
    return free


def number(mesh, name, domain):
    """An attribute of the mesh by its name, None if there is none."""
    a = mesh.attributes.get(name)
    if a is None:
        return None
    if a.domain != domain or a.data_type != 'FLOAT':
        raise Refused(f'The attribute {name} has to be a Float on {"edges" if domain == "EDGE" else "points"}.')
    x = np.empty(len(a.data))
    a.data.foreach_get('value', x)
    return x


def lowest(mesh, times, w):
    """For each point of the mesh that is cut finer the lowest weight among the drawn points that it lies between.

    Blender puts the drawn points first, then those on the edges, then those in the faces."""
    n, k, h = 1 << times, (1 << times) - 1, (1 << times - 1) - 1
    edges = np.empty(2 * len(mesh.edges), 'i4')
    mesh.edges.foreach_get('vertices', edges)
    corner, sides, first = np.empty(len(mesh.loops), 'i4'), np.empty(len(mesh.polygons), 'i4'), np.empty(len(mesh.polygons), 'i4')
    mesh.loops.foreach_get('vertex_index', corner)
    mesh.polygons.foreach_get('loop_total', sides)
    mesh.polygons.foreach_get('loop_start', first)
    inside = np.where(sides == 4, k * k, 1 + sides * (h + h * h))
    return np.concatenate([w, np.repeat(w[edges.reshape(-1, 2)].min(1), k), np.repeat(np.minimum.reduceat(w[corner], first), inside)])


def mended(shapes, sheet, group, sewn, own, near):
    """A cloth's triangles without what cutting leaves in a mesh: Boolean and the knife set points next to nothing apart, and points next to
    nothing off a side. Triangles there turn far with every micrometre and bend a million times harder than cloth.

    First points at both ends of such a short side become one: `same` says for each point which. Then a triangle that is flat takes the other
    diagonal with the one behind its longest side; where nothing is behind, it goes. Nothing is moved or folded over, in none of the
    shapes (at rest and at the start), and a mesh without any of it stays the very same array.
    group: a number for each point, only among points of one number is anything changed. sewn: points that something else is joined to;
    own: those that stay by themselves. near: how far apart two may be that become one. Gives the triangles, `same` or None, and how many took
    another diagonal or went."""
    x = shapes[0]
    p = x[sheet]
    side = np.linalg.norm(p[:, [2, 0, 1]] - p[:, [1, 2, 0]], axis=2)
    far = side.max(1)
    flat = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) < FLAT * far ** 2
    longest = np.zeros(len(x))
    np.maximum.at(longest, sheet, far[:, None])
    ends = np.stack([sheet[:, [1, 2, 0]], sheet[:, [2, 0, 1]]], 2)
    limit = np.minimum(longest / 10, near)
    short = np.unique(np.sort(ends[side < limit[ends].min(2)], 1), axis=0)
    if not flat.any() and not len(short):
        return sheet, None, 0
    sheet, gone, same = sheet.copy(), np.zeros(len(sheet), bool), np.arange(len(x), dtype='i4')
    order, start = np.argsort(sheet, axis=None, kind='stable'), np.append(0, np.cumsum(np.bincount(sheet.ravel(), minlength=len(x))))
    known, place, corners = {}, [{} for _ in shapes], {}

    def around(p): # the triangles at a point
        if p not in known:
            known[p] = set((order[start[p]:start[p + 1]] // 3).tolist())
        return known[p]

    def of(i):
        if i not in corners:
            corners[i] = sheet[i].tolist()
        return corners[i]

    def at(k, p):
        if p not in place[k]:
            place[k][p] = shapes[k][p].tolist()
        return place[k][p]

    def normal(k, t): # as long as twice the area
        (a, b, c), (d, e, f), (g, h, i) = (at(k, p) for p in t)
        d, e, f, g, h, i = d - a, e - b, f - c, g - a, h - b, i - c
        return e * i - f * h, f * g - d * i, d * h - e * g

    def height(k, t): # over the longest side, how long that is, and which corner is across
        q = [at(k, p) for p in t]
        side = [math.dist(q[(m + 1) % 3], q[(m + 2) % 3]) for m in range(3)]
        far = max(side)
        return math.hypot(*normal(k, t)) / max(far, 1e-30), far, side.index(far)

    def alike(k, a, b):
        return sum(u * v for u, v in zip(normal(k, a), normal(k, b))) > 0

    def ring(p): # the points next to it, and in how many triangles each is with it
        return collections.Counter(q for i in around(p) for q in of(i) if q != p)

    members, many = {}, 0
    short = short[np.argsort(np.linalg.norm(x[short[:, 0]] - x[short[:, 1]], axis=1), kind='stable')].tolist()
    for a, b in short:
        a, b = int(same[a]), int(same[b])
        both = around(a) & around(b)
        if a == b or own[a] or own[b] or group[a] != group[b] or not both:
            continue
        rings = ring(a), ring(b)
        rim = [1 in k.values() for k in rings]
        if len(both) > 2 or len(rings[0].keys() & rings[1].keys()) != len(both) or all(rim) and len(both) == 2:
            continue # it would hang together otherwise than now
        if around(a) | around(b) == both or any(around(p) <= both for i in both for p in of(i) if p != a and p != b):
            continue # a point would be left without a triangle
        for a, b in ((a, b), (b, a))[::1 if rim[0] >= rim[1] else -1]: # the border stays where it is
            moved = {i: [a if p == b else p for p in of(i)] for i in around(b) - both}
            if all(math.dist(at(k, a), at(k, p)) < min(limit[a], limit[b]) for p in (b, *members.get(b, ())) for k in range(len(shapes))) and all(
                    alike(k, of(i), t) for i, t in moved.items() for k in range(len(shapes))) and not {
                    frozenset(t) for t in moved.values()} & {frozenset(of(i)) for i in around(a)}: # or two would lie on each other
                break
        else:
            continue
        members[a] = [*members.get(a, ()), b, *members.pop(b, ())]
        same[members[a]] = a
        for i in both:
            gone[i] = True
            for p in of(i):
                around(p).discard(i)
        corners.update(moved)
        around(a).update(moved)
        around(b).clear()
    todo = {*np.flatnonzero(flat).tolist(), *(i for a in members for i in around(a))}
    todo = [(height(0, of(i))[0], i) for i in todo if not gone[i]]
    heapq.heapify(todo)
    while todo:
        i = heapq.heappop(todo)[1]
        if gone[i]:
            continue
        t = of(i)
        h, far, k = height(0, t)
        a, b, c = t[k:] + t[:k] # a lies next to the side from b to c
        if h >= FLAT * far or sewn[a] or sewn[b] or sewn[c] or not group[a] == group[b] == group[c]:
            continue
        behind = (around(b) & around(c)) - {i}
        if not behind and not (own[a] or own[b] or own[c]) and min(len(around(p)) for p in t) > 1:
            if all(m == t.index(a) and h < FLAT * far for h, far, m in (height(k, t) for k in range(len(shapes)))) and all(
                    sum((q - p) * (r - p) for p, q, r in zip(at(k, a), at(k, b), at(k, c))) < 0 for k in range(len(shapes))): # what is open at the start is cloth
                gone[i], many = True, many + 1
                for p in t:
                    around(p).discard(i)
        if len(behind) != 1:
            continue
        j, = behind
        z = of(j)
        m = next(m for m in range(3) if z[m] != b and z[m] != c)
        d = z[m]
        if z[(m + 1) % 3] != c or sewn[d] or group[d] != group[a] or around(a) & around(d):
            continue # wound the other way round, or an edge already
        two = [a, b, d], [a, d, c]
        if all(min(height(k, q)[0] for q in two) > 1.001 * min(height(k, t)[0], height(k, z)[0]) and all(alike(k, q, r) for q in two for r in (t, z))
               for k in range(len(shapes))): # the lower of the two counts, and with every swap it gets higher
            corners[i], corners[j] = two
            around(c).discard(i), around(d).add(i), around(b).discard(j), around(a).add(j)
            many += 1
            for n in around(a) | around(b) | around(c) | around(d): # what couldn't before may do so now
                heapq.heappush(todo, (height(0, of(n))[0], n))
    for i, t in corners.items():
        sheet[i] = t
    return sheet[~gone], same if members else None, many


def parted(x, sheet):
    """The triangles that have an area, and the sides of those that have none: they hold like edges without a face."""
    p = x[sheet]
    side = np.linalg.norm(p - np.roll(p, 1, 1), axis=2).max(1)
    good = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) > 1e-4 * side ** 2
    bad = sheet[~good]
    return sheet[good], np.unique(np.sort(np.vstack([bad[:, [0, 1]], bad[:, [1, 2]], bad[:, [2, 0]]]), 1), axis=0)


def pieces(n, sheet):
    """For each of n points the lowest number among those that triangles connect it with."""
    edges = np.unique(np.sort(np.vstack([sheet[:, [0, 1]], sheet[:, [1, 2]], sheet[:, [2, 0]]]), 1), axis=0)
    piece = np.arange(n)
    while True: # every point takes the lowest among its neighbours', until a piece has one
        low = piece.copy()
        np.minimum.at(low, edges[:, 0], piece[edges[:, 1]])
        np.minimum.at(low, edges[:, 1], piece[edges[:, 0]])
        low = low[low]
        if np.array_equal(low, piece):
            return piece
        piece = low


def spread(x, sheet, closed):
    """The area over which a sheet's points are spread, by how they lie in most of it. Blender's weight is per point, so that a wall cut as often
    as the wide sides of a cushion weighs a dozen times what they do for its size; pressure and wind lift the wide sides there all the
    same. A cloth of one weight has theirs: the middle half of its area, by how much of it there is to a point, says what that is. Of
    an even sheet it is the area. closed: pairs of points that are one."""
    sheet = pieces(len(x), np.column_stack([closed, closed[:, 1]]))[sheet]
    return effective_area(x, sheet)


def bare(n, sheet):
    """Which of n points belong to no triangle."""
    out = np.ones(n, bool)
    out[sheet] = False
    return out


def holds(x, sheet, threads):
    """The volume in the closed pieces of a mesh and in those that sewing makes closed, as if the threads were their sides, and whether it has
    no others."""
    n = len(x)
    sides = np.vstack([sheet[:, [0, 1]], sheet[:, [1, 2]], sheet[:, [2, 0]]])
    edges, at, times = np.unique(np.sort(sides, 1), axis=0, return_index=True, return_counts=True)
    piece = pieces(n, sheet)
    closed = np.ones(n, bool)
    closed[piece[edges[times != 2, 0]]] = False
    held = np.einsum('ij,ij->i', x[sheet[:, 0]], np.cross(x[sheet[:, 1]], x[sheet[:, 2]])) / 6
    room = abs(np.bincount(piece[sheet[:, 0]], held, n)[closed]).sum()
    threads = threads[~closed[piece[threads]].any(1)] if len(threads) else threads # a point without a face is closed as well
    left = np.unique(piece[edges[times != 2, 0]])
    if not len(threads):
        return room, not len(left)
    links = np.column_stack([threads, threads[:, 1]])
    place, whole = pieces(n, links), pieces(n, np.vstack([sheet, links]))
    rims = {} # of each whole: its sides without a neighbour, by what they are once they are sewn
    for p, q in sides[at[times == 1]].tolist():
        if place[p] != place[q]:
            rims.setdefault(whole[p], {}).setdefault((place[p], place[q]), []).append((p, q))
    volume = np.bincount(whole[sheet[:, 0]], held, n)
    full = set()
    for k, rim in rims.items():
        if all(len(rim.get((b, a), ())) == len(mine) for (a, b), mine in rim.items()):
            between = [(x[p], x[q], x[u], x[w]) for (a, b), mine in rim.items() if a < b for (p, q), (u, w) in zip(mine, rim[b, a])]
            room += abs(volume[k] + sum(p @ (np.cross(w, u) + np.cross(u, q)) for p, q, u, w in between) / 6)
            full.add(k)
    return room, all(whole[k] in full for k in left)


def _mixed(s):
    if s.mass <= 0:
        raise Refused('Vertex Mass has to be above zero.')
    return from_controls(s.mass, s.tension_stiffness, s.shear_stiffness, s.bending_stiffness)


def lightest():
    from .physika_fabrics import FABRICS
    return min(f['density'] for f in FABRICS.values())


def fabric(s):
    """The nearest preset's name, and the fabric. Who cuts a mesh finer has to lower Vertex Mass in Blender, or all gets heavier. So a small
    one doesn't mean gauze here: no fabric is lighter than the lightest that is measured, cotton."""
    name, f = _mixed(s)
    f['density'] = max(f['density'], lightest())
    return name, f


def protected(o, mine):
    """Whether o has a bake that the button of another leaves alone. `mine`: the bake that the other holds or held last. Not if
    the frames in o's cache are still those that we wrote there with that bake or against it: whoever changes one of two that touch
    wants to see both anew. Whatever else is there is the user's."""
    c = computed(o).point_cache
    return (c.is_baked or c.use_external) and not (mine and (name := bake_of(c)) and mine in (name, *note(c).against.split()))


def heeds(a, b):
    """Whether cloth or solid a collides with object b, if that has a Collision modifier."""
    mod = computed(a)
    yes, only = PARTS[mod.type].meets(mod)
    return mod.show_viewport and (yes or switches_bodies(mod)) and (not only or b in set(only.all_objects))


def together(context, obj, all_=False, live=False):
    """This cloth or solid and those that push it and are pushed by it: each has a Collision modifier that the other heeds.

    One that is baked isn't among them, see protected() and bakes.md: it is met as it was baked. `all_`: that one, too. `live`: while the
    timeline plays no bake is replaced, whosever it is."""
    if computed(obj) is None or collider(obj) is None:
        return [obj]
    mine = None if live else held(computed(obj).point_cache)
    cloths = [o for o in dict.fromkeys(shown(context.view_layer.layer_collection)) if collider(o) is not None and computed(o)
              and (o == obj or not o.hide_viewport and o.is_editable and (all_ or not protected(o, mine)))]

    group = [obj]
    for a in group: # grows on the way
        group += [b for b in cloths if b not in group and heeds(a, b) and heeds(b, a)]
    return group


def staying(context, obj):
    """Those that would move with it, but keep a bake that was made without it."""
    group = together(context, obj)
    return [o for o in together(context, obj, True) if o not in group]


def metres(scene):
    return scene.unit_settings.scale_length if scene.unit_settings.system != 'NONE' else 1.


def alike(parts, what, value):
    """Several parts of one computation share this."""
    first = value(parts[0])
    for part in parts[1:]:
        if value(part) != first:
            raise Refused(f'{parts[0].obj.name} and {part.obj.name} push each other and are computed together. Give them the same {what}, '
                          "or leave one out of the other's Collision Collection.")
    return first


ASIDE = 'physika_aside'


class OtherMesh(Refused):
    pass


class Read:
    """The scene, frame by frame, as (what the solver is made of, what happens until this frame).

    Cloths and solids that push each other become pieces of one scene. A single one is read the same way."""

    expected = None # the meshes that its first frame has to have, see drawn_from()
    at_first = True # nothing is read yet

    def __init__(self, context, objs, place=None, live=False):
        self.place = place # where the numbers of the solver start, near the cloth
        self.live = live   # the user watches: the cloth stays in sight and the timeline is theirs
        self.scene, self.layer = context.scene, context.view_layer.name
        self.saved, self.copies, self.meshes, self.changes, self.parts, self.shapes = frame_position(self.scene), [], [], [], [], None
        self.even()
        self.fps = self.scene.render.fps / self.scene.render.fps_base
        self.metres = metres(self.scene)
        self.aside()
        try:
            enabled = [o for o in dict.fromkeys(shown(context.view_layer.layer_collection)) if o not in objs and not o.hide_viewport]
            self.fields = cloth_fields.Fields(enabled, self, self.copies, self.walls)
            for obj in objs:
                mod = computed(obj)
                self.parts.append(PARTS[mod.type](self, obj, mod, enabled))
            self.first, self.last = alike(self.parts, 'cache frames', lambda p: (p.first, p.last))
            solid = alike(self.parts, 'bodies to collide with', lambda p: p.solid)
            if len(objs) > 1 and (one := next((o for o in objs if switched(o) or switches_bodies(computed(o))), None)):
                raise Refused(f"{one.name}'s Collision is switched by keyframes. That works for bodies, not between cloths. Clear them.")
            self.on, self.number = None, 0 # bodies that are met now, and since which frame it is these
            self.bodies = [(o, self.met(o), by) for o, by in solid]
            self.who = ['/'.join(k.name_full for k in (o, *by)) for o, by in solid]
            self.meet = [[a == b or heeds(a, b) or heeds(b, a) for b in objs] for a in objs] # through others they needn't push each other
            if live:
                context.view_layer.update() # what our copies stir up is no change of the user's, see edited()
            else:
                for p in self.parts:
                    self.rests(p.obj, p.mod)
        except BaseException:
            self.close()
            raise

    def aside(self):
        """A place for our copies: a collection that only a property of the scene knows. Blender evaluates what is in it as all else and
        shows it nowhere, not in the viewport, in renders, in the Outliner nor among what is selected."""
        self.off = set() # modifiers of the user that rest meanwhile
        self.added = [] # objects of the user, each with the number of our own modifier on it, see keeps_own()
        self.collection = self.scene[ASIDE] = bpy.data.collections.new('.Physika')

    def rests(self, obj, mod):
        """The object stays in sight as it comes to this modifier. That one, or Blender would compute it on the way, and those behind it are off."""
        for m in list(obj.modifiers)[obj.modifiers.find(mod.name):]:
            if m.show_viewport:
                self.off.add(m.persistent_uid)
                self.put(m, 'show_viewport', False)
        if obj.type == 'MESH': # those in front may be on and do nothing, which only Blender knows
            self.added.append((obj, keeps_own(obj)))

    def even(self):
        """Time Stretching is for playback, which reads the cache in between. close() puts it back."""
        r = self.scene.render
        if r.frame_map_old != r.frame_map_new:
            if self.live:
                raise Refused("Computing while the timeline plays doesn't go with Time Stretching. Bake instead, or set Old and New alike.")
            self.put(r, 'frame_map_old', 100)
            self.put(r, 'frame_map_new', 100)

    def met(self, o):
        """The object whose mesh is met in the place of this one: a copy that ends before its Collision if modifiers follow that.

        A copy has no bake, Blender would compute it anew. So one that is baked is taken itself, and what follows rests meanwhile."""
        at = collider(o)
        if at + 1 == len(o.modifiers):
            return o
        if not any(m.type in ('CLOTH', 'SOFT_BODY') and m.point_cache.is_baked for m in o.modifiers[:at]):
            return before_modifier(o, at, self, self.copies)
        for m in o.modifiers[at + 1:]:
            if m.show_viewport:
                self.put(m, 'show_viewport', False)
        return o

    def walls(self, objs):
        """Those that hold wind back, each with the object whose mesh does."""
        return [(o, self.met(o)) for o in objs if collider(o) is not None]

    def put(self, of, name, value):
        """Set something of a modifier, or in the scene's render settings, until close()."""
        self.changes.append((of.id_data, getattr(of, 'persistent_uid', None), name, getattr(of, name), value))
        setattr(of, name, value)

    def points(self, obj, graph, was, about=None, by=()):
        """Where its points are, and its faces with the triangles in them: those of the first frame, `was`.

        Blender cuts a face the other way when it folds. Cloth and bodies stay cut as they were. `about` is told of the
        mesh. False: this is a body, whose points and faces may be others from now on."""
        e = obj.evaluated_get(graph)
        mesh = e.to_mesh()
        try:
            x = np.empty(3 * len(mesh.vertices))
            mesh.vertices.foreach_get('co', x)
            corner, first = faces_of(mesh)
            if was is None:
                was = *shape_of(mesh), len(mesh.vertices)
                if about and not len(x):
                    raise Refused(f'{obj.name} has no points at frame {self.scene.frame_current}. {MOVE}')
                if about is not False:
                    was += threads(mesh),
            elif len(mesh.vertices) != was[3] or not np.array_equal(corner, was[0]) or not np.array_equal(first, was[1]) or about is not False and not np.array_equal(threads(mesh), was[4]):
                if about is not False:
                    raise Refused(f'{obj.name} has other points, edges or faces from frame {self.scene.frame_current} on. They have to stay the same. {MOVE}')
                return self.points(obj, graph, None, about, by) # another body
            m = e.matrix_world
            for k in reversed(by): # it is seen through these
                m = k.evaluated_get(graph).matrix_world @ Matrix.Translation(-k.instance_collection.instance_offset) @ m
            m = np.array(m)
            x = x.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
            if not np.isfinite(x).all():
                raise Refused(f'{obj.name} has a point that is nowhere at frame {self.scene.frame_current}.')
            if about:
                about(e, mesh)
            return x, was
        finally:
            e.to_mesh_clear()

    def local(self, x):
        return (x - self.place) * self.metres

    def evaluated(self):
        """Blender's graph of the scene that this has begun with, whichever one a window shows meanwhile."""
        if not (layer := self.scene.view_layers.get(self.layer)):
            raise Refused('What was baked is gone.')
        with bpy.context.temp_override(scene=self.scene, view_layer=layer):
            return bpy.context.evaluated_depsgraph_get()

    previous_frame = None

    def seek(self, frame):
        sample_frame(self.scene, frame, self.previous_frame)
        self.previous_frame = frame

    def frame(self, frame):
        """The library's scene and the motion up to this frame. The same scene object as before if it hasn't changed."""
        self.seek(frame)
        return self.look(frame)

    def look(self, frame):
        """The same for the frame that the scene is at."""
        self.graph = graph = self.evaluated()
        was = self.shapes or [None] * (len(self.parts) + len(self.bodies))
        sheets = [self.points(p.sheet, graph, k, p.about if p.key is None or p.changing else None) for p, k in zip(self.parts, was)]
        solid = [self.points(o, graph, k, False, by) for (_, o, by), k in zip(self.bodies, was[len(sheets):])]
        new = [k for _, k in (*sheets, *solid)]
        other = [b is not None and a is not b for a, b in zip(new, was)][len(sheets):] # bodies with other points than before
        if self.shapes is None:
            self.shapes, self.made = new, None
            self.meshes_of = [drawn_from(p.obj, k) for p, k in zip(self.parts, new)]
            if self.expected and (changed := [p.obj.name for p, a, b in zip(self.parts, self.meshes_of, self.expected) if not b.startswith(a)]): # before anything is told what was known of the other's points
                raise OtherMesh(f"{changed[0]} has another mesh now. Play from frame {self.first}")
            self.at = np.cumsum([0] + [len(x) for x, _ in sheets])
            if self.place is None:
                self.place = np.round(np.vstack([x for x, _ in sheets]).mean(0))
        sheets, solid = ([(x, k[2]) for x, k in some] for some in (sheets, solid))
        about = [o.evaluated_get(graph).collision for o, _, _ in self.bodies]
        there = [extends(x, t, self.metres) for x, t in solid]
        enabled = alike(self.parts, 'Object Collisions', lambda p: p.meets(p.sheet.evaluated_get(graph).modifiers[-1])[0]) if solid else False
        on, was = tuple(enabled and c.use and k for c, k in zip(about, there)), solid if self.on is None else [
            a if k else b for a, b, k in zip(self.solid, solid, self.there)] # what had no size grows from where it is now
        self.there = there
        if on != self.on or any(other):
            self.shapes, was = new, [b if k else a for k, a, b in zip(other, was, solid)] # one with other points starts where it is
            self.on, self.number, self.made = on, 0 if self.on is None else frame, None
        self.solid = solid
        # What comes in now has been where it was in the frame before, and moves from there.
        was, solid = ([k for k, yes in zip(q, on) if yes] for q in (was, solid))
        felt = [(c.cloth_friction, c.thickness_outer) for c in about] # what the parts read of the bodies' own settings
        self.seconds = alike(self.parts, 'Speed Multiplier', lambda p: p.pace(graph))
        for p in self.parts: # the object's axes in the world, as its points have come here
            p.turned = np.array(p.sheet.evaluated_get(graph).matrix_world)[:3, :3]
        got = [p.frame(graph, frame, x, q) for p, (x, q) in zip(self.parts, sheets)]
        if self.at_first:
            self.at_first = False
            for i, p in enumerate(self.parts):
                if getattr(p, 'same', None) is not None: # what was made anew hangs on the groups as well
                    self.meshes_of[i] += hashlib.sha1(p.same.tobytes() + p.triangle.tobytes()).hexdigest()
                # The saved points include the corners inside each solid.
                # Automatic sizing has no extra input beyond the mesh.
                if (solids := got[i][0].get('solid')) and (cell := solids[0]['size']):
                    self.meshes_of[i] += f'/{cell}'
            if self.expected and self.meshes_of != self.expected:
                raise OtherMesh(f"{self.parts[0].obj.name} has other groups now. Play from frame {self.first}")
        new = [q for q, _ in got], (felt, [p.obj.collision and p.obj.collision.cloth_friction for p in self.parts])
        if self.made is None or self.new[1] != new[1] or any(a is not b for a, b in zip(self.new[0], new[0])):
            self.new, self.made = new, self.join(new[0], solid if self.made else was, [k for k, yes in zip(felt, on) if yes])
            self.made['met'] = '\n'.join(k for k, yes in zip(self.who, on) if yes)
        return self.made, self.move([m for _, m in got], solid)

    def goes_on(self, frame, old):
        """The next frame follows this one, which another bake has read as `old`.

        Its bodies are the same ones only if they still are where they were. Others are met from where they are now."""
        self.on = None # what is there has not come from anywhere
        new, was = self.frame(frame), old[0]['body_number']
        a, b = (dict(made, at=motion.get('body')) for made, motion in (old, new))
        same = all(np.array_equal(a.get(k), b.get(k)) for k in ('met', 'body_triangle')) and (a['at'] is None or np.abs(a['at'] - b['at']).max() < 1e-5)
        self.number = self.made['body_number'] = was if same else frame if frame != was else 0
        return new

    def join(self, scenes, solid, felt):
        """The sheets as one scene of the library, a sheet's points and fabrics after those of the ones before it."""
        n, m = self.at, [len(q['triangle']) for q in scenes]
        kinds = np.cumsum([0] + [len(q['fabric']) for q in scenes])

        def fill(key, count, none):
            if any(q.get(key) is not None for q in scenes):
                return np.concatenate([np.broadcast_to(none(i), (count[i], *np.shape(none(i))[1:])) if q.get(key) is None else q[key] for i, q in enumerate(scenes)])
        def slowed(i): # each point by the air as the fabric of its triangles
            k, q = scenes[i], np.zeros(points[i])
            q[k['triangle']] = np.array([f['drag'] for f in k['fabric'] or k['solid']])[k['fabric_of'] if k['fabric'] else k['part'], None]
            return q
        points = np.diff(n)
        solids = sum((q.get('solid', []) for q in scenes), [])
        q = dict(body_number=self.number, rest=np.vstack([q['rest'] for q in scenes]), triangle=np.vstack([q['triangle'] + a for q, a in zip(scenes, n)]),
                 grain=np.vstack([q['grain'] for q in scenes]), fabric=sum((q['fabric'] for q in scenes), []),
                 fabric_of=np.concatenate([q['fabric_of'] + a for q, a in zip(scenes, kinds)]),
                 start=fill('start', points, lambda i: scenes[i]['rest']), shrink=fill('shrink', m, lambda i: np.ones(1)), times=fill('times', m, lambda i: np.ones((1, 3))),
                 hold=fill('hold', points, lambda i: np.zeros(1)), hold_break=fill('hold_break', points, lambda i: np.zeros(1)), ghost=fill('ghost', m, lambda i: np.zeros(1, 'u1')), mass=fill('mass', points, lambda i: np.zeros(1)),
                 hold_damping=fill('hold_damping', points, lambda i: np.zeros(1)), drag=fill('drag', points, slowed),
                 blown=fill('blown', m, lambda i: np.ones(1)))
        if q['start'] is not None:
            q['mass_area'] = np.concatenate([s['mass_area'] if 'mass_area' in s else
                                             material_area(s['rest'], s['triangle']) for s in scenes])
        if any(k.get('same') is not None for k in scenes):
            q['same'] = np.concatenate([a + (np.arange(k, dtype='i4') if s.get('same') is None else s['same']) for a, k, s in zip(n, points, scenes)])
        if solids:
            first = np.cumsum([0] + [len(s.get('solid', ())) for s in scenes])
            q.update(solid=solids, solid_of=np.concatenate([np.where(s['part'] < 0, -1, s['part'] + a).astype('i4') if s.get('solid') else np.full(k, -1, 'i4') for a, k, s in zip(first, m, scenes)]))
        for name, keys in ('seam', ('seam_force', 'seam_break')), ('strut', ('strut_pull', 'strut_push', 'strut_length', 'strut_break', 'strut_damping')):
            some = [(k, a) for k, a in zip(scenes, n) if k.get(name) is not None]
            if some:
                q[name] = np.vstack([k[name] + a for k, a in some])
                for key in keys:
                    if any(k.get(key) is not None for k, _ in some): # none given: never breaks, as long as drawn
                        q[key] = np.concatenate([k[key] if k.get(key) is not None else np.zeros(len(k[name])) if key != 'strut_length' else np.linalg.norm(
                            k['rest'][k['strut'][:, 0]] - k['rest'][k['strut'][:, 1]], axis=1) for k, _ in some])
        own = np.r_[np.repeat(np.arange(len(scenes)), np.diff(kinds)), [i for i, k in enumerate(scenes) for _ in k.get('solid', ())]].astype(int)
        # The sheet and its loose points have different materials but
        # share the same self-collision group and distance.
        if q['ghost'] is not None and q['ghost'].any() and (np.diff(kinds) > 1).any():
            q['self_contact'] = np.zeros((len(own), 2))
            for first, end in zip(kinds, kinds[1:]):
                if end - first > 1:
                    q['self_contact'][first:end] = first + 1, q['fabric'][first]['thickness']
        if len(scenes) > 1:
            # Blender's cloth heeds the friction of what it meets. Two that meet have two answers: the mean.
            kind, parts = [*q['fabric'], *solids], [p.obj for p in self.parts]
            f, g, slip = np.array([k['friction'] for k in kind]), np.array([k['grip'] for k in kind]), np.array([o.collision.cloth_friction for o in parts])[own]
            meet = np.array(self.meet)[np.ix_(own, own)]
            q['between'] = np.where(own[:, None] == own, np.sqrt(np.outer(f, f)), np.where(meet, (np.outer(g, slip) + np.outer(slip, g)) / 2, -1))
        if solid:
            at = np.cumsum([0] + [len(p) for p, _ in solid])
            each = lambda values: np.concatenate([np.full(len(p), float(k)) for (p, _), k in zip(solid, values)])
            layer, deep = each([0.] * len(solid)), max(p.deep for p in self.parts)
            if any(p.away for p in self.parts): # with Blender's Distances a body's Outer Thickness counts, twice as half of it is taken
                layer = each([2 * outer * self.metres for _, outer in felt])
                deep = max(outer for _, outer in felt)
            elif deep: # room for what is smoothed behind the cloth
                layer = np.concatenate([functools.reduce(np.maximum, (p.gap(x, k) for p in self.parts if p.deep)) for x, k in solid]) * 2 * self.metres
            share = [1 if p.away else min(1, p.deep / deep) if deep else 0 for p in self.parts]
            # The cache stores world coordinates as floats. A point outside a
            # body can round back inside it kilometres from the origin. Leave
            # half a grid diagonal even where the fabric is pressed against it.
            # Estimate it over each sheet when it is read, since float spacing
            # can double between the centre and the far edge.
            def clearance(p):
                if p.away or not isinstance(p, Sheet):
                    return 0.
                extent = np.abs(p.now).max(axis=0).astype('f4')
                return np.linalg.norm(np.spacing(extent)) * (.5 * self.metres / LIES)
            radius = [clearance(p) for p in self.parts]
            half = np.array([k['thickness'] / 2 for k in [*q['fabric'], *solids]])
            away = [self.parts[i].away * self.metres or max(h, radius[i]) for i, h in zip(own, half)]
            if any(p.away for p in self.parts) or deep and min(share) < 1 or np.any(away > half):
                q['away'] = np.column_stack((away, np.asarray(share)[own]))
            q.update(body=self.local(np.vstack([p for p, _ in solid])), body_thickness=layer.min(), body_layer=layer if np.ptp(layer) > 0 else None,
                     body_triangle=np.vstack([k + a for (_, k), a in zip(solid, at)]),
                     body_friction=each([k for k, _ in felt]))
        return q

    def move(self, motions, solid):
        q = dict(seconds=self.seconds, gravity=motions[0]['gravity'], fields=[m['fields'] for m in motions], feel=[p.feel() for p in self.parts], shift=[m.get('shift') for m in motions],
                 turned=[p.turned for p in self.parts])
        q['press'] = [m['press'] or {} for m, k in zip(motions, self.new[0]) for _ in k['fabric']] if len(motions) > 1 else motions[0]['press']
        q['press'] = q['press'] or None
        lean = [m['gravity'] - q['gravity'] for m in motions]
        q['lean'] = lean if np.any(lean) else None
        if any(m['pinned'] for m in motions):
            q['target'] = self.same('target', np.vstack([m['target'] for m in motions]))
        if solid:
            q['body'] = self.same('body', self.local(np.vstack([p for p, _ in solid])))
        return q

    def same(self, name, x):
        """In single precision, and the array of the frame before if nothing has moved."""
        x, old = x.astype('f4'), getattr(self, name + '_was', None)
        if old is not None and np.array_equal(x, old):
            return old
        setattr(self, name + '_was', x)
        return x

    def leave(self):
        """The scene as the user has made it, while it is saved or for good. Without our collection the copies are in no file."""
        for obj, uid in self.added:
            with contextlib.suppress(ReferenceError, Refused):
                obj.modifiers.remove(found(obj, uid))
        for of, uid, name, was, _ in reversed(self.changes):
            with contextlib.suppress(ReferenceError, Refused): # it is gone, and what we have changed with it
                setattr(found(of, uid) if uid else of.render, name, was)
        with contextlib.suppress(ReferenceError):
            bpy.data.collections.remove(self.collection)
            self.scene.pop(ASIDE, None)
        if not self.live:
            with contextlib.suppress(ReferenceError):
                go_to(self.scene, self.saved[0], subframe=self.saved[1])

    def enter(self):
        """Go on after leave()."""
        self.collection = self.scene[ASIDE] = bpy.data.collections.new('.Physika')
        for o in self.copies:
            self.collection.objects.link(o)
        for of, uid, name, _, value in self.changes:
            setattr(found(of, uid) if uid else of.render, name, value)
        self.added = [(obj, keeps_own(obj)) for obj, _ in self.added]

    def close(self):
        copies, meshes, self.copies, self.meshes = self.copies, self.meshes, [], []
        for o in copies:
            with contextlib.suppress(ReferenceError):
                bpy.data.objects.remove(o, do_unlink=True)
        for m in meshes:
            with contextlib.suppress(ReferenceError):
                bpy.data.meshes.remove(m)
        self.leave()
        self.changes, self.added = [], []


class Part:
    """One modifier that Physika computes.

    Works on a copy of the object that ends before the modifier, so that Blender's own doesn't run."""

    closed = None # seams between points at one place, at rest
    away = 0. # if Blender's Distances are used, how far it stays from bodies besides their Outer Thickness
    deep = 0. # how far from bodies at most it needs room besides, for what is smoothed behind it

    def __init__(self, read, obj, mod, enabled):
        self.read, self.obj, self.uid, self.scene = read, obj, mod.persistent_uid, read.scene
        self.key = None
        self.rest = self.begin = None # points at rest and where they start, from the first frame
        self.first, self.last = mod.point_cache.frame_start, mod.point_cache.frame_end
        # What may change the weights from frame to frame
        self.changing = any(m.show_viewport and (m.type in ('NODES', 'DATA_TRANSFER') or m.type.startswith('VERTEX_WEIGHT'))
                            for m in itertools.takewhile(lambda m: m != mod, obj.modifiers))
        self.check(obj, mod)
        self.prepare(obj, mod)
        yes, only = self.meets(mod)
        self.solid = bodies(enabled, only) if yes or switches_bodies(mod) else []
        self.fields = read.fields
        self.sheet = before_modifier(obj, obj.modifiers.find(mod.name) + 1, read, read.copies)
        if self.sheet.field:
            self.sheet.field.type = 'NONE' # that of the object is enough, and nothing of the user's depends on a copy
        self.sheet.modifiers[-1].show_viewport = False
        self.sheet.hide_viewport = False

    mod, own = property(lambda self: found(self.obj, self.uid)), property(lambda self: self.obj.physika_cloth) # see found()

    def prepare(self, obj, mod):
        pass

    def pace(self, graph):
        """Seconds that pass until this frame."""
        return self.speed(self.sheet.evaluated_get(graph).modifiers[-1].settings) / self.read.fps

    def check(self, obj, mod):
        if obj.mode != 'OBJECT' or not obj.is_editable:
            raise Refused('Bake an object of this file, not a linked one.' if obj.mode == 'OBJECT' else 'Go to Object Mode first.')
        if sum(m.type in {'CLOTH', 'SOFT_BODY'} for m in obj.modifiers) > 1:
            raise Refused('Keep one Cloth or Soft Body modifier on the object.')
        if self.last <= self.first:
            raise Refused('The cache needs at least two frames.')

    def sample(self, graph, heeds, frame):
        return self.fields.sample(graph, heeds, self.read.fps, frame)

    def weight(self, heeds):
        return np.array(self.scene.gravity) * heeds.gravity * self.read.metres * self.scene.use_gravity


def threads(mesh):
    """The edges without a face, in whatever order they are."""
    loose, ends = np.empty(len(mesh.edges), bool), np.empty(2 * len(mesh.edges), 'i4')
    mesh.edges.foreach_get('is_loose', loose)
    if not loose.any():
        return ends[:0]
    mesh.edges.foreach_get('vertices', ends)
    ends = np.sort(ends.reshape(-1, 2)[loose], 1)
    return ends[np.lexsort(ends.T)]


def drawn_from(obj, shape):
    """In a few letters which points the numbers of a state stand for: what joins them, see Read.points(), and where the user has drawn them."""
    own = np.empty(3 * len(obj.data.vertices), 'f4')
    obj.data.vertices.foreach_get('co', own)
    name = hashlib.sha1()
    for k in (shape[3], *shape[:2], shape[4], own):
        name.update(np.asarray(k).tobytes() + b'|')
    return name.hexdigest()


def lasting(x):
    """What is left on average of a force that air slows down by e^x in the meantime."""
    return np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x > 1e-9)[:, None]


def pressed(place, metres, sheet, area, around, heavy, fields, x, v, seconds):
    """What fields do to the points of a cloth, m/s2."""
    force, slow, magnetic = cloth_fields.pull(fields, x / metres + place, v / metres * CLOCK, sheet, area, around)
    slow = slow * 20 * CLOCK / heavy # per second
    pull = (force * 20 / heavy * metres - slow[:, None] * v) * lasting(slow * seconds)
    return pull if magnetic is None else np.hstack((pull, magnetic * (20 * CLOCK / heavy)))


NET = 'sewn count edges loose slack seams seam_break springs struts pin_break'.split() # what a Sheet knows of who holds whom


class Sheet(Part):
    """One Cloth modifier."""

    rows = 2, 0x16 # what a file of Blender's cache is of, and what is in it: places, speeds and where it is held

    @staticmethod
    def meets(mod):
        """Whether it heeds bodies, and only those of which collection."""
        c = mod.collision_settings
        return c.use_collision, c.collection

    @staticmethod
    def speed(s):
        return s.time_scale

    @staticmethod
    def wanted(s):
        return [getattr(s, 'vertex_group_' + key) for key in 'mass structural_stiffness shear_stiffness bending shrink intern pressure'.split()]

    def feel(self):
        return functools.partial(pressed, self.read.place, self.read.metres, self.triangle, self.area, self.around, self.heavy)

    def prepare(self, obj, mod):
        read = self.read
        by, self.drawn, self.keyed = cuts(obj), None, self.in_shape(obj, mod)
        self.split, self.whole = tears(obj)[0], None
        if self.split and self.split.show_viewport:
            self.whole = before_modifier(obj, obj.modifiers.find(self.split.name), read, read.copies)
            self.whole.hide_viewport = False
        r = self.scene.render
        self.times = min(by.levels, r.simplify_subdivision if r.use_simplify else by.levels) if by and by.show_viewport else 0
        if self.times:
            self.drawn = before_modifier(obj, obj.modifiers.find(by.name), read, read.copies)
            self.drawn.hide_viewport = False

    def in_shape(self, obj, mod):
        """The object in its Rest Shape Key, with all that comes before the cloth. Nothing if it has none."""
        shape = mod.settings.rest_shape_key
        # Blender answers with the first key when none is chosen, and that one means none.
        if shape is None or shape.name == obj.data.shape_keys.key_blocks[0].name:
            return None
        x = np.empty(3 * len(shape.data))
        shape.data.foreach_get('co', x)
        copy = before_modifier(obj, obj.modifiers.find(mod.name), self.read, self.read.copies)
        copy.data = obj.data.copy()
        self.read.meshes.append(copy.data)
        # On 4.5 clearing the blocks leaves a Key with a dangling mesh
        # reference when this temporary mesh goes away. Remove its copy.
        keys = copy.data.shape_keys
        if keys is not None:
            if keys == obj.data.shape_keys:
                raise Refused(f'Could not copy the rest shape of {obj.name}.')
            bpy.data.batch_remove(ids=[keys])
        copy.data.vertices.foreach_set('co', x)
        copy.hide_viewport = False
        return copy

    def about(self, e, mesh):
        """Weights, sewing and springs. What joins which points stays as in the first frame, weights may change."""
        first = {k: getattr(self, k) for k in NET} if self.key is not None else None
        old = self.groups if first else None
        if self.whole is None:
            self.before_cut(e, mesh)
        else:
            whole = self.whole.evaluated_get(self.read.graph)
            own = whole.to_mesh()
            try:
                self.before_cut(e, own, whole)
                self.after_cut(own, mesh)
            finally:
                whole.to_mesh_clear()
        if first:
            vars(self).update(first)
            self.fresh = any(not np.array_equal(*(0 if w is None else w for w in (old[k], self.groups[k]))) for k in old)

    def after_cut(self, whole, mesh):
        """What was known of the whole mesh, for the one that is cut open along its sharp edges, and the seams there."""
        old, new = np.empty(len(whole.loops), 'i4'), np.empty(len(mesh.loops), 'i4')
        whole.loops.foreach_get('vertex_index', old)
        mesh.loops.foreach_get('vertex_index', new) if len(old) == len(new) else None
        was, now = np.empty(3 * len(whole.vertices), 'f4'), np.empty(3 * len(mesh.vertices), 'f4')
        whole.vertices.foreach_get('co', was)
        mesh.vertices.foreach_get('co', now)
        if len(old) != len(new) or not np.array_equal(was.reshape(-1, 3)[old], now.reshape(-1, 3)[new]):
            raise Refused(f'Between Tear and the Cloth modifier of {self.obj.name} another modifier changes the mesh. Move it.')
        origin, copy = np.arange(len(mesh.vertices)), np.arange(len(whole.vertices))
        origin[new], copy[old] = old, new # points without a face stay where they are
        self.groups = {k: w if w is None or k == 'intern' else w[origin] for k, w in self.groups.items()}
        self.seams = copy[self.seams]
        self.springs = [tuple(copy[list(p)]) for p in self.springs]
        self.struts = [(*copy[[a, b]], *rest) for a, b, *rest in self.struts]
        self.loose, self.slack = copy[self.loose], copy[self.slack]
        self.pin_break = None if self.pin_break is None else self.pin_break[origin]
        strength = number(whole, BREAK, 'EDGE')
        sides = {}
        for face in whole.polygons:
            for k in face.loop_indices:
                sides.setdefault(whole.loops[k].edge_index, []).append((k, k + 1 if k + 1 < face.loop_start + face.loop_total else face.loop_start))
        pairs = {}
        for edge in whole.edges:
            two = sides.get(edge.index, ())
            if edge.use_edge_sharp and len(two) == 2:
                (a, b), (c, d) = two
                force = self.own.tear if strength is None or not strength[edge.index] else strength[edge.index]
                for p in ((a, d), (b, c)) if old[a] == old[d] else ((a, c), (b, d)):
                    p = tuple(sorted(int(new[k]) for k in p))
                    if p[0] != p[1]:
                        pairs[p] = min(force, pairs.get(p, force))
        if pairs:
            self.seams = np.vstack([self.seams, np.array(list(pairs), 'i4')])
            self.seam_break = np.concatenate([self.seam_break, list(pairs.values())])

    def before_cut(self, e, mesh, source=None):
        """The same for the mesh before it is cut open, which `source` gives, else e."""
        source = source or e
        if not self.times:
            return self.know(e, mesh, lambda name: weights(source, mesh, name))
        drawn = self.drawn.evaluated_get(self.read.graph)
        own = drawn.to_mesh()
        try:
            self.know(e, own, lambda name: weights(drawn, own, name))
            self.finer(own)
            for key, w in self.groups.items():
                if w is None or key == 'intern': # springs join drawn points
                    continue
                low = lowest(own, self.times, w)
                if len(low) != len(mesh.vertices):
                    raise Refused(f'Between Finer Cloth and the Cloth modifier of {self.obj.name} another modifier adds or removes points. Move it.')
                if key == 'mass': # what is held or pulled is what was drawn, and what lies between held points
                    self.groups[key] = np.where(np.arange(len(low)) < len(w), low, low >= 1)
                elif key in ('self', 'bodies'):
                    self.groups[key] = low
                else:
                    w = weights(source, mesh, getattr(e.modifiers[-1].settings, 'vertex_group_' + key))
                    self.groups[key] = np.where(low > 0, w, 0) if key == 'pressure' else w
            if self.pin_break is not None:
                self.pin_break = number(mesh, 'physika_break_force', 'POINT')
        finally:
            drawn.to_mesh_clear()

    def finer(self, mesh):
        """Edges without a face are cut with the others. So are the rims that threads join: they are sewn between them, too."""
        k, n = (1 << self.times) - 1, len(mesh.vertices)
        edges = np.empty(2 * len(mesh.edges), 'i4')
        mesh.edges.foreach_get('vertices', edges)
        edges = edges.reshape(-1, 2)
        chain = np.column_stack([edges[:, :1], n + np.arange(len(edges))[:, None] * k + np.arange(k), edges[:, 1:]]).astype('i4')
        pieces = lambda some: np.stack([some[:, :-1], some[:, 1:]], -1).reshape(-1, 2)
        loose, number = np.array([e.is_loose for e in mesh.edges], bool), {tuple(sorted(p)): i for i, p in enumerate(edges.tolist())}
        free = np.zeros(len(edges), bool)
        free[[number[tuple(sorted(p))] for p in self.loose.tolist()]] = True
        self.loose, self.slack = pieces(chain[free]), pieces(chain[loose & (self.sewn | ~free)])
        to, more = {}, {}
        for (a, b), limit in zip(self.seams.tolist(), self.seam_break):
            to.setdefault(a, {})[b] = to.setdefault(b, {})[a] = limit
        for i in np.flatnonzero(~loose):
            a, b = edges[i].tolist()
            if a in to or b in to: # at one end they may be one point, as in a dart
                for c, u in {**to.get(a, {}), a: 0}.items():
                    for d, v in {**to.get(b, {}), b: 0}.items():
                        j = number.get((min(c, d), max(c, d)), i)
                        if j > i and not loose[j]:
                            across = chain[j] if edges[j, 0] == c else chain[j][::-1]
                            more.update({p: min(q for q in (u or v, v or u)) for p in zip(chain[i, 1:-1].tolist(), across[1:-1].tolist())})
        if more:
            self.seams, self.seam_break = np.vstack([self.seams, np.array(list(more), 'i4')]), np.concatenate([self.seam_break, list(more.values())])

    def know(self, e, mesh, weights):
        s, c = e.modifiers[-1].settings, e.modifiers[-1].collision_settings
        groups = {k: weights(getattr(s, 'vertex_group_' + k)) for k in
                  'mass structural_stiffness shear_stiffness bending shrink intern pressure'.split()}
        groups['self'], groups['bodies'] = weights(c.vertex_group_self_collisions), weights(c.vertex_group_object_collisions)
        self.count = len(mesh.vertices) # as drawn, they come first. Blender's mass and stiffness are for each drawn point
        self.edges = np.array([k.vertices for k in mesh.edges if not k.is_loose], 'i4').reshape(-1, 2)
        loose = [k for k in mesh.edges if k.is_loose]
        limit, length = number(mesh, BREAK, 'EDGE'), number(mesh, 'physika_rest_length', 'EDGE')
        limit = np.zeros(len(mesh.edges)) if limit is None else limit
        length = np.zeros(len(mesh.edges)) if length is None else length
        share, strain = number(mesh, 'physika_edge_strength', 'EDGE'), number(mesh, 'physika_break_strain', 'EDGE')
        hard = float(self.obj.get('physika_stiffness', 0)) or HARD
        if 'physika_strength' in mesh.attributes or 'physika_strength' in self.obj.vertex_groups:
            raise Refused(f'{self.obj.name}: cloth is held by its Pin Group. Give that the weights of physika_strength.')
        self.struts = []
        for i in np.flatnonzero(length > 0):
            k = hard * (1 if share is None else share[i])
            if k > 0:
                self.struts.append((*mesh.edges[i].vertices, k, length[i], 0 if strain is None else k * strain[i] * length[i]))
        free = [k for k in loose if not length[k.index] > 0]
        self.sewn = s.use_sewing_springs
        threads = free if self.sewn else []
        self.loose = np.array([k.vertices for k in free], 'i4').reshape(-1, 2) # without sewing they are springs like those in the cloth
        self.slack = np.zeros((0, 2), 'i4')
        seams, self.seam_break = [tuple(k.vertices) for k in threads], np.array([limit[k.index] for k in threads])
        self.pin_break = number(mesh, 'physika_break_force', 'POINT')
        springs = internal_springs(mesh, s) if s.use_internal_springs and self.key is None else []
        self.groups, self.seams, self.springs, self.fresh = groups, np.array(seams, 'i4').reshape(-1, 2), springs, True

    def frame(self, graph, frame, x, t):
        e = self.sheet.evaluated_get(graph)
        s, c = e.modifiers[-1].settings, e.modifiers[-1].collision_settings
        thick, side, smooth = (0., 0., 0.) if self.own.distance else drawn_as(behind(self.obj, self.mod, self.read.off))
        self.shell = float('%.4g' % (thick * np.linalg.norm(self.turned, 2))), side, smooth # Solidify goes by the object's own scale
        self.shift = None
        if self.shell[1]: # the middle of the fabric is computed, its drawn side is given back
            up = normals(x, t, self.turned) * side
            x, self.shift = x + up, up * self.read.metres
        self.now = x
        if self.begin is None:
            self.rest = self.begin = x
            if self.keyed:
                self.rest, _ = self.read.points(self.keyed, graph, None)
                self.keyed.hide_viewport = True
                if len(self.rest) != len(x):
                    raise Refused(f'{self.obj.name} has other points in its Rest Shape Key: a modifier in front of the cloth joins or adds some by where they are.')
                if self.shell[1]:
                    self.rest = self.rest + normals(self.rest, t, self.turned) * side
        if self.key is None:
            self.drawn_cut, self.same, self.mended = t, None, 0
            if not s.use_dynamic_mesh: # there two that lie in one plane may fold later
                t, self.same, self.mended = self.mend(t)
            self.triangle, self.flat = parted(self.rest, t)
        if s.use_dynamic_mesh:
            self.rest = x
        keys = [getattr(s, k) for k in ('mass air_damping tension_stiffness tension_stiffness_max compression_stiffness compression_stiffness_max shear_stiffness shear_stiffness_max '
                'bending_stiffness bending_stiffness_max shrink_min shrink_max pin_stiffness sewing_force_max '
                'use_internal_springs internal_tension_stiffness internal_tension_stiffness_max internal_compression_stiffness '
                'internal_compression_stiffness_max').split()]
        fields = self.sample(graph, s.effector_weights, frame)
        winds = [f for f in fields if cloth_fields.even(f) is not None]
        flow = sum(f['weight'] * f['flow'] for f in winds)
        key = [*keys, c.self_friction, c.distance_min, c.self_distance_min, flow, self.own.distance, self.shell]
        if self.key != key or self.fresh or s.use_dynamic_mesh:
            self.key, self.fresh = key, False
            self.made = self.make(s, c, flow)
        return self.made, self.motion(s, x, winds, [f for f in fields if cloth_fields.even(f) is None])

    def mend(self, sheet):
        n, w = len(self.rest), self.groups
        group = sum(((w[g] > 0) * k for k, g in ((1, 'self'), (2, 'bodies'), (4, 'pressure')) if w[g] is not None), np.zeros(n, int))
        sewn, own = np.zeros(n, bool), np.zeros(n, bool)
        for pairs in self.seams, self.loose, self.slack:
            sewn[pairs] = True
        own |= sewn
        for pairs in self.springs, [k[:2] for k in self.struts]:
            own[np.array(pairs, 'i4').reshape(-1, 2)] = True
        if w['mass'] is not None:
            own |= w['mass'] > 0 # hooks may pull them apart later
            if self.pin_break is not None:
                own |= self.pin_break > 0
        if not all(isinstance(p, Sheet) for p in self.read.parts): # the library doesn't take both yet
            own[:] = True
        sheet, same, many = mended([self.rest] if self.rest is self.begin else [self.rest, self.begin], sheet, group, sewn, own, NEAR / self.read.metres)
        return sheet, np.arange(n, dtype='i4') if many and same is None else same, many # the library is to know that it was cut

    def make(self, s, c, flow):
        rest, sheet, n, metres, local = self.rest, self.triangle, len(self.rest), self.read.metres, self.read.local
        self.name, f = fabric(s)
        contact(f, s.mass, s.air_damping, c.self_friction)
        cross = np.cross(rest[sheet[:, 1]] - rest[sheet[:, 0]], rest[sheet[:, 2]] - rest[sheet[:, 0]])
        double = np.linalg.norm(cross, axis=1)
        if not double.all(): # a Dynamic Mesh, or else parted() has taken them out
            raise Refused(f'{(double == 0).sum()} faces of {self.obj.name} have no area left at frame {self.scene.frame_current}.')
        closed = np.linalg.norm(rest[self.seams[:, 0]] - rest[self.seams[:, 1]], axis=1) * metres < 1e-7
        if self.closed is not None and not np.array_equal(closed, self.closed): # what is one edge to the solver can't become two
            raise Refused(f'Dynamic Mesh pulls a sewn edge of {self.obj.name} apart or together at frame {self.scene.frame_current}. Move both sides alike, or turn it off.')
        self.closed = closed
        # Changing the natural lengths does not change the cloth or the
        # conversion of a pin spring, loose point or seam from Blender units.
        reference = self.begin
        self.area = material_area(reference, sheet) if rest is not reference else double / 2
        if self.keyed and not self.area.all(): # only a collapsed face needs its keyed area
            if not self.area.any():
                reference = rest
            self.area = np.where(self.area > 0, self.area, double / 2)
        self.around = np.bincount(sheet.ravel(), np.repeat(self.area, 3), n)
        alone = bare(n, sheet)
        if self.same is not None:
            alone = alone[self.same]
        stray = alone[:self.count].sum()
        # kg/m2 in Blender, lengths as they are there. Of edges alone: everything as heavy as there.
        # On a flat rectangular grid we know the area. Inferring it from
        # triangles per point mistakes alternating valences of four and
        # eight for a change of density, making wind lift the sheet too far.
        if len(sheet):
            area = self.area.sum() if diagonals.balanced(self.obj) else spread(reference, sheet, self.seams[closed])
            self.heavy = s.mass * (self.count - stray) / area
        else:
            self.heavy = f['density'] / metres ** 2
        self.fabric = f
        f['drag'] += 20 * CLOCK * flow / self.heavy
        # As thick as the fabric is, also the one that is drawn, or layers and bodies as far apart as the sliders say.
        f['thickness'] = c.self_distance_min * metres if self.own.distance else max(f['thickness'], self.shell[0] * metres / LIES)
        self.away = c.distance_min if self.own.distance else 0.
        self.cell, self.size = math.sqrt(2 * np.quantile(self.area, .9)) if len(self.area) else 0., np.linalg.norm(np.ptp(rest, axis=0))
        self.deep = self.shell[2] * self.cell / LIES
        if f['thickness'] <= 0:
            raise Refused('Self Collision > Distance has to be above zero.')

        ours = f['density'] / self.heavy * metres**2 # N/m here for one of Blender's, so that they lift the same share of the weight
        drawn = self.edges if len(self.edges) else self.loose
        length = np.linalg.norm(reference[drawn[:, 0]] - reference[drawn[:, 1]], axis=1).mean() if len(drawn) else 1
        spring = stretch(f, s.tension_stiffness, self.heavy, length, metres)

        def over(key, group):
            """How many times the slider's value a triangle has, by its group."""
            low, high, w = max(getattr(s, key + '_stiffness'), LEAST[key]), getattr(s, key + '_stiffness_max'), self.groups[group]
            return np.ones(len(sheet)) if w is None or high <= low else 1 + (high / low - 1) * w[sheet].mean(1)
        times = np.stack([over('tension', 'structural_stiffness'), over('shear', 'shear_stiffness'), over('bending', 'bending')], 1)
        # The warp runs down the hang of the garment, or along x where it lies.
        if s.use_dynamic_mesh and rest is not self.begin:
            # The yarn belongs to the first mesh. A rotating panel must not
            # exchange its stiff and soft directions as it passes vertical.
            a, b, d = self.begin[sheet].transpose(1, 0, 2)
            up = np.cross(b-a, d-a)
            grain = carry_grain(self.begin, rest, sheet, warp_direction(up / np.linalg.norm(up, axis=1)[:, None]))
        else:
            grain = warp_direction(cross / double[:, None])
        w = self.groups['shrink']
        shrink = 1 - (s.shrink_min + (s.shrink_max - s.shrink_min) * (0 if w is None else w[sheet].mean(1)))
        if np.min(shrink, initial=1) <= 0:
            raise Refused('Shrinking leaves nothing of the cloth. Keep it below 1.')
        pin = self.groups['mass']
        hold = None if pin is None else np.where(pin >= 1, -1, spring * s.pin_stiffness * pin**4)
        glue = self.pin_break if pin is not None and self.pin_break is not None and (self.pin_break > 0).any() else None
        if glue is not None: # one that can let go gives by 1 mm until then
            hold = np.where((pin >= 1) & (glue > 0), glue / .001, hold)
        def excluded(faces):
            ghost = np.zeros(len(faces), 'u1')
            for bits, g in (1, self.groups['self']), (2 + 4, self.groups['bodies']):
                if g is not None: # Blender leaves out faces that have all their points in the group
                    ghost |= (g[faces] > 0).all(1) * np.uint8(bits)
            return ghost
        ghost = excluded(sheet)
        q = dict(rest=local(rest), triangle=sheet, grain=grain, fabric=[f], fabric_of=np.zeros(len(sheet), 'i4'), times=times if np.any(times != 1) else None,
                 start=local(self.begin) if self.rest is not self.begin else None, shrink=np.broadcast_to(shrink, len(sheet)) if np.any(shrink != 1) else None,
                 hold=hold, ghost=ghost if ghost.any() else None, seam=self.seams if len(self.seams) else None, same=self.same)
        if rest is not self.begin:
            q['mass_area'] = self.area * metres**2
        if len(self.seams): # a thread with a limit of 1 carries 1000 N in Blender's measure
            q['seam_force'] = np.full(len(self.seams), 1000 * s.sewing_force_max * ours * metres if s.sewing_force_max else 1e30)
        q['seam_break'] = self.seam_break if len(self.seams) and self.seam_break.any() else None
        q['hold_break'] = glue
        struts = [] # pairs, pull, push, length in m whatever the scene's unit is, limit

        def spring_of(pairs, group, key):
            """Springs as long as drawn, as firm as these two sliders say."""
            w = 0 if self.groups[group] is None else self.groups[group][pairs].mean(1)
            def stiff(key):
                low, high = getattr(s, key), getattr(s, key + '_max')
                return np.broadcast_to((low + w * abs(high - low)) * spring, len(pairs))
            struts.append((pairs, stiff(key + 'tension_stiffness'), stiff(key + 'compression_stiffness'),
                           np.linalg.norm(q['rest'][pairs[:, 0]] - q['rest'][pairs[:, 1]], axis=1), np.zeros(len(pairs))))
        if self.springs and s.use_internal_springs:
            spring_of(np.array(self.springs, 'i4'), 'intern', 'internal_')
        ties = np.vstack([self.flat] if self.sewn else [self.flat, self.loose])
        if len(ties):
            spring_of(ties, 'structural_stiffness', '')
        if alone.any():
            one = f['density'] / self.heavy * s.mass * metres ** 2 # kg, a drawn point
            light = alone & ~bare(n, self.slack)
            light[:self.count] = False
            q['mass'] = np.where(light, one / 100, np.where(alone, one * stray / max(1, (alone & ~light).sum()), 0))
            if len(self.slack): # what hangs between two points that are drawn together lies between them
                firm = np.full(len(self.slack), one * 9.81 / (length * metres))
                struts.append((self.slack, firm, 0 * firm, 0 * firm, 0 * firm))
        if self.struts:
            a, b, stiff, long, limit = map(np.array, zip(*self.struts))
            struts.append((np.stack([a, b], 1).astype('i4'), stiff, stiff, long, limit))
        if struts:
            q.update(zip(('strut', 'strut_pull', 'strut_push', 'strut_length', 'strut_break'), map(np.concatenate, zip(*struts))))
        w = self.groups['pressure']
        if s.use_pressure and w is not None:
            q['blown'] = np.where((w[sheet] > 0).all(1), w[sheet].mean(1), 0)
        # Leave the ends of stitches free to close. Sewing does not
        # turn unrelated loose points into stitches.
        ends = alone[:self.count]
        if stray and len(self.seams):
            ends = ends & bare(n, self.seams)[:self.count]
        if ends.any():
            # A loose spring carries mass but no area. Its free ends still
            # hit the body. Give each drawn point off the sheet the existing
            # net representation of a point, without adding weight or cloth.
            ends = np.flatnonzero(ends).astype('i4')
            if self.same is not None:
                ends = np.unique(self.same[ends])
            dots = np.repeat(ends[:, None], 3, axis=1)
            q['fabric'].append(dict(f, density=0., warp=0., weft=0., shear=0., bend_warp=0., bend_weft=0.))
            q['fabric_of'] = np.r_[q['fabric_of'], np.ones(len(dots), 'i4')]
            q['triangle'] = np.vstack((sheet, dots))
            q['grain'] = np.vstack((grain, np.tile((1., 0., 0.), (len(dots), 1))))
            if 'mass_area' in q:
                q['mass_area'] = np.r_[q['mass_area'], np.zeros(len(dots))]
            for key in ('times', 'shrink', 'blown'):
                if q.get(key) is not None:
                    q[key] = np.concatenate((q[key], np.ones((len(dots), *q[key].shape[1:]))))
            q['ghost'] = np.r_[ghost, excluded(dots)]
        return q

    def gap(self, x, triangle):
        """How much further than it is thick it stays from this body, at each of its points, so that it is still outside when it is smoothed."""
        pin = self.groups['mass']
        held = self.now[pin >= 1] if pin is not None else self.now[:0]
        return np.round(np.minimum(self.deep * turn(x, triangle, self.cell, self.size), room(x, triangle, held, self.deep)), 6)

    def motion(self, s, x, winds, fields):
        metres = self.read.metres
        of = self.fabric['density'] / self.heavy * metres
        q = dict(gravity=self.weight(s.effector_weights), fields=fields,
                 target=self.read.local(x), pinned=self.groups['mass'] is not None)
        if self.shift is not None:
            pin = self.groups['mass']
            q['shift'] = self.shell[1] * self.read.metres, self.turned, self.drawn_cut, self.shift, np.zeros(len(x), bool) if pin is None else pin >= 1
        q['press'] = press = dict(push=20 * of * sum((cloth_fields.even(f) for f in winds), np.zeros(3)))
        if s.use_pressure:
            unit = 1000 * s.pressure_factor * of
            press['pressure'] = unit * s.uniform_pressure_force
            room = self.room
            aim = s.target_volume if s.use_pressure_volume else room
            if aim > 0 and room > 0:
                press.update(chamber(unit, aim, room))
            # Heavier inside: measured .68 of the weight that the number says. Lighter: all of it.
            press['filling'] = 1000 * s.fluid_density * (.68 if s.fluid_density > 0 else 1) * of / metres**2 if room else 0
        return q

    @functools.cached_property
    def room(self):
        """The volume in the closed pieces of the mesh at the start. What is sewn at one place is closed there, also where it may tear. Sheets that
        sewing makes a closed piece of hold what is between them, as if the threads were its sides: the library fills them once they are closed."""
        seam, n = self.seams[self.closed], len(self.begin)
        return holds(self.begin - self.begin.mean(0), pieces(n, np.column_stack([seam, seam[:, 1]]))[self.triangle], self.seams[~self.closed])[0]


# Solving


def faces_of(mesh):
    """The points at the corners of its faces, and where in these each face begins."""
    corner, first = np.empty(len(mesh.loops), 'i4'), np.empty(len(mesh.polygons), 'i4')
    mesh.loops.foreach_get('vertex_index', corner)
    mesh.polygons.foreach_get('loop_start', first)
    return corner, first


def shape_of(mesh):
    """The same with the triangles that Blender cuts them into."""
    mesh.calc_loop_triangles()
    t = np.empty(3 * len(mesh.loop_triangles), 'i4')
    mesh.loop_triangles.foreach_get('vertices', t)
    return *faces_of(mesh), t.reshape(-1, 3)


def quads(shape, computed):
    """The faces with four corners as they are computed, and which of them are odd: cut from their second corner, as Blender begins with those that
    are concave or folded sharply. Without those of which mended() has taken a triangle. None if there are none.

    No modifier cuts each face its own way but nodes, and with those Blender crashes in one of four starts where two cloths push each other
    (27 December, 4.5.18 and 5.2.1)."""
    corner, first, _, n, *_ = shape
    of = corner[first[np.diff(np.append(first, len(corner))) == 4][:, None] + np.arange(4)]
    if not len(of):
        return None
    name = lambda t: np.sort(t, 1).astype('i8') @ np.array([n * n, n, 1])
    known = name(computed)
    usual, odd = (np.all([np.isin(name(of[:, half]), known) for half in halves], 0) for halves in (([0, 1, 2], [0, 2, 3]), ([0, 1, 3], [1, 2, 3])))
    odd &= ~usual
    return of[usual | odd], odd[usual | odd]


def solid(part, shape, reader):
    """The faces of a part, then for shells() how far from them in m the sides lie that a Solidify behind it draws, and whether with Even Thickness.
    None without one, and where its sides can't be told from that: two of them, a thickness that is painted, clamped or keyed, other modes, or
    something in between that moves the cloth. Then the cloth itself is judged."""
    some = [m for m in behind(part.obj, part.mod, reader.off) if m.type != 'COLLISION' and m not in cuts_of(part.obj)]
    if not some or some[0].type != 'SOLIDIFY' or any(m.type == 'SOLIDIFY' for m in some[1:]):
        return None
    m = some[0]
    keyed = animated(part.obj, lambda path: path.startswith(f'modifiers["{bpy.utils.escape_identifier(m.name)}"].'))
    if m.solidify_mode != 'EXTRUDE' or m.vertex_group or m.thickness_clamp or m.use_rim_only or m.use_quality_normals or keyed:
        return None
    ends = sorted({m.thickness * (m.offset + k) / 2 * reader.metres for k in (-1, 1)}, key=abs)
    return *shape[:2], ends, m.use_even_offset


class Take:
    """One bake: what was read, the frames and states on disk, and the thread that computes them."""

    resumes = True # a later bake may go on from one of its frames
    solving = None # the solver, while the thread has one
    names = ()     # of the objects, for those that may start in something
    caught = None  # of hair: frame -> how many of its hairs have no way round a body, and the root of one
    still = ()     # names of what at the end goes through something as it did at the start
    loose = ()     # solids whose grid missed a thin connection
    base = -math.inf # no state is before this frame
    slow = 'something starts inside something else, which the graphics card can\'t pull apart yet'

    quads = folded = () # none, but where there is cloth

    def __init__(self, reader, before=None, at=None):
        self.first, self.last = reader.first, reader.last
        self.place, self.metres, self.cuts = reader.place, reader.metres, reader.at # after its first frame
        self.keys, self.meshes = [key(p.obj, p.mod) for p in reader.parts], reader.meshes_of
        # Free Bake restores the user's loops, but this take can still
        # go on. Its mesh signature includes the starting corner of each face.
        self.rotated = {i for i, p in enumerate(reader.parts) if diagonals.rotated(p.obj)}
        self.names = [p.obj.name for p in reader.parts]
        self.rows = [p.rows for p in reader.parts]
        self.folder = Path(tempfile.mkdtemp(prefix='physika-cloth-', dir=bpy.app.tempdir))
        self.read, self.more = [], threading.RLock() # who holds it has the frames as they are: none comes meanwhile
        self.done = self.first - 1 # last frame on disk
        self.wrong = None          # what ended it, in words
        self.going, self.ended = ctypes.c_int(1), False # 0: it should end, 2: it is waited for
        self.count = any(p.own.count for p in reader.parts)
        self.found = {}            # for each frame after the first whether it was inexact, and whether anything crossed: None if nobody looked
        self.pulled = {}           # for each inexact one how many times its length the cloth is pulled where it is worst
        self.seconds = 0.
        self.on = ''               # what computes it, see Cloth.device
        self.before, self.at = before, at
        self.jumped = self.arriving = None  # changed lengths on either side of this key
        # Point contacts have no drawn faces.
        triangles = [p.triangle if isinstance(p, Sheet) else q['triangle'] for p, q in zip(reader.parts, reader.new[0])]
        self.quads = [None if not 0 < len(t) <= len(k[2]) or any(smooths(m) or m.type == 'TRIANGULATE' and m not in cuts_of(p.obj) for m in behind(p.obj, p.mod, reader.off)) else quads(k, t)
                      for p, k, t in zip(reader.parts, reader.shapes, triangles)]
        self.solid = [solid(p, k, reader) for p, k in zip(reader.parts, reader.shapes)] # what a Solidify behind it draws
        # Go On copies the early frames without judging them again. Keep
        # the first frame that needs the fixed diagonal if it was copied.
        # With odd quads the choice depends on the whole bake, see Job.cut.
        self.folded = {i: before.folded[i] for i, some in enumerate(self.quads)
                       if before and i in before.folded and before.folded[i] <= at and some and not some[1].any()}
        self.turns = [[0, 0] for _ in self.quads] # how many, over all frames: by itself, and with it
        self.thread = None

    @property
    def unsolved(self):
        return sum(k for k, _ in list(self.found.values()))

    def doubts(self):
        """Inexact frames that can be seen in the picture, or None: many of them, or cloth pulled apart. From which to which, how
        far it is pulled, how many they are."""
        some = sorted(f for f, (k, _) in list(self.found.items()) if k)
        pull = max(self.pulled.values(), default=1.)
        if not some or 10 * len(some) < len(self.found) and pull < 1.5:
            return None
        if 10 * len(some) < len(self.found): # those that stand out
            some = [f for f in some if self.pulled.get(f, 1) >= 1.5]
        return some[0], some[-1], round(pull, 1), len(some)

    @property
    def crossed(self):
        """The number of frames, None unless all were looked at."""
        some = [k for _, k in list(self.found.values())]
        return None if None in some or not some else sum(some)

    def add(self, got):
        with self.more:
            self.read.append(got)
        cloth_fields.serve()

    def file(self, sheet, frame):
        return self.place_of(sheet) / f'physika_{frame:06d}_00.bphys'

    def place_of(self, sheet):
        """The folder with the frames of one of the cloths."""
        folder = self.folder / str(sheet)
        folder.mkdir(exist_ok=True)
        return folder

    def state(self, frame):
        return self.folder / f'state_{frame:06d}'

    def judge(self, x, scene, motion):
        """Whether quads are folded so far that Blender draws them along their other diagonal than the computed one, on any side that is drawn. The
        modifier cuts them all from the first corner, so with it the odd ones are drawn wrong in every frame: only if that makes fewer in all."""
        for i, some in enumerate(self.quads):
            if some is None:
                continue
            of, odd = some
            if i in self.folded and not odd.any():
                continue
            # In the object's own lengths of this frame, by which Blender judges and a Solidify goes: so mirrored ones need nothing more.
            own, turns = x[self.cuts[i]:self.cuts[i + 1]] @ np.linalg.pinv(motion['turned'][i]).T, self.turns[i]
            corner, first, ends, even = self.solid[i] or (None, None, [0], False)
            for far in ends: # the nearer side first. Without odd ones the first that is bent decides
                side, = shells(own, corner, first, [far], even) if far else (own,)
                a, b, c, d = side[of.T]
                b, c, d = b - a, c - a, d - a
                dot = lambda p, q: np.einsum('ij,ij->i', p, q)
                bent = dot(b, d) * dot(c, c) > dot(b, c) * dot(c, d) # (b x c).(d x c) > 0: both corners on one side of the diagonal
                turns[0] += int((bent != odd).sum()) # a fold has teeth then, also where it goes through nothing
                turns[1] += int(odd.sum())
                if turns[0] and not odd.any():
                    break
            if turns[0] > turns[1]:
                self.folded.setdefault(i, self.stands)
            else:
                self.folded.pop(i, None)

    def side(self, x, motion):
        """From the middle of the fabric to the side of it that is drawn, and where it is held. Pinned points lie where the scene has them."""
        held = motion.get('target', x)
        shifts = motion.get('shift', ())
        if not any(shifts):
            return x, held
        x, held = x.copy(), held.copy()
        for a, b, shift in zip(self.cuts, self.cuts[1:], shifts):
            if shift:
                side, turned, sheet, up, pinned = shift
                x[a:b] -= np.where(pinned[:, None], up, normals(x[a:b], sheet, turned) * side)
                held[a:b] -= up
        return x, held

    def files(self, frame, x, v, held):
        """The files that a frame consists of, with what is in them."""
        columns = x / self.metres + self.place, v / self.metres, held / self.metres + self.place
        for i, (a, b) in enumerate(zip(self.cuts, self.cuts[1:])):
            kind, what = self.rows[i]
            rows = [k[a:b].astype('<f4').tobytes() for k in columns[:what.bit_count()]]
            yield self.file(i, frame), struct.pack('<8sIII', b'BPHYSICS', kind | 1 << 16, b - a, what) + b''.join(b'\0' + k for k in rows)

    def write(self, frame, files):
        """All of a frame at once, or nothing of it."""
        parts = []
        for path, what in files:
            parts.append((self.folder / f'part{len(parts)}', path))
            parts[-1][0].write_bytes(what)
        with self.more:
            for part, path in parts:
                os.replace(part, path)
            self.done = frame

    def solver(self, made):
        # One core stays free for Blender itself.
        cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
        solver = library().cloth(device=chosen(), threads=max(1, cores - 1), go_on=self.going, count=self.count, **{k: q for k, q in made.items() if k != 'met'})
        if made.get('solid'):
            loose = solver.loose()
            self.loose = [name for name, a, b in zip(self.names, self.cuts, self.cuts[1:]) if loose[a:b].any()]
        return solver

    def step(self, cloth, motion):
        q = dict(motion)
        if not q['seconds'] > 0: # Speed Multiplier 0: time stands still
            # No rate was imposed over this interval. Keep the union of
            # pending changes for the first moving step, as in saved().
            self.arriving = None
            return None
        fields, feels, lean = q.pop('fields'), q.pop('feel'), q.pop('lean')
        q.pop('shift'), q.pop('turned')
        if lean or any(len(some) for some in fields):
            x, v = cloth.read()
            q['pull'] = np.zeros_like(x)
            for i, (some, feel) in enumerate(zip(fields, feels)):
                cut = slice(self.cuts[i], self.cuts[i + 1])
                if isinstance(some, list) and some: # what they did is kept for a bake that goes on from here, in place of grids and textures
                    some = fields[i] = np.float32(feel(some, x[cut], v[cut], q['seconds']))
                if len(some):
                    q['pull'][cut] = some[:, :3]
                    if some.shape[1] == 6: # cached acceleration and magnetic rate
                        if 'magnetic' not in q:
                            q['magnetic'] = np.zeros_like(x)
                        q['magnetic'][cut] = some[:, 3:]
                if lean:
                    q['pull'][cut] += lean[i]
        r = cloth.step(settle=self.jumped, **q)
        self.jumped, self.arriving = self.arriving, None
        return r

    def device(self):
        """What computes it, in words, and why that is no card."""
        why = library().trouble or (self.slow if self.on == 'cpu' != chosen() else '')
        return (library().devices[self.on], why) if self.on else ('', '')

    def run(self):
        from . import physika_cloth, physika_hair
        cloth_fields.gate.cloth_gate_worker()
        try:
            self.solve()
        except (physika_cloth.Stopped, physika_hair.Stopped):
            pass
        except BaseException as exc:
            if not isinstance(exc, (physika_cloth.Error, physika_hair.Error, OSError)):
                traceback.print_exc()
            # Only the bake knows which object owns a point of the combined scene.
            if grid := re.fullmatch(r'solid \d+ at point (\d+): (.+)', str(exc)):
                name = self.names[np.searchsorted(self.cuts[1:], int(grid[1]), side='right')]
                self.wrong = (f'A part of {name} is too thin to fill. Make it thicker, or choose Springs.'
                              if grid[2] == 'the grid cannot support the whole skin' else f'{name} — {grid[2]}')
            else:
                self.wrong = ending(exc) # keep the words alone, so the exception releases the solver
        finally:
            if self.solving:
                try:
                    if self.resumes and self.first <= self.done == self.stands and not self.state(self.done).exists():
                        self.write(self.done, [(self.state(self.done), self.saved(self.solving))]) # what stopped it left it as it was before that step
                except (physika_cloth.Error, OSError):
                    pass # then it goes on from the one before
                self.solving.free()
                self.solving = None
            self.ended = True
            cloth_fields.ends()
            cloth_fields.gate.cloth_gate_last(ctypes.byref(self.going))

    @property
    def working(self):
        return self.thread is not None and not self.ended

    def jump(self, made, scene):
        now = jumped(made, scene)
        self.jumped = settling(self.jumped, now)
        return now

    def saved(self, cloth):
        """All that the next step needs."""
        return (b'\0' if self.jumped is None else b'\1' + self.jumped.tobytes()) + cloth.save()

    def latest(self, frame):
        """The last frame up to this one that has a state."""
        return max((f for f in range(self.first, frame + 1) if self.state(f).exists()), default=None)

    def wanted(self):
        """Whether to go on."""
        return self.going.value == 1

    def solve(self):
        began, cloth, made, frame = time.perf_counter(), None, None, self.first
        if self.before: # go on from an earlier take, with what is new from here on
            old, frame = self.before, self.at
            for f in range(self.first, frame + 1):
                if not self.wanted():
                    return
                for i in range(len(self.keys)):
                    shutil.copyfile(old.file(i, f), self.file(i, f))
                if f in old.found:
                    self.found[f] = old.found[f]
                if f in old.pulled:
                    self.pulled[f] = old.pulled[f]
            # The state nearest to the frame, and from there as before.
            start = old.latest(frame)
            made = was = old.read[start - old.first][0]
            if old.base == start: # from the file: only what of the scene is needed here
                if not self.given(start):
                    return
                made = self.read[start - self.first][0]
            cloth = self.solving = self.solver(made)
            state, n = old.state(start).read_bytes(), len(made['rest'])
            self.jumped = np.frombuffer(state[1:n + 1], bool) if state[0] else None
            cloth.load(state[1 + n * state[0]:])
            self.jump(was, made)
            for f in range(start + 1, frame + 1):
                cloth, made = self.changed(cloth, made, old.read[f - old.first][0])
                self.step(cloth, old.read[f - old.first][1])
            for f in range(self.first, start + 1):
                if old.state(f).exists() and self.wanted():
                    shutil.copyfile(old.state(f), self.state(f))
            self.done = self.stands = frame
            self.base = max(old.base, self.base)
        while frame <= self.last:
            if not self.given(frame):
                return
            scene, motion = self.read[frame - self.first]
            if not self.resumes: # nobody will ask for it again
                self.read[frame - self.first] = None
            if cloth is None:
                made, cloth = scene, self.solver(scene)
                self.solving = cloth
                if scene.get('shrink') is not None or scene.get('start') is not None:
                    self.jump(dict(scene, shrink=None, rest=scene['rest'] if scene.get('start') is None else scene['start']), scene)
            else:
                cloth, made = self.changed(cloth, made, scene)
                if frame > self.first and frame > self.done:
                    r = self.step(cloth, motion)
                    self.found[frame] = (r['unsolved'] > 0, r['crossed'] > 0 or r['through'] > 0 if self.count else None) if r else self.found.get(frame - 1, (False, None)) # it stands
            self.stands = frame # what the solver has
            self.on = 'cpu' if self.on == 'cpu' else cloth.device() # that it had to leave the card is worth a word at the end
            if frame > self.done:
                x, v = cloth.read()
                if self.found.get(frame, (False,))[0]:
                    self.pulled[frame] = pull(x, made)
                shown, held = self.side(x, motion)
                # Between two frames Blender draws a curve through both, with the speeds in its cache. It takes them as lengths a frame.
                files = list(self.files(frame, shown, v * motion['seconds'], held))
                self.judge(shown, scene, motion)
                if self.resumes and (frame == self.first or frame == self.last or (frame - self.first) % EVERY == 0):
                    files.append((self.state(frame), self.saved(cloth)))
                self.write(frame, files)
            # Known after the first step, so that nobody waits for the end of a bake that is slow for it
            if self.names and (frame in ((self.at or self.first) + 1, self.last) or self.still and (frame - self.first) % EVERY == 0):
                tangled = cloth.tangled()
                self.still = [name for name, a, b in zip(self.names, self.cuts, self.cuts[1:]) if any(tangled[a:b])]
            self.seconds = time.perf_counter() - began
            frame += 1

    def given(self, frame):
        """Waits until this frame is read. False if nobody wants it any more."""
        gate = cloth_fields.gate
        while True:
            turn = gate.cloth_gate_turn()
            if not self.wanted():
                return False
            if len(self.read) > frame - self.first:
                return True
            gate.cloth_gate_rest(turn, 1)

    def changed(self, cloth, made, scene):
        if scene is made or all(np.array_equal(made.get(k), scene.get(k)) for k in {*made, *scene} - {'body'}): # where the body is now is no change
            return cloth, scene
        new = self.solver(scene)
        try:
            new.load(cloth.save())
        except BaseException:
            new.free()
            raise
        self.solving = new
        cloth.free() # or two of them would lie on the card
        self.arriving = self.jump(made, scene)
        return new, scene

    def start(self):
        library() # and with it the gate
        self.thread = threading.Thread(target=self.run, name='physika-cloth')
        self.thread.wanted = self.wanted # see cloth_fields.athome
        cloth_fields.launch(self)

    def wait(self):
        while self.working:
            cloth_fields.serve(.1)

    def halt(self):
        if self.going.value == 1:
            self.going.value = 0
        cloth_fields.serve()

    def stop(self):
        once, self.going.value = self.going.value < 2, 2
        if once and self.thread and self.thread.ident: # or it never began
            cloth_fields.land(self)

    def drop(self):
        """It ends, and nothing is left of it on disk."""
        self.stop()
        shutil.rmtree(self.folder, ignore_errors=True)

    # A bake that was stopped can go on in the file that is opened again. Its frames are in Blender's caches there, what else
    # that takes at the first of its objects: no code, whoever made the file.

    def packed(self):
        """What it can go on from later: how many objects, the frame and the metres in a unit, and all the rest."""
        at = self.latest(self.done)
        (made, motion), out = self.read[at - self.first], io.BytesIO()
        about = dict(last=self.last, place=list(map(float, self.place)), found=[[f, bool(a), b if b is None else bool(b)] for f, (a, b) in list(self.found.items()) if f <= at],
                     met=made['met'], body_number=int(made['body_number']), meshes=self.meshes)
        rows = {k: made[k] for k in ('body_triangle', 'rest', 'shrink', 'strut', 'strut_length') if made.get(k) is not None}
        if motion.get('body') is not None:
            rows['body'] = motion['body']
        np.savez_compressed(out, about=np.frombuffer(json.dumps(about).encode(), 'u1'), state=np.frombuffer(self.state(at).read_bytes(), 'u1'), **rows)
        return f'{len(self.keys)}:{at}:{self.metres!r}', base64.b64encode(out.getvalue()).decode()

    @classmethod
    def unpacked(cls, objs, at, metres, kept):
        """The bake that these objects show, with its frames from their caches."""
        try:
            with np.load(io.BytesIO(base64.b64decode(kept)), allow_pickle=False) as some:
                if some.zip.testzip(): # numpy itself doesn't look at the sums
                    raise ValueError
                rows = {k: some[k] for k in some.files}
        except Exception as exc: # whatever somebody has written there
            raise Refused(DAMAGED) from exc
        try: # it is whole: if it can't be understood, it was written by another version
            about = json.loads(rows.pop('about').tobytes())
            this = cls.__new__(cls)
            mods = [computed(o) for o in objs]
            this.first, this.last, this.done, this.base, this.metres = mods[0].point_cache.frame_start, about['last'], at, at, metres
            this.place, this.found, this.pulled = np.array(about['place'], float), {f: (a, b) for f, a, b in about['found']}, {}
            this.keys, this.meshes = [key(o, m) for o, m in zip(objs, mods)], about['meshes']
            # Unpacking requires a baked cache, so the mesh still carries
            # its cut. In particular a bake saved by 0.4.2 has no turns.
            this.rotated = {i for i, o in enumerate(objs) if diagonals.rotated(o)}
            # From a saved bake the whole prefix through at is kept.
            this.folded = {i: at for i, o in enumerate(objs)
                           if any(m.quad_method == 'FIXED' and generated_cut(o, m) for m in cuts_of(o))}
            state, body = rows.pop('state').tobytes(), rows.pop('body', None)
            this.read = [None] * (at - this.first) + [(dict(rows, met=about['met'], body_number=about['body_number']), {} if body is None else dict(body=body))]
        except Exception as exc:
            raise Refused(OTHER) from exc
        this.going, this.ended, this.wrong, this.thread, this.more, this.cuts, this.before = ctypes.c_int(2), True, None, None, threading.RLock(), None, None
        this.folder = Path(tempfile.mkdtemp(prefix='physika-cloth-', dir=bpy.app.tempdir))
        try:
            this.state(at).write_bytes(state)
            for i, (o, m) in enumerate(zip(objs, mods)):
                on_disk(o, m.point_cache, {f: this.file(i, f) for f in range(this.first, at + 1)})
        except BaseException:
            this.drop()
            raise
        return this


def pull(x, made):
    """How many times as long as it was made the longest edge of the cloth is. Solids may be pulled as they like, hair keeps its length."""
    if made.get('triangle') is None:
        return 1.
    t, most = np.asarray(made['triangle']), 1.
    shrink = 1. if made.get('shrink') is None else np.asarray(made['shrink']).reshape(len(t), -1).max(1)
    cloth = np.ones(len(t), bool) if made.get('solid_of') is None else np.asarray(made['solid_of']) < 0
    for i in range(3):
        now, drawn = (np.linalg.norm(q[t[:, i]] - q[t[:, i - 1]], axis=1) for q in (x, made['rest']))
        edge = cloth & (drawn > 0) # a net point has three equal corners
        most = max(most, (now[edge] / (drawn * shrink)[edge]).max(initial=1.))
    return float(most)


def inexact(doubts):
    """In words for the user: where to look, and for what."""
    a, b, far, count = doubts
    where = f'Frame {a} is' if a == b else f'Frames {a} to {b} are' if 2 * count > b - a else f'{count} frames from {a} to {b} are'
    if far >= 1.5:
        return f'{where} not exact: the cloth is pulled to {far:g} times its length there. Look for a body that moves out through its pins, or for pins that go apart.'
    return f'{where} not exact. Look there for what is squeezed, or for bodies or pins that go through each other.'


def stuck(names):
    return f"{' and '.join(names)} still {'goes' if len(names) == 1 else 'go'} through something as on the first frame"


def loose_grid(names):
    return f"The grid in {' and '.join(names)} missed a thin connection. Set a finer Cell Size by hand and bake again"


def doubted(cache):
    """The same for the bake that a cache holds, also in a file that was opened again. What is caught since the start is the cause: then only that."""
    if not bake_of(cache):
        return ''
    known = note(cache)
    if known.caught:
        message = f'{known.caught}. Move them apart there and bake again'
    elif known.inexact:
        a, b, far, count = known.inexact.split()
        message = inexact((int(a), int(b), float(far), int(count)))
    else:
        return known.loose
    return f'{known.loose}. {message}' if known.loose else message


def extends(x, t, metres):
    """Whether there is anything of a body. One scaled to nothing is a way to take it out of a scene."""
    a, b, c = (x[t[:, k]] for k in range(3))
    return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() * metres ** 2 / 2 > 1e-7 # a third of a millimetre square


def on_disk(obj, cache, files):
    """Copies frames out of a cache of Blender's. Those in memory it writes for us, for a moment, as those of a disk cache."""
    if waiting(cache):
        for f, to in files.items():
            shutil.copyfile(next(Path(bpy.path.abspath(cache.filepath)).glob(f'*_{f:06d}_*.bphys')), to)
        return
    folder, was, disk = cache_folder(), cache.name, cache.use_disk_cache
    try:
        if not disk:
            cache.name = f'physika-{uuid.uuid4().hex}'
            cache.use_disk_cache = True
        name = cache.name or obj.name.encode().hex().upper()
        for f, to in files.items():
            # Unnamed caches on the same object differ only in the last number.
            if (there := folder / f'{name}_{f:06d}_{max(0, cache.index):02d}.bphys').is_file():
                shutil.copyfile(there, to)
            else:
                raise Refused(f"Frame {f} of the bake can't be read from {folder}. Bake from the start.")
    finally:
        if not disk:
            if cache.use_disk_cache: # or Blender couldn't write them, and to put it off once more would take them out of its memory, too
                cache.use_disk_cache = False
            cache.name = was


# Playback. Whose bake a cache holds, and who may replace it.

OURS = 'physika:'


TEMP_CACHE = 'physika', 0 # how Blender finds the frames in a take or a waiting folder
WAITS = re.compile(r'physika-(cloth|hair)-[^/\\]+-\d+-\d+[/\\]?$') # the folder of a bake that waits, see Playback.wait


def waiting(cache):
    """What Playback.wait() has left, if the frames of this cache lie in a folder of ours until the file has a name."""
    if cache.use_external and WAITS.search(cache.filepath):
        with contextlib.suppress(OSError, ValueError):
            some = json.loads((Path(bpy.path.abspath(cache.filepath)) / 'bake').read_text())
            some['own'][3:] = cache.frame_start, cache.frame_end # the user may have set others since, for the next bake
            known = cache.id_data.physika_cloth.bakes.get(some['mark'].split(':')[1])
            if known and known.wish:
                some['own'][:2] = json.loads(known.wish)
            return some


def temporary(cache, own):
    """Keep a rename for when the frames leave our files. Never redirect a Disk Cache to another bake's files."""
    if not cache.use_external or (cache.name, cache.index) == TEMP_CACHE:
        return own
    name, index, disk, *span = own
    if not disk:
        if cache.name != TEMP_CACHE[0]:
            name = cache.name
        if cache.index != TEMP_CACHE[1]:
            index = cache.index
    cache.name, cache.index = TEMP_CACHE
    cache.filepath = cache.filepath # ask Blender to read the files again under their original name
    cache.frame_start, cache.frame_end = span
    return name, index, disk, *span


def wishes(cache):
    """A rename before the first save belongs to this bake, including through undo."""
    if cache.use_external and (cache.name, cache.index) != TEMP_CACHE and (some := waiting(cache)) and (known := note(cache)):
        known.wish = json.dumps(temporary(cache, some['own'])[:2])


def mark(cache):
    """The name of ours that stands in this cache, if there is one."""
    if some := waiting(cache):
        return some['mark']
    return cache.filepath if cache.filepath.startswith(OURS) and not cache.use_external else ''


SESSION = uuid.uuid4().hex # numbers of objects count in this one only


def note(cache):
    """What we know of the bake whose name stands in this cache, None if we know nothing. It is kept at the object, as a cache has no room for it."""
    name = mark(cache)
    return cache.id_data.physika_cloth.bakes.get(name.split(':')[1]) if name else None


def bake_of(cache):
    """The name of our bake that this cache holds, None if it holds none of ours. This alone says whose the frames in a cache are."""
    if cache.is_baked and not cache.id_data.library and (known := note(cache)) and not known.strange:
        return known.name + known.since


def held(cache):
    """The same, or the last one that it held, until Delete Bake. A copy of a baked object never held one."""
    if cache.is_baked:
        return bake_of(cache)
    if (known := note(cache)) and known.holder == holder(cache.id_data):
        return known.name + known.since


def holder(obj):
    return f'{SESSION} {obj.session_uid}'


def known_again(obj, name):
    """The object comes from a file, where it had this name. A copy that was made in a Blender without us says there that it is another one."""
    some = {known.name for of in played(obj) for c in of.point_cache.point_caches if c.is_baked and (known := note(c))}
    for known in obj.physika_cloth.bakes:
        known.holder = holder(obj) if known.name in some or known.called == name else ''


def forget_old(obj):
    """What we know of bakes whose name stands in no cache of the object any more."""
    bakes = obj.physika_cloth.bakes
    some = {known.name for of in played(obj) for c in of.point_cache.point_caches if (known := note(c))}
    for i in reversed([i for i, known in enumerate(bakes) if known.name not in some]):
        bakes.remove(i)


def name_of(take, sheet=0):
    """What is written there: the bake, which of its objects, and the last frame if there should be more."""
    return f'{OURS}{take.folder.name}:{sheet}' + (f':{take.done}' if take.done < take.last else '')


def end_of(mark):
    """The last frame of a bake of ours that was stopped, by what is written there. Endless if it wasn't."""
    return int(mark.split(':')[3]) if mark.count(':') > 2 else math.inf


def kept(cache):
    """What the user has to know about where the frames of our bake are, if there is anything."""
    if waiting(cache):
        return "The file has no name yet. Save it to keep this bake"
    if cache.use_disk_cache and bake_of(cache) and bpy.data.filepath: # Save As leaves them where they are, with Blender's own bakes, too
        folder = cache_folder()
        name = cache.name or cache.id_data.name.encode().hex().upper()
        if not (folder / f'{name}_{cache.frame_start:06d}_{max(0, cache.index):02d}.bphys').exists():
            return f"The frames are not in {folder.name}: Save As leaves a Disk Cache behind. Copy the folder of the old file to this name, or bake again"
    return ''


def cache_folder():
    path = Path(bpy.data.filepath)
    return path.with_name('blendcache_' + path.stem)


def reach(cache):
    """How far the bake in it goes. Only ours says so if it was stopped, another's may not be asked."""
    if bake_of(cache):
        return end_of(mark(cache))
    return math.inf if cache.is_baked or cache.use_external else -math.inf


MARKS = 'baked', 'edges', 'live'
maybe = set(MARKS) # what an object of this file may have set


def having(mark, scene=None):
    """The objects that have this set, of a scene or of the file. Each frame asks, and in a file without any it costs nothing.

    An object can only get it where it is set, with another file, by undo and by an import: they all add to `maybe`. A copy has it from one that is there."""
    if mark not in maybe:
        return []
    some = [o for o in bpy.data.objects if getattr(o.physika_cloth, mark)]
    if not some:
        maybe.discard(mark)
    return some if scene is None else [o for o in some if scene in o.users_scene]


def noted(scene):
    """Blender's own Bake goes through the frames of a cache that isn't baked, and leaves our name on it: what is baked there from now on is the user's.

    The object itself remembers that, so that undo and a copy have it as it was for them."""
    for obj in having('baked', scene):
        for of in played(obj) if not obj.library else ():
            if not of.point_cache.is_baked and (known := note(of.point_cache)):
                shorter(of.point_cache, known)
                if not known.strange:
                    known.strange = True


def came(items):
    """Objects from another file, that may be an earlier or a later state of this one: their bakes are others."""
    maybe.update(MARKS)
    new = uuid.uuid4().hex[:8] # those that came together are still one bake
    for i in items:
        if isinstance(i.id, bpy.types.Object) and not i.id.library:
            for known in i.id.physika_cloth.bakes: # what stands in the cache stays: a disk cache, or one that waits, can't have another
                known.since += f'-{new}'
                known.against = ' '.join(f'{k}-{new}' for k in known.against.split())
            known_again(i.id, i.name)


def played(obj):
    """What of this object has caches of Blender's. A list: what is done with one may take a modifier of ours away, and Blender's loop would fall over that."""
    return [of for m in obj.modifiers if (of := m if m.type in ('CLOTH', 'SOFT_BODY') else m.particle_system if m.type == 'PARTICLE_SYSTEM' else None)]


GROWN = 100 # Hair that nobody combed Blender grows anew when it likes, over the frames 0 to 100 of its cache, and draws none if the cache ends too early


def release(obj):
    """One that waits and is no bake any more: Delete Bake doesn't end an external cache, and a copy of the object has one that isn't baked.
    And one that had to be longer for the bake."""
    for of in played(obj) if not obj.library else ():
        c = of.point_cache
        if not c.is_baked and (some := waiting(c)):
            blank(obj, c, some['own'])
            c.filepath = some['mark'] # as Blender leaves it with other bakes
        if c.is_baked:
            wishes(c)
        elif known := note(c):
            shorter(c, known)


def shorter(cache, known):
    """The bake that made it longer is deleted: it ends where the user's does."""
    if known.ends:
        if cache.frame_end == GROWN: # or the user has chosen another since
            cache.frame_end = known.ends
        known.ends = 0


def released(scene, graph=None):
    """Blender tells nobody of a Delete Bake, so whatever happens next looks for it, as long as anything waits."""
    if not (bpy.data.filepath or busy or job or rendering(graph)):
        for obj in having('baked', scene):
            release(obj)


def edges(obj):
    """Whether Edges is on for the user, see sprung()."""
    return obj.soft_body.use_edges or obj.physika_cloth.edges


def sprung(obj, here=True):
    """Edges of a soft body is off as long as our frames play in it, and otherwise what the user has set.

    Blender builds all springs anew whenever something of the object has changed, when the file is opened and each time that the timeline passes the
    first frame, also where it only plays a bake and needs none: 11 s for 41,000 points, 50 s with Bending and Stiff Quads. Without Edges there are
    none to build, and a bake plays the same. What the user has set is kept at the object, so that undo, a copy and the file have it.
    here: False when the add-on goes, as nobody would turn it on again."""
    own = obj.physika_cloth
    if obj.library or obj.override_library or not (own.edges or own.baked or job and obj in job.objs):
        return
    mod = PARTS['SOFT_BODY'].modifier(obj)
    if mod and here and (job and obj in job.objs or bake_of(mod.point_cache)):
        if mod.settings.use_edges:
            mod.settings.use_edges, own.edges = False, True
    elif own.edges:
        own.edges = False
        if mod:
            mod.settings.use_edges = True


def all_sprung(here=True):
    for obj in {*having('edges'), *having('baked'), *(job.objs if job else ())}:
        sprung(obj, here)


def deleted():
    """Soft bodies whose bake is gone and whose Edges is still off."""
    return [] if job else [(o, mod.point_cache) for o in having('edges') if not o.library and (mod := PARTS['SOFT_BODY'].modifier(o)) and not bake_of(mod.point_cache)]


def sprung_soon():
    """Delete Bake tells nobody, but the panel is drawn anew, and has to show what the user has set. It may change nothing itself."""
    if deleted() and not bpy.app.timers.is_registered(respring):
        bpy.app.timers.register(respring)


def respring():
    """Blender keeps the frames of a deleted bake until something is changed, and Cache to Bake brings them back. Edges would be such a change, but
    not while they are a bake, if the timeline then comes by the first frame."""
    global busy
    scene, was, busy = bpy.context.scene, busy, True
    try:
        for obj, c in deleted():
            keeps = mark(c) and not (c.is_outdated or c.use_external) and obj.name in scene.objects
            with bpy.context.temp_override(point_cache=c, object=obj, active_object=obj):
                if keeps:
                    bpy.ops.ptcache.bake_from_cache()
                sprung(obj, False)
                if keeps:
                    at = frame_position(scene)
                    bpy.context.view_layer.update() # only now it calls them outdated
                    go_to(scene, c.frame_start) # and here no longer
                    go_to(scene, at[0], subframe=at[1])
                    bpy.ops.ptcache.free_bake()
    finally:
        busy = was


def untie(take):
    """Copies of objects that were made while these played the files of a take: they have no frames."""
    for obj in bpy.data.objects:
        for of in played(obj) if not obj.library else ():
            for i in reversed([i for i, c in enumerate(of.point_cache.point_caches) if c.use_external and c.filepath.startswith(str(take.folder) + os.sep)]):
                of.point_cache.point_caches.active_index = i
                c = of.point_cache
                if len(c.point_caches) > 1:
                    with bpy.context.temp_override(point_cache=c, object=obj, active_object=obj):
                        bpy.ops.ptcache.remove()
                else:
                    blank(obj, c, ('', 0, False, take.first, take.last))


def linked(file, to):
    """The same file in another folder, without another copy of it where the disk can do that."""
    try:
        os.link(file, to)
    except OSError:
        shutil.copyfile(file, to)


def blank(obj, cache, own):
    """An external cache that is the modifier's own again, and empty."""
    own_cache(cache) # detach before restoring a name, or Blender renames files in the project's cache folder
    cache.filepath = ''
    cache.name, cache.index, disk, cache.frame_start, cache.frame_end = own
    free(obj, cache)
    if disk:
        cache.use_disk_cache = True


class Playback:
    """The frames of a take in the cloth cache of Blender's modifier.

    While the bake goes on Blender plays the take's own files: in the modifier's cache, or in one of our own beside it if
    something is baked there. settle() moves them into the file that is open, or into its cache folder if the user has chosen
    Disk Cache. leave() puts everything back as it was."""

    def __init__(self, context, obj, sheet=0, uid=None):
        self.scene, self.layer = context.scene, context.view_layer
        self.obj, self.sheet = obj, sheet # which of the take's
        self.uid = uid or getattr(computed(obj), 'persistent_uid', None) # hair in Curves has no such modifier
        self.shows = self.of = None # the last frame that Blender has, and of which take
        release(obj) # if nobody has looked since Delete Bake
        self.theirs = self.ours = None # the user's cache and ours beside it, while there is one
        self.reach = self.held()

    def held(self):
        """How far the bake goes that is there. Only one that goes as far replaces it, and only if it is ours."""
        self.into, self.was = self.cache.as_pointer(), bake_of(self.cache) # the bake is for this one, whichever the user looks at later
        return reach(self.cache)

    @property
    def cache(self):
        """The one that the modifier plays."""
        try:
            return found(self.obj, self.uid).point_cache
        except ReferenceError:
            raise Refused('The modifier was removed while it was baked.') from None

    def turn(self, name):
        with bpy.context.temp_override(point_cache=self.cache, object=self.obj, active_object=self.obj):
            getattr(bpy.ops.ptcache, name)()

    def choose(self, pointer):
        some = self.cache.point_caches
        i = next((i for i, c in enumerate(some) if c.as_pointer() == pointer), None)
        if i is not None:
            some.active_index = i
        return i is not None # or the user has removed it

    def room(self):
        """A cache of our own if something is baked in the user's."""
        c = self.cache
        if self.ours is None and (c.is_baked or c.use_external):
            span = c.frame_start, c.frame_end, c.frame_step
            self.theirs = c.as_pointer()
            self.turn('add')
            c = self.cache
            self.ours = c.as_pointer()
            c.frame_start, c.frame_end, c.frame_step = span

    @property
    def away(self):
        """Whether the user looks at another cache than the one that the frames go to."""
        return self.cache.as_pointer() != (self.ours or self.into)

    def back(self):
        if self.away and not self.choose(self.ours or self.into):
            raise Refused('The cache was removed while it was baked.')

    def show(self, take):
        if self.shows is None:
            self.back()
            self.room()
            c = self.cache
            self.own, self.mark = (c.name, c.index, c.use_disk_cache, c.frame_start, c.frame_end), mark(c)
            at = frame_position(self.scene)
            go_to(self.scene, c.frame_start) # or Blender calls its cache outdated
            c.use_external = True
            c.name, c.index = TEMP_CACHE
            self.again(take)
            self.layer.update()
            go_to(self.scene, at[0], subframe=at[1])
        elif self.away:
            return
        elif take is not self.of or take.done > self.shows:
            self.again(take)
            self.layer.update()

    def again(self, take):
        """Blender looks which files there are. It costs nothing until the object is evaluated.

        It takes the cache's frames from the files that it finds, and frame 0 for none. They have to be the user's again before that, as
        then it makes the list of marks for the timeline, which draws all frames of the cache and would read on behind a shorter list."""
        c = self.cache
        self.own = temporary(c, self.own)
        c.filepath = str(take.place_of(self.sheet)) + os.sep
        c.frame_start, c.frame_end = self.own[3:]
        self.shows, self.of = take.done, take

    def replacing(self):
        """Select the previous slot if it still holds the bake this job is replacing."""
        return self.was and self.choose(self.theirs) and bake_of(self.cache) == self.was

    def arrive(self, take):
        """The frames are played where they will stay: in the user's cache, unless there is something else by now than the bake of ours that the button was
        pressed for: Blender's own bake or files of the user's stay, and ours is beside them for good."""
        if self.shows is None:
            self.back()
            self.room()
        if self.ours:
            if not self.replacing():
                self.into = self.ours
                self.theirs = self.ours = None
                self.shows = self.shows and -1 # look again
            else:
                self.leave()
                if not bpy.data.filepath and waiting(self.cache):
                    return # switch external folders directly, keeping this slot
                self.free()
                go_to(self.scene, self.cache.frame_start)
        self.back()
        self.show(take)

    def settle(self, take, bake=True):
        """What is done of the take is the bake from now on, or only what is in the cache."""
        at = frame_position(self.scene)
        self.arrive(take)
        self.own = temporary(self.cache, self.own)
        if bpy.data.filepath:
            self.move(self.own, name_of(take, self.sheet) if bake else self.mark)
        elif bake:
            c = self.cache
            history[os.path.realpath(self.folder)] = (self.obj.session_uid, self.uid, c.point_caches.active_index)
            c.filepath = str(self.folder) + os.sep
            c.frame_start, c.frame_end = self.own[3:]
            self.layer.update()
        else:
            self.empty()
        go_to(self.scene, at[0], subframe=at[1])
        self.shows = None
        if bake:
            self.obj.physika_cloth.baked = True
        else:
            if self.cache.is_baked:
                self.unbake()
            self.other()

    def empty(self):
        blank(self.obj, self.cache, self.own)
        self.cache.filepath = self.mark
        self.other()

    def other(self):
        """The cache still says which bake was there before, as after Delete Bake, or nobody would know any more who was baked together. What is in it now isn't that."""
        if known := note(self.cache):
            known.strange = True

    def know(self, take, against):
        """What is there is ours from now on, see bake_of()."""
        obj, name = self.obj, take.folder.name
        self.was = name # if the bake goes on
        bakes = obj.physika_cloth.bakes
        known = bakes.get(name) or bakes.add()
        known.name, known.since, known.strange, known.holder, known.called = name, '', False, holder(obj), ''
        known.wish = ''
        known.against, known.inexact, known.goes_on, known.kept = against, ' '.join(map(str, take.doubts() or ())), '', ''
        known.caught = stuck(take.still) if take.still else ''
        known.loose = loose_grid(take.loose) if take.loose else ''
        forget_old(obj)
        return bakes[name]

    def wait(self, take, cleanup):
        """Finish all file writes while the previous bake still plays in its own slot."""
        if self.uid is None: # Curves pack their frames in the modifier
            return
        self.back()
        self.shows = self.shows and -1 # include the last frames of a stopped bake
        self.show(take)
        self.own = temporary(self.cache, self.own)
        if self.ours and self.replacing():
            if old := waiting(self.cache):
                self.own = *old['own'][:3], *self.own[3:] # keep the span prepared for the new frames
        self.back()
        self.folder = folder = Path(bpy.app.tempdir) / f'{take.folder.name}-{self.sheet}-{take.done}'
        if not folder.exists():
            new = Path(tempfile.mkdtemp(prefix='new-', dir=folder.parent)) # whole or not at all
            cleanup.callback(shutil.rmtree, new, ignore_errors=True)
            for f in self.frames(take):
                linked(take.file(self.sheet, f), new / take.file(self.sheet, f).name)
            (new / 'bake').write_text(json.dumps(dict(mark=name_of(take, self.sheet), own=self.own)))
            new.rename(folder)
            cleanup.callback(shutil.rmtree, folder, ignore_errors=True)

    def frames(self, take):
        """Those that Blender needs of it."""
        return range(take.first, take.done + 1)

    def pack(self):
        """The file has a name now."""
        at, some = frame_position(self.scene), waiting(self.cache)
        self.move(some['own'], some['mark'])
        go_to(self.scene, at[0], subframe=at[1])

    def move(self, own, name):
        """The frames of a folder into the file, or into its cache folder."""
        c = self.cache
        named, index, disk, *span = own
        go_to(self.scene, c.frame_start)
        c.use_disk_cache = False
        c.use_external = False
        self.layer.update()
        c.name, c.index = named, index
        c.filepath = name # later Blender would take the frames for outdated
        c.frame_start, c.frame_end = span
        self.layer.update()
        if disk:
            c.use_disk_cache = True # Blender puts it off again if the disk is full
            self.layer.update()

    def leave(self):
        """What was there before is there again."""
        if self.ours:
            if self.choose(self.ours):
                self.turn('remove')
            self.choose(self.theirs)
        elif self.shows is not None:
            self.settle(self.of, False)
        self.theirs = self.ours = self.shows = None
        self.layer.update()

    def free(self):
        """The user's cache as before our bake that is in it."""
        if some := waiting(self.cache):
            blank(self.obj, self.cache, some['own'])
        else:
            self.unbake()

    def unbake(self):
        unbake(self.obj, self.cache)


class Passing(Playback):
    """The same while the timeline plays: only in the cache that the user looked at when it began, and never where a bake is."""

    def back(self):
        if self.away:
            raise Refused('Another cache was chosen while it was computed.')

    def room(self):
        if self.cache.is_baked or self.cache.use_external:
            raise Refused('There is a bake in this cache.')

    def settle(self, take, bake=False):
        """Without a take there is nothing in it."""
        seen = self.cache.as_pointer()
        if seen == self.into or self.choose(self.into): # or the user has removed it
            if take:
                super().settle(take, False)
            else:
                self.empty()
        if seen != self.into: # choosing even the same one makes Blender throw its frames away
            self.choose(seen)
        self.shows = None


def baked(scene):
    """Objects of this scene that play our frames."""
    for obj in scene.objects:
        if obj.physika_cloth.baked and (mod := computed(obj)) and bake_of(mod.point_cache):
            yield obj


def unbake(obj, cache):
    """What Delete Bake does."""
    with bpy.context.temp_override(point_cache=cache, object=obj, active_object=obj):
        bpy.ops.ptcache.free_bake()


def free(obj, cache=None):
    """The same, and nothing is left that says whose it was."""
    cache = cache or computed(obj).point_cache
    if some := waiting(cache):
        return blank(obj, cache, some['own'])
    if cache.filepath.startswith(OURS):
        cache.filepath = ''
    unbake(obj, cache)


# The bake as a whole. One at a time, as they share the timeline.

AHEAD = 4 # frames that are read before they are computed, with smoke among the fields
takes = {} # of this session, by name, to go on from
job = None


def retire():
    """Drop the takes that no cache holds any more."""
    some = {known.name + known.since for o in having('baked') if (mod := computed(o)) for c in mod.point_cache.point_caches if (known := note(c))}
    for name in set(takes) - some:
        takes.pop(name).drop()


def modifier(obj):
    return next((m for m in obj.modifiers if m.type == 'CLOTH'), None) if obj and obj.type == 'MESH' else None


PARTS = {'CLOTH': Sheet} # what reads a modifier, by its type. soft.py adds soft bodies


def computed(obj):
    """The modifier of this object that Physika computes, if it has one."""
    return modifier(obj) or (PARTS['SOFT_BODY'].modifier(obj) if 'SOFT_BODY' in PARTS else None)


def of_bodies(mod):
    """What is set at the bodies that it meets and means nothing here."""
    yes, only = PARTS[mod.type].meets(mod)
    some = [(o, o.modifiers[collider(o)].settings) for o, _ in bodies(shown(bpy.context.view_layer.layer_collection), only) if o != mod.id_data] if yes else []
    for name, what, unusual in (('Thickness Outer', "as thick as the fabric, or turn on Blender's Distances", lambda c: not mod.id_data.physika_cloth.distance and abs(c.thickness_outer - .02) > 1e-6),
                                ('Override Normals', 'a body holds from both sides', lambda c: c.use_normal)):
        if names := list(dict.fromkeys(o.name for o, c in some if c.use and unusual(c))):
            yield f"{name} of {names[0]}{f' and {len(names) - 1} more' if names[1:] else ''}: {what}"


def notes(mod):
    """What of the panel means nothing here or something else, if it is set."""
    s, c = mod.settings, mod.collision_settings
    if s.mass > 0 and _mixed(s)[1]['density'] < lightest() * (1 - 1e-9):
        yield f'Vertex Mass: weight is per area here, and no fabric is lighter than {1000 * lightest():.0f} g/m²'
    if abs(s.compression_stiffness - s.tension_stiffness) > 1e-6 or s.vertex_group_structural_stiffness and abs(s.compression_stiffness_max - s.tension_stiffness_max) > 1e-6:
        yield 'Compression: cloth buckles by its own measure'
    if s.bending_model != 'ANGULAR':
        yield 'Bending Model: always Angular'
    damping = PRESETS[fabric(s)[0]][4] if s.mass > 0 else 0
    if max(abs(getattr(s, k + '_damping') - damping) for k in ('tension', 'compression', 'shear')) > 1e-6 and max(abs(getattr(s, k + '_damping') - 5) for k in ('tension', 'compression', 'shear')) > 1e-6 or abs(s.bending_damping - .5) > 1e-6:
        yield 'Damping: not needed, fabric comes to rest by its own friction'
    default = type(c).bl_rna.properties
    if not mod.id_data.physika_cloth.distance and any(abs(getattr(c, k) - default[k].default) > 1e-6 for k in ('distance_min', 'self_distance_min')):
        yield "Distance: as thick as the fabric, or turn on Blender's Distances"
    if s.quality != type(s).bl_rna.properties['quality'].default or c.collision_quality != default['collision_quality'].default:
        yield 'Quality Steps: not needed, steps are taken as the cloth asks'
    if c.impulse_clamp or c.self_impulse_clamp:
        yield 'Impulse Clamping: not needed'
    yield from of_bodies(mod)
    if not c.use_self_collision:
        yield 'Self Collision: always on'


def keeps_own(obj):
    """A modifier that changes nothing, but gives the object an evaluated mesh of its own. Returns its number.

    Where no modifier takes effect, Blender lets the object show the evaluated mesh that all users of its mesh have in common. The mesh frees
    that when it is evaluated anew, and in a dependency cycle, as between two cloths that push each other, the object may have come before
    it: it then reads freed memory, and Blender crashes. One that is on needn't take effect: Blender passes over a Displace of Strength 0 or
    a Shrinkwrap without a target. It never does with an Edge Split, and copies the mesh for it even if that has nothing to split."""
    active = obj.modifiers.active
    m = obj.modifiers.new('Physika Reading', 'EDGE_SPLIT')
    m.use_edge_angle = m.use_edge_sharp = m.show_render = False
    obj.modifiers.active = active
    return m.persistent_uid


def found(obj, uid):
    """The modifier with this number. Nobody keeps a modifier, or what else belongs to an object or a scene, beyond the call that it was got in: the user
    may delete it, and Blender's Python says so only of the object or the scene itself. All else then reads and writes memory that is somebody else's."""
    for m in obj.modifiers:
        if m.persistent_uid == uid:
            return m
    raise Refused('The modifier was removed while it was baked.')


def key(obj, mod):
    return obj.session_uid, mod.persistent_uid


def frame_shown(scene):
    """The frame of a cache that is seen now: under Time Stretching the timeline counts otherwise."""
    return scene.frame_current * scene.render.frame_map_old // scene.render.frame_map_new


def resumable(obj, mod):
    """From which frame on a bake can continue the one that is there, or that was there until Delete Bake, and those that it has
    filled, in its order. None if it can't. One of this session from the frame that is shown, or from its end, one from the
    file from where it was stopped."""
    c, scene = mod.point_cache, bpy.context.scene
    if not (name := held(c)):
        return None
    some = [(computed(o).point_cache, o) for o in together(bpy.context, obj)]
    if not all(held(k) == name and k.is_baked == c.is_baked for k, _ in some):
        return None
    some = [o for _, o in sorted(some, key=lambda k: int(mark(k[0]).split(':')[2]))]
    if take := takes.get(name):
        at = max(min(frame_shown(scene), take.done), take.base)
        if at <= take.first: # nobody has moved the timeline
            at = take.done
        good = take.keys == [key(o, computed(o)) for o in some] and take.first == c.frame_start and take.metres == metres(scene)
    elif c.is_baked and (kept := note(computed(some[0]).point_cache).goes_on):
        count, at, unit = kept.split(':')
        at, good = int(at), int(count) == len(some) and float(unit) == metres(scene)
    else:
        return None
    return (at, some) if good and c.frame_start < at < c.frame_end else None


def taken(at, objs):
    """The take that resumable() has found."""
    c = computed(objs[0]).point_cache
    if (name := held(c)) not in takes:
        takes[name] = Take.unpacked(objs, at, float(note(c).goes_on.split(':')[2]), note(c).kept)
    return takes[name]


def joined(obj, mod):
    """Those that push it now and were not in its bake, which can't go on for that."""
    take = takes.get(bake_of(mod.point_cache))
    return [o.name for o in together(bpy.context, obj) if key(o, computed(o)) not in take.keys] if take else []


def named(disk):
    if disk and not bpy.data.filepath:
        raise Refused('Disk Cache keeps the frames beside the file, and this one has no name yet. Save it first, or turn Disk Cache off.')


def leave_modes(objs):
    """Objects of a bake go to Object Mode for it: in Edit Mode Blender shows no cloth. What they were in."""
    was = []
    for obj in objs:
        if obj.mode != 'OBJECT' and obj.is_editable:
            was.append((obj, obj.mode))
            with bpy.context.temp_override(object=obj, active_object=obj):
                bpy.ops.object.mode_set(mode='OBJECT')
    return was


def enter_modes(was):
    """Back to that, if the user hasn't gone elsewhere meanwhile."""
    for obj, mode in was:
        with contextlib.suppress(ReferenceError, RuntimeError):
            if bpy.context.view_layer.objects.active == obj and bpy.context.mode == 'OBJECT':
                bpy.ops.ed.undo_push(message='Bake with Physika') # that of an edited mesh knows nothing of the bake
                bpy.ops.object.mode_set(mode=mode)


def told(text):
    """Something went wrong where no button can say so."""
    print('Physika:', text)
    if not bpy.app.background:
        bpy.context.window_manager.popup_menu(lambda menu, _: menu.layout.label(text=text), title='Physika', icon='ERROR')


def spared(what, *args):
    """An extra at the end of a bake. One that fails is left out, it must not cost the frames nor their message."""
    try:
        what(*args)
    except Exception:
        traceback.print_exc()


class Job:
    stopping = False # Esc was pressed
    redone = False # redo has ended it
    kept = new = False # whether what was baked before is still there, or what this one has done
    lent = 0 # the last frame that a file was saved with
    recut = () # meshes lent to the file before this bake had frames
    seen = None # the last frame that attend() has heard of
    drawn = 0. # when the panels were drawn again
    used = 0. # when the user has last moved or pressed something
    asked = None # the frame that a render waits for
    quiet = True # whether Blender's cache can be told without evaluating the object
    modes = () # what the objects were in when the button was pressed
    stay, against = (), '' # the names of those that would move with them, but keep a bake, and of those bakes

    def __init__(self, context, obj, here=False):
        global job
        if job:
            raise Refused('A bake is running already.')
        ready()
        unplug()
        mod = computed(obj)
        if mod is None:
            raise Refused('Select a mesh with a Cloth modifier.')
        before = at = None
        self.objs = sorted(together(context, obj), key=lambda o: o.session_uid) # all that the same bake fills
        named(any(computed(o).point_cache.use_disk_cache and not computed(o).point_cache.use_external for o in self.objs))
        stay = staying(context, obj)
        self.stay = [o.name for o in stay] # any of them may be deleted before the end
        self.against = ' '.join(sorted({name for o in stay if (name := bake_of(computed(o).point_cache))}))
        if here:
            if not (found := resumable(obj, mod)):
                raise Refused('There is no Physika bake here that can go on from this frame. Bake from the start.')
            at, self.objs = found
            before = taken(at, self.objs)
        self.first, self.last = mod.point_cache.frame_start, mod.point_cache.frame_end
        try:
            for o in self.objs:
                if o.is_editable and modifier(o):
                    fitted(o)
                    as_computed(o, computed(o))
            self.playbacks = [Playback(context, o, i) for i, o in enumerate(self.objs)]
        except BaseException:
            restack()
            raise
        self.modes = leave_modes(self.objs)
        try:
            for i, o in enumerate(self.objs):
                if before is None:
                    diagonals.change(o)
                elif i in before.rotated:
                    diagonals.change(o, bpy.data.objects)
            self.reader = Read(context, self.objs, before and before.place)
        except BaseException:
            restack()
            enter_modes(self.modes)
            raise
        self.fields = self.reader.fields
        self.take, self.before, self.at, self.next, self.told = None, before, at, self.reader.first, 0.
        job = self
        for o in self.objs: # after the reader has its copies
            sprung(o)

    def look(self, seconds=math.inf):
        """Read on for so long. True as long as there is more to read."""
        end = time.perf_counter() + seconds
        r = self.reader
        while r and self.next <= r.last and time.perf_counter() < end and (self.take is None or self.working): # nobody computes the rest after an error
            if r.fields.domains and self.take and self.next > max(self.take.done, self.at or 0) + AHEAD and self.working: # smoke takes much memory
                cloth_fields.serve(.002)
                continue
            if self.before and self.next <= self.at:
                got = self.before.read[self.next - r.first]
                if self.next == r.first: # from there on it knows the shapes
                    r.frame(self.next)
                    for p, a, b in zip(r.parts, r.meshes_of, self.before.meshes):
                        if a != b:
                            other = 'other pins or groups' if a[:40] == b[:40] else 'another mesh'
                            if a.partition('/')[2] != b.partition('/')[2]:
                                other = 'a different Cell Size'
                            raise Refused(f"{p.obj.name} has {other} than in this bake, so it can't go on. Bake from the start.")
                if self.next == self.at:
                    now = r.goes_on(self.at, got)
                    got = now if self.before.base == self.at else got
            else:
                got = r.frame(self.next)
            if self.take is None:
                self.take = self.begin()
                self.take.start()
            self.take.add(got)
            self.next += 1
        if r and self.next > r.last:
            r.close()
            self.reader = None
        return self.reader is not None

    def begin(self):
        return Take(self.reader, self.before, self.at)

    @property
    def working(self):
        return self.take is not None and self.take.working

    def attend(self):
        """Lets the worker go on where it needs Blender's thread, see cloth_fields: longer if frames come quickly and nobody uses the window."""
        quick, self.seen = self.take.done != self.seen and time.perf_counter() > self.used + .5, self.take.done
        cloth_fields.serve(.08 if self.fields.textures else .05 if quick and cloth_fields.APART else 0.)

    def halt(self):
        """No more of it. What it is in the middle of may still take a moment, see working."""
        self.stopping = True
        if self.take:
            self.take.halt()
        if self.reader:
            self.reader.close()
            self.reader = None

    def tell(self):
        """Blender gets the new frames now and then, as often as it is worth the time that it takes.

        At the first frame it builds the cloth anew every time, .3 s for 90,000 points, and nothing new is seen: there moves() is enough."""
        now = time.perf_counter()
        if self.quiet and self.playbacks[0].shows is not None and frame_shown(self.playbacks[0].scene) <= self.take.first:
            return
        if self.take.done > max(self.take.first, self.playbacks[0].shows or 0) and now > self.told:
            anew = self.playbacks[0].shows is None # the cache is set up first, at the start and when the file was saved. That takes long, but only once
            self.all(lambda p: p.show(self.take))
            self.told = time.perf_counter() + max(1, 0 if anew else 20 * (time.perf_counter() - now))

    def moves(self):
        """The timeline is about to show another frame."""
        if self.quiet and self.take and (shows := self.playbacks[0].shows) is not None and self.take.done > shows:
            self.all(lambda p: p.away or p.again(self.take))

    def await_(self, frame):
        """A render has come to this frame, in a thread of its own or in Blender's. It goes on when the frame is there, or when no more come.
        While the scene is still being read none would: that waits for the render."""
        if self.reader or not self.take or not self.take.first <= (frame := min(frame, self.take.last)) or frame <= (self.playbacks[0].shows or 0):
            return
        self.asked = frame
        while self.asked and job is self:
            if threading.current_thread() is threading.main_thread():
                cloth_fields.serve(.05)
                self.answer()
            elif not cloth_fields.pause():
                break
        self.asked = None

    def answer(self):
        """While a render runs the caches are touched only where it waits."""
        if self.asked and (self.take.done >= self.asked or not self.working):
            try:
                self.all(lambda p: p.show(self.take))
            except Exception as exc: # finish() comes to it again
                print('Physika:', ending(exc))
            finally:
                self.asked = None

    def all(self, what):
        """Do this for every object, with the same frames for all of them. One that is gone doesn't cost the others theirs."""
        global busy
        gone, busy = None, True # the timeline moves, but not by the user
        try:
            with self.take.more:
                for p in self.playbacks:
                    try:
                        what(p)
                    except ReferenceError:
                        gone = Refused('What was baked is gone.')
                    except Exception as exc:
                        gone = exc
        finally:
            busy = False
        if gone:
            raise gone

    def settle(self):
        """The frames that are done are the bake from now on, unless one is there that goes further and this one isn't whole."""
        done, last = self.take.done, self.take.last
        self.kept = done < last and any(p.reach > done for p in self.playbacks)
        self.new = done > (self.take.first if self.at is None else self.at) and not self.kept
        if self.new and not bpy.data.filepath:
            try:
                with contextlib.ExitStack() as cleanup:
                    self.all(lambda p: p.wait(self.take, cleanup))
                    cleanup.pop_all()
            except BaseException:
                self.new = False
                self.all(lambda p: p.leave())
                raise
        self.all(lambda p: p.settle(self.take) if self.new else p.leave())
        for i, p in enumerate(self.playbacks if self.new else ()):
            known = p.know(self.take, self.against)
            if i == 0 and self.take.resumes and done < last:
                known.goes_on, known.kept = self.take.packed()

    def fresh(self):
        """Before the first frame of a cache Blender calls it outdated after every change, our own included, until it has seen that frame."""
        global busy
        try:
            stale = any(p.cache.is_baked and p.cache.is_outdated for p in self.playbacks)
        except Refused: # deleted meanwhile
            return
        if stale:
            scene = self.playbacks[0].scene
            at, busy = frame_position(scene), True
            try:
                go_to(scene, self.take.first)
                go_to(scene, at[0], subframe=at[1])
            finally:
                busy = False

    def lend(self):
        """The file is saved: with the scene as the user has made it, and with a bake that is whole or as far as it is."""
        if self.reader:
            self.reader.leave()
        if self.take and (self.playbacks[0].shows is not None or self.take.done > self.lent):
            self.lent = self.take.done
            self.settle()

    def cut(self, i):
        """The modifier that this bake needs, see as_computed(). There is one for all bakes of an object, so what others need stays: it is taken away
        only if no other cache of the object holds a bake, whoever made it, and no part of this one was there before. It draws all as it was
        computed, so it does no harm where nobody needs it. But for odd quads, see judge(): with those nothing is changed then, or what is baked
        would change its look. So if the first bake needs it and a second doesn't, a few faces are drawn otherwise in that. See later.md."""
        obj, some = self.objs[i], self.take.quads[i]
        if not obj.is_editable:
            return
        mod = computed(obj)
        others = any(c.is_baked and not ((known := note(c)) and known.name == self.take.folder.name) for c in mod.point_cache.point_caches)
        alone = self.at is None and not others
        if alone or i in self.take.folded and not (some and some[1].any()):
            as_computed(obj, mod, i in self.take.folded)

    def finish(self):
        """The end of it, however it comes. Raises what went wrong."""
        global job
        if job is not self:
            return
        take = self.take
        try:
            if take:
                take.stop() # first of all: nothing that fails from here on may leave it waiting
            if self.reader:
                self.reader.close()
                self.reader = None
            self.fields.clear()
            if take:
                self.settle()
                if self.new and take.resumes: # the bake is there now. What follows is extra
                    takes[take.folder.name], take.before = take, None
                    spared(retire)
                for i in range(len(take.quads)) if self.new and take.done > take.first else ():
                    spared(self.cut, i)
            else:
                for p in self.playbacks:
                    p.leave()
        finally:
            job = None
            spared(all_sprung)
            if take:
                spared(untie, take)
                if takes.get(take.folder.name) is not take:
                    take.drop()
                spared(prune)
            spared(restack)
            spared(enter_modes, self.modes)
            if take and self.new:
                spared(self.fresh)
            if self.asked:
                cloth_fields.serve() # the render that waits looks up
        if take and take.wrong == OTHER: # no frame's fault, and it says what stays
            raise RuntimeError(OTHER)
        if take and take.wrong:
            raise RuntimeError(f'Frame {take.done + 1}: {take.wrong}' + (f"{'' if take.wrong.endswith('.') else '.'} {STILL}." if self.kept else ''))


STILL = 'The bake from before is still there'


def bake(obj, here=False):
    """Bake a Cloth or Soft Body modifier and wait for it. `here`: go on from the current frame of an earlier bake."""
    this = Job(bpy.context, obj, here)
    try:
        this.look()
        this.take.wait()
    finally:
        this.finish()
    take = this.take
    return dict(ok=True, object=obj.name, objects=[o.name for o in this.objs], frames=take.done - take.first + 1, seconds=take.seconds, unsolved=take.unsolved, doubts=take.doubts(), crossed=take.crossed, still=take.still, stay=this.stay, device=take.device()[0], why=take.device()[1],
                loose=take.loose, finer_advised=advice(obj) if modifier(obj) else None)


# While the timeline plays

lives = [] # one for each cloth, or group of cloths, that is computed while the timeline plays
playing = saving = busy = twice = False


def rendering(graph=None):
    """Whether a picture is made of this frame, or a render runs beside the window. It is asked anew each time: Blender says when a render
    begins, but not when one ends that couldn't open its film."""
    return graph is not None and graph.mode == 'RENDER' or bpy.app.is_job_running('RENDER')


def alive(context, objs):
    """What a live computation belongs to."""
    return [(context.scene.session_uid, context.view_layer.name)] + [(*key(o, computed(o)), computed(o).point_cache.as_pointer()) for o in objs]


class Live:
    """Computes the next frame when Blender comes to it.

    The frames are kept until something is changed. Then it goes on from the frame where that was, and starts anew
    when it comes to the first one. While the timeline rests they are in the modifier's cache, not baked, so that nothing is locked."""

    waits = '' # why nothing moves, though nothing is wrong

    def __init__(self, context, objs):
        self.objs, self.keys = objs, alive(context, objs)
        self.playbacks = [Passing(context, o, i) for i, o in enumerate(objs)]
        self.take = self.reader = self.at = None # at: where something was changed
        self.begun = []
        self.rested, self.known, self.stale, self.wrong = None, None, False, ''

    def caches(self):
        """For each whether Blender calls it outdated, and how many frames are in it."""
        some = [(c.is_outdated, re.search(r'\d+', c.info)) for c in (p.cache for p in self.playbacks)] # in any language
        return [(old, int(n[0]) if n else 0) for old, n in some]

    def set(self):
        """What of our own is set, of which Blender's cache doesn't know."""
        return [[getattr(q, k, None) for q, some in ((o.physika_cloth, ('distance', 'count')), (o, ('physika_model', 'physika_young', 'physika_poisson', 'physika_density', 'physika_cell_size'))) for k in some] for o in self.objs]

    def changed(self):
        """Whether Blender thinks so, or has thrown frames away. More of them: it has computed the frame that it is at itself."""
        return self.take is not None and (self.were != self.set() or any(n < had or old and not before for (old, n), (before, had) in zip(self.caches(), self.rested or [(False, math.inf)] * len(self.objs))))

    def begin(self, context):
        ready()
        # What went wrong last time is tried again, from the last frame that is good.
        new = self.changed() or self.take is not None and (self.at is not None or self.take.wrong is not None)
        self.wrong = self.waits = ''
        self.were = self.set()
        if self.take: # before our copies come into the scene, which counts as a change for the modifier's cache
            for p in self.playbacks:
                p.show(self.take)
        self.reader = r = Read(context, self.objs, self.take and self.take.place, live=True)
        self.first, self.last = r.first, r.last
        if self.take:
            r.expected = self.take.meshes
            for p, (p.rest, p.begin) in zip(r.parts, self.begun):
                pass
            new |= self.met != (r.who, r.metres)
        self.met = r.who, r.metres
        if new:
            here = context.scene.frame_current
            self.stale, self.at = True, min(here, self.take.done)
            on = self.at > self.first == self.take.first and r.metres == self.take.metres
            if on:
                try:
                    r.goes_on(self.at, self.take.read[self.at - self.first])
                    self.scene_at(context, here)
                except OtherMesh:
                    on = False
            if not on: # nothing to go on from
                self.drop()
                self.unread() # it knows the shapes from before
                self.begin(context)
        elif self.take:
            r.on, r.number, r.solid, r.there = self.known

    def scene_at(self, context, frame):
        if context.scene.frame_current != frame:
            go_to(context.scene, frame)

    def frame(self, context, frame):
        if self.reader is None: # begin() has said why
            return
        if frame == self.first and (self.stale or self.wrong or self.take is None):
            if self.take:
                self.drop()
                self.unread()
                self.begin(context)
            self.stale, self.wrong = False, ''
        elif self.wrong or frame > self.last:
            return
        elif self.take is None:
            self.waits = f'Nothing is computed yet. Play from frame {self.first}'
            return
        elif frame != (done := self.take.done if self.at is None else self.at) + 1:
            self.waits = f'Frames after {done} were left out. Play on from there' if frame > done else ''
            return
        self.waits = ''
        got, old = self.reader.look(frame), None if self.at is None else self.take
        take = self.take
        if take is None or old:
            take = Take(self.reader, old, self.at)
            for q in old.read[:self.at - self.first + 1] if old else ():
                take.add(q)
            take.start()
        take.add(got)
        while take.done < frame and take.working:
            cloth_fields.serve(.0005)
        if old and take.done < frame: # what was there stays
            take.drop()
            raise Refused(f'Frame {frame}: {take.wrong}')
        self.take = take
        for p in self.playbacks:
            p.show(take)
        if old: # Blender no longer plays the old one's files
            self.at = take.before = None
            old.drop()
        if take.wrong:
            raise Refused(f'Frame {frame}: {take.wrong}')

    def end(self):
        """The timeline rests."""
        if self.reader:
            self.known = self.reader.on, self.reader.number, getattr(self.reader, 'solid', None), getattr(self.reader, 'there', None)
            if self.reader.parts and self.reader.parts[0].begin is not None:
                self.begun = [(p.rest, p.begin) for p in self.reader.parts]
            self.unread()
        if self.playbacks[0].shows is not None:
            for p in self.playbacks:
                p.settle(self.take)
            if self.take:
                untie(self.take)
            self.rested = self.caches()

    def drop(self):
        for p in self.playbacks:
            p.shows = None if p.shows is None else -1 # of the next take
        self.take.drop()
        self.take = self.at = None

    def leave(self):
        """It is over, whatever is left of the scene."""
        if self.take:
            self.take.drop()
        self.unread()

    def unread(self):
        if self.reader:
            self.reader.close()
            self.reader.fields.clear()
            self.reader = None


def _each(what):
    """Do this for every live cloth. One that fails says why in the panel and waits for the first frame."""
    global busy
    busy = True
    try:
        for this in list(lives):
            try:
                what(this)
            except ReferenceError: # the object is gone
                lives.remove(this)
                this.leave()
            except Exception as exc:
                this.wrong = ending(exc)
    finally:
        busy = False


def live(obj):
    return obj.physika_cloth.live and (mod := computed(obj)) and not (mod.point_cache.is_baked or mod.point_cache.use_external)


def _begin(context):
    wanted, seen = [], set()
    for obj in having('live', context.scene):
        if live(obj) and obj not in seen:
            group = sorted(together(context, obj, live=True), key=lambda o: o.session_uid)
            seen.update(group)
            for o in group:
                fitted(o)
                diagonals.change(o)
            wanted.append(group)
    keys = [alive(context, g) for g in wanted]
    for this in list(lives):
        if this.keys not in keys:
            lives.remove(this)
            this.leave()
    for group, k in zip(wanted, keys):
        if not any(this.keys == k for this in lives):
            lives.append(Live(context, group))
    _each(lambda this: this.begin(context))


def play(*_):
    global playing
    if job or playing or not bpy.data.filepath:
        return
    playing = True
    _begin(bpy.context)
    _each(lambda this: this.frame(bpy.context, bpy.context.scene.frame_current))


def rest(*_):
    global playing
    if playing:
        playing = False
        _each(Live.end)


def moved(scene, graph=None):
    """The timeline is at another frame."""
    context = bpy.context
    released(scene, graph)
    if busy or rendering(graph):
        return
    noted(scene)
    if job or scene != context.scene or not bpy.data.filepath:
        return
    if playing:
        _each(lambda this: this.frame(context, scene.frame_current))
    else: # a single step
        f = scene.frame_current
        for obj in having('live', scene):
            if live(obj):
                this = next((k for k in lives if obj in k.objs and k.take), None)
                if this and f == this.take.done + 1 or f == computed(obj).point_cache.frame_start and (this is None or this.changed()):
                    play()
                    rest()
                    break


def edited(scene, graph):
    """Something else than the frame has changed."""
    released(scene, graph)
    if not (job or busy or rendering(graph)) and (having('baked') or having('edges')): # to go through the updates goes through all objects
        for u in graph.updates:
            if isinstance(u.id, bpy.types.Object):
                sprung(u.id.original)
        restack_soon(u.id.original for u in graph.updates if isinstance(u.id, bpy.types.Object))
    if playing and not busy:
        now = {u.id.original for u in graph.updates}
        for this in lives:
            if this.reader and any(o in now or o.data in now for o in (*(k for o, _, by in this.reader.bodies for k in (o, *by)), *(o for p in this.reader.parts for o, *_ in p.fields.some))):
                this.stale = True


def render():
    """One begins, if it can."""
    if not job and threading.current_thread() is threading.main_thread(): # a script may have deleted a bake just now
        all_sprung()
        noted(bpy.context.scene) # its frames come in another thread


def pictured(scene):
    """A render is about to make the picture of this frame. It goes on when all frames are there that it looks at: with Motion Blur, or a pass
    of how fast things move, those behind this one, too."""
    if job and not busy and scene == job.playbacks[0].scene:
        r = scene.render
        after = max(math.ceil(r.motion_blur_shutter) if r.use_motion_blur else 0, any(k.use_pass_vector for k in scene.view_layers))
        job.await_(-(-(scene.frame_current + after) * r.frame_map_old // r.frame_map_new))


def comes(scene):
    """The timeline is about to show the frame that the scene is at now."""
    if busy or rendering():
        return
    if job:
        if scene == job.playbacks[0].scene and not job.reader:
            job.moves()
    elif not playing: # Blender's own Bake begins, maybe right after Delete Bake
        all_sprung()


def unplug():
    """No live cloth from here on, until the timeline plays again."""
    rest()
    for this in lives:
        this.leave()
    lives.clear()


def stop(*_):
    unplug()
    if job:
        job.modes = () # undo and another file bring their own
        try:
            job.finish()
        except Exception as exc: # nobody is left to hear it
            print('Physika:', ending(exc))


def forget(*_):
    """Another file: its objects may have the numbers of ours."""
    stop()
    for take in takes.values():
        take.drop()
    takes.clear()


def opened(*_):
    """A file that Blender has kept of a session, to recover it, may play frames that are gone with that session. 4.5 tells nobody that it
    ends, so that a bake may have been under way then."""
    maybe.update(MARKS)
    gone = {folder for obj in bpy.data.objects if not obj.library for of in played(obj) for c in of.point_cache.point_caches
            if c.use_external and (folder := Path(c.filepath).parent).name.startswith('physika-cloth-') and not folder.exists()}
    for folder in gone:
        untie(types.SimpleNamespace(folder=folder, first=bpy.context.scene.frame_start, last=bpy.context.scene.frame_end))
    for obj in bpy.data.objects:
        for of in played(obj) if not obj.library else ():
            c = of.point_cache
            if c.use_external and WAITS.search(c.filepath) and not waiting(c):
                blank(obj, c, ('', 0, False, c.frame_start, c.frame_end))
    for obj in having('baked'):
        if not obj.library:
            known_again(obj, obj.name)
    # A save made during the first step can predate the first usable
    # cache. Check the caches that survived loading, including all users
    # of linked meshes and copies with only a fake user.
    diagonals.restore(bpy.data.meshes)
    all_sprung()
    prune(0)


history = collections.OrderedDict() # waiting folder -> object, modifier and cache slot, in order of last use


def prune(steps=None):
    """Blender exposes no cache references for Undo states. Allow a full history for each slot,
    including those on deleted objects. Undo and Redo can make an old folder current again."""
    if not history:
        return
    if steps is None:
        steps = bpy.context.preferences.edit.undo_steps or math.inf
    held = {os.path.realpath(bpy.path.abspath(c.filepath)) for o in bpy.data.objects for of in played(o) for c in of.point_cache.point_caches if c.use_external}
    for path in held.intersection(history):
        history.move_to_end(path)
    retired = collections.Counter()
    for path in reversed(list(history)):
        if path in held:
            continue
        owner = history[path]
        retired[owner] += 1
        if retired[owner] > steps:
            shutil.rmtree(path, ignore_errors=True)
            del history[path]


PLAYS = {'CLOTH': Playback, 'SOFT_BODY': Playback} # who moves the frames of a modifier's cache. strands.py adds hair


def those_waiting():
    """Each cache that plays a folder of ours, chosen while it is its turn: what moves its frames, and the cache."""
    for obj in bpy.data.objects:
        for m in [m for m in obj.modifiers if m.type in PLAYS] if not obj.library else (): # a list, see played()
            owner = m.particle_system if m.type == 'PARTICLE_SYSTEM' else m
            indices = [i for i, c in enumerate(owner.point_cache.point_caches) if waiting(c)]
            if not indices:
                continue
            player = PLAYS[m.type](bpy.context, obj, uid=m.persistent_uid)
            seen = player.cache.point_caches.active_index
            try:
                for i in indices:
                    # Blender's list belongs to the active cache. Get it anew after each switch.
                    if player.cache.point_caches.active_index != i:
                        player.cache.point_caches.active_index = i
                    c = player.cache
                    if c.is_baked and waiting(c):
                        wishes(c)
                        yield player, c
            finally:
                if player.cache.point_caches.active_index != seen:
                    player.cache.point_caches.active_index = seen


def pack():
    """What waited for the file's name goes into the file. Whether there was any."""
    global busy
    was, busy, n = busy, True, 0
    try:
        for player, _ in those_waiting():
            player.pack()
            n += 1
    finally:
        busy = was
    return n > 0


def write_again(path):
    """The file has been saved for the first time, and Blender takes the frames only now. So it is saved once more, with them in it.
    A copy of a file that has no name yet gets them in a folder beside it."""
    global busy, twice
    prefs, back, busy, twice = bpy.context.preferences, [], True, True
    versions, dirty = prefs.filepaths.save_version, prefs.is_dirty
    try:
        with open(path, 'rb') as file:
            how = dict(filepath=path, compress=file.read(7) != b'BLENDER')
        prefs.filepaths.save_version = 0 # the one from before stays the backup
        if bpy.data.filepath:
            pack()
            bpy.ops.wm.save_mainfile(compress=how['compress'])
        else:
            beside = Path(path).with_name('blendcache_' + Path(path).stem)
            for _, c in those_waiting():
                old, span = c.filepath, (c.frame_start, c.frame_end)
                new = beside / Path(old).name
                shutil.copytree(old, new, dirs_exist_ok=True)
                back.append((c, old, span))
                c.filepath = str(new) + os.sep
                c.frame_start, c.frame_end = span
            bpy.ops.wm.save_as_mainfile(copy=True, relative_remap=True, **how)
    finally:
        for c, old, span in back:
            c.filepath = old
            c.frame_start, c.frame_end = span
        prefs.filepaths.save_version, prefs.is_dirty = versions, dirty
        busy = twice = False


def before_save(*_):
    """What is saved must not point at the files of this session."""
    global saving
    if twice:
        return
    saving = playing
    rest()
    diagonals.save_edits()
    if not job: # background scripts can delete a bake and save without a timer tick
        restack()
    if job:
        try:
            job.lend()
        except Refused: # an object is gone, the bake will say so
            pass
        # A file saved before the second frame has no bake. Give it
        # the original loops, even when opened without the add-on.
        restored = diagonals.restore(bpy.data.meshes)
        job.recut = set()
        for obj in job.objs:
            with contextlib.suppress(ReferenceError):
                if obj.data in restored:
                    job.recut.add(obj.data)
    for obj in having('baked'):
        if not obj.library:
            forget_old(obj) # nobody can go on from a bake that isn't there
            for of in played(obj):
                for c in of.point_cache.point_caches:
                    if known := note(c):
                        known.called = obj.name if c.is_baked or known.holder == holder(obj) else ''
    if bpy.data.filepath: # undo may have brought back one that waited
        pack()
    all_sprung()


def after_save(path='', *_, saved=True):
    global saving
    if twice:
        return
    if saved and path and any(True for _ in those_waiting()):
        try:
            write_again(path)
        except (RuntimeError, OSError) as exc:
            told(f"The file is saved, but not the bake: {exc} Save it again.")
    if job:
        for mesh in job.recut:
            diagonals.rotate(mesh)
        job.recut = ()
        if job.reader:
            job.reader.enter()
    if saving: # the timeline still plays
        saving = False
        play()
