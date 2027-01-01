# SPDX-License-Identifier: GPL-3.0-or-later
"""Sample evaluated Blender data into Physika intent 2."""
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import cache
from math import isfinite
import os
from pathlib import Path
import shutil

import bpy
import numpy as np
from bpy_extras.anim_utils import action_get_channelbag_for_slot

from .records import Writer, validate_targets
from .schema import Error


def root_slot(o):
    # Blender reserves a slot even for non-body collection entries.
    return not (o.parent and o.parent.rigid_body and o.parent.rigid_body.collision_shape == 'COMPOUND')


def mib(size):
    return (size + (1 << 20) - 1) >> 20


def bake_sizes(frames, slots, recorded):
    # Estimate dense P and orient columns. Deduplication and additional
    # published columns determine the take's actual size.
    motion = 28 * frames * recorded
    cache = frames * (22 + 28 * slots)
    # Only count dense buffers that coexist during native cache import.
    # Scene evaluation, solver and animation memory depend on content.
    return motion, cache, 28 * frames * (slots + recorded)


def check_disk(path, motion, cache):
    project = Path(bpy.data.filepath).parent if bpy.data.filepath else path.parent
    if project.stat().st_dev == path.parent.stat().st_dev:
        volumes = ((project, motion + cache),)
    else:
        volumes = ((project, cache), (path.parent, motion))
    for directory, need in volumes:
        free = shutil.disk_usage(directory).free
        if need > free:
            raise Error("bake", "disk",
                f"Insufficient disk space for bake on {directory}. Need about {mib(need)} MiB free, "
                f"have {free >> 20} MiB. Free disk space or use fewer frames or bodies.",
                "Free disk space or use fewer frames or bodies.", estimate={"bytes": need}
            )


def physical_memory():
    if os.name != "nt":
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")

    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total_physical", ctypes.c_uint64), ("remaining", ctypes.c_uint64 * 6)]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status.total_physical


def check_resources(path, frames, slots, recorded):
    motion, cache, need = bake_sizes(frames, slots, recorded)
    check_disk(path, motion, cache)
    check_memory(need)


def check_memory(need):
    physical = physical_memory()
    if physical > 0 and need > physical:
        raise Error("bake", "memory",
            f"Insufficient memory for Blender's bake cache. Poses and cache alone need about "
            f"{mib(need)} MiB, with {physical >> 20} MiB of RAM. Use fewer frames or bodies, or more memory.",
            "Use fewer frames or bodies, or more memory.", estimate={"bytes": need}
        )


def mat_rows(m):
    loc, rot, scale = m.decompose()
    return [*loc, rot.x, rot.y, rot.z, rot.w, *scale]


def fmt(xs):
    return " ".join(map(repr, map(float, xs)))


# Only these paths are known to write directly to the action owner. In
# particular, an arbitrary RNA path can traverse IDs (even from a Scene).
TRANSFORMS = {
    "location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale",
    "delta_location", "delta_rotation_euler", "delta_rotation_quaternion", "delta_scale",
}


def animation_owners():
    # Walk Main directly, including unused IDs and embedded animation owners.
    # Building the full reverse reference graph is unnecessary here.
    for prop in bpy.data.bl_rna.properties:
        # all_ids is the aggregate of the typed collections on newer Blender.
        if prop.type != 'COLLECTION' or prop.identifier == 'all_ids':
            continue
        if prop.identifier == "objects":
            yield from (o for o in bpy.data.objects if o.animation_data)
            continue
        for owner in getattr(bpy.data, prop.identifier):
            yield owner
            yield getattr(owner, "node_tree", None)
            if isinstance(owner, bpy.types.Scene):
                yield owner.collection


def strangers(handlers):
    """Handlers that can change the scene. Our own that watch the timeline for cloth do nothing without a live one."""
    from . import cloth_panel, liquid_playback, native_rebake, scene_updated
    ours = {native_rebake, scene_updated, liquid_playback.show_water, liquid_playback.edited,
            cloth_panel._edited, cloth_panel._comes}
    if not any(o.physika_cloth.live for o in bpy.data.objects):
        ours.add(cloth_panel._moved)
    return [fn for fn in handlers if fn not in ours]


def transform_animation():
    """Return local transform targets, or None if we need the full graph."""
    if strangers(bpy.app.handlers.frame_change_pre) or strangers(bpy.app.handlers.frame_change_post):
        return None
    targets = {}
    for block in animation_owners():
        ad = getattr(block, "animation_data", None)
        if not ad:
            continue
        if ad.drivers or ad.nla_tracks:
            return None
        if not ad.action:
            continue
        if (not isinstance(block, bpy.types.Object) or not ad.action_slot or
                len(ad.action.layers) != 1 or len(ad.action.layers[0].strips) != 1):
            return None
        bag = action_get_channelbag_for_slot(ad.action, ad.action_slot)
        if not bag or any(fc.data_path not in TRANSFORMS for fc in bag.fcurves):
            return None
        targets[block] = {fc.data_path for fc in bag.fcurves}
    return targets


def validate(sc, bodies, constraints, warnings, targets, rows):
    errors = Counter()
    w = sc.rigidbody_world
    cache = w.point_cache
    from . import _world_playback
    if not w.enabled or (cache.is_baked and not _world_playback(sc)) or cache.is_baking or cache.use_external or cache.use_disk_cache:
        errors["disabled, baked or externally cached rigid body world"] += 1
    if (not isfinite(w.time_scale) or w.time_scale < 0 or cache.frame_end < cache.frame_start
            or not isfinite(sc.render.fps_base) or sc.render.fps_base <= 0):
        errors["invalid time scale or cache range"] += 1
    if sc.render.frame_map_old != sc.render.frame_map_new:
        errors["scene time remapping"] += 1
    if w.use_split_impulse:
        warnings["split impulse ignored"].append(sc.name)
    dynamic, observed, rescaled, parented = [], [], [], []
    recorded = 0
    plain = True
    for o in bodies:
        rb = o.rigid_body
        active = rb.type == 'ACTIVE'
        kinematic = rb.kinematic
        if active:
            dynamic.append(o)
            if targets is not None and not kinematic:
                recorded += 1
        parent = o.parent
        if parent:
            parented.append(o)
        constraints_present = bool(o.constraints)
        modifiers = o.modifiers
        if constraints_present:
            plain = False
        # Watch scale only where the transform can change. Animated or
        # frozen bodies also need a pose even if that pose is constant.
        if (targets is None or constraints_present or (parent and varies(o, targets))
                or (o in targets and not {"scale", "delta_scale"}.isdisjoint(targets[o]))):
            rescaled.append(o)
            observed.append(o)
        elif kinematic or (active and not rb.enabled):
            observed.append(o)
        shape = rb.collision_shape
        primitive = shape in {'BOX', 'SPHERE', 'CAPSULE', 'CYLINDER'}
        if shape == 'MESH' and rb.use_deform:
            plain = False
        if shape == 'MESH' and rb.use_deform and active:
            raise ValueError(f"{o.name}: deforming active triangle mesh requires moving concave collisions")
        # Collision configures interactions with other simulations without changing vertices.
        modified = False
        if modifiers:
            for modifier in modifiers:
                if modifier.show_viewport:
                    plain = False
                    if modifier.type != 'COLLISION':
                        modified = True
                        break
        if not (shape == 'MESH' and rb.use_deform) and (primitive or rb.mesh_source != 'BASE') and (
                modified or getattr(o.data, "shape_keys", None)):
            warnings["collision geometry sampled only at the start frame"].append(o.name)
        if shape == 'CONE':
            warnings[shape + " as convex hull"].append(o.name)
    if not dynamic and not any(row["kind"] == "fire" for row in rows):
        errors["world without dynamic bodies"] += 1
    valid = []
    for o in constraints:
        c = o.rigid_body_constraint
        if c.type not in {'FIXED', 'POINT', 'HINGE', 'SLIDER', 'PISTON', 'GENERIC', 'GENERIC_SPRING', 'MOTOR'}:
            errors[c.type + " constraints"] += 1
        if c.object1 not in bodies or c.object2 not in bodies or c.object1 == c.object2:
            warnings["incomplete constraints ignored"].append(o.name)
        else:
            valid.append(o)
        if c.use_override_solver_iterations:
            warnings["solver overrides ignored"].append(o.name)

    def summary(counts):
        return ", ".join(f"{count} {issue}" for issue, count in counts.items())

    if errors:
        raise ValueError("Cannot bake: " + summary(errors))
    return dynamic, valid, recorded, observed, rescaled, parented, plain and not parented


def step_seconds(scene):
    """Bullet applies breaking impulses once per simulated substep."""
    world = scene.rigidbody_world
    steps = (world.substeps_per_frame if world else
             bpy.types.RigidBodyWorld.bl_rna.properties["substeps_per_frame"].default)
    # A paused clock has no impulse step. Use the unscaled authored rate.
    scale = (world.time_scale or 1.) if world else 1.
    return scene.render.fps_base * scale / (scene.render.fps * steps)


def joint_values(obj, dt):
    c = obj.rigid_body_constraint
    if c.type == 'FIXED':
        dt = obj.get("physika_bond_step", dt)
    force = c.breaking_threshold / dt if c.use_breaking else float("inf")
    motors = [(getattr(c, 'use_motor_' + axis), getattr(c, 'motor_' + axis + '_target_velocity'),
               getattr(c, 'motor_' + axis + '_max_impulse')) if c.type == 'MOTOR' else (0, 0, 0)
              for axis in ('lin', 'ang')]
    fields = []
    for axis in ('lin_x', 'lin_y', 'lin_z', 'ang_x', 'ang_y', 'ang_z'):
        lo, hi = 0, -1  # Blender's free-axis sentinel
        if c.type not in {'FIXED', 'POINT', 'MOTOR'} and getattr(c, 'use_limit_' + axis):
            lo = getattr(c, 'limit_' + axis + '_lower')
            hi = getattr(c, 'limit_' + axis + '_upper')
            # Bullet hinge and generic angles measure frame A relative to B.
            if axis.startswith('ang') and c.type != 'PISTON':
                lo, hi = -hi, -lo
        spring = axis.removeprefix('lin_')
        k = d = 0
        if c.type == 'GENERIC_SPRING' and getattr(c, 'use_spring_' + spring):
            k = getattr(c, 'spring_stiffness_' + spring)
            d = getattr(c, 'spring_damping_' + spring)
            if c.spring_type == 'SPRING1':
                d = min(d, 1.0)
        fields.append((lo, hi, k, d))
    return force, c.enabled, c.disable_collisions, *fields, *zip(*motors)


# Blender's Deform source stops at the first constructive modifier. Evaluate
# the prefix on a disposable object so the live stack and its drivers stay intact.
DEFORMERS = {
    'ARMATURE', 'CAST', 'COLLISION', 'MESH_CACHE', 'CORRECTIVE_SMOOTH', 'CURVE', 'DISPLACE', 'HOOK',
    'LAPLACIANDEFORM', 'LAPLACIANSMOOTH', 'LATTICE', 'MESH_DEFORM', 'SHRINKWRAP',
    'SIMPLE_DEFORM', 'SMOOTH', 'SURFACE_DEFORM', 'WARP', 'WAVE',
}


def deform_source(o, sample, graph, copies, *, update=False):
    if o.rigid_body.collision_shape not in {'MESH', 'CONVEX_HULL', 'CONE'} or (not update and o.rigid_body.mesh_source != 'DEFORM'):
        return o
    for index, mod in enumerate(o.evaluated_get(graph).modifiers):
        if mod.show_viewport and mod.type not in DEFORMERS:
            return before_modifier(o, index, sample, copies)
    return o


def own_cache(cache):
    """Take a copy's cache off the files of the original, which Blender would delete with those frames of the copy that are outdated."""
    if cache.use_external or cache.use_disk_cache:
        cache.use_external = True # where nothing is, nothing is read, renamed or deleted
        cache.filepath = os.path.join(bpy.app.tempdir, 'physika-none', '')
        cache.name = ''
        cache.use_disk_cache = cache.use_external = False


def copied(o, follows=False):
    """A copy of an object to read from. Blender puts that of a rigid body into every world that the body is in: two in one place, which throw each other apart. So it leaves them at once,
    and is in no collection then: nobody but Blender has put it anywhere yet.

    Blender moves only the body then. follows: the copy is where that is, or what looks at the place in the world, such as a modifier or a texture, reads elsewhere."""
    duplicate = o.copy()
    try:
        for group in duplicate.users_collection:
            group.objects.unlink(duplicate)
        if follows and o.rigid_body:
            duplicate.constraints.new('COPY_TRANSFORMS').target = o # its name stays: Blender would rewrite the paths of an action that the copy shares with the user's objects
    except BaseException:
        bpy.data.objects.remove(duplicate)
        raise
    return duplicate


def before_modifier(o, index, sample, copies):
    duplicate = copied(o, follows=not isinstance(sample, bpy.types.Scene)) # in a scene of ours for sampling no body moves
    copies.append(duplicate)
    for tail in list(duplicate.modifiers)[index:]:
        duplicate.modifiers.remove(tail)
    for m in duplicate.modifiers:
        if m.type in ('CLOTH', 'SOFT_BODY'):
            own_cache(m.point_cache)
        elif m.type == 'PARTICLE_SYSTEM':
            own_cache(m.particle_system.point_cache)
    sample.collection.objects.link(duplicate)
    return duplicate


def half_extents(evaluated):
    bounds = evaluated.bound_box
    x, y, z = bounds[0]
    a, b, c = bounds[6]
    return (a-x)/2, (b-y)/2, (c-z)/2


def round_scale(shape, half, scale):
    # Keep each local extent paired with its own axis through interpolation.
    # A flat axis never wins the maximum. Repeat a nonzero axis there so
    # the engine's round-primitive transform stays positive.
    radial = half if shape == 'SPHERE' else half[:2]
    radius = max(radial)
    if not radius:
        raise ValueError(f"{shape} has no radial extent")
    factors = [extent * abs(s) / radius for extent, s in zip(radial, scale)]
    reference = factors[radial.index(radius)] or max(factors)
    result = [value or reference for value in factors]
    if shape != 'SPHERE':
        result.append(abs(scale[2]))
    return result


class ScaleTrack:
    """Sample rigid resize rows relative to the initial collision geometry."""

    def __init__(self, item):
        self.shape = item.rigid_body.collision_shape
        self.start = self.previous = item.matrix_world.to_scale()
        if self.shape in {'BOX', 'SPHERE', 'CYLINDER', 'CAPSULE'}:
            self.half = half_extents(item)
            if self.shape == 'BOX' and self.half.count(0) == 1:
                # A flat mesh may grow thickness. Use one local unit
                # for that hull axis and start it at zero scale.
                self.start = self.previous = tuple(s if h else 0 for s, h in zip(self.start, self.half))
                self.half = tuple(h or 1 for h in self.half)
        self.collapsed = False

    def box_hull(self):
        # Keep all eight corners so a collapsed axis can expand again.
        from itertools import product
        half = [h * (abs(s) or 1) for h, s in zip(self.half, self.start)]
        corners = product(*[(-h, h) for h in half])
        return 'CONVEX_HULL', dict(data=tuple(v for corner in corners for v in corner))

    def sample(self, obj, frame, item):
        current = item.matrix_world.to_scale()
        # Blender sizes primitives from the evaluated bounds. Express that
        # size in the original shape's units, including changes to the mesh.
        if hasattr(self, "half"):
            current = tuple(s*h/h0 if h0 else s for s, h, h0 in
                            zip(current, half_extents(item), self.half))
        # Blender compare_size_v3v3(old_scale, new_scale, 0.001).
        if all(abs(abs(x / y) - 1) <= .001 if y else not x for x, y in zip(self.previous, current)):
            return
        if self.shape == 'COMPOUND':
            raise ValueError(f"{obj.name}: compound child offsets cannot be rescaled at frame {frame}")
        if self.shape == 'BOX':
            self.collapsed |= 0 in self.start or 0 in current
            size = [abs(x / (y or 1)) for x, y in zip(current, self.start)]
        elif self.shape in {'SPHERE', 'CYLINDER', 'CAPSULE'}:
            size = round_scale(self.shape, self.half, current)
            if 0 in size:
                raise ValueError(f"{obj.name}: zero body scale on {self.shape} at frame {frame}")
        else:
            size = list(map(abs, current))
        self.previous = current
        return size


def geometry(o, shape, xf, evaluated, name, bounds, body_type=None):
    if shape == 'COMPOUND':
        xf[7:] = [1, 1, 1]
        return shape, {}
    me = o.data if shape in {'MESH', 'CONVEX_HULL'} and o.rigid_body.mesh_source == 'BASE' else evaluated.data
    if not me:
        raise ValueError(f"{name}: no collision mesh")
    if shape in {'BOX', 'SPHERE', 'CAPSULE', 'CYLINDER'}:
        # Share evaluated primitive geometry only among plain mesh instances.
        # Modified objects can include other components in their bounds.
        key = None
        if evaluated.type == 'MESH' and not evaluated.modifiers:
            # Only empty boxes distinguish passive from active bodies.
            passive_empty = shape == 'BOX' and not me.vertices and o.rigid_body.type == 'PASSIVE'
            key = (me, shape, *xf[7:], passive_empty)
            cached = bounds.get(key)
            if cached is not None:
                xf[7:] = cached[0]
                return cached[1]
        result = primitive(o, shape, xf, evaluated, name, me)
        if key is not None:
            bounds[key] = xf[7:], result
        return result
    if shape == 'CONVEX_HULL' and not me.vertices:
        raise ValueError(f"{name}: convex hull has no vertices")
    return mesh_geometry(me, shape, xf, name, body_type or o.rigid_body.type)


def mesh_geometry(me, shape, xf, name, body_type):
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    # Fold reflection into the vertices before exporting positive scale.
    if min(xf[7:]) < 0:
        co.reshape(-1, 3)[:] *= np.sign(xf[7:])
        xf[7:] = [abs(v) for v in xf[7:]]
    if shape == 'MESH':
        indices = np.empty(len(me.loop_triangles) * 3, np.int32)
        if not indices.size:
            raise ValueError(f"{name}: empty triangle mesh")
        me.loop_triangles.foreach_get("vertices", indices)
        vertices = co.reshape(-1, 3)
        # GImpact gives equal weight to each indexed vertex, including
        # disconnected vertices that triangle soup alone cannot represent.
        params = dict(data=vertices[indices].ravel())
        if body_type == 'ACTIVE':
            params["mean_square"] = tuple(np.mean(np.square(vertices, dtype=np.float64), axis=0))
        return shape, params
    return shape, dict(data=co)


def primitive(o, shape, xf, evaluated, name, me):
    if shape == 'BOX' and not me.vertices and o.rigid_body.type == 'PASSIVE':
        return 'EMPTY', {}
    # Blender stores the minimum and maximum at opposite corners.
    x, y, z = half_extents(evaluated)
    if shape == 'BOX':
        x, y, z = x*abs(xf[7]), y*abs(xf[8]), z*abs(xf[9])
        xf[7:] = [1, 1, 1]
        if (x, y, z).count(0) == 1:
            half = np.array((x, y, z))
            corners = np.zeros((4, 3))
            corners[:, half > 0] = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            return 'CONVEX_HULL', dict(data=(corners * half).ravel())
        if min(x, y, z) <= 0:
            raise ValueError(f"{name}: box needs thickness")
        return shape, dict(data=(x, y, z))
    xf[7:] = round_scale(shape, (x, y, z), xf[7:])
    if shape == 'SPHERE':
        return shape, dict(data=(max(x, y, z),))
    return shape, dict(data=(max(x, y), z))


def compound_leaves(make_shape, graph, o, evaluated, children, sources, bounds):
    rb = o.rigid_body
    leaves = []
    # Bake inherited scale into leaves. Offsets are measured from
    # the parent's rigid frame, not its scaled object matrix.
    loc, rot, _ = evaluated.matrix_world.decompose()
    inverse = rot.to_matrix().to_4x4()
    inverse.translation = loc
    inverse.invert()
    pending = list(children.get(o, ()))
    while pending:
        leaf = pending.pop()
        if leaf in children:
            pending.extend(children[leaf])
            continue
        cr = leaf.rigid_body
        kind = cr.collision_shape
        if kind == 'CONE':
            kind = 'CONVEX_HULL'
        local = mat_rows(inverse @ leaf.evaluated_get(graph).matrix_world)
        source = sources.get(leaf, leaf)
        kind, payload = geometry(source, kind, local, source.evaluated_get(graph),
                                 leaf.name, bounds, rb.type)
        margin = cr.collision_margin if cr.use_margin else 0
        leaves.append(dict(shape=make_shape(kind, payload), P=local[:3],
                           orient=local[3:7], scale=local[7:], margin=margin))
    return leaves


def environment(scene):
    w = scene.rigidbody_world
    gravity = scene.gravity * (w.effector_weights.gravity * w.effector_weights.all) if scene.use_gravity else (0, 0, 0)
    return tuple(gravity), w.time_scale


def material(rb):
    friction = rb.friction
    if not isfinite(friction) or friction < 0:
        raise ValueError(f"{rb.id_data.name}: friction must be finite and nonnegative")
    return rb.mass, friction, rb.restitution, rb.linear_damping, rb.angular_damping


class Samples:
    """Random access for playback, storing only changes observed by Blender."""

    def __init__(self, count):
        self.count = count
        self.starts = []
        self.values = []
        self.last = None

    def add(self, index, matrix, mode=None, *, parent=None):
        # Matrix equality uses a tolerance. Compare components exactly.
        # Preserve inherited shear until follow tracks are expressed in
        # the parent frame. Independent poses serialize no scale.
        key = mode, tuple(map(tuple, matrix)) if mode is None or parent else tuple(mat_rows(matrix)[:7])
        if key != self.last:
            self.starts.append(index)
            self.values.append((matrix.copy(), mode))
            self.last = key

    def __len__(self):
        return self.count

    def sample(self, index):
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        return self.values[bisect_right(self.starts, index) - 1]

    def __getitem__(self, index):
        return self.sample(index)[0]


class Track(Samples):
    def __getitem__(self, index):
        matrix, mode = self.sample(index)
        return mat_rows(matrix)[:7] + [1, 1, 1] + [mode]


def pose_sample(track, i, ancestor):
    matrix, mode = track.sample(i)
    pose = mat_rows(matrix)
    relative = (0, 0, 0, 0, 0, 0, 1)
    if ancestor is not None:
        loc, rot, _ = ancestor[i].decompose()
        frame = rot.to_matrix().to_4x4()
        frame.translation = loc
        relative = mat_rows(frame.inverted() @ matrix)
    return pose[:3], pose[3:7], (1, 1, 1), mode, relative[:3], relative[3:7], (1, 1, 1)


def varies(obj, targets):
    # Ordinary object parenting propagates transforms up the whole chain.
    # Bone, vertex and curve parenting can also depend on evaluated geometry.
    while obj:
        if (obj in targets or obj.constraints or obj.modifiers or
                obj.parent and (obj.parent_type != 'OBJECT' or obj.parent.type == 'CURVE')):
            return True
        obj = obj.parent
    return False


def varying_field(source, graph, targets):
    obj, _, system, _ = source
    data = obj.data
    return (system or obj.evaluated_get(graph).field.type in {'TEXTURE', 'FLUID_FLOW'} or
            varies(obj, targets) or
            data and (obj.type != 'MESH' or data.animation_data or data.shape_keys))


def independent(obj):
    # A plain keyed mesh needs only its own action. Keep drivers and any
    # potential external transform dependencies in the original scene graph.
    ad = obj.animation_data
    return (obj.type == 'MESH' and not obj.parent and not obj.constraints and not obj.modifiers
            and not obj.data.shape_keys and not obj.data.animation_data and ad and ad.action
            and not ad.drivers and not ad.nla_tracks)


def action_bindings(ad):
    def clips(items):
        for strip in items:
            if strip.type == 'CLIP':
                yield strip
            elif strip.type == 'META':
                yield from clips(strip.strips)

    yield ad
    for track in ad.nla_tracks:
        yield from clips(track.strips)


def action_curves(action, slot):
    for layer in action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(slot)
            if bag:
                yield from bag.fcurves


def animated(owner, it):
    """Whether keyframes or a driver change a property of it whose path `it` says yes to."""
    ad = owner.animation_data
    return bool(ad) and (any(it(d.data_path) for d in ad.drivers) or any(
        it(k.data_path) for a in action_bindings(ad) if a.action and a.action_slot for k in action_curves(a.action, a.action_slot)))


def redirect_animation(ad, destination, remember):
    if not ad:
        return
    for fc in ad.drivers:
        path = destination(fc)
        if path != fc.data_path:
            fc.data_path = path

    for binding in action_bindings(ad):
        action, slot = binding.action, binding.action_slot
        if not action or not slot:
            continue
        paths = {fc.data_path: destination(fc) for fc in action_curves(action, slot)}
        if any(src != dst for src, dst in paths.items()):
            duplicate = action.copy()
            remember(action, duplicate)
            new_slot = duplicate.slots[slot.identifier]
            for fc in action_curves(duplicate, new_slot):
                fc.data_path = paths[fc.data_path]
            binding.action = duplicate
            binding.action_slot = new_slot


def sampling_scene(scene, layer, actions, modifier_paths=None):
    # Scene.objects walks the original collection even on an evaluated
    # scene. Route writes through the view layer's evaluated object bases.
    # Drivers belong to the scene copy, but actions (including NLA) are shared.
    sample = scene.copy()
    sample.rigidbody_world.enabled = False
    ad = sample.animation_data

    def destination(fc):
        path = fc.data_path
        if path.startswith(("render.fps", "render.frame_map")):
            raise ValueError("Cannot bake: animated frame rate or remapping")
        for i, char in enumerate(path):
            if char not in '.[':
                continue
            try:
                target = sample.path_resolve(path[:i])
            except ValueError:
                continue  # Punctuation inside a quoted ID name.
            if isinstance(target, bpy.types.Object):
                if target not in added and sample.view_layers[layer].objects.get(target.name) != target:
                    raise ValueError(f"{target.name}: animation target missing or ambiguous in view layer")
                if modifier_paths is not None and path[i:].startswith(".modifiers["):
                    modifier_paths[target].add((path[i+1:], fc.array_index))
                name = bpy.utils.escape_identifier(target.name)
                return f'view_layers["{bpy.utils.escape_identifier(layer)}"].objects["{name}"]{path[i:]}'
        return path

    try:
        # Resolve animation targets only once world-only members have
        # evaluated bases. The links belong to the temporary master collection.
        world = sample.rigidbody_world
        added = set()
        if world:
            # Scene animation paths address objects by name. Preserve Blender’s
            # name lookup semantics without scanning the scene for each member.
            names = {o.name for o in sample.objects}
            for collection, attribute in ((world.collection, "rigid_body"),
                                          (world.constraints, "rigid_body_constraint")):
                if collection:
                    for o in collection.all_objects:
                        if getattr(o, attribute) and o.name not in names:
                            sample.collection.objects.link(o)
                            names.add(o.name)
                            added.add(o)
        redirect_animation(ad, destination, lambda old, new: actions.append(new))
        return sample
    except Exception:
        remove_sample(sample, actions)
        raise


def remove_sample(sample, actions):
    bpy.data.scenes.remove(sample)
    for action in actions:
        bpy.data.actions.remove(action)


def nearest_ancestors(nodes, eligible):
    """Resolve each parent path once, including chains of Animated bodies."""
    nearest = {}
    for node in nodes:
        path = []
        while node and node not in nearest:
            path.append(node)
            if node in eligible:
                break
            node = node.parent
        ancestor = nearest.get(node, node)
        for item in path:
            nearest[item] = ancestor
    return nearest


def emitters(ids, active, bonds):
    result = {ids[obj] for obj in active if "physika_impact" in obj}
    for joint in bonds:
        c = joint.rigid_body_constraint
        if c.object1 in active or c.object2 in active:
            result.update((ids[c.object1], ids[c.object2]))
    return result


def world_members(collection):
    # RNA bulk reads use recursive collection order, including non-bodies.
    # Resolve locks before name sorting changes that order.
    objects = collection.all_objects
    count = len(objects)
    axes = np.empty(count * 3, dtype=np.bool_)
    masks = np.zeros(count, dtype=np.uint8)
    if count:
        for prop, weights in (("lock_location", (1, 2, 4)), ("lock_rotation", (8, 16, 32))):
            objects.foreach_get(prop, axes)
            masks |= axes.reshape(count, 3) @ np.asarray(weights, dtype=np.uint8)
    members, locks, compound = [], {}, set()
    roots = []
    for o, mask in zip(objects, masks):
        if root_slot(o):
            roots.append(o)
        else:
            compound.add(o)
        if o.rigid_body:
            members.append(o)
            if mask:
                locks[o] = mask
    members.sort(key=lambda o: o.name)
    return members, locks, roots, compound


def at_rest(scene, first, targets, members, constraints):
    # Creating and deleting a sampling scene invalidates the live rigid-body
    # graph. Rebuilding its relations can dwarf the entire simulation. Borrow
    # the evaluated graph only for a read-only sample of the authored pose.
    if scene != bpy.context.scene or scene.frame_current_final != first or targets != {}:
        return False
    # Flushing pending edits can run callbacks that change the authored
    # pose. Only our own read-only edit observers are safe to run here.
    handlers = bpy.app.handlers
    if handlers.depsgraph_update_pre or strangers(handlers.depsgraph_update_post):
        return False
    for o in constraints:
        if (o.parent or o.constraints or any(m.show_viewport for m in o.modifiers) or
                (o.rigid_body and o.rigid_body.collision_shape == 'MESH' and o.rigid_body.use_deform)):
            return False
    missing = set(members)
    missing.update(constraints)
    for o in scene.objects:
        if o.field or o.particle_systems:
            return False
        missing.discard(o)
    # World-only objects must be linked into a temporary scene.
    return not missing


def export(sc, path, warn, rows=()):
    host_fields, children_by_parent = defaultdict(dict), defaultdict(list)
    w = sc.rigidbody_world
    if not w or not w.collection:
        validate_targets(sc, {}, rows, set())
        raise ValueError("Add a rigid body world with active bodies first. For an existing Fluid domain, "
                         "make it active and run bpy.ops.physika.bake_gas() for gas or liquid. "
                         "For a Cloth modifier use bpy.ops.physika.bake_cloth().")
    from . import cache as playback
    members, locks, roots, compound = world_members(w.collection)
    roots = playback.authored(sc, roots)
    slots = len(roots)
    constraints = sorted((o for o in w.constraints.all_objects if o.rigid_body_constraint),
                         key=lambda o: o.name) if w.constraints else []
    targets = transform_animation()
    full = targets is None
    warnings = defaultdict(list)
    children, bodies = {}, []
    for o in members:
        if o not in compound:
            bodies.append(o)
        else:
            children.setdefault(o.parent, []).append(o)
            if o.animation_data or o.constraints:
                warnings["compound children fixed relative to parent at start"].append(o.name)
    ids = {o: i for i, o in enumerate(bodies)}
    candidates, constraints, recorded, observed, rescaled, parented, plain = validate(
        sc, ids, constraints, warnings, targets, rows)
    # Reject impossible targets before reserving memory or evaluating geometry.
    # In a fully sampled scene a Fixed bond can switch on later in the range.
    bonds = set()
    if rows:
        possible = {o for o in constraints if o.rigid_body_constraint.type == 'FIXED' and
                    (full or (o.rigid_body_constraint.enabled and o.rigid_body_constraint.use_breaking))}
        active = {o for o in candidates if full or not o.rigid_body.kinematic}
        validate_targets(sc, ids, rows, emitters(ids, active, possible))
    f0, f1 = w.point_cache.frame_start, sc.get(playback.ORIGINAL_END, w.point_cache.frame_end)
    count = f1 - f0 + 1
    # Even passive bodies feed the simulation. A parent that receives
    # rigid-body sync closes a cycle, including through ordinary empties.
    synced = set(candidates)
    # Playback helpers break dependency cycles. Sample the original parent
    # rather than the helper's already simulated motion during a retry.
    originals = {entry["helper"]: entry["parent"] for entry in sc.get(playback.PARENTS, {}).values()}
    def parent_of(o):
        return originals.get(o.parent, o.parent)
    nearest = nearest_ancestors(map(parent_of, parented), synced)
    anchors = set()
    shared = {o for scene in bpy.data.scenes if scene != sc for o in scene.objects}
    for o in parented:
        ancestor = nearest.get(parent_of(o))
        if not ancestor:
            continue
        if o.parent_type != 'OBJECT' or not o.is_editable or o.override_library or o in shared:
            raise ValueError(f"{o.name}: playback needs editable, single-scene object parenting")
        children_by_parent[parent_of(o)].append(o)
        # Each higher candidate is itself a body, so its own parent
        # lookup covers the next candidate if this one stays Animated.
        anchors.update((parent_of(o), ancestor))
    # Always-Animated bodies consume cache slots but no solver output.
    check_resources(path, count, slots, recorded)
    tracks = {o: Track(count) for o in observed}
    parent_samples = {o: Samples(count) for o in anchors}
    view_layer = bpy.context.view_layer.name
    copies = []
    writer = Writer(sc, roots, bodies, constraints, rows, f0, f1)
    if sc.unit_settings.scale_length != 1:
        warn("Rigid simulation treats one Blender unit as one metre")
    isolated = None
    proxies = {}
    actions = []
    modifier_paths = defaultdict(set)
    sample = None
    try:
        if not w.point_cache.is_baked and plain and not children and at_rest(sc, f0, targets, bodies, constraints):
            graph = bpy.context.evaluated_depsgraph_get()
        else:
            sample = sampling_scene(sc, view_layer, actions, modifier_paths)
            for child in parented:
                if child.parent in originals:
                    proxy = proxies[child] = copied(child)
                    copies.append(proxy)
                    playback.reparent(proxy, parent_of(child))
                    sample.collection.objects.link(proxy)
            sample.frame_set(f0)
            graph = sample.view_layers[view_layer].depsgraph
        for o in constraints:
            if not o.evaluated_get(graph).is_evaluated:
                raise ValueError(f"{o.name}: missing from the active view layer's dependency graph")
        sources = {o: deform_source(o, sample, graph, copies) for o in members} if sample else {}
        deform = {o: (sources[o] if o.rigid_body.mesh_source == 'DEFORM' else
                      deform_source(o, sample, graph, copies, update=True)) for o in bodies
                  if o.rigid_body.collision_shape == 'MESH' and o.rigid_body.use_deform} if sample else {}
        # Object actions copy with the prefix, but a Scene-owned curve
        # writes only to the evaluated original. Follow that value without
        # duplicating its action or evaluating it on the live scene.
        mirrors = []
        for o, paths in modifier_paths.items():
            source = deform.get(o, sources.get(o))
            if source is None or source == o:
                continue
            for prop, index in paths:
                try:
                    value = source.path_resolve(prop)
                except ValueError:
                    continue  # The modifier is beyond the Deform prefix.
                array = hasattr(value, "__len__") and not isinstance(value, str)
                # driver_add reuses an existing curve, including its mute
                # state and modifiers. Mirror the evaluated value exactly once.
                ad = source.animation_data
                if ad and (prior := ad.drivers.find(prop, index=index)):
                    ad.drivers.remove(prior)
                curve = source.driver_add(prop, index) if array else source.driver_add(prop)
                driver = curve.driver
                driver.type = 'SCRIPTED'
                mirrors.append((o, prop, index if array else None, driver))

        def evaluate_prefixes():
            # A Scene action may run before the target object is evaluated.
            # Refresh its time-dependent writes after the object exists,
            # without firing a second set of frame-change handlers.
            sample.update_tag(refresh={'TIME'})
            graph.update()
            # Scene writes and object drivers have no dependency edge.
            # Capture the completed evaluation before running the prefix.
            for obj, prop, index, driver in mirrors:
                value = obj.evaluated_get(graph).path_resolve(prop)
                if index is not None:
                    value = value[index]
                if isinstance(value, str):
                    owner, _, attr = prop.rpartition('.')
                    rna = obj.path_resolve(owner).bl_rna.properties[attr]
                    value = rna.enum_items[value].value
                driver.expression = repr(float(value))
                driver.id_data.update_tag(refresh={'OBJECT', 'DATA'})
            graph.update()

        from .fields import EMPTY_FIELD, effectors, field_sample, particles
        field_sources = list(effectors(sc.objects, sample, copies, full)) if sample else []
        if copies:
            sample.frame_set(f0)
            if mirrors:
                evaluate_prefixes()
        gravity, speed = environment(graph.scene_eval)
        initial = graph.scene_eval.rigidbody_world
        stepping = initial.substeps_per_frame, initial.solver_iterations
        writer.world(f0, gravity, speed, stepping)
        joint_changes = []
        previous = {}
        scales = {o: ScaleTrack(o.evaluated_get(graph)) for o in rescaled}
        moving_tracks = {o: rows for o, rows in tracks.items() if full or varies(o, targets)}
        moving_parents = {o: rows for o, rows in parent_samples.items() if full or varies(o, targets)}
        all_fields = list(enumerate(field_sources))
        fields = [(i, source) for i, source in all_fields
                  if full or varying_field(source, graph, targets) or (f0 < 0 and source[0].field.noise > 0)]
        sampled = set(moving_tracks).union(moving_parents, scales, deform)
        sampling = f1 > f0 and (full or sampled or fields)
        # Static fields first apply at the first destination frame. In mixed
        # scenes sample them alongside the moving fields there, in index order.
        first_fields = f0 + 1 if fields else f0
        states = {}
        for f in range(f0, (f1 if sampling else f0) + 1):
            if f != f0:
                # Particle effectors use the preceding state, like fluid grids.
                states = {(o, system): particles(o.evaluated_get(graph).particle_systems[system])
                          for _, (o, _, system, slot) in fields if system and slot == 1}
                if (f == f0 + 1 and not full and not fields and not deform and not bpy.data.libraries
                        and all(map(independent, sampled))):
                    isolated = bpy.data.scenes.new("Physika animation")
                    for obj in sampled:
                        proxy = copied(obj)
                        copies.append(proxy)
                        proxies[obj] = proxy
                        isolated.collection.objects.link(proxy)
                (isolated or sample).frame_set(f)
                if mirrors:
                    evaluate_prefixes()
                if isolated:
                    graph = isolated.view_layers[0].depsgraph
            frame_fields = all_fields if f == first_fields else fields if f > first_fields else ()
            if f1 > f0 and frame_fields:
                weights = graph.scene_eval.rigidbody_world.effector_weights
                destination = max(f, f0 + 1)
                for index, source in frame_fields:
                    value = field_sample(graph, source, writer, weights, host_fields, (destination, index), states)
                    key = ('field', index)
                    if previous.get(key, EMPTY_FIELD) != value:
                        writer.sample(destination, "field", index, *value)
                        previous[key] = value
            if full:
                current = graph.scene_eval.rigidbody_world
                values = current.substeps_per_frame, current.solver_iterations
                g, scale = environment(graph.scene_eval)
                if (g, scale, values) != (gravity, speed, stepping):
                    writer.world(f, g, scale, values)
                    gravity, speed, stepping = g, scale, values
                for o in bodies:
                    value = material(o.evaluated_get(graph).rigid_body)
                    if f != f0 and previous[o] != value:
                        writer.sample(f, "material", writer.piece(o), *value)
                    previous[o] = value
                dt = step_seconds(graph.scene_eval)
                for i, o in enumerate(constraints):
                    evaluated = o.evaluated_get(graph)
                    c = evaluated.rigid_body_constraint
                    if rows and c.type == 'FIXED' and c.enabled and c.use_breaking:
                        bonds.add(o)
                    value = joint_values(evaluated, dt)
                    if f != f0 and previous[i] != value:
                        joint_changes.append((f, o, value))
                    previous[i] = value
            for node, matrices in (parent_samples if f == f0 else moving_parents).items():
                matrices.add(f - f0, proxies.get(node, node).evaluated_get(graph).matrix_world)
            for o, source in deform.items():
                if f == f0:
                    initial_mesh = (o.data if o.rigid_body.mesh_source == 'BASE' else
                                    sources[o].evaluated_get(graph).data)
                    indices = np.empty(len(initial_mesh.loop_triangles) * 3, np.int32)
                    initial_mesh.loop_triangles.foreach_get("vertices", indices)
                    coords = np.empty(len(initial_mesh.vertices) * 3, np.float32)
                    initial_mesh.vertices.foreach_get("co", coords)
                    scale = o.evaluated_get(graph).matrix_world.decompose()[2]
                    previous['mesh', o] = indices, coords, [-1 if v < 0 else 1 for v in scale]
                    continue
                indices, coords, sign = previous['mesh', o]
                mesh = source.evaluated_get(graph).data
                # RB_shape_trimesh_update keeps the previous BVH on count mismatch.
                if len(mesh.vertices) * 3 != coords.size:
                    continue
                current = np.empty_like(coords)
                mesh.vertices.foreach_get("co", current)
                if not np.array_equal(coords, current):
                    triangles = (current.reshape(-1, 3) * sign)[indices]
                    key = writer.shape("MESH", dict(data=triangles.ravel()))
                    writer.sample(f, "deform", writer.piece(o), np.frombuffer(bytes.fromhex(key), "<u4"))
                    previous['mesh', o] = indices, current, sign
            if f != f0:
                for o, scale in scales.items():
                    size = scale.sample(o, f, proxies.get(o, o).evaluated_get(graph))
                    if size is not None:
                        writer.sample(f, "resize", writer.piece(o), size)
            for o, track in (tracks if f == f0 else moving_tracks).items():
                evaluated = proxies.get(o, o).evaluated_get(graph)
                rb = evaluated.rigid_body
                matrix = evaluated.matrix_world
                mode = 1 if rb.kinematic else 2 if rb.type == 'PASSIVE' or not rb.enabled else 0
                # Dynamic and frozen intervals use the solver pose. Recapture
                # starts from that pose, never from unused animation keys.
                if f != f0 and mode != 1:
                    if track.values[-1][1] == mode:
                        continue
                    matrix = track.values[-1][0]
                track.add(f - f0, matrix, mode, parent=o.parent)
        if sampling:
            if isolated:
                bpy.data.scenes.remove(isolated)
                for obj in sampled:
                    del proxies[obj]
                isolated = None
            sample.frame_set(f0)
            if mirrors:
                evaluate_prefixes()
            graph = sample.view_layers[view_layer].depsgraph
        # Decide simulation membership before choosing any follow parent.
        # Even a previously unknown mode switch now has a complete history.
        modes = {o: {mode for _, mode in track.values} for o, track in tracks.items()}
        dynamic = [o for o in candidates if modes.get(o) != {1}]
        if not dynamic and not any(row["kind"] == "fire" for row in rows):
            raise ValueError("Cannot bake: world without dynamic bodies in the cache range")
        if len(dynamic) != recorded:
            check_resources(path, count, slots, len(dynamic))
        switching = {o for o in dynamic if o in modes and modes[o] != {0}}
        tracks = {o: rows for o, rows in tracks.items() if o in switching or 1 in modes[o]}
        del moving_tracks, modes
        for o in dynamic:
            if not o.is_editable or o.override_library:
                raise ValueError(f"{o.name}: read-only or library-overridden active body")
            if o in shared:
                raise ValueError(f"{o.name}: active body shared with another scene")
        active = set(dynamic)
        if rows and full:
            # Who can emit is known better now. A liquid's source was asked about before our own copy of the scene held it, too.
            validate_targets(sc, ids, [r for r in rows if r["kind"] != "liquid"], emitters(ids, active, bonds))
        nearest = nearest_ancestors(children_by_parent, active)
        parents = {parent: (group, parent_samples[parent], nearest[parent], parent_samples.get(nearest[parent]))
                   for parent, group in children_by_parent.items()}

        @cache
        def collision_mask(collections):
            return sum(1 << i for i, enabled in enumerate(collections) if enabled)

        # The convex collision proxy loses the cap triangulation, including
        # holes. Preserve the cut mesh for surface emission in the standard
        # prototype asset (points, indices, UVs, normals and material slots).
        dusty = any(row["kind"] == "smoke" and row.get("amount", 1) for row in rows)
        bounds = {}
        for o in bodies:
            evaluated = proxies.get(o, o).evaluated_get(graph)
            if not evaluated.is_evaluated:
                raise ValueError(f"{o.name}: missing from the active view layer's dependency graph")
            rb = evaluated.rigid_body
            shape = rb.collision_shape
            if shape == 'CONE':
                shape = 'CONVEX_HULL'
            xf = mat_rows(evaluated.matrix_world)
            if min(xf[7:]) < 0 and o in active:
                warnings["negative scales lost in playback. Apply scale"].append(o.name)
            if 0 in xf[7:] and shape not in {'CONVEX_HULL', 'MESH', 'BOX'}:
                raise ValueError(f"{o.name}: zero body scale on {shape}")
            if shape in {'SPHERE', 'CAPSULE', 'CYLINDER'} and not np.allclose(xf[7:], xf[7], atol=0):
                warnings["non-uniform round shapes approximated"].append(o.name)
            collapsed = o in scales and scales[o].collapsed
            if collapsed:
                shape, data = scales[o].box_hull()
                xf[7:] = [1 if s else 0 for s in scales[o].start]
            else:
                source = sources.get(o, o)
                mesh_object = source.evaluated_get(graph) if source != o else evaluated
                shape, data = geometry(source, shape, xf, mesh_object, o.name, bounds)
            mask = collision_mask(rb.collision_collections[:])
            mode = 2 if o in switching else int(o in tracks)
            leaves = (compound_leaves(writer.shape, graph, o, evaluated, children, sources, bounds)
                      if shape == 'COMPOUND' else [])
            ancestor = nearest.get(parent_of(o)) if o in tracks else None
            dynamic_sample = o in active and (not mode or any(m == 0 for _, m in tracks[o].values))
            mesh = None
            if (dusty and shape == 'CONVEX_HULL' and rb.mesh_source == 'BASE' and
                    o.get("physika_fracture_material") and not collapsed):
                base = source.data
                triangles = np.empty(len(base.loop_triangles) * 3, "<u4")
                base.loop_triangles.foreach_get("vertices", triangles)
                count = len(triangles) // 3
                mesh = writer.asset(np.asarray([len(base.vertices), count], "<u4").tobytes()
                                    + np.asarray(data["data"], "<f4").tobytes()
                                    + triangles.tobytes() + bytes(64 * count))
            writer.body(o, ids[o], rb, mode, dynamic_sample, xf, writer.shape(shape, data, leaves),
                        mask, locks.get(o, 0) if o in active else 0, material(rb), ancestor, mesh)
            if o in tracks:
                writer.poses[writer.piece(o)] = (tracks[o], parent_samples.get(ancestor))
        skipped = set()
        dt = step_seconds(graph.scene_eval)
        for i, e in enumerate(constraints):
            evaluated = e.evaluated_get(graph)
            c = evaluated.rigid_body_constraint
            a, b = e.rigid_body_constraint.object1, e.rigid_body_constraint.object2
            if a not in active and b not in active:
                warnings["constraints without a dynamic endpoint ignored"].append(e.name)
                skipped.add(e)
                continue
            # A joint specifies a rigid frame. The empty's display scale,
            # including reflection, is not a collision shape dimension.
            anchor = mat_rows(evaluated.matrix_world)
            anchor[7:] = [1, 1, 1]
            writer.joint(e, i - len(skipped), c.type, a, b, anchor, joint_values(evaluated, dt), e.get("physika_bond_area", 0.))
        for frame, obj, settings in joint_changes:
            if obj not in skipped:
                writer.sample(frame, "joint", writer.link(obj), *settings)
        for issue, names in warnings.items():
            warn(f"{len(names)} {issue}: {', '.join(names[:8])}")
        writer.write(path, pose_sample)
    finally:
        if isolated:
            bpy.data.scenes.remove(isolated)
        for duplicate in copies:
            bpy.data.objects.remove(duplicate, do_unlink=True)
        if sample is not None:
            remove_sample(sample, actions)
    animated = {o: rows for o, rows in tracks.items()
                if o.rigid_body.type == 'ACTIVE' and o not in switching}
    return dynamic, f0, f1, animated, [o.name for o in bodies], host_fields, parents
