# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake an emitter to an external native point cache."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from uuid import uuid4

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .dynamics import frame_position
from .export import copied
from .field_data import PERMUTATION
from .fields import active_weight, field_parameters, field_weight
from .schema import Error


def collision_index(obj):
    if not obj.collision or not obj.collision.use:
        return None
    return next((i for i, m in enumerate(obj.modifiers)
                 if m.type == 'COLLISION' and m.show_viewport), None)


def refuse(owner, path, fix):
    raise Error("particles", "unsupported", f"{owner.name}: unsupported {path}", fix, path=path)


def column(rows, name, width=3, batch=None):
    # foreach_get always copies the whole collection. Continuous emitters
    # usually need only one row at each distinct birth time.
    if batch is None or batch.stop - batch.start == len(rows):
        data = np.empty((len(rows), width), dtype="<f4")
        rows.foreach_get(name, data.ravel())
    else:
        data = np.asarray([getattr(rows[i], name) for i in range(batch.start, batch.stop)],
                          dtype="<f4").reshape(-1, width)
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite particle {name}. Check emitter geometry.")
    return data


def paint_size(obj, ps, settings, record=None):
    """Encode per-corner weights in a named UV channel for Blender's cached size sampler."""
    mesh = obj.data
    group = obj.vertex_groups[ps.vertex_group_size].index
    weights = np.zeros(len(mesh.vertices), dtype=np.float32)
    for vertex in mesh.vertices:
        for item in vertex.groups:
            if item.group == group:
                weights[vertex.index] = item.weight
                break
    indices = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", indices)
    uv = np.full((len(mesh.loops), 2), .5, dtype=np.float32)
    uv[:, 0] = weights[indices] if ps.invert_vertex_group_size else 1-weights[indices]
    layer = mesh.uv_layers.new(name="Physika Particle Size", do_init=False)
    if not layer:
        refuse(obj, "uv_layers", "Free one UV channel for size playback.")
    layer.data.foreach_set("uv", uv.ravel())
    if record is not None:
        record["size_uv"] = layer.name
        record["size_index"] = mesh.uv_layers.find(layer.name)
        record["size_digest"] = hashlib.sha256(uv).hexdigest()
    texture = bpy.data.textures.new("Physika Particle Size", 'BLEND')
    texture["physika_size"] = True
    slot = settings.texture_slots.add()
    slot.texture = texture
    slot.texture_coords = 'UV'
    slot.uv_layer = layer.name
    slot.default_value = 0
    slot.use_map_time = False
    slot.use_map_size = True
    slot.size_factor = 1
    return texture


def isolate_launch(settings, channel):
    # Isolate the directions Blender normalizes independently after
    # applying the world transform. Preserve maps and seeded jitter.
    settings.normal_factor = int(channel == 'normal')
    settings.tangent_factor = int(channel == 'tangent')
    settings.factor_random = int(channel == 'random')
    settings.object_align_factor = (int(channel == 'weight'), 0, 0)
    if channel != 'weight':
        clear_velocity_maps(settings)


def clear_velocity_maps(settings):
    for slot in settings.texture_slots:
        if slot and slot.use_map_velocity:
            slot.use_map_velocity = False


def births(context, obj, index, matrix=None, channel=None):
    # Ask Blender's emitter for one instantaneous burst. This preserves the
    # host's jitter pattern, vertex weights, distribution, sizes and seed.
    scene = bpy.data.scenes.new("Physika births")
    anchor = bpy.data.objects.new("Birth space", None)
    clone = copied(obj)
    settings = obj.particle_systems[index].settings.copy()
    mesh = texture = None
    try:
        # The temporary Newton emitter never evaluates steering. Clear
        # copied brain links before Blender builds the isolated depsgraph.
        if settings.physics_type == 'BOIDS':
            for state in settings.boids.states:
                for rule in state.rules:
                    if getattr(rule, "object", None):
                        rule.object = None
        scene.collection.objects.link(clone)
        clone.animation_data_clear()
        # Object channels decompose a world matrix and lose shear. Keep the
        # evaluated affine map in the full matrix slot of an identity parent.
        scene.collection.objects.link(anchor)
        clone.parent = anchor
        clone.parent_type = 'OBJECT'
        clone.constraints.clear()
        clone.delta_location = (0, 0, 0)
        clone.delta_rotation_euler = (0, 0, 0)
        clone.delta_rotation_quaternion = (1, 0, 0, 0)
        clone.delta_scale = (1, 1, 1)
        clone.matrix_basis.identity()
        clone.matrix_parent_inverse = obj.matrix_world if matrix is None else matrix
        ps = clone.particle_systems[index]
        ps.settings = settings
        if ps.vertex_group_size:
            mesh = obj.data.copy()
            clone.data = mesh
            texture = paint_size(clone, ps, settings)
        if channel:
            isolate_launch(settings, channel)
        settings.physics_type = 'NEWTON'
        settings.frame_start = settings.frame_end = 1
        settings.display_percentage = 100
        settings.object_factor = 0
        settings.render_type = 'NONE'
        settings.child_type = 'NONE'
        for modifier in clone.modifiers:
            if modifier.type == 'PARTICLE_SYSTEM':
                modifier.show_viewport = modifier.particle_system == ps
        with context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            scene.frame_set(1)
            evaluated = clone.evaluated_get(context.evaluated_depsgraph_get())
            rows = evaluated.particle_systems[index].particles
            if not len(rows):
                refuse(obj, "emission", "Check the density group and emitter topology.")
            return (column(rows, "location"), column(rows, "velocity"),
                    column(rows, "size", 1), column(rows, "lifetime", 1).ravel())
    finally:
        bpy.data.objects.remove(clone, do_unlink=True)
        bpy.data.objects.remove(anchor, do_unlink=True)
        bpy.data.particles.remove(settings)
        bpy.data.scenes.remove(scene)
        if mesh and not mesh.users:
            bpy.data.meshes.remove(mesh)
        if texture and not texture.users:
            bpy.data.textures.remove(texture)


def set_time(scene, time):
    # Particle keys and cache files are in final scene time. frame_set
    # accepts timeline coordinates and applies the mapping itself.
    render = scene.render
    timeline = float(time)*render.frame_map_new/render.frame_map_old
    # Blender multiplies two binary32 values. When the nearest timeline
    # value maps just below the key, take the first value on its right.
    scale = np.float32(render.frame_map_old/render.frame_map_new)
    timeline = np.float32(timeline)
    if timeline*scale < np.float32(time):
        timeline = np.nextafter(timeline, np.float32(np.inf))
    timeline = float(timeline)
    frame = math.floor(timeline)
    scene.frame_set(frame, subframe=timeline-frame)


def world(context, obj, time):
    set_time(context.scene, time)
    matrix = obj.evaluated_get(context.evaluated_depsgraph_get()).matrix_world.copy()
    if not np.isfinite(matrix).all():
        refuse(obj, "matrix_world", "Check the emitter transform and its drivers.")
    return matrix


def place(context, obj, index, local, velocity, birth, sample_times=None, motion=None):
    """Sample once per distinct native cache time. Keep the distribution in mesh space."""
    a = obj.particle_systems[index].settings
    points = np.empty_like(local)
    steps = 1 + a.subframes
    birds = a.physics_type == 'BOIDS'
    if birds or a.object_factor:
        # Unborn rows retain the last transform seen at the preceding
        # step boundary. Each outer frame starts with its integer matrix.
        # Within it, a birth updates that matrix for later steps.
        # Compare against the actual binary32 boundaries. For e.g. thirds
        # multiplying the birth by steps can put equality one tick early.
        frames = np.floor(birth)
        ticks = frames.astype(np.int64)*steps
        if steps > 1:
            fractions = np.cumsum(np.full(steps-1, 1/steps, dtype="<f4"))
            edges = np.r_[0, np.flatnonzero(np.diff(frames))+1, len(frames)]
            for lo, hi in zip(edges, edges[1:]):
                boundaries = (frames[lo]+np.float32(1)+fractions)-np.float32(1)
                ticks[lo:hi] += np.searchsorted(boundaries, birth[lo:hi], side='right')
            if motion is not None:
                # The mesh is evaluated once per outer frame. Only the
                # first substep crosses a change in local deformation.
                later = ticks % steps != 0
                motion[0, later] = motion[1, later]
        starts = np.r_[0, np.flatnonzero(np.diff(ticks))+1]
        outer = (ticks[starts]+steps-1)//steps
        preceding = birth[starts-1]
        samples = np.where((starts > 0) & (preceding >= outer-1), preceding, outer)
        previous = np.repeat(samples, np.diff(np.r_[starts, len(birth)]))
    if birds:
        birth = previous
    else:
        def direction(name):
            if sample_times is not None:
                result = np.empty_like(velocity)
                sample_births(context, obj, index, sample_times, None, result, None, channel=name)
                return result
            return births(context, obj, index, Matrix.Identity(4), name)[1]

        normal = direction('normal') if a.normal_factor or a.tangent_factor else None
        tangent = direction('tangent') if a.tangent_factor else None
        random = direction('random') if a.factor_random else None
        align = np.asarray(a.object_align_factor, dtype="<f4")
        # Probe with a unit X launch to recover the signed texture factor
        # without folding it into any of the normalized directions.
        weight = direction('weight')[:, :1] if sample_times is None and any(
            slot and slot.use_map_velocity for slot in a.texture_slots) else None

    def unit(rows):
        length = np.linalg.norm(rows, axis=1, keepdims=True)
        return np.divide(rows, length, out=np.zeros_like(rows), where=length > 0)

    velocity.fill(0)
    previous_frame = None
    edges = np.r_[0, np.flatnonzero(np.diff(birth))+1, len(local)]
    for start, stop in zip(edges, edges[1:]):
        batch = slice(start, stop)
        time = float(birth[start])
        if not birds and a.object_factor and previous[start] != previous_frame:
            previous_frame = previous[start]
            prior_matrix = np.asarray(world(context, obj, previous_frame), dtype="<f4")
        matrix = world(context, obj, time)
        transform = np.asarray(matrix, dtype="<f4")
        points[batch] = local[batch] @ transform[:3, :3].T + transform[:3, 3]
        if birds:
            continue
        axes = transform[:3, :3].T
        if normal is not None:
            n = unit(normal[batch] @ axes)
            velocity[batch] += n*a.normal_factor
        if tangent is not None:
            t = tangent[batch] @ axes
            velocity[batch] += unit(t - n*(n*t).sum(axis=1, keepdims=True))*a.tangent_factor
        if random is not None:
            velocity[batch] += unit(random[batch] @ axes)*a.factor_random
        if align.any():
            velocity[batch] += align @ unit(axes)
        if a.object_factor:
            start_mesh, end_mesh = motion if motion is not None else (local, local)
            before = start_mesh[batch] @ prior_matrix[:3, :3].T + prior_matrix[:3, 3]
            after = end_mesh[batch] @ axes + transform[:3, 3]
            velocity[batch] += (after-before)*(a.object_factor*steps/a.timestep)
        if weight is not None:
            velocity[batch] *= weight[batch]
    return points


def sample_births(context, obj, index, times, p, v, life, *, local=False, motion=None, channel=None, map_times=None):
    """Read the mesh at the particle modifier, with its live dependency graph.

    A None system evaluates the distribution and launch channels without
    integrating them. Inherited velocity needs both outer meshes spanning
    Blender's simulation step, independently of birth placement.
    """
    clone = copied(obj, follows=True)
    settings = obj.particle_systems[index].settings.copy()
    exists = np.ones(len(times), dtype=bool)
    try:
        settings.physics_type = 'NO'
        settings.object_factor = 0
        if channel:
            isolate_launch(settings, channel)
        else:
            clear_velocity_maps(settings)
        settings.display_percentage = 100
        settings.render_type = 'NONE'
        settings.child_type = 'NONE'
        context.scene.collection.objects.link(clone)
        ps = clone.particle_systems[index]
        ps.settings = settings
        for mod in clone.modifiers:
            if mod.type == 'PARTICLE_SYSTEM':
                mod.show_viewport = mod.particle_system == ps

        def sample(frame):
            set_time(context.scene, frame)
            evaluated = clone.evaluated_get(context.evaluated_depsgraph_get())
            if channel == 'weight':
                # A planar emitter can have a collapsed axis. Choose the
                # strongest axis at this refresh, before reading the probe.
                axes = evaluated.matrix_world.to_3x3().col
                probe = max(range(3), key=lambda i: axes[i].length_squared)
                direction = axes[probe].normalized()
                if not direction.length_squared:
                    refuse(obj, "matrix_world", "Keep a nonzero launch axis for velocity textures.")
                if not settings.object_align_factor[probe]:
                    settings.object_align_factor = tuple(int(i == probe) for i in range(3))
                    evaluated = clone.evaluated_get(context.evaluated_depsgraph_get())
            rows = evaluated.particle_systems[index].particles
            if len(rows) != len(times):
                refuse(obj, "emission", "Keep a fixed particle distribution throughout the bake.")
            if channel == 'weight':
                return rows, np.asarray(direction, dtype="<f4")
            try:
                inverse = np.asarray(evaluated.matrix_world.inverted(), dtype="<f4") if local or channel else None
            except ValueError:
                refuse(obj, "matrix_world", "Keep the animated emitter scale nonzero.")
            return rows, inverse

        if any(slot and slot.use_map_density for slot in settings.texture_slots):
            # Initialize the distribution before evaluating the surviving
            # rows at their own birth times.
            sample(1)

        def batches(clock):
            edges = np.r_[0, np.flatnonzero(np.diff(clock))+1, len(clock)]
            for lo, hi in zip(edges, edges[1:]):
                yield clock[lo], slice(lo, hi)

        def read_life(rows, batch):
            life[batch] = column(rows, "lifetime", 1, batch).ravel()
            exists[batch] = [rows[i].is_exist for i in range(batch.start, batch.stop)]

        if motion is not None or map_times is not None:
            # Blender refreshes animated texture influences and inherited
            # motion on the outer simulation step, even for fractional births.
            outer = map_times if map_times is not None else np.floor(times) + 1
            for frame, batch in batches(outer):
                if motion is not None:
                    rows, inverse = sample(frame-1)
                    xyz = column(rows, "location", batch=batch)
                    motion[0, batch] = xyz @ inverse[:3, :3].T + inverse[:3, 3]
                rows, inverse = sample(frame)
                if motion is not None:
                    xyz = column(rows, "location", batch=batch)
                    motion[1, batch] = xyz @ inverse[:3, :3].T + inverse[:3, 3]
                if map_times is not None:
                    read_life(rows, batch)

        for frame, batch in batches(times):
            rows, transform = sample(frame)
            if channel:
                velocity = column(rows, "velocity", batch=batch)
                if channel == 'weight':
                    v[batch, 0] = velocity @ transform
                else:
                    v[batch] = velocity @ transform[:3, :3].T
                continue
            launch = column(rows, "location", batch=batch)
            p[batch] = launch @ transform[:3, :3].T + transform[:3, 3] if local else launch
            if not local:
                v[batch] = column(rows, "velocity", batch=batch)
            if map_times is None:
                read_life(rows, batch)
        return exists
    finally:
        bpy.data.objects.remove(clone, do_unlink=True)
        bpy.data.particles.remove(settings)


def key_schedule(obj, ps, index):
    a = ps.settings
    if a.physics_type != 'KEYED':
        return [], 1
    targets = list(ps.targets)
    if ps.use_keyed_timing or a.keyed_loops == 1:
        return targets, 1
    if any((t.object or obj) != obj or t.system != index+1 for t in targets):
        refuse(obj, "keyed_loops", "Use one loop for external targets.")
    # Blender repeats the target list, then evenly spaces all keys. For
    # self targets every interval has the same endpoints, including the
    # interval between successive copies of the list.
    return targets[:2], max(1, len(targets)*a.keyed_loops-1)


def key_sources(file, obj, ps, targets):
    a = ps.settings
    file.write(struct.pack("<I", len(targets)))
    if not targets:
        if a.physics_type == 'KEYED':
            refuse(obj, "targets", "Set at least two keyed targets.")
        return
    if len(targets) < 2 or a.lifetime_random or a.frame_start != a.frame_end:
        refuse(obj, "targets", "Use a single burst, fixed lifetime and at least two targets.")
    sources = []
    previous = -1
    for i, target in enumerate(targets):
        other = target.object or obj
        j = target.system - 1
        if j < 0 or j >= len(other.particle_systems):
            refuse(other, "target.system", "Select an existing particle system.")
        system = other.particle_systems[j]
        self_key = system == ps
        t = target.time / a.lifetime if ps.use_keyed_timing else i / (len(targets)-1)
        hold = target.duration / a.lifetime if ps.use_keyed_timing else 0
        if t <= previous or (i == 0 and t != 0) or (i == len(targets)-1 and t != 1):
            refuse(obj, "target.time", "Cover the lifetime with increasing, non-overlapping keys.")
        previous = t + hold
        if not self_key and system.settings.physics_type != 'NO' and not system.point_cache.is_baked:
            refuse(other, "target.point_cache", "Bake moving target systems first.")
        file.write(struct.pack("<ff", t, hold))
        sources.append((other, j, target))
    return sources


def write_targets(file, context, ps, sources, frame):
    # A held key follows the target. For attached targets the RNA velocity
    # is a launch direction, not the derivative of the displayed position.
    # Measure that derivative for the external cache's subframe interpolation.
    scene = context.scene
    a = ps.settings
    held = {}
    if ps.use_keyed_timing:
        elapsed = frame-a.frame_start
        for other, j, key in sources:
            system = other.particle_systems[j]
            if (key.duration and key.time <= elapsed <= key.time+key.duration
                    and (system == ps or system.settings.physics_type == 'NO')):
                samples = []
                for offset in (-.125, .125):
                    time = frame+offset
                    set_time(scene, time)
                    evaluated = other.evaluated_get(context.evaluated_depsgraph_get())
                    samples.append(column(evaluated.particle_systems[j].particles, "location"))
                if samples[1].shape != samples[0].shape:
                    refuse(other, "target.system", "Keep the target count fixed throughout a hold.")
                held[key] = (samples[1]-samples[0])*(4/a.timestep)
    set_time(scene, frame)
    graph = context.evaluated_depsgraph_get()
    for other, j, key in sources:
        rows = other.evaluated_get(graph).particle_systems[j].particles
        if not len(rows) or key in held and len(held[key]) != len(rows):
            refuse(other, "target.system", "Use a populated target system with a stable particle count.")
        file.write(struct.pack("<I", len(rows)))
        file.write(column(rows, "location"))
        file.write(held[key] if key in held else column(rows, "velocity"))


def mesh_sample(obj, graph):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    try:
        points = column(mesh.vertices, "co")
        matrix = np.asarray(evaluated.matrix_world, dtype="<f4")
        triangles = np.empty((len(mesh.loop_triangles), 3), dtype="<i4")
        mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
        return points @ matrix[:3, :3].T + matrix[:3, 3], triangles
    finally:
        evaluated.to_mesh_clear()


def collider_sample(context, obj, stop):
    # Object.copy drops baked caches and can register a second rigid body.
    # Restore this stack before sampling anything that may depend on it.
    hidden = [m for m in list(obj.modifiers)[stop+1:] if m.show_viewport]
    try:
        for m in hidden:
            m.show_viewport = False
        graph = context.evaluated_depsgraph_get()
        if any(m.show_viewport for m in list(obj.evaluated_get(graph).modifiers)[stop+1:]):
            refuse(obj, "collision", "Disable animated modifiers below Collision before baking.")
        return mesh_sample(obj, graph)
    finally:
        for m in hidden:
            m.show_viewport = True
        if hidden:
            context.evaluated_depsgraph_get()


def field_record(graph, obj, weights, system=None, slot=None, *, priority=False):
    f = getattr(system.settings, slot) if system else obj.field
    weight = active_weight(graph, obj, f, weights, system.name if system else None)
    if priority:
        weight = field_weight(weights, 'BOID')
    if weight == 0 or (weight < 0 and not priority):
        return None
    if f.use_absorption:
        refuse(obj, "field absorption", "Disable Absorption on the force field before baking.")
    if f.shape not in {'POINT', 'LINE', 'PLANE'} or f.type in {'GUIDE', 'TEXTURE', 'FLUID_FLOW'}:
        refuse(obj, "field", "Use a point, line or plane analytic effector.")
    # Particle velocities and fields are already per second. The shared
    # evaluator converts frame units using this scale for rigid receivers.
    side, global_coords, values, payload = field_parameters(graph, obj, f, weight)
    shape = f.shape
    if system:
        rows = system.particles
        if not rows:
            return None
        # A single spring pairs by original index, even across dead rows.
        paired = f.type == 'HARMONIC' and not f.use_multiple_springs
        amount = system.settings.effector_amount
        stride = math.ceil(len(rows)/amount) if amount and not paired else 1
        points = np.zeros((math.ceil(len(rows)/stride), 9), dtype="<f4")
        for j, i in enumerate(range(0, len(rows), stride)):
            row = rows[i]
            if row.alive_state == 'ALIVE' and row.is_exist:
                points[j, :3] = row.location
                points[j, 3:6] = row.rotation @ Vector((1, 0, 0))
                points[j, 6:] = (row.size, 1, paired)
        if not points[:, 7].any():
            return None
        points[0, 8] = paired
        shape = 'PARTICLE_' + shape
        payload += struct.pack("<I", len(points)) + points.tobytes()
    data = ("NONE" if priority else f.type, shape, f.falloff_type, side, int(f.use_gravity_falloff),
            int(global_coords), f.seed, 1, *values[1:6], f.noise, *values[6:])
    return (" ".join(map(str, data)) + "\n").encode() + payload


def scramble(value):
    for _ in range(2):
        state = ((value + PERMUTATION[value % 256]) << 16) | 0x330e
        value = ((state*0x5deece66d + 11) >> 17) & 0x7fffffff
    return value + PERMUTATION[value % 256]


def rule_choices(seed):
    """Map the system's 1024 cyclic random indices to integer rule draws."""
    state = (scramble(5831) << 16) | 0x330e
    draws = np.empty(3072, dtype=np.uint32)
    for i in range(len(draws)):
        state = (state*0x5deece66d + 11) % (1 << 48)
        draws[i] = state >> 17
    values, offsets, strides = draws.reshape(-1, 3).T
    k = seed % 1024
    indices = (offsets[k] + np.arange(1024)*strides[k]) % 1024
    return (values[indices].astype(np.float32) * np.float32(1000/2**31)).astype("<u4")


def cache_times(obj, settings, life):
    # BPHYSICS stores absolute birth and death as binary32. Round once,
    # checking both endpoints against the requested integration clock.
    birth = np.linspace(settings.frame_start, settings.frame_end, len(life), endpoint=False)
    death = birth + life
    times = np.column_stack((birth, death, life)).astype("<f4")
    steps = settings.subframes + 1
    first, last = times[:, 0], times[:, 1]
    if (not np.isfinite(times).all() or np.any(first >= last)
            or np.any(np.abs(first-birth)*steps > .5) or np.any(np.abs(last-death)*steps > .5)
            or np.any(np.abs(last.astype(float)-first-life)*steps > .5)
            or np.any(np.ceil(first) != np.ceil(birth)) or np.any(np.ceil(last) != np.ceil(death))):
        refuse(obj, "cache timing", "Move emission earlier, increase lifetime or reduce subframes to fit native cache precision.")
    return times


def rules_for(obj, settings):
    if settings.physics_type != 'BOIDS':
        return []
    b = settings.boids
    if len(b.states) != 1 or not b.use_flight or b.use_land or b.use_climb or b.air_speed_min:
        refuse(obj, "boids", "Use one airborne state with zero minimum speed.")
    rules = []
    kinds = ['SEPARATE', 'FLOCK', 'GOAL', 'AVOID', 'AVOID_COLLISION', 'AVERAGE_SPEED', 'FOLLOW_LEADER']
    for rule in b.states[0].rules:
        if not rule.use_in_air:
            if b.states[0].ruleset_type == 'RANDOM':
                rules.append((7, None))  # Disabled slots still take a draw.
            continue
        if rule.type not in kinds or (rule.type in {'GOAL', 'AVOID', 'FOLLOW_LEADER'} and not rule.object):
            refuse(obj, rule.name, "Use an explicit goal, predator or leader, flock, separation, average speed or avoidance.")
        if rule.type == 'FOLLOW_LEADER' and (rule.use_line or rule.queue_count):
            refuse(obj, rule.name, "Use a free flock without a leader queue.")
        rules.append((kinds.index(rule.type), rule))
    return rules


def compact_grid(settings):
    return settings.distribution == 'GRID' and settings.emit_from != 'VERT'


def capture(context, obj, index, file, staging=None):
    scene = context.scene
    ps = obj.particle_systems[index]
    a = ps.settings
    modes = ['NO', 'NEWTON', 'BOIDS', 'KEYED']
    if a.type != 'EMITTER' or a.physics_type not in modes:
        refuse(obj, "physics_type", "Select an emitter with Newtonian, None, Boids or Keyed physics.")
    if scene.unit_settings.scale_length != 1 or a.frame_start < 1 or a.timestep <= 0:
        refuse(obj, "clock or units", "Use metre units, a positive timestep and emission from frame 1 or later.")
    targets, loops = key_schedule(obj, ps, index)
    if ps.vertex_group_size and (a.emit_from not in {'FACE', 'VOLUME'} or len(obj.data.uv_layers) >= 8
                                 or all(a.texture_slots)):
        refuse(obj, "vertex_group_size", "Use face or volume emission with a free UV and texture slot.")
    if compact_grid(a):
        coordinates = {s.texture_coords for s in a.texture_slots if s and s.use_map_size}
        if {'ORCO', 'UV'} <= coordinates:
            refuse(obj, "size map", "Use one coordinate system for Grid size textures.")
    deforming = bool(getattr(obj.data, "shape_keys", None))
    for m in obj.modifiers:
        if m.type == 'PARTICLE_SYSTEM' and m.particle_system == ps:
            break
        if m.type != 'PARTICLE_SYSTEM' and m.show_viewport:
            deforming = True
    resample = deforming
    for slot in a.texture_slots:
        if slot and (slot.use_map_velocity or slot.use_map_life or slot.use_map_density):
            texture = slot.texture
            image = getattr(texture, "image", None)
            if (slot.use_map_density or slot.texture_coords not in {'ORCO', 'UV'} or texture and
                    (texture.animation_data or texture.use_nodes or image and image.source in {'MOVIE', 'SEQUENCE'})):
                resample = True
        velocity_map = slot and slot.use_map_velocity and a.physics_type == 'NEWTON'
        if slot and (slot.use_map_size or velocity_map):
            texture = slot.texture
            image = getattr(texture, "image", None)
            if velocity_map and slot.texture_coords == 'UV' and (
                    a.emit_from == 'VERT' or a.distribution == 'GRID' or not obj.data.uv_layers):
                refuse(obj, "velocity map", "Use generated coordinates or a UV-mapped face emitter.")
            if slot.use_map_size and (ps.vertex_group_size or slot.texture_coords not in {'ORCO', 'UV'} or not texture
                    or texture.animation_data or texture.use_nodes
                    or image and image.source in {'MOVIE', 'SEQUENCE'}):
                refuse(obj, "size map" if slot.use_map_size else "velocity map",
                       "Use static UV or generated textures and only one size source.")
        if slot and any(getattr(slot, "use_map_"+name) for name in ("time", "gravity", "damp", "field")):
            refuse(obj, "texture_slots", "Use static emission textures without time or force channels.")
    if a.animation_data or a.use_die_on_collision or a.use_rotations or a.use_adaptive_subframes:
        refuse(obj, "particle settings", "Use fixed settings and subframes without spin or collision death.")
    if a.force_field_1.type != 'NONE' or a.force_field_2.type != 'NONE':
        refuse(obj, "force_field", "Use separate analytic effector objects.")
    if a.use_modifier_stack and any(m.type not in {'PARTICLE_SYSTEM', 'DISPLACE', 'WAVE', 'HOOK', 'ARMATURE'}
                                    for m in obj.modifiers):
        refuse(obj, "use_modifier_stack", "Apply the emitter mesh stack before baking.")
    if ps.has_multiple_caches or ps.point_cache.is_baked or ps.point_cache.use_external or ps.point_cache.use_disk_cache:
        refuse(obj, "point_cache", "Select a system without an existing disk or baked cache.")
    rules = rules_for(obj, a)
    set_time(scene, 1)
    animated = False
    source = obj
    while source:
        if source.animation_data or source.constraints or source.rigid_body or source.parent_type != 'OBJECT':
            animated = True
            break
        source = source.parent
    local = a.physics_type == 'NO' or animated and a.physics_type != 'KEYED'
    p, v, size, life = births(context, obj, index, Matrix.Identity(4) if local else None)
    n = len(p)
    times = cache_times(obj, a, life)
    birth = times[:, 0]
    weights = a.effector_weights
    b = a.boids
    dt = a.timestep
    frames = math.ceil(scene.frame_end*scene.render.frame_map_old/scene.render.frame_map_new)
    objects = list(context.view_layer.objects)
    colliders = {o: collision_index(o) for o in objects if o != obj
                 and any(m.type == 'COLLISION' for m in o.modifiers)
                 and (not a.collision_collection or o.name in a.collision_collection.all_objects)}
    fields = [o for o in objects if o != obj and o.field and (o.field.type != 'NONE' or o.animation_data)]
    sources_by_object = [(o, other.name, slot) for o in objects for other in o.particle_systems
                         if other != ps and other.settings for slot in ('force_field_1', 'force_field_2')
                         if getattr(other.settings, slot).type != 'NONE' or other.settings.animation_data]
    modifier = next(m for m in obj.modifiers if m.type == 'PARTICLE_SYSTEM' and m.particle_system == ps)
    visible = modifier.show_viewport
    if a.physics_type not in {'KEYED', 'NO'}:
        modifier.show_viewport = False
    try:
        if resample and a.physics_type in {'NEWTON', 'BOIDS'}:
            # Attached rows on a deforming mesh must be read at the actual
            # mapped birth. Texture-only refreshes follow Blender's next step.
            sample_times = birth if deforming else np.floor(birth) + 1
            motion = None
            if deforming and a.object_factor and a.physics_type == 'NEWTON':
                motion = np.empty((2, *p.shape), dtype=p.dtype)
            local = animated or bool(a.object_factor)
            map_times = None
            if deforming and any(slot and (slot.use_map_life or slot.use_map_density) for slot in a.texture_slots):
                map_times = np.floor(birth) + 1
            keep = sample_births(context, obj, index, sample_times, p, v, life,
                                 local=local, motion=motion, map_times=map_times)
            if local:
                p = place(context, obj, index, p, v, birth, sample_times, motion)
            if a.physics_type == 'NEWTON' and any(slot and slot.use_map_velocity for slot in a.texture_slots):
                weight = np.empty((n, 1), dtype=v.dtype)
                sample_births(context, obj, index, np.floor(birth) + 1, None, weight, None, channel='weight')
                v *= weight
            times = cache_times(obj, a, life)[keep]
            p, v, size = p[keep], v[keep], size[keep]
            n, birth = len(p), times[:, 0]
            if not n:
                refuse(obj, "density", "Increase the density map to emit at least one particle.")
        elif animated and a.physics_type in {'NEWTON', 'BOIDS'}:
            p = place(context, obj, index, p, v, birth)
        if a.physics_type == 'BOIDS':
            v.fill(0)
        if staging and compact_grid(a) and any(
                slot and slot.use_map_size and slot.texture_coords == "ORCO" for slot in a.texture_slots):
            # Blender reevaluates size textures with the playback distribution.
            # Keep the occupied Grid samples taken from the original coordinates.
            size.tofile(staging/"sizes.bin")
        if staging and a.physics_type in {'NEWTON', 'BOIDS'}:
            fractional = np.flatnonzero(birth != np.floor(birth))
            if len(fractional):
                rows = np.empty(len(fractional), dtype=LAUNCH)
                rows["time"], rows["index"] = birth[fractional], fractional
                rows["position"], rows["velocity"] = p[fractional], v[fractional]
                rows.tofile(staging/"launch.bin")
        # Attached playback needs random access to the two position
        # channels around a subframe. Request native, uncompressed rows.
        compress = bpy.app.version >= (5, 2, 0) and a.physics_type != 'NO'
        file.write(struct.pack("<9I8f", 0x50303439 + int(compress),
                               n, frames, 1+a.subframes, ps.seed,
                               modes.index(a.physics_type), a.use_size_deflect or a.physics_type == "BOIDS", a.use_multiply_size_mass,
                               loops, dt, a.mass, a.drag_factor, a.damping, a.brownian_factor,
                               b.air_speed_max if b else 0, b.air_acc_max*b.air_speed_max if b else 0,
                               max(1e-5, b.air_personal_space) if b else 0))
        for data in (p, v, size, times):
            file.write(np.ascontiguousarray(data, dtype="<f4"))
        file.write(struct.pack("<I", 0))
        sources = key_sources(file, obj, ps, targets)
        if a.physics_type == 'BOIDS':
            state = b.states[0]
            evaluation = ['FUZZY', 'RANDOM', 'AVERAGE'].index(state.ruleset_type)
            file.write(struct.pack("<I5f", evaluation, state.rule_fuzzy, math.pi*b.air_ave_max,
                                   b.bank, b.pitch, b.land_smooth))
            # The normal is the initial heading, except on horizontal faces,
            # where Blender uses the radial direction in emitter space.
            set_time(scene, 1)
            normals = births(context, obj, index, channel='normal')[1]
            if resample:
                normals = normals[keep]
            radial = p-np.asarray(obj.matrix_world.translation)
            headings = np.where(abs(normals[:, 2:]) == 1, radial, normals)
            lengths = np.linalg.norm(headings, axis=1, keepdims=True)
            headings[lengths[:, 0] == 0] = (1, 0, 0)
            headings /= np.where(lengths > 0, lengths, 1)
            flight = np.zeros((n, 13), dtype="<f4")
            flight[:, 4:7] = headings
            for row, direction in zip(flight, headings):
                row[:4] = Vector(direction).to_track_quat('X', 'Z')
            file.write(flight)
            if evaluation == 1:
                choices = rule_choices(ps.seed)
                source = np.flatnonzero(keep) if resample else np.arange(n)
                file.write(choices)
                file.write(choices[(source+ps.seed) % len(choices)])
        previous = {}
        last_goal = {}
        point_fields = []
        for frame in range(1, frames+1):
            if a.physics_type == 'NO':
                set_time(scene, frame)
                rows = obj.evaluated_get(context.evaluated_depsgraph_get()).particle_systems[index].particles
                if len(rows) != n:
                    refuse(obj, "emission", "Keep a fixed particle distribution throughout the bake.")
                file.write(column(rows, "location"))
                file.write(column(rows, "velocity"))
                continue
            if sources:
                # Keyed interpolation uses today's target states, including
                # the source itself. RNA location alone is not the instance.
                write_targets(file, context, ps, sources, frame)
                continue
            set_time(scene, frame)
            graph = context.evaluated_depsgraph_get()
            evaluated_scene = graph.scene_eval
            gravity = evaluated_scene.gravity * weights.gravity if evaluated_scene.use_gravity else Vector()
            file.write(struct.pack("<3f", *gravity))
            if a.brownian_factor or a.physics_type == 'BOIDS':
                file.write(struct.pack("<I", scramble(31415926 + frame + ps.seed)))
            if not (colliders or fields or sources_by_object or rules):
                file.write(bytes(12))
                continue
            batches = []
            for o, stop in colliders.items():
                evaluated = o.evaluated_get(graph)
                if collision_index(evaluated) != stop:
                    refuse(o, "collision", "Keep Collision enabled or disabled throughout the bake.")
                if stop is None:
                    continue
                c = evaluated.collision
                if c.use_particle_kill or c.permeability or c.damping_random or c.friction_random:
                    refuse(o, "collision", "Use impermeable surfaces with fixed damping and friction.")
                for upstream in list(evaluated.modifiers)[:stop]:
                    if (upstream.show_viewport and upstream.type in {'CLOTH', 'SOFT_BODY'}
                            and not upstream.point_cache.is_baked):
                        refuse(o, upstream.type.lower(), "Bake enabled Cloth and Soft Body modifiers above Collision first.")
                response = (1-c.damping_factor, c.friction_factor, c.stickiness)
                points, tris = collider_sample(context, o, stop)
                start, topology = previous.get(o, (points, tris))
                if start.shape != points.shape or not np.array_equal(topology, tris):
                    refuse(o, "topology", "Bake a fixed-topology collider.")
                batch = np.empty((len(tris), 21), dtype="<f4")
                batch[:, :9] = start[tris].reshape(-1, 9)
                batch[:, 9:18] = ((points-start)/dt)[tris].reshape(-1, 9)
                batch[:, 18:] = response
                batches.append(batch)
                previous[o] = points, tris
            file.write(struct.pack("<I", sum(map(len, batches))))
            for batch in batches:
                file.write(batch)
            records = [record for o in fields
                       if (record := field_record(graph, o.evaluated_get(graph), weights))]
            # Particle effectors act from the preceding evaluated state.
            records.extend(point_fields)
            point_fields = []
            for source, name, slot in sources_by_object:
                evaluated = source.evaluated_get(graph)
                record = field_record(graph, evaluated, weights, evaluated.particle_systems[name], slot)
                if record:
                    point_fields.append(record)
            # A BOID field supplies rule priority, without exerting a
            # second physical force in the analytic evaluator.
            priorities = {}
            for kind, rule in rules:
                if kind not in (2, 3) or rule.object in priorities or rule.object not in fields:
                    continue
                target = rule.object.evaluated_get(graph)
                if target.field.type == 'BOID' and (not weights.collection or target.name in weights.collection.all_objects):
                    # With Boid weight zero the target is a plain object.
                    # With only All zero it remains a field of zero priority.
                    if weights.boid and not weights.all:
                        priorities[rule.object] = None
                        continue
                    record = field_record(graph, target, weights, priority=True)
                    if record:
                        records.append(record)
                        priorities[rule.object] = len(records)
            file.write(struct.pack("<I", len(records)))
            for record in records:
                file.write(record)
            file.write(struct.pack("<I", len(rules)))
            for j, (kind, rule) in enumerate(rules):
                target = getattr(rule, "object", None)
                goal = target.evaluated_get(graph).matrix_world.translation.copy() if target else Vector()
                velocity = Vector()
                distance = 0.
                if kind == 4:
                    goal = (int(rule.use_avoid_collision), int(rule.use_avoid), 0)
                    distance = rule.look_ahead
                if kind == 5:
                    goal = (rule.speed, rule.level, rule.wander)
                if kind == 6 or getattr(rule, "use_predict", False):
                    velocity = (goal-last_goal.get(j, goal))/dt
                    last_goal[j] = goal
                if kind == 3:
                    distance = rule.fear_factor
                if kind in (2, 3):
                    slot = priorities.get(target, 0)
                    kind = 7 if slot is None else kind | (slot << 3)
                if kind == 6:
                    distance = rule.distance
                    goal = goal-velocity*dt
                file.write(struct.pack("<I7f", kind, *goal, distance, *velocity))
    finally:
        modifier.show_viewport = visible
    return n


LAUNCH = np.dtype([("time", "<f4"), ("index", "<u4"),
                   ("position", "<3f"), ("velocity", "<3f")])


def restore_launch(ps, directory, time):
    # Blender clamps the first interpolation interval to birth only when
    # time > birth. At equality it interpolates a whole frame instead.
    keys = np.memmap(directory/"launch.bin", dtype=LAUNCH, mode="r")
    lo = keys["time"].searchsorted(time)
    hi = keys["time"].searchsorted(time, side="right")
    for key in keys[lo:hi]:
        index = int(key["index"])
        if index < len(ps.particles):
            particle = ps.particles[index]
            if particle.birth_time == time:
                particle.location = key["position"]
                particle.velocity = key["velocity"]
    return hi > lo


def attached_positions(ps, directory, time):
    # A single Hermite tangent cannot encode both sides of a linear
    # key with a change of direction. Interpolate the recorded positions
    # on this interval, independently of the keys on either side.
    frame = math.floor(time)
    count = len(ps.particles)
    if frame < 1 or not count:
        return False

    def positions(index):
        with (directory / f"Physika_{index:06}_00.bphys").open("rb") as file:
            if file.read(21) != struct.pack("<8s3IB", b"BPHYSICS", 65537, count, 6, 0):
                raise ValueError("Invalid attached particle frame")
            return np.fromfile(file, "<f4", 3*count).reshape(count, 3)

    start, end = positions(frame), positions(frame + 1)
    ps.particles.foreach_set("location", (start + (time-frame)*(end-start)).ravel())
    return True


@bpy.app.handlers.persistent
def playback(scene, graph):
    if graph is None:
        return
    time = scene.frame_current_final
    changed = set()
    for obj in scene.objects:
        record = obj.get("physika_particles")
        if not hasattr(record, "get"):
            continue
        birth = record.get("fractional") and time != math.floor(time)
        attached = record.get("attached") and time != math.floor(time)
        if not (birth or attached or record.get("grid_sizes")):
            continue
        for mod in obj.evaluated_get(graph).modifiers:
            if mod.type != 'PARTICLE_SYSTEM' or mod.persistent_uid != record["system"]:
                continue
            ps = mod.particle_system
            try:
                directory = installed_take(obj, ps.point_cache, record) if ps else None
                if not directory:
                    continue
                if birth and restore_launch(ps, directory, time):
                    changed.add(obj)
                if record.get("grid_sizes"):
                    sizes = np.memmap(directory/"sizes.bin", dtype="<f4", mode="r")
                    if len(sizes) == len(ps.particles):
                        ps.particles.foreach_set("size", sizes)
                        changed.add(obj)
                if attached and attached_positions(ps, directory, time):
                    changed.add(obj)
            except (OSError, ValueError):
                continue
    # Particle Instance has already built its mesh from the interpolated
    # rows. Re-evaluate its consumers after restoring the evaluated keys.
    if changed:
        for consumer in scene.objects:
            if any(m.type == 'PARTICLE_INSTANCE' and m.object in changed for m in consumer.modifiers):
                consumer.update_tag(refresh={'DATA'})


@bpy.app.handlers.persistent
def load_playback(_):
    # File open evaluates the saved frame without a frame change.
    sync_playback()
    if playback in bpy.app.handlers.frame_change_post:
        scene = bpy.context.scene
        frame, fraction = frame_position(scene)
        scene.frame_set(frame, subframe=fraction)


@bpy.app.handlers.persistent
def sync_playback(_=None):
    handlers = bpy.app.handlers.frame_change_post
    # Blender hides data during add-on enable, including when re-enabling
    # in an open file. Install immediately until the next data sync.
    objects = getattr(bpy.data, "objects", None)
    needed = objects is None or any(
        hasattr(r := obj.get("physika_particles"), "get") and (r.get("attached") or r.get("fractional") or r.get("grid_sizes"))
        for obj in objects)
    if needed and playback not in handlers:
        handlers.append(playback)
    elif not needed and playback in handlers:
        handlers.remove(playback)


def system_uid(obj, ps):
    return next(m.persistent_uid for m in obj.modifiers
                if m.type == 'PARTICLE_SYSTEM' and m.particle_system == ps)


def installed_take(obj, cache, record):
    if not cache.use_external or cache.name != "Physika" or cache.index != 0:
        return None
    # Save As and project relocation remap native paths. Follow the take
    # itself for both frame changes and Clear.
    directory = Path(os.path.normpath(bpy.path.abspath(cache.filepath, library=obj.library)))
    if "take_id" in record and not (directory / ("physika-" + record["take_id"] + ".owner")).is_file():
        return None
    return directory


def baked_system(obj, record):
    """The particle system whose bake this is, None if it was removed. Files from before the numbers have its name, which may be another by now."""
    owner = record["system"]
    if isinstance(owner, str):
        return obj.particle_systems.get(owner) or obj.particle_systems.active
    return next((s for s in obj.particle_systems if system_uid(obj, s) == owner), None)


def clear_system(obj):
    ps = obj.particle_systems.active
    record = obj["physika_particles"]
    owner = record["system"]
    if isinstance(owner, str):
        # Pre-UID files stored a mutable system name. Identify their one
        # external Physika take without trusting that name after a rename.
        candidates = [system_uid(obj, system) for system in obj.particle_systems
                      if system.point_cache.use_external and system.point_cache.name == "Physika"
                      and (system.settings == record["source"] or system.settings.get("physika_playback"))]
        if len(candidates) != 1:
            refuse(obj, "active", "Identify the single external Physika cache on this emitter.")
        owner, = candidates
    if not ps or system_uid(obj, ps) != owner:
        refuse(obj, "active", "Select the baked system.")
    if not installed_take(obj, ps.point_cache, record):
        raise ValueError(f"Restore the external particle cache on {obj.name} before clearing.")
    return ps


def clear(obj):
    _restore(obj, clear_system(obj))


def _restore(obj, ps):
    record = obj["physika_particles"]
    c = ps.point_cache
    c.use_external = False
    c.filepath = record["path"]
    c.name = record["name"]
    c.use_disk_cache = False
    if c.is_baked:
        with bpy.context.temp_override(object=obj, active_object=obj, point_cache=c):
            bpy.ops.ptcache.free_bake()
    # Match the helper on the mesh where it was installed, even if
    # the object changed meshes. Preserve renamed, moved or edited maps.
    texture = record.get("texture")
    mesh = record.get("mesh")
    if mesh and record.get("size_digest"):
        layer = mesh.uv_layers.get(record["size_uv"])
        if layer and mesh.uv_layers.find(layer.name) == record.get("size_index"):
            uv = np.empty(len(layer.data)*2, dtype=np.float32)
            layer.data.foreach_get("uv", uv)
            if hashlib.sha256(uv).hexdigest() == record["size_digest"]:
                mesh.uv_layers.remove(layer)
    if ps.settings != record["source"]:
        playback = ps.settings
        ps.settings = record["source"]
        if not playback.users and playback.get("physika_playback"):
            bpy.data.particles.remove(playback)
    # Freeing a bake resets the slot, even for an in-memory source.
    c.index = record["index"]
    del obj["physika_particles"]
    sync_playback()
    if texture and not texture.users and texture.get("physika_size"):
        bpy.data.textures.remove(texture)
    obj.update_tag()
    # Rebuild native rows here, before a seek can seed them with the
    # transform of a different frame.
    bpy.context.view_layer.update()


def bake(context, obj, engine, destination=None, *, resume=None, device="CPU"):
    if device not in {"CPU", "GPU"}:
        raise ValueError("Select CPU or GPU particle execution.")
    if not destination and not resume and not bpy.data.filepath:
        refuse(obj, "filepath", "Save the project before baking.")
    if "physika_particles" in obj:
        refuse(obj, "point_cache", "Clear the previous Physika particle bake first.")
    scene = context.scene
    frame, fraction = frame_position(scene)
    base = Path(destination or bpy.path.abspath("//"))
    folder = Path(resume) if resume else Path(tempfile.mkdtemp(prefix="physika-particles-", dir=base))
    take = folder/"cache"
    if resume and not (take/"checkpoint").is_file():
        refuse(obj, "checkpoint", "Select a Physika particle folder with a checkpoint.")
    index = obj.particle_systems.active_index
    ps = obj.particle_systems[index]
    cache_index = ps.point_cache.index
    try:
        with tempfile.TemporaryDirectory(dir=folder) as staging:
            source = Path(staging)/"input"
            with source.open("wb") as file:
                n = capture(context, obj, index, file, Path(staging))
            result = subprocess.run([engine, "--particles", source, take] + (["gpu"] if device == "GPU" else []), capture_output=True)
            samples = list(Path(staging).glob("*.bin"))
            if not result.returncode:
                for sample in samples:
                    sample.replace(take/sample.name)
        if result.returncode:
            message = result.stderr.decode(errors="replace")
            for line in message.splitlines():
                if line.startswith("ERROR {"):
                    detail = json.loads(line[6:])
                    raise Error.from_engine(detail, f'{detail["message"]} {detail["fix"]}')
            raise Error("particles", "solve", message, "Check particle inputs.")
        c = ps.point_cache
        obj["physika_particles"] = dict(source=ps.settings, path=c.filepath, name=c.name,
                                         index=cache_index, system=system_uid(obj, ps),
                                         attached=ps.settings.physics_type == 'NO',
                                         fractional=any(p.name == "launch.bin" for p in samples),
                                         grid_sizes=any(p.name == "sizes.bin" for p in samples))
        if samples or ps.settings.physics_type == 'NO':
            sync_playback()
        # A Grid is allocated at resolution cubed and compacted by Blender.
        # An external cache is already compact. Redistributing it as a grid
        # would index beyond the occupied rows during initialization.
        grid = compact_grid(ps.settings)
        compact = n != ps.settings.count
        if grid or compact or ps.settings.physics_type != 'NEWTON' or ps.vertex_group_size:
            ps.settings = ps.settings.copy()
            ps.settings["physika_playback"] = True
            ps.settings.physics_type = 'NEWTON'
            if grid:
                ps.settings.distribution = 'RAND'
            if grid or compact:
                ps.settings.count = n
                for slot in ps.settings.texture_slots:
                    if slot and slot.use_map_density:
                        slot.use_map_density = False
        if ps.vertex_group_size:
            record = obj["physika_particles"]
            record["mesh"] = obj.data
            record["texture"] = paint_size(obj, ps, ps.settings, record)
        if grid:
            # Blender samples Grid UV slots in world space, even on a UV
            # mapped mesh. Keep that coordinate system after compaction.
            for slot in ps.settings.texture_slots:
                if slot and slot.use_map_size and slot.texture_coords == 'UV':
                    slot.texture_coords = 'GLOBAL'
        c.use_external = True
        c.index = 0
        c.name = "Physika"
        path = take.resolve()
        project = Path(bpy.data.filepath).parent.resolve()
        # Only a cache under the project moves with its directory.
        if bpy.data.filepath and path.is_relative_to(project):
            c.filepath = bpy.path.relpath(str(path), start=str(project)) + "/"
        else:
            c.filepath = str(path) + "/"
        obj.update_tag()
        scene.frame_set(1)
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        if not c.is_baked or len(evaluated.particle_systems[index].particles) != n:
            raise RuntimeError("Blender did not accept the particle cache. Check cache permissions.")
        # Resume keeps the original identity and byte-for-byte file set.
        marker = next(take.glob("physika-*.owner"), None)
        if marker is None:
            marker = take / f"physika-{uuid4().hex}.owner"
            marker.touch(exist_ok=False)
        obj["physika_particles"]["take_id"] = marker.stem.removeprefix("physika-")
        return dict(count=n, cache=str(take))
    except Exception as exc:
        if "physika_particles" in obj:
            _restore(obj, ps)
        if not resume and (take/"checkpoint").is_file():
            fix = f"Select Resume particle bake and choose {folder} with device {device}."
            if isinstance(exc, Error):
                exc.report["fix"] += " " + fix
                raise
            raise RuntimeError(f"{exc} {fix}") from exc
        if not resume:
            shutil.rmtree(folder)
        raise
    finally:
        scene.frame_set(frame, subframe=fraction)
