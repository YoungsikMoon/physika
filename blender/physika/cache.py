# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage BPHYSICS frames, then let Blender convert them to its embedded cache."""
from contextlib import contextmanager, ExitStack, suppress
from os.path import normpath
from pathlib import Path
import re
import struct
import tempfile
from secrets import token_hex

import bpy
import numpy as np
from bpy_extras.anim_utils import action_get_channelbag_for_slot
from mathutils import Matrix, Quaternion
from .physika_vsim import retry_sharing
from .export import action_bindings, action_curves, root_slot


def project_path(directory, name=""):
    """Write a Blender-relative cache path, preserving the name of a file sequence."""
    directory = Path(directory).absolute()
    if bpy.data.filepath:
        project = Path(bpy.data.filepath).parent
        cache = directory
        # A link inside the project moves with it. Resolve both ends only
        # when their spellings differ, as with an alias for the project folder.
        if (not cache.is_relative_to(project)
                or not Path(normpath(cache)).is_relative_to(normpath(project))):
            cache, project = cache.resolve(), project.resolve()
        if cache.is_relative_to(project):
            return "//" + (cache.relative_to(project) / name).as_posix()
    return str(directory / name)


def populate(directory, first, count, indices, poses, animated):
    # PTCACHE_TYPE_RIGIDBODY | TYPEFLAG_COMPRESS selects separate channels.
    # Each has a COMPRESS_NO byte and raw floats. No rigid body info file.
    header = struct.pack("<8sIII", b"BPHYSICS", 6 | (1 << 16), count, (1 << 1) | (1 << 3))
    positions = np.zeros((count, 3), dtype="<f4")
    rotations = np.zeros((count, 4), dtype="<f4")
    for i, rows in enumerate(poses):
        positions[indices] = rows[:, :3]
        rotations[indices, 0] = rows[:, 6]
        rotations[indices, 1:] = rows[:, 3:6]
        for index, track in animated:
            pose = track[i]
            positions[index] = pose[:3]
            rotations[index] = pose[6], *pose[3:6]
        with (directory / str(first + i)).open("xb") as output:
            output.write(header + b"\0")
            output.write(positions)
            output.write(b"\0")
            output.write(rotations)


PARENTS = "_physika_playback_parents"
SYNC = "_physika_mesh_sync"
SYNC_PATH = f'["{SYNC}"].constraints['
COUPLED = "_physika_rigid_liquid_domain"
WORLD = "_physika_liquid_world"
ORIGINAL_END = "_physika_liquid_cache_end"


@contextmanager
def limit_range(scene, end):
    point = scene.rigidbody_world.point_cache
    original = point.frame_end
    if end is None or end >= original:
        yield
        return
    # Only a successfully installed bake owns the shorter range. During
    # conversion Blender can notify handlers while the cache is unbaked.
    point.frame_end = end
    try:
        yield
    except BaseException:
        point.frame_end = original
        raise
    scene[ORIGINAL_END] = original


def disown(scene):
    for key in (WORLD, COUPLED):
        if key in scene:
            del scene[key]
    if ORIGINAL_END in scene:
        if scene.rigidbody_world:
            scene.rigidbody_world.point_cache.frame_end = scene[ORIGINAL_END]
        del scene[ORIGINAL_END]


def scene_action_targets(scene):
    if scene.animation_data:
        for binding in action_bindings(scene.animation_data):
            if binding.action and binding.action_slot:
                for fc in action_curves(binding.action, binding.action_slot):
                    with suppress(ValueError):  # An unrelated curve may have a missing target.
                        prop = scene.path_resolve(fc.data_path, False)
                        yield getattr(prop, "id_data", None)


def sync_targets(scene):
    # Even a baked world rebuilds Bullet at start + 1. Blender orders
    # evaluated geometry before SIM, but REBUILD also reads mesh bounds.
    # A field's transform precedes REBUILD. Its Shrinkwrap targets give
    # us the missing geometry -> transform edges, even at zero influence.
    world = scene.rigidbody_world
    targets = [o for o in world.collection.all_objects
               if o.rigid_body and o.rigid_body.type == 'PASSIVE' and o.type == 'MESH'
               and (o.modifiers or o.data.shape_keys or o.data.animation_data)]
    if not targets:
        return
    group = world.effector_weights.collection
    if group:
        # A filtered world only builds dependency edges for fields in
        # that collection. Even an Empty would occupy a rigid cache slot.
        if not group.is_editable:
            raise ValueError(f"{group.name}: make the rigid effector collection local before baking")
        for other in bpy.data.scenes:
            rigid = other.rigidbody_world and other.rigidbody_world.collection
            if other != scene and rigid and (group == rigid or group in rigid.children_recursive):
                raise ValueError(f"{group.name}: use an effector collection outside other rigid worlds")
    return targets


def sync_meshes(scene):
    targets = sync_targets(scene)
    if not targets:
        return
    group = scene.rigidbody_world.effector_weights.collection
    helper = bpy.data.objects.new("Physika Mesh Sync", None)
    helper[SYNC] = "Physika Mesh Sync"
    scene[SYNC] = helper
    scene.collection.objects.link(helper)
    helper.hide_select = True
    helper.empty_display_size = .001
    with bpy.context.temp_override(object=helper, active_object=helper):
        bpy.ops.object.forcefield_toggle()
    helper.field.strength = 0
    helper.field.apply_to_location = False
    animated = set(scene_action_targets(scene))
    for obj in targets:
        constraint = helper.constraints.new('SHRINKWRAP')
        constraint.influence = 0
        constraint.target = obj
        if obj in animated:
            # A driver reading a modifier waits for the object's parameters,
            # but Blender can animate that modifier from a different ID.
            # Scene drivers follow scene animation. Build just that edge
            # from our private path to the target's parameters, without
            # depending on other scene drivers (which may read the target).
            # Muted channels still build relations. Object.type is read-only.
            path = f'["{SYNC}"].{constraint.path_from_id()}.target.type'
            edge = scene.animation_data.drivers.new(path)
            edge.mute = True
            edge.driver.type = 'AVERAGE'
    if group and helper.name not in group.all_objects:
        group.objects.link(helper)
    bpy.context.view_layer.update()


def sync_helper(obj):
    return isinstance(obj, bpy.types.Object) and obj.type == 'EMPTY' and obj.get(SYNC) == "Physika Mesh Sync"


def orphan_sync(scene):
    # Deleting the last baked scene bypasses Clear. Its shared field
    # filter can still hold the helper even after the scene ID is gone.
    world = scene.rigidbody_world
    group = world and world.effector_weights.collection
    owners = {other.get(SYNC) for other in bpy.data.scenes if sync_helper(other.get(SYNC))}
    # The old filter may still be linked to this scene even if the user
    # changed filters. A current filter can also be outside the scene.
    for obj in scene.objects:
        if obj.type == 'EMPTY' and sync_helper(obj) and obj.is_editable and obj not in owners:
            yield obj
    if group:
        for obj in group.objects:
            if sync_helper(obj) and obj.is_editable and obj not in owners and obj.name not in scene.objects:
                yield obj


def sync_owner(scene):
    helper = scene.get(SYNC)
    if helper is not None and not sync_helper(helper):
        raise ValueError(f"Scene property {SYNC} is already in use")
    return helper


def clear_sync(scene):
    helper = sync_owner(scene)
    # The scene property can be deleted independently of its channels.
    if scene.animation_data:
        drivers = scene.animation_data.drivers
        for edge in list(drivers):
            if edge.data_path.startswith(SYNC_PATH) and edge.data_path.endswith("].target.type"):
                drivers.remove(edge)
    if SYNC in scene:
        del scene[SYNC]
        if helper:
            if helper.name in scene.collection.objects:
                scene.collection.objects.unlink(helper)
            # A shared filter must retain the field while any copy uses it.
            if not any(other.get(SYNC) == helper for other in bpy.data.scenes):
                bpy.data.objects.remove(helper, do_unlink=True)
    for helper in list(orphan_sync(scene)):
        bpy.data.objects.remove(helper, do_unlink=True)


def reparent(child, parent):
    inverse = child.matrix_parent_inverse.copy()
    child.parent = parent
    child.matrix_parent_inverse = inverse


def restore_parents(scene):
    if PARENTS not in scene:
        return
    remove_parents(scene[PARENTS])
    del scene[PARENTS]


def remove_parents(parents):
    for entry in parents.values():
        helper = entry["helper"]
        if helper:
            for child in helper.children:
                reparent(child, entry["parent"])
            action = helper.animation_data.action if helper.animation_data else None
            bpy.data.objects.remove(helper, do_unlink=True)
            if action and not action.users:
                bpy.data.actions.remove(action)


def key_transforms(helper, first, samples, offsets):
    # Bulk fill the action so long bakes don't recalculate handles per key.
    for path in offsets:
        helper.keyframe_insert(path, frame=first)
    ad = helper.animation_data
    bag = action_get_channelbag_for_slot(ad.action, ad.action_slot)
    frames = np.arange(first, first + len(samples), dtype=np.float32)
    for curve in bag.fcurves:
        if curve.data_path not in offsets:
            continue
        values = samples[:, offsets[curve.data_path] + curve.array_index]
        curve.keyframe_points.add(len(samples) - 1)
        curve.keyframe_points.foreach_set("co", np.column_stack((frames, values)).ravel())
        for key in curve.keyframe_points:
            key.interpolation = 'LINEAR'
        curve.update()


def playback_parents(scene, parents, objects, poses, first):
    # Feed the pre-simulation transform from native animation, independent
    # of post-simulation rigid-body sync. Share one Empty per parent.
    motion = {obj: poses[:, i] for i, obj in enumerate(objects)}
    scene[PARENTS] = {}
    for index, (parent, (children, matrices, ancestor, anchor)) in enumerate(parents.items()):
        helper = bpy.data.objects.new("Physika • " + parent.name, None)
        scene[PARENTS][str(index)] = {"helper": helper, "parent": parent}
        scene.collection.objects.link(helper)
        helper.hide_select = True
        helper.empty_display_size = .001
        helper.rotation_mode = 'QUATERNION'
        samples = np.empty((len(poses), 10), dtype=np.float32)
        previous = None
        for i in range(len(poses)):
            matrix = matrices[i]
            if ancestor:
                # Replace only the simulated ancestor's rigid frame. Keep
                # inherited scale and animated intermediate parent offsets.
                loc, rot, _ = anchor[i].decompose()
                row = motion[ancestor][i]
                world = Matrix.LocRotScale(row[:3], Quaternion((row[6], *row[3:6])), None)
                matrix = world @ Matrix.LocRotScale(loc, rot, None).inverted() @ matrix
            loc, rot, scale = matrix.decompose()
            if previous and previous.dot(rot) < 0:
                rot.negate()
            previous = rot
            samples[i] = (*loc, *rot, *scale)
        key_transforms(helper, first, samples, {"location": 0, "rotation_quaternion": 3, "scale": 7})
        for child in children:
            reparent(child, helper)
    bpy.context.view_layer.update()


def roots(scene):
    # Recursive collection order includes passive slots and excludes children
    # of compounds. The same order must drive validation and cache installation.
    return [o for o in scene.rigidbody_world.collection.all_objects if root_slot(o)]


def authored(scene, slots):
    from .impact import CACHE
    generated = {row["object"] for row in scene.get(CACHE, {}).values() if not row["root"]}
    generated.add(scene.get(SYNC))
    return [o for o in slots if o not in generated]


def release(scene):
    # Only at publication. Keep all authored and installed objects in
    # place while exporting, solving, and checking the incoming tracks.
    point = scene.rigidbody_world and scene.rigidbody_world.point_cache
    if point and point.is_baked:
        with bpy.context.temp_override(point_cache=point):
            if 'FINISHED' not in bpy.ops.ptcache.free_bake():
                raise RuntimeError("Could not replace the rigid cache")
    disown(scene)
    clear_sync(scene)
    restore_parents(scene)


@contextmanager
def install(scene, objects, poses, animated, first, parents=None, ordered=None, *, domain=None, end=None, reader=None):
    from . import impact
    point = scene.rigidbody_world.point_cache
    last = first + len(poses) - 1
    try:
        expected = scene.get(ORIGINAL_END, point.frame_end) if end is not None else last
        check_settings(point, first, expected, domain)
        if last > expected or (end is not None and last != end):
            raise ValueError("Unexpected rigid frame range")
    except ValueError as exc:
        raise RuntimeError(f"Unexpected rigid body cache settings. {exc}") from exc
    # Blender reserves a slot even for an Empty or an impact fragment.
    # Reserve those rows in collection order before creating either.
    world = scene.rigidbody_world
    group = world.collection
    additions = dict.fromkeys((group, *group.children_recursive), 0)
    links = impact.placements(scene, reader, additions)
    fields = world.effector_weights.collection
    if sync_targets(scene) and fields in additions:
        additions[fields] += 1
    ordered = authored(scene, ordered if ordered is not None else roots(scene))
    if any(additions.values()):
        from .export import bake_sizes, check_disk, check_memory
        remaining, ordered = set(ordered), []
        for collection, extra in additions.items():
            for obj in collection.objects:
                if obj in remaining:
                    ordered.append(obj)
                    remaining.remove(obj)
            ordered.extend([None] * extra)
        _, disk, ram = bake_sizes(len(poses), len(ordered), len(objects))
        check_disk(Path(bpy.data.filepath), 0, disk)
        check_memory(ram)
    with ExitStack() as playback:
        with ExitStack() as switch, frame_files(scene, objects, poses, animated, first, ordered):
            if point.is_baked:
                release(scene)
                impact.clear(scene)
            playback.enter_context(impact.install(scene, reader, first, links))
            playback.push(lambda kind, *_: release(scene) if kind else None)
            if parents:
                playback_parents(scene, parents, objects, poses, first)
            sync_meshes(scene)
            switch.enter_context(limit_range(scene, end))
        if domain is not None:
            scene[COUPLED] = domain
        yield


def frame_count(point):
    # Blender reports the count before memory size. Translations can
    # put words first and Blender groups thousands with commas.
    match = re.search(r"[0-9]+(?:,[0-9]{3})*", point.info)
    return int(match[0].replace(",", "")) if match else None


def check_settings(point, first, last, domain=None):
    scene = point.id_data
    owned = scene.get(COUPLED) == domain if domain is not None else WORLD in scene
    if (point.is_baked and not owned) or point.is_baking:
        raise ValueError("Free the rigid cache before baking")
    if point.use_external:
        raise ValueError("Disable External in Rigid Body World > Cache")
    if point.use_disk_cache:
        raise ValueError("Disable Disk Cache in Rigid Body World > Cache")
    if point.frame_step != 1:
        raise ValueError("Set the rigid body cache frame step to 1")
    if owned:
        sync_targets(scene)
    if (point.frame_start, scene.get(ORIGINAL_END, point.frame_end) if owned else point.frame_end) != (first, last):
        raise ValueError(f"Set the rigid cache range to frames {first} through {last}")


@contextmanager
def frame_files(scene, objects, poses, animated, first, ordered):
    point = scene.rigidbody_world.point_cache
    last = first + len(poses) - 1
    slots = {obj: i for i, obj in enumerate(ordered)}
    indices = np.array([slots[obj] for obj in objects], dtype=np.intp)
    tracks = [(slots[obj], track) for obj, track in animated.items()]
    if not bpy.data.filepath:
        raise RuntimeError("Save the .blend file before baking")
    source = Path(bpy.data.filepath)
    folder = source.with_name("blendcache_" + source.stem)
    try:
        folder.mkdir()
        created = True
    except FileExistsError:
        if not folder.is_dir():
            raise
        created = False
    # Leave room for the frame suffix on Windows while isolating each bake.
    name = "Physika" + token_hex(8)
    paths = [folder / f"{name}_{frame:06d}_00.bphys" for frame in range(first, last + 1)]
    old_name, old_index = point.name, point.index
    try:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            populate(Path(tmp), first, len(ordered), indices, poses, tracks)
            # Don't release a complete bake until every replacement file exists.
            yield
            # Scene caches have no object owner. Never let Blender derive a
            # name, allocate an object index, or delete a nonzero index.
            point.name = name
            point.index = 0
            if point.name != name or point.index != 0:
                raise RuntimeError("Could not set rigid body cache filename")
            point.use_disk_cache = True
            if not point.use_disk_cache:
                raise RuntimeError("Could not enable disk cache")
            # Enabling may have exported previous unbaked preview frames.
            try:
                for frame, path in enumerate(paths, first):
                    retry_sharing((Path(tmp) / str(frame)).replace, path)
            except OSError:
                # Never import a partially published sequence on rollback.
                for path in paths:
                    retry_sharing(path.unlink, missing_ok=True)
                raise
            point.use_disk_cache = False
            if point.use_disk_cache or any(path.exists() for path in paths):
                raise RuntimeError("Blender did not consume the rigid body files")
    finally:
        if point.use_disk_cache:
            point.use_disk_cache = False
        point.index = old_index
        point.name = old_name
        for path in paths:
            retry_sharing(path.unlink, missing_ok=True)
        if created:
            with suppress(OSError):
                folder.rmdir()
    with bpy.context.temp_override(point_cache=point):
        if 'FINISHED' not in bpy.ops.ptcache.bake_from_cache() or not point.is_baked:
            raise RuntimeError("Blender could not mark the rigid body cache baked")
    if frame_count(point) != len(poses):
        raise RuntimeError(f"Incomplete rigid cache import. Expected {len(poses)} frames, got {point.info}")
    # Refresh the viewport without frame_set, which loses unkeyed edits.
    if last > first and scene.frame_current_final > first:
        scene.update_tag()
        bpy.context.view_layer.update()
