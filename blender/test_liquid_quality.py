# SPDX-License-Identifier: MIT OR Apache-2.0
"""Exercise liquid presets and bake checks in the installed extension."""
import importlib
import json
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import bpy
import numpy as np
import physika
from physika import _addon as addon

quality = addon.liquid_quality
water = addon.manta_liquid
secondary = water.SECONDARY


def switches(settings):
    return tuple(getattr(settings, prop) for prop in secondary)


def systems(obj):
    return tuple(p.name for p in obj.particle_systems)


# The CLI playback test can request the project after Blender exits.
work = None if "--" in sys.argv else TemporaryDirectory()
out = Path(work.name if work else sys.argv[-1])
bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=.08)
source = bpy.context.object
flow = source.modifiers.new("Water", "FLUID")
flow.fluid_type = "FLOW"
flow.flow_settings.flow_type = "LIQUID"
flow.flow_settings.flow_behavior = "GEOMETRY"
bpy.ops.mesh.primitive_cube_add(size=2)
domain = bpy.context.object
domain.name = "Tank"
domain.scale = (1, .2, .2)
mod = domain.modifiers.new("Imported", "FLUID")
mod.fluid_type = "DOMAIN"
mod.show_viewport = False
d = mod.domain_settings
d.domain_type = "LIQUID"
d.cache_type = "MODULAR"
d.cache_frame_end = 2
d.resolution_max, d.timesteps_max, d.cfl_condition = 93, 12, .5
d.mesh_scale = 5
d.mesh_smoothen_neg = 3
assert physika.liquid_domain(domain) == d
assert quality.selected(domain, mod) == "Custom"
keys = tuple(quality.fields("Standard"))
old = tuple(getattr(d, k) for k in keys)
old_systems = systems(domain)
path = str(out / "old.blend")
bpy.ops.wm.save_as_mainfile(filepath=path)


def refused(obj, key, *details):
    bpy.context.view_layer.update()
    try:
        bpy.ops.physika.bake_gas()
    except RuntimeError as exc:
        message, _, report = str(exc).strip().partition(" See ")
        assert obj.name in message and f".{key}" not in message, exc
        assert all(text in message for text in details), exc
        blocker = json.loads(Path(report).read_text())["blockers"][0]
        assert (blocker["object"], blocker["property"]) == (obj.name, key)
    else:
        raise AssertionError("Invalid liquid setup accepted")


# Use Flow disappears when a disabled inflow is switched to Geometry.
flow.flow_settings.flow_behavior = "INFLOW"
flow.flow_settings.use_inflow = False
refused(source, "use_inflow", "Use Flow")
flow.flow_settings.flow_behavior = "GEOMETRY"
refused(source, "use_inflow", "Inflow", "Use Flow", "Geometry")
flow.flow_settings.flow_behavior = "INFLOW"
flow.flow_settings.use_inflow = True
flow.flow_settings.flow_behavior = "GEOMETRY"

domain.rotation_euler.y = .35
refused(domain, "matrix_world", "Object > Clear > Rotation")
bpy.ops.object.rotation_clear()
parent = bpy.data.objects.new("Sloping stand", None)
bpy.context.scene.collection.objects.link(parent)
domain.parent = parent
parent.rotation_euler.z = .42
refused(domain, "matrix_world", parent.name, "Clear Parent")
bpy.ops.object.parent_clear(type="CLEAR")
source.location.x = 2
refused(domain, "fluid_group", source.name, "inside")
# A source just inside the cage can still be entirely in its closed border.
source.scale.x = .1
source.location.x = -.99
refused(domain, "fluid_group", source.name, "closed walls")
source.location.x = 0
source.scale.x = 1
constraint = domain.constraints.new("COPY_ROTATION")
constraint.target = parent
refused(domain, "matrix_world", "constraint")
domain.constraints.remove(constraint)
source.data.clear_geometry()
refused(source, "data", "no faces")
source.data.from_pydata([(0, 0, 0), (.05, 0, 0), (0, .05, .05)], [], [(0, 1, 2)])
refused(source, "data", "open edges", "Select All by Trait > Non Manifold")
bpy.data.objects.remove(source, do_unlink=True)
refused(domain, "fluid_group", "Geometry", "Inflow")
bpy.ops.wm.open_mainfile(filepath=path)
domain = bpy.context.object
mod = quality.modifier(domain)
d = mod.domain_settings
assert tuple(getattr(d, k) for k in keys) == old
assert quality.selected(domain, mod) == "Custom"
assert systems(domain) == old_systems

for name, count, samples, smooth in (("Fast", 200, 3, 1), ("Standard", 288, 3, 2), ("Film", 400, 4, 2)):
    assert bpy.ops.physika.liquid_quality(quality=name) == {'FINISHED'}
    assert (d.resolution_max, d.use_adaptive_timesteps, d.cfl_condition, d.timesteps_min, d.timesteps_max,
            d.mesh_scale, d.mesh_particle_radius, d.mesh_smoothen_pos, d.mesh_smoothen_neg) == (
                count, True, 2, 1, 4, samples, 2, smooth, smooth)
    assert quality.selected(domain, mod) == name
    assert d.cache_type == "MODULAR" and d.cache_frame_end == 2
    enabled = name != "Fast"
    wanted_systems = old_systems + (("Spray", "Foam", "Bubbles") if enabled else ())
    assert switches(d) == (enabled,) * 3, name
    assert sorted(systems(domain)) == sorted(wanted_systems), name
    # A repeated choice preserves the original systems and their settings.
    saved = tuple(p.settings for p in domain.particle_systems)
    physika.liquid_domain(domain, quality=name)
    assert tuple(p.settings for p in domain.particle_systems) == saved
    for key in secondary:
        setattr(d, key, not enabled)
        assert quality.selected(domain, mod) == "Custom", key
        physika.liquid_domain(domain, quality=name)
        assert sorted(systems(domain)) == sorted(wanted_systems)

    for prop, value in zip(keys, (99, False, 1, 2, 8, 5, 1, 3, 3)):
        setattr(d, prop, value)
        assert quality.selected(domain, mod) == "Custom", prop
        physika.liquid_domain(domain, quality=name)
    physika.liquid_domain(domain, quality="custom")
    assert quality.selected(domain, mod) == "Custom" and d.resolution_max == count
    assert switches(d) == (enabled,) * 3 and sorted(systems(domain)) == sorted(wanted_systems)

print("PASS old file, import, presets and edits", flush=True)

# Set budgets between actual plans. A near miss is only a warning.
source = bpy.data.objects["Cube"]
source.scale = (.3/.08,)*3
bpy.context.view_layer.update()
physika.liquid_domain(domain, quality="film")
report = addon.manta_import.inspect_domain(bpy.context, domain)
settings, flows = report["domain"], report["flows"]
boxes = addon.manta_liquid.clipped(settings, flows)[2]
rows = quality.inputs(settings, flows, boxes)
assert {k: v["secondary"] for k, v in rows.items()} == {"current": 7, "Fast": 0, "Standard": 7}
# A file stamped Film by an older version can still have every switch off.
# Forecast from the saved flags while using the flags the suggested presets would set.
for key in secondary:
    setattr(d, key, False)
assert quality.selected(domain, mod) == "Custom"
bpy.ops.wm.save_as_mainfile(filepath=str(out / "old-film.blend"))
bpy.ops.wm.open_mainfile(filepath=str(out / "old-film.blend"))
domain = bpy.context.object
mod = quality.modifier(domain)
d = mod.domain_settings
source = bpy.data.objects["Cube"]
assert d.resolution_max == 400 and switches(d) == (False,) * 3
assert quality.selected(domain, mod) == "Custom" and systems(domain) == old_systems
older = addon.manta_import.inspect_domain(bpy.context, domain)
old_rows = quality.inputs(older["domain"], older["flows"], boxes)
assert {k: v["secondary"] for k, v in old_rows.items()} == {"current": 0, "Fast": 0, "Standard": 7}
with patch.object(quality, "query", return_value=dict(levels={}, warning="Stop before export")) as probe:
    try:
        physika.bake_domain(domain)
    except ValueError as exc:
        assert "Stop before export" in str(exc), exc
    else:
        raise AssertionError("Expected a rejected bake")
    assert json.loads(probe.call_args.args[1])["current"]["secondary"] == 0
assert switches(d) == (False,) * 3 and systems(domain) == old_systems
physika.liquid_domain(domain, quality="Film")
engine = addon.executable()
payload = json.dumps(rows).encode()


def no_device(plan):
    message = "No usable graphics card found"
    state, _ = quality.summary(bpy.context, domain, settings, rows, plan, False)
    assert state["blocked"] and state["line"] == message and not state["offer"], state
    with patch.object(quality, "query", return_value=plan), patch.object(addon.worker, "Request") as export:
        try:
            physika.bake_domain(domain)
        except ValueError as exc:
            assert message in str(exc), exc
        else:
            raise AssertionError("Missing device allowed a bake")
        export.assert_not_called()


# A failed probe isn't proof the machine lacks a graphics device.
with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("probe", 15)):
    unknown = quality.query(engine, payload)
    assert unknown is None and not quality.forecast(unknown, True)["blocked"]
for code in ("gpu.budget", "gpu.driver", "gpu.invalid"):
    error = subprocess.CompletedProcess([], 1, b"", b"ERROR " + json.dumps({"code": code}).encode())
    with patch.object(subprocess, "run", return_value=error):
        assert quality.query(engine, payload) is None, code
absent = subprocess.CompletedProcess([], 1, b"", b'ERROR {"code":"gpu.absent","module":"gpu"}')
with patch.object(subprocess, "run", return_value=absent):
    missing = quality.query(engine, payload)
no_device(missing)
plan = quality.query(engine, payload)
available = plan != missing
if available:
    assert plan and plan["budget"] and plan["binding"], plan
    print("Native allocation", plan, flush=True)
else:
    # A host without a driver can still test selection, cache and limits.
    assert os.environ.get("PHYSIKA_HALF") != "card"
    no_device(plan)
    print("PASS no graphics device, bake stopped before export", flush=True)
    plan = dict(identity="test", build="test", levels={
        name: dict(bytes=n*1000, largest=n*100)
        for n, name in enumerate(("Fast", "Standard", "current"), 1)})
# The mill's peak was 2.29 GiB. Round the estimated 90% of the
# reservation up in decimal GB, retain the entire reservation for Bake.
mill = dict(bytes=2842132968, largest=284688388)
caps = dict(plan, levels={"current": mill}, budget=2700000000, binding=2**32-1)
standard = dict(settings, resolution_max=288, voxel=2/288)
cost, _ = quality.summary(bpy.context, domain, standard, {}, caps, True)
assert cost["line"] == "Cell size 6.9 mm · needs about 2.6 GB of graphics memory", cost
assert cost["blocked"], cost
assert quality.duration(settings, None) == "about 4× as long as Standard"
dry_standard = dict(standard, **dict.fromkeys(secondary, False))
assert quality.duration(dry_standard, None) == "about 67% of Standard time"
assert quality.duration(dict(dry_standard, resolution_max=200), None) == "about 16% of Standard time"
with patch.object(quality, "measured", return_value=815):
    assert quality.duration(standard, "local") == "about 14 min"
for limit, field in (("budget", "bytes"), ("binding", "largest")):
    caps = dict(plan, budget=2**40, binding=2**40)
    caps[limit] = caps["levels"]["current"][field]
    at = quality.forecast(caps, True)
    assert not at["blocked"] and at["warning"], at
    caps[limit] -= 1
    over = quality.forecast(caps, True)
    assert over["blocked"] and over["offer"] == "Standard", over
    assert not quality.forecast(caps, False)["blocked"]
    caps[limit] = caps["levels"]["Fast"][field]
    assert quality.forecast(caps, True)["offer"] == "Fast"
    with patch.object(quality, "query", return_value=caps):
        try:
            physika.bake_domain(domain)
        except ValueError as exc:
            assert "Try Fast" in str(exc), exc
        else:
            raise AssertionError("Started despite a definite shortage")
assert not quality.forecast(None, True)["blocked"]
# There is no lower level that needs fewer descriptor slots.
short = quality.forecast(dict(plan, warning="Insufficient bindings"), True)
assert short["blocked"] and not short["offer"]
# A rejected API bake cannot leave an un-undoable preset behind.
spray = domain.particle_systems["Spray"].settings
spray_mod = next(m for m in domain.modifiers if m.type == "PARTICLE_SYSTEM" and m.particle_system.settings == spray)
spray_mod.name = "Named spray"
spray_mod.show_render = False
before = [(m.name, m.show_render) for m in domain.modifiers]
with patch.object(quality, "query", return_value=dict(levels={}, warning="Stop before export")):
    try:
        physika.bake_domain(domain, quality="Fast")
    except ValueError:
        assert quality.selected(domain, mod) == "Film"
        assert switches(d) == (True,) * 3 and systems(domain) == old_systems + ("Spray", "Foam", "Bubbles")
        assert domain.particle_systems["Spray"].settings == spray
        assert [(m.name, m.show_render) for m in domain.modifiers] == before
    else:
        raise AssertionError("Expected an allocation failure")
spray_mod.show_render = True
spray_mod.name = "Spray Particle System"

# At 200 divisions Fast can still save space by turning off whitewater.
d.resolution_max = 200
report = addon.manta_import.inspect_domain(bpy.context, domain)
equal = report["domain"]
options = quality.inputs(equal, report["flows"], water.clipped(equal, report["flows"])[2])
assert options["current"]["secondary"] == 7 and options["Fast"]["secondary"] == 0
with patch.object(quality, "query", return_value=caps) as probe:
    try:
        physika.bake_domain(domain)
    except ValueError:
        assert json.loads(probe.call_args.args[1])["Fast"]["secondary"] == 0
    else:
        raise AssertionError("Expected an allocation failure")
# A dry Film domain can contain dormant limits that a wet preset must validate.
for key in secondary:
    setattr(d, key, False)
d.resolution_max = 400
low, high = d.sndparticle_potential_min_energy, d.sndparticle_potential_max_energy
d.sndparticle_potential_min_energy = 1.
d.sndparticle_potential_max_energy = 0.
quality.preview(bpy.context, domain, mod)
assert set(json.loads(quality._pending[1])) == {"current", "Fast"}
with patch.object(quality, "query", return_value=caps) as probe:
    try:
        physika.bake_domain(domain)
    except ValueError:
        options = json.loads(probe.call_args.args[1])
        assert set(options) == {"current", "Fast"}, options.keys()
    else:
        raise AssertionError("Expected an allocation failure")
d.sndparticle_potential_min_energy, d.sndparticle_potential_max_energy = low, high
physika.liquid_domain(domain, quality="Film")
print("PASS GPU budget, buffer limit, suggested level and uncertain growth", flush=True)

# Unchanged redraws reuse the union and all lower-resolution inputs.
# Depsgraph changes must invalidate them even with the domain disabled.
quality.preview(bpy.context, domain, mod)
with patch.object(quality, "inputs", wraps=quality.inputs) as build:
    for _ in range(5):
        quality.preview(bpy.context, domain, mod)
    assert not build.called, build.call_count
    source.location.x = .125
    bpy.context.view_layer.update()
    quality.preview(bpy.context, domain, mod)
    assert build.call_count == 1
    assert json.loads(quality._pending[1]) != rows
    source.location.x = 0
    bpy.context.view_layer.update()
    quality.preview(bpy.context, domain, mod)
    assert json.loads(quality._pending[1]) == rows
    for handlers in (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        assert quality.forget in handlers
        quality.forget(None)
        assert not quality._sources
        quality.preview(bpy.context, domain, mod)
    assert build.call_count == 5
print("PASS redraw cache and invalidation", flush=True)

source.scale = (1,)*3
source.rotation_euler.z = .35
bpy.context.view_layer.update()
with patch.object(quality, "query", return_value=caps) as probe:
    try:
        physika.bake_domain(domain)
    except ValueError as exc:
        assert "Try Fast" in str(exc), exc
    else:
        raise AssertionError("Expected an allocation failure")
    options = json.loads(probe.call_args.args[1])
    counts = [len(options[k]["boxes"]) for k in ("Fast", "Standard", "current")]
    assert 1 < counts[0] < counts[1] < counts[2], counts
source.rotation_euler.z = 0
# A linked and a local source can have identical names. The smaller
# candidate grids must include both, just like the active grid.
library = str(out / "linked.blend")
source.location.x = .5
bpy.context.view_layer.update()
bpy.ops.mesh.primitive_cube_add(size=.1, location=(-.5, 0, 0))
wall = bpy.context.object
effector = wall.modifiers.new("Obstacle", "FLUID")
effector.fluid_type = "EFFECTOR"
bpy.context.view_layer.update()
bpy.data.libraries.write(library, {source, wall})
bpy.context.view_layer.objects.active = domain
source.location.x = 0
with bpy.data.libraries.load(library, link=True) as (_, linked):
    linked.objects = [source.name, wall.name]
remote, remote_wall = linked.objects
bpy.context.scene.collection.objects.link(remote)
bpy.context.view_layer.update()
assert remote.name == source.name
with patch.object(quality, "query", return_value=caps) as probe:
    try:
        physika.bake_domain(domain)
    except ValueError as exc:
        assert "Try Fast" in str(exc), exc
    else:
        raise AssertionError("Expected an allocation failure")
    options = json.loads(probe.call_args.args[1])
    for label in ("current", "Standard", "Fast"):
        assert len(options[label]["boxes"]) == 2, label
# Filter by the actual member, even when the evaluated library copy
# has the same local name. Test both directions and the empty collection.
group = bpy.data.collections.new("Only one source")
bpy.context.scene.collection.children.link(group)
d.fluid_group = group
selected = []
for member in (source, remote):
    group.objects.link(member)
    bpy.context.view_layer.update()
    report = addon.manta_import.inspect_domain(bpy.context, domain)
    assert len(report["flows"]) == 1, report["flows"]
    selected.append(report["flows"])
    origin, _, boxes = addon.manta_liquid.clipped(report["domain"], report["flows"])
    assert len(boxes) == 1 and abs(boxes[0]["center"][0] + origin[0] - member.location.x) < 1e-6
    quality.preview(bpy.context, domain, mod)
    assert json.loads(quality._pending[1])["current"]["boxes"] == boxes
    group.objects.unlink(member)
    bpy.context.view_layer.update()
    assert not addon.manta_import.inspect_domain(bpy.context, domain)["flows"]
assert not addon.manta_import.same_members(*selected)
d.fluid_group = None
# An inconclusive estimate must reach export. The selected linked
# obstacle must not turn back into its local namesake there.
group.objects.link(remote_wall)
d.effector_group = group
bpy.context.view_layer.update()
with patch.object(quality, "query", return_value=None), patch.object(addon.worker, "Request"), \
        patch.object(addon.manta_liquid, "export_colliders", side_effect=ValueError("at export")) as export:
    try:
        physika.bake_domain(domain)
    except ValueError as exc:
        assert str(exc).startswith("at export"), exc
    assert export.call_args.args[1] == [domain, remote_wall], export.call_args.args[1]
# Two stationary guides with the same name must not pick up motion
# from each other's previous pose.
wall.location.x = .5
bpy.context.view_layer.update()
previous = {}
writer = Mock()
writer.asset.return_value = "00" * 16
for guide in (wall, remote_wall, wall):
    addon.manta_import.guide_sample(guide, effector.effector_settings, d, writer, previous, .01, 24)
    triangles = np.frombuffer(writer.asset.call_args.args[0], "<f4").reshape(-1, 6, 3)
    assert len(triangles) and not triangles[:, 3:].any()
print("PASS local and linked flows and obstacles", flush=True)
d.effector_group = None
bpy.data.collections.remove(group)
bpy.context.scene.collection.objects.unlink(remote)
bpy.context.view_layer.update()
# The guide band and step notice must both use the effective bake preset.
effector.effector_settings.effector_type = "GUIDE"
d.use_guide = True
d.guide_source = "EFFECTOR"
d.use_adaptive_timesteps = False
with patch.object(quality, "before_bake") as probe, \
        patch.object(addon.worker, "Request", side_effect=ValueError("after guide export")), \
        patch.object(addon.manta_import, "guide_sample", wraps=addon.manta_import.guide_sample) as guide:
    try:
        physika.bake_domain(domain, quality="Fast")
    except ValueError as exc:
        assert str(exc).startswith("after guide export"), exc
    else:
        raise AssertionError("Expected the export probe to stop")
assert guide.call_count == 2
assert [call.args[-2] for call in guide.call_args_list] == [2 / 200] * 2
assert "step_notice" not in probe.call_args.args[3]
d.use_guide = False
d.use_adaptive_timesteps = True
bpy.data.objects.remove(wall, do_unlink=True)

if available:
    bpy.ops.wm.save_as_mainfile(filepath=str(out/"bake.blend"))
    first, translation = physika.bake_domain(domain, quality="fast")
    result = json.loads(translation.read_text())
    assert first and result["domain"]["resolution_max"] == 200
    assert result["mesher"] == dict(samples=3, smoothing=2)
    assert "timesteps" not in result["intent"]
    assert "Standard" in result["forecast"]["line"], result["forecast"]
    assert quality.selected(domain, mod) == "Fast"
    physika.clear()
    with patch.object(quality, "_previews", {}):
        d2 = result["domain"]
        rows = quality.inputs(d2, result["flows"], result["intent"]["boxes"])
        plan = quality.query(addon.executable(), json.dumps(rows).encode())
        cost, key = quality.summary(bpy.context, domain, d2, rows, plan, True)
        assert "Standard" not in cost["line"], cost
        other, _ = quality.summary(bpy.context, domain, d2, rows, dict(plan, identity="another GPU"), True)
        assert "Standard" in other["line"], other
        quality.preview(bpy.context, domain, mod)
        engine, payload = quality._pending
        assert json.loads(payload) == rows
        quality._previews[engine, payload] = plan
        panel = quality.preview(bpy.context, domain, mod)
        assert panel["line"] == cost["line"], (panel, cost)
    first, translated = physika.bake_domain(domain, quality="Standard")
    result = json.loads(translated.read_text())
    assert first and result["domain"]["resolution_max"] == 288
    assert result["intent"]["whitewater"]["types"] == 7
    assert quality.selected(domain, mod) == "Standard" and len(systems(domain)) == len(old_systems) + 3
    physika.clear()
    print("PASS quality API and local time history", flush=True)
# One operator can set quality on several domains, including the inactive one.
bpy.ops.wm.read_homefile(use_empty=True)
for label in ("First tank", "Second tank"):
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.name = label
    physika.liquid_domain(bpy.context.object, quality="Fast")


class TEST_OT_liquid_levels(bpy.types.Operator):
    bl_idname = "test.liquid_levels"
    bl_label = "Set two liquid levels"
    bl_options = {"UNDO"}

    def execute(self, context):
        physika.liquid_domain(bpy.data.objects["First tank"], quality="Standard")
        physika.liquid_domain(bpy.data.objects["Second tank"], quality="Film")
        return {"FINISHED"}


def duo():
    return [(quality.selected(o, quality.modifier(o)), systems(o))
            for o in (bpy.data.objects["First tank"], bpy.data.objects["Second tank"])]


bpy.utils.register_class(TEST_OT_liquid_levels)
off = duo()
assert [n for n, _ in off] == ["Fast", "Fast"]
assert bpy.ops.ed.undo_push(message="Before choosing liquid quality") == {"FINISHED"}
assert bpy.ops.test.liquid_levels("EXEC_DEFAULT", True) == {"FINISHED"}
on = duo()
assert [n for n, _ in on] == ["Standard", "Film"]
assert all(len(new) == len(old) + 3 for (_, old), (_, new) in zip(off, on))
assert bpy.ops.ed.undo() == {"FINISHED"} and duo() == off
assert bpy.ops.ed.redo() == {"FINISHED"} and duo() == on
assert bpy.ops.physika.liquid_quality("EXEC_DEFAULT", True, quality="Fast") == {"FINISHED"}
assert duo() == [on[0], off[1]]
assert bpy.ops.ed.undo() == {"FINISHED"} and duo() == on
bpy.utils.unregister_class(TEST_OT_liquid_levels)
print("PASS two domains, nested operator, undo and redo", flush=True)

# Nonlocal domains can keep using the library's saved quality. Blender
# does not preserve changes to the fluid particle systems on override resync.
group = bpy.data.collections.new("Domain library")
group.objects.link(bpy.data.objects["First tank"])
library = str(out / "domains.blend")
bpy.data.libraries.write(library, {group})
with bpy.data.libraries.load(library, link=True) as (_, items):
    items.collections = [group.name]
linked, = items.collections
bpy.context.scene.collection.children.link(linked)
bpy.context.view_layer.update()
override = linked.override_hierarchy_create(bpy.context.scene, bpy.context.view_layer, do_fully_editable=True)
bpy.context.view_layer.update()
for group in (linked, override):
    obj, = group.objects
    bpy.context.view_layer.objects.active = obj
    mod = quality.modifier(obj)
    d = mod.domain_settings
    saved = obj.get(quality.TAG), switches(d), systems(obj), d.resolution_max
    assert saved[1] == (True,) * 3 and len(saved[2]) == 4, saved
    assert not bpy.ops.physika.liquid_quality.poll()
    assert physika.liquid_domain(obj) == d
    try:
        physika.liquid_domain(obj, quality="Fast")
    except ValueError as exc:
        assert "Make the Fluid domain local" in str(exc), exc
    else:
        raise AssertionError("Changed nonlocal domain settings")
    assert (obj.get(quality.TAG), switches(d), systems(obj), d.resolution_max) == saved
    if obj.is_editable:
        assert physika.liquid_domain(obj, quality="Custom") == d
        assert (switches(d), systems(obj), d.resolution_max) == saved[1:]
print("PASS linked and library override domains kept intact", flush=True)
if work:
    work.cleanup()
print("PASS liquid quality", flush=True)
