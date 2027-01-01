# SPDX-License-Identifier: GPL-3.0-or-later
"""One-shot presets and the liquid bake forecast shown above Bake."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
import json
import math
import platform
from pathlib import Path
import subprocess
import time

import bpy
from bpy.app.handlers import persistent
from mathutils import Vector

from . import manta_liquid as water

# The initial reservation includes spare marker, contact and pressure space.
# L4 peak / reservation in MiB: mill 288 2345/2710, gate at 7, 5, 3.5 mm
# 2252/2864, 5394/7394, 15397/21024. Round the largest ratio up to a tenth.
PEAK_FRACTION = .9
AUTOMATIC = (2., 1, 4)
FILM_STEPS = AUTOMATIC
LEVELS = {
    "Fast": (200, AUTOMATIC, 3, 1),
    "Standard": (288, AUTOMATIC, 3, 2),
    "Film": (400, FILM_STEPS, 4, 2),
}
WHITEWATER = "Standard and Film turn on Spray, Foam and Bubbles, and Fast turns them off."
ITEMS = [(name, name, f"{count} divisions, {samples} surface samples per axis. {WHITEWATER}")
         for name, (count, _, samples, _) in LEVELS.items()] + [
    ("Custom", "Custom", "Keep the current liquid settings")]
TAG = "physika_liquid_quality"


def fields(level):
    divisions, (cfl, low, high), samples, smooth = LEVELS[level]
    return dict(resolution_max=divisions, use_adaptive_timesteps=True, cfl_condition=cfl,
                timesteps_min=low, timesteps_max=high, mesh_scale=samples,
                mesh_particle_radius=2., mesh_smoothen_pos=smooth, mesh_smoothen_neg=smooth,
                **dict.fromkeys(water.SECONDARY, level != "Fast"))


def modifier(obj):
    return next((m for m in obj.modifiers if m.type == "FLUID" and m.fluid_type == "DOMAIN"
                 and m.domain_settings and m.domain_settings.domain_type == "LIQUID"), None)


def selected(obj, mod):
    # Never infer a selection from settings in an imported file.
    tag = obj.get(TAG)
    for name in LEVELS:
        if tag == f"{mod.persistent_uid}:{name}" and all(
                getattr(mod.domain_settings, k) == v for k, v in fields(name).items()):
            return name
    return "Custom"


def editable(obj):
    # Override resync loses the fluid particle-system settings even on
    # a locally added Fluid modifier.
    return obj.is_editable and obj.override_library is None


def level(obj, quality):
    name = str(quality).title()
    if name not in (*LEVELS, "Custom"):
        raise ValueError("Choose Fast, Standard, Film or Custom.")
    if not (obj.is_editable if name == "Custom" else editable(obj)):
        raise ValueError("Make the Fluid domain local before changing quality.")
    return name


def choose(obj, mod, quality):
    name = level(obj, quality)
    if name == "Custom":
        if TAG in obj:
            del obj[TAG]
        return
    d = mod.domain_settings
    for key, value in fields(name).items():
        if getattr(d, key) != value:
            setattr(d, key, value)
    obj[TAG] = f"{mod.persistent_uid}:{name}"


@contextmanager
def for_bake(obj, quality):
    # Apply Blender's particle callbacks only after playback commits.
    mod = modifier(obj)
    if not mod:
        raise ValueError("Quality needs a liquid domain.")
    name = level(obj, quality)
    try:
        yield fields(name) if name in LEVELS else None
    except Exception as exc:
        if getattr(exc, "kept", False):
            choose(obj, mod, name)
        raise
    choose(obj, mod, name)


def liquid_domain(obj, *, quality=None):
    """Create a Standard domain on a cage, or edit an existing domain only on request."""
    if obj is None or obj.type != "MESH":
        raise ValueError("Select a box mesh for the liquid domain.")
    mod = modifier(obj)
    if mod is None:
        if not editable(obj):
            raise ValueError("Make the Fluid domain local before changing quality.")
        if any(m.type == "FLUID" for m in obj.modifiers):
            raise ValueError("This mesh already has a different Fluid modifier.")
        mod = obj.modifiers.new("Liquid", "FLUID")
        try:
            # Physika reads the cage directly. Avoid allocating a second,
            # dense Mantaflow grid on selection or undo.
            mod.show_viewport = mod.show_render = False
            mod.fluid_type = "DOMAIN"
            mod.domain_settings.domain_type = "LIQUID"
            choose(obj, mod, "Standard" if quality is None else quality)
        except Exception:
            obj.modifiers.remove(mod)
            raise
    elif quality is not None:
        choose(obj, mod, quality)
    return mod.domain_settings


class PHYSIKA_OT_liquid_domain(bpy.types.Operator):
    bl_idname = "physika.liquid_domain"
    bl_label = "Add Liquid Domain"
    bl_description = "Use this box as a Physika liquid domain at Standard quality"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (obj is not None and obj.type == "MESH" and editable(obj) and obj.mode == "OBJECT"
                and not any(m.type == "FLUID" for m in obj.modifiers))

    def execute(self, context):
        liquid_domain(context.object)
        return {"FINISHED"}


class PHYSIKA_OT_liquid_quality(bpy.types.Operator):
    bl_idname = "physika.liquid_quality"
    bl_label = "Liquid Quality"
    bl_description = WHITEWATER
    bl_options = {"UNDO"}

    quality: bpy.props.EnumProperty(name="Quality", items=ITEMS)

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj is not None and editable(obj) and modifier(obj) is not None

    def execute(self, context):
        obj = context.object
        choose(obj, modifier(obj), self.quality)
        return {"FINISHED"}


def draw_add(self, context):
    if PHYSIKA_OT_liquid_domain.poll(context):
        self.layout.operator("physika.liquid_domain", icon="MOD_FLUIDSIM")


def inputs(d, flows, boxes, inspect_at=None):
    """Clip again at each cell width. Closed sides reserve a layer of cells."""
    rows = {}
    def add(name, h, boxes, secondary):
        if .0001 <= h <= 1 and any(b["behavior"] != "OUTFLOW" for b in boxes):
            rows[name] = dict(voxel=h, boxes=boxes, viscosity=d["viscosity"],
                              apic=int(d["simulation_method"] == "APIC"), secondary=secondary)
    secondary = water.secondary_types(d)
    divisions = d["resolution_max"]
    add("current", d["voxel"], boxes, secondary)
    if flows is None:
        return rows
    for name, (count, *_) in LEVELS.items():
        preset = fields(name)
        types = water.secondary_types(preset)
        if count > divisions or (count == divisions and (types or not secondary)):
            continue
        if inspect_at:
            candidate = inspect_at(preset)
            if candidate["blockers"]:
                continue
            settings, sources = candidate["domain"], candidate["flows"]
        else:
            settings = dict(d, voxel=d["voxel"] * divisions / count)
            sources = flows
        add(name, settings["voxel"], water.clipped(settings, sources)[2], types)
    return rows


def query(engine, payload):
    # No Blender calls here. An interactive redraw must never wait for a driver.
    try:
        result = subprocess.run([engine, "--liquid-plan"], input=payload, capture_output=True,
                                timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            # Vulkan and Metal both report gpu.absent explicitly.
            # Generic driver errors can also mean a temporary shortage.
            for line in result.stderr.splitlines():
                if line.startswith(b"ERROR {"):
                    code = json.loads(line[6:]).get("code")
                    if code == "gpu.absent":
                        return dict(levels={}, warning="No usable graphics card found")
            return None
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def size(n):
    return f"{n/2**30:.2f} GiB" if n >= 2**30 else f"{math.ceil(n/2**20)} MiB"


def kept_size(n):
    return f"{math.ceil(n/1024)} KiB" if n < 2**20 else size(n)


def forecast(plan, certain):
    """Only the initial charge can rule out a bake. Later spreading can grow it."""
    if plan and plan.get("warning"):
        # Device support is independent of the size or shape of the sources.
        return dict(line=plan["warning"], warning=plan["warning"], blocked=True, offer=None)
    if not plan or "current" not in plan["levels"]:
        return dict(memory="graphics memory unknown", warning="Check liquid sources and GPU limits.", blocked=False)
    current = plan["levels"]["current"]
    def excess(row):
        if "error" in row:
            return row["error"]
        for label, requirement, limit in (("Buffer", "largest", "binding"), ("GPU", "bytes", "budget")):
            if row[requirement] > plan[limit]:
                return f"{label} needs {size(row[requirement])}, limit {size(plan[limit])}."
        return ""
    warning = excess(current)
    blocked = bool(warning and certain)
    offer = None
    if warning:
        offer = next((key for key in reversed(LEVELS)
                      if key in plan["levels"] and not excess(plan["levels"][key])), None)
        if not certain:
            warning = "Estimate only. " + warning
    elif not certain:
        warning = "Approximate source bounds. Checked again at Bake."
    elif max(current["bytes"]/plan["budget"], current["largest"]/plan["binding"]) >= .8:
        warning = "Little room for spreading water or spray."
    memory = "over the liquid limit"
    if "bytes" in current:
        # This is an estimate for people. The admission check above still
        # needs the entire reservation, including unused space.
        gb = math.ceil(current["bytes"] * PEAK_FRACTION / 1e8) / 10
        memory = f"needs about {gb:.1f} GB of graphics memory"
    return dict(memory=memory, warning=warning, blocked=blocked, offer=offer)


def history_key(context, domain, d, plan, row):
    # Store timings outside .blend files. A copied shot must not bring a
    # different machine's prediction with it.
    scene = context.scene
    signature = [platform.node(), plan["identity"], plan["build"], bpy.data.filepath, scene.name,
                 domain.name, scene.render.fps, scene.render.fps_base, list(scene.gravity),
                 d, row]
    return sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def history(key):
    return Path(bpy.utils.user_resource("CONFIG")) / "physika" / "liquid" / key


@lru_cache(maxsize=32)
def measured(key):
    try:
        seconds = float(history(key).read_text())
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    except (ValueError, OSError):
        pass


def duration(d, key):
    seconds = measured(key) if key else None
    if seconds:
        if seconds < 60:
            return f"about {max(1, round(seconds))} s"
        if seconds < 3600:
            return f"about {round(seconds/60)} min"
        return f"about {seconds/3600:.1f} h"
    work = (d["resolution_max"] / LEVELS["Standard"][0])**4
    if d["use_adaptive_timesteps"] and d["cfl_condition"] > 0:
        work *= max(1, min(d["timesteps_max"], 2/d["cfl_condition"]))
    # Standard includes the whitewater passes and output. The boat solve
    # took 105 s with them off and 170 s with them on.
    if not water.secondary_types(d):
        work /= 1.5
    if work == 1:
        return ""
    if work < 1:
        return f"about {work:.0%} of Standard time" if work >= .01 else "under 1% of Standard time"
    if work >= 3:
        return f"about {round(work)}× as long as Standard"
    return f"about {work:.2g}× as long as Standard"


def cell_size(d):
    mm = 1000 * d["voxel"]
    return "Cell size " + (f"{mm:.1f}" if mm >= 1 else f"{mm:.2g}") + " mm"


def summary(context, domain, d, rows, plan, certain):
    estimate = forecast(plan, certain)
    if "line" in estimate:
        return estimate, None
    key = history_key(context, domain, d, plan, rows["current"]) if certain and plan and "current" in rows else None
    estimate["line"] = " · ".join(filter(None, (cell_size(d), estimate["memory"], duration(d, key))))
    return estimate, key


def before_bake(context, domain, engine, report, path, boxes):
    d = report["domain"]
    rows = inputs(d, None, boxes)
    plan = query(engine, json.dumps(rows).encode())
    estimate, key = summary(context, domain, d, rows, plan, True)
    if estimate["blocked"] and not plan.get("warning") and editable(domain):
        def inspect_at(preset):
            # Resample each source. A thin mesh can vanish on a coarser grid.
            return water.inspect_domain(context, domain, liquid_fields=preset)
        options = inputs(d, report["flows"], boxes, inspect_at)
        if len(options) > 1:
            alternative = query(engine, json.dumps(options).encode())
            if alternative:
                estimate["offer"] = forecast(alternative, True)["offer"]
    report["forecast"] = estimate
    if plan and "identity" in plan:
        report["device_identity"] = plan["identity"]
    if estimate["blocked"]:
        message = estimate["warning"]
        if estimate["offer"]:
            message += f' Try {estimate["offer"]}.'
        report["blockers"].append(dict(object=domain.name, property="resolution_max", remedy=message))
        water.write_report(report, path)
        raise ValueError(f"{message} See {path}")
    if estimate["warning"]:
        report.setdefault("warnings", []).append(estimate["warning"])
    return key, time.monotonic()


def finished(started):
    key, start = started
    if key:
        try:
            path = history(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(time.monotonic() - start))
            measured.cache_clear()
        except OSError:
            pass  # A read-only profile must not lose a completed bake.


# Keep only the latest panel request. Scrubbing a control must not queue
# a device query per mouse event. The worker receives immutable bytes only.
_pool = _future = _pending = None
_previews = {}
_sources = {}


@persistent
def forget(*_):
    _sources.clear()


def edited(graph):
    # A new flow can be added to any mesh. Collection membership and
    # visibility also affect the view layer, even without a geometry edit.
    if _sources and any(graph.id_type_updated(kind) for kind in ("OBJECT", "MESH", "COLLECTION", "SCENE")):
        forget()


def _poll():
    global _future, _pending, _pool
    if _future:
        key, job = _future
        if not job.done():
            return .1
        _future = None
        if len(_previews) >= 8:
            _previews.pop(next(iter(_previews)))
        _previews[key] = job.result()
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "PROPERTIES":
                    area.tag_redraw()
    if _pending:
        engine, payload = _pending
        _pending = None
        if not _pool:
            _pool = ThreadPoolExecutor(max_workers=1)
        _future = (engine, payload), _pool.submit(query, engine, payload)
        return .1


def stop():
    global _pool, _pending, _future
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
    if _pool:
        _pool.shutdown()
    _pool = _pending = _future = None
    _previews.clear()
    forget()


def source_plan(context, obj, settings, d):
    from .manta_import import Translation, _liquid_box, collection_members
    certain = not (obj.animation_data or obj.parent or obj.constraints)
    flows = []
    members = collection_members(settings.fluid_group)
    for source in sorted(context.view_layer.objects, key=lambda o: o.name_full):
        if members is not None and source.original.session_uid not in members:
            continue
        for m in source.modifiers:
            if m.type != "FLUID" or m.fluid_type != "FLOW" or not m.show_viewport:
                continue
            f = m.flow_settings
            if not f or not f.use_inflow:
                continue
            pts = [source.matrix_world @ Vector(v) for v in source.bound_box]
            lo, hi = ([fn(v[i] for v in pts) for i in range(3)] for fn in (min, max))
            if (source.type != "MESH" or not _liquid_box(source.data)
                    or source.animation_data or source.parent or source.constraints or source.data.shape_keys
                    or len(source.modifiers) != 1 or m.show_viewport != m.show_render
                    or not all(all(x in (a,b) for x,a,b in zip(point,lo,hi)) for point in pts)):
                certain = False
            velocity, behavior = water.flow_box(f)
            box = dict(center=[(a+b)/2 for a,b in zip(lo,hi)], size=[b-a for a,b in zip(lo,hi)],
                       velocity=velocity, behavior=behavior)
            flows.append(dict(use_inflow=True, flow_behavior=f.flow_behavior, boxes=[box]))
    def inspect_at(preset):
        report = Translation(None)
        domain = report.domain(obj, settings, liquid_fields=preset)
        return dict(domain=domain, blockers=report.blockers, flows=flows)

    rows = inputs(d, flows if editable(obj) else None, water.clipped(d, flows)[2], inspect_at)
    return rows, json.dumps(rows).encode(), certain


def preview(context, obj, mod):
    from . import executable
    from .manta_import import Translation
    # Read the small set of editable values directly. A preset can be
    # applied before Blender delivers the next graph update.
    settings = mod.domain_settings
    d = Translation(None).domain(obj, settings)
    if not d.get("voxel"):
        return dict(warning="Check the domain box.", blocked=False)
    # Cache plain values only. Blender may replace every RNA object on
    # undo. Include the view layer for panels pinned in different windows.
    scene = context.scene
    group = settings.fluid_group
    slot = (scene.session_uid, context.view_layer.as_pointer(), obj.session_uid, mod.persistent_uid)
    stamp = (scene.frame_current_final, group.session_uid if group else None, d)
    cached = _sources.get(slot)
    if not cached or cached[0] != stamp:
        if len(_sources) >= 8:
            _sources.clear()
        cached = _sources[slot] = stamp, source_plan(context, obj, settings, d)
    rows, payload, certain = cached[1]
    global _pending
    try:
        key = executable(), payload
    except (OSError, RuntimeError):
        return summary(context, obj, d, rows, None, False)[0]
    if key not in _previews:
        if not _future or _future[0] != key:
            _pending = key
        if not bpy.app.timers.is_registered(_poll):
            bpy.app.timers.register(_poll, first_interval=.15)
        return dict(line=f"{cell_size(d)} · checking graphics memory…", blocked=False)
    return summary(context, obj, d, rows, _previews[key], certain)[0]


def draw(layout, context, mod):
    row = layout.split(factor=.39)
    label = row.row()
    label.alignment = "RIGHT"
    label.label(text="Quality")
    row.operator_menu_enum("physika.liquid_quality", "quality", text=selected(context.object, mod))
    state = preview(context, context.object, mod)
    from .cloth_panel import says
    if state.get("line") and state["line"] != state.get("warning"):
        says(layout, state["line"], 'NONE')
    if state.get("warning"):
        says(layout, state["warning"], 'ERROR' if state["blocked"] else 'INFO')
    if state.get("offer"):
        name = state["offer"]
        layout.operator("physika.liquid_quality", text=f"Use {name}").quality = name
    from . import liquid_objects, liquid_recovery, active_bake
    if getattr(active_bake, "domain", None) == context.object:
        layout.progress(factor=active_bake.completed / (active_bake.last-active_bake.first+1),
                        text="Baking · Esc to cancel")
    else:
        stop = next((o.get("physika_incomplete") for o in liquid_objects(context.scene)
                     if o.get("physika_domain") == context.object and o.get("physika_first")), None)
        if stop is not None:
            says(layout, f"Incomplete at frame {stop}. Bake again to continue.", 'ERROR')
        if amount := liquid_recovery.pending(context.scene, context.object):
            says(layout, f"Kept liquid take · {kept_size(amount)}. Clear removes it.", 'INFO')
            if stop is None:
                if liquid_recovery.protected(context.scene, context.object):
                    says(layout, "Complete bake still playing. Bake again to continue the interrupted take.", 'INFO')
                else:
                    says(layout, "Interrupted bake. Show finished frames or bake again to continue.", 'ERROR')
                layout.operator("physika.recover_liquid")
    bake = layout.row()
    bake.enabled = not state["blocked"]
    bake.operator("physika.bake_gas")
