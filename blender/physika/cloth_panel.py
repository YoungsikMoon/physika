# SPDX-License-Identifier: GPL-3.0-or-later
"""The Cloth panel's button, what stands under it, and the handlers of the bake."""
from pathlib import Path
import math
import time
import traceback

import blf
import bpy
from bpy.app.handlers import persistent

from . import cloth


def _marks(mark):
    """For what is asked in each frame, see cloth.having."""
    return lambda own, _: cloth.maybe.add(mark)


class PhysikaBake(bpy.types.PropertyGroup):
    """What we know of one bake, by the name that stands in its cache. See cloth.bake_of."""
    since: bpy.props.StringProperty(options={'HIDDEN'}) # behind the name: it came with another file, so it is another bake than one of that name here
    strange: bpy.props.BoolProperty(options={'HIDDEN'}) # Blender has computed in that cache since: what is there is the user's
    holder: bpy.props.StringProperty(options={'HIDDEN'}) # the object that was baked, see cloth.holder. A copy has all this, too, but not the bake
    called: bpy.props.StringProperty(options={'HIDDEN'}) # its name when the file was saved, as its number is another one in each session
    against: bpy.props.StringProperty(options={'HIDDEN'}) # the bakes of others that it met as they were
    inexact: bpy.props.StringProperty(options={'HIDDEN'}) # from which frame to which, how far it is pulled there, how many, see cloth.doubted
    caught: bpy.props.StringProperty(options={'HIDDEN'}) # what went through something from the first frame to the last, in words
    loose: bpy.props.StringProperty(options={'HIDDEN'}) # thin connections missed by the grid
    goes_on: bpy.props.StringProperty(options={'HIDDEN'}) # if it was stopped: how many objects, the frame, the metres in a unit
    kept: bpy.props.StringProperty(options={'HIDDEN'}) # what it can go on from, see cloth.Take.packed
    wish: bpy.props.StringProperty(options={'HIDDEN'}) # name and number that the user has given the cache while it waits, see cloth.wishes
    ends: bpy.props.IntProperty(options={'HIDDEN'}) # where the user's cache ends, if this bake had to make it longer, see cloth.GROWN


class PhysikaCloth(bpy.types.PropertyGroup):
    distance: bpy.props.BoolProperty(
        name="Blender's Distances", options=set(),
        description="Keep layers and bodies as far apart as the sliders under Collisions say. "
                    "Off: as far as the fabric is thick, .3 mm for cotton")
    baked: bpy.props.BoolProperty(options={'HIDDEN'}, update=_marks('baked')) # the modifier's bake is ours
    bakes: bpy.props.CollectionProperty(type=PhysikaBake, options={'HIDDEN'})
    cut_by: bpy.props.IntProperty(options={'HIDDEN'}) # which modifier is ours, see cloth.cuts
    cut_later: bpy.props.IntProperty(options={'HIDDEN'}) # Finer Cloth that was set before there was a Cloth modifier, see cloth.fitted
    finer: bpy.props.IntProperty(
        name="Finer Cloth", options=set(), min=0, max=4,
        description="Cut every edge of the mesh in half so many times, by a Subdivision modifier in front of the cloth. "
                    "Folds smaller than a face can't show. Mass, wind, pressure and pins stay what they are for the drawn mesh. Grey while there is a bake: Delete Bake, under Cache, comes first",
        get=lambda own: cloth.finer(own.id_data),
        set=lambda own, times: cloth.cut(own.id_data, times))
    edges: bpy.props.BoolProperty(options={'HIDDEN'}, update=_marks('edges')) # the user's Edges of a soft body is on, see cloth.sprung
    split_by: bpy.props.IntProperty(options={'HIDDEN'})
    weld_by: bpy.props.IntProperty(options={'HIDDEN'})
    tear: bpy.props.FloatProperty(
        name="Tear Strength", options=set(), min=0, soft_max=2000, unit='NONE', update=lambda own, _: cloth.tear(own.id_data),
        description="Load in newtons per metre at which the cloth tears along edges that are marked as sharp. 0: never. An "
                    "edge attribute physika_tear_strength has its own number for each. Adds an Edge Split modifier in front of the cloth and a Weld modifier behind it")
    live: bpy.props.BoolProperty(
        name="Compute while Playing", options=set(), update=_marks('live'),
        description="Play the timeline from the first frame and Physika computes the cloth as it goes, without a bake. "
                    "After a change it goes on from there, and anew from the first frame. Rendering takes the frames that are there")
    count: bpy.props.BoolProperty( # for tests, not in the panel
        name="Count Crossings", options=set(),
        description="After every frame look for faces that cut through cloth or a body, and say in how many frames there are any. "
                    "It changes nothing in the cloth and can take longer than the bake itself")


def told(frames, seconds, device, why, crossed=None, doubts=None, still=(), stay=(), caught=None, loose=()):
    counted = "" if crossed is None else f", {crossed or 'none'} with crossings"
    return f"{frames} {'frame' if frames == 1 else 'frames'} in {seconds:.1f} s" + (f" on {device}" if device else "") + counted + (f". {why[0].upper()}{why[1:]}" if why else "") + (
        f". {' and '.join(stay)} kept the earlier bake and did not feel this one" if stay else "") + (
        f". {cloth.inexact(doubts).partition('. ')[0]}{'' if still else '. The panel says where to look'}" if doubts else "") + (
        f". {cloth.stuck(still)}: move them apart there" if still else "") + (
        f". {cloth.loose_grid(loose)}" if loose else "") + (
        f". Hair caught in {len(caught)} {'frame' if len(caught) == 1 else 'frames'}. Check frame {max(caught, key=lambda f: caught[f][0])} for clipping" if caught else "")


def can(operator):
    """The last question of every button that computes: without a supported card it is grey and says why."""
    if text := cloth.missing():
        operator.poll_message_set(text)
    return not text


def unsaved():
    """Whoever closes Blender now is asked whether to save. Only a step of undo tells Blender so, here one where nothing is on the way."""
    if not bpy.data.is_dirty:
        bpy.ops.ed.undo_push(message="Bake with Physika")


class Baking:
    """What the buttons for cloth, solids and hair do. Not registered itself: Blender loses an operator when one that is made from it is registered."""

    timer = job = None
    rendered = 0. # when a render was last seen

    def bake(self, context):
        return cloth.bake(context.object, self.here)

    def start(self, context):
        return cloth.Job(context, context.object, self.here)

    def execute(self, context):
        try:
            got = self.bake(context)
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'WARNING' if got['why'] or got['doubts'] or got.get('still') or got.get('stay') or got.get('loose') else 'INFO'}, told(got['frames'], got['seconds'], got['device'], got['why'], got.get('crossed'), got['doubts'], got.get('still', ()), got.get('stay', ()), got.get('caught'), got.get('loose')))
        return {'FINISHED'}

    def invoke(self, context, event):
        if bpy.app.background:
            return self.execute(context)
        unsaved()
        try:
            self.job = self.start(context)
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        try:
            self.timer = context.window_manager.event_timer_add(.02 if cloth.cloth_fields.APART else .1, window=context.window)
            context.window_manager.modal_handler_add(self)
        except BaseException:
            self.cancel(context)
            raise
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        job = self.job
        if cloth.job is not job: # undo, another file or the end of Blender
            if job.new:
                self.report({'WARNING'}, "Redo has stopped the bake" if job.redone else "Undo has stopped the bake. Redo brings back what was done")
            return self.end(context, {'CANCELLED'})
        if bpy.app.is_job_running('RENDER'): # its thread reads the caches, and Esc is meant for it
            self.rendered = time.perf_counter()
            if job.take:
                job.answer()
                job.attend()
            return {'PASS_THROUGH'}
        if job.stopping: # Blender goes on while the step that it was in comes to its end
            job.take and job.attend()
            return {'PASS_THROUGH'} if job.working else self.finish(context, "Stopped. ")
        reading = job.reader is not None
        if event.type != 'TIMER':
            job.used = time.perf_counter()
        if event.type == 'ESC' and event.value == 'PRESS':
            if event.is_repeat or time.perf_counter() < self.rendered + .5: # the one that has just ended a render, before it came here
                return {'PASS_THROUGH'}
            job.halt()
            return {'RUNNING_MODAL'}
        if event.type == 'TIMER':
            try:
                reading = job.look(.08)
                if not reading:
                    if job.playbacks[0].shows is None and job.take.done > job.lent:
                        unsaved()
                    job.tell()
                    job.attend()
            except Exception as exc: # whatever it is: Blender drops a button that raises, and nobody would end the job
                if not isinstance(exc, (ValueError, RuntimeError, OSError)):
                    traceback.print_exc()
                text = cloth.ending(exc)
                job.take and setattr(job.take, 'wrong', job.take.wrong or text)
                if not job.take:
                    self.report({'ERROR'}, text)
                return self.finish(context, "")
            if (now := time.perf_counter()) > job.drawn + .1:
                job.drawn = now
                for area in context.screen.areas:
                    area.tag_redraw()
            if job.take and not job.working:
                return self.finish(context, "")
        # While the scene is read the timeline runs through it: nothing may be changed.
        return {'RUNNING_MODAL'} if reading else {'PASS_THROUGH'}

    def finish(self, context, say):
        take = self.job.take
        try:
            self.job.finish()
        except cloth.Refused as exc:
            self.report({'WARNING'}, str(exc))
            return self.end(context, {'CANCELLED'})
        except Exception as exc:
            self.report({'ERROR'}, str(exc) or type(exc).__name__)
            return self.end(context, {'FINISHED'} if self.job.new else {'CANCELLED'})
        if self.job.kept:
            self.report({'WARNING'}, f"{say}{cloth.STILL}. Delete it first to keep a part of a new one")
        elif take:
            device, why = take.device()
            self.report({'WARNING' if why or take.doubts() or take.still or self.job.stay or take.loose else 'INFO'}, say + told(take.done - take.first + 1, take.seconds, device, why, take.crossed, take.doubts(), take.still, self.job.stay, take.caught, take.loose))
        return self.end(context, {'FINISHED'} if self.job.new else {'CANCELLED'})

    def cancel(self, context):
        """The window is closed, or Blender."""
        try:
            self.job.finish()
        except Exception as exc: # nobody is left to hear it
            print('Physika:', exc)
        self.end(context, None)

    def end(self, context, result):
        if self.timer:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        return result


class PHYSIKA_OT_bake_cloth(Baking, bpy.types.Operator):
    bl_idname = "physika.bake_cloth"
    bl_label = "Bake with Physika"
    bl_description = "Compute this Cloth modifier with Physika. The frames go into the modifier's own cache"
    bl_options = {'REGISTER', 'UNDO'}

    here: bpy.props.BoolProperty(name="From This Frame", options={'SKIP_SAVE'},
                                 description="Keep the frames up to the current one and go on from it with the present settings")

    @classmethod
    def poll(cls, context):
        return cloth.job is None and cloth.modifier(context.object) is not None and can(cls)


def _asked(what, obj):
    try:
        return what(obj) or 0
    except (ValueError, RuntimeError, OSError): # the bake will say what is wrong
        return 0


class PHYSIKA_OT_finer_cloth(bpy.types.Operator):
    bl_idname = "physika.finer_cloth"
    bl_label = "Subdivide"
    bl_description = "Set Finer Cloth so that folds look round. It takes longer to compute"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return cloth.job is None and cloth.modifier(context.object) is not None and context.mode == 'OBJECT'

    def execute(self, context):
        obj = context.object
        if (times := _asked(cloth.advice, obj)) <= obj.physika_cloth.finer:
            return {'CANCELLED'}
        obj.physika_cloth.finer = times
        return {'FINISHED'}


def _full(obj):
    """The Pressure with which a cushion looks filled, where the one that is set doesn't carry it, else 0. With what just carries it, it
    is as thick as it is drawn; with twice as much a flat box of cotton .8 m wide stands 21 cm high, whether its faces are 4 cm or 2."""
    return math.ceil(2 * _asked(cloth.lift, obj))


class PHYSIKA_OT_lift_cloth(bpy.types.Operator):
    bl_idname = "physika.lift_cloth"
    bl_label = "Set Pressure"
    bl_description = "Set the Pressure that fills this cushion"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return cloth.job is None and (mod := cloth.modifier(context.object)) is not None and not mod.point_cache.is_baked

    def execute(self, context):
        if not (full := _full(context.object)):
            return {'CANCELLED'}
        cloth.modifier(context.object).settings.uniform_pressure_force = full
        return {'FINISHED'}


def progress(layout, job):
    done = job.take.done if job.take else 0
    first, last = job.first, job.last
    layout.active = True # as in buttons()
    layout.progress(factor=max(0, done - first + 1) / (last - first + 1),
                    text="Stopping" if job.stopping else f"Reading the scene, frame {job.next}" if job.reader else
                         f"Frame {done} of {last}, Esc stops")
    if job.take and cloth.library().preparing(): # a card or driver that the library brings no code for
        says(layout, "Preparing the graphics card, only the first time")
    device, why = job.take.device() if job.take else ('', '')
    if device:
        says(layout, f"On {device}" + (f": {why}" if why else ""), 'NONE')
    if job.take and job.take.still: # nobody should wait for the end of such a bake
        says(layout, f"{cloth.stuck(job.take.still)}. Until it comes free this can take long. Esc stops: then move them apart there", 'ERROR')
    elif job.take and (doubts := job.take.doubts()): # nor of this one
        says(layout, cloth.inexact(doubts), 'ERROR')


def trouble(layout):
    """Why the button is grey, above it."""
    if text := cloth.missing():
        says(layout, text, 'ERROR')


def lively(layout, context, obj):
    """How it goes while the timeline plays."""
    if obj.physika_cloth.live:
        this = next((k for k in cloth.lives if obj in k.objs), None)
        if not bpy.data.filepath:
            says(layout, "Save the file first, then play")
        elif this and this.wrong:
            says(layout, this.wrong, 'ERROR')
        elif this and this.waits:
            says(layout, this.waits)
        elif this and this.take:
            says(layout, f"Computed to frame {this.take.done}, on {this.take.device()[0] or 'the way'}", 'NONE')
        if context.scene.sync_mode == 'FRAME_DROP':
            says(layout, "Playback drops frames. Set it to Play Every Frame", 'ERROR')


def buttons(layout, context, obj, mod, bake):
    """What everybody sees first."""
    cloth.sprung_soon()
    layout.active = True # Blender greys its panel once there is a bake, and with it our buttons, which are to be pressed then, too
    layout.operator(bake).here = False
    c = mod.point_cache
    if found := cloth.resumable(obj, mod):
        layout.operator(bake, text=f"Go On from Frame {found[0]}").here = True
    if note := cloth.kept(c):
        says(layout, note)
    if c.is_baked and obj.is_editable and not (cloth.playing or cloth.bake_of(c)):
        says(layout, "This bake isn't Physika's and stays. A new one goes into a cache of its own, in the list under Cache", 'LOCKED')
    if cloth.bake_of(c) and (end := cloth.reach(c)) < c.frame_end:
        says(layout, f"Stopped at frame {end} of {c.frame_end}")
    if note := cloth.doubted(c):
        says(layout, note, 'ERROR')
    if not found and (new := cloth.joined(obj, mod)):
        says(layout, f"No Go On: {', '.join(new)} was not in this bake")
    if others := [o.name for o in cloth.together(context, obj) if o != obj]:
        says(layout, f"Baked together with {', '.join(others)}", 'LINKED')
    if names := [o.name for o in cloth.staying(context, obj)]:
        what, all_ = ("keeps its bake and doesn't", 'both') if len(names) == 1 else ("keep their bakes and don't", 'all')
        says(layout, f"{' and '.join(names)} {what} feel this one. To let {all_} move, use Delete Bake there, too", 'LOCKED')


ROOM = 184 # units that a line has beside its icon where the Properties are as wide as Blender opens them, 244


def says(layout, text, icon='INFO'):
    """A sentence, in as many lines as the panel's width asks for: what doesn't fit Blender cuts out of the middle."""
    ui, region = bpy.context.preferences, bpy.context.region
    unit = ui.system.ui_scale or 1 # 0 without a window
    wide = region.width / unit - 244 if region and region.type == 'WINDOW' and bpy.context.area and bpy.context.area.type == 'PROPERTIES' else 0
    room = max(80, ROOM + wide + 20 * (icon == 'NONE')) * unit
    blf.size(0, ui.ui_styles[0].widget.points * unit)
    lines = []
    for word in text.split():
        if lines and blf.dimensions(0, f'{lines[-1]} {word}')[0] <= room:
            lines[-1] += ' ' + word
        else:
            lines.append(word)
    column = layout.column(align=True)
    for i, line in enumerate(lines):
        column.label(text=line, icon='BLANK1' if i and icon != 'NONE' else icon)


def more(layout, context, obj, notes):
    """What is set but does nothing here, by name, and below it all the rest, closed at first: a column for more settings, or None."""
    lively(layout, context, obj)
    notes = list(notes)
    if names := [n.partition(':')[0] for n in notes if not n.endswith('always on')]: # those are off in everything new
        says(layout, f"Not used as in Blender: {', '.join(names)}")
    header, body = layout.panel("physika_more", default_closed=True)
    header.label(text="Physika")
    if body is None:
        return None
    column = body.column()
    column.use_property_split = False # or their names are cut off
    for name in 'live', 'distance':
        column.prop(obj.physika_cloth, name)
    column = body.column()
    column.use_property_split = True
    for note in notes:
        says(body, note)
    return column


def draw(self, context):
    layout, obj = self.layout, context.object
    mod = cloth.modifier(obj)
    if mod is None:
        return
    trouble(layout)
    if cloth.outlived(obj): # Blender tells nobody of Delete Bake, but draws anew
        cloth.restack_soon([obj])
    job = cloth.job
    if job and obj in job.objs:
        progress(layout, job)
        return
    buttons(layout, context, obj, mod, "physika.bake_cloth")
    own, free = obj.physika_cloth, not mod.point_cache.is_baked
    column = layout.column()
    column.use_property_split, column.enabled = True, free
    column.prop(own, 'finer')
    if free and (times := _asked(cloth.advice, obj) - own.finer) > 0: # with a bake it couldn't be followed
        column = layout.column(align=True) # one under the other: side by side the words are cut off
        says(column, "The mesh is coarse, folds will look angular")
        column.operator("physika.finer_cloth", text=f"Subdivide {('Once', 'Twice', '3 Times', '4 Times')[times - 1]}" + (" More" if own.finer else ""))
    if free and (full := _full(obj)):
        column = layout.column(align=True)
        says(column, f"Pressure {mod.settings.uniform_pressure_force:.3g} can't carry this cloth, it goes flat. About {full} fills it: the finer a mesh, the heavier, as in Blender")
        column.operator("physika.lift_cloth", text=f"Set Pressure to {full}")
    if column := more(layout, context, obj, cloth.notes(mod)):
        row = column.row()
        row.enabled = free
        row.prop(own, 'tear')


@persistent
def _stop(*_):
    cloth.stop()


@persistent
def _undo(*_):
    """What is done of a bake becomes a step itself, or undo would take it away and redo not bring it back."""
    job = cloth.job
    cloth.stop()
    if job and job.new:
        bpy.ops.ed.undo_push(message="Bake with Physika")


@persistent
def _redo(*_):
    """No step here: one more would delete those of the user that redo is about to bring back."""
    if cloth.job:
        cloth.job.redone = True
    cloth.stop()


@persistent
def _undone(*_):
    cloth.prune()
    cloth.maybe.update(cloth.MARKS)
    cloth.all_sprung() if bpy.app.background else cloth.sprung_soon()


@persistent
def _forget(*_):
    cloth.forget()


@persistent
def _before_save(*_):
    cloth.before_save()


@persistent
def _after_save(path='', *_):
    cloth.after_save(path)


@persistent
def _not_saved(*_):
    cloth.after_save(saved=False)


@persistent
def _opened(*_):
    cloth.opened()


@persistent
def _play(*_):
    cloth.play()


@persistent
def _rest(*_):
    cloth.rest()


@persistent
def _moved(scene, graph=None):
    cloth.moved(scene, graph)


@persistent
def _edited(scene, graph=None):
    if graph:
        cloth.edited(scene, graph)


@persistent
def _came(imported, *_):
    cloth.came(imported.import_items)


@persistent
def _render_starts(*_):
    cloth.render()


@persistent
def _pictured(scene, *_):
    cloth.pictured(scene)


@persistent
def _comes(scene, *_):
    cloth.comes(scene)


classes = PhysikaBake, PhysikaCloth, PHYSIKA_OT_bake_cloth, PHYSIKA_OT_finer_cloth, PHYSIKA_OT_lift_cloth
presets = str(Path(__file__).parent) # the folder that "presets" is in


def _handlers():
    h = bpy.app.handlers
    yield from ((h.load_pre, _forget), (h.load_post, _opened), (h.save_pre, _before_save), (h.save_post, _after_save), (h.undo_pre, _undo), (h.redo_pre, _redo),
                (h.undo_post, _undone), (h.redo_post, _undone), (h.blend_import_post, _came))
    yield from ((h.animation_playback_pre, _play), (h.animation_playback_post, _rest), (h.frame_change_post, _moved), (h.depsgraph_update_post, _edited),
                (h.render_init, _render_starts), (h.render_pre, _pictured), (h.frame_change_pre, _comes))
    if hasattr(h, "save_post_fail"):
        yield h.save_post_fail, _not_saved
    if hasattr(h, "exit_pre"):
        yield h.exit_pre, _stop


def register():
    cloth.maybe.update(cloth.MARKS)
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Object.physika_cloth = bpy.props.PointerProperty(type=PhysikaCloth)
    if hasattr(bpy.types, "PHYSICS_PT_cloth"):
        bpy.types.PHYSICS_PT_cloth.append(draw)
    if hasattr(bpy.utils, "register_preset_path"):
        bpy.utils.register_preset_path(presets)
    for handlers, f in _handlers():
        handlers.append(f)


def unregister():
    cloth.forget()
    cloth.all_sprung(False)
    for handlers, f in _handlers():
        handlers.remove(f)
    if hasattr(bpy.utils, "unregister_preset_path"):
        bpy.utils.unregister_preset_path(presets)
    if hasattr(bpy.types, "PHYSICS_PT_cloth"):
        bpy.types.PHYSICS_PT_cloth.remove(draw)
    del bpy.types.Object.physika_cloth
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
