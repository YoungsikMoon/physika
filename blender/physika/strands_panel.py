# SPDX-License-Identifier: GPL-3.0-or-later
"""The button in the Hair Dynamics panel and what stands under it, and the same for Curves."""
import bpy

from . import cloth, cloth_panel, strands, strands_curves
from .physika_fibres import FIBRES, RUB


class Fibre:
    fibre: bpy.props.EnumProperty(
        name="Fibre", options=set(), default='human',
        items=[(k, f['name'], f"{f['diameter'] * 1e6:.0f} micrometres thick") for k, f in FIBRES.items()],
        description="What one hair is: its thickness, stiffness and weight as measured. The sliders below that are not at Blender's default multiply these")
    diameter: bpy.props.FloatProperty(
        name="Thickness (µm)", options=set(), min=0, soft_max=300, precision=0,
        description="Thickness of one hair in micrometres. Thicker hair is stiffer and heavier. 0: that of the fibre")
    hold: bpy.props.FloatProperty(
        name="Hold Groom", options=set(), min=0, max=1, default=1, subtype='FACTOR',
        description="At 1, locks stiffen to hold their shape under their own weight. At 0, hair can sag under gravity. Uncombed particle hair always uses 0")
    cling: bpy.props.FloatProperty(
        name="Hold Together", options=set(), min=0, soft_max=20, default=RUB['cling'],
        description="How much hairs that lie on each other move as one. More: hairspray and wool. 0: freshly washed")
    friction: bpy.props.FloatProperty(name="Hair on Hair", options=set(), min=0, soft_max=1, default=RUB['friction'], description="Friction between hairs")
    grip: bpy.props.FloatProperty(name="Hair on Bodies", options=set(), min=0, soft_max=1, default=RUB['grip'], description="Friction between hair and skin or another body")
    damping: bpy.props.FloatProperty(
        name="Bending Loss", options=set(), min=0, soft_max=.05, default=RUB['damping'], precision=4,
        description="Seconds. How fast a hair stops to swing by itself. The air does most of it")
    gap: bpy.props.FloatProperty(
        name="Distance", options=set(), min=0, soft_max=.02, default=0, precision=4, unit='LENGTH',
        description="How far hair stays from skin and bodies. Hair that was combed closer may stay as close. 0: one millimetre")
    skin: bpy.props.BoolProperty(name="Meet Own Skin", options=set(), default=True, description="Hair lies on the mesh that it grows from. When that moves violently, some hair can still go into it")
    clock: bpy.props.BoolProperty(
        name="Blender's Clock", options=set(),
        description="Let 1/31.6 s pass in every frame, whatever the frame rate, as Blender's hair does: slow motion at 24 fps. Off: a second is a second")


class PhysikaHair(Fibre, bpy.types.PropertyGroup):
    """Beside the sliders of Hair Dynamics."""


class PhysikaCurves(Fibre, bpy.types.PropertyGroup):
    """With what those sliders say for particle hair."""
    speed: bpy.props.FloatProperty(name="Speed", options=set(), min=.001, soft_max=2, default=1, description="How fast time passes for the hair")
    gravity: bpy.props.FloatProperty(name="Gravity", options=set(), soft_min=0, soft_max=1, default=1, description="How much of the scene's gravity the hair feels")
    air: bpy.props.FloatProperty(name="Air", options=set(), min=0, soft_max=10, default=1, description="How much the air slows the hair and the wind moves it. 1: as real air does")
    bodies: bpy.props.PointerProperty(name="Bodies", type=bpy.types.Collection, description="Only objects of this collection stop the hair. Empty: all that have Collision")
    range: bpy.props.BoolProperty(name="Own Frames", options=set(), description="Bake other frames than the scene's")
    start: bpy.props.IntProperty(name="Start", options=set(), default=1, min=0)
    end: bpy.props.IntProperty(name="End", options=set(), default=250, min=1)
    disk: bpy.props.BoolProperty(name="Disk Cache", options=set(), description="Keep the frames in a folder next to the file, not in the file")


def _system(context):
    """The hair system whose panel is shown, with its modifier."""
    return strands.selected(context.object, getattr(context, 'particle_system', None))


class PHYSIKA_OT_bake_strands(cloth_panel.Baking, bpy.types.Operator):
    bl_idname = "physika.bake_strands"
    bl_label = "Bake with Physika"
    bl_description = "Compute this hair or fur with Physika. The frames go into its own cache. A preview: how it moves can still change"
    bl_options = {'REGISTER', 'UNDO'}

    here: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return cloth.job is None and (_system(context)[0] is not None or context.object is not None and context.object.type == 'CURVES') and cloth_panel.can(cls)

    def bake(self, context):
        return strands.bake(context.object, _system(context)[0])

    def start(self, context):
        obj = context.object
        return strands_curves.CurvesJob(context, obj) if obj.type == 'CURVES' else strands.Job(context, obj, _system(context)[0])


class PHYSIKA_OT_free_strands(bpy.types.Operator):
    bl_idname = "physika.free_strands"
    bl_label = "Delete Bake"
    bl_description = "Remove this bake and restore Hair Dynamics. Disk Cache files stay on disk for Undo"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return cloth.job is None and context.object is not None and context.object.type == 'CURVES' and context.object.is_editable and strands_curves.modifier(context.object) is not None

    def execute(self, context):
        strands_curves.free(context.object)
        return {'FINISHED'}


def bake_button(layout):
    cloth_panel.says(layout, "Physika hair and fur are a preview", 'EXPERIMENTAL')
    cloth_panel.trouble(layout)
    row = layout.row(align=True)
    row.operator("physika.bake_strands")
    return row


def notes(system):
    c = system.cloth.settings
    if c.internal_friction or c.density_strength:
        yield "Internal Friction, Density: hair keeps its volume by itself"


NAMES = 'fibre', 'diameter', 'hold', 'cling', 'friction', 'grip', 'damping', 'gap', 'skin', 'clock'


def settings(column, own, names, combed=True):
    column.use_property_split, column.use_property_decorate = True, False
    for name in names:
        if name == 'hold' and not combed:
            row = column.row()
            row.enabled = False
            row.prop(own, name)
            cloth_panel.says(column, "Comb the hair to hold a shape")
        else:
            column.prop(own, name)


class PHYSIKA_PT_curves(bpy.types.Panel):
    bl_label = "Hair Dynamics (Preview)"
    bl_space_type, bl_region_type, bl_context = 'PROPERTIES', 'WINDOW', 'data'

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'CURVES'

    def draw(self, context):
        layout, obj = self.layout, context.object
        own = obj.physika_strands
        if cloth.job and obj in cloth.job.objs:
            cloth_panel.progress(layout, cloth.job)
            return
        bake_button(layout).operator("physika.free_strands", text="", icon='TRASH')
        column = layout.column()
        settings(column, own, (*NAMES[:-1], 'air', 'gravity', 'speed', 'clock', 'bodies', 'disk', 'range', *(('start', 'end') if own.range else ())))
        if obj.data.surface is None:
            cloth_panel.says(layout, "No surface: the hair is held by its object")


def draw(self, context):
    layout, (mod, system) = self.layout, _system(context)
    if mod is None:
        return
    if cloth.job and context.object in cloth.job.objs:
        cloth_panel.progress(layout, cloth.job)
        return
    layout.enabled = True # as in the cloth panel: a bake can be made anew
    bake_button(layout)
    if note := cloth.kept(system.point_cache):
        cloth_panel.says(layout, note)
    if note := cloth.doubted(system.point_cache):
        cloth_panel.says(layout, note, 'ERROR')
    column = layout.column(heading="Physika")
    column.enabled = not system.point_cache.is_baked
    settings(column, system.settings.physika_hair, NAMES, system.is_edited)
    for note in notes(system):
        cloth_panel.says(layout, note)


classes = PhysikaHair, PhysikaCurves, PHYSIKA_OT_bake_strands, PHYSIKA_OT_free_strands, PHYSIKA_PT_curves


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.ParticleSettings.physika_hair = bpy.props.PointerProperty(type=PhysikaHair)
    bpy.types.Object.physika_strands = bpy.props.PointerProperty(type=PhysikaCurves)
    if hasattr(bpy.types, "PARTICLE_PT_hair_dynamics"):
        bpy.types.PARTICLE_PT_hair_dynamics.append(draw)


def unregister():
    if hasattr(bpy.types, "PARTICLE_PT_hair_dynamics"):
        bpy.types.PARTICLE_PT_hair_dynamics.remove(draw)
    del bpy.types.ParticleSettings.physika_hair
    del bpy.types.Object.physika_strands
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
