# SPDX-License-Identifier: GPL-3.0-or-later
"""The button in the Soft Body panel and what stands under it."""
import bpy

from . import cloth, cloth_panel, soft


class PHYSIKA_OT_bake_soft(cloth_panel.Baking, bpy.types.Operator):
    bl_idname = "physika.bake_soft"
    bl_label = "Bake with Physika"
    bl_description = "Compute this Soft Body with Physika. What has an inside is solid, a sheet or a wire is a net of springs. The frames go into the modifier's own cache"
    bl_options = {'REGISTER', 'UNDO'}

    here: bpy.props.BoolProperty(name="From This Frame", options={'SKIP_SAVE'},
                                 description="Keep the frames up to the current one and go on from it with the present settings")

    @classmethod
    def poll(cls, context):
        return cloth.job is None and soft.modifier(context.object) is not None and cloth_panel.can(cls)


VALUES = dict(physika_young="Stiffness", physika_poisson="Volume", physika_density="Density")


class PHYSIKA_OT_material_value(bpy.types.Operator):
    bl_idname = "physika.material_value"
    bl_label = "Give this value, or take it from the sliders again"
    bl_options = {'UNDO'}

    key: bpy.props.EnumProperty(items=[(k, name, "") for k, name in VALUES.items()])

    def execute(self, context):
        obj = context.object
        if obj.is_property_set(self.key):
            obj.property_unset(self.key)
        else:
            setattr(obj, self.key, getattr(obj, self.key))
        return {'FINISHED'}


KINDS = dict(FONT="text", CURVE="curve", SURFACE="surface") # Blender lets these be soft, and we need the points of a mesh


class PHYSIKA_OT_to_mesh(bpy.types.Operator):
    bl_idname = "physika.to_mesh"
    bl_label = "Convert to Mesh"
    bl_description = "Make a mesh of this object, as Object > Convert does, and keep its Soft Body with all settings and the modifiers behind it"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return cloth.job is None and context.mode == 'OBJECT' and obj is not None and obj.type in KINDS and obj.is_editable and obj.select_get()

    def execute(self, context):
        obj, others = context.object, context.selected_objects
        names = [m.name for m in obj.modifiers]
        names = names[next(i for i, m in enumerate(obj.modifiers) if m.type == 'SOFT_BODY'):]
        was = obj.copy() # Blender's Convert applies every modifier, Soft Body with them, and leaves none
        context.collection.objects.link(was)
        try:
            for name in names:
                obj.modifiers.remove(obj.modifiers[name])
            for o in context.selected_objects: # the copy is among them
                o.select_set(o == obj)
            bpy.ops.object.convert(target='MESH')
            context.view_layer.objects.active = was
            for name in names:
                bpy.ops.object.modifier_copy_to_selected(modifier=name)
        finally:
            context.view_layer.objects.active = obj
            bpy.data.objects.remove(was)
            for o in others:
                o.select_set(True)
        return {'FINISHED'}


def draw(self, context):
    layout, obj = self.layout, context.object
    job, mod = cloth.job, soft.modifier(obj)
    if mod is None:
        if obj and any(m.type == 'SOFT_BODY' for m in obj.modifiers): # Blender has it for texts, curves, surfaces and lattices, too
            if obj.type in KINDS:
                cloth_panel.says(layout, f"Physika bakes meshes. Make a mesh of this {KINDS[obj.type]} first, then bake it")
                layout.operator("physika.to_mesh")
            else:
                cloth_panel.says(layout, "Physika bakes meshes only. For this object use Blender's own Bake, under Cache")
        return
    if job and obj in job.objs:
        cloth_panel.progress(layout, job)
        return
    cloth_panel.trouble(layout)
    cloth_panel.buttons(layout, context, obj, mod, "physika.bake_soft")
    if column := cloth_panel.more(layout, context, obj, soft.notes(mod)):
        if obj.physika_cloth.edges:
            cloth_panel.says(column, "Edges is off only while this bake plays: it needs no springs, and Blender would build all of them at every change")
        column.prop(obj, "physika_model")
        if not soft.solid(obj):
            if obj.physika_model == 'volumetric' and obj.data.polygons:
                cloth_panel.says(column, "Nothing in it to fill: a net of springs")
            return
        column.prop(obj, "physika_cell_size")
        given = [k for k in VALUES if obj.is_property_set(k)]
        for key in given:
            row = column.row(align=True)
            row.prop(obj, key)
            row.operator("physika.material_value", text="", icon='LOOP_BACK').key = key
        if len(given) < len(VALUES):
            column.label(text="Set by a measured value:")
            row = column.row(align=True)
            for key in VALUES:
                if key not in given:
                    row.operator("physika.material_value", text=VALUES[key]).key = key


classes = PHYSIKA_OT_bake_soft, PHYSIKA_OT_material_value, PHYSIKA_OT_to_mesh


def register():
    bpy.types.Object.physika_model = bpy.props.EnumProperty(
        name="Material Model", items=(
            ("volumetric", "Solid", "What has an inside is filled and keeps its volume, small holes don't matter. A sheet or a wire is a net of springs"),
            ("springs", "Springs", "Only the surface, as a net of springs")),
        default="volumetric", options=set())
    bpy.types.Object.physika_cell_size = bpy.props.FloatProperty(
        name="Cell Size", default=0, min=0, precision=5, unit='LENGTH', options=set(),
        description="Width of the cubes inside the solid. Zero chooses automatically. Smaller cubes can reach a thinner connection but need more memory")
    bpy.types.Object.physika_young = bpy.props.FloatProperty(
        name="Stiffness (Pa)", default=30000, min=1, max=1e10, options=set(),
        description="Young's modulus. Jelly some 5,000, flesh 20,000, foam 50,000, soft rubber 1,000,000")
    bpy.types.Object.physika_poisson = bpy.props.FloatProperty(
        name="Keeps its Volume", default=.49, min=0, max=.4999, precision=4, options=set(),
        description="Poisson's ratio. .49: it bulges to the sides as much as it is pressed, as jelly, rubber and flesh do. Lower: it loses volume. Foam some .2, cork 0")
    bpy.types.Object.physika_density = bpy.props.FloatProperty(
        name="Density (kg/m³)", default=1000, min=.001, max=1e6, options=set(), description="Water and jelly 1000, rubber 1100, foam 30")
    for cls in classes:
        bpy.utils.register_class(cls)
    if hasattr(bpy.types, "PHYSICS_PT_softbody"):
        bpy.types.PHYSICS_PT_softbody.append(draw)


def unregister():
    if hasattr(bpy.types, "PHYSICS_PT_softbody"):
        bpy.types.PHYSICS_PT_softbody.remove(draw)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    for name in "physika_model", "physika_cell_size", *VALUES:
        delattr(bpy.types.Object, name)
