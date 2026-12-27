# SPDX-License-Identifier: MIT
"""Run in a fresh Blender process with --factory-startup -b -P geometry_nodes.py."""
from pathlib import Path
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_end = 48
bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=2)
obj = bpy.context.object
obj.name = "Curtain"
obj.rotation_euler.x = 1.5707963268
obj.location.z = 1.2
obj["physika_stiffness"] = 350.
tree = bpy.data.node_groups.new("Curtain | painted hooks", "GeometryNodeTree")
tree.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
tree.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
mod = obj.modifiers.new("Hooks", "NODES")
mod.node_group = tree


def node(kind, x, y):
    item = tree.nodes.new(kind)
    item.location = x, y
    return item


source = node("NodeGroupInput", -650, 350)
position = node("GeometryNodeInputPosition", -650, 20)
split = node("ShaderNodeSeparateXYZ", -450, 20)
compare = node("ShaderNodeMath", -250, 20)
compare.operation = "GREATER_THAN"
compare.inputs[1].default_value = .95
strength = node("GeometryNodeStoreNamedAttribute", 0, 350)
threshold = node("GeometryNodeStoreNamedAttribute", 260, 350)
for item, key in [(strength, "physika_strength"), (threshold, "physika_break_force")]:
    item.domain = "POINT"
    item.data_type = "FLOAT"
    item.inputs["Name"].default_value = key
for frame, value in [(1, 50.), (18, 50.), (32, .01)]:
    threshold.inputs["Value"].default_value = value
    threshold.inputs["Value"].keyframe_insert("default_value", frame=frame)
output = node("NodeGroupOutput", 540, 350)
connect = tree.links.new
connect(position.outputs[0], split.inputs[0])
connect(split.outputs["Y"], compare.inputs[0])
connect(compare.outputs[0], strength.inputs["Value"])
connect(source.outputs[0], strength.inputs["Geometry"])
connect(strength.outputs["Geometry"], threshold.inputs["Geometry"])
connect(threshold.outputs["Geometry"], output.inputs[0])
cloth = obj.modifiers.new("Cloth", "CLOTH")
cloth.settings.mass = .003
cloth.point_cache.frame_end = scene.frame_end
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(Path(__file__).with_name("hooks.blend")), compress=True)
