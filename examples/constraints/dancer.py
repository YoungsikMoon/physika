# SPDX-License-Identifier: MIT
"""Build the editable cape shot in a fresh Blender process."""
from math import cos, pi, sin, sqrt
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shots import FPS, FRAMES, geometry, shoulder

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.context.preferences.filepaths.save_version = 0
scene.frame_end = FRAMES
scene.render.fps = FPS
scene.render.resolution_x = scene.render.resolution_y = 960
scene.display.shading.color_type = 'MATERIAL'
scene.display.shading.show_cavity = True
scene.render.engine = 'BLENDER_WORKBENCH'


def paint(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    return mat


gold = paint("Brass", (.96, .54, .12))
blue = paint("Indigo", (.12, .035, .46))
dark = paint("Porcelain", (.045, .115, .18))
joints = {}


def part(name, material, a, b, width):
    if name not in joints:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16)
        obj = joints[name] = bpy.context.object
        obj.name = name
        obj.data.materials.append(material)
        bpy.ops.object.shade_smooth()
        obj.rotation_mode = 'QUATERNION'
    obj = joints[name]
    obj.location = (a+b)/2
    obj.scale = (width, width, (b-a).length/2 + width*.55)
    obj.rotation_quaternion = (b-a).to_track_quat('Z', 'Y')
    for channel in ("location", "rotation_quaternion", "scale"):
        obj.keyframe_insert(channel, frame=frame)


bpy.ops.object.armature_add()
rig = bpy.context.object
rig.name = "Dancer"
rig.hide_render = True
bone = rig.pose.bones[0]
bone.name = "Shoulders"
base = bone.matrix.copy()
back = Vector((0, .23, 0))
for frame in range(1, FRAMES+1):
    t = (frame-1)/FPS
    phase = 2*pi*t
    origin = Vector(shoulder(t, 0))
    rot = Matrix.Rotation(-.42*sin(phase), 4, 'Y')
    bone.matrix = Matrix.Translation(origin) @ rot @ base
    bone.keyframe_insert("location", frame=frame)
    bone.keyframe_insert("rotation_quaternion", frame=frame)
    x, up = rot @ Vector((1,0,0)), rot @ Vector((0,0,1))
    neck = origin + back
    hip = neck - .5*up
    part("Jacket", dark, hip, neck, .162)
    part("Mask", gold, neck+.16*up, neck+.295*up, .138)
    part("Topknot", dark, neck+.386*up, neck+.425*up, .066)
    if frame == 1:
        part("Yoke", gold, neck-.32*x, neck+.32*x, .084)
    for i in (-1, 1):
        side = "Left " if i<0 else "Right "
        pivot = neck+i*.34*x
        elbow = pivot+.31*(i*x*cos(phase)-up*sin(phase))
        hand = elbow+.28*(i*x*sin(phase)+up*cos(phase))
        start = hip+.082*i*x
        foot = Vector((.25*i+.32*sin(phase), .23, -1.2+.23*max(0,i*sin(phase))))
        middle = (start+foot)/2
        knee = middle+Vector((0, sqrt(max(0,.56**2-(foot-middle).length_squared)), 0))
        for label, a, b, r in (("arm", pivot, elbow, .052), ("forearm", elbow, hand, .044),
                               ("thigh", start, knee, .084), ("calf", knee, foot, .057)):
            part(side+label, dark, a, b, r)
            part(side+label+" joint", gold, b, b+.015*up, r*1.18)
        if frame == 1:
            part(side+"clasp", gold, pivot-back-.02*up, pivot-back+.02*up, .047)

scene.frame_set(1)
for name in ("Yoke", "Left clasp", "Right clasp"):
    hardware = joints[name]
    hardware.parent = rig
    hardware.parent_type = 'BONE'
    hardware.parent_bone = bone.name
    hardware.matrix_parent_inverse = (rig.matrix_world @ bone.matrix @
                                      Matrix.Translation((0, bone.length, 0))).inverted()
points, faces = geometry("cape")
data = bpy.data.meshes.new("Pleats")
data.from_pydata(points.tolist(), [], faces.tolist())
cape = bpy.data.objects.new("Cape", data)
scene.collection.objects.link(cape)
data.materials.append(blue)
pins = [0,5,10]
cape.vertex_groups.new(name="physika_strength").add(pins, 1., 'REPLACE')
hook = cape.modifiers.new("Clasps", "HOOK")
hook.object, hook.subtarget = rig, bone.name
hook.vertex_indices_set(pins)
hook.matrix_inverse = (rig.matrix_world @ bone.matrix).inverted()
cloth = cape.modifiers.new("Cloth", "CLOTH")
cloth.settings.mass = .001
cloth.point_cache.frame_end = FRAMES
cape.modifiers.new("Silk", "SUBSURF").levels = 2
bpy.ops.object.camera_add(location=(0,-6,-.32), rotation=(pi/2,0,0))
scene.camera = bpy.context.object
scene.camera.data.type = 'ORTHO'
scene.camera.data.ortho_scale = 3.35
bpy.ops.object.select_all(action='DESELECT')
cape.select_set(True)
bpy.context.view_layer.objects.active = cape
for area in bpy.context.screen.areas:
    if area.type == 'VIEW_3D':
        area.spaces.active.region_3d.view_perspective = 'CAMERA'
        area.spaces.active.overlay.show_overlays = False
        area.spaces.active.shading.color_type = 'MATERIAL'
bpy.ops.wm.save_as_mainfile(filepath=str(Path(__file__).with_name("dancer.blend")), compress=True)
