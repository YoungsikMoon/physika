# SPDX-License-Identifier: GPL-3.0-or-later
"""Small CPU-rendered stills with a consistent view across the requested frames."""
from contextlib import ExitStack, suppress
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector

from . import liquid_playback
from .dynamics import frame_position, go_to
from .schema import public


def _frame(scene, frames, camera):
    rotation = Vector((-1, 1.6, -1)).to_track_quat('-Z', 'Y')
    view = rotation.inverted().to_matrix().to_4x4()
    low = [float('inf')] * 3
    high = [-float('inf')] * 3
    visible = set()

    def collect(layer):
        if not layer.exclude and not layer.collection.hide_render:
            visible.update(layer.collection.objects)
            for child in layer.children:
                collect(child)

    layer = scene.view_layers[bpy.context.view_layer.name]
    collect(layer.layer_collection)
    for frame in frames:
        go_to(scene, frame)
        graph = layer.depsgraph
        graph.update()
        # Glass renders a separate, viewport-hidden child on each moving
        # shard. The dependency graph contains the animated rigid parent.
        proxies = {o.parent for o in visible if o.hide_viewport and not o.hide_render
                   and o.type == 'MESH' and o.parent and o.parent.data == o.data
                   and o.parent.get("physika_fracture_material") == "glass"}
        for instance in graph.object_instances:
            obj = instance.object
            owner = instance.parent if instance.is_instance else obj
            proxy = not instance.is_instance and obj.original in proxies
            if (obj.type != 'MESH' or not instance.show_self or
                    (not proxy and (obj.hide_render or owner.hide_render or owner.original not in visible))):
                continue
            matrix = view @ instance.matrix_world
            for corner in obj.bound_box:
                for axis, value in enumerate(matrix @ Vector(corner)):
                    low[axis] = min(low[axis], value)
                    high[axis] = max(high[axis], value)
    if low[0] > high[0]:
        raise ValueError("Preview needs a scene camera or visible meshes")
    size = Vector(high) - Vector(low)
    center = (Vector(high) + Vector(low)) / 2
    distance = max(size.length, 1)
    camera.location = rotation @ (center + Vector((0, 0, distance)))
    camera.rotation_euler = rotation.to_euler()
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = 1.1 * max(size.x, size.y, .001)
    camera.data.clip_end = 3 * distance


@public("preview", "Specify integer frames and a writable output directory.")
def preview(frames, output, scene=None):
    """Render PNGs and return their absolute paths."""
    scene = bpy.context.scene if scene is None else scene
    if scene != bpy.context.scene:
        raise ValueError("Preview requires the active scene")
    frames = list(frames)
    if not frames or any(type(f) is not int or abs(f) > 1048574 for f in frames):
        raise ValueError("Specify integer Blender frames")
    directory = Path(output).expanduser().absolute()
    directory.mkdir(parents=True, exist_ok=True)
    paths = {frame: directory / f"{frame:04d}.png" for frame in frames}
    for path in paths.values():
        if path.is_symlink() or path.exists():
            raise FileExistsError(f"Preview would overwrite {path}. Choose an empty directory.")
    with TemporaryDirectory(dir=directory) as tmp, ExitStack() as stack:
        # A scene copy keeps the embedded cache and evaluates off the active
        # depsgraph for framing. Render settings stay on the copy.
        # Copies share mesh datablocks. Refill the caller's window after
        # disposing of the copy, including on cancellation or publish errors.
        if liquid_playback.show_water in bpy.app.handlers.frame_change_post:
            stack.callback(go_to, scene, *frame_position(scene))
        scene = scene.copy()
        stack.callback(bpy.data.scenes.remove, scene)
        render = scene.render
        # Workbench can crash inside offscreen GPU initialization on headless Windows.
        render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = 4
        scene.cycles.max_bounces = 0
        scene.cycles.use_denoising = False
        render.use_motion_blur = False
        render.use_compositing = render.use_sequencer = False
        render.use_border = render.use_multiview = render.film_transparent = False
        render.image_settings.file_format = 'PNG'
        render.image_settings.color_mode = 'RGB'
        render.image_settings.color_depth = '8'
        render.resolution_percentage = 100
        if scene.camera is None:
            data = bpy.data.cameras.new("Preview")
            stack.callback(bpy.data.cameras.remove, data)
            camera = bpy.data.objects.new("Preview", data)
            stack.callback(bpy.data.objects.remove, camera, do_unlink=True)
            scene.collection.objects.link(camera)
            scene.camera = camera
            render.resolution_x = render.resolution_y = 768
            render.pixel_aspect_x = render.pixel_aspect_y = 1
            _frame(scene, frames, camera)
        else:
            scale = min(1, 768 / max(render.resolution_x, render.resolution_y))
            render.resolution_x = round(render.resolution_x * scale)
            render.resolution_y = round(render.resolution_y * scale)
        # Simulation scenes often have no lights or world.
        sun = bpy.data.lights.new("Preview", 'SUN')
        stack.callback(bpy.data.lights.remove, sun)
        sun.energy = 3
        light = bpy.data.objects.new("Preview", sun)
        stack.callback(bpy.data.objects.remove, light, do_unlink=True)
        light.rotation_euler = (-0.6, 0.4, 0)
        scene.collection.objects.link(light)
        for frame, path in paths.items():
            go_to(scene, frame)
            light.parent = scene.camera
            # Passing scene= copies the active scene's frame onto the preview.
            with bpy.context.temp_override(scene=scene):
                status = bpy.ops.render.render()
            if 'FINISHED' not in status:
                raise RuntimeError(f"Preview cancelled at frame {frame}")
            bpy.data.images["Render Result"].save_render(str(Path(tmp) / path.name), scene=scene)
        from .publish import _publish
        published = []
        try:
            for path in paths.values():
                stage = Path(tmp) / path.name
                info = stage.stat()
                _publish(stage, path)
                published.append((path, info))
        except BaseException:
            for path, info in published:
                with suppress(OSError):
                    current = path.lstat()
                    if os.path.samestat(info, current) and info.st_mtime_ns == current.st_mtime_ns:
                        path.unlink()
            raise
    return [str(paths[f]) for f in frames]
