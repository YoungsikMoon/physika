"""Delivery failures in real background Blender. Run with --disable-autoexec."""
import importlib
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import bpy
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
import physika
installed = "__physika_api__" in vars(physika)
if installed:
    physika = physika._addon
disk = physika.liquid_playback
OWNERS = importlib.import_module(".records",physika.__name__).OWNERS
liquid = importlib.import_module(".liquid",physika.__name__)
from bpy_extras.anim_utils import action_get_channelbag_for_slot


def samples(*args):
    for tick in range(1,9):
        xyz = np.array([[-tick/12,0,0],[1,0,0],[0,1,0]],"f")
        yield tick-1, ((xyz,np.array([[0,1,2]],"i"),np.full(3,tick,"f"),xyz),None,None)


def setup_shot(root):
    if installed:
        bpy.ops.wm.read_homefile(use_empty=True)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        physika.register()
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.film_transparent = True
    sc.cycles.samples = 1
    sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = 16
    sc.render.resolution_percentage = 100
    sc.frame_end = 8
    bpy.ops.object.camera_add(location=(0,0,4))
    sc.camera = bpy.context.object
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.hide_render = True
    sc[OWNERS] = {"source":bpy.context.object}
    lake = bpy.data.collections.new("Water")
    sc.collection.children.link(lake)
    (root/"client").mkdir()
    bpy.ops.wm.save_as_mainfile(filepath=str(root/"client"/"source.blend"))
    # A readable farm project, baked under a restrictive account umask.
    if os.name=="posix":
        Path(bpy.data.filepath).chmod(0o640)
    with patch.object(liquid,"_frames",samples), liquid.install(
            [dict(name="Lake",targets=["source"],voxel=.01)],None,sc,1,8,collection=lake,
            destination=root/"shot.blend"):
        pass
    sc.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(root/"shot.blend"))
    if os.name=="posix":
        Path(bpy.data.filepath).chmod(0o640)


class Delivery(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.open_mainfile(filepath=str(root/"shot.blend"),use_scripts=False)
        self.scene = bpy.context.scene

    @unittest.skipUnless(os.name=="posix","POSIX access modes")
    def test_access(self):
        self.assertEqual(stat.S_IMODE(cache.stat().st_mode),stat.S_IMODE(root.stat().st_mode))

    @unittest.skipUnless(os.name=="posix","POSIX access modes")
    def test_worker(self):
        for path in cache.iterdir():
            self.assertTrue(path.stat().st_mode & stat.S_IRGRP,path)

    def check_modes(self,destination,folder_mode,file_mode):
        mask = os.umask(0o077)
        try:
            folder = disk.directory(destination)
            disk.index(folder)
            mesh = bpy.data.meshes.new("Frame")
            mesh.vertices.add(1)
            disk.store(mesh,folder,1)
        finally:
            os.umask(mask)
        self.assertEqual(stat.S_IMODE(folder.stat().st_mode),folder_mode)
        for path in folder.iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode),file_mode,path)

    @unittest.skipUnless(os.name=="posix","POSIX access modes")
    def test_saved_permissions(self):
        for project,parent,folder in ((0o600,0o755,0o700),(0o640,0o2775,0o2770),(0o644,0o755,0o755)):
            with self.subTest(project=oct(project)), tempfile.TemporaryDirectory(dir=root) as tmp:
                path = Path(tmp)/"delivery.blend"
                path.parent.chmod(parent)
                bpy.ops.wm.save_as_mainfile(filepath=str(path),copy=True)
                path.chmod(project)
                self.check_modes(path,folder,project)

    @unittest.skipUnless(os.name=="posix","POSIX access modes")
    def test_future_destination(self):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            Path(tmp).chmod(0o755)
            self.check_modes(Path(tmp)/"future.blend",0o750,0o640)

    @unittest.skipUnless(os.name=="posix","POSIX access modes")
    def test_unsaved_permissions(self):
        bpy.ops.wm.read_homefile(use_empty=True)
        self.assertFalse(bpy.data.filepath)
        with tempfile.TemporaryDirectory(dir=root) as tmp, patch.object(bpy.utils,"user_resource",return_value=tmp):
            Path(tmp).chmod(0o755)
            self.check_modes(None,0o755,0o644)

    @unittest.skipUnless(os.name=="posix","POSIX project group")
    def test_distinct_project_group(self):
        # With different groups, a reader in either class of the blend
        # might be in the opposite class of the water folder.
        shot = Path(bpy.data.filepath)
        group = shot.stat().st_gid
        stat_path = Path.stat

        def other_group(path,*args,**kwargs):
            if path==shot:
                return SimpleNamespace(st_mode=mode,st_gid=group+1)
            return stat_path(path,*args,**kwargs)

        for mode in (0o640,0o604):
            with self.subTest(mode=oct(mode)), patch.object(Path,"stat",other_group):
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    Path(tmp).chmod(0o755)
                    self.check_modes(Path(tmp)/"new.blend",0o700,0o600)

    @unittest.skipUnless(os.name=="posix","POSIX project group")
    def test_project_group(self):
        # A test runner may have just one mapped GID. Model a shared
        # project without setgid and a user with a different default group.
        group = root.stat().st_gid
        stat_path = Path.stat

        def initial_group(path,*args,**kwargs):
            if path.parent==root and path.name.startswith("physika_water_"):
                return SimpleNamespace(st_gid=group+1)
            return stat_path(path,*args,**kwargs)

        with patch.object(Path,"stat",initial_group),patch.object(os,"chown",wraps=os.chown) as change:
            folder = disk.directory(root/"bake.blend")
            change.assert_called_once_with(folder,-1,group)
        self.assertTrue(folder.stat().st_mode & stat.S_ISGID)
        disk.index(folder)
        self.assertEqual(next(folder.iterdir()).stat().st_gid,group)

    def test_excluded(self):
        self.scene.view_layers[0].layer_collection.children["Water"].exclude = True
        self.dry_pass()

    def test_disabled(self):
        bpy.data.collections["Water"].hide_render = True
        self.dry_pass()

    def dry_pass(self):
        path = cache/"1.npz"
        backup = path.rename(cache/"original")
        try:
            self.assertEqual(bpy.ops.render.render(),{"FINISHED"})
        finally:
            backup.replace(path)

    def test_preview(self):
        physika.preview([7],root/"preview")
        self.assertEqual(self.scene.frame_current,1)
        self.assertEqual(len(bpy.data.objects["Liquid 0001"].data.vertices),3)
        self.assertEqual(len(bpy.data.objects["Liquid 0007"].data.vertices),0)

    def test_interrupted_preview(self):
        away = (cache/"7.npz").rename(cache/"away")
        try:
            with self.assertRaisesRegex(physika.schema.Error,"Liquid frame 7"):
                physika.preview([7],root/"failed")
            self.assertEqual(len(bpy.data.objects["Liquid 0001"].data.vertices),3)
            self.assertEqual(self.scene.render.engine,"CYCLES")
        finally:
            away.rename(cache/"7.npz")

    def test_restored_folder(self):
        away = cache.rename(root/"away")
        try:
            self.scene.frame_set(4)
            self.scene.frame_set(8)
            self.assertTrue(disk.warning(self.scene))
        finally:
            away.rename(cache)
        self.scene.frame_set(1)
        self.assertIsNone(disk.warning(self.scene))
        self.assertFalse(any(disk.ERROR in m for m in bpy.data.meshes))
        self.assertEqual(len(bpy.data.objects["Liquid 0004"].data.vertices),0)

    def test_damaged_offscreen(self):
        path = cache/"7.npz"
        backup = path.rename(cache/"original")
        try:
            path.write_bytes(b"truncated")
            self.scene.frame_set(7)
            self.scene.frame_set(1)
            self.assertIn("7.npz",disk.warning(self.scene))
        finally:
            backup.replace(path)
        self.scene.frame_set(2)
        self.assertIsNone(disk.warning(self.scene))
        self.assertFalse(bpy.data.objects["Liquid 0007"].data.vertices)

    def place(self,collection):
        obj = bpy.data.objects.new("Instance",None)
        self.scene.collection.objects.link(obj)
        obj.instance_type = "COLLECTION"
        obj.instance_collection = collection
        return obj

    def instance(self,collection):
        self.place(collection)
        self.scene.frame_set(7)
        frame = collection.objects["Liquid 0007"]
        self.assertEqual(len(frame.data.vertices),3)
        self.assertEqual(frame.data.vertices[1].co.x,1)
        self.assertEqual(tuple(frame.data.polygons[0].vertices),(0,1,2))
        self.assertTrue(frame.data.polygons[0].use_smooth)
        self.assertEqual(frame.data.attributes["velocity"].data[2].vector.y,1)
        self.assertEqual(frame.data.attributes["liquid.foam"].data[0].value,7)
        self.assertEqual(len(collection.objects["Liquid 0001"].data.vertices),0)
        self.scene.frame_set(2)
        self.assertEqual(len(collection.objects["Liquid 0002"].data.vertices),3)

    def test_instanced(self):
        lake = bpy.data.collections["Water"]
        self.scene.collection.children.unlink(lake)
        self.instance(lake)

    def pixels(self,frame=7):
        self.scene.frame_set(frame)
        self.scene.render.filepath = str(root/"render.png")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(self.scene.render.filepath,check_existing=False)
        try:
            pixels = np.array(image.pixels[:])
            self.assertGreater(pixels[3::4].max(),0)
            return pixels
        finally:
            bpy.data.images.remove(image)

    def library(self):
        bpy.ops.wm.open_mainfile(filepath=str(root/"client"/"source.blend"),use_scripts=False)
        self.scene = bpy.context.scene
        with bpy.data.libraries.load(str(root/"shot.blend"),link=True) as (_,target):
            target.collections = ["Water"]
        return target.collections[0]

    def test_lock_on_link(self):
        lake = self.library()
        bpy.context.view_layer.update()
        self.assertFalse(self.scene.render.use_lock_interface)
        self.place(lake)
        # The UI decides whether to lock before render_init or a frame change.
        bpy.context.view_layer.update()
        self.assertTrue(self.scene.render.use_lock_interface)

    def test_lock_on_seek(self):
        self.place(self.library())
        self.scene.frame_set(7)
        self.assertTrue(self.scene.render.use_lock_interface)

    def test_lock_on_reopen(self):
        lake = self.library()
        other = bpy.data.scenes.new("Another shot")
        other.collection.children.link(lake)
        path = root/"client"/"unlocked.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path))
        bpy.ops.wm.open_mainfile(filepath=str(path),use_scripts=False)
        self.assertFalse(bpy.context.scene.render.use_lock_interface)
        self.assertTrue(bpy.data.scenes["Another shot"].render.use_lock_interface)

    def test_lock_on_linked_scene(self):
        # Simulate a shot saved with the add-on disabled. A linked Scene
        # can itself become the active window's scene and launch a render.
        path = root/"unlocked.blend"
        disk.unregister()
        try:
            self.scene.name = "Water source"
            self.scene.render.use_lock_interface = False
            bpy.ops.wm.save_as_mainfile(filepath=str(path))
            bpy.ops.wm.open_mainfile(filepath=str(root/"client"/"source.blend"),use_scripts=False)
        finally:
            disk.register()
        with bpy.data.libraries.load(str(path),link=True) as (_,target):
            target.scenes = ["Water source"]
        source = target.scenes[0]
        bpy.context.window.scene = source
        bpy.context.view_layer.update()
        self.assertIsNotNone(source.library)
        self.assertTrue(source.render.use_lock_interface)

    def test_sequence_lock(self):
        edit = bpy.data.scenes.new("Edit")
        edit.sequence_editor_create().strips.new_scene("Lake",self.scene,1,1)
        bpy.context.window.scene = edit
        bpy.context.view_layer.update()
        self.assertTrue(edit.render.use_lock_interface)

    def test_compositor_lock(self):
        edit = bpy.data.scenes.new("Composite")
        if bpy.app.version < (5,0,0):
            edit.use_nodes = True
            tree = edit.node_tree
        else:
            tree = bpy.data.node_groups.new("Composite","CompositorNodeTree")
            edit.compositing_node_group = tree
        tree.nodes.new("CompositorNodeRLayers").scene = self.scene
        bpy.context.window.scene = edit
        bpy.context.view_layer.update()
        self.assertTrue(edit.render.use_lock_interface)

    def test_instance_undo(self):
        lake = self.library()
        bpy.ops.ed.undo_push(message="Library")
        self.place(lake)
        bpy.context.view_layer.update()
        bpy.ops.ed.undo_push(message="Instance")
        bpy.ops.ed.undo()
        self.assertFalse(bpy.context.scene.render.use_lock_interface)
        bpy.ops.ed.redo()
        self.assertTrue(bpy.context.scene.render.use_lock_interface)

    def test_hidden_instance(self):
        obj = self.place(self.library())
        obj.hide_render = True
        self.dry_pass()

    def test_hidden_moving_instance(self):
        obj = self.place(self.library())
        obj.hide_render = True
        obj.keyframe_insert(data_path="location",frame=1)
        self.dry_pass()

    def test_shared_instance(self):
        lake = self.library()
        self.place(lake).hide_render = True
        self.place(lake)
        self.reject(7,False,animation=True)

    def test_nested_instance(self):
        lake = self.library()
        group = bpy.data.collections.new("Set")
        inner = self.place(lake)
        group.objects.link(inner)
        self.scene.collection.objects.unlink(inner)
        self.place(group)
        inner.hide_render = True
        bpy.context.view_layer.update()
        self.assertTrue(self.scene.render.use_lock_interface)
        self.dry_pass()

    def test_animated_instance(self):
        obj = self.place(self.library())
        obj.hide_render = True
        obj.keyframe_insert(data_path="hide_render",frame=1)
        obj.hide_render = False
        obj.keyframe_insert(data_path="hide_render",frame=7)
        self.scene.frame_set(1)
        self.assertTrue(obj.hide_render)
        self.reject(7,False,animation=True)

    def test_driven_instance(self):
        obj = self.place(self.library())
        obj.driver_add("hide_render").driver.expression = "frame < 7"
        self.scene.frame_set(1)
        self.assertTrue(obj.hide_render)
        self.reject(7,False,animation=True)

    def test_export_while_seeking(self):
        first = bpy.data.objects["Liquid 0001"].data
        last = bpy.data.objects["Liquid 0007"].data
        with disk.export_frame(first) as read:
            self.scene.frame_set(7)
            self.assertEqual(len(read.vertices),3)
        self.scene.frame_set(1)
        with disk.export_frame(last) as read:
            self.assertEqual(len(read.vertices),3)
            self.scene.frame_set(7)
        self.assertEqual(len(last.vertices),3)

    def retime(self,scale=1,offset=0):
        for obj in bpy.data.collections["Water"].objects:
            ad = obj.animation_data
            for fc in action_get_channelbag_for_slot(ad.action,ad.action_slot).fcurves:
                for point in fc.keyframe_points:
                    point.co.x = scale*point.co.x+offset
                fc.update()
            ad.action.update_tag()

    def check_time(self,frame,tick,lake=None):
        self.scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        objects = (lake or bpy.data.collections["Water"]).objects
        visible = [o for o in objects if not o.evaluated_get(graph).hide_render]
        self.assertEqual([o.data[disk.TICK] for o in visible],[tick])
        mesh = visible[0].evaluated_get(graph).data
        self.assertEqual(len(mesh.vertices),3)
        self.assertEqual(mesh.attributes["liquid.foam"].data[0].value,tick)
        self.assertLessEqual(sum(bool(o.data.vertices) for o in objects),3)

    def test_shift(self):
        original = self.pixels()
        self.retime(offset=10)
        for tick in [1,7,3,8,2]:
            self.check_time(tick+10,tick)
        np.testing.assert_array_equal(self.pixels(17),original)

    def test_edit_without_seek(self):
        self.scene.frame_set(7)
        self.retime(offset=5)
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        current = bpy.data.objects["Liquid 0002"].evaluated_get(graph)
        self.assertFalse(current.hide_viewport)
        self.assertEqual(len(current.data.vertices),3)
        self.assertFalse(bpy.data.objects["Liquid 0007"].data.vertices)

    def test_shift_animation(self):
        # Render from a cold window. The render graph has its own time.
        sc = self.scene
        sc.render.use_motion_blur = True
        originals = [self.pixels(tick) for tick in (6,7,8)]
        sc.frame_set(1)
        self.retime(offset=10)
        sc.frame_start,sc.frame_end = 16,18
        self.assertTrue(sc.render.use_motion_blur)
        sc.render.filepath = str(root/"animation####")
        self.assertEqual(bpy.ops.render.render(animation=True),{"FINISHED"})
        for i,original in enumerate(originals,16):
            image = bpy.data.images.load(str(root/f"animation{i:04}.png"),check_existing=False)
            try:
                np.testing.assert_array_equal(image.pixels[:],original)
            finally:
                bpy.data.images.remove(image)

    def test_stretch(self):
        self.retime(scale=2)
        for frame in [14,15,6,10,16]:
            self.check_time(frame,frame//2)

    def test_reverse(self):
        self.retime(scale=-1,offset=9)
        for frame in [1,7,3,8]:
            self.check_time(frame,9-frame)

    def test_nla(self):
        for obj in bpy.data.collections["Water"].objects:
            ad = obj.animation_data
            action = ad.action
            ad.action = None
            strip = ad.nla_tracks.new().strips.new("Shift",int(action.frame_range[0])+10,action)
            strip.action_slot = action.slots[0]
        for tick in [2,7,4]:
            self.check_time(tick+10,tick)

    def test_linked_offset(self):
        original = self.pixels()
        self.retime(offset=10)
        path = root/"offset.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path))
        bpy.ops.wm.open_mainfile(filepath=str(root/"client"/"source.blend"),use_scripts=False)
        self.scene = bpy.context.scene
        with bpy.data.libraries.load(str(path),link=True) as (_,target):
            target.collections = ["Water"]
        lake = target.collections[0]
        self.place(lake)
        self.check_time(17,7,lake)
        np.testing.assert_array_equal(self.pixels(17),original)

    def test_duplicate(self):
        obj = bpy.data.objects["Liquid 0002"]
        duplicate = obj.copy()
        self.scene.collection.objects.link(duplicate)
        ad = duplicate.animation_data
        ad.action = ad.action.copy()
        for fc in action_get_channelbag_for_slot(ad.action,ad.action_slot).fcurves:
            for point in fc.keyframe_points:
                point.co.x += 5
            fc.update()
        ad.action.update_tag()
        self.scene.frame_set(7)
        self.assertFalse(duplicate.hide_render)
        self.assertTrue(obj.hide_render)
        self.assertTrue(duplicate.data.vertices)
        self.assertTrue(bpy.data.objects["Liquid 0007"].data.vertices)

    def test_append(self):
        bpy.ops.wm.open_mainfile(filepath=str(root/"client"/"source.blend"),use_scripts=False)
        self.scene = bpy.context.scene
        with bpy.data.libraries.load(str(root/"shot.blend"),link=False) as (_,target):
            target.collections = ["Water"]
        lake = target.collections[0]
        self.scene.collection.children.link(lake)
        self.check_time(7,7,lake)

    def test_fps_copy_save_as(self):
        self.scene.render.fps = 60
        self.scene.render.fps_base = 1.001
        self.check_time(7,7)
        copy = self.scene.copy()
        bpy.context.window.scene = copy
        self.scene = copy
        self.check_time(3,3)
        path = root/"client"/"copy.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path))
        bpy.ops.wm.open_mainfile(filepath=str(path),use_scripts=False)
        self.scene = bpy.context.scene
        self.check_time(8,8)

    def test_detached_install(self):
        sc = self.scene
        lake = bpy.data.collections.new("New bake")
        sc.frame_set(7)
        with patch.object(liquid,"_frames",samples), liquid.install(
                [dict(name="New",targets=["source"],voxel=.01)],None,sc,1,8,collection=lake) as created:
            self.assertFalse(any(o.data.vertices for o in created))
            sc.collection.children.link(lake)
        self.check_time(7,7,lake)

    def test_excluded_install(self):
        sc = self.scene
        sc.view_layers[0].layer_collection.children["Water"].exclude = True
        lake = bpy.data.collections["Water"]
        sc.frame_set(7)
        with patch.object(liquid,"_frames",samples), liquid.install(
                [dict(name="Lake",targets=["source"],voxel=.01)],None,sc,1,8,collection=lake) as created:
            self.assertFalse(any(o.data.vertices for o in created))
        sc.view_layers[0].layer_collection.children["Water"].exclude = False
        self.check_time(7,7,lake)

    def test_inactive_install(self):
        sc = self.scene.copy()
        sc.frame_set(7)
        with patch.object(liquid,"_frames",samples), liquid.install(
                [dict(name="Copy",targets=["source"],voxel=.01)],None,sc,1,8,existing=[]) as created:
            loaded = [o.data[disk.TICK] for o in created if o.data.vertices]
            self.assertEqual(loaded,[6,7,8])

    def composite(self,source,*,connected=True,camera=False):
        edit = bpy.data.scenes.new("Mix")
        if camera:
            edit.camera = source.camera
            edit.collection.objects.link(source.camera)
        edit.render.engine = "CYCLES"
        edit.cycles.samples = 1
        edit.cycles.use_denoising = False
        edit.render.resolution_x = edit.render.resolution_y = 16
        if bpy.app.version < (5,0,0):
            edit.use_nodes = True
            tree = edit.node_tree
            output = next(n for n in tree.nodes if n.type=="COMPOSITE")
        else:
            tree = bpy.data.node_groups.new("Mix","CompositorNodeTree")
            edit.compositing_node_group = tree
            tree.interface.new_socket(name="Image",in_out="OUTPUT",socket_type="NodeSocketColor")
            output = tree.nodes.new("NodeGroupOutput")
        for node in list(tree.nodes):
            if node!=output:
                tree.nodes.remove(node)
        layer = tree.nodes.new("CompositorNodeRLayers")
        layer.scene = source
        if not connected:
            layer = tree.nodes.new("CompositorNodeRLayers")
            layer.scene = edit
        tree.links.new(layer.outputs["Image"],output.inputs["Image"])
        return edit

    def test_disconnected_render_layers(self):
        edit = self.composite(self.scene,connected=False,camera=True)
        bpy.context.window.scene = edit
        self.scene = edit
        self.reject(1,False)

    def test_input_compositor_does_not_run(self):
        middle = self.composite(self.scene,camera=True)
        self.scene = self.composite(middle,camera=True)
        bpy.context.window.scene = self.scene
        self.dry_pass()

    def test_compositor_missing(self):
        edit = self.composite(self.scene)
        bpy.context.window.scene = edit
        self.scene = edit
        self.reject(1,False)
        self.assertIsNone(edit.camera)
        self.assertTrue(edit.render.use_compositing)
        self.assertTrue(edit.render.use_sequencer)

    def test_library_instance(self):
        reference = self.pixels()
        lake = self.library()
        self.instance(lake)
        self.assertTrue(lake.objects["Liquid 0007"].data.library)
        np.testing.assert_array_equal(self.pixels(),reference)
        shot = root/"client"/"instance.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(shot))
        bpy.ops.wm.open_mainfile(filepath=str(shot),use_scripts=False)
        self.scene = bpy.context.scene
        self.scene.frame_set(2)
        np.testing.assert_array_equal(self.pixels(),reference)
        self.reject(7,True)

    def reject(self,tick,damage,animation=False):
        sc = self.scene
        sc.frame_set(1 if animation else tick)
        sc.frame_start,sc.frame_end = max(1,tick-1),tick
        output = root/self._testMethodName
        sc.render.filepath = str(output/"####" if animation else output/"still.png")
        path = cache/f"{tick}.npz"
        backup = path.rename(cache/"original")
        try:
            if damage:
                path.write_bytes(b"truncated")
            with self.assertRaisesRegex(RuntimeError,rf"[Ll]iquid frame {tick}.*{tick}\.npz") as error:
                bpy.ops.render.render(animation=animation,write_still=not animation)
            self.assertFalse(list(output.glob("*.png")))
            self.assertEqual(sc.render.engine,"CYCLES")
            self.assertNotIn("pickle",str(error.exception))
        finally:
            backup.replace(path)
        sc.frame_set(tick)
        self.assertIsNone(disk.warning(sc))
        self.assertEqual(bpy.ops.render.render(),{"FINISHED"})

    def test_missing(self):
        self.reject(1,False)

    def test_corrupt_resident(self):
        self.reject(1,True)

    def test_corrupt_mist(self):
        data = bpy.data.volumes.new("Mist")
        obj = bpy.data.objects.new("Mist",data)
        self.scene.collection.objects.link(obj)
        obj["physika_mist"] = "Lake"
        data[disk.TICK] = 1
        path = root/"mist_0000001.vdb"
        path.write_bytes(b"truncated")
        data.filepath = str(path)
        with self.assertRaisesRegex(RuntimeError,"Liquid frame 1.*mist_0000001.vdb"):
            bpy.ops.render.render()

    def mist(self):
        mist = liquid.Mist()
        source = bpy.data.objects["Liquid 0001"]
        rows = np.array([[0,0,0,.0001,0,0,0,-1,-1,-1,1,1,1]],"d")
        obj = mist._volume(source,1,False,.01,rows,0,np.zeros(3),np.dtype(liquid._plume_precision(None)).itemsize)
        obj["physika_mist"] = "Lake"
        obj.data[disk.TICK] = 1
        return obj.data,Path(bpy.path.abspath(obj.data.filepath))

    def test_restore_missing_mist(self):
        volume,path = self.mist()
        backup = path.rename(path.with_suffix(".away"))
        try:
            self.assertFalse(volume.grids.load())
            self.scene.frame_set(1)
            self.assertTrue(disk.warning(self.scene))
        finally:
            backup.replace(path)
        self.scene.frame_set(1)
        self.assertIsNone(disk.warning(self.scene))
        self.assertTrue(volume.grids.load())
        self.assertEqual(bpy.ops.render.render(),{"FINISHED"})

    def test_cached_mist_error(self):
        volume,path = self.mist()
        payload = path.read_bytes()
        path.write_bytes(b"damaged")
        try:
            self.assertFalse(volume.grids.load())
            with self.assertRaisesRegex(RuntimeError,"Liquid frame 1.*mist_0000001.vdb"):
                bpy.ops.render.render()
        finally:
            path.write_bytes(payload)
        self.scene.frame_set(1)
        self.assertIsNone(disk.warning(self.scene))
        # Blender caches failed grid headers by pathname for the life of
        # the process. A restored file must not produce an empty pass.
        if not volume.grids.load():
            with self.assertRaisesRegex(RuntimeError,"Restart Blender.*mist_0000001.vdb"):
                bpy.ops.render.render()
            self.assertIsNone(disk.warning(self.scene))

    def test_mist_payload(self):
        _,path = self.mist()
        payload = path.read_bytes()
        path.write_bytes(payload[:-1])
        try:
            with self.assertRaisesRegex(RuntimeError,"Liquid frame 1.*mist_0000001.vdb"):
                bpy.ops.render.render()
        finally:
            path.write_bytes(payload)
        self.scene.frame_set(1)
        self.assertIsNone(disk.warning(self.scene))
        self.assertEqual(bpy.ops.render.render(),{"FINISHED"})

    def test_volume_only(self):
        data = bpy.data.volumes.new("Mist")
        obj = bpy.data.objects.new("Mist",data)
        self.scene.collection.objects.link(obj)
        obj["physika_mist"] = "Lake"
        data[disk.TICK] = 1
        data.filepath = str(root/"missing.vdb")
        for mesh in list(bpy.data.meshes):
            if disk.TICK in mesh:
                bpy.data.meshes.remove(mesh,do_unlink=True)
        disk.refresh()
        with self.assertRaisesRegex(RuntimeError,"Liquid frame 1.*missing.vdb"):
            bpy.ops.render.render()

        bpy.data.objects.remove(obj,do_unlink=True)
        self.assertEqual(bpy.ops.render.render(),{"FINISHED"})

    def test_corrupt_animation(self):
        self.reject(7,True,True)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if os.name=="posix":
            root.chmod(0o750)
        mask = os.umask(0o077)
        try:
            setup_shot(root)
        finally:
            os.umask(mask)
        cache, = root.glob("physika_water_*")
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Delivery))
        if not result.wasSuccessful():
            raise RuntimeError("Liquid delivery tests failed")
