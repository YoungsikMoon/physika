# SPDX-License-Identifier: GPL-3.0-or-later
"""Safety and replay tests. Run in a disposable Blender profile."""
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import bpy
import numpy as np

if '--' in sys.argv:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import physika as v

if '--' in sys.argv:
    v.ENGINE = Path(sys.argv[-1]).resolve()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    v.register()
addon = v if '--' in sys.argv else v._addon
wet = importlib.import_module(addon.__name__ + '.wetness')


def evaluated(obj):
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data


def material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m


class Wetness(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_homefile(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.sc = sc = bpy.context.scene
        sc.frame_end = 5
        sc.use_gravity = False
        bpy.ops.mesh.primitive_cube_add(size=.04)
        self.wall = bpy.context.object
        m = bpy.data.meshes.new('Liquid')
        m.from_pydata([(0, 0, .0201)], [], [])
        self.water = o = bpy.data.objects.new('Pour', m)
        sc.collection.objects.link(o)
        o['physika_liquid'] = 'Water'
        o['physika_first'] = True
        o['physika_liquid_clock'] = dict(first=1, steps=[.01, .01, .08, .01])
        for frame in (1, 2):
            o.hide_render = frame == 2
            o.keyframe_insert(data_path='hide_render', frame=frame)
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(self.tmp.name) / 'shot.blend'))

    def test_material(self):
        shared = material('Wood')
        self.wall.data.materials.append(shared)
        other = self.wall.copy()
        self.sc.collection.objects.link(other)
        before = set(bpy.data.materials)
        v.bake_wetness([self.wall])
        self.assertFalse(any(n.type == 'GROUP' for n in shared.node_tree.nodes))
        self.assertEqual(other.active_material, shared)
        self.assertNotEqual(evaluated(self.wall).materials[0].original, shared)
        v.clear(self.water)
        self.assertEqual(self.wall.active_material, shared)
        self.assertEqual(set(bpy.data.materials), before)

    def test_empty(self):
        v.bake_wetness([self.wall])
        v.clear(self.water)
        self.assertFalse(self.wall.material_slots)

    def test_rollback(self):
        self.wall.data.materials.append(material('Oak'))
        v.bake_wetness([self.wall])
        old = self.wall.modifiers[-1].node_group
        self.wall.data.materials[0] = material('Pine')
        before = set(bpy.data.materials)
        with patch.object(wet, 'coat', side_effect=ValueError('bad socket')):
            with self.assertRaisesRegex(ValueError, 'bad socket'):
                v.bake_wetness([self.wall])
        self.assertEqual(self.wall.modifiers[-1].node_group, old)
        self.assertEqual(set(bpy.data.materials), before)
        self.assertIn(wet.NAME, evaluated(self.wall).attributes)

    def test_scenes(self):
        scene = bpy.data.scenes.new('Linked scene')
        scene.collection.objects.link(self.wall)
        with self.assertRaisesRegex(ValueError, 'scene'):
            v.bake_wetness([self.wall])
        self.assertFalse(self.wall.modifiers)

    def test_fracture(self):
        v.fracture(self.wall, count=2, material='wood', detail=1)
        piece = next(o for o in self.sc.objects if o.get('physika_origin') == self.wall)
        twin = piece.copy()
        self.sc.collection.objects.link(twin)
        with self.assertRaisesRegex(ValueError, 'shared'):
            v.bake_wetness([piece])
        self.assertFalse(wet._detail(piece).modifiers)

    def test_geometry(self):
        mod = self.wall.modifiers.new('Render only', 'MIRROR')
        mod.show_viewport = False
        mod.use_mirror_merge = False
        v.bake_wetness([self.wall])
        n = len(evaluated(self.wall).vertices)
        mod.show_viewport = True
        self.assertEqual(len(evaluated(self.wall).vertices), 2*n)

    def test_render(self):
        # A mirror visible only in the final render must contribute pixels.
        # The shader reads the field on the actual render mesh.
        sc = self.sc
        for p in self.wall.data.vertices:
            p.co.x -= .04
        self.water.location.x = -.04
        m = material('Probe')
        nodes = m.node_tree.nodes
        field = nodes.new('ShaderNodeAttribute')
        field.attribute_name = wet.NAME
        emission = nodes.new('ShaderNodeEmission')
        m.node_tree.links.new(field.outputs['Color'], emission.inputs['Color'])
        m.node_tree.links.new(emission.outputs[0], nodes['Material Output'].inputs['Surface'])
        self.wall.data.materials.append(m)
        sub = self.wall.modifiers.new("Render subdivision", "SUBSURF")
        sub.subdivision_type = "SIMPLE"
        sub.levels, sub.render_levels = 0, 2
        mirror = self.wall.modifiers.new('Render only', 'MIRROR')
        mirror.show_viewport = False
        mirror.use_mirror_merge = False
        bpy.ops.object.camera_add(location=(0, 0, 1))
        sc.camera = bpy.context.object
        sc.camera.data.type = 'ORTHO'
        sc.camera.data.ortho_scale = .16
        sc.render.engine = 'CYCLES'
        sc.render.film_transparent = True
        sc.cycles.samples = 1
        sc.cycles.use_denoising = False
        sc.render.resolution_percentage = 100
        sc.render.resolution_x = 96
        sc.render.resolution_y = 48
        sc.render.filepath = str(Path(self.tmp.name) / 'mirror.png')
        v.bake_wetness([self.wall])
        sc.frame_set(3)
        self.assertLess(wet._points(evaluated(self.wall))[:, 0].max(), 0.)
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(sc.render.filepath)
        rgba = np.array(image.pixels[:]).reshape(48, 96, 4)
        self.assertGreater(rgba[:, :48, 0].max(), .2)
        self.assertGreater(rgba[:, 48:, 3].sum(), 450)

    def test_shape(self):
        self.wall.shape_key_add(name='Basis')
        key = self.wall.shape_key_add(name='Lift')
        for p in key.data:
            p.co.z += .2
        key.value = 0.
        key.keyframe_insert(data_path='value', frame=1)
        key.value = 1.
        key.keyframe_insert(data_path='value', frame=3)
        v.bake_wetness([self.wall])
        self.sc.frame_set(3)
        mesh = evaluated(self.wall)
        self.assertGreater(wet._points(mesh)[:, 2].min(), .17)
        self.assertIn(wet.NAME, mesh.attributes)

    def test_disk(self):
        sc = self.sc
        sc.frame_end = 30
        report = v.bake_wetness([self.wall])
        self.assertTrue(list(Path(self.tmp.name).glob('physika_water_*/*.npz')))
        self.assertGreater(report['disk_bytes'], 0)
        self.assertGreater(report['working_bytes'], 0)
        for frame in (28, 2, 19, 2):
            sc.frame_set(frame)
            self.assertIn(wet.NAME, evaluated(self.wall).attributes)
            self.assertLessEqual(sum(len(m.attributes) for m in bpy.data.meshes
                                     if m.name.startswith('Wet samples')), 8)

    def test_cancel(self):
        self.sc.frame_set(3, subframe=.25)
        job = wet.Bake([self.wall])
        work = job.run()
        next(work)
        next(work)
        work.close()
        self.assertFalse(self.wall.modifiers)
        self.assertEqual(wet.frame_position(self.sc), (3, .25))
        self.assertFalse(list(Path(self.tmp.name).glob('physika_water_*')))

    def test_object_slot(self):
        dry = material('Dry')
        wood = material('Timber')
        self.wall.data.materials.append(dry)
        self.wall.data.materials.append(None)
        slot = self.wall.material_slots[0]
        slot.link = 'OBJECT'
        slot.material = wood
        v.bake_wetness([self.wall])
        mesh = evaluated(self.wall)
        self.assertTrue(mesh.materials[mesh.polygons[0].material_index].name.startswith('Timber.'))
        v.clear(self.water)
        self.assertEqual(self.wall.active_material, wood)
        self.assertEqual(list(self.wall.data.materials), [dry, None])
        self.assertEqual(slot.link, 'OBJECT')

    def test_armature(self):
        bpy.ops.object.armature_add()
        armature = bpy.context.object
        bone = armature.pose.bones[0]
        group = self.wall.vertex_groups.new(name=bone.name)
        group.add(list(range(8)), 1., 'REPLACE')
        mod = self.wall.modifiers.new('Rig', 'ARMATURE')
        mod.object = armature
        sub = self.wall.modifiers.new('Smooth', 'SUBSURF')
        sub.levels, sub.render_levels = 1, 3
        bone.keyframe_insert(data_path='location', frame=1)
        bone.location.x = 1.
        bone.keyframe_insert(data_path='location', frame=3)
        v.bake_wetness([self.wall])
        self.sc.frame_set(1)
        a = evaluated(self.wall)
        n = len(a.vertices)
        self.sc.frame_set(3)
        self.assertGreater(wet._points(evaluated(self.wall))[:, 0].min(), .95)
        sub.levels = sub.render_levels
        mesh = evaluated(self.wall)
        self.assertGreater(len(mesh.vertices), n)
        self.assertIn(wet.NAME, mesh.attributes)

    def test_linked(self):
        path = str(Path(self.tmp.name) / 'link.blend')
        bpy.data.libraries.write(path, {self.wall})
        with bpy.data.libraries.load(path, link=True) as (_, dest):
            dest.objects = ['Cube']
        linked = dest.objects[0]
        self.sc.collection.objects.link(linked)
        with self.assertRaisesRegex(ValueError, 'local'):
            v.bake_wetness([linked])
        self.assertFalse(linked.modifiers)

    def test_rollback_publication(self):
        other = self.wall.copy()
        self.sc.collection.objects.link(other)
        bodies = [self.wall, other]
        v.bake_wetness(bodies)
        old = [o.modifiers[-1].node_group for o in bodies]
        files = set(Path(self.tmp.name).iterdir())
        groups = set(bpy.data.node_groups)
        with patch.object(wet.playback, 'refresh', side_effect=[ValueError('publish'), True]):
            with self.assertRaisesRegex(ValueError, 'publish'):
                v.bake_wetness(bodies)
        self.assertEqual(old, [o.modifiers[-1].node_group for o in bodies])
        self.assertEqual(files, set(Path(self.tmp.name).iterdir()))
        self.assertEqual(groups, set(bpy.data.node_groups))

    def test_take(self):
        from types import SimpleNamespace
        liquid = importlib.import_module(addon.__name__ + '.liquid')
        records = importlib.import_module(addon.__name__ + '.records')
        v.clear(self.water)
        sc = self.sc
        sc[records.OWNERS] = {'source': self.wall}
        reader = SimpleNamespace(manifest={'clock': {'spans': [
            dict(dt='1/96', ticks=2), dict(dt='1/48', ticks=2)]}})
        rows = [dict(targets=['source'], name='Water', voxel=.02)]
        xyz = np.array([[0, 0, .0201], [1, 0, .02], [0, 1, .02]], 'f')
        data = (xyz, np.array([[0, 1, 2]], 'i'), np.zeros(3, 'f'), xyz*0)
        with patch.object(liquid, '_frames', return_value=[(0, (data, None, None))]):
            with liquid.install(rows, reader, sc, 1, 5):
                pass
        wall = self.wall.copy()
        wall.hide_viewport = wall.hide_render = False
        sc.collection.objects.link(wall)
        sc.render.fps = 60
        v.bake_wetness([wall])
        sc.frame_set(5)
        a = evaluated(wall).attributes[wet.NAME]
        film = wet._read(a.data, 'color', 4)[:, 1]
        self.assertAlmostEqual(float(film.max()), np.exp(-.0625/.38), delta=.001)

    def test_clear_selected(self):
        other = self.wall.copy()
        self.sc.collection.objects.link(other)
        v.bake_wetness([self.wall, other])
        report = v.clear(self.wall)
        self.assertFalse(self.wall.modifiers)
        self.assertEqual(report['cleared'][0]['kind'], 'wetness')
        self.assertTrue(other.modifiers)
        bpy.ops.object.select_all(action='DESELECT')
        other.select_set(True)
        self.assertEqual(bpy.ops.physika.clear(), {'FINISHED'})
        self.assertFalse(other.modifiers)
        self.assertIn(self.water.name, self.sc.objects)

    def test_estimate(self):
        job = wet.Bake([self.wall])
        self.sc.frame_end = 500
        more = wet.Bake([self.wall])
        self.assertEqual(job.report['working_bytes'], more.report['working_bytes'])
        self.assertEqual(100*job.report['disk_bytes'], more.report['disk_bytes'])
        with patch.object(wet.export, 'check_disk', side_effect=OSError('full disk')):
            with self.assertRaisesRegex(OSError, 'full disk'):
                wet.Bake([self.wall])
        self.assertFalse(self.wall.modifiers)
        self.assertFalse(list(Path(self.tmp.name).glob('physika_water_*')))

    def test_missing_file(self):
        v.bake_wetness([self.wall])
        file, = Path(self.tmp.name).glob('physika_water_*/2.npz')
        lost = file.rename(file.with_suffix('.lost'))
        # Check the full take before rendering, even if the playhead is on
        # a valid frame. The viewport must keep displaying that frame.
        cache, = wet.caches([self.wall])
        self.assertEqual(cache[wet.playback.TICK], 1)
        try:
            wet.playback.preflight(self.sc)
            self.assertEqual(self.sc.render.engine, 'PHYSIKA_MISSING_WATER')
            self.assertEqual(cache[wet.playback.TICK], 1)
            self.assertTrue(len(cache.vertices))
        finally:
            wet.playback.finish(self.sc)
        self.sc.frame_set(2)
        self.assertIn('2.npz', wet.playback.warning(self.sc))
        lost.rename(file)
        self.sc.frame_set(2)
        self.assertFalse(wet.playback.warning(self.sc))
        self.assertTrue(wet._read(evaluated(self.wall).attributes[wet.NAME].data, 'color', 4)[:, 1].any())

    def test_shader_edits(self):
        wood = material('Cedar')
        self.wall.data.materials.append(wood)
        v.bake_wetness([self.wall])
        changed = evaluated(self.wall).materials[0].original
        changed.name = 'Board finish'
        nodes = changed.node_tree.nodes
        group = next(n for n in nodes if n.type == 'GROUP')
        group.inputs['Wet brightness'].default_value = .19
        group.inputs['Film roughness'].default_value = .077
        nodes.new('ShaderNodeTexNoise').label = 'User stain'
        v.bake_wetness([self.wall])
        result = evaluated(self.wall).materials[0].original
        self.assertEqual(result.name, 'Board finish')
        group = next(n for n in result.node_tree.nodes if n.type == 'GROUP')
        self.assertAlmostEqual(group.inputs['Wet brightness'].default_value, .19)
        self.assertAlmostEqual(group.inputs['Film roughness'].default_value, .077)
        self.assertTrue(any(n.label == 'User stain' for n in result.node_tree.nodes))
        v.clear(self.wall)
        self.assertEqual(self.wall.active_material, wood)

    def test_subdivision_budget(self):
        self.sc.frame_end = 1
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=1)
        plane = bpy.context.object
        self.assertEqual(len(plane.data.polygons), 256)
        sub = plane.modifiers.new('Finer at render', 'SUBSURF')
        sub.subdivision_type = 'SIMPLE'
        sub.levels, sub.render_levels = 0, 4
        v.bake_wetness([plane])
        # Avoid allocating 16.8 million faces on a regression.
        nodes = plane.modifiers[-1].node_group.nodes
        added = next(n for n in nodes if n.bl_idname == 'GeometryNodeSubdivideMesh')
        self.assertTrue(added.inputs['Level'].is_linked)
        sub.levels = sub.render_levels
        faces = len(evaluated(plane).polygons)
        self.assertEqual(faces, 65536)

    def assign(self, obj, m):
        tree = bpy.data.node_groups.new('Timber finish', 'GeometryNodeTree')
        for side in ('INPUT', 'OUTPUT'):
            tree.interface.new_socket(name='Geometry', in_out=side, socket_type='NodeSocketGeometry')
        setter = tree.nodes.new('GeometryNodeSetMaterial')
        setter.inputs['Material'].default_value = m
        tree.links.new(tree.nodes.new('NodeGroupInput').outputs[0], setter.inputs[0])
        tree.links.new(setter.outputs[0], tree.nodes.new('NodeGroupOutput').inputs[0])
        obj.modifiers.new('Assign wood', 'NODES').node_group = tree
        return setter

    def test_upstream(self):
        m = material('Walnut')
        m.node_tree.nodes.new('ShaderNodeTexNoise').label = 'Walnut grain'
        self.assign(self.wall, m)
        self.assertFalse(self.wall.material_slots)
        v.bake_wetness([self.wall])
        mesh = evaluated(self.wall)
        actual = mesh.materials[mesh.polygons[0].material_index].original
        self.assertTrue(any(n.label == 'Walnut grain' for n in actual.node_tree.nodes))
        self.assertTrue(any(n.type == 'GROUP' for n in actual.node_tree.nodes))
        self.assertNotEqual(actual, m)
        v.clear(self.wall)
        mesh = evaluated(self.wall)
        self.assertEqual(mesh.materials[mesh.polygons[0].material_index].original, m)

    def test_far_copies(self):
        for kind in ('MIRROR', 'ARRAY'):
            with self.subTest(kind=kind):
                bpy.ops.mesh.primitive_cube_add(size=.04)
                obj = bpy.context.object
                for p in obj.data.vertices:
                    p.co.x -= .2
                self.water.location.x = -.1801
                mod = obj.modifiers.new('Only in render', kind)
                mod.show_viewport = False
                if kind == 'ARRAY':
                    mod.relative_offset_displace = (10, 0, 0)
                v.bake_wetness([obj])
                self.sc.frame_set(1)
                mod.show_viewport = True
                mesh = evaluated(obj)
                x = wet._points(mesh)[:, 0]
                field = wet._read(mesh.attributes[wet.NAME].data, 'color', 4)[:, :3]
                self.assertGreater(field[x < 0].max(), .8)
                self.assertEqual(field[x > 0].max(), 0.)

    def test_asset(self):
        source = self.wall
        source.data.materials.append(material('Timber'))
        path = str(Path(self.tmp.name) / 'timber.blend')
        bpy.data.libraries.write(path, {source})
        with bpy.data.libraries.load(path, link=True) as (_, dest):
            dest.objects = [source.name]
        linked = dest.objects[0]
        self.sc.collection.objects.link(linked)
        override = linked.override_create(remap_local_usages=True)
        self.assertIsNotNone(override.override_library)
        with self.assertRaisesRegex(ValueError, 'local and editable'):
            v.bake_wetness([override])
        self.assertFalse(override.modifiers)
        # A local receiver can safely reference a linked mesh and material.
        local = bpy.data.objects.new('Local beam', linked.data)
        self.sc.collection.objects.link(local)
        v.bake_wetness([local])
        self.assertIsNotNone(evaluated(local).materials[0].original.get(wet.NAME))
        v.clear(local)
        self.assertEqual(local.data, linked.data)
        self.assertEqual(local.active_material, linked.active_material)

    def test_many_slots(self):
        wood, stone, iron = (material(s) for s in ('Wood', 'Stone', 'Iron'))
        for mat in [wood, stone, None, wood]:
            self.wall.data.materials.append(mat)
        self.wall.material_slots[1].link = 'OBJECT'
        self.wall.material_slots[1].material = iron
        for i, face in enumerate(self.wall.data.polygons):
            face.material_index = i % 4
        def slots():
            return ([(s.link, s.material) for s in self.wall.material_slots],
                    list(self.wall.data.materials), [p.material_index for p in self.wall.data.polygons])
        original = slots()
        for _ in range(2):
            v.bake_wetness([self.wall])
            mesh = evaluated(self.wall)
            used = {m.original for m in mesh.materials if m and m.get(wet.NAME)}
            self.assertEqual(len(used), 3)
            for face in mesh.polygons:
                self.assertIn(mesh.materials[face.material_index].original, used)
        v.clear(self.wall)
        self.assertEqual(slots(), original)

    def test_instances(self):
        group = bpy.data.collections.new('House')
        instancer = bpy.data.objects.new('House instance', None)
        instancer.instance_type = 'COLLECTION'
        instancer.instance_collection = group
        self.sc.collection.objects.link(instancer)
        with self.assertRaisesRegex(ValueError, 'Make collection instances real'):
            v.bake_wetness([instancer])
        tree = self.assign(self.wall, material('Masonry')).id_data
        output = next(n for n in tree.nodes if n.type == 'GROUP_OUTPUT')
        instance = tree.nodes.new('GeometryNodeGeometryToInstance')
        tree.links.new(output.inputs[0].links[0].from_socket, instance.inputs[0])
        tree.links.new(instance.outputs[0], output.inputs[0])
        with self.assertRaisesRegex(ValueError, 'Realize instances'):
            v.bake_wetness([self.wall])
        # A mix of mesh and instances can otherwise silently coat one wall
        # and leave the rest of a procedural building dry.
        join = tree.nodes.new('GeometryNodeJoinGeometry')
        tree.links.new(instance.outputs[0], join.inputs[0])
        tree.links.new(instance.inputs[0].links[0].from_socket, join.inputs[0])
        tree.links.new(join.outputs[0], output.inputs[0])
        with self.assertRaisesRegex(ValueError, 'Realize instances'):
            v.bake_wetness([self.wall])
        real = tree.nodes.new('GeometryNodeRealizeInstances')
        tree.links.new(instance.outputs[0], real.inputs[0])
        tree.links.new(real.outputs[0], output.inputs[0])
        v.bake_wetness([self.wall])
        self.assertIn(wet.NAME, evaluated(self.wall).attributes)

    def test_render_only_material(self):
        self.assign(self.wall, material('Render wood'))
        node = self.wall.modifiers[-1]
        node.show_viewport = False
        v.bake_wetness([self.wall])
        node.show_viewport = True
        mesh = evaluated(self.wall)
        self.assertEqual(mesh.materials[mesh.polygons[0].material_index].name, 'Render wood')

    def test_bevel_stack(self):
        obj = self.wall
        bevel = obj.modifiers.new('Edge', 'BEVEL')
        bevel.width = .002
        bevel.segments = 2
        mirror = obj.modifiers.new('Opposite', 'MIRROR')
        mirror.show_viewport = False
        array = obj.modifiers.new('Repeat', 'ARRAY')
        array.show_viewport = False
        array.relative_offset_displace = (4., 0., 0.)
        sub = obj.modifiers.new('Detail', 'SUBSURF')
        sub.subdivision_type = 'SIMPLE'
        sub.levels, sub.render_levels = 0, 2
        original = [m.name for m in obj.modifiers]
        v.bake_wetness([obj])
        n = len(evaluated(obj).vertices)
        mirror.show_viewport = array.show_viewport = True
        sub.levels = sub.render_levels
        mesh = evaluated(obj)
        self.assertGreater(len(mesh.vertices), n)
        self.assertLessEqual(len(mesh.polygons), 200000)
        values = wet._read(mesh.attributes[wet.NAME].data, 'color', 4)
        self.assertEqual(values[wet._points(mesh)[:, 0] > .08, :3].max(), 0)
        self.assertGreater(values[:, 2].max(), .5)
        v.clear(obj)
        self.assertEqual([m.name for m in obj.modifiers], original)

    def test_delivery(self):
        root = Path(self.tmp.name)
        self.wall.data.materials.append(material('Cedar'))
        v.bake_wetness([self.wall])
        def group(o):
            m = evaluated(o).materials[0].original
            return next(n for n in m.node_tree.nodes if n.type == 'GROUP')
        group(self.wall).inputs['Film roughness'].default_value = .039
        source = root / 'asset.blend'
        bpy.ops.wm.save_as_mainfile(filepath=str(source))
        bpy.ops.wm.open_mainfile(filepath=str(source))
        obj = bpy.context.scene.objects['Cube']
        v.bake_wetness([obj])
        self.assertAlmostEqual(group(obj).inputs['Film roughness'].default_value, .039)
        bpy.ops.wm.save_as_mainfile(filepath=str(source))
        # Append just the wet object, without the liquid or original scene.
        bpy.ops.wm.read_homefile(use_empty=True)
        other = root / 'other'
        other.mkdir()
        bpy.ops.wm.save_as_mainfile(filepath=str(other/'shot.blend'))
        with bpy.data.libraries.load(str(source), link=False) as (_, dest):
            dest.objects = ['Cube']
        obj = dest.objects[0]
        bpy.context.scene.collection.objects.link(obj)
        bpy.ops.wm.save_as_mainfile(filepath=str(other/'shot.blend'))
        bpy.ops.wm.open_mainfile(filepath=str(other/'shot.blend'))
        sc = bpy.context.scene
        obj = sc.objects['Cube']
        self.assertAlmostEqual(group(obj).inputs['Film roughness'].default_value, .039)
        for tick in (5, 1, 3):
            sc.frame_set(tick)
            self.assertFalse(wet.playback.warning(sc))
            values = wet._read(evaluated(obj).attributes[wet.NAME].data, 'color', 4)
            self.assertAlmostEqual(values[:, 2].max(), float(tick == 1))
        # Re-evaluate the appended reference on a different render mesh.
        array = obj.modifiers.new('Render copy', 'ARRAY')
        array.relative_offset_displace = (10., 0., 0.)
        obj.modifiers.move(1, 0)
        sc.frame_set(1)
        mesh = evaluated(obj)
        values = wet._read(mesh.attributes[wet.NAME].data, 'color', 4)
        x = wet._points(mesh)[:, 0]
        self.assertGreater(values[x < .1, 2].max(), .9)
        self.assertEqual(values[x > .1, :3].max(), 0.)
        obj.modifiers.remove(array)
        obj.select_set(True)
        self.assertEqual(bpy.ops.physika.clear(), {'FINISHED'})
        self.assertFalse(obj.modifiers)
        self.assertEqual(obj.active_material.name, 'Cedar')

    def test_copy_after_bake(self):
        self.wall.data.materials.append(material('Beams'))
        v.bake_wetness([self.wall])
        twin = self.wall.copy()
        self.sc.collection.objects.link(twin)
        previous = evaluated(twin).materials[0].original
        previous.node_tree.nodes.new('ShaderNodeTexNoise').label = 'Custom'
        v.bake_wetness([self.wall])
        new = evaluated(self.wall).materials[0].original
        self.assertNotEqual(new, previous)
        self.assertTrue(any(n.label == 'Custom' for n in new.node_tree.nodes))
        self.assertEqual(evaluated(twin).materials[0].original, previous)
        v.clear(self.wall)
        self.assertEqual(evaluated(twin).materials[0].original, previous)

    def test_deform_shutter(self):
        self.wall.shape_key_add(name='Basis')
        key = self.wall.shape_key_add(name='Shift')
        for p in key.data:
            p.co.x += .2
        key.value = 0.
        key.keyframe_insert(data_path='value', frame=1)
        key.value = 1.
        key.keyframe_insert(data_path='value', frame=2)
        v.bake_wetness([self.wall])
        for t in (0, .25, .75):
            self.sc.frame_set(1, subframe=t)
            mesh = evaluated(self.wall)
            field = wet._read(mesh.attributes[wet.NAME].data, 'color', 4)
            self.assertGreater(field[:, 1].max(), .8)
            if t == .75:
                self.assertGreater(wet._points(mesh)[:, 0].min(), .1)

    def test_blank_shader_edit(self):
        v.bake_wetness([self.wall])
        finish = evaluated(self.wall).materials[0].original
        finish.name = 'Scratch built'
        v.bake_wetness([self.wall])
        self.assertEqual(evaluated(self.wall).materials[0].original.name, 'Scratch built')
        v.clear(self.wall)
        self.assertFalse(self.wall.material_slots)

    def test_procedural_edit(self):
        setter = self.assign(self.wall, material('Old'))
        v.bake_wetness([self.wall])
        mesh = evaluated(self.wall)
        finish = mesh.materials[mesh.polygons[0].material_index].original
        finish.name = 'Adjusted'
        v.bake_wetness([self.wall])
        mesh = evaluated(self.wall)
        self.assertEqual(mesh.materials[mesh.polygons[0].material_index].name, 'Adjusted')
        setter.inputs['Material'].default_value = material('Replacement')
        v.bake_wetness([self.wall])
        mesh = evaluated(self.wall)
        self.assertTrue(mesh.materials[mesh.polygons[0].material_index].name.startswith('Replacement.'))
        v.clear(self.wall)
        mesh = evaluated(self.wall)
        self.assertEqual(mesh.materials[mesh.polygons[0].material_index].name, 'Replacement')

    def test_resample_surface(self):
        # A 10 m wet panel has 39 mm between samples under the budget.
        # At render level 5 its midpoints still lie on the baked surface.
        self.sc.frame_end = 1
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=10)
        wall = bpy.context.object
        array = wall.modifiers.new('Spaced 12 mm', 'ARRAY')
        array.use_relative_offset = False
        array.use_constant_offset = True
        array.constant_offset_displace = (0, 0, .012)
        array.show_viewport = False
        sub = wall.modifiers.new('Finer detail', 'SUBSURF')
        sub.subdivision_type = 'SIMPLE'
        sub.levels, sub.render_levels = 0, 5
        with patch.object(wet.Film, '_hit', lambda _, xyz, *args: np.ones(len(xyz), 'f')):
            v.bake_wetness([wall])
        array.show_viewport = True
        sub.levels = sub.render_levels
        mesh = evaluated(wall)
        z = wet._points(mesh)[:, 2]
        field = wet._read(mesh.attributes[wet.NAME].data, 'color', 4)
        self.assertAlmostEqual(float(field[z < .006, 2].min()), 1., delta=1.e-6)
        self.assertEqual(field[z > .006, :3].max(), 0.)
        v.clear(wall)
        self.assertNotIn('Wet connectivity', bpy.data.meshes)
        self.assertNotIn('Wet connectivity', bpy.data.objects)

    def test_object_edits_from_existing_slot(self):
        self.wall.data.materials.append(None)
        self.wall.data.materials.append(None)
        slot = self.wall.material_slots[1]
        slot.link = 'OBJECT'
        slot.material = material('Ash')
        self.wall.data.polygons[0].material_index = 1
        v.bake_wetness([self.wall])
        tree = self.wall.modifiers[-1].node_group
        setter, = [n for n in tree.nodes if n.type == 'SET_MATERIAL' and n.inputs['Material'].default_value]
        # Earlier bakes identify the overridden slot by its index alone.
        del setter['source']
        setter.inputs['Material'].default_value.name = 'Edited ash'
        v.bake_wetness([self.wall])
        mesh = evaluated(self.wall)
        self.assertEqual(mesh.materials[mesh.polygons[0].material_index].name, 'Edited ash')
        self.assertNotEqual(mesh.materials[mesh.polygons[-1].material_index].name, 'Edited ash')

    def test_render_disabled(self):
        v.bake_wetness([self.wall])
        mod = self.wall.modifiers[-1]
        for o, prop in ((self.wall, 'hide_render'), (mod, 'show_render')):
            with self.subTest(prop=prop):
                setattr(o, prop, prop == 'hide_render')
                self.assertFalse(list(wet.playback.runoff(self.sc, render=True)))
                self.assertTrue(list(wet.playback.runoff(self.sc)))
                o.keyframe_insert(data_path=prop, frame=1)
                self.assertTrue(list(wet.playback.runoff(self.sc, render=True)))
                setattr(o, prop, prop != 'hide_render')

    def test_fill_object_slot(self):
        self.wall.data.materials.append(None)
        slot = self.wall.material_slots[0]
        slot.link = 'OBJECT'
        v.bake_wetness([self.wall])
        brick = material('Brick')
        brick.node_tree.nodes.new('ShaderNodeTexBrick').label = 'New brickwork'
        slot.material = brick
        v.bake_wetness([self.wall])
        mesh = evaluated(self.wall)
        result = mesh.materials[mesh.polygons[0].material_index].original
        self.assertTrue(any(n.label == 'New brickwork' for n in result.node_tree.nodes))
        v.clear(self.wall)
        self.assertEqual(slot.material, brick)

    def test_hidden_membership(self):
        v.bake_wetness([self.wall])
        self.wall.hide_render = True
        other = bpy.data.collections.new('Alternate grouping')
        self.sc.collection.children.link(other)
        other.objects.link(self.wall)
        self.assertFalse(list(wet.playback.runoff(self.sc, render=True)))
        self.wall.use_fake_user = True
        child = bpy.data.objects.new('Marker', None)
        self.sc.collection.objects.link(child)
        child.parent = self.wall
        self.assertFalse(list(wet.playback.runoff(self.sc, render=True)))

    def test_hidden_source(self):
        v.bake_wetness([self.wall])
        self.wall.hide_render = True
        bpy.ops.mesh.primitive_cube_add(size=.04)
        consumer = bpy.context.object
        tree = self.assign(consumer, material('Consumer')).id_data
        output = next(n for n in tree.nodes if n.type == 'GROUP_OUTPUT')
        source = tree.nodes.new('GeometryNodeObjectInfo')
        source.inputs['Object'].default_value = self.wall
        tree.links.new(source.outputs['Geometry'], output.inputs[0])
        self.assertIn(wet.NAME, evaluated(consumer).attributes)
        self.assertTrue(list(wet.playback.runoff(self.sc, render=True)))
        file, = Path(self.tmp.name).glob('physika_water_*/4.npz')
        file.rename(file.with_suffix('.lost'))
        try:
            wet.playback.preflight(self.sc)
            self.assertEqual(self.sc.render.engine, 'PHYSIKA_MISSING_WATER')
        finally:
            wet.playback.finish(self.sc)

    def test_dry_varnish(self):
        sc = self.sc
        sc.frame_end = 1
        self.water.location.x = 1
        wood = material('Varnished wood')
        self.wall.data.materials.append(wood)
        tree = wood.node_tree
        shader = tree.nodes['Principled BSDF']
        shader.inputs['Base Color'].default_value = (.12, .045, .018, 1)
        shader.inputs['Coat Weight'].default_value = 1
        shader.inputs['Coat Roughness'].default_value = .11
        grain = tree.nodes.new('ShaderNodeTexWave')
        grain.inputs['Scale'].default_value = 3.
        grain.inputs['Distortion'].default_value = 2.
        bump = tree.nodes.new('ShaderNodeBump')
        bump.inputs['Distance'].default_value = .0005
        tree.links.new(grain.outputs['Fac'], bump.inputs['Height'])
        tree.links.new(bump.outputs['Normal'], shader.inputs['Normal'])
        self.assertFalse(shader.inputs['Coat Normal'].is_linked)

        bpy.ops.object.camera_add(location=(0, 0, .3))
        sc.camera = bpy.context.object
        sc.camera.data.type = 'ORTHO'
        sc.camera.data.ortho_scale = .036
        bpy.ops.object.light_add(type='AREA', location=(0, 0, .12))
        light = bpy.context.object.data
        light.energy = .015
        light.shape = 'RECTANGLE'
        light.size, light.size_y = .013, .05
        sc.render.engine = 'CYCLES'
        sc.cycles.samples = 16
        sc.cycles.use_denoising = False
        sc.render.resolution_percentage = 100
        sc.render.resolution_x, sc.render.resolution_y = 96, 48
        sc.render.image_settings.file_format = 'OPEN_EXR'
        sc.render.image_settings.color_depth = '32'

        def pixels(name):
            sc.render.filepath = str(Path(self.tmp.name) / (name + '.exr'))
            bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(sc.render.filepath)
            rgb = np.array(image.pixels[:]).reshape(48, 96, 4)[:, :, :3]
            bpy.data.images.remove(image)
            return rgb

        before = pixels('dry')
        self.assertGreater(before.max() - before.min(), .05)
        # Use the same tessellation so this compares only the finish.
        v.bake_wetness([self.wall], reach=.05)
        after = pixels('coated')
        np.testing.assert_array_equal(after, before)

    def test_narrow_stream(self):
        # Even the outermost samples of a 20 mm stream between grid
        # rows are farther than the 5 mm reach from every vertex.
        self.sc.frame_end = 2
        bpy.ops.mesh.primitive_plane_add(size=10)
        floor = bpy.context.object
        spacing = 10/256
        centre = spacing/2
        water = self.water.data
        water.clear_geometry()
        water.from_pydata([(centre+x, centre+y, .0001)
                           for x in (-.01, 0, .01) for y in (-.01, 0, .01)], [], [])
        v.bake_wetness([floor])
        mesh = evaluated(floor)
        xy = wet._points(mesh)[:, :2]
        contact = wet._read(mesh.attributes[wet.NAME].data, 'color', 4)[:, 2]
        corners = np.max(np.abs(xy-centre), axis=1) < spacing
        self.assertEqual(corners.sum(), 4)
        self.assertGreater(contact[corners].min(), .9)
        self.assertFalse(contact[~corners].any())
        self.sc.frame_set(2)
        stain = wet._read(evaluated(floor).attributes[wet.NAME].data, 'color', 4)[:, 0]
        self.assertGreater(stain[corners].min(), .9)

    def test_grazing_rim(self):
        self.sc.frame_end = 1
        bpy.ops.mesh.primitive_plane_add(size=10)
        floor = bpy.context.object
        # Just beyond the rim, within reach of its two incident faces.
        self.water.data.vertices[0].co = (5.001, 0, .001)
        v.bake_wetness([floor])
        mesh = evaluated(floor)
        contact = wet._read(mesh.attributes[wet.NAME].data, 'color', 4)[:, 2]
        self.assertEqual(np.count_nonzero(contact > .9), 6)

    def test_grazing_past_back_face(self):
        # A panel facing away from the sample on the right is closer
        # than the floor rim on the left. Only the floor can get wet.
        mesh = bpy.data.meshes.new('Rim and panel')
        mesh.from_pydata([(-1, -1, 0), (0, -1, 0), (0, 1, 0), (-1, 1, 0),
                          (.002, -1, -1), (.002, 1, -1), (.002, 1, 1), (.002, -1, 1)],
                         [], [(0, 1, 2, 3), (4, 5, 6, 7)])
        film = wet.Film(mesh)
        sample = np.array([[.001, 0, .001]])
        contact = film._hit(film.local, np.eye(4), sample, .005)
        np.testing.assert_array_equal(contact, [1]*4 + [0]*4)

    def test_deformed_face(self):
        mesh = bpy.data.meshes.new("Quad")
        self.wall.data = mesh
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
                         [], [(0, 1, 2, 3)])
        self.wall.shape_key_add(name='Basis')
        dent = self.wall.shape_key_add(name='Dent', from_mix=False)
        dent.data[1].co = (.25, .75, 0)
        dent.value = 0
        film = wet.Film(evaluated(self.wall))
        empty = np.empty((0, 3))
        sources = [(np.array([[.3, .5, .001]]), empty, empty[:, 0])]

        def contact():
            return film.step(np.eye(4), sources, np.zeros(3), .04, .005)[:, 2]

        self.assertTrue(contact().all())
        # The concave quad keeps the same edges, but its diagonal changes.
        dent.value = 1
        film.deform(evaluated(self.wall))
        self.assertFalse(contact().any())

    def test_shared_corner(self):
        self.sc.frame_end = 1
        bpy.ops.mesh.primitive_plane_add(size=10)
        floor = bpy.context.object
        self.water.location.z = -.02
        v.bake_wetness([floor])
        mesh = evaluated(floor)
        contact = wet._read(mesh.attributes[wet.NAME].data, 'color', 4)[:, 2]
        # Exactly on a corner, all four incident quads meet the water.
        self.assertEqual(np.count_nonzero(contact > .9), 9)

    def test_rim_drop_on_large_cap(self):
        # 200 bands of quads put the cylinder over the subdivision budget.
        # Leave the 256-sided cap intact, as on a detailed imported mesh.
        n, bands = 256, 200
        a = np.arange(n)*2*np.pi/n
        ring = np.column_stack((.5*np.cos(a), .5*np.sin(a)))
        points = [(x, y, z) for z in np.linspace(-1, 0, bands+1) for x, y in ring]
        i = np.arange(n*bands)
        j = np.roll(i.reshape(bands, n), -1, axis=1).ravel()
        sides = np.column_stack((i, j, j+n, i+n)).tolist()
        cap = list(range(bands*n, (bands+1)*n))
        mesh = bpy.data.meshes.new('Capped cylinder')
        mesh.from_pydata(points, [], sides + [list(reversed(range(n))), cap])
        self.wall.data = mesh
        self.sc.frame_end = 1
        water = self.water.data
        # A long internal diagonal can miss the nearest rim vertex.
        centre = ring[2]
        water.vertices[0].co = (*(.99*centre), .0005)
        for name, value in [('phase', 1.), ('radius', .002)]:
            water.attributes.new('liquid.' + name, 'FLOAT', 'POINT').data[0].value = value
        v.bake_wetness([self.wall])
        result = evaluated(self.wall)
        self.assertEqual(len(result.vertices), len(points))
        field = wet._read(result.attributes[wet.NAME].data, 'color', 4)
        self.assertGreater(field[cap[2], 1], .8)
        self.assertFalse(field[wet._points(result)[:, 0] < 0, :3].any())
        self.assertFalse(field[cap, 1][np.linalg.norm(ring-centre, axis=1) > .03].any())

    def test_fine_spray(self):
        liquid = importlib.import_module(addon.__name__ + '.liquid')
        mesh = self.water.data
        drop = np.zeros((1, 8))
        drop[0, 2] = .02004
        liquid.add_particles(mesh, drop, np.array([.00008]), np.ones(1), fine=np.array([True]))
        mesh.attributes.new('liquid.mist', 'BOOLEAN', 'POINT').data[-1].value = True
        _, points, radii = wet._water(self.water)
        film = wet.Film(self.wall.data)
        hits = film._hit(film.local, np.eye(4), points, .005, radii)
        self.assertGreater(hits.max(), 0)
        np.testing.assert_allclose(radii, [.00008])
        points[:, 2] += .00005
        self.assertFalse(film._hit(film.local, np.eye(4), points, .005, radii).any())

    def test_spray_daughters(self):
        liquid = importlib.import_module(addon.__name__ + '.liquid')
        mesh = self.water.data
        liquid.add_particles(mesh, np.zeros((1, 8)), np.array([.00031]), np.ones(1),
                             counts=np.array([16]), fine=np.array([True]))
        mesh.attributes.new('liquid.mist', 'BOOLEAN', 'POINT').data[-1].value = True
        bulk, points, radii = wet._water(self.water)
        self.assertEqual(len(bulk), 1)
        surface = importlib.import_module(addon.__name__ + '.liquid_surface')
        sizes = surface.drop_radii(np.array([0], 'u8'), np.array([.00031], 'f'), np.array([16]))
        small = sizes <= .0001
        self.assertTrue(small.any() and not small.all())
        np.testing.assert_array_equal(points, wet._points(mesh)[1:])
        np.testing.assert_array_equal(radii[:-1], sizes[~small].astype('f'))
        np.testing.assert_allclose(radii[-1], np.cbrt(np.sum(sizes[small]**3)), rtol=1.e-6)
        np.testing.assert_allclose(np.sum(radii.astype(float)**3), .00031**3, rtol=1.e-6)

    def test_spray_footprint(self):
        bpy.ops.mesh.primitive_grid_add(size=.1, x_subdivisions=256, y_subdivisions=256)
        floor = bpy.context.object
        self.sc.frame_end = 1
        spacing = .1/256
        radius, height = .002, .0005
        mesh = self.water.data
        mesh.vertices[0].co = (spacing/2, spacing/2, height)
        for name, value in [('phase', 1.), ('radius', radius)]:
            mesh.attributes.new('liquid.' + name, 'FLOAT', 'POINT').data[0].value = value
        v.bake_wetness([floor])
        mesh = evaluated(floor)
        self.assertEqual(len(mesh.polygons), 256**2)
        field = wet._read(mesh.attributes[wet.NAME].data, 'color', 4)
        distance = np.linalg.norm(wet._points(mesh)[:, :2] - spacing/2, axis=1)
        footprint = np.sqrt(radius**2 - height**2)
        self.assertFalse(field[:, 2].any())
        self.assertTrue((field[distance <= footprint, 1] > 0).all())
        self.assertFalse(field[distance > footprint + spacing, 1].any())

    def test_spray_reaches_both_faces(self):
        # Two separate ledges, both touched by one drop. Their vertices
        # are outside the sphere. The closer tiny drop misses the ledges.
        mesh = bpy.data.meshes.new('Ledges')
        mesh.from_pydata([(x, y, z) for z in (0, -.001)
                          for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]],
                         [], [(0, 1, 2, 3), (4, 5, 6, 7)])
        film = wet.Film(mesh)
        drops = np.array([[0, 0, .0004], [.001, 0, .0005]])
        hits = film._hit(film.local, np.eye(4), drops, .005, np.array([.0001, .002]))
        self.assertGreater(hits[:4].max(), .8)
        self.assertGreater(hits[4:].max(), .8)

    def test_spray_on_folded_quad(self):
        # The drop touches the front triangle, but the only immersed
        # corner belongs to the back-facing half of this single polygon.
        for width, corner, centre, radius in [
                (1., (0, -.02, -.08), (0, .1, .05), .3),
                (.1, (0, -.04, -9.e-7), (0, .06, 1.e-7), .105)]:
            mesh = bpy.data.meshes.new('Fold')
            mesh.from_pydata([(-width, 0, 0), corner, (width, 0, 0), (0, 3*width, 0)],
                             [], [(0, 1, 2, 3)])
            film = wet.Film(mesh)
            hit = film._hit(film.local, np.eye(4), np.array([centre]), .005, np.array([radius]))
            self.assertGreater(hit[[0, 2, 3]].max(), 0)
            self.assertEqual(hit[1], 0)

    def test_coarse_spray(self):
        # Mirroring must keep the outward side of the plane. A drop
        # underneath and a drop beyond its radius should leave no mark.
        self.sc.frame_end = 1
        bpy.ops.mesh.primitive_plane_add(size=10)
        floor = bpy.context.object
        floor.scale.x = -1
        mesh = self.water.data
        mesh.clear_geometry()
        mesh.from_pydata([(.02, .02, .001), (-.25, .02, -.001), (.25, .02, .003)], [], [])
        for name, value in [('phase', 1.), ('radius', .002)]:
            attr = mesh.attributes.new('liquid.' + name, 'FLOAT', 'POINT')
            attr.data.foreach_set('value', np.full(3, value, 'f'))
        v.bake_wetness([floor])
        mesh = evaluated(floor)
        field = wet._read(mesh.attributes[wet.NAME].data, 'color', 4)
        self.assertFalse(field[:, 2].any())
        self.assertGreater(field[:, 1].max(), .8)
        self.assertFalse(field[np.abs(wet._points(mesh)[:, 0]) > .1, 1].any())

    def test_no_tick_to_extend(self):
        self.water['physika_liquid_clock'] = dict(first=1, steps=[])
        self.sc.frame_end = 1
        v.bake_wetness([self.wall])
        self.sc.frame_end = 2
        with self.assertRaisesRegex(ValueError, 'two liquid frames'):
            v.bake_wetness([self.wall])

    def test_extended_take(self):
        self.water['physika_liquid_clock'] = dict(first=1, steps=[.01, .1])
        self.sc.frame_end = 3
        v.bake_wetness([self.wall])
        self.sc.frame_end = 9
        v.bake_wetness([self.wall])
        stain = {}
        for frame in (9, 3, 5):
            self.sc.frame_set(frame)
            field = wet._read(evaluated(self.wall).attributes[wet.NAME].data, 'color', 4)
            elapsed = .11 + (frame-3)*.1
            self.assertAlmostEqual(float(field[:, 1].max()), np.exp(-elapsed/.38), places=5)
            stain[frame] = float(field[:, 0].max())
        self.assertAlmostEqual(stain[9] / stain[5], np.exp(-.4/8.), places=5)

    def test_clock(self):
        bpy.ops.rigidbody.world_add()
        self.sc.rigidbody_world.time_scale = .1
        v.bake_wetness([self.wall])
        self.sc.frame_set(5)
        a = evaluated(self.wall).attributes[wet.NAME]
        film = wet._read(a.data, 'color', 4)[:, 1]
        self.assertAlmostEqual(float(film.max()), np.exp(-.11/.38), delta=.01)


suite = unittest.defaultTestLoader.loadTestsFromTestCase(Wetness)
if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
    raise RuntimeError('Wetness safety tests failed')
