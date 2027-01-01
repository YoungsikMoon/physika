"""Run in a disposable Blender with --background --disable-autoexec --python-exit-code 1."""
import importlib
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import bpy
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
import physika
if "__physika_api__" in vars(physika):
    bpy.ops.wm.read_homefile(use_empty=True)
    physika = physika._addon
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    physika.register()
OWNERS = importlib.import_module(".records",physika.__name__).OWNERS
liquid = importlib.import_module(".liquid",physika.__name__)

scene = bpy.context.scene
assert physika.liquid_playback.show_water not in bpy.app.handlers.frame_change_post
bpy.ops.mesh.primitive_cube_add()
source = bpy.context.object
scene[OWNERS] = {"source":source}
rows = [dict(targets=["source"],name="Water",voxel=.02)]


def samples(*args):
    for tick in range(-2,11):
        if tick == 4:
            continue
        xyz = np.array([[0,0,tick],[1,0,tick],[0,1,tick]],"f")
        faces = np.array([[0,1,2]],"i")
        yield tick+2, ((xyz,faces,np.arange(3,dtype="f"),xyz*2),None,None)


def check(sc, tick):
    sc.frame_set(tick)
    frames = list(liquid.generated(sc))
    active = [o for o in frames if not o.hide_render]
    expected = tick != 4 and -2 <= tick <= 10
    assert len(active) == int(expected), (tick,active)
    loaded = [o for o in frames if len(o.data.vertices)]
    assert len(loaded)<=3, (tick,len(loaded))
    if expected:
        mesh = active[0].data
        assert mesh.vertices[0].co.z == tick
        assert mesh.attributes["velocity"].data[2].vector.z == tick*2
        assert mesh.attributes["liquid.foam"].data[2].value == 2
        assert mesh.polygons[0].use_smooth
        graph = bpy.context.evaluated_depsgraph_get()
        assert active[0].evaluated_get(graph).data.vertices[0].co.z == tick


with tempfile.TemporaryDirectory() as root, patch.object(liquid,"_frames",samples):
    folder = Path(root)/"shot"
    folder.mkdir()
    path = folder/"take.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    with liquid.install(rows,None,scene,-2,10):
        pass
    assert physika.liquid_playback.show_water in bpy.app.handlers.frame_change_post
    for k in [1,9,-2,5,4,3,10,-3,11,7]:
        check(scene,k)
    before = set(Path(root).glob("**/physika_water_*"))
    texts = set(bpy.data.texts.keys())
    # A short write must restore the previous generation, including its
    # text reference, and discard only the interrupted folder.
    with patch.object(np,"savez",side_effect=OSError("full disk")):
        try:
            with liquid.install(rows,None,scene,-2,10):
                raise AssertionError("Published a partial take")
        except OSError as error:
            assert "full disk" in str(error)
    assert set(Path(root).glob("**/physika_water_*")) == before
    assert set(bpy.data.texts.keys()) == texts
    check(scene,7)
    assert scene.render.use_lock_interface
    # Both ends of a centered shutter already fit in the current window.
    disk = physika.liquid_playback
    with patch.object(disk,"load",wraps=disk.load) as reads:
        for frame in (6,7):
            scene.frame_set(frame,subframe=.75 if frame==6 else .25)
            assert all(o.data.vertices for o in liquid.generated(scene) if not o.hide_render)
        assert not reads.call_count, reads.call_count
    # If the CLI successfully saves a copy before the live transaction
    # fails, that saved copy keeps the new generation.
    delivery = Path(root)/"delivery"/"shot.blend"
    delivery.parent.mkdir()
    try:
        with liquid.install(rows,None,scene,-2,10,destination=delivery) as publication:
            bpy.ops.wm.save_as_mainfile(filepath=str(delivery),copy=True,relative_remap=True)
            publication.commit()
            raise RuntimeError("after save")
    except RuntimeError as error:
        assert str(error) == "after save"
    check(scene,1)
    check(scene,7)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    copy = Path(root)/"copy.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(copy),copy=True,relative_remap=True)
    bpy.ops.wm.open_mainfile(filepath=str(copy),use_scripts=False)
    check(bpy.context.scene,-1)
    bpy.ops.wm.open_mainfile(filepath=str(delivery),use_scripts=False)
    check(bpy.context.scene,-2)
    assert len(list(delivery.parent.glob("physika_water_*/-2.npz"))) == 1
    folder = folder.rename(Path(root)/"moved")
    bpy.ops.wm.open_mainfile(filepath=str(folder/path.name),use_scripts=False)
    check(bpy.context.scene,2)
    bpy.ops.scene.new(type="FULL_COPY")
    check(bpy.context.scene,8)
    bpy.context.window.scene = bpy.data.scenes["Scene"]
    check(bpy.context.scene,-1)
    cache, = folder.glob("physika_water_*")
    # A file someone moved must not silently become an empty tick or display
    # geometry from another take. Put it back and seek without rebaking.
    lost = (cache/"6.npz").rename(cache/"away")
    sc = bpy.context.scene
    sc.frame_set(6)
    broken, = (o for o in liquid.generated(sc) if not o.hide_render)
    assert not broken.data.vertices and "6.npz" in broken.data["physika_surface_error"]
    # A different take may have the same frame numbers. Its files cannot
    # silently stand in for this shot's water after a manual restore.
    other, = delivery.parent.glob("physika_water_*/6.npz")
    (cache/"6.npz").write_bytes(other.read_bytes())
    sc.frame_set(6)
    assert "Wrong liquid frame" in broken.data["physika_surface_error"]
    lost.replace(cache/"6.npz")
    check(sc,6)
    assert "physika_surface_error" not in broken.data
    with tempfile.TemporaryDirectory() as tmp:
        liquid.export_liquid(next(o for o in liquid.generated(sc) if o.name=="Liquid 0001"),Path(tmp)/"one.npz")
        with np.load(Path(tmp)/"one.npz") as data:
            assert data["vertices"][0,2] == 1
    bpy.ops.ed.undo_push(message="Installed water")
    physika.clear(of=broken)
    assert not list(liquid.generated(sc))
    bpy.ops.ed.undo_push(message="Clear water")
    bpy.ops.ed.undo()
    check(bpy.context.scene,9)
    bpy.ops.ed.redo()
    assert not list(liquid.generated(bpy.context.scene))
    assert (cache/"6.npz").exists()
    # A full scene copy still owns the same immutable take.
    bpy.context.window.scene = bpy.data.scenes["Scene.001"]
    check(bpy.context.scene,3)
    original = bpy.context.scene
    check(original,9)
    bpy.ops.scene.new(type="LINK_COPY")
    linked = bpy.context.scene
    check(linked,2)
    bpy.context.window.scene = original
    bpy.context.view_layer.update()
    visible, = [o for o in liquid.generated(original) if not o.hide_render]
    assert visible.data.vertices[0].co.z == 9
    check(original,9)
    bpy.data.scenes.remove(linked)
    # File > External Data > Find Missing Files must repair the path
    # even if the user renamed the directory while moving the cache.
    sc = bpy.context.scene
    relocated = cache.rename(Path(root)/"relocated")
    sc.frame_set(1)
    assert physika.liquid_playback.warning(sc)
    bpy.ops.file.find_missing_files(directory=str(relocated))
    check(sc,1)
    assert not physika.liquid_playback.warning(sc)
print("Liquid disk playback passed")
