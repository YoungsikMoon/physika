# SPDX-License-Identifier: GPL-3.0-or-later
"""External finished liquid frames. Visibility and materials belong to Blender."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile

import bmesh
import bpy
from bpy.app.handlers import persistent
import numpy as np

from .export import animated

INDEX = "physika_surface"
TICK = "physika_surface_tick"
ERROR = "physika_surface_error"
DIGEST = "physika_volume_digest"
RUNOFF = "physika_runoff"
_has_runoff = False


def parent_directory(destination):
    target = destination or bpy.data.filepath
    parent = Path(target).parent if target else bpy.utils.user_resource(
        "DATAFILES", path="physika", create=True)
    if not parent:
        raise OSError("Save the project before baking water")
    return Path(parent)


def directory(destination):
    parent = parent_directory(destination)
    folder = Path(tempfile.mkdtemp(prefix="physika_water_",dir=parent))
    try:
        if os.name=="posix":
            # mkdtemp forces 0700 even in group-owned project directories.
            project = parent.stat()
            mode = project.st_mode & 0o3777
            # A private blend can live in a shared directory. Before the
            # first save to a new destination, use the current project's mode.
            blend = destination if destination and Path(destination).exists() else bpy.data.filepath
            if blend:
                saved = Path(blend).stat()
                readers = saved.st_mode & 0o044
                # With different groups either class can include people
                # denied by the other class on the saved project.
                if saved.st_gid!=project.st_gid and readers!=0o044:
                    readers = 0
                if not readers & 0o040:
                    mode &= ~0o070
                if not readers & 0o004:
                    mode &= ~0o007
            # A non-setgid project can belong to a supplementary group.
            # Keep that group on the files created inside the take too.
            if (mode >> 3 & 7)!=(mode & 7) and folder.stat().st_gid!=project.st_gid:
                os.chown(folder,-1,project.st_gid)
                mode |= 0o2000
            folder.chmod(mode)
    except BaseException:
        folder.rmdir()
        raise
    return folder


def publish(path):
    # Workers who can list the project need to read its finished files
    # even when the baking account has a more restrictive umask.
    if os.name=="posix":
        access = path.parent.stat().st_mode
        path.chmod(0o600 | (access & 0o044) | (path.stat().st_mode & access & 0o022))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def index(folder):
    # A file-backed Text gives Blender a native path for Save As, Save Copy,
    # Make Paths Relative and Find Missing Files. Unique name for relinking.
    path = folder/(folder.name+".txt")
    path.write_text("Physika water 1\nKeep this entire folder with the Blender project. "
                    "Enable Physika for playback and rendering.\n")
    publish(path)
    text = bpy.data.texts.load(str(path))
    text.use_fake_user = False
    if bpy.data.filepath and Path(bpy.data.filepath).drive == path.drive:
        text.filepath = bpy.path.relpath(str(path))
    return text


def geometry(mesh, coords, faces):
    indices = faces.ravel()
    starts = 3*np.arange(len(faces),dtype="i")
    mesh.vertices.add(len(coords))
    mesh.attributes["position"].data.foreach_set("vector",coords.ravel())
    if len(starts):
        mesh.loops.add(len(indices))
        mesh.attributes[".corner_vert"].data.foreach_set("value",indices)
        mesh.polygons.add(len(starts))
        mesh.polygons.foreach_set("loop_start",starts)
        mesh.update(calc_edges=True)
        mesh.shade_smooth()
    else:
        mesh.update()


def store(mesh, folder, tick):
    # Save final binary32 positions (including domain-origin correction),
    # triangle order, velocities, seeds and whitewater exactly as installed.
    xyz = np.empty((len(mesh.vertices),3),"f")
    faces = np.empty((len(mesh.polygons),3),"i")
    mesh.attributes["position"].data.foreach_get("vector",xyz.ravel())
    if len(faces):
        mesh.attributes[".corner_vert"].data.foreach_get("value",faces.ravel())
    fields = dict(frame=np.array(f"{folder.name}/{tick}"))
    for attr in mesh.attributes:
        if attr.name in {"velocity","id"} or attr.name.startswith("liquid."):
            vector = attr.data_type=="FLOAT_VECTOR"
            dtype = {"INT":"i","BOOLEAN":"?"}.get(attr.data_type,"f")
            values = np.empty(xyz.shape if vector else len(xyz),dtype)
            attr.data.foreach_get("vector" if vector else "value",values.ravel())
            # Caps and spray each occupy a contiguous part of the mesh.
            # Store just the occupied rows. Inspect bits to keep -0.0 exact.
            start = 0
            if attr.name not in {"velocity","liquid.foam"} and len(values):
                words = values.view("u4") if values.itemsize==4 else values
                live = words.any(axis=1) if vector else words!=0
                start = int(live.argmax())
                end = len(live)-int(live[::-1].argmax()) if live[start] else 0
                values = values[start:end].copy()
            fields[f"{start}-{attr.name}"] = values
    path = folder/f"{tick}.npz"
    with path.open("xb") as stream:
        np.savez(stream,xyz=xyz,faces=faces,**fields)
    publish(path)
    mesh[TICK] = tick
    mesh.clear_geometry()


class _WrongFrame(ValueError):
    pass


def _read(path, take, tick, mesh=None):
    with np.load(path,allow_pickle=False) as data:
        if data["frame"].item()!=f"{take}/{tick}":
            raise _WrongFrame(f"Wrong liquid frame in {path}")
        xyz, faces = data["xyz"], data["faces"]
        if (xyz.dtype!="f" or xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all() or
            faces.dtype!="i" or faces.ndim!=2 or faces.shape[1]!=3 or
            (faces.size and (faces.min()<0 or faces.max()>=len(xyz)))):
            raise ValueError("Invalid liquid triangles")
        if mesh is not None:
            geometry(mesh,xyz,faces)
        for key in data.files:
            if key in {"xyz","faces","frame"}:
                continue
            offset, name = key.split("-",1)
            start = int(offset)
            values = data[key]
            vector = values.ndim==2
            kind = "FLOAT_VECTOR" if vector else {"<i4":"INT","|b1":"BOOLEAN","<f4":"FLOAT"}[values.dtype.str]
            if (not (name in {"velocity","id"} or name.startswith("liquid.")) or
                values.ndim not in (1,2) or not 0<=start<=len(xyz)-len(values) or
                (vector and (values.dtype!="f" or values.shape[1]!=3)) or
                (values.dtype=="f" and not np.isfinite(values).all())):
                raise ValueError("Invalid liquid attribute")
            if mesh is None:
                continue
            if len(values)!=len(xyz):
                full = np.zeros(xyz.shape if vector else len(xyz),values.dtype)
                full[start:start+len(values)] = values
                values = full
            mesh.attributes.new(name,kind,"POINT").data.foreach_set(
                "vector" if vector else "value",values.ravel())


def load(mesh, path, take):
    if not mesh.library:
        return _read(path,take,mesh[TICK],mesh)
    # RNA foreach_set silently skips writes to linked IDs. Transfer the
    # complete buffer through BMesh without making the asset local.
    with bpy.data.temp_data() as scratch:
        buffer = scratch.meshes.new("Liquid")
        _read(path,take,mesh[TICK],buffer)
        bm = bmesh.new(use_operators=False)
        try:
            bm.from_mesh(buffer)
            bm.to_mesh(mesh)
        finally:
            bm.free()


def _source(mesh, tick=None):
    text = mesh.get(INDEX)
    if not text or not text.filepath:
        raise ValueError("Missing Physika water index")
    ref = Path(bpy.path.abspath(text.filepath,library=text.library))
    path = ref.parent/f"{mesh[TICK] if tick is None else tick}.npz"
    if not ref.is_file():
        raise FileNotFoundError(ref)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path,ref.stem


def ensure(mesh):
    path,take = _source(mesh)
    if not mesh.vertices:
        load(mesh,path,take)


@contextmanager
def export_frame(mesh):
    if TICK not in mesh:
        yield mesh
        return
    # Playback can evict a frame at any seek. Give the exporter a private
    # read of the same columns, without populating or clearing a live ID.
    path,take = _source(mesh)
    with bpy.data.temp_data() as scratch:
        buffer = scratch.meshes.new("Liquid export")
        _read(path,take,mesh[TICK],buffer)
        yield buffer


def _objects(scene, *, render=False):
    # Layer exclusions apply to the scene tree. An instance can still
    # reference an excluded collection or contain further instances.
    pending = ([layer.layer_collection for layer in scene.view_layers if layer.use]
               if render else [scene.collection])
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if isinstance(node,bpy.types.LayerCollection):
            if node.exclude:
                continue
            group = node.collection
        else:
            group = node
        if render and group.hide_render:
            continue
        pending.extend(node.children)
        for obj in group.objects:
            if obj.instance_type=="COLLECTION" and obj.instance_collection:
                # Preflight runs before Blender chooses the render frame.
                # Only a static visibility setting can rule out the whole take.
                if not render or not obj.hide_render or animated(obj,lambda path: path=="hide_render"):
                    pending.append(obj.instance_collection)
            yield obj


def _streamed(objects):
    for obj in objects:
        if ((obj.type=="MESH" and obj.get("physika_liquid")) or
            (obj.type=="VOLUME" and obj.get("physika_mist"))) and TICK in obj.data:
            yield obj


def runoff(scene, *, render=False):
    if _has_runoff:
        from . import wetness
        yield from wetness.caches(_objects(scene,render=render),render=render)


def _payloads(obj, scene=None, fixed=0):
    data = obj.data
    source = data.get("physika_parcels")
    if not source or TICK not in source.data:
        return (data,)
    # Keep the viewport ready for a live engine or material switch.
    # During a render only the selected representation is needed.
    if scene is None:
        return data,source.data
    from .liquid_air import steps
    gas = source.data[TICK].startswith("plume")
    cycles = getattr(scene,"cycles",None)  # Absent while its extension is disabled.
    if obj.get("physika_scatter") and fixed>=steps(gas):
        return data,source.data
    if obj.get("physika_scatter") and (scene.render.engine.startswith("BLENDER_EEVEE") or
            cycles and min(cycles.volume_bounces,cycles.max_bounces)<steps(gas)):
        return (source.data,)
    return (data,)


def _frames(scene, *, render=False):
    # Preflight precedes frame selection. Keyed or driven path limits
    # can switch representations within the job.
    fixed = 0
    if render and scene.render.engine=="CYCLES" and scene.animation_data and hasattr(scene,"cycles"):
        limits = [getattr(scene.cycles,key) for key in ("max_bounces","volume_bounces")
                  if not animated(scene,lambda path: path=="cycles."+key)]
        if len(limits)<2:
            fixed = min(limits,default=float("inf"))
    for obj in _streamed(_objects(scene,render=render)):
        yield from _payloads(obj,scene if render else None,fixed)


def window(objects, time, graph=None):
    # Blender resolves keys, NLA and drivers before frame_change_post.
    # During a render the original object can still show the viewport time.
    # Collect every user's demand before evicting any shared datablock.
    frames = {}
    visible = set()
    neighbours = set()
    for obj in _streamed(objects):
        data = obj.data
        payloads = _payloads(obj)
        for item in payloads:
            frames[item] = None
        current = obj.evaluated_get(graph) if graph else obj
        # After a mesh update Blender can recopy the original (other
        # scene's) visibility over a render or scene copy. Re-evaluate
        # animation in that graph when the two clocks disagree.
        if graph and (obj.hide_render!=current.hide_render or obj.hide_viewport!=current.hide_viewport):
            obj.update_tag(refresh={"TIME"})
        if current.hide_render and current.hide_viewport:
            continue
        visible.update(_payloads(obj,graph.scene) if graph and graph.mode=="RENDER" else payloads)
        if isinstance(data,bpy.types.Mesh):
            take,tick = data.get(INDEX),data[TICK]
            neighbours.update(((take,tick-1),(take,tick+1)))

    needed = []
    for data in frames:
        mesh = isinstance(data,bpy.types.Mesh)
        if mesh and data.is_editmode:
            continue
        # Prefetch at whole frames. Shutter samples may use neighbours
        # without fetching a new pair at every fraction of a frame.
        if data in visible or (mesh and (data.get(INDEX),data[TICK]) in neighbours
                               and (time==int(time) or data.vertices)):
            needed.append(data)
        else:
            if mesh and data.vertices:
                data.clear_geometry()
            if ERROR in data:
                _check(data)
    return needed


class _CachedVolumeError(Exception):
    """The published bytes match but Blender still rejects this path."""


@lru_cache(maxsize=4096)
def _validate(path, take, tick, stamp, expected):
    # Keep only successful file identities, never arrays or Blender IDs.
    if take is not None:
        _read(path,take,tick)
    else:
        # Grid metadata alone misses truncated voxel data. Verify the
        # published bytes before Blender caches a read error by pathname.
        if expected and digest(path)!=expected:
            raise ValueError("Damaged liquid volume")
        with bpy.data.temp_data() as scratch:
            volume = scratch.volumes.new("Mist")
            volume.filepath = str(path)
            if not volume.grids.load() or not volume.grids:
                if expected:
                    raise _CachedVolumeError
                raise ValueError("Invalid liquid volume")


def _check(data, populate=False, *, tick=None):
    if tick is None:
        tick = data[TICK]
    mesh = isinstance(data,bpy.types.Mesh)
    path = None
    try:
        if mesh:
            path,take = _source(data,tick)
        elif not data.packed_file:
            path = Path(bpy.path.abspath(data.filepath,library=data.library))
            take = None
            if not path.is_file():
                raise FileNotFoundError(path)
        if mesh and populate and not data.vertices:
            load(data,path,take)
        elif path and (not populate or ERROR in data):
            info = path.stat()
            stamp = info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns
            _validate(path,take,tick,stamp,data.get(DIGEST))
            if not mesh and data.grids.error_message:
                # After a missing file returns, Blender can retain the
                # previous error until the first successful read is unloaded.
                data.grids.load()
                data.grids.unload()
                if not data.grids.load():
                    raise _CachedVolumeError
    except _CachedVolumeError:
        # Bad headers can poison Blender's path cache for the entire
        # process. Block rendering but don't save a false missing-file error.
        if ERROR in data:
            del data[ERROR]
        return f"Liquid frame {data[TICK]} restored. Restart Blender to reload {path}"
    except Exception as exc:
        if mesh and populate:
            data.clear_geometry()
        if isinstance(exc,(_WrongFrame,FileNotFoundError)) or path is None:
            reason = str(exc)
        else:
            reason = f"Cannot read {path}"
        if mesh and data.get("physika_air"):
            message = f"Liquid scattering unavailable. Restore {tick}.npz in the water folder. {reason}"
        else:
            message = f"Liquid frame {tick} unavailable. Restore its water folder. {reason}"
        if data.get(ERROR)!=message:
            print(message,flush=True)
            data[ERROR] = message
        return message
    if ERROR in data:
        del data[ERROR]


def _scenes(scene, *, render=False):
    # A scene strip or Render Layers node can advance another scene's
    # playhead on the same render job. Only the outer job locks the UI.
    pending = [scene]
    seen = set()
    while pending:
        source = pending.pop()
        if not source or source in seen:
            continue
        seen.add(source)
        if isinstance(source,bpy.types.Scene):
            yield source
            if not render:
                pending.append(source.background_set)
            if not render and source.sequence_editor:
                pending.extend(strip.scene for strip in source.sequence_editor.strips_all
                               if strip.type=="SCENE")
            # Blender renders the outer compositor's unmuted Render Layers
            # even with disconnected outputs. It skips input compositors.
            if render and (source!=scene or not source.render.use_compositing):
                continue
            if bpy.app.version<(5,0,0):
                if not render or source.use_nodes:
                    pending.append(source.node_tree)
            else:
                pending.append(source.compositing_node_group)
        else:
            for node in source.nodes:
                if render and node.mute:
                    continue
                if node.bl_idname=="CompositorNodeRLayers":
                    pending.append(node.scene)
                elif not render and node.type=="GROUP":
                    pending.append(node.node_tree)


def lock_interface(scene):
    # Blender reads this setting before render_init. A collection can be
    # instanced after library import, with no intervening frame change.
    # Even a render-hidden instance shares meshes with the viewport.
    # A linked Scene can render directly. Its lock is session-local.
    if not scene.render.use_lock_interface and any(
            next(_streamed(_objects(source)),None) is not None or next(runoff(source),None)
            for source in _scenes(scene)):
        scene.render.use_lock_interface = True


@persistent
def show_water(scene, graph=None):
    if bpy.data.volumes:
        from . import liquid_air
        liquid_air.sync(_objects(scene))
    lock_interface(scene)
    for data in window(_objects(scene),scene.frame_current_final,graph):
        _check(data,populate=True)
    if _has_runoff:
        from . import wetness
        for data in runoff(scene):
            if wetness.seek(data,scene):
                _check(data,populate=True)


@persistent
def edited(scene, graph):
    # Editing keys or strips at the parked playhead changes the evaluated
    # objects without a frame change. Never service viewport edits from
    # inside an interactive render.
    lock_interface(scene)
    if graph.mode!="VIEWPORT" or bpy.app.is_job_running("RENDER"):
        return
    if any(update.id.id_type=="OBJECT" and
           (update.id.get("physika_liquid") or update.id.get("physika_mist"))
           for update in graph.updates):
        show_water(scene,graph)
    elif bpy.data.volumes and any(update.id.id_type in {"OBJECT","VOLUME","MATERIAL","NODETREE"}
                                  for update in graph.updates):
        from . import liquid_air
        liquid_air.sync(_objects(scene))


class _FailedRender(bpy.types.RenderEngine):
    """Handlers swallow exceptions. An engine report cancels both F12 and -a."""
    bl_idname = "PHYSIKA_MISSING_WATER"
    bl_label = "Missing liquid frame"

    def render(self, graph):
        self.report({"ERROR"},self.message)


def _render_data(scene):
    yield from _frames(scene,render=True)
    yield from runoff(scene,render=True)


def _check_take(data):
    if RUNOFF not in data:
        return _check(data)
    # Wetness streams many frames through one mesh. Validate the take
    # without evicting the playhead or writing a different tick into it.
    first,last = data[RUNOFF]
    for tick in range(first,last+1):
        if message := _check(data,tick=tick):
            return message


@persistent
def preflight(scene, *args):
    # render_init precedes even the first frame selection for -f and -a.
    # Check the take once per job, including frames resident at save time.
    seen = set()
    for source in _scenes(scene,render=True):
        if bpy.data.volumes:
            from . import liquid_air
            liquid_air.sync(_objects(source,render=True))
        for data in _render_data(source):
            if data in seen:
                continue
            seen.add(data)
            message = _check_take(data)
            if not message:
                continue
            _FailedRender.message = message
            render = scene.render
            _FailedRender.previous = render.engine,render.use_compositing,render.use_sequencer,scene.camera
            bpy.utils.register_class(_FailedRender)
            # A composite of other scenes can bypass the outer engine.
            # It may also rely entirely on the input scene for its camera.
            render.use_compositing = render.use_sequencer = False
            if not scene.camera:
                scene.camera = source.camera
            render.engine = _FailedRender.bl_idname
            return


@persistent
def finish(scene, *args):
    if scene.render.engine==_FailedRender.bl_idname:
        render = scene.render
        render.engine,render.use_compositing,render.use_sequencer,scene.camera = _FailedRender.previous
        del _FailedRender.previous
        bpy.utils.unregister_class(_FailedRender)


def _handlers():
    h = bpy.app.handlers
    return ((h.depsgraph_update_post,edited),
            (h.frame_change_post,show_water),(h.render_init,preflight),
            (h.render_cancel,finish),(h.render_complete,finish))


def refresh():
    # During add-on enable Blender can withhold access to bpy.data. Recheck
    # after file load. Unrelated shots should pay no per-frame scene scan.
    meshes = getattr(bpy.data,"meshes",None)
    global _has_runoff
    _has_runoff = meshes is None or any(RUNOFF in mesh for mesh in meshes)
    needed = (_has_runoff or any(TICK in mesh for mesh in meshes)
              or any(TICK in volume or "physika_parcels" in volume for volume in bpy.data.volumes))
    if needed and meshes is not None:
        for scene in bpy.data.scenes:
            lock_interface(scene)
    for handlers,fn in _handlers():
        if needed and fn not in handlers:
            handlers.append(fn)
        elif not needed and fn in handlers:
            handlers.remove(fn)
    return needed


@persistent
def sync(*args):
    if refresh() and bpy.context.scene:
        show_water(bpy.context.scene)


def warning(scene):
    if show_water in bpy.app.handlers.frame_change_post:
        for data in _frames(scene):
            if ERROR in data:
                return data[ERROR]
        for data in runoff(scene):
            if ERROR in data:
                return data[ERROR]


def register():
    for handlers in events():
        if sync not in handlers:
            handlers.append(sync)
    refresh()


def unregister():
    for handlers in events():
        if sync in handlers:
            handlers.remove(sync)
    for handlers,fn in _handlers():
        if fn in handlers:
            handlers.remove(fn)
    _validate.cache_clear()


def events():
    h = bpy.app.handlers
    return h.load_post,h.undo_post,h.redo_post,h.blend_import_post
