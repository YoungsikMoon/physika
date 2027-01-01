# SPDX-License-Identifier: GPL-3.0-or-later
import sys


def _start_fresh(namespace):
    """Enabling an add-on whose package is still imported, such as an earlier version disabled in this
    session (0.1.0 included), makes Blender reload only this file in place. Python would then hand back the
    earlier version's submodules and keep its names here, so start from what a fresh import has."""
    if "worker" in namespace:
        namespace["worker"].stop()
    for name in [name for name in namespace if not name.startswith("__") and name not in {"sys", "_start_fresh"}]:
        del namespace[name]
    for name in [name for name in sys.modules if name.startswith(namespace["__name__"] + ".")]:
        del sys.modules[name]


_start_fresh(globals())
del _start_fresh

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import errno
import json
import os
import sys
from pathlib import Path
import tempfile
from queue import SimpleQueue, Empty
from threading import Thread
from time import perf_counter

import bpy
from bpy.app.handlers import persistent

from .dynamics import frame_position
from .liquid import (bake_liquid, export_liquid, float_box, install as install_liquid, generated as liquid_objects,
                     is_generated as is_liquid_frame,
                     retire as retire_liquid)
from . import liquid_quality
from .liquid_quality import liquid_domain
from . import worker, intent_v2, cache, debris as chips, dust, take, impact, manta_import, particles, cloth as sheets, cloth_panel, soft, soft_panel, strands, strands_curves, strands_panel
from .records import debris, fire, liquid, force, smoke, intent, remove, old_notes, OWNERS
from .schema import Error, help, public
from .preview import preview
from . import liquid_playback, liquid_recovery, wetness
from .wetness import bake as bake_wetness, clear as clear_wetness
from .fracture import PHYSIKA_OT_fracture, fracture
from .export import bake_sizes, export, mib, root_slot

ENGINE = Path(__file__).parent / "bin" / {
    "darwin": "macos-arm64/physika_engine",
    "linux": "linux-x64/physika_engine",
    "win32": "windows-x64/physika_engine.exe",
}[sys.platform]
active_bake = None
last_report = None
_last_update = 0


@contextmanager
def bake_resources(scene, recorded=None, *, saving=False):
    try:
        yield
    except (MemoryError, OSError, RuntimeError) as exc:
        if isinstance(exc, Error) or str(exc).startswith("ERROR "):
            raise
        code = getattr(exc, "errno", None)
        if isinstance(exc, OSError) and (
                code in (errno.EACCES, errno.EPERM, errno.EROFS, errno.EIO, errno.ENAMETOOLONG)
                or saving and code in (errno.ENOENT, errno.ENOTDIR)
                or getattr(exc, "winerror", None) in (3, 206)):
            if saving:
                fix = "Choose a short path in an existing, writable output folder and retry."
                raise Error("bake", "output_path", f"Cannot save the output. {exc}. {fix}", fix) from exc
            fix = "Use short, writable paths for the cache and temporary folders."
            raise Error("bake", "path", f"Cannot access a bake file. {exc}. {fix}", fix) from exc
        memory = isinstance(exc, MemoryError) or code == errno.ENOMEM
        disk = code in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
        file_limit = code == errno.EFBIG
        if isinstance(exc, RuntimeError):
            # Blender and OpenVDB can turn native I/O errors into text reports.
            message = str(exc).lower()
            disk = any(text in message for text in ("no space left on device", "disk full",
                                                    "not enough space on the disk", "disk quota exceeded"))
            file_limit = "file too large" in message
        if not (memory or disk or file_limit):
            raise
        world = scene.rigidbody_world
        frames = world.point_cache.frame_end - world.point_cache.frame_start + 1 if world else 0
        slots = sum(map(root_slot, world.collection.all_objects)) if world and world.collection else 0
        motion, cache_bytes, ram = bake_sizes(frames, slots, slots if recorded is None else recorded)
        if memory:
            detail = f"Out of memory during Blender bake. Poses and cache alone need about {mib(ram)} MiB."
            if str(exc):
                detail += f" {str(exc).rstrip('.')}."
            action = "Use fewer frames or bodies, or run with more memory."
        else:
            phase = "saving the .blend file" if saving else "writing the Blender bake"
            resource = "File size limit reached" if file_limit else "Out of disk space or disk quota"
            detail = f"{resource} while {phase}. Allow about {mib(cache_bytes if saving else motion + cache_bytes)} MiB for rigid bake data."
            action = ("Raise the file size limit or use fewer frames or bodies." if file_limit
                      else "Free disk space or use fewer frames or bodies.")
        raise Error("bake", "memory" if memory else "disk", f"{detail} {action}", action,
                    estimate={"bytes": ram if memory else cache_bytes if saving else motion + cache_bytes}) from exc


def executable(binary=None):
    if binary is None:
        binary = ENGINE
    if not binary.is_file():
        raise RuntimeError(f"Physika engine missing from the extension: {binary}")
    if not os.access(binary, os.X_OK):
        binary.chmod(binary.stat().st_mode | 0o100)
    return binary


def shared_collections(scene, owner=None):
    local = {scene.collection, *scene.collection.children_recursive}
    shared = set()

    def external_user(user):
        if isinstance(user, bpy.types.Scene):
            return user != scene  # e.g. its rigid world can use a collection outside its tree
        if isinstance(user, bpy.types.NodeTree):
            return True
        if not isinstance(user, bpy.types.Object) or user == owner:
            return False
        # Object.copy() retains the cloth source's collection references.
        # Only the staged copy and this scene's playback belong to this bake.
        # Copies in other scenes can use the collection as a modifier operand.
        return not (owner is not None and user.type == 'MESH' and user.get("physika_domain") == owner
                    and user.users_scene in ((), (scene,)))

    # Includes Empty and particle instances, Collection Info socket defaults, nested node groups,
    # collection inputs on Geometry Nodes modifiers and modifier operands.
    for collection, users in bpy.data.user_map(subset=local.union(bpy.data.collections)).items():
        if any(external_user(user) for user in users):
            shared.add(collection)
            shared.update(collection.children_recursive)
    # Particle settings also reference effector and collision filter groups, so count only the
    # collections they instance (whatever the possibly animated render mode).
    for settings in bpy.data.particles:
        if settings.instance_collection:
            shared.add(settings.instance_collection)
            shared.update(settings.instance_collection.children_recursive)
    return local, shared


def baked(scene):
    return bool(scene.rigidbody_world and scene.rigidbody_world.point_cache.is_baked)


def _partial_world(scene):
    return cache.ORIGINAL_END in scene and cache.COUPLED not in scene


def _world_playback(scene):
    return cache.WORLD in scene or _partial_world(scene)


def _check_scene(scene):
    if scene != bpy.context.scene or not scene.is_editable or bpy.context.mode != 'OBJECT':
        raise RuntimeError("Use the active editable scene in Object Mode")
    if active_bake is not None:
        raise RuntimeError("A bake is already running")
    native_rebake(scene)
    if baked(scene) and not _world_playback(scene):
        raise RuntimeError("Free the existing rigid body bake first")


@public("inspect", "Open the project in Blender.")
def inspect():
    """Describe saved declarations and current playback without running a solver."""
    scene = bpy.context.scene
    outputs = _bakes(scene)
    return dict(ok=True, intent=intent(), baked=baked(scene) or bool(outputs),
                resumable=False, take=None, outputs=outputs, warnings=old_notes())


@public("hair", "Pass a mesh whose hair has Hair Dynamics on, or a Curves object.")
def bake_hair(obj=None):
    """Bake one hair system with Hair Dynamics, or Curves hair, into its own cache."""
    if active_bake is not None:
        raise RuntimeError("A bake is already running")
    return strands.bake(obj or bpy.context.object)


@public("bake", "Use the active editable scene in Object Mode.")
def bake(scene=None):
    """Bake the active scene synchronously and return the report."""
    return bake_project(bpy.context.scene if scene is None else scene, None, None)


def bake_project(scene, destination, save):
    job = _Bake()
    job.destination = destination
    job.save = save
    try:
        _check_scene(scene)
        job.start_engine(bpy.context)
        while job.consume():
            pass
        return job.finish()
    except Error:
        raise
    except (ValueError, RuntimeError, OSError) as exc:
        raise Error("bake", "unsupported", str(exc), "Check the active scene and rigid body settings.") from exc
    finally:
        job.cleanup()


@public("cloth", "Pass a local mesh of this scene, a material from help('cloth') and an existing vertex group.")
def cloth(obj, material="cotton", pins=None):
    """Give a mesh Blender's Cloth modifier with a fabric's preset, or set the one that it has."""
    return sheets.dress(obj, material, pins)


@public("cloth", "Pass a mesh with a Cloth modifier, or a closed one with a Soft Body modifier.")
def bake_cloth(obj=None, from_this_frame=False):
    """Bake one Cloth modifier, or a solid Soft Body, into its own cache. from_this_frame keeps the frames up to the current one."""
    if active_bake is not None:
        raise RuntimeError("A bake is already running")
    return sheets.bake(obj or bpy.context.object, from_this_frame)


def _redraw_properties():
    # Modal cancellation changes operator polls without changing scene data.
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'PROPERTIES':
                area.tag_redraw()


class _Bake:
    completed = 0
    process = timer = temp = sampler = None
    going_on = shown = None # what the panel says until a new frame comes
    changed = False
    destination = save = saved = None
    cancelled = False

    def start_engine(self, context, *, recover=False):
        with bake_resources(context.scene):
            self.export_and_launch(context, recover)

    def export_and_launch(self, context, recover):
        global active_bake
        active_bake = self
        self.retry = ExitStack()
        self.warnings = old_notes()
        self.start = perf_counter()
        self.scene = context.scene
        self.wm = context.window_manager
        if not bpy.data.filepath:
            raise RuntimeError("Save the .blend file before baking")
        if self.scene.get(impact.CACHE) and not _world_playback(self.scene):
            raise RuntimeError("Use Physika Clear to remove the previous impact playback before baking again.")
        engine = executable()
        # Budget the tile stream and VDBs together on the project drive.
        rows = intent()
        self.liquids = [r for r in rows if r["kind"]=="liquid"]
        self.dust = [r for kind in ("smoke", "fire") for r in rows if r["kind"] == kind]
        self.debris = [r for r in rows if r["kind"] == "debris"]
        if recover and not self.liquids:
            raise ValueError("No liquid records match the interrupted bake.")
        project = (self.destination or Path(bpy.data.filepath)).parent if self.dust or self.debris else None
        with bake_resources(self.scene, saving=bool(project and self.destination)):
            self.temp = tempfile.TemporaryDirectory(prefix="physika-", dir=project, ignore_cleanup_errors=True)
        root = Path(self.temp.name)
        self.output = root / "result.vsim"
        source = root / "input.vsim"
        if self.dust and not self.liquids:
            # Fire can sample wooden pieces discovered during body export.
            surfaces = any(r["kind"] == "fire" for r in self.dust)
            self.launch(worker.Request(engine, "export", "flows" if surfaces else "gas", self.output))
        if _world_playback(self.scene):
            if not self.liquids:
                raise ValueError("Clear the existing liquid bake before baking a dry world.")
            cache.sync_targets(self.scene)
        else:
            cache.clear_sync(self.scene)
            cache.restore_parents(self.scene)
        # Stationary liquid boxes are read from matrix_world before rigid
        # sampling. Flush pending source edits made by scripts in this tick.
        if self.liquids:
            context.view_layer.update()
        (self.objects, self.first, self.last, self.animated, self.names,
         host_fields, self.parents) = export(self.scene, source, self.warnings.append, rows)
        if host_fields:
            from .fields import HostSampler
            self.sampler = HostSampler(self.scene, host_fields, self.first)
        # Drain the dependency updates caused by removing the sampling
        # scene before we start watching for edits during the modal bake.
        context.view_layer.update()
        self.exported = perf_counter()
        if self.liquids:
            self.saved = self.retry.enter_context(
                liquid_recovery.session(self.scene, None, engine, source, self.first, None))
            if host_fields:
                # Future Blender callbacks aren't part of the serialized scene.
                self.saved.resume, self.saved.source = -1, source
            if recover:
                self.output = self.saved.recover()
                frames = liquid_recovery.count(self.output)
                end = self.first + frames - 1
                if end > self.last:
                    raise ValueError("The saved take exceeds the rigid frame range.")
                full = end == self.last
                if not full and liquid_recovery.protected(self.scene, None, show=True):
                    raise ValueError("Clear the other playback before showing this incomplete world bake.")
                self.last = end
                self.apply(None)
                self.saved.complete = full
                return
            process = self.saved.launch(engine)
            self.output = self.saved.output
            self.launch(process)
        elif self.dust:
            self.process.send(intent_v2.export_path(source))
        else:
            self.launch(worker.Request(engine, "bake", source, self.output))

    def launch(self, process):
        self.requests = SimpleQueue()
        self.progress = self.error = self.summary = None
        self.process = process
        self.process.reader = Thread(target=self.drain)
        self.process.reader.start()

    def drain(self):
        # Only one SAMPLE can be outstanding. The engine waits for its reply.
        try:
            for line in self.process:
                if line.startswith(b"SAMPLE "):
                    self.requests.put(line)
                elif line.startswith(b"PROGRESS "):
                    self.progress, self.going_on = line, None
                elif line.startswith(b"RECOVERY "):
                    self.going_on = worker.going_on(line, self.first)
                    self.warnings.append(self.going_on)
                elif line.startswith(b"WARNING "):
                    self.warnings.append(line[8:].decode(errors="replace").strip())
                elif line.startswith(b"ERROR "):
                    self.error = line.decode(errors="replace").strip()
                elif line.startswith(b"DONE "):
                    self.summary = line[5:]
        finally:
            self.requests.put(None)

    def consume(self, timeout=None):
        if self.timer and self.progress:
            completed = int(self.progress.split()[1])
            if completed != self.completed:
                self.completed = completed
                _redraw_properties()
        if self.timer and self.going_on != self.shown:
            self.shown = self.going_on
            _redraw_properties()
        try:
            request = self.requests.get(timeout=timeout)
        except Empty:
            return None
        if request is None:
            return False
        with bake_resources(self.scene, len(self.objects)):
            self.process.send(self.sampler.reply(request))
        return True

    def result(self):
        if self.cancelled:
            raise InterruptedError("Bake cancelled")
        if self.process.returncode is None:
            raise RuntimeError("Lost the Physika worker response")
        if self.process.returncode:
            if self.error:
                if self.error.startswith("ERROR {"):
                    detail = json.loads(self.error[6:])
                    # Vulkan uses the same error code during the solve. The engine
                    # publishes the manifest after admission, before solving any frame.
                    if (detail["code"] == "gpu.driver" and detail.get("path") == "gpu.vulkan"
                            and not (self.output / "manifest.json").exists()):
                        detail.update(
                            detail=detail["message"],
                            message="The graphics driver couldn't start. Smoke, fire, dust and liquids can't bake. "
                                    "No bake was applied to the scene.",
                            fix="Update the graphics driver and restart the computer. On Windows server cards in "
                                "compute-only (TCC) mode, Vulkan is unavailable. To bake only rigid bodies, use "
                                "physika.remove(kind, name) to remove the smoke, fire, liquid and debris records listed "
                                "by physika.intent(), then run physika.bake().")
                    # Stable piece and link IDs are independent of solver order.
                    target = detail.get("target")
                    if detail["code"] == "rigid.invalid" and target and target != "0":
                        from .identity import REGISTRY
                        for row in json.loads(self.scene.get(REGISTRY, "[]")):
                            if target in (row["piece"], row["link"]):
                                message = detail["message"].removeprefix(target + ": ")
                                detail["message"] = f'{row["name"]}: {message}'
                                break
                    raise Error.from_engine(detail)
                if self.error.startswith("ERROR budget "):
                    code, size, message = self.error[13:].split(" ", 2)
                    module, reason = code.split(".")
                    details = {"estimate": {"bytes": int(size)}} if int(size) else {}
                    if module == "debris":
                        details["path"] = "amount"
                    fix = {
                        "debris.memory": "Reduce debris amount.",
                        "bake.events": "Reduce fragment count or stagger impacts.",
                        "bake.disk": "Free disk space or reduce frame count and cache size.",
                        "bake.memory": "Use fewer bodies or frames, or run with more memory.",
                    }[code]
                    raise Error(module, reason, message, fix, **details)
                # Body diagnostics start with the numeric ID assigned by export.
                ident, sep, detail = self.error.removeprefix("ERROR ").partition(": ")
                if sep and ident.isdecimal() and int(ident) < len(self.names):
                    raise RuntimeError(f"{self.names[int(ident)]}: {detail}")
                raise RuntimeError(self.error)
            if self.process.truncated:
                raise RuntimeError("Missing worker completion")
            code = self.process.returncode
            reason = f"signal {-code}" if code < 0 else f"exit code {code}"
            raise RuntimeError(f"Physika engine stopped unexpectedly ({reason})")
        if self.summary is None:
            raise ValueError("Missing engine summary")
        summary = json.loads(self.summary)
        breaks = summary["broken"]
        if type(breaks) is not int or breaks < 0:
            raise ValueError("Invalid break count")
        for key, issue in (
            ("outside", "Left initial rigid body bounds"),
            ("moving", "Still moving at end"),
            ("capped", "Reached speed limit"),
            ("fast", "Fast Animated motion may miss collisions. Increase substeps"),
        ):
            if any(type(i) is not int or not 0 <= i < len(self.names) for i in summary[key]):
                raise ValueError("Invalid diagnostic body ID")
            if summary[key]:
                self.warnings.append(issue + ": " + ", ".join(self.names[i] for i in summary[key]))
        return summary

    def finish(self):
        try:
            summary = self.result()
        except (RuntimeError, ValueError, InterruptedError) as exc:
            if not self.saved:
                raise
            frames = liquid_recovery.count(self.output)
            if not frames:
                if isinstance(exc, Error) and "liquid." in exc.code:
                    raise Error.from_engine(exc.report, liquid_recovery.describe(exc, self.scene, self.first)) from exc
                raise
            self.last = self.first + frames - 1
            message = liquid_recovery.describe(exc, self.scene, self.last+1, self.saved)
            if liquid_recovery.protected(self.scene, None):
                raise ValueError(liquid_recovery.preserved(message, frames)) from exc
            self.warnings.append(f"Incomplete bake. Kept frames {self.first}–{self.last}. {message}")
            self.apply(None)
            raise liquid_recovery.stopped(exc, self.warnings[-1]) from exc
        report = self.apply(summary)
        if self.saved:
            self.saved.complete = True
        return report

    def apply(self, summary):
        skipped = summary.get("gas_skipped", False) if summary else False
        baked = perf_counter()
        global last_report
        with bake_resources(self.scene, len(self.objects)):
            from .physika_vsim import Reader
            # The file reader is independent of Blender. Keep every RNA
            # access on the main thread while the native codec checks indexes.
            with ThreadPoolExecutor(1) as pool:
                loading = pool.submit(Reader, self.output)
                roots = cache.authored(self.scene, cache.roots(self.scene))
                # Collect both kinds of mesh output in one scene traversal
                # while the native reader validates the cache. Keep the
                # exact same frame set for slot checks and replacement.
                water, fragments = [], []
                for obj in self.scene.objects:
                    if is_liquid_frame(obj):
                        water.append(obj)
                    if chips.is_generated(obj):
                        fragments.append(obj)
                previous = dust.cached(self.scene, lambda _: fragments)
                reader = loading.result()
                if self.saved:
                    self.saved.bind(reader)
                changing = self.liquids or water or previous or self.debris or self.dust or bpy.data.volumes
                if changing:
                    take.check_slots(self.scene, reader.manifest["slots"], roots)
            count = 0
            if self.debris:
                count = (summary["chips"] if summary else
                         sum(reader.index(k)["tables"]["debris"]["count"] for k in reader.ticks()))
            with (install_liquid(self.liquids, reader, self.scene, self.first, self.last, water,
                                 destination=self.destination) as liquid_frames,
                  dust.install([] if skipped else self.dust, reader, self.scene, self.first, self.last, self.destination) as commit_dust,
                  chips.install(self.scene, reader, count,
                                self.first, self.last, self.destination, previous) as commit_chips):
                if changing:
                    roots = cache.authored(self.scene, cache.roots(self.scene))
                poses = take.motion(reader, self.scene, roots, self.objects, self.last - self.first + 1)
                point = self.scene.rigidbody_world.point_cache
                if summary is None and self.last < self.scene.get(cache.ORIGINAL_END, point.frame_end):
                    for frame in liquid_frames:
                        frame["physika_incomplete"] = self.last+1
                with cache.install(self.scene, self.objects, poses, self.animated, self.first, self.parents,
                                   roots, reader=reader, end=self.last if summary is None else None):
                    if self.liquids:
                        self.scene[cache.WORLD] = True
                    if summary is None:
                        return
                    breaks = summary["broken"]
                    timings = dict(export=self.exported-self.start, engine=baked-self.exported,
                                   cache=perf_counter()-baked)
                    emitted = summary["emitted_chips"] if self.debris else []
                    modules = dict(rigid=dict(bodies=len(self.objects), breaks=breaks),
                                   smoke=dict(records=sum(r["kind"] == "smoke" for r in self.dust)),
                                   fire=dict(records=sum(r["kind"] == "fire" for r in self.dust)), debris=dict(records=len(self.debris), count=sum(emitted)))
                    if self.liquids:
                        modules["liquid"] = dict(records=len(self.liquids))
                    report = dict(ok=True, modules=modules, gas_skipped=skipped, outputs=_bakes(self.scene),
                                  resumable=False, take=None, peak_bytes=summary.get("peak_bytes"),
                                  bodies=len(self.objects), frames=self.last - self.first + 1,
                                  breaks=breaks, warnings=self.warnings, timings=timings)
                    for key in ("pressure_relative_l2", "pressure_discarded_divergence", "recoveries"):
                        if key in summary:
                            report[key] = summary[key]
                    if self.saved and self.saved.resume >= 0:
                        report["resume_tick"] = self.saved.resume
                    if self.save:
                        def commit():
                            liquid_frames.commit()
                            commit_dust()
                            commit_chips()
                        self.save(report, commit)
        last_report = report
        return last_report

    def cleanup(self):
        global active_bake
        if active_bake is not self:
            return
        active_bake = None
        try:
            if self.process:
                self.process.close()
            if self.sampler:
                self.sampler.close()
            if self.temp:
                self.temp.cleanup()
        finally:
            self.retry.close()
            if self.timer:
                self.wm.event_timer_remove(self.timer)
                _redraw_properties()


def _operator_error(exc):
    message = str(exc)
    if message.startswith("ERROR {"):
        detail = json.loads(message.splitlines()[0][6:])
        return f"{detail['message'].rstrip('.')}. {detail['fix']}"
    if isinstance(exc, Error):
        fix = exc.report["fix"]
        if fix and fix not in message:
            return f"{message.rstrip('.')}. {fix}"
    return message


class PHYSIKA_OT_bake(bpy.types.Operator):
    bl_idname = "physika.bake"
    bl_label = "Bake"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set("Switch to Object Mode before baking")
            return False
        return (active_bake is None and context.scene and context.scene.is_editable
                and (not baked(context.scene) or _world_playback(context.scene)))

    def execute(self, context):
        try:
            if bpy.app.background:
                return self.complete(bake())
            self.job = _Bake()
            self.job.start_engine(context)
            job = self.job
            job.view_layer = context.view_layer
            job.window = context.window
            job.timer = job.wm.event_timer_add(.01 if job.sampler else .1, window=context.window)
            _redraw_properties()
            if not job.wm.modal_handler_add(self):
                raise RuntimeError("Could not start the Physika modal operator")
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.cancel(context)
            if getattr(exc, "kept", False):
                self.report({'WARNING'}, str(exc))
                return {'FINISHED'}
            self.report({'ERROR'}, _operator_error(exc))
            return {'CANCELLED'}

    def modal(self, context, event):
        job = self.job
        if active_bake is job and event.type == 'ESC' and job.saved:
            job.cancelled = True
            job.process.child.kill()
            return {'RUNNING_MODAL'}
        if active_bake is not job or event.type == 'ESC':
            self.cancel(context)
            return {'CANCELLED'}
        if event.type == 'TIMER':
            try:
                if job.changed or context.scene != job.scene or context.view_layer != job.view_layer:
                    raise RuntimeError("Scene changed during the bake. Run the bake again.")
                deadline = perf_counter() + .008
                while True:
                    consumed = job.consume(max(0, deadline - perf_counter()) if job.sampler else 0)
                    if consumed is False:
                        result = job.finish()
                        job.cleanup()
                        return self.complete(result)
                    if consumed is None or perf_counter() >= deadline:
                        break
            except Exception as exc:
                self.cancel(context)
                if getattr(exc, "kept", False):
                    self.report({'WARNING'}, str(exc))
                    return {'FINISHED'}
                self.report({'ERROR'}, _operator_error(exc))
                return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def complete(self, report):
        for warning in report["warnings"]:
            self.report({'WARNING'}, warning)
        try:
            print("Physika:", json.dumps(report), flush=True)
        except OSError:
            pass
        return {'FINISHED'}

    def cancel(self, context):
        if hasattr(self, "job"):
            self.job.cleanup()


@persistent
def stop_bake(*_):
    if active_bake is not None:
        active_bake.cleanup()


@persistent
def native_rebake(scene, *_):
    # Blender can replace a freed bake without a depsgraph update in
    # between. The first frame of its native bake ends our ownership.
    if (cache.COUPLED in scene or _world_playback(scene)) and scene.is_editable and not baked(scene):
        cache.disown(scene)


@persistent
def scene_updated(scene, graph):
    global _last_update
    _last_update = perf_counter()
    native_rebake(scene)
    liquid_quality.edited(graph)
    if active_bake is not None and active_bake.timer and scene == active_bake.scene and graph.updates:
        active_bake.changed = True


def _rigid_baked(sc):
    """Whether the scene holds a rigid bake or anything that came with one."""
    return (baked(sc) or impact.CACHE in sc or cache.SYNC in sc or any(cache.orphan_sync(sc)) or cache.PARENTS in sc
            or any(dust.generated(sc)) or chips.CACHE in sc or any(chips.generated(sc)))


def _may_clear(context):
    return active_bake is None and context.scene and context.scene.is_editable and context.mode == 'OBJECT'


def _can_clear(context):
    return _may_clear(context) and (_rigid_baked(context.scene) or any(sheets.baked(context.scene))
                                    or any(manta_import.playback(context.scene))
                                    or any("physika_particles" in o for o in context.scene.objects) or any(strands.baked(context.scene))
                                    or any(liquid_objects(context.scene)) or any(liquid_playback.runoff(context.scene))
                                    or any(liquid_recovery.roots(context.scene)))


@public("clear", "Use the active editable scene in Object Mode, and pass nothing or one object of it.")
def clear(of=None, *, scene=None):
    """Delete the scene's rigid, smoke, fire, debris, gas and liquid bakes, or the bake that one object has of its own: cloth, soft body, hair, particles, wetness, a gas or liquid domain.
    If something selected belongs to the rigid bake, or has a bake of its own other than hair, clear() deletes only what is selected of the rigid bake, gas, liquid and wetness.
    The report's `cleared` lists what is gone, nothing if there was no such bake."""
    context = bpy.context
    of = scene if of is None else of # by this name scripts pass the scene
    scene, one = context.scene, isinstance(of, bpy.types.Object)
    if not one and of not in (None, scene) or not _may_clear(context):
        raise RuntimeError("Clear requires the active editable scene in Object Mode and no bake that runs")
    if one and scene not in of.users_scene:
        raise RuntimeError(f"{of.name} isn't in this scene")
    if one:
        own = _own_bakes(scene, {of})
        roots = _take_roots(scene, {of}, own[4], False)
        return dict(ok=True, cleared=_clear(context, scene, *own, roots=roots))
    _, _, _, gas, liquids, wet, rigid, roots = _meant(scene, set(context.selected_objects), hair=False)
    return dict(ok=True, cleared=_clear(context, scene, [], [], [], gas, liquids, wet, rigid, roots))


def _owner(obj):
    """A whole take is meant by any of its frames or by its source."""
    return obj.get("physika_domain") or obj.get("physika_water_source") or obj


def _liquid_key(obj):
    return obj.get("physika_domain") or obj.get("physika_liquid") or obj.get("physika_mist")


def _own_bakes(sc, objs):
    """The bakes that these objects have of their own: emitters, cloths, hair, gas and liquid."""
    owners, liquids = {_owner(o) for o in objs}, list(liquid_objects(sc))
    keys = {_liquid_key(o) for o in liquids if o in objs or _owner(o) in objs}
    return ([o for o in sc.objects if _owner(o) in owners and "physika_particles" in o], [o for o in sheets.baked(sc) if _owner(o) in owners],
            list(dict.fromkeys(o for o, *_ in strands.baked(sc) if o in objs)), [o for o in manta_import.playback(sc) if _owner(o) in owners],
            [o for o in liquids if _liquid_key(o) in keys], wetness.selected(sc, objs))


def _take_roots(sc, objs, liquids, rigid):
    owners = {(_owner(o), None) for o in objs if not is_liquid_frame(o)}
    coupled = sc.get(cache.COUPLED)
    if rigid and coupled:
        owners.add((coupled, None))
    world = rigid and not coupled
    for head in liquids:
        if not head.get("physika_first"):
            continue
        if "physika_domain" in head or "physika_take_owner" in head:
            owners.add((_owner(head), head["physika_liquid"] if "physika_take_owner" in head else None))
        else:
            world = True
    return set(liquid_recovery.roots(sc, owners, world))


def _meant(sc, objs, hair=True):
    """What Clear takes with these objects selected: the bakes of their own, and whether the rigid one goes, which it does with any part of it.
    If no bake or domain is selected, all gas and liquid and the rigid bake. As in 0.4.0, where hair didn't count: `hair` says whether it does."""
    own = _own_bakes(sc, objs)
    rigid = _rigid_baked(sc) and any(
        o.rigid_body or o.rigid_body_constraint or o.get("physika_dust_cache") or chips.is_generated(o) or "physika_birth" in o for o in objs)
    roots = _take_roots(sc, objs, own[4], rigid)
    # A selected domain always scopes Clear, even a new copy with no take.
    if (rigid or roots or any(some for some in own if hair or some is not own[2])
            or any(liquid_quality.modifier(o) for o in objs)):
        return *own, rigid, roots
    return ([], [], [], list(manta_import.playback(sc)), list(liquid_objects(sc)), wetness.selected(sc, sc.objects),
            _rigid_baked(sc), set(liquid_recovery.roots(sc)))


def _clear(context, sc, emitters, cloths, hair, gas, liquids, wet, rigid=False, roots=()):
    with liquid_recovery.clearing(roots):
        return _clear_playback(context, sc, emitters, cloths, hair, gas, liquids, wet, rigid)


def _clear_playback(context, sc, emitters, cloths, hair, gas, liquids, wet, rigid):
    """Delete these bakes, and with `rigid` the rigid one with all that came of it but liquid. Returns what is gone."""
    # A coupled domain and its rigid motion are one take. Resolve either
    # selection before detaching anything, including after a domain rename.
    owner = sc.get(cache.COUPLED)
    if owner is not None:
        if rigid:
            liquids = list(dict.fromkeys([*liquids, *(o for o in liquid_objects(sc)
                                                     if o.get("physika_domain") == owner)]))
        elif any(o.get("physika_domain") == owner for o in liquids):
            rigid = True
    if _partial_world(sc):
        studies = {_liquid_key(o) for o in liquid_objects(sc) if "physika_take_owner" in o}
        water = [o for o in liquid_objects(sc) if "physika_domain" not in o and _liquid_key(o) not in studies]
        if rigid or set(water).intersection(liquids):
            rigid = True
            liquids = list(dict.fromkeys([*liquids, *water]))
    before = _bakes(sc)
    gone = [dict(kind="rigid", name=None, object=None)] if rigid and baked(sc) else []
    gas_links, water = dust.cached(sc, lambda _: gas), dust.cached(sc, lambda _: liquids)
    if rigid:
        cache.sync_owner(sc)
        links = dust.cached(sc)
        chip_links = dust.cached(sc, chips.generated)
    # Validate all emitters before changing any native cache.
    for obj in emitters:
        particles.clear_system(obj)
    for obj in emitters:
        particles.clear(obj)
    for obj in cloths:
        sheets.free(obj)
    for obj in hair:
        strands.free(obj)
    sheets.restack(cloths)
    with dust.detached(gas_links), dust.detached(water):
        if rigid:
            _clear_rigid(context, sc, links, chip_links)
        manta_import.restore(sc, gas_links + water)
    dust.cleanup(dust.retire, gas_links)
    retire_liquid(water)
    if water and not any(liquid_objects(sc)):
        gone.extend(clear_wetness(sc))
    elif wet:
        gone.extend(clear_wetness(sc, wet))
    left = _bakes(sc)
    return gone + [o for o in before if o not in left]


def _bakes(scene):
    """Each bake of ours that something in this scene plays."""
    some = [("liquid", o["physika_liquid"], o) for o in liquid_objects(scene) if o.get("physika_first")]
    some += [("cloth" if sheets.modifier(o) else "soft_body", o.name, o) for o in sheets.baked(scene)]
    some += [("hair", name, o) for o, name, *_ in strands.baked(scene)]
    some += [("particles", system.name, o) for o in scene.objects
             if (record := o.get("physika_particles")) and (system := particles.baked_system(o, record))]
    some += [(o.get("physika_kind", "smoke"), o.get("physika_record"), o) for o in dust.generated(scene)]
    some += [("debris", name, o) for o in chips.generated(scene) for name in json.loads(o.get("physika_records", "[]"))]
    some += [("gas", getattr(o.get("physika_domain"), "name", None), o) for o in manta_import.playback(scene)]
    return [dict(kind=kind, name=name, object=o.name) for kind, name, o in some]


def _clear_rigid(context, sc, links, chip_links):
    with dust.detached(links), chips.detached(sc, chip_links):
        cache.release(sc)
        impact.clear(sc)
    dust.retire(links)


class PHYSIKA_OT_clear(bpy.types.Operator):
    bl_idname = "physika.clear"
    bl_label = "Clear"
    bl_description = ("Delete the bakes of what is selected. If no domain or bake is selected, delete the scene's rigid, smoke, fire, gas and liquid bakes. "
                      "Cloth, soft bodies, hair and particles lose theirs only if they are selected")
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return _can_clear(context)

    def execute(self, context):
        meant = _meant(context.scene, set(context.selected_objects))
        if any(meant):
            try:
                _clear(context, context.scene, *meant)
            except (OSError, ValueError) as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            return {'FINISHED'}
        self.report({'INFO'}, "Nothing selected has a bake to clear. Select the cloth, soft body or emitter whose bake should go")
        return {'CANCELLED'}


def _bake_label(point):
    count = cache.frame_count(point)
    if count is None or point.use_external:
        return point.info
    if not count or point.frame_start <= 0 or point.is_frame_skip or point.frame_step != 1 or point.use_disk_cache:
        return f"Baked · {count} frames"
    return f"Baked · {point.frame_start}–{point.frame_start + count - 1}"


def _fire_preview(scene, domain=None):
    """Return whether this setup contains fire and a pulsed fuel supply."""
    from .export import action_bindings, action_curves
    present = False
    if domain is None:
        try:
            for row in intent():
                if row["kind"] == "fire":
                    present = True
                    if row["material"] == "explosion" or row.get("blast_strength", 0) > 0:
                        return True, True
        except Error:
            # Invalid records are diagnosed by Bake. Keep Clear available.
            pass
    group = domain.fluid_group if domain else None
    for obj in scene.objects:
        if group and obj.name not in group.all_objects:
            continue
        for mod in obj.modifiers:
            if mod.type != "FLUID" or mod.fluid_type != "FLOW" or not mod.show_render:
                continue
            flow = mod.flow_settings
            if not flow or flow.flow_type not in {"FIRE", "BOTH"} or flow.flow_behavior == "OUTFLOW":
                continue
            if not flow.fuel_amount:
                continue
            ad = obj.animation_data
            if ad:
                path = flow.path_from_id("use_inflow")
                if any(fc.data_path == path for fc in ad.drivers):
                    return True, True
                for binding in action_bindings(ad):
                    if binding.action and binding.action_slot and any(
                            fc.data_path == path for fc in action_curves(binding.action, binding.action_slot)):
                        return True, True
            if flow.use_inflow:
                present = True
                if flow.flow_behavior == "GEOMETRY":
                    return True, True
    return present, False


def _draw_fire_preview(layout, scene, domain=None):
    fire, burst = _fire_preview(scene, domain)
    if fire:
        layout.label(text="Fire · Preview", icon='INFO')
        if scene.render.engine.startswith("BLENDER_EEVEE"):
            # The volume grid is shared by the scene, including unrelated
            # materials. Let the artist decide the memory/detail tradeoff.
            layout.prop(scene.eevee, "volumetric_tile_size", text="Scene Volume Resolution")
    if burst:
        layout.label(text="Fireballs may split or fade early.", icon='ERROR')


class _ModalBake:
    def start(self, context, operator):
        global active_bake
        active_bake = self
        self.work = self.run()
        self.window = context.window
        self.view_layer = context.view_layer
        self.wm = context.window_manager
        self.timer = self.wm.event_timer_add(.01, window=self.window)
        if not self.wm.modal_handler_add(operator):
            raise RuntimeError("Could not start the bake")
        _redraw_properties()

    def cleanup(self):
        global active_bake
        if active_bake is self:
            active_bake = None
            try:
                self.work.close()
            finally:
                if self.timer:
                    self.wm.event_timer_remove(self.timer)
                    _redraw_properties()


class _WetBake(_ModalBake, wetness.Bake):
    pass


class _ModalOperator:
    def modal(self, context, event):
        job = self.job
        if active_bake is not job:
            return {'CANCELLED'}
        if event.type == 'ESC':
            if not hasattr(job, "cancelled"):
                self.cancel(context)
                return {'CANCELLED'}
            job.cancelled = True
        if event.type == 'TIMER':
            try:
                if context.scene != job.scene or context.view_layer != job.view_layer:
                    raise RuntimeError("Scene changed during the bake. Run the bake again.")
                deadline = perf_counter() + .008
                while perf_counter() < deadline:
                    if next(job.work) is False:
                        break
                _redraw_properties()
            except StopIteration as done:
                job.cleanup()
                return self.complete(*done.value) if done.value else {'FINISHED'}
            except Exception as exc:
                return self.failed(context, exc)
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        if hasattr(self, "job"):
            self.job.cleanup()

    def failed(self, context, exc):
        self.cancel(context)
        if getattr(exc, "kept", False):
            # Blender must record the installed prefix as an undo step.
            self.report({'WARNING'}, str(exc))
            return {'FINISHED'}
        self.report({'ERROR'}, _operator_error(exc))
        return {'CANCELLED'}


class PHYSIKA_OT_bake_wetness(_ModalOperator, bpy.types.Operator):
    bl_idname = "physika.bake_wetness"
    bl_options = {"UNDO", "BLOCKING"}
    bl_label = "Bake Wetness"
    bl_description = "Bake water tracks on selected surfaces from the current liquid bake"

    @classmethod
    def poll(cls, context):
        return (_may_clear(context) and any(o.type == 'MESH' and not o.get("physika_liquid")
                                            for o in context.selected_objects))

    def invoke(self, context, event):
        try:
            self.estimate = _WetBake(context.selected_objects).estimate()
            return context.window_manager.invoke_props_dialog(self, width=490)
        except Exception as exc:
            self.report({'ERROR'}, _operator_error(exc))
            return {'CANCELLED'}

    def draw(self, context):
        self.layout.label(text=self.estimate)
        self.layout.label(text="Estimates cover the receivers. Liquid and modifiers cost extra.")
        self.layout.label(text="Keep the water folders with this project. Esc cancels the bake.")

    def execute(self, context):
        try:
            if bpy.app.background:
                bake_wetness(context.selected_objects)
                return {'FINISHED'}
            self.job = _WetBake(context.selected_objects)
            self.report({'INFO'}, self.job.estimate())
            self.job.start(context, self)
            return {'RUNNING_MODAL'}
        except Exception as exc:
            return self.failed(context, exc)


class PHYSIKA_PT_scene(bpy.types.Panel):
    bl_label = "Physika"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'scene'

    def draw(self, context):
        rigid_bodies = self.layout.box()
        rigid_bodies.label(text="Rigid Bodies")
        job = active_bake
        if job and job.timer and job.scene == context.scene:
            total = job.last - job.first + 1
            text = "Baking · Esc to cancel" if context.window == job.window else "Baking"
            rigid_bodies.progress(factor=job.completed / total, text=text)
            if text := job.going_on:
                rigid_bodies.label(text=text, icon='ERROR')
        elif baked(context.scene):
            point = context.scene.rigidbody_world.point_cache
            rigid_bodies.label(text=_bake_label(point))
            if cache.ORIGINAL_END in context.scene:
                rigid_bodies.label(text=f"Incomplete at frame {point.frame_end+1}. Bake again to continue.", icon='ERROR')
        else:
            rigid_bodies.label(text="No bake")
        if not active_bake and (size := liquid_recovery.pending(context.scene, None)):
            rigid_bodies.label(text=f"Kept liquid take · {liquid_quality.kept_size(size)}", icon='INFO')
            rigid_bodies.operator("physika.recover_liquid").world = True
        rigid_bodies.operator("physika.fracture")
        if issue := liquid_playback.warning(context.scene):
            self.layout.label(text=issue, icon='ERROR')
        _draw_fire_preview(self.layout, context.scene)
        self.layout.operator("physika.bake")
        self.layout.operator("physika.clear")
        self.layout.operator("physika.bake_wetness")
        self.layout.operator("physika.export_flipbook")


def bake_domain(domain=None, *, quality=None):
    """Bake an existing Fluid domain, optionally choosing liquid quality first."""
    domain = domain or bpy.context.object
    if not domain or not any(m.type == "FLUID" and m.fluid_type == "DOMAIN" for m in domain.modifiers):
        raise ValueError("Select a liquid or gas domain.")
    engine = executable()
    if quality is None:
        return manta_import.bake_domain(bpy.context, domain, engine)
    with liquid_quality.for_bake(domain, quality) as fields:
        return manta_import.bake_domain(bpy.context, domain, engine, liquid_fields=fields)


class _LiquidBake(_ModalBake):
    completed = 0
    cancelled = False
    going_on = timer = None

    def __init__(self, context, quality):
        self.scene = context.scene
        self.domain = context.object
        self.quality = quality
        d = liquid_quality.modifier(self.domain).domain_settings
        self.first, self.last = d.cache_frame_start, d.cache_frame_end

    def run(self):
        if self.quality:
            with liquid_quality.for_bake(self.domain, self.quality) as fields:
                return (yield from manta_import.domain_steps(bpy.context, self.domain, executable(),
                                                             liquid_fields=fields, job=self))
        return (yield from manta_import.domain_steps(bpy.context, self.domain, executable(), job=self))


class PHYSIKA_OT_recover_liquid(bpy.types.Operator):
    bl_idname = "physika.recover_liquid"
    bl_label = "Show finished frames"
    world: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    bl_description = "Show the finished water and rigid frames from the interrupted bake"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return _may_clear(context)

    def execute(self, context):
        try:
            if self.world:
                _check_scene(context.scene)
                job = _Bake()
                try:
                    job.start_engine(context, recover=True)
                finally:
                    job.cleanup()
                suffix = "" if job.saved.complete else " Bake again to continue."
                self.report({'INFO'}, f"Recovered through frame {job.last}.{suffix}")
                return {'FINISHED'}
            if not context.object or not liquid_quality.modifier(context.object):
                raise ValueError("Select the liquid domain to recover.")
            name = liquid_recovery.requested(context.scene, context.object)
            with ExitStack() as stack:
                fields = stack.enter_context(liquid_quality.for_bake(context.object, name)) if name else None
                _, path = manta_import.bake_domain(context, context.object, executable(),
                                                   liquid_fields=fields, recover=True)
        except (ValueError, RuntimeError, OSError, MemoryError) as exc:
            self.report({'ERROR'}, _operator_error(exc))
            return {'CANCELLED'}
        for warning in json.loads(path.read_text(encoding="utf8")).get("warnings", ()):
            self.report({'WARNING'}, warning)
        return {'FINISHED'}


class PHYSIKA_OT_bake_gas(_ModalOperator, bpy.types.Operator):
    bl_idname = "physika.bake_gas"
    bl_options = {"UNDO", "BLOCKING"}
    bl_label = "Bake with Physika"
    bl_description = "Bake a gas or liquid domain with its existing material"

    quality: bpy.props.StringProperty(name="Quality", options={'SKIP_SAVE', 'HIDDEN'})

    @classmethod
    def poll(cls, context):
        obj = context.object
        return active_bake is None and obj is not None and any(
            m.type == "FLUID" and m.fluid_type == "DOMAIN" and m.domain_settings
            and m.domain_settings.domain_type in {"GAS", "LIQUID"} for m in obj.modifiers)

    def execute(self, context):
        try:
            if not bpy.app.background and liquid_quality.modifier(context.object):
                self.job = _LiquidBake(context, self.quality)
                self.job.start(context, self)
                return {'RUNNING_MODAL'}
            return self.complete(*bake_domain(context.object, quality=self.quality or None))
        except Exception as exc:
            return self.failed(context, exc)

    def complete(self, volume, report):
        for warning in json.loads(report.read_text(encoding="utf8")).get("warnings", ()):
            self.report({'WARNING'}, warning)
        self.report({'INFO'}, f"Baked {volume.name}. Translation report saved to {report}")
        return {'FINISHED'}


class PHYSIKA_OT_export_flipbook(bpy.types.Operator):
    bl_idname = "physika.export_flipbook"
    bl_label = "Export Flipbook"
    bl_description = "Render a saved Physika volume take in a separate Blender process"

    source: bpy.props.StringProperty(name="Take (.vsim)", subtype='DIR_PATH')
    output: bpy.props.StringProperty(name="New directory", subtype='DIR_PATH')
    grid: bpy.props.StringProperty(name="Columns x rows", default="8x8")
    size: bpy.props.IntProperty(name="Longest side", default=2048, min=8, max=8192)
    start: bpy.props.IntProperty(name="First tick", min=0)
    frames: bpy.props.IntProperty(name="Frames (0 for auto)", min=0)
    stride: bpy.props.IntProperty(name="Stride", min=1, default=1)
    loop: bpy.props.BoolProperty(name="Loop")
    crossfade: bpy.props.IntProperty(name="Loop overlap", min=0)
    depth: bpy.props.BoolProperty(name="Depth")
    temperature: bpy.props.BoolProperty(name="Temperature")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=480)

    def execute(self, context):
        from .flipbook import export
        from .physika_vsim import Reader

        try:
            if not self.source or not self.output:
                raise ValueError("Choose the take and a fresh output directory")
            export(Reader(bpy.path.abspath(self.source)), bpy.path.abspath(self.output), bpy.app.binary_path,
                   grid=self.grid, size=self.size, start=self.start, frames=self.frames or None,
                   stride=self.stride, loop=self.loop, crossfade=self.crossfade,
                   temperature=self.temperature, depth=self.depth)
        except (ValueError, RuntimeError, OSError, Error) as exc:
            self.report({'ERROR'}, _operator_error(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Exported flipbook to {self.output}")
        return {'FINISHED'}


def draw_gas_bake(self, context):
    mod = context.fluid
    if mod and mod.fluid_type == "DOMAIN" and mod.domain_settings.domain_type in {"GAS", "LIQUID"}:
        if mod.domain_settings.domain_type == "GAS":
            _draw_fire_preview(self.layout, context.scene, mod.domain_settings)
        else:
            from .manta_liquid import step_notice
            d = mod.domain_settings
            for line in step_notice(d.use_adaptive_timesteps, d.cfl_condition, d.timesteps_min, d.timesteps_max):
                self.layout.label(text=line)
            if getattr(context, "object", None):
                liquid_quality.draw(self.layout, context, mod)
                return
        self.layout.operator("physika.bake_gas")


_PARTICLE_DEVICES = [("CPU", "CPU", "CPU particle solver"), ("GPU", "GPU", "Metal or Vulkan particle solver")]


class PHYSIKA_OT_resume_particles(bpy.types.Operator):
    bl_idname = "physika.resume_particles"
    bl_options = {"UNDO"}
    bl_label = "Resume Physika particle bake"
    bl_description = "Continue from the last complete frame using the original build, device and emitter"

    folder: bpy.props.StringProperty(name="Particle bake folder", subtype='DIR_PATH')
    device: bpy.props.EnumProperty(name="Original device", items=_PARTICLE_DEVICES)

    @classmethod
    def poll(cls, context):
        return PHYSIKA_OT_particles.poll(context) and "physika_particles" not in context.object

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=480)

    def execute(self, context):
        try:
            if not self.folder:
                raise ValueError("Choose the particle bake folder containing the cache directory.")
            particles.bake(context, context.object, executable(), resume=bpy.path.abspath(self.folder),
                           device=self.device)
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'ERROR'}, _operator_error(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class PHYSIKA_OT_particles(bpy.types.Operator):
    bl_idname = "physika.particles"
    bl_options = {"UNDO"}
    bl_label = "Bake particles with Physika"
    device: bpy.props.EnumProperty(items=_PARTICLE_DEVICES)

    @classmethod
    def poll(cls, context):
        obj = context.object
        return active_bake is None and obj is not None and obj.particle_systems.active is not None

    def execute(self, context):
        obj = context.object
        try:
            particles.bake(context, obj, executable(), device=self.device)
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'ERROR'}, _operator_error(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class PHYSIKA_OT_free_particles(bpy.types.Operator):
    bl_idname = "physika.free_particles"
    bl_options = {"UNDO"}
    bl_label = "Clear Physika particle bake"
    bl_description = "Delete this bake. Its files stay on disk"

    @classmethod
    def poll(cls, context):
        return active_bake is None and context.object is not None and "physika_particles" in context.object

    def execute(self, context):
        try:
            particles.clear(context.object)
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'ERROR'}, _operator_error(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def draw_particles(self, context):
    obj = context.object
    if obj and obj.particle_systems.active and obj.particle_systems.active.settings.type == 'EMITTER':
        if "physika_particles" in obj:
            if "mesh" in obj["physika_particles"]:
                self.layout.label(text="Clear restores the source mesh and discards playback mesh edits.", icon='INFO')
            self.layout.operator("physika.free_particles")
        else:
            self.layout.operator("physika.particles").device = "CPU"
            self.layout.operator("physika.particles", text="Bake particles on GPU").device = "GPU"
            self.layout.operator("physika.resume_particles", text="Resume particle bake…")


classes = (liquid_quality.PHYSIKA_OT_liquid_domain, liquid_quality.PHYSIKA_OT_liquid_quality, PHYSIKA_OT_bake_wetness,
           PHYSIKA_OT_particles, PHYSIKA_OT_free_particles, PHYSIKA_OT_resume_particles, PHYSIKA_OT_export_flipbook, PHYSIKA_OT_bake_gas, PHYSIKA_OT_recover_liquid, PHYSIKA_OT_fracture, PHYSIKA_OT_bake, PHYSIKA_OT_clear, PHYSIKA_PT_scene)
stop_handlers = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)
# Older Blender versions call unregister() on quit without an exit_pre handler.
if hasattr(bpy.app.handlers, "exit_pre"):
    stop_handlers += (bpy.app.handlers.exit_pre,)


def _warm_idle():
    if (active_bake or perf_counter() - _last_update < 2 or bpy.context.screen and bpy.context.screen.is_animation_playing
            or any(bpy.app.is_job_running(job) for job in ("RENDER", "COMPOSITE"))):
        return 2
    try:
        worker.warm(executable())
    except (RuntimeError, OSError):
        worker.stop()
    return None


@persistent
def _exit(*_):
    worker.stop()


def register():
    liquid_playback.register()
    bpy.app.handlers.save_pre.append(liquid_recovery.identify)
    bpy.app.handlers.load_post.append(particles.load_playback)
    for handlers in (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.append(liquid_quality.forget)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.append(particles.sync_playback)
    particles.sync_playback()
    for cls in classes:
        bpy.utils.register_class(cls)
    if hasattr(bpy.types, "PHYSICS_PT_fluid"):
        bpy.types.PHYSICS_PT_fluid.append(draw_gas_bake)
        bpy.types.PHYSICS_PT_add.append(liquid_quality.draw_add)
    cloth_panel.register()
    soft_panel.register()
    strands_panel.register()
    if hasattr(bpy.types, "PARTICLE_PT_physics"):
        bpy.types.PARTICLE_PT_physics.append(draw_particles)
    for handlers in stop_handlers:
        handlers.append(stop_bake)
    bpy.app.handlers.depsgraph_update_post.append(scene_updated)
    bpy.app.handlers.frame_change_pre.append(native_rebake)
    if hasattr(bpy.app.handlers, "exit_pre"):
        bpy.app.handlers.exit_pre.append(_exit)
    # Blender extracts the executable without its execute bit. On macOS
    # the first launch of that new image incurs one-time OS validation.
    # Start the isolated worker when enabling a new install, without
    # requesting a device or compiling any pipelines.
    if sys.platform == "darwin" and ENGINE.is_file() and not os.access(ENGINE, os.X_OK):
        try:
            worker.start(executable())
        except (RuntimeError, OSError):
            worker.stop()
    if not bpy.app.background:
        bpy.app.timers.register(_warm_idle, first_interval=3, persistent=True)


def unregister():
    liquid_playback.unregister()
    bpy.app.handlers.save_pre.remove(liquid_recovery.identify)
    bpy.app.handlers.load_post.remove(particles.load_playback)
    for handlers in (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.remove(liquid_quality.forget)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        handlers.remove(particles.sync_playback)
    if particles.playback in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(particles.playback)
    module = sys.modules.get("physika")
    if module and vars(module).get("__physika_api__"):
        del sys.modules["physika"]
    stop_bake()
    if bpy.app.timers.is_registered(_warm_idle):
        bpy.app.timers.unregister(_warm_idle)
    if hasattr(bpy.app.handlers, "exit_pre"):
        bpy.app.handlers.exit_pre.remove(_exit)
    worker.stop()
    bpy.app.handlers.depsgraph_update_post.remove(scene_updated)
    bpy.app.handlers.frame_change_pre.remove(native_rebake)
    for handlers in stop_handlers:
        handlers.remove(stop_bake)
    if hasattr(bpy.types, "PHYSICS_PT_fluid"):
        bpy.types.PHYSICS_PT_fluid.remove(draw_gas_bake)
        bpy.types.PHYSICS_PT_add.remove(liquid_quality.draw_add)
    liquid_quality.stop()
    strands_panel.unregister()
    soft_panel.unregister()
    cloth_panel.unregister()
    if hasattr(bpy.types, "PARTICLE_PT_physics"):
        bpy.types.PARTICLE_PT_physics.remove(draw_particles)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
