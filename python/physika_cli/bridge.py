# SPDX-License-Identifier: MIT OR Apache-2.0
"""Executed by Blender's Python in background mode."""
from contextlib import nullcontext, suppress
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import bpy

# Use the wheel's registered-class lookup directly. This process also drives
# older extension installs which do not ship the wheel.
panel = getattr(bpy.types, "PHYSIKA_PT_scene", None)
addon = sys.modules[panel.__module__] if panel else None


def inspect_install(repair):
    enabled = hasattr(addon, "ENGINE")
    if enabled:
        root = Path(addon.__file__).parent
    else:
        # Inspect the CLI installer destination even when the extension is disabled.
        repo = next((r for r in bpy.context.preferences.extensions.repos
                     if r.module == "user_default"), None)
        if repo is None:
            raise RuntimeError("Blender user_default repository is missing")
        root = Path(repo.directory) / "physika"
    from bl_pkg.cli.blender_ext import platform_from_this_system
    filename = "physika_engine.exe" if sys.platform == "win32" else "physika_engine"
    engine = addon.ENGINE if enabled else root / "bin" / platform_from_this_system() / filename
    present = engine.is_file()
    runnable = False
    if present:
        try:
            if repair and enabled:
                addon.executable()
            probe = subprocess.run([engine], capture_output=True, timeout=10)
            if probe.returncode == 1 and probe.stderr.startswith(b"ERROR "):
                error = json.loads(probe.stderr[6:])
                runnable = isinstance(error, dict) and error.get("code") == "cli.arguments"
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    return dict(installed=(root / "blender_manifest.toml").is_file(), enabled=enabled,
                engine=str(engine), engine_present=present, engine_runnable=runnable)


def process(source, output=None, frames=None, *, overwrite=False, cloth=None, quality=None):
    if 'FINISHED' not in bpy.ops.wm.open_mainfile(filepath=source):
        raise RuntimeError(f"Cannot load {source}")
    if command == "inspect":
        return addon.inspect()
    if not hasattr(addon, "preview" if frames is not None else "bake"):
        raise RuntimeError("Physika is unavailable. Run physika install-blender")
    scene = bpy.context.scene
    if frames is not None:
        try:
            numbers = [int(f) for f in frames.split(",")]
        except ValueError:
            raise ValueError("Use comma-separated integer frames") from None
        return dict(images=addon.preview(numbers, output, scene))
    target = Path(output)
    # A relative path cannot span Windows drives. Resolve the input assets
    # before baking so new sibling paths already refer to the delivery.
    cross_drive = Path(bpy.data.filepath).drive != target.drive
    if cross_drive and 'FINISHED' not in bpy.ops.file.make_paths_absolute():
        raise RuntimeError(f"Cannot resolve paths in {source}")

    # Older installed extensions predate the sharing retry.
    retry = getattr(getattr(addon, "physika_vsim", None), "retry_sharing", lambda op, *args: op(*args))

    def windows_output(*args):
        with subprocess.Popen([addon.ENGINE, *args, target], stderr=subprocess.PIPE) as proc:
            try:
                _, error = proc.communicate()
            except BaseException:
                # Finish any in-flight rename before deciding who owns the dust.
                proc.kill()
                proc.wait()
                raise
            if proc.returncode:
                message = error.decode(errors="replace").strip()
                if message.startswith("ERROR {"):
                    message = json.loads(message[6:])["message"]
                error = addon.Error("bake", "output_path", message or f"Cannot publish {output}",
                                    "Close programs using the destination or choose another writable output folder.")
                # windows_output.h reports ERROR_SHARING_VIOLATION separately.
                if message.startswith("Bake output is in use."):
                    error.winerror = 32
                raise error

    def save(result, commit_dust=lambda: None):
        world = cloth is None and quality is None
        cache = scene.rigidbody_world.point_cache if world else None
        if world and (not cache.is_baked or cache.use_disk_cache or not scene.rigidbody_world.enabled):
            raise RuntimeError("Missing embedded rigid body bake")
        print("Saving", output, flush=True)
        resources = (addon.bake_resources(scene, result["bodies"], saving=True)
                     if world and hasattr(addon, "bake_resources") else nullcontext())
        with resources:
            # Save a sibling copy so relative assets resolve exactly as they
            # will after publication. Never let Blender rotate the live file.
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".blend", delete=False) as file:
                stage = Path(file.name)
            try:
                bpy.context.preferences.filepaths.save_version = 0
                if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(
                        filepath=str(stage), copy=True, compress=True, relative_remap=not cross_drive):
                    raise RuntimeError(f"Cannot save {output}")
                with bpy.data.libraries.load(str(stage)) as (project, _):
                    if scene.name not in project.scenes:
                        raise RuntimeError(f"Cannot verify saved scene in {output}")
                # The parent reads this only after Blender exits. A report
                # write failure must still be able to abort publication.
                write_report(dict(output=output, scene=scene.name, **result))
                try:
                    if not overwrite:
                        try:
                            if sys.platform == "win32":
                                retry(stage.rename, target)  # Windows rename refuses an existing file.
                            else:
                                target.hardlink_to(stage)
                        except FileExistsError as exc:
                            raise addon.Error("bake", "output_exists", f"Output already exists: {target}",
                                              "Choose another output or pass --overwrite.") from exc
                        commit_dust()
                        if sys.platform != "win32":
                            with suppress(OSError):
                                stage.unlink()
                        return
                    if sys.platform == "win32":
                        retry(windows_output, "--publish", stage)
                    else:
                        stage.replace(target)
                    commit_dust()
                except BaseException:
                    # A rename consumes the stage. An interrupted link can
                    # leave both names pointing at the published project.
                    try:
                        staged = stage.lstat()
                        if not overwrite and sys.platform != "win32" and os.path.samestat(staged, target.lstat()):
                            commit_dust()
                    except FileNotFoundError:
                        if not stage.exists():
                            commit_dust()
                    except OSError:
                        commit_dust()
                    raise
            except BaseException:
                for path in (stage, Path(str(stage) + "@")):
                    with suppress(OSError):
                        retry(path.unlink)
                raise

    def embed(sheet, parked):
        """The output holds its frames itself. The files of the project's disk caches are the user's: they are neither
        written over nor, when the timeline goes to an unbaked cache's first frame, deleted by Blender."""
        found = False
        # A separate delivery needs every baked slot. In place, only replace the
        # active slots of the objects that will participate in this bake.
        inplace = target == Path(source)
        group = set(map(addon.sheets.computed, addon.sheets.together(bpy.context, sheet))) if inplace else set()
        objects = scene.objects if inplace else bpy.data.objects
        for m in (m for obj in objects for m in obj.modifiers):
            of = m if m.type in {"CLOTH", "SOFT_BODY"} else m.particle_system if m.type == "PARTICLE_SYSTEM" else None
            if not of:
                continue
            chosen = of.point_cache.point_caches.active_index
            for i in (chosen,) if inplace else range(len(of.point_cache.point_caches)):
                if i != of.point_cache.point_caches.active_index:
                    of.point_cache.point_caches.active_index = i
                c = of.point_cache
                if c.use_disk_cache and not c.use_external:
                    keep = inplace and m not in group
                    if not c.is_baked:
                        if keep:
                            parked.append((c, c.filepath))
                        c.use_external = True  # keep Blender away from old disk frames during sampling
                        c.filepath = os.path.join(bpy.app.tempdir, "physika-none", "")
                    if keep:
                        continue
                    c.use_disk_cache = False
                    c.use_external = False
                    found = True
            if not inplace:
                of.point_cache.point_caches.active_index = chosen
        folder = Path(bpy.data.filepath)
        folder = folder.with_name("blendcache_" + folder.stem)
        return dict(note=f"The cache files in {folder} stay as they were. The new frames are in {output}.") if found and folder.is_dir() else {}

    if overwrite and sys.platform == "win32":
        retry(windows_output, "--check-replacement")
    if quality is not None:
        if not hasattr(addon, "bake_domain"):
            raise RuntimeError("Update the Physika extension to select liquid quality.")
        obj = bpy.context.object
        if not obj or not addon.liquid_quality.modifier(obj):
            domains = [o for o in bpy.context.view_layer.objects if addon.liquid_quality.modifier(o)]
            if len(domains) != 1:
                raise ValueError("Save the scene with the liquid domain active.")
            obj = domains[0]
        _, path = addon.bake_domain(obj, quality=quality)
        save(dict(ok=True, domain=obj.name, quality=quality, translation=str(path)))
    elif cloth is not None:
        sheet = scene.objects.get(cloth)
        kinds = {m.type: m for m in sheet.modifiers} if sheet else {}
        if "SOFT_BODY" in kinds or "CLOTH" in kinds:
            parked = []
            note = embed(sheet, parked)
            result = addon.bake_cloth(sheet)
            for cache, path in parked:
                cache.filepath = path
                cache.use_external = False
            save(result | note)
        else:
            raise ValueError(f"{cloth} is no mesh with Cloth or Soft Body.")
    else:
        try:
            addon.bake_project(scene, target, save)
        except addon.Error as exc:
            if exc.code == "bake.unsupported" and not scene.rigidbody_world:
                sheet = next((o for o in scene.objects if o.type == "MESH"
                              and any(m.type == "CLOTH" for m in o.modifiers)), None)
                if sheet:
                    name = sheet.name
                    if name.isidentifier():
                        hint = f"Pass --cloth {name}"
                    elif all(c.isalnum() or c in " ._-" for c in name):
                        hint = f'Pass --cloth="{name}"'
                    else:
                        hint = f"Use --cloth with the object name {name!r} as a single literal argument"
                    exc.report["fix"] = (f"{hint} to bake its Cloth modifier "
                                         "or add a rigid body world with a dynamic body.")
            raise


def write_report(result):
    Path(report).write_text(json.dumps(result), encoding="utf8")


report, command, *paths = sys.argv[sys.argv.index("--") + 1:]
try:
    options = {}
    if command == "bake" and len(paths) >= 4 and paths[2] in {"--cloth", "--quality"}:
        options[paths[2][2:]] = paths[3]
        del paths[2:4]
    overwrite = command == "bake" and paths[-1] == "--overwrite"
    if overwrite:
        paths.pop()
    result = process(*paths, overwrite=overwrite, **options) if paths else inspect_install(command == "install-blender")
except Exception as exc:
    result = getattr(exc, "report", dict(ok=False, code="cli.failed", module="cli", message=str(exc),
                                         fix="Check the project and run physika doctor --json."))
    cause = exc if isinstance(exc, OSError) else exc.__cause__
    if (command == "bake" and isinstance(cause, OSError) and cause.filename
            and cause.errno in (errno.EACCES, errno.EROFS, errno.EPERM)
            and Path(cause.filename).is_relative_to(Path(paths[1]).parent)):
        result["fix"] = "Choose a writable project folder with -o /path/to/result.blend."
if result is not None:
    write_report(result)
