# SPDX-License-Identifier: GPL-3.0-or-later
"""A saved project can outlive Blender, the engine and the pipe between them."""
from contextlib import contextmanager, ExitStack
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from secrets import token_hex
import shutil
import tempfile
from threading import Thread

import bpy

from . import worker, records
from .schema import Error
from .physika_vsim import retry_sharing


SCENE = "_physika_recovery_id"


def owner(scene):
    # Scene.copy duplicates custom properties. The older ID keeps the
    # take even when a copy sorts ahead of it in bpy.data.scenes.
    key = scene.get(SCENE)
    if key and scene.is_editable and not any(s.session_uid < scene.session_uid and s.get(SCENE) == key for s in bpy.data.scenes):
        return key


def namespace(scene):
    # Clear must still find the project's takes after a domain is deleted.
    project = (Path(bpy.data.filepath) if bpy.data.filepath else
               Path(bpy.app.tempdir) / str(scene.session_uid))
    key = owner(scene)
    if not key:
        key = scene[SCENE] = token_hex(16)
    key = json.dumps([project.name, key]).encode()
    return project.parent, "physika_resume_" + hashlib.sha256(key).hexdigest()[:20] + "_"


@bpy.app.handlers.persistent
def identify(*_):
    # A crash can take us back to the file saved just before Bake. Use
    # the same persistent owner table as the exporter, including duplicates.
    from .liquid_quality import modifier
    for scene in bpy.data.scenes:
        if scene.is_editable:
            for obj in scene.objects:
                if obj.type == 'MESH' and modifier(obj):
                    records.Sources(scene, 1)(obj)
            if SCENE in scene or records.OWNERS in scene:
                namespace(scene)


def directory(scene, domain, study=None):
    parent, prefix = namespace(scene)
    key = records.Sources(scene, 1)(domain) if domain else "world"
    if study is not None:
        key = json.dumps(["study", key, study])
    return parent / (prefix + hashlib.sha256(key.encode()).hexdigest()[:20])


@contextmanager
def exclusive(path):
    # Keep the lock file stable. Replacing it during unlock would allow
    # contenders to lock different files under the same name.
    if path.is_symlink():
        raise ValueError("Move the linked liquid recovery lock before baking.")
    try:
        handle = path.open("a+b")
    except PermissionError as exc:
        # The Windows engine lock denies shared opens.
        raise ValueError("Another writer or file permissions prevent access to the liquid take.") from exc
    with handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another process is using this liquid take. Wait for it to finish.") from exc
        yield


@contextmanager
def locked(root):
    root.mkdir(exist_ok=True)
    if root.is_symlink():
        raise ValueError("Move the linked liquid recovery folder before baking.")
    with exclusive(root / "lock"):
        yield


@contextmanager
def session(scene, domain, *args, study=None):
    # Keep Blender's lock through publication. The engine independently
    # owns worker.lock while writing, even if its Blender process dies.
    root = directory(scene, domain, study)
    with locked(root):
        with exclusive(root / "worker.lock"):
            saved = Saved(root, domain, *args)
        try:
            yield saved
        finally:
            try:
                with exclusive(root / "worker.lock"):
                    saved.prune()
            except (OSError, ValueError) as exc:
                if not saved.complete:
                    raise
                print(f"Warning: Bake finished. Could not clear {root}. Bake again or use Clear. {exc}")


def protected(scene, domain, *, study=None, show=False):
    """Only replace our own partial. Show explicitly selects our own take."""
    from . import cache, chips, dust, impact, manta_import
    from .liquid import generated
    target = study["targets"][0] if study else None
    if domain:
        if any(o.get("physika_domain") == domain for o in manta_import.playback(scene)):
            return True
        if scene.get(cache.COUPLED) == domain and cache.ORIGINAL_END not in scene and not show:
            return True
    elif not study and cache.ORIGINAL_END not in scene:
        if cache.WORLD in scene:
            if not show:
                return True
        elif scene.get(impact.CACHE) or any(dust.generated(scene)) or any(chips.generated(scene)):
            return True
    for obj in generated(scene):
        if obj.get("physika_domain") != domain:
            continue
        if study and (obj.get("physika_liquid") or obj.get("physika_mist")) != study["name"]:
            continue
        if obj.get("physika_take_owner") != target:
            return True
        if not show and "physika_incomplete" not in obj:
            return True
    return False


def preserved(message, frames):
    saved = f" Saved {frames} frames separately." if frames else ""
    return f"The previous playback stays installed until a complete bake replaces it.{saved} {message}"


def count(take):
    # Only an atomically published index commits a frame. Progress on
    # stdout may lag publication, and a pack alone may be half written.
    k = 0
    while (take / "ticks" / f"{k:06}.json").is_file():
        k += 1
    return k


def attempts(root):
    if root.is_dir() and not root.is_symlink():
        for folder in root.glob("take-*"):
            marker = folder / "input.sha256"
            try:
                if folder.is_symlink() or marker.is_symlink() or (folder / "result.vsim").is_symlink():
                    continue
                owner, _, signature = marker.read_bytes().partition(b"\n")
                if owner == root.name.encode() and b"\n" in signature:
                    yield folder
            except OSError:
                pass


def inspected(root):
    # Only a positive format diagnosis permits pruning an invalid take.
    # A read failure leaves it out of both selection and cleanup.
    from .physika_vsim import InvalidTake, Reader
    for folder in attempts(root):
        try:
            # A previous discard may have removed the manifest before a
            # locked pack stopped it. Never resume a half-deleted take.
            take = folder / "result.vsim"
            reader = None if (folder / "discarding").exists() or not take.exists() else Reader(take)
        except InvalidTake:
            reader = None
        except (OSError, ValueError):
            continue
        yield folder, reader


@lru_cache(maxsize=64)
def _bytes(folder, modified):
    # Each stopped generation is immutable. Avoid walking every frame
    # on every redraw of Blender's Properties editor.
    return sum(path.stat().st_size for path in folder.rglob("*")
               if not path.is_symlink() and path.is_file())


def size(folder):
    ticks = folder / "result.vsim/ticks"
    return _bytes(folder, ticks.stat().st_mtime_ns) if (ticks / "000000.json").is_file() else 0


def pending(scene, domain):
    total = 0
    if not owner(scene) or (domain and domain not in scene.get(records.OWNERS, {}).values()):
        return 0
    for folder in attempts(directory(scene, domain)):
        try:
            total += size(folder)
        except OSError:
            # A different Blender can finish the take while we draw.
            continue
    return total


def read_preset(folder):
    # Old versions could leave empty files behind on a full disk.
    try:
        data = json.loads((folder / "quality.json").read_bytes())
        if isinstance(data, dict) and isinstance(data.get("before"), dict) and isinstance(data.get("name"), str):
            return data
    except (OSError, ValueError):
        pass


def roots(scene, owners=None, world=False):
    """Resolve Clear before removing any objects, even after reopening."""
    if not owner(scene):
        return
    if owners is None:
        parent, prefix = namespace(scene)
        candidates = parent.glob(prefix + "[0-9a-f]" * 20)
    else:
        registered = set(scene.get(records.OWNERS, {}).values())
        candidates = [directory(scene, o, name) for o, name in owners if o in registered]
        if world:
            candidates.append(directory(scene, None))
    for root in candidates:
        if any(attempts(root)):
            yield root


@contextmanager
def clearing(roots):
    with ExitStack() as locks:
        for root in roots:
            locks.enter_context(locked(root))
            locks.enter_context(exclusive(root / "worker.lock"))
        yield
        for root in roots:
            for folder in list(attempts(root)):
                try:
                    discard(folder)
                except OSError as exc:
                    raise OSError(f"Could not delete {folder}. Check permissions and use Clear again.") from exc


def preset(domain, fields):
    from . import liquid_quality as quality
    settings = quality.modifier(domain).domain_settings
    for name in quality.LEVELS:
        if fields == quality.fields(name):
            return {"name": name, "before": {k: getattr(settings, k) for k in fields}}


def requested(scene, domain):
    # On reopening, Blender still has the settings from before a one-shot
    # preset. Never mask edits to those settings, even during recovery.
    from . import liquid_quality as quality
    folder = max((d for d, reader in inspected(directory(scene, domain)) if reader),
                 key=lambda d: d.stat().st_mtime_ns, default=None)
    if folder and (saved := read_preset(folder)):
        for name in quality.LEVELS:
            if saved == preset(domain, quality.fields(name)):
                return name


def signature(engine, src, first, origin):
    # UUIDs allocated after the last .blend save are different on reopen.
    # Names, row numbers, slot order, identities of all references and
    # the exact scene/track bytes still have to agree.
    manifest = json.loads((src / "manifest.json").read_bytes())
    keys = {obj["key"]: i for i, obj in enumerate(manifest["objects"])}
    for obj in manifest["objects"]:
        obj["key"] = keys[obj["key"]]
    manifest["slots"] = [keys[key] for key in manifest["slots"]]
    for row in manifest["intent"]:
        if "targets" in row:
            row["targets"] = [keys[key] for key in row["targets"]]
    h = hashlib.sha256(json.dumps([first, origin, manifest], sort_keys=True).encode())
    for path in (engine, src / "scene.json", src / "packs/scene.pack"):
        with path.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                h.update(chunk)
    return h.hexdigest()


def discard(folder):
    # Delete only owned solver files. Keep the marker until deletion succeeds.
    take = folder / "result.vsim"
    if take.exists():
        flag = folder / "discarding"
        if not flag.exists():
            flag.touch(exist_ok=False)
        retry_sharing(shutil.rmtree, take)
    for name in ("quality.json", "input.tmp", "discarding"):
        retry_sharing((folder / name).unlink, missing_ok=True)
    marker = folder / "input.sha256"
    signature = marker.read_bytes()
    retry_sharing(marker.unlink)
    try:
        retry_sharing(folder.rmdir)
    except OSError:
        # A directory handle alone can prevent the last removal. Restore
        # ownership so the next bake or Clear can finish the job.
        with marker.open("xb") as stream:
            stream.write(signature)
        raise


def checkpoint(take):
    for path in sorted((take / "checkpoints").glob("*.json"), reverse=True):
        if path.stem.isdecimal() and (take / "packs" / f"checkpoint-{path.stem}.pack").is_file():
            return int(path.stem)
    return -1


class Saved:
    """A fresh generation for each solve. Never append to a stopped take."""

    def __init__(self, root, domain, engine, src, first, origin, device=None, fields=None):
        self.preset = preset(domain, fields) if fields else None
        self.root = root
        self.complete = False
        self.key = signature(engine, src, first, origin)
        self.output = None
        # Playback needs the same tracks. A solver state additionally
        # requires the same device and driver as the interrupted run.
        if device is None:
            from .liquid_quality import query
            device = (query(engine, b"{}") or {}).get("identity", "")
        self.device = device
        self.src = src
        self.best, self.resume = self.prune()
        self.source = self.best if self.resume >= 0 else src
        # Ordinary Bake after Recover has no override. The .blend on
        # disk can still predate the preset, even after several retries.
        if self.best and (previous := read_preset(self.best.parent)):
            # A new explicit choice after an edit records a new baseline.
            if self.preset is None or (self.preset["before"] == fields and
                                       self.preset["name"] == previous["name"]):
                self.preset = previous

    def prune(self):
        # A killed process never runs finally. Apply the same rule on
        # entry and exit, under both locks. Never resume a different input.
        folders = set()
        keep, score = None, ()
        for folder, reader in inspected(self.root):
            folders.add(folder)
            if self.complete or not reader:
                continue
            frames = sum(1 for _ in reader.ticks())
            if not frames:
                continue
            full = frames == 1 + sum(span["ticks"] for span in reader.manifest["clock"]["spans"])
            try:
                _, key, device = (folder / "input.sha256").read_bytes().split(b"\n", 2)
                match = key == self.key.encode()
                tick = checkpoint(reader.path) if match and self.device and device == self.device.encode() else -1
                rank = (match, full or tick >= 0, frames, tick, folder.stat().st_mtime_ns)
            except OSError:
                folders.remove(folder)
                continue
            if rank > score:
                keep, score = folder, rank
        for folder in folders - {keep}:
            discard(folder)
        if keep and score[0]:
            return keep / "result.vsim", score[3]
        return None, -1

    def recover(self):
        if not self.best or not count(self.best):
            raise ValueError("No finished frames match this scene. Bake again.")
        return self.best

    def launch(self, engine):
        folder = Path(tempfile.mkdtemp(prefix="take-", dir=self.root))
        self.output = folder / "result.vsim"
        # Publish the signature last. Until then this is not a candidate
        # for recovery, even if the process dies between the two writes.
        tmp = folder / "input.tmp"
        try:
            if self.preset:
                tmp.write_text(json.dumps(self.preset), encoding="utf8")
                retry_sharing(tmp.replace, folder / "quality.json")
            tmp.write_bytes(f"{self.root.name}\n{self.key}\n{self.device}".encode())
            retry_sharing(tmp.replace, folder / "input.sha256")
        except OSError:
            retry_sharing(shutil.rmtree, folder)
            raise
        return worker.Request(engine, "liquid", self.source, self.output,
                              str(self.resume) if self.resume >= 0 else "-")

    def bind(self, reader):
        if self.resume >= 0 or self.output is None:
            # Rebind UUIDs allocated since the last .blend save. The
            # signature has checked the exact object and slot order.
            manifest = json.loads((self.src / "manifest.json").read_bytes())
            old = reader.manifest
            aliases = {a["key"]: b["key"] for a, b in zip(old["objects"], manifest["objects"], strict=True)
                       if dict(a, key=b["key"]) == b}
            if (len(aliases) != len(manifest["objects"]) or
                    [aliases.get(key) for key in old["slots"]] != manifest["slots"]):
                raise ValueError("The saved liquid object or slot order changed. Bake again.")
            old.update(objects=manifest["objects"], slots=manifest["slots"])

    def solve(self, engine, first, total, warnings, job=None, recover=False):
        """Finish or interrupt a private solve before touching playback."""
        from .liquid import liquid_progress
        from .physika_vsim import Reader
        self.error = None
        if recover or (self.best and count(self.best) == total):
            path = self.recover()
            if recover and count(path) < total:
                self.error = InterruptedError("Recovered after interruption")
        else:
            def drain():
                try:
                    for tick in liquid_progress(process, first, warnings):
                        if job:
                            job.completed = tick+1
                except Exception as exc:
                    self.error = exc.with_traceback(None)

            with self.launch(engine) as process:
                if job:
                    process.reader = Thread(target=drain)
                    process.reader.start()
                    while process.reader.is_alive() and not job.cancelled:
                        yield False
                    if job.cancelled:
                        process.child.kill()
                        process.reader.join()
                        self.error = InterruptedError("Bake cancelled")
                else:
                    drain()
            path = self.output
        self.done = self.kept = count(path)
        if not self.done:
            raise self.error or ValueError("No liquid frames were written")
        if self.done > total or (not self.error and self.done != total):
            raise ValueError("Unexpected liquid frame count")
        self.reader = Reader(path)
        self.bind(self.reader)


def describe(exc, domain, frame, saved=None):
    detail = exc.report if isinstance(exc, Error) else {}
    code = detail.get("code", "")
    reason = code.removeprefix("world.").removeprefix("liquid.")
    message = detail.get("message", "")
    if reason == "interval" and "Invalid liquid frame interval" in message:
        help = "Each frame must cover more than zero and at most 0.1 seconds. Raise the frame rate or lower Time Scale."
    elif reason == "interval":
        help = "Water or a collider moved too far in one frame. Slow the motion or raise the scene frame rate."
    elif reason == "transfer" and "below" in message:
        help = "The water source is too small for this grid. Use a larger source or raise the resolution."
    elif reason == "transfer":
        help = "Too much water moved into one place. Slow the flow and check for overlapping sources."
    elif reason == "support":
        help = "Water left the grid. Check for sources overlapping solids and raise the scene frame rate."
    elif reason == "state":
        help = "The water became unstable. Check the source size and speed and lower Time Scale."
    elif reason in {"coupling", "projection"}:
        help = "The water could not settle around the obstacles. Slow moving objects or reduce the liquid time scale."
    elif reason == "clearance":
        help = "Water is trapped between solid surfaces. Leave a wider gap or give it a way out."
    elif reason == "capacity":
        help = "The water exceeded the available capacity. Lower the resolution or reduce the inflow or spray."
    elif reason in {"memory", "device_budget", "gpu.budget"} or isinstance(exc, MemoryError) or "memory" in code:
        help = "There is not enough memory for this water. Close other applications, lower the resolution or use Fast."
    elif "disk" in code:
        help = "The water cache needs more disk space. Free space on the project drive."
    elif "gpu" in code:
        help = "The graphics card stopped the bake. Close other graphics applications or use Fast."
    elif reason == "input":
        help = "Check the liquid sources, collider sizes and gravity before baking again."
    elif isinstance(exc, InterruptedError):
        help = "Bake again to continue."
    else:
        help = "The solver stopped. Check available memory and disk space, then bake again."
    original = f'{code} — {detail["message"].rstrip(".")}. {detail["fix"]}' if detail else (str(exc) or type(exc).__name__)
    place = domain.name
    target = detail.get("target")
    if target and target != "0":
        from .identity import REGISTRY
        scene = domain if isinstance(domain, bpy.types.Scene) else bpy.context.scene
        for row in json.loads(scene.get(REGISTRY, "[]")):
            if target in (row["piece"], row["link"]):
                place += " / " + row["name"]
                break
    if detail.get("path"):
        original += f' ({detail["path"]})'
    if saved:
        from .liquid_quality import kept_size
        folder = (saved.output or saved.best).parent
        help += f" Kept {kept_size(size(folder))} on disk."
    return f"{place}, frame {frame}. {help} [{original}]"


def stopped(exc, message):
    error = (Error.from_engine(exc.report, message) if isinstance(exc, Error)
             else Error("liquid", "stopped", message, "Bake again to continue."))
    error.kept = True
    return error
