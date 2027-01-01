# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run with an installed extension. Requires neither a GPU nor a scene."""
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from physika import _addon

probe = """
import os, sys
with open(sys.argv[1], "a+b") as lock:
    try:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(3)
    os._exit(0)
"""


def check(root, busy):
    args = [sys.executable, "-c", probe, str(root/"lock")]
    assert subprocess.run(args).returncode == (3 if busy else 0)


def cleanup(root):
    recovery = _addon.liquid_recovery
    folder = root / "take-busy"
    take = folder / "result.vsim"
    marker = folder / "input.sha256"
    shared = PermissionError("In use")
    shared.winerror = 32
    remove = recovery.shutil.rmtree
    for error, calls in ((shared, 4), (PermissionError("Read only"), 1)):
        take.mkdir(parents=True)
        marker.write_bytes(root.name.encode() + b"\nkey\ndevice")
        with patch.object(recovery.shutil, "rmtree", side_effect=error) as blocked:
            try:
                recovery.discard(folder)
            except PermissionError:
                assert marker.is_file() and blocked.call_count == calls
            else:
                raise AssertionError("Lost a permanent deletion failure")

        # An interrupted deletion can leave no readable indexes. The
        # following bake still prunes it before launching the worker.
        attempts = []
        def once(path):
            attempts.append(path)
            if len(attempts) == 1:
                raise shared
            remove(path)

        with patch.object(recovery.shutil, "rmtree", once), patch.object(recovery, "signature", return_value="key"):
            recovery.Saved(root, None, None, None, 1, None, device="device")
        assert attempts == [take, take] and not folder.exists()

    folder.mkdir()
    signature = root.name.encode() + b"\nkey\ndevice"
    marker.write_bytes(signature)
    with patch.object(Path, "rmdir", side_effect=PermissionError("Directory busy")):
        try:
            recovery.discard(folder)
        except PermissionError:
            assert marker.read_bytes() == signature
        else:
            raise AssertionError("Lost a directory deletion failure")
    with recovery.clearing([root]):
        pass
    assert not folder.exists()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with _addon.liquid_recovery.locked(root):
            check(root, busy=True)
        check(root, busy=False)
        cleanup(root)
        with _addon.liquid_recovery.locked(root):
            pass
    print("PASS liquid recovery lock")
