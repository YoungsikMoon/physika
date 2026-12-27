# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run small solver scenes serially under both Metal validation layers."""
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


def recoveries(stage):
    info = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator"])
    count = int(re.search(rb'"recoveryCount"=(\d+)', info)[1])
    print(f"{stage} recoveries={count}", flush=True)
    return count


liquid, smoke, cloth = sys.argv[1:]
env = dict(os.environ, MTL_DEBUG_LAYER="1", MTL_SHADER_VALIDATION="1")


def run(executable, *args):
    name = Path(executable).name
    start = recoveries("start " + name)
    try:
        subprocess.run([executable, *args], env=env, check=True)
    finally:
        if recoveries("end " + name) != start:
            raise RuntimeError("GPU recovery during Metal validation")


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    # One free marker spans two tiles. The 24-byte key page cannot stand in for a FlowBox.
    marker = root / "marker"
    # Then inject through a prescribed inlet, which also has no flow boxes.
    floor = (0, 0, -1, 0, 5, 5, 1, 0, 0, 0, 0, 0)
    frame = struct.Struct("<4f2I20f")
    marker.write_bytes(frame.pack(.1, 0, 1/24, 1000, 1, 1, .4, .4, .8, 1, 0, 0, 0, 0, *floor)
                       + frame.pack(.1, 0, 1/24, 1000, 1, 1, .4, .4, 2, 1, 0, 0, -1, 1, *floor))
    # An analytic force makes this small patch use the device solver.
    patch = root / "patch"
    patch.write_text("""0 0 1 3 0 1 1 2 0 720 1
3 2 .00008 .08 .5 .01 0 0 0 8 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
0 1 0 0 0 0 0 0 1 1 1
0 1 2
0 0 0 2 0 0
FORCE POINT SPHERE 0 0 0 0  0 0 0  0 0 1  0 -1 0  0 -1 0  1 1 10 0 0 0 0
""")
    run(liquid, marker, root / "markers")
    run(smoke, root, "2")
    run(cloth, patch, root / "frames")
