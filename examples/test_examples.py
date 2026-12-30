# SPDX-License-Identifier: MIT
"""Run each builder and read its cache through the installed extension."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
# Compile camera and asset scripts without downloading art or starting a render.
for script in root.rglob("*.py"):
    compile(script.read_bytes(), str(script), "exec")
with tempfile.TemporaryDirectory() as tmp:
    scripts = sorted(root.glob("*/scene.py"))
    cases = [(script, "physika") for script in scripts]
    # Native constrained worlds can crash at teardown after both files
    # have been written. Check the process exit status as well.
    cases.extend((root / name / "scene.py", "blender") for name in ("tower-split", "earthquake", "implosion"))
    for script, engine in cases:
        subprocess.run(
            [
                sys.argv[1],
                "-b",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "-P",
                str(root / "run.py"),
                "--",
                script.parent.name,
                engine,
                "--tiny",
                "--output",
                tmp,
            ],
            check=True,
        )
        bake = Path(tmp) / script.parent.name / engine
        result = json.loads((bake / "result.json").read_text())
        if (
            result["scene"] != script.parent.name
            or result["frame"] != 4
            or not (bake / "scene.blend").is_file()
        ):
            raise RuntimeError(f"Incomplete tiny bake for {script}")
print("PASS examples", flush=True)
