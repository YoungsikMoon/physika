"""Run with python -I python/test_guides.py using the installed USD extra and a GPU."""
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def guide(page):
    return (ROOT / "docs" / (page + ".md")).read_text(encoding="utf-8")


class Guides(unittest.TestCase):
    def test_cloth_requirements(self):
        for page in ("constraints", "constraints-in-five-examples", "tearing"):
            with self.subTest(page=page):
                intro = guide(page).split("## Plain Python")[-1].split("##", 1)[0].split("```", 1)[0]
                for term in ("Metal", "Vulkan", "GPU", "Blender", "CPU"):
                    self.assertIn(term, intro)

    def test_shot_count(self):
        import ast
        script = ast.parse((ROOT / "examples/constraints/shots.py").read_text(encoding="utf-8"))
        shots, = [ast.literal_eval(loop.iter) for loop in ast.walk(script)
                  if isinstance(loop, ast.For) and getattr(loop.target, "id", "") == "shot"]
        self.assertEqual(len(shots), 4)
        self.assertIn("[four complete shots](../examples/constraints/shots.py)", guide("constraints"))

    def test_example_setup(self):
        intro = (ROOT / "README.md").read_text(encoding="utf-8").split("## Examples")[1].split("```")[0]
        for term in ("repository root", "PATH"):
            self.assertIn(term, intro)

    def test_cloth_cancellation(self):
        self.assertIn("Esc", guide("cloth"))

    def test_fire_duration(self):
        import re
        section = guide("game-engines").split("## Smoke, fire and dust")[1]
        command = next(line for line in section.splitlines() if line.startswith("physika export fire.vsim"))
        needed = sum(int(re.search("--" + key + r" (\d+)", command)[1])
                     for key in ("start", "frames", "crossfade"))
        self.assertIn(f"{needed} samples", section.split("```")[0])

    def test_gallery_repeat(self):
        examples = (ROOT / "README.md").read_text(encoding="utf-8").split("## Examples")[1].split("## ")[0]
        self.assertIn("--output", examples)
        self.assertIn("fresh", examples)
        self.assertIn("download", examples.lower())
        self.assertNotIn("Neither fonts nor Blender files", (ROOT / "examples/README.md").read_text(encoding="utf-8"))

    def test_usd_install(self):
        for source in [guide("standalone").split("```")[0],
                       *(p.read_text(encoding="utf-8") for p in (ROOT / "examples/standalone").glob("*.py"))]:
            self.assertIn('pip install "physika[usd]"', source)

    def test_missing_usd(self):
        import sys
        import tempfile
        from unittest.mock import patch
        import physika as pk

        with tempfile.TemporaryDirectory() as folder:
            scene = pk.Scene()
            scene.box("Box", (1, 1, 1), mass=1)
            take = scene.bake(Path(folder) / "box.vsim", frames=2)
            stage = Path(folder) / "box.usdc"
            with patch.dict(sys.modules, pxr=None), self.assertRaises(pk.Error) as caught:
                take.export(stage)
            self.assertIn("physika[usd]", caught.exception.report["fix"])
            self.assertFalse(stage.exists())
            take.export(stage)
            self.assertGreater(stage.stat().st_size, 0)

    def test_standalone_snippets(self):
        import subprocess
        import sys
        import tempfile

        for page, marker in (("constraints", "scene.compound("), ("standalone", '"tank.vsim"')):
            with self.subTest(page=page), tempfile.TemporaryDirectory() as folder:
                code, = [block.split("```")[0] for block in guide(page).split("```python")[1:]
                         if marker in block.split("```")[0]]
                subprocess.run([sys.executable, "-c", code], cwd=folder, check=True)
                self.assertEqual(len(list(Path(folder).glob("*.vsim/manifest.json"))), 1)


if __name__ == "__main__":
    unittest.main()
