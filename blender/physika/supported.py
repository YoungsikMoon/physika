# SPDX-License-Identifier: GPL-3.0-or-later
"""Which computers cloth, soft bodies and hair run on. The one place that says so: the panels and Python's errors take the
words from here, and `python3 blender/physika/supported.py` writes them into the docs (with --check it only looks whether they are there)."""
import sys

NEEDS = "Cloth, soft bodies and hair need an NVIDIA GTX 16, RTX 20 or later with driver 520 or later, or a Mac with an Apple chip."

TABLE = """\
| Computer | |
| --- | --- |
| NVIDIA GTX 16, RTX 20 and later, and workstation or server cards of the same age (T4, L4), driver 520 or later, on Windows or Linux | Supported. Tried on a T4 and an L4 |
| Mac with an Apple chip, macOS 13 or later | Supported. Tried on an M2 and an M2 Pro with 16 GB. M1, M3, M4 and Macs with 8 GB should work and are not tried yet |
| Older NVIDIA cards (GTX 10 and before), older drivers | Not supported. A newer driver is free, from nvidia.com/drivers |
| AMD and Intel graphics, computers without a graphics card, Macs with an Intel processor | Not supported |
"""


def found(trouble, name):
    """What is there instead. `trouble`: what the library says about NVIDIA's part of it, `name`: what draws Blender's window."""
    if trouble:
        return trouble[0].upper() + trouble[1:] + '.'
    if 'nvidia' in name.lower() or 'geforce' in name.lower():
        return f"{name} was found, but not NVIDIA's own driver. Install it from nvidia.com/drivers."
    return f"{name} is not supported." if name else "No supported graphics card was found."


def sentence(trouble, name):
    """What was found comes first: Blender cuts an operator's message off after some 210 letters."""
    return f"{found(trouble, name)} {NEEDS}"


def _docs(check):
    """The words between two marks in the docs."""
    from pathlib import Path
    root, stale = Path(__file__).parents[2], []
    for file, text in ('README.md', f"{NEEDS} [What is tried](docs/cloth.md#which-computer-it-needs)\n"), ('docs/cloth.md', TABLE):
        old = (root / file).read_text(encoding='utf8')
        before, _, rest = old.partition('<!-- supported -->\n')
        _, end, after = rest.partition('<!-- /supported -->')
        if not end:
            sys.exit(f'{file}: the marks are missing')
        new = f'{before}<!-- supported -->\n{text}<!-- /supported -->{after}'
        if new != old:
            stale.append(file)
            if not check:
                (root / file).write_text(new, encoding='utf8')
    if check and stale:
        sys.exit(f'{", ".join(stale)}: not what blender/physika/supported.py says. Run it')


if __name__ == '__main__':
    _docs('--check' in sys.argv)
