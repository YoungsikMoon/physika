# SPDX-License-Identifier: MIT OR Apache-2.0
"""A refusal must explain the failed resume and leave the take intact."""
from pathlib import Path
import subprocess


def refused(command, diagnostic, *paths):
    def contents():
        return {p: p.read_bytes() for root in map(Path, paths)
                for p in (root, *root.rglob('*')) if p.is_file()}

    before = contents()
    result = subprocess.run(command, capture_output=True)
    assert result.returncode == 1 and diagnostic in result.stderr, (result.returncode, result.stderr)
    assert contents() == before, 'the failed resume changed the take'
