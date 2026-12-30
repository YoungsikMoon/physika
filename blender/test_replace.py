# SPDX-License-Identifier: GPL-3.0-or-later
"""The add-on replaced and removed by hand while its cloth library is loaded, as in the session of somebody who has just baked.

python3 blender/test_replace.py BLENDER EXTENSION_ZIP

Uses the operators behind Preferences > Get Extensions > Install from Disk and Uninstall. Windows doesn't let go of a library that a
program has loaded, so what is left in the folder is said, and has to be gone after the next start.
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

NAME = 'bl_ext.user_default.physika'
NEWER = '99.0.0'


def drive():
    blender, first = sys.argv[1], Path(sys.argv[2]).resolve(strict=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        newer = Path(tmp) / 'physika-newer.zip'
        with ZipFile(first) as a, ZipFile(newer, 'w', ZIP_DEFLATED) as b:
            for item in a.infolist():
                data = a.read(item)
                if item.filename.endswith('blender_manifest.toml'):
                    data, n = re.subn(rb'(?m)^version = ".*"$', f'version = "{NEWER}"'.encode(), data)
                    assert n == 1
                item.filename = item.filename.replace('physika_cloth-', 'physika_cloth-newer') # as another build of it is called
                b.writestr(item, data)
        env = {k: v for k, v in os.environ.items() if not k.startswith('BLENDER_USER_')}
        (Path(tmp) / 'profile').mkdir() # without it Blender takes the user's own
        env.update(BLENDER_USER_RESOURCES=str(Path(tmp) / 'profile'), PHYSIKA_PROCESSOR='1')
        for part in 'replace', 'after':
            subprocess.run([blender, '-b', '--python-exit-code', '1', '--python', __file__, '--', part, first, newer, tmp], check=True, env=env)
        print('PASS replace', flush=True)


def install(path, version):
    import bpy
    assert bpy.ops.extensions.package_install_files(filepath=str(path), repo='user_default', enable_on_install=True) == {'FINISHED'}
    manifest = Path(sys.modules[NAME].__file__).with_name('blender_manifest.toml')
    found = re.search(r'(?m)^version = "(.*)"$', manifest.read_text(encoding='utf8'))[1]
    assert version in (None, found), f'{manifest} is {found}, not {version}'
    return found


def bake(folder, name):
    import bpy
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=1)
    bpy.ops.object.modifier_add(type='CLOTH')
    bpy.context.object.modifiers[-1].point_cache.frame_end = bpy.context.scene.frame_end = 4
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(folder) / f'{name}.blend'))
    assert bpy.ops.physika.bake_cloth() == {'FINISHED'}
    library = sys.modules[NAME + '.cloth'].library().q
    path = Path(library._name)
    assert path.is_file(), path
    print(name, 'baked with', path, flush=True)
    return library._handle


def left(folder):
    return sorted(str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()) if folder.exists() else []


def inside(part, first, newer, folder):
    import addon_utils
    import bpy
    if part == 'replace':
        version = install(first, None)
        old = bake(folder, 'first')
        place = Path(sys.modules[NAME].__file__).parent
        install(first, version) # the same once more: what somebody does who thinks that it went wrong
        bake(folder, 'again')
        install(newer, NEWER)
        assert bake(folder, 'newer') != old, 'the new add-on computes with the old library'
        repo, = [i for i, r in enumerate(bpy.context.preferences.extensions.repos) if r.module == 'user_default']
        assert bpy.ops.extensions.package_uninstall(repo_index=repo, pkg_id='physika') == {'FINISHED'}
        assert addon_utils.check(NAME) == (False, False) and not hasattr(bpy.types, 'PHYSIKA_OT_bake_cloth'), addon_utils.check(NAME)
        assert not (place / 'blender_manifest.toml').exists()
        print('left while Blender runs:', left(place.parent), flush=True)
    else:
        place = Path(bpy.utils.user_resource('EXTENSIONS')) / 'user_default'
        assert not (place / 'physika').exists(), left(place / 'physika')
        print('left after the next start:', left(place), flush=True)
        install(first, None)
        bake(folder, 'anew')


if __name__ == '__main__':
    try:
        import bpy  # noqa: F401
    except ImportError:
        drive()
    else:
        inside(*sys.argv[sys.argv.index('--') + 1:])
