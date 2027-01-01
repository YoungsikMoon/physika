"""Build one native engine and package only that platform's extension."""
import ast
from collections import Counter
import base64
import builtins
import hashlib
import os
from pathlib import Path
import platform
import json
import sys
import shutil
import subprocess
import symtable
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZipInfo


SHARED_MODULES = ("publish.py", "flipbook.py")
CLOTH_MODULES = ("physika_cloth.py", "physika_fabrics.py", "physika_hair.py", "physika_fibres.py")
CLOTH_LIBRARY = {"linux-x64": "libphysika_cloth.so", "macos-arm64": "libphysika_cloth.dylib", "windows-x64": "physika_cloth.dll"}
JOBS = os.environ.get("PHYSIKA_JOBS") or str(min(32, os.cpu_count() or 1))  # fewer on a machine that others use, too


def platform_manifest(path, module, target):
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    data = tomllib.loads(path.read_text(encoding="utf8"))
    version = data["version"]
    wheel = f"./wheels/{module}_api-{version}-py3-none-any.whl"
    if (data["id"] != module or data["wheels"] != [wheel]
            or sorted(data["platforms"]) != ["linux-x64", "macos-arm64", "windows-x64"]
            or target not in data["platforms"]):
        raise ValueError("Unexpected extension identity, wheel or platforms")
    data["platforms"] = [target]
    # The manifest uses strings and arrays of strings in one level of tables.
    lines = []
    for section, fields in [("", data), *((k, v) for k, v in data.items() if isinstance(v, dict))]:
        if section:
            lines.append(f"\n[{section}]")
        for key, value in fields.items():
            if not isinstance(value, dict):
                lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
    if tomllib.loads(path.read_text(encoding="utf8")) != data:
        raise ValueError("Platform manifest failed to round-trip")
    return version


def build_api(source, addon, version):
    module = addon.name
    identity = f"{module}_api-{version}"
    filename = f"{identity}-py3-none-any.whl"
    info = identity + ".dist-info"
    name = module.replace("_", "-") + "-api"
    files = {
        f"{module}/__init__.py": source.read_bytes(),
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode(),
        f"{info}/WHEEL": b"Wheel-Version: 1.0\nGenerator: physika\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    rows = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        rows.append(f"{name},sha256={digest},{len(data)}\n")
    files[f"{info}/RECORD"] = ("".join(rows) + f"{info}/RECORD,,\n").encode()
    wheels = addon / "wheels"
    wheels.mkdir()
    with ZipFile(wheels / filename, "w") as wheel:
        for name, data in files.items():
            wheel.writestr(ZipInfo(name), data)



def cloth_library(target):
    folder = Path("cloth/build")
    args = ["cmake", "-S", "cloth", "-B", folder, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCLOTH_PROCESSOR_ONLY=OFF"]
    if target == "macos-arm64":
        args += ["-DCMAKE_OSX_ARCHITECTURES=arm64", "-DCMAKE_OSX_DEPLOYMENT_TARGET=13.0"]
    if target == "windows-x64":
        args += ["-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++", "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"]
    subprocess.run(args, check=True)
    subprocess.run(["cmake", "--build", folder, "--parallel", JOBS, "--", "-k", "0"], check=True)  # every error at once
    return folder / CLOTH_LIBRARY[target]


def named(library):
    """Its name in the extension says what is in it. A program that has loaded a library is given that one again for the same path, so an
    update in a running Blender would go on computing with the old one."""
    return f"{library.stem}-{hashlib.sha256(library.read_bytes()).hexdigest()[:10]}{library.suffix}"


def names(source):
    """What is wrong with a module's names: a function or class defined twice, or a name that a function wants and nobody gives."""
    tree, table, gives = ast.parse(source), symtable.symtable(source, '', 'exec'), set(dir(builtins)) | {'__file__', '__package__', '__path__'}
    if any(isinstance(n, ast.ImportFrom) and n.names[0].name == '*' for n in ast.walk(tree)):
        return []
    own = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    wrong = [f'{k} is defined twice' for k in sorted({k for k in own if own.count(k) > 1})]
    every = [table]
    for t in every: # grows on the way
        every += t.get_children()
        gives |= {k.get_name() for k in t.get_symbols() if k.is_assigned() | k.is_imported() | k.is_namespace() and (t is table or k.is_declared_global())}
    return wrong + [f'{k.get_name()} is unknown in {t.get_name()}' for t in every for k in t.get_symbols() if k.is_referenced() and k.is_global() and k.get_name() not in gives]


def build():
    os.chdir(Path(__file__).resolve().parents[1])
    if wrong := [f'{p}: {k}' for d in ("blender", "blender/physika", "cloth/python") for p in sorted(Path(d).glob("*.py")) for k in names(p.read_text(encoding="utf8"))]:
        raise ValueError("\n".join(wrong))
    import runpy
    schema = runpy.run_path("blender/physika/schema.py")
    if Path("engine/core/effects.h").read_text() != schema["engine_header"]():
        raise ValueError("Regenerate with python3 blender/physika/schema.py --engine > engine/core/effects.h")
    host = (platform.system(), platform.machine().lower())
    target = {("Darwin", "arm64"): "macos-arm64", ("Linux", "x86_64"): "linux-x64",
              ("Windows", "amd64"): "windows-x64"}[host]
    # Both check and release staging run the linked shader checks here,
    # before copying executables into the extension.
    args = ["cmake", "-S", "engine", "-B", "engine/build", "-G", "Ninja",
            f"-DPython3_EXECUTABLE={sys.executable}",
            "-DCMAKE_BUILD_TYPE=Release", "-DFETCHCONTENT_UPDATES_DISCONNECTED=ON"]
    blender = os.environ.get("BLENDER", "blender")
    if target == "linux-x64":
        args.append("-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc")
    if target == "windows-x64":
        # By name: with LLVM on the path for the cloth library CMake would take its clang here, too, and link to Microsoft's C++
        # runtime as DLLs, which Windows doesn't have by itself.
        args.extend(["-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl"])
        # A hash of the program in place of the time of linking: one source, one engine, to the byte.
        args.extend(["-DCMAKE_EXE_LINKER_FLAGS=/Brepro", "-DCMAKE_SHARED_LINKER_FLAGS=/Brepro"])
    if target == "macos-arm64":
        args.extend(["-DCMAKE_OSX_ARCHITECTURES=arm64", "-DCMAKE_OSX_DEPLOYMENT_TARGET=13.0"])
        blender = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
    subprocess.run(args, check=True)
    subprocess.run(["cmake", "--build", "engine/build", "--parallel", JOBS], check=True)
    engine = "physika_engine" + (".exe" if os.name == "nt" else "")
    Path("dist").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=Path("dist").resolve()) as tmp:
        addon = Path(tmp) / "physika"
        addon.mkdir()
        source = Path("blender/physika")
        if source.is_symlink() or (source / "api.py").is_symlink():
            raise ValueError(source)
        for name in ("LICENSE", "__init__.py", "blender_manifest.toml",
                     "buoyancy.py", "liquid.py", "liquid_air.py", "liquid_playback.py", "liquid_recovery.py", "liquid_surface.py", "liquid_quality.py", "wetness.py", "wet_material.py",
                     "cache.py", "debris.py", "dust.py", "volume.py", "worker.py", "flipbook_render.py", "emitters.py", "manta_import.py", "manta_liquid.py", "cloth.py", "diagonals.py", "cloth_fields.py", "supported.py", "cloth_springs.py", "cloth_panel.py", "soft.py", "soft_panel.py", "strands.py", "strands_curves.py", "strands_panel.py", "tear_playback.py", "dynamics.py", "particles.py", "export.py", "field_data.py", "fields.py", "fracture.py", "impact.py", "preview.py",
                     "cut.py", "records.py", "relief.py", "schema.py", "physika_vsim.py", "identity.py", "intent_v2.py", "take.py"):
            if (source / name).is_symlink():
                raise ValueError(name)
            shutil.copyfile(source / name, addon / name)
        if missing := {p.name for p in source.glob("*.py")} - {p.name for p in addon.glob("*.py")} - {"api.py"}:  # that one is a wheel
            raise ValueError(f"Not packed, so the installed add-on could not load: {sorted(missing)}")
        shutil.copytree(source / "presets", addon / "presets", ignore=shutil.ignore_patterns("__pycache__"))
        for name in CLOTH_MODULES:
            shutil.copyfile(Path("cloth/python") / name, addon / name)
        version = platform_manifest(addon / "blender_manifest.toml", addon.name, target)
        if sys.argv[1:] and sys.argv[1:] != [version]:
            raise ValueError(f"Expected extension version {sys.argv[1]}, found {version}")
        for name in SHARED_MODULES:
            shutil.copyfile(Path("python/physika") / name, addon / name)
        build_api(source / "api.py", addon, version)
        binary = addon / "bin" / target
        binary.mkdir(parents=True)
        shutil.copy2(Path("engine/build") / engine, binary)
        shutil.copy2(Path("engine/build") / engine.replace("physika_engine", "physika_cloth"), binary)
        shutil.copy2(Path("engine/build/physika_vsim_native.bin"), binary)
        library = cloth_library(target)
        shutil.copy2(library, binary / named(library))
        licences = addon / "bin/cloth"
        licences.mkdir()
        for name in ("LICENSE-MIT", "LICENSE-APACHE"):
            shutil.copyfile(Path("cloth") / name, licences / name)
        for name in ("LICENSE-MIT", "LICENSE-APACHE", "NOTICE"):
            shutil.copyfile(Path("engine") / name, addon / "bin" / name)
        shutil.copyfile("engine/build/_deps/manifold-src/LICENSE", addon / "bin/Manifold-LICENSE.txt")
        subprocess.run([blender, "--command", "extension", "build", "--source-dir", addon,
                        "--output-dir", tmp], env=dict(os.environ, BLENDER_USER_RESOURCES=tmp),
                       check=True)
        archive, = Path(tmp).glob("*.zip")
        if archive.name != f"{addon.name}-{version}.zip":
            raise ValueError(f"Unexpected extension archive: {archive.name}")
        return archive.replace(Path("dist") / archive.name)


def tests(archive, *folders):
    """The engine's and the cloth library's own tests, after packing: they take far longer than the build, and others can try the zip
    meanwhile. If one fails, the zip goes."""
    try:
        for folder in folders:
            directory = Path(folder).resolve()
            command = ["ctest", "--test-dir", directory]
            listing = subprocess.run([*command, "--show-only=json-v1"], check=True,
                                     stdout=subprocess.PIPE, text=True).stdout
            registered = Counter(case["name"] for case in json.loads(listing)["tests"])
            if not registered:
                raise ValueError(f"{folder} registered zero native tests")
            # Keep the exact registration, including Python paths that exist
            # only while the wheel's build environment is active.
            (directory / "tests.json").write_text(listing, encoding="utf8")
            junit = directory / "native-tests.xml"
            junit.unlink(missing_ok=True)
            completed = subprocess.run([*command, "--output-on-failure", "--no-tests=error", "--output-junit", junit])
            if not junit.is_file():
                completed.check_returncode()
            cases = list(ET.parse(junit).iter("testcase"))
            for case in cases:
                if case.get("name") == "apple":
                    for line in case.findtext("system-out", "").splitlines():
                        if line.startswith("KNOWN Mac repeat difference "):
                            print(line, flush=True)
            completed.check_returncode()
            reported = Counter(case.attrib["name"] for case in cases)
            if reported != registered:
                raise ValueError(f"{folder} native result count {len(cases)}/{registered.total()}, "
                                 f"missing {list((registered - reported).elements())}, "
                                 f"extra {list((reported - registered).elements())}")
            ran = sum(case.get("status") == "run" and case.find("skipped") is None for case in cases)
            if not ran:
                raise ValueError(f"{folder} ran zero of {registered.total()} native tests")
            print(f"Native {folder}: {ran} ran, {len(cases) - ran} skipped, {registered.total()} registered", flush=True)
    except BaseException:
        archive.unlink()
        raise


if __name__ == "__main__":
    tests(build(), "engine/build", "cloth/build")
