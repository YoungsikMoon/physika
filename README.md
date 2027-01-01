<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-header-dark.png">
    <img alt="Physika by Voyager" src="docs/images/readme-header-light.png" width="600">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/physika/"><img alt="PyPI" src="https://img.shields.io/pypi/v/physika?label=PyPI&color=black"></a>
  <a href="https://github.com/voyager-so/physika/releases"><img alt="latest release" src="https://img.shields.io/github/v/release/voyager-so/physika?label=release&color=black"></a>
  <img alt="Blender 4.5+" src="https://img.shields.io/badge/Blender-4.5%2B-black?logo=blender&logoColor=white">
  <img alt="macOS, Linux, Windows" src="https://img.shields.io/badge/macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-black">
  <a href="#licence"><img alt="licence: engine MIT or Apache-2.0, Blender add-on GPL-3.0" src="https://img.shields.io/badge/licence-MIT%20%2F%20Apache--2.0%20%C2%B7%20add--on%20GPL-black"></a>
  <a href="https://discord.com/invite/voyagerai"><img alt="Discord" src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white"></a>
  <a href="https://x.com/ravisparikh"><img alt="Follow @ravisparikh on X" src="https://img.shields.io/badge/X-@ravisparikh-black?logo=x&logoColor=white"></a>
</p>

<p align="center"><b>The free, open-source physics engine for AI agents, starting in Blender.</b></p>

<p align="center">
  <a href="docs/water.md">Water</a>, <a href="docs/cloth.md">cloth</a>, <a href="docs/soft-body.md">soft bodies</a>, <a href="docs/hair.md">hair</a>, <a href="docs/particles.md">particles</a>, <a href="blender/README.md#fracture">destruction</a> and rigid bodies.
  Keep your Blender setup and press bake, or write the scene in Python.
</p>

<p align="center">
  <a href="#paste-this-into-your-agent">Get started</a> ·
  <a href="#examples">Examples</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="skills/physika/SKILL.md">Agent manual</a> ·
  <a href="python/README.md">Command line</a> ·
  <a href="https://discord.com/invite/voyagerai">Discord</a>
</p>

<p align="center">
  <a href="examples/tower-split"><img src="docs/images/hero.webp" width="800" alt="The same 20,175-piece building and wrecking balls baked twice. Left, the structure sags before impact in Blender. Right, it stands until impact in Physika."></a>
</p>

<p align="center">
  Same building, same wrecking balls. Watch the base before impact.
  <a href="examples/tower-split">Run the comparison</a>.
</p>

<p align="center">
  <a href="#cloth-soft-bodies-hair-and-particles"><img src="docs/images/soft.webp" width="800" alt="A lion turns its head and its mane swings. Then a cannonball tears a ship's sail open."></a>
</p>

<p align="center">
  Cloth, soft bodies, hair and fur.
</p>

<table>
<tr><td align="center" valign="top" width="33%"><img src="docs/images/soft/statue.webp" width="260" alt="Silk sliding off a marble statue"><br>Silk sliding off a marble statue</td><td align="center" valign="top" width="33%"><img src="docs/images/soft/satin.webp" width="260" alt="Satin dropped on steel spikes"><br>Satin dropped on steel spikes</td><td align="center" valign="top" width="33%"><img src="docs/images/soft/dancer.webp" width="260" alt="A skirt in a spin"><br>A skirt in a spin</td></tr>
<tr><td align="center" valign="top" width="33%"><img src="docs/images/soft/hammer.webp" width="260" alt="Jelly under a hammer"><br>Jelly under a hammer</td><td align="center" valign="top" width="33%"><img src="docs/images/soft/press.webp" width="260" alt="A gummy bear in a press"><br>A gummy bear in a press</td><td align="center" valign="top" width="33%"><img src="docs/images/soft/cape.webp" width="260" alt="A cape in the rain"><br>A cape in the rain</td></tr>
</table>

<a id="ways-to-use-physika"></a>

## Three ways to use Physika

| | Best for | Start |
| --- | --- | --- |
| **Agent or CLI** | Describe the shot or run a headless bake with [JSON reports](python/README.md) | [Copy the prompt](#paste-this-into-your-agent) or install the skill with `npx skills add voyager-so/physika` |
| **Blender** | [Make water](docs/water.md), bake rigid bodies or import [Fluid domains](docs/bake-with-physika.md), [Cloth, Soft Body and hair](docs/drop-in.md) or [particles](docs/particles.md) | [Install the extension](#install) |
| **Plain Python** | Build a scene, resume a take and export USD, Alembic, [glTF or VAT](docs/game-engines.md) | [Bake a wall](docs/standalone.md) |

## Water in 0.6

[Drop water into a tank in five steps](docs/water.md#first-water-in-five-steps).
Start with **Add Liquid Domain** in Physics Properties. Use a flow to fill
the tank or feed a stream. Water can float a crate or turn a hinged wheel.
Bake spray, foam and bubbles with the water, then select the banks and
choose **Bake Wetness** to leave a drying trail.

<a id="new-in-04-everything-soft"></a>

## Cloth, soft bodies, hair and particles

Select the object, keep its modifiers and bake. Physika reads the settings you already have and
plays the result back in Blender.

| | What it does | Start |
| --- | --- | --- |
| **Cloth** | Blender's own Cloth modifier with real fabrics: cotton, denim, silk, jersey. Pins, wind, sewing, pressure and contact between layers | Physics Properties → Cloth → **Bake with Physika** · [Guide](docs/cloth.md) |
| **Soft bodies** | What has an inside is solid all the way through, so jelly squashes and flesh keeps its volume, also with small holes in the mesh. Sheets and wires are springs, as in Blender | Physics Properties → Soft Body → **Bake with Physika** · [Guide](docs/soft-body.md) |
| **Hair and fur (preview)** | Particle hair and Curves, each in its own panel. How it moves can still change | Hair Dynamics → **Bake with Physika** · [Guide](docs/hair.md) |
| **Particles** | Sparks, rain, debris and flocks of boids, with moving emitters and force fields | Particle Properties → **Bake particles with Physika** · [Guide](docs/particles.md) |
| **Tears** | Cloth rips along edges that you mark, seams burst, pins let go. In plain Python folds and dents can stay, too | Cloth → Physika → **Tear Strength** · [Guide](docs/tearing.md) |
| **Attachments** | Hang, glue, stitch and tie things together, with links that break under load | [Five examples](docs/constraints-in-five-examples.md) |

A Soft Body with an inside bakes as a solid. Choose **Material Model → Springs** for a net of springs as in Blender.
[Which setups it bakes](docs/drop-in.md) · [What it can't do](docs/limits.md)

## Examples

After [installation](#install), download and extract this repository using **Code → Download ZIP**
or clone it. Run the example from the repository root with `blender` on your `PATH`.
Change `physika` to `blender` for the built-in solver. For a complete shot, remove
`--tiny`. Give each repeat a fresh output root, for example `--output renders-full`,
to keep the previous bake.

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- tower-split physika --tiny
```

<table>
<tr><td align="center" valign="top" width="33%"><a href="examples/million-dominoes"><img src="docs/images/gallery/million-dominoes.webp" width="260" alt="994,098 dominoes"></a><br><b>994,098 dominoes</b><br><a href="docs/benchmarks.md#million-dominoes">Branching chains</a></td><td align="center" valign="top" width="33%"><a href="examples/avalanche"><img src="docs/images/gallery/avalanche.webp" width="260" alt="100,000 rocks"></a><br><b>100,000 rocks</b><br><a href="docs/benchmarks.md#avalanche">Check terrain contact</a></td><td align="center" valign="top" width="33%"><a href="examples/implosion"><img src="docs/images/gallery/implosion.webp" width="260" alt="A 20-storey implosion"></a><br><b>A 20-storey implosion</b><br>7,448 pieces with dust and debris (experimental)</td></tr>
<tr><td align="center" valign="top" width="33%"><a href="examples/supermarket"><img src="docs/images/gallery/supermarket.webp" width="260" alt="2,376 products"></a><br><b>2,376 products</b><br><a href="docs/benchmarks.md#supermarket">Check shelf stability</a></td><td align="center" valign="top" width="33%"><a href="examples/galton"><img src="docs/images/gallery/galton.webp" width="260" alt="20,032 steel balls"></a><br><b>20,032 steel balls</b><br><a href="docs/benchmarks.md#galton-board">Galton board</a> through 748 pins</td><td align="center" valign="top" width="33%"><a href="examples/bowling"><img src="docs/images/gallery/bowling.webp" width="260" alt="5,151 pins"></a><br><b>5,151 pins</b><br><a href="docs/benchmarks.md#bowling">Pin collisions</a></td></tr>
<tr><td align="center" valign="top" width="33%"><a href="examples/earthquake"><img src="docs/images/gallery/earthquake.webp" width="260" alt="An earthquake"></a><br><b>An earthquake</b><br><a href="docs/benchmarks.md#earthquake">Watch the pier</a> before the quake</td><td align="center" valign="top" width="33%"><a href="examples/rube-goldberg"><img src="docs/images/gallery/rube-goldberg.webp" width="260" alt="A Rube Goldberg machine"></a><br><b>A Rube Goldberg machine</b><br>Gears, chains, ramps and dominoes</td><td align="center" valign="top" width="33%"><a href="examples/dominoes"><img src="docs/images/gallery/dominoes.webp" width="260" alt="145,408 dominoes"></a><br><b>145,408 dominoes</b><br><a href="docs/benchmarks.md#domino-field">Watch the wave</a></td></tr>
</table>

[All 13 examples and rendering instructions](examples/) · [Jenga](examples/jenga/) ·
[Dominoes logo](examples/dominoes-logo/) · [Agent demo](examples/agent-demo/)

## Paste this into your agent

> Make **[describe the shot and output]**. Write a script and verify a short bake first.
> Choose the workflow by output. For a local wheel, install it with dependencies in a fresh
> venv and use its Python and `physika` command throughout, in place of `uvx physika`.
>
> **Python exports** — Install `physika` (`physika[usd]` for USD). No Blender setup needed.
> Use `import physika as pk`, `scene = pk.Scene()`, `pk.help("export")` and
> `pk.help(module)` for standalone settings. Use metres, Z up and fresh paths.
> Run `take = scene.bake("shot.vsim", frames=48)`. Inspect `take.inspect()`.
> For campfire smoke use `scene.fire(wick, material="campfire", voxel=.05)` on a small exposed
> rigid origin and `take.export_vdb("volumes")`. For water use `scene.liquid(pool, voxel=.1)`
> on a stationary box, add a floor and walls, drop an active box with `scene.float_box(crate, density=500)` and
> call `take.export("shot.abc")` or `take.export("shot.usdc")`. For cloth use a separate scene,
> `scene.cloth(mesh, pins=[0, 1], wind=(5, 0, 0))` and `take.export("flag.vat")` for Godot
> shader playback. Direct GLB animation is rigid only. For a short single-file cloth GLB,
> sample the baked vertices into Blender shape keys, key their weights and export glTF morphs.
>
> **Blender projects** — Run `uvx physika install-blender` then `uvx physika doctor --json`.
> Use the reported executable as BLENDER with the same profile. Avoid factory resets.
> If Blender crashes at startup, check GPU access in the job environment before debugging the shot.
> Run `"$BLENDER" -b --disable-autoexec input.blend --python-exit-code 1 -P script.py`
> on a working copy. Omit input.blend for a new scene. Import `bpy` and `physika as v`.
> Save before baking. For existing Mantaflow gas **or liquid**, activate the domain and call
> `bpy.ops.physika.bake_gas()`. For a Cloth modifier use `v.bake_cloth(obj)`,
> for Soft Body `bpy.ops.physika.bake_soft()`.
> Check FINISHED and translation blockers. Use `v.help("mantaflow")` for domains.
>
> **Soft things in Blender** — Keep the scene's own modifiers. Soft Body meshes with an inside bake as solids, sheets and wires as springs.
> For hair and fur call `v.bake_hair(obj)`. For an emitter select its particle system and call
> `bpy.ops.physika.particles(device="CPU")`, once. For tears mark edges sharp and set `obj.physika_cloth.tear` in N/m.
> Things that hang, stick or snap are for plain Python: `scene.constraint(...)`. Read
> https://github.com/voyager-so/physika/blob/main/docs/deformable-agent-guide.md for the entry points and
> what to check in each result. Bake a short range through the first contact before the full shot.
>
> **New Blender destruction** — Match scene and rigid cache end frames. Leave the wall without
> a rigid body for material density. Use `v.fracture(wall, material="concrete", count=200)`,
> `v.debris(wall)` and `v.smoke(wall)`. Drive a rigid striker through it. Check `v.help("force")`
> for loads. Save, call `v.bake()`, verify breaks and gas, save again and inspect
> `v.preview([1, 24, 48], "stills")` for a 48-frame shot. Call `v.clear()` before rebaking.
> Read errors and their `fix`, check `gas_skipped` on combined bakes, and verify
> motion and output files before delivering the shot with its external caches.

Blender workflows need Blender 4.5+. Gas and liquids require Metal or Vulkan.
<!-- supported -->
Cloth, soft bodies and hair need an NVIDIA GTX 16, RTX 20 or later with driver 520 or later, or a Mac with an Apple chip. [What is tried](docs/cloth.md#which-computer-it-needs)
<!-- /supported -->
[Agent manual](skills/physika/SKILL.md) · [Command line](python/README.md) · [Install by hand](#install)

## Why Physika

- **[Smoke and fire](docs/smoke-fire.md).** Attach fuel to a moving object, time a burst
  or emit dust when a wall breaks. For an existing gas or liquid domain choose
  [Bake with Physika](docs/bake-with-physika.md) in Fluid settings and review the translation report.
  Without a usable GPU, combined bakes skip gas and continue rigid motion, fracture and debris.

- **[Water in plain Python](docs/standalone.md#bake-liquid).** Drop a box into water and let pressure push it back.
  Export changing meshes, spray, foam and bubbles to Alembic or USD.
- **Real destruction.** [Fracture](blender/README.md#fracture) concrete, stone, wood or glass into
  bonded pieces with detailed cut surfaces. Structures crack under their own weight, on their bearings or on impact.
  Breaks and impacts throw [chips](blender/README.md#chip-playback) and
  [dust](blender/README.md#volume-playback) that settle against the solids.
- **Rendering on another machine.** Blender stores rigid motion in the .blend. Geometry Nodes
  instances read chip motion from mesh caches and dust uses a Volume sequence.
  Baked cloth, soft bodies and hair are in Blender's own caches.
  Send the .blend, `blendcache_*`, debris and dust folders and imported `physika_gas_*`
  folders together to the render farm. [Make imported Volume paths relative](docs/bake-with-physika.md)
  before moving the project. **Liquid takes require Physika on each render machine.**
  [Copy the entire water folder](docs/bake-with-physika.md#moving-a-liquid-bake) with the project.
- **Control motion.** [Drive a body](docs/standalone.md#apply-forces) with forces and torque
  calculated every substep. Weld pieces into rigid compounds and read [impact events](engine/README.md#impact-events)
  to time sound or animation.
- **Cloth that doesn't go through itself.** Contact is checked all along the way of every step, not only at its end. What starts partly
  inside something is moved apart before the first frame where that takes a short way.
- **Soft bodies with an inside.** [What has an inside is solid](docs/soft-body.md) all the way through and keeps its volume,
  also when its mesh has holes.
- **Game engines.** [Play a GLB in Godot](docs/game-engines.md) or animate a single mesh
  with textures. Unity and Unreal shader examples are untested.
- **Built for agents.** Use `pk.help("bake")` in Python or `v.help("mantaflow")` in Blender.
  Read the suggested fix in CLI error reports with `--json`.
- **Free and open source.** [MIT or Apache-2.0 for the engine, GPL for the Blender add-on](#licence).
  Built on Jolt, the physics engine behind Horizon Forbidden West.

## The API

Start in a saved Blender scene with a mesh called Wall, a camera and a cache range covering frames 1–48.

```python
import bpy, physika as v
wall = bpy.data.objects["Wall"]

v.fracture(wall, material="concrete", count=200, seed=1)  # bonded pieces on Blender's rigid body settings
v.debris(wall)                                            # chips from the wall's breaks and impacts
v.smoke(wall)                                            # concrete dust from the same breaks
# For mixed rubble, use v.smoke(wall, material="debris_dust", voxel=.1)
bpy.ops.wm.save_mainfile()
report = v.bake()                                         # rigid motion, chips and dust together
bpy.ops.wm.save_mainfile()
v.preview([1, 24, 48], "stills")                          # PNGs to look at
v.help("smoke")                                           # parameters, units, ranges, presets, one example
```

By default, `v.fracture()` creates bonded rigid bodies immediately. In [impact mode](blender/README.md#breaking-on-impact),
the mesh stays intact until a strong enough collision during the bake. If the source already has an active
rigid body, the pieces share its total mass, even Blender’s default 1 kg. Otherwise the
material density sets their masses. Debris and smoke are recorded until `v.bake()`. Read the records with
`v.intent()`, delete one with `v.remove("smoke", "Wall")` and free a bake with `v.clear()`.
Mistakes come back as data:

```json
{"ok": false, "code": "smoke.unknown_key", "module": "smoke", "path": "voxle",
 "message": "Unknown smoke key 'voxle'. Did you mean 'voxel'?",
 "fix": "Valid keys are swirl_size, disturbance, sharpening, vorticity, amount, voxel, turbulence"}
```

The same works from a terminal: `uvx physika bake scene.blend --json` and
`uvx physika preview scene.baked.blend --frames 1,24,48 -o stills --json`.
[Agent manual](skills/physika/SKILL.md) · [Parameters and presets](blender/README.md#agent-api)

## Benchmarks

The cloth and soft body comparisons used Physika 0.4.

**Cloth** against Blender 5.2.1, in 61 scenes that were made to be hard. *Clean* means that the cloth never goes through itself and at most a little into a body.

* The same file, one press of each program's button, with the scene's own settings: ours is clean in 58, Blender in 17.
* Tuned scene by scene Blender gets better. With the best of up to 8 usual settings it is clean in 30, with other weights, distances and quality up to 80 in 42.
  The 12 that needed such care took about 22 tries in the middle one. In the other 19 we found no clean setting, which says how far we looked, not what Blender can do.
* In three ours isn't clean: a skirt when its wearer sits down, trousers in a deep squat, and a stray point in the mesh.
* **Time:** in our tests on an NVIDIA L4, Physika finished sooner than Blender's quickest clean setting in 34 of 40 cloth scenes: typically 1.6 times as fast, and 4 times with more than 5,000 points.
  Blender ran on 8 threads of an AMD EPYC 7R13; a faster processor makes the lead smaller. Small cloth is about level, and some is faster in Blender. [All times](docs/benchmarks.md#how-long-it-takes)
* **[On a Mac](docs/benchmarks.md#on-a-mac) small cloth takes longer than Blender's.**

[All scenes, and what we counted](docs/benchmarks.md#cloth-against-blender)

**Soft bodies** against Blender 5.2.1, 59 scenes, by how they hold and look, not by time. With the same file and one press each ours is better in 41 and alike in 18.
With other settings, found scene by scene, Blender gets as good a result in most: then ours is better in 4, 50 are alike, and Blender's is better in 5.
[How we judged, and those settings](docs/benchmarks.md#soft-bodies-against-blender).

**Particles** against Blender 5.2.1 for the same scene, at default settings. Above 1× Physika is faster.
Each figure is the median scene on the second and later bakes.

| | Particles | Boids |
| --- | ---: | ---: |
| Mac, M2 Pro | 2.65× | 1.91× |
| Linux, NVIDIA L4 | 2.57× | 1.55× |
| Windows, no GPU | 1.81× | 1.25× |

These are mostly small scenes. Very small ones and the first bake of a session can take longer than Blender.

The [rigid body timings](docs/benchmarks.md#default-scenes) come from 0.3.0.
The [eight water scenes](docs/benchmarks.md#liquid-against-mantaflow) compare
Physika on an NVIDIA L4 and six AMD EPYC 7R13 threads with Blender 5.2.1
on four AMD EPYC 9R14 threads (eight for the glass). Some scenes took
longer to bake in Physika.

## Install

Blender 4.5+ on Apple Silicon (macOS 13+), Linux x64 (glibc 2.28+) or Windows x64. Look at [which computer cloth needs](docs/cloth.md#which-computer-it-needs) first.

**From PyPI.** `uvx` comes with [uv](https://docs.astral.sh/uv/getting-started/installation/). Without it, take the ZIP, as
below. Install into your Blender profile and check it. The last command expects
a saved `scene.blend` with an active, dynamic rigid body. For a Cloth modifier on
a mesh named Curtain, use `uvx physika bake scene.blend --cloth Curtain --json`.

```sh
uvx physika install-blender
uvx physika doctor --json
uvx physika bake scene.blend --json
```

**To update,** run `uvx physika@latest install-blender` and restart Blender. `physika bake` uses the add-on that is in Blender,
so without that it goes on with the old one. With several Blenders say which: `--blender PATH`.

The bake writes `scene.baked.blend`, refusing existing files unless you pass `--overwrite`. Use `-o result.blend` for
another destination or `--in-place` to replace the input. [Command line](python/README.md)

**In Blender.** Download your platform's extension ZIP and `dominoes.blend` from the
latest GitHub release. In Preferences → Add-ons → menu → **Install from Disk**, select the ZIP and
enable Physika. Open the scene, choose Scene Properties → Physika → **Bake**, then save. For a new scene, start with
[water](docs/water.md) or [cloth](docs/cloth.md#the-first-bake).

[Build from source](blender/README.md#build-from-source)

## Limits

- Rigid bodies and destruction run on the CPU. Bake prescribed Blender colliders separately. Standalone [attachments](docs/constraints.md) can transmit forces back to rigid bodies.
- Moving meshes collide as convex pieces, so gaps under about 1% of an object's size can close.
- Detailed cut surfaces affect rendering. Collision hulls stay simple. Chips bounce off solids and do not push them.
- Gas uses sparse grids. If a plume exceeds available tiles, increase voxel width.
- Loads on standalone cloth welds and stitches can spike and break them early when fast motion raises the step count. [Leave a wide margin](docs/constraints.md#cloth-loads) and check the fastest motion.
- A particle can still slip through a surface on a rare grazing hit, more often hundreds of metres from the origin.
- [Water](docs/limits.md#water) needs Metal or Vulkan. Keep Physika enabled for playback and rendering.
- Smoke, fire, hair and fur are previews.
- Cloth, soft bodies and hair have [limits of their own](docs/limits.md): the graphics card, coarse meshes, a few settings that are refused.
- Keep external caches beside the .blend and use **Clear** before editing a baked scene.

[Coverage and differences from Blender](blender/README.md#coverage)

## Roadmap

Future work includes sand, snow and mud.

## Licence

Engine and Python package under [MIT](engine/LICENSE-MIT) or [Apache-2.0](engine/LICENSE-APACHE), your choice.
Blender add-on under [GPL-3.0-or-later](blender/physika/LICENSE). Example scripts under MIT.
[Licence summary](LICENSE) · [Third-party notices](engine/NOTICE)
