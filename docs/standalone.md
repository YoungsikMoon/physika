# Simulate in Python without Blender

Install with `python -m pip install "physika[usd]"` in a Python 3.10+ environment.
The first example and all three scripts below export USD. For simulation and
Alembic alone, install `physika` and skip the USD exports.
For a local wheel use `python -m pip install "./path/to/wheel.whl[usd]"`. Keep its dependencies installed.
Use `pk.help("rigid")`, `pk.help("bake")` and `pk.help("export")` in that
interpreter. The CLI's cloth and liquid help describes Blender inputs. The base install brings NumPy and
the engine. The USD extra adds OpenUSD's Python bindings. From this checkout,
build and install with `python -m pip install "./python[usd]"` using the
[build prerequisites](../blender/README.md). With an installed platform wheel
you don't need Blender, a display, or a compiler to simulate or write Alembic or USD.

```python
import physika as pk

scene = pk.Scene(fps=24)
scene.box("Floor", (16, 16, .5), static=True, position=(0, 0, -.25))
scene.sphere("Weight", .625, mass=1200, position=(.25, .125, 5))
wall = scene.box("Wall", (4, .375, 2), position=(0, 0, 1), mass=3000)
scene.fracture(wall, material="concrete", count=24, seed=7)
scene.debris(wall, amount=.3)
take = scene.bake("wall.vsim", frames=72, checkpoint_every=12)
print(take.inspect()["report"]["broken"])
take.export("wall.abc")
take.export("wall.usdc")
```

The [dominoes](../examples/standalone/dominoes.py), [breaking wall](../examples/standalone/wall.py)
and [avalanche](../examples/standalone/avalanche.py) scripts each write a take
and a stage in the current directory. Run each script in a directory with fresh
output names. If you already baked the wall without the USD extra, install it
and run `import physika as pk` followed by
`pk.Take("wall.vsim").export("wall.usdc")` to reuse the take.
Open a stage with `usdview wall.usdc` or Blender's USD importer.

## Build the scene

Each `Scene` owns its bodies and declarations. Use metres, kilograms and seconds,
with Z up. Defaults are 24 fps, gravity (0, 0, −9.81), 10 substeps and 10 solver
iterations. Pass `fps`, `gravity`, `substeps` and `iterations` to the constructor.
Use a positive frame rate, three finite gravity components and integer substep and
iteration counts from 1 to 32767. Invalid settings raise `pk.Error` at construction.
Use unique names. Initial IDs and solver order follow the Blender adapter's name order.

- `scene.box(name, size)` takes full XYZ dimensions. `scene.sphere(name, radius)` uses
  a round collider and a triangulated render mesh.
- `scene.mesh(name, vertices, triangles)` takes local XYZ points and zero-based index
  triples. Use outward winding. The default collider is the convex hull.
  Set `convex=False, static=True` for triangle terrain.
- All three take `position`, unit quaternion `orient=(x,y,z,w)`, `mass` (default 1 kg),
  `velocity`, `angular_velocity` (rad/s), collision `margin` and `material`. Use
  `static=True` for a fixed collider. Contact properties come from
  `pk.Material(friction=.5, restitution=0, linear_damping=.04, angular_damping=.1)`.
- `scene.joint("Door hinge", frame, door, kind="HINGE", position=(0,0,1))`
  places a world-space anchor. The default position is the midpoint. The anchor
  also takes `orient`. Choose FIXED (default), POINT, HINGE, SLIDER or PISTON.
  Use `break_force` in newtons and `break_torque` in N·m independently.
  Setting any torque limit selects independent force and torque limits
  across the table. Unspecified torque limits then mean infinity. Eligible
  fixed links with matching anchors and collisions disabled weld their bodies
  into one rigid compound until failure.
  Connected bodies ignore
  each other unless `disable_collisions=False`.

## Declare effects

Call `scene.fracture` on a closed, dynamic solid before adding joints.
Precut replaces it with bonded pieces and divides its mass by volume. Keep the
original handle to target all its pieces. Stone uses the concrete chip profile.
Precut uses the same detailed render meshes as Blender. Set `detail` from 0 (flat)
to 6, or omit it for automatic subdivision. Each extra level roughly quadruples
cut triangles. Set `relief` from 0 to 2 to scale displacement. Both settings leave
the collision hulls unchanged. Exports include the complete glass interfaces.
Blender hides joined glass faces at render time until the shards separate.

For impact fracture use
`scene.fracture(wall, mode="impact", min_size=.15)` and omit count. The wall must
start at rest and have no joints. Give the striker velocity instead.

`scene.debris(wall)` and `scene.smoke(wall, voxel=.1)` target a fractured source or
bodies with breakable fixed joints. A list targets several bodies. Repeating the
same kind and name replaces that record. Inspect the resolved declarations with
`scene.intent()` and delete one with `scene.remove("smoke", "Wall")`. Fracture
changes the bodies themselves. Rebuild the scene to undo it.

Use `pk.help("fracture")`, `pk.help("debris")` and `pk.help("smoke")` for the shared
schema. Catch `pk.Error` and inspect `exc.report` for the code, message and fix.
`scene.smoke(wall)` defaults to `concrete_dust`. The other presets are `wood_dust`,
`glass_dust`, `debris_dust`, `demolition_dust` and `steam`.

Use `scene.fire(wick, material="campfire", voxel=.05)` on a rigid body to emit
fuel from its origin. It needs no fracture or joint. See `pk.help("fire")`
for presets and controls.

For a campfire, the fuel already produces smoke density. The separate
`scene.smoke()` effect needs breakable sources. Run this in a fresh directory.

```python
import physika as pk

scene = pk.Scene()
wick = scene.box("Wick", (.04, .04, .02), static=True)
scene.fire(wick, material="campfire", voxel=.05)
take = scene.bake("fire.vsim", frames=8)
report = take.inspect()["report"]
if report.get("gas_skipped"):
    raise RuntimeError(report["warnings"])
take.export_vdb("volumes")
```

Check a frame after the first in `volumes/fire.0/`. The initial grid can
be empty. To export an existing standalone take use
`physika export-vdb fire.vsim -o another-folder --json`.

Without a usable Metal or Vulkan GPU, the bake warns,
skips gas and leaves empty grids. Rigid bodies, fracture and debris still run. Re-export old density-only inputs before baking and start a
new take when changing device or engine version. Each grid also publishes `vel`
as three float32 components per cell in m/s.

Smoke produces sparse density tiles in the take. Read `take.field(k, "dust.0", "keys")`
as little-endian int32 XYZ origins and `take.field(k, "dust.0", "density")` as
float32 tiles of shape (8, 8, 8) in ZYX order. The geometry exporters omit volumes.

## Bake liquid

Use a stationary, axis-aligned box for the initial volume. Other scene
bodies participate in the rigid solve. Static bodies act as obstacles.
Active bodies displace liquid and receive pressure and viscous shear. `float_box`
sets mass from density in kg/m³ and the box volume. The source box defines
the fill. The example lets it spread on the floor. Add static side walls
for a tank. The last line needs the USD extra.

```python
import physika as pk

scene = pk.Scene(substeps=2)
pool = scene.box("Pool", (.5, .5, .5), position=(0, 0, .5))
scene.liquid(pool, material="water", voxel=.125)
scene.box("Floor", (2, 2, 2), position=(0, 0, -1), static=True)
boat = scene.box("Boat", (.25, .25, .25), position=(0, 0, .75))
scene.float_box(boat, density=500)
take = scene.bake("water.vsim", frames=24)
take.export("water.abc")
take.export("water.usdc")  # optional
```

Inspect `pk.help("liquid")` for materials and ranges. Set `voxel` in
metres. For a continuous inlet use `inflow=1, velocity=(0, 0, -2)` or any
nonzero velocity in world m/s. The first inlet frame is empty. Baking
requires Metal or Vulkan. Read marker positions and velocities with
`take.array(k, "liquid.0", "P", width=3)` and the corresponding `"v"`
column. Tables follow liquid declaration order. `take.surfaces(k)` yields
names, world vertices and triangle indices. Topology can change every
frame, so use USD or Alembic. The installed-host test compares the first
four frames of this floating box scene with Blender on the same device
to an absolute tolerance of 1e-6 m per surface coordinate.

For interacting flows, pass a box as the open domain and put each flow
in a separate box. The solver clips sources to the domain, replenishes
inflows and removes markers that enter outflows or leave the domain.
Add static bodies for solid walls. Domain inflows start with their clipped
volume. Omit the velocity to replenish vacancies. Supplying a velocity
sets the requested mass rate in kg/s to density times the sum of exposed inlet face
areas times their respective inward normal speeds. A supplied zero vector
adds no more water. Shared faces inside the inlet contribute no flux.
If two exposed openings overlap on the pressure grid, each supplies its
own flow. Water can still leave through the uncovered part of the face.
Water already at the inlet is displaced by the incoming flow. The bake
reports the volume held back by a solid or a full closed tank in litres.
With only a few cells across the stream, local marker density and the
drawn height at the inlet itself can vary with grid alignment. Measure
delivered volume from the change in admitted mass since the initial fill.
Open domains share a world-aligned pressure grid with the Blender importer.
An offset open-domain geometry test compares three frames at 1e-6 m
absolute tolerance per coordinate. When matching imported inflows, use
the effective velocity from the importer’s translation report.

```python
import physika as pk

scene = pk.Scene(substeps=2)
domain = scene.box("Tank", (2, 2, 2), position=(0, 0, 1))
water = scene.box("Water", (.5, .5, .5), position=(0, 0, .5))
tap = scene.box("Tap", (.25, .25, .25), position=(0, 0, 1.5))
drain = scene.box("Drain", (.75, .75, .25), position=(0, 0, .375))
scene.liquid(domain, voxel=.125, flows=[
    dict(source=water, behavior="geometry"),
    dict(source=tap, behavior="inflow", velocity=(0, 0, -2)),
    dict(source=drain, behavior="outflow"),
])
take = scene.bake("tank.vsim", frames=24)
```

For takes with the solver’s `liquid.phase` column, `take.liquid_points(k)`
yields the source name, phase (`spray`, `foam`, `bubbles`), positions,
velocities, radii in metres, 64-bit IDs and counts. USD and Alembic
store these layers as animated points with diameters. Spray has a
per-point integer `count` (USD `primvars:count`, Alembic `count`).

Each drop above 0.1 mm radius has its own point with a count of one.
The remaining drops of each parcel share a point at the parcel centre
with its velocity and the number of fine drops. Its radius is the
cube root of the sum of their cubed radii. Use the radius once per
point when measuring volume. Each fine group has a distinct ID.
Read `liquid.id` from the take for carrier IDs.

The point formats use free recoil and project centres clear of solids.
Blender also limits the spread and shutter motion against moving walls.
Only bulk markers contribute to the surface. Takes without phase data yield no particle layers.

## Bake cloth

For existing Blender setups, see [supported modifiers and fixes](drop-in.md).

If any part of the scene needs the earlier solver, it runs the whole
bake. A failed bake never switches solvers.

| What the scene needs | Solver |
| --- | --- |
| Sheets, solid skins, hair and elastic spring cages with finite `seam_stiffness` | Same library as the [Blender add-on](cloth.md) |
| Moving colliders, pin paths, sewing, pressure chambers, animated rest shapes and finite links between surfaces or to prescribed targets | Same library |
| Free rigid bodies that can push back, or rigid joints | Earlier solver |
| Permanent folds, plastic cages or tears that grow without marked edges | Earlier solver |
| Hard links (`scene.constraint` without `stiffness`), default tear welds, or links between a free guide point and another free point | Earlier solver |

The library runs on the processor and on [supported GPUs](cloth.md#which-computer-it-needs).
If the graphics driver reports that the card is unusable, Physika prints
the reason and bakes on the CPU. Each take stores local float32 positions
relative to a shared origin. If that would erase an edge at the start or
between two hard pin targets, move distant objects closer or bake them separately.
Small standalone takes on the earlier solver, including cloth with hard tear
welds, can also run on the processor. The earlier solver requires a usable
Metal or Vulkan GPU for larger meshes and some features, including analytic
fields and its prescribed rigid colliders. For earlier-solver bakes, drive
motion with attachments and omit `scene.collider` and `checkpoint_every`.
The earlier solver cannot apply solid `self_friction` and rejects a nonzero
value. A link disabled for its entire lifetime does not affect solver selection.

Give each sheet its own triangle mesh. Pin vertices by
zero-based index and specify world wind in metres per second, as a three-vector
or as `wind_x`, `wind_y` and `wind_z`. `pk.help("cloth")` lists the six materials.
Choose cotton (default), denim, jersey, silk, leather or rubber. The name
`rubber_sheet` also selects rubber. Keep Blender's Vertex Mass at the preset
when changing resolution. For cotton, 0.3 together with the other preset
controls selects a fabric weighing 0.081 kg/m². For the former `sail`
preset, supply the material's SI properties or choose a listed fabric.
To supply SI values, copy the complete
`pk.help("cloth")["presets"]["cotton"]["profile"]` dictionary, edit it and
pass it as `material`. The [material table](../cloth/python/physika_fabrics.py)
identifies which leather and rubber values are estimates.

```python
import physika as pk

scene = pk.Scene(fps=24)
sheet = scene.mesh("Banner", [(0, 0, 1), (.2, 0, 1), (0, .2, 1), (.2, .2, 1)],
                   [(0, 1, 2), (1, 3, 2)])
scene.cloth(sheet, material="cotton", pins=[0, 1], wind=(1, 2, 3))
scene.bake("banner.vsim", frames=5, checkpoint_every=2)
take = pk.Take("banner.vsim")
for name, xyz, triangles in take.surfaces(4):
    print(name, xyz[2])
take.export("banner.abc")
take.export("banner.usdc")
take.export("banner.vat")
```

Bake sheets together. Include dynamic rigid bodies and permanent joints
through [attachments](constraints.md#pulling-a-rigid-body). Bake other
effects separately. Wind also accepts frame keys or a function of seconds.
Each interval uses the wind at its ending frame. Frame 1 is the initial
pose, so use frame 2 for a one-step gust. Add static boxes, spheres or
triangle meshes as colliders. Cloth uses
scene gravity. Pins stay at their initial world coordinates by default.
Save checkpoints with `checkpoint_every=2` and continue with
`pk.resume(take.path, "continued-banner.vsim", tick=2)`. The take includes
sampled motion and native state. Resume with the same library. If the
original card is unavailable, cloth and solids continue on the processor.
The new take records the device used to continue. Folds can diverge after
the switch. If the hair itself ran on the card, its checkpoint uses a
different layout. Restore that card or bake the groom again.
Read world positions with `take.array(k, "cloth", "P", width=3)` and
velocities with `take.array(k, "cloth", "v", width=3)`, in declaration
order. `take.cloth_faces()` indexes that combined array. Raw `P` bytes from
`take.column` are relative to `take.manifest.get("cloth_origin", (0, 0, 0))`.
Use `take.cloth_surface(k)` to retain precision far from the origin. Alembic and USD keep
the sheets separate. VAT packs them into one fixed-topology mesh with animated
positions and normals. All three read the take directly. For a single GLB
see [cloth morph targets](game-engines.md#short-cloth-clips-in-one-glb).

For moving anchors, pass `pin_targets[frame][pin][xyz]` in world metres.
Include the initial sample and keep the order of `pins`. A positive
`pin_springs` value in N/m makes an anchor elastic. Zero fixes it exactly.
Supply one value or one per pin. To animate a static obstacle, call
`scene.collider(obstacle, positions)` with a dictionary keyed by frame or
a function of seconds. Give one world XYZ per vertex, starting at its initial
pose. The obstacle follows that path even when hit. Finite links to the
obstacle follow its motion too. Set `anchor` to the local coordinates of
a unique vertex to follow it through deformation. Other offsets require
rigid motion at each sampled frame. For an independent path use `target`.

Keep free cloth outside fully pinned closed shells at the start. An initial
containment error reports `cloth.overlap`. When the sweep detects a crossing
between prescribed surfaces, `cloth.pin_conflict` reports the frame.
Move the paths apart or release the conflicting pins.

Use `scene.volumetric(mesh, young=30000, poisson=.45, density=1000)` with a
closed, outward-facing triangle skin. The library fills the interior. Vertices
inside the skin follow the material, can be pinned and keep their original
indices in the take. They add no mass. Optional tetrahedra must use every
vertex and have the same outward boundary as the skin.
Use a positive Poisson ratio below .5. Young's modulus is in Pa, density in
kg/m³ and solid damping in seconds. Set `friction` against colliders and
`self_friction` on the skin. Sheets and solids can share one bake.

Use `scene.hair("Guide", [points], root_pins=1)` for a guide in world metres.
Each call can use its own fibre material and root mode. In the shared
library the guides interact in one groom, even across materials. Grooms
with up to 384 points run on the processor. Larger grooms use a supported
GPU when available. The library uses the largest requested `steps` per
frame and at least 384 steps per second. At 24 fps, `steps=1` therefore
gives 16 steps per frame. Choose 0 for free roots,
1 for a pinned point or 2 to fix the first segment. Use a radius greater
than 0.5 micrometres and less than 5 cm. Guides can share a
take and checkpoints with cloth and solids. The groom sees the moving
surfaces as colliders between output frames. It exerts no force on them.

Hair `drag` defaults to zero. In the shared library, like
[Air Damping in the add-on](hair.md), it resists motion along the strand
as well as across it. The force per metre is linear in air-relative velocity. For radius `r` in metres, its
coefficient is `1.2 * r * drag` N·s/m², calibrated at 1 m/s. To match the
add-on at the same radius and density, use
`drag = coefficient * air_damping / (1.2 * r)`. The add-on uses
`1.5e-4` in dense grooms and approaches `7.317e-5` for isolated fibres.
Bakes on the earlier solver still
use quadratic crossflow drag, so the same value can give a different fall speed.

Use `scene.rest_shape(sheet, positions)` to drive the natural stretch and
curvature with one world-space XYZ per vertex. Supply frame keys or a
function of seconds. Include any shrink in those positions. Changing
rest geometry changes the natural lengths and bend while keeping
the original material area, mass and spring calibration. Coarse cloth can buckle or respond slowly to a bend.

Use `scene.constraint` with finite `stiffness` to connect sheets, solids
and world targets, including moving targets, scheduled releases and breaks by force or strain.
Those links also work alongside guides. A guide can have a finite link
to a world target, a static anchor, or a pinned point on another object.
A pin path drives the other end. These links support keyed strength,
scheduled release and force or strain breaks.

- `shrink` reduces rest lengths by a fraction. `stretch_scale` and `bend_scale`
  multiply stiffness. Each accepts a scalar or one value per vertex.
- `seams=[(i, j), ...]` joins pairs with zero-rest-length constraints.
  `pressure` applies constant normal pressure in Pa. Check face winding.
  For each closed shell, `scene.rest_volume(sheet, {1: .04, 40: .08}, pressure_scale=900)`
  adds 900 Pa times the target volume divided by the current volume, less
  900 Pa. Use cubic metres and orient every face consistently.
- Set `thickness` and `self_distance` in metres. A sheet contributes half
  its thickness to the gap against another sheet or body. `self_distance`
  applies only within that sheet. Zero disables self-contact. Use `friction` for grip against bodies and `self_friction`
  for the fabric itself. Use `air_drag` in 1/s. The library uses two-sided
  contact and relative wind velocity. Omit `backface_cull`, `entrainment`
  and the old sheet `damping` parameter.
- `fields=[dict(kind="FORCE", origin=(0, 0, 0), strength=1)]` adds a field
  to the whole batch. Declare each field once. Other kinds are VORTEX, MAGNET,
  HARMONIC, DRAG and TURBULENCE. Use POINT, LINE or PLANE for `shape`, a
  nonzero direction for `axis` and SPHERE, TUBE or CONE for `falloff`.
  Use surface fields on sheets alone. Turbulence and noise use a deterministic
  standalone pattern. Field values act per square metre of current surface. A
  uniform Force with weight 1, zero noise and zero falloff applies `strength / fps`
  N/m². Each triangle shares this load equally among its three vertices.
  To keep the same Force load when changing `fps`, multiply `strength`
  by the new frame rate divided by the old one (triple it for 240 to 720 fps).

Use identical triangle order, frame rate and world positions
when comparing hosts.

## Apply forces

Use `scene.force` for loads that depend on simulation state. In Blender the
same declaration is available as `v.force` after `import physika as v`.
For example, pull one box toward another and damp its motion.

```python
import physika as pk

scene = pk.Scene(gravity=(0, 0, 0))
box = scene.box("box")
anchor = scene.box("anchor", position=(4, 0, 0), static=True)
scene.force(box, "inputs.k * (bodies.end.position - p.position) - p.velocity",
            bodies={"end": anchor}, inputs={"k": 5}, name="pull")
scene.force(box, "float3(0)", torque="float3(0, 0, 0.25)", name="spin")
take = scene.bake("pull.vsim", frames=48)
```

Each name identifies one declaration. Reuse a name to replace it, or call
`scene.remove("force", "spin")`. The default name is `force`. Targets can
also be a list. Force acts at COM in world newtons. Torque is a world
couple in N·m and defaults to zero. Expressions sample the same read-only
state at each substep. See `pk.help("force")` and the
[expression reference](../engine/README.md#declared-forces).

## Read and resume

```python
import physika as pk

take = pk.Take("wall.vsim")
print(take.poses(17))  # piece ID to (position, XYZW rotation)
continued = pk.resume(take.path, "continued.vsim", tick=24, threads=4)
continued.export("continued.usda")
```

Tick 0 is the initial pose, exported at frame 1. `frames` includes that pose.
`take.ticks()` iterates published ticks. `take.index(k)` returns the table index and
`take.column(k, "pieces", "v")` returns raw bytes. `take.frames()` yields tick,
new meshes, visible poses and chips keyed by persistent ID. A chip retains its
last pose after it settles.

Keep the whole take directory. Choose a saved tick from `checkpoints/` and a new
output directory. Resume copies the published prefix and continues through the
original end frame. Use only trusted checkpoints on the same machine with the
same engine build. The original script and Blender are unnecessary.

## Interchange

USD files (`.usd`, `.usda`, `.usdc`) contain local meshes with time-sampled
translation and orientation. Impact births and retirements animate visibility.
Chips use a point instancer with IDs, per-material prototypes, rotations and scales.
For liquid takes, choose `.usd` or `.usdc` for a single file. An ASCII stage
such as `tank.usda` references a binary layer beside it, `tank.usda.usdc`,
so the exporter can save each frame as it goes. Choose two unused names
and keep the files together when moving the scene.

The platform wheel includes an Ogawa writer. With just `pip install physika`, run
`take.export("wall.abc")`. No SDK or PATH changes are needed.
The helper converts Z up to Y up, writes animated mesh transforms and visibility,
and emits chips as points with IDs and widths. Use USD when chip orientation matters.

## How the imports coexist

The platform wheel keeps a single engine inside its bundled extension ZIP.
The Python host extracts that executable into a temporary directory for a job.
The Blender extension still installs its own tiny `physika` import shim. If the
platform wheel appears first on Blender's search path while the extension is
registered, it delegates to the same shim. This preserves the active Blender
scene and extension repository across reloads. In ordinary Python, importing
`physika` never loads `bpy`. Keep Blender's NumPy on its own Python path when
Python versions differ.

## Pre-warm GPU workers

After installing the wheel and GPU driver, run one tiny bake during image build
on the target GPU model, under the worker account. Run it at worker startup
if the image builder has no GPU. Keep the cache across jobs.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import physika as pk

with TemporaryDirectory() as scratch:
    scene = pk.Scene(fps=24, substeps=2)
    block = scene.box("Block", (1, 1, 1), position=(0, 0, 2))
    scene.fracture(block, count=8, seed=7)
    scene.smoke(block, voxel=.2)
    output = Path(scratch) / "warm.vsim"
    scene.bake(output, frames=2)
    if json.loads((output / "report.json").read_text()).get("gas_skipped"):
        raise RuntimeError("No usable GPU on this worker")
```

Vulkan uses `$XDG_CACHE_HOME/physika/vulkan` (default `$HOME/.cache/physika/vulkan`)
on Linux and `%LOCALAPPDATA%\physika\vulkan` on Windows. Preserve that directory
in the image or mount a persistent volume there. Device, driver, pipeline
cache UUID and kernel changes select new entries. Missing, damaged or
unwritable caches allow the bake to continue. Metal manages its own device
cache. The wheel includes compiled Metal libraries. Repeat the warm-up after
driver or engine upgrades. The bake warms the shared gas kernels. For imported
flows or cloth, use a small representative bake of that module instead.

Try [five runnable examples](constraints-in-five-examples.md). See [authored constraints](constraints.md) for animated attachments, breakable links and rest geometry.
