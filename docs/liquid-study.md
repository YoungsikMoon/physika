# Liquid study

For a new domain, see [Water in Blender](water.md).
For an existing Mantaflow setup, use [Bake with Physika](bake-with-physika.md#liquid).
The declaration below is for adding liquid to a rigid world.

In a metre-scale Blender scene, give the floor a passive rigid body.
Add a small cube above the water as an active rigid body. Leave **Dynamic**
on and **Animated** off. The rigid world needs at least one dynamic body.

Use a separate stationary box mesh named Water for the liquid. Leave it
out of the rigid world. A box emitter uses its world bounds at export.
Keep it unparented, unanimated and aligned with the axes. Save the scene
before running this script. Liquid requires a Metal or Vulkan GPU.

```python
import bpy
import physika as v

pool = bpy.data.objects["Water"]
v.liquid(pool, material="water", voxel=.09)
v.bake()
```

To fill a glass, replace the declaration with
`v.liquid(pool, voxel=.09, inflow=1, vz=-2.16)`. Use any nonzero
velocity in world m/s. Each exposed face with inward velocity supplies
its area times the inward normal speed in m³/s. The first inlet frame is
empty. A finite release starts with the box volume. Both modes carry the
full velocity vector.

The world uses its gravity, rigid trajectories and shape assets. Marker
positions, velocities and volume weights are published as `liquid.N`
tables and saved by the regular engine checkpoint mechanism. For a disk
take, use `physika_engine INPUT TAKE --checkpoint-every 8`, then
`physika_engine TAKE NEW_TAKE --resume 8` with the same engine and device.
After an interruption Blender keeps completed frames and the latest available
checkpoint beside the saved project. Run the same bake again to continue.
Changed solver inputs or fields sampled live from Blender require a fresh solve.
Blender discards the temporary solver take after success. It keeps the finished
meshes and whitewater in a `physika_water_*` folder. Save the blend and keep
Physika enabled during playback and rendering. Each frame has its own visibility
keys and uses the source material. Treat generated geometry as read-only.
Clear the bake before editing the source.

Water, honey and mud specify density in kg/m³ and kinematic viscosity in
m²/s. Mud has no yield stress. For floating debris, add an active rigid body with a BOX collision shape
and call `v.float_box(crate, density=550)` before `v.bake()`. This sets mass
from the box dimensions in metres and density in kg/m³. The world computes
motion from gravity, contacts, pressure and viscous shear. The helper
no longer keys a vertical track or takes a rest level, speed or record name.
All liquid records interact with the same rigid world.

Without an explicit voxel width, the longest source dimension is divided by
24 and the result limited to 1 cm through 1 m. Set `voxel` explicitly to
work at finer widths down to 0.1 mm. At that scale, small pressure impulses
can round to zero before they reach a rigid body. For example, 10 Pa on one
0.1 mm square face for 1 ms can lose its entire impulse. Check the motion
of light bodies at a coarser width before relying on a fine bake.

A chain of thousands of linked bodies can take a long time and several
gigabytes to solve in water, even when only one end is wet. Test a few
frames before committing to a long bake.

Use intervals up to 0.1 s. Before seeding, the engine checks the source
and tank dimensions against the available memory and the largest buffer
the GPU can bind. Inlets and spray can use spare capacity as the scene runs.
A smaller voxel can also require a shorter interval. At the default pitch
the host mesher samples three times per voxel axis. Large surfaces share
contour cells across regions of at most 32 million samples each. The mesher fits the density contour to the marker volume and checks signed
polygon volume. Isolated sub-sample drops use volume-equivalent octahedra.
Thin sheets can still disappear or merge between samples.

The separate `v.bake_liquid` study harness uses the same solver with explicit
translating box tracks for controlled measurements. Its frames lie in a collection
of their own, but they aren't safe there: every `v.bake()` deletes them, and so do Clear
and `v.clear()` if nothing that is selected has a bake. Keep a study in a scene or a file of its own.

## Whitewater

For delivery, keep the `physika_water_*` folders beside the saved blend.
They hold fine spray as numbered VDBs such as `mist_0000001.vdb` for playback frame
one. The matching NPZ files store scattering samples. The numbering includes
the cache offset. Only frames with mist need a mist file.
See [moving a liquid bake](bake-with-physika.md#moving-a-liquid-bake).

Check the dry side of thin walls in close renders. Playback clips foam
to analytic boxes and cylinders in their current poses. Mesh-only walls
can still let light scatter on the dry side.

Each baked frame stores the surface and loose whitewater vertices together.
Spray takes volume from the mesh and returns it when it rejoins the water.
Bubbles and foam represent air and add no water.
Local velocity differences drive sheet breakup and air entrainment.
Unsupported tips also respond to wind relative to still air.

The default Cycles surface uses a Principled BSDF with IOR 1.333,
roughness 0.02 and transmission weight 1. Deeper water absorbs more red
light. Geometry Nodes draws exposed films as translucent caps. Edit
**Film caps** for their material.
A lone bubble has a clear centre and a reflective rim. Overlapping
films return more light.

The point attribute `liquid.cap` holds each disk's radius in metres and
`liquid.cap_volume` its share of gas in cubic metres.
`liquid.foam` measures exposed projected area per unit surface area.
It is available to custom shaders. Adding another foam layer from that
attribute will count the same air twice.

Edit **Whitewater → Set Material** for discrete particles. The named
attribute `liquid.phase` selects spray (1), foam (2) or bubbles (3).
`liquid.age` is in seconds and `liquid.radius` in metres. The latter
is the equivalent radius of the whole parcel. Select positive
`liquid.radius` to count parcels once on the baked mesh. The point
radius used for drawing is `liquid.size`. Submerged bubbles use
a separate scattering volume wherever a clipped stencil fits.

Spray sizes are statistical. Each water parcel represents one ligament.
Its `liquid.count` samples follow a [gamma distribution of shape four](https://doi.org/10.1038/nphys1340),
rescaled to conserve the parcel volume. The same ID and daughter index
give stable sizes until sustained wind breaks the parcel into a new set.
Drops at or below 0.1 mm radius contribute their combined cross section
to mist wherever its grid fits. The remaining drops are individual points.
Wetness tests each drawn drop against the receiver. The mist from one
parcel makes one more contact test at its centre, using a sphere with
the combined volume of just those fine drops.

In EEVEE and at short Cycles path lengths, **Water scattering** draws
one diffuse sample per parcel of mist or submerged air. The parcel ID
keeps its sample stable as it moves. **Albedo** and **Extinction** adjust
the light response and projected area without increasing the point count.
For example, multiplying extinction by 100 multiplies the radius by ten.
At a wall the disk stops growing once it fills the available space.
In a very narrow gap this can understate the amount of scattering.

The samples scatter the scene's light once. They cast no shadows and
stay out of diffuse reflections, so dense clouds can miss indirect light.
Replace the first material slot or edit the shader beyond these two controls
to use your own volume shader immediately. Cycles uses the volume directly
when both **Total** and **Volume** allow at least four bounces for air or
five for mist. Dense clouds can need many more bounces to converge.

Native bakes enable all three phases. Imported domains follow the Blender
checkboxes. Spray returns to the bulk on contact with water. Air rides the
flow, rises and becomes foam near the surface. Its projected area and gas volume
halve in 0.32 s on the surface and 2.39 s under water and can vent or disappear before its sampled lifetime.

To export a frame, pass the original baked object to
`v.export_liquid(obj, "/tmp/splash-0012.npz")`. Choose a new file name.
The archive contains `vertices`, `triangles` and vertex `foam` for the
surface, plus particle `P`, `v`, `radius`, `age` in seconds and `phase`
(1 spray, 2 foam, 3 bubble). World bakes include persistent uint64
particle `id` when particles are present. New frames also export the
surviving `gas_volume` in cubic metres per particle. Coordinates use bake space.

On frames with individual drop sizes, select `phase == 1` for spray.
Each drop above 0.1 mm radius has a row with its drawn position, velocity,
radius and `count` of one. The finer drops of each parcel share one row
at the parcel centre with its velocity, their total `count` and `mist`
set to true. The radius in metres gives the volume of the whole row,
even where a mist grid did not fit. Sum `4 * pi * radius**3 / 3` over
spray rows to measure airborne water. Sum `count` to count drops.
Older bakes with only parcel radii still export one row per parcel.

World tables include all particles. Filter `liquid.phase == 0` for the
bulk. Phase 4 identifies detached water, including expired spray still
in flight. Its age continues until it lands. Playback draws this water
in the spray layer. Sum `liquid.weight` across all phases for the water budget.
The world columns `liquid.area` and `liquid.gas_volume` hold projected
air area A in m² and volume V in m³. For A > 0 the effective bubble
radius is 3V/(4A). Both columns are zero on water. Older air-free takes
still play. For older takes containing bubbles or foam, regenerate
the input and bake again to record the gas volume. Air and spray count toward the marker limit.
