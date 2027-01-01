# Authoring deformable constraints

Finite-stiffness links between cloth, solids and prescribed targets run on the
cloth library in plain Python. Strength and rest keys are sampled at frame
boundaries. Scheduled releases keep the last support reading. Use a world
`target` for animation. Guides in the same scene can use finite
links to fixed or animated targets, including slack stitches and struts. These can
release on a frame or break by force or strain. Either end can be a fully
pinned vertex, including one with a pin path.

Hard links, including an attachment to a world-space target without
`stiffness`, use the earlier solver. It can run on the processor (CPU) when the
whole bake fits within 2,048 vertices and 4,096 triangles and has no static
or prescribed rigid colliders or force fields. Count duplicated vertices
along split seams. Bakes beyond these limits require a usable Metal or
Vulkan GPU. Links between two free points where one is a hair guide and
scenes that exchange forces with free rigid bodies also use the earlier
solver.

For checkpoints see the
[plain Python library](standalone.md#bake-cloth). In Blender, pins, goals, sewing and springs are those of the [Cloth](cloth.md) and [Soft Body](soft-body.md) modifiers. Cloth also reads [attributes](tearing.md#seams-that-burst-pins-that-let-go-struts) for seams that burst and pins that let go.

Start with [five runnable examples](constraints-in-five-examples.md).

## Cloth loads

Loads on cloth welds and stitches depend on the number of steps per frame. Fast motion can raise the step count and make the load spike. A weld holding a 10 N weight read 25 N when the count rose from 25 to 50 and 85 N when it rose from 25 to 100. At 25 to 200 steps, stitches carrying 10 N and 5 N peaked at 482 N and 320 N. Just before a scheduled release, the loads on 14 balloon ropes added up to 7.6, 10.5 and 12.6 kN at 25, 50 and 100 steps.

Where you can set a minimum step count, raise it and check whether the count stays steady through the fastest motion. The solver can still add steps. Then set strengths with a wide margin and check for early breaks. A break does not measure the load. For a timed release, lower the strength on the chosen frame and check that the link holds until then.

For a force break read `steps` in the matching entry of `take.constraint_events(tick)`. It is the step count of the frame of the break only. A scheduled release reports zero. `Scene(substeps=...)` does not set the step count of a plain cloth sheet.

## Defining a constraint

In a standalone scene, declare each deformable first. Each constraint returns
a zero-based ID. Points use the original local vertex order. Use a second
point on the same or another deformable, or a world-space target in metres.
Each deformable endpoint must be a single vertex. Weighted triangle
endpoints and per-link damping are unsupported. Material damping applies
to the whole deformable.
For a static rigid anchor, pass a static collider as the second endpoint and
supply a body-local offset, for example `scene.constraint("attach", (flag, 0),
rail, anchor=(0, 0, -.1))`. A moving object can supply a function of time.

```python
import physika as pk

scene = pk.Scene(fps=30)
flag = scene.mesh("Flag", [(0, 0, 1), (.5, 0, 1), (0, 0, 0)], [(0, 1, 2)])
scene.cloth(flag, material="cotton")
hook = scene.constraint("attach", (flag, 0), target=(0, 0, 1))
tab = scene.constraint("glue", (flag, 1), target=lambda t: (.5 + .2*t, 0, 1),
                       rest=0, stiffness=400, break_force={1: 20, 30: .25})
take = scene.bake("hooks.vsim", frames=48)
print(take.array(12, "constraints", "load")[hook])
print(take.constraint_events(47))
```

| Kind | Rest geometry |
| --- | --- |
| attach, weld | Coincident points. A single point leaves rotation free. |
| glue | Initial distance between points. Give an explicit rest length for a world target. |
| stitch | Only resists extension. Defaults to zero length. |
| strut | Resists extension and compression. Defaults to the initial point distance. |

At a split seam, directly weld each pair of coincident corners. Only
active, hard zero-length links give a pair shared contact adjacency.
A chain of welds does not imply a link between its ends. Keep other
corners and overlapping faces clear.

Omit stiffness for hard projection. Positive stiffness is in N/m. A nonnegative
strength multiplies stiffness. Zero temporarily disables the row. Hard rows
are active at any positive weight. For per-point control, declare a link per
point and pass its own strength. Use `rest` in metres, `break_force` in newtons,
and `break_strain` as fractional elastic tensile extension after projection.
Hard links have zero elastic strain. Use `break_force` for them. Supply a positive `gauge`
in metres for strain at zero rest length. The first crossing disables the row
before applying its trial correction. Force wins a simultaneous strain crossing.
`release_frame=12` lets go after reaching frame 12.

Target, strength, rest and thresholds accept constants, dictionaries keyed by
one-based frame or functions of seconds from bake start. Keys interpolate
linearly and hold beyond the ends. Callables run once per frame per channel.
Only numeric samples reach the solver. Tick zero is frame one. The constraints
table holds the last substep's load and strain, frozen at a transition.
The processor, CUDA and Metal check breakable cloth and solid links at
the end of each accepted substep. A load can exceed the limit and fall
again between those checks. The devices can choose different step sizes.
`constraint_events(tick)` returns transitions through that tick, with cause,
ID, destination tick, substep and step count. When both ends of a cloth or
solid link follow prescribed paths, the reported fraction, load and strain
use the interpolated crossing between frame samples. If the rest length
switches between zero and positive, strain changes its reference length
and the take keeps the solver's trial reading. The substep identifies
the solver trial that detected the break. Links released at frame one or
disabled throughout the take keep their event IDs and do not select a solver.
A scheduled release uses zero
for both counts and retains the last support reading. Inspect `pk.Error.report["fix"]` on refusal.

`scene.rest_shape(mesh, positions)` drives the intrinsic stretch and bend
targets using one world XYZ per vertex. Keep triangles nondegenerate. Use
`scene.rest_volume(mesh, {1: .04, 40: .08}, pressure_scale=900)` on closed,
consistently wound shells. Each disconnected shell has its own chamber and
receives the same target. Values are m³ above 1e-6 and pressure
scale is in Pa. See [four complete shots](../examples/constraints/shots.py).

## Hair and volumetric attachments

Use a single standalone bake to exchange forces between guides, tetrahedra
and cloth. For example, put a hair root on the mobile tip of a soft scalp.

```python
import physika as pk

scene = pk.Scene(fps=60)
scalp = scene.mesh("scalp", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
                   [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)])
scene.volumetric(scalp, [(0, 1, 2, 3)], pins=[0, 1, 2], young=30000,
                 poisson=.45, density=1000)
hair = scene.hair("guide", [[(0, 0, 1), (0, 0, 1.1), (0, 0, 1.2)]])
scene.constraint("glue", (hair, 0), (scalp, 3))
take = scene.bake("scalp.vsim", frames=6)
```

Supply positively oriented tetrahedra and their outward boundary triangles.
The mesh may include interior points. Use metres, pascals and kg/m³.
`scene.hair` takes world-space guides with 2–1024 keys each. The returned
object numbers keys consecutively across guides. Roots are mobile by default.
Use `root_pins=1` to pin each root in place or 2 to clamp its tangent too.
Leave the root mobile for a breakable attachment. A zero-gap glue or weld
joins coincident points. A nonzero glue gap preserves the initial distance.

Both methods accept `steps` as a minimum per frame (default 24). Start solids
and guides at rest. Use sampled attachment targets to drive them. Animated
rest shapes and pressure chambers apply to cloth. Read the combined `cloth`
position column in declaration order. Guide segments use triples (a, b, b)
in `cloth.faces`. The `element` field in the take distinguishes `hair` and
`solid` records. Static rigid colliders and prescribed targets are supported.

## Pulling a rigid body

Pass a dynamic box, sphere, capsule, cylinder, convex hull, triangle mesh
or compound as the second endpoint. Keep linear damping below one.
Use `surface=(start, end)` for a segment in **body-local metres**. Cast
from outside through the desired surface. The first Jolt hit includes the
configured collision margin, so do not add it again. A miss stops the bake.
Provide `rest` explicitly for surface glue and struts. Use `anchor=(x,y,z)`
for a literal local offset, including an interior pivot. Omitting both
selects the object origin.

For example, hang a compound weight from the top of its cap. Build parts
in a separate scene. Their poses are local to the weight and each carries
its own margin. The parent supplies mass and initial velocities.

```python
import physika as pk

scene = pk.Scene(fps=30)
flag = scene.mesh("Flag", [(0, 0, 1), (.5, 0, 1), (0, 0, 0)], [(0, 1, 2)])
scene.cloth(flag, material="cotton", pins=[0, 1])
parts = pk.Scene()
cap = parts.capsule("Cap", radius=.05, height=.2, position=(0,0,.1), margin=.01)
base = parts.box("Base", size=(.2,.2,.1), position=(0,0,-.05))
weight = scene.compound("Weight", [cap, base], position=(0,0,-.21), mass=.09)
scene.constraint("attach", (flag, 2), weight, surface=((0,0,.4),(0,0,0)), break_force=2)
take = scene.bake("weight.vsim", frames=48)
```

Use `scene.mesh(..., convex=False)` for a triangle mesh. Capsules and
cylinders run along local Z. Capsule height includes both caps.

The link exchanges equal and opposite impulses each substep. Off-centre
pulls also spin the body. A breaking link records its trial load and applies
no impulse on that substep. The body keeps moving after release. Permanent
HINGE, POINT, FIXED, SLIDER and PISTON joints transmit the reaction. Joint
poses are world-space at bind. Put break thresholds on the deformable
links. Cloth and dynamic rigid bodies also exchange impulses through
two-way contact, including where there is no link. Static cloth colliders
remain available.

Read `take.array(tick, "anchors", "P", width=3)` for object origins in
first-link order for linked dynamic bodies, followed by every remaining
rigid body in scene order, including static colliders and joint supports. The same table contains `orient` (XYZW), `v` and `w`. Body names
are in `take.manifest["anchors"]`. `take.surfaces(tick)` includes the
authored meshes after the deformables. Collision margins do not enlarge
the rendered meshes.
