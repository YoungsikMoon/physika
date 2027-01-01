# Tearing

Cloth in Blender tears where you allow it. For tears and permanent folds from a script without Blender see
[plain Python](#plain-python).

<img src="images/guide/tear.webp" width="800" alt="A ball is pushed into a sheet that is held all round, breaks through, and leaves a hole with a torn flap">

## Tear a Cloth modifier

1. In Edit Mode select the edges that may open: a seam, or all of them if the cloth may tear anywhere. **Edge → Mark Sharp**.
2. In Object Mode open **Physics Properties → Cloth → Physika** and set **Tear Strength**. It is the pull in newtons on each metre of
   edge at which the edge opens. The sheet in the picture has 120.
3. **Bake with Physika**.

Until it opens, a marked edge bends and stretches like the rest. An open one doesn't close again.

* Too much opens at once: raise the number. Nothing opens: lower it. Fast blows and hard corners pull harder than
  they look.
* A tear follows the edges. On a regular grid it runs in straight lines. For a ragged one move the points a little (**Mesh → Transform →
  Randomize**) and triangulate the mesh.
* The add-on puts an Edge Split modifier named *Tear* in front of Cloth and a Weld modifier named *Tear, still whole* behind it.
  Leave them where they are. Tear Strength 0 takes them away.
* It works together with Finer Cloth.

## Seams that burst, pins that let go, struts

These attributes, all of type Float, say more than the one number in the panel. Put them on the mesh before the Cloth modifier, by
hand under **Object Data Properties → Attributes** or with Geometry Nodes. They are read on the first frame.

| Name | Domain | Meaning |
| --- | --- | --- |
| physika_tear_strength | Edge | N/m. Tear Strength of this edge, or the load at which a sewn edge comes apart. 0: as in the panel |
| physika_break_force | Point | N. A pinned point lets go when it is pulled harder. 0: never |
| physika_rest_length | Edge | Metres. Above 0 the edge is a strut that keeps its two ends this far apart |
| physika_edge_strength | Edge | Stiffness of the strut, times the object's custom property `physika_stiffness` in N/m |
| physika_break_strain | Edge | The strut breaks when it is longer by this share. 0: never |

A [Soft Body](soft-body.md) can't tear, neither a solid nor a net.

## Plain Python

Elastic cloth seams and nonplastic spring cages with finite `seam_stiffness`
use the cloth library.
Hard welds, plastic cages, growing cracks and permanent folds still use the earlier solver.
Ordinary sheets use the same library as the [Blender modifier](cloth.md).

For hard welds on the processor (CPU), keep the whole bake within 2,048 vertices and
4,096 triangles, with no static or prescribed rigid colliders or force fields.
Count both copies of each vertex where Physika splits the seam. A bake that
exceeds either limit needs a usable Metal or Vulkan GPU.

In standalone Python, pass the intact triangle mesh and candidate interior edges to the
tearable surface constructor. Pins use original vertex IDs. Each selected edge must
have two incident faces and at least one endpoint whose fan can separate. Use a
consistently wound manifold mesh. Authored weld paths must be nonbranching. Keep pins off the seam.

```python
from physika import Scene
from physika.tearing import cloth

scene = Scene()
points = [(i, 0, -j) for i in range(3) for j in range(2)]
faces = [(0, 2, 1), (1, 2, 3), (2, 4, 3), (3, 4, 5)]
mesh = cloth(scene, "Banner", points, faces, [(2, 3)], pins=[0, 1],
             strength=2, wind=(0, 6, 0))
take = scene.bake("banner.vsim", frames=40)
print(take.constraint_events(39))
positions, faces = take.cloth_surface(39)
take.export_tear("banner.npz")
```

A torn sheet can cross itself as it tumbles. Crumpled foil can spring open.
Check the seconds after release and [allow for spikes in weld loads](constraints.md#cloth-loads).

Strength is force per metre of seam. Each weld supports half the length of each
adjacent seam edge. For an elastic opening criterion supply `strain`, a
positive `gauge` in metres and `seam_stiffness` in N/m per weld. A hard
weld has zero elastic extension and breaks by force. The weld uses the norm of the trial reaction, including shear and
compression. The seam transmits no bending moment. Cracks follow the supplied
edges. Static colliders and cloth self contact use the expanded faces throughout.
For a triangular Soft Body spring cage use `physika.tearing.soft_body` with
`stiffness` in N/m, `density` in kg/m², `damping` in N s/m and `plastic` in
[0, 1]. Bake one cage at a time without colliders. The SDK uses each split point’s
positive area-weighted mass. The two lips share the original edge stiffness
and damping in proportion to adjacent triangle area. Cages have no self collision here.

To play in Blender, import `tear_playback` from the installed Physika extension
package and call `tear_playback.install(path, "Banner", start=1, source=obj)`.
The optional original object supplies triangle materials and smooth shading.
Playback holds the first and last samples outside the baked range. Hide the original for
rendering. Each sample has a separate mesh and discrete visibility keys.
This preserves index changes through save, reopen and random seeks, at the cost
of memory proportional to the whole take. UVs and other attributes are omitted.

For a flat sheet use `scene.cloth(mesh, crease_yield=.08, crease_hardening=.2)`.
Yield is measured in signed radial displacement divided by the hinge lever
(approximately radians for small folds). Avoid shrink and overfold through
complete closure. Hardening is the ratio of plastic to elastic modulus.
Each elastic substep updates the trial rest state after projection and
any contact response. Only accepted frames retain these changes. Sample
the input often enough to capture authored load peaks.

### Growing a crack without a prescribed path

Use `physika.tearing.propagate` in standalone Python. For a processor bake,
use at most 682 triangles and leave out colliders. Physika reserves space for
three vertices per triangle so the mesh can come apart. Use a coarser mesh
or a usable Metal or Vulkan GPU for a larger tear.

Supply one notch or a list of separate notches. List each notch's original
vertex IDs in order from a free boundary to an interior tip. With the grip
motion in `python/test_tearing.py`, the two notches start at
`[[22, 23, 24], [66, 67, 68]]`:

```python
from physika.tearing import propagate

events = propagate("coupon.npz", points, faces, [18, 19],
                   frames=41, fps=100, pins=pins, pin_targets=targets,
                   gravity=(0, 0, 0), thickness=.001,
                   modulus=2000, width=.4, toughness=1., rayleigh=5.)
```

Install the file with the same Blender playback function as above. For
direct NPZ reads, add the stored `origin` to each local XYZ sample in
double precision to recover world positions. For an
elastic spring surface replace `thickness` with
`cage=dict(stiffness=2000, density=10, damping=1.5)`. Cloth uses swept
self-contact. The standalone spring cage has no self-contact. Use a single
homogeneous, initially stationary sheet with hard pins. For cloth,
pass static objects from a Scene in `colliders=[floor]`. Simultaneous plastic flow is unsupported.

The fracture law approximates the tip as an isotropic membrane. Calibrate
its tensile modulus in N/m, unloading width in m, fracture work per unit
advance in J/m and Rayleigh speed in m/s separately from solver settings.
For a wide pure-shear specimen the width is the distance between grips.
The most tensile principal direction is normal to the desired crack.
Each tensile principal strain can drive a distinct forward interior edge
normal to its loading direction. The stronger mode picks first. A tip forks
when both edges reach their lengths in the same tick. The timing and angle
therefore depend on sampling and mesh resolution. A partially advanced
second edge is abandoned when only one edge crosses. All tips use the same
committed pose. They avoid pins and previous cut vertices. Fronts reaching
the same new vertex together join and stop. A boundary ends a branch, and
an unloaded tip can arrest and restart. Increase fps to resolve at most
one edge per branch per frame.

Each event gives the zero-based tick, edge, instantaneous speed in m/s,
estimated energy release per length and fracture work in joules. Work is
the constitutive surface energy, not a measurement of total solver energy
loss. Toughness is independent of rate.

One solver runs for the entire take. At each split, new points inherit the
parent position and velocity, and mass follows incident rest area. Triangle
IDs remain stable. The solver patches spring endpoints, bend rows and contact
adjacency in place. It reserves space for up to one vertex per triangle
corner. Growing cloth uses local stretch and hinge projections without
long-range pin and two-edge yarn constraints that could cross a future cut.
The NPZ stores every sample. Restart a cancelled propagation from tick zero.
