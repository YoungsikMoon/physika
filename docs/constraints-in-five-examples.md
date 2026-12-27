# Constraints in five examples

Standalone cloth simulations require a Metal or Vulkan GPU, even for a
single triangle. They don't run on the CPU. The [Cloth modifier in Blender](cloth.md)
is computed by another solver and needs [another card](cloth.md#which-computer-it-needs).

Run each block independently with the Physika wheel installed, in a directory
where the named take does not exist. Positions are metres, loads are newtons,
and point indices start at zero. Animation keys start at frame 1, which is tick
0 in the take. A callable receives seconds since the start.

For cloth, [step count affects weld and stitch loads](constraints.md#cloth-loads). Check for early breaks during fast motion.

## 1. Follow a moving clasp

```python
import physika as pk
s = pk.Scene(fps=30)
cape = s.mesh("Cape", [(0,0,1), (.4,0,1), (0,0,0)], [(0,1,2)])
s.cloth(cape)
s.constraint("attach", (cape,0), target=lambda t: (t,0,1))
take = s.bake("clasp.vsim", frames=16)
print(take.array(15, "cloth", "P", width=3)[0])
```

## 2. Let glue fail under load

A threshold crossing releases the point. Read the recorded load and substep
to see when it happened.

```python
import physika as pk
s = pk.Scene()
panel = s.mesh("Panel", [(0,0,1), (1,0,1), (0,0,0)], [(0,1,2)])
s.cloth(panel)
s.constraint("glue", (panel,0), target=(0,0,1), rest=0, stiffness=800, break_force=.2)
take = s.bake("glue.vsim", frames=8)
print(take.constraint_events(7))
```

## 3. Sew two panels

A stitch pulls only in tension. A strut also resists compression.
Use a weld to hold two coincident corners together.

```python
import physika as pk
s = pk.Scene()
a = s.mesh("Left", [(-1,0,1), (-.1,0,1), (-.1,0,0)], [(0,1,2)])
b = s.mesh("Right", [(1,0,1), (.1,0,1), (.1,0,0)], [(0,2,1)])
for part in (a,b):
    s.cloth(part, pins=[0])
for i in (1,2):
    s.constraint("stitch", (a,i), (b,i), rest={1:.2, 16:.01}, stiffness=200)
take = s.bake("seam.vsim", frames=24)
print(take.array(23, "constraints", "load"))
```

## 4. Inflate a closed membrane

This tetrahedron starts at 1/6 m³. The target changes the pressure.
The final volume also depends on the fabric.

```python
import physika as pk
s = pk.Scene(gravity=(0,0,0))
bag = s.mesh("Bag", [(0,0,0), (1,0,0), (0,1,0), (0,0,1)],
             [(0,2,1), (0,1,3), (0,3,2), (1,2,3)])
s.cloth(bag, material="rubber_sheet", self_distance=0)
s.rest_volume(bag, {1:1/6, 24:1/3}, pressure_scale=900)
take = s.bake("bag.vsim", frames=24)
print(take.array(23, "cloth", "P", width=3))
```

## 5. Swing a hinged door with a cape

Cast from outside toward the door in body-local metres. The first hit
includes the collision margin. The initially moving cloth pulls the door.

```python
import physika as pk
s = pk.Scene(fps=60, gravity=(0,0,0))
post = s.box("Post", size=(.1,.1,1), position=(-.06,0,0), static=True)
door = s.box("Door", size=(1,.1,1), position=(.5,0,0), margin=.01)
s.joint("Pivot", post, door, kind="HINGE", position=(0,0,0))
cape = s.mesh("Cape", [(1.01,0,0), (2,0,0), (1,0,-1)], [(0,1,2)], velocity=(0,2,0))
s.cloth(cape, self_distance=0)
s.constraint("attach", (cape,0), door, surface=((1,0,0),(0,0,0)))
take = s.bake("door.vsim", frames=12)
print(take.array(11, "anchors", "orient", width=4)[0])
```

See [constraint options](constraints.md) for strength, strain and release
controls and [four larger scenes](../examples/constraints/shots.py) for
complete meshes and animation.
