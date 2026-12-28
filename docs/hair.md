# Hair and fur

**A preview.** Hair and fur bake and play back, but how they move and what the settings mean can still change.

<img src="images/guide/hair.webp" width="800" alt="The monkey head with brown hair, at rest and while it turns its head: the hair swings out to one side">

Both kinds need a [supported graphics card](cloth.md#which-computer-it-needs). On a Mac the processor still does the work.

## Particle hair

1. Give the mesh hair, **Particle Properties → + → Hair**, and turn on **Hair Dynamics**.
2. Give every body that the hair shall meet **Physics Properties → Collision**. The mesh that it grows on needs none.
3. Save the file.
4. Click **Bake with Physika** in the Hair Dynamics panel, then play.

The frames go into Blender's own hair cache: they play, render and are deleted like Blender's, also without the extension. Children follow.

<img src="images/guide/hair-panel.webp" width="486" alt="The Hair Dynamics panel with the button Bake with Physika, below it Fibre, Thickness, Hold Groom, Hold Together and the other settings">

**Of Blender's settings** these count: Speed and Collision Collection, Field Weights, and Mass, Stiffness, Air Damping and Pin
Goal Strength. At Blender's defaults hair has the weight and stiffness of the real fibre; twice the Mass is hair of twice the weight.
Internal Friction and Density aren't used, hair keeps its volume by itself. Quality Steps isn't needed.

**Our own:**

| Setting | What it does |
| --- | --- |
| Fibre | What one hair is: Human, Fine or Coarse Hair, Fur, Soft Underfur, Guard Hair, Mane and Tail, Bristle |
| Thickness (µm) | Another thickness than the fibre's. Thicker hair is stiffer and heavier |
| Hold Groom | 1: hair hangs as you combed it when nothing moves. 0: it sinks under its weight, as in Blender |
| Hold Together | How much hairs that lie on each other move as one. More for wool or hairspray, 0 for freshly washed |
| Hair on Hair, Hair on Bodies | Friction |
| Bending Loss | How fast a hair stops swinging by itself |
| Distance | How far hair stays from skin and bodies. 0 is one millimetre |
| Meet Own Skin | Hair lies on the mesh it grows from. When that moves violently, [some hair still goes in](#known-limits) |
| Blender's Clock | 1/31.6 s passes in every frame, as in Blender's hair: slow motion at 24 fps. Off, a second is a second |

## Curves

**Object Data Properties → Hair Dynamics (Preview) → Bake with Physika**. The panel has the same settings. The frames sit in a node group *Physika Hair* in
front of the children. The bin next to the button deletes them.

## Known limits

- **Into its own skin.** When a body moves violently, some hair can go into the mesh it grows from for some frames, mostly where the mesh is thin, such as ears. On a lion that shakes its head hard about one simulated hair in twelve did so at some moment, and fewer than one in a hundred in any single frame. With a Distance of 4 mm and less Hold Together it was about one in a hundred over the whole shake.
- **Under a body of a single layer**, a hood, a hat or a shirt without thickness, hair can be pulled through it once it comes within a few millimetres, and the message after the bake doesn't count that. The hair has to be on the side that the faces look to: turn their normals, or give the body a **Solidify** in front of its Collision. The same goes for a separate scalp with an open edge whose normals point inward or that is mirrored.
- **Very long hair.** Hair several metres long can bake slightly inexactly in some frames. At 15 m it does in every frame, and a few points can end up inside the body. If a model is meant to be small, scale it to its real size first.
- **Very limp, heavy hair.** With Mass and Bending far from their defaults at the same time (we tried 10 times the mass and 1/500 of the bending), many frames are slightly inexact and the hair can look restless.
- **Uncombed particle hair in a short cache.** Blender draws hair that nobody has combed only if its cache goes to frame 100. If yours ends earlier, the bake still computes just your frames, but the cache then shows 100 as its end, and the hair stands still after your last frame. After Delete Bake your own end is back with the next change of the frame.
- **Far from the world origin.** Blender stores particle hair in world coordinates. At 5 km from the origin hairs come out up to 1.6 % too long or too short. Move the scene closer to the origin.
- **Two bakes of the same scene** can differ slightly on the processor, by a few millimetres in our tests.
- **Sudden jumps.** If the object jumps several metres from one frame to the next, some hair can pass into the body for a few frames.
- **Thin or very fast bodies.** A pin, a wire or the edge of a sheet thinner than a few millimetres can slip between the places where a hair is checked. Straight hair that hits a floor exactly end-on can poke through it for a frame or two.
- **Keyframes on settings.** Mass, Stiffness, Air and the other settings count as they are at the first frame of the cache, for the whole bake.
- **Time Stretching** (Output Properties → Frame Rate) is refused, and so are bodies whose Collision is switched by keyframes.
- **Hair doesn't push** cloth or anything else. Cloth that hair shall meet has to be baked first.
- **No going on.** A stopped bake keeps its frames, but there is no button to go on from there.
- **Where a hair grows** is the nearest place on the mesh at the first frame. If two parts of the mesh lie on each other there, a hair can end up on the wrong one.
- **After a hard shake** hair can stay a little ruffled on the crown, and a parting can stay half closed.

If frames were slightly inexact, the message after the bake says how many.

## Curves with Blender's own Hair Dynamics

If the groom has Blender's **Hair Dynamics** modifier, that modifier rests while a bake of ours is there and works again once you delete the bake. Its settings are not read: set the hair in the panel. Modifiers that grow children, clump, trim or style go on working on the moving hair.

## From Python

```python
import bpy, physika
result = physika.bake_hair(bpy.context.object)
print(result["frames"], result["unsolved"])
```

Pass a mesh whose hair has Hair Dynamics turned on, or a Curves object. `unsolved` counts the inexact frames.

[Supported setups](drop-in.md) · [Agent checks](deformable-agent-guide.md)
