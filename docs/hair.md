# Hair and fur

**A preview.** Hair and fur bake and play back, but how they move and what the settings mean can still change.

<img src="images/guide/hair.webp" width="800" alt="The monkey head with brown hair, at rest and while it turns its head: the hair swings out to one side">

Both kinds need a [supported graphics card](cloth.md#which-computer-it-needs). For a small groom,
the processor can finish sooner. Physika chooses once per bake, taking the number of points along
the guides into account. The panel shows which device is doing the work. On Macs with Apple silicon,
the graphics card runs hair and fur through Metal.

## Particle hair

1. Give the mesh hair, **Particle Properties → + → Hair**, and turn on **Hair Dynamics**.
2. Give every body that the hair shall meet **Physics Properties → Collision**. The mesh that it grows on needs none.
3. Save the file.
4. Click **Bake with Physika** in the Hair Dynamics panel, then play.

The frames go into Blender's own hair cache: they play, render and are deleted like Blender's, also without the extension. Children follow.

<img src="images/guide/hair-panel.webp" width="486" alt="The Hair Dynamics panel with the button Bake with Physika, below it Fibre, Thickness, Hold Groom, Hold Together and the other settings">

**Of Blender's settings** these count: Speed and Collision Collection, Field Weights, and Mass, Stiffness, Air Damping and Pin
Goal Strength. The fibre sets the weight and bending stiffness. Twice the Mass gives twice the weight.
Internal Friction and Density aren't used, hair keeps its volume by itself. Quality Steps isn't needed.

**Hold Groom** is grey for uncombed particle hair. Physika uses 0 whatever the slider shows, so long hair can fall under
its own weight and short fur can still stand up. Comb the hair in Particle Edit to hold a shape. Combed hair and Curves
use the slider to set a minimum stiffness. If reducing Stiffness has no effect, lower Hold Groom.

**Air Damping** slows motion relative to the air in every direction, as
[Blender's Air Drag](https://docs.blender.org/manual/en/5.2/physics/particles/hair/dynamics.html)
does. At 1 the add-on uses a linear drag coefficient of 0.00015 N·s/m²
per unit strand length in a dense groom. Widely spaced fibres fall faster.
The coefficient decreases towards 0.000073 N·s/m² for an isolated strand.
At the start of the bake Physika estimates the spacing of the drawn
hairs around each guide, including its children. Long hair that fans
out from a small patch of skin meets less resistance than a lock that
stays close together. Physika estimates spacing from guide positions
and the number of children. With just one guide it measures the
children directly, including shortened strands. It uses the render
amount even when you hide children with **Viewport Amount** on a
Curves modifier or **Display** on a particle system. The estimate
stays fixed as the hair moves. Doubling the slider doubles the coefficient.
[Kida's measurements of individual
fibres](https://www.jstage.jst.go.jp/article/transjtmsj1965b/22/9/22_9_T207/_article/-char/en)
show that air also resists motion along a fibre, with stronger drag across
it. The slider approximates both directions with the same coefficient.

**Our own:**

| Setting | What it does |
| --- | --- |
| Fibre | What one hair is: Human, Fine or Coarse Hair, Fur, Soft Underfur, Guard Hair, Mane and Tail, Bristle |
| Thickness (µm) | Another thickness than the fibre's. Thicker hair is stiffer and heavier |
| Hold Groom | At 1 the lock resists sagging under its own weight. At 0 it can sag under gravity. Uncombed particle hair always uses 0 |
| Hold Together | How much hairs that lie on each other move as one. More for wool or hairspray, 0 for freshly washed |
| Hair on Hair, Hair on Bodies | Friction |
| Bending Loss | How fast a hair stops swinging by itself |
| Distance | How far hair stays from skin and bodies. 0 is one millimetre |
| Meet Own Skin | Check hair against the mesh it grows from, even if that mesh has no Collision modifier |
| Blender's Clock | 1/31.6 s passes in every frame, as in Blender's hair: slow motion at 24 fps. Off, a second is a second |

## Curves

**Object Data Properties → Hair Dynamics (Preview) → Bake with Physika**. The panel has the same settings. The frames sit in a node group *Physika Hair* in
front of the children. The bin next to the button removes the bake from the object. For a linked groom, do this in the source file.

With **Disk Cache**, each bake goes into its own folder under `blendcache_<file>` next to the saved file.
Delete Bake and baking again leave earlier folders in place for Undo and other objects that use the frames.
Saving mid-bake also creates a separate copy. Each copy uses disk space until you remove its
`physika-hair-…` folder. Do this only once no file or undo step needs it. If the drive fills up,
Physika keeps the frames packed. Save the blend file on a drive with enough space.

**Save As** does not copy Geometry Nodes disk caches. Blender 4.5 can lose the link in a different
folder. Blender 5.2 can still point to the original folder. When moving a project, bring its cache
folder too and check the path on the **Physika Hair** bake node.

Curves grown straight out of the skin or made with Quick Fur keep their shape until you lower Hold Groom.

## Keeping hair clear of skin and clothing

Physika checks each simulated hair (a guide) from root to tip. When a section crosses a surface, Physika tries to turn it aside without stretching it.
This helps around thin ears and under hoods and scarves. For a garment with a single layer, start the hair on the side where it belongs.
You can leave the face normals pointing either way. A guide skimming a fold can rest on its crest even when the two faces meet between contact samples. Bake moving cloth first.

If the bake says **Hair caught**, check the frame it names. That's where the most guides got caught, even if some came free before
the end of the frame. Check the first frame for hair combed into skin. If two surfaces pinch the hair, give them more room and bake again.

## Known limits

- **Long hair can slip late.** A lock can slide off a shoulder several seconds after the head stops. In two tests with hair about 29 and 36 cm long, the ends took about 5.2 and 6.6 seconds to look still in a 1920-pixel-wide image. Leave time for the hair to settle before a hold.
- **Trapped hair can move after the body stops.** Check close-ups of fur caught in folds of skin and locks caught under headphones. Individual ends can flick or slide. In one test, a patch of fur shifted sharply almost four seconds after a dog stopped moving. One end was still moving late in the hold.
- **Fast motion.** A tail that strikes the body can still clip through it for a few frames. A thin object such as a wire can move past a hair between checks.
- **Children.** Blender draws these between the simulated guides. They can poke through skin or clothes even when every guide stays clear. Check the result with children visible.
- **Very long hair.** Blender's default 4 m hair can still be settling after 250 frames. At 15 m every frame can be inexact and a few points can end up inside the body. Check Hair Length and scale the model to its real size before baking.
- **Very limp, heavy hair.** With Mass and Bending far from their defaults at the same time (we tried 10 times the mass and 1/500 of the bending), many frames are slightly inexact and the hair can look restless.
- **Uncombed particle hair in a short cache.** Blender draws hair that nobody has combed only if its cache goes to frame 100. If yours ends earlier, the bake still computes just your frames, but the cache then shows 100 as its end, and the hair stands still after your last frame. After Delete Bake your own end is back with the next change of the frame.
- **Far from the world origin.** Blender stores particle hair in world coordinates. At 5 km from the origin hairs come out up to 1.6 % too long or too short. Move the scene closer to the origin.
- **Two bakes of the same scene** can differ slightly on the processor, by a few millimetres in our tests.
- **Sudden jumps.** If the object jumps several metres from one frame to the next, some hair can pass into the body for a few frames.
- **Keyframes on settings.** Mass, Stiffness, Air and the other settings count as they are at the first frame of the cache, for the whole bake.
- **Time Stretching** (Output Properties → Frame Rate) is refused, and so are bodies whose Collision is switched by keyframes.
- **Hair doesn't push** cloth or other objects out of its way.
- **If you stop a bake**, Physika keeps the frames baked so far unless an earlier bake reaches farther, in which case it keeps the earlier bake. Baking again starts at the first frame of the cache, including for files saved in 0.4.2.
- **Where a hair grows** is the nearest place on the mesh at the first frame. If two parts of the mesh lie on each other there, a hair can end up on the wrong one.
- **After a hard shake** hair can stay a little ruffled on the crown, and a parting can stay half closed.

If frames were slightly inexact, the message after the bake says how many.

## Curves with Blender's own Hair Dynamics

If the groom has Blender's **Hair Dynamics** modifier, that modifier rests while a bake of ours is there and works again once you delete the bake. Its settings are not read: set the hair in the panel. Modifiers that grow children, clump, trim or style go on working on the moving hair.

**Quick Fur in Blender 4.5 and 5.2.** Leave **Apply Hair Guides** on when you make the fur. Select the fur object and bake with the modifiers as they are.
Physika places the bake before **Interpolate Hair Curves** so the children follow the moving guides, even when you hide interpolation in the viewport.
Pinned modifiers and modifiers enabled only in the viewport or only for rendering run after the bake.
**Sort Elements** on curves also runs after the bake so each guide keeps its motion when the sort order changes.
Physika checks render-only styling at the first frame. If the difference starts later, put that modifier after **Physika Hair**.
On a deforming skin, put **Deform Curves on Surface** before these modifiers and before interpolation. Leave it enabled in both the viewport and render so the roots follow the skin once.
If you move a modifier that changes the number of curves or points ahead of an existing **Physika Hair** bake,
move it back behind the bake or delete the bake before baking again.

## From Python

```python
import bpy, physika
result = physika.bake_hair(bpy.context.object)
print(result["frames"], result["unsolved"])
```

Pass a mesh whose hair has Hair Dynamics turned on, or a Curves object. `unsolved` counts the inexact frames.
For each frame the solver flags, `result["caught"][frame]` gives the number of distinct guides caught and the world coordinates
of one of their roots. The first frame shows the groom as drawn and never appears in this dictionary.

For particle hair, Physika reads `particle_system.is_edited` on each system, even when several share settings.
Converting Curves to particles or using `ParticleHairKey.co_object_set` in Particle Edit sets this flag.
Writing `co_local` directly can leave it off.

[Supported setups](drop-in.md) · [Agent checks](deformable-agent-guide.md)
