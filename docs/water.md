# Water in Blender

A **domain** is the box where water can move. A **flow** supplies or removes
water. You need both, even for a single splash. If you already have a liquid
domain, select it and [check which settings carry over](bake-with-physika.md#liquid).

## First water in five steps

Start in Object Mode with [Physika enabled](../README.md#install). Use one metre
per Blender unit and 24 frames per second. This shot drops a block of water
onto the bottom of a closed tank. Keep the tank still and aligned with the
world axes.

1. **Make the tank.** Start with an empty scene. Add a 2 m cube at the origin.
   Name it `Tank`. Leave it without a material. In **Physics Properties** click
   **Add Liquid Domain**. Set **Quality** to **Fast** for this test.
   In **Object Properties → Viewport Display**, set **Display As** to **Wire**.
   Leave the new Fluid modifier disabled. Physika reads the box directly.
2. **Make the water.** Add a second cube, 16 cm on each side. Set its location
   to X = 0, Y = 0, Z = −0.8 m. Name it `Fill`. In **Physics Properties**
   click **Fluid** and set **Type** to **Flow**.
3. **Fill once.** Under **Settings**, choose **Flow Type → Liquid** and
   **Flow Behavior → Geometry**. Leave **Initial Velocity** off. Set the
   cube's **Display As** to **Wire** too. Disable it in renders with the
   Outliner's camera icon. If the column is missing, open the Outliner's
   filter menu and click the camera under **Restriction Toggles**.
   In the 3D Viewport, choose **View → Frame Selected**.
4. **Bake.** Select `Tank`. Under **Fluid → Cache**, set **Frame Start** to
   **1** and **End** to **8**. Save the blend. At the top of **Fluid**,
   click **Bake with Physika**. In two runs in Blender 5.2.1 these eight
   Fast frames took about 12 seconds each time. We used software Vulkan
   on four AMD EPYC 9R14 threads.
5. **Play from frame 1.** The tank disappears. Watch the block fall and
   spread across the floor. Save again to keep the playback. For a longer
   splash, [reveal the tank](#stopping-playing-and-moving-a-bake), extend
   the cache range and bake at **Standard** to include spray.

## Choosing quality

The longest side of the domain divided by **Resolution Divisions** gives
the width of one cell. For a glass, bowl or mug, fit the domain closely
around it. That gives you smaller cells at the same setting. Leave room
for the splash. Water that crosses an open side is lost.

| Quality | Divisions | Cell in this tank | Estimated graphics memory | Estimated bake time |
| --- | ---: | ---: | ---: | ---: |
| Fast | 200 | 10 mm | 0.1 GB | 16% of Standard |
| Standard | 288 | 6.94 mm | 0.2 GB | 1× |
| Film | 400 | 5 mm | 0.3 GB | About 4× Standard |

These are the panel's estimates for the example above. **Fast** turns off
spray, foam and bubbles. **Standard**, the default for new domains, turns
them on. **Film** keeps them on. It samples the surface four times per
cell along each axis. Fast and Standard use three samples. All three use
**Adaptive Time Steps**. If you edit a preset value, the menu switches
to **Custom**. Existing Blender domains start at **Custom** and keep their
settings. Undo once to reverse a preset choice.

Read the estimate above **Bake with Physika** for your own scene. A matching
bake on this machine gives a time estimate in seconds, minutes or hours.
Spreading water and spray can use more memory. A single allocation can also
exceed the card's limit. If offered, choose **Use Fast** or **Use Standard**,
or lower **Resolution Divisions**. [Measured bake times](benchmarks.md#liquid-against-mantaflow)
vary widely even at the same quality.

## Sources and drains

Use a separate **Flow** object for each source or drain. Keep it still.
Set **Flow Type** to **Liquid**.
Use closed meshes, **Sampling Substeps** at zero and **Is Planar** off.
Under **Flow Source**, set **Surface Emission** to zero. Leave **Use Flow**
on for an active inlet or drain.

| What you want | Flow Behavior | What to set |
| --- | --- | --- |
| A pool or a falling block | Geometry | The mesh fills once. Enable **Initial Velocity** to give it a push. |
| A tank that tops itself up | Inflow | Leave **Initial Velocity** off. Water replaces what leaves the source. |
| A tap or a submerged jet | Inflow | Enable **Initial Velocity**. Set the **Initial** vector in metres per second. For a downward jet try Z = −2. Leave **Normal** at zero. |
| A drain | Outflow | Use a box aligned with the world axes. Water crossing it disappears. |

An enabled velocity of zero stops the supply after the initial fill. A blocked
inlet or a full, closed tank can hold back water. Check the reported litres
in [the translation report](bake-with-physika.md#liquid).

Under **Border Collisions**, leave the bottom and sides checked for a tank.
Each closed face takes one cell. Uncheck a side to let water run out there.

### If the bake won't start

Look for the object name in the message. These examples use `Tank` and `Fill`.

| Text in the message | What to do |
| --- | --- |
| “Add a liquid flow and set Flow Behavior to Geometry or Inflow.” | Check **Collections → Flow** on the domain. If you chose a collection, put the source in it. A drain alone supplies no water. |
| “Use Flow is off.” | Switch **Flow Behavior** to **Inflow** to see **Use Flow**. Turn it on, then switch back to **Geometry**. |
| “Move ‘Fill’ or another enabled liquid source inside ‘Tank’, clear of closed walls.” | Move the source past the one cell reserved for the wall. |
| “The domain is rotated.” | In Object Mode select the domain and choose **Object → Clear → Rotation**. Check its parent and constraints if it still turns. |
| “This mesh has open edges, so it cannot hold water.” | In Edit Mode switch to vertex selection. Choose **Select → Select All by Trait → Non Manifold** to find holes. Close them or use a closed mesh. |

## Moving walls, floating bodies and wheels

For a wall or paddle, add **Fluid → Type → Effector** and choose
**Effector Type → Collision**. Leave **Use Effector** on and **Is Planar**
off. Set **Surface Thickness** and **Sampling Substeps** to zero. Animate
location and rotation to drive a gate. Keep its shape and scale fixed.
For a vessel, model both sides of the wall, even if it is thinner than a cell.
Check narrow openings and watch the surface where it meets the wall.
See [water levels in a glass and a bowl](limits.md#water-level-in-a-glass-and-a-bowl).

For a body the water can push, also add an **Active** rigid body. Leave
**Dynamic** on and **Animated** off. Keep it unparented and its axes unlocked.
In a domain, a rigid body alone does not displace water.

* **Float or sink.** Set **Mass** from the volume the closed body displaces.
  A 20 cm cube displaces 8 kg of fresh water when fully submerged. Try 4 kg
  to float it or 12 kg to sink it. Use the **Box** collision shape for a cube.
  Start a light box with water beneath it or drop it into a filled tank.
  A box flush on the floor can stay down while the tank fills. [Water limits](limits.md#water)
* **Turn a wheel.** Put a **Hinge** between the active wheel and a **Passive**
  bearing. Set both objects in the constraint. Align the hinge's local Z axis
  with the axle. Aim an inflow at the blades on one side. You can animate
  the bearing or use an active motor block instead.

Free any previous rigid bake first. In **Scene Properties → Rigid Body
World**, match the **Cache** range to the liquid and set **Settings → Speed**
to the liquid's **Time Scale**. Leave the liquid cache **Offset** at zero.
Bake from the liquid domain. Water and rigid motion play together.

## Whitewater and wet surfaces

In **Fluid → Particles**, choose **Spray**, **Foam** and **Bubbles** separately.
Spray carries water away from a crest and returns it on landing. Breaking
waves and wakes can draw in air. Bubbles rise and foam gathers at the surface.
The mud and honey presets made no foam in our tests. Fine spray can form a
fog called **Water mist**. It follows **Spray**.

To leave tracks on a wall, bake the water first. Select the wall and choose
**Scene Properties → Physika → Bake Wetness**. In Rendered view, watch the
shiny film drain and the darker stain dry. Extend the scene and bake wetness
again to give it longer to dry. See [wet materials and disk costs](../blender/README.md#wetness).

## Rendering

Physika uses the domain's active material. Leave the slot empty to get
**Liquid water**. Put something under the water and something bright to
reflect above it. Check a frame through the surface and one at a low angle.

* **Cycles** bends light through the surface. Deeper water absorbs more
  light. With few volume bounces, mist and submerged air scatter light once.
  For a close view of dense mist, open **Render Properties → Light Paths →
  Max Bounces**. Set **Total** and **Volume** to at least 5. This switches
  mist to volume rendering and can take longer to clear the noise.
* **EEVEE** shows the background through a tinted surface. Reflections
  become stronger at low angles. Check [depth and masks](limits.md#water-in-eevees-depth-and-mask-passes)
  before compositing.

See [whitewater materials](liquid-study.md#whitewater) for the foam,
bubble and mist controls.

Judges split evenly on the boat stills. Blender showed more foam behind
the stern and finer ripples. Physika showed a clearer bow wave. Blender
baked the pool, mill and river faster.
[Compare the eight scenes](benchmarks.md#liquid-against-mantaflow).

## Stopping, playing and moving a bake

To reveal the tank for another bake, open the Outliner's filter menu.
Under **Restriction Toggles**, show the monitor and eye columns. On the
`Tank` row, turn the monitor on and open the eye. Select `Tank`.

* **Stop** with **Esc**. To continue, select the domain as above and click
  **Bake with Physika** again. Keep the saved blend and its
  `physika_resume_*` folder together. If a complete bake is playing,
  **Show finished frames** switches to the interrupted one. If the inputs
  change or no checkpoint was saved, [the bake restarts](bake-with-physika.md#interrupted-liquid-bakes).
* **Play** with Physika enabled. Blender reads frames from disk as you move
  the playhead. To return to the tank, select just the water frame and use
  **Scene Properties → Physika → Clear**. This also discards the kept take.
* **Budget disk space** with a short bake that includes the largest splash.
  Check the size of its `physika_water_*` folder. The eight Fast frames
  above used about 11.5 MB in Blender 5.2.1. Allow extra space for
  temporary simulation files, wetness and another copy when rebaking.
  **Clear** leaves finished folders on disk.
* **Move** the saved blend with all its water folders. **Pack Resources**
  misses external frames. Enable Physika on every render machine.
  See [moving, retiming and repairing a bake](bake-with-physika.md#moving-a-liquid-bake).

## Blender Python

For the tank above, start with the two meshes and the flow from step 3.
Save the blend first. This also works if `Tank` is still a plain box.

```python
import bpy
import physika as v

tank = bpy.data.objects["Tank"]
settings = v.liquid_domain(tank, quality="Fast")
settings.cache_frame_start = 1
settings.cache_frame_end = 8
bpy.ops.wm.save_mainfile()
first_frame, report = v.bake_domain(tank)
print(report)
bpy.ops.wm.save_mainfile()
```

Without a quality argument, `v.liquid_domain(tank)` creates a Standard
domain or returns the existing settings. From the command line, save with
the domain active and run `physika bake shot.blend --quality fast`.
Use `--quality custom` to keep the saved values.

If a script changes the rigid cache for a floating body, keep
`bpy.context.scene.rigidbody_world.point_cache.frame_step` at 1. Leave `use_disk_cache`
and `use_external` off on that cache.

For a [rigid world](liquid-study.md) with its own floor and walls, use
`v.liquid(pool, material="water", voxel=0.05)` and then `v.bake()`.
Here `pool` is the stationary box of water. It has no rigid body. The
world needs a dynamic body. For an active box, `v.float_box(crate, density=550)`
sets its mass before the bake. See [liquid presets and units](../blender/README.md#liquid).
