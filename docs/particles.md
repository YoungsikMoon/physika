# Blender emitter particles

Save the project, select the emitter and its particle system, then open Particle
Properties → Physics. Choose **Bake particles with Physika** for CPU or **Bake
particles on GPU** for Metal or Vulkan. Save again and
keep the external cache folder with the project. The default bake uses a project-relative path, so the folder can move with the saved project. Blender reads the baked system
directly, including object instances and Particle Instance modifiers.

**Clear Physika particle bake** restores the source settings and point cache
index, refreshes native playback at the current frame and leaves files on disk.
For a painted size group, Clear removes the temporary UV map if it is unchanged.
Edits to the emitter mesh survive Clear.

Newtonian particles launch at the evaluated birth time, including subframe
animation, parent scale, shear and drivers. Shape keys and deformation
modifiers above the particle system are evaluated at the same mapped time.
None particles follow the emitter
throughout playback. Keyed particles interpolate between the current positions
and velocities of their targets. Boids start at rest at Blender’s last unborn
step and then follow their steering rules.

The particle timestep and fixed subframes control integration. Render FPS
does not scale wind strength. Gravity and analytic fields follow the evaluated
scene at each mapped frame. Grid playback uses a private settings copy sized
to the occupied cells. Blender uses world space for UV size textures on
a Grid. Cached playback samples the current position, so a moving particle’s
size can differ from the live solver’s previous substep. For Generated Grid
sizes, keep the add-on enabled and retain `sizes.bin` to preserve the
original texture samples. Clear restores the original Grid settings.

For subframe playback Blender interpolates between the integer frames in the
cache. A motion curve with extra keys inside a frame can differ between
cached frames. Newtonian birth placement still samples the original curve at
the birth time. Keep Physika enabled and `launch.bin` in the cache folder
for exact fractional Newtonian and Boid births. At the instant of birth,
Blender alone interpolates across the full frame and can show a jump.

## Refusals and fixes

Match the path or setting in the error to the `fix` below. Changing inputs
requires a fresh bake.

| Path or setting | What to change |
|---|---|
| `physics_type` | Select an Emitter with Newtonian, None, Boids or Keyed physics. Hair and legacy particle fluids cannot use this bake. |
| `clock or units` | Set Unit Scale to 1, start emission at frame 1 or later and use a positive timestep. |
| `cache timing` | Move emission earlier, lengthen short lives or reduce subframes. The native cache stores birth and death in single precision. Capture rejects collapsed lifetimes, a change in the first frame at or after either endpoint, or timing errors larger than half a step in either endpoint or duration. |
| `keyed_loops` | Use one loop with external target systems when explicit timing is off. With explicit timing, Blender uses the target times and ignores the loop count. |
| `particle settings` | Remove animation data from Particle Settings, including drivers. Use fixed subframes. Disable Adaptive Subframes, Rotations and Die on Hit. |
| `matrix_world` | Check the transform and its drivers for nonfinite values. |
| `use_modifier_stack` | Armature, Displace, Hook and Wave are supported. Apply other modifiers before baking or disable Use Modifier Stack. |
| `emission` | Check that the mesh topology and density group produce at least one particle. |
| `vertex_group_size`, `uv_layers` | For a size group, emit from faces or volume on a mesh. Leave a UV channel and a particle texture slot free. |
| `size map` | Choose either a size group or size textures. Assign static textures with UV or Generated coordinates. For Grid size textures choose one coordinate system. Remove texture animation, nodes, movies and image sequences. |
| `velocity map` | For UV launch maps, use a UV-mapped face emitter. Animated velocity, life and density maps are sampled at emission. |
| `texture_slots` | Disable texture influence on Time, Gravity, Damp and Field. Keep size textures static. |
| `force_field` | Disable both fields on the particle settings and use separate effector objects. |
| `field absorption` | Turn off Absorption on the field. Particle bakes do not trace field shadows. |
| `field` | Use analytic Point, Line or Plane effectors. Remove Guide, Texture and Fluid Flow fields from the affected set or set their influence to zero. Boid fields do not apply location forces. |
| `collision` | Keep Collision visibility fixed. Only enabled modifiers above Collision affect its geometry. Disable particle kill, permeability and damping/friction randomness. |
| `cloth`, `soft_body`, `topology` | Bake enabled Cloth and Soft Body modifiers above Collision first. Keep collider vertex counts and triangle connectivity fixed throughout playback. |
| `boids` | Use one state with flight enabled, landing and climbing disabled, and minimum air speed zero. |
| Boid rule name | Use Separate, Flock, Goal, Avoid, Avoid Collision, Average Speed or Follow Leader. Assign explicit objects for goals, threats and leaders. Turn off leader lines and set Queue Size to zero. Replace Fight rules. Only airborne rules run. |
| `targets` | For Keyed, use a single burst (Start equals End), zero lifetime randomness and at least two targets. |
| `target.system`, `target.point_cache` | Select an existing target system. Bake moving external systems first or use None physics for attached targets. Each external target must evaluate to at least one particle throughout the bake. |
| `target.time` | Start at zero and end at the lifetime. Increase each time strictly beyond the preceding key and its hold, or disable explicit timing. |
| `filepath`, `point_cache` | Save first. Clear a prior Physika take, or select a single unbaked cache with External and Disk Cache off. Check write permissions. |
| `active` | Select the system that owns the take before clearing it. |
| `checkpoint` | In **Resume particle bake**, select the take folder containing `cache/checkpoint`. Use the original build, device and inputs. Start fresh if they changed or a frame is damaged. |

For a contact limit or unresolved particle step, inspect the emitter and increase
fixed subframes. A valid stream has up to 10 million particles, 999,999 frames,
1,024 steps per frame (subframes plus one), 4,096 keys, 4,096 fields, 1,024
rules and 10 million collider triangles per frame. Reduce the affected count
if it exceeds these limits. Use positive mass and maximum boid air speed.

## How particles and birds move

Newtonian particles use midpoint integration. Wind, Force, Vortex, Magnetic, Harmonic, Drag and falloffs push as hard as
in Blender.

* **Drag** opposes motion and grows with the square of speed and of particle size. At 1 it is about that of a ball in air.
* **Damp** takes the set share of the velocity in 0.04 s, Blender's default timestep. More subframes don't change that; in
  Blender they do, and a long timestep with a high Damp turns particles around.
* **Brownian** is a random force. The spread that it adds to the velocities grows with the root of time and doesn't depend on
  timestep or subframes. At the default timestep it is Blender's.
* **Stickiness** takes speed out of a bounce. A particle stays if it arrives more slowly than Stickiness × (2 − Damping) ÷
  (1 − Damping), in m/s. It doesn't hold a particle that something pulls off, so drops fall from a ceiling. Use friction to
  slow sliding.
* **Noise** on a field varies its strength and, as in Blender, makes it 0.17 stronger for each unit of Noise.
* **Turbulence** is as strong and as rough as Blender's, with waves of the given Size. The pattern is another one.
* **Lennard-Jones** pushes particles that overlap apart with up to Strength. Blender's push there is much weaker.
* **Gravitation** stops growing where two particles touch, and within the Min Distance if one is set.

Birds steer after Reynolds, taking up a course and speed over about a second.
Bakes repeat exactly, though individual paths differ from Blender's.

* **Fuzzy** tries the next rule when the proposed course is close enough to
  continuing at the current velocity. Rule Fuzziness sets that tolerance as
  a fraction of speed. Flock can adjust the course left by Avoid.
* **Average** combines direction votes and averages the requested speeds
  separately. **Random** chooses one rule per bird per frame.
* **Flock** steers toward the predicted centre of ten neighbours. It favours
  birds ahead, counting a bird behind as about three times farther away.
* **Separate** avoids the closest bird inside Personal Space times the sum of their sizes.
* **Average Speed** sets the pace. Positive Wander changes how quickly a bird
  chooses a new direction. Level reduces vertical steering.
* **Follow Leader** holds the bird Distance seconds behind the leader. In Blender it falls about a second further back.
* **Avoid Collision** turns the bird along the wall or past the other bird in the time that is left.
* Max Air Angular Velocity limits the angle of the requested course to 180° at 1. Heading and bank change smoothly.

Boid caches include instance rotation. Keep the `.flight` files for Resume.
