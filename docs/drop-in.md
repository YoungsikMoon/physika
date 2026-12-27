# Which Blender setups it bakes

Keep the project as it is, press our button instead of Blender's, and look at the result: the motion won't be the same. Fabrics are real ones here, a second is a second, and soft bodies with an inside are solid. Start with a saved copy and a short range through the first contact. [What we refuse or do worse](limits.md)

| Start here | What transfers | What to change if refused |
|---|---|---|
| [Cloth](cloth.md) in Physics Properties | Pins, sewing, moving Collision objects, force fields, pressure, shrinking, internal springs, animated settings. Some settings [aren't needed](cloth.md#blenders-settings). Plays from the modifier's own cache | Clear the Vertex Group of Pressure and set Fluid Density to 0. |
| Inflatable cloth | Each closed piece holds its own gas. | Close the seams, or sew them so that both sides start at the same place. |
| [Soft Body](soft-body.md) in Physics Properties | What has an inside is a solid, sheets and wires are springs, with goals, fields, moving Collision objects, shape keys, animated settings, together with cloth and each other. Plays from the modifier's own cache | For text and curves click **Convert to Mesh** in the panel. Plasticity does nothing: a dent goes back. |
| [Hair and fur](hair.md) (preview) | Particle hair with Hair Dynamics on, and Curves hair, each from its own panel. Children, clumping and styling follow. | Set Time Stretching to 100 and 100. |
| Geometry Nodes | Node groups that shape hair, before and after the bake. Not read: the settings of Blender's Hair Dynamics, and Cloth Dynamics | For cloth use the Cloth modifier. Keep custom simulation zones in Blender. |
| [Particles](particles.md) in Particle Properties | Emitter with None, Newtonian, airborne Boids or Keyed, analytic fields, collisions and instances | Use CPU for Keyed. Bake targets first. Use fixed steps and constant emitter rotation and scale. See the guide for boid rules, texture and cache limits. Legacy particle fluids stay in Blender. |
| [Constraints](constraints.md) | In plain Python: scripted attachments, glue, welds, stitches, struts and changing rest geometry | Keep point and edge indices stable. Use explicit links for dynamic rigid reactions. |
| [Tears](tearing.md) | Cloth along edges that are marked as sharp, bursting seams, pins that let go. In plain Python also growing cracks, folds and dents that stay | Mark the edges, set Tear Strength. |

Dynamic Paint stays in Blender. A custom node graph that **writes attributes** can feed a supported modifier. A graph that **runs its own simulation** needs its own bake.

Use a local editable source in one scene. Remove collection instances sharing the source before changing global visibility. Save again with the external cache beside the project. Keep older cache files while saved copies reference them. Clear playback before editing the source. Use the particle-specific Clear for emitter takes. Read the reported setting and `fix` before retrying. [Agent workflow](deformable-agent-guide.md) · [Five Python examples](constraints-in-five-examples.md)
