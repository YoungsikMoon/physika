# Bake and verify a deformable shot

Work on a saved copy. Record Blender and Physika versions, device, scene units, frame range, active object and modifier order. Inspect the source before choosing the bake. Use the Blender extension inside Blender and the wheel for standalone scripts. Preserve the user's setup. If an input needs an artistic change, return the setting, reason and proposed `fix`.

When creating a noisy force field by script, set `field.seed` explicitly. Blender assigns a time-dependent seed to new fields, so rebuilding the scene can change the motion.

| Task | Entry point | Verify before reporting success |
|---|---|---|
| [Cloth](cloth.md) | `v.bake_cloth(obj)` or `physika bake in.blend --cloth "Coat" -o out.blend --json` | Check that `unsolved` is 0. Inspect the first frames if the cloth starts inside itself or a body. Check the scale in metres. Vertex Mass is weight per area here: leave it at the preset's value however fine the mesh is. |
| [Soft Body](soft-body.md) | `physika.bake_cloth(obj)`, or active, `bpy.ops.physika.bake_soft()` | `unsolved` is 0, goal motion, recovery after unloading. Is it as heavy as meant? Mass stands for the weight of the skin, .3 kg/m² for each kg. |
| [Hair and fur](hair.md) (preview) | `physika.bake_hair(obj)` for a mesh whose hair has Hair Dynamics on, or a Curves object | Check that `unsolved` is 0, or few frames. Look at the hair and its children on the fastest turn. |
| [Emitters](particles.md) | Select the active system. With no take attached, call `bpy.ops.physika.particles(device="CPU")` or use `"GPU"` for eligible systems. | Check born and live counts separately, target timing, contacts and rendered instances. With a take attached the operator refuses and leaves it: `v.clear(obj)` deletes it. Resume only with the original checkpoint inputs. |
| [Constraints](constraints.md) | Plain Python: declare bodies before `scene.constraint(...)`. | Inspect `take.constraint_events(tick)`. Compare trial force and release time. Check anchor motion after release. |
| [Tearing](tearing.md) and permanent folds | Cloth modifier: mark edges as sharp, set `obj.physika_cloth.tear` in N/m, `v.bake_cloth(obj)`. Plain Python: `physika.tearing.cloth` for seams, `propagate` for growing cracks, `scene.cloth(..., crease_yield=...)` for a permanent fold. | Inspect event edges, sample-specific faces and seeks across a split. For plasticity, remove the load and measure the remaining deformation. |

For [plain Python](standalone.md#bake-cloth), check `take.manifest["cloth_device"]`,
the build in `take.manifest["engine"]["build"]` and `take.warnings`.
Use `scene.collider` for prescribed obstacles and `pin_targets` for anchor paths.
Guides see moving sheet and solid skins as colliders. In these
mixed takes `cloth_device` lists the surface and groom devices in that order.
Guides can use finite links to prescribed targets or fully pinned vertices
with scheduled release or force and strain limits. Other guide links, hard links, rigid response,
plasticity, hard seams, plastic cages and growing cracks
still run the entire take on the earlier solver.

For standalone hair and solids with attachments see the [mixed example](constraints.md#hair-and-volumetric-attachments). For animated targets, glue, stitches, pressure and joints use the [five scripts](constraints-in-five-examples.md).

Check the operator result and report before saving. On a Python `physika.Error`, read `exc.report["fix"]`. Keep the old take on failure. On success reopen the output with its caches, render a frame after impact and verify only the intended playback is visible. Return the saved file, external paths, preview frames and any approximations or unresolved defects.

[Supported setups](drop-in.md)
