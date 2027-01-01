# Benchmarks

[Water](#liquid-against-mantaflow) uses 0.6 development builds on different
machines. [Cloth](#cloth-against-blender) and [soft bodies](#soft-bodies-against-blender)
use the 0.4 solvers from December 2026. The other timings come from 0.3.0.

Times exclude rendering. In the older comparisons both solvers ran on
the same host. Some used development builds of Blender 5.2.1. A ratio of
2× means Physika took half the native bake time. See the
[short scenes](#default-scenes) for the cost of starting a bake.

## Cloth against Blender

61 scenes, made to be hard and different from each other: clothes on people who walk, dance, squat and sit down, capes, curtains, towels, flags, cushions,
300 to 62,000 points, thin blades, spikes, a ball at 25 m/s, badly built meshes. They are ours, not a sample of what people make, and a
scene of yours can come out otherwise.

**The computers.** Physika: one NVIDIA L4. Blender 5.2.1: the 8 threads (4 cores) of an AMD EPYC 7R13 in the same machine. One bake
at a time, from the button to the last frame, not the first bake after installing. We looked for Blender's careful settings on a busy server, with 4 threads. All times were taken alone on the first machine.

**The same file, one press of each program's button.** We made each scene once, with Blender's own cloth settings, and baked it in both programs without
changing anything. The settings are not Blender's defaults but ones we thought fair to it: Self Collision on in 59 scenes, Quality Steps mostly 6 to 8 (its default is 5), collision
Quality 3 or 4 (2), distances mostly 4 to 6 mm (15). At its defaults, with Self Collision on, Blender is clean in 8, and ours
of the same files in 58, all but the same three as below. Ours reads the same file and asks for nothing more, except in the scene that tears, where Tear Strength is set.

**Four of our files were wrong for Blender, and that was our fault.** In them one cloth is the Collision body of another and faces away from it: a jacket over a T-shirt, in two cuts, two sheets on a tray, and five towels on a heap. Blender's
Collision is Single Sided by default and minds that, ours doesn't. So we switched Single Sided off on those cloths and baked Blender's side again. The numbers here are the new ones. The towels became clean, at quality 15; the other three
aren't at any of 24 settings. Ours moves the same to the last bit either way. All other bodies in the 61 files face the right way.

**What clean means.** After the first frame the cloth never goes through itself. Into a body it goes no deeper than a tenth of a face, and cuts it in no more
than half of the frames: *shallow cuts pass, for both programs*. And nothing is pulled to more than four times its length. It says nothing about how the folds look.

| | Scenes |
| --- | ---: |
| Physika clean, one bake | 58 of 61 |
| Blender clean, one bake of the same file | 17 of 61 |
| Blender clean with the best of up to 8 usual settings | 30 of 61 |
| Blender clean with the best of up to 47 settings, chosen with care | 42 of 61 |

**The usual settings** are quality 5, 8, 15 and 25, with the scene's own distances and with distances fitted to its mesh.

**With care** means what somebody does who knows Blender's cloth and has the time. Where no usual setting was clean we changed its weight, distances, friction and quality:

* *Vertex Mass.* The weight decides more than anything else. Blender's presets weigh every point the same whatever the mesh, in these scenes 1,200 to 21,000 times what the fabric
  weighs. We tried the preset's, a tenth, a hundredth and the fabric's true weight, with air, bending and pressure lowered by as much. For times the weight stays where there is wind: a lighter flag is another flag.
* *Distances* of 1 and 2 mm and a sixth of a face, up to 6 mm. *Friction* 5 and 25. The mesh cut into triangles first, and separate sheets joined to one object.
* *Quality* 8, 15 and 25, with collision Quality 4, 6 and 10. Then one try each at 40 and 80, with collision Quality 10 and 20, at the best weight and distance found.

**Light cloth hangs in Blender.** At the fabric's true weight most falling cloth sinks so slowly that it never arrives. A cloth that touches nothing has no faults,
so we don't count it as clean: it has to get as deep as it does in ours, in at most a quarter more time than Blender's own free fall takes. That is 1.32 times the
real one at 24 frames a second, at the preset's weight too, and we don't hold it against Blender.

**What it takes.** Of the 42 scenes 17 are clean at the first try, 13 more within five. The other 12 took 12 to 46 tries, about 22 in the middle one. In the 19 that are left we found none, which
says how far we looked, not what Blender can do: some of the large ones had fewer tries, because each takes many minutes.
In one of them, the ball at 25 m/s into a hanging sheet, Blender holds the ball at quality 80. The sheet then touches itself in a single frame.

**The number of threads can change Blender's result.** Of the 42 scenes 30 were counted with 8 threads, the 12 that needed care with 4. We baked 36 careful settings again with 8, and five of them weren't clean any more. For three
of those scenes a usual setting is. For the other two, the curtain that is drawn together and the hood on a nodding head, we have none that is clean with 8 threads.

**Clean isn't yet right.** We also looked at three frames of the clean bakes, for the table below from two cameras. These are our own eyes.

* *Ours* is clean but not what the scene is meant to show in six: the long coat slips off the shoulders (with care Blender's stays on), the sewn shirt slides to the hips, one pair of running trousers bunches up into shorts, a jacket slides
  down to the arms, five towels lie like boards, and the leaves in the vortex are hardly stirred.
* *Blender's*, at the clean setting we looked at, in seven: the towel on the peg stays a stiff board, the robe of uneven triangles shrivels and slides down, the leaves are hardly stirred,
  the parachute doesn't open, the sheet that should tear stretches instead, the mirrored cloth slides off, and the cloth on the spikes creeps off their tips.

**Ours isn't clean in three.** When a [person sits down in a pleated skirt](limits.md#cloth-that-looks-wrong-without-a-word) the cloth goes up to 8 mm into the creases of the
body, when somebody squats in pyjama trousers it cuts the body behind the knees and the waistband slips, and a stray point without any face lies inside the ball for
two frames. In that last one Blender is clean with care, and with its default settings, too.

### How long it takes

**In our tests ours was done sooner in 34 of 40 scenes, and is typically 1.6 times as fast.** *Typically* means the middle scene: half of them gain more, half less, and some lose. On one NVIDIA L4, against Blender on 8 threads (4 cores) of an AMD EPYC 7R13. For each scene
we took the quickest of all settings, usual and careful, that is clean in the very bake we timed. Each program alone, the middle of three runs. The time somebody spends on finding the setting isn't in it.

| Points | Scenes | Blender's time against ours, middle scene | From, to | Blender quicker in |
| --- | ---: | ---: | --- | ---: |
| under 2,000 | 13 | 1.4× | 0.3× to 3.9× | 3 |
| 2,000 to 5,000 | 17 | 2.1× | 0.8× to 19× | 2 |
| over 5,000 | 10 | 4.2× | 1.5× to 31× | 0 |

The far ends of these ranges are single scenes and not typical: the robe was baked once in Blender and looks wrong there, the running cape needs quality 80.

**What gains:** cloth that Blender needs many steps for. In nine scenes the quickest clean setting we found has quality 15, 25 or 80: clothes on people, a blanket, a folded napkin, a pillow, towels, spikes. There ours gains
most, from 3.3 times for the T-shirt upwards. In the other 31 quality 5 or 8 is enough, and the middle one is 1.5 times. **What doesn't:** small cloth that touches little. A kerchief of 300 points is done four times as quick in Blender.

**A quicker processor makes the lead smaller.** An Apple M2 Pro took .60 of the EPYC's time for earlier bakes of Blender's. *Calculated from that, not measured:* against such a processor the
middle scene would be about level on the L4, and Blender would be sooner in 20 of the 40. A quicker card would help ours.

*Look* says which one looks better to us: 25 are alike, 10 are better in ours, 5 in Blender's: its coat stays on the shoulders, its blanket sags in
soft folds where ours is stretched flat between knee and floor, its pillows stay plumper,
and its towels give a little where they lie on each other.

| Scene | Points | Physika, s | Blender, s | Blender's time against ours | Blender's quality, distances and what else | Look |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Kerchief of 300 points over a bottle | 306 | 1.9 | 0.5 | 0.3× | 5, 2 mm, 1/10 of the weight, triangles | alike |
| Sheet pulled apart along a marked line | 1,722 | 4.1 | 2.9 | 0.7× | 8, 2 mm, triangles | ours |
| Cloth that stands 4.7 km from the origin | 2,025 | 4.5 | 3.5 | 0.8× | 5, 4.5 mm, 1/10 of the weight, triangles | alike |
| Unevenly scaled cloth on a moving parent | 2,025 | 5.6 | 4.4 | 0.8× | 5, 6 mm, 1/10 of the weight, triangles | ours |
| Drape of long, narrow faces | 1,449 | 2.8 | 2.5 | 0.9× | 5, 2 mm, triangles | alike |
| Parachute with its lines | 997 | 1.6 | 1.6 | 1.0× | 5, fitted distances | ours |
| Plane on a ball, every setting as it comes | 1,681 | 5.7 | 6.4 | 1.1× | 8, 6 mm, 1/10 of the weight, triangles | alike |
| Cloth with a stray point and a loose edge over a ball | 1,685 | 4.4 | 5.1 | 1.2× | 8, 5.8 mm, 1/10 of the weight, triangles | alike |
| Cloth on a cube | 2,601 | 4.4 | 5.3 | 1.2× | the scene as set † | alike |
| Mesh of quads, triangles and n-gons over a ball | 2,401 | 5.8 | 7.4 | 1.3× | 8, 5.9 mm, triangles | alike |
| Flag in gusts | 2,257 | 6.6 | 8.8 | 1.3× | 8, 2 mm, triangles | alike |
| Forty leaves in a vortex | 1,960 | 3.6 | 5.1 | 1.4× | 5, fitted distances † | alike |
| Cloth that heeds one ball and not the other | 2,501 | 3.3 | 4.8 | 1.4× | 8, 5 mm, triangles | alike |
| Canvas 60 m wide over two houses | 7,371 | 7.3 | 10.6 | 1.5× | 5, fitted distances | ours |
| Ribbon on a stick | 1,326 | 2.9 | 4.3 | 1.5× | 8, 2 mm, triangles | alike |
| Sail 14 m high | 1,891 | 2.2 | 3.3 | 1.5× | 5, 6 mm, triangles | alike |
| Heavy ball on a trampoline | 1,944 | 3.1 | 4.7 | 1.5× | 8, 1 mm, 1/10 of the weight, triangles | alike |
| Mirrored cloth that was never merged | 2,450 | 3.9 | 6.0 | 1.5× | 8, 4.9 mm, 1/10 of the weight, triangles | ours |
| Scarf, the head turns | 1,551 | 5.0 | 8.0 | 1.6× | 8, 2 mm, 1/10 of the weight, triangles | alike |
| Four pillows fall on each other | 2,600 | 6.1 | 9.8 | 1.6× | 8, 2 mm, 1/100 of the weight, triangles, joined | Blender's |
| Rubber sheet, stretched, hit by a ball | 1,581 | 1.6 | 2.7 | 1.7× | 8, 3.3 mm, triangles | alike |
| Towel swings on a peg | 3,285 | 3.8 | 7.8 | 2.0× | 5, 2 mm, triangles | ours |
| Light curtain in a draught | 6,561 | 6.2 | 13.0 | 2.1× | 5, 2 mm, triangles | alike |
| Cloth slides off a rail, 60 fps, half speed | 3,111 | 3.1 | 7.1 | 2.3× | 5, 3.3 mm, triangles | alike |
| Closed shell 1 cm thick over a ball | 4,050 | 10.5 | 25.1 | 2.4× | 8, 5.3 mm, triangles | alike |
| Crumpled cloth unfolds to its rest shape | 2,601 | 1.8 | 4.4 | 2.4× | 5, 3.3 mm, triangles | ours |
| Cape whose pins fade out | 3,111 | 2.5 | 6.8 | 2.7× | 5, 3.7 mm, triangles | alike |
| Banner 8 m wide in side wind | 3,751 | 2.4 | 6.5 | 2.7× | 5, fitted distances | alike |
| T-shirt, a walk | 5,392 | 12.0 | 39.7 | 3.3× | 15, 2 mm, triangles | alike |
| Two blocks grab a hanging cloth | 3,621 | 2.6 | 9.5 | 3.7× | 8, 1 mm, 1/10 of the weight | alike |
| Cloth on a round table | 9,409 | 7.7 | 28.9 | 3.8× | 8, 3 mm, triangles | alike |
| Pillow falls on the edge of a bench | 1,354 | 6.0 | 23.1 | 3.9× | 25, fitted distances | Blender's |
| Long leather coat, open in front | 8,228 | 12.9 | 51.7 | 4.0× | 15, 2.6 mm, 1/10 of the weight, triangles | Blender's |
| Sheet over a mattress and two pillows | 19,781 | 15.3 | 66.9 | 4.4× | 8, fitted distances | alike |
| Napkin folded over by its corner | 3,249 | 5.1 | 30.1 | 5.9× | 15, 2 mm, triangles | ours |
| Heavy blanket on somebody who turns over | 8,585 | 7.5 | 84.2 | 11.3× | 15, the scene's distances | Blender's |
| Cape held at the neck, a run | 3,477 | 6.6 | 125.7 | 19.1× | 80, 2.5 mm, triangles | alike |
| Five towels fall on a heap | 9,225 | 9.4 | 221.0 | 23.5× | 15, fitted distances, Single Sided off | Blender's |
| Cloth falls on sharp spikes | 5,041 | 4.3 | 120.2 | 27.8× | 80, 3.6 mm, 3/100 of the weight, triangles | ours |
| Wide robe of uneven triangles | 18,280 | 22.7 | 699.9 | 30.8× | 25, fitted distances † | ours |

† One run of Blender's, for the robe one of ours as well. A distance in mm means a careful setting, *triangles* that the mesh was cut into triangles first, *joined* that separate pieces were made one object.

In one scene of the table, the cloth with a stray point, ours isn't clean, see above.

**Left out are 21 scenes:** the 19 in which we found no clean setting of Blender's, and the two that are clean only with 4 threads. Ours takes between 3.5 and 74 seconds for those, 10 in the middle one.
The two slowest have 23,000 and 62,000 points.

### On a Mac

**Small cloth takes longer than Blender's.** We timed 29 of the 30 scenes that Blender does cleanly at a usual setting, all but the five towels, on an Apple M2 Pro with 10 cores and 16 GB, both programs on
this same Mac. Of the 21 with fewer than about 4,000 points ours took longer in 18, and three times as long or more in six. A kerchief of 300 points took us 4.3 s and Blender .4.
Careful settings would make Blender quicker still. For larger cloth we have no fair comparison on a Mac yet.

## Soft bodies against Blender

59 scenes, made to be hard and different from each other: jelly on a plate, balls, dice, letters, a pillow, a mattress, a tyre, gummy bears, ropes, a belly
and ears on a character, a press, a rolling pin, badly built meshes, 20 to 41,000 points. They are ours, not a sample of what people make, and a scene of
yours can come out otherwise. This is about how it looks and holds, not about time: we haven't measured times that can be compared.

**The same file, one press each.** Blender 5.2.1 bakes its Soft Body, then Physika bakes the same modifier with the same values.

| | Scenes |
| --- | ---: |
| Physika better | 41 of 59 |
| Both alike | 18 of 59 |
| Blender better | 0 of 59 |

* *The values in these files are ours, not Blender's defaults.* In 35 of them Goal is off, Pull and Push are .9, Bending is 1, Damping 5 and Stiff Quads on, much as
  [our own guide](soft-body.md#the-first-bake) says for something that holds its shape. One scene is all default, and two have only Goal off. Both programs read the same values.
* *In four of the 41 we stopped Blender* after 15 to 45 minutes: three words that pile up, a chain of six rings, a hundred balls in a box, five dice.
* What goes wrong in Blender's is mostly that a body collapses and lies there flat, or sinks into what it lands on.

**With other settings, found scene by scene, Blender gets as good a result in most of them.** Somebody who knows Blender doesn't leave it at one press. So we baked each scene
with three firmer and finer settings of its Soft Body, and 47 of them with 3 to some 40 more, nearly all with its Cloth instead: Internal Springs or Pressure, the body's true weight, the pace
of falling put right, and in some the mesh cleaned first. We stopped a bake after 15 to 45 minutes, and took the best one for each scene. Ours is the same single press as above.

| | Scenes |
| --- | ---: |
| Physika better | 4 of 59 |
| Both alike | 50 of 59 |
| Blender better | 5 of 59 |

So what one press of ours saves you is mostly the search, not a result that Blender can't reach. We searched hardest where ours was ahead, and there may be better settings of
Blender's that we missed.

**The four where we found nothing as good:** a ball that rolls down a ramp (Blender's gets dents or falls to pieces), 3D text that was never cleaned (letters stand in each other or fly off),
a long tongue (it hangs stiff or kinks at the root), sweets of 2 cm at their true size (they fly off the saucer).

**The five where Blender's is better:**

* *The belly of a character that walks.* Ours gets a crease low on the belly. Blender's Cloth stays smooth there, though it hardly moves.
* *A ball pushed through too narrow a hole.* Both get through. Ours keeps small dents, Blender's Cloth with Pressure is round again.
* *A balloon on its string in gusts of wind.* Ours is drawn out at the neck, its longest edges to more than twice their length, and stays so. With a firmer Soft Body Blender's stays round.
* *Letters that fall and lie about.* The mesh cuts into itself from the start. In ours it still does at the end, by up to 8 mm on the way. In Blender's Cloth it comes apart.
* *A toy on a scaled parent, two kilometres from the origin.* Here, too, the mesh cuts into itself from the start, and does so to the end in both. In ours
  it is deep in nearly every frame, up to 11 mm, in Blender's Cloth only in some. By eye the two are alike.

### If you stay with Blender: soft bodies that hold

For a closed body that is hit, pressed or squeezed this did best, in Blender alone. Take **Cloth**, not Soft Body:

| Where | Setting |
| --- | --- |
| Cloth | Quality Steps 40, or 80 if something moves fast. Speed Multiplier 1.32 at 24 fps, or else 31.6 divided by your frame rate: at 1 it falls too slowly |
| Physical Properties | Vertex Mass: the weight of the whole body divided by its number of points. Air Viscosity 0 |
| Stiffness, Damping | Tension, Compression and Shear 80, Bending 5. Damping 0 |
| Internal Springs | Off |
| Pressure | On, Pressure 0, Pressure Scale 300. If it sinks together, 3,000 |
| Collisions | Quality 10 to 40, Distance 2 to 5 mm |
| The other object's Collision | Thickness Outer 2 to 10 mm, Friction 20. Its faces have to look outward: Single Sided is on, and a plate turned inside out lets things in |

**Too few steps are the commonest fault.** At Quality 10 a hammer at 18 m/s passes through a block of jelly and leaves no dent, at 40 the block takes the blow and stands up again.
The recipe isn't for everything: a thin mat blows up like a cushion, things that also have to heed themselves can fly apart, and the ball on the ramp fell to pieces with it.

### How we judged

First by measuring every frame: does a body go through itself, another one or the floor, does it keep its volume and its length, does it fall at the right pace, is
one lost? Then by eye, six frames of each scene side by side. Where the picture clearly said something else it counts, in 13 scenes of each table, for
either side. These are our own eyes, and six frames aren't a whole clip. Ours has faults among the 59 as well: the ball pushed through too narrow a hole
and the one crushed to 2 cm both keep small dents.

In three of our files a plate or a sheet faced away from the body, which Blender minds and ours doesn't. We turned it and baked both sides again; that is what counts here.

There is no such table for hair yet.

## Liquid against Mantaflow

**Seconds per frame**, including simulation, surface mesh, spray, foam,
bubbles and cache writes. A 0.6 development build of Physika ran at
[Standard](water.md#choosing-quality) on an NVIDIA L4 with six AMD EPYC 7R13
CPU threads. Blender 5.2.1 LTS ran Mantaflow on four AMD EPYC 9R14 CPU
threads, eight for the glass. The runs used different shared Linux machines.

| Scene | Cell (mm) | Frames judged | Physika | Mantaflow |
| --- | ---: | --- | ---: | ---: |
| Glass pour | 1.6667 | 5, 32 | 13.41 | 25.06 |
| Ball into pool | 15.625 | 5, 10 | 13.56 | 10.81 |
| Gate | 6.9444 | 8, 18 | 38.29 | 52.82 |
| Boat | 50 | 10, 34 | 4.21 | 6.56 |
| Crates | 24.306 | 14, 20 | 9.21 | 19.68 |
| Mill | 11.806 | 10, 34 | 20.56 | 14.21 |
| River with rocks | 18.75 | 24, 48 | 41.98 | 22.10 |
| Beach | 145.83 | 49, 77 | 11.03 | 10.96 |

Physika baked the glass, gate, boat and crates faster. The beach took about
the same time in both. Blender baked the other three faster. Physika took
about 1.9 times as long on the river over frames 1–48, 1.4 times as long
on the mill and 1.3 times as long on the pool.

**What we matched.** Both used 288 divisions along the longest side, 24 fps
and one metre per Blender unit. We kept the same geometry, starting fill,
inlets, drains, gravity and closed sides. Equal settings can give different
amounts of water. In this setup Blender's river carried less water.

* In the pool, gate, crates and mill, Physika calculated how the water
  moved the bodies. Mantaflow followed those paths with one key per frame.
  Its time excludes making the paths. Motion between keys can differ.
* Mantaflow used FLIP at 0.97, adaptive steps with CFL 2 and 1 to 8 steps
  per frame. The glass used 1 to 4. Its narrow stream is sensitive to that
  limit. Mesh upres was 3, particle radius 2 and secondary upres 1.
  Mantaflow took 10 extra collision samples per frame for the ball and
  4 for the boat.
* We timed frames through the last still. The pool timing ran through
  frame 14. For Physika we added mean simulation time per solved frame
  to mean surface time per output frame.
  Some simulations ran one extra frame for motion blur. Checkpoints,
  restarts, rereading spray history and checks during surface generation
  count. Waiting for a card, transferring files and rendering do not.

**How we judged the pictures.** We used the same camera, light, exposure,
motion blur settings and water materials in Cycles. The crate stills use
the updated surface step. Mantaflow supplied separate
spray, foam and bubble samples without individual drop sizes. We drew one point
per sample with a radius of 0.04885 cell. Physika used its own drop sizes,
films and mist.

AI judges compared two unlabelled stills per scene in four blind
rounds. They looked at stills only. They preferred Physika for the glass,
pool, gate, mill, river and beach in all four rounds. Crates and boat were
even, with two of four votes for each solver. In the boat scene Blender
showed more foam behind the stern and finer ripples. Physika showed a
clearer bow wave.

## Default scenes

These small bakes run from a saved scene to playable output, including
liquid meshing. Each row covers 20 frames with six Blender threads.
The dam and Quick Smoke use 32 divisions. The dam uses mesh scale 3.
Cloth uses a 24 × 24 grid, and its rows are those of an earlier solver.

| Host | Shot | Blender (ms) | Physika immediately after install | After idle warm-up | Reopened and warmed | Second scene |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M2 Pro | Dam | 769.0 | 977.2 | 429.0 | 420.8 | 386.3 |
| M2 Pro | Smoke | 311.1 | 786.3 | 290.0 | 220.6 | 200.1 |
| M2 Pro | Cloth | 55.5 | 299.2 | 36.5 | 33.6 | 29.7 |
| L4 | Dam | 1374.1 | 1465.7 | 511.8 | 501.9 | 508.8 |
| L4 | Smoke | 458.8 | 1507.6 | 274.2 | 271.5 | 270.9 |
| L4 | Cloth | 82.8 | 76.9 | 75.0 | 75.3 | 68.7 |

All columns are milliseconds, medians of two trials per condition. Blender
used Mantaflow or Blender Cloth. The immediate run started without preparation.
For the idle column a separate fresh install prepared the worker before timing.
We reopened that profile in a new Blender session, warmed it again and baked
two scenes in succession. System caches stayed intact.

Physika can prepare the worker while Blender is idle. The headless test
explicitly waited for readiness outside the timer. A blocking script that
never yields to Blender's timers can pay startup on its first bake.
For the L4 smoke shot that distinction changes which solver finishes first.

## Quick Smoke against Mantaflow

For a longer plume we baked an imported Quick Smoke domain over 72 frames
with Mantaflow noise off. Each cell count is the resolution along the
longest side. These are single bakes with an archived native baseline.
The Physika plume stayed lower and more compact in the L4 256-cell comparison.

| Host | Cells | Physika (s) | Mantaflow (s) |
| --- | ---: | ---: | ---: |
| M2 Pro | 128 | 5.79 | 20.30 |
| M2 Pro | 256 | 19.23 | 241.68 |
| L4 | 128 | 3.91 | 42.22 |
| L4 | 256 | 10.22 | 550.85 |

A separate 128-cell test of a later Physika build measured 70.55 ms/frame on
M2 Pro and 37.10 ms/frame on L4, including output. It alternated two Physika
builds over four runs and did not remeasure Mantaflow.

## Reproduce a run

For the rigid [examples](../examples/), run both solvers from the project
root with the extension installed. Use fresh output paths. Compare the
reported seconds and the physical checks at the same frames.

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- avalanche physika --output trial1
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- avalanche blender --output trial2
```

### Avalanche

[Check how many of the 100,000 rocks pass below the terrain.](../examples/avalanche/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#avalanche)

### Domino field

[Check the tilt of the 145,408 tiles.](../examples/dominoes/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#domino-field)

### Supermarket

[Count products that drop before contact.](../examples/supermarket/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#supermarket)

### Strengthened tower

[Compare the pieces that move before the wrecking balls strike.](../examples/tower-split/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#strengthened-tower)

### Bowling

[Count fallen pins at the end of the shot.](../examples/bowling/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#bowling)

### Million dominoes

[Run the branching pattern or its smaller subset.](../examples/million-dominoes/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#million-dominoes)

### Galton board

[Follow 20,032 balls through the pins and into the bins.](../examples/galton/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#galton-board)

### Earthquake

[Check the pier height before the foundation starts moving.](../examples/earthquake/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#earthquake)
