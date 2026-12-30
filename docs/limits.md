# What it can't do

What we refuse, what we do worse than Blender, and what isn't there yet, for [cloth](cloth.md), [soft bodies](soft-body.md) and [hair](hair.md)
in Blender, and [one thing about smoke on a Mac](#smoke-and-fire-on-a-mac). When the button refuses something it says so in words and changes nothing. What it doesn't say is what you
should read here.

## Where Blender's own bake is the better choice

* **Small scenes.** Below about a thousand points Blender can be done sooner: a kerchief of 300 points, for one. Where a small
  fault doesn't matter it is quicker for cushions and pillows, too.
* **Small cloth on a Mac.** Under some 4,000 points Blender is mostly done sooner there, often several times.
* **Cushions sewn from two flat pieces.** Creases can stay in ours where Blender's gets smooth. A pillow with a low Pressure
  goes flat when it falls on an edge, in Blender as well: raise [Pressure](cloth.md#pressure), the panel suggests how far.
* **Computers without a [supported card](cloth.md#which-computer-it-needs).** AMD and Intel graphics and Intel Macs can't compute it at all.
* **What is refused below**, if you need it.

## Cloth that looks wrong without a word

* **Repeating a cloth bake on a Mac can give a slightly different result.** On an M5 Max, a sheet landing
  on a block differed in 3 of 1,659 repeats, by at most 0.0015 mm at the second frame. In a separate test with
  cloth squeezed between two surfaces, the difference reached 38 mm in six steps. We have seen
  that much only in this tight test. Keep the baked cache if you need exactly the same motion.
* **Coarse meshes hang too stiff.** Once faces are larger than about 2 cm, cotton stands off where real cotton droops: with 3 cm
  faces clearly so. Set **Finer Cloth**. The panel speaks up only when a mesh is so coarse that folds look angular.
* **A round cloth can hang in eight shallow folds** over a round support, even with faces about 1 cm across.
  The alternating diagonals that help square tablecloths hang evenly can favour this pattern. Try **Finer Cloth** at 1 and bake again.
  On a very fine grid the edge can keep fluttering on an NVIDIA card. For a 30 cm circle we saw this with 16,000 points.
  Try about 4,000 points if the edge won't settle.
* **Two opposite corners of a tablecloth can hang wider than the others.** On a flat rectangular grid of quads Physika now alternates the
  diagonals when you bake. It leaves the cut alone on a shared mesh, on a shaped sheet and where shape keys or a modifier before Cloth
  can change the surface. If the corners still hang unevenly, try **Face → Poke Faces** in Edit Mode on a copy. That makes four triangles
  of each quad and takes longer to bake.
* **An open coat or jacket can slip down to the arms.** Keep a strip of fabric over each shoulder. Cut a hole for the neck instead of
  cutting straight across the top of the garment. Fit the collar close to the neck and leave room for the shirt under the jacket.
  Check the fit on the first frame. Friction can only hold cloth where it touches.
* **A fold at the armpit can cut through itself** on the thick side of a coat. Turn off **Solidify** to see whether the cloth itself is clear.
  If it is, reduce **Thickness** in Solidify and bake again. Leave space between the arm and the chest in the starting pose.
* **A shirt sewn around a person can catch below the shoulders or leave the sleeves hanging down.** Start the panels close to the body,
  clear of the skin, with the shoulder seams above the shoulders. Join matching points with loose edges and turn on **Shape → Sewing**.
  If the seams stay open, check [Max Sewing Force](cloth.md#sewing).
* **Trouser legs can bunch up as the knees lift**, even when the waistband stays put. After remeshing, check that the inner legs are
  separate all the way up to the crotch. If they joined, make the two legs separately and sew them together only above the crotch.
  For a loose waist, assign just the waistband to the **Shrink** vertex group. Leave the base shrink at zero and raise the maximum a little.
* **Soft, flowing fabrics** such as viscose or thin silk hang a little stiffer than real ones, on fine meshes as well.
* **Creases don't stay.** Trousers are smooth again after sitting, and nothing can be ironed in.
* **A body that folds onto itself**, as at the hip, the elbow or the knee, can press cloth so hard that it goes into the body there. Of our 61 test scenes two show
  it: a pleated skirt when its wearer sits down, up to 8 mm deep, and pyjama trousers in a deep squat, behind the knees. There the waistband also slips
  a few centimetres off its pins. It doesn't go through itself. Leave some room between the parts of the body.
* **Small jagged teeth where layers touch**, a few millimetres high, on a mesh of quads: the cloth beside them shows through, though it was computed without going through
  itself. It takes quads that are folded sharply, or are concave, on the first frame, as cutting with Boolean often leaves. With a few of them small teeth can stay at those
  few; with many, anywhere in the cloth. Make the cloth triangles before you bake: a **Triangulate** modifier in front of Cloth, or Ctrl T in Edit Mode. Its **Quad Method** matters. Cloth cut with Boolean, or with other concave quads: **Shortest Diagonal**, as
  the modifier comes, or **Beauty**. Fixed can fold a concave quad over, and then the bake can stop. A cushion sewn from two sides: **Fixed**, as the others can drop a
  triangle at a corner, and a cushion that isn't closed loses its firmness.
* **An OBJ export can show skin poking through a fold that looks fine in Blender.** The **Export Triangulated Mesh** option
  can split quads along other diagonals. Keep **Apply Modifiers** on and leave **Physika Triangulate** enabled if the bake added it.
  If a short bake still has quads, try a **Triangulate** modifier immediately after Cloth with **Quad Method** set to **Fixed**.
  Check the folds before exporting, especially if the starting mesh has concave faces.
* **The timeline plays more slowly after a bake** if the cloth got a [Physika Triangulate](cloth.md#blenders-settings) modifier, as cloth with sharp folds does: on a mesh of 10,000 points 9 ms a frame for .2, on 90,000 84 ms for 1.5. Switch the
  modifier's display in the viewport off while you work. Then folds can show teeth there, but rendering still uses it.
  There is one for all caches of an object. If you keep two bakes of a cloth with concave faces, as cutting with Boolean leaves them, a few faces of one bake can be drawn along the wrong diagonal.
* **A Solidify that you add or make thicker after the bake** isn't looked at: bake again, or a sharp fold can show small teeth on its other side.
* **Two Solidify behind each other, or one whose thickness is painted, clamped or keyed**, or in Complex mode or with High Quality Normals, or behind cloth that can tear: in a sharp fold a single face of a side can be cut along the other diagonal than it was computed. A small dent
  then sits a few millimetres elsewhere. A **Triangulate** modifier between Cloth and Solidify, with **Quad Method** on Fixed, prevents it.
* **Cloth cut with Boolean** is mended before it is computed: points next to nothing apart become one, and very thin triangles are cut anew. In a place that is curved some can stay. One of
  our tests, a gown cut with spheres, is inexact in nearly every frame for it and takes some five times as long as the gown cut with cubes. The panel says so.
* **Cloth that starts deep in the edge of a thin board**, such as a curtain whose folds go through the window sill, may stay
  caught there, and then every frame is slow. The panel says so from the first frames on, and again after the bake. If nothing holds the cloth and a part of it is
  inside the board, the bake is refused. **Several deep folds through a thin table top or shelf can also pull the whole cloth to the other side,** and nothing says so: a tablecloth of ours, with three folds of 10 cm through the top, ended up under its table. Look at the first frame, and move the two apart before you bake.
* **Far from the origin**, beyond some 2 km, positions in Blender are too coarse for cloth that lies this close: it can cut a body by hundredths of a millimetre.
  Move the scene to the origin.
* **Cushions** whose narrow sides are cut as often as their wide ones come out fuller than in Blender, where all those points hold the rim down.
  Lower [Pressure](cloth.md#pressure). A flag with a finely cut hem flies higher for the same reason: lower the wind.
* **Wind** isn't held back by a cloth that is computed together with others. A body, or cloth that is baked already, does that.
  Wind inside a collection that is shown as an instance isn't met.
* **What is hidden by its monitor switch at the frame where the timeline stands** when you press Bake isn't met in the whole bake, also when keyframes show it at other frames. So put the timeline on the first frame before you bake. To meet a body
  only for a while, key **Collision** in the Collision panel instead.
* **Long bakes** with heavy bodies keep much memory until you close the file.

## What is refused for cloth, although Blender bakes it

| Refused | Instead |
| --- | --- |
| Pressure with a Vertex Group | Clear the group, or make the part that is blown up an object of its own |
| Fluid Density under Pressure | Set it to 0 |
| Two cloths that shall meet but have different cache frames, Speed Multiplier or Collision Collections | Give them the same, or bake one after the other |
| Several cloths together whose Collision is switched by keyframes | Clear the keyframes. On bodies they work |
| A modifier in front of Cloth that changes the number of points on the way, for example Build | Move it behind Cloth |
| Disk Cache, or Compute while Playing, in a file without a name | Save it |
| More than a million points | A coarser mesh, and Subdivision Surface behind Cloth |
| Compute while Playing together with Time Stretching | Bake |

Not read at all: the **Cloth Dynamics** node asset of Blender 5.2, and simulation zones of your own. Add a Cloth modifier.

Cloth doesn't push rigid bodies, hair or anything else that isn't cloth or a soft body.

## Soft bodies

They are still changing. As it stands today:

* **What has an inside is a solid here**, not a net of springs. It keeps its volume and can look firmer or softer than in Blender at the
  same settings. **Material Model → Springs** gives the net.
* **A net or rope that swings fast comes to rest too soon on a graphics card**, also with every damping at 0. A square net held at its rim, with 6 swings a second, went from 37 mm to less than 1 in five seconds;
  on the processor from 43 to 10, in Blender with 5 swings a second from 46 to 13. With 4 swings a second it was 89 to 12, on the processor 96 to 38. Solids swing alike on both.
* **Thin solids with large faces** bend far too little: straps, boards, bars. [Cut them finer](soft-body.md#the-first-bake) before you bake, until the faces are
  no longer than half the thickness.
* **Thin solids as stiff as plastic**, a strap of a few millimetres for one, don't settle on a graphics card: the bake takes minutes, the
  strap bends far too little, and nearly every frame counts as not exact. Lower the **Stiffness**: at 50,000,000 Pa, about that of leather, our straps
  of 2 and 3 mm hung right, with faces about as long as the strap is thick. One of 1 mm still didn't settle. For such thin ones use Cloth on a flat mesh, which took seconds for leather, though it hangs a little differently.
* **Parts of one solid that lie nearly on each other**, closed lips for one, hold each other off, but such a body takes several times longer
  to bake. Violent shaking can still push them through each other for a few frames. If they touch as drawn, they sink into each other: leave
  a gap of a tenth of a millimetre.
* **Very thin parts**, fins or ears of a few millimetres on a large body, can end a bake with the words "This can't be solved here",
  or take very long. Make them thicker, or choose Springs.
* **A soft body forced through a gap** much narrower than itself can keep small dents.
* **Plasticity** isn't there: a dent goes back. The panel says so.
* **Tearing** isn't there. The attributes `physika_strength` and `physika_break_force` are refused.
* **Mass and Spring groups** count as their mean in a solid. It is alike all through. In a net they work as in Blender.
* **Texts, curves and surfaces** can't be baked as they are. **Convert to Mesh** in the Soft Body panel makes a mesh of them and keeps the settings. **Lattices** can't be
  baked at all; use Blender's own Bake.
* **Very many edges at one point** together with Bending are refused, from 20 million springs on.

## Hair

Hair is a preview. How it moves and what its settings mean can still change. If macOS interrupts work on the
graphics card, Physika retries that frame once in smaller batches. If the retry fails, the bake stops and
reports the error. [What else to know about hair](hair.md#known-limits)

**Hair can still poke through skin or clothing.** A fast tail can clip the body. Blender draws children after the
guides have moved, so children can poke through even without a warning. If the bake says **Hair caught**, check
the frame it names. [What to check before baking again](hair.md#keeping-hair-clear-of-skin-and-clothing)

**Hair can move late in a still shot.** A long lock can slide off a shoulder seconds after a turn. Fur pinched in a
skin fold or hair caught under headphones can flick or slide while the body is still. Leave time before a hold and
check close-ups through the end. [Settling and other limits](hair.md#known-limits)

**For particle hair, choose Disk Cache before you bake.** Turning it on after the bake can leave the hair standing still, in the same session and when you open the file again.

## Bakes that can be gone after you close the file

In 0.4.0 and 0.4.1, a cloth or soft body could lose a bake if you made three or more caches on one object before the first save, or renamed a cache during the bake or before that save.
From 0.4.2, saving the file keeps each of these bakes. If a bake is already missing from an older file, bake it again.

Until the first save, the cache shows the temporary name `physika`. A name you give it appears when you save.
With **Disk Cache** on, choose the name before you bake. A change while the bake runs is ignored so the frames go to the original files.

## Blender can crash beside rigid bodies

**Save before you bake** cloth, a soft body or hair in a scene that has a rigid body, active or passive, with Collision or with a shape that changes. Blender can crash then while the bake begins, in 4.5 as well as in 5.2, and what isn't saved is lost.
The fault is Blender's own: it rebuilds its rigid body world without waiting for the mesh of the body, and crashes there without Physika, too. During our bakes it happens more often. In our tests with one small active body it was about one bake of cloth or a soft body in 200 in Blender 5.2, and one of particle hair in 45 in Blender 4.5. Physika 0.4.0 has it, too.

Joints and a busy machine can make the crash much more frequent. On an M2 Mac running several Blenders at once, 7 of 8 sessions baking a sheet beside jointed bodies crashed within 10 rounds even with **Source** set to **Base**, and all 8 sessions without a bake finished (Blender 4.5.18 and 5.2.1, Physika 0.4.2 and 0.5.0).

**Look at your rigid bodies after the bake, also when nothing crashed.** The same fault can leave a body without its collision shape for a moment. Then it moves differently, and so does what it touches, without a word. In a hard test, a stack of boxes and a ball on a slope beside hair in Blender 4.5,
that was so in 38 of 542 bakes, and one box was up to 30 cm off.

Baking the rigid bodies first doesn't prevent the crash. Set **Source** to **Base** on every rigid body, active and passive, in Physics Properties → Rigid Body → Collisions. Blender shows it for the shapes Convex Hull and Mesh. The collision shape is then that of the mesh without its modifiers and shape keys.
It doesn't rule the crash out, as Blender still reads the size of every body: beside one falling box there was none in 120 runs of 12 bakes each, of cloth in 5.2 and of hair in 4.5, but in a test with many such scenes 2 of 15 Blenders crashed on a Mac.
In a short M2 repeat with the jointed scene and Physika 0.5.0, **Base** had fewer crashes than **Deform** in Blender 4.5.18 (0 of 2 sessions versus 1 of 2) and the same count in Blender 5.2.1 (1 of 2 each).
To rule it out, start Blender with `--debug-depsgraph-no-threads` for the bake. That is slower. We are working on a way that needs nothing from you.

## Blender can crash when clearing a scene with a rigid body joint

**Save first** if your scene has a rigid body joint, because Blender 4.5 and 5.2 can crash while clearing the scene on Open, New, Undo or Quit. A Fixed joint on one of two rigid bodies can trigger the crash even without Physika.
In our two-cube test with freed memory overwritten, Blender crashed in 0 of 6 runs with the joint's Empty named **Anchor**, which sorted before both bodies, and in 5 of 6 with the same Empty named **Z**.

## Blender 4.5 can crash with two or more particle systems

In Blender 4.5, two particle systems can try to rebuild the same object list at once and crash Blender. This can happen with emitters or hair. As a workaround, Physika 0.4.2 asks Blender to prepare the list before advancing the frame during a bake. Save first.

A script that creates a collection and then sets a frame can still trigger this crash in 4.5. Starting Blender with `--debug-depsgraph-no-threads` helps. Blender 5.2 fixes this problem.

<a id="rigid-bodies-can-stand-still-during-a-bake"></a>

## Rigid bodies can stand still in renders

**Bake the rigid bodies before you render.** An unbaked body can stand still in the pictures, even if you
have played the timeline. From 0.5.0, Physika steps through skipped frames to pick up the rigid bodies' motion during
a cloth, soft body, hair or particle bake. The [crash beside rigid bodies](#blender-can-crash-beside-rigid-bodies) can still happen.

## Rigid bodies in bakes of 0.4.0

**Bake anew what you baked with Physika 0.4.0 beside a rigid body that has a modifier behind its Collision,** a Bevel for example, and hair on a rigid body. While 0.4.0 bakes cloth, a soft body or hair, such a body can be thrown away from where Blender shows it, by more than a metre in our test, and nothing says so.
0.4.1 mends that. If you stay with 0.4.0, put Collision last among the modifiers of every rigid body. That doesn't help hair that grows on a rigid body: use 0.4.1 or later for that.

**Two scenes that share the same rigid bodies** can crash Blender 5.2, or make 4.5 hang when you quit, as soon as a body has changed and both have been played. That happens without Physika, too, and a bake beside such a body with a modifier behind Collision counts as such a change;
in 4.5 bakes of 0.4.0 happened to get past it. Save first, or give each scene bodies of its own.

## What Clear and a new bake delete besides Physika's own

`v.clear()` and the **Clear** button delete the rigid body bake of the scene also if Blender made it and not Physika: in the file the two look the same.
A [liquid study](liquid-study.md) by `v.bake_liquid` goes with the scene's other liquid on Clear, and with every `v.bake()`. Keep it in a scene or a file of its own.
If the source of a liquid has a bake of its own, as a cloth or an emitter of particles, that goes too when you clear the first frame of the liquid, selected or by `v.clear(obj)`. Any other frame takes the liquid alone.

## Smoke and fire on a Mac

If several programs compute on the Mac's graphics at once, the graphics can hang, or the system resets them, during a bake of smoke, fire or dust. We saw it once in our tests of 0.4.0, on an M2 Pro with five other
programs of ours beside it, and don't know the cause yet. The screen may stand still for a moment. The bake is made to go on by itself then, from about a minute
back, or further where saving takes long. The panel says so until the next new frame, and a warning at the end repeats it. A Fluid domain bakes without a panel, so there only the warning comes. We have tried that only with errors that we made up, where every frame came out the same as without them, and never with a real hang. If the graphics hang a second time in one bake, it ends with **The Mac's graphics stopped answering**, and its frames are lost. Close other bakes and programs that use the graphics heavily, then bake again.

## Tears

A tear runs along the edges of the mesh, and only along those that you marked. [How to tear cloth](tearing.md)

Found something that isn't here? [Open an issue](https://github.com/voyager-so/physika/issues) with the .blend.
