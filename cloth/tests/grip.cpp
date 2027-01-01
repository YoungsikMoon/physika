// SPDX-License-Identifier: MIT OR Apache-2.0
// A sticking spring follows the plate even if the point of contact stands still.
#ifdef TEST_METAL
#include "../src/card/apple.h"
#elif defined(TEST_CUDA)
#include "../src/card/cuda.h"
extern const CardKernels grip_kernels;
#endif
#include "../src/hair/lanes.h"
#define ADD(p, v) __atomic_fetch_add(p, v, __ATOMIC_RELAXED)
#define ADD2(p, a, b) (ADD(p, a), ADD((p) + 1, b))
#include "../src/hair/stages.h"
#include <cstdio>
#include <initializer_list>
#include "../src/hair/groomed.h"
using namespace hair;
#include "grip-step.h"

#if defined(TEST_METAL) || defined(TEST_CUDA)
static card::Card gpu;
#endif

// Every fixture fits one guide. Copy only the arrays
// that it supplies. Run the same step function, then check on the host.
static void run(World w, float (&out)[8], const char *name, void (*step)(const World &)) {
#if defined(TEST_METAL) || defined(TEST_CUDA)
  std::vector<card::Ptr> buffers;
  auto copy = [&](auto *&p, int n) {
    if (!p) return;
    auto at = gpu.room(n * sizeof(*p));
    buffers.push_back(at);
    gpu.up(at, p, n * sizeof(*p));
    p = (std::remove_reference_t<decltype(p)>)at;
  };
  int points = w.count ? *w.count : 2;
  bool same = w.old == w.x;
  int *tally = w.tally;
  copy(w.law, 1), copy(w.off, 1), copy(w.count, 1), copy(w.own, 1), copy(w.mark, 1);
  copy(w.x, 3*points), copy(w.v, 6), copy(w.breeze, 6);
  if (same) w.old = w.x; else copy(w.old, 3*points);
  copy(w.q, 4*points), copy(w.length, points), copy(w.clear, 1), copy(w.lean, 4);
  copy(w.touch, points), copy(w.touchN, points), copy(w.of, 2*w.touches);
  copy(w.grip, 4*w.touches), copy(w.place, TOUCH*w.touches), copy(w.near, NEAR*w.touches);
  int vertices = 0;
  if (w.tri) for (int i = 0; i < 3*w.bodies; i++) if (w.tri[i] >= vertices) vertices = w.tri[i] + 1;
  copy(w.tri, 3*w.bodies), copy(w.rim, w.bodies), copy(w.face, 9*w.bodies);
  copy(w.body0, 3*vertices), copy(w.body1, 3*vertices);
  copy(w.binFirst, 3), copy(w.binTri, w.bodies);
  copy(w.mass, 2), copy(w.weight, 2), copy(w.spots, 2), copy(w.room, 2), copy(w.usual, 2);
  copy(w.target, 6), copy(w.field, 6);
  copy(w.slow, 2), copy(w.slope, 6), copy(w.shear, 6), copy(w.trial, 8), copy(w.force, 6), copy(w.firm, 12);
  copy(w.cell, CELL*w.nx*w.ny*w.nz), copy(w.sum, w.nx ? SUMS*w.nx*w.ny*w.nz : 6);
  copy(w.tally, ROUND_HIGH+1);
  w.work = out, copy(w.work, 8);
#ifdef TEST_METAL
  Dispatch args{w};
  gpu.dispatch(name, 1, &args, sizeof args);
#else
  gpu.launch(name, 1, 1, w);
#endif
  gpu.down(out, (card::Ptr)w.work, sizeof out);
  if (tally) gpu.down(tally, (card::Ptr)w.tally, (ROUND_HIGH+1)*sizeof(int));
  for (auto at : buffers) gpu.free(at);
#else
  w.work = out;
  step(w);
#endif
}

// One fibre rooted in still pile, under half the friction limit. Only
// the load at the free end changes. It must slip when the load exceeds the limit.
static int pile(bool freeRoot) {
  World w{};
  GuideLaw law{};
  w.law = &law, law.rootCondition = freeRoot ? 1 : 0;
  int off = 0, count = 2, spots[] = {0,1};
  float x[] = {.02f,.02f,.015f, .02f,.02f,.025f}, v[6] = {}, air[6] = {};
  float mass[] = {freeRoot ? .5f : 0.f,.5f}, weight[] = {0,1}, force[6] = {}, slow[2] = {};
  float cell[CELL * 125] = {};
  w.nx = w.ny = w.nz = 5, w.cell = cell, w.dx = .01f, w.facing = w.facing0 = {{1,0,0},{0,1,0},{0,0,1}};
  w.lanes = 1, w.off = &off, w.count = &count, w.spots = spots, w.weight = weight, w.mass = mass;
  w.x = x, w.v = v, w.breeze = air, w.slope = force, w.slow = slow, law.cling = 2, law.rub = .3f, w.h = 1.f / 384;
  for (int c = 0; c < 125; c++) cell[CELL * c + 6] = .01f;
  float shear[6] = {}, trial[8] = {}, target[6] = {}, field[6] = {};
  w.target = target, w.field = field;
  w.shear = shear, w.trial = trial, w.touches = 2;
  float old[6], actual[6] = {}, firm[12] = {}, contact[2*TOUCH] = {};
  int first[] = {0,0}, touches[] = {0,2};
  w.old = old, w.force = actual, w.firm = firm, w.touch = first, w.touchN = touches, w.place = contact;
  for (int i = 0; i < 6; ++i) old[i] = x[i];
  contact[3] = contact[TOUCH+3] = -1e30f;
  float out[8] = {};
  run(w, out, "testPile", pileStep);
  if (freeRoot) {
    printf("free root friction %.5f N, limit %.5f N\n", out[3], .3f);
    return !(std::abs(out[3] - .3f) < 1e-5f && std::abs(out[0] - .3f) < 1e-5f);
  }
  printf("gust friction %.5f N, limit %.5f N\n", out[0], .3f);
  printf("pile drift %.4f mm over one second, released at %.2f mm/s\n", 1e3 * out[1], 1e3 * out[2]);
  return !(std::abs(out[0] - .3f) < 1e-5f && std::abs(out[1]) < 1e-6 && out[2] > .04f);
}

// A slow lock translating as one must see its own speed in the grid.
static int translation() {
  World w{};
  int off = 0, count = 2, spots[] = {0,1}, sums[SUMS * 125] = {};
  float x[] = {.02f,.02f,.015f, .02f,.02f,.025f}, v[] = {.001f,0,0, .001f,0,0};
  float room[] = {0,.001f}, usual[] = {0,.01f}, cell[CELL * 125] = {};
  w.nx = w.ny = w.nz = 5, w.cell = cell, w.sum = sums, w.dx = .01f, w.facing = {{1,0,0},{0,1,0},{0,0,1}};
  w.lanes = 1, w.off = &off, w.count = &count, w.spots = spots, w.x = x, w.v = v;
  w.room = room, w.usual = usual, w.common = .01f, w.h = 1.f / 384;
  float out[8] = {};
  run(w, out, "testTranslation", translationStep);
  float speed = out[0];
  printf("grid at 1 mm/s: %.4f mm/s\n", 1e3 * speed);
  return !(std::abs(speed - v[0]) < 1e-6f);
}

// The margin of each face extends past the ridge. Try both windings
// of a garment and the two hits on either side of a sample on a solid.
enum Approach { Across, Under, Returning, FromRim, UnderEdge, RoundedEdge, BesideSheet };
static int margin(bool open, bool reversed, float direction, float height, int samples = 2, int points = 2, Approach approach = Across) {
  World w{};
  int n = open ? samples : 3, off = 0, own = -1, mark = BLOCKED;
  int tri[] = {0,1,2, 1,3,2, 4,5,6}, rim[] = {open ? 8 : 0, open ? 8 : 0, 16 | 8};
  int bins[] = {0,2,2}, faces[] = {0,1,2}, of[] = {0,1,0,1,0,1}, first[] = {0,0,2}, count[] = {0,n,1};
  if (reversed) tri[1] = 2, tri[2] = 1, tri[4] = 2, tri[5] = 3;
  float u = open ? .005f : .5f, top = open ? .001f : 0, z = top + height * (open ? .0000002f : .00002f);
  // A separate sheet one micron to the side wins the nearest query
  // between the hits. The hair never crosses that sheet.
  float body[] = {-u,0,top-u, 0,-u,top, 0,u,top, u,0,top-u,
                  -.001f,1e-6f,-.001f, .001f,1e-6f,-.001f, 0,1e-6f,.001f};
  // A shorter outgoing segment bends along the crease. Its parameter
  // cannot be averaged with the incoming one to locate the joint.
  float x[] = {open ? -.002f : -.004015f,0,z, open ? .002f : .003985f,0,z, .001f,.0003f,z};
  if (points == 3) of[5] = 2, count[1] = 2, x[3] = 0;
  // Both legs can pierce the actual sheet from underneath. These are
  // not the two widened margins above the crease.
  if (approach == Under || approach == UnderEdge) {
    x[0] = -.001f, x[7] = 0;
    x[2] = x[8] = top - .002f, x[5] = top + .001f;
    if (approach == UnderEdge) x[0] = 0, x[2] = top - .001f, x[6] = .001f;
  }
  // A vertical entry exactly on the crest. The hit parameter rounds
  // upward and reconstructing the point puts it beyond the edge.
  if (approach == RoundedEdge) {
    float scale = 1.f / 4096;
    for (int a = 0; a < 12; a++)
      body[a] = a % 3 == 2 ? (a == 2 || a == 11 ? -scale : 0) : body[a] * scale / u;
    x[0] = 0, x[2] = -(1.5f + 0x1p-23f)*scale, x[5] = 10.5f*scale;
    x[6] = scale, x[7] = 0, x[8] = -10.5f*scale;
  }
  // Start above the left face. The first leg clips only the right
  // margin. The returning leg crosses the left face itself.
  if (approach == Returning) {
    x[0] = -.00000015f, x[2] = top - .00000005f;
    x[3] = .001f, x[5] = top + .003f;
    x[6] = -.002f, x[7] = 0, x[8] = top - .003f;
  }
  // Before the first hit the guide can start on the plane of the
  // other face, outside that triangle. The hit is still on the margin.
  if (approach == FromRim) {
    body[4] = -.001f, body[7] = .001f;
    x[0] = -.001f, x[1] = .002f, x[2] = top - .001f;
    x[3] = .0004994f, x[4] = -.001f, x[5] = top + .0005006f;
    x[6] = -.004f, x[7] = 0, x[8] = top - .00400015f;
  }
  x[0] *= direction, x[3] *= direction, x[6] *= direction;
  float q[3*TOUCH] = {}, near[3*NEAR] = {}, face[27] = {}, grip[12] = {};
  GuideLaw law{};
  w.lanes = 1, w.off = &off, w.count = &points, w.touch = first, w.touchN = count, w.of = of;
  w.body0 = w.body1 = body, w.tri = tri, w.rim = rim, w.bodies = 2, w.at1 = 1;
  w.x = w.old = x, w.place = q, w.near = near, w.gap = .001f;
  w.binFirst = bins, w.binTri = faces, w.bx = w.by = w.bz = 1;
  w.blow = {-.01f,-.01f,-.01f}, w.bdx = .02f, w.facing = {{1,0,0},{0,1,0},{0,0,1}};
  w.law = &law, w.face = face, w.grip = grip, w.own = &own, w.mark = &mark, w.touches = n, w.reach = .005f;
  if (approach == BesideSheet) w.bodies = bins[1] = bins[2] = 3;
  float out[8] = {};
  run(w, out, "testMargin", marginStep);
  if (approach == BesideSheet) {
    printf("beside sheet: nearest %.0f, normal %.4f, fraction %.6f\n", out[5], out[2], out[4]);
    return !(out[5] == 2 && out[2] > .99f && std::abs(out[4] - .501875f) < 1e-5f);
  }
  if (!open && height < 0) {
    // A sample genuinely inside the solid stays on its own face.
    // Replacing it by the crest moves the contact and its friction anchor.
    printf("inside solid: normal %.4f, fraction %.6f\n", out[2], out[4]);
    return !(out[2] > .7f && out[2] < .71f && out[4] == .5f);
  }
  if (open && n == 3) out[0] = out[2], out[1] = out[3];
  if (points == 3 && out[4] != 1) return 1;
  if (approach == Under || approach == UnderEdge || approach == RoundedEdge) {
    printf("under a fold: normal %.4f, clearance %.6f mm\n", out[0], 1000*out[1]);
    // Entering at the edge can leave by the entry face itself. Its
    // own downward plane then supports the joint instead of the bisector.
    if (approach != Under) return !(out[0] < -.7f && out[1] < -.0007f);
    return !(out[0] < -.99f && std::abs(out[1] + .001f) < 2e-8f);
  }
  if (approach == Returning || approach == FromRim) {
    printf("returning: normal %.4f, clearance %.6f mm\n", out[0], 1000*out[1]);
    return !(out[0] > .99f && std::abs(out[1] - (x[5] - top)) < 2e-8f);
  }
  printf("ridge %s normal %.4f, clearance %.6f mm\n", points == 3 ? "joint" : !open ? "split" : n == 3 ? "middle" : "open", out[0], 1000*out[1]);
  return !(out[0] > .99f && std::abs(out[1] - (z - top)) < 2e-8f);
}

// A ridge crosses halfway along a segment. Moving the sample from its
// end to the crossing must take the anchor back to the axis of rotation.
static int ridge() {
  World w{};
  GuideLaw law{};
  w.law = &law;
  int tri[] = {0,1,2, 1,3,2}, rim[] = {0,0}, of[] = {0,1,0,1}, off = 0;
  int first[] = {0,0}, count[] = {0,2}, points = 2, own = -1, mark = BLOCKED;
  float b[] = {-.005f,0,-.004f, 0,-.005f,.001f, 0,.005f,.001f, .005f,0,-.004f}, a[12];
  for (int i = 0; i < 12; i += 3) a[i] = b[i+1], a[i+1] = -b[i], a[i+2] = b[i+2];
  float grip[8] = {};
  w.grip = grip;
  float face[18] = {}, x[] = {-.002f,0,0, .002f,0,0}, q[2*TOUCH] = {}, near[2*NEAR] = {0,1,-1};
  w.lanes = 1, w.off = &off, w.of = of, w.touch = first, w.touchN = count, w.own = &own;
  w.count = &points, w.mark = &mark, w.tri = tri, w.rim = rim, w.body0 = a, w.body1 = b, w.face = face, w.at1 = 1;
  w.x = w.old = x, w.place = q, w.near = near, w.facing = {{1,0,0}, {0,1,0}, {0,0,1}};
  near[NEAR] = 0, near[NEAR+1] = 1, near[NEAR+2] = -1;
  q[11] = q[TOUCH+11] = 1, q[12] = x[0], q[TOUCH+12] = x[3];
  q[TOUCH+10] = 1, q[TOUCH+7] = .002f;
  w.bodies = w.touches = 2, law.grips = .5f, w.reach = .005f, w.bdx = .01f;
  int bins[] = {0,2,2}, faces[] = {0,1};
  w.binFirst = bins, w.binTri = faces, w.bx = w.by = w.bz = 1;
  w.blow = {-.005f,-.005f,-.005f};
  float out[8] = {};
  run(w, out, "testRidge", ridgeStep);
  printf("ridge at %.3f, anchor %.3f %.3f mm\n", out[0], 1e3*out[1], 1e3*out[2]);
  printf("ridge grip on face %.0f, anchor y %.3f mm\n", out[5], out[6]*1e3);
  // A loaded spring across a stationary crest, then a relaxed spring
  // with a shearing exit face. Both must return to the same anchor.
  float across[8] = {}, shear[8] = {};
  for (int i = 0; i < 12; i++) a[i] = b[i];
  q[TOUCH+6] = -.00005f, q[TOUCH+7] = 0;
  run(w, across, "testCrest", crestStep);
  q[TOUCH+6] = 0, a[10] = -.001f;
  run(w, shear, "testCrest", crestStep);
  printf("cross-crest grip %.2f um, relaxed shear %.2f um\n", -1e6*across[2], 1e6*shear[3]);
  int lost = !(across[0] == 1 && across[1] == 0 && std::abs(across[2] + .00005f) < 1e-7f);
  int tug = !(shear[0] == 1 && shear[1] == 0 && std::abs(shear[3]) < 1e-7f);
  // A hair just above the edge hits both triangle margins, exit
  // first. Support it on the crest, not the entire entry plane.
  x[2] = x[5] = q[14] = .0010002f;
  float over[8] = {};
  run(w, over, "testCrest", crestStep);
  printf("overlapping ridge support at %.6f\n", over[5]);
  tug += !(std::abs(over[5] - .5f) < 1e-5f);
  // Cross at a slant and shear the entry facet instead.
  x[2] = q[14] = -.0005f, x[5] = .0005f;
  a[10] = 0, a[1] = -.001f;
  run(w, shear, "testCrest", crestStep);
  printf("oblique ridge shear %.2f um\n", 1e6*shear[3]);
  printf("oblique height error %.6f um\n", 1e6*(shear[6] - .001f));
  tug += !(std::abs(shear[6] - .001f) < 1e-8f);
  tug += !(shear[0] == 1 && shear[1] == 0 && std::abs(shear[3]) < 1e-7f);
  x[2] = q[14] = x[5] = 0;
  // Both faces open ten degrees about the fixed edge. The old strand
  // was 0.5 mm above it, with a relaxed spring at the midpoint.
  float old[] = {-.002f,0,.0015f, .002f,0,.0015f}, fold[8] = {};
  float c = std::cos(.174532925f), s = std::sin(.174532925f);
  a[1] = 0, a[9] = .005f * (c - s), a[0] = -a[9];
  a[2] = a[11] = .001f - .005f * (c + s);
  w.old = old;
  q[TOUCH+6] = q[TOUCH+7] = 0, q[TOUCH+8] = .0015f;
  run(w, fold, "testCrest", crestStep);
  printf("opening fold sideways %.2f um\n", 1e6*fold[2]);
  tug += !(fold[0] == 1 && fold[1] == 0 && std::abs(fold[2]) < 1e-7f);
  q[TOUCH+6] = -.00005f, q[TOUCH+8] = .0015f;
  run(w, fold, "testCrest", crestStep);
  printf("opening fold grip %.2f um\n", -1e6*fold[2]);
  lost += !(fold[0] == 1 && fold[1] == 0 && std::abs(fold[2] + .00005f) < 1e-7f);
  // A shut fold points along +x and opens while turning towards +z.
  a[0] = a[9] = -.005f, a[2] = a[11] = .001f;
  old[0] = old[3] = q[TOUCH+6] = .0005f;
  old[2] = .003f, old[5] = -.001f, q[TOUCH+8] = .001f;
  run(w, fold, "testCrest", crestStep);
  printf("shut fold sideways %.2f um, height %.2f um\n", 1e6*fold[2], 1e6*(fold[4] - .001f));
  tug += !(fold[0] == 1 && fold[1] == 0 && std::abs(fold[2]) < 1e-7f && std::abs(fold[4] - .0015f) < 1e-7f);
  w.old = x;
  for (int i = 0; i < 12; i += 3) a[i] = b[i+1], a[i+1] = -b[i], a[i+2] = b[i+2];
  float fin[8] = {};
  a[2] = a[11] = b[2] = b[11] = -.024f;
  run(w, fin, "testFin", finStep);
  printf("anchor across fin %.3f mm\n", 1e3*fin[0]);
  return lost + tug + !(fin[1] == 0 && std::abs(fin[0] - .002f) < 1e-7f && std::abs(out[0] - .5f) < 1e-6 && std::abs(out[1]) < 1e-7 && std::abs(out[2]) < 1e-7 &&
           out[3] == 1 && std::abs(out[4] - .00195f) < 1e-7f && out[5] == 0 && std::abs(out[6] + .00005f) < 1e-7f);
}

// Head-on into two walls. Projecting away from each in turn can
// stay in their normal plane forever. The clear way is along the crease.
static int crease() {
  World w{};
  int bins[] = {0,2,2}, tri[] = {0,1,2,3,4,5}, rim[6] = {};
  float face[] = {.001f,-.02f,-.02f, .001f,0,.02f, .001f,.02f,-.02f,
                  -.02f,-.02f,-.001f, .02f,-.02f,-.001f, 0,.02f,-.001f,
                  -.001f,-.02f,-.02f, -.001f,.02f,-.02f, -.001f,0,.02f,
                  -.02f,-.02f,.001f, 0,.02f,.001f, .02f,-.02f,.001f,
                  .0006f,-.0001f,-.0001f, .0005f,0,.0001f, .0004f,.0001f,-.0001f,
                  -.02f,-.001f,-.02f, 0,-.001f,.02f, .02f,-.001f,-.02f};
  w.bodies = 2, w.face = face, w.rim = rim, w.gap = .001f;
  w.binFirst = bins, w.binTri = tri, w.bx = w.by = w.bz = 1;
  w.blow = {-.01f,-.01f,-.01f}, w.bdx = .02f, w.facing = {{1,0,0},{0,1,0},{0,0,1}};
  float out[8] = {};
  run(w, out, "testCrease", creaseStep);
  printf("crease: %.3f %.3f %.3f, agreement with blocked history %.3f\n", out[1], out[2], out[3], out[4]);
  // Close the other sides except +y and put a short oblique lip first.
  // Neither wall of the exit is the first triangle hit.
  w.bodies = bins[1] = bins[2] = 6;
  float lip[8] = {};
  run(w, lip, "testCrease", creaseStep);
  printf("crease past lip: %.3f %.3f %.3f\n", lip[1], lip[2], lip[3]);
  return !(lip[0] && lip[2] > .98f && lip[4] > .999f && out[0] && out[2] > .98f && out[4] > .999f && out[1] < 1.f/6 && out[3] > -1.f/6 &&
           std::abs(out[5]-1) < 1e-5f && out[6] > .7f && out[7] > .57f);
}

// Just across a signed wrap of the fractional momentum, for each sign.
// These sums can come from just over a million small contributions.
static int carry() {
  World w{};

  float out[8] = {};
  for (int i = 0; i < 2; i++) {
    int sums[] = {-2147483647, 524288, -2147479552, 1048574, 2147479552, -1048574};
    int tally[ROUND_HIGH+1] = {};
    w.sum = sums, w.tally = tally;
    int64_t want = i ? 4294967296LL : 250000LL * 384 * 24;
    tally[0] = (int)(want - 1);
    run(w, out, "testCarry", carryStep);
    printf("tick %.3f, dense momentum %.6f %.6f, rounds %lld\n", out[0], out[1], out[2], (long long)totalRounds(tally));
    if (out[0] != 1 || out[1] != 524291.f / SPEED || out[2] != -524291.f / SPEED || totalRounds(tally) != want) return 1;
  }
  return 0;
}

// Twice as stiff in twist as in bend. Integrate the supported turn
// in the incoming frames, independently of the stiffness estimate.
static int twist() {
  enum { N = 41 };
  int off[] = {0,N};
  double p[3*N];
  for (int i = 0; i < N; i++) {
    double a = i * 3.141592653589793 / 10;
    p[3*i] = .02 * cos(a), p[3*i+1] = .02 * sin(a), p[3*i+2] = .0002 * i;
  }
  hair_scene s{};
  s.hairs = 1, s.points = N, s.first = off, s.point = p;
  s.fibre.diameter = 74e-6, s.fibre.twist = 2, s.hold = 1, s.gravity[1] = -9.81;
  Groomed g(s, 1);
  D3 torque{}, weight{};
  double total = 0;
  for (int i = N-1; i > 0; i--) {
    weight.y -= 9.81 * g.a.mass[i];
    D3 e = d3(p + 3*i) - d3(p + 3*i - 3);
    torque = torque + cross(e, weight);
    D3 u = i == 1 ? e : d3(p + 3*i - 3) - d3(p + 3*i - 6);
    u = u * (1 / size(u));
    double span = .5 * (g.a.length[i-1] + g.a.length[i]);
    total += span * size(torque - u * (.5 * dot(u, torque))) / g.a.bend[2*i];
  }
  printf("supported turn %.8f rad\n", total);
  return !(total <= 1.000001);
}

// A sample 2 micrometres past an open edge may pass on the underside,
// even if its normal distance dominates the squared distance.
static int beyondRim() {
  World w{};
  int rim = 15;
  float face[] = {0,-1,0, 1,0,0, 0,1,0};
  w.face = face, w.rim = &rim, w.gap = .01f;
  F3 x = {-2e-6f,0,-.02f};
  Best q{};
  q.d2 = 1;
  look(w, x, x, 0, 0, q);
  printf("beyond rim: normal z %.3f\n", q.normal.z);
  return !(q.normal.z < -.99f);
}

// A horizontal strand just grazes the top of a convex ridge. A lift of
// 0.1 mm at its far end clears both sides of the ridge with room to spare.
static int grazing() {
  World w{};
  int bins[] = {0,2,2}, tri[] = {0,1,2}, rim[] = {0,0,16};
  float face[] = {0,-.01f,0, 0,.01f,0, -.01f,0,-.003f,
                  0,.01f,0, 0,-.01f,0, .01f,0,-.003f,
                  .0015f,-.01f,-.00005f, .0015f,0,.0001f, .0015f,.01f,-.00005f};
  w.bodies = 2, w.face = face, w.rim = rim, w.gap = .001f;
  w.binFirst = bins, w.binTri = tri, w.bx = w.by = w.bz = 1;
  w.blow = {-.01f,-.01f,-.01f}, w.bdx = .02f, w.facing = {{1,0,0},{0,1,0},{0,0,1}};
  float out[8] = {};
  run(w, out, "testGrazing", grazingStep);
  printf("grazing rise %.4f mm\n", 6 * out[1]);
  if (!(out[0] && out[1] > 0 && 6 * out[1] < .1f && std::abs(out[2] - 1) < 1e-5f)) return 1;
  // A right-angle edge needs the same small lift.
  face[8] = face[17] = -.01f;
  run(w, out, "testGrazing", grazingStep);
  printf("right-angle rise %.4f mm\n", 6 * out[1]);
  if (!(out[0] && out[1] > 0 && 6 * out[1] < .1f)) return 1;
  // A slightly sharper ridge is still a shallow graze.
  float right = out[1];
  face[8] = face[17] = -.0101f;
  run(w, out, "testGrazing", grazingStep);
  printf("sharp grazing rise %.4f mm\n", 6 * out[1]);
  if (!(out[0] && std::abs(right - out[1]) < 1e-5f)) return 1;
  face[8] = face[17] = -.01f;
  // At a rim there may be no exit face at all.
  w.bodies = bins[1] = 1;
  run(w, out, "testGrazing", grazingStep);
  printf("rim rise %.4f mm\n", 6 * out[1]);
  if (!(out[0] && out[1] > 0 && 6 * out[1] < .1f)) return 1;
  w.bodies = bins[1] = 2;
  // The overlap margin of a big triangle can exceed the first lift.
  face[6] = face[8] = face[17] = -.5f, face[15] = .5f;
  run(w, out, "testGrazing", grazingStep);
  printf("wide right-angle rise %.4f mm\n", 6 * out[1]);
  if (!(out[0] && out[1] > 0 && 6 * out[1] < .3f)) return 1;
  face[6] = -.01f, face[15] = .01f;
  face[8] = face[17] = -.003f;
  // A short lip beyond the ridge blocks the grazing direction. Do not
  // turn the whole hair upright to stay behind the lip's infinite plane.
  w.bodies = bins[1] = 3;
  run(w, out, "testGrazing", grazingStep);
  printf("lip beyond ridge, cosine %.4f\n", out[3]);
  return !(out[0] && out[3] > .98f);
}

// The hair crosses a sharp wedge almost square to the plane from
// the pivot through the crest. A small turn must not reverse the tip.
static int wedge() {
  World w{};
  int bins[] = {0,2,2}, tri[] = {0,1}, rim[] = {0,0};
  float face[] = {0,.01f,0, 0,-.01f,0, 0,0,-.01f,
                  0,-.01f,0, 0,.01f,0, -.0075f,0,-.01f};
  w.bodies = 2, w.face = face, w.rim = rim, w.gap = .001f;
  w.binFirst = bins, w.binTri = tri, w.bx = w.by = w.bz = 1;
  w.blow = {-.05f,-.05f,-.05f}, w.bdx = .1f, w.facing = {{1,0,0},{0,1,0},{0,0,1}};
  F3 first{};
  int bad = 0;
  for (float z : {-.99f, -1.f, -1.01f}) {
    float out[8] = {.001f,-.001f,-1,z,.02f};
    run(w, out, "testWedge", wedgeStep);
    F3 d{out[1], out[2], out[3]};
    if (z == -.99f) first = d;
    printf("wedge %.3f: tip %.3f %.3f mm\n", z, 1 + 20*d.x, -1 + 20*d.z);
    bad += !(out[0] && std::abs(dot(d,d) - 1) < 1e-5f && dot(first,d) > .9999f);
  }
  // A long hair skims a sharp crest. Moving the pivot through the
  // point where the support normal is parallel to the exit face must
  // still give the small lift, not a turn towards the entry tangent.
  float steep[] = {0,-.01f,0, 0,.01f,0, -.00005f,0,-.0001f,
                   0,.01f,0, 0,-.01f,0, .00005f,0,-.0001f};
  w.face = steep, w.blow = {-1,-1,-1}, w.bdx = 2;
  for (float z : {-.00149999f, -.00150001f}) {
    float out[8] = {-.003f,z,1,.4999f,1};
    run(w, out, "testWedge", wedgeStep);
    bad += !(out[0] && out[3] > .4471f && out[3] < .448f);
  }
  // A graze can be square to the entry face, too.
  for (float z : {-.500001f, -.499999f}) {
    float out[8] = {-.003f,.0014997f,1,z,1};
    run(w, out, "testWedge", wedgeStep);
    bad += !(out[0] && out[3] > -.448f && out[3] < -.446f);
  }
  return bad;
}

// A ridge just beyond a joint cuts both segments. Turning only the
// second around its newly corrected pivot amplifies a shallow crossing.
static int joint() {
  World w{};
  GuideLaw law{};
  w.law = &law;
  int bins[] = {0,2,2}, tri[] = {0,1}, rim[] = {0,0};
  float face[] = {0,-.01f,0, 0,.01f,0, -.01f,0,-.003f,
                  0,.01f,0, 0,-.01f,0, .01f,0,-.003f};
  w.bodies = 2, w.face = face, w.rim = rim, w.gap = .001f;
  w.binFirst = bins, w.binTri = tri, w.bx = w.by = w.bz = 1;
  w.blow = {-.01f,-.01f,-.01f}, w.bdx = .02f, w.facing = w.facing0 = {{1,0,0},{0,1,0},{0,0,1}};
  int off = 0, count = 3, mark = BLOCKED, own = -1, touch[] = {0,0,2}, many[] = {0,2,1};
  float length[] = {0,.006f,.006f}, x[] = {-.0062f,0,-.0002f, -.0002f,0,-.0002f, .0058f,0,-.0002f};
  float old[9], places[3*TOUCH] = {}, near[3*NEAR] = {}, frames[12], lean[] = {0,0,0,1}, clear = 1;
  w.lanes = 1, w.off = &off, w.count = &count, w.mark = &mark, w.own = &own, w.touch = touch, w.touchN = many;
  w.length = length, w.x = x, w.old = old, w.place = places, w.near = near, w.q = frames, w.lean = lean, w.clear = &clear;
  for (int i = 0; i < 9; i++) old[i] = x[i];
  for (int i = 0; i < 3; i++) put4(frames, w, i, 0, {.0f,.70710678f,0,.70710678f});
  w.touches = 3;
  float out[8] = {};
  run(w, out, "testJoint", jointStep);
  printf("tip rise across joint %.4f mm\n", 1000*out[0]);
  if (!(out[1] && out[0] > 0 && out[0] < .0005f)) return 1;
  // Already folded, the tip grazes the crest on its way back. A 10 um
  // crossing calls for a small lift, preserving the existing bend.
  mark = BLOCKED;
  x[0] = -.0012f, x[3] = .0048f, x[6] = 0;
  x[2] = x[5] = .00359f, x[8] = -.00001f;
  for (int i = 0; i < 9; i++) old[i] = x[i];
  old[8] = .00001f;
  put4(frames, w, 1, 0, get4(frames, w, 0, 0));
  put4(frames, w, 2, 0, bring({0,0,1}, {-.8f,0,-.6f}));
  run(w, out, "testJoint", jointStep);
  printf("folded tip over ridge %.4f mm\n", 1000*out[0]);
  if (!(out[1] && std::abs(out[0]) < .0001f)) return 1;
  // The first link clears the top, but the second grazes a right
  // angle just 40 um beyond the pivot. The crest is more than a gap
  // above the line through the two hits. Lift the pivot to clear it.
  mark = BLOCKED;
  face[8] = face[15] = 0, face[17] = -.01f, w.gap = .00001f;
  x[0] = -.00604f, x[3] = -.00004f, x[6] = .00476f;
  x[2] = x[5] = .00001f, x[8] = -.00359f;
  for (int i = 0; i < 9; i++) old[i] = x[i];
  put4(frames, w, 1, 0, get4(frames, w, 0, 0));
  put4(frames, w, 2, 0, bring({0,0,1}, {.8f,0,-.6f}));
  run(w, out, "testJoint", jointStep);
  printf("graze past pivot %.4f mm\n", 1000*out[0]);
  return !(out[1] && out[0] > 0 && out[0] < .0001f);
}

// A much stiffer material elsewhere in the groom must not suppress
// the pressure of a soft lock here. One segment centred on the cell.
static float pressure(bool mixed) {
  World w{};
  GuideLaw law{};
  int count = 2, off = 0, spots[] = {0,1}, sum[125 * (SUMS+2)] = {};
  float x[] = {2,2,1.9f, 2,2,2.1f}, v[6] = {}, cell[125 * CELL] = {};
  float room[] = {0,.2f}, usual[] = {0,.01f};
  law.fast = 10;
  w.law = &law, w.lanes = 1, w.count = &count, w.off = &off;
  w.fast = mixed ? 1e13f : law.fast, w.graded = mixed;
  w.nx = w.ny = w.nz = 5, w.dx = 1, w.h = .001f, w.common = .01f;
  w.facing = {{1,0,0},{0,1,0},{0,0,1}};
  w.x = x, w.v = v, w.spots = spots, w.room = room, w.usual = usual, w.sum = sum, w.cell = cell;
  if (mixed) lay(w, 0, true);
  lay(w, 0);
  settle(w, 62);
  return cell[CELL * 62 + 7];
}

// The processor visits occupied cells in source order. Compare every
// destination with the single-cell sum, including the outer layer.
static int planes(bool mixed) {
  World w{};
  constexpr int N = 7 * 6 * 5;
  int sum[N * (SUMS + 2)] = {};
  float cell[N * CELL] = {}, expected[N * CELL] = {};
  w.nx = 7, w.ny = 6, w.nz = 5, w.sum = sum, w.cell = expected;
  w.dx = .01f, w.h = .002f, w.fast = 1e6f, w.common = .003f, w.graded = mixed;
  for (int k = 1; k < 4; k++) for (int j = 1; j < 5; j++) for (int i = 1; i < 6; i++) {
    int c = i + 7 * (j + 6 * k);
    if (c % 3 == 0) continue;
    int *s = sum + SUMS * c;
    s[0] = c * 2000, s[1] = c * 1700;
    momentum(s + 2, .123f * c), momentum(s + 4, -2.3f * j), momentum(s + 6, .007f * k);
    if (mixed) raiseScale(material(w, c), 1e5f * i), material(w, c)[1] = s[0];
  }
  for (int c = 0; c < N; c++) settle(w, c);
  w.cell = cell;
  for (int k = 0; k < 5; k++) settlePlane(w, k);
  for (int c = 0; c < N; c++) for (int j = 3; j < CELL; j++) {
    // Multiplication by the local material scale or w.common can fuse
    // with addition. Only pressure uses those two weighted sums.
    float a = cell[c * CELL + j], b = expected[c * CELL + j];
    if (!(j == 7 ? std::abs(a - b) <= 1e-6f * std::abs(b) : a == b)) {
      printf("cell %d component %d, mixed %d: %.9g, expected %.9g\n", c, j, mixed, a, b);
      return 1;
    }
  }
  return 0;
}

// The 512 sampled roots used to change rows when equal Xs traded places.
static double rowSpacing(bool flip) {
  constexpr int N = 1024;
  std::vector<int> first(N + 1);
  std::vector<double> x(6*N);
  for (int i = 0; i < N; i++) {
    int k = i / 2;
    first[i] = 2*i;
    x[6*i] = x[6*i+3] = .001 * k;
    x[6*i+1] = x[6*i+4] = ((i & 1) != flip) ? .04 * (1 + k % 2) : 0;
    x[6*i+5] = .002;
  }
  first[N] = 2*N;
  hair_scene s{};
  s.hairs = N, s.points = 2*N, s.first = first.data(), s.point = x.data();
  s.fibre.diameter = 74e-6, s.fibre.density = 1320, s.fibre.young = 4e9;
  return Groomed(s, 1).spacing;
}

int main() {
#if defined(TEST_METAL) || defined(TEST_CUDA)
  const auto cards = card::cards();
  if (cards.empty()) return puts("No card available"), 77;
#ifdef TEST_METAL
  gpu.start(cards.front().first, {});
#else
  gpu.start(cards.front().first, {}, grip_kernels);
#endif
  card::Card::Turn turn(gpu);
#endif
  double a = rowSpacing(false), b = rowSpacing(true);
  printf("row spacing %.6g mm, reordered %.6g mm\n", 1000*a, 1000*b);
  if (a != b) return 1;
  if (planes(false) || planes(true)) return puts("volume plane differs from single cells"), 1;
  float alone = pressure(false), mixed = pressure(true);
  printf("soft lock pressure: %.9g alone, %.9g in a mixed groom\n", alone, mixed);
  if (!(alone > 0 && std::abs(alone-mixed) < 1e-5f*alone)) return 1;
  World w{};
  GuideLaw law{};
  w.law = &law;
  int tri[] = {0,1,2}, rim = 15, of[] = {0,1}, off = 0, first[] = {0,0}, count[] = {0,2}, own = -1;
  float plate[] = {-1,-1,0, 1,-1,0, 0,1,0}, turned[] = {1,-1,0, 1,1,0, -1,0,0};
  float grip[4] = {};
  w.grip = grip;
  float face[9] = {}, x[] = {0,0,.0005f, 0,0,.002f}, q[TOUCH] = {}, near[NEAR] = {0,-1};
  w.lanes = 1, w.off = &off, w.of = of, w.touch = first, w.touchN = count, w.own = &own;
  w.tri = tri, w.rim = &rim, w.body0 = plate, w.body1 = turned, w.face = face, w.at1 = 1;
  w.x = w.old = x, w.place = q, w.near = near, w.bdx = 1, w.reach = .003f, law.grips = .5f;
  w.facing = w.facing0 = {{1,0,0}, {0,1,0}, {0,0,1}};
  q[2] = 1, q[5] = .001f, q[6] = -.0001f, q[8] = x[2], q[9] = 1;
  w.bodies = w.touches = 1;
  float out[8] = {};
  run(w, out, "testPlate", plateStep);
  printf("spring after quarter turn: %.3f %.3f mm\n", -1e3*out[0], -1e3*out[1]);
  printf("off-axis anchor: %.3f %.3f mm\n", 1e3*out[2], 1e3*out[3]);
  int failed = !(std::abs(out[0]) < 1e-7 && std::abs(out[1] + .0001f) < 1e-7 &&
                 std::abs(out[2]) < 1e-7 && std::abs(out[3] - .0001f) < 1e-7);
  for (float direction : {-1.f, 1.f}) {
    failed += margin(false, false, direction, 1);
    failed += margin(false, false, direction, -1);
    failed += margin(false, false, direction, -1, 3, 2, BesideSheet);
    for (bool reversed : {true, false}) for (Approach approach : {Under, Returning, FromRim, UnderEdge, RoundedEdge})
      failed += margin(true, reversed, direction, 1, 3, 3, approach);
    for (bool reversed : {true, false}) for (float height : {-1.f, 1.f}) {
      failed += margin(true, reversed, direction, height);
      failed += margin(true, reversed, direction, height, 3);
      failed += margin(true, reversed, direction, height, 3, 3);
    }
  }
  return failed + joint() + grazing() + wedge() + beyondRim() + ridge() + pile(false) + pile(true) + translation() + crease() + carry() + twist();
}
