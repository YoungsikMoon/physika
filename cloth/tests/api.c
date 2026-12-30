/* SPDX-License-Identifier: MIT OR Apache-2.0
 * The interface as a C program sees it: a sheet held at two corners falls, is stopped,
 * saved, changed on the way and goes on; nonsense comes back as words. */
#include "../include/physika_cloth.h"
#include <locale.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { N = 12, P = (N + 1) * (N + 1), T = 2 * N * N };
static double rest[3 * P], hold[P], x[3 * P], y[3 * P], pull[3 * P], tie[P];
static int tri[3 * T], asked, limit = 1 << 30, bad;
static int go(void *u) { (void)u; return ++asked < limit; }
static void check(int ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; }
/* refused, with words for it */
#define REFUSED(call) do { int no = (call); check(no, cloth_error()); } while (0)
static double apart(const double *a, const double *b) {
  double m = 0;
  for (int i = 0; i < 3 * P; i++) m = fmax(m, fabs(a[i] - b[i]));
  return m;
}

static void cell_size(void) {
  const double cube[] = {0,0,0, 0,0,1, 0,1,0, 0,1,1, 1,0,0, 1,0,1, 1,1,0, 1,1,1};
  const int faces[] = {0,1,3, 0,3,2, 4,6,7, 4,7,5, 0,4,5, 0,5,1, 2,3,7, 2,7,6, 0,2,6, 0,6,4, 1,5,7, 1,7,3};
  const int material[12] = {0};
  const cloth_solid jelly = {.density = 1000, .young = 10000, .thickness = .001, .size = .003};
  const cloth_scene scene = {.size = sizeof scene, .points = 8, .triangles = 12, .rest = cube,
                             .triangle = faces, .solids = 1, .solid = &jelly, .solid_of = material};
  const cloth_options options = {.size = sizeof options, .device = "cpu", .threads = 1};
  setlocale(LC_NUMERIC, "");
  cloth_solver *solver = cloth_new(&scene, &options);
  check(!solver && strstr(cloth_error(), "Cell Size 0.003 m exceeds the grid budget."),
        "refuse a manual grid with a decimal point in Cell Size");
  if (solver)
    cloth_free(solver);
  setlocale(LC_NUMERIC, "C");
}

int main(void) {
  cell_size();
  for (int i = 0; i <= N; i++)
    for (int j = 0; j <= N; j++) {
      double *p = rest + 3 * (i * (N + 1) + j);
      p[0] = i * .02, p[1] = j * .02, p[2] = 1;
    }
  for (int i = 0, k = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      int a = i * (N + 1) + j, b = a + N + 1, q[6] = {a, b, b + 1, a, b + 1, a + 1};
      memcpy(tri + k, q, sizeof q), k += 6;
    }
  hold[0] = hold[N] = -1;
  cloth_fabric f = {.density = .1, .warp = 2000, .weft = 2000, .shear = 30, .bend_warp = 4e-6, .bend_weft = 4e-6,
                    .friction = .4, .thickness = 3e-4, .drag = 1};
  cloth_scene s = {.size = sizeof s, .points = P, .triangles = T, .fabrics = 1, .rest = rest, .triangle = tri, .fabric = &f, .hold = hold};
  cloth_options o = {.size = sizeof o, .device = "cpu", .threads = 4, .count = 1, .go_on = go};
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}};
  cloth_report r = {.size = sizeof r};
  cloth_solver *a = cloth_new(&s, &o);
  check(!!a, "a solver");
  for (int k = 0; k < 6; k++) check(cloth_step(a, &m, &r) == CLOTH_OK, "a frame");
  check(cloth_volume(a, 0) == -1 && cloth_volume(a, -1) == -1 && *cloth_error(), "no volume of a solid that isn't there");
  cloth_read(a, x, NULL);
  check(!r.crossed && !r.through && r.steps == 16 && !r.unsolved, "solved, nothing crossed");
  size_t size = cloth_save(a, NULL, 0);
  void *state = malloc(size);
  check(cloth_save(a, state, size) == size, "saved");
  asked = 0, limit = 3;
  check(cloth_step(a, &m, &r) == CLOTH_STOPPED, "stopped");
  limit = 1 << 30, cloth_read(a, y, NULL);
  check(apart(x, y) == 0, "a stopped step leaves nothing");
  cloth_step(a, &m, &r), cloth_read(a, x, NULL);
  cloth_solver *b = cloth_new(&s, &o);
  check(cloth_load(b, state, size) == CLOTH_OK && cloth_step(b, &m, &r) == CLOTH_OK, "loaded into another");
  cloth_read(b, y, NULL);
  check(apart(x, y) == 0, "goes on bit for bit");
  /* No contacts here. Layout 8 ended before the two empty friction lists. */
  int64_t layout, old = INT64_C(0x68746f6c63000008);
  memcpy(&layout, state, sizeof layout);
  check(cloth_load(b, state, size - 16) != CLOTH_OK, "a truncated current save is refused");
  memcpy(state, &old, sizeof old);
  check(cloth_load(b, state, size - 16) == CLOTH_OK && cloth_step(b, &m, &r) == CLOTH_OK, "resume a 0.4.2 save");
  cloth_read(b, y, NULL);
  check(apart(x, y) == 0, "an old save continues without friction history");
  memcpy(state, &layout, sizeof layout);
  cloth_free(b);
  /* let go of one corner and make it stiffer */
  hold[N] = 0, f.bend_warp = f.bend_weft = 4e-5;
  b = cloth_new(&s, &o);
  check(cloth_load(b, state, size) == CLOTH_OK, "loaded into a changed scene");
  for (int k = 0; k < 6; k++) cloth_step(b, &m, &r);
  cloth_read(b, y, NULL);
  check(y[3 * N + 2] < .8 && y[2] == 1, "the corner let go falls, the other holds");
  cloth_free(b), hold[N] = -1;
  /* a shape at rest that is narrower one way, as an animated one is: every point stays where it is */
  static double narrow[3 * P], here[3 * P];
  memcpy(narrow, rest, sizeof rest);
  for (int i = 0; i < P; i++) narrow[3 * i] *= .8;
  b = cloth_new(&s, &o), cloth_load(b, state, size), cloth_read(b, here, NULL), cloth_free(b);
  s.rest = narrow, s.start = rest, b = cloth_new(&s, &o), s.rest = rest, s.start = NULL;
  check(cloth_load(b, state, size) == CLOTH_OK, "loaded into another shape at rest"), cloth_read(b, y, NULL);
  check(apart(here, y) == 0, "with every point in its place");
  size_t size1 = cloth_save(b, NULL, 0);
  void *state1 = malloc(size1);
  cloth_save(b, state1, size1), cloth_free(b), b = cloth_new(&s, &o), cloth_load(b, state1, size1), cloth_read(b, y, NULL);
  check(apart(here, y) == 0, "and back"), cloth_free(b), free(state1);
  /* a field that undoes gravity */
  for (int i = 0; i < P; i++) pull[3 * i + 2] = 9.81;
  m.pull = pull, b = cloth_new(&s, &o);
  for (int k = 0; k < 6; k++) cloth_step(b, &m, &r);
  cloth_read(b, y, NULL);
  printf("     off by %.2g m, %s\n", apart(rest, y), cloth_device(b));
  check(apart(rest, y) < 1e-5, "a field that carries the weight");
  cloth_free(b), m.pull = NULL;
  /* springs to the place: .001 kg a point, sinks by m g / k */
  double all = 0;
  for (int i = 0; i < P; i++) tie[i] = 10;
  s.hold = tie, f.drag = 20, b = cloth_new(&s, &o), m.target = rest;
  for (int k = 0; k < 48; k++) cloth_step(b, &m, &r);
  cloth_read(b, y, NULL);
  for (int i = 0; i < P; i++) all += (1 - y[3 * i + 2]) / P;
  double want = .1 * N * N * .0004 / P * 9.81 / 10;
  printf("     sinks by %.4g mm, exact %.4g\n", all * 1e3, want * 1e3);
  check(fabs(all / want - 1) < .02, "springs to the place");
  cloth_free(b), s.hold = hold;
  /* points without a triangle: a rope of 8 springs on a corner of the sheet, and one point alone, held one frame */
  enum { R = P + 9 };
  static double more[3 * R], still[R], own[R], stiff[8], end[3 * R], at[3 * R];
  int rope[16];
  memcpy(more, rest, sizeof rest), still[0] = still[N] = still[P] = -1;
  for (int i = 0; i < 9; i++) own[P + i] = 1e-3;
  for (int i = 0; i < 9; i++) more[3 * (P + i)] = i ? .24 + .02 * i : 1, more[3 * (P + i) + 1] = .24, more[3 * (P + i) + 2] = 1;
  for (int i = 0; i < 8; i++) rope[2 * i] = i ? P + i : P - 1, rope[2 * i + 1] = P + i + 1, stiff[i] = 500;
  cloth_scene e = s;
  e.points = R, e.rest = more, e.hold = still, e.struts = 8, e.strut = rope, e.strut_pull = stiff;
  REFUSED(!cloth_new(&e, &o));
  for (int way = 0; way < 4; way++) { /* on the processor, then on the best there is */
    int only = way % 2;
    o.device = way < 2 ? "cpu" : NULL, e.triangles = only ? 0 : T, still[P - 1] = only ? -1 : 0, still[P] = -1;
    for (int i = 0; i < P; i++) own[i] = only ? 1e-3 : 0; /* the rope alone, from a held point */
    e.mass = own, f.drag = 0, b = cloth_new(&e, &o), m.target = more, still[P] = 0;
    check(b && cloth_step(b, &m, &r) == CLOTH_OK, only ? "a rope without cloth" : "points without a triangle");
    if (!b || bad) printf("     %s\n", cloth_error());
    if (!b) continue;
    cloth_read(b, at, NULL), check(at[3 * P + 2] == 1, "one is held");
    size_t many = cloth_save(b, NULL, 0);
    void *kept = malloc(many);
    cloth_save(b, kept, many), cloth_free(b), b = cloth_new(&e, &o), check(cloth_load(b, kept, many) == CLOTH_OK, "let go"), free(kept);
    for (int k = 0; k < 11; k++) cloth_step(b, &m, &r);
    cloth_read(b, end, NULL);
    double longest = 0, fall = 1 - end[3 * P + 2], t = 11 / 24.;
    for (int i = 0; i < 8; i++) {
      double *p = end + 3 * rope[2 * i], *q = end + 3 * rope[2 * i + 1];
      longest = fmax(longest, sqrt(pow(p[0] - q[0], 2) + pow(p[1] - q[1], 2) + pow(p[2] - q[2], 2)));
    }
    printf("     %s: the one alone falls %.4g m, exact %.4g; the rope's longest piece %.4g m of .02\n", cloth_device(b), fall, 9.81 / 2 * t * t, longest);
    check(fabs(fall / (9.81 / 2 * t * t) - 1) < .01, "it falls"), check(longest < .022, "the rope holds"), check(!r.unsolved, "solved");
    cloth_free(b);
  }
  m.target = NULL, f.drag = 1, o.device = "cpu";
  /* two cloths: one hangs by its corners, one of another fabric falls on it. Then a wind carries the second */
  static double two[6 * P], hang[2 * P], z[6 * P];
  static int both[6 * T], which[2 * T];
  for (int i = 0; i < P; i++)
    memcpy(two + 3 * i, rest + 3 * i, 24), memcpy(two + 3 * (P + i), rest + 3 * i, 24), two[3 * (P + i) + 2] += .02;
  for (int i = 0; i < 3 * T; i++) both[i] = tri[i], both[3 * T + i] = tri[i] + P;
  for (int i = 0; i < T; i++) which[T + i] = 1;
  hang[0] = hang[N] = hang[P - 1] = hang[P - 1 - N] = -1;
  cloth_fabric pair[2] = {f, f};
  pair[0].drag = pair[1].drag = 2, pair[1].density = .3, pair[1].friction = .8;
  cloth_scene d = {.size = sizeof d, .points = 2 * P, .triangles = 2 * T, .fabrics = 2, .rest = two, .triangle = both,
                   .fabric = pair, .fabric_of = which, .hold = hang};
  double low[2];
  for (int k = 0; k < 2; k++) {
    if (k) d.points = P, d.triangles = T, d.fabrics = 1, d.fabric_of = NULL; /* the first alone */
    b = cloth_new(&d, &o), m.target = NULL;
    for (int j = 0; j < 12; j++) check(cloth_step(b, &m, &r) == CLOTH_OK && !r.crossed, "a frame");
    cloth_read(b, z, NULL), low[k] = z[3 * (N / 2 * (N + 1) + N / 2) + 2];
    if (!k) check(z[3 * (P + N / 2 * (N + 1) + N / 2) + 2] > low[0], "the second lies on the first");
    cloth_free(b);
  }
  printf("     the middle hangs %.3g mm down with the second on it, %.3g alone\n", 1e3 * (1 - low[0]), 1e3 * (1 - low[1]));
  check(low[0] < low[1] - 2e-4, "and presses it down");
  d.points = 2 * P, d.triangles = 2 * T, d.fabrics = 2, d.fabric_of = which;
  cloth_press wind[2] = {{.push = {0}}, {.push = {0, 0, .3 * 9.81}}};
  m.press = wind, m.presses = 2, b = cloth_new(&d, &o);
  for (int j = 0; j < 6; j++) cloth_step(b, &m, &r);
  cloth_read(b, z, NULL), low[0] = 0;
  for (int i = P; i < 2 * P; i++) low[0] = fmax(low[0], fabs(z[3 * i + 2] - two[3 * i + 2]));
  printf("     carried by its wind it moves %.3g mm\n", 1e3 * low[0]);
  check(low[0] < 1e-3 && z[3 * (N / 2 * (N + 1) + N / 2) + 2] < 1 - 1e-3, "a wind for one of them");
  cloth_free(b), m.press = NULL, m.presses = 3, b = cloth_new(&d, &o);
  REFUSED(cloth_step(b, &m, &r) == CLOTH_FAILED);
  cloth_free(b), m.presses = 0;
  /* a table comes under a falling sheet, carries it, and goes again */
  static double free_[P];
  static double top[24];
  static const int side[36] = {0,2,1,1,2,3, 4,5,6,5,7,6, 0,1,4,1,5,4, 2,6,3,3,6,7, 0,4,2,2,4,6, 1,3,5,3,7,5};
  for (int i = 0; i < 8; i++) top[3 * i] = i & 1 ? .4 : -.1, top[3 * i + 1] = i & 2 ? .4 : -.1, top[3 * i + 2] = i & 4 ? .9 : .8;
  s.hold = free_;
  size_t room = 0;
  void *was = NULL;
  double height[3];
  for (int part = 0; part < 3; part++) {
    s.body_points = part == 1 ? 8 : 0, s.body_triangles = part == 1 ? 12 : 0, s.body_number = part;
    s.body = top, s.body_triangle = side, s.body_friction = free_;
    b = cloth_new(&s, &o);
    if (part) check(cloth_load(b, was, room) == CLOTH_OK, "a state meets another body");
    for (int j = 0; j < 3 + 9 * (part == 1); j++) check(cloth_step(b, &m, &r) == CLOTH_OK && !r.crossed && !r.through, "a frame");
    cloth_read(b, y, NULL), height[part] = y[3 * (P / 2) + 2];
    free(was), was = malloc(room = cloth_save(b, NULL, 0)), cloth_save(b, was, room), cloth_free(b);
  }
  printf("     at %.4g m, on the table %.4g, after it %.4g\n", height[0], height[1], height[2]);
  check(height[0] > .905 && height[1] > .9 && height[1] < .903 && height[2] < .88, "comes, carries and goes");
  /* a banner that is cut across tears where the cut carries more than it can: the weight below, over its width */
  {
    enum { W = 6, H = 10, Q = (W + 1) * (H + 1) + W + 1, F = 2 * W * H };
    static double r3[3 * Q], hang2[Q], z2[3 * Q];
    static int f3[3 * F], sew[2 * (W + 1)];
    double strong[W + 1], u = .05, weight = .15 * 9.81 * u * H / 2;
    for (int i = 0; i <= H + 1; i++)
      for (int j = 0; j <= W; j++) {
        int k = i * (W + 1) + j, row = i > H / 2 ? i - 1 : i;
        r3[3 * k] = u * j, r3[3 * k + 1] = 0, r3[3 * k + 2] = -u * row, hang2[k] = i ? 0 : -1;
        if (i == H / 2) sew[2 * j] = k, sew[2 * j + 1] = k + W + 1;
      }
    for (int i = 0, t = 0; i <= H; i++)
      for (int j = 0; j < W && i != H / 2; j++) {
        int k = i * (W + 1) + j, q[6] = {k, k + W + 1, k + 1, k + 1, k + W + 1, k + W + 2};
        memcpy(f3 + 3 * t, q, sizeof q), t += 2;
      }
    cloth_fabric cotton = {.density = .15, .warp = 2000, .weft = 2000, .shear = 40, .bend_warp = 1e-5, .bend_weft = 1e-5, .friction = .4, .thickness = 3e-4, .drag = 8};
    cloth_scene d2 = {.size = sizeof d2, .points = Q, .triangles = F, .fabrics = 1, .seams = W + 1, .rest = r3, .triangle = f3,
                      .fabric = &cotton, .hold = hang2, .seam = sew, .seam_break = strong};
    for (int k = 0; k < 3; k++) {
      for (int j = 0; j <= W; j++) strong[j] = k == 0 ? 0 : weight * (k == 1 ? 1.6 : .85);
      b = cloth_new(&d2, &o);
      check(b != NULL, "a banner cut across");
      if (!b) { printf("     %s\n", cloth_error()); return 1; }
      cloth_motion fall = {.size = sizeof fall, .seconds = 1. / 24, .gravity = {0, 0, -9.81}};
      int bad = 0, through_ = 0;
      for (int j = 0; j < 14; j++) {
        if (j == 7 && k == 2) { /* saved and loaded into a new one half way */
          size_t size2 = cloth_save(b, NULL, 0);
          void *state2 = malloc(size2);
          cloth_save(b, state2, size2), cloth_free(b), b = cloth_new(&d2, &o);
          check(cloth_load(b, state2, size2) == CLOTH_OK, "a torn one saved and loaded"), free(state2);
        }
        if (cloth_step(b, &fall, &r) != CLOTH_OK) { printf("     %s\n", cloth_error()); bad++; }
        through_ += r.crossed;
      }
      cloth_read(b, z2, NULL);
      double least2 = 1e9, most2 = 0;
      for (int j = 0; j <= W; j++) {
        double g = z2[3 * sew[2 * j] + 2] - z2[3 * sew[2 * j + 1] + 2];
        least2 = fmin(least2, g), most2 = fmax(most2, g);
      }
      printf("     strength %.3g N/m for %.3g: %d parted, rims %.3g to %.3g mm apart, crossed %d\n", strong[0], weight, r.parted, 1e3 * least2, 1e3 * most2, through_);
      check(!bad && !through_ && (k == 2 ? r.parted == W && least2 > .05 : r.parted == 0 && most2 == 0), "tears or holds");
      cloth_free(b);
    }
  }
  /* two tables side by side in one body, one thicker than the other: each square lies as high above its own as that says */
  {
    double tops[24], sq[24], end8[24], layer[8];
    int faces[12] = {0,1,2, 1,3,2, 4,5,6, 5,7,6};
    for (int i = 0; i < 8; i++) {
      double *p = tops + 3 * i, *q = sq + 3 * i, side = i / 4 * 1., u = i % 2, w = i / 2 % 2;
      p[0] = side + .8 * u - .4, p[1] = .8 * w - .4, p[2] = 0, q[0] = side + .1 * u - .05, q[1] = .1 * w - .05, q[2] = .03, layer[i] = i / 4 ? .04 : .002;
    }
    cloth_scene h = {.size = sizeof h, .points = 8, .triangles = 4, .fabrics = 1, .rest = sq, .triangle = faces, .fabric = &f, .body = tops, .body_points = 8,
                     .body_triangle = faces, .body_triangles = 4, .body_thickness = .002, .body_layer = layer};
    f.drag = 20, b = cloth_new(&h, &o);
    for (int k = 0; k < 48; k++) cloth_step(b, &m, &r);
    cloth_read(b, end8, NULL), cloth_free(b), f.drag = 1;
    printf("     %.4g and %.4g mm above bodies of 2 and 40 mm\n", 1e3 * end8[2], 1e3 * end8[14]);
    check(end8[2] < .0013 && end8[2] > .0008 && end8[14] < .0205 && end8[14] > .017, "each body has its own thickness");
  }
  /* A separate strut snaps on the third of four steps. Rebuilding without
     it must not release the friction holding a sheet on the floor. */
  {
    double start[] = {0,0,.001, .02,0,.001, 0,.02,.001, 1,0,1, 1,0,2}, goal[15], speed[2][15];
    double floor[] = {-.04,-.04,0, .12,-.04,0, -.04,.12,0}, grip[] = {.4,.4,.4};
    double pins[] = {0,0,0,-1,-1}, k = 100, strength;
    int face[] = {0,1,2}, bar[] = {3,4};
    cloth_fabric mat = f;
    mat.thickness = .001;
    cloth_scene sheet = {.size = sizeof sheet, .points = 5, .triangles = 1, .fabrics = 1, .rest = start, .triangle = face,
                         .fabric = &mat, .hold = pins, .body = floor, .body_points = 3, .body_triangles = 1, .body_triangle = face,
                         .body_thickness = .001, .body_friction = grip, .struts = 1, .strut = bar, .strut_pull = &k, .strut_break = &strength};
    cloth_options four = {.size = sizeof four, .device = "cpu", .steps = 4};
    memcpy(goal, start, sizeof start), goal[14] = 3;
    cloth_motion slide = {.size = sizeof slide, .seconds = 4. / 384, .gravity = {2,0,-9.81}, .target = goal};
    for (int i = 0; i < 2; i++) {
      strength = i ? 70 : 200;
      cloth_solver *q = cloth_new(&sheet, &four);
      if (!q || cloth_step(q, &slide, &r) != CLOTH_OK) { puts(cloth_error()); return 1; }
      check(r.parted == i && r.steps == 4 && !r.unsolved, "only the weaker strut broke");
      cloth_read(q, NULL, speed[i]), cloth_free(q);
    }
    check(!memcmp(speed[0], speed[1], 9 * sizeof(double)), "an unrelated break preserves friction");
  }
  /* glue and struts: a square hangs by a spring at each corner, or by a strut, of a known limit */
  {
    double r4[24] = {0,0,1, .1,0,1, 0,.1,1, .1,.1,1,  0,0,1.1, .1,0,1.1, 0,.1,1.1, .1,.1,1.1}, z4[24], at4[24];
    int f4[12] = {0,1,2, 1,3,2, 4,5,6, 5,7,6}, bar[8] = {0,4, 1,5, 2,6, 3,7};
    double force = .15 * .01 * 9.81 / 4, pull4[4], limit[4], glue[8] = {0}, gives[8] = {0}, pins[8] = {0, 0, 0, 0, -1, -1, -1, -1};
    cloth_fabric thin4 = {.density = .15, .warp = 2000, .weft = 2000, .shear = 40, .bend_warp = 1e-4, .bend_weft = 1e-4, .friction = .4, .thickness = 3e-4, .drag = 60};
    for (int kind = 0; kind < 2; kind++)
      for (int k = 0; k < 2; k++) {
        cloth_scene d4 = {.size = sizeof d4, .points = 8, .triangles = 4, .fabrics = 1, .rest = r4, .triangle = f4, .fabric = &thin4, .hold = kind ? pins : glue};
        for (int i = 0; i < 4; i++) glue[i] = 10, glue[4 + i] = -1, gives[i] = pull4[i] = 0, pull4[i] = 10, limit[i] = gives[i] = force * (k ? .6 : 2.8); /* let go at once it pulls up to twice as hard as at rest */
        if (kind) d4.struts = 4, d4.strut = bar, d4.strut_pull = pull4, d4.strut_break = limit;
        else d4.hold_break = gives;
        cloth_motion fall = {.size = sizeof fall, .seconds = 1. / 24, .gravity = {0, 0, -9.81}, .target = at4};
        memcpy(at4, r4, sizeof at4);
        b = cloth_new(&d4, &o);
        int bad = b == NULL;
        if (bad) printf("     %s\n", cloth_error());
        for (int j = 0; j < 24 && !bad; j++) bad += cloth_step(b, &fall, &r) != CLOTH_OK;
        if (bad) { printf("     %s\n", cloth_error()); return 1; }
        cloth_read(b, z4, NULL);
        printf("     %s that take %.2g N of %.2g: %d parted, sunk by %.3g mm\n", kind ? "struts" : "springs", limit[0], force, r.parted, 1e3 * (1 - z4[2]));
        check(k ? r.parted == 4 && z4[2] < .9 : r.parted == 0 && fabs(1 - z4[2] - force / 15) < 1e-5 /* a corner of one triangle has a sixth */, "gives way or holds");
        cloth_free(b);
      }
  }
  /* one that is switched on where the cloth is: it is met half inside, and the cloth goes on */
  for (int z = 0; z < 3; z++) {
    s.body_points = s.body_triangles = 0, s.body_number = 0;
    b = cloth_new(&s, &o);
    for (int j = 0; j < 3; j++) check(cloth_step(b, &m, &r) == CLOTH_OK, "a frame");
    free(was), was = malloc(room = cloth_save(b, NULL, 0)), cloth_save(b, was, room), cloth_free(b);
    for (int i = 0; i < 8; i++) top[3 * i + 2] = (i & 4 ? .97 : .8) + .04 * z;
    s.body_points = 8, s.body_triangles = 12, s.body_number = 1;
    b = cloth_new(&s, &o);
    check(cloth_load(b, was, room) == CLOTH_OK, "a body in the middle of the cloth");
    for (int j = 0; j < 6; j++) {
      int ok = cloth_step(b, &m, &r) == CLOTH_OK;
      if (!ok) printf("     %s\n", cloth_error());
      check(ok, "a frame");
    }
    cloth_read(b, y, NULL), printf("     top at %.4g m, cloth at %.4g, unsolved %d\n", top[14], y[3 * (P / 2) + 2], r.unsolved);
    cloth_free(b);
  }
  free(was), s.hold = hold, s.body = s.body_friction = NULL, s.body_triangle = NULL, s.body_points = s.body_triangles = s.body_number = 0;
  /* cells of 20 mm in a fabric that bends at 16; the same sheet five and a hundred times as large */
  f.bend_warp = f.bend_weft = 4e-6;
  int fine = cloth_cuts(&s);
  for (int i = 0; i < 3 * P; i++) y[i] = 5 * rest[i];
  s.rest = y;
  int coarse = cloth_cuts(&s);
  for (int i = 0; i < 3 * P; i++) y[i] = 100 * rest[i];
  check(fine == 0 && coarse == 2 && cloth_cuts(&s) == 4, "how often to cut, and where that ends");
  s.rest = NULL;
  REFUSED(cloth_cuts(&s) == -1);
  s.rest = rest;
  /* nonsense */
  tri[4] = P;
  REFUSED(!cloth_new(&s, &o));
  tri[4] = tri[3];
  REFUSED(!cloth_new(&s, &o));
  tri[4] = N + 2, rest[7] = NAN;
  REFUSED(!cloth_new(&s, &o));
  rest[7] = 2 * .02, s.size = 0;
  REFUSED(!cloth_new(&s, &o));
  s.size = sizeof s, o.device = "card";
  REFUSED(!cloth_new(&s, &o));
  REFUSED(cloth_load(a, state, size / 2) == CLOTH_FAILED);
  REFUSED(cloth_load(a, (const char *)state + 8, size - 8) == CLOTH_FAILED); /* as versions before 5 wrote it */
  *(char *)state ^= 64; /* the number of the layout */
  REFUSED(cloth_load(a, state, size) == CLOTH_FAILED);
  *(char *)state ^= 64;
  check(strstr(cloth_error(), "of another version") != NULL, "and says that it is another version's");
  cloth_read(a, y, NULL);
  check(apart(x, y) == 0, "a bad state leaves nothing");
  cloth_free(a), free(state);
  puts(bad ? "FAIL" : "pass");
  return bad;
}
