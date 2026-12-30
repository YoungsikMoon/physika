/* SPDX-License-Identifier: MIT OR Apache-2.0
 * What starts in something else comes out of it, on the processor and on a card: two solids in each other, a sheet
 * partly in a block, and two sheets that cut each other. A solid that starts on the ground or in it ends on it. */
#include "../include/physika_cloth.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#define CARD_ "metal"
#else
#define CARD_ "cuda"
#endif
enum { N = 6, F = 24 };
static int bad;
static void check(int ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; }
static double p[6000], x[6000], v[6000];
static int t[12000], of[4000], points, tris;
static double ground = -1e9; /* nothing may end below */
/* one side of a box, or a sheet: from `o` along a and b */
static void side(const double *o, const double *a, const double *b, int whose) {
  int at = points;
  for (int i = 0; i <= N; i++)
    for (int j = 0; j <= N; j++, points++)
      for (int k = 0; k < 3; k++) p[3 * points + k] = o[k] + a[k] * i / N + b[k] * j / N;
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      int q = at + i * (N + 1) + j, k[6] = {q, q + N + 1, q + N + 2, q, q + N + 2, q + 1};
      memcpy(t + 3 * tris, k, sizeof k), of[tris] = of[tris + 1] = whose, tris += 2;
    }
}
/* points at the same place become one, from `at` on */
static void weld(int at, int first) {
  int to[2000], n = at;
  for (int i = at; i < points; i++) {
    int j = at;
    while (j < n && fabs(p[3 * j] - p[3 * i]) + fabs(p[3 * j + 1] - p[3 * i + 1]) + fabs(p[3 * j + 2] - p[3 * i + 2]) > 1e-9) j++;
    if (j == n) memmove(p + 3 * n++, p + 3 * i, 24);
    to[i] = j;
  }
  for (int i = 3 * first; i < 3 * tris; i++) t[i] = to[t[i]];
  points = n;
}
static void box(double X, double Y, double Z, double s, int whose) {
  int at = points, first = tris;
  double o[] = {X, Y, Z}, e[] = {X + s, Y + s, Z + s}, a[] = {s, 0, 0}, b[] = {0, s, 0}, c[] = {0, 0, s}, A[] = {-s, 0, 0}, B[] = {0, -s, 0}, C[] = {0, 0, -s};
  side(o, b, a, whose), side(o, c, b, whose), side(o, a, c, whose), side(e, A, B, whose), side(e, B, C, whose), side(e, C, A, whose);
  weld(at, first);
}
static void run(cloth_scene *s, const char *device, const char *what, double g, double most) {
  cloth_options o = {.size = sizeof o, .device = device, .threads = 4, .count = 1};
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, g}};
  cloth_report r = {.size = sizeof r};
  s->size = sizeof *s, s->points = points, s->triangles = tris, s->rest = p, s->triangle = t;
  cloth_solver *a = cloth_new(s, &o);
  if (!a) { check(0, cloth_error()); return; }
  int free_ = 0, unsolved = 0, first = 0;
  double seconds = 0, fast = 0, low = 0;
  for (int f = 1; f <= F; f++) {
    if (cloth_step(a, &m, &r)) { check(0, cloth_error()); break; }
    if (f == 1) first = r.crossed + r.through;
    if (r.crossed + r.through) free_ = 0; else if (!free_) free_ = f;
    unsolved += r.unsolved, seconds += r.seconds;
    cloth_read(a, x, v);
    double c[3] = {0, 0, 0};
    low = 1;
    for (int i = 0; i < 3 * points; i++) c[i % 3] += x[i] / points, low = i % 3 == 2 ? fmin(low, x[i]) : low;
    if (getenv("TRACE"))
      printf("     %d: %d %d cuts, middle %.4f %.4f %.4f, lowest %.4f\n", f, r.crossed, r.through, c[0], c[1], c[2], low);
    for (int i = 0; i < 3 * points; i++) fast = fmax(fast, fabs(v[i]));
  }
  printf("     %s: %d cuts after the first frame, free from frame %d on, %d steps unsolved, fastest %.2f m/s, %.2f s\n", cloth_device(a), first, free_, unsolved, fast, seconds);
  check(free_ > 0 && free_ <= F / 2 && !strcmp(cloth_device(a), device), what);
  check(fast < most, "and nothing is thrown");
  if (ground > -1e9) check(low > ground, "and lies on the ground");
  cloth_free(a);
}
/* where the points are after `frames`, 0 if it is refused */
static int after(cloth_scene *s, const char *device, const cloth_press *press, int frames, double *to, cloth_report *sum) {
  cloth_options o = {.size = sizeof o, .device = device, .threads = 4, .count = 1};
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, press ? -9.81 : 0}, .press = press};
  cloth_report r = {.size = sizeof r};
  s->size = sizeof *s, s->points = points, s->triangles = tris, s->rest = p, s->triangle = t;
  memset(sum, 0, sizeof *sum);
  cloth_solver *a = cloth_new(s, &o);
  for (int f = 0; a && f < frames; f++) {
    if (cloth_step(a, &m, &r)) { cloth_free(a); return 0; }
    sum->crossed += r.crossed, sum->through += r.through, sum->unsolved += r.unsolved;
  }
  if (a) cloth_read(a, to, 0), cloth_free(a);
  return a != 0;
}
/* What starts right is left alone, whatever happens beside it. */
static void calm(const char *device, cloth_fabric f, cloth_solid jelly, const double *plane, const int *sides) {
  static double block[24], y[6000];
  cloth_report r;
  f.thickness = 4e-3;
  for (int i = 0; i < 8; i++) block[3 * i] = i & 1 ? .1 : -.1, block[3 * i + 1] = i & 2 ? .1 : -.1, block[3 * i + 2] = i & 4 ? .3 : -.3;
  /* a sleeve half a millimetre round a block, much closer than contact holds it */
  points = tris = 0;
  double e = .1005, up[] = {0, 0, .2}, c[4][3] = {{-e, -e, -.1}, {e, -e, -.1}, {e, e, -.1}, {-e, e, -.1}};
  for (int i = 0; i < 4; i++) {
    double a[3];
    for (int k = 0; k < 3; k++) a[k] = c[(i + 1) % 4][k] - c[i][k];
    side(c[i], a, up, 0);
  }
  weld(0, 0);
  cloth_scene q = {.fabric = &f, .fabrics = 1, .body = block, .body_points = 8, .body_triangle = sides, .body_triangles = 12, .body_thickness = 4e-3};
  int ok = after(&q, device, 0, 3, y, &r);
  double least = 1;
  for (int i = 0; i < points; i++) least = fmin(least, fmax(fabs(y[3 * i]), fabs(y[3 * i + 1])) - .1);
  printf("     %s: %.2f mm off the block, %d cuts\n", device, 1e3 * least, r.crossed + r.through);
  check(ok && !r.crossed && !r.through && least > 5e-4, "a sleeve that starts too close stays outside");
  /* 1 mm under a plane, by one corner held */
  points = tris = 0;
  double o[] = {0, 0, -.001}, a[] = {.2, 0, 0}, b[] = {0, .2, 0};
  static double hold[2000];
  hold[0] = -1;
  side(o, a, b, 0);
  cloth_scene u = {.fabric = &f, .fabrics = 1, .hold = hold, .body = plane, .body_points = 4, .body_triangle = sides, .body_triangles = 2, .body_thickness = 4e-3};
  ok = after(&u, device, 0, 3, y, &r);
  double most = -1;
  for (int i = 0; i < points; i++) most = fmax(most, y[3 * i + 2]);
  check(ok && !r.crossed && !r.through && most < 0, "a sheet under a plane stays under it");
  /* right on a block: out */
  points = tris = 0;
  double top[] = {-.05, -.05, .3}, a2[] = {.1, 0, 0}, b2[] = {0, .1, 0};
  side(top, a2, b2, 0);
  ok = after(&q, device, 0, 3, y, &r), least = 1;
  for (int i = 0; i < points; i++) least = fmin(least, y[3 * i + 2] - .3);
  check(ok && !r.through && least > 5e-4, "a sheet right on a block goes out");
  /* nothing gets out of the middle of something full */
  points = tris = 0, box(0, 0, 0, .2, 0), box(.08, .08, .08, .04, 1);
  cloth_solid two[] = {jelly, jelly};
  cloth_scene w = {.solid = two, .solids = 2, .solid_of = of};
  ok = after(&w, device, 0, 1, y, &r);
  check(!ok && strstr(cloth_error(), "wholly inside"), "one solid wholly in another is refused");
  /* but what starts in the air of a hollow one is not in it: a block, or a point by itself */
  static double lone[6000];
  cloth_fabric net = {.friction = .5, .thickness = 1e-3}; /* weightless: points by themselves */
  for (int k = 0; k < 2; k++) {
    points = tris = 0, box(0, 0, 0, .2, 0);
    int outer = tris;
    box(.05, .05, .05, .1, 0);
    for (int i = outer; i < tris; i++) { int s = t[3 * i + 1]; t[3 * i + 1] = t[3 * i + 2], t[3 * i + 2] = s; }
    if (k) {
      memset(lone, 0, sizeof lone), lone[points] = .001, p[3 * points] = p[3 * points + 1] = p[3 * points + 2] = .1;
      t[3 * tris] = t[3 * tris + 1] = t[3 * tris + 2] = points++, of[tris++] = -1;
    } else
      box(.08, .08, .08, .04, 1);
    cloth_scene h = {.fabric = &net, .fabrics = 1, .solid = two, .solids = 2 - k, .solid_of = of, .mass = k ? lone : 0};
    ok = after(&h, device, 0, 2, y, &r);
    if (!ok) printf("     %s\n", cloth_error());
    check(ok && !r.crossed && !r.unsolved, k ? "a point starts in the air of a hollow solid" : "a solid starts in the air of a hollow one");
  }
  /* beside a held sheet through a plane and a free one that is lifted out: a sheet in the wind, two that a seam draws together */
  double far_[2][6000];
  for (int trouble = 0; trouble < 2; trouble++) {
    double o1[] = {1, 0, .5}, a1[] = {.3, 0, 0}, b1[] = {0, .3, 0}, o3[] = {2, 0, .5}, o4[] = {2.4, 0, .5}, down[] = {0, 0, .3};
    double z = trouble ? -.02 : .3, o5[] = {-1, 0, z}, o6[] = {-2, 0, z};
    points = tris = 0, memset(hold, 0, sizeof hold);
    side(o1, a1, b1, 0), side(o3, a1, b1, 0), side(o4, a1, b1, 0);
    int seam[2] = {points / 3 + N * (N + 1), 2 * points / 3}, from = points;
    side(o5, down, b1, 0), side(o6, down, b1, 0);
    for (int i = from; i < from + (N + 1) * (N + 1); i++) hold[i] = -1;
    cloth_press wind = {.push = {0, 0, 5}};
    cloth_scene v = {.fabric = &f, .fabrics = 1, .hold = hold, .seam = seam, .seams = 1, .body = plane, .body_points = 4, .body_triangle = sides, .body_triangles = 2, .body_thickness = 4e-3};
    ok = after(&v, device, &wind, 1, far_[trouble], &r);
    if (!ok) check(0, cloth_error());
    points = from;
  }
  double off = 0;
  for (int i = 0; i < 3 * points; i++) off = fmax(off, fabs(far_[0][i] - far_[1][i]));
  printf("     %s: %.3f mm apart after a frame\n", device, 1e3 * off);
  check(ok && off < 2e-4, "wind and seams wait while something else is taken apart");
}
/* A tablecloth lies in folds on a box and on the ground, and goes on from there as a thicker and stiffer one: what lies on what is closer
 * then than it may be. It makes room and stays. */
static void thicker(const char *device, cloth_fabric f, const int *sides) {
  enum { M = 28, Q = (M + 1) * (M + 1) };
  static double y[3 * Q], w[3 * Q], floor_[36];
  static int q[6 * M * M], under[42];
  for (int i = 0; i < Q; i++) y[3 * i] = (i / (M + 1)) * .03 - .42, y[3 * i + 1] = (i % (M + 1)) * .03 - .42, y[3 * i + 2] = .302;
  for (int i = 0, k = 0; i < M; i++)
    for (int j = 0; j < M; j++) {
      int a = i * (M + 1) + j, to[] = {a, a + M + 1, a + M + 2, a, a + M + 2, a + 1};
      memcpy(q + k, to, sizeof to), k += 6;
    }
  for (int i = 0; i < 8; i++) floor_[3 * i] = i & 1 ? .15 : -.15, floor_[3 * i + 1] = i & 2 ? .15 : -.15, floor_[3 * i + 2] = i & 4 ? .3 : .01;
  for (int i = 0; i < 4; i++) floor_[24 + 3 * i] = i & 1 ? 2 : -2, floor_[25 + 3 * i] = i & 2 ? 2 : -2;
  for (int i = 0; i < 42; i++) under[i] = i < 36 ? sides[i] : 8 + sides[i - 36];
  f.density = .3, f.warp = f.weft = 2000, f.shear = 60, f.bend_warp = f.bend_weft = 1e-5, f.friction = .3, f.thickness = 5e-4, f.drag = .3;
  cloth_scene s = {.size = sizeof s, .points = Q, .triangles = 2 * M * M, .fabrics = 1, .rest = y, .triangle = q, .fabric = &f, .body = floor_, .body_points = 12, .body_triangle = under, .body_triangles = 14, .body_thickness = 5e-4};
  cloth_options o = {.size = sizeof o, .device = device, .threads = 4, .count = 1};
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}};
  cloth_report r = {.size = sizeof r};
  cloth_solver *a = cloth_new(&s, &o);
  for (int k = 0; k < 30; k++)
    if (!a || cloth_step(a, &m, &r)) { check(0, cloth_error()); return; }
  size_t size = cloth_save(a, NULL, 0);
  void *state = malloc(size);
  cloth_save(a, state, size), cloth_free(a);
  double thick[] = {5e-4, 5.4e-4, 6e-4, 1e-3, 2e-3}, stiff[] = {1, 1, 3, 30, 1}; /* the second is so little more that it goes on as it is */
  for (int k = 0; k < 5; k++) {
    f.thickness = thick[k], f.bend_warp = f.bend_weft = 1e-5 * stiff[k], s.body_thickness = thick[k];
    a = cloth_new(&s, &o);
    int cuts = 0, unsolved = 0, first = 0, ok = a && cloth_load(a, state, size) == CLOTH_OK;
    double fast = 0;
    for (int n = 0; n < 8 && ok; n++) {
      ok = cloth_step(a, &m, &r) == CLOTH_OK, cuts += r.crossed + r.through, *(n ? &unsolved : &first) += r.unsolved; /* the first is the one in which room is made */
      if (getenv("TRACE")) printf("     %d: %d of %d steps unsolved\n", n + 1, r.unsolved, r.steps);
      cloth_read(a, NULL, w);
      for (int i = 0; i < 3 * Q; i++) fast = fmax(fast, fabs(w[i]));
    }
    printf("     on %s from .5 mm to %.2f, %g times as stiff: %s%d cuts, %d steps unsolved in the first frame, %d after it, fastest %.2f m/s\n", device, 1e3 * thick[k], stiff[k], ok ? "" : cloth_error(), cuts, first, unsolved, fast);
    check(ok && !cuts && !unsolved && (stiff[k] > 1 || fast < 2), "goes on in a thicker fabric"); /* stiffer folds spring open by themselves */
    if (a) cloth_free(a);
  }
  free(state);
}
/* Cloth has folds 6 cm to either side of the front of a board of 2 cm. They may stay in it. What has nothing to do with it, a sheet
 * half a metre away, isn't touched while that makes room. *Before:* the board receded until nothing was cut, came out inside out and as large
 * as the room, and swept through everything on its way back: that sheet was 15 cm from where it started. */
static void board(const char *device, cloth_fabric f, const int *sides) {
  static double b_[36], y[6000];
  static int skin[42];
  for (int i = 0; i < 8; i++) b_[3 * i] = i & 1 ? .9 : -.9, b_[3 * i + 1] = i & 2 ? .38 : 0, b_[3 * i + 2] = i & 4 ? .02 : 0;
  for (int i = 0; i < 4; i++) b_[24 + 3 * i] = i & 1 ? 5 : -5, b_[25 + 3 * i] = i & 2 ? 5 : -5, b_[26 + 3 * i] = -1;
  for (int i = 0; i < 42; i++) skin[i] = i < 36 ? sides[i] : 8 + sides[i - 36];
  double o[] = {-.15, 0, -.12}, a[] = {.3, 0, 0}, b[] = {0, 0, .3}, o2[] = {-.15, -.1, .8}, b2[] = {0, .3, 0};
  points = tris = 0, side(o, a, b, 0);
  const int folds = points;
  for (int i = 0; i < folds; i++) p[3 * i + 1] = i / (N + 1) % 2 ? .06 : -.06;
  side(o2, a, b2, 0);
  cloth_report r;
  cloth_scene s = {.fabric = &f, .fabrics = 1, .body = b_, .body_points = 12, .body_triangle = skin, .body_triangles = 14, .body_thickness = 4e-3};
  if (!after(&s, device, 0, 1, y, &r)) { check(0, cloth_error()); return; }
  double off = 0, far_ = 0;
  for (int i = 0; i < 3 * points; i++) *(i < 3 * folds ? &far_ : &off) = fmax(i < 3 * folds ? far_ : off, fabs(y[i] - p[i]));
  printf("     %s: %d cuts, the folds went %.1f mm at most, the other sheet %.3f mm\n", device, r.crossed + r.through, 1e3 * far_, 1e3 * off);
  // out of the front, what is 6 cm behind it has to get 12 cm before it
  check(far_ < .2, "folds in a thin board stay there or come out of its front"), check(off < 1e-4, "and what is far from it isn't touched");
}
int main(void) {
  setvbuf(stdout, NULL, _IOLBF, 1024);
  static double block[24];
  static double plane[12] = {-5, -5, 0, 5, -5, 0, -5, 5, 0, 5, 5, 0};
  static const int sides[36] = {0,2,1,1,2,3, 4,5,6,5,7,6, 0,1,4,1,5,4, 2,6,3,3,6,7, 0,4,2,2,4,6, 1,3,5,3,7,5};
  cloth_solid jelly = {.density = 1000, .young = 2e4, .damping = .02, .friction = .5, .thickness = 2e-3}, two[2] = {jelly, jelly};
  cloth_fabric f = {.density = .2, .warp = 1000, .weft = 1000, .shear = 30, .bend_warp = 1e-5, .bend_weft = 1e-5, .friction = .4, .thickness = 1e-3, .drag = 2};
  const char *half = getenv("PHYSIKA_HALF");
  int only = half && !strcmp(half, "card");
  for (int c = only; c < (half && !strcmp(half, "processor") ? 1 : 2); c++) {
    const char *device = c ? CARD_ : "cpu";
    if (c && strncmp(cloth_devices(), CARD_, strlen(CARD_))) { puts("SKIP card: no card here"); if (only) return 77; break; }
    thicker(device, f, sides);
    calm(device, f, jelly, plane, sides);
    board(device, f, sides);
    points = tris = 0, box(0, 0, 0, .2, 0), box(.17, .03, .04, .2, 1);
    cloth_scene s = {.solid = two, .solids = 2, .solid_of = of};
    run(&s, device, "two solids come out of each other", 0, 1);
    /* a third of the sheet is 5 mm deep in the block. It belongs where most of it is */
    for (int i = 0; i < 8; i++) block[3 * i] = i & 1 ? .2 : -.2, block[3 * i + 1] = i & 2 ? .5 : -.2, block[3 * i + 2] = i & 4 ? .005 : -.3;
    double o[] = {.12, 0, 0}, a[] = {.3, 0, 0}, b[] = {0, .3, 0};
    points = tris = 0, side(o, a, b, 0);
    cloth_scene q = {.fabric = &f, .fabrics = 1, .body = block, .body_points = 8, .body_triangle = sides, .body_triangles = 12, .body_thickness = 1e-3};
    run(&q, device, "a sheet comes out of a block", -2, 2);
    double o2[] = {.36, .05, -.005}, a2[] = {.2, 0, .03}, b2[] = {0, .2, .01};
    side(o2, a2, b2, 0);
    cloth_scene k = {.fabric = &f, .fabrics = 1};
    run(&k, device, "two sheets come out of each other", 0, 2);
    /* they cut each other from the rim of one to the rim of the other: neither is cut in two */
    points = tris = 0;
    double o6[] = {0, 0, 0}, a6[] = {.4, 0, 0}, b6[] = {0, .4, 0}, o7[] = {.02, .02, -.005}, a7[] = {.4, 0, .012}, b7[] = {0, .4, .002};
    side(o6, a6, b6, 0), side(o7, a7, b7, 0);
    run(&k, device, "two layers that cut each other at a slight angle come apart", 0, 1);
    /* a wave goes through the ground six times, half of it is under it, and each trough comes up */
    points = tris = 0;
    double o8[] = {-.15, -.15, .004};
    side(o8, a, b, 0), ground = 0;
    for (int i = 0; i < points; i++) p[3 * i + 2] += i / (N + 1) % 2 ? -.012 : .012;
    cloth_scene w = {.fabric = &f, .fabrics = 1, .body = plane, .body_points = 4, .body_triangle = sides, .body_triangles = 2, .body_thickness = 1e-3};
    run(&w, device, "a wave comes out of the ground", -9.81, 2), ground = -1e9;
    /* a held sheet lies folded over, a centimetre between its layers. A corner that starts between them goes back over the upper one,
       though the lower one is closer */
    double fo[] = {0, 0, .01}, fa[] = {.3, 0, 0}, fe[] = {0, 0, -.01}, lo[] = {0, 0, 0}, so[] = {.17, .1, .002}, sa[] = {.09, 0, .03}, sb[] = {0, .09, .03};
    static double held[600];
    points = tris = 0, side(fo, fa, b, 0), side(fo, fe, b, 0), side(lo, fa, b, 0), weld(0, 0);
    const int folded = points;
    for (int i = 0; i < 600; i++) held[i] = i < folded ? -1 : 0;
    side(so, sa, sb, 0);
    cloth_scene y = {.fabric = &f, .fabrics = 1, .hold = held};
    run(&y, device, "a corner comes out of a fold", 0, 2);
    double least = 1;
    for (int i = folded; i < points; i++) least = fmin(least, x[3 * i + 2]);
    printf("     lowest point %.2f mm over the upper layer\n", 1e3 * (least - .01)), check(least > .01, "on the side it came from");
    /* what starts closer than it is thick makes room and isn't thrown: 4 mm over a table that it is kept 15 mm from, and .3 mm apart at 1 mm */
    cloth_fabric far_ = f;
    far_.thickness = .02;
    double o9[] = {0, 0, .004};
    points = tris = 0, side(o9, a, b, 0);
    cloth_scene l = {.fabric = &far_, .fabrics = 1, .body = plane, .body_points = 4, .body_triangle = sides, .body_triangles = 2, .body_thickness = .01};
    run(&l, device, "a sheet close over a table", -9.81, .3);
    double high = 0;
    for (int i = 0; i < points; i++) high = fmax(high, x[3 * i + 2]);
    printf("     it lies %.1f mm over the table\n", 1e3 * high), check(high > .012 && high < .017, "stays there");
    double p0[] = {0, 0, 0}, p1[] = {.007, .003, .0003};
    points = tris = 0, side(p0, a, b, 0), side(p1, a, b, 0);
    run(&k, device, "two sheets close to each other", 0, .3);
    /* two blocks in each other beside them: their surface is cut finer at the crease while the layers come apart */
    static double two_[48];
    static int skin_[72];
    for (int i = 0; i < 48; i++) two_[i] = i < 24 ? (double[]){i / 3 & 1 ? .3 : -.3, i / 3 & 2 ? .7 : -.3, i / 3 & 4 ? -.02 : -.4}[i % 3]
                                                  : (double[]){i / 3 & 1 ? .8 : .2, i / 3 & 2 ? .6 : -.2, i / 3 & 4 ? -.03 : -.5}[i % 3];
    for (int i = 0; i < 72; i++) skin_[i] = sides[i % 36] + (i < 36 ? 0 : 8);
    points = tris = 0, side(o6, a6, b6, 0), side(o7, a7, b7, 0);
    cloth_scene z = {.fabric = &f, .fabrics = 1, .body = two_, .body_points = 16, .body_triangle = skin_, .body_triangles = 24, .body_thickness = 1e-3};
    run(&z, device, "two layers come apart beside a crease", -2, 2);
    double deep[] = {0, .001, .04};
    const char *how[] = {"a cube stands on the ground", "a cube starts 1 mm in the ground", "a cube starts 4 cm in the ground"};
    for (int i = c ? 0 : 2; i < 3; i++) { /* the processor takes ten seconds for each */
      points = tris = 0, box(0, 0, -deep[i], .2, 0), ground = 0;
      cloth_scene g = {.solid = &jelly, .solids = 1, .solid_of = of, .body = plane, .body_points = 4, .body_triangle = sides, .body_triangles = 2, .body_thickness = 1e-3};
      run(&g, device, how[i], -9.81, 2), ground = -1e9;
    }
  }
  puts(bad ? "FAIL" : "PASS");
  return bad != 0;
}
