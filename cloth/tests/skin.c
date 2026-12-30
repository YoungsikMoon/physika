/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Hair between thin fins, shaken hard: at the end of no frame does any go through a face, no segment changes its length, and at rest nothing is turned. skin [device] */
#include "../include/physika_hair.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { WIDE = 20, HAIRS = WIDE * WIDE, POINTS = 9, FINS = 6, BOXES = FINS + 1 };
static const double LONG = .04, THICK = .002; /* of hair, of a fin */
static double body0[24 * BOXES], body[24 * BOXES], point[3 * HAIRS * POINTS], x[3 * HAIRS * POINTS];
static int tri[36 * BOXES], first[HAIRS + 1];

static void box(int k, double x0, double x1, double y0, double y1, double z0, double z1) {
  static const int face[12][3] = {{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4}, {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}};
  for (int i = 0; i < 8; i++) body0[24 * k + 3 * i] = i & 1 ? x1 : x0, body0[24 * k + 3 * i + 1] = i & 2 ? y1 : y0, body0[24 * k + 3 * i + 2] = i & 4 ? z1 : z0;
  for (int f = 0; f < 12; f++) for (int c = 0; c < 3; c++) tri[36 * k + 3 * f + c] = 8 * k + face[f][c];
}
static void turned(const double *p, double a, double *q) { /* about y, through a point 5 cm below */
  double z = p[2] + .05, u = p[0] * cos(a) + z * sin(a), v = -p[0] * sin(a) + z * cos(a), y = p[1];
  q[0] = u, q[1] = y, q[2] = v - .05;
}
static double volume(const double *a, const double *b, const double *c, const double *d) {
  double u[3], v[3], w[3];
  for (int k = 0; k < 3; k++) u[k] = b[k] - a[k], v[k] = c[k] - a[k], w[k] = d[k] - a[k];
  return u[0] * (v[1] * w[2] - v[2] * w[1]) + u[1] * (v[2] * w[0] - v[0] * w[2]) + u[2] * (v[0] * w[1] - v[1] * w[0]);
}
static int through(void) { /* hairs that go through a face */
  int n = 0;
  for (int h = 0; h < HAIRS; h++) {
    int in = 0;
    for (int i = first[h]; i < first[h + 1] - 1 && !in; i++)
      for (int t = 0; t < 12 * BOXES && !in; t++) {
        const double *p = x + 3 * i, *q = p + 3, *a = body + 3 * tri[3 * t], *b = body + 3 * tri[3 * t + 1], *c = body + 3 * tri[3 * t + 2];
        double u = volume(a, b, c, p), v = volume(a, b, c, q);
        if (u * v >= 0) continue;
        double d = volume(p, q, a, b), e = volume(p, q, b, c), f = volume(p, q, c, a);
        in = (d > 0 && e > 0 && f > 0) || (d < 0 && e < 0 && f < 0);
      }
    n += in;
  }
  return n;
}

/* Both roots grow on one box, inside a second one. Any crossing is on the way out.
 * Moving the second box away frees both. */
static int overlap(const char *device, double top) {
  box(0, -.06, .06, -.06, .06, -.01, 0);
  box(1, -.03, .03, -.03, .03, -.005, top);
  int start[] = {0, 2, 4};
  double comb[] = {-.01,0,0, -.01,0,.003, .01,0,0, .01,0,.009};
  hair_scene s = {.size = sizeof s, .hairs = 2, .points = 4, .first = start, .point = comb, .fibre = {.diameter = .00025},
                  .body_points = 16, .body_triangles = 24, .body = body0, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  int failed = 0;
  for (int f = 0; f < 3; f++) {
    if (f == 1) box(1, -.03, .03, -.03, .03, -.02, -.01);
    hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .body = body0};
    hair_report r = {.size = sizeof r};
    if (hair_step(a, &m, &r)) { failed = 1; break; }
    printf("overlap frame %d: %d caught\n", f, r.caught);
    if (!f || f == 2) failed |= r.caught != (f ? 0 : 2);
  }
  hair_free(a);
  return failed;
}

/* A bristle 2 mm above a solid is not attached to it, even at 10 mm Distance. */
static int loose(const char *device) {
  box(0, -.06, .06, -.06, .06, -.01, 0);
  int start[] = {0, 2};
  double comb[] = {-.015,0,.002, -.005,0,-.006};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 2, .first = start, .point = comb, .fibre = {.diameter = .00025, .damping = .003},
                  .body_points = 8, .body_triangles = 12, .body = body0, .body_triangle = tri, .gap = .01};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 24};
  hair_report r = {.size = sizeof r};
  int failed = hair_step(a, &m, &r);
  hair_free(a);
  printf("free bristle above collar: %d caught\n", r.caught);
  return failed || r.caught != 1;
}

/* The first segment of a short, stiff hair starts pointing into the skin. The clamp must let it come out. */
static int buried(const char *device, int sheet) {
  box(0, -.06, .06, -.06, .06, -.01, 0);
  int start[] = {0, 4};
  double comb[] = {-.015,0,0, -.005,0,-.0015, .005,0,.001, .015,0,.005};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 4, .first = start, .point = comb,
                  .fibre = {.diameter = 150e-6, .damping = .003, .grip = .3, .air = 1}, .hold = 1, .gravity = {0, 0, -9.81},
                  .body_points = 8, .body_triangles = 12, .body = body0, .body_triangle = tri};
  if (sheet) {
    s.body_triangles = 2;
    s.body_triangle = tri + 6;
    if (sheet < 0) for (int i = 6; i < 12; i += 3) { int v = tri[i]; tri[i] = tri[i + 1]; tri[i + 1] = v; }
  }
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .root = comb, .gravity = {0, 0, -9.81}};
  hair_report r = {.size = sizeof r};
  int failed = 0;
  for (int f = 0; f < 12; f++) {
    if (hair_step(a, &m, &r)) { failed = 1; break; }
    hair_read(a, x, NULL);
    if (f >= 6 && (r.caught || r.turned || !(x[5] > 0 && x[8] > 0 && x[11] > 0))) failed = 1;
  }
  hair_free(a);
  printf("first segment drawn into skin: ends %.3f mm above it\n", 1e3 * x[5]);
  return failed;
}

/* Approach an attached root from above or below, or cross a bristle
 * wholly inside the box. Only the buried bristle is caught. */
static int approach(const char *device, double root, double top, double length) {
  int inside = root == 0;
  double side = root < 0 ? -1 : 1;
  box(0, -.01, .01, -.01, top, -.01, inside ? .01 : 0);
  box(1, -.01, .01, -.01, .01, .02 * side, .03);
  int start[] = {0,2};
  double comb[] = {0,0,root, 0,0,.002};
  if (root > 0) comb[3] = length, comb[5] = root;
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 2, .first = start, .point = comb, .fibre = {.diameter = .00025},
                  .body_points = 12, .body_triangles = 14, .body = body0, .body_triangle = tri, .gap = inside ? .001 : .01};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  int failed = 0;
  for (int f = 0; f < 2; f++) {
    if (f) box(1, -.01, .01, -.01, .01, inside ? .001 : .00015 * side, .03);
    hair_motion m = {.size = sizeof m, .seconds = 1. / 384, .body = body0};
    hair_report r = {.size = sizeof r};
    if (hair_step(a, &m, &r)) { failed = 1; break; }
    printf("sheet near root at %.2f mm: %d caught, %d turned\n", 1e3 * root, r.caught, r.turned);
    failed |= r.caught != inside || r.turned != 0;
  }
  hair_free(a);
  return failed;
}

/* The root is just below the open edge. The bristle leaves on top. */
static int lip(const char *device) {
  int start[] = {0,2}, faces[] = {0,1,2, 1,3,2};
  double comb[] = {0,0,-1e-5, .003,0,.002};
  double plate[] = {0,-.01,0, .01,-.01,0, 0,.01,0, .01,.01,0};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 2, .first = start, .point = comb, .fibre = {.diameter = .00025},
                  .body_points = 4, .body_triangles = 2, .body = plate, .body_triangle = faces};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384};
  hair_report r = {.size = sizeof r};
  int failed = hair_step(a, &m, &r);
  hair_read(a, x, NULL);
  hair_free(a);
  printf("root at rim: %.3f mm, %d turned, %d caught\n", 1e3*x[5], r.turned, r.caught);
  return failed || r.turned || r.caught || x[5] < .0019;
}

/* A buried bristle with no face in contact range. Count free points. */
static int deep(const char *device) {
  box(0, -.5, .5, -.5, .5, -.5, .5);
  int start[] = {0,3};
  double comb[] = {0,0,0, 0,0,.005, 0,0,.01};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 3, .first = start, .point = comb, .fibre = {.diameter = .00025},
                  .body_points = 8, .body_triangles = 12, .body = body0, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384};
  hair_report r = {.size = sizeof r};
  int failed = hair_step(a, &m, &r);
  hair_free(a);
  printf("at centre of cube: %d caught, %d inside\n", r.caught, r.through);
  return failed || r.caught != 1 || r.through != 2;
}

int main(int argc, char **argv) {
  const char *device = argc > 1 ? argv[1] : "cpu";
  int failed = 0;
  box(0, -.06, .06, -.06, .06, -.01, 0);
  for (int k = 0; k < FINS; k++) box(k + 1, -.05 + .02 * k - THICK / 2, -.05 + .02 * k + THICK / 2, -.055, .055, .0005, .025);
  for (int h = 0; h < HAIRS; h++)
    for (int i = 0; i < POINTS; i++) { /* slanted, between two fins, longer than these are high */
      double *p = point + 3 * (h * POINTS + i), s = LONG * i / (POINTS - 1);
      p[0] = -.046 + .02 * (h % 5) + .0009 * (h / 5 % 14), p[1] = -.05 + .1 * h / HAIRS + .35 * s, p[2] = 1e-4 + .936 * s;
    }
  for (int h = 0; h <= HAIRS; h++) first[h] = h * POINTS;
  hair_scene s = {.size = sizeof s, .hairs = HAIRS, .points = HAIRS * POINTS, .first = first, .point = point, .fibre = {.diameter = 6e-5, .damping = .002, .grip = .3, .friction = .3, .air = 1}, .hold = 1,
                  .body_points = 8 * BOXES, .body_triangles = 12 * BOXES, .body = body0, .body_triangle = tri};
  s.gravity[2] = -9.81;
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  double root[3 * HAIRS], turn[4 * HAIRS], off = 0;
  int most = 0, segments = 0, caught = 0, late = 0;
  for (int f = 1; f <= 60; f++) {
    double w = f <= 24 ? .9 * sin(2 * M_PI * 4 * f / 24.) * (f < 24) : 0; /* four times a second, 50 degrees to each side */
    for (int h = 0; h < HAIRS; h++) turned(point + 3 * first[h], w, root + 3 * h), memcpy(turn + 4 * h, (double[]){0, sin(w / 2), 0, cos(w / 2)}, 32);
    for (int i = 0; i < 8 * BOXES; i++) turned(body0 + 3 * i, w, body + 3 * i);
    hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .root = root, .turn = turn, .body = body};
    m.gravity[2] = -9.81;
    hair_report r = {.size = sizeof r};
    if (hair_step(a, &m, &r)) return printf("%s\n", cloth_error()), 1;
    hair_read(a, x, NULL);
    int in = through();
    most = in > most ? in : most, segments += r.turned, caught += r.caught;
    if (f > 48) late += r.turned;
    for (int h = 0; h < HAIRS; h++)
      for (int i = first[h]; i < first[h + 1] - 1; i++) off = fmax(off, fabs(sqrt(pow(x[3 * i + 3] - x[3 * i], 2) + pow(x[3 * i + 4] - x[3 * i + 1], 2) + pow(x[3 * i + 5] - x[3 * i + 2], 2)) / (LONG / (POINTS - 1)) - 1));
  }
  hair_free(a);
  printf("%d hairs between fins of %.0f mm: %d through a face in the worst frame, %d segments turned, %d of them in the last half second at rest, %d hairs caught, length %.1e off\n", HAIRS, 1e3 * THICK, most, segments, late, caught, off);
  failed += most || caught || late || off > 1e-3;
  failed += overlap(device, .006);
  failed += overlap(device, .00001); /* nearer than the lift off the root */
  failed += approach(device, .00003, .012, .00004); /* sheet above the entire guide, below the proposed lift */
  failed += approach(device, .0001, .012, .002);
  failed += approach(device, -.0001, .012, .002);
  failed += approach(device, 0, .012, .002);
  failed += approach(device, 0, .01, .002); /* ray on the shared diagonal */
  failed += loose(device);
  for (int sheet = -1; sheet <= 1; sheet++) failed += buried(device, sheet);
  failed += lip(device);
  failed += deep(device);
  printf(failed ? "FAILED\n" : "all right\n");
  return failed;
}
