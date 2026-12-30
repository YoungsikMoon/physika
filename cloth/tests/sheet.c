/* SPDX-License-Identifier: MIT OR Apache-2.0
 * A body without thickness holds hair on the side where that was drawn, whichever way its faces look: a hood, a scarf, a scalp that was mirrored. sheet [device] */
#include "../include/physika_hair.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { SIDE = 9, FACES = 2 * (SIDE - 1) * (SIDE - 1), MANY = 20, POINTS = 9 };

/* Hair 6 cm long along a sheet that is moved up and down for a second: how many points are on the other side in how many frames.
 * grows: its roots are in the sheet, and it rises to `z` from there. dip: one of its points is drawn that far behind the sheet, and has to come out. */
static int sheet(const char *device, double z, int down, int grows, double dip) {
  double b0[3 * SIDE * SIDE], b[3 * SIDE * SIDE], hair[3 * POINTS * MANY], x[3 * POINTS * MANY], root[3 * MANY], side = z > 0 ? 1 : -1;
  int t[3 * FACES], first[MANY + 1], n = 0, bad = 0;
  for (int i = 0; i < SIDE * SIDE; i++) b0[3 * i] = -.1 + .2 * (i % SIDE) / (SIDE - 1), b0[3 * i + 1] = -.1 + .2 * (i / SIDE) / (SIDE - 1), b0[3 * i + 2] = 0;
  for (int j = 0; j < SIDE - 1; j++)
    for (int i = 0; i < SIDE - 1; i++) {
      int a = j * SIDE + i, q[2][3] = {{a, a + 1, a + SIDE + 1}, {a, a + SIDE + 1, a + SIDE}};
      for (int k = 0; k < 2; k++, n++) t[3 * n] = q[k][0], t[3 * n + 1] = q[k][1 + down], t[3 * n + 2] = q[k][2 - down];
    }
  for (int h = 0; h < MANY; h++)
    for (int i = 0; i < POINTS; i++) {
      double *p = hair + 3 * (h * POINTS + i);
      p[0] = -.033 + .06 * i / (POINTS - 1), p[1] = -.047 + .005 * h, p[2] = !grows ? z : i ? z : 1e-5 * side;
      if (dip && i == 5) p[2] = -dip * side;
    }
  for (int h = 0; h <= MANY; h++) first[h] = POINTS * h;
  hair_scene s = {.size = sizeof s, .hairs = MANY, .points = POINTS * MANY, .first = first, .point = hair, .fibre = {.diameter = 7.4e-5, .damping = .003, .grip = .3, .friction = .3, .air = 1}, .hold = 1,
                  .body_points = SIDE * SIDE, .body_triangles = FACES, .body = b0, .body_triangle = t};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), -1;
  for (int f = 1; f <= 24; f++) {
    double up = .012 * sin(2 * M_PI * f / 12.);
    memcpy(b, b0, sizeof b);
    for (int i = 0; i < SIDE * SIDE; i++) b[3 * i + 2] = up;
    for (int h = 0; h < MANY; h++) memcpy(root + 3 * h, hair + 3 * POINTS * h, 24), root[3 * h + 2] += up;
    hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .root = root, .body = b};
    hair_report r = {.size = sizeof r};
    if (hair_step(a, &m, &r)) return printf("%s\n", cloth_error()), -1;
    hair_read(a, x, NULL);
    if (!dip || f > 12) for (int i = 0; i < POINTS * MANY; i++) bad += i % POINTS && (x[3 * i + 2] - up) * side <= 0;
  }
  hair_free(a);
  return bad;
}

/* Hair that lies flat on a round scalp of a single layer, so flat that its first segment cuts through the curve: how many segments are turned in the last half
 * second at rest. Its own skin, in which its root lies, is no wall in its way. fast: how fast a point moves then, m/s. */
enum { FINE = 41 };
static int cap(const char *device, int down, double *fast) {
  static double b[3 * FINE * FINE];
  static int t[6 * (FINE - 1) * (FINE - 1)];
  double hair[3 * POINTS * MANY], v[3 * POINTS * MANY], round = .08;
  int first[MANY + 1], n = 0, turned = 0;
  for (int i = 0; i < FINE * FINE; i++) {
    double x = -.06 + .12 * (i % FINE) / (FINE - 1), y = -.06 + .12 * (i / FINE) / (FINE - 1);
    b[3 * i] = x, b[3 * i + 1] = y, b[3 * i + 2] = -(x * x + y * y) / (2 * round);
  }
  for (int j = 0; j < FINE - 1; j++)
    for (int i = 0; i < FINE - 1; i++) {
      int a = j * FINE + i, q[2][3] = {{a, a + 1, a + FINE + 1}, {a, a + FINE + 1, a + FINE}};
      for (int k = 0; k < 2; k++, n++) t[3 * n] = q[k][0], t[3 * n + 1] = q[k][1 + down], t[3 * n + 2] = q[k][2 - down];
    }
  for (int h = 0; h < MANY; h++)
    for (int i = 0; i < POINTS; i++) {
      double *p = hair + 3 * (h * POINTS + i), x = -.0413 + .016 * i * .6, y = -.0471 + .005 * h;
      p[0] = x, p[1] = y, p[2] = -(x * x + y * y) / (2 * round) + (i ? 3e-4 : 1e-5);
    }
  for (int h = 0; h <= MANY; h++) first[h] = POINTS * h;
  hair_scene s = {.size = sizeof s, .hairs = MANY, .points = POINTS * MANY, .first = first, .point = hair, .fibre = {.diameter = 7.4e-5, .damping = .003, .grip = .3, .friction = .3, .air = 1}, .hold = 1,
                  .gravity = {0, 0, -9.81}, .body_points = FINE * FINE, .body_triangles = n, .body = b, .body_triangle = t};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), -1;
  for (int f = 1; f <= 48; f++) {
    hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .gravity = {0, 0, -9.81}};
    hair_report r = {.size = sizeof r};
    if (hair_step(a, &m, &r)) return printf("%s\n", cloth_error()), -1;
    if (f > 36) turned += r.turned;
  }
  hair_read(a, NULL, v);
  hair_free(a);
  *fast = 0;
  for (int i = 0; i < POINTS * MANY; i++) *fast = fmax(*fast, sqrt(v[3 * i] * v[3 * i] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2]));
  return turned;
}

/* Only the shorter bristle goes through the sheet. Count it once even when every check finds it, then move the sheet clear. */
static int caught(const char *device) {
  int first[] = {0, 2, 5}, tri[] = {0, 1, 2};
  double x[] = {0, 0, .005, 0, 0, -.005, .02, 0, .005, .02, 0, .01, .02, 0, .02};
  double b[] = {-.1, -.1, 0, .1, -.1, 0, 0, .1, 0};
  hair_scene s = {.size = sizeof s, .hairs = 2, .points = 5, .first = first, .point = x, .fibre = {.diameter = .00025},
                  .body_points = 3, .body_triangles = 1, .body = b, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  int failed = 0;
  for (int f = 0; f < 3; f++) {
    if (f == 1) b[2] = b[5] = b[8] = -.03;
    hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .body = b};
    hair_report r = {.size = sizeof r};
    if (hair_step(a, &m, &r)) { printf("%s\n", cloth_error()); failed = 1; break; }
    printf("frame %d: %d caught, index %d\n", f, r.caught, r.caught_hair);
    failed |= r.caught != (f == 0) || r.caught_hair != (f == 0 ? 0 : -1);
  }
  hair_free(a);
  return failed;
}

/* The guide dips through the flat part and emerges above the slope. The free
 * tip is 9.5 mm clear and should not feel the flat part's plane. */
static int ridge(const char *device, int down) {
  int first[] = {0, 7}, tri[] = {0,1,3, 1,4,3, 1,2,4, 2,5,4};
  double b[] = {-.06,-.06,0, 0,-.06,0, .06,-.06,-.03, -.06,.06,0, 0,.06,0, .06,.06,-.03};
  double x[] = {-.025,0,0, -.015,0,.001, -.005,0,-.0004, .005,0,-.0018, .015,0,-.004, .025,0,-.006, .035,0,-.008};
  if (down) for (int i = 0; i < 12; i += 3) { int k = tri[i]; tri[i] = tri[i + 1]; tri[i + 1] = k; }
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 7, .first = first, .point = x, .fibre = {.diameter = 74e-6, .damping = .003},
                  .body_points = 6, .body_triangles = 4, .body = b, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384};
  int failed = hair_step(a, &m, NULL);
  hair_read(a, x, NULL);
  hair_free(a);
  printf("ridge: dip %.3f mm, tip %.3f mm\n", x[8] * 1e3, x[20] * 1e3);
  return failed || !(x[8] > 0 && fabs(x[20] + .008) < .0005);
}

/* A hair grows from the back of the lower sheet, with the next point
 * closer to a second sheet. The scalp is still below it. */
static int between(const char *device) {
  int first[] = {0, 3}, tri[] = {0,2,1, 3,4,5};
  double b[] = {-.06,-.06,0, .06,-.06,0, 0,.06,0, -.06,-.06,.003, .06,-.06,.003, 0,.06,.003};
  double x[] = {-.01,0,0, 0,0,.002, .01,0,.002};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 3, .first = first, .point = x, .fibre = {.diameter = .00025, .damping = .003},
                  .body_points = 6, .body_triangles = 2, .body = b, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 24};
  int failed = hair_step(a, &m, NULL);
  hair_read(a, x, NULL);
  hair_free(a);
  printf("between sheets: tip %.3f mm\n", 1e3 * x[8]);
  return failed || !(x[5] > 0 && x[5] < .003 && x[8] > 0 && x[8] < .003);
}

/* A guide follows the underside of a curved scalp. Past the bend a
 * second layer is closer. The extension of the flat face is below the tip. */
static int under(const char *device) {
  int first[] = {0, 4}, tri[] = {0,1,3, 1,4,3, 1,2,4, 2,5,4, 6,7,8};
  double b[] = {-.06,-.06,0, 0,-.06,0, .06,-.06,.03, -.06,.06,0, 0,.06,0, .06,.06,.03,
                .001,-.02,-.0002, .04,-.02,.0193, .001,.02,-.0002};
  double x[] = {-.006,0,0, -.002,0,-.0004, .004,0,.0014, .01,0,.0044};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 4, .first = first, .point = x, .fibre = {.diameter = .00025, .damping = .003},
                  .body_points = 9, .body_triangles = 5, .body = b, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 24};
  int failed = hair_step(a, &m, NULL);
  hair_read(a, x, NULL);
  hair_free(a);
  printf("under the bend: first point %.4f mm\n", x[5] * 1e3);
  return failed || !(x[5] < 0);
}

/* The hair dips through the still upper layer. Its tip is nearer the
 * sliding layer underneath, which must not draw it sideways. */
static int layers(const char *device, int folded) {
  int first[] = {0, 3}, tri[] = {0,1,2, 3,5,4, 1,0,3, 1,3,4};
  double b[] = {-.06,-.06,0, .06,-.06,0, 0,.06,0, -.06,-.06,-.002, .06,-.06,-.002, 0,.06,-.002};
  double x[] = {-.01,0,.002, 0,0,-.0015, .01,0,-.0015};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 3, .first = first, .point = x, .fibre = {.diameter = 74e-6, .grip = .3, .damping = .003},
                  .body_points = 6, .body_triangles = folded ? 4 : 2, .body = b, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  for (int j = 3; j < 6; j++) b[3 * j + 1] += .002;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384, .body = b};
  int failed = hair_step(a, &m, NULL);
  hair_read(a, x, NULL);
  hair_free(a);
  printf("sliding lower %s: sideways %.4f mm, above %.4f mm\n", folded ? "fold" : "layer", x[7] * 1e3, x[8] * 1e3);
  return failed || !(fabs(x[7]) < 1e-6 && x[8] > 0);
}

/* Sheet and bristle both move down 2 mm in one step, staying 1 mm apart. */
static int together(const char *device) {
  int first[] = {0, 2}, tri[] = {0, 1, 2};
  double b[] = {-.1,-.1,0, .1,-.1,0, 0,.1,0}, x[] = {-.015,0,.001, -.005,0,.001};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 2, .first = first, .point = x, .fibre = {.diameter = .00025, .damping = .003},
                  .body_points = 3, .body_triangles = 1, .body = b, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  b[2] = b[5] = b[8] = -.002, x[2] = -.001;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384, .root = x, .body = b};
  hair_report r = {.size = sizeof r};
  int failed = hair_step(a, &m, &r);
  hair_read(a, x, NULL);
  hair_free(a);
  printf("moving together: gap %.3f mm, %d through\n", 1e3 * (x[5] - b[2]), r.through);
  return failed || !(x[5] > b[2] && x[5] < 0) || r.through;
}

/* Two perpendicular walls close to 1 mm from a pivot. With a scalp,
 * its normal points into both walls and either exit grazes it. */
static int creaseExit(const char *device, double scalp, int split, int reverse, double *tip) {
  int first[] = {0,2}, tri[] = {0,1,2,3,4,5,6,7,8,6,8,9};
  if (reverse) for (int i = 0; i < 6; ++i) tri[i] = (i+3)%6;
  double b[] = {.01,-.02,-.02, .01,0,.02, .01,.02,-.02,
                -.02,-.02,-.01, .02,-.02,-.01, 0,.02,-.01,
                -scalp,-scalp,-scalp, 0,scalp,0, scalp,-scalp,scalp, scalp,-scalp,scalp};
  if (split) b[21] = b[23] = -scalp, b[25] = scalp; // root on the common diagonal of two triangles
  double a = acos(-1.) / 8, x[] = {0,0,0, .006*cos(a),0,-.006*sin(a)};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 2, .first = first, .point = x, .fibre = {.diameter = 74e-6},
                  .body_points = scalp ? 9 + split : 6, .body_triangles = scalp ? 3 + split : 2, .body = b, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *h = hair_new(&s, &o);
  if (!h) return 1;
  for (int k = 0; k < 3; k++) b[3*k] = .001, b[11+3*k] = -.001;
  hair_motion m = {.size = sizeof m, .seconds = 1./384, .body = b};
  hair_report r = {.size = sizeof r};
  int failed = hair_step(h, &m, &r);
  hair_read(h, x, NULL);
  hair_free(h);
  *tip = x[4];
  printf("crease exit: %d caught, tip %.3f %.3f %.3f mm, scalp %.0f mm%s, reverse %d\n", r.caught, 1e3*x[3], 1e3*x[4], 1e3*x[5], 1e3*scalp, split ? " split" : "", reverse);
  return failed || r.caught || r.through || !(x[3] < .001 && x[5] > -.001 && x[4] > .005);
}

/* A head-on tie goes towards +Y. Resizing the same flat scalp changes
 * the rounding of the root projection, not the geometry of the exit. */
static int freeCrease(const char *device) {
  double a, b, sizes[] = {.020, .010, .012, .077};
  int failed = creaseExit(device, 0, 0, 0, &a);
  for (int split = 0; split < 2; split++) for (int i = 0; i < 4; i++)
    failed |= creaseExit(device, sizes[i], split, 0, &a) || creaseExit(device, sizes[i], split, 1, &b) || fabs(a - b) > 1e-6;
  return failed;
}

/* Two sides close on a slightly bent lock growing into the crease.
 * Its first segment can turn with the second, without folding the tip back. */
static int crease(const char *device) {
  int first[] = {0, 3}, tri[] = {0,1,2, 3,4,5, 6,7,8};
  double b[27] = {[18] = -.1,-.005,-.1, .1,-.005,-.1, 0,-.005,.1}, x[] = {0,0,0, 0,.023,.009, 0,.059,.009};
  for (int i = 0; i < 6; i++) {
    double y = i % 3 == 1 ? .1 : -.1;
    b[3 * i] = (i < 3 ? -1 : 1) * (.03 - .25 * y), b[3 * i + 1] = y, b[3 * i + 2] = (i % 3 - 1) * .2;
  }
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 3, .first = first, .point = x, .fibre = {.diameter = .00025, .damping = .003},
                  .body_points = 9, .body_triangles = 3, .body = b, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  for (int i = 0; i < 6; i++) b[3 * i] += (i < 3 ? 1 : -1) * .0215;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384, .body = b};
  hair_report r = {.size = sizeof r};
  int failed = hair_step(a, &m, &r);
  hair_read(a, x, NULL);
  hair_free(a);
  printf("closing crease: %d caught, height at joint and tip %.3f %.3f mm\n", r.caught, x[5] * 1e3, x[8] * 1e3);
  return failed || r.caught || !(fabs(x[6]) + .25 * x[7] < .0085 && x[8] > x[5]);
}

/* The guide leaves on top and returns beneath the sheet around its open edge. */
static int wrap(const char *device, int down) {
  int first[] = {0,5}, tri[] = {0,1 + down,2 - down};
  double b[] = {-.02,0,0, 0,-.02,0, 0,.02,0};
  double x[] = {-.001,0,0, -.001,0,.0005, .001,0,.0005, .001,0,-.004, -.001,0,-.004};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 5, .first = first, .point = x, .fibre = {.diameter = 74e-6},
                  .body_points = 3, .body_triangles = 1, .body = b, .body_triangle = tri};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384};
  hair_report r = {.size = sizeof r};
  int failed = hair_step(a, &m, &r);
  hair_read(a, x, NULL);
  hair_free(a);
  printf("around rim: first joint %.3f mm, %d caught, %d through\n", 1e3 * x[5], r.caught, r.through);
  return failed || r.caught || r.through || !(x[5] > 0 && x[14] < 0);
}

int main(int argc, char **argv) {
  const char *device = argc > 1 ? argv[1] : "cpu", *kind[] = {"beside a sheet", "that grows on it", "that grows on it and is drawn .5 mm into it"};
  if (!strcmp(device, "cuda") && strncmp(cloth_devices(), "cuda", 4)) return puts("SKIP no card here"), 77;
  int failed = caught(device);
  for (int down = 0; down < 2; down++) failed += wrap(device, down);
  failed += crease(device);
  failed += freeCrease(device);
  failed += together(device);
  failed += between(device);
  failed += under(device);
  failed += layers(device, 0);
  failed += layers(device, 1);
  for (int down = 0; down < 2; down++) failed += ridge(device, down);
  for (int k = 0; k < 12; k++) {
    int bad = sheet(device, k & 1 ? .0015 : -.0015, k >> 1 & 1, k >= 4, k >= 8 ? .0005 : 0);
    printf("faces %-4s, hair %-5s, %s: %d points on the other side\n", k & 2 ? "down" : "up", k & 1 ? "above" : "below", kind[k / 4], bad);
    failed += bad != 0;
  }
  for (int down = 0; down < 2; down++) {
    double fast;
    int turned = cap(device, down, &fast);
    printf("flat on a round scalp of one layer, faces %s: %d segments turned at rest, %.1f mm/s at most\n", down ? "in" : "out", turned, 1e3 * fast);
    failed += turned != 0 || !(fast < .02);
  }
  printf(failed ? "FAILED %d\n" : "all right\n", failed);
  return failed != 0;
}
