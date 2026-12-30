/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Nets: points with a mass and struts between them, on the processor and on a card if there is one. Known answers first,
 * then a net, wires and loose points that fall on cloth and on a block. */
#include "../include/physika_cloth.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int bad;
static void check(int ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; }
static const cloth_fabric net = {.friction = .5, .thickness = 2e-3, .grip = 1};
static cloth_solver *start(cloth_scene *s, const char *device, int steps) {
  cloth_options o = {.size = sizeof o, .device = device, .threads = 4, .steps = steps, .count = 1};
  s->size = sizeof *s;
  cloth_solver *a = cloth_new(s, &o);
  if (!a) printf("     %s\n", cloth_error());
  check(a != NULL, "a scene");
  return a;
}
static double apart(const double *a, const double *b) { return sqrt(pow(a[0] - b[0], 2) + pow(a[1] - b[1], 2) + pow(a[2] - b[2], 2)); }

static void collapsed(const char *device) {
  double rest[6] = {0}, mass[] = {1, 1}, k = 1000, length = .1, x[6];
  int pair[] = {0, 1};
  cloth_scene s = {.points = 2, .fabrics = 1, .struts = 1, .rest = rest, .mass = mass, .fabric = &net,
                   .strut = pair, .strut_length = &length, .strut_pull = &k, .strut_push = &k};
  cloth_solver *q = start(&s, device, 16);
  if (!q) return;
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 48.};
  check(cloth_step(q, &m, NULL) == 0, "compressed link starting at zero separation");
  cloth_read(q, x, NULL);
  check(x[0] > .01 && fabs(x[0] + x[3]) < 1e-6, "coincident points push apart along X with equal reactions");
  cloth_free(q);
}

/* Two points of 1 kg and a spring of 1000 N/m that is drawn 5 cm: 7.1 swings a second, and with 4 N s/m it loses e^-4 a second. */
static void swing(const char *device) {
  double rest[] = {0, 0, 0, .1, 0, 0}, from[] = {-.025, 0, 0, .125, 0, 0}, mass[] = {1, 1}, k = 1000, c[] = {0, 4}, x[6];
  int wire[] = {0, 1, 1}, strut[] = {0, 1};
  for (int d = 0; d < 2; d++) {
    cloth_scene s = {.points = 2, .triangles = 1, .fabrics = 1, .struts = 1, .rest = rest, .start = from, .triangle = wire, .fabric = &net, .mass = mass,
                     .strut = strut, .strut_pull = &k, .strut_push = &k, .strut_damping = c + d};
    cloth_solver *a = start(&s, device, 256);
    cloth_motion m = {.size = sizeof m, .seconds = 1 / 24.};
    double worst = 0, w = sqrt(2 * k - c[d] * c[d]);
    for (int f = 1; a && f <= 12; f++) {
      if (cloth_step(a, &m, NULL)) check(0, cloth_error());
      cloth_read(a, x, NULL);
      double t = f / 24., now = .05 * exp(-c[d] * t) * (cos(w * t) + c[d] / w * sin(w * t));
      worst = fmax(worst, fabs(apart(x, x + 3) - .1 - now));
    }
    printf("     damping %g: at most %.2f mm from the known swing of 50\n", c[d], 1e3 * worst);
    check(worst < (strcmp(device, "cpu") ? .015 : .005), "a spring swings as it should"); /* a card's steps calm what is as fast as this */
    cloth_free(a);
  }
}
/* A point on a spring to a place that moves on evenly: with damping it is soon there. And one that sinks through air. */
static void follow(const char *device) {
  double rest[] = {0, 0, 0, 1, 0, 0, 2, 0, 0}, mass[] = {1, 1, 2}, hold[] = {500, 500, 0}, calm[] = {0, 40, 0}, drag[] = {0, 0, 20}, to[9], x[9], v[9], late[2] = {0};
  int point[] = {0, 0, 0, 1, 1, 1, 2, 2, 2};
  cloth_scene s = {.points = 3, .triangles = 3, .fabrics = 1, .rest = rest, .triangle = point, .fabric = &net, .mass = mass, .hold = hold, .hold_damping = calm, .drag = drag};
  cloth_solver *a = start(&s, device, 64);
  memcpy(to, rest, sizeof to);
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .target = to, .gravity = {0, 0, -9.81}};
  for (int f = 1; a && f <= 24; f++) {
    to[1] = to[4] = f / 24.;
    if (cloth_step(a, &m, NULL)) check(0, cloth_error());
    cloth_read(a, x, v);
    if (f > 18) for (int i = 0; i < 2; i++) late[i] = fmax(late[i], fabs(to[3 * i + 1] - x[3 * i + 1]));
  }
  printf("     late by %.2f mm without damping, %.3f mm with it; it sinks by %.4f m/s of %.4f, the held one hangs %.2f mm low of %.2f\n", 1e3 * late[0], 1e3 * late[1], -v[8], 9.81 / 20, -1e3 * x[5], 9.81 / .5);
  check(late[0] > .03 && late[1] < 1e-4 && fabs(v[8] + 9.81 / 20) < 1e-3 && fabs(x[5] + 9.81 / 500) < 1e-4, "damping of a held point is against its goal, air by the point");
  cloth_free(a);
}
/* A wire of 20 points hangs: each spring carries what is below it. */
static void hang(const char *device) {
  enum { N = 20 };
  double rest[3 * N] = {0}, mass[N], hold[N] = {-1}, pull[N], calm[N], x[3 * N], low = 0;
  int wire[3 * N], strut[2 * N];
  for (int i = 0; i < N; i++) rest[3 * i + 2] = -.05 * i, mass[i] = .1, pull[i] = 2000, calm[i] = 200;
  for (int i = 0; i + 1 < N; i++) wire[3 * i] = strut[2 * i] = i, wire[3 * i + 1] = wire[3 * i + 2] = strut[2 * i + 1] = i + 1, low += .05 + (N - 1 - i) * .1 * 9.81 / 2000;
  cloth_scene s = {.points = N, .triangles = N - 1, .fabrics = 1, .struts = N - 1, .rest = rest, .triangle = wire, .fabric = &net, .mass = mass, .hold = hold,
                   .strut = strut, .strut_pull = pull, .strut_push = pull, .strut_damping = calm};
  cloth_solver *a = start(&s, device, 0);
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}};
  for (int f = 0; a && f < 72; f++) cloth_step(a, &m, NULL);
  if (a) cloth_read(a, x, NULL);
  printf("     hangs %.2f mm down of %.2f\n", -1e3 * x[3 * N - 1], 1e3 * low);
  check(fabs(-x[3 * N - 1] - low) < 2e-4, "a wire hangs as long as its springs say");
  cloth_free(a);
}
/* On a block with a cloth on it: a net, a wire across it, one along another, and some points. Crossings and rest. */
static void heap(const char *device, double *end) {
  enum { N = 13, NN = N * N, W = 24, L = 5, P = 2 * NN + 3 * W + L };
  static double rest[3 * P], mass[P], x[3 * P], v[3 * P];
  static int tri[3 * (4 * NN + 3 * W + L)], of[4 * NN + 3 * W + L], strut[40 * NN];
  static double pull[20 * NN], push[20 * NN], calm[20 * NN];
  double block[24];
  int side[36] = {0,2,1,1,2,3, 4,5,6,5,7,6, 0,1,4,1,5,4, 2,6,3,3,6,7, 0,4,2,2,4,6, 1,3,5,3,7,5}, t = 0, k = 0;
  for (int i = 0; i < 8; i++) block[3 * i] = i & 1 ? .4 : .2, block[3 * i + 1] = i & 2 ? .45 : .15, block[3 * i + 2] = i & 4 ? .2 : -.2;
#define STRUT(a, b, stiff) (strut[2 * k] = a, strut[2 * k + 1] = b, pull[k] = push[k] = (stiff), calm[k++] = .3)
  for (int q = 0; q < 2; q++) /* cloth, then the net */
    for (int i = 0; i < NN; i++) {
      int a = q * NN + i, u = i % N, w = i / N;
      rest[3 * a] = .05 * u, rest[3 * a + 1] = .05 * w, rest[3 * a + 2] = .21 + .05 * q, mass[a] = q ? .02 : 0;
      if (u + 1 < N && w + 1 < N) {
        int b[] = {a, a + 1, a + N + 1, a, a + N + 1, a + N};
        memcpy(tri + 3 * t, b, sizeof b), of[t] = of[t + 1] = q, t += 2;
        if (q) STRUT(a, a + N + 1, 50), STRUT(a + 1, a + N, 50);
      }
      if (q && u + 1 < N) STRUT(a, a + 1, 400);
      if (q && w + 1 < N) STRUT(a, a + N, 400);
    }
  for (int q = 0; q < 3; q++)
    for (int i = 0; i < W; i++) {
      int a = 2 * NN + q * W + i;
      double u = .05 + .5 * i / (W - 1);
      rest[3 * a] = q ? u : .3, rest[3 * a + 1] = q ? .3 : u, rest[3 * a + 2] = .3 + .03 * q, mass[a] = .01;
      if (i + 1 < W) tri[3 * t] = a, tri[3 * t + 1] = tri[3 * t + 2] = a + 1, of[t++] = 1, STRUT(a, a + 1, 500);
    }
  for (int i = 0; i < L; i++) {
    int a = 2 * NN + 3 * W + i;
    rest[3 * a] = .25 + .02 * i, rest[3 * a + 1] = .31, rest[3 * a + 2] = .42, mass[a] = .005;
    tri[3 * t] = tri[3 * t + 1] = tri[3 * t + 2] = a, of[t++] = 1;
  }
  cloth_fabric two[] = {{.density = .2, .warp = 2000, .weft = 2000, .shear = 30, .bend_warp = 1e-5, .bend_weft = 1e-5, .friction = .5, .thickness = 1e-3, .drag = 1}, net};
  two[1].drag = 1;
  cloth_scene s = {.points = P, .triangles = t, .fabrics = 2, .struts = k, .rest = rest, .triangle = tri, .fabric = two, .fabric_of = of, .mass = mass,
                   .strut = strut, .strut_pull = pull, .strut_push = push, .strut_damping = calm, .body = block, .body_points = 8, .body_triangle = side, .body_triangles = 12, .body_thickness = 1e-3};
  cloth_solver *a = start(&s, device, 0);
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}};
  int crossed = 0, unsolved = 0;
  double seconds = 0, least = 1;
  for (int f = 0; a && f < 36; f++) {
    cloth_report r = {.size = sizeof r};
    if (cloth_step(a, &m, &r)) { check(0, cloth_error()); break; }
    crossed += r.crossed + r.through, unsolved += r.unsolved, seconds += r.seconds;
  }
  if (!a) return;
  cloth_read(a, x, v);
  /* the wires that lie along each other, one of them had to stay above the other or beside it, never in it */
  for (int i = 0; i < W; i++)
    for (int j = 0; j + 1 < W; j++) {
      const double *p = x + 3 * (2 * NN + 2 * W + i), *b = x + 3 * (2 * NN + W + j), *c = b + 3;
      double l = 0, y = 0, d[3];
      for (int q = 0; q < 3; q++) l += (c[q] - b[q]) * (c[q] - b[q]), y += (p[q] - b[q]) * (c[q] - b[q]);
      y = fmin(1, fmax(0, y / l));
      for (int q = 0; q < 3; q++) d[q] = b[q] + y * (c[q] - b[q]);
      least = fmin(least, apart(p, d));
    }
  printf("     %s %.1f s, %d crossed, %d unsolved, wires at least %.2f mm apart\n", cloth_device(a), seconds, crossed, unsolved, 1e3 * least);
  check(!crossed && !unsolved, "nothing crossed, all solved");
  check(least > 5e-4, "one wire lies on the other");
  memcpy(end, x, sizeof x);
  cloth_free(a);
}
/* What starts right on a floor stays on it, whichever way that looks, and a point over two bodies that cross each other gets an answer. */
static void lies(const char *device) {
  double floor[] = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0}, rest[] = {-.25, -.1, 0, .25, -.1, 0, .3, -.2, 0, 0, 0, 0, 1, 1, 0}, mass[] = {.01, .01, .01, .01, .01}, k = 100, x[15];
  int faces[2][6] = {{0, 1, 2, 0, 2, 3}, {2, 1, 0, 3, 2, 0}}, all[] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4}, strut[] = {0, 1};
  double cross[] = {-1, -1, -1, 1, -1, 1, 1, 1, 1, -1, 1, -1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1}, over[] = {0, 0, .25};
  int slopes[] = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7}, one[] = {0, 0, 0};
  for (int d = 0; d < 3; d++) {
    cloth_scene s = {.points = 5, .triangles = 4, .fabrics = 1, .struts = 1, .rest = rest, .triangle = all, .fabric = &net, .mass = mass, .strut = strut,
                     .strut_pull = &k, .strut_push = &k, .body_points = 4, .body_triangles = 2, .body = floor, .body_triangle = faces[d % 2]};
    if (d == 2)
      s = (cloth_scene){.points = 1, .triangles = 1, .fabrics = 1, .rest = over, .triangle = one, .fabric = &net, .mass = mass,
                        .body_points = 8, .body_triangles = 4, .body = cross, .body_triangle = slopes};
    cloth_solver *a = start(&s, device, 0);
    cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}, .body = s.body};
    double low = 1;
    for (int f = 0; a && f < 8; f++) {
      cloth_report r = {.size = sizeof r};
      if (cloth_step(a, &m, &r)) { check(0, cloth_error()); break; }
      cloth_read(a, x, NULL);
      for (int i = 0; i < s.points; i++) low = fmin(low, x[3 * i + 2]);
    }
    printf("     lowest %.2f mm\n", 1e3 * low);
    check(low > 0, d < 2 ? "a wire and points that start on a floor stay on it" : "a point falls between two bodies that cross");
    cloth_free(a);
  }
}

/* A wire of a net whose tip is drawn .75 mm over a triangle of the same net, nearer than it is thick. An edge without faces has no
 * side, so whatever is near it is in front of it: the tip falls no further than .8 of that. */
static void tip(const char *device) {
  double rest[] = {0, 0, 0, .1, 0, 0, .05, .1, 0, 0, 0, .05, .05, .04, .05, .05, .04, .00075}, mass[] = {.01, .01, .01, .01, .01, .01}, hold[] = {-1, -1, -1, -1, -1, 0}, x[18];
  int part[] = {0, 1, 2, 0, 3, 3, 3, 4, 4, 4, 5, 5}, strut[] = {0, 1, 1, 2, 2, 0, 0, 3, 3, 4, 4, 5};
  double pull[] = {1, 1, 1, 1, 1, 1};
  cloth_scene s = {.points = 6, .triangles = 4, .fabrics = 1, .struts = 6, .rest = rest, .triangle = part, .fabric = &net, .mass = mass, .strut = strut, .strut_pull = pull, .strut_push = pull, .hold = hold};
  cloth_solver *a = start(&s, device, 64);
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .target = rest, .gravity = {0, 0, -9.81}};
  double low = 1;
  for (int f = 0; a && f < 24; f++) {
    if (cloth_step(a, &m, NULL)) check(0, cloth_error());
    cloth_read(a, x, NULL);
    low = fmin(low, x[17]);
  }
  printf("     the tip of a wire, .75 mm over its own net, sinks to %.3f mm\n", 1e3 * low);
  check(low > 3e-4 && low < 7.4e-4, "a wire holds off its own net");
  cloth_free(a);
}
int main(int argc, char **argv) { /* any argument: the card alone */
  (void)argv;
  char card[64] = "";
  sscanf(cloth_devices(), "%63[^\t]", card);
  static double end[2][4000];
  for (int d = argc > 1; d < 2; d++) {
    const char *device = d ? card : "cpu";
    if (d && !strcmp(card, "cpu")) { puts("SKIP card: no card here"); if (argc > 1) return 77; break; }
    printf("%s\n", device);
    collapsed(device), swing(device), follow(device), hang(device), lies(device), tip(device), heap(device, end[d]);
  }
  double none[] = {0, 0, 0, 1, 0, 0};
  int wire[] = {0, 1, 1};
  cloth_scene s = {.size = sizeof s, .points = 2, .triangles = 1, .fabrics = 1, .rest = none, .triangle = wire, .fabric = &net};
  cloth_solver *none_ = cloth_new(&s, NULL);
  check(!none_, cloth_error());
  cloth_fabric f = {.density = .1, .warp = 1000, .weft = 1000, .thickness = 1e-3};
  s.fabric = &f, none_ = cloth_new(&s, NULL);
  check(!none_, cloth_error());
  double mass[] = {1, 1};
  s.fabric = &net, s.mass = mass, s.seams = 1, s.seam = wire;
  none_ = cloth_new(&s, NULL);
  check(!none_ && strstr(cloth_error(), "of a net"), "a stitch cannot join the points of a net");
  return bad;
}
