/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Hairs in a groom: different lengths, and a lock moving together. groom [device] */
#include "../include/physika_hair.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { HAIRS = 43, MOST = 17 }; /* no whole bundles of 8 or 32 of one length */

static int bake(const char *device, const int *count, int hairs, int only, double *end) {
  static double point[3 * HAIRS * MOST];
  int first[HAIRS + 1] = {0}, n = 0, unsolved = 0;
  double root[3 * HAIRS];
  for (int h = 0, k = 0; h < hairs; h++) {
    if (only >= 0 && h != only) continue;
    for (int i = 0; i < count[h]; i++, n++) point[3 * n] = .03 * i / (count[h] - 1), point[3 * n + 1] = .1 * h, point[3 * n + 2] = 0;
    memcpy(root + 3 * k, point + 3 * first[k], 24);
    first[++k] = n;
  }
  hair_scene s = {.size = sizeof s, .hairs = only < 0 ? hairs : 1, .points = n, .first = first, .point = point, .fibre = {.diameter = 6e-5, .damping = .002}};
  s.gravity[2] = -9.81;
  hair_options o = {.size = sizeof o, .device = device, .tolerance = 5e-6}; /* the last hair stands 4 m off, where floats are .5e-6 apart */
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), -1;
  if (strcmp(hair_device(a), device)) { hair_free(a); return -1; }
  for (int f = 1; f <= 24; f++) {
    for (int h = 0; h < s.hairs; h++) root[3 * h + 2] = .02 * sin(.5 * f); /* up and down, so that they swing */
    hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .root = root};
    m.gravity[2] = -9.81;
    hair_report r = {.size = sizeof r};
    if (hair_step(a, &m, &r)) return printf("%s\n", cloth_error()), -1;
    unsolved += r.unsolved;
  }
  hair_read(a, end, NULL);
  hair_free(a);
  return unsolved;
}

/* The panel gets its answer from hair_device. Naming a device overrides the
 * estimate in either direction, and a missing device is still an error. */
static int choice(int guides, int rows, const char *ask, const char *want) {
  enum { MAX_GUIDES = 35, MAX_ROWS = 13 };
  static double point[3 * MAX_GUIDES * MAX_ROWS];
  int first[MAX_GUIDES + 1];
  if (guides > MAX_GUIDES || rows > MAX_ROWS) return 1;
  for (int h = 0; h < guides; h++) {
    first[h] = h * rows;
    for (int i = 0; i < rows; i++) {
      double *p = point + 3 * (first[h] + i);
      p[0] = .004 * (h % 32), p[1] = .004 * (h / 32), p[2] = -.01 * i;
    }
  }
  first[guides] = guides * rows;
  hair_scene s = {.size = sizeof s, .hairs = guides, .points = first[guides], .first = first, .point = point, .fibre = {.diameter = 74e-6}};
  hair_options o = {.size = sizeof o, .device = ask, .threads = 2};
  hair_solver *a = hair_new(&s, &o);
  int failed = want ? !a || strcmp(hair_device(a), want) : !!a;
  printf("%d guides of %d points, %s: %s%s\n", guides, rows, ask ? ask : "automatic", a ? hair_device(a) : cloth_error(), failed ? " FAILED" : "");
  if (a) hair_free(a);
  return failed;
}

/* The angular determinant of a fine, soft fibre is subnormal in float.
 * A horizontal guide must still fall under its own weight in one step. */
static int fine(const char *device) {
  int first[] = {0, 6};
  double point[18] = {0}, end[18];
  for (int j = 1; j < 6; j++) point[3 * j] = j * .001;
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 6, .first = first, .point = point,
                  .fibre = {.diameter = 2e-6, .young = 4e6, .density = 1320, .damping = .003}};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384, .gravity = {0, 0, -9.81}};
  hair_report r = {.size = sizeof r};
  int bad = hair_step(a, &m, &r);
  hair_read(a, end, NULL);
  hair_free(a);
  printf("fine fibre: tip %.3f um, %d unsolved\n", end[17] * 1e6, r.unsolved);
  return bad || r.unsolved || !(end[17] < -60e-6 && end[17] > -70e-6);
}

/* More than a dispatch of bristles, with a partial group at the end. */
static int bristles(const char *device) {
  enum { N = 2051 };
  static double point[6 * N], root[3 * N], x[6 * N];
  int first[N + 1];
  for (int h = 0; h < N; h++) {
    first[h] = 2 * h;
    point[6 * h] = point[6 * h + 3] = root[3 * h] = .003 * (h % 50);
    point[6 * h + 1] = point[6 * h + 4] = root[3 * h + 1] = .003 * (h / 50);
    point[6 * h + 5] = .01;
    root[3 * h + 2] = .0001;
  }
  first[N] = 2 * N;
  hair_scene s = {.size = sizeof s, .hairs = N, .points = 2 * N, .first = first, .point = point, .fibre = {.diameter = 74e-6}};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384, .root = root};
  hair_report r = {.size = sizeof r};
  int failed = hair_step(a, &m, &r) || !(r.rounds >= 1);
  hair_read(a, x, NULL);
  hair_free(a);
  for (int h = 0; h < N; h++)
    if (!(fabs(x[6 * h + 2] - root[3 * h + 2]) < 1e-7)) return printf("missed bristle %d\n", h), 1;
  return failed;
}

/* A sharp sideways shake moves the root almost 5 mm in a step. The thin tip
 * should stay put. Reusing its prediction across rounds gives it a spurious kick. */
static int proceed(void *p) {
  int *left = p;
  return !*left || --*left;
}
static int shake(const char *device) {
  enum { N = 16 };
  int first[] = {0, N}, left = 0;
  double p[3 * N] = {0}, x[3 * N], root[3] = {0};
  for (int i = 1; i < N; i++) p[3 * i + 2] = -.25 * i / (N - 1);
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = N, .first = first, .point = p,
                  .fibre = {.diameter = 16e-6, .damping = .002}};
  hair_options o = {.size = sizeof o, .device = device, .tolerance = 1e-5, .go_on = proceed, .user = &left};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384, .root = root, .gravity = {0,0,-9.81}};
  char before[65536], after[65536];
  size_t bytes = hair_save(a, before, sizeof before);
  root[0] = .1 * sin(2 * M_PI * 3 / 384.);
  left = 2; /* permit the only substep, then stop before committing */
  int failed = !bytes || bytes > sizeof before || hair_step(a, &m, NULL) != CLOTH_STOPPED ||
               hair_save(a, after, sizeof after) != bytes || memcmp(before, after, bytes);
  if (failed) puts("late cancellation changed the frame");
  left = 0;
  for (int i = 1; i <= 8; i++) {
    root[0] = .1 * sin(2 * M_PI * 3 * i / 384.);
    hair_report r = {.size = sizeof r};
    if (hair_step(a, &m, &r) || r.unsolved) { failed = 1; break; }
    hair_read(a, x, NULL);
    double tip = x[3 * (N - 1)];
    printf("shake %d: root %.4f mm, tip %.6f mm, %.1f rounds\n", i, 1e3 * root[0], 1e3 * tip, r.rounds);
    if (!(fabs(tip) < 2e-5)) failed = 1;
  }
  hair_free(a);
  return failed;
}

/* A lock combed out over the temple and down. At rest, then a sideways toss and time to settle.
 * The tips must travel with the head and swing relative to it. Check the fastest tip over the last quarter second. */
static int toss(const char *device, int hold) {
  enum { N = 25, P = 15 };
  int first[N + 1];
  double points[3 * P * N], roots[3 * N], x[3 * P * N], last[3 * N];
  for (int h = 0; h < N; h++) {
    first[h] = h * P;
    for (int i = 0; i < P; i++) {
      double *p = points + 3 * (first[h] + i), t = .018 * i;
      p[0] = .004 * (h % 5) + .06 * (1 - exp(-t / .06));
      p[1] = .004 * (h / 5);
      p[2] = -t + .04 * (1 - exp(-t / .04));
    }
    memcpy(roots + 3 * h, points + 3 * first[h], 3 * sizeof(double));
  }
  first[N] = N * P;
  hair_scene s = {.size = sizeof s, .hairs = N, .points = N * P, .first = first, .point = points,
                  .fibre = {.diameter = 74e-6, .density = 1320, .damping = .003, .friction = .3, .cling = 2, .air = 1},
                  .hold = hold, .gravity = {0, 0, -9.81}};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  double start = 0, travel = 0, swing = 0, end = 0, speed = 0, breeze = 0;
  for (int f = 1; f <= (hold ? 90 : 12); f++) {
    double dy = f > 12 && f < 36 ? .05 * (1 - cos((f - 12) * 3.141592653589793 / 12)) : 0;
    for (int h = 0; h < N; h++) roots[3 * h + 1] = points[3 * first[h] + 1] + dy;
    hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .root = roots, .gravity = {0, 0, -9.81}};
    if (f > 84) m.wind[1] = .02; /* After it settles, even the middle of a lock feels a light breeze. */
    hair_report r = {.size = sizeof r};
    if (hair_step(a, &m, &r) || r.unsolved) {
      hair_free(a);
      return printf("lock unsolved at frame %d\n", f), 1;
    }
    hair_read(a, x, NULL);
    if (f > 84) {
      int i = 3 * (first[N / 2 + 1] - 1) + 1;
      breeze = x[i] - points[i];
      continue;
    }
    for (int h = 0; h < N; h++) {
      int i = 3 * (first[h + 1] - 1);
      double off = 0, step = 0;
      for (int k = 0; k < 3; k++) {
        double d = x[i + k] - points[i + k], *was = last + 3 * h + k;
        off += d * d;
        if (f > 78) step += (d - *was) * (d - *was);
        *was = d;
      }
      if (f <= 12) start = fmax(start, sqrt(off));
      if (f == 84) end = fmax(end, sqrt(off));
      travel = fmax(travel, last[3 * h + 1]);
      swing = fmax(swing, fabs(last[3 * h + 1] - dy));
      speed = fmax(speed, 24 * sqrt(step));
    }
  }
  hair_free(a);
  if (!hold) {
    printf("unheld lock: drift %.3f mm\n", 1e3 * start);
    return !(start > .02);
  }
  printf("held lock: drift %.3f mm, travel %.1f mm, swing %.1f mm, final error %.3f mm, fastest tip %.3f mm/s\n",
         1e3 * start, 1e3 * travel, 1e3 * swing, 1e3 * end, 1e3 * speed);
  printf("centre tip after a quarter second of breeze: %.3f mm\n", 1e3 * breeze);
  return !(start < .001 && travel > .03 && swing > .03 && end < .001 && speed < .001 && breeze > .0025);
}

/* Gravity puts a straight hanging hair in tension without bending it.
 * Holding the groom should give the same swing as the bare material. */
static double hanging(const char *device, int hold) {
  int first[] = {0, MOST};
  double p[3 * MOST] = {0}, x[3 * MOST];
  for (int i = 1; i < MOST; i++) p[3 * i + 2] = -.3 * i / (MOST - 1);
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = MOST, .first = first, .point = p,
                  .fibre = {.diameter = 74e-6, .density = 1320, .damping = .003, .air = 1}, .hold = hold, .gravity = {0, 0, -9.81}};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), -1;
  double lag = 0;
  for (int f = 1; f <= 24; f++) {
    p[0] = .05 * (1 - cos(f * M_PI / 12));
    hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .root = p, .gravity = {0, 0, -9.81}};
    if (hair_step(a, &m, NULL)) { lag = -1; break; }
    hair_read(a, x, NULL);
    lag = fmax(lag, fabs(x[3 * (MOST - 1)] - p[0]));
  }
  hair_free(a);
  printf("hanging fibre, hold %d: %.3f mm tip lag\n", hold, lag * 1e3);
  return lag;
}

/* Same sizes and even the same two guides, in the other order. */
static int guides(const char *device) {
  int first[] = {0,2,4};
  double x[] = {-.3,0,1, -.3,0,1.000001, .3,0,1, .3,0,1.000001};
  hair_scene s = {.size = sizeof s, .hairs = 2, .points = 4, .first = first, .point = x, .fibre = {.diameter = 74e-6}};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return 1;
  char data[32768];
  size_t n = hair_save(a, data, sizeof data);
  hair_free(a);
  if (!n || n > sizeof data) return 1;
  x[1] = -0.;
  x[6] = x[9] = .1 + .2; /* same guide at working precision */
  a = hair_new(&s, &o);
  if (!a || hair_load(a, data, n)) { printf("round trip: %s\n", cloth_error()); hair_free(a); return 1; }
  hair_free(a);
  x[5] = 1.00000097; /* same float point, 3% shorter segment */
  a = hair_new(&s, &o);
  if (!a || hair_load(a, data, n) != CLOTH_FAILED || !strstr(cloth_error(), "different guides")) { hair_free(a); return 1; }
  hair_free(a);
  x[5] = x[11];
  for (int i = 0; i < 12; i += 3) x[i] = -x[i];
  a = hair_new(&s, &o);
  if (!a) return 1;
  int code = hair_load(a, data, n);
  printf("swapped guides: %d %s\n", code, cloth_error());
  int failed = code != CLOTH_FAILED || !strstr(cloth_error(), "different guides");
  double out[12];
  hair_read(a, out, NULL);
  hair_free(a);
  return failed || !(out[0] > 0 && out[6] < 0);
}

/* Refuse truncation and a foreign layout even with the same byte count. */
static int checkpoint(const char *device) {
  int start[] = {0,2};
  double x[] = {0,0,0, 0,0,.01};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 2, .first = start, .point = x, .fibre = {.diameter = 74e-6}};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  char data[16384];
  size_t n = hair_save(a, data, sizeof data);
  if (n && n <= sizeof data) {
    data[0] ^= 1; /* same byte counts, different row layout */
    if (hair_load(a, data, n) != CLOTH_FAILED || !strstr(cloth_error(), "row layout")) { hair_free(a); return 1; }
    data[0] ^= 1;
  }
  int failed = n > sizeof data || n <= 3 * sizeof(float) || hair_load(a, data, n) ||
               hair_load(a, data, n - 3 * sizeof(float)) != CLOTH_FAILED;
  if (n > sizeof(uint32_t) && n <= sizeof data) {
    data[sizeof(uint32_t)] ^= 1; /* solver format after the row width */
    failed |= hair_load(a, data, n) != CLOTH_FAILED || !strstr(cloth_error(), "solver version");
  }
  printf("version %s, old checkpoint: %s\n", cloth_version(), cloth_error());
  failed |= !strcmp(cloth_version(), "5") || !strcmp(cloth_version(), "6") || !strcmp(cloth_version(), "7") || !strstr(cloth_error(), "bake again");
  hair_free(a);
  return failed;
}

/* A coil winds twice about a vertical axis. Turn the load on its side.
 * A dressed coil must still have two turns under its own weight. */
static int coil(const char *device) {
  enum { N = 41 };
  int first[] = {0, N};
  double p[3*N], x[3*N];
  for (int i = 0; i < N; i++) {
    double angle = i * 3.141592653589793 / 10;
    p[3*i] = .02 * cos(angle), p[3*i+1] = .02 * sin(angle), p[3*i+2] = .0002 * i;
  }
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = N, .first = first, .point = p,
                  .fibre = {.diameter = 74e-6, .damping = .003, .air = 1}, .hold = 1, .gravity = {0,0,-9.81}};
  hair_options o = {.size = sizeof o, .device = device};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .gravity = {9.81,0,0}};
  for (int i = 0; i < 48; i++) if (hair_step(a, &m, NULL)) { hair_free(a); return 1; }
  hair_read(a, x, NULL);
  hair_free(a);
  double spread = 0, turn = 0;
  for (int i = 1; i < N; i++) {
    double *a = x + 3*(i-1), *b = x + 3*i;
    turn += atan2(a[0]*b[1] - a[1]*b[0], a[0]*b[0] + a[1]*b[1]);
  }
  for (int i = 20; i < N; i++) {
    double d2 = 0;
    for (int k = 0; k < 3; k++) {
      double d = x[3*i+k] - x[3*(i-20)+k];
      d2 += d*d;
    }
    spread = fmax(spread, sqrt(d2));
  }
  printf("coil turns at most %.2f mm apart\n", spread * 1e3);
  return !(spread < .02 && fabs(turn / (2 * 3.141592653589793) - 2) < .25);
}

/* Contact is on face 1. Removing it leaves the same number of vertices,
 * and swapping the two leaves even the face count unchanged. */
static int faces(const char *device) {
  int start[] = {0,2}, square[] = {0,1,2, 1,3,2}, swapped[] = {1,3,2, 0,1,2};
  double x[] = {.01,.01,.0005, .02,.01,.0005};
  double plate[] = {-.05,-.05,0, .05,-.05,0, -.05,.05,0, .05,.05,0};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 2, .first = start, .point = x, .fibre = {.diameter = 74e-6},
                  .body = plate, .body_points = 4, .body_triangles = 2, .body_triangle = square};
  hair_options o = {.size = sizeof o, .device = device};
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384, .gravity = {0,0,-9.81}};
  hair_solver *a = hair_new(&s, &o);
  char data[16384];
  if (!a || hair_step(a, &m, NULL)) { hair_free(a); return 1; }
  size_t n = hair_save(a, data, sizeof data);
  int failed = !n || n > sizeof data || hair_load(a, data, n);
  hair_free(a);
  if (failed) return 1;
  for (int k = 0; k < 2; k++) {
    s.body_triangles = k + 1;
    s.body_triangle = k ? swapped : square;
    a = hair_new(&s, &o);
    if (!a) return 1;
    int code = hair_load(a, data, n);
    printf("changed faces (%d): %d %s\n", k+1, code, cloth_error());
    failed |= code != CLOTH_FAILED || !strstr(cloth_error(), "collider faces");
    hair_free(a);
  }
  return failed;
}

/* Two light guides, one of each, then two loaded guides. On this first
 * substep the grid is identical. Changing only a neighbour's load must
 * change the mean round count without changing this guide's velocity. */
static int bundle(const char *device, double pull, double tolerance, int light, int loaded, int freeRoots) {
  int start[] = {0,4,8};
  double p[24] = {0}, force[24] = {0}, v[3][24], rounds[3];
  for (int j = 0; j < 8; j++) {
    p[3*j] = .01 * (j % 4), p[3*j+1] = .2 * (j / 4);
  }
  for (int n = 0; n < 3; n++) {
    /* Load both free tips. Even the light guide must rotate, then
     * keep its converged motion while the other continues to turn. */
    for (int j = 0; j < 8; j++) {
      double load = j >= start[2-n] ? pull : -9.81;
      force[3*j+2] = freeRoots && j % 4 != 3 ? 0 : load;
    }
    hair_scene s = {.size = sizeof s, .hairs = 2, .points = 8, .first = start, .point = p, .fibre = {.diameter = 74e-6},
                    .root_condition = freeRoots};
    hair_options o = {.size = sizeof o, .device = device, .tolerance = tolerance};
    hair_solver *a = hair_new(&s, &o);
    if (!a) return 1;
    hair_motion m = {.size = sizeof m, .seconds = 1. / 384, .pull = force};
    hair_report r = {.size = sizeof r};
    if (hair_step(a, &m, &r)) { hair_free(a); return 1; }
    rounds[n] = r.rounds;
    hair_read(a, NULL, v[n]);
    hair_free(a);
  }
  printf("pull %g, tolerance %g: light tip %.9g vs %.9g m/s, loaded %.9g vs %.9g m/s, rounds %.2f %.2f %.2f\n",
         pull, tolerance, v[0][11], v[1][11], v[1][23], v[2][23], rounds[0], rounds[1], rounds[2]);
  return rounds[0] != light || rounds[1] != .5 * (light + loaded) || rounds[2] != loaded ||
         memcmp(v[0], v[1], 12 * sizeof(double)) != 0 || memcmp(v[1] + 12, v[2] + 12, 12 * sizeof(double)) != 0;
}

/* A hinged guide starts at rest. The first sweep sees zero slip. Later
 * sweeps have to apply the full friction limit to the gust-driven tip. */
static int gust(const char *device) {
  int first[] = {0,2};
  double x[] = {0,0,0, 0,0,.01}, v[6], many = 100000;
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 2, .first = first, .point = x, .stands_for = &many,
                  .root_condition = 2, .fibre = {.diameter = 74e-6, .air = 1, .friction = .3, .cling = 2}};
  hair_options o = {.size = sizeof o, .device = device, .tolerance = 1e-8};
  hair_solver *a = hair_new(&s, &o);
  if (!a) return printf("%s\n", cloth_error()), 1;
  hair_motion m = {.size = sizeof m, .seconds = 1. / 384, .wind = {1,0,0}};
  hair_report r = {.size = sizeof r};
  int bad = hair_step(a, &m, &r);
  hair_read(a, NULL, v);
  hair_free(a);
  /* Subtract the observed acceleration from air drag per kg. The tip
   * turns less than one degree, so tension contributes under .01 m/s². */
  double drag = 1.5e-4 / (1300 * M_PI * 37e-6 * 37e-6);
  double friction = drag * (1 - v[3]) - v[3] / m.seconds;
  printf("gust after %.0f rounds: friction %.5f m/s2\n", r.rounds, friction);
  return bad || r.unsolved || r.rounds < 2 || !(fabs(friction - .6) < .01);
}

int main(int argc, char **argv) {
  const char *device = argc > 1 ? argv[1] : "cpu";
  char best[32];
  if (strcmp(device, "cpu")) {
    if (sscanf(cloth_devices(), "%31s", best) != 1) return 1;
    if (!strcmp(device, "card")) {
      if (!strcmp(best, "cpu")) return puts("SKIP no card here"), 77;
      device = best;
    }
  }
  static double all[3 * HAIRS * MOST], one[3 * MOST];
  int count[HAIRS], failed = 0, n = 0;
  for (int h = 0; h < HAIRS; h++) count[h] = (int[]){17, 9, 5, 3, 2}[h % 5];
  int lost = bake(device, count, HAIRS, -1, all);
  if (lost < 0) return 1;
  if (lost) printf("%d steps of a hair unsolved in the groom\n", lost), failed++;
  for (int h = 0; h < HAIRS; n += count[h++]) {
    double off = 0;
    int alone = bake(device, count, HAIRS, h, one);
    for (int i = 0; i < 3 * count[h]; i++) off = fmax(off, fabs(all[3 * n + i] - one[i]));
    if (h > 37 || !(off < 2e-5)) printf("%2d points: tip at %.3f mm alone, %.3f mm in the groom, furthest off %.4f mm\n", count[h], 1e3 * one[3 * count[h] - 1], 1e3 * all[3 * (n + count[h]) - 1], 1e3 * off);
    if (alone || !(off < 2e-5)) failed++;
  }
  if (strcmp(device, "cpu")) {
    static double reference[3 * HAIRS * MOST];
    if (bake("cpu", count, HAIRS, -1, reference)) return 1;
    double off = 0;
    for (int i = 0; i < 3 * n; i++) off = fmax(off, fabs(all[i] - reference[i]));
    printf("%s against cpu, furthest off %.6f mm\n", device, 1e3 * off);
    failed += !(off < 2e-5); /* same tolerance as a strand alone against the groom */
  }
  double bare = hanging(device, 0), held = hanging(device, 1);
  failed += !(bare > 0 && fabs(bare - held) < 1e-5);
  failed += checkpoint(device);
  failed += choice(1, 4, NULL, "cpu");
  failed += choice(1, 4, "missing", NULL);
  failed += choice(32, 12, NULL, "cpu"); /* 384 rows */
  failed += choice(32, 13, "cpu", "cpu");
  if (strcmp(device, "cpu")) {
    failed += choice(1, 4, device, device);
    failed += choice(32, 13, NULL, best); /* same guides, more rows */
    failed += choice(35, 11, NULL, best); /* 385 rows */
  }
  failed += fine(device);
  failed += bristles(device);
  failed += shake(device);
  failed += toss(device, 0);
  failed += toss(device, 1);
  failed += coil(device);
  failed += faces(device);
  failed += guides(device);
  failed += gust(device);
  failed += bundle(device, -2000, 1e-4, 1, 3, 0);
  failed += bundle(device, -200, 1e-4, 1, 2, 0);
  failed += bundle(device, -2000, 1e-6, 2, 5, 0);
  failed += bundle(device, -2000, 1e-4, 1, 3, 1);
  printf(failed ? "FAILED %d\n" : "all right\n", failed);
  return failed != 0;
}
