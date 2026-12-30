/* SPDX-License-Identifier: MIT OR Apache-2.0
 * A long limp hair lies across a slope. Above the angle of friction its free part slides as a block does. Below it, the spring
 * deflects once by g h^2 sin / 40 and keeps that deflection. Measure any further drift over nine seconds.
 * Finer than the usual tolerance: a step that moves it less than that counts as solved, and it would start to slide 20 ms late. slope [device] */
#include "../include/physika_hair.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { POINTS = 61 };
int main(int argc, char **argv) {
  const double grip = .3, share[] = {.5, .8, 1.3, 2}; /* the slope over that of friction */
  int failed = 0;
  for (int k = 0; k < 4; k++) {
    double point[3 * POINTS], x[3 * POINTS], v[3 * POINTS], floor[] = {-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0}, angle = atan(grip * share[k]);
    int first[] = {0, POINTS}, tri[] = {0, 1, 2, 1, 3, 2};
    for (int i = 0; i < POINTS; i++) point[3 * i] = 0, point[3 * i + 1] = .3 * i / (POINTS - 1), point[3 * i + 2] = .001;
    hair_scene s = {.size = sizeof s, .hairs = 1, .points = POINTS, .first = first, .point = point, .fibre = {.diameter = 2e-5, .grip = grip}, .body_points = 4, .body_triangles = 2, .body = floor, .body_triangle = tri};
    s.gravity[0] = 9.81 * sin(angle), s.gravity[2] = -9.81 * cos(angle);
    hair_options o = {.size = sizeof o, .tolerance = 1e-7, .device = argc > 1 ? argv[1] : "cpu"};
    hair_solver *a = hair_new(&s, &o);
    if (!a) return printf("%s\n", cloth_error()), 1;
    int frames = share[k] < 1 ? 240 : 4;
    double settled = 0;
    for (int f = 0; f < frames; f++) {
      hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .gravity = {s.gravity[0], 0, s.gravity[2]}};
      hair_report r = {.size = sizeof r};
      if (hair_step(a, &m, &r)) return printf("%s\n", cloth_error()), 1;
      if (share[k] < 1 && f == 23) {
        hair_read(a, x, v), settled = x[3 * (POINTS * 2 / 3)];
        if (k == 1) { /* The loaded spring must survive a restart. */
          size_t n = hair_save(a, NULL, 0);
          void *state = malloc(n);
          if (!state || !n || hair_save(a, state, n) != n) return 1;
          hair_free(a);
          a = hair_new(&s, &o);
          if (!a || hair_load(a, state, n)) return 1;
          free(state);
        }
      }
    }
    hair_read(a, x, v);
    double after = 0;
    if (share[k] < 1) {
      hair_motion m = {.size = sizeof m, .seconds = 1. / 24, .gravity = {6, 0, -9.81}};
      double moved[3 * POINTS];
      if (hair_step(a, &m, NULL)) return printf("%s\n", cloth_error()), 1;
      hair_read(a, moved, NULL);
      after = moved[3 * (POINTS * 2 / 3)] - x[3 * (POINTS * 2 / 3)];
    }
    hair_free(a);
    double t = share[k] < 1 ? (frames - 24) / 24. : frames / 24., want = share[k] < 1 ? 0 : .5 * t * t * 9.81 * (sin(angle) - grip * cos(angle)), got = x[3 * (POINTS * 2 / 3)] - settled;
    int ok = share[k] < 1 ? fabs(got) < 1e-6 && fabs(settled) < 3e-4 && after > .001 : fabs(got / want - 1) < .05;
    printf("slope %.2f of friction's: slid %.3f mm in %.2f s, known %.3f  %s\n", share[k], 1e3 * got, t, 1e3 * want, ok ? "ok" : "FAILED");
    failed += !ok;
  }
  printf(failed ? "FAILED\n" : "all right\n");
  return failed;
}
