/* SPDX-License-Identifier: MIT OR Apache-2.0
 * A held sheet that jumps across a free one in a single frame: in the first look everything may meet everything, with 129 cells a side 2.5 billion pairs of edges.
 * The lists have to end where their room does, and the frame in smaller steps or in words, not in a card that failed. Skipped without a card.
 * crowd [metres] [cells a side]: 20 40; 20 129 takes two minutes on an L4 and ended with a failed card before there was a bound. */
#include "../include/physika_cloth.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
enum { MOST = 129, POINTS = 2 * (MOST + 1) * (MOST + 1) };
static double rest[3 * POINTS], to[3 * POINTS], hold[POINTS], x[3 * POINTS];
static int tri[12 * MOST * MOST];
static double now(void) { struct timespec t; timespec_get(&t, TIME_UTC); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(int argc, char **argv) {
  const double far = argc > 1 ? atof(argv[1]) : 20;
  const int n = argc > 2 ? atoi(argv[2]) : 40, N = n < 2 ? 2 : n < MOST ? n : MOST, Q = (N + 1) * (N + 1), P = 2 * Q, T = 4 * N * N;
  if (!strcmp(cloth_devices(), "") || !strncmp(cloth_devices(), "cpu", 3)) return puts("SKIP no card here"), 77;
  for (int i = 0; i < P; i++) {
    double off = i < Q ? 0 : 1;
    rest[3 * i] = i % Q / (N + 1) * .005 + .8 * off, rest[3 * i + 1] = i % Q % (N + 1) * .005 + .8 * off, rest[3 * i + 2] = 2 * off, hold[i] = i < Q ? 0 : -1;
  }
  for (int s = 0, k = 0; s < 2; s++)
    for (int i = 0; i < N * N; i++) {
      int a = s * Q + i / N * (N + 1) + i % N, b = a + N + 1, q[6] = {a, b, b + 1, a, b + 1, a + 1};
      memcpy(tri + k, q, sizeof q), k += 6;
    }
  cloth_fabric f = {.density = .2, .warp = 1000, .weft = 1000, .shear = 30, .bend_warp = 1e-5, .bend_weft = 1e-5, .friction = .4, .thickness = 1e-3, .drag = 5};
  cloth_scene s = {.size = sizeof s, .points = P, .triangles = T, .fabrics = 1, .rest = rest, .triangle = tri, .fabric = &f, .hold = hold};
  cloth_options o = {.size = sizeof o, .threads = 8, .count = 1};
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}};
  cloth_report r = {.size = sizeof r};
  cloth_solver *a = cloth_new(&s, &o);
  if (!a) return puts(cloth_error()), 1;
  int bad = 0;
  for (int k = 1; k <= 3; k++) {
    for (int i = 0; i < 3 * P; i++) to[i] = rest[i] - (i / 3 < Q ? 0 : k > 1 ? far : 0);
    m.target = to;
    double t = now();
    int e = cloth_step(a, &m, &r);
    cloth_read(a, x, NULL);
    printf("frame %d: %.2f s, %s, %d steps, %d unsolved, crossed %d\n", k, now() - t, e ? cloth_error() : "fine", r.steps, r.unsolved, r.crossed);
    /* Only the jump may be refused, and only because the target is unreachable. */
    if (e == CLOTH_OK)
      bad += r.crossed != 0;
    else if (k == 1 || e != CLOTH_FAILED || strcmp(cloth_error(), "a body or a held point could not reach its place"))
      ++bad;
  }
  cloth_free(a);
  puts(bad ? "FAIL" : "pass");
  return bad;
}
