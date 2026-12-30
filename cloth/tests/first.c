/* SPDX-License-Identifier: MIT OR Apache-2.0
 * A card that the library brings no machine code for: its driver compiles, for up to a minute. That can be stopped at once, who comes next waits
 * for the same one, and the program may end meanwhile. Skipped without a card. LEAVE as an argument: ends right after the stop. */
#include "../include/physika_cloth.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double limit; /* seconds from `began` at which the caller has enough, 0: never */
static struct timespec began;
static int waited, bad;
static double since(void) {
  struct timespec t;
  timespec_get(&t, TIME_UTC);
  return t.tv_sec - began.tv_sec + 1e-9 * (t.tv_nsec - began.tv_nsec);
}
static int go(void *u) { (void)u; waited += cloth_preparing(); return !limit || since() < limit; }
static void check(int ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; }
int main(int count, char **word) {
  (void)word;
  setenv("CUDA_CACHE_DISABLE", "1", 1); /* as on the first day. The driver looks at it once */
  if (strncmp(cloth_devices(), "cuda", 4)) return puts("SKIP no card from NVIDIA here"), 77;
  double rest[] = {0, 0, 1, 1, 0, 1, 0, 1, 1}, x[9];
  int tri[] = {0, 1, 2};
  cloth_fabric f = {.density = .2, .warp = 1000, .weft = 1000, .shear = 30, .bend_warp = 1e-5, .bend_weft = 1e-5, .friction = .4, .thickness = 1e-3};
  cloth_scene s = {.size = sizeof s, .points = 3, .triangles = 1, .fabrics = 1, .rest = rest, .triangle = tri, .fabric = &f};
  cloth_options o = {.size = sizeof o, .go_on = go};
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}};
  for (int again = 0; again < 2; again++) {
    cloth_solver *a = cloth_new(&s, &o);
    check(a != NULL, "a cloth on the card");
    if (!a) return printf("%s\n", cloth_error()), 1;
    if (!again) {
      timespec_get(&began, TIME_UTC), limit = 2;
      int got = cloth_step(a, &m, NULL);
      printf("     stopped after 2 s, came back after %.2f\n", since());
      check(got == CLOTH_STOPPED && since() < 2.5, "the driver's work doesn't keep who has enough");
      check(waited > 0 && !cloth_preparing(), "it is known that somebody waits, and that nobody does");
      limit = 0;
      if (count > 1) return cloth_leave(), bad;
    } else {
      int got = cloth_step(a, &m, NULL);
      printf("     the next one had it %.1f s after the first began\n", since());
      cloth_read(a, x, NULL);
      check(got == CLOTH_OK && x[2] < 1 && !cloth_preparing(), "and the next one computes");
    }
    cloth_free(a);
  }
  return bad != 0;
}
