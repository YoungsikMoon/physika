/* SPDX-License-Identifier: MIT OR Apache-2.0
 * A hair moves as it does alone, whatever the number of points of those beside it. groom [device] */
#include "../include/physika_hair.h"
#include <math.h>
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

int main(int argc, char **argv) {
  const char *device = argc > 1 ? argv[1] : "cpu";
  static double all[3 * HAIRS * MOST], one[3 * MOST];
  int count[HAIRS], failed = 0, n = 0;
  for (int h = 0; h < HAIRS; h++) count[h] = (int[]){17, 9, 5, 3, 2}[h % 5];
  int lost = bake(device, count, HAIRS, -1, all);
  if (lost) printf("%d steps of a hair unsolved in the groom\n", lost), failed++;
  for (int h = 0; h < HAIRS; n += count[h++]) {
    double off = 0;
    int alone = bake(device, count, HAIRS, h, one);
    for (int i = 0; i < 3 * count[h]; i++) off = fmax(off, fabs(all[3 * n + i] - one[i]));
    if (h > 37 || !(off < 2e-5)) printf("%2d points: tip at %.3f mm alone, %.3f mm in the groom, furthest off %.4f mm\n", count[h], 1e3 * one[3 * count[h] - 1], 1e3 * all[3 * (n + count[h]) - 1], 1e3 * off);
    if (alone || !(off < 2e-5)) failed++;
  }
  printf(failed ? "FAILED %d\n" : "all right\n", failed);
  return failed != 0;
}
