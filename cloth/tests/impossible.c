/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Scenes that have no answer for a while: held cloth is moved through held cloth, through a body, or presses free cloth flat
 * on one, and back again. Whatever the solver makes of that, nothing crosses, nothing is thrown, and once the way is free
 * all is where it belongs. */
#include "../include/physika_cloth.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { MOST = 4000, FRAMES = 48 };
static double rest[3 * MOST], start[3 * MOST], hold[MOST], to[3 * MOST], x[3 * MOST], was[3 * MOST], v[3 * MOST];
static int tri[6 * MOST], points, turns, bad;
static const int side[36] = {0,2,1,1,2,3, 4,5,6,5,7,6, 0,1,4,1,5,4, 2,6,3,3,6,7, 0,4,2,2,4,6, 1,3,5,3,7,5};
static double block[24];
/* a sheet of m x n cells of `cell` metres; laid out beside the ones before it */
static int sheet(int m, int n, double cell, double cx, double cy, double z) {
  int first = points;
  for (int i = 0; i <= m; i++)
    for (int j = 0; j <= n; j++, points++) {
      double *p = rest + 3 * points, *q = start + 3 * points;
      p[0] = q[0] = cx + (i - m / 2.) * cell, p[1] = q[1] = cy + (j - n / 2.) * cell, p[2] = q[2] = z;
      hold[points] = 0;
    }
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      int a = first + i * (n + 1) + j, b = a + n + 1, q[6] = {a, b, b + 1, a, b + 1, a + 1};
      memcpy(tri + turns, q, sizeof q), turns += 6;
    }
  return first;
}
/* down by 1 until frame 8, back from 13 to 20 */
static double way(int f) { return f < 8 ? f / 8. : f <= 13 ? 1 : f < 20 ? (20 - f) / 7. : 0; }
static double mostOff; /* m, of what was held, in the last run */
static void run(const char *name, const char *device, double down, int moved, int upTo, int solidBody) {
  cloth_fabric f = {.density = .2, .warp = 1000, .weft = 1000, .shear = 30, .bend_warp = 1e-5, .bend_weft = 1e-5, .friction = .4, .thickness = 1e-3, .drag = 1};
  cloth_scene s = {.size = sizeof s, .points = points, .triangles = turns / 3, .fabrics = 1, .rest = rest, .start = start, .triangle = tri, .fabric = &f, .hold = hold};
  if (solidBody) s.body = block, s.body_points = 8, s.body_triangle = side, s.body_triangles = 12, s.body_thickness = 1e-3;
  cloth_options o = {.size = sizeof o, .device = device, .threads = 8, .count = 1};
  cloth_solver *a = cloth_new(&s, &o);
  if (!a) { printf("FAIL %s on %s: %s\n", name, device, cloth_error()), bad++; return; }
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .target = to, .gravity = {0, 0, -9.81}};
  cloth_report r = {.size = sizeof r};
  double fastest = 0, off = 0, end = 0, seconds = 0, slowest = 0, own = fabs(down) * 24 / 7;
  int through = 0, unsolved = 0, steps = 0, ok = 1, at = 0;
  memcpy(was, start, sizeof was);
  for (int k = 1; ok && k <= FRAMES; k++) {
    memcpy(to, start, sizeof to);
    for (int i = moved; i < upTo; i++) to[3 * i + 2] -= down * way(k);
    if (!(ok = cloth_step(a, &m, &r) == CLOTH_OK)) break;
    if (k > 1) seconds += r.seconds, slowest = fmax(slowest, r.seconds); /* the first may wait for the driver's compiler */
    through += r.crossed + r.through, unsolved += r.unsolved, steps += r.steps;
    cloth_read(a, x, v), end = 0;
    for (int i = 0; i < points; i++) {
      double q = 0, w = 0, d = 0;
      for (int j = 0; j < 3; j++) q += pow((x[3 * i + j] - was[3 * i + j]) * 24, 2), w += v[3 * i + j] * v[3 * i + j], d += pow(x[3 * i + j] - to[3 * i + j], 2);
      if (hold[i] >= 0) { if (sqrt(fmax(q, w)) > fastest) fastest = sqrt(fmax(q, w)), at = k; }
      else end = fmax(end, sqrt(d));
    }
    off = fmax(off, end), memcpy(was, x, sizeof was);
  }
  /* free cloth falls for at most two seconds here, and is drawn along by what moves */
  /* The processor, which is there for tests, may give up, but with a sentence and without a wrong frame before it. */
  int gaveUp = !ok && !strcmp(device, "cpu") && *cloth_error();
  int right = (ok && end < 1e-3 || gaveUp) && !unsolved && !through && fastest < 2 * own + 5;
  printf("%s %-7s %-5s fastest %6.2f m/s (frame %d, the scene %.2f), held ones off by %5.1f mm, at the end %.3f, crossed %d, unsolved %d of %d, %.2f s, slowest frame %.2f%s%s\n", right ? "ok  " : "FAIL",
         name, device, fastest, at, own, 1e3 * off, 1e3 * end, through, unsolved, steps, seconds, slowest, ok ? "" : ": ", ok ? "" : cloth_error());
  mostOff = off, fflush(stdout), bad += !right, cloth_free(a);
}
static void anew(void) { points = turns = 0; }
int main(int n, char **word) {
  const char *all[] = {"cpu", strncmp(cloth_devices(), "cuda", 4) ? strncmp(cloth_devices(), "metal", 5) ? NULL : "metal" : "cuda"};
  if (n > 1 && strcmp(word[1], "cpu") && (!all[1] || strcmp(word[1], all[1])))
    return printf("SKIP no %s card here\n", word[1]), 77;
  for (int d = 0; d < 2; d++) {
    const char *device = all[d];
    if (!device || n > 1 && strcmp(word[1], device)) continue;
    /* a garment folded over itself: the upper hem is moved through the lower one, free cloth hangs between them */
    anew();
    sheet(30, 12, .02, 0, 0, 0);
    for (int i = 0; i <= 30; i++)
      for (int j = 0; j <= 12; j++) {
        double *q = start + 3 * (i * 13 + j), u = i * .02;
        const double flat = .1, round = .4, R = .4 / 3.14159265358979;
        if (u <= flat) q[0] = u, q[2] = 0;
        else if (u < flat + round) q[0] = flat + R * sin((u - flat) / R), q[2] = R * (1 - cos((u - flat) / R));
        else q[0] = flat - (u - flat - round), q[2] = 2 * R;
        if (i < 4 || i > 26) hold[i * 13 + j] = -1;
      }
    run("hems", device, .4, 27 * 13, 31 * 13, 0);
    /* one held corner of a free cloth goes through a large held triangle */
    anew();
    int first;
    sheet(1, 1, 1, .1, .2, 0);
    for (int i = 0; i < 4; i++) hold[i] = -1;
    first = sheet(12, 12, .02, 0, 0, .107), hold[first] = -1;
    run("corner", device, .2, first, first + 1, 0);
    /* the same one through a body */
    anew();
    for (int i = 0; i < 8; i++) block[3 * i] = i & 1 ? .3 : -.3, block[3 * i + 1] = i & 2 ? .3 : -.3, block[3 * i + 2] = i & 4 ? 0 : -.05;
    first = sheet(12, 12, .02, 0, 0, .107), hold[first] = -1;
    run("body", device, .2, first, first + 1, 1);
    /* two held layers that lie on each other are moved together: nothing is in their way, so they stay exactly where they are held */
    anew();
    sheet(12, 12, .02, .013, .007, .1), first = sheet(12, 12, .02, 0, 0, .1);
    for (int i = 0; i < points; i++) hold[i] = i % 13 < 4 ? -1 : 0, start[3 * i + 2] += (i < first ? 1 : -1) * (i % 13 < 4 ? 1e-6 : .004);
    run("layers", device, .2, 0, points, 0);
    if (mostOff > 1e-5) puts("FAIL held layers let go without need"), bad++;
    /* a held cuff is driven into a block on which free cloth lies */
    anew();
    sheet(16, 16, .02, 0, 0, .002);
    first = sheet(6, 6, .021, 0, 0, .1);
    for (int i = first; i < points; i++) hold[i] = -1;
    run("cuff", device, .12, first, points, 1);
    /* the same, held by stiff springs, which can give */
    for (int i = first; i < points; i++) hold[i] = 1e4;
    run("springs", device, .12, first, points, 1);
  }
  puts(bad ? "FAIL" : "pass");
  return bad;
}
