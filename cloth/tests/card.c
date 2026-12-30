/* SPDX-License-Identifier: MIT OR Apache-2.0
 * A card, NVIDIA's or Apple's, and the processor side by side: a sheet held at one edge falls over a block. Skipped without a card. */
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
enum { N = 24, P = (N + 1) * (N + 1), T = 2 * N * N, F = 16 };
static double rest[3 * P], hold[P], x[3 * P], y[3 * P], v[3 * P];
static double block[24];
static int tri[3 * T], side[36] = {0,2,1,1,2,3, 4,5,6,5,7,6, 0,1,4,1,5,4, 2,6,3,3,6,7, 0,4,2,2,4,6, 1,3,5,3,7,5};
static int asked, limit = 1 << 30, bad;
static int go(void *u) { (void)u; return ++asked < limit; }
static void check(int ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; }
static double mean(const double *a, const double *b) {
  double m = 0;
  for (int i = 0; i < 3 * P; i++) m += (a[i] - b[i]) * (a[i] - b[i]) / P;
  return sqrt(m);
}
static cloth_solver *start(const cloth_scene *s, const char *device, int steps) {
  cloth_options o = {.size = sizeof o, .device = device, .threads = 4, .steps = steps, .count = 1, .go_on = go};
  cloth_solver *a = cloth_new(s, &o);
  if (!a) printf("     %s\n", cloth_error());
  return a;
}
static const char *both[] = {CARD_, "cpu"};
static cloth_scene s;
static cloth_motion m;
static cloth_fabric f;
static cloth_report r;
static void setup(void) {
  for (int i = 0; i <= N; i++)
    for (int j = 0; j <= N; j++) {
      double *p = rest + 3 * (i * (N + 1) + j);
      p[0] = i * .02, p[1] = j * .02, p[2] = 1;
      hold[i * (N + 1) + j] = i ? 0 : -1;
    }
  for (int i = 0, k = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      int a = i * (N + 1) + j, b = a + N + 1, q[6] = {a, b, b + 1, a, b + 1, a + 1};
      memcpy(tri + k, q, sizeof q), k += 6;
    }
  for (int i = 0; i < 8; i++)
    block[3 * i] = i & 1 ? .33 : .15, block[3 * i + 1] = i & 2 ? .4 : .08, block[3 * i + 2] = i & 4 ? .9 : .7;
  f = (cloth_fabric){.density = .2, .warp = 1000, .weft = 1000, .shear = 30, .bend_warp = 1e-5, .bend_weft = 1e-5,
                    .friction = .4, .thickness = 1e-3, .drag = 5};
  s = (cloth_scene){.size = sizeof s, .points = P, .triangles = T, .fabrics = 1, .rest = rest, .triangle = tri, .fabric = &f,
                   .hold = hold, .body = block, .body_points = 8, .body_triangle = side, .body_triangles = 12, .body_thickness = 1e-3};
  m = (cloth_motion){.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}};
  r = (cloth_report){.size = sizeof r};
}

static int fall(void) {
  int failed = 1;
  void *state = NULL;
  cloth_solver *a = start(&s, "cpu", 0), *b = start(&s, NULL, 0), *c = start(&s, "cpu", 48);
  check(a && b && c && !strcmp(cloth_device(b), CARD_) && !strcmp(cloth_device(a), "cpu"), "left open it is the card");
  if (!a || !b || !c) goto done;
  for (int k = 0, crossed = 0, unsolved = 0; k < F; k++) {
    check(cloth_step(a, &m, NULL) == CLOTH_OK && cloth_step(b, &m, &r) == CLOTH_OK && cloth_step(c, &m, NULL) == CLOTH_OK, "a frame");
    crossed += r.crossed + r.through, unsolved += r.unsolved;
    cloth_read(a, x, NULL), cloth_read(b, y, v);
    double both = mean(x, y), fall = mean(x, rest);
    cloth_read(c, y, NULL);
    double own = mean(x, y);
    printf("     fell %.3g mm, the card is %.3g mm from the processor, which with 3 times the steps is %.3g mm from itself\n",
           1e3 * fall, 1e3 * both, 1e3 * own);
    /* How a sheet folds that lands hangs on the last digit. Before that they agree, then as well as either knows it. */
    if (k == 3) check(both < .01 * fall, "both say the same up to the landing");
    if (k == F - 1) check(both < 2 * own, "and after it, as far as there is one answer");
    if (k == F - 1) printf("     %d steps\n", r.steps), check(!crossed && !unsolved, "nothing crossed, all solved");
  }
  /* the same once more is the same to the last bit */
  cloth_solver *d = start(&s, CARD_, 0);
  check(d != NULL, "a second one on the card");
  if (!d) goto done;
  for (int k = 0; k < F; k++) cloth_step(d, &m, NULL);
  cloth_read(b, x, NULL), cloth_read(d, y, NULL), cloth_free(d);
  check(!memcmp(x, y, sizeof x), "the same bake twice is the same cloth");
  /* stopped, saved, on from there with the other one */
  asked = 0, limit = 1, cloth_read(b, x, NULL);
  check(cloth_step(b, &m, &r) == CLOTH_STOPPED, "stopped");
  limit = 1 << 30, cloth_read(b, y, NULL);
  check(!memcmp(x, y, sizeof x), "a stopped step leaves nothing");
  size_t size = cloth_save(b, NULL, 0);
  state = malloc(size);
  if (!state) goto done;
  cloth_save(b, state, size);
  check(cloth_load(a, state, size) == CLOTH_OK && cloth_step(a, &m, &r) == CLOTH_OK && !r.crossed && !r.through, "the processor goes on from the card");
  cloth_save(a, state, size);
  check(cloth_load(b, state, size) == CLOTH_OK && cloth_step(b, &m, &r) == CLOTH_OK && !r.crossed && !r.through, "and the card from the processor");
  /* a rest shape that has jumped, by a tenth: both draw together as far, and neither flies on */
  double shrunk[T], still[3] = {0}, wide[2], fast[2] = {0};
  for (int k = 0; k < T; k++) shrunk[k] = .9;
  cloth_scene t = s;
  t.shrink = shrunk, t.body_points = t.body_triangles = 0, t.body = NULL, t.body_triangle = NULL;
  cloth_solver *two[2] = {start(&t, "cpu", 0), start(&t, CARD_, 0)};
  if (!two[0] || !two[1]) {
    cloth_free(two[0]), cloth_free(two[1]);
    goto done;
  }
  cloth_motion jump = m;
  unsigned char all[P];
  memset(all, 1, P);
  memcpy(jump.gravity, still, sizeof still), jump.settle = all;
  for (int k = 0; k < 2; k++) {
    check(cloth_step(two[k], &jump, &r) == CLOTH_OK && !r.unsolved && !r.crossed, k ? "shrinks on the card" : "shrinks on the processor");
    cloth_read(two[k], x, v), cloth_free(two[k]);
    double most = 0;
    for (int i = 0; i < P; i++) most = fmax(most, x[3 * i]), fast[k] = fmax(fast[k], sqrt(v[3 * i] * v[3 * i] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2]));
    wide[k] = most;
  }
  printf("     .48 m long, now %.4f and %.4f m, and goes at %.3g and %.3g m/s\n", wide[0], wide[1], fast[0], fast[1]);
  check(fabs(wide[0] - wide[1]) < .01 && wide[1] < .47, "as far on both"), check(fast[1] < 1e-3, "without speed");
  /* what the kernels don't know is an error, also if the device was left open */
  cloth_free(b), t = s, f.damping = .01, b = start(&t, NULL, 0);
  check(!b && strstr(cloth_error(), "damping"), cloth_error());
  cloth_free(b);
  b = start(&t, "cpu", 0), check(b && cloth_step(b, &m, &r) == CLOTH_OK, "the processor does it if it is named");
  f.damping = 0;
  failed = 0;
done:
  cloth_free(a), cloth_free(b), cloth_free(c), free(state);
  return failed;
}

static int slope(void) {
  /* down a plane of two triangles, without friction: g sin(20) t t / 2, and nothing across. Their diagonal is no wall */
  double tilt = 20 * acos(-1.) / 180, plane[12], on = cos(tilt), up = sin(tilt), way[3] = {0}, smooth[4] = {0};
  int floor_[6] = {0, 1, 2, 0, 2, 3};
  for (int i = 0; i < 4; i++) {
    double u = i == 1 || i == 2 ? 3 : -3, w = i > 1 ? 3 : -3;
    plane[3 * i] = u, plane[3 * i + 1] = w * on, plane[3 * i + 2] = w * up;
  }
  for (int i = 0; i < P; i++) {
    double u = rest[3 * i], w = rest[3 * i + 1], h = .0012;
    rest[3 * i] = u, rest[3 * i + 1] = w * on - h * up, rest[3 * i + 2] = w * up + h * on;
  }
  f.friction = f.drag = 0, s.hold = NULL, s.body = plane, s.body_friction = smooth, s.body_points = 4, s.body_triangle = floor_, s.body_triangles = 2;
  cloth_solver *e = start(&s, CARD_, 0);
  check(e != NULL, "a sheet on a slope");
  if (!e) return 1;
  for (int k = 0; k < 24; k++) cloth_step(e, &m, NULL);
  cloth_read(e, x, NULL), cloth_free(e);
  for (int i = 0; i < 3 * P; i++) way[i % 3] += (x[i] - rest[i]) / P;
  double down = -way[1] * on - way[2] * up, exact = 9.81 * up / 2;
  printf("     slid %.1f mm of %.1f, %.2f mm across\n", 1e3 * down, 1e3 * exact, 1e3 * way[0]);
  check(fabs(down - exact) < .01 * exact && fabs(way[0]) < 1e-3, "slides as it should");
  /* the same one at rest: tan(20) is 73 % of what friction holds, so it stays, and doesn't creep either */
  f.friction = 0, f.drag = 1;
  for (int i = 0; i < 4; i++) smooth[i] = .5;
  for (int d = 0; d < 2; d++) {
    double then[3 * P], creep = 0;
    cloth_solver *g = start(&s, both[d], 0);
    check(g != NULL, both[d]);
    if (!g) return 1;
    cloth_motion frame = m;
    for (int k = 0; k < 264; k += k < 144 ? 1 : 2) {
      /* After restart one frame takes two trips to the card. */
      frame.seconds = k < 144 ? 1 / 24. : 1 / 12.;
      if (cloth_step(g, &frame, &r) != CLOTH_OK || r.unsolved) return puts("unsolved on the slope"), 1;
      if (k == 143) { /* Start another solver halfway through, with the contact springs still loaded. */
        size_t bytes = cloth_save(g, NULL, 0);
        void *saved = malloc(bytes);
        if (!saved || !bytes || cloth_save(g, saved, bytes) != bytes) return 1;
        cloth_free(g);
        g = start(&s, both[d], 0);
        if (!g || cloth_load(g, saved, bytes) != CLOTH_OK) return 1;
        free(saved);
      }
      if (k == 23) cloth_read(g, then, NULL);
    }
    cloth_read(g, x, NULL), cloth_free(g);
    for (int i = 0; i < P; i++) {
      double u = x[3 * i] - then[3 * i], v = x[3 * i + 1] - then[3 * i + 1], w = x[3 * i + 2] - then[3 * i + 2];
      creep = fmax(creep, sqrt(u * u + v * v + w * w));
    }
    printf("     crept %.3f mm in ten seconds\n", 1e3 * creep);
    check(creep < 1e-4, "stays where friction holds it");
  }
  return 0;
}

static void level(void) {
  f.drag = 1;
  for (int i = 0; i < P; i++) rest[3 * i + 2] = 0;
}

static int press(void) {
  level();
  s.hold = NULL;
  /* between two plates that close to less than the cloth is thick, and part again: touches pressed below their core */
  static double press_[48]; static int sides[72];
  for (int i = 0; i < 16; i++) press_[3 * i] = i & 1 ? .4 : .1, press_[3 * i + 1] = i & 2 ? .4 : .1, press_[3 * i + 2] = i < 8 ? (i & 4 ? -.004 : -.1) : (i & 4 ? .1 : .004);
  for (int i = 0; i < 72; i++) sides[i] = side[i % 36] + i / 36 * 8;
  f.friction = .4, f.drag = 1, s.body = press_, s.body_friction = NULL, s.body_points = 16, s.body_triangle = sides, s.body_triangles = 24;
  cloth_solver *p = start(&s, CARD_, 0);
  check(p != NULL, "a sheet between plates");
  if (!p) return 1;
  int crossed = 0, fine = 1;
  for (int k = 1; k <= 24; k++) {
    double z = k <= 12 ? .004 - .0036 * k / 12 : .0004 + .0036 * (k - 12) / 12;
    for (int i = 0; i < 16; i++) if (i < 8 ? i & 4 : !(i & 4)) press_[3 * i + 2] = i < 8 ? -z : z;
    m.body = press_;
    fine &= cloth_step(p, &m, &r) == CLOTH_OK, crossed += r.crossed + r.through;
    if (!fine) { printf("     %s\n", cloth_error()); break; }
  }
  m.body = NULL, cloth_free(p);
  check(fine && !crossed, "pressed thinner than it is, and let go");
  return 0;
}

static int band_test(void) {
  level();
  /* a band held at every point, and a body that the scene moves up through it and down again: the band gives way, nothing crosses, and it is back at the end */
  static double band[P], under[24];
  for (int i = 0; i < P; i++) band[i] = i < 4 * (N + 1) ? -1 : 0;
  s.hold = band, s.body = under, s.body_points = 8, s.body_triangle = side, s.body_triangles = 12;
  for (int d = 0; d < 2; d++) {
    for (int i = 0; i < 8; i++) under[3 * i] = i & 1 ? .1 : -.05, under[3 * i + 1] = i & 2 ? .3 : .15, under[3 * i + 2] = i & 4 ? -.03 : -.3;
    cloth_solver *e = start(&s, both[d], 0);
    int through = 0, late = 0, ok = e != NULL; double most = 0, end = 0;
    for (int k = 1; ok && k <= 20; k++) {
      for (int i = 0; i < 8; i++) under[3 * i + 2] = (i & 4 ? -.03 : -.3) + .08 * (k < 6 ? k / 6. : k < 9 ? 1 : k < 15 ? (15 - k) / 6. : 0);
      m.body = under, ok = cloth_step(e, &m, &r) == CLOTH_OK, through += r.crossed + r.through, late += r.unsolved, cloth_read(e, x, NULL), end = 0;
      for (int i = 0; i < 4 * (N + 1); i++) end = fmax(end, sqrt(pow(x[3 * i] - rest[3 * i], 2) + pow(x[3 * i + 1] - rest[3 * i + 1], 2) + pow(x[3 * i + 2] - rest[3 * i + 2], 2)));
      most = fmax(most, end);
    }
    printf("     %s: gave way by %.1f mm, at the end %.3f mm, crossed %d, unsolved %d%s\n", both[d], 1e3 * most, 1e3 * end, through, late, ok ? "" : cloth_error());
    check(ok && !through && most > .02 && end < 1e-3, "a held band that a body is moved through gives way and comes back");
    cloth_free(e);
  }
  return 0;
}

static int solids(void) {
  level();
  /* a soft bar held at both ends: its middle falls freely until the ends pull on it, g t t / 2 */
  enum { L = 16, B = 4 * (L + 1) };
  static double bar[3 * B], grab[B], q[2][3 * B]; static int skin[3 * (8 * L + 4)], of[8 * L + 4];
  int turns = 0;
  for (int i = 0; i <= L; i++)
    for (int j = 0; j < 4; j++) {
      double *e = bar + 3 * (4 * i + j);
      e[0] = i * .1, e[1] = j == 1 || j == 2 ? .08 : 0, e[2] = j > 1 ? .08 : 0, grab[4 * i + j] = i == 0 || i == L ? -1 : 0;
    }
  for (int i = 0; i < L; i++)
    for (int j = 0; j < 4; j++) {
      int e = 4 * i + j, k = 4 * i + (j + 1) % 4, z[6] = {e, k, k + 4, e, k + 4, e + 4};
      memcpy(skin + turns, z, sizeof z), turns += 6;
    }
  { int z[12] = {0, 2, 1, 0, 3, 2, 4 * L, 4 * L + 1, 4 * L + 2, 4 * L, 4 * L + 2, 4 * L + 3}; memcpy(skin + turns, z, sizeof z), turns += 12; }
  cloth_solid jelly = {.density = 1000, .young = 5e4, .damping = .002, .friction = .5, .thickness = 1e-3};
  cloth_scene w = {.size = sizeof w, .points = B, .triangles = turns / 3, .fabrics = 1, .rest = bar, .triangle = skin, .fabric = &f, .hold = grab, .solids = 1, .solid = &jelly, .solid_of = of};
  m.body = NULL;
  for (int d = 0; d < 2; d++) {
    cloth_solver *e = start(&w, both[d], 0);
    check(e && !strcmp(cloth_device(e), both[d]), "a bar of rubber");
    if (!e) return 1;
    for (int k = 1; k <= 12; k++) {
      cloth_step(e, &m, NULL), cloth_read(e, q[d], NULL);
      double fell = bar[3 * 4 * (L / 2) + 2] - q[d][3 * 4 * (L / 2) + 2];
      if (k == 3) printf("     fell %.2f mm of %.2f\n", 1e3 * fell, 1e3 * 9.81 / 2 * 9 / 576), check(fabs(fell / (9.81 / 2 * 9 / 576) - 1) < .1, "falls freely");
    }
    cloth_free(e);
  }
  double off = 0, sag = 0;
  for (int i = 0; i < 3 * B; i++) off += (q[0][i] - q[1][i]) * (q[0][i] - q[1][i]) / B, sag += (bar[i] - q[1][i]) * (bar[i] - q[1][i]) / B;
  printf("     after half a second %.3g mm from the processor, which moved %.3g mm\n", 1e3 * sqrt(off), 1e3 * sqrt(sag));
  check(sqrt(off) < .05 * sqrt(sag), "card and processor agree");
  /* two plates that leave less room than the cloth is thick: their skin gives way in the first frame that this card ever does */
  double plates[24];
  int plate[12] = {0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6};
  for (int i = 0; i < 8; i++) plates[3 * i] = i % 4 % 3 ? 1 : -1, plates[3 * i + 1] = i % 4 > 1 ? 1 : -1, plates[3 * i + 2] = i < 4 ? -.00225 : .00225;
  cloth_scene squeezed = {.size = sizeof squeezed, .points = P, .triangles = T, .fabrics = 1, .rest = rest, .triangle = tri, .fabric = &f,
                   .body = plates, .body_points = 8, .body_triangle = plate, .body_triangles = 4, .body_thickness = 5e-3};
  m.body = plates;
  double strays = 0;
  for (int d = 0; d < 2; d++) {
    cloth_solver *e = start(&squeezed, both[d], 0);
    check(e && !strcmp(cloth_device(e), both[d]), "a sheet between two plates");
    if (!e) return 1;
    for (int k = 0; k < 3; k++) check(cloth_step(e, &m, &r) == CLOTH_OK, "a frame");
    cloth_read(e, d ? y : x, NULL), cloth_free(e);
    for (int i = 0; i < P; i++) strays = fmax(strays, fabs((d ? y : x)[3 * i + 2]));
  }
  printf("     %.3g mm from the middle, processor and card %.3g mm apart\n", 1e3 * strays, 1e3 * mean(x, y));
  check(strays < .00225 && mean(x, y) < 1e-4, "it stays between them");
  return 0;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IOLBF, 4096);
  printf("%s", cloth_devices());
  if (strncmp(cloth_devices(), CARD_, strlen(CARD_))) return puts("SKIP no card here"), 77;
  const struct { const char *name; int (*test)(void); } cases[] = {
    {"fall", fall}, {"slope", slope}, {"press", press}, {"band", band_test}, {"solids", solids}
  };
  int ran = 0;
  for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
    if (argc > 1 && strcmp(argv[1], cases[i].name)) continue;
    setup();
    printf("running %s\n", cases[i].name);
    if (cases[i].test()) bad++;
    ran++;
  }
  if (!ran || argc > 2) return puts("FAIL unknown card test"), 1;
  puts(bad ? "FAIL" : "pass");
  return bad != 0;
}
