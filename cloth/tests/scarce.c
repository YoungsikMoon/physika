/* SPDX-License-Identifier: MIT OR Apache-2.0
 * A computer that has no more memory or threads to give: every call comes back, with an error in words or with the answer, and none ends the program.
 * On Linux: there a process can be given less. */
#include "../include/physika_cloth.h"
#include "../include/physika_hair.h"
#include <stdio.h>
#ifndef __linux__
int main(void) { return puts("SKIP only on Linux"), 77; }
#else
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
enum { N = 30, P = (N + 1) * (N + 1), T = 2 * N * N, HAIRS = 40, EACH = 6 };
static double rest[3 * P], x[3 * P], v[3 * P], strand[3 * HAIRS * EACH];
static int tri[3 * T], first[HAIRS + 1];
static void ended(int ok, const char *what) {
  if (!ok && !*cloth_error()) printf("%s fails and says nothing\n", what), exit(3);
}
static void cloth(void) {
  cloth_fabric f = {.density = .2, .warp = 1000, .weft = 1000, .shear = 30, .bend_warp = 1e-5, .bend_weft = 1e-5, .friction = .4, .thickness = 1e-3};
  cloth_scene s = {.size = sizeof s, .points = P, .triangles = T, .fabrics = 1, .rest = rest, .triangle = tri, .fabric = &f};
  cloth_options o = {.size = sizeof o, .device = "cpu", .threads = 8, .steps = 2};
  cloth_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}};
  cloth_solver *a = cloth_new(&s, &o);
  ended(a != NULL, "cloth_new");
  if (!a) return;
  ended(cloth_step(a, &m, NULL) == CLOTH_OK, "cloth_step"), cloth_read(a, x, v);
  size_t size = cloth_save(a, NULL, 0);
  ended(size > 0, "cloth_save");
  void *to = size ? malloc(size) : NULL;
  if (to && cloth_save(a, to, size) == size) ended(cloth_load(a, to, size) == CLOTH_OK, "cloth_load");
  free(to), cloth_free(a);
}
static void hair(void) {
  hair_scene s = {.size = sizeof s, .hairs = HAIRS, .points = HAIRS * EACH, .first = first, .point = strand, .fibre = {.diameter = 7e-5, .density = 1300, .young = 4e9, .friction = .3}};
  hair_options o = {.size = sizeof o, .device = "cpu", .threads = 8};
  hair_motion m = {.size = sizeof m, .seconds = 1 / 24., .gravity = {0, 0, -9.81}};
  hair_solver *a = hair_new(&s, &o);
  ended(a != NULL, "hair_new");
  if (!a) return;
  ended(hair_step(a, &m, NULL) == CLOTH_OK, "hair_step"), hair_read(a, x, v);
  size_t size = hair_save(a, NULL, 0);
  void *to = size ? malloc(size) : NULL;
  if (to && hair_save(a, to, size) == size) ended(hair_load(a, to, size) == CLOTH_OK, "hair_load");
  free(to), hair_free(a);
}
/* A single segment needs 136 million contacts at 5 mm spacing. The
 * 16-float stride overflows a signed index. Reject it before allocation. */
static void enormous(void) {
  double x[] = {0,0,0, 0,0,680000};
  int start[] = {0,2};
  hair_scene s = {.size = sizeof s, .hairs = 1, .points = 2, .first = start, .point = x, .fibre = {.diameter = 7e-5}};
  hair_options o = {.size = sizeof o, .device = "cpu", .threads = 1};
  hair_solver *a = hair_new(&s, &o);
  if (a || !strstr(cloth_error(), "too much hair")) {
    fprintf(stderr, "oversized contact buffer: %s\n", cloth_error());
    _exit(5);
  }
}
int main(void) {
  int bad = 0, full = 0;
  for (int i = 0; i <= N; i++)
    for (int j = 0; j <= N; j++) rest[3 * (i * (N + 1) + j)] = i * .02, rest[3 * (i * (N + 1) + j) + 1] = j * .02;
  for (int i = 0, k = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      int a = i * (N + 1) + j, b = a + N + 1, q[6] = {a, b, b + 1, a, b + 1, a + 1};
      memcpy(tri + k, q, sizeof q), k += 6;
    }
  for (int h = 0; h < HAIRS; h++)
    for (int i = 0; i < EACH; i++) first[h + 1] = (h + 1) * EACH, strand[3 * (h * EACH + i)] = h * .002, strand[3 * (h * EACH + i) + 2] = -.02 * i;
  for (int what = 0; what < 3; what++)
    for (long more = what == 2 ? 98000 : 0; more < 100000; more += more < 4000 ? 211 : 4001) { /* kB */
      fflush(stdout);
      pid_t child = fork();
      if (!child) {
        long pages = 0;
        FILE *g = fopen("/proc/self/statm", "r");
        if (!g || fscanf(g, "%ld", &pages) != 1) _exit(4);
        fclose(g);
        struct rlimit most = {pages * sysconf(_SC_PAGESIZE) + more * 1024, RLIM_INFINITY};
        if (setrlimit(RLIMIT_AS, &most)) _exit(4);
        if (what == 2) enormous();
        else if (what) hair();
        else cloth();
        _exit(*cloth_error() ? 0 : 1);
      }
      int how = 0;
      waitpid(child, &how, 0);
      if (WIFSIGNALED(how) || WEXITSTATUS(how) > 1) printf("FAIL %s with %ld kB: %s %d\n", what ? "hair" : "cloth", more, WIFSIGNALED(how) ? "signal" : "exit", WIFSIGNALED(how) ? WTERMSIG(how) : WEXITSTATUS(how)), bad++;
      else full += WEXITSTATUS(how) == 1;
    }
  printf("%d ended the program, %d had enough\n", bad, full);
  return bad || !full;
}
#endif
