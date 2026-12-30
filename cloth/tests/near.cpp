// SPDX-License-Identifier: MIT OR Apache-2.0
// Closest points against a dense search, also where corners lie on each other,
// on one line, or nearly so.
#include "../src/near.h"
#include "../src/card/layout.h"
#include <cstdio>
#include <random>
using namespace cloth;
int main() {
  // A point touches a face that occurs twice, and one more face with the same first edge.
  struct Contact { int x, y, z, w; };
  Contact list[] = {{0, 1, 2, 3}, {0, 1, 2, 4}, {0, 1, 2, 3}};
  int writes[3]{};
  for (int i = 0; i < 3; i++) {
    int slot = 0;
    for (int j = 0; j < 3; j++)
      slot += sooner(list[j], 1, j, list[i], 1, i);
    if (slot >= 3 || ++writes[slot] != 1)
      return printf("duplicate contact slot %d\n", slot), 1;
  }
  std::mt19937 g(1);
  std::uniform_real_distribution<double> u(-1, 1);
  auto any = [&] { return V3{u(g), u(g), u(g)}; };
  bool good = true;
  const char *name[] = {"any shape", "two corners in one place", "all in one place", "on one line", "almost in one place"};
  for (int kind = 0; kind < 5; kind++) {
    double most = 0;
    int odd = 0;
    for (int trial = 0; trial < 6000; trial++) {
      Pair p{{0, 1, 2, 3}, trial % 2 == 0, 0, 1, 1, 0};
      V3 x[4] = {any(), any(), any(), any()};
      int first = p.edges ? (trial / 2 % 2 ? 0 : 2) : 1, last = p.edges ? first + 2 : 4, k = first + trial / 4 % (last - first);
      int next = first + (k + 1 - first) % (last - first);
      if (kind == 1)
        x[next] = x[k];
      if (kind == 2)
        for (int j = first; j < last; j++)
          x[j] = x[first];
      if (kind == 3)
        x[p.edges ? 3 : 3] = p.edges ? x[2] + (x[1] - x[0]) * u(g) : x[1] + (x[2] - x[1]) * (2 * u(g));
      if (kind == 4)
        x[next] = x[k] + any() * 1e-13;
      Near q = nearest(p, x);
      V3 o;
      for (int j = 0; j < 4; j++)
        o += x[j] * q.w[j];
      if (!std::isfinite(q.d) || std::abs(norm(o) - q.d) > 1e-12) {
        odd++;
        continue;
      }
      double best = 1e300;
      const int m = 40;
      for (int i = 0; i <= m; i++)
        for (int j = 0; j <= m; j++) {
          double a = double(i) / m, b = double(j) / m;
          if (p.edges)
            best = std::min(best, norm(x[0] + (x[1] - x[0]) * a - x[2] - (x[3] - x[2]) * b));
          else if (i + j <= m)
            best = std::min(best, norm(x[0] - x[1] - (x[2] - x[1]) * a - (x[3] - x[1]) * b));
        }
      most = std::max(most, q.d - best); // the search can't be nearer than the nearest
    }
    bool ok = !odd && most < 1e-9;
    good &= ok;
    printf("near: %-26s %d not a number or not itself, farther than a search by %.1e %s\n", name[kind], odd, most, ok ? "pass" : "FAIL");
  }
  // An empty box adds nothing: or a tree without its cloth would be searched to its last leaf for each point.
  Box none, one;
  one.add(V3{1, 2, 3}), one.add(none), none.add(Box{});
  const bool empty = one.lo.x == 1 && one.hi.z == 3 && !none.meets(one) && !none.meets(none);
  printf("near: an empty box adds nothing %s\n", empty ? "pass" : "FAIL");
  return !good || !empty;
}
