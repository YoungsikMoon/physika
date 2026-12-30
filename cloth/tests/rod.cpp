// SPDX-License-Identifier: MIT OR Apache-2.0
// Compare every Newton round, including the fraction carried to the next one.
#include "rod.h"
#include <cstdlib>

template <class T> static void summary(const T *a, int n) {
  if (!a) { printf("    - - - - -"); return; }
  double length = 0, bend = 0;
  for (int j = 1; j < n; j++) {
    auto x = [&](int i) { auto p = a + 2 + 7 * i; return D3{double(p[0]), double(p[1]), double(p[2])}; };
    auto q = [&](int i) { auto p = a + 5 + 7 * i; return Q4<double>{double(p[0]), double(p[1]), double(p[2]), double(p[3])}; };
    auto d = x(j) - x(j - 1), k = curl(q(j - 1), q(j));
    length += std::sqrt(dot(d, d));
    bend = std::max(bend, std::sqrt(dot(k, k)));
  }
  printf("    %.9g %.9g %.9g %.9g %.9g", length, bend, double(a[0]), double(a[1]), double(a[2 + 7 * (n - 1)]));
}

template <class T> static void compare(bool metal, double gap, double radius, int steps) {
  bool fold = gap != 0;
  D3 g{0, 0, fold ? 0. : -9.81};
  Fibre f;
  f.loss = fold ? .003 : .002;
  f.r = radius;
  auto x = fold ? std::vector<D3>{{0,0,0}, {.02,0,0}, {0,gap,0}} : line(16, .25, {0,0,-1});
  One<T> a(x, f, 0, g, fold), b(x, f, 0, g, fold);
  int width = 2 + 7 * a.n;
  std::vector<T> cpu(50 * width);
  auto trace = metal ? gpu.room(cpu.size() * sizeof(T)) : 0;
  double h = 1. / 384, tol = 1e-5;
  printf("%s %s %.3g um\n", sizeof(T) == 4 ? "float" : "paired", fold ? "fold gap" : "shake radius", (fold ? gap : radius) * 1e6);
  for (int i = 1; i <= steps; i++) {
    if (!fold) a.s.x.at(0, 3, 0) = b.s.x.at(0, 3, 0) = float(.1f * std::sin(2 * M_PI * 3 * i / 384.));
    a.prepare(h, g);
    T part = {};
    int k = 0;
    while (k++ < 50) {
      T residual = sweep(a.s, T(h), T(f.loss), part);
      auto p = cpu.data() + (k - 1) * width;
      *p++ = residual, *p++ = part;
      for (int j = 0; j < a.n; j++) {
        for (int c = 0; c < 3; c++) *p++ = a.s.x.at(j, 3, c);
        for (int c = 0; c < 4; c++) *p++ = a.s.q.at(j, 4, c);
      }
      if (!(residual > T(tol))) break;
    }
    a.finish(h, k);
    int l = 0;
    if (metal) {
      b.prepare(h, g);
      l = b.solve(h, tol, trace);
      b.finish(h, l);
    }
    for (int r = 0; r < std::min(50, std::max(k, l)); r++) {
      auto p = r < k ? cpu.data() + width * r : nullptr;
      auto q = r < l ? (T *)gpu.at(trace) + width * r : nullptr;
      printf("%d %d", i, r + 1);
      summary(p, a.n), summary(q, a.n);
      int first = -1;
      if (p && q) for (int j = 0; j < 7 * a.n; j++)
        if (double(p[2 + j]) != double(q[2 + j])) { first = j; break; }
      if (first < 0) puts(p && q ? "    same_points" : "    -");
      else printf("    %d.%s %.12g %.12g\n", first / 7, (const char *[]){"x","y","z","qx","qy","qz","qw"}[first % 7],
                  double(p[first + 2]), double(q[first + 2]));
    }
  }
  if (metal) gpu.free(trace);
}

int main(int argc, char **argv) {
  bool metal = !card::cards().empty();
  if (metal) gpu.start(0, {});
  else puts("Metal unavailable, CPU trace only");
  puts("step round    CPU length max_curl residual part tip_x    Metal length max_curl residual part tip_x    first_difference cpu metal");
  for (double gap : {.0001, .001}) {
    compare<float>(metal, gap, 40e-6, 11);
    compare<real>(metal, gap, 40e-6, 11);
  }
  int steps = argc > 1 ? std::clamp(atoi(argv[1]), 1, 1536) : 12;
  for (double r : {8e-6, 40e-6, 100e-6}) {
    compare<float>(metal, 0, r, steps);
    compare<real>(metal, 0, r, steps);
  }
  return metal ? 0 : 77;
}
