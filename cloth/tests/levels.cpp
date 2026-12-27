// SPDX-License-Identifier: MIT OR Apache-2.0
// The levels of the preconditioner on random sparse systems: a sheet, a block, pieces
// apart from each other, few points. Symmetric, exact where one cluster holds
// everything, and with it conjugate gradients end soon.
#include "../src/levels.h"
#include <cstdio>
#include <random>
using namespace cloth;
int main() {
  Team team(Team::processors());
  Team::Use use(&team);
  std::mt19937 g(1);
  std::uniform_real_distribution<double> u(-1, 1);
  bool good = true;
  for (auto [name, a, b, c, gap] : {std::tuple{"sheet", 60, 50, 1, 0}, {"block", 12, 12, 12, 0},
                                    {"apart", 30, 10, 3, 1}, {"few", 3, 2, 1, 0}, {"one", 1, 1, 1, 0}}) {
    int n = a * b * c;
    std::vector<V3> x(n);
    Levels::Rows m(n);
    auto at = [&](int i, int j, int k) { return (k * b + j) * a + i; };
    auto add = [&](int p, int q, const std::array<double, 36> &e) {
      for (auto &f : m[p])
        if (f.j == q) {
          for (int s = 0; s < 36; s++)
            f.m[s] += e[s];
          return;
        }
      m[p].push_back({q, e});
    };
    for (int k = 0; k < c; k++)
      for (int j = 0; j < b; j++)
        for (int i = 0; i < a; i++) {
          int p = at(i, j, k);
          x[p] = {i + .3 * u(g), j + .3 * u(g), k + .3 * u(g)};
          std::array<double, 36> d{};
          for (int s = 0; s < 6; s++)
            d[7 * s] = 1e-3;
          add(p, p, d);
          for (int q : {i + 1 < a ? at(i + 1, j, k) : -1, j + 1 < b ? at(i, j + 1, k) : -1,
                        k + 1 < c && !gap ? at(i, j, k + 1) : -1, i + 1 < a && j + 1 < b ? at(i + 1, j + 1, k) : -1}) {
            if (q < 0)
              continue;
            double r[12]; // r r' on both points together
            for (int w = 0; w < 7; w++) {
              for (double &s : r)
                s = u(g);
              std::array<double, 36> pp, pq, qp, qq;
              for (int s = 0; s < 6; s++)
                for (int t = 0; t < 6; t++)
                  pp[6 * s + t] = r[s] * r[t], pq[6 * s + t] = r[s] * r[6 + t],
                  qp[6 * s + t] = r[6 + s] * r[t], qq[6 * s + t] = r[6 + s] * r[6 + t];
              add(p, p, pp), add(p, q, pq), add(q, p, qp), add(q, q, qq);
            }
          }
        }
    std::vector<double> r(6 * n), z(6 * n);
    for (double &s : r)
      s = u(g);
    Levels d;
    bool fine = d.factor(x, std::vector<double>(n, .5), m, true);
    using Row = std::vector<double>;
    auto dot = [](const Row &a, const Row &b) {
      double s = 0;
      for (size_t i = 0; i < a.size(); i++)
        s += a[i] * b[i];
      return s;
    };
    auto half = [&](const Row &a) {
      Row b(a.size());
      d.solve(a, b);
      return b;
    };
    auto times = [&](const Row &a) {
      Row b(a.size());
      for (int p = 0; p < n; p++)
        for (auto &f : m[p])
          for (int s = 0; s < 6; s++)
            for (int t = 0; t < 6; t++)
              b[6 * p + s] += f.m[6 * s + t] * a[6 * f.j + t];
      return b;
    };
    Row w(6 * n);
    for (double &s : w)
      s = u(g);
    double skew = std::abs(dot(w, half(r)) - dot(r, half(w))) / sqrt(dot(w, half(w)) * dot(r, half(r)));
    Row q = r, p1 = half(q), y = p1;
    double all = dot(r, r), rz = dot(q, y);
    int k = 0;
    for (; k < 2000 && dot(q, q) > 1e-16 * all; k++) {
      Row e = times(p1);
      double a = rz / dot(p1, e);
      for (int i = 0; i < 6 * n; i++)
        z[i] += a * p1[i], q[i] -= a * e[i];
      y = half(q);
      double next = dot(q, y), b = next / rz;
      rz = next;
      for (int i = 0; i < 6 * n; i++)
        p1[i] = y[i] + b * p1[i];
    }
    Row e = times(z);
    for (int i = 0; i < 6 * n; i++)
      e[i] -= r[i];
    double off = sqrt(dot(e, e) / all);
    for (auto &f : m[n / 2]) // no minimum any more
      if (f.j == n / 2)
        f.m[0] = -1;
    bool caught = !d.factor(x, std::vector<double>(n, .5), m, false);
    fine &= off < 1e-7 && skew < 1e-4 && caught && k < (n <= 32 ? 8 : 200);
    printf("levels: %-5s %5d nodes: %d iterations, error %.1e, skew %.1e, no minimum %s %s\n", name, n, k, off,
           skew, caught ? "seen" : "missed", fine ? "pass" : "FAIL");
    good &= fine;
  }
  return !good;
}
