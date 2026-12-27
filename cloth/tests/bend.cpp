// SPDX-License-Identifier: MIT OR Apache-2.0
// Bending against exact thin-plate results, over mesh direction, irregularity
// and refinement. Small deflection, so one linear solve.
#include "../src/bend.h"
#include <cstdio>
#include <random>
using namespace cloth;

std::vector<double> solve(const Csr &k, const std::vector<char> &pin,
                          const std::vector<double> &load) {
  int n = pin.size();
  std::vector<int> id(n, -1), back;
  for (int i = 0; i < n; i++)
    if (!pin[i])
      id[i] = back.size(), back.push_back(i);
  int m = back.size();
  std::vector<double> A(size_t(m) * m), b(m);
  for (int i = 0; i < m; i++) {
    b[i] = load[back[i]];
    for (int e = k.start[back[i]]; e < k.start[back[i] + 1]; e++)
      if (id[k.col[e]] >= 0)
        A[size_t(i) * m + id[k.col[e]]] = k.val[e];
  }
  for (int j = 0; j < m; j++) { // Cholesky by rows
    double *aj = &A[size_t(j) * m];
    each(m - j, [&](int64_t k) {
      int i = j + k;
      double *ai = &A[size_t(i) * m];
      double s = ai[j];
      for (int q = 0; q < j; q++)
        s -= ai[q] * aj[q];
      if (i > j)
        ai[j] = s;
      else
        ai[j] = s;
    });
    double d = std::sqrt(aj[j]);
    for (int i = j; i < m; i++)
      A[size_t(i) * m + j] /= d;
  }
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < i; j++)
      b[i] -= A[size_t(i) * m + j] * b[j];
    b[i] /= A[size_t(i) * m + i];
  }
  for (int i = m - 1; i >= 0; i--) {
    for (int j = i + 1; j < m; j++)
      b[i] -= A[size_t(j) * m + i] * b[j];
    b[i] /= A[size_t(i) * m + i];
  }
  std::vector<double> w(n);
  for (int i = 0; i < m; i++)
    w[back[i]] = b[i];
  return w;
}

std::vector<double> weight(const std::vector<V3> &x, const std::vector<Tri> &t,
                           double q) {
  std::vector<double> f(x.size());
  for (auto a : t) {
    double s = norm(cross(x[a[1]] - x[a[0]], x[a[2]] - x[a[0]])) / 6;
    for (int v : a)
      f[v] += s * q;
  }
  return f;
}

int main() {
  Team team(Team::processors());
  Team::Use use(&team);
  int bad = 0;
  const char *names[] = {"diagonal", "other diagonal", "alternating",
                         "jittered", "staggered", "stretched"};
  for (int held = 0; held < 2; held++)
  for (int kind = 0; kind < 6; kind++) {
    if (!kind)
      puts(held ? "clamped strip, tip / exact (qL4/8D). The clamp is two rows of held points"
                : "strip on two lines of points, middle / exact (5qL4/384D)");
    printf("%-15s", names[kind]);
    for (int nx : {4, 8, 16, 32}) {
      double L = .05, W = .025, h = L / nx;
      int ny = kind == 5 ? std::max(1, nx / 6) : nx / 2, back = held ? 2 : 0;
      std::mt19937 rng(7);
      std::uniform_real_distribution<double> u(-.22, .22), coin(0, 1);
      std::vector<V3> x;
      std::vector<char> pin;
      for (int i = -back; i <= nx; i++)
        for (int j = 0; j <= ny; j++) {
          double a = i * h, b = W * j / ny;
          bool in = i > 0 && i < nx && j > 0 && j < ny;
          if (kind == 3 && in)
            a += u(rng) * h, b += u(rng) * h;
          if (kind == 4 && j % 2 && i > 0 && i < nx)
            a += .5 * h * (i < nx - 1 ? 1 : .5);
          x.push_back({a, b, 0});
          pin.push_back(i <= 0 || !held && i == nx);
        }
      std::vector<Tri> t;
      for (int i = 0; i < nx + back; i++)
        for (int j = 0; j < ny; j++) {
          int a = i * (ny + 1) + j, b = a + ny + 1, c = b + 1, d = a + 1;
          bool f = kind == 1 || kind == 2 && (i + j) % 2 ||
                   kind == 3 && coin(rng) < .5 || kind == 4 && j % 2 == 0;
          if (f)
            t.push_back({a, b, d}), t.push_back({b, c, d});
          else
            t.push_back({a, b, c}), t.push_back({a, c, d});
        }
      auto k = bending(x.size(), x, t, std::vector<Rigid>(t.size(), {4e-6, 4e-6, {1, 0, 0}, false}));
      auto w = solve(k.k, pin, weight(x, t, .8829));
      double tip = 0;
      for (int j = 0; j <= ny; j++)
        tip += w[(held ? nx + 2 : nx / 2) * (ny + 1) + j] / (ny + 1);
      double r = tip / (.8829 * L * L * L * L / 4e-6 * (held ? 1 / 8. : 5 / 384.));
      printf(" %8.4f", r);
      bad += nx >= (held ? 32 : 16) && std::abs(r - 1) > (held ? .05 : .02);
    }
    puts("");
  }
  // Unequal threads: a narrow strip cut at an angle, against Peirce's formula
  // and the torque of its supports.
  puts("strip cut at an angle, warp 32.1 and weft 10.3 uN m, middle / exact");
  for (double deg : {0., 30., 45., 60., 90.}) {
    printf("%3.0f degrees    ", deg);
    double a = deg * pi / 180, r = 0;
    for (int ny : {2, 4, 8}) {
      double L = .06, W = .003, h = W / ny;
      int nx = std::lround(L / h);
      std::vector<V3> x;
      std::vector<char> pin;
      std::vector<Tri> t;
      for (int i = 0; i <= nx; i++)
        for (int j = 0; j <= ny; j++)
          x.push_back({i * h, j * h, 0}), pin.push_back(i == 0 || i == nx);
      for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++) {
          int p = i * (ny + 1) + j, b = p + ny + 1, c = b + 1, d = p + 1;
          if ((i + j) % 2)
            t.push_back({p, b, d}), t.push_back({b, c, d});
          else
            t.push_back({p, b, c}), t.push_back({p, c, d});
        }
      auto k = bending(x.size(), x, t, std::vector<Rigid>(t.size(), {32.1e-6, 10.3e-6, {cos(a), sin(a), 0}, false}));
      auto w = solve(k.k, pin, weight(x, t, .8829));
      double mid = 0;
      for (int j = 0; j <= ny; j++)
        mid += w[nx / 2 * (ny + 1) + j] / (ny + 1);
      // Compliances turned by a. The supports keep both ends from twisting,
      // which costs a torque -S16 / S66 times the mean moment.
      double c = cos(a), s = sin(a), p1 = 1 / 32.1e-6, p2 = 1 / 10.3e-6, p6 = 2 * sqrt(p1 * p2);
      double S11 = pow(c * c * sqrt(p1) + s * s * sqrt(p2), 2);
      double S16 = c * s * (2 * c * c * p1 - 2 * s * s * p2 - (c * c - s * s) * p6);
      double S66 = 4 * c * c * s * s * (p1 + p2) + pow(c * c - s * s, 2) * p6;
      r = mid / (.8829 * L * L * L * L * (S11 * 5 / 384 - S16 * S16 / S66 / 96));
      printf(" %8.4f", r);
    }
    bad += std::abs(r - 1) > .01;
    puts("");
  }
  puts("annulus held inside, rim / exact, polar mesh (Poisson 0)");
  for (int n : {4, 8, 16}) {
    int m = 12 * n;
    std::vector<V3> x;
    std::vector<char> pin;
    std::vector<Tri> t;
    for (int i = -2; i <= n; i++)
      for (int j = 0; j < m; j++) {
        double r = .09 + .06 * i / n, a = 2 * pi * j / m;
        x.push_back({r * cos(a), r * sin(a), 0});
        pin.push_back(i <= 0);
      }
    for (int i = 0; i < n + 2; i++)
      for (int j = 0; j < m; j++) {
        int a = i * m + j, b = a + m, d = i * m + (j + 1) % m, c = d + m;
        t.push_back({a, b, c}), t.push_back({a, c, d});
      }
    auto k = bending(x.size(), x, t, std::vector<Rigid>(t.size(), {778.224e-6, 778.224e-6, {1, 0, 0}, false}));
    auto w = solve(k.k, pin, weight(x, t, .53019 * .25));
    double rim = 0;
    for (int j = 0; j < m; j++)
      rim += w[w.size() - 1 - j] / m;
    printf("%4d rings %8.4f\n", n, rim / .330543614e-3);
    bad += n == 16 && std::abs(rim / .330543614e-3 - 1) > .04;
  }
  puts(bad ? "FAIL" : "pass");
  return bad > 0;
}
