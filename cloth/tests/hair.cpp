// SPDX-License-Identifier: MIT OR Apache-2.0
// One hair against known answers.
#include "../src/hair/lanes.h"
#include "../src/hair/groom.h"
#include <cstdio>
#include <functional>
using namespace hair;

static int failed;
static void check(const char *what, double got, double want, double part) {
  bool ok = std::abs(got - want) <= part * std::abs(want) + 1e-300;
  printf("%-58s %12.6g  known %12.6g  off %7.3f %%  %s\n", what, got, want, 100 * (got / want - 1), ok ? "ok" : "FAILED");
  failed += !ok;
}

struct Fibre { double r = 40e-6, E = 4e9, rho = 1300, nu = .4, loss = 0; };

template <class T> struct One {
  int n;
  Fibre f;
  std::vector<T> store;
  std::vector<D3> v, before;
  std::vector<Q4<double>> qwas;
  Strand<T> s;
  int rounds = 0, worst = 0;
  static constexpr int width[13] = {1, 1, 2, 3, 3, 4, 3, 3, 3, 6, 3, WORK, 0};
  One(const std::vector<D3> &x, Fibre f, double hold, D3 g, bool straight = false) : n((int)x.size()), f(f), store(n * 80), v(n, D3{0, 0, 0}), before(n), qwas(n) {
    T *p = store.data();
    Rows<T> *rows[] = {&s.length, &s.mass, &s.bend, &s.rest, &s.x, &s.q, &s.pull, &s.target, &s.force, &s.firm, &s.was, &s.work};
    for (int i = 0; i < 12; i++) *rows[i] = {p, 1}, p += n * width[i];
    s.rows = n, s.count = (T)n;
    double A = M_PI * f.r * f.r, EI = f.E * A * f.r * f.r / 4, GJ = EI / (1 + f.nu);
    std::vector<double> l(n), m(n), ei(n, EI), gj(n, GJ);
    for (int i = 1; i < n; i++) l[i] = std::sqrt(dot(x[i] - x[i - 1], x[i] - x[i - 1]));
    for (int i = 0; i < n; i++) m[i] = f.rho * A * .5 * (l[i] + (i + 1 < n ? l[i + 1] : 0));
    std::vector<Q4<double>> q(n);
    frames(x.data(), n, q.data());
    std::vector<D3> w(n), k(n);
    for (int i = 0; i < n; i++) w[i] = g * m[i];
    rest(x.data(), q.data(), l.data(), ei.data(), gj.data(), w.data(), n, hold, 1e9, k.data());
    for (int i = 0; i < n; i++) {
      s.length.one(i, l[i]), s.mass.one(i, m[i]), s.bend.at(i, 2, 0) = EI, s.bend.at(i, 2, 1) = GJ;
      auto c = straight ? D3{0, 0, 0} : k[i];
      s.rest.v3(i, V3<T>{(T)c.x, (T)c.y, (T)c.z}), s.x.v3(i, V3<T>{(T)x[i].x, (T)x[i].y, (T)x[i].z});
      s.q.q4(i, Q4<T>{(T)q[i].x, (T)q[i].y, (T)q[i].z, (T)q[i].w});
      qwas[i] = q[i];
    }
  }
  D3 at(int i) { auto a = s.x.v3(i); return {a.x, a.y, a.z}; }
  void step(double h, D3 g, double tolerance = 1e-9, double drag = 0) {
    for (int i = 0; i < n; i++) {
      before[i] = at(i);
      if (i + 1 < n) s.was.v3(i, curl(s.q.q4(i), s.q.q4(i + 1)));
      D3 y = before[i] + v[i] * (h / (1 + drag * h)) + g * (h * h / (1 + drag * h));
      s.target.v3(i, V3<T>{(T)y.x, (T)y.y, (T)y.z});
    }
    int k = 0;
    T part = 0;
    while (k++ < 50 && sweep<T>(s, (T)h, (T)f.loss, part) > tolerance) ;
    rounds += k, worst = std::max(worst, k);
    for (int i = 0; i < n; i++) v[i] = (at(i) - before[i]) * (1 / h);
  }
};

static std::vector<D3> line(int n, double l, D3 d) {
  std::vector<D3> x(n);
  for (int i = 0; i < n; i++) x[i] = d * (l * i / (n - 1));
  return x;
}

// Exact: a clamped rod under its own weight, EI theta'' = - w (L - s) cos theta. Shooting on the curvature at the root.
static double elastica(double L, double w, double EI) {
  auto end = [&](double k0, double *down) {
    int N = 4000;
    double th = 0, k = k0, h = L / N, y = 0;
    for (int i = 0; i < N; i++) {
      auto f = [&](double s, double t) { return -w * (L - s) * std::cos(t) / EI; };
      double s = i * h, k1 = f(s, th), t2 = th + .5 * h * k, k2 = f(s + .5 * h, t2), t3 = t2 + .25 * h * h * k1, k3 = f(s + .5 * h, t3), t4 = th + h * k + .5 * h * h * k2;
      y += h / 6 * (std::sin(th) + 2 * std::sin(t2) + 2 * std::sin(t3) + std::sin(t4));
      th += h * k + h * h / 6 * (k1 + k2 + k3), k += h / 6 * (k1 + 2 * k2 + 2 * k3 + f(s + h, t4));
    }
    if (down) *down = y;
    return k;
  };
  double lo = 0, hi = w * L * L / 2 / EI * 1.0001, y;
  for (int i = 0; i < 100; i++) (end(.5 * (lo + hi), 0) > 0 ? hi : lo) = .5 * (lo + hi);
  end(lo, &y);
  return y;
}

template <class T> static void droop(const char *kind, int n, double L, double part, double tolerance) {
  Fibre f;
  D3 g{0, 0, -9.81};
  One<T> a(line(n, L, {1, 0, 0}), f, 0, g);
  for (int i = 0; i < 60; i++) a.step(1, g, tolerance); // long steps: it comes to rest
  double A = M_PI * f.r * f.r, w = f.rho * A * 9.81, EI = f.E * A * f.r * f.r / 4;
  char name[99];
  snprintf(name, 99, "droop, %s, %d points, %.0f mm level, m", kind, n, L * 1000);
  check(name, -a.at(n - 1).z, elastica(L, w, EI), part);
}

int main() {
  D3 g{0, 0, -9.81};
  droop<double>("double", 9, .045, .02, 1e-12), droop<double>("double", 33, .045, .002, 1e-12);
  droop<double>("double", 9, .12, .03, 1e-12), droop<double>("double", 33, .12, .003, 1e-12);
  droop<float>("float", 33, .045, .01, 1e-7), droop<float>("float", 33, .12, .01, 1e-7);
  { // first frequency of a clamped hair, no weight: 3.516 sqrt(EI / (rho A L^4)) / 2 pi
    Fibre f;
    double L = .05, a2 = f.E * f.r * f.r / 4 / f.rho;
    int n = 17;
    One<double> a(line(n, L, {1, 0, 0}), f, 0, {0, 0, 0});
    for (int i = 1; i < n; i++) { double s = L * i / (n - 1); a.v[i].z = 1e-3 * s * s / L / L; }
    double h = 2e-6, t = 0, z = 0, first = -1, last = -1;
    int crossings = 0;
    for (int i = 0; i < 100000; i++) {
      a.step(h, {0, 0, 0}, 1e-13), t += h;
      double now = a.at(n - 1).z;
      if (z > 0 && now <= 0 || z < 0 && now >= 0) { double c = t - h * now / (now - z); if (first < 0) first = c; else crossings++; last = c; }
      z = now;
    }
    check("frequency of a clamped hair, 50 mm, 17 points, Hz", crossings / 2. / (last - first), 3.5160 * std::sqrt(a2) / L / L / 2 / M_PI, .02);
  }
  { // small swings of a hanging chain: omega = 1.2024 sqrt(g / L); a soft hair does nearly that
    Fibre f;
    f.r = 5e-6;
    double L = .3, tilt = .02;
    int n = 33;
    // Clamped at the root: the bend there is short, sqrt(EI / T).
    One<double> a(line(n, L, {0, 0, -1}), f, 0, g);
    for (int i = 1; i < n; i++) { double s = L * i / (n - 1); a.v[i].x = tilt * s * s / L; }
    double h = 1. / 3072, t = 0, z = 0, first = -1, last = -1, top[9] = {}, high = 0;
    int c = 0;
    for (int i = 0; i < 3072 * 6; i++) {
      a.step(h, g, 1e-9), t += h;
      double now = a.at(n - 1).x;
      high = std::max(high, std::abs(now));
      if (z > 0 && now <= 0 || z < 0 && now >= 0) { double at = t - h * now / (now - z); if (first < 0) first = at; else c++; last = at; if (c < 9) top[c] = high; high = 0; }
      z = now;
    }
    check("swing of a hanging soft hair, .3 m, 33 points, Hz", c / 2. / (last - first), 1.20241 * std::sqrt(9.81 / L) / 2 / M_PI, .01);
    printf("   its swings, m: %.4f %.4f %.4f %.4f %.4f\n", top[1], top[2], top[3], top[4], top[5]);
  }
  { // 90 degrees of turn at the skin carry a level straight hair round without bending; a hair with a hook at its end turns the hook
    Fibre f;
    std::vector<D3> x = line(17, .04, {0, 0, 1});
    for (int i = 1; i <= 6; i++) x.push_back({.0025 * i, 0, .04});
    int n = (int)x.size();
    One<double> a(x, f, 0, {0, 0, 0});
    Q4<double> skin = a.s.q.q4(0), by = unit(Q4<double>{0, 0, 1, 1});
    a.s.q.q4(0, unit(by * skin));
    for (int i = 0; i < 100; i++) a.step(1, {0, 0, 0}, 1e-12);
    check("hook at the tip after a quarter turn of the skin, y m", a.at(n - 1).y, .015, .001);
    // With a pull across on the hook the stem twists: moment F b over GJ / L.
    double F = 1e-7, A = M_PI * f.r * f.r, EI = f.E * A * f.r * f.r / 4, GJ = EI / 1.4;
    One<double> b(x, f, 0, {0, 0, 0});
    b.s.force.at(n - 1, 3, 1) = F;
    for (int i = 0; i < 100; i++) b.step(1, {0, 0, 0}, 1e-12);
    double Lt = .015, twist = F * Lt * .04 / GJ, y = twist * Lt + F * .04 * .04 * .04 / 3 / EI + F * Lt * Lt * Lt / 3 / EI;
    check("pull on the hook: twist and bending of the stem, m", b.at(n - 1).y, y, .02);
  }
  { // drawn groom, weight held: it stays. Twice as large it would still be balanced, but like a pencil on its tip
    Fibre f;
    std::vector<D3> x;
    for (int i = 0; i < 24; i++) { double t = i * .35; x.push_back(D3{.006 * std::cos(t) + .01 * i * .4, .006 * std::sin(t), .02 * std::sin(i * .13) + .004 * i} * .5); }
    One<double> a(x, f, 1, g);
    One<float> b(x, f, 1, g);
    a.f.loss = b.f.loss = .002;
    double off = 0, offb = 0;
    for (int i = 0; i < 1536; i++) {
      a.step(1. / 384, g, 1e-9), b.step(1. / 384, g, 1e-6);
      for (int k = 0; k < a.n; k++) { D3 d = a.at(k) - x[k], e = b.at(k) - x[k]; off = std::max(off, dot(d, d)), offb = std::max(offb, dot(e, e)); }
    }
    printf("curly groom held for 4 s: moved at most %.3g mm in double, %.3g mm in float; rounds a step %.2f, %.2f\n", 1000 * std::sqrt(off), 1000 * std::sqrt(offb), a.rounds / 1536., b.rounds / 1536.);
    if (off > 1e-12 || offb > 1e-8) printf("FAILED\n"), failed++;
    double len = 0;
    One<float> c(x, f, 0, g); // let go: sinks, swings, keeps its length
    for (int i = 0; i < 1536; i++) {
      c.step(1. / 384, g, 1e-6);
      for (int k = 1; k < c.n; k++) { D3 d = c.at(k) - c.at(k - 1), e = x[k] - x[k - 1]; len = std::max(len, std::abs(std::sqrt(dot(d, d) / dot(e, e)) - 1)); }
    }
    printf("the same let go: longest change of a segment %.2g, rounds a step %.2f, worst %d\n", len, c.rounds / 1536., c.worst);
    if (len > 1e-4) printf("FAILED\n"), failed++;
  }
  { // shaken hard: 10 cm to and fro three times a second at the root, .25 m of hair
    Fibre f;
    f.loss = .002;
    for (double r : {8e-6, 40e-6, 100e-6}) {
      f.r = r;
      One<float> a(line(16, .25, {0, 0, -1}), f, 0, g);
      double fast = 0;
      for (int i = 1; i <= 1536; i++) {
        float to = .1f * std::sin(2 * M_PI * 3 * i / 384.), was = a.s.x.at(0, 3, 0);
        a.s.x.at(0, 3, 0) = to;
        (void)was;
        a.step(1. / 384, g, 1e-5);
        for (auto &u : a.v) fast = std::max(fast, dot(u, u));
      }
      printf("shaken, radius %3.0f um: rounds a step %.2f, worst %d, fastest %.1f m/s\n", r * 1e6, a.rounds / 1536., a.worst, std::sqrt(fast));
      if (!(fast < 1e3) || a.worst > 49) printf("FAILED\n"), failed++;
    }
  }
  printf(failed ? "%d FAILED\n" : "all right\n", failed);
  return failed != 0;
}
