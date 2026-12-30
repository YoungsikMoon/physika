// SPDX-License-Identifier: MIT OR Apache-2.0
#include "rod.h"
#include <chrono>

static int failed;
// std::max alone drops a NaN sample. Keep the failure even if later samples recover.
static void record(double &peak, double sample) {
  peak = std::isfinite(sample) ? std::max(peak, sample) : INFINITY;
}

static void check(const char *what, double got, double want, double part) {
  bool ok = std::abs(got - want) <= part * std::abs(want) + 1e-300;
  printf("%-58s %12.6g  known %12.6g  off %7.3f %%  %s\n", what, got, want, 100 * (got / want - 1), ok ? "ok" : "FAILED");
  failed += !ok;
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
  a.run(60, 1, g, tolerance); // long steps: it comes to rest
  double A = M_PI * f.r * f.r, w = f.rho * A * 9.81, EI = f.E * A * f.r * f.r / 4;
  char name[99];
  snprintf(name, 99, "droop, %s, %d points, %.0f mm level, m", kind, n, L * 1000);
  check(name, -a.at(n - 1).z, elastica(L, w, EI), part);
}

int main() {
#ifdef TEST_METAL
  if (card::cards().empty()) return puts("Metal unavailable"), 77;
  gpu.start(0, {});
#endif
  D3 g{0, 0, -9.81};
  droop<double>("double", 9, .045, .02, 1e-12), droop<double>("double", 33, .045, .002, 1e-12);
  droop<double>("double", 9, .12, .03, 1e-12), droop<double>("double", 33, .12, .003, 1e-12);
  droop<float>("float", 33, .045, .01, 1e-7), droop<float>("float", 33, .12, .01, 1e-7);
  { // A long soft rod initially falls by the component of gravity normal to it.
    Fibre f;
    f.r = 37e-6, f.rho = 1320, f.loss = .003;
    double h = 1. / 384, miss = 0;
    for (D3 d : {unit(D3{1, 1, 1}), unit(D3{2, -1, -3}), unit(D3{1, 3, 2})}) {
      One<float> a(line(6, 4, d), f, 0, g);
      D3 tip = a.at(5);
      a.run(1, h, g, .0002);
      D3 error = a.at(5) - tip - (g - d * dot(d, g)) * (h * h);
      record(miss, std::sqrt(dot(error, error)));
    }
    printf("long rod: worst first step error %.3g m\n", miss);
    if (!(miss < 3e-6)) printf("FAILED\n"), failed++;
  }
  { // first frequency of a clamped hair, no weight: 3.516 sqrt(EI / (rho A L^4)) / 2 pi
    Fibre f;
    double L = .05, a2 = f.E * f.r * f.r / 4 / f.rho;
    int n = 17;
    One<double> a(line(n, L, {1, 0, 0}), f, 0, {0, 0, 0});
    for (int i = 1; i < n; i++) { double s = L * i / (n - 1); a.v[i].z = 1e-3 * s * s / L / L; }
    // Keep the full 0.2 s and interpolate the crossings. At 7.85 Hz even
    // 4000 steps give over 2500 samples per period.
    constexpr int steps = 4000;
    double h = .2 / steps, t = 0, z = 0, first = -1, last = -1;
    int crossings = 0;
    auto start = std::chrono::steady_clock::now();
    a.run(steps, h, {0, 0, 0}, 1e-13, [&] {
      t += h;
      double now = a.at(n - 1).z;
      if (z > 0 && now <= 0 || z < 0 && now >= 0) { double c = t - h * now / (now - z); if (first < 0) first = c; else crossings++; last = c; }
      z = now;
    });
    printf("clamped: %d steps, %d rounds in %.3f s\n", steps, a.rounds, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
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
    constexpr int rate = 384; // production step, about 350 samples per swing
    double h = 1. / rate, t = 0, z = 0, first = -1, last = -1, top[9] = {}, high = 0;
    int c = 0;
    auto start = std::chrono::steady_clock::now();
    a.run(rate * 6, h, g, 1e-9, [&] {
      t += h;
      double now = a.at(n - 1).x;
      high = std::max(high, std::abs(now));
      if (z > 0 && now <= 0 || z < 0 && now >= 0) { double at = t - h * now / (now - z); if (first < 0) first = at; else c++; last = at; if (c < 9) top[c] = high; high = 0; }
      z = now;
    });
    printf("hanging: %d steps, %d rounds in %.3f s\n", rate * 6, a.rounds, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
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
    a.run(100, 1, {0, 0, 0}, 1e-12);
    check("hook at the tip after a quarter turn of the skin, y m", a.at(n - 1).y, .015, .001);
    // With a pull across on the hook the stem twists: moment F b over GJ / L.
    double F = 1e-7, A = M_PI * f.r * f.r, EI = f.E * A * f.r * f.r / 4, GJ = EI / 1.4;
    One<double> b(x, f, 0, {0, 0, 0});
    b.s.force.at(n - 1, 3, 1) = F;
    b.run(100, 1, {0, 0, 0}, 1e-12);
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
    auto held = [&](auto &rod, double tolerance, double &drift) {
      rod.run(1536, 1. / 384, g, tolerance, [&] {
        for (int k = 0; k < rod.n; k++) { D3 d = rod.at(k) - x[k]; record(drift, dot(d, d)); }
      });
    };
    held(a, 1e-9, off), held(b, 1e-6, offb);
    printf("curly groom held for 4 s: moved at most %.3g mm in double, %.3g mm in float; rounds a step %.2f, %.2f\n", 1000 * std::sqrt(off), 1000 * std::sqrt(offb), a.rounds / 1536., b.rounds / 1536.);
    if (off > 1e-12 || offb > 1e-8) printf("FAILED\n"), failed++;
    double len = 0;
    One<float> c(x, f, 0, g); // let go: sinks, swings, keeps its length
    c.run(1536, 1. / 384, g, 1e-6, [&] {
      for (int k = 1; k < c.n; k++) { D3 d = c.at(k) - c.at(k - 1), e = x[k] - x[k - 1]; record(len, std::abs(std::sqrt(dot(d, d) / dot(e, e)) - 1)); }
    });
    printf("the same let go: longest change of a segment %.2g, rounds a step %.2f, worst %d\n", len, c.rounds / 1536., c.worst);
    if (len > 1e-4) printf("FAILED\n"), failed++;
  }
  { // Released from a tight fold against a collar. A near half turn should
    // unbend on the same time scale as a slightly wider fold.
    Fibre f;
    f.loss = .003;
    D3 zero = {};
    for (double gap : {.0001, .001}) {
      One<float> a({{0, 0, 0}, {.02, 0, 0}, {0, gap, 0}}, f, 0, zero, true);
      a.run(11, 1. / 384, zero, 1e-5);
      printf("opened a %.1f mm fold to %.1f mm, worst %d rounds\n", gap * 1e3, a.at(2).x * 1e3, a.worst);
      if (!(a.at(2).x > .03) || a.worst > 24) printf("FAILED\n"), failed++;
    }
  }
  { // shaken hard: 10 cm to and fro three times a second at the root, .25 m of hair
    Fibre f;
    f.loss = .002;
    for (double r : {8e-6, 40e-6, 100e-6}) {
      f.r = r;
      One<float> a(line(16, .25, {0, 0, -1}), f, 0, g);
      double fast = 0;
      float roots[1536];
      for (int i = 1; i <= 1536; i++) roots[i - 1] = .1f * std::sin(2 * M_PI * 3 * i / 384.);
      a.run(1536, 1. / 384, g, 1e-5, [&] {
        for (auto &u : a.v) record(fast, dot(u, u));
      }, roots);
      printf("shaken, radius %3.0f um: rounds a step %.2f, worst %d, fastest %.1f m/s\n", r * 1e6, a.rounds / 1536., a.worst, std::sqrt(fast));
      if (!(fast < 1e3) || a.worst > 49) printf("FAILED\n"), failed++;
    }
  }
  printf(failed ? "%d FAILED\n" : "all right\n", failed);
  return failed != 0;
}
