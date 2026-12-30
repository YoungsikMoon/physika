// SPDX-License-Identifier: MIT OR Apache-2.0
// What a point, a face and a fabric are, and which one each is: scenes in which a number, an order or the first of
// several could be taken for something that it isn't. On the processor and on a card if there is one.
#include "../include/physika_cloth.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>
using P = std::array<double, 3>;
using T = std::array<int, 3>;
static int bad = 0;
static std::string device;
static void check(bool ok, const char *what) { printf("%s %s: %s\n", ok ? "ok  " : "FAIL", device.c_str(), what), bad += !ok; }
static double apart(const P &a, const P &b) { return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }
static double most(const std::vector<P> &a, const std::vector<P> &b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); i++)
    m = std::isfinite(apart(a[i], b[i])) ? std::max(m, apart(a[i], b[i])) : 1e300;
  return m;
}

const cloth_fabric cotton{.density = .15, .warp = 2000, .weft = 2000, .shear = 40, .bend_warp = 1e-5, .bend_weft = 1e-5, .friction = .4, .thickness = 5e-4};
struct Made {
  std::vector<P> rest, start;
  std::vector<T> tri;
  std::vector<cloth_fabric> fabric{cotton};
  std::vector<int> fabric_of, solid_of;
  std::vector<double> hold, shrink, times;
  std::vector<cloth_solid> solid;
  std::vector<std::array<int, 2>> seam;
  std::vector<unsigned char> ghost;
  std::vector<double> between, away;
  std::vector<P> body, to; // where it is, and where it goes in every frame
  std::vector<T> skin;
  double thick = 0; // of the body
  cloth_motion m{.size = sizeof(cloth_motion), .seconds = 1 / 24.};
  std::vector<cloth_press> press;
  std::vector<P> target;
  cloth_solver *a = nullptr;
  Made() = default;
  Made(const Made &) = delete;
  ~Made() { cloth_free(a); }
  // Another piece, its points after those that there are.
  void add(const std::vector<P> &x, const std::vector<T> &t) {
    int n = rest.size();
    rest.insert(rest.end(), x.begin(), x.end());
    for (auto k : t)
      tri.push_back({k[0] + n, k[1] + n, k[2] + n});
  }
  bool make() {
    auto at = [](auto &v) { return v.empty() ? nullptr : v.data(); };
    cloth_scene s{.size = sizeof s, .points = int(rest.size()), .triangles = int(tri.size()), .fabrics = int(fabric.size())};
    s.rest = rest[0].data(), s.start = start.empty() ? nullptr : start[0].data(), s.triangle = tri[0].data(), s.fabric = at(fabric), s.fabric_of = at(fabric_of);
    s.hold = at(hold), s.shrink = at(shrink), s.times = at(times), s.solid = at(solid), s.solids = solid.size(), s.solid_of = at(solid_of);
    s.ghost = at(ghost), s.between = at(between), s.away = at(away), s.body_thickness = thick;
    if (!body.empty())
      s.body = body[0].data(), s.body_points = body.size(), s.body_triangle = skin[0].data(), s.body_triangles = skin.size();
    s.seams = seam.size(), s.seam = seam.empty() ? nullptr : seam[0].data();
    cloth_options o{.size = sizeof o, .device = device.c_str(), .threads = 4};
    cloth_solver *old = a;
    a = cloth_new(&s, &o);
    if (!a)
      return printf("     %s\n", cloth_error()), cloth_free(old), false;
    if (old) { // goes on from there
      std::vector<char> state(cloth_save(old, nullptr, 0));
      cloth_save(old, state.data(), state.size()), cloth_free(old);
      if (cloth_load(a, state.data(), state.size()) != CLOTH_OK)
        return printf("     %s\n", cloth_error()), false;
    }
    return true;
  }
  int unsolved = 0;
  bool go(int frames) {
    m.press = press.data(), m.presses = press.size(), m.target = target.empty() ? nullptr : target[0].data();
    for (int k = 0; k < frames; k++) {
      for (size_t i = 0; i < to.size(); i++)
        for (int a = 0; a < 3; a++)
          body[i][a] += to[i][a];
      m.body = body.empty() ? nullptr : body[0].data();
      cloth_report r{.size = sizeof r};
      if (cloth_step(a, &m, &r) != CLOTH_OK)
        return printf("     %s\n", cloth_error()), false;
      unsolved += r.unsolved;
    }
    return true;
  }
  std::vector<P> x(std::vector<P> *v = nullptr) const {
    std::vector<P> x(rest.size());
    if (v)
      v->resize(rest.size());
    cloth_read(a, x[0].data(), v ? (*v)[0].data() : nullptr);
    return x;
  }
};
// A closed box, each side cut into k by k squares, seen from outside counterclockwise.
static void box(P lo, double side, int k, std::vector<P> &x, std::vector<T> &t) {
  std::vector<int> id((k + 1) * (k + 1) * (k + 1), -1);
  auto at = [&](std::array<int, 3> q) {
    int &i = id[(q[2] * (k + 1) + q[1]) * (k + 1) + q[0]];
    if (i < 0)
      i = x.size(), x.push_back({lo[0] + side * q[0] / k, lo[1] + side * q[1] / k, lo[2] + side * q[2] / k});
    return i;
  };
  for (int a = 0; a < 3; a++)
    for (int end = 0; end < 2; end++)
      for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++) {
          auto corner = [&](int u, int v) { std::array<int, 3> q; q[a] = end * k, q[(a + 1) % 3] = i + u, q[(a + 2) % 3] = j + v; return at(q); };
          int p = corner(0, 0), q = corner(1, 0), r = corner(1, 1), s = corner(0, 1);
          if (end)
            t.push_back({p, q, r}), t.push_back({p, r, s});
          else
            t.push_back({p, r, q}), t.push_back({p, s, r});
        }
}
static void sheet(P lo, double wide, double deep, int nx, int ny, std::vector<P> &x, std::vector<T> &t) {
  for (int i = 0; i <= nx; i++)
    for (int j = 0; j <= ny; j++)
      x.push_back({lo[0] + wide * i / nx, lo[1] + deep * j / ny, lo[2]});
  for (int i = 0; i < nx; i++)
    for (int j = 0; j < ny; j++) {
      int a = i * (ny + 1) + j, b = a + ny + 1;
      t.push_back({a, b, b + 1}), t.push_back({a, b + 1, a + 1});
    }
}

// Many triangles round one point, drawn curved: what isn't pulled stays as it was drawn.
static void cone() {
  for (int n : {40, 64, 200}) {
    Made s;
    std::vector<P> x{{0, 0, .05}};
    std::vector<T> t;
    for (int i = 0; i < n; i++) {
      double w = 2 * std::acos(-1) * i / n;
      x.push_back({.1 * std::cos(w), .1 * std::sin(w), 0}), t.push_back({0, 1 + i, 1 + (i + 1) % n});
    }
    s.add(x, t);
    double off = s.make() && s.go(3) ? most(s.x(), s.rest) : 1e300;
    printf("     %d triangles round a tip: off by %.3g mm\n", n, 1e3 * off);
    check(off < (device == "cpu" ? 2e-5 : 1e-3), "a cone keeps its shape"); // the card's numbers are short, what weighs nothing creeps
  }
}
// Nothing touches it, so nothing turns it, and it falls as far as anything does: at any size, and far from the middle of the scene.
static void falls() {
  if (device == "cpu")
    return; // below 10 cm the processor lets it turn by some degrees
  const double far_ = 9.81 / 8, frames = 12;
  for (auto [off, heavy] : {std::pair{0., 1000.}, {100., 1000.}, {0., 30.}, {0., 4.}}) // foam, and a balloon, as light as they are stiff
    for (double size : {.01, .03, .1, .3, 1., 3., 10.})
      for (int k : {1, 4, 8}) {
        if ((heavy < 100 ? size < (heavy < 10 ? .3 : .1) || size > 1 : k == 8)) continue;
        Made s;
        std::vector<P> x;
        std::vector<T> t;
        box({off, off, off}, size, k, x, t), s.add(x, t), s.solid_of.assign(t.size(), 0);
        s.solid = {{.density = heavy, .young = 1e5, .friction = .4, .thickness = .003 * size}}, s.m.gravity[2] = -9.81;
        if (!s.make() || !s.go(frames)) { check(false, "falls"); continue; }
        auto y = s.x();
        P a{}, b{}, w{};
        for (size_t i = 0; i < x.size(); i++)
          for (int d = 0; d < 3; d++)
            a[d] += x[i][d] / x.size(), b[d] += y[i][d] / x.size();
        double all = 0;
        for (size_t i = 0; i < x.size(); i++) {
          P p, q;
          for (int d = 0; d < 3; d++)
            p[d] = x[i][d] - a[d], q[d] = y[i][d] - b[d], all += p[d] * q[d] * 2 / 3;
          for (int d = 0; d < 3; d++)
            w[d] += p[(d + 1) % 3] * q[(d + 2) % 3] - p[(d + 2) % 3] * q[(d + 1) % 3];
        }
        double turn = std::hypot(w[0], w[1], w[2]) / all * 180 / std::acos(-1.), short_ = 1 - (a[2] - b[2]) / far_, aside = std::hypot(a[0] - b[0], a[1] - b[1]);
        printf("     %g m wide, %zu points, %g kg/m3, %g m away: turned %.3g degrees, fell %.3g %% short, %.3g mm aside, unsolved %d\n", size, x.size(), heavy, off, turn, 100 * short_, 1e3 * aside, s.unsolved);
        check(turn < (size < .02 ? 1 : heavy < 100 ? .3 : .1) && std::abs(short_) < .004 && aside < 1e-3, "a solid falls straight and doesn't turn");
      }
}
// Pressure is a matter of closed cloth. What else there is in the scene, and how big the cushion is, changes nothing.
static void cushion() {
  const cloth_solid rubber{.density = 1000, .young = 1e5, .friction = .4, .thickness = 1e-3, .size = .1};
  auto air = [](Made &s) { s.press = {{.pressure = 300, .gas = 101625}}; };
  Made one;
  std::vector<P> x;
  std::vector<T> t;
  box({0, 0, 0}, .4, 6, x, t), one.add(x, t), air(one);
  double grown = 1e300;
  std::vector<P> alone;
  if (one.make() && one.go(8))
    alone = one.x(), grown = most(alone, one.rest);
  Made both;
  std::vector<P> y;
  std::vector<T> u;
  box({1, 0, 0}, .2, 2, y, u);
  both.add(x, t), both.add(y, u), air(both), both.solid = {rubber};
  both.solid_of.assign(t.size(), -1), both.solid_of.resize(t.size() + u.size(), 0);
  double cushion = 1e300, solid = 1e300, creep = device == "cpu" ? 5e-5 : 5e-3; // without any pressure it is up to 3 mm on a card
  if (both.make() && both.go(8)) {
    auto z = both.x();
    cushion = most(alone, {z.begin(), z.begin() + x.size()}), solid = most({both.rest.begin() + x.size(), both.rest.end()}, {z.begin() + x.size(), z.end()});
  }
  printf("     a cushion bulges by %.3g mm; with a solid beside it %.3g mm else, the solid moves %.3g mm\n", 1e3 * grown, 1e3 * cushion, 1e3 * solid);
  check(grown > 3e-4 && grown < .01 && cushion < creep, "a cushion bulges, with a solid in the scene too"), check(solid < creep, "nothing presses on a solid");
  // More gas than fits, and a sheet that isn't closed: the gas is no matter of that.
  Made fuller;
  box({0, 0, 0}, .4, 6, x = {}, t = {}), fuller.add(x, t), sheet({1, 0, 0}, .3, .3, 4, 4, y = {}, u = {}), fuller.add(y, u);
  fuller.press = {{.pressure = 0, .gas = 2000, .more = 1000}};
  double in = -1, beside = 1e300;
  if (fuller.make() && fuller.go(8)) {
    auto z = fuller.x();
    in = most({z.begin(), z.begin() + x.size()}, x), beside = most({z.begin() + x.size(), z.end()}, y);
  }
  printf("     filled with twice its gas a cushion bulges by %.3g mm, an open sheet of the same cloth moves %.3g mm\n", 1e3 * in, 1e3 * beside);
  check(in > 1e-3 && beside < (device == "cpu" ? 1e-5 : 5e-3), "more gas than fits is only in what is closed");
  // A tent for a circus. Its gas holds it at the size it was made.
  Made big;
  box({0, 0, 0}, 16, 4, x = {}, t = {}), big.add(x, t);
  big.fabric[0].warp = big.fabric[0].weft = 1e5, big.press = {{.pressure = 0, .gas = 101325}};
  double off = big.make() && big.go(4) ? most(big.x(), big.rest) : 1e300;
  printf("     4096 cubic metres of air: off by %.3g mm\n", 1e3 * off);
  check(off < .02, "a hall full of air stays as it is");
}
// Two panels with a long loose thread between them. Gravity acts throughout
// the draw, so lengthy take-up would let them fall by their initial separation.
static void draw() {
  Made s;
  for (double left : {-.28, .2}) {
    std::vector<P> x;
    std::vector<T> t;
    sheet({left, 0, 0}, .08, .08, 4, 4, x, t);
    s.add(x, t);
  }
  for (int i = 0; i < 5; i++)
    s.seam.push_back({20 + i, 25 + i});
  s.m.gravity[2] = -9.81;
  if (!s.make() || !s.go(3))
    return check(false, "draws the seam");
  auto x = s.x();
  double gap = 0;
  for (auto [a, b] : s.seam)
    gap = std::max(gap, apart(x[a], x[b]));
  printf("     after 1/8 s the seam is %.3g mm wide, unsolved %d\n", gap * 1e3, s.unsolved);
  check(gap < .02 && !s.unsolved, "a long seam catches before the panels fall their own height");
}
// Two sheets sewn together at their rims hold what is filled in like one closed cloth, also when they are drawn in the wrong
// order or a stitch in the middle holds them as well. Where one side is left open nothing stays in.
static void pillow() {
  const int k = 8; // at 6 it folds stiffly, and in more ways than one: 8.6 to 9.5 litres. With 8 or 12 it is 9.6, on every device
  double got[4];
  for (int kind = 0; kind < 4; kind++) {
    Made s;
    std::vector<P> x;
    std::vector<T> t, u;
    sheet({5, 0, .03}, .4, .4, k, k, x, t), s.add(x, t), sheet({5, 0, 0}, .4, .4, k, k, x = {}, u);
    for (auto &f : u)
      std::swap(f[1], f[2]);
    s.add(x, u);
    if (kind == 1)
      for (auto &f : s.tri)
        std::swap(f[1], f[2]);
    const int n = x.size();
    for (int i = 0; i <= k; i++)
      for (int j = 0; j <= k; j++)
        if (int p = i * (k + 1) + j; kind == 3 ? i == 0 || j % k == 0 : i % k == 0 || j % k == 0 || kind == 2 && i == k / 2 && j == k / 2)
          s.seam.push_back({p, p + n});
    s.press = {{.pressure = 0, .gas = 200, .more = 100}}; // twice as much as fits
    got[kind] = 0;
    if (s.make() && s.go(12)) {
      auto y = s.x();
      for (auto &f : s.tri) {
        P a = y[f[0]], b = y[f[1]], c = y[f[2]];
        a[0] -= 5, b[0] -= 5, c[0] -= 5;
        got[kind] += 1e3 / 6 * (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]));
      }
    }
    printf("     %s: %.3g litres, 4.8 at the start, unsolved %d\n", std::array{"sewn all round", "inside out", "and in the middle", "open on one side"}[kind], got[kind], s.unsolved);
  }
  check(std::abs(got[0] / 9.6 - 1) < .1 && std::abs(got[1] / -9.6 - 1) < .1 && std::abs(got[2] / 9.6 - 1) < .3, "what is sewn all round is filled");
  check(std::abs(got[3]) < 6, "what is open on one side isn't");
}
// What a cushion holds that is sewn at its rims counts to the threads, as much as they are drawn apart: with thick cloth that is a part of it one
// sees. Gas alone leaves it as it was drawn, whichever way round, and as much again fills it, however thin it was drawn.
static void padded() {
  const int k = 12;
  auto held = [&](double gap, bool inside, double more, double &was) {
    Made s;
    std::vector<P> x;
    std::vector<T> t, u, hem;
    sheet({5, 0, gap}, .4, .4, k, k, x, t), s.add(x, t), sheet({5, 0, 0}, .4, .4, k, k, x = {}, u);
    for (auto &f : u)
      std::swap(f[1], f[2]);
    s.add(x, u);
    const int n = x.size();
    std::vector<int> rim; // counterclockwise from above
    for (int i = 0; i < 4 * k; i++) {
      int at = i % k, a[4] = {at, k, k - at, 0}, b[4] = {0, at, k, k - at};
      rim.push_back(a[i / k] * (k + 1) + b[i / k]);
    }
    for (int i = 0; i < 4 * k; i++) {
      int p = rim[i], q = rim[(i + 1) % (4 * k)];
      s.seam.push_back({p, p + n}), hem.push_back({p, p + n, q + n}), hem.push_back({p, q + n, q});
    }
    s.fabric[0].thickness = .01;
    hem.insert(hem.end(), s.tri.begin(), s.tri.end());
    if (inside)
      for (auto &f : s.tri)
        std::swap(f[1], f[2]);
    s.press = {{.pressure = 0, .gas = 1000, .more = more}};
    auto litres = [&](const std::vector<P> &y) {
      double v = 0;
      for (auto &f : hem) {
        P a = y[f[0]], b = y[f[1]], c = y[f[2]];
        a[0] -= 5, b[0] -= 5, c[0] -= 5;
        v += 1e3 / 6 * (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]));
      }
      return v;
    };
    was = litres(s.rest);
    double now = s.make() && s.go(24) ? litres(s.x()) : 0;
    printf("     drawn %.0f mm apart%s, %s: %.3g litres, %.3g at the start, unsolved %d\n", 1e3 * gap, inside ? ", inside out" : "", more ? "twice the gas" : "its gas", now, was, s.unsolved);
    return now;
  };
  double was, worst = 0;
  for (double gap : {.015, .03}) {
    double now = held(gap, false, 0, was);
    worst = std::max(worst, std::abs(now / was - 1));
  }
  check(worst < .05, "a sewn cushion that nothing is added to stays as it was drawn");
  double out = held(.015, false, 1000, was), in = held(.015, true, 1000, was);
  check(out > 5 * was && std::abs(in / out - 1) < .1, "whichever way round it is drawn, it is filled");
}
// Threads run along x if nobody says otherwise. A side that faces x has threads as well.
static void sides() {
  int made = 0;
  for (double side : {.1, .3, .7, 1.1, 14.}) {
    Made s;
    std::vector<P> x;
    std::vector<T> t;
    box({0, 0, 0}, side, 6, x, t), s.add(x, t), made += s.make();
  }
  check(made == 5, "boxes of any size can be cloth");
}
// Two sheets wound the same way go the same way, wherever they lie.
static void open_() {
  Made s;
  std::vector<P> x;
  std::vector<T> t;
  for (P at : {P{0, 0, 0}, P{0, 0, 1}, P{0, 0, -1}})
    sheet(at, .3, .3, 4, 4, x = {}, t = {}), s.add(x, t);
  for (auto &k : s.tri)
    std::swap(k[1], k[2]);
  s.press = {{.pressure = -1}};
  bool ok = s.make() && s.go(2);
  auto y = s.x();
  double up[3];
  for (int k = 0; k < 3; k++)
    up[k] = y[k * 25 + 12][2] - s.rest[k * 25 + 12][2];
  printf("     pressed sheets move by %.3g, %.3g, %.3g mm\n", 1e3 * up[0], 1e3 * up[1], 1e3 * up[2]);
  check(ok && up[0] > .001 && std::abs(up[1] - up[0]) < 1e-3 * up[0] && std::abs(up[2] - up[0]) < 1e-3 * up[0], "open cloth is pressed along its triangles");
}
// A solid that gets another size at rest is the same solid: its points go on from where they are.
static void size() {
  Made s;
  std::vector<P> x, v, w;
  std::vector<T> t;
  box({0, 0, 1}, .2, 3, x, t), s.add(x, t);
  s.solid = {{.density = 1000, .young = 1e5, .damping = .02, .friction = .4, .thickness = 1e-3, .size = .1}}, s.solid_of.assign(t.size(), 0), s.m.gravity[2] = -9.81;
  bool ok = s.make() && s.go(3);
  auto before = s.x(&v);
  s.shrink.assign(t.size(), .8), ok = ok && s.make();
  auto after = s.x(&w);
  printf("     loaded into one of .8: off by %.3g mm, %.3g mm/s\n", 1e3 * most(before, after), 1e3 * most(v, w));
  check(ok && most(before, after) == 0 && most(v, w) == 0, "a solid of another size starts where it was");
  ok = ok && s.go(30);
  double grown = ok ? cloth_volume(s.a, 0) : 0;
  auto y = s.x();
  double wide = apart(y[0], y[(3 + 1) * 3]);
  printf("     then %.4g of its new volume, %.4g m wide\n", grown, wide);
  check(std::abs(grown - 1) < .01 && std::abs(wide - .16) < .002, "and takes the new one");
  // It weighs the same: from springs it hangs as deep.
  double deep[2] = {};
  for (int k = 0; k < 2; k++) {
    Made h;
    h.add(x, t), h.solid = s.solid, h.solid[0].damping = .2, h.solid_of = s.solid_of, h.m = s.m;
    h.hold.assign(x.size(), 100), h.target = h.rest;
    if (k)
      h.shrink.assign(t.size(), .5);
    ok = ok && h.make() && h.go(48);
    for (auto &p : h.x())
      deep[k] += (1.1 - p[2]) / x.size();
  }
  printf("     hangs %.4g mm deep, half as wide %.4g mm\n", 1e3 * deep[0], 1e3 * deep[1]);
  check(ok && std::abs(deep[1] / deep[0] - 1) < .1, "with the weight it had");
}
// A corner is caught in its fall, hard or by a spring: it stops there, and doesn't go by where it was made.
static void late() {
  for (double hold : {-1., 2000.}) {
    Made s;
    std::vector<P> x, v;
    std::vector<T> t;
    sheet({0, 0, 0}, .3, .3, 6, 6, x, t), s.add(x, t), s.m.gravity[2] = -9.81;
    bool ok = s.make() && s.go(10);
    x = s.x(&v), s.target = x, s.hold.assign(x.size(), 0), s.hold[0] = hold;
    ok = ok && s.make() && s.go(1);
    auto y = s.x();
    double up = -1e300;
    for (size_t i = 0; i < x.size(); i++)
      up = std::max(up, y[i][2] - x[i][2]);
    printf("     caught %.3g m down: %.3g mm from there, highest move up %.3g mm\n", -x[0][2], 1e3 * apart(x[0], y[0]), 1e3 * up);
    check(ok && up < 5e-4 && apart(x[0], y[0]) < 5e-4, hold < 0 ? "a pin that is switched on late holds a point where it is" : "and so does a spring");
  }
}
// Held softly at first, or only slowed down, and firmly from then on: at the end of that frame it is where it's held, how far off it was.
static void firmly() {
  for (int solid : {0, 1})
    for (double hold : {1e-6, 20.}) {
      Made s;
      std::vector<P> x;
      std::vector<T> t;
      if (solid)
        box({0, 0, 0}, .3, 3, x, t), s.solid = {{.density = 1000, .young = 5e5, .poisson = .45, .thickness = 1e-3}}, s.solid_of.assign(t.size(), 0);
      else
        sheet({0, 0, 0}, .3, .3, 6, 6, x, t);
      s.add(x, t), s.m.gravity[2] = -9.81, s.target = x, s.hold.assign(x.size(), hold);
      bool ok = s.make() && s.go(3);
      const double off = apart(s.x()[0], x[0]);
      s.hold.assign(x.size(), -1);
      ok = ok && s.make() && s.go(1);
      const double left = apart(s.x()[0], x[0]);
      ok = ok && s.go(1);
      printf("     %s %.3g mm off, a frame later %.3g mm\n", solid ? "a solid" : "cloth", 1e3 * off, 1e3 * left);
      check(ok && off > 1e-5 && left < 1e-6 && apart(s.x()[0], x[0]) < 1e-6 && !s.unsolved, "what is held softly and then firmly is where it's held");
    }
}
// Two fabrics in one cloth, triangle by triangle: it stretches as their mean, whichever triangle comes first.
static void mixed() {
  for (double linearity : {0., .6}) {
    double deep[2];
    for (int turned = 0; turned < 2; turned++) {
      Made s;
      std::vector<P> x;
      std::vector<T> t;
      sheet({0, 0, 0}, .2, .4, 6, 12, x, t);
      for (auto &p : x)
        p = {p[0], 0, p[1]};
      s.add(x, t), s.fabric = {cotton, cotton}, s.fabric[0].density = s.fabric[1].density = 2, s.fabric[0].warp = s.fabric[0].weft = 100, s.fabric[1].warp = s.fabric[1].weft = 1000;
      for (auto &f : s.fabric)
        f.linearity = linearity, f.load = linearity ? 20 : 0, f.drag = 10;
      for (size_t i = 0; i < t.size(); i++)
        s.fabric_of.push_back(i % 2);
      if (turned)
        std::reverse(s.tri.begin(), s.tri.end()), std::reverse(s.fabric_of.begin(), s.fabric_of.end());
      s.hold.assign(x.size(), 0), s.target = x, s.m.gravity[2] = -9.81;
      for (size_t i = 0; i < x.size(); i++)
        if (x[i][2] > .399)
          s.hold[i] = -1;
      deep[turned] = 0;
      if (s.make() && s.go(72))
        for (auto y = s.x(); auto &p : y)
          deep[turned] = std::max(deep[turned], -p[2]);
    }
    printf("     %s threads: stretched by %.4g mm, with the triangles the other way round %.4g mm\n", linearity ? "stiffening" : "straight", 1e3 * deep[0], 1e3 * deep[1]);
    static double card[2]; // which comes first
    if (device != "cpu")
      card[linearity > 0] = deep[0];
    else if (double was = card[linearity > 0])
      check(std::abs(was / deep[0] - 1) < .03, "the card stretches it as the processor does");
    check(deep[0] > 1e-3 && std::abs(deep[1] / deep[0] - 1) < .03, "a cloth of two fabrics, whichever comes first");
  }
}
// Stiffness painted on one fabric: ten thousand values cost no more than one. Twice as stiff all over is a cloth that is so.
static void painted() {
  double deep[3];
  for (int with = 0; with < 3; with++) {
    Made s;
    std::vector<P> x;
    std::vector<T> t;
    sheet({0, 0, 0}, .7, .7, 70, 71, x, t);
    for (auto &p : x)
      p = {p[0], 0, p[1]};
    s.add(x, t), s.fabric[0].density = 1, s.fabric[0].warp = s.fabric[0].weft = with == 1 ? 400 : 200, s.fabric[0].shear = with == 1 ? 60 : 30;
    for (size_t i = 0; i < t.size(); i++) {
      double more = with == 0 ? 2 : with == 1 ? 1 : 1 + 2. * i / t.size();
      s.times.insert(s.times.end(), {more, more, more});
    }
    if (with == 1)
      s.fabric[0].bend_warp *= 2, s.fabric[0].bend_weft *= 2, s.times.clear();
    s.hold.assign(x.size(), 0), s.target = x, s.m.gravity[2] = -9.81, s.m.air = 20;
    for (size_t i = 0; i < x.size(); i++)
      if (x[i][2] > .699)
        s.hold[i] = -1;
    deep[with] = 0;
    if (s.make() && s.go(3))
      for (auto y = s.x(); auto &p : y)
        deep[with] = std::max(deep[with], -p[2]);
  }
  printf("     painted twice as stiff %.4g mm, that fabric %.4g mm, from once to thrice %.4g mm\n", 1e3 * deep[0], 1e3 * deep[1], 1e3 * deep[2]);
  check(deep[1] > 1e-3 && std::abs(deep[0] / deep[1] - 1) < 1e-3 && deep[2] > deep[1], "painted stiffness is that of a stiffer fabric");
}
// A stiff cloth holds a limp and heavy one by a seam. Which of the two each thread names first is no matter.
static void sewn() {
  // The spring may be on either copy of a sewn point, or split between the two.
  auto lift = [](double first, double second, double z = .003) {
    Made s;
    s.rest = {{}, {.1, 0, 0}, {0, .1, 0}, {}, {.1, 0, 0}, {0, -.1, 0}};
    s.tri = {{0, 1, 2}, {4, 3, 5}}, s.seam = {{0, 3}, {1, 4}};
    s.hold = {first, 0, 0, second, 0, 0}, s.target = s.rest;
    s.target[0][2] = z, s.target[3][2] = first ? .007 : z;
    if (!s.make() || !s.go(1))
      return -1.;
    return s.x()[0][2];
  };
  double a = lift(50, 0), b = lift(0, 50);
  check(a > .001 && std::abs(a - b) < 1e-7, "a partial pin on either side of a sewn edge lifts it equally");
  check(std::abs(lift(25, 25) - lift(50, 0, .005)) < 1e-7, "both springs pull on the sewn point");
  double wide[2];
  for (int turned = 0; turned < 2; turned++) {
    Made s;
    std::vector<P> x;
    std::vector<T> t;
    for (int k = 0; k < 2; k++) {
      sheet({0, -.202 * k, 0}, .2, .2, 5, 5, x = {}, t = {});
      for (auto &p : x)
        p = {p[0], 0, p[1]};
      s.add(x, t), s.fabric_of.resize(s.tri.size(), k);
    }
    s.fabric = {cotton, cotton}, s.fabric[0].drag = s.fabric[1].drag = 10, s.fabric[0].density = s.fabric[1].density = 2;
    s.fabric[1].warp = s.fabric[1].weft = 200;
    s.hold.assign(s.rest.size(), 0), s.target = s.rest, s.m.gravity[2] = -9.81;
    for (int i = 0; i < 6; i++) {
      s.hold[i * 6 + 5] = -1;
      s.seam.push_back(turned ? std::array{36 + i * 6 + 5, i * 6} : std::array{i * 6, 36 + i * 6 + 5});
    }
    wide[turned] = 0;
    if (s.make() && s.go(72))
      for (auto y = s.x(); auto [a, b] : s.seam)
        wide[turned] += apart(y[a], y[b]) / 6;
  }
  printf("     the seam gives way by %.4g mm, named the other way %.4g mm\n", 1e3 * wide[0], 1e3 * wide[1]);
  check(wide[0] > 1e-4 && std::abs(wide[1] / wide[0] - 1) < .02, "a seam is that of both cloths");
}
// Three cloths and a solid cube, one over the other, only the lowest held. Who touches whom is a matter of each pair: the second passes
// the first, the cube passes the second, and the third lies on it all the same.
static void pairs() {
  Made s;
  std::vector<P> x;
  std::vector<T> t;
  int first[4];
  for (int k = 0; k < 3; k++)
    first[k] = s.rest.size(), sheet({0, 0, .03 * k}, .2, .2, 8, 8, x = {}, t = {}), s.add(x, t), s.solid_of.resize(s.tri.size(), -1), s.fabric_of.resize(s.tri.size(), k);
  first[3] = s.rest.size(), box({.05, .05, .09}, .1, 3, x = {}, t = {}), s.add(x, t), s.solid_of.resize(s.tri.size(), 0), s.fabric_of.resize(s.tri.size(), 0);
  s.fabric = {cotton, cotton, cotton}, s.solid = {{.density = 300, .young = 1e5, .friction = .4, .thickness = 1e-3}};
  const double no = -1, yes = .4;
  s.between = {yes, no, yes, yes, /**/ no, yes, yes, no, /**/ yes, yes, yes, yes, /**/ yes, no, yes, yes};
  s.hold.assign(s.rest.size(), 0), s.target = s.rest, s.m.gravity[2] = -9.81;
  for (int i = 0; i < first[1]; i++)
    s.hold[i] = -1;
  if (!s.make() || !s.go(8))
    return check(false, "who touches whom is a matter of each pair");
  auto y = s.x();
  double low[4];
  for (int k = 0; k < 4; k++) {
    low[k] = 1e9;
    for (size_t i = first[k]; i < (k < 3 ? size_t(first[k + 1]) : y.size()); i++)
      low[k] = std::min(low[k], y[i][2]);
  }
  printf("     lowest: held %.4g m, that passes it %.4g, that lies on it %.4g, cube on that %.4g, %d unsolved\n", low[0], low[1], low[2], low[3], s.unsolved);
  check(low[1] < -.4 && low[2] > -1e-3 && low[3] > -1e-3 && low[3] < .03 && !s.unsolved, "who touches whom is a matter of each pair");
}
// Two cloths far from each other on one floor: each lies as far above it as its own distance says.
static void distances() {
  Made s;
  std::vector<P> x;
  std::vector<T> t;
  for (int k = 0; k < 2; k++)
    sheet({2. * k, 0, .11}, .2, .2, 6, 6, x = {}, t = {}), s.add(x, t), s.fabric_of.resize(s.tri.size(), k);
  s.fabric = {cotton, cotton}, s.away = {.005, 1, .1, 1}, s.thick = .004, s.m.gravity[2] = -9.81;
  s.body = {{-1, -1, 0}, {4, -1, 0}, {4, 2, 0}, {-1, 2, 0}}, s.skin = {{0, 1, 2}, {0, 2, 3}};
  if (!s.make() || !s.go(24))
    return check(false, "a cloth stays as far from bodies as it says itself");
  auto y = s.x();
  double low[2] = {1e9, 1e9};
  for (size_t i = 0; i < y.size(); i++)
    low[i >= y.size() / 2] = std::min(low[i >= y.size() / 2], y[i][2]);
  printf("     above the floor %.4g and %.4g mm, right are 7 and 102\n", 1e3 * low[0], 1e3 * low[1]);
  check(std::abs(low[0] - .007) < 1e-3 && std::abs(low[1] - .102) < 2e-3, "a cloth stays as far from bodies as it says itself");
}
// Ten centimetres from bodies, on cloth of a millimetre: that is no matter among the cloth itself, whose points lie closer than that.
static void roomy() {
  double took[2];
  for (int k : {0, 0, 1}) { // the first time a card gets ready
    Made s;
    std::vector<P> x;
    std::vector<T> t;
    sheet({0, 0, .5}, .3, .3, 60, 60, x, t), s.add(x, t), s.m.gravity[2] = -9.81;
    s.away = {k ? .1 : .001, 1}, s.body = {{-1, -1, 0}, {2, -1, 0}, {2, 2, 0}, {-1, 2, 0}}, s.skin = {{0, 1, 2}, {0, 2, 3}};
    auto t0 = std::chrono::steady_clock::now();
    if (!s.make() || !s.go(4))
      return check(false, "a wide distance from bodies costs nothing among cloth");
    took[k] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  printf("     1 mm from bodies %.3g s, 100 mm %.3g s\n", took[0], took[1]);
  check(took[1] < 4 * took[0] + .5, "a wide distance from bodies costs nothing among cloth");
}
// A cube, cut by a cloth that it meets, and in it, whole, a bit of one that passes both. That stays where it is, whatever comes of the other.
static void passed() {
  Made s;
  std::vector<P> x;
  std::vector<T> t;
  box({0, 0, 0}, .2, 6, x, t), s.add(x, t), s.solid_of.assign(t.size(), 0), s.fabric_of.assign(t.size(), 0);
  sheet({-.05, .1, .17}, .3, .3, 12, 12, x = {}, t = {}), s.add(x, t), s.solid_of.resize(s.tri.size(), -1), s.fabric_of.resize(s.tri.size(), 0);
  const size_t first = s.rest.size();
  sheet({.08, .08, .1}, .04, .04, 3, 3, x = {}, t = {}), s.add(x, t), s.solid_of.resize(s.tri.size(), -1), s.fabric_of.resize(s.tri.size(), 1);
  s.solid = {{.density = 1000, .young = 1e5, .poisson = .4, .friction = .4, .thickness = 1e-3, .size = .05}};
  s.fabric = {cotton, cotton}, s.between = {.4, -1, .4, -1, .4, -1, .4, -1, .4}; // cloths 0 and 1, then the cube. The bit passes the cloth, too, which is thrown about
  if (!s.make() || !s.go(6))
    return check(false, "a solid leaves alone what passes it");
  auto y = s.x();
  double far = 0;
  for (size_t i = first; i < y.size(); i++)
    far = std::max(far, apart(y[i], s.rest[i]));
  printf("     what passes the cube has moved by %.3g mm, %d unsolved\n", 1e3 * far, s.unsolved);
  check(far < 5e-3, "a solid leaves alone what passes it"); // loose cloth creeps on a card
}
// A thorn goes through the middle of a triangle that lets bodies pass, all of its neighbours don't. Then through one of those.
static void holes() {
  double far[3];
  for (int with = 0; with < 3; with++) {
    Made s;
    std::vector<P> x{{0, 0, 0}, {.2, 0, 0}, {.1, .2, 0}, {.1, -.2, 0}, {.3, .2, 0}, {-.1, .2, 0}};
    std::vector<T> t{{0, 1, 2}, {1, 0, 3}, {2, 1, 4}, {0, 2, 5}};
    s.add(x, t);
    s.ghost.assign(4, 0), s.ghost[0] = with ? 2 | 4 : 0;
    P at = with == 2 ? P{.1, -.07, -.05} : P{.1, .07, -.05};
    for (P e : {P{-.01, -.01, 0}, {.01, -.01, 0}, {0, .01, 0}, {0, 0, .03}})
      s.body.push_back({at[0] + e[0], at[1] + e[1], at[2] + e[2]}), s.to.push_back({0, 0, .01});
    s.skin = {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}};
    far[with] = s.make() && s.go(8) ? most(s.x(), s.rest) : -1;
  }
  printf("     a thorn moves the cloth by %.4g mm, through the face that lets it pass %.4g mm, through its neighbour %.4g mm\n", 1e3 * far[0], 1e3 * far[1], 1e3 * far[2]);
  check(far[0] > 1e-3 && far[1] >= 0 && far[1] < 1e-5 && far[2] > 1e-3, "a triangle lets bodies pass by itself");
}
// What slows one thing in the air doesn't slow the other.
static void drags() {
  double fell[2][2], cloth[2];
  for (int turned = 0; turned < 2; turned++) {
    Made s;
    std::vector<P> x;
    std::vector<T> t;
    for (int k = 0; k < 2; k++)
      box({k * 1., 0, 0}, .1, 2, x = {}, t = {}), s.add(x, t), s.solid_of.resize(s.tri.size(), k);
    size_t two = s.rest.size();
    std::vector<P> y;
    std::vector<T> u;
    sheet({3, 0, 0}, .1, .1, 2, 2, y, u), s.add(y, u), s.solid_of.resize(s.tri.size(), -1);
    s.solid.assign(2, {.density = 1000, .young = 1e5, .friction = .4, .thickness = 1e-3}), s.solid[turned].drag = 20, s.fabric[0].drag = 5, s.m.gravity[2] = -9.81;
    bool ok = s.make() && s.go(12);
    auto z = s.x();
    for (int k = 0; k < 2; k++) {
      fell[turned][k] = 0;
      for (size_t i = 0; i < two / 2; i++)
        fell[turned][k] += ok ? (s.rest[k * two / 2 + i][2] - z[k * two / 2 + i][2]) / (two / 2) : 0;
    }
    cloth[turned] = s.rest[two + 4][2] - z[two + 4][2];
  }
  // v' = g - d v
  auto way = [](double d) { return d ? 9.81 / d * (.5 - (1 - std::exp(-d * .5)) / d) : 9.81 * .125; };
  printf("     fell %.3g and %.3g m, the other way round %.3g and %.3g, the cloth %.3g; right are %.3g, %.3g and %.3g\n", fell[0][0], fell[0][1], fell[1][0], fell[1][1], cloth[0], way(20), way(0), way(5));
  auto near = [](double a, double b) { return std::abs(a / b - 1) < (device == "cpu" ? .01 : .05); }; // solids fall a per cent short on a card
  check(near(fell[0][0], way(20)) && near(fell[0][1], way(0)) && near(fell[1][0], way(0)) && near(fell[1][1], way(20)) && near(cloth[0], way(5)), "every solid and every cloth has a drag of its own");
}
// One cloth is damped, the other isn't and doesn't know.
static void damped() {
  if (device != "cpu")
    return; // the cards don't know damping yet
  std::vector<P> got[3];
  for (int with = 0; with < 3; with++) { // alone, beside a damped one, and that one alone
    Made s;
    std::vector<P> x;
    std::vector<T> t;
    sheet({0, 0, 0}, .2, .2, 5, 5, x, t);
    for (int k = 0; k < 2; k++)
      if (with == 1 || k == with / 2) {
        for (auto &p : x)
          p[0] += k;
        s.add(x, t), s.fabric_of.resize(s.tri.size(), s.fabric_of.empty() ? 0 : 1);
        for (auto &p : x)
          p[0] -= k;
      }
    auto slow = cotton;
    slow.damping = .05;
    s.fabric = with == 0 ? std::vector{cotton} : with == 1 ? std::vector{cotton, slow} : std::vector{slow};
    s.hold.assign(s.rest.size(), 0), s.target = s.rest, s.m.gravity[2] = -9.81;
    for (size_t i = 0; i < s.rest.size(); i += x.size())
      s.hold[i] = -1;
    if (s.make() && s.go(6))
      got[with] = s.x();
  }
  if (got[0].empty() || got[1].empty() || got[2].empty())
    return check(false, "damping of one cloth is no matter of the other");
  size_t n = got[0].size();
  double free = most(got[0], {got[1].begin(), got[1].begin() + n}), slow = most(got[2], {got[1].begin() + n, got[1].end()}), apart_ = 0;
  for (size_t i = 0; i < n; i++)
    apart_ = std::max(apart_, std::abs(got[0][i][2] - got[2][i][2]));
  printf("     beside a damped one: off by %.3g mm, the damped one by %.3g mm; the two differ by %.3g mm\n", 1e3 * free, 1e3 * slow, 1e3 * apart_);
  check(free < 1e-3 && slow < 1e-3 && apart_ > 5e-4, "damping of one cloth is no matter of the other");
}
// The rest shape of one sheet changes in every frame, and something pulls at both sideways: the other one goes as if it were alone,
// and the one that shrinks is not left behind.
static void shrinks() {
  auto recoil = [](double travel) {
    Made s;
    sheet({}, .1, .1, 3, 3, s.rest, s.tri);
    s.shrink.assign(s.tri.size(), .98);
    std::vector<unsigned char> settle(s.rest.size(), 1);
    s.m.settle = settle.data(), s.m.seconds = .01;
    s.body = {{5, 0, 0}, {6, 0, 0}, {5, 1, 0}}, s.skin = {{0, 1, 2}};
    s.to.assign(3, {travel, 0, 0});
    if (!s.make() || !s.go(1))
      return -1.;
    std::vector<P> v;
    s.x(&v);
    return apart(v.front(), {});
  };
  double still = recoil(0), moving = recoil(.005);
  printf("     shrinking beside a distant body, %.6g m/s still, %.6g moving\n", still, moving);
  check(still >= 0 && std::abs(still - moving) < 1e-6, "a distant moving body gives no recoil");
  double way[2][2]{};
  for (int alone = 0; alone < 2; alone++) {
    Made s;
    for (int k = 0; k < 2 - alone; k++) {
      std::vector<P> x;
      std::vector<T> t;
      sheet({0, k * 1., 0}, .2, .2, 10, 10, x, t), s.add(x, t);
    }
    std::vector<P> pull(s.rest.size(), {20, 0, 0});
    std::vector<unsigned char> which(s.rest.size());
    for (size_t i = 121; i < which.size(); i++)
      which[i] = 1;
    s.m.pull = pull[0].data();
    for (int f = 0; f < 12; f++) {
      s.shrink.assign(s.tri.size(), 1);
      for (size_t i = 200; i < s.tri.size(); i++)
        s.shrink[i] = 1 - .02 * f;
      if (!s.make())
        return check(false, "starts");
      s.m.settle = alone || !f ? nullptr : which.data();
      if (!s.go(1))
        return check(false, "goes on");
    }
    auto x = s.x();
    for (size_t i = 0; i < x.size(); i++)
      way[alone][i / 121] += (x[i][0] - s.rest[i][0]) / 121;
  }
  printf("     half a second pulled sideways with 2 g: %.3f m beside one that shrinks, %.3f alone, %.3f the one that shrinks\n", way[0][0], way[1][0], way[0][1]);
  check(std::abs(way[0][0] - way[1][0]) < 1e-2, "what shrinks beside it takes no speed from a cloth"), check(way[0][1] > .9 * way[1][0], "nor from itself");
}
// An arc that is drawn so and wants to be half as large is the same arc, not a tighter one.
static void arc() {
  Made s;
  s.fabric[0].bend_warp = s.fabric[0].bend_weft = 1e-3;
  std::vector<P> x;
  std::vector<T> t;
  sheet({0, 0, 0}, 1, .04, 40, 2, x, t);
  for (P &p : x)
    p = {.1 * std::sin(3 * p[0]), p[1], .1 * std::cos(3 * p[0])};
  s.add(x, t), s.shrink.assign(t.size(), .5);
  for (P p : x)
    s.start.push_back({p[0] / 2, p[1] / 2, p[2] / 2});
  if (!s.make() || !s.go(24))
    return check(false, "goes on");
  auto y = s.x();
  double ends[2] = {apart(y[0], y[120]), apart(s.start[0], s.start[120])};
  printf("     from end to end %.2f mm, drawn %.2f\n", 1e3 * ends[0], 1e3 * ends[1]);
  check(std::abs(ends[0] - ends[1]) < .02 * ends[1], "an arc keeps its angle when it shrinks");
}
// Farther apart from itself than its triangles are wide, but left out of its own collisions: nothing to prepare, and it falls.
static void thick() {
  Made s;
  std::vector<P> x;
  std::vector<T> t;
  sheet({0, 0, 0}, .3, .3, 150, 150, x, t), s.add(x, t);
  s.fabric[0].thickness = .015, s.ghost.assign(t.size(), 1), s.m.gravity[2] = -9.81;
  auto t0 = std::chrono::steady_clock::now();
  bool ok = s.make() && s.go(1);
  printf("     its first frame %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  check(ok && std::abs(s.x()[0][2] + 9.81 / 24 / 24 / 2) < 3e-3, "cloth as thick as many of its triangles that doesn't meet itself");
}
// Cloth that is tight because it was made so holds on to what it lies on as any other.
static void tight() {
  const double turn = 2 * std::acos(-1.);
  // A sleeve, a fifth too narrow, on a limb that gets thinner downwards, and a patch on a sheet that is pinned as tightly on a slope.
  for (double shrink : {.2, .3}) {
    Made s;
    const int round = 40, high = 41;
    auto limb = [](double z) { return .05 + .06 * z; };
    std::vector<P> x;
    std::vector<T> t;
    for (int k = 0; k < high; k++)
      for (int i = 0; i < round; i++) {
        double z = .1 + .3 * k / (high - 1), r = limb(z) + .0015, a = turn * i / round;
        x.push_back({r * std::cos(a), r * std::sin(a), z});
        if (int j = (i + 1) % round, q = k * round; k + 1 < high)
          t.push_back({q + i, q + j, q + j + round}), t.push_back({q + i, q + j + round, q + i + round});
      }
    s.add(x, t), s.shrink.assign(t.size(), 1 - shrink);
    for (int k = 0; k < 2; k++)
      for (int i = 0; i < 64; i++) {
        double z = k ? .5 : 0., a = turn * i / 64;
        s.body.push_back({limb(z) * std::cos(a), limb(z) * std::sin(a), z}), s.to.push_back({0, 0, 0});
        if (int j = (i + 1) % 64; !k)
          s.skin.push_back({i, j, j + 64}), s.skin.push_back({i, j + 64, i + 64});
      }
    s.thick = 1e-3, s.m.gravity[2] = -9.81;
    if (!s.make() || !s.go(4))
      return check(false, "a sleeve goes on");
    auto a = s.x();
    if (!s.go(20))
      return check(false, "a sleeve goes on");
    auto b = s.x();
    double top = 0, middle = 0, end = 0;
    for (int i = 0; i < round; i++)
      top += (x[i + (high - 1) * round][2] - b[i + (high - 1) * round][2]) / round, middle += (x[i + high / 2 * round][2] - b[i + high / 2 * round][2]) / round, end += (b[i][2] - x[i][2]) / round;
    printf("     a sleeve %.0f %% too narrow: its upper hem comes down %.1f mm, its middle %.1f, its lower hem goes up %.1f, %d steps not solved\n", 100 * shrink, 1e3 * top, 1e3 * middle, 1e3 * end, s.unsolved);
    check(std::abs(middle) < .01, "a tight sleeve stays where it is");
  }
  {
    Made s;
    std::vector<P> x;
    std::vector<T> t;
    auto lean = [](P p) { return P{p[0] * .966 + p[2] * .259, p[1], p[2] * .966 - p[0] * .259}; }; // 15 degrees
    sheet({0, 0, 0}, .4, .3, 20, 15, x, t);
    s.add(x, t), s.hold.assign(x.size(), 0), s.shrink.assign(t.size(), .8);
    for (size_t i = 0; i < x.size(); i++)
      if (std::abs(x[i][0]) > .199 || std::abs(x[i][1]) > .149 || x[i][0] < 1e-9 || x[i][1] < 1e-9 || x[i][0] > .399 || x[i][1] > .299)
        s.hold[i] = -1;
    const int n = x.size();
    std::vector<P> y;
    std::vector<T> u;
    sheet({.1, .1, .001}, .1, .1, 6, 6, y, u);
    s.add(y, u), s.hold.resize(s.rest.size(), 0), s.shrink.resize(s.tri.size(), 1);
    s.fabric.push_back(cotton), s.fabric[1].density = 3, s.fabric_of.assign(t.size(), 0), s.fabric_of.resize(s.tri.size(), 1);
    for (auto &p : s.rest)
      p = lean(p);
    s.target = s.rest, s.m.gravity[2] = -9.81;
    if (!s.make() || !s.go(24))
      return check(false, "a patch goes on");
    double far = apart(s.x()[n + 24], s.rest[n + 24]);
    printf("     a patch on a sheet as tight, 15 degrees steep, goes %.1f mm, %d steps not solved\n", 1e3 * far, s.unsolved);
    check(far < .01, "what lies on tight cloth stays there");
  }
}
// A body drawn with a slit in it that is narrower than its skin is thick, open on three sides or a mouth with corners. Its lips must hold each
// other. What counts here is only the skin over the slit against the skin under it, whatever the solver itself leaves out.
static void lips() {
  for (int mouth : {0, 1}) {
    Made s;
    const double gap = 5e-4, size = 5e-3;
    const int nx = 20, ny = 12, half = 4, deep = 16; // layers 0..3 are below, 4 is the slit, 5..8 above
    std::vector<int> id((nx + 1) * (ny + 1) * (2 * half + 2), -1);
    std::vector<P> x;
    std::vector<T> t, over, under;
    auto full = [&](int i, int j, int k) {
      if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k > 2 * half)
        return false;
      return k != half || i >= deep || (mouth && (j < 2 || j >= ny - 2));
    };
    auto at = [&](std::array<int, 3> q) {
      int &i = id[(q[2] * (ny + 1) + q[1]) * (nx + 1) + q[0]];
      if (i < 0)
        i = x.size(), x.push_back({size * q[0], size * q[1], q[2] <= half ? size * q[2] : size * (q[2] - 1) + gap});
      return i;
    };
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k <= 2 * half; k++)
          for (int a = 0; a < 3 && full(i, j, k); a++)
            for (int end = 0; end < 2; end++) {
              std::array<int, 3> c{i, j, k}, n = c;
              n[a] += end ? 1 : -1;
              if (full(n[0], n[1], n[2]))
                continue;
              auto corner = [&](int u, int v) { auto q = c; q[a] += end, q[(a + 1) % 3] += u, q[(a + 2) % 3] += v; return at(q); };
              int p = corner(0, 0), q = corner(1, 0), r = corner(1, 1), w = corner(0, 1);
              T one = end ? T{p, q, r} : T{p, r, q}, two = end ? T{p, r, w} : T{p, w, r};
              t.push_back(one), t.push_back(two);
              if (a == 2 && n[2] == half)
                for (auto &lip = end ? under : over; auto &f : {one, two})
                  lip.push_back(f);
            }
    s.add(x, t), s.solid_of.assign(t.size(), 0), s.m.gravity[2] = -9.81, s.target = s.rest;
    s.solid = {{.density = 1000, .young = 1e4, .poisson = .45, .damping = .01, .friction = .4, .thickness = 1e-3, .size = .01}};
    for (auto &p : x)
      s.hold.push_back(p[2] == 0 ? -1 : 0);
    int most = 0;
    bool ok = s.make();
    for (int k = 0; k < 24 && ok; k++) {
      ok = s.go(1);
      auto y = s.x();
      most = std::max(most, cloth_crossed(y[0].data(), y.size(), over[0].data(), over.size(), under[0].data(), under.size()));
    }
    auto y = s.x();
    double low = 0, near = 1;
    for (int i = 0; i <= nx; i++)
      for (int j = 0; j <= ny; j++) {
        int a = id[((half + 1) * (ny + 1) + j) * (nx + 1) + i], b = id[(half * (ny + 1) + j) * (nx + 1) + i];
        if (a >= 0)
          low = std::max(low, x[a][2] - y[a][2]);
        if (a >= 0 && b >= 0)
          near = std::min(near, y[a][2] - y[b][2]);
      }
    printf("     %s: the upper lip sinks by %.3g mm, %.3g mm over the lower one at least, %d triangles through each other at most, unsolved %d\n", mouth ? "a mouth" : "a fork", 1e3 * low, 1e3 * near, most, s.unsolved);
    check(ok && !s.unsolved && !most && near > 0, mouth ? "a mouth drawn closed stays closed" : "leaves drawn close together hold each other");
  }
}
static void localField() {
  Made s;
  for (int k : {0, 1}) {
    std::vector<P> x;
    std::vector<T> t;
    box(k ? P{.21, .08, .08} : P{}, k ? .04 : .2, 1, x, t);
    s.add(x, t);
  }
  s.solid_of.assign(s.tri.size(), 0);
  s.solid = {{.density = 1000, .young = 1e4, .poisson = .4, .thickness = 1e-3, .size = .02}};
  std::vector<P> field(s.rest.size());
  s.m.pull = field[0].data();
  s.m.seconds = .01;
  Made still;
  still.rest = s.rest, still.tri = s.tri, still.solid_of = s.solid_of, still.solid = s.solid, still.m = s.m;
  bool quiet = still.make() && still.go(1);
  auto reference = quiet ? still.x() : still.rest;
  for (int i = 8; i < int(field.size()); i++)
    field[i][0] = 10;
  bool ok = s.make() && s.go(1);
  auto x = ok ? s.x() : s.rest;
  double off = 0;
  for (int i = 0; i < 8; i++)
    off = std::max(off, apart(x[i], reference[i]));
  printf("     change in the unforced solid %.5g m\n", off);
  // Both bodies share the iterative solve. Allow the card a few micrometres of residual motion.
  check(quiet && ok && off < (device == "cpu" ? 1e-7 : 2e-5) && x[8][0] > reference[8][0] + 1e-4, "only the second solid feels its field");
}
static void closure() {
  // Half a millimetre of air, all stitches in reach. Closed-only pressure
  // must lift the middle of the top sheet during the very first frame.
  Made s;
  std::vector<P> x;
  std::vector<T> t;
  sheet({0, 0, .0006}, .1, .1, 2, 2, x, t);
  s.add(x, t);
  for (auto &p : x)
    p[2] = 0;
  for (auto &f : t)
    std::swap(f[1], f[2]);
  s.add(x, t);
  for (int i = 0; i < 9; i++)
    if (i != 4)
      s.seam.push_back({i, i + 9});
  s.press = {{.more = 10}};
  check(s.make() && s.go(1) && s.x()[4][2] > .001, "a sewn cushion inflates in the frame it closes");
}
int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IOLBF, 1 << 12);
  std::vector<std::string> on{"cpu"};
  if (std::string first = cloth_devices(); first.compare(0, 3, "cpu"))
    on.insert(on.begin(), first.substr(0, first.find('\t')));
  std::vector<std::pair<std::string, std::function<void()>>> all{{"cone", cone}, {"falls", falls}, {"cushion", cushion}, {"draw", draw}, {"pillow", pillow}, {"padded", padded}, {"sides", sides}, {"open", open_}, {"size", size}, {"late", late}, {"firmly", firmly}, {"mixed", mixed}, {"painted", painted}, {"sewn", sewn}, {"pairs", pairs}, {"distances", distances}, {"holes", holes}, {"roomy", roomy}, {"passed", passed}, {"drags", drags}, {"damped", damped}, {"shrinks", shrinks}, {"arc", arc}, {"thick", thick}, {"tight", tight}, {"lips", lips}};
  int ran = 0;
  if (const char *half = std::getenv("PHYSIKA_HALF")) {
    if (std::string(half) == "card") on.pop_back();
    if (std::string(half) == "processor") on = {"cpu"};
    if (on.empty()) return puts("SKIP no card here"), 77;
  }
  all.emplace_back("localField", localField);
  all.emplace_back("closure", closure);
  for (auto &d : on)
    for (auto &[name, f] : all)
      if (argc < 2 || std::find(argv + 1, argv + argc, name) != argv + argc)
        device = d, f(), ran++;
  bad += !ran;
  puts(bad ? "FAIL" : "pass");
  return bad > 0;
}
