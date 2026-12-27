// SPDX-License-Identifier: MIT OR Apache-2.0
// Solids: is the cutting right, is the force the derivative of the energy and the matrix that of the force, and do known answers come out?
#include "../src/solver.cpp"
#include "../src/solid.h"
using namespace cloth;

static int bad = 0;
static void check(const char *what, double is, double should, double off) {
  bool good = std::abs(is - should) <= off * std::abs(should);
  printf("%-58s %.5g, should be %.5g, %+.2f %%%s\n", what, is, should, 100 * (is / should - 1), good ? "" : "  WRONG");
  bad += !good;
}

struct Mesh { std::vector<V3> p; std::vector<Tri> t; };
// A box whose faces have `cut` squares along each side.
static Mesh box(V3 a, V3 b, std::array<int, 3> cut) {
  Mesh m;
  std::map<std::array<int, 3>, int> id;
  auto at = [&](std::array<int, 3> k) {
    auto [e, fresh] = id.insert({k, int(m.p.size())});
    if (fresh)
      m.p.push_back({a.x + (b.x - a.x) * k[0] / cut[0], a.y + (b.y - a.y) * k[1] / cut[1], a.z + (b.z - a.z) * k[2] / cut[2]});
    return e->second;
  };
  for (int e = 0; e < 3; e++)
    for (int side : {0, 1})
      for (int i = 0; i < cut[(e + 1) % 3]; i++)
        for (int j = 0; j < cut[(e + 2) % 3]; j++) {
          int q[4];
          for (int k = 0; k < 4; k++) {
            std::array<int, 3> w;
            w[e] = side * cut[e], w[(e + 1) % 3] = i + (k == 1 || k == 2), w[(e + 2) % 3] = j + (k > 1);
            q[k] = at(w);
          }
          if (!side)
            std::swap(q[1], q[3]);
          m.t.push_back({q[0], q[1], q[2]}), m.t.push_back({q[0], q[2], q[3]});
        }
  return m;
}
static Mesh ball(double r, int cut) { // a cube blown up
  Mesh m = box({-1, -1, -1}, {1, 1, 1}, {cut, cut, cut});
  for (auto &p : m.p) {
    V3 q;
    for (int a = 0; a < 3; a++)
      q[a] = std::tan(p[a] * pi / 4);
    p = unit(q) * r;
  }
  return m;
}
static double volume(const Mesh &m) {
  double v = 0;
  for (auto &t : m.t)
    v += dot(m.p[t[0]], cross(m.p[t[1]], m.p[t[2]])) / 6;
  return v;
}
static Scene solid(const Mesh &m, Stuff q) {
  Scene s;
  s.rest = m.p, s.cloth = m.p.size(), s.sheet = m.t, s.skin = m.t.size(), s.stuffs = {q};
  Fabric f;
  f.thickness = 1e-3;
  s.fabrics = {f}, s.gravity = {};
  return s;
}
static void turn(Mesh &m, V3 axis, double angle) {
  axis = unit(axis);
  for (auto &p : m.p)
    p = p * cos(angle) + cross(axis, p) * sin(angle) + axis * (dot(axis, p) * (1 - cos(angle)));
}

int main(int count, char **word) {
  std::string only = count > 1 ? word[1] : "";
  auto want = [&](const char *what) { return only.empty() || only == what; };
  Team team(Team::processors());
  Team::Use use(&team);
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(-1, 1);

  if (want("cut")) {
    auto b = ball(.24, 12);
    for (double h : {.1, .05, .025}) {
      Fill f(b.p, b.t, h);
      printf("ball, cubes of %g: %zu cubes, %zu corners, open lines %d\n", h, f.cell.size(), f.node.size(), f.broken);
      check("  volume", f.volume, volume(b), 1e-3);
    }
    // Two leaves side by side in one cube, a gap of a fifth of it between them, joined at one end.
    Mesh a = box({0, 0, 0}, {1, .1, .04}, {20, 2, 1}), c = box({0, 0, .06}, {1, .1, .1}, {20, 2, 1}), e = box({-.1, 0, 0}, {.03, .1, .1}, {2, 2, 2});
    for (auto *o : {&c, &e}) {
      int k = a.p.size();
      a.p.insert(a.p.end(), o->p.begin(), o->p.end());
      for (auto t : o->t)
        a.t.push_back({t[0] + k, t[1] + k, t[2] + k});
    }
    Fill f(a.p, a.t, .1);
    printf("a fork whose leaves share cubes: %zu cubes\n", f.cell.size());
    check("  cubes: 2 with the handle, 9 more for each leaf", f.cell.size(), 20, 0);
    check("  volume, the overlap once", f.volume, 2 * .1 * .04 * .97 + .1 * .1 * .13, .01);
    // At slanted edges the skin only just reaches into some cubes. None of them is left with next to nothing in it, or by itself.
    double least = 1;
    int alone = 0;
    for (int turns = 1; turns < 40; turns++) {
      auto m = box({0, 0, 0}, {.3, .2, .06}, {3, 2, 1});
      turn(m, {1, 2, 3}, .1 * turns);
      Fill g(m.p, m.t, .02);
      std::vector<int> hold(g.node.size());
      std::iota(hold.begin(), hold.end(), 0);
      auto find = [&](int i) {
        while (hold[i] != i)
          i = hold[i] = hold[hold[i]];
        return i;
      };
      for (size_t i = 0; i < g.cell.size(); i++) {
        double in = 0;
        for (auto &p : g.place[i])
          in += p.volume / (.02 * .02 * .02);
        least = std::min(least, in);
        for (int k : g.cell[i])
          hold[find(k)] = find(g.cell[i][0]);
      }
      for (size_t i = 0; i < g.node.size(); i++)
        alone += find(i) != find(0);
    }
    printf("a slab turned 39 ways: the emptiest cube is %.3f full\n", least);
    check("  none with next to nothing in it", least >= .2, 1, 0);
    check("  corners that hang on nothing", alone, 0, 0);
  }

  if (want("bodies")) { // what of a mesh is one body, and are the cubes chosen well?
    auto join = [](Mesh a, const Mesh &b, bool out = true) {
      const int k = a.p.size();
      a.p.insert(a.p.end(), b.p.begin(), b.p.end());
      for (auto t : b.t)
        a.t.push_back(out ? Tri{t[0] + k, t[1] + k, t[2] + k} : Tri{t[0] + k, t[2] + k, t[1] + k});
      return a;
    };
    auto look = [&](const char *what, const Mesh &m, int lumps, double volume, int least, int most) {
      Scene s = solid(m, {1000, 1e4, .3, 0, 0});
      const int c = s.cloth;
      auto t0 = std::chrono::steady_clock::now();
      fill(s, std::vector<int>(s.skin, 0));
      double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), in = 0;
      std::vector<int> root(s.cloth);
      std::iota(root.begin(), root.end(), 0);
      auto find = [&](int i) {
        while (root[i] != i)
          i = root[i] = root[root[i]];
        return i;
      };
      for (auto &k : s.cells) {
        for (int i : k.corner)
          root[find(i)] = find(k.corner[0]);
        for (auto &p : k.place)
          in += p.volume;
      }
      int n = 0;
      for (int i = c; i < s.cloth; i++)
        n += find(i) == i;
      printf("%s: %zu cubes of %.4g m, %.2f s\n", what, s.cells.size(), s.cells[0].size, took);
      check("  lumps", n, lumps, 0), check("  volume", in, volume, .02);
      if (int(s.cells.size()) < least || int(s.cells.size()) > most || took > 10)
        printf("  should be %d to %d cubes, in less than 10 s  WRONG\n", least, most), bad++;
    };
    look("two boxes with air between them", join(box({-1.25, -.5, -.5}, {-.0625, .5, .5}, {1, 1, 1}), box({.0625, -.5, -.5}, {1.25, .5, .5}, {1, 1, 1})), 2, 2.375, 50, 1000);
    look("two that overlap", join(box({0, 0, 0}, {1, 1, 1}, {1, 1, 1}), box({.9, .2, .2}, {2, .8, .8}, {1, 1, 1})), 1, 1.36, 50, 1000);
    look("a hollow one", join(box({-1, -1, -1}, {1, 1, 1}, {1, 1, 1}), box({-.5, -.5, -.5}, {.5, .5, .5}, {1, 1, 1}), false), 1, 7, 500, 5000);
    look("a thin bar", box({0, 0, 0}, {1, .01, .01}, {1, 1, 1}), 1, 1e-4, 300, 10000);
    look("a cube cut fine", box({0, 0, 0}, {1, 1, 1}, {128, 128, 128}), 1, 1, 2000, 5000);
    look("a mat", box({0, 0, 0}, {1.4, .9, .01}, {35, 22, 1}), 1, .0126, 3000, 9000);
    auto far = ball(.2, 12);
    for (auto &p : far.p)
      p.x += 1;
    look("two balls on a thin rod", join(join(ball(.2, 12), box({0, -.004, -.004}, {1, .004, .004}, {40, 1, 1})), far), 1, 2 * volume(ball(.2, 12)) + .6 * .008 * .008, 500, 80000);
  }

  if (want("slope")) { // squeezed and twisted far, rough and damped
    auto m = box({0, 0, 0}, {.1, .06, .05}, {3, 2, 2});
    turn(m, {1, 2, 3}, .7);
    Scene s = solid(m, {1000, 1e4, .45, .003, .03});
    fill(s, std::vector<int>(s.skin, 0));
    Inside in;
    in.start(s, s.cloth);
    auto x = s.rest, x0 = x;
    for (auto &p : x0)
      p += V3{u(rng), u(rng), u(rng)} * .001;
    for (auto &p : x)
      p = V3{p.x * .5 + p.y * .4, p.y * 1.3 - p.z, p.z * .6 + p.x} + V3{u(rng), u(rng), u(rng)} * .01;
    const double h = .01;
    double worst = 0, bent = 0, low = 1e300;
    in.look(x, x0, h, 0);
    std::vector<V3> g(x.size());
    for (size_t i = 0; i < x.size(); i++)
      g[i] = in.gradient(i);
    for (int t = 0; t < 10; t++) {
      std::vector<V3> d(x.size());
      for (auto &q : d)
        q = {u(rng), u(rng), u(rng)};
      double slope = 0, best = 1e9, e = 1e-6;
      for (size_t i = 0; i < d.size(); i++)
        slope += dot(g[i], d[i]);
      auto a = x, b = x;
      for (size_t i = 0; i < d.size(); i++)
        a[i] += d[i] * e, b[i] -= d[i] * e;
      best = std::abs((in.energy(a, x0, h) - in.energy(b, x0, h)) / 2 / e / slope - 1);
      worst = std::max(worst, best);
      double curve = 0, change = 0;
      in.look(x, x0, h, 0);
      for (size_t i = 0; i < d.size(); i++)
        in.row(i, [&](int j, const M3 &k) { curve += dot(d[i], k * d[j]); });
      Inside p = in, q = in;
      p.look(a, x0, h, 0), q.look(b, x0, h, 0);
      for (size_t i = 0; i < d.size(); i++)
        change += dot(p.gradient(i) - q.gradient(i), d[i]) / 2 / e;
      bent = std::max(bent, std::abs(change / curve - 1));
    }
    printf("force against energy off by %.2g, matrix against force by %.2g\n", worst, bent);
    bad += !(worst < 1e-5 && bent < 1e-5);
    // With `safe` nothing curves down: the least eigenvalue by going down the slope of the quotient.
    in.look(x, x0, h, 1);
    std::vector<V3> d(x.size());
    for (auto &q : d)
      q = {u(rng), u(rng), u(rng)};
    double top = 0;
    for (int pass = 0; pass < 2; pass++) {
      double l = 0;
      for (int k = 0; k < 400; k++) {
        std::vector<V3> q(d.size());
        for (size_t i = 0; i < d.size(); i++) {
          in.row(i, [&](int j, const M3 &b) { q[i] += b * d[j]; });
          if (pass)
            q[i] = d[i] * top - q[i];
        }
        double a = 0;
        for (auto &z : q)
          a += dot(z, z);
        l = sqrt(a);
        for (size_t i = 0; i < d.size(); i++)
          d[i] = q[i] * (1 / l);
      }
      if (pass)
        low = top - l;
      else
        top = l * 1.01;
    }
    printf("made safe: eigenvalues from %.3g to %.3g\n", low, top / 1.01);
    bad += !(low > -1e-6 * top);
  }
  auto still = [&](Solver &q, std::vector<V3> to, int c, int most = 400) { // until nothing moves, with a drag that stops it
    for (int k = 0; k < most; k++) {
      auto r = q.step(.05, to);
      if (!r.solved)
        printf("  not solved, correction %.3g\n", r.correction), bad++;
      double v = 0;
      for (int i = 0; i < c; i++)
        v = std::max(v, norm(q.velocity()[i]));
      if (getenv("SAY") && k % 10 == 0) {
        int w = 0;
        for (int i = 0; i < c; i++)
          if (norm(q.velocity()[i]) > norm(q.velocity()[w]))
            w = i;
        printf("  %d: v %.3g at %d, rounds %d, linear %d, contacts %d, passes %d, s %.3f\n", k, v, w, r.newton, r.linear, r.contacts, r.passes, r.tLinear + r.tAssemble + r.tSearch);
      }
      if (v < 1e-5)
        return;
    }
    int w = 0;
    for (int i = 0; i < c; i++)
      if (norm(q.velocity()[i]) > norm(q.velocity()[w]))
        w = i;
    printf("  still moving: point %d of %d, %.3g m/s\n", w, c, norm(q.velocity()[w])), bad++;
  };
  Options fine;
  fine.speed = 1e-6, fine.linear = 1e-4;
  if (want("pull")) { // a bar whose ends are moved apart and together, its sides free
    for (double nu : {.3, .49})
      for (double l : {.8, 2.}) {
        auto m = box({0, 0, 0}, {.4, .1, .1}, {16, 4, 4});
        Scene s = solid(m, {1000, 1e4, nu, 0, .025});
        s.pinned.assign(s.cloth, 0), s.fabrics[0].drag = 50;
        fill(s, std::vector<int>(s.skin, 0));
        // The ends slide in their own planes: held only along x, by pulling all points of the ends to it with springs that act along... there are none, so the ends are held and the middle is judged.
        for (int i = 0; i < int(m.p.size()); i++)
          s.pinned[i] = m.p[i].x < 1e-9 || m.p[i].x > .4 - 1e-9;
        Solver q(s, fine);
        auto to = s.rest;
        for (int k = 1; k <= 20; k++) {
          for (int i = 0; i < int(m.p.size()); i++)
            if (s.pinned[i])
              to[i].x = m.p[i].x * (1 + (l - 1) * k / 20);
          q.step(.05, to);
        }
        still(q, to, s.cloth);
        // In the middle the pull along x and the width of a free side belong together by the law alone.
        double w = 0, a = 0, b = 0;
        int n = 0;
        for (int i = 0; i < int(m.p.size()); i++) {
          auto p = q.position()[i];
          if (std::abs(m.p[i].x - .2) < 1e-9 && std::abs(m.p[i].y - .05) < .051 && (m.p[i].z < 1e-9 || m.p[i].z > .1 - 1e-9) && std::abs(m.p[i].y - .05) < 1e-9)
            w += p.z * (m.p[i].z > .05 ? 1 : -1), n++;
          if (std::abs(m.p[i].y - .05) < 1e-9 && m.p[i].z < 1e-9) {
            if (std::abs(m.p[i].x - .175) < 1e-9)
              a = p.x;
            if (std::abs(m.p[i].x - .225) < 1e-9)
              b = p.x;
          }
        }
        double lx = (b - a) / .05, lz = w / .1, mu = 1e4 / 2 / (1 + nu), lame = 1e4 * nu / (1 + nu) / (1 - 2 * nu), side = 1;
        for (int k = 0; k < 100; k++) { // no force on the sides: mu s + (lame (J - 1) - mu / J) s l = 0
          double f = mu + lame * (lx * side * side - 1) * lx - mu / (side * side);
          side -= f / (lame * lx * lx * 2 * side + 2 * mu / (side * side * side));
        }
        printf("bar %g times as long, Poisson %g:", l, nu);
        check(" width in the middle", lz, side, .01);
      }
  }
  if (want("squash")) { // pressed to a third between two plates that hold it: no place in it may turn inside out
    auto m = box({0, 0, 0}, {.1, .1, .1}, {6, 6, 6});
    Scene s = solid(m, {1000, 1e4, .49, 0, .1 / 6 * .999});
    s.pinned.assign(s.cloth, 0);
    for (int i = 0; i < int(m.p.size()); i++)
      s.pinned[i] = m.p[i].z < 1e-9 || m.p[i].z > .1 - 1e-9;
    fill(s, std::vector<int>(s.skin, 0));
    Solver q(s, fine);
    auto to = s.rest;
    double least = 1;
    for (int k = 1; k <= 20; k++) {
      for (int i = 0; i < int(m.p.size()); i++)
        if (s.pinned[i])
          to[i].z = m.p[i].z * (1 - k / 30.);
      q.step(.05, to);
      for (auto &c : s.cells)
        for (auto &p : c.place) {
          V3 f[3];
          for (int j = 0; j < 8; j++)
            for (int a = 0; a < 3; a++) {
              double g = (j >> a & 1 ? 1 : -1) / c.size;
              for (int b = 0; b < 3; b++)
                g *= b == a ? 1 : j >> b & 1 ? p.at[b] : 1 - p.at[b];
              f[a] += q.position()[c.corner[j]] * g;
            }
          if (p.volume > 0)
            least = std::min(least, dot(f[0], cross(f[1], f[2])));
        }
    }
    printf("squashed to a third: the place that lost most of its volume has %.3f of it left%s\n", least, least > 0 ? "" : "  WRONG");
    bad += !(least > 0);
  }
  if (want("start")) { // it starts somewhere else, turned and a fifth larger than it wants to be: the inside goes along, and it shrinks
    auto m = box({0, 0, 0}, {.1, .1, .1}, {6, 6, 6}), g = m;
    turn(g, {.3, 1, .5}, 1);
    for (V3 &p : g.p)
      p = p * 1.2 + V3{1, 2, 3};
    Scene s = solid(m, {1000, 1e4, .49, .01, .1 / 6 * .999});
    s.start = g.p;
    fill(s, std::vector<int>(s.skin, 0));
    double least = 9;
    for (auto &c : s.cells)
      least = std::min(least, norm(s.start[c.corner[7]] - s.start[c.corner[0]]) / c.size / sqrt(3));
    check("start: a cube's diagonal", least, 1.2, 1e-6);
    Solver q(s, fine);
    auto to = s.rest;
    for (int k = 0; k < 40; k++)
      q.step(.05, to);
    check("  its volume in the end", q.grown(0), 1, 2e-3);
  }
  if (want("beam")) { // held at one end, its own weight
    for (double nu : {.3, .49})
      for (int across : {2, 3, 6})
        for (double angle : {0., .5}) {
          if (count > 3 && (atoi(word[2]) != across || atof(word[3]) != angle))
            continue;
          auto m = box({0, 0, 0}, {.5, .06, .06}, {25, 3, 3});
          Mesh r = m;
          V3 axis{.3, 1, .5};
          turn(r, axis, angle);
          Scene s = solid(r, {1000, 4e7, nu, 0, .06 / across * .999});
          s.fabrics[0].drag = 60, s.fabrics[0].thickness = 1e-4;
          Mesh down;
          down.p = {{0, 0, -1}}, turn(down, axis, angle);
          s.gravity = down.p[0] * 9.81;
          s.pinned.assign(s.cloth, 0);
          for (int i = 0; i < s.cloth; i++)
            s.pinned[i] = m.p[i].x < 1e-9;
          const int c = s.cloth;
          fill(s, std::vector<int>(s.skin, 0));
          Solver q(s, fine);
          still(q, s.rest, s.cloth);
          double z = 0;
          int n = 0;
          for (int i = 0; i < c; i++)
            if (m.p[i].x > .5 - 1e-9)
              z += dot(q.position()[i] - s.rest[i], down.p[0]), n++;
          // Twelve cubes thick, which is 3 and 6 % less than beams do in theory: a held end can't become thinner there.
          double finest = nu < .4 ? 6.304 : 6.116;
          char t[99];
          snprintf(t, 99, "beam %d cubes thick, turned %g, Poisson %g: sags mm", across, angle, nu);
          check(t, z / n * 1000, finest, across == 2 ? .15 : .1);
        }
  }
  if (want("hang")) { // does the answer hang on the springs of the skin?
    double z[2];
    for (int k = 0; k < 2; k++) {
      auto m = box({0, 0, 0}, {.5, .06, .06}, {25, 3, 3});
      Scene s = solid(m, {1000, 2e6, .45, 0, .02});
      s.fabrics[0].drag = 60, s.gravity = {0, 0, -9.81};
      s.pinned.assign(s.cloth, 0);
      for (int i = 0; i < s.cloth; i++)
        s.pinned[i] = m.p[i].x < 1e-9;
      fill(s, std::vector<int>(s.skin, 0));
      for (auto &e : s.hangs)
        e.k *= k ? 10 : 1;
      Solver q(s, fine);
      still(q, s.rest, s.cloth);
      z[k] = q.position()[m.p.size() - 1].z;
    }
    check("skin's springs against such that are ten times as firm", z[0], z[1], .02);
  }
  if (want("swing")) { // free in the air, plucked: keeps its momentum and hardly loses energy; and it falls as things fall
    auto m = ball(.1, 6);
    Scene s = solid(m, {1000, 2e4, .45, 0, 0});
    const int c = s.cloth;
    fill(s, std::vector<int>(s.skin, 0));
    printf("ball of %d points: %zu cubes of %.4g m, %zu springs\n", c, s.cells.size(), s.cells[0].size, s.hangs.size());
    s.gravity = {0, 0, -9.81};
    Solver q(s);
    auto &v = q.velocity();
    for (int i = 0; i < s.cloth; i++)
      v[i] = {s.rest[i].x * 4, s.rest[i].y * -4, 0};
    auto far = [&] { // of the cubes' corners, by the mass there
      double most = 0;
      for (int i = 0; i < c; i++)
        most = std::max(most, std::abs(q.position()[i].x));
      return most;
    };
    double top = 0, late = 0;
    for (int k = 0; k < 480; k++) {
      auto r = q.step(1 / 480., s.rest);
      bad += !r.solved;
      if (k < 100)
        top = std::max(top, far() - .1);
      if (k > 380)
        late = std::max(late, far() - .1);
    }
    V3 mid;
    for (int i = 0; i < c; i++)
      mid += q.position()[i] * (1. / c);
    check("fell in a second, m", mid.z, -9.81 / 2, .003);
    printf("swing: %.3g mm at first, %.3g after a second\n", top * 1000, late * 1000);
  }
  if (want("lids")) { // what has an inside although its skin is open, and what hasn't
    auto both = [](Mesh a, const Mesh &b) {
      for (auto &t : b.t)
        a.t.push_back({t[0] + int(a.p.size()), t[1] + int(a.p.size()), t[2] + int(a.p.size())});
      a.p.insert(a.p.end(), b.p.begin(), b.p.end());
      return a;
    };
    auto cut = [](Mesh m, double above) { // away with what is higher
      std::erase_if(m.t, [&](Tri &t) { return (m.p[t[0]].z + m.p[t[1]].z + m.p[t[2]].z) / 3 > above; });
      return m;
    };
    auto look = [](const char *what, const Mesh &m, double full, double room) {
      Lids l(m.p, m.t, false);
      check(what, std::count(l.full.begin(), l.full.end(), 1), full, 0);
      check("  its volume", l.volume, room, .005); // where two overlap it counts twice
    };
    auto cube = box({0, 0, 0}, {1, 1, 1}, {4, 4, 4}), wrong = cube, eye = cut(ball(.1, 6), .05), wall = box({0, 0, .5}, {1, 1, 2}, {4, 4, 4}), far = cut(ball(1, 8), 0);
    for (size_t i = 0; i < wrong.t.size(); i += 3)
      std::swap(wrong.t[i][0], wrong.t[i][1]);
    std::erase_if(wall.t, [&](Tri &t) { return wall.p[t[0]].z + wall.p[t[1]].z + wall.p[t[2]].z != 1.5; });
    for (auto &p : eye.p)
      p = p + V3{.5, .5, .8};
    for (auto &p : far.p)
      p.x += 5;
    look("faces of a box, turned at random", wrong, 192, 1);
    look("without its lid", cut(cube, .99), 160, 1);
    look("with a wall in it", both(cube, wall), 224, 1);
    look("with a ball in it that is open", both(cube, eye), 192 + eye.t.size(), 1);
    look("half a ball", far, 0, 0);
    look("beside a box", both(cube, far), 192, 1);
  }
  if (want("drop")) { // a ball on a floor of two triangles
    auto m = ball(.1, 8);
    for (auto &p : m.p)
      p.z += .12;
    Scene s = solid(m, {1000, 5e4, .45, 0, 0});
    const int c = s.cloth;
    fill(s, std::vector<int>(s.skin, 0));
    int f = s.rest.size();
    for (V3 p : {V3{-1, -1, 0}, V3{1, -1, 0}, V3{1, 1, 0}, V3{-1, 1, 0}})
      s.rest.push_back(p);
    s.body = {{f, f + 1, f + 2}, {f, f + 2, f + 3}}, s.gravity = {0, 0, -9.81};
    printf("ball of %d points: %zu cubes of %.4g m, %zu springs\n", c, s.cells.size(), s.cells[0].size, s.hangs.size());
    Options o;
    o.log = count > 2 ? atoi(word[2]) : 0;
    Solver q(s, o);
    double low = 1;
    for (int k = 0; k < 160; k++) {
      auto r = q.step(1 / 384., s.rest);
      bad += !r.solved;
      double z = 1;
      for (int i = 0; i < c; i++)
        z = std::min(z, q.position()[i].z);
      low = std::min(low, z);
      if (getenv("SAY"))
        printf("%d: rounds %d local %d solves %d linear %d passes %d contacts %d walls %d lowest %.4g mm ms %.1f of these linear %.1f\n", k, r.newton, r.local, r.solves, r.linear, r.passes, r.contacts, r.walls, z * 1e3,
               1e3 * (r.tSearch + r.tNear + r.tAssemble + r.tLinear), 1e3 * r.tLinear);
    }
    printf("never lower than %.3g mm\n", low * 1000);
    bad += !(low > 0);
  }
  puts(bad ? "FAILED" : "good");
  return bad != 0;
}
