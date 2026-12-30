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

  if (want("foam") || want("neck") || want("split") || want("manual")) {
    Mesh m;
    std::vector<int> material;
    auto add = [&](const Mesh &part, int k) {
      int n = m.p.size();
      m.p.insert(m.p.end(), part.p.begin(), part.p.end());
      for (auto [a, b, c] : part.t)
        m.t.push_back({n + a, n + b, n + c}), material.push_back(k);
    };
    auto cube = box({2, 0, 0}, {3, 1, 1}, {16, 16, 16});
    if (want("manual")) {
      add(box({}, {1, 1, 1}, {1, 1, 1}), 0);
      auto refused = [&](double h, size_t room, const char *minimum) {
        auto s = solid(m, {});
        s.stuffs.resize(2);
        s.stuffs[0].size = s.stuffs[1].size = h;
        std::string why;
        try {
          fill(s, material, nullptr, nullptr, {}, room);
        } catch (const std::runtime_error &e) {
          why = e.what();
        }
        check("refused before cutting the first grid", !why.empty() && s.cells.empty(), 1, 0);
        check("smallest manual width that fits", why.find(minimum) != std::string::npos, 1, 0);
        return std::stod(why.substr(why.find("at least ") + 9));
      };
      refused(.003, cardPoints, "Cell Size 0.003 m exceeds the grid budget. Use at least 0.01 m");
      // Exercise the whole first frame under a small memory allowance.
      size_t small = 8 + 11 * 11 * 11;
      auto single = solid(m, {});
      single.stuffs[0].size = refused(.003, small, "at least 0.1 m");
      fill(single, material, nullptr, nullptr, {}, small);
      single.gravity = {0, 0, -9.81};
      Solver solver(single);
      check("suggested size solves the first frame", solver.step(1. / 24, single.rest).solved, 1, 0);
      // Ten across fits either cube alone. Together only eight fit, even
      // when the space between the two is many times their width.
      add(box({100, 0, 0}, {101, 1, 1}, {1, 1, 1}), 1);
      size_t room = 16 + 2 * 9 * 9 * 9;
      refused(.1, room, "at least 0.125 m");
      auto s = solid(m, {});
      s.stuffs.resize(2);
      s.stuffs[0].size = s.stuffs[1].size = .125;
      fill(s, material, nullptr, nullptr, {}, room);
      check("both manual grids fit at the suggested width", s.cloth, room, 0);
      m = {}, material.clear();
    }
    if (want("foam")) {
      // A single watertight skin. The two inner faces narrow to a 6 mm
      // square, with a ring of points halfway along the 10 cm neck.
      auto foam = box({}, {18, 1, 1}, {18, 9, 9});
      for (auto &p : foam.p) {
        if (p.x > 7 && p.x < 11)
          p = {.5 + (p.x - 9) * .05, .497 + .006 * p.y, .497 + .006 * p.z};
        else
          p.x = p.x <= 7 ? p.x * .45 / 7 : 1 - (18 - p.x) * .45 / 7;
      }
      add(foam, 0);
      // Three across would take 64 lattice points, but the gap separates
      // the two sets of middle corners. The cut actually needs 96.
      auto split = solid(m, {});
      split.stuffs[0].size = .34;
      std::string why;
      try {
        fill(split, material, nullptr, nullptr, {}, m.p.size() + 64);
      } catch (const std::runtime_error &e) {
        why = e.what();
      }
      check("count both pieces at a shared grid position", why.find("at least 0.5 m") != std::string::npos, 1, 0);
      for (int count : {1, 3}) {
        if (count == 3) {
          add(cube, 1);
          add(box({4, 0, 0}, {5, 1, 1}, {16, 16, 16}), 2);
        }
        auto s = solid(m, {});
        s.stuffs.resize(count);
        fill(s, material);
        check(count == 1 ? "the foam keeps its first cut" : "the foam still fits beside two cubes",
              s.cells.front().size, .1, 1e-12);
        check("only the foam reports a loose piece", std::count_if(s.skins.begin(), s.skins.end(),
              [](const auto &skin) { return skin.loose; }), 1, 0);
        if (count == 1) {
          auto tight = solid(m, {});
          tight.cloth = cardPoints - 1000;
          tight.rest.resize(tight.cloth);
          fill(tight, material);
          check("the same two pieces fit the remaining space", tight.cloth <= cardPoints, 1, 0);
          check("the smaller grid still reports the neck", tight.skins.front().loose, 1, 0);
        }
      }
      auto fine = solid(m, {});
      fine.stuffs.resize(3);
      fine.stuffs[0].size = 1. / 44;
      fill(fine, material);
      check("a finer cell size reaches the foam neck", !fine.skins.front().loose, 1, 0);
      m = {}, material.clear();
    }
    if (want("neck")) {
      add(box({}, {.35, .5, .5}, {12, 12, 12}), 0);
      add(box({.65, 0, 0}, {1, .5, .5}, {12, 12, 12}), 0);
      add(box({.3, .24825, .24825}, {.7, .25175, .25175}, {40, 1, 1}), 0);
      auto one = solid(m, {});
      fill(one, material);
      check("the dumbbell samples its 3.5 mm neck", one.cells.front().size, 1. / 75, 1e-12);
      check("the refined neck joins both ends", !one.skins.front().loose, 1, 0);
      add(cube, 1);
      add(box({4, 0, 0}, {5, 1, 1}, {16, 16, 16}), 2);
      auto three = solid(m, {});
      three.stuffs.resize(3);
      fill(three, material);
      check("two cubes leave the neck intact", three.cells.front().size, one.cells.front().size, 0);
      check("same corners on the dumbbell", three.skins.front().end - three.skins.front().first,
            one.skins.front().end - one.skins.front().first, 0);
      // With room for 80,000 corners the shared cut starts at 71 rows.
      // The neck needs one more. The cubes can give up the space.
      auto tight = solid(m, {});
      tight.stuffs.resize(3);
      tight.cloth = cardPoints - 80000;
      tight.rest.resize(tight.cloth);
      fill(tight, material);
      check("restore the first row to reach the neck", tight.cells.front().size, 1. / 72, 1e-12);
      check("the two cubes still fit beside it", tight.cloth <= cardPoints, 1, 0);
    }
    if (want("split")) {
      m = {}, material.clear();
      auto grid = box({}, {1, 1, 1}, {26, 26, 26});
      for (size_t i = 0; i < grid.t.size(); i += 2) {
        auto [a, b, c] = grid.t[i];
        add({{grid.p[a], grid.p[b], grid.p[c], grid.p[grid.t[i + 1][2]]}, {{0, 1, 2}, {0, 2, 3}}}, 0);
      }
      add(cube, 1);
      auto s = solid(m, {});
      s.stuffs.resize(2), s.stuffs[0].size = .01;
      fill(s, material);
      check("a split manual grid leaves 15 cells across its neighbour", s.cells.back().size, 1. / 15, 1e-12);
      check("raw point count exceeds the card limit", s.cloth > cardPoints, 1, 0);
      check("welded points fit", Parting(s).joined().count(), 4058 + 1538 + 101 * 101 * 101 + 4096, 0);
    }
  }
  if (want("rubble")) {
    auto cube = box({}, {1, 1, 1}, {10, 10, 10});
    Mesh m;
    for (int k = 0; k < 800; k++) {
      int n = m.p.size();
      for (auto p : cube.p)
        m.p.push_back(p + V3{2. * (k % 20), 2. * (k / 20 % 10), 2. * (k / 200)});
      for (auto [a, b, c] : cube.t)
        m.t.push_back({n + a, n + b, n + c});
    }
    auto s = solid(m, {});
    fill(s, std::vector<int>(s.skin));
    printf("800 cubes: %zu drawn points, %zu cells, %d points in all\n", m.p.size(), s.cells.size(), s.cloth);
    check("800 separate cubes still fit on the card", s.cloth <= cardPoints, 1, 0);
    check("the largest common cut that fits is seven across", s.cells.size(), 800 * 7 * 7 * 7, 0);
    check("the discarded ten-across grids release their storage", s.cells.capacity() < 800 * 1000, 1, 0);
  }
  if (want("budget")) {
    // Both materials fit together without coarsening.
    Mesh m;
    std::vector<int> material;
    for (int k = 0; k < 12; k++) {
      double w = k < 6 ? 1 : 2;
      int n = m.p.size();
      auto part = box({3. * k, 0, 0}, {3. * k + w, w, w}, {10, 10, 10});
      m.p.insert(m.p.end(), part.p.begin(), part.p.end());
      for (auto [a, b, c] : part.t)
        m.t.push_back({n + a, n + b, n + c}), material.push_back(k / 6);
    }
    auto s = solid(m, {});
    s.stuffs.resize(2);
    fill(s, material);
    check("all twelve grids keep their standalone size", s.cells.size(), 12000, 0);
    check("twice the size keeps twice the cell width", s.cells.back().size, 2 * s.cells.front().size, 1e-10);
    // Unrelated points leave little room. The explicit grid stays intact.
    auto tight = solid(m, {});
    tight.stuffs.resize(2), tight.stuffs[1].size = 1;
    tight.cloth = cardPoints - 1200;
    tight.rest.resize(tight.cloth);
    std::vector<V3> speed(tight.cloth);
    fill(tight, material, nullptr, &speed);
    check("rounded corner counts fit beside other points", tight.cloth <= cardPoints, 1, 0);
    check("explicit cell width survives the budget", tight.cells.back().size, 1, 0);
    check("no velocities from a discarded cut", speed.size(), tight.cloth, 0);

    // Two pairs sewn into one edge make room for the last two corners.
    auto exact = solid(box({}, {1, 1, 1}, {10, 10, 10}), {});
    int n = exact.cloth;
    exact.rest.insert(exact.rest.end(), {{2, 0, 0}, {2, 1, 0}, {2, 0, 1}, {2, 0, 0}, {2, 1, 0}, {2, 0, -1}});
    exact.sheet.insert(exact.sheet.begin(), {{n, n + 1, n + 2}, {n + 4, n + 3, n + 5}});
    exact.seams = {{n, n + 3}, {n + 1, n + 4}};
    exact.cloth = cardPoints - 1331 + 2;
    exact.rest.resize(exact.cloth);
    auto tear = exact;
    fill(exact, std::vector<int>(exact.skin));
    check("the welded scene fits exactly", exact.cells.size(), 1000, 0);
    fill(tear, std::vector<int>(tear.skin), nullptr, nullptr, {10, 10});
    Parting opened(tear);
    opened.start();
    opened.gone.at(0) = 1;
    check("the same grids fit after the seam opens", opened.joined().count() <= cardPoints, 1, 0);
  }
  if (want("copies")) {
    auto m = box({}, {1, 1, 1}, {16, 16, 16});
    auto one = solid(m, {});
    fill(one, std::vector<int>(one.skin));
    int n = m.p.size();
    for (int i = 0; i < n; i++)
      m.p.push_back(m.p[i] + V3{3, 0, 0});
    int faces = m.t.size();
    for (int i = 0; i < faces; i++) {
      auto [a, b, c] = m.t[i];
      m.t.push_back({a + n, b + n, c + n});
    }
    auto two = solid(m, {});
    fill(two, std::vector<int>(two.skin));
    check("another body leaves the first cell size alone", two.cells.front().size, one.cells.front().size, 0);
    check("two separate copies have twice the cells", two.cells.size(), 2 * one.cells.size(), 0);
  }
  if (want("interior")) {
    auto m = box({}, {.1, .1, .1}, {1, 1, 1});
    m.p.push_back({.05, .05, .05});
    Scene s = solid(m, {1000, 1e4, .3, 0, .03});
    std::vector<int> inside(s.cloth, -1);
    inside.back() = 0;
    fill(s, std::vector<int>(s.skin), inside.data());
    const auto &points = s.skins.front().points;
    check("interior material point supplies its own body's field", std::count(points.begin(), points.end(), int(m.p.size()) - 1), 1, 0);
  }
  if (want("spin")) {
    Scene s = solid(box({}, {.1, .1, .1}, {1, 1, 1}), {1000, 1e4, .3, 0, .03});
    auto speed = [](V3 p) { return V3{1, 2, 3} + cross(V3{0, 0, 10}, p); };
    std::vector<V3> v;
    for (auto p : s.rest)
      v.push_back(speed(p));
    fill(s, std::vector<int>(s.skin, 0), nullptr, &v);
    check("every cube corner has a velocity", v.size() == s.rest.size() && v.size() > 8, 1, 0);
    double error = 0;
    for (size_t i = 8; i < v.size(); i++)
      error = std::max(error, norm(v[i] - speed(s.rest[i])));
    check("rigid spin inside the skin", error < 1e-9, 1, 0);
  }

  if (want("materials")) {
    Scene s = solid(box({}, {.1, .1, .1}, {1, 1, 1}), {1000, 1e4, .3, 0, .03});
    s.fabrics.push_back(Fabric{});
    s.fabric.assign(s.skin, 1);
    s.fabric.front() = 0;
    int corner = s.sheet[0][0];
    fill(s, std::vector<int>(s.skin, 0));
    Solver::Self q(s, {});
    check("skin corner keeps its first face material", 1 + q.wears[corner], 1, 0);

    // The second material uses just one of the first one's two copies of the origin.
    auto m = box({}, {1, 1, 1}, {1, 1, 1});
    std::vector<int> material(m.t.size());
    m.p.insert(m.p.end(), {{}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}});
    m.t[0][0] = 8;
    m.t.insert(m.t.end(), {{8, 9, 10}, {8, 11, 9}, {8, 10, 11}, {9, 11, 10}});
    material.resize(m.t.size(), 1);
    auto both = solid(m, {});
    both.stuffs.resize(2);
    fill(both, material);
    check("the cube keeps its weld beside another material", both.skins.front().points.size(), 8, 0);
    check("the tetrahedron keeps its own corner", both.skins.back().points.front(), 8, 0);
  }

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
    auto tail = join(ball(.2, 12), box({0, -.004, -.004}, {1, .004, .004}, {40, 1, 1}));
    auto rod = join(tail, far);
    look("two balls on a thin rod", rod, 1, 2 * volume(ball(.2, 12)) + .6 * .008 * .008, 500, 80000);
    // A rod with only one ball can disappear without leaving two pieces.
    for (auto part : {rod, tail}) {
      auto batch = part;
      for (int i = 0; i < 3; i++)
        batch = join(batch, box({2. + 2 * i, 0, 0}, {3. + 2 * i, 1, 1}, {16, 16, 16}));
      auto tight = solid(batch, {});
      tight.cloth = cardPoints - 5000;
      tight.rest.resize(tight.cloth);
      fill(tight, std::vector<int>(tight.skin));
      check("the rod and cubes fit on the card", tight.cloth <= cardPoints, 1, 0);
      check("the rod stays connected", !Fill(part.p, part.t, tight.cells.front().size).loose, 1, 0);
      check("the rod has a cube beneath every skin point", tight.skins.front().points.size(), part.p.size(), 0);
    }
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
