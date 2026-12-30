// SPDX-License-Identifier: MIT OR Apache-2.0
// Two coarse bodies cross each other next to a cloth, at random. The surface that
// contact sees has to be the drawn one, and no edge of it may cross the crease.
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#define private public // Solver::self
#include "../src/cloth.h"
#undef private
#include "../src/solver.cpp"
#include <random>
using namespace cloth;

static size_t gaps(const Shell &s) { // each edge is there and back, or there is one
  std::map<std::pair<int, int>, int> sides;
  for (auto &t : s.tri)
    for (int k = 0; k < 3; k++)
      sides[{t[k], t[(k + 1) % 3]}]++;
  return std::count_if(sides.begin(), sides.end(), [&](auto &q) { return q.second != 1 || !sides.count({q.first.second, q.first.first}); });
}
static void box(std::vector<V3> &point, std::vector<Tri> &tri, V3 low, V3 top) {
  const int m = point.size();
  for (int i = 0; i < 8; i++)
    point.push_back({i & 1 ? top.x : low.x, i & 2 ? top.y : low.y, i & 4 ? top.z : low.z});
  for (Tri t : {Tri{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4}, {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}})
    tri.push_back({m + t[0], m + t[1], m + t[2]});
}

// The twelve sides at such an edge, one or two at a time in any order.
static bool orders() {
  std::vector<V3> p;
  std::vector<Tri> tri;
  box(p, tri, {-2, -2, -.1}, {2, 2, 0}), box(p, tri, {2, -2, 0}, {2.1, 2, 2.5});
  const V3 u{2, -2, 0}, v{2, 2, 0};
  std::vector<int> order;
  for (size_t i = 0; i < tri.size(); i++)
    if (std::any_of(tri[i].begin(), tri[i].end(), [&](int k) { return p[k].x == 2 && p[k].z == 0; }))
      order.push_back(i);
  std::mt19937 rng(3);
  size_t most = 0, open = 0;
  for (int run = 0; run < 20; run++) {
    std::shuffle(order.begin(), order.end(), rng);
    Shell s;
    s.start(p.size(), tri, 0);
    auto near = [&](const Tri &t, double far) {
      V3 q[3];
      double w[4];
      for (int k = 0; k < 3; k++)
        q[k] = s.at(t[k], [&](int i) { return p[i]; });
      for (V3 e : {u, v})
        if (pointTriangle(e, q[0], q[1], q[2], w); norm(q[0] * w[0] + q[1] * w[1] + q[2] * w[2] - e) < far)
          return true;
      for (int k = 0; k < 3; k++)
        if (V3 a = q[k], b = q[(k + 1) % 3]; edgeEdge(a, b, u, v, w), norm(a * w[0] + b * w[1] - u * w[2] - v * w[3]) < far)
          return true;
      return false;
    };
    for (size_t i = 0; i < order.size();) {
      std::vector<int> now;
      for (int k = 1 + rng() % 2; k-- && i < order.size();)
        now.push_back(order[i++]), s.fine[now.back()] = 1;
      s.cut(p, .02, near, now);
    }
    most = std::max(most, s.of.size()), open += gaps(s);
  }
  const bool good = order.size() == 12 && most < 30000 && !open;
  printf("shell: %zu sides at one edge in 20 orders, %zu points at most, %zu gaps %s\n", order.size(), most, open, good ? "pass" : "FAIL");
  return good;
}

// A cloth comes down where a wall stands on the edge of a floor, so that their sides are cut finer one after the other. A side that waits
// follows its neighbour along one edge, and cut later it must not keep those slivers: here that made two million points.
static Scene corner() {
  Scene s;
  const int N = 24;
  for (int i = 0; i <= N; i++)
    for (int j = 0; j <= N; j++)
      s.rest.push_back({3.1 + .47 * i / N, -3 + .47 * j / N, 0});
  s.cloth = s.rest.size();
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      int a = i * (N + 1) + j, b = a + N + 1;
      s.sheet.push_back({a, b, b + 1}), s.sheet.push_back({a, b + 1, a + 1});
    }
  s.grain.assign(s.sheet.size(), {1, 0, 0});
  s.fabrics = {Fabric{}};
  for (auto [low, top] : {std::pair{V3{-3.4, -6.2, -2.05}, V3{3.6, .9, -2}}, std::pair{V3{3.6, -6.2, -2}, V3{3.7, .6, 1.3}}})
    box(s.rest, s.body, low, top);
  return s;
}
static bool room() {
  Scene s = corner();
  Solver::Self e(s, {});
  std::vector<V3> to(s.rest.begin() + e.c, s.rest.end());
  int times = 0;
  size_t open = 0;
  for (int step = 0; step <= 20; step++) {
    for (int i = 0; i < e.c; i++)
      e.x[i] = s.rest[i] + V3{.0013 * step, 0, -1.9 - .0048 * step + .03 * (s.rest[i].x - 3.1) / .47};
    const size_t before = e.shell.tri.size();
    e.refine(to, 0), times += e.shell.tri.size() > before;
    open += gaps(e.shell);
  }
  const bool good = times > 1 && !open && e.shell.of.size() < 100000;
  printf("shell: a wall on the edge of a floor, cut finer %d times, %zu points, %zu gaps %s\n", times, e.shell.of.size(), open, good ? "pass" : "FAIL");
  return good;
}

// A step is done again from a saved state, and the wall stands at another place of the floor than before. The surface that was cut for the first
// place is gone then, with all that was worked out for it. *Before:* its points' places stayed in `lies`, new points took them over, and an edge
// that is measured by a wrong place is halved without end.
static bool back() {
  Scene s = corner();
  Solver q(s, {}), fresh(s, {});
  std::vector<V3> to(s.rest.begin() + s.cloth, s.rest.end());
  std::stringstream was;
  q.save(was);
  auto there = to; // where the wall stands the other time
  for (int k = 8; k < 16; k++)
    there[k].x -= 1.7;
  auto bring = [&](Solver::Self &e, bool other) {
    for (int step = 0; step <= 20; step++) {
      for (int i = 0; i < e.c; i++)
        e.x[i] = s.rest[i] + V3{.0013 * step - (other ? 1.7 : 0), 0, -1.9 - .0048 * step + .03 * (s.rest[i].x - 3.1) / .47};
      e.refine(other ? there : to, 0);
    }
  };
  std::string ended;
  size_t wrong = 0;
  const size_t start = q.self->shell.of.size();
  bring(*q.self, false);
  const size_t first = q.self->shell.of.size();
  q.load(was);
  const bool gone = q.self->shell.of.size() == start;
  try {
    bring(*q.self, true), bring(*fresh.self, true);
  } catch (std::exception &e) {
    ended = e.what();
  }
  // The moved wall encloses this point. An answer cached for its
  // surface must keep the same inside after a trial or a broken link.
  auto inside = [](Solver &solver) { return std::lround(solver.self->wind({1.95, 0, 0})); };
  q.self->settle(there);
  // follow takes the current positions. Commit the moved wall, not just its target.
  std::copy(q.self->goal.begin() + s.cloth, q.self->goal.end(), q.self->x.begin() + s.cloth);
  auto firstSide = inside(q);
  auto undo = q.rollback();
  q.self->settle(to);
  undo();
  auto replaySide = inside(q);
  Solver next(s, {});
  std::vector<int> same(s.cloth);
  std::iota(same.begin(), same.end(), 0);
  next.follow(q, same, {}, std::vector<V3>(s.cloth));
  auto nextSide = inside(next); // settle can rebuild a missing winding
  next.self->settle(there);
  auto settledSide = inside(next);
  if (!firstSide || replaySide != firstSide || nextSide != firstSide || settledSide != firstSide) {
    printf("FAIL shell: winding before trial %ld, replay %ld, rebuild %ld, settled %ld\n", firstSide, replaySide, nextSide, settledSide);
    return false;
  }
  auto &a = q.self->shell, &b = fresh.self->shell;
  for (size_t i = 0; i < std::min(a.lies.size(), a.of.size()); i++)
    wrong += norm(a.lies[i] - a.at(i, [&](int k) { return to[k]; })) > 1e-9;
  const bool good = first > start && gone && ended.empty() && !wrong && a.tri == b.tri && a.of.size() == b.of.size();
  printf("shell: back to a saved state, %zu points for the first place, %zu for the other, %zu without the first, %zu in a wrong place %s%s\n", first, a.of.size(), b.of.size(), wrong, ended.c_str(), good ? "pass" : " FAIL");
  return good;
}

// Whoever presses Esc while a surface is cut doesn't wait for its end.
static bool stops() {
  struct Esc {};
  Scene s = corner();
  Options o;
  int asked = 0;
  o.look = [&] { asked++; throw Esc{}; };
  Solver::Self e(s, o);
  std::vector<V3> to(s.rest.begin() + e.c, s.rest.end());
  for (int i = 0; i < e.c; i++)
    e.x[i] = s.rest[i] + V3{.026, 0, -1.996 + .03 * (s.rest[i].x - 3.1) / .47};
  bool heard = false;
  try {
    e.refine(to, 0);
  } catch (Esc &) {
    heard = true;
  }
  printf("shell: Esc while it is cut %s\n", heard && asked == 1 ? "pass" : "FAIL");
  return heard && asked == 1;
}

// Bodies stand still, and a side of one starts whole again without a new point: the middle of a spoke of its old fan is left on no face, and
// that has to be known although nothing has moved and there are as many points as before. *Before:* the last answer for the same place was taken
// again, with the old connections, and cloth hung on that point.
static bool still() {
  Scene s;
  const int N = 6;
  for (int i = 0; i <= N; i++)
    for (int j = 0; j <= N; j++)
      s.rest.push_back({(i - N / 2) * .01, (j - N / 2) * .01, 0});
  s.cloth = s.rest.size();
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      int a = i * (N + 1) + j, b = a + N + 1;
      s.sheet.push_back({a, b, b + 1}), s.sheet.push_back({a, b + 1, a + 1});
    }
  s.grain.assign(s.sheet.size(), {1, 0, 0}), s.fabrics = {Fabric{}};
  const int m = s.rest.size();
  for (V3 p : {V3{-6.5, 0, 0}, V3{6.5, 0, 0}, V3{0, 6, 0}, V3{0, 0, 4}, V3{-.5, 6, 1.8}, V3{.5, 6, 1.8}})
    s.rest.push_back(p * 1e-3);
  s.body = {{m, m + 1, m + 2}, {m + 1, m, m + 3}, {m + 2, m + 4, m + 5}};
  box(s.rest, s.body, V3{-2.2, 3.8, -2.2} * 1e-3, V3{2.2, 8.2, 2.2} * 1e-3);
  Solver::Self e(s, {});
  std::vector<V3> to(s.rest.begin() + e.c, s.rest.end());
  auto at = [&](Solver::Self &q, double z) {
    for (int i = 0; i < q.c; i++)
      q.x[i] = s.rest[i] + V3{0, 0, z};
    q.refine(to, 0);
  };
  for (int k = 0; k < 6; k++) // until it stays as it is
    at(e, .024); // the large side is more than two cells away, what stands on it isn't
  const size_t points = e.shell.of.size();
  const auto before = e.shell.tri;
  for (int i = e.n - int(e.shell.born.size()); i < e.n; i++) // as if all of them had given way to something
    e.yield[i] = 1, e.held[i] = 0;
  at(e, .012), e.settle(to);
  int off = 0, wrong = 0, loose = 0;
  std::vector<char> skin(e.n);
  for (int f = e.clothFaces; f < int(e.face.size()); f++)
    for (int k : e.face[f])
      skin[k] = 1;
  for (int i = e.c; i < e.n; i++)
    off += !skin[i], wrong += (e.where[i] == 3) == skin[i], loose += !skin[i] && (e.yield[i] > 0 || !e.held[i]);
  // the same again, with nothing remembered
  auto was = e.where;
  auto goal = e.goal;
  e.settled = {}, e.settle(to);
  int differ = 0;
  for (int i = e.c; i < e.n; i++)
    differ += was[i] != e.where[i] || norm(goal[i] - e.goal[i]) > 0;
  // play() clears the host's body holds on a card, even on a point
  // left on no face. Rebuilding the shell cannot change those on undo.
  std::fill(e.held.begin() + e.c, e.held.end(), 0);
  auto held = e.held;
  auto undo = e.rollback();
  e.dress();
  undo();
  if (e.held != held) {
    puts("FAIL shell: a trial changed the restored body holds");
    return false;
  }
  const bool good = points == e.shell.of.size() && before != e.shell.tri && off > 0 && !wrong && !loose && !differ;
  printf("shell: other connections of the same %zu points (%zu), %d of them on no face, %d of those unknown, %d still giving way, %d unlike a new answer %s\n", points, e.shell.of.size(), off, wrong, loose, differ, good ? "pass" : "FAIL");
  return good;
}

int main() {
  // A stationary collision mesh often arrives in a new array each step.
  std::vector<V3> from{{}, {1, 0, 0}, {0, 1, 0}}, to = from;
  int searches = 0;
  auto look = [&](const auto &) { searches++; };
  Solver::Self::eachShape(from, to, look);
  if (searches != 1)
    return printf("%d searches of one stationary shape\n", searches), 1;
  to.back().z += .001;
  Solver::Self::eachShape(from, to, look);
  if (searches != 3)
    return 1;
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(-1, 1);
  double worst = 0;
  int across = 0, on = 0, most = 0, left = 0;
  for (int run = 0; run < 30; run++) {
    Scene s;
    const int N = 20;
    for (int i = 0; i <= N; i++)
      for (int j = 0; j <= N; j++)
        s.rest.push_back({(i - N / 2) * .005, (j - N / 2) * .005, .2});
    s.cloth = s.rest.size();
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++) {
        int a = i * (N + 1) + j, b = a + N + 1;
        s.sheet.push_back({a, b, b + 1}), s.sheet.push_back({a, b + 1, a + 1});
      }
    s.grain.assign(s.sheet.size(), {1, 0, 0});
    s.fabrics = {Fabric{}};
    for (int body = 0; body < 2; body++) { // octahedra with uneven corners
      int m = s.rest.size();
      for (V3 p : {V3{1, 0, 0}, V3{0, 1, 0}, V3{-1, 0, 0}, V3{0, -1, 0}, V3{0, 0, 1}, V3{0, 0, -1}})
        s.rest.push_back(p * .05 + V3{u(rng), u(rng), u(rng)} * .01 + V3{body ? .3 : -.3, 0, 0});
      for (int k = 0; k < 4; k++)
        s.body.push_back({m + k, m + (k + 1) % 4, m + 4}), s.body.push_back({m + (k + 1) % 4, m + k, m + 5});
    }
    Solver::Self e(s, {});
    for (int i = 0; i < e.c; i++)
      e.x[i].z = 0;
    for (int step = 0; step < 5; step++) { // the bodies meet in the middle and move
      std::vector<V3> to(s.rest.begin() + e.c, s.rest.end());
      for (int body = 0; body < 2; body++) {
        V3 by = V3{(body ? -.27 : .27) + .01 * u(rng), .02 * u(rng), .02 * u(rng)};
        for (int i = 0; i < 6; i++)
          to[6 * body + i] += by;
      }
      e.refine(to, 0), e.settle(to);
      for (size_t t = 0; t < e.shell.tri.size(); t++) {
        auto &f = e.shell.drawn[e.shell.from[t]];
        V3 z = unit(cross(to[f[1]] - to[f[0]], to[f[2]] - to[f[0]]));
        for (int k = 0; k < 3; k++) {
          int a = e.c + e.shell.tri[t][k], b = e.c + e.shell.tri[t][(k + 1) % 3];
          V3 p = e.goal[a];
          worst = std::max(worst, std::abs(dot(z, p - to[f[0]])));
          for (int j = 0; j < 3; j++)
            worst = std::max(worst, -dot(unit(cross(z, to[f[(j + 1) % 3]] - to[f[j]])), p - to[f[j]]));
          across += e.where[a] + e.where[b] == 1 && e.shell.fine[e.shell.from[t]];
          on += e.where[a] == 2;
        }
      }
      std::vector<char> skin(e.n);
      for (int f = e.clothFaces; f < int(e.face.size()); f++)
        for (int k : e.face[f])
          skin[k] = 1;
      for (int i = e.c; i < e.n; i++) // a side that started whole again leaves points on no face, and nothing may touch those
        left += (e.where[i] == 3) == skin[i];
      most = std::max<int>(most, e.shell.tri.size());
    }
  }
  const bool stands = room() & orders() & back() & stops() & still();
  bool good = worst < 1e-9 && !across && on && !left;
  printf("shell: off the drawn surface %.2g m, edges across the crease %d, corners on it %d, points left over that count %d, triangles up to %d %s\n",
         worst, across, on, left, most, good ? "pass" : "FAIL");
  return !good || !stands;
}
