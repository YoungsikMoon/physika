// SPDX-License-Identifier: MIT OR Apache-2.0
// When a side of a body is cut anew, a point of the old cut can be left on no face. Then it isn't there: whether it lies where it was or
// somewhere else, the cloth does the same to the last bit, on the processor and on a card. So nobody who goes through points can have
// forgotten to ask. Two places where it once did count: a saved state that is met with more distance around the body, so that room is made
// before anything else, and cloth between two sides that leave it no room just there, by which skin gives way.
#include "../src/cloth.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <sstream>
using namespace cloth;

static int bad = 0;
static void check(bool ok, const char *what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what), bad += !ok; }

// The lists of a saved state in their order, see state() in solver.cpp.
enum { WHO, KEPT, KEPT_BODY, OF, W, TRI, FROM, FINE, BORN, SHAPE, X, V, GOAL };
static std::vector<std::string> lists(const std::string &s) {
  static const int64_t size[] = {4, 12, 4, 12, 24, 12, 4, 1, 8, 24, 24, 24, 24};
  std::vector<std::string> r;
  size_t at = 0;
  for (int64_t each : size) {
    int64_t m;
    std::memcpy(&m, s.data() + at, 8), at += 8;
    r.push_back(s.substr(at, m * each)), at += m * each;
  }
  r.push_back(s.substr(at));
  return r;
}
static std::string whole(const std::vector<std::string> &l) {
  static const int64_t size[] = {4, 12, 4, 12, 24, 12, 4, 1, 8, 24, 24, 24, 24};
  std::string s;
  for (size_t k = 0; k + 1 < l.size(); k++) {
    const int64_t m = l[k].size() / size[k];
    s.append((const char *)&m, 8), s += l[k];
  }
  return s + l.back();
}

static void box(Scene &s, V3 low, V3 top) {
  const int m = s.rest.size();
  for (int i = 0; i < 8; i++)
    s.rest.push_back({i & 1 ? top.x : low.x, i & 2 ? top.y : low.y, i & 4 ? top.z : low.z});
  for (Tri t : {Tri{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4}, {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}})
    s.body.push_back({m + t[0], m + t[1], m + t[2]});
}

static void on(int card, const char *name) {
  Scene s;
  const int N = 6;
  for (int i = 0; i <= N; i++)
    for (int j = 0; j <= N; j++)
      s.rest.push_back({(i - N / 2) * .01, (j - N / 2) * .01, .024});
  s.cloth = s.rest.size();
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      int a = i * (N + 1) + j, b = a + N + 1;
      s.sheet.push_back({a, b, b + 1}), s.sheet.push_back({a, b + 1, a + 1});
    }
  s.grain.assign(s.sheet.size(), {1, 0, 0}), s.fabrics = {Fabric{}}, s.gravity = {};
  // A side, one that stands on its long edge, and a small one in a box at its corner: those are near enough to be cut before it is. All that
  // follows is below, where nothing but the side itself is close.
  const int m = s.rest.size();
  for (V3 p : {V3{-6.5, 0, 0}, V3{6.5, 0, 0}, V3{0, 6, 0}, V3{0, 0, 4}, V3{-.5, 6, 1.8}, V3{.5, 6, 1.8}})
    s.rest.push_back(p * 1e-3);
  s.body = {{m, m + 1, m + 2}, {m + 1, m, m + 3}, {m + 2, m + 4, m + 5}};
  box(s, V3{-2.2, 3.8, -.3} * 1e-3, V3{2.2, 8.2, 2.2} * 1e-3);
  const int roof = s.rest.size(); // its ridge runs right under that point, and slantwise, so that no other point of the side is as near to it
  for (double x : {-.03, .03})
    for (V3 p : {V3{x, .003 + x, -.06}, V3{x + .007, x - .004, -.07}, V3{x - .007, x + .01, -.07}})
      s.rest.push_back(p);
  for (Tri t : {Tri{0, 1, 2}, {3, 5, 4}, {0, 3, 4}, {0, 4, 1}, {0, 2, 5}, {0, 5, 3}, {1, 4, 5}, {1, 5, 2}})
    s.body.push_back({roof + t[0], roof + t[1], roof + t[2]});
  Options o;
  o.card = card;
  auto to = s.rest;
  auto state = [](const Solver &q) {
    std::stringstream out;
    q.save(out);
    return out.str();
  };
  auto take = [](Solver &q, const std::string &from) {
    std::stringstream in(from);
    q.load(in);
  };
  Solver a(s, o);
  if (const char *why = card ? a.beyond() : nullptr)
    return void(printf("     no card: %s\n", why));
  for (int k = 0; k < 4; k++)
    a.step(1e-4, to);
  auto l = lists(state(a));
  const size_t points = l[OF].size() / 12;
  for (int i = 0; i < s.cloth; i++) { // down to where the side is near enough, too
    V3 &x = ((V3 *)l[X].data())[i];
    x.z = .012, ((V3 *)l[V].data())[i] = {};
  }
  take(a, whole(l)), a.step(1e-4, to);
  l = lists(state(a));
  std::vector<char> skin(l[OF].size() / 12);
  for (size_t t = 0; t < l[TRI].size() / 4; t++)
    skin[((int *)l[TRI].data())[t]] = 1;
  std::vector<int> off;
  for (size_t i = to.size() - s.cloth; i < skin.size(); i++)
    if (!skin[i])
      off.push_back(i);
  printf("     %s: %zu points, then %zu, %zu of them on no face\n", name, points, skin.size(), off.size());
  check(points == skin.size() && off.size() == 1, "a point is left on no face, and none has come for it");
  if (off.empty())
    return;
  // The cloth somewhere, and one state with the point where it is, one with it at a corner of the side.
  auto both = [&](auto where, double thickness, int steps, double up, const char *what) {
    for (int i = 0; i < s.cloth; i++)
      ((V3 *)l[X].data())[i] = where(i / (N + 1) - N / 2, i % (N + 1) - N / 2), ((V3 *)l[V].data())[i] = {};
    auto there = l;
    for (int k : off) {
      const std::array<int, 3> of{0, -1, -1};
      const std::array<double, 3> w{1, 0, 0};
      std::memcpy(there[OF].data() + 12 * k, of.data(), 12), std::memcpy(there[W].data() + 24 * k, w.data(), 24);
      for (int list : {X, GOAL})
        ((V3 *)there[list].data())[s.cloth + k] = to[m];
    }
    auto scene = s;
    scene.bodyThickness = thickness;
    Solver q(scene, o), p(scene, o);
    take(q, whole(l)), take(p, whole(there));
    int differ = 0, first = 0, unsolved = 0, soft = 0;
    double moved = 0, apart = 0;
    const auto start = q.position();
    auto goal = to;
    for (int k = 1; k <= steps; k++) {
      for (int j = roof; j < roof + 6; j++)
        goal[j].z = to[j].z + (.06 + up) * std::min(1., 1.5 * k / steps);
      Report r = q.step(1 / 96., goal), g = p.step(1 / 96., goal);
      unsolved += !r.solved || r.unfinished, soft += r.soft;
      bool same = r.soft == g.soft && r.solved == g.solved;
      for (int i = 0; i < s.cloth; i++) {
        const V3 u = q.position()[i], v = p.position()[i];
        same &= !std::memcmp(&u, &v, sizeof u), apart = std::max(apart, norm(u - v)), moved = std::max(moved, norm(u - start[i]));
      }
      differ += !same, first = !same && !first ? k : first;
    }
    printf("     %s: %d steps, the cloth went %.2f mm, %d times skin gave way, %d not solved, %d steps differ, the first is %d, by %.2g mm at most\n", name, steps, 1e3 * moved, soft, unsolved, differ, first, 1e3 * apart);
    check(moved > 1e-5 && !differ, what);
  };
  // Flat cloth: where its first point is, how it slopes, how high it is under that point. These are what differed most of some hundred
  // tried at random. Slopes along both sides: with one alone a real edge there pushes the same corners just as far.
  auto flat = [](double x, double y, double along, double across, double z) {
    return [=](int i, int j) { return V3{x + .01 * i, y + .01 * j, z + along * (x + .01 * i) + across * (y + .01 * j - .003)}; };
  };
  const char *room = "met with more distance, the cloth goes as if the point weren't there", *tight = "nor does it count where cloth has least room";
  both(flat(.00211, .00624, .637, -.849, -.00075), .00665, 1, -.06, room);
  both(flat(.00636, .00355, -.791, -.324, -.00046), .0091, 1, -.06, room);
  both(flat(.00231, .00578, .015, -.635, -.00059), .00414, 1, -.06, room);
  both(flat(.00091, .00967, -.094, -.005, -.00172), .00331, 6, -.00039, tight);
  both(flat(.0014, .00804, -.011, -.009, -.00143), .00387, 6, -.00049, tight);
  both(flat(.00264, .00941, .02, -.015, -.00196), .0023, 6, -.00091, tight);
}

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 1024);
  on(0, "processor");
  try {
    on(1, "card");
  } catch (std::exception &e) {
    printf("     no card: %s\n", e.what());
  }
  puts(bad ? "FAIL" : "pass");
  return bad != 0;
}
