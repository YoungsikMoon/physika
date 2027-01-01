// SPDX-License-Identifier: MIT OR Apache-2.0
// Hair on the processor, and the C interface.
#include "lanes.h"
#define ADD(p, v) __atomic_fetch_add(p, v, __ATOMIC_RELAXED)
#define ADD2(p, a, b) (ADD(p, a), ADD((p) + 1, b))
#include "groomed.h"
#include "../gate.h"
#ifdef CARD
#ifdef __APPLE__
#include "../card/apple.h"
#else
#include "../card/cuda.h"
#endif
#endif
#include <chrono>
#include <map>
#include <memory>
#include <string>

using namespace hair;
using cloth::Team;
extern "C" void cloth_wrong(const char *); // api.cpp: what cloth_error says

namespace { class OnCard; }
struct hair_solver {
  std::unique_ptr<Groomed> g;
  std::vector<Floats> before; // reusable frame rollback storage on the processor
  std::vector<double> drawn; // ordered guide points, before the roots move and the solver packs its rows
  std::shared_ptr<OnCard> card; // none: the processor
  std::string device = "cpu";
  std::unique_ptr<Team> team;
  int steps;
  int (*go_on)(void *);
  void *user;
};

namespace {
struct Stopped {};
constexpr float FULL = .01f; // hair and fur as they hang fill 1 to 5 hundredths
struct Did { int64_t unsolved = 0, rounds = 0; int through = 0, turns = 0, caught = 0, who = 0; }; // who: one of those caught, by its place here, and one more

class Processor {
  Groomed &g;
  World &w;
  struct Grid { int x, y, z; F3 low; float dx; } original;
  std::optional<Bins> previous;
  std::vector<int> sum;
  std::vector<float> cell;

public:
  explicit Processor(Groomed &g) : g(g), w(g.w), original{w.bx, w.by, w.bz, w.blow, w.bdx} {}

  void restore() {
    if (previous) g.bins = std::move(*previous), previous.reset();
    w.bx = original.x, w.by = original.y, w.bz = original.z;
    w.blow = original.low, w.bdx = original.dx;
    g.see();
  }

  int cells() const { return w.nx * w.ny * w.nz; }
  void bounds(double seconds, int steps) {
    g.see();
    F3 middle; M3<float> facing;
    g.face(0, middle, facing);
    int tasks = std::max(1, w.blocks / 64 + 1);
    std::vector<std::pair<F3, F3>> box(tasks);
    std::vector<float> fast(tasks, 0);
    F3 mv = f3((g.fit[1].middle - g.fit[0].middle) * (1 / seconds));
    deal(tasks, 1, [&](int64_t t) {
      F3 lo{FLT_MAX, FLT_MAX, FLT_MAX}, hi = lo * -1.f;
      for (int h = (int)t * 64 * w.lanes; h < std::min(w.hairs, (int)(t + 1) * 64 * w.lanes); h++)
        for (int i = 0; i < w.count[h]; i++) {
          F3 y = facing * (get(w.x, w, h, i) - middle), v = get(w.v, w, h, i) - mv;
          for (int c = 0; c < 3; c++) (&lo.x)[c] = std::min((&lo.x)[c], (&y.x)[c]), (&hi.x)[c] = std::max((&hi.x)[c], (&y.x)[c]);
          fast[t] = std::max(fast[t], dot(v, v));
        }
      box[t] = {lo, hi};
    });
    F3 lo = box[0].first, hi = box[0].second;
    float v = 0;
    for (int t = 0; t < tasks; t++) {
      for (int c = 0; c < 3; c++) (&lo.x)[c] = std::min((&lo.x)[c], (&box[t].first.x)[c]), (&hi.x)[c] = std::max((&hi.x)[c], (&box[t].second.x)[c]);
      v = std::max(v, fast[t]);
    }
    float more = std::min(.5f, (std::sqrt(v) + 1) * (float)seconds) + 3 * w.gap;
    g.lattice(lo - F3{more, more, more}, hi + F3{more, more, more}, steps);
    g.see();
  }
  bool part(int steps, int i) { // before step i: are there new lists?
    if (i % g.each) return false;
    bool fresh = g.lists((float)i / steps, std::min(1.f, float(i + g.each) / steps), previous);
    g.see();
    return fresh;
  }
  void own() { // room for the volume here
    sum.resize(gridWords(w) * (size_t)cells()), cell.resize(CELL * (size_t)cells());
    w.sum = sum.data(), w.cell = cell.data();
  }
  void volume() {
    deal(w.nz, 1, [&](int64_t k) { std::memset(sum.data() + SUMS * (size_t)k * w.nx * w.ny, 0, 4 * SUMS * (size_t)w.nx * w.ny); });
    if (w.graded) {
      std::fill(sum.begin() + size_t(SUMS) * cells(), sum.end(), 0);
      deal(w.hairs, 32, [&](int64_t h) { lay(w, (int)h, true); });
    }
    deal(w.hairs, 32, [&](int64_t h) { lay(w, (int)h); });
    deal(w.nz, 1, [&](int64_t k) { settlePlane(w, (int)k); });
    deal(w.nz, 1, [&](int64_t k) { for (int c = (int)k * w.nx * w.ny; c < (k + 1) * w.nx * w.ny; c++) push(w, c); });
  }
  void time(double seconds, int steps, int i) {
    w.h = (float)(seconds / steps), w.at0 = (float)i / steps, w.at1 = (float)(i + 1) / steps;
    g.face(w.at0, w.middle0, w.facing0), g.face(w.at1, w.middle, w.facing);
  }
  float mean() const { // of the share of room that hair is used to
    double all = 0, length = 0;
    for (int h = 0; h < w.hairs; h++)
      for (int j = 1; j < w.count[h]; j++) { int p = place(w, h, j); all += double(w.usual[p]) * w.length[p], length += w.length[p]; }
    return float(all / length);
  }
  // A short chord through a curved scalp need not point out. Use the clearest
  // separation from this piece along the guide until it leaves contact range.
  int scalp(int h, Skin s) {
    int piece = w.rim[s.face] >> 4;
    float side = 0;
    for (int j = 1; j < w.count[h]; j++) {
      F3 x = get(w.x, w, h, j);
      Skin next;
      bool near = skin(w, x, x, -1, next, nullptr, nullptr, nullptr, piece);
      if (near) s = next;
      F3 a = corner_(w, s.face, 0), b = corner_(w, s.face, 1), c = corner_(w, s.face, 2);
      float d = dot(towards(cross(b - a, c - a)), x - a);
      // Once the guide passes the rim it can return on the back without crossing.
      if (pastRim(w.rim[s.face], nearest(x, a, b, c))) {
        if (!side) side = d;
        break;
      }
      if (std::abs(d) > std::abs(side)) side = d;
      if (!near || std::abs(side) >= w.reach) break;
    }
    return 2 * piece + (side < 0);
  }
  // What the drawn groom fills, so that it doesn't push as it lies, and how close it lies to bodies.
  void start() {
    bounds(1. / 24, 1), own(), part(1, 0);
    time(1. / 384, 1, 0);
    deal(w.bodies, 4096, [&](int64_t t) { pose(w, (int)t); });
    // The volume counts in whole numbers: a thin fibre in a large cell would be none. It is made thicker for as long as the shares are measured.
    double room = 0, places = 0;
    for (int h = 0; h < w.hairs; h++)
      for (int j = 1; j < w.count[h]; j++) { int p = place(w, h, j); room += double(w.room[p]) * w.spots[p], places += w.spots[p]; }
    double thick = std::max(1., .001 * places / room);
    for (auto &r : g.a.room) r = float(r * thick);
    for (int again = 0; again < 8; again++) {
      volume();
      deal(w.hairs, 32, [&](int64_t h) {
        for (int j = 1; j < w.count[h]; j++) {
          int p = place(w, (int)h, j);
          float share_ = 0, more = 0;
          F3 a = get(w.x, w, (int)h, j - 1), b = get(w.x, w, (int)h, j);
          for (int k = 0; k < w.spots[p]; k++) {
            int c; float f[3], t = (k + .5f) / w.spots[p];
            if (!eight(w, a * (1 - t) + b * t, &c, f)) continue;
            for (int e = 0; e < 8; e++) {
              const float *q = w.cell + CELL * (c + corner(w, e));
              float o[MOMENTS];
              if (again) { int n = c + corner(w, e); soft(w, n % w.nx, n / w.nx % w.ny, n / w.nx / w.ny, o), more = std::max(more, o[0] / std::max(o[4] / std::max(o[0], 1e-9f), 1e-9f)); }
              share_ = std::max(share_, q[6]);
            }
          }
          w.usual[p] = again ? w.usual[p] * std::max(1.f, more) : share_;
        }
      });
      if (!again) w.common = std::max(1e-9f, mean());
    }
    // Far fewer hairs are drawn than grow. What is drawn stands for hair that fills at least FULL of the room that the groom takes.
    float share = mean(), more = std::max(1.f, float(FULL / (share / thick))) / float(thick);
    w.common = share * more;
    for (auto &r : g.a.room) r *= more;
    for (auto &u : g.a.usual) u *= 1.02f * more;
    deal(w.hairs, 32, [&](int64_t h) {
      F3 r = get(w.x, w, (int)h, 0);
      Skin s;
      bool onSkin = skin(w, r, r, -1, s, nullptr, nullptr, nullptr) && std::abs(s.far) < .00025f;
      if (onSkin) g.a.own[h] = (w.rim[s.face] & 8) ? scalp((int)h, s) : 2 * (w.rim[s.face] >> 4);
      for (int j = 1; j < w.count[h]; j++) {
        int p = place(w, (int)h, j);
        F3 a = get(w.x, w, (int)h, j - 1), b = get(w.x, w, (int)h, j);
        for (int k = 0; k < w.touchN[p]; k++) {
          float t = share_of(j, k, w.touchN[p]), *q = w.place + TOUCH * (w.touch[p] + k);
          Skin s;
          bool near = skin(w, a * (1 - t) + b * t, a * (1 - t) + b * t, w.own[h], s, nullptr, nullptr, nullptr);
          q[15] = -1, q[3] = -1e30f, q[4] = 0, q[5] = near ? std::clamp(s.far, .1f * w.gap, w.gap) : w.gap;
        }
      }
      w.clear[h] = outside(w, (int)h);
      // Let an attached root lean away from an obstruction at setup. A free-standing bristle keeps its prescribed direction.
      if (!w.law[h].rootCondition && onSkin && !w.clear[h]) lean(w, (int)h, above(w, (int)h, false));
    });
  }
  // Contact keeps hair out, the guard sees to it: whether it does so at every step or at some makes no difference to what it can mend, as it asks where a hair
  // comes from and not where it was. The last of a call has to be right.
  static bool guards(int i, int steps) { return i % 4 == 3 || i == steps - 1; }
  void way(int h, bool solved) { // whether a wall is in the way of a hair
    int a = w.touch[place(w, h, 1)], p = place(w, h, w.count[h] - 1), z = w.touch[p] + w.touchN[p];
    for (int i = a + 1; i < z; i++) {
      // Before the solve the samples are still at the places just checked.
      // The first interval starts at a lifted root and needs its own test.
      const float *q = w.place + TOUCH * i;
      if (!solved && i > a + 1 && q[4] > 0 && q[4 - TOUCH] > 0) continue;
      if (meets(w, i, solved)) { w.mark[h] |= BLOCKED; break; }
    }
  }
  bool mixed(int b) const {
    int first = b * w.lanes, end = std::min(w.hairs, first + w.lanes);
    for (int i = first + 1; i < end; i++)
      if (w.law[first].rootCondition != w.law[i].rootCondition) return true;
    return false;
  }
  Did run(double seconds, int steps, int (*go_on)(void *), void *user) {
    bounds(seconds, steps), own();
    Did did;
    std::vector<int> rounds(w.blocks), bad(w.blocks), turns(w.blocks);
    for (int i = 0; i < steps; i++) {
      if (go_on && !go_on(user)) throw Stopped{};
      time(seconds, steps, i), part(steps, i);
      deal(w.bodies, 4096, [&](int64_t t) { pose(w, (int)t); });
      // The first active equation depends on the root condition. Only a block
      // containing different conditions needs a separate sweep for each lane.
      deal(w.blocks, 4, [&](int64_t b) {
        if (mixed((int)b)) {
          for (int l = 0; l < w.lanes && b * w.lanes + l < w.hairs; l++)
            begin(w, moves<float>(w, (int)b, l, w.lanes));
        } else begin(w, moves<F8>(w, (int)b, 0, 1));
      });
      volume();
      deal(w.blocks, 1, [&](int64_t b) {
        int from = (int)b * w.lanes, to = std::min(w.hairs, from + w.lanes);
        for (int h = from; h < to; h++) {
          meet(w, h);
          int a = w.touch[place(w, h, 1)], z = place(w, h, w.count[h] - 1);
          for (int i = a; i < w.touch[z] + w.touchN[z]; i++) touch(w, i);
          way(h, false), side(w, h);
        }
        rounds[b] = bad[b] = 0;
        if (mixed((int)b)) {
          for (int h = from; h < to; h++) {
            auto m = moves<float>(w, (int)b, h - from, w.lanes);
            float far, part = 0;
            int k = 0;
            do weigh(w, h), far = sweep(m.s, w.h, m.loss, part);
            while (another(++k, far, w.enough));
            finish(w, m, far);
            rounds[b] += k;
            bad[b] += !(far < w.enough);
          }
        } else {
          auto m = moves<F8>(w, (int)b, 0, 1);
          F8 far = {}, part = {}, active = F8{} + 1;
          for (int k = 1, left = to - from; left; k++) {
            rounds[b] += left;
            for (int h = from; h < to; h++) if (active[h - from]) weigh(w, h);
            F8 next = sweep(m.s, F8{} + w.h, m.loss, part, active);
            far = pick(active > 0, next, far);
            left = 0;
            for (int l = 0; l < to - from; l++) {
              active[l] = another(k, far[l], w.enough);
              if (active[l]) left++;
            }
          }
          finish(w, m, far);
          for (int l = 0; l < to - from; l++) bad[b] += !(far[l] < w.enough);
        }
        if (guards(i, steps)) for (int h = from; h < to; h++) way(h, true), turns[b] += guard(w, h);
      });
      g.check(w.x, i, steps);
      for (int b = 0; b < w.blocks; b++) did.rounds += rounds[b], did.unsolved += bad[b];
    }
    std::vector<int> in(w.hairs, 0);
    deal(w.hairs, 32, [&](int64_t h) {
      in[h] = insidePoints(w, (int)h);
    });
    for (int h = 0; h < w.hairs; h++) if (w.mark[h] & CAUGHT) did.caught++, did.who = h + 1;
    did.turns = std::accumulate(turns.begin(), turns.end(), 0);
    did.through = std::accumulate(in.begin(), in.end(), 0);
    if (go_on && !go_on(user)) throw Stopped{};
    return did;
  }
};

#ifdef CARD
// The same on a card: what a step needs lies there, the processor prepares each call and reads places and speeds back.
class OnCard {
  Groomed &g;
  card::Card gpu;
  struct Held { card::Ptr at = 0; size_t bytes = 0; };
  std::map<const void *, Held> held;
  Held sum, cell, tally, spare[10];
  bool dealt = false, listed = false;

  void store(Held &h, size_t bytes) {
    if (h.bytes >= bytes) return;
    gpu.free(h.at);
    h = {}; // if allocation fails the next call must ask again
    size_t room = bytes * 5 / 4;
    h = {gpu.room(room), room};
  }
  template <class V, class P> void give(const V &v, P &to, bool fill = true) {
    auto &h = held[&v];
    size_t bytes = v.size() * sizeof(v[0]);
    store(h, bytes);
    if (fill) gpu.up(h.at, v.data(), bytes);
    to = (P)h.at;
  }
  World view(bool all) {
    World w = g.w;
    auto &a = g.a;
    give(a.law, w.law, all), give(a.loss, w.loss, all);
    give(a.off, w.off, all), give(a.count, w.count, all), give(a.countf, w.countf, all), give(a.length, w.length, all), give(a.weight, w.weight, all), give(a.mass, w.mass, all);
    give(a.bend, w.bend, all), give(a.rest, w.rest, all), give(a.stay, w.stay, all), give(a.home, w.home, all), give(a.touch, w.touch, all), give(a.touchN, w.touchN, all), give(a.of, w.of, all);
    give(a.spots, w.spots, all), give(a.room, w.room, all), give(a.usual, w.usual, all), give(a.skin, w.skin, all), give(a.own, w.own, all), give(a.mark, w.mark, all), give(a.tri, w.tri, all), give(a.rim, w.rim, all);
    give(a.x, w.x, all), give(a.v, w.v, all), give(a.q, w.q, all), give(a.spin, w.spin, all), give(a.pull, w.pull, all), give(a.place, w.place, all), give(a.near, w.near, all), give(a.clear, w.clear, all), give(a.lean, w.lean, all);
    give(a.face, w.face, false), give(a.old, w.old, false), give(a.was, w.was, false), give(a.target, w.target, false), give(a.force, w.force, false), give(a.firm, w.firm, false);
    give(a.grip, w.grip, false), give(a.shear, w.shear, all), give(a.trial, w.trial, false), give(a.work, w.work, false), give(a.slow, w.slow, false), give(a.slope, w.slope, false);
    if (!a.spring.empty()) give(a.spring, w.spring), give(a.springFirst, w.springFirst);
    give(a.field, w.field), give(a.breeze, w.breeze), give(a.root[0], w.root0), give(a.root[1], w.root1), give(a.turn[0], w.turn0), give(a.turn[1], w.turn1);
    give(a.body[0], w.body0), give(a.body[1], w.body1);
    return w;
  }
  std::vector<Floats *> moving() { return {&g.a.x, &g.a.v, &g.a.q, &g.a.spin, &g.a.pull, &g.a.place, &g.a.near, &g.a.clear, &g.a.lean, &g.a.shear}; }
  void copy(bool back) {
#ifndef __APPLE__
    int k = 0;
    for (auto *p : live) {
      auto &h = held[p];
      auto &s = spare[k++];
      size_t n = p->size();
      store(s, 4 * n);
      gpu.launch("keep_", int((n + 255) / 256), 256, back ? h.at : s.at, back ? s.at : h.at, (unsigned long long)n);
    }
#endif
  }
  const std::vector<Floats *> live = moving(); // allocate once, never while recovering
  Did frame(Processor &here, double seconds, int steps, int (*go_on)(void *), void *user) {
    card::Card::Turn turn(gpu);
    here.bounds(seconds, steps);
    World w = view(!dealt);
    dealt = true;
    // In a mixed groom the grid also holds a scale and a stiffness sum per cell.
    const size_t cells = here.cells(), words = gridWords(w) * cells;
    store(sum, 4 * words), store(cell, 4 * CELL * cells), store(tally, 64);
    w.sum = (int *)sum.at, w.cell = (float *)cell.at, w.tally = (int *)tally.at;
#ifndef __APPLE__
    copy(false);
#endif
    try {
      gpu.zero(tally.at, 16);
#ifdef __APPLE__
      // As for cloth: one buffer ahead, then wait for the previous one. Split large grids and grooms too.
      auto send = [&] {
        long sent = gpu.send();
        gpu.wait(sent - 1);
      };
      auto launch = [&](const char *name, int items, int chunk, bool solved = false) {
        for (int i = 0; i < items; i += chunk) {
          Dispatch args{w, i, solved};
          gpu.dispatch(name, (std::min(chunk, items - i) + 255) / 256, &args, sizeof args);
          if (gpu.collected() >= gpu.piece || items > chunk) send();
        }
      };
      // A single dispatch can be too long in dense collision bins. After
      // again(), send one group of guides at a time. Keep whole groups so
      // rounded-up threads never run the start of the next chunk twice.
      auto each = [&](const char *name) { launch(name, w.hairs, gpu.piece == 1 ? 256 : 2048); };
      const bool retrying = gpu.piece == 1;
      constexpr int smallGrid = 4096;
      auto run = [&](const char *name, int items, auto... a) { launch(name, items, retrying ? smallGrid : 65536, a...); };
      auto clear = [&] {
        size_t chunk = retrying ? 16 * smallGrid : words; // fill clears 16 words per thread
        for (size_t i = 0; i < words; i += chunk) {
          gpu.clear(sum.at + i * sizeof(int), std::min(chunk, words - i), tally.at + 6 * sizeof(int)); // unused word stays zero
          if (gpu.collected() >= gpu.piece) send();
        }
      };
#else
      int some = w.lanes * 4;
      auto each = [&](const char *name) { gpu.launch(name, (w.hairs + some - 1) / some, some, w); };
      auto run = [&](const char *name, int items, auto... a) { gpu.run(name, items, w, a...); };
      auto clear = [&] { gpu.zero(sum.at, words); };
#endif
      for (int i = 0; i < steps; i++) {
        if (go_on && !go_on(user)) throw Stopped{};
        if (i && !g.limits.empty()) {
          g.trial.resize(g.a.x.size());
          gpu.down(g.trial.data(), held[&g.a.x].at, 4 * g.trial.size());
          g.check(g.trial.data(), i-1, steps);
        }
        here.time(seconds, steps, i);
        auto &s = g.w;
        w.h = s.h, w.at0 = s.at0, w.at1 = s.at1, w.middle0 = s.middle0, w.facing0 = s.facing0, w.middle = s.middle, w.facing = s.facing;
        bool fresh = here.part(steps, i);
        if (fresh || !listed || !i) {
          bool fill = !listed || fresh;
          give(g.bins.binFirst, w.binFirst, fill), give(g.bins.binTri, w.binTri, fill), listed = true;
          w.bx = s.bx, w.by = s.by, w.bz = s.bz, w.blow = s.blow, w.bdx = s.bdx;
        }
        clear();
        each("begin_"), each("lay_"), run("settle_", (int)cells), run("push_", (int)cells), each("meet_");
        run("pose_", w.bodies), run("touch_", w.touches), run("meets_", w.touches, false), each("side_"), each("solve_");
        if (here.guards(i, steps)) run("meets_", w.touches, true), each("guard_");
      }
      if (!g.limits.empty()) {
        g.trial.resize(g.a.x.size());
        gpu.down(g.trial.data(), held[&g.a.x].at, 4 * g.trial.size());
        g.check(g.trial.data(), steps-1, steps);
      }
      each("look_");
      int told[ROUND_HIGH + 1];
      gpu.down(told, tally.at, sizeof told);
      if (go_on && !go_on(user)) throw Stopped{};
#ifdef __APPLE__
      // Shared memory: keep the last complete frame on the host until this one has succeeded.
      const float *x = (const float *)gpu.at(held.at(&g.a.x).at);
      for (size_t i = 0; i < g.a.x.size(); i++)
        if (!std::isfinite(x[i])) throw std::runtime_error("The hair can't be solved: a place is no longer a number.");
      fetch();
#else
      gpu.down(g.a.x.data(), held[&g.a.x].at, 4 * g.a.x.size()), gpu.down(g.a.v.data(), held[&g.a.v].at, 4 * g.a.v.size());
      for (float f : g.a.x) if (!std::isfinite(f)) throw std::runtime_error("The hair can't be solved: a place is no longer a number.");
#endif
      return {told[1], totalRounds(told), told[2], told[3], told[4], told[5]};
    } catch (...) {
#ifdef __APPLE__
      changed();
      // A failure while draining earlier work must not turn cancellation into a retry.
      try { gpu.wait(); }
      catch (card::Ended &) { gpu.again(); }
#else
      listed = false, copy(true), gpu.wait();
#endif
      throw;
    }
  }
public:
  OnCard(Groomed &g, int which, const std::function<void()> &look) : g(g) {
#ifdef __APPLE__
    gpu.start(which, look);
#else
    gpu.start(which, look, hair_kernels);
#endif
  }
  Did run(Processor &here, double seconds, int steps, int (*go_on)(void *), void *user) {
#ifdef __APPLE__
    gpu.longest_ms = 0;
    for (int attempt = 0;; attempt++) {
      try {
        return frame(here, seconds, steps, go_on, user);
      } catch (card::Ended &) {
        changed();
        here.restore();
        gpu.again(); // fresh queue, one dispatch at a time, including on the next call after a failure
        if (attempt) throw;
      }
    }
#else
    return frame(here, seconds, steps, go_on, user);
#endif
  }
  void fetch() { // all that moves, for a saved state
    if (!dealt) return;
    card::Card::Turn turn(gpu);
    for (auto *p : live) gpu.down(p->data(), held[p].at, 4 * p->size());
  }
  void changed() { dealt = listed = false; }
#ifdef __APPLE__
  double longest() const { return gpu.longest_ms; }
#endif
};
#endif

template <class T> T whole(const T *p, const char *what) {
  T a{};
  if (!p || p->size < sizeof(size_t) || p->size > 4096) throw std::runtime_error(std::string(what) + ": size isn't set");
  for (size_t i = sizeof(T); i < p->size; i++) if (((const char *)p)[i]) throw std::runtime_error(std::string(what) + ": asks for something that this version doesn't have");
  std::memcpy(&a, p, std::min(p->size, sizeof(T)));
  return a;
}
void finite(const double *p, size_t n, const char *what, double least = -1e300) {
  for (size_t i = 0; p && i < n; i++)
    if (!(p[i] >= least && p[i] < 1e300)) throw std::runtime_error(std::string(what) + (std::isfinite(p[i]) ? " is too small" : " is not a number"));
}
template <class F> int guarded(F f) {
  try { f(); return CLOTH_OK; }
  catch (Stopped) { cloth_wrong("stopped"); return CLOTH_STOPPED; }
  catch (std::bad_alloc &) { cloth_wrong("not enough memory"); }
  catch (std::exception &e) { cloth_wrong(e.what()); }
  catch (...) { cloth_wrong("unknown error"); }
  return CLOTH_FAILED;
}
// Contact and nearest-face caches address the oriented triangles by index.
constexpr uint64_t hairLayout = 0x5048594841495208ULL; // PHYHAIR, format 8
std::vector<Floats *> state(Arrays &a) {
  return {&a.x, &a.v, &a.q, &a.spin, &a.pull, &a.place, &a.near, &a.clear, &a.lean, &a.shear, &a.root[1], &a.turn[1], &a.body[1]};
}
} // namespace

hair_solver *hair_new(const hair_scene *scene, const hair_options *options) {
  Outside while_;
  std::unique_ptr<hair_solver> s;
  return guarded([&] {
    s = std::make_unique<hair_solver>();
    auto c = whole(scene, "scene");
    auto o = options ? whole(options, "options") : hair_options{};
    if (c.root_condition < 0 || c.root_condition > 3)
      throw std::runtime_error("root_condition must specify groom, free, pinned or clamped");
    if (c.hairs < 1 || !c.first || !c.point) throw std::runtime_error("There is no hair.");
    if (c.first[0] != 0 || c.first[c.hairs] != c.points) throw std::runtime_error("first: has to go from 0 to the number of points");
    for (int h = 0; h < c.hairs; h++) if (c.first[h + 1] - c.first[h] < 2 || c.first[h + 1] - c.first[h] > 4096) throw std::runtime_error("A hair needs two points at least and 4096 at most.");
    finite(c.point, 3 * (size_t)c.points, "point"), finite(c.body, 3 * (size_t)c.body_points, "body");
    finite(c.thick, c.points, "thick", 1e-3), finite(c.stands_for, c.hairs, "stands_for", 0), finite(c.stay, c.points, "stay", 0);
    for (int h = 0; h < c.hairs; h++) {
      if (c.conditions && (c.conditions[h] < 0 || c.conditions[h] > 3))
        throw std::runtime_error("conditions: choose groom, free, pinned or clamped for every hair");
      const auto &f = c.fibres ? c.fibres[h] : c.fibre;
      double fast = (f.young ? f.young : 4e9) / (f.density ? f.density : 1300);
      if (!(fast >= FLT_MIN && fast <= FLT_MAX)) throw std::runtime_error("fibre: check Young's modulus and density");
      if (!(f.diameter > 1e-6 && f.diameter < .1)) throw std::runtime_error("fibre: a diameter in metres is needed");
      for (double x : {f.density, f.young, f.twist, f.damping, f.friction, f.grip, f.cling, f.air})
        if (!(x >= 0 && x <= FLT_MAX)) throw std::runtime_error("fibre: use finite nonnegative material values");
    }
    if (c.body_triangles > 1 << 24) throw std::runtime_error("The bodies have more than 16 million triangles.");
    for (int i = 0; i < 3 * c.body_triangles; i++) if (c.body_triangle[i] < 0 || c.body_triangle[i] >= c.body_points) throw std::runtime_error("body_triangle: there is no such point");
    for (int h = 0; h < c.hairs; h++)
      for (int i = c.first[h] + 1; i < c.first[h + 1]; i++)
        if (!(size(d3(c.point + 3 * i) - d3(c.point + 3 * i - 3)) > 1e-7)) throw std::runtime_error("Two points of a hair lie at one place.");
    int which = -1;
    std::string want = o.device ? o.device : "cpu";
#ifdef CARD
    // One row per simulated point, before padding. On the L4, 32 sparse
    // guides at 6 and 12 points took 89/90 and 153/146 us per step (CPU/card).
    // On the M5 Max the processor won 2 of 3 at 384 rows, Metal 25 of 27 above.
    constexpr int smallGroom = 384;
#ifdef __APPLE__
    auto called = [](int) { return std::string("metal"); };
#else
    auto called = [](int n) { return n ? "cuda:" + std::to_string(n) : "cuda"; };
#endif
    if (o.device ? want != "cpu" : c.points > smallGroom) {
      for (auto &[n, name] : card::cards()) if (!o.device || want == called(n)) {
        which = n, want = called(n);
        break;
      }
    }
#endif
    if (o.device && want != "cpu" && which < 0) throw std::runtime_error("There is no " + want + " that hair can run on.");
    s->team = std::make_unique<Team>(o.threads > 0 ? o.threads : Team::processors());
    s->steps = o.steps, s->go_on = o.go_on, s->user = o.user;
    Team::Use use(s->team.get());
    s->drawn.assign(c.point, c.point + 3 * (size_t)c.points);
    s->g = std::make_unique<Groomed>(c, which < 0 ? (int)LANES : 32);
    double most = 0;
    for (int h = 0; h < c.hairs; h++) {
      double l = 0;
      for (int i = c.first[h] + 1; i < c.first[h + 1]; i++) l += size(d3(c.point + 3 * i) - d3(c.point + 3 * i - 3));
      most = std::max(most, l);
    }
    s->g->w.enough = (float)(o.tolerance ? o.tolerance : std::max(.01 * s->g->w.gap, 5e-5 * most));
    s->g->w.lost = std::max(10 * s->g->w.enough, (float)(.002 * most));
    Processor(*s->g).start();
#ifdef CARD
    auto look = [&s] { if (s->go_on && !s->go_on(s->user)) throw Stopped{}; };
    if (which >= 0) s->card = std::make_shared<OnCard>(*s->g, which, look), s->device = want;
#endif
  }) == CLOTH_OK ? s.release() : nullptr;
}
int hair_step(hair_solver *s, const hair_motion *motion, hair_report *report) {
  Outside while_;
  auto began = std::chrono::steady_clock::now();
  auto attempt = [&] {
    auto m = whole(motion, "motion");
    auto &g = *s->g;
    if (!(m.seconds > 0)) throw std::runtime_error("seconds: has to be more than 0");
    finite(m.root, 3 * (size_t)g.hairs, "root"), finite(m.turn, 4 * (size_t)g.hairs, "turn"), finite(m.pull, 3 * (size_t)g.points, "pull"), finite(m.breeze, 3 * (size_t)g.points, "breeze");
    finite(m.body, g.a.body[0].size(), "body"), finite(m.gravity, 3, "gravity"), finite(m.wind, 3, "wind");
    Team::Use use(s->team.get());
    // A retry needs just the checkpoint, not the solver scratch, topology
    // or rest shape. On a card the moving rows are already backed up there.
    auto save = s->card ? std::vector<Floats *>{&g.a.root[1], &g.a.turn[1], &g.a.body[1]} : state(g.a);
    s->before.resize(save.size());
    for (size_t i = 0; i < save.size(); i++) s->before[i] = *save[i];
    auto mark = g.a.mark;
    auto fit = g.fit[1];
    int steps = std::max({1, s->steps, (int)std::ceil(m.seconds * 384 - 1e-6)});
    Did did;
    Processor here(g);
    try {
      g.move(m);
#ifdef CARD
      if (s->card) did = s->card->run(here, m.seconds, steps, s->go_on, s->user);
      else
#endif
      did = here.run(m.seconds, steps, s->go_on, s->user);
      for (float f : g.a.x) if (!std::isfinite(f)) throw std::runtime_error("The hair can't be solved: a place is no longer a number.");
    } catch (...) {
      for (size_t i = 0; i < save.size(); i++) save[i]->swap(s->before[i]);
      g.a.mark.swap(mark);
      g.fit[1] = fit;
      here.restore();
      throw;
    }
    if (report) {
      hair_report r{};
      r.size = report->size, r.steps = steps, r.unsolved = (int)std::min<int64_t>(did.unsolved, INT_MAX), r.through = did.through, r.turned = did.turns, r.caught = did.caught;
#if defined CARD && defined __APPLE__
      if (s->card) r.longest_command_ms = s->card->longest();
#endif
      r.caught_hair = did.who ? int(std::find(g.slot.begin(), g.slot.end(), did.who - 1) - g.slot.begin()) : -1;
      r.rounds = double(did.rounds) / steps / g.hairs;
      r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
      std::memcpy(report, &r, std::min(report->size, sizeof r));
    }
  };
  return guarded([&] {
    s->g->breaks.clear();
    for (;;) {
      try { attempt(); break; }
      catch (const Groomed::Released &) {} // at least one new break, at a known step
    }
  });
}
void hair_breaks(const hair_solver *s, double *events) {
  for (auto &entry : s->g->breaks) events = std::copy(entry.begin(), entry.end(), events);
}
void hair_read(const hair_solver *s, double *x, double *v) {
  auto &g = *s->g;
  for (int h = 0; h < g.hairs; h++) {
    int b = g.slot[h] / g.lanes, l = g.slot[h] % g.lanes;
    for (int i = g.first[h]; i < g.first[h + 1]; i++)
      for (int c = 0; c < 3; c++) {
        if (x) x[3 * i + c] = g.row(g.a.x, 3, g.a.off[b] + i - g.first[h], l, c);
        if (v) v[3 * i + c] = g.row(g.a.v, 3, g.a.off[b] + i - g.first[h], l, c);
      }
  }
}
size_t hair_save(const hair_solver *s, void *to, size_t room) {
  size_t size = 0;
  guarded([&] {
    const auto &faces = s->g->a.tri;
    const auto &starts = s->g->first;
    uint64_t head[] = {hairLayout, faces.size(), starts.size(), s->drawn.size()};
    size_t startsBytes = starts.size() * sizeof(int), pointBytes = s->drawn.size() * sizeof(double);
    size_t faceBytes = faces.size() * sizeof(int);
    size_t n = sizeof head + faceBytes + startsBytes + pointBytes + sizeof(Fit);
    auto all = state(s->g->a);
    for (auto *p : all) n += 8 + 4 * p->size();
    // For 32 equal hairs the sizes alone cannot distinguish CPU and card rows.
    uint32_t lanes = s->g->lanes;
    n += sizeof lanes;
    if (to && room >= n) {
#if defined CARD && !defined __APPLE__
      if (s->card) s->card->fetch();
#endif
      std::memcpy(to, &lanes, sizeof lanes);
      to = (char *)to + sizeof lanes;
      char *q = (char *)to;
      std::memcpy(q, head, sizeof head), q += sizeof head;
      if (faceBytes) std::memcpy(q, faces.data(), faceBytes), q += faceBytes;
      std::memcpy(q, starts.data(), startsBytes), q += startsBytes;
      std::memcpy(q, s->drawn.data(), pointBytes), q += pointBytes;
      std::memcpy(q, &s->g->fit[1], sizeof(Fit)), q += sizeof(Fit);
      for (auto *p : all) { uint64_t k = p->size(); std::memcpy(q, &k, 8), std::memcpy(q + 8, p->data(), 4 * k), q += 8 + 4 * k; }
    }
    size = n;
  });
  return size;
}
int hair_load(hair_solver *s, const void *from, size_t bytes) {
  Outside while_;
  return guarded([&] {
    uint32_t lanes;
    if (!from || bytes < sizeof lanes + sizeof(Fit)) throw std::runtime_error("Missing hair checkpoint. Please bake again.");
    std::memcpy(&lanes, from, sizeof lanes);
    if (lanes != uint32_t(s->g->lanes)) throw std::runtime_error("Different hair row layout. Please bake again.");
    from = (const char *)from + sizeof lanes; // bytes still includes the prefix, as in hair_save
    auto all = state(s->g->a);
    const char *mismatch = "This hair checkpoint is from a different solver version or groom. Please bake again.";
    const char *changed = "This hair checkpoint has different collider faces. Please bake again.";
    const char *guides = "This hair checkpoint has different guides. Please bake again.";
    uint64_t head[4];
    if (bytes < sizeof lanes + sizeof head) throw std::runtime_error(mismatch);
    std::memcpy(head, from, sizeof head);
    if (head[0] != hairLayout) throw std::runtime_error(mismatch);
    const auto &faces = s->g->a.tri;
    if (head[1] != faces.size()) throw std::runtime_error(changed);
    const auto &starts = s->g->first;
    if (head[2] != starts.size() || head[3] != s->drawn.size()) throw std::runtime_error(guides);
    if (bytes != hair_save(s, nullptr, 0)) throw std::runtime_error(mismatch);
    const char *first = (const char *)from + sizeof head;
    size_t faceBytes = faces.size() * sizeof(int);
    if (faceBytes && std::memcmp(first, faces.data(), faceBytes)) throw std::runtime_error(changed);
    size_t startsBytes = starts.size() * sizeof(int), pointBytes = s->drawn.size() * sizeof(double);
    first += faceBytes;
    if (std::memcmp(first, starts.data(), startsBytes)) throw std::runtime_error(guides);
    // Compare positions and segments at working precision. Groomed takes
    // differences before rounding, important for short hairs far from zero.
    for (size_t h = 1; h < starts.size(); h++) {
      double last[3];
      for (int j = starts[h-1]; j < starts[h]; j++) {
        double x[3];
        std::memcpy(x, first + startsBytes + j * sizeof x, sizeof x); // may be unaligned
        const double *y = s->drawn.data() + 3 * j;
        for (int c = 0; c < 3; c++) {
          if (float(x[c]) != float(y[c]) ||
              (j > starts[h-1] && float(x[c] - last[c]) != float(y[c] - y[c-3]))) throw std::runtime_error(guides);
          last[c] = x[c];
        }
      }
    }
    first += startsBytes + pointBytes;
    const char *q = first + sizeof(Fit);
    auto &a = s->g->a;
    for (auto *p : state(a)) {
      uint64_t k;
      std::memcpy(&k, q, 8);
      if (k != p->size()) throw std::runtime_error(mismatch);
      q += 8;
      // A damaged cache can still have the right byte count. Check
      // both kinds of saved face index before restoring any rows.
      if (p == &a.near || p == &a.place) {
        size_t stride = p == &a.place ? TOUCH : 1;
        for (size_t i = stride - 1; i < k; i += stride) {
          float face;
          std::memcpy(&face, q + 4 * i, 4);
          if (face == -1) {
            if (p == &a.near) continue;
            float plane;
            std::memcpy(&plane, q + 4 * (i + 1 - TOUCH + 3), 4);
            if (plane <= -1e29f) continue;
          }
          if (face >= 0 && face < s->g->w.bodies && face == std::floor(face)) continue;
          throw std::runtime_error("This hair checkpoint has an invalid contact face. Please bake again.");
        }
      }
      q += 4 * k;
    }
    q = first;
    std::memcpy(&s->g->fit[1], q, sizeof(Fit)), q += sizeof(Fit);
    for (auto *p : all) std::memcpy(p->data(), q + 8, 4 * p->size()), q += 8 + 4 * p->size();
#ifdef CARD
    if (s->card) s->card->changed();
#endif
  });
}
const char *hair_device(const hair_solver *s) { return s->device.c_str(); }
void hair_free(hair_solver *s) { delete s; }
