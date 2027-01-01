// SPDX-License-Identifier: MIT OR Apache-2.0
// A scene in the arrays of stages.h, for blocks of any width, and what a frame needs before its steps.
#pragma once
#include "../../include/physika_hair.h"
#include "../team.h"
#include "groom.h"
#include "stages.h"
#include <array>
#include <cfloat>
#include <climits>
#include <cstring>
#include <new>
#include <optional>
#include <numeric>
#include <stdexcept>

namespace hair {
using cloth::deal;
inline int64_t totalRounds(const int *tally) {
  return (int64_t)tally[ROUND_HIGH] * 4294967296LL + (uint32_t)tally[0];
}
inline D3 d3(const double *p) { return {p[0], p[1], p[2]}; }
inline F3 f3(D3 a) { return {(float)a.x, (float)a.y, (float)a.z}; }
inline double size(D3 a) { return std::sqrt(dot(a, a)); }
using DQ = Q4<double>;

template <class T> struct Wide { // eight numbers in one go want to lie on 32 bytes
  using value_type = T;
  Wide() = default;
  template <class U> Wide(const Wide<U> &) {}
  T *allocate(size_t n) { return (T *)::operator new(n * sizeof(T), std::align_val_t(64)); }
  void deallocate(T *p, size_t) { ::operator delete(p, std::align_val_t(64)); }
  bool operator==(const Wide &) const { return true; }
};
using Floats = std::vector<float, Wide<float>>;

// Arrays that a step doesn't change, and those that it does. The card has copies of both.
struct Arrays {
  std::vector<GuideLaw> law;
  Floats loss, spring;
  std::vector<int> springFirst;
  std::vector<int> off, count, touch, touchN, of, spots, tri, rim, own, mark;
  Floats countf, length, weight, mass, bend, rest, stay, home, room, usual, skin;
  Floats x, old, v, q, spin, pull, was, target, force, firm, work, field, breeze, slow, slope, shear, trial, place, grip, near, clear, lean;
  Floats root[2], turn[2], body[2], face;
};

// Own one destination plane per task. Walk the three source planes in
// soft() order, unpacking each occupied cell once for all nine neighbours.
// eight() leaves the outside layer empty in every direction.
inline void settlePlane(const World &w, int k) {
  int area = w.nx * w.ny;
  float *out = w.cell + CELL * k * area;
  std::fill_n(out, CELL * area, 0.f);
  for (int z = std::max(1, k - 1); z <= std::min(k + 1, w.nz - 2); z++)
    for (int j = 1; j < w.ny - 1; j++) for (int i = 1; i < w.nx - 1; i++) {
      int c = i + w.nx * j, slot = c + area * z;
      const int *s = w.sum + SUMS * slot;
      int used = 0;
      for (int r = 0; r < SUMS; r++) used |= s[r];
      if (!used && (!w.graded || !material(w, slot)[1])) continue;
      float m[MOMENTS] = {};
      moments(w, slot, m);
      for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) {
        float f = smoothWeight(a, b, z - k);
        spread(w, slot, m, f, out + CELL * (c + a + w.nx * b));
      }
    }
  for (int c = 0; c < area; c++) settle(w, c + k * area, out + CELL * c);
}

struct Bins {
  std::vector<int> binFirst, binTri;
  std::vector<F3> built; // body positions when the lists were made
  float spare = 0;
  F3 boxLow{}, boxHigh{};
};

struct Fit { D3 middle; DQ turn; }; // of the skin as a whole

class Groomed {
public:
  static constexpr int64_t MANY = 100;
  int hairs, points, lanes;
  std::vector<int> first, slot; // the caller's: first point of each hair; where it lies here
  Arrays a;
  Bins bins;
  World w{};
  double spacing = 0;
  Fit fit[2];

  Groomed(const hair_scene &s, int lanes) : hairs(s.hairs), points(s.points), lanes(lanes), first(s.first, s.first + s.hairs + 1), slot(s.hairs) {
    double gap = s.gap ? s.gap : .001;
    // Long ones first, those alike beside each other.
    std::vector<int> order(hairs);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int p, int q) { return first[p + 1] - first[p] > first[q + 1] - first[q]; });
    for (int i = 0; i < hairs; i++) slot[order[i]] = i;
    int blocks = (hairs + lanes - 1) / lanes, all = blocks * lanes;
    a.law.resize(all), a.loss.resize(all);
    a.off.assign(blocks + 1, 0), a.count.assign(all, 0), a.countf.assign(all, 0);
    for (int i = 0; i < hairs; i++) a.countf[i] = a.count[i] = first[order[i] + 1] - first[order[i]];
    for (int b = 0; b < blocks; b++) a.off[b + 1] = a.off[b] + a.count[b * lanes];
    size_t n = (size_t)a.off[blocks] * lanes;
    if (n > INT_MAX / WORK) throw std::runtime_error("This is too much hair for one solver.");
    for (auto *p : {&a.length, &a.weight, &a.mass, &a.stay, &a.room, &a.usual, &a.slow}) p->assign(n, 0);
    a.bend.assign(2 * n, 0), a.q.assign(4 * n, 0), a.spin.assign(4 * n, 0), a.trial.assign(4 * n, 0), a.firm.assign(6 * n, 0), a.work.assign(WORK * n, 0);
    for (auto *p : {&a.rest, &a.home, &a.x, &a.old, &a.v, &a.pull, &a.was, &a.target, &a.force, &a.field, &a.breeze, &a.slope, &a.shear}) p->assign(3 * n, 0);
    for (auto *p : {&a.touch, &a.touchN, &a.spots}) p->assign(n, 0);
    for (int i = 3; i < 4 * (int)n;) { a.q[((i / 4 / lanes) * 4 + 3) * lanes + i / 4 % lanes] = a.spin[((i / 4 / lanes) * 4 + 3) * lanes + i / 4 % lanes] = 1; i += 4; }
    a.lean.assign(4 * all, 0);
    for (int i = 0; i < all; i++) row(a.lean, 4, i / lanes, i % lanes, 3) = 1;
    a.skin.assign(4 * all, 0), a.own.assign(all, -1), a.mark.assign(all, 0);
    for (int e = 0; e < 2; e++) a.root[e].assign(3 * all, 0), a.turn[e].assign(4 * all, 0);
    for (int i = 0; i < all; i++) row(a.skin, 4, i / lanes, i % lanes, 3) = 1, row(a.turn[0], 4, i / lanes, i % lanes, 3) = row(a.turn[1], 4, i / lanes, i % lanes, 3) = 1;

    // How far simulated hairs are apart at the root says how fine the volume can be.
    spacing = apart(s);
    D3 lo{1e300, 1e300, 1e300}, hi = lo * -1.;
    for (int i = 0; i < 3 * points; i++) { double v = s.point[i]; int c = i % 3; (&lo.x)[c] = std::min((&lo.x)[c], v), (&hi.x)[c] = std::max((&hi.x)[c], v); }
    double wide = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
    w.dx = (float)std::max({2 * spacing, 4 * gap, wide / 200}), w.common = 1; // lattice() has 256 cells at most: all of the groom, and some way to go
    double gravity = size(d3(s.gravity)), across = 0;
    int64_t touches = 0;
    // Touch places every 5 mm, closer on a body with finer triangles than that: of a mouse the ear is a millimetre thick.
    double faces = 0;
    for (int t = 0; t < s.body_triangles; t++) faces += size(d3(s.body + 3 * s.body_triangle[3 * t]) - d3(s.body + 3 * s.body_triangle[3 * t + 1]));
    if (s.body_triangles) faces /= s.body_triangles;
    edge = (float)std::clamp(faces, std::max(.006, 5 * gap), std::max(.03, 5 * gap));
    double apart_ = std::max(s.body_triangles ? std::clamp(1.5 * faces, .0015, .005) : .005, 2 * gap);
    for (int h = 0; h < hairs; h++) {
      int at = first[h], m = first[h + 1] - at, k = slot[h], b = k / lanes, l = k % lanes;
      const auto &f = s.fibres ? s.fibres[h] : s.fibre;
      double young = f.young ? f.young : 4e9, density = f.density ? f.density : 1300, twist = f.twist ? f.twist : .71;
      double r = f.diameter / 2, A = M_PI * r * r;
      auto &law = a.law[k];
      law.rootCondition = s.conditions ? s.conditions[h] : s.root_condition;
      law.fast = (float)(young / density);
      if (h && law.fast != w.fast) w.graded = 1;
      w.fast = std::max(w.fast, law.fast);
      law.air = (float)(f.air * 1.5e-4 / (density * A)); // Cox drag per unit mass
      law.cling = (float)f.cling, law.rub = (float)f.friction, law.grips = (float)f.grip;
      a.loss[k] = (float)f.damping;
      std::vector<D3> x(m), force(m), curled(m);
      std::vector<DQ> q(m);
      std::vector<double> len(m), EI(m), GJ(m), heavy(m), part(m);
      for (int i = 0; i < m; i++) x[i] = d3(s.point + 3 * (at + i));
      for (int i = 1; i < m; i++) {
        double t = s.thick ? .5 * (s.thick[at + i - 1] + s.thick[at + i]) : 1;
        len[i] = size(x[i] - x[i - 1]), part[i] = density * A * t * t * len[i];
        EI[i] = young * A * r * r / 4 * t * t * t * t;
      }
      // The change of gravity moment per unit length is the transverse
      // weight still carried at a joint. A dangling fibre just takes tension.
      // A compressive load, in contrast, needs support against buckling.
      double moment = 0, load = 0, mass = 0;
      D3 g = d3(s.gravity), torque{0, 0, 0};
      double bend = 0;
      for (int i = m - 1; i >= 0; i--) {
        heavy[i] = .5 * (part[i] + (i + 1 < m ? part[i + 1] : 0)), force[i] = g * heavy[i];
        if (!i) break;
        D3 arm = x[i] - x[0], e = x[i] - x[i - 1];
        moment += heavy[i] * dot(arm, arm);
        mass += heavy[i];
        // A coil can finish beside its root yet pay for the torque at
        // every joint. Integrate the turn per unit inverse EI. Use the
        // less stiff projection on either side of a bent joint.
        torque = torque + cross(e, g * mass);
        D3 axis = e * (1 / len[i]);
        if (i > 1) {
          D3 other = (x[i - 1] - x[i - 2]) * (1 / len[i - 1]);
          double before = std::abs(dot(other, torque)), after = std::abs(dot(axis, torque));
          if (twist > 1 ? before < after : before > after) axis = other;
        }
        D3 twistPart = axis * dot(axis, torque);
        bend += (len[i - 1] + len[i]) * size(torque + twistPart * (1 / twist - 1));
        load = std::max(load, mass * (dot(e, g) > 0 ? size(cross(e, g)) / len[i] : gravity));
      }
      // Half the adjoining lengths belongs to this joint. Allow one
      // radian of accumulated turn under the weight the groom holds.
      double support = s.hold * std::max(load * (moment / mass), .5 * bend);
      for (int i = 1; i < m; i++) EI[i] = std::max(EI[i], support), GJ[i] = EI[i] * twist;
      frames(x.data(), m, q.data());
      double soft = gravity > 0 ? std::cbrt(young * r * r / 4 / (density * gravity)) : 1; // the length over which a hair bends under its weight
      rest(x.data(), q.data(), len.data(), EI.data(), GJ.data(), force.data(), m, s.hold, 3 / soft, curled.data());
      double many = s.stands_for ? s.stands_for[h] : 1;
      for (int i = 0; i < m; i++) {
        int R = a.off[b] + i;
        D3 home = x[i] - x[0];
        for (int c = 0; c < 3; c++) row(a.x, 3, R, l, c) = row(a.old, 3, R, l, c) = (float)(&x[i].x)[c], row(a.home, 3, R, l, c) = (float)(&home.x)[c], row(a.rest, 3, R, l, c) = (float)(&curled[i].x)[c];
        for (int c = 0; c < 4; c++) row(a.q, 4, R, l, c) = (float)(&q[i].x)[c];
        if (!i) for (int c = 0; c < 4; c++) row(a.skin, 4, b, l, c) = (float)(&q[0].x)[c];
        if (!i) for (int e = 0; e < 2; e++) for (int c = 0; c < 3; c++) row(a.root[e], 3, b, l, c) = (float)(&x[0].x)[c];
        size_t p = (size_t)R * lanes + l;
        a.length[p] = (float)len[i], a.weight[p] = (float)part[i], a.mass[p] = (float)heavy[i];
        row(a.bend, 2, R, l, 0) = (float)EI[i], row(a.bend, 2, R, l, 1) = (float)GJ[i];
        a.stay[p] = s.stay ? (float)s.stay[at + i] : 0;
        if (!i) continue;
        a.spots[p] = std::max(1, (int)std::ceil(len[i] / (1.2 * w.dx)));
        a.room[p] = (float)(many * part[i] / density / a.spots[p] / (double(w.dx) * w.dx * w.dx));
        double count = std::max(1., std::ceil(len[i] / apart_)) + (i == 1);
        if (count > INT_MAX / std::max<int>(TOUCH, NEAR) - touches) throw std::runtime_error("This is too much hair for one solver.");
        a.touch[p] = (int)touches, a.touchN[p] = (int)count, touches += a.touchN[p];
        for (int e = 0; e < a.touchN[p]; e++) a.of.push_back(k), a.of.push_back(i);
      }
      // Pulled by its weight from the start.
      D3 T{0, 0, 0};
      for (int i = m - 1; i > 0; i--) {
        T = T + force[i];
        for (int c = 0; c < 3; c++) row(a.pull, 3, a.off[b] + i, l, c) = (float)(&T.x)[c];
      }
      across += many * A;
    }
    a.place.assign((size_t)TOUCH * touches, 0), a.grip.resize(4 * touches), a.near.assign((size_t)NEAR * touches, -1), a.clear.assign(all, 0);
    w.hairs = hairs, w.blocks = blocks, w.rows = a.off[blocks], w.lanes = lanes, w.touches = (int)touches;
    w.gap = (float)gap, w.reach = (float)std::max(3 * gap, .55 * apart_);
    a.tri.assign(s.body_triangle, s.body_triangle + 3 * s.body_triangles);
    w.bodies = s.body_triangles;
    for (int e = 0; e < 2; e++) {
      a.body[e].resize(3 * s.body_points);
      for (int i = 0; i < 3 * s.body_points; i++) a.body[e][i] = (float)s.body[i];
    }
    outward(s.body_points);
    a.face.resize(9 * (size_t)s.body_triangles);
    fit[0] = fit[1] = fitted();
  }

  float &row(Floats &p, int wide, int r, int l, int c) const { return p[((size_t)r * wide + c) * lanes + l]; }

  struct Released {};
  struct Limit {
    int id, hair, point;
    double force, extension, pull, push, length;
    D3 from, to;
  };
  std::vector<Limit> limits;
  std::vector<float> stop;
  std::vector<std::array<double, 3>> breaks;
  Floats trial;

  // Reject the most overloaded spring(s) at the first crossing. Replaying
  // from the frame boundary preserves the original guard and bin schedule.
  void check(const float *x, int step, int steps) {
    if (limits.empty()) return;
    double worst = 1, t = double(step + 1) / steps;
    std::vector<std::pair<int, double>> gone;
    for (auto &r : limits) {
      F3 y = get(x, w, r.hair, r.point);
      D3 p{y.x, y.y, y.z};
      double d = size(p - (r.from + (r.to - r.from) * t)) - r.length;
      if (!std::isfinite(d)) throw std::runtime_error("spring: non-finite extension");
      double force = (d < 0 ? r.push : r.pull) * std::abs(d);
      double ratio = std::max(r.force > 0 ? force / r.force : 0., r.extension > 0 ? d / r.extension : 0.);
      if (ratio > 1 && ratio >= worst) {
        if (ratio > worst) gone.clear();
        worst = ratio;
        gone.emplace_back(r.id, d);
      }
    }
    if (gone.empty()) return;
    for (auto [id, d] : gone) {
      breaks[id] = {step+1., double(step)/steps, d};
      stop[id] = float(step+1)/steps;
    }
    throw Released{};
  }

  // The next call: roots, skin and bodies go there.
  void move(const hair_motion &m) {
    if (m.springs < 0 || m.springs > INT_MAX / 10 || (m.springs && (!m.spring || !m.spring_point)))
      throw std::runtime_error("springs: supply a point and nine numbers per spring");
    a.spring.resize(10 * m.springs);
    limits.clear();
    if (breaks.empty()) stop.assign(m.springs, 2.f);
    breaks.resize(m.springs);
    if (m.springs) {
      // Group the caller's rows by the same lane and point as the guide solve.
      std::vector<int> at(m.springs);
      a.springFirst.assign(a.mass.size() + 1, 0);
      for (int i = 0; i < m.springs; i++) {
        int p = m.spring_point[i];
        if (p < 0 || p >= points) throw std::runtime_error("spring_point: no such point");
        int h = int(std::upper_bound(first.begin(), first.end(), p) - first.begin()) - 1;
        at[i] = (a.off[slot[h] / lanes] + p - first[h]) * lanes + slot[h] % lanes;
        a.springFirst[at[i]]++;
        if (m.spring_limit && !breaks[i][0]) {
          auto *s = m.spring + 9*i;
          double f = m.spring_limit[2*i], d = m.spring_limit[2*i+1];
          if (!(f >= 0 && f <= DBL_MAX && d >= 0 && d <= DBL_MAX))
            throw std::runtime_error("spring_limit: use nonnegative force and extension limits");
          if ((f || d) && (s[0] || s[1]))
            limits.push_back({i, slot[h], p-first[h], f, d, s[0], s[1], s[2], d3(s+3), d3(s+6)});
        }
      }
      std::partial_sum(a.springFirst.begin(), a.springFirst.end(), a.springFirst.begin());
      for (int i = m.springs-1; i >= 0; i--) {
        int j = --a.springFirst[at[i]];
        for (int c = 0; c < 9; c++) {
          float v = (float)m.spring[9*i+c];
          if (!std::isfinite(v) || (c < 3 && v < 0))
            throw std::runtime_error("spring: use finite coordinates, nonnegative length and stiffness");
          a.spring[10*j+c] = v;
        }
        a.spring[10*j+9] = stop[i];
      }
    }
    std::swap(a.root[0], a.root[1]), std::swap(a.turn[0], a.turn[1]), std::swap(a.body[0], a.body[1]);
    a.root[1] = a.root[0], a.turn[1] = a.turn[0], a.body[1] = a.body[0];
    for (int h = 0; h < hairs; h++) {
      int b = slot[h] / lanes, l = slot[h] % lanes;
      if (m.root) for (int c = 0; c < 3; c++) row(a.root[1], 3, b, l, c) = (float)m.root[3 * h + c];
      if (m.turn) {
        DQ q = unit(DQ{m.turn[4 * h], m.turn[4 * h + 1], m.turn[4 * h + 2], m.turn[4 * h + 3]});
        for (int c = 0; c < 4; c++) row(a.turn[1], 4, b, l, c) = (float)(&q.x)[c];
      }
      for (int i = first[h]; i < first[h + 1]; i++)
        for (int c = 0; c < 3; c++) {
          int r = a.off[b] + i - first[h];
          row(a.field, 3, r, l, c) = m.pull ? (float)m.pull[3 * i + c] : 0, row(a.breeze, 3, r, l, c) = m.breeze ? (float)m.breeze[3 * i + c] : 0;
        }
    }
    if (m.body) for (size_t i = 0; i < a.body[1].size(); i++) a.body[1][i] = (float)m.body[i];
    fit[0] = fit[1], fit[1] = fitted();
    w.gravity = f3(d3(m.gravity)), w.wind = f3(d3(m.wind));
  }

  // Where the frame that goes with the skin is, at a share of the call.
  void face(double t, F3 &middle, M3<float> &facing) const {
    DQ p = fit[0].turn, q = fit[1].turn;
    double s = p.x * q.x + p.y * q.y + p.z * q.z + p.w * q.w < 0 ? -t : t;
    auto R = flip(frame(unit(DQ{p.x * (1 - t) + q.x * s, p.y * (1 - t) + q.y * s, p.z * (1 - t) + q.z * s, p.w * (1 - t) + q.w * s})));
    middle = f3(fit[0].middle * (1 - t) + fit[1].middle * t), facing = {f3(R.a), f3(R.b), f3(R.c)};
  }

  // Room for the volume, and how far bodies go, for hair within lo and hi in the skin's frame during the call.
  void lattice(F3 lo, F3 hi, int steps) {
    float dx = w.dx;
    int n[3];
    float *l = &lo.x, *h = &hi.x;
    for (int c = 0; c < 3; c++) {
      int from = (int)std::floor(l[c] / dx) - 2, to = (int)std::ceil(h[c] / dx) + 2;
      if (to - from > 255) { int mid = (from + to) / 2; from = mid - 127, to = mid + 128; } // what flies further has no volume
      (&w.low.x)[c] = from * dx, n[c] = to - from + 1;
    }
    w.nx = n[0], w.ny = n[1], w.nz = n[2];
    if (!w.bodies) return;
    float crawl = 0;
    auto y = poses(0, 1);
    for (size_t i = 0; i < y[0].size(); i++)
      for (int e = 0; e < 2; e++) { F3 d = y[e + 1][i] - y[e][i]; crawl = std::max(crawl, 2 * std::sqrt(dot(d, d))); }
    w.crawl = crawl / steps;
    each = std::max(1, steps / std::max(1, (int)std::min(1e6f, std::ceil(crawl / (2 * edge)))));
    hairLow = lo, hairHigh = hi;
  }

  float edge = 0;  // how wide a bin is where nothing asks for more
  int each = 1;    // for how many steps lists() is called at a time: the further a body goes, the shorter, or every triangle would be in every bin
  F3 hairLow{0, 0, 0}, hairHigh{0, 0, 0};

  // Bodies in the skin's frame at the start, the middle and the end of a part of the call.
  std::array<std::vector<F3>, 3> poses(float t0, float t1) const {
    std::array<std::vector<F3>, 3> y;
    int points = (int)a.body[0].size() / 3;
    for (int e = 0; e < 3; e++) {
      F3 middle; M3<float> facing;
      float t = t0 + (t1 - t0) * .5f * e;
      face(t, middle, facing);
      y[e].resize(points);
      deal(points, 4096, [&](int64_t i) { y[e][i] = facing * (lerp3(a.body[0].data(), a.body[1].data(), (int)i, t) - middle); });
    }
    return y;
  }

  // The triangles near each bin during a part of the call, after lattice().
  bool lists(float t0, float t1, std::optional<Bins> &previous) {
    if (!w.bodies) return false;
    auto &[binFirst, binTri, built, spare, boxLow, boxHigh] = bins;
    auto y = poses(t0, t1);
    F3 lo = hairLow, hi = hairHigh;
    float *l = &lo.x, *h = &hi.x, off = built.size() == y[0].size() ? 0 : FLT_MAX;
    for (size_t i = 0; i < y[0].size() && off < FLT_MAX; i++)
      for (auto &some : y) { F3 d = some[i] - built[i]; off = std::max(off, dot(d, d)); }
    // They stay as they are while no triangle has gone further than they allow for and no hair is outside.
    bool in = true;
    for (int c = 0; c < 3; c++) in &= l[c] >= (&boxLow.x)[c] && h[c] <= (&boxHigh.x)[c];
    if (in && off <= spare * spare) return false;
    // Only a frame that rebuilds the lists needs to retain the old ones.
    if (!previous) previous.emplace(std::move(bins));
    for (int c = 0; c < 3; c++) { float some = .1f * (h[c] - l[c]) + .01f; (&boxLow.x)[c] = l[c] -= some, (&boxHigh.x)[c] = h[c] += some; }
    built = y[0], w.bdx = edge;
    F3 from{FLT_MAX, FLT_MAX, FLT_MAX}, to = from * -1.f;
    for (auto &some : y)
      for (auto &p : some) for (int c = 0; c < 3; c++) (&from.x)[c] = std::min((&from.x)[c], (&p.x)[c]), (&to.x)[c] = std::max((&to.x)[c], (&p.x)[c]);
    for (int c = 0; c < 3; c++) (&from.x)[c] = std::max((&from.x)[c], l[c]), (&to.x)[c] = std::min((&to.x)[c], h[c]);
    w.bdx = std::max(w.bdx, std::max({to.x - from.x, to.y - from.y, to.z - from.z, 0.f}) / 125);
    // What each triangle sweeps over in that time.
    std::vector<std::pair<F3, F3>> swept(w.bodies);
    deal(w.bodies, 4096, [&](int64_t t) {
      F3 p{FLT_MAX, FLT_MAX, FLT_MAX}, q = p * -1.f;
      for (auto &some : y)
        for (int k = 0; k < 3; k++)
          for (int c = 0; c < 3; c++) { float v = (&some[a.tri[3 * t + k]].x)[c]; (&p.x)[c] = std::min((&p.x)[c], v), (&q.x)[c] = std::max((&q.x)[c], v); }
      swept[t] = {p, q};
    });
    int B[3];
    auto within = [&](int t, int *lo, int *hi) {
      int64_t n = 1;
      for (int c = 0; c < 3; c++) {
        float p = ((&swept[t].first.x)[c] - (&w.blow.x)[c]) / w.bdx - 1.25f, q = ((&swept[t].second.x)[c] - (&w.blow.x)[c]) / w.bdx + 1.25f;
        lo[c] = (int)std::floor(std::clamp(p, 0.f, 1e6f)), hi[c] = (int)std::floor(std::clamp(q, -1.f, B[c] - 1.f));
        n *= std::max(0, hi[c] - lo[c] + 1) + (c == 2 && !(a.rim[t] & 8));
      }
      return n;
    };
    // A triangle that goes far lies in many bins. They are made larger until the lists are no longer than MANY a triangle.
    for (;; w.bdx *= 1.4f) {
      w.blow = from - F3{w.bdx, w.bdx, w.bdx};
      for (int c = 0; c < 3; c++) B[c] = std::max(1, (int)std::ceil(((&to.x)[c] - (&from.x)[c]) / w.bdx + 2));
      int64_t all = 0;
      for (int t = 0; t < w.bodies; t++) { int lo[3], hi[3]; all += within(t, lo, hi); }
      if (all <= std::min<int64_t>(INT_MAX, std::max<int64_t>(1 << 24, MANY * w.bodies)) || B[0] * B[1] * B[2] <= 27) break;
    }
    spare = .25f * w.bdx, w.bx = B[0], w.by = B[1], w.bz = B[2];
    int cells = w.bx * w.by * w.bz;
    // One more layer projects closed faces along z, even those beyond the hair bounds.
    binFirst.assign(cells + B[0] * B[1] + 1, 0);
    auto every = [&](auto f) {
      for (int t = 0; t < w.bodies; t++) {
        int lo[3], hi[3];
        if (!within(t, lo, hi)) continue;
        for (int j = lo[1]; j <= hi[1]; j++) for (int i = lo[0]; i <= hi[0]; i++) {
          int c = i + w.bx * j;
          for (int k = lo[2]; k <= hi[2]; k++) f(c + w.bx * w.by * k, t);
          if (!(a.rim[t] & 8)) f(c + cells, t);
        }
      }
    };
    every([&](int c, int) { binFirst[c + 1]++; });
    for (size_t c = 1; c < binFirst.size(); c++) binFirst[c] += binFirst[c - 1];
    binTri.resize(binFirst.back());
    std::vector<int> next(binFirst.begin(), binFirst.end() - 1);
    every([&](int c, int t) { binTri[next[c]++] = t; });
    return true;
  }

  void see() { // the arrays from the processor
    auto &r = a;
    w.law = r.law.data(), w.loss = r.loss.data();
    w.off = r.off.data(), w.count = r.count.data(), w.countf = r.countf.data(), w.length = r.length.data(), w.weight = r.weight.data(), w.mass = r.mass.data();
    w.bend = r.bend.data(), w.rest = r.rest.data(), w.stay = r.stay.data(), w.home = r.home.data(), w.touch = r.touch.data(), w.touchN = r.touchN.data(), w.of = r.of.data();
    w.spots = r.spots.data(), w.room = r.room.data(), w.usual = r.usual.data(), w.x = r.x.data(), w.old = r.old.data(), w.v = r.v.data(), w.q = r.q.data();
    w.spin = r.spin.data(), w.pull = r.pull.data(), w.was = r.was.data(), w.target = r.target.data(), w.force = r.force.data(), w.firm = r.firm.data();
    w.springFirst = r.spring.empty() ? nullptr : r.springFirst.data();
    w.spring = r.spring.empty() ? nullptr : r.spring.data();
    w.work = r.work.data(), w.field = r.field.data(), w.breeze = r.breeze.data(), w.slow = r.slow.data(), w.slope = r.slope.data(), w.shear = r.shear.data(), w.trial = r.trial.data(), w.skin = r.skin.data(), w.own = r.own.data(), w.mark = r.mark.data(), w.place = r.place.data(), w.grip = r.grip.data(), w.near = r.near.data(), w.clear = r.clear.data(), w.lean = r.lean.data();
    w.root0 = r.root[0].data(), w.root1 = r.root[1].data(), w.turn0 = r.turn[0].data(), w.turn1 = r.turn[1].data();
    w.body0 = r.body[0].data(), w.body1 = r.body[1].data(), w.tri = r.tri.data(), w.rim = r.rim.data(), w.face = r.face.data(), w.binFirst = bins.binFirst.data(), w.binTri = bins.binTri.data();
  }

private:
  Fit fitted() const {
    Fit f{{0, 0, 0}, {0, 0, 0, 0}};
    for (int k = 0; k < hairs; k++) {
      double q[4], s = 0;
      for (int c = 0; c < 3; c++) (&f.middle.x)[c] += a.root[1][((size_t)(k / lanes) * 3 + c) * lanes + k % lanes] / hairs;
      for (int c = 0; c < 4; c++) q[c] = a.turn[1][((size_t)(k / lanes) * 4 + c) * lanes + k % lanes], s += q[c] * (&f.turn.x)[c];
      for (int c = 0; c < 4; c++) (&f.turn.x)[c] += s < 0 ? -q[c] : q[c];
    }
    f.turn = unit(f.turn);
    return f;
  }
  // The side of the patch of skin that a hair has for itself, by how far off its sixth neighbour is: strewn at random or set out evenly, about
  // six stand within that distance.
  double apart(const hair_scene &s) const {
    if (hairs < 2) return .01;
    std::vector<D3> r(hairs);
    D3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
    for (int h = 0; h < hairs; h++) {
      r[h] = d3(s.point + 3 * first[h]);
      for (int c = 0; c < 3; c++) (&lo.x)[c] = std::min((&lo.x)[c], (&r[h].x)[c]), (&hi.x)[c] = std::max((&hi.x)[c], (&r[h].x)[c]);
    }
    // Along the longest axis in order, looked through until the axis alone is further.
    int c = hi.x - lo.x >= std::max(hi.y - lo.y, hi.z - lo.z) ? 0 : hi.y - lo.y >= hi.z - lo.z ? 1 : 2;
    std::vector<int> o(hairs);
    std::iota(o.begin(), o.end(), 0);
    // Break ties by position so subsampling a row doesn't depend on guide order.
    std::sort(o.begin(), o.end(), [&](int p, int q) {
      for (int i = 0; i < 3; i++) {
        int axis = (c + i) % 3;
        double a = (&r[p].x)[axis], b = (&r[q].x)[axis];
        if (a != b) return a < b;
      }
      return false;
    });
    int step = std::max(1, hairs / 512), n = 0;
    double sum = 0;
    for (int i = 0; i < hairs; i += step, n++) {
      double best[6];
      std::fill(best, best + 6, 1e300);
      for (int way : {-1, 1})
        for (int k = i + way; k >= 0 && k < hairs; k += way) {
          double d = (&r[o[k]].x)[c] - (&r[o[i]].x)[c];
          if (d * d >= best[5]) break;
          D3 e = r[o[k]] - r[o[i]];
          double d2 = dot(e, e);
          for (int m = 0; m < 6; m++) if (d2 < best[m]) std::swap(d2, best[m]);
        }
      sum += std::sqrt(best[std::min(5, hairs - 2)] * 3.14159265 / std::min(6, hairs - 1));
    }
    return std::max(sum / n, 1e-4);
  }
  // Closed pieces that are inside out are turned.
  void outward(int points) {
    std::vector<int> of(points);
    std::iota(of.begin(), of.end(), 0);
    auto top = [&](int i) { while (of[i] != i) i = of[i] = of[of[i]]; return i; };
    for (int t = 0; t < w.bodies; t++) for (int k = 1; k < 3; k++) of[top(a.tri[3 * t + k])] = top(a.tri[3 * t]);
    std::vector<double> room(points, 0);
    std::vector<int> open(points, 0);
    std::vector<std::pair<std::pair<int, int>, int>> sides;
    for (int t = 0; t < w.bodies; t++) {
      D3 p[3];
      int o = top(a.tri[3 * t]);
      for (int k = 0; k < 3; k++) {
        int i = a.tri[3 * t + k], j = a.tri[3 * t + (k + 1) % 3];
        for (int c = 0; c < 3; c++) (&p[k].x)[c] = a.body[0][3 * i + c] - a.body[0][3 * o + c];
        sides.push_back({{std::min(i, j), std::max(i, j)}, i < j ? 1 : -1});
      }
      room[o] += dot(p[0], cross(p[1], p[2]));
    }
    std::sort(sides.begin(), sides.end());
    auto find = [&](std::pair<int, int> side) { // how often it is walked one way more than the other
      int sum = 0;
      for (auto i = std::lower_bound(sides.begin(), sides.end(), std::make_pair(side, -2)); i != sides.end() && i->first == side; ++i) sum += i->second;
      return sum;
    };
    a.rim.assign(w.bodies, 0);
    for (int t = 0; t < w.bodies; t++)
      for (int k = 0; k < 3; k++) {
        int i = a.tri[3 * t + (k + 1) % 3], j = a.tri[3 * t + (k + 2) % 3];
        if (find({std::min(i, j), std::max(i, j)})) a.rim[t] |= 1 << k, open[top(i)] = 1;
      }
    for (int t = 0; t < w.bodies; t++) a.rim[t] |= (open[top(a.tri[3 * t])] ? 8 : 0) | top(a.tri[3 * t]) << 4;
    for (int t = 0; t < w.bodies; t++) { int o = top(a.tri[3 * t]); if (!open[o] && room[o] < 0) std::swap(a.tri[3 * t + 1], a.tri[3 * t + 2]); }
  }
};
} // namespace hair
