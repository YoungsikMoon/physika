// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solve.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>

namespace physika::deformable::clearance {
using Point = std::array<double, 3>;
using Triangle = std::array<Point, 3>;
using Face = std::array<U, 3>;

inline Point delta(Point a, Point b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline Point cross(Point a, Point b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
inline double dot(Point a, Point b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline Triangle middle(const Triangle &a, const Triangle &b) {
  Triangle result;
  for (U i = 0; i < 3; ++i)
    for (U k = 0; k < 3; ++k)
      result[i][k] = (a[i][k] + b[i][k]) * .5;
  return result;
}

// Separation at the start and strict separation at the end certify (0,1].
// This keeps a touch at t=0 legal only when opening. At float time
// resolution refuse an ambiguous touch rather than publishing a crossing.
inline bool overlaps(const Triangle &a, const Triangle &b, const Triangle &x,
                     const Triangle &y, U depth, bool cull = false) {
  auto separated = [&](Point n) {
    auto gap = [&](const Triangle &p, const Triangle &q) {
      double lo = dot(n, delta(p[0], q[0])), hi = 0;
      for (U i = 1; i < 3; ++i) {
        lo = std::min(lo, dot(n, delta(p[i], q[0])));
        hi = std::max(hi, dot(n, delta(q[i], q[0])));
      }
      return lo - hi;
    };
    return (gap(a, b) >= 0 && gap(x, y) > 0) ||
           (gap(b, a) >= 0 && gap(y, x) > 0);
  };
  auto edges = [](const Triangle &t) -> Triangle {
    return {delta(t[1], t[0]), delta(t[2], t[1]), delta(t[0], t[2])};
  };
  auto u = edges(a), v = edges(b);
  auto n = cross(u[0], u[1]), m = cross(v[0], v[1]);
  if (separated(n) || separated(m))
    return false;
  for (auto e : u)
    for (auto f : v)
      if (separated(cross(e, f)))
        return false;
  // Coplanar triangles also need the in-plane edge normals.
  for (U i = 0; i < 3; ++i)
    if (separated(cross(u[i], m)) || separated(cross(v[i], n)) ||
        separated(cross(v[i], m)))
      return false;
  // Two segments (including a pin reduced to a point) can be parallel
  // or coplanar. Their face normals vanish. Test separating axes from
  // every endpoint to each endpoint and to the opposite infinite line.
  if (dot(n, n) == 0 && dot(m, m) == 0) {
    for (auto i : a)
      for (auto j : b) {
        auto d = delta(i, j);
        if (separated(d)) return false;
        for (auto e : {u[0], u[1], v[0], v[1]})
          if (separated(cross(e, cross(d, e)))) return false;
      }
  }
  if (!depth && !cull) return true;
  // A fixed axis can fail even for an opening contact if the target
  // tilts at the instant of contact. Each signed volume relative to
  // its moving plane is cubic. In the Bernstein basis a common sign
  // proves separation throughout (0,1]. A monotone increase from the
  // back can only cross in the allowed direction on a one-sided face.
  auto w = edges(y);
  auto finish = cross(w[0], w[1]);
  auto mix = cross(v[0], w[1]), other = cross(w[0], v[1]);
  for (U k = 0; k < 3; ++k) mix[k] += other[k];
  bool front = true, back = true, opening = cull;
  for (U i = 0; i < 3; ++i) {
    auto r = delta(a[i], b[0]), s = delta(x[i], y[0]);
    double h0 = dot(m, r), h3 = dot(finish, s);
    double h1 = (dot(m, s) + dot(mix, r)) / 3;
    double h2 = (dot(finish, r) + dot(mix, s)) / 3;
    front &= h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 > 0;
    back &= h0 <= 0 && h1 <= 0 && h2 <= 0 && h3 < 0;
    opening &= h0 < 0 && h0 <= h1 && h1 <= h2 && h2 <= h3;
  }
  if (front || back || opening) return false;
  if (!depth) return true;
  auto p = middle(a, x), q = middle(b, y);
  return overlaps(a, b, p, q, depth - 1, cull) ||
         overlaps(p, q, x, y, depth - 1, cull);
}

struct Box {
  Vec3 lo, hi;
  void include(const Box &b) {
    for (U k = 0; k < 3; ++k) {
      lo[k] = std::min(lo[k], b.lo[k]);
      hi[k] = std::max(hi[k], b.hi[k]);
    }
  }
};

// Positive X ray. The half-open projected edges count a shared diagonal
// exactly once and a silhouette zero or twice, independent of winding.
inline bool crosses(Point p, Triangle t) {
  for (auto &a : t)
    a = delta(a, p);
  auto area = [](Point a, Point b) { return a[1] * b[2] - a[2] * b[1]; };
  auto n = cross(delta(t[1], t[0]), delta(t[2], t[0]));
  if (!n[0] || dot(n, t[0]) * n[0] <= 0)
    return false;
  if (n[0] < 0)
    std::swap(t[1], t[2]);
  for (U k = 0; k < 3; ++k) {
    auto a = t[k], b = t[(k + 1) % 3];
    auto h = area(a, b);
    if (h < 0 || (h == 0 && (a[2] > b[2] || (a[2] == b[2] && a[1] > b[1]))))
      return false;
  }
  return true;
}

using Crossings = std::vector<std::array<U, 2>>;

struct Cut {
  Face a, b;
  bool exteriorPositive;
  double depth = 0;
};

// Refit the same heap order as the device. At rest test whole faces.
// During motion only the convex hull of the hard pins on each face is
// immovable. One pin reduces the triangle to a point, two to an edge.
inline float check(const Model &model, const std::vector<U> &order,
                  const std::vector<Vec3> &x, const float *solved = nullptr, float range = 0,
                  std::vector<Cut> *cuts = nullptr, bool deferPlanar = false, bool *inspect = nullptr,
                  const Crossings *open = nullptr, Crossings *discover = nullptr) {
  bool initial = !solved;
  const auto &s = model.surface;
  const auto &p = model.points;
  const auto &next = p.position, &y = initial ? x : next;
  const U m = order.size();
  auto face = [&](U i) -> Face {
    return {s.triangles[3 * i], s.triangles[3 * i + 1], s.triangles[3 * i + 2]};
  };
  auto triangle = [](Face f, const auto &pos) {
    Triangle t;
    for (U k = 0; k < 3; ++k)
      std::copy_n(pos[f[k]].begin(), 3, t[k].begin());
    return t;
  };
  auto bounds = [&](Face f) {
    Box b{x[f[0]], x[f[0]]};
    for (U i : f) {
      b.include({x[i], x[i]});
      if (!initial)
        b.include({y[i], y[i]});
    }
    return b;
  };
  std::vector<Box> tree(2 * m);
  for (U i = 0; i < m; ++i)
    tree[m + i] = bounds(face(order[i]));
  for (U i = m - 1; i; --i) {
    tree[i] = tree[2 * i];
    tree[i].include(tree[2 * i + 1]);
  }
  auto visit = [&](auto &self, U i, Box box, auto &&hit) -> void {
    if (inspect && *inspect) return;
    for (U k = 0; k < 3; ++k)
      if (box.lo[k] > tree[i].hi[k] || box.hi[k] < tree[i].lo[k])
        return;
    if (i >= m)
      hit(order[i - m]);
    else {
      self(self, 2 * i, box, hit);
      self(self, 2 * i + 1, box, hit);
    }
  };
  auto rayHits = [&](Point origin, U axis, U omit, auto hit) {
    Vec3 v{float(origin[0]), float(origin[1]), float(origin[2])};
    Box ray{v, v};
    ray.hi[axis] = tree[1].hi[axis];
    std::swap(origin[0], origin[axis]);
    visit(visit, 1, ray, [&](U j) {
      if (j == omit) return;
      Face f = face(j);
      U solid = s.closed[f[0]];
      if (solid == UINT32_MAX || model.isCloth(p.owner[f[0]])) return;
      auto t = triangle(f, x);
      for (auto &q : t) std::swap(q[0], q[axis]);
      if (crosses(origin, t)) hit(solid);
    });
  };
  // Bound the distance between each face and the independent part
  // of every other face. A projection gap is a lower bound even for
  // degenerate faces. Unvisited pairs are at least range apart.
  float clearance = range;
  for (U i = 0; i < m && clearance > 0; ++i) {
    Face a = face(i);
    Box box = bounds(a);
    for (U k = 0; k < 3; ++k) {
      box.lo[k] -= clearance;
      box.hi[k] += clearance;
    }
    visit(visit, 1, box, [&](U j) {
      if (i == j || clearance <= 0) return;
      Face b = face(j);
      float gap = 0;
      // Coordinate axes and both diagonals in each coordinate plane.
      for (U k = 0; k < 3; ++k) {
        for (int sign : {0, -1, 1}) {
          auto project = [&](U u) { return x[u][k] + sign * x[u][(k + 1) % 3]; };
          float lo = std::numeric_limits<float>::max(), hi = -lo;
          for (U u : a)
            if (std::find(b.begin(), b.end(), u) == b.end()) {
              lo = std::min(lo, project(u));
              hi = std::max(hi, project(u));
            }
          float l = project(b[0]), r = project(b[1]), t = project(b[2]);
          float d = std::max(lo - std::max({l,r,t}), std::min({l,r,t}) - hi);
          gap = std::max(gap, sign ? d * .7071067f : d);
        }
      }
      clearance = std::min(clearance, gap);
    });
  }
  auto ids = [&](Face a, bool freeOnly = false) {
    std::string result;
    for (auto i = a.begin(); i != a.end(); ++i) {
      if ((freeOnly && p.pin[*i]) || std::find(a.begin(), i, *i) != i) continue;
      if (!result.empty()) result += ", ";
      result += std::to_string(*i);
    }
    return result;
  };
  std::optional<std::array<Face, 2>> crossing;
  for (U i = 0; i < m; ++i) {
    if (inspect && *inspect) return 0;
    Face full = face(i), a = full;
    U sheet = p.owner[a[0]];
    if (!model.isCloth(sheet)) {
      // Static shells participate as obstacles. A prescribed standalone
      // face with moving targets also owns a sweep against other obstacles.
      if (initial || model.modifierSheet != UINT32_MAX ||
          std::none_of(a.begin(), a.end(), [&](U k) { return x[k] != y[k]; }))
        continue;
    }
    bool prescribed = p.pin[a[0]] && p.pin[a[1]] && p.pin[a[2]];
    // Fully prescribed faces of one sheet are collision geometry for
    // the mobile material. They never consume a mutual self response.
    if (prescribed && s.dynamic.size() == 1)
      continue;
    if (!initial) {
      U pin = UINT32_MAX;
      for (U k : a)
        if (p.pin[k])
          pin = k;
      if (pin == UINT32_MAX)
        continue;
      for (U &k : a)
        if (!p.pin[k])
          k = pin;
    }
    // The sweep only constrains the immovable subset. Check the final
    // face too: competing planes or insufficient clearance around a pin
    // can leave an intersection even when the pins themselves are clear.
    Box query = bounds(a);
    Triangle end{};
    if (!initial) {
      for (U k = 0; k < 3; ++k) {
        Vec3 v;
        std::copy_n(solved + 3 * full[k], 3, v.begin());
        std::copy_n(v.begin(), 3, end[k].begin());
        query.include({v, v});
      }
    }
    visit(visit, 1, query, [&](U j) {
      Face b = face(j);
      U other = p.owner[b[0]];
      bool fixed = p.pin[b[0]] && p.pin[b[1]] && p.pin[b[2]];
      if (sheet == other && (prescribed || !s.materials[sheet].selfGap))
        return;
      if (initial && j <= i && model.isCloth(other) &&
          !(sheet == other && fixed))
        return;
      for (U k : b) {
        if (!initial && !p.pin[k])
          return;
        if (std::find(full.begin(), full.end(), k) != full.end())
          return;
      }
      auto start = triangle(b, x), finish = triangle(b, y);
      // Check prescribed trajectories regardless of any weld on the
      // mobile part. Only the complete endpoint faces can share a seam.
      // A moving obstacle can also initiate this visit. Keep the
      // obstacle in the oriented (second) slot in either traversal.
      bool reverse = !model.isCloth(sheet) && model.isCloth(other);
      bool conflict = !initial && (reverse
          ? overlaps(start, triangle(a, x), finish, triangle(a, y), 24, s.materials[sheet].backfaceCull)
          : overlaps(triangle(a, x), start, triangle(a, y), finish, 24, s.materials[other].backfaceCull));
      auto left = initial ? triangle(full, x) : end;
      if (!conflict && !overlaps(left, finish, left, finish, 0)) return;
      if (!conflict && !model.linkOffsets.empty()) {
        // A shared corner alone is legal. Opposite edges and free
        // vertices still have to clear the complete opposing face.
        std::array<bool, 3> joinedA{}, joinedB{};
        for (U v = 0; v < 3; ++v) {
          U k = b[v];
          for (U at = model.linkOffsets[k]; at < model.linkOffsets[k + 1]; ++at) {
            auto &link = model.links[model.linkIds[at]];
            auto &sample = initial && !inspect ? link.start : link.end;
            // A notch released at tick zero still shares the initial
            // corner. All subsequent sweeps see independent lips.
            if ((link.cause && !(initial && !inspect && link.release == 0)) ||
                !sample.strength || sample.rest) continue;
            U mate = k == link.a ? link.b : link.a;
            for (U u = 0; u < 3; ++u)
              if (full[u] == mate && left[u] == finish[v]) joinedA[u] = joinedB[v] = true;
          }
        }
        // Points and segments repeat indices. A welded singleton
        // has no independent part, and two incident segments can
        // only overlap beyond their joint along the same ray.
        auto size = [](Face f) -> U {
          return 1u + (f[1] != f[0]) + (f[2] != f[0] && f[2] != f[1]);
        };
        U na = size(full), nb = size(b);
        U shared = std::count(joinedA.begin(), joinedA.end(), true);
        if (shared && (na == 1 || nb == 1)) return;
        if (shared && (na == 2 || nb == 2)) {
          auto clear = [](const Triangle &segment, const auto &joined, const Triangle &other,
                          const auto &mates, U count) {
            U base = std::find(joined.begin(), joined.end(), true) - joined.begin();
            U tip = std::find(joined.begin(), joined.end(), false) - joined.begin();
            if (tip == 3) return true;
            auto d = delta(segment[tip], segment[base]);
            U pivot = std::find(mates.begin(), mates.end(), true) - mates.begin();
            auto u = delta(other[(pivot+1)%3], other[pivot]);
            auto v = delta(other[(pivot+2)%3], other[pivot]);
            if (count == 2) {
              auto ray = dot(u, u) > 0 ? u : v;
              auto n = cross(ray, d);
              return dot(n, n) > 0 || dot(ray, d) < 0;
            }
            auto n = cross(u, v);
            return dot(n, d) != 0 || dot(n, cross(u, d)) < 0 || dot(n, cross(d, v)) < 0;
          };
          if (na == 2 ? clear(left, joinedA, finish, joinedB, nb)
                      : clear(finish, joinedB, left, joinedA, na)) return;
        } else if (shared == 2 && std::count(joinedB.begin(), joinedB.end(), true) == 2) {
          // A common edge separates non-coplanar faces. In the same
          // plane, both free vertices must lie on opposite sides.
          U i = std::find(joinedA.begin(), joinedA.end(), false) - joinedA.begin();
          U j = std::find(joinedB.begin(), joinedB.end(), false) - joinedB.begin();
          auto origin = left[(i+1)%3], edge = delta(left[(i+2)%3], origin);
          auto n = cross(edge, delta(left[i], origin)), v = delta(finish[j], origin);
          if (dot(n, v) != 0 || dot(n, cross(edge, v)) < 0) return;
        } else if (shared == 1) {
          auto independent = [](Triangle t, const auto &joined, const Triangle &other) {
            U free = 0;
            while (free < 3 && joined[free]) ++free;
            if (free == 3) return false;
            for (U k = 0; k < 3; ++k)
              if (joined[k]) t[k] = t[free];
            return overlaps(t, other, t, other, 0);
          };
          if (!independent(left, joinedA, finish) && !independent(finish, joinedB, left)) return;
        }
      }
      // At an output sample an exact touch is not a cut. Both
      // triangles must extend strictly across the other plane.
      auto straddles = [](const Triangle &f, const Triangle &g) {
        auto n = cross(delta(g[1], g[0]), delta(g[2], g[0]));
        bool positive = false, negative = false;
        for (auto v : f) {
          double h = dot(n, delta(v, g[0]));
          positive |= h > 0;
          negative |= h < 0;
        }
        return positive && negative;
      };
      if (inspect) {
        *inspect |= straddles(left, finish) && straddles(finish, left);
        return;
      }
      // Only a pair actually intersecting in the authored pose may
      // lack a side. Refit passes must still catch every new crossing.
      if (open && std::binary_search(open->begin(), open->end(), std::array<U, 2>{i, j}))
        return;
      bool swept = conflict;
      // Authored guide crossings have no preferred side. The swept
      // rest-clearance barrier activates as soon as this pair opens.
      // For a clamped target also require the crossing to have persisted
      // from rest to the start of this sweep. A new pin conflict fails.
      if (sheet == other && !model.strands.points.empty() &&
          full[1] == full[2] && b[1] == b[2]) {
        if (initial) return;
        // A pinned point can itself be shared by two authored clamps.
        // Check the actual conflicting subset, never its mobile extension.
        Face subset = swept ? a : full;
        auto current = triangle(subset, x);
        if (overlaps(current, start, current, start, 0)) {
          auto rest = [&](Face ids) {
            Triangle t;
            for (U k = 0; k < 3; ++k)
              std::copy_n(p.nodes[ids[k]].rest.begin(), 3, t[k].begin());
            return t;
          };
          auto r = rest(subset), q = rest(b);
          if (overlaps(r, q, r, q, 0)) {
            if (!swept) return;
            // The constrained subset of a mobile rod edge is a point.
            // A fixed barycentric coordinate at both ends guarantees
            // incidence throughout the linear sweep, even on rotation.
            auto e = delta(start[1], start[0]);
            double den = dot(e, e);
            double num = dot(delta(current[0], start[0]), e);
            auto u = delta(triangle(subset, y)[0], finish[0]);
            auto v = delta(finish[1], finish[0]);
            bool attached = den > 0 && num >= 0 && num <= den;
            for (U k = 0; k < 3; ++k)
              attached &= u[k] * den == v[k] * num;
            if (attached) return;
          }
        }
      }
      // A mobile endpoint can change on replay. Keep looking for a
      // prescribed crossing, which no refinement can resolve.
      if (!initial && !swept && !prescribed) {
        if (!crossing) crossing = std::array<Face, 2>{full, b};
        return;
      }
      if (!initial)
        throw core::Error(
            "cloth.pin_conflict",
            "Pin conflict at cloth vertex IDs " + ids(a) +
                " with prescribed face " + ids(b),
            "Move the pins or collider apart, or release these pins.");
      // Exactly coplanar layers have no side unless authored motion
      // unambiguously opens them. A stationary floor gives no such cue.
      auto t = triangle(a, x);
      auto n = cross(delta(t[1], t[0]), delta(t[2], t[0]));
      bool planar = true, above = true, below = true;
      // Repeated-corner queries have no normal of their own. Require
      // the entire segment to lie on the target plane before testing motion.
      if (a[0] == a[1] || a[1] == a[2] || a[0] == a[2]) {
        n = cross(delta(start[1], start[0]), delta(start[2], start[0]));
        for (auto v : t)
          planar &= dot(n, delta(v, start[0])) == 0;
      }
      for (auto v : start)
        planar &= dot(n, delta(v, t[0])) == 0;
      for (U u : a)
        for (U v : b) {
          auto d = sub(p.pin[u] ? next[u] : x[u], p.pin[v] ? next[v] : x[v]);
          double opening = dot(n, {d[0], d[1], d[2]});
          above &= opening > 0;
          below &= opening < 0;
        }
      if (planar && (deferPlanar || above || below))
        return;
      if (discover && !prescribed && !fixed && model.isCloth(other) &&
          straddles(left, finish) && straddles(finish, left) &&
          s.closed[a[0]] == UINT32_MAX && s.closed[b[0]] == UINT32_MAX &&
          a[1] != a[2] && b[1] != b[2] && discover->size() < 4ull * m) {
        discover->push_back({i, j});
        return;
      }
      // Bound the trial storage even for quadratically many overlaps.
      if (cuts && !planar && cuts->size() < 4ull * m) {
        Cut cut{a, b, false};
        if (!model.isCloth(other) && s.closed[b[0]] != UINT32_MAX) {
          auto normal = cross(delta(start[1], start[0]), delta(start[2], start[0]));
          // Test the side immediately off this face. A cloth vertex
          // may already be outside through a different wall of the body.
          Point center;
          U axis = 0;
          for (U k = 0; k < 3; ++k) {
            center[k] = (start[0][k] + start[1][k] + start[2][k]) / 3;
            if (std::abs(normal[k]) > std::abs(normal[axis])) axis = k;
          }
          cut.exteriorPositive = normal[axis] > 0;
          rayHits(center, axis, j, [&](U solid) {
            if (solid == s.closed[b[0]]) cut.exteriorPositive = !cut.exteriorPositive;
          });
          double len = std::sqrt(dot(normal, normal));
          if (len)
            for (auto v : t)
              cut.depth = std::max(cut.depth, dot(normal, delta(v, start[0])) *
                                                  (cut.exteriorPositive ? -1 : 1) / len);
        }
        cuts->push_back(cut);
        return;
      }
      throw core::Error("cloth.overlap",
                        "Initial overlap between vertices " + ids(a) + " and " +
                            ids(b),
                        "Separate these faces or release their pins before baking.");
    });
  }
  if (crossing) {
    const auto &[full, b] = *crossing;
    throw core::Error(
        "cloth.contact",
        "Cloth face " + ids(full) + " (free vertex IDs " + ids(full, true) +
            ") intersects prescribed face " + ids(b) + " at the end of the step.",
        "Reduce relative speed or increase the sampling rate.");
  }
  if (inspect || !initial || (cuts && !cuts->empty()) || s.patches.empty())
    return clearance;
  // With no surface crossings, containment is constant on each connected
  // cloth patch. Keep parity separate for disconnected solid components.
  std::vector<bool> inside(x.size());
  std::vector<U> touched;
  for (U i : s.patches) {
    rayHits({x[i][0], x[i][1], x[i][2]}, 0, UINT32_MAX, [&](U solid) {
      inside[solid] = !inside[solid];
      touched.push_back(solid);
    });
    for (U j : touched)
      if (inside[j])
        throw core::Error(
            "cloth.overlap",
            "Initial cloth vertex " + std::to_string(i) +
                " is inside the closed collider containing vertex " +
                std::to_string(j),
            "Move the cloth outside the solid before baking.");
    touched.clear();
  }
  return clearance;
}
} // namespace physika::deformable::clearance
