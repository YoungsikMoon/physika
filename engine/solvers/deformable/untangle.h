// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "clearance.h"
#include <map>
#include <numeric>

namespace physika::deformable::clearance {
// Global intersection analysis (Baraff, Witkin & Kass, 2003). Removing
// pierced edges splits the material into regions without requiring a
// consistent winding across seams. Compare material area across the cut.
inline void project(const Model &model, std::vector<Vec3> &x,
                    std::vector<Cut> &cuts) {
  std::stable_sort(cuts.begin(), cuts.end(), [](const Cut &a, const Cut &b) {
    return a.depth < b.depth;
  });
  const auto &p = model.points;
  const auto &s = model.surface;
  auto point = [&](U i) -> Point { return {x[i][0], x[i][1], x[i][2]}; };
  auto difference = [&](U i, U j) { return delta(point(i), point(j)); };
  auto normal = [&](Face f) {
    return cross(difference(f[1], f[0]), difference(f[2], f[0]));
  };
  using Edge = std::pair<U, U>;
  auto edge = [](U i, U j) -> Edge { return std::minmax(i, j); };
  using Interval = std::pair<double, double>;
  std::map<Edge, Interval> crossed;
  auto split = [&](Face a, Face b) {
    auto n = normal(b);
    for (U k = 0; k < 3; ++k) {
      U i = a[k], j = a[(k + 1) % 3];
      if (dot(n, difference(i, b[0])) * dot(n, difference(j, b[0])) > 0)
        continue;
      auto side = [&](U u, U v) {
        return dot(difference(j, i), cross(difference(u, i), difference(v, i)));
      };
      double l = side(b[0], b[1]), m = side(b[1], b[2]), r = side(b[2], b[0]);
      if (std::min({l, m, r}) >= 0 || std::max({l, m, r}) <= 0) {
        auto key = edge(i, j);
        double a0 = std::abs(dot(n, difference(key.first, b[0])));
        double a1 = std::abs(dot(n, difference(key.second, b[0])));
        double fraction = a0 + a1 ? a0 / (a0 + a1) : .5;
        auto &span = crossed.try_emplace(key, fraction, fraction).first->second;
        span.first = std::min(span.first, fraction);
        span.second = std::max(span.second, fraction);
      }
    }
  };
  for (auto &cut : cuts) {
    split(cut.a, cut.b);
    split(cut.b, cut.a);
  }
  std::vector<U> parent(x.size()), size(x.size(), 1);
  std::iota(parent.begin(), parent.end(), 0u);
  auto root = [&](U i) {
    while (parent[i] != i)
      i = parent[i] = parent[parent[i]];
    return i;
  };
  for (U t = 0; t < s.triangles.size(); t += 3)
    for (U k = 0; k < 3; ++k) {
      U i = s.triangles[t + k], j = s.triangles[t + (k + 1) % 3];
      if (crossed.count(edge(i, j)))
        continue;
      U a = root(i), b = root(j);
      if (a == b)
        continue;
      if (size[a] < size[b])
        std::swap(a, b);
      parent[b] = a;
      size[a] += size[b];
    }

  // A straight cut clips a triangle at two edge fractions. Their product
  // is the fraction of rest area on the isolated corner's side (affine
  // invariance). Count each piece once, including on a refined mesh.
  std::vector<double> area(x.size());
  auto rest = [&](U i) -> Point {
    auto v = p.position[i];
    return {v[0], v[1], v[2]};
  };
  auto fractions = [&](U i, U j) -> Interval {
    auto it = crossed.find(edge(i, j));
    if (it == crossed.end())
      return {1., 1.};
    auto [lo, hi] = it->second;
    return i < j ? Interval{lo, hi} : Interval{1 - hi, 1 - lo};
  };
  for (U t = 0; t < s.triangles.size(); t += 3) {
    U i = s.triangles[t], j = s.triangles[t + 1], k = s.triangles[t + 2];
    auto n = cross(delta(rest(j), rest(i)), delta(rest(k), rest(i)));
    double a = std::sqrt(dot(n, n));
    if (root(i) == root(j) && root(i) == root(k)) {
      area[root(i)] += a;
      continue;
    }
    if (root(i) == root(j))
      std::swap(i, k);
    else if (root(i) == root(k))
      std::swap(i, j);
    if (root(j) == root(k)) {
      // Only the material up to the nearest crossing belongs to
      // each end. A strip between contours belongs to neither end.
      auto [nearJ, farJ] = fractions(i, j);
      auto [nearK, farK] = fractions(i, k);
      area[root(i)] += nearJ * nearK * a;
      area[root(j)] += (1 - farJ * farK) * a;
    } else {
      // Multiple contours within one face leave no unique chord.
      for (U u : {i, j, k})
        area[root(u)] += a / 3;
    }
  }

  auto fixed = [&](Face f) {
    return p.pin[f[0]] && p.pin[f[1]] && p.pin[f[2]];
  };
  // Prefer the shorter correction when the cut does not split the sheet.
  for (auto &cut : cuts) {
    Face a = cut.a, b = cut.b;
    bool body = !model.isCloth(p.owner[b[0]]);
    if (body && s.closed[b[0]] != UINT32_MAX) {
      // At a convex corner the shallower correction can clear both
      // walls. Do not then push through the second infinite plane.
      Triangle t{point(a[0]), point(a[1]), point(a[2])};
      Triangle u{point(b[0]), point(b[1]), point(b[2])};
      if (!overlaps(t, u, t, u, 0))
        continue;
    }
    auto score = [&](Face f, Face g) {
      auto n = normal(g);
      double pos = 0, neg = 0, balance = 0;
      double pinned = 0;
      for (U i : f) {
        double h = dot(n, difference(i, g[0]));
        if (p.pin[i])
          pinned += h;
        // A region straddling the plane cannot determine the exit.
        // Otherwise charge its area once to the side it occupies.
        bool count = h != 0;
        for (U j : f) {
          if (i == j || root(i) != root(j))
            continue;
          double other = dot(n, difference(j, g[0]));
          if (h * other < 0 || (other != 0 && j < i))
            count = false;
        }
        if (count)
          balance += std::copysign(area[root(i)], h);
        pos = std::max(pos, h);
        neg = std::max(neg, -h);
      }
      // Solid parity and one-sided colliders prescribe the exterior.
      // On a two-sided fixed plane a pin cannot follow the smaller region.
      bool positive = balance == 0 ? neg <= pos : balance > 0;
      if (body && s.closed[g[0]] != UINT32_MAX)
        positive = cut.exteriorPositive;
      else if (body && s.materials[p.owner[g[0]]].backfaceCull)
        positive = true;
      else if (fixed(g) && pinned != 0)
        positive = pinned > 0;
      double depth = positive ? neg : pos;
      double area2 = dot(n, n);
      return std::pair{area2 ? depth * depth / area2
                             : std::numeric_limits<double>::infinity(),
                       positive};
    };
    auto choice = score(a, b);
    if (!body && !fixed(b)) {
      auto reverse = score(b, a);
      if (fixed(a) || reverse.first < choice.first) {
        choice = reverse;
        std::swap(a, b);
      }
    }
    auto n = normal(b);
    double len = std::sqrt(dot(n, n));
    if (!len)
      continue;
    for (double &v : n)
      v *= (choice.second ? 1 : -1) / len;
    // Enforce all nine projected inequalities. A positive minimum
    // separates the convex hulls. Pins have zero inverse mass.
    for (U i : a)
      for (U j : b) {
        double wi = p.inverseMass[i], wj = p.inverseMass[j];
        if (!(wi + wj))
          continue;
        double gap = .15 * std::min(p.spacing[i], p.spacing[j]);
        // The projection of half a rounding cell is half the L1
        // norm of the projected steps, at most sqrt(3)/2 of their
        // L2 norm. Scale by the endpoint's share of the correction.
        // At a touch only one endpoint needs a representable step.
        auto resolution = [&](U u, double sign) {
          double sum = 0;
          for (U k = 0; k < 3; ++k) {
            float v = x[u][k] + model.origin[k];
            float toward = std::copysign(std::numeric_limits<float>::infinity(),
                                         float(sign * n[k]));
            double step = n[k] * (std::nextafter(v, toward) - v);
            sum += step * step;
          }
          return std::sqrt(sum);
        };
        double quantum = std::numeric_limits<double>::infinity();
        if (wi) quantum = resolution(i, 1) * (wi + wj) / wi;
        if (wj) quantum = std::min(quantum, resolution(j, -1) * (wi + wj) / wj);
        gap = std::max(gap, quantum);
        double d = gap - dot(n, difference(i, j));
        if (d <= 0)
          continue;
        for (U k = 0; k < 3; ++k) {
          double step = d * n[k] / (wi + wj);
          x[i][k] += float(step * wi);
          x[j][k] -= float(step * wj);
        }
      }
  }
}

// Only commit a complete contour elimination. The normal swept contact
// solver never receives an intermediate projection or a modified rest shape.
inline bool untangle(Model &model, const std::vector<U> &order,
                     bool deferPlanar, std::vector<Cut> &cuts, const Crossings &open) {
  auto &x = model.points.position;
  if (cuts.empty())
    return false;
  auto trial = x;
  constexpr U limit = 16;
  for (U pass = 1; pass <= limit; ++pass) {
    project(model, trial, cuts);
    // Relax imported edge lengths between contact sweeps. Use the
    // original geometry, never a sewing or shrink target.
    const auto &p = model.points;
    const auto &faces = model.surface.triangles;
    for (U sweep = 0; sweep < 6; ++sweep)
      for (U t = 0; t < faces.size(); t += 3)
        for (U k = 0; k < 3; ++k) {
          // Rods are encoded as (i, j, j). Relax their single edge once.
          if (k && faces[t + 1] == faces[t + 2])
            break;
          U i = faces[t + k], j = faces[t + (k + 1) % 3];
          if (trial[i] == x[i] && trial[j] == x[j])
            continue;
          float wi = p.inverseMass[i], wj = p.inverseMass[j];
          auto d = sub(trial[i], trial[j]);
          float l = length(d);
          if (!l || !(wi + wj))
            continue;
          float step = .7f * (1 - length(sub(x[i], x[j])) / l) / (wi + wj);
          for (U axis = 0; axis < 3; ++axis) {
            trial[i][axis] -= wi * step * d[axis];
            trial[j][axis] += wj * step * d[axis];
          }
        }
    // Relaxation can free a cut or move its neighbour into contact.
    // Refit before projecting so an obsolete plane cannot push the
    // cloth through another layer on the opposite side.
    cuts.clear();
    check(model, order, trial, nullptr, 0, &cuts, deferPlanar, nullptr, &open);
    if (!cuts.empty()) project(model, trial, cuts);
    // Certify the positions that can actually be stored in world space.
    for (U i = 0; i < trial.size(); ++i)
      if (trial[i] != x[i])
        for (U k = 0; k < 3; ++k)
          trial[i][k] = (trial[i][k] + model.origin[k]) - model.origin[k];
    // Do not trade a crossing for a collapsed or nonfinite panel.
    for (U t = 0; t < faces.size(); t += 3) {
      U i = faces[t], j = faces[t + 1], k = faces[t + 2];
      if (trial[i] == x[i] && trial[j] == x[j] && trial[k] == x[k])
        continue;
      auto measure2 = [&](const auto &positions) {
        auto at = [&](U u) -> Point {
          auto v = positions[u];
          return {v[0], v[1], v[2]};
        };
        auto edge = delta(at(j), at(i));
        auto n = j == k ? edge : cross(edge, delta(at(k), at(i)));
        return dot(n, n);
      };
      double a = measure2(trial);
      if (!std::isfinite(a) || a <= 1e-8 * measure2(x))
        throw core::Error("cloth.overlap",
                          "Untangling would collapse geometry at vertex " +
                              std::to_string(i),
                          "Separate the intersecting panels near this vertex.");
    }
    cuts.clear();
    check(model, order, trial, nullptr, 0, pass == limit ? nullptr : &cuts,
          deferPlanar, nullptr, &open);
    if (cuts.empty()) {
      // Surface area alone cannot certify a solid's signed volume. Only
      // commit garment repairs that leave the solid configuration intact.
      for (const auto &tet : model.tets)
        for (U i : tet.vertices)
          if (trial[i] != x[i])
            throw core::Error("cloth.overlap",
                              "Garment repair would move solid vertex " + std::to_string(i),
                              "Separate the solid and garment before baking.");
      std::copy(trial.begin(), trial.end(), x.begin());
      return true;
    }
  }
  return false;
}
} // namespace physika::deformable::clearance
