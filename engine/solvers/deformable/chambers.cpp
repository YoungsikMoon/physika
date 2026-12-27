// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solve.h"
#include <algorithm>
#include <map>

namespace physika::deformable {
double ChamberRate::required(const Chamber &ch, const Fabric &mat, float first, float last,
                             float fps) const {
  // Over a linear target interval the capped gauge pressure is monotone.
  // Its magnitude peaks at an endpoint. The gas tangent can peak inside
  // the interval, just before the cap makes the derivative zero.
  double cap = std::abs(mat.pressure) + 200.;
  auto ratio = [&](float target) { return target > 1e-6f ? target / volume : 1.; };
  double low = ratio(std::min(first, last)), high = ratio(std::max(first, last));
  auto gauge = [&](double r) { return std::abs(mat.pressure + std::min(r - 1., cap)); };
  double pressure = ch.scale * std::max(gauge(low), gauge(high));
  // For g = grad V, dx = dt² P M^-1 W g. Limit |g^T dx| / |V|
  // to the same 1% as the local kick relative to the shortest free edge.
  double rate2 = pressure * std::max(inversePatch, mobility / volume) / .01;
  // Rank-one gas mode, omega² = -dP/dV * g^T M^-1 W g.
  if (last > 1e-6f && low - 1. <= cap) {
    double omega2 = ch.scale * std::min(high, cap + 1.) / volume * mobility;
    rate2 = std::max(rate2, omega2 / 100.);
  }
  return std::sqrt(rate2) / fps;
}

// Traverse face neighbours only. Sewing edges cannot seal a boundary or
// exchange gas. A single ring around each point rules out pinched shells.
void buildChambers(Model &model, const std::vector<Pressure> &settings,
                   const std::vector<U> &diagonal, double &demand) {
  auto &x = model.points.position;
  auto &owner = model.points.owner;
  auto &nodes = model.points.nodes;
  auto &s = model.surface;
  auto &rows = model.chambers;
  auto fail = [] {
    throw core::Error("cloth.chamber", "Cloth pressure requires closed manifold shells.",
                      "Seal open edges in the positive-weight faces, split pinches and recalculate normals. "
                      "For open panels set Custom Volume and fluid density to zero.");
  };
  std::vector<U> vertices, faces;
  if (std::none_of(settings.begin(), settings.end(), [](auto &p) { return p.enabled; })) return;
  // A masked corner removes its whole collision triangle. Fractional
  // weights change nodal forces only, never the geometric volume.
  auto active = [&](U t) {
    auto f = &s.triangles[3 * t];
    return nodes[f[0]].pressureWeight && nodes[f[1]].pressureWeight && nodes[f[2]].pressureWeight;
  };
  std::vector<std::vector<U>> corners(x.size());
  std::vector<std::array<double, 3>> gradient(x.size());
  for (U root = 0; root < x.size(); ++root) {
    auto &load = settings[owner[root]];
    if (!load.enabled || nodes[root].chamber) continue;
    if (std::none_of(s.incident.begin() + s.offsets[root],
                     s.incident.begin() + s.offsets[root + 1], active))
      continue;
    vertices.clear();
    faces.clear();
    vertices.push_back(root);
    U id = U(rows.size()) + 1;
    nodes[root].chamber = id;
    for (size_t k = 0; k < vertices.size(); ++k) {
      U i = vertices[k];
      std::map<U, U> ring;
      for (U j = s.offsets[i]; j < s.offsets[i + 1]; ++j) {
        U t = s.incident[j];
        if (!active(t)) continue;
        auto f = &s.triangles[3 * t];
        U a = f[0] == i ? 0 : f[1] == i ? 1 : 2;
        U b = f[(a + 1) % 3], c = f[(a + 2) % 3];
        if (!ring.emplace(b, c).second) fail();
        if (!a) faces.push_back(t);
        if (!nodes[b].chamber) {
          nodes[b].chamber = id;
          vertices.push_back(b);
        }
      }
      if (ring.empty()) fail();
      U start = ring.begin()->first, v = start;
      do {
        auto it = ring.find(v);
        if (it == ring.end()) fail();
        v = it->second;
        ring.erase(it);
      } while (v != start);
      if (!ring.empty()) fail();
    }
    std::sort(faces.begin(), faces.end());
    // Average both triangulations of each quad. A single diagonal
    // gives two corners twice the load of the others on a flat panel.
    U begin = s.incident.size();
    double volume = 0;
    auto triangle = [&](U i, U j, U k, U weight) {
      if (load.density != 0) {
        U t = s.incident.size();
        s.incident.insert(s.incident.end(), {i, j, k, weight});
        for (U v : {i, j, k}) corners[v].push_back(t);
      }
      auto a = sub(x[i], x[root]), b = sub(x[j], x[root]), c = sub(x[k], x[root]);
      for (U d = 0; d < 3; ++d) {
        U u = (d + 1) % 3, v = (d + 2) % 3;
        volume += weight * a[d] * (double(b[u]) * c[v] - double(b[v]) * c[u]);
        // One third of the oriented face area per corner (m²).
        double area = weight * ((double(b[u])-a[u])*(double(c[v])-a[v]) -
                                (double(b[v])-a[v])*(double(c[u])-a[u])) / 12;
        for (U point : {i,j,k}) gradient[point][d] += area;
      }
    };
    for (size_t k = 0; k < faces.size(); ++k) {
      U t = faces[k];
      auto f = &s.triangles[3 * t];
      // A partially masked quad retains only its actual unmasked triangle.
      bool quad = diagonal[t] != x.size();
      if (quad) quad = active(diagonal[t] == f[1] ? t + 1 : t - 1);
      if (!quad) {
        triangle(f[0], f[1], f[2], 2);
        if (load.density == 0)
          for (U j = 0; j < 3; ++j) {
            U b = f[(j + 1) % 3], c = f[(j + 2) % 3];
            corners[f[j]].insert(corners[f[j]].end(), {b, c, c});
          }
      } else {
        if (++k == faces.size() || faces[k] != t + 1) fail();
        U quad[] = {f[0], f[1], f[2], f[5]};
        for (U j = 0; j < 4; ++j) {
          U a = quad[j], b = quad[(j + 1) % 4], c = quad[(j + 2) % 4];
          triangle(a, b, c, 1);
          if (load.density == 0)
            corners[a].insert(corners[a].end(), {b, c, quad[(j + 3) % 4]});
        }
      }
    }
    volume /= 12;
    if (!std::isfinite(float(volume)) || !float(volume)) fail();
    U triangles = (s.incident.size() - begin) / 4;
    U points = s.incident.size();
    s.incident.insert(s.incident.end(), vertices.begin(), vertices.end());
    // Imported material has equal vertex masses. A pin's contribution
    // to mean acceleration is prescribed, independent of chamber load.
    // Estimate the pressure kick dt² P / areal density. Limit it to
    // 1% of the shortest free link. At equilibrium the gauge kick
    // vanishes but the tangent stiffness of the gas remains.
    float target = load.target < 0 ? float(std::abs(volume)) : load.target;
    const auto &mat = s.materials[owner[root]];
    double mobility = 0, inversePatch = 0;
    U free = 0;
    for (U i : vertices) {
      if (!model.points.pin[i]) {
        ++free;
        for (double g : gradient[i])
          mobility += g*g * model.points.inverseMass[i] * nodes[i].pressureWeight;
        inversePatch = std::max(inversePatch, 1. / (double(mat.density) * model.points.spacing[i]));
      }
      nodes[i].first = s.incident.size();
      s.incident.insert(s.incident.end(), corners[i].begin(), corners[i].end());
      nodes[i].end = s.incident.size();
    }
    U first = model.blocks.size();
    // A uniform load only needs the volume gradient at each point.
    // A density gradient also needs per-triangle hydrostatic moments.
    U width = load.density == 0 ? 16 : 128;
    for (U j = 0; j < std::max(triangles, U(vertices.size())); j += width) {
      U pointCount = j < vertices.size() ? std::min(width, U(vertices.size()) - j) : 0;
      model.blocks.push_back({root, begin + 4 * j, j < triangles ? std::min(width, triangles - j) : 0,
                              points + j, pointCount});
    }
    rows.push_back({root, first, U(model.blocks.size()) - first, U(vertices.size()),
                    target,
                    volume < 0 ? -1.f : 1.f, load.scale, load.density,
                    float(free) / vertices.size()});
    model.chamberRates.push_back({std::abs(volume), mobility, inversePatch});
  }
  auto &w = model.points.inverseMass;
  for (const auto &e : model.distances.edges) {
    // Pressure excites the normal mode of every curved hinge. The
    // chord Jacobian distributes motion over all four endpoints.
    if (e.c == UINT32_MAX || e.initial == 0 ||
        !(nodes[e.a].chamber || nodes[e.b].chamber || nodes[e.c].chamber || nodes[e.d].chamber)) continue;
    auto square = [](double a) { return a * a; };
    double mobility = w[e.a] * square(1 - e.fraction) + w[e.b] * square(e.fraction) +
                      w[e.c] * square(1 - e.projection) + w[e.d] * square(e.projection);
    double steps = std::ceil(std::sqrt(mobility / (100. * e.compliance)) / model.fps);
    demand = std::max(demand, steps);
  }
}
} // namespace physika::deformable
