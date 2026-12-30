// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solve.h"
#include "kernels/laws/chamber.h"
#include <algorithm>
#include <map>

namespace physika::deformable {
double chamberSteps(const Model &model, const Chamber &ch, const float *pose,
                    float first, float last, float fps) {
  // Use the committed local pose uploaded to prediction, including on resume.
  // The same corner lists as the device give grad V averaged over quad diagonals.
  const auto &points = model.points;
  const auto &mat = model.surface.materials[points.owner[ch.root]];
  const auto &incident = model.surface.incident;
  const float *origin = pose + 3*ch.root;
  double volume = 0, mobility = 0, inversePatch = 0;
  for (U j = ch.first; j < ch.first + ch.count; ++j) {
    const auto &block = model.blocks[j];
    for (U k = 0; k < block.size; ++k) {
      U i = incident[block.points+k];
      const auto &node = points.nodes[i];
      const float *x = pose + 3*i;
      double g[3]{};
      for (U t = node.first; t < node.end; t += 3) {
        const float *b = pose + 3*incident[t];
        const float *c = pose + 3*incident[t+1];
        const float *d = pose + 3*incident[t+2];
        for (U a = 0; a < 3; ++a) {
          U u = (a+1)%3, v = (a+2)%3;
          g[a] += ((double(b[u])-d[u])*(double(c[v])+d[v]-2.*x[v]) -
                   (double(b[v])-d[v])*(double(c[u])+d[u]-2.*x[u])) / 12;
        }
      }
      // V is homogeneous of degree three about any fixed origin.
      for (U a = 0; a < 3; ++a) volume += (double(x[a])-origin[a])*g[a];
      if (!points.pin[i]) {
        for (double value : g) mobility += value*value*points.inverseMass[i]*node.pressureWeight;
        inversePatch = std::max(inversePatch, 1. / (double(mat.density)*points.spacing[i]));
      }
    }
  }
  volume *= ch.orientation / 3.;
  if (!(float(volume)>0) || !std::isfinite(float(volume)))
    throw core::Error("cloth.chamber", "Pressure chamber inverted.", "Restore a positive enclosed volume.");
  // Over a linear target interval pressure and stiffness of the law
  // peak at an endpoint.
  float gauge = 0, stiffness = 0;
  for (float target : {first, last}) {
    gauge = std::max(gauge, std::abs(chamberPressure(ch.scale, mat.pressure, target, float(volume))));
    stiffness = std::max(stiffness, chamberStiffness(ch.scale, mat.pressure, target, float(volume)));
  }
  // For g = grad V, dx = dt² P M^-1 W g. Limit |g^T dx| / |V|
  // to the same 1% as the local kick relative to the shortest free edge.
  double rate2 = gauge * std::max(inversePatch, mobility / volume) / .01;
  // Rank-one gas mode, omega² = -dP/dV * g^T M^-1 W g.
  rate2 = std::max(rate2, stiffness * mobility / 100.);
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
                      "For open panels set Custom Volume to zero.");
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
    double volume = 0;
    auto triangle = [&](U i, U j, U k, U weight) {
      auto a = sub(x[i], x[root]), b = sub(x[j], x[root]), c = sub(x[k], x[root]);
      for (U d = 0; d < 3; ++d) {
        U u = (d + 1) % 3, v = (d + 2) % 3;
        volume += weight * a[d] * (double(b[u]) * c[v] - double(b[v]) * c[u]);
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
          corners[a].insert(corners[a].end(), {b, c, quad[(j + 3) % 4]});
        }
      }
    }
    volume /= 12;
    if (!std::isfinite(float(volume)) || !float(volume)) fail();
    U points = s.incident.size();
    s.incident.insert(s.incident.end(), vertices.begin(), vertices.end());
    float target = load.target < 0 ? float(std::abs(volume)) : load.target;
    for (U i : vertices) {
      nodes[i].first = s.incident.size();
      s.incident.insert(s.incident.end(), corners[i].begin(), corners[i].end());
      nodes[i].end = s.incident.size();
    }
    U first = model.blocks.size();
    // A uniform load only needs the volume gradient at each point.
    constexpr U width = 16;
    for (U j = 0; j < vertices.size(); j += width)
      model.blocks.push_back({root, points + j, std::min(width, U(vertices.size()) - j)});
    rows.push_back({root, first, U(model.blocks.size()) - first, U(vertices.size()),
                    target,
                    volume < 0 ? -1.f : 1.f, load.scale});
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
