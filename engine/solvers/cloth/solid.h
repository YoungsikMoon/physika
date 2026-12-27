// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solvers/deformable/solve.h"
#include <algorithm>
#include <array>
#include <istream>
#include <map>
#include <stdexcept>

namespace physika::deformable {
// B3 carries a conforming volume mesh. Reconstruct its oriented boundary
// independently so a missing or internal contact face cannot enter the BVH.
inline void readSolid(std::istream &in, Model &model, U count, U cells, float viscosity, Distances &rows) {
  auto require = [&](bool ok) {
    if (!in || !ok)
      throw std::runtime_error("Invalid solid. Remesh a closed surface with positive tetrahedra "
                               "and use finite elastic constants.");
  };
  float young = 0, poisson = 0, density = 0;
  in >> young >> poisson >> density;
  require(cells && cells <= 1000000 && young > 0 && density > 0 &&
          poisson > -1 && poisson < .5f);
  float twiceShear = young / (1 + poisson), bulk = young / (3 * (1 - 2 * poisson));
  auto &p = model.points;
  std::vector<double> mass(count);
  std::map<std::pair<U,U>, double> dashpots;
  using Face = std::array<U, 3>;
  std::map<Face, int> boundary;
  auto face = [&](U a, U b, U c, bool exterior) {
    Face key{a,b,c};
    int sign = ((a>b) ^ (b>c) ^ (a>c)) ? -1 : 1;
    std::sort(key.begin(), key.end());
    auto [it, added] = boundary.emplace(key, sign);
    if (exterior) require(added);
    else if (!added) {
      require(it->second == -sign);
      it->second = 0;
    }
  };
  auto &tri = model.surface.triangles;
  for (size_t i = 0; i < tri.size(); i += 3)
    if (tri[i] < count) face(tri[i], tri[i+2], tri[i+1], true);
  for (U i = 0; i < cells; ++i) {
    U a = 0, b = 0, c = 0, d = 0;
    in >> a >> b >> c >> d;
    require(a < count && b < count && c < count && d < count);
    auto relative = [&](U j) { return sub(p.position[j], p.position[a]); };
    auto u = relative(b), v = relative(c), w = relative(d);
    float volume = (u[0]*(v[1]*w[2]-v[2]*w[1]) + u[1]*(v[2]*w[0]-v[0]*w[2])
                  + u[2]*(v[0]*w[1]-v[1]*w[0])) / 6;
    // Same dimensionless conditioning test as solid.cell_quality.
    float ab = length(u), ac = length(v), ad = length(w);
    float bc = length(sub(u,v)), bd = length(sub(u,w)), cd = length(sub(v,w));
    float span = std::max({ab,ac,ad,bc,bd,cd});
    float product = std::max({ab*ac*ad,ab*bc*bd,ac*bc*cd,ad*bd*cd});
    require(volume > 1e-7f*span*span*span && std::isfinite(volume) &&
            6*volume > 2.5e-5f*product);
    face(b,c,d,false);
    face(a,d,c,false);
    face(a,b,d,false);
    face(a,c,b,false);
    for (U j : {a,b,c,d}) {
      mass[j] += density * double(volume) / 4;
      for (U k : {a,b,c,d})
        if (j < k) {
          float l = length(sub(p.position[j],p.position[k]));
          p.spacing[j] = std::min(p.spacing[j], l);
          p.spacing[k] = std::min(p.spacing[k], l);
          // Share each cell's dissipation equally across its six directions.
          // Under uniform strain rate r, sum(c * (r*l)^2) = viscosity * V * r^2.
          if (viscosity > 0)
            dashpots[{j,k}] += double(viscosity) * volume / (6. * l * l);
        }
    }
    auto dual = [volume](Vec3 x, Vec3 y) {
      return Vec3{(x[1]*y[2]-x[2]*y[1])/(6*volume),
                  (x[2]*y[0]-x[0]*y[2])/(6*volume),
                  (x[0]*y[1]-x[1]*y[0])/(6*volume)};
    };
    auto B = dual(v,w), C = dual(w,u), D = dual(u,v);
    Tet tet{{a,b,c,d}, {}, volume, twiceShear/2, bulk};
    for (U k = 0; k < 3; ++k) tet.inverse[k] = {B[k],C[k],D[k]};
    require(twiceShear*volume > 0 && bulk*volume > 0 && std::isfinite((twiceShear+bulk)*volume));
    model.tets.push_back(tet);
  }
  for (auto &[pair, coefficient] : dashpots) {
    auto [a,b] = pair;
    float l = length(sub(p.position[a],p.position[b]));
    Edge e{a,b,l,-1,l,0};
    e.compression = -1;
    e.tensionDamping = e.compressionDamping = float(coefficient);
    require(std::isfinite(e.tensionDamping));
    rows.add(e, p.pin[a] && p.pin[b]);
  }
  for (auto &item : boundary) require(item.second == 0);
  for (U i = 0; i < count; ++i) {
    float inverse = float(1 / mass[i]);
    require(inverse > 0 && std::isfinite(inverse));
    p.inverseMass[i] = p.pin[i] ? 0 : inverse;
  }
}
} // namespace physika::deformable
