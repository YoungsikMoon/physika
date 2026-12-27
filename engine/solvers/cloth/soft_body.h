// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solvers/deformable/solve.h"
#include "solid.h"
#include <algorithm>
#include <istream>
#include <stdexcept>

namespace physika::deformable {
// B2 is a fixed mesh followed by prescribed surfaces and the same motion
// samples as mapped cloth. Singletons and segments are lower-dimensional
// swept simplices. They have no fabricated area, mass or bend constraints.
inline Model readSoftBody(std::istream &in) {
  auto require = [&](bool ok, const char *what) {
    if (!in || !ok) throw std::runtime_error(std::string("Invalid Soft Body ") + what);
  };
  Model model{};
  auto &p = model.points;
  auto &s = model.surface;
  std::string version;
  U n = 0, m = 0, sheets = 0, links = 0;
  in >> version;
  const bool solid = version == "B3";
  require(solid || version == "B2", "stream version. Re-export the shot with this build.");
  in >> sheets >> n >> m >> links >> model.frames >> model.fps
     >> model.quality >> model.maxSteps >> model.plastic;
  require(n && n <= 1000000 && m && m <= 2000000 && links <= 8000000 &&
          sheets && sheets <= n && model.frames && model.fps >= 1 && model.fps <= 1e6 &&
          model.quality && model.quality <= model.maxSteps && model.maxSteps <= 512 &&
          model.plastic >= 0 && model.plastic <= 1, "mesh, speed or substep limits");
  model.baseSteps = model.contactSteps = model.quality;
  // Quality controls the swept interval. The elastic substeps already
  // include the authored minimum and adaptive error bound.
  model.quality = 1;
  s.materials.resize(sheets);
  s.dynamic.resize(sheets);
  s.closed.assign(n, UINT32_MAX);
  U count = 0;
  float airDrag = 0, viscosity = 0;
  for (U i = 0; i < sheets; ++i) {
    U size = 0;
    auto &f = s.materials[i];
    in >> size >> f.shell >> f.contactDrag >> f.backfaceCull;
    require(size && size <= n - p.owner.size() && f.shell > 0 && f.contactDrag >= 0 &&
            f.backfaceCull <= 1, "collision surface");
    p.owner.insert(p.owner.end(), size, i);
    model.shell = std::max(model.shell, f.shell);
    f.entrainment = 0;
    f.includePartnerShell = 1;
    f.diffusion = -1; // No fabric velocity diffusion on a spring graph.
    if (!i) {
      count = size;
      model.minShell = f.shell;
      in >> airDrag >> (solid ? viscosity : f.aero) >> f.ballStiff >> f.ballDamp;
      if (solid) {
        f.drag = airDrag;
        airDrag = 0;
        require(f.drag >= 0 && viscosity >= 0 && std::isfinite(viscosity) && !f.ballStiff && !f.ballDamp, "solid drag");
      }
      require(airDrag >= 0 && f.ballStiff >= 0 && f.ballDamp >= 0 && f.ballDamp <= 16,
              "air or ball settings");
    }
  }
  require(p.owner.size() == n, "surface ranges");
  // A point has no material thickness. Its support footprint comes
  // from the other surface, including for a moving prescribed mesh.
  if (sheets > 1) {
    model.supportSpan = model.shell;
    for (U i = 1; i < sheets; ++i)
      model.supportSpan = std::min(model.supportSpan, s.materials[i].shell);
  }
  p.velocity.resize(n);
  p.nodes.resize(n);
  p.spacing.assign(n, 1e30f);
  for (U i = 0; i < n; ++i) {
    auto &a = p.nodes[i];
    for (float &v : a.rest) in >> v;
    p.position.push_back(a.rest);
    U pin = 1;
    float mass = 1;
    if (i < count) {
      a.airDrag = airDrag;
      if (solid) in >> pin >> a.goal >> a.goalDamping;
      else in >> mass >> pin >> a.goal >> a.goalDamping >> a.radius;
      require(mass >= 0 && pin <= 1 && a.goal >= 0 && a.goalDamping >= 0 && a.radius >= 0,
              "mass, goal or radius");
      if (a.radius > 0) {
        s.materials[0].ballCount = count;
        p.spacing[i] = a.radius;
      }
      if (!pin) s.dynamic[0] = true;
    }
    require(pin || (mass > 0 && std::isfinite(1 / mass)),
            "mass. Give free points positive mass in kg or pin them.");
    p.inverseMass.push_back(pin ? 0 : 1 / mass);
    p.pin.push_back(pin);
  }
  std::vector<std::vector<U>> faces(n), neighbors(n);
  for (U i = 0; i < m; ++i) {
    U a = 0, b = 0, c = 0;
    in >> a >> b >> c;
    require(a < n && b < n && c < n && p.owner[a] == p.owner[b] && p.owner[b] == p.owner[c],
            "contact primitive");
    for (U v : {a,b,c}) {
      s.triangles.push_back(v);
      if (faces[v].empty() || faces[v].back() != i) faces[v].push_back(i);
    }
  }
  Distances rows(n);
  if (solid) {
    readSolid(in, model, count, links, viscosity, rows);
    // With no free point there is no elastic clock. Certify the authored
    // chord first, without quantizing intermediate positions in world
    // space. Keep baseSteps as the authored subdivision for refinement.
    if (!s.dynamic[0]) model.contactSteps = 1;
    links = 0;
  }
  bool generated = false;
  for (U i = 0; i < links; ++i) {
    U a = 0, b = 0, structural = 0;
    float rest = 0, pull = 0, push = 0, damping = 0;
    in >> a >> b >> rest >> pull >> push >> damping >> structural;
    if (!structural) generated = true;
    require(a < count && b < count && a != b && rest > 0 && pull >= 0 && push >= 0 &&
            damping >= 0 && structural <= 1 && !(structural && generated), "spring");
    // Structural edges precede generated chords in each incidence list.
    neighbors[a].push_back(b);
    neighbors[b].push_back(a);
    p.nodes[a].aeroCount += structural;
    p.nodes[b].aeroCount += structural;
    p.spacing[a] = std::min(p.spacing[a], rest);
    p.spacing[b] = std::min(p.spacing[b], rest);
    // A zero modulus still permits a dashpot. Store compliance per
    // direction. A negative value denotes a purely viscous response.
    Edge e{a,b,rest,pull ? 1/pull : -1,rest,0};
    e.compression = push ? 1/push : -1;
    e.tensionDamping = e.compressionDamping = damping;
    rows.add(e, p.pin[a] && p.pin[b]);
  }
  model.distances = std::move(rows).pack();
  if (!solid && model.distances.edges.empty()) model.plastic = 0;
  for (auto *lists : {&faces, &neighbors}) {
    for (U i = 0; i < n; ++i) {
      auto &list = (*lists)[i];
      require(lists != &faces || !list.empty() || (solid && i < count), "point missing contact primitive");
      s.offsets.push_back(s.incident.size());
      s.incident.insert(s.incident.end(), list.begin(), list.end());
    }
    s.offsets.push_back(s.incident.size());
  }
  // A fully prescribed object has no integrated displacements and no
  // bound on target travel. Preserve its authored float coordinates even
  // when a later sample is much closer to zero than the rest patch.
  model.origin = s.dynamic[0] ? localize(p.position, p.nodes, p.owner) : Vec3{};
  model.fieldOrigin = model.origin;
  return model;
}
} // namespace physika::deformable
