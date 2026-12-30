// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solvers/deformable/solve.h"
#include <algorithm>
#include <istream>
#include <stdexcept>

namespace physika::deformable {
// Private worker stream. Keep the root and first tangent prescribed for a
// clamp, or just the root for a freely rotating joint.
// Dense columns are little endian.
// Consume exactly one LF. A float's low byte may itself be whitespace.
template<class T>
inline std::vector<T> hairColumn(std::istream &in, U count) {
  std::vector<T> values(count);
  if (!in.read(reinterpret_cast<char *>(values.data()), sizeof(T)*count))
    throw std::runtime_error("Truncated hair column. Send the scene again.");
  return values;
}
inline Model readHair(std::istream &in, bool mixed = false) {
  auto require = [&](bool ok, const char *what) {
    if (!in || !ok) throw std::runtime_error(std::string("Invalid hair ") + what);
  };
  auto dot3 = [](Vec3 a, Vec3 b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; };
  auto cross3 = [](Vec3 a, Vec3 b) -> Vec3 {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
  };
  Model m{};
  auto &p = m.points;
  auto &s = m.surface;
  auto &h = m.strands;
  std::string version;
  U guides = 0, n = 0;
  float r = 0, density = 0, young = 0, shear = 0, drag = 0;
  in >> version >> guides >> n >> m.frames >> m.fps >> m.baseSteps >> m.bodies >> m.fields
     >> r >> density >> young >> shear >> drag;
  require(version == "H4" && guides && guides <= n/2 && n <= 2000000 && m.frames &&
          m.fps >= 1 && m.fps <= 1e6 && m.baseSteps && m.baseSteps <= 512 &&
          m.bodies <= 4096 && m.fields <= 4096 && uint64_t(n)*m.fields <= UINT32_MAX/4,
          "stream. Check sample counts and step limits.");
  require(r >= 1e-7f && r <= 1 && density >= 1 && density <= 1e5f && young >= 1 &&
          young <= 1e13f && shear >= 1 && shear <= 1e13f && drag >= 0, "material. Use SI units.");
  float pointMass = 0, angular = 0, friction = 0, selfFriction = 0;
  float cell = 0, target = 0, strength = 0, viscosity = 0, selfDistance = 0;
  in >> pointMass >> angular >> friction >> selfFriction >> cell >> target >> strength >> viscosity
     >> selfDistance >> h.restGravity[0] >> h.restGravity[1] >> h.restGravity[2];
  require(pointMass >= 0 && angular >= 0 && friction >= 0 && selfFriction >= 0 &&
          cell >= 0 && target >= 0 && strength >= 0 && viscosity >= 0 && selfDistance >= 0 &&
          std::isfinite(length(h.restGravity)), "material. Use finite nonnegative coefficients.");
  float area = 3.141592654f*r*r, moment = area*r*r/4;
  m.quality = 1;
  m.contactSteps = m.baseSteps;
  float margin = 0;
  if (m.bodies) in >> margin;
  require(margin >= 0 && std::isfinite(margin), "collider thickness. Supply a nonnegative distance.");
  m.minShell = m.shell = r+margin;
  s.materials.resize(1);
  auto &f = s.materials.front();
  f.shell = m.shell;
  f.selfGap = guides > 1 || n > 3 ? std::max(2*r, selfDistance) : 0;
  // The voxel size sets the support of authored density forces.
  // Swept capsule contact is independent of this neighbourhood.
  f.crowdCount = guides > 1 && (strength > 0 || viscosity > 0) ? n : 0;
  f.bend = young*moment;
  // rho_air / 2 times projected width divided by mass per metre.
  f.drag = drag*1.2f*r/(density*area);
  f.diffusion = -1;
  f.includePartnerShell = 1;
  f.angularDamping = angular;
  f.friction = friction;
  f.selfFriction = selfFriction;
  f.crowdDamp = viscosity;
  f.crowdStiff = strength;
  f.density = target;
  f.entrainment = 0;
  s.dynamic = {true};
  s.closed.assign(n, UINT32_MAX);
  p.owner.resize(n);
  p.velocity.resize(n);
  p.spacing.assign(n, 1e30f);
  p.inverseMass.resize(n);
  p.nodes.resize(n);
  h.offsets.push_back(0);
  static_assert(sizeof(Vec3) == 12);
  require(in.get() == '\n', "column separator.");
  auto sizes = hairColumn<U>(in, guides);
  auto clamps = hairColumn<U>(in, guides);
  auto normals = hairColumn<Vec3>(in, guides);
  auto factors = hairColumn<Vec3>(in, guides);
  auto keys = hairColumn<Vec3>(in, n);
  p.position.reserve(n);
  h.segments.reserve(n-guides);
  h.joints.reserve(n-2*guides);
  s.triangles.reserve(3*(n-guides));
  std::vector<U> component(n);
  for (U g = 0; g < guides; ++g) {
    U count = sizes[g], pins = clamps[g], start = p.position.size();
    require(count >= 2 && count <= 1024 && count <= n-start && (pins == 1 || pins == 2 || (mixed && pins == 0)),
            "guide. Provide 2–1024 keys and one or two pinned points.");
    auto [stretch, bend, root] = factors[g];
    require(stretch > 0 && bend > 0 && root >= 0 && std::isfinite(length(factors[g])),
            "guide stiffness.");
    bool soft = pins == 2 && root > 0;
    h.targets += pins;
    for (U j = 0; j < count; ++j) {
      U i = start+j;
      Vec3 x = keys[i];
      require(std::isfinite(length(x)), "key. Supply finite coordinates.");
      component[i] = g;
      p.nodes[i].radius = r;
      p.position.push_back(x);
      p.pin.push_back(j < pins && !(soft && j == 1));
      h.points.push_back(i);
      h.radii.push_back(r);
    }
    h.offsets.push_back(start+count);
  }
  require(p.position.size() == n, "point count. Send the scene again.");
  m.origin = m.fieldOrigin = localize(p.position, p.nodes, component);
  for (U g = 0; g < guides; ++g) {
    Vec3 normal = normals[g], prev{};
    auto [stretch, bend, root] = factors[g];
    U pins = clamps[g];
    bool soft = pins == 2 && root > 0;
    for (U i = h.offsets[g]+1; i < h.offsets[g+1]; ++i) {
      U j = i-h.offsets[g];
      auto t = sub(p.position[i], p.position[i-1]);
      float l = length(t);
      require(l > 1e-8f && l < 1e5f, "segment. Remove coincident keys.");
      for (auto &v : t) v /= l;
      s.triangles.insert(s.triangles.end(), {i-1,i,i});
      for (U u : {i-1,i}) {
        p.spacing[u] = std::min(p.spacing[u],l);
        p.inverseMass[u] += .5f*density*area*l;
      }
      if (j == 1) {
        normal = cross3(t, cross3(normal,t));
        float scale = length(normal);
        require(scale > 1e-6f && std::isfinite(scale), "root. Provide a transverse director.");
        for (auto &v : normal) v /= scale;
        h.directors.push_back(normal);
        // In clamp coordinates the dead load is constant. Its world
        // direction follows attachment rotation, including root roll.
        auto gravity = pins == 2 ? h.restGravity : Vec3{};
        h.preload.push_back({dot3(gravity, normal), dot3(gravity, cross3(t, normal)), dot3(gravity, t)});
        if (soft) {
          // A root rotational spring EI/L gives a point spring EI/L³.
          p.nodes[i].goal = root*young*moment/(l*l*l);
          require(p.nodes[i].goal > 0 && std::isfinite(p.nodes[i].goal),
                  "root spring. Use a representable stiffness or a hard clamp.");
        }
      } else {
        float dual = .5f*(l+h.segments.back().length);
        float c = dot3(t,prev);
        require(c > -.99999f, "fold. Remove reversing keys.");
        h.joints.push_back({{dot3(t,normal),dot3(t,cross3(prev,normal)),c},
                            dual/(bend*young*moment), dual/(shear*2*moment)});
        float a = dot3(t,normal)/(1+c);
        for (U k = 0; k < 3; k++) normal[k] -= a*(prev[k]+t[k]);
        float scale = length(normal);
        for (auto &v : normal) v /= scale;
      }
      h.segments.push_back({l, density*2*moment*l, 1/(stretch*young*area)});
      prev = t;
    }
  }
  for (U i = 0; i < n; ++i) {
    p.nodes[i].airDrag = p.inverseMass[i]; // dual fibre mass before pinning
    float mass = pointMass > 0 ? pointMass : p.inverseMass[i];
    if (p.nodes[i].goal > 0) p.nodes[i].goalDamping = 2*std::sqrt(mass*p.nodes[i].goal);
    p.inverseMass[i] = p.pin[i] ? 0 : 1/mass;
    float reach = cell > 0 ? cell : p.spacing[i];
    p.nodes[i].h2 = reach*reach;
  }
  for (bool neighbors : {false,true}) {
    for (U g = 0; g < guides; ++g)
      for (U i = h.offsets[g]; i < h.offsets[g+1]; ++i) {
        s.offsets.push_back(s.incident.size());
        if (i > h.offsets[g]) s.incident.push_back(neighbors ? i-1 : i-g-1);
        if (i+1 < h.offsets[g+1]) s.incident.push_back(neighbors ? i+1 : i-g);
      }
    s.offsets.push_back(s.incident.size());
  }
  return m;
}
} // namespace physika::deformable
