// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "world/module.h"
#include "strands.h"
#include "solvers/rigid/setup.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>

namespace physika::deformable {
using core::Vec3;
using core::Quat;
using U = uint32_t;
inline constexpr U hostVertexLimit = 2048;

// Packed rows shared with the Slang bindings.
struct Edge {
  U a, b;
  float rest, compliance, initial, duration;
  // Distance rows use 1 for tension only. For a hinge (c != UINT32_MAX)
  // rest and initial are chord gaps, limit is the moment cap in metres.
  U mode = 0;
  U c = UINT32_MAX, d = UINT32_MAX;
  float fraction = 0, projection = 0, limit = 0, maxForce = 0;
  // -2 inherits tensile compliance. -1 leaves only axial damping.
  float compression = -2, tensionDamping = 0, compressionDamping = 0;
};
struct Fabric {
  float density, stretch, bend, friction, shell;
  Vec3 wind;
  float selfGap, selfFriction = 0, entrainment = 1, pressure = 0;
  Vec3 acceleration{0, 0, -9.81f};
  float diffusion = 150;
  U backfaceCull = 0;
  float drag = 0;
  float aero = 0, ballStiff = 0, ballDamp = 0;
  U ballCount = 0;
  float contactDrag = 0, angularDamping = 0;
  U includePartnerShell = 0;
  // Nonzero only for a membrane whose unconstrained acoustic target
  // requires a measured strain check on the available clock.
  float unresolvedSteps = 0;
  // Force density and receiver velocity units for a membrane.
  // Point receivers (spring graphs and strands) keep their native units.
  float traction = 0, fieldVelocity = 0;
};
struct Node {
  Vec3 rest;
  float goal, h2 = 1e30f;
  float farPin = -1, farSpan = 1e30f, closure = 0;
  U partners = 0;
  float anchor = -1, span = 1e30f, compliance = 0;
  U chamber = 0, first = 0, end = 0, patch = 0;
  float goalDamping = 0, radius = 0, airDrag = 0;
  U aeroCount = 0;
  float pressureWeight = 1;
  bool targeted() const { return goal > 0 || goalDamping > 0; }
};
struct Pressure {
  bool enabled = false;
  float target = -1, scale = 0, density = 0;
};
struct Block {
  U root, faces, count, points, size;
};
struct Chamber {
  U root, first, count, size;
  float target, orientation, scale, density, freeFraction;
};

// Bind-geometry coefficients for both constant and driven pressure.
struct ChamberRate {
  double volume, mobility, inversePatch;
  double required(const Chamber &, const Fabric &, float first, float last, float fps) const;
};

struct Points {
  std::vector<Vec3> position, velocity;
  std::vector<float> inverseMass, spacing;
  std::vector<U> pin, owner;
  std::vector<Node> nodes;
};
struct Surface {
  std::vector<U> triangles, offsets, incident;
  std::vector<Fabric> materials;
  std::vector<bool> dynamic;
  std::vector<U> closed, patches;
};

// Each projection kind reserves every endpoint touched by its rows.
class Coloring {
  // Colors below firstFree are occupied. Store only the remaining
  // occupied colors, so a high-numbered hub link costs one entry per leaf.
  struct Colors {
    U firstFree = 0;
    std::vector<U> higher;
    bool contains(U color) const;
    void insert(U color);
  };
  std::vector<Colors> used;
public:
  explicit Coloring(U n) : used(n) {}
  U reserve(const U *vertices, U count);
};

class Distances {
  Coloring colors;
  std::vector<std::vector<Edge>> groups;

public:
  explicit Distances(U n) : colors(n) {}
  void add(Edge edge, bool prescribed);
  void internal(U a, U b, float length, float scale, float tension,
                float compression, float pullDrag, float pushDrag, bool prescribed);
  struct Schedule {
    std::vector<Edge> edges;
    std::vector<U> counts;
  };
  Schedule pack() &&;
};

// One record per declaration. Index is stable across packing and restart.
enum class LinkKind : U { attach, weld, glue, stitch, strut, volume, shape };
struct Drive {
  float strength, rest, force, strain;
  Vec3 target;
};
struct Link {
  U a, b; // UINT32_MAX for a sampled second endpoint
  LinkKind kind;
  U release;
  float compliance, gauge;
  Drive start, end;
  U cause = 0, tick = 0;
  float fraction = 0, load = 0, extension = 0;
  U step = 0, steps = 0;
};
struct Tet {
  std::array<U, 4> vertices;
  std::array<Vec3, 3> inverse;
  float volume, shear, bulk;
};

struct FreeBody {
  Vec3 position, velocity, spin;
  Quat rotation;
  float mass, linearDrag, angularDrag, friction, restitution;
  bool active;
  float margin;
  core::Hash shape;
};
struct RigidLink {
  U row, body;
  Vec3 local, rayEnd{};
  bool surface = false;
};

struct Model {
  Points points;
  Surface surface;
  Distances::Schedule distances;
  U frames, bodies, fields, quality, baseSteps;
  float fps, shell, minShell;
  std::vector<Block> blocks;
  std::vector<Chamber> chambers;
  U contactSteps;
  Vec3 origin, fieldOrigin;
  float plastic = 0, supportSpan = 0;
  // Keep the established material schedule, including its uniform sweep
  // rounding and compression history. Motion can independently need more.
  static constexpr U materialSteps = 512;
  U maxSteps = materialSteps;
  U materialLimit() const { return std::min(maxSteps, materialSteps); }
  // Goals difference two normalized float endpoints. Their combined
  // rounding error is at most 2^-24 of a frame. Retain at least ten
  // fractional bits in even the last interval (2^-24 * 2^14 = 2^-10).
  static constexpr U motionSteps = 1u << 14;
  // Per-owner angular yield (radians at small rotations) and H/E.
  struct Crease { float yield = 0, hardening = 0; };
  std::vector<Crease> creases{};
  std::vector<Link> links;
  std::vector<Tet> tets{};
  // Adjacency for attached corners. Offsets and row IDs are immutable.
  std::vector<U> linkOffsets, linkIds;
  // A changed surface has new material rows but inherits a world pose.
  std::vector<Vec3> pose{};
  Strands strands{};
  core::Assets rigidShapes;
  std::vector<LinkSetup> joints;
  std::vector<FreeBody> freeBodies;
  std::vector<RigidLink> anchors;
  Vec3 gravity{};

  // A Blender modifier owns one simulated sheet even when fully pinned.
  // Standalone owner roles are independent of the integration clock.
  U modifierSheet = UINT32_MAX;
  std::vector<ChamberRate> chamberRates{};
  bool isCloth(U sheet) const {
    return surface.dynamic[sheet] || sheet == modifierSheet;
  }
};
Vec3 localize(std::vector<Vec3> &, std::vector<Node> &, const std::vector<U> &);
// Keep estimates in floating point until checked, including overflow to infinity.
inline U admitSteps(double demand, U limit, const char *path = "") {
  double steps = std::ceil(demand);
  if (!(steps >= 0 && steps <= limit)) {
    auto count = std::to_string(steps);
    count = count.substr(0, count.find('.'));
    if (limit == Model::motionSteps)
      throw core::Error("deformable.steps", "Cloth is moving too far in one frame to follow safely (" +
                        count + " substeps required).",
                        "Slow the motion here. If layers are squeezed, reduce their collision distances.", path);
    throw core::Error("deformable.steps", "Motion requires " + count +
                      " substeps, exceeding the solver limit of " + std::to_string(limit),
                      "Reduce stiffness or slow the motion.", path);
  }
  return U(steps);
}
void buildChambers(Model &, const std::vector<Pressure> &, const std::vector<U> &, double &);

// The adapter streams one rigid asset at a time, then one sample per
// committed interval. Retry never advances the source.
struct Collider {
  core::Shape shape;
  bool open;
};
struct Motion {
  world::Forces fields;
  std::vector<Vec3> targets, positions;
  std::vector<Quat> rotations;
  std::vector<Drive> links;
};
struct Source {
  void (*progress)(U tick) = nullptr;
  bool growing = false;
  float density = 0;
  std::function<Collider(Vec3 &, Quat &)> collider;
  std::function<void(Motion &)> sample;
  std::function<void(core::Checkpoint &)> cursor;
};

inline float length(Vec3 x) {
  return std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
}
inline Vec3 sub(Vec3 a, Vec3 b) {
  for (int i = 0; i < 3; i++)
    a[i] -= b[i];
  return a;
}

std::string solve(Model &, Source &, const std::filesystem::path &raw, core::Hash key,
           U target, U threads, const std::filesystem::path &folder, gpu::Session *,
           int64_t &published);
} // namespace physika::deformable
