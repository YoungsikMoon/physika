// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "poses.h"
#include <cmath>
#include <functional>
#include <limits>
#include <cstddef>
#include "core/sparse.h"

namespace physika::world {
// The same signed 32.64 format as a liquid pressure reaction. Store
// the wrench and its first time moment about the start of the drift.
struct TimedImpulse {
  int64_t coarse[12];
  uint32_t fine[12];
  double operator[](int a) const {
    return coarse[a]*0x1p-32+fine[a]*0x1p-64;
  }
};
static_assert(sizeof(TimedImpulse)==144);

// Collider service reduction layout (24 words per receiver).
struct PressureLoad {
  int64_t linear[3], angular[3];
  float exposure;
  core::Vec3 center;
  // Liquid uses these words for the low 32 bits of each signed
  // impulse. Gas uses them for two unsigned closing-work sums.
  uint32_t detail[6];
  int64_t wallWork; // signed work on the fluid, 32 fractional bits

  double gasSum(unsigned i) const {
    return detail[2*i+1]+detail[2*i]*0x1p-32+detail[4+i]*0x1p-64;
  }
  double liquidImpulse(int a,const PressureLoad &start={}) const {
    // Difference first, before the total can round away a small step.
    auto end=a<3 ? linear[a]:angular[a-3];
    auto begin=a<3 ? start.linear[a]:start.angular[a-3];
    double coarse=end>=begin ? double(uint64_t(end)-uint64_t(begin))
                             :-double(uint64_t(begin)-uint64_t(end));
    return coarse*0x1p-32+(double(detail[a])-start.detail[a])*0x1p-64;
  }
};
static_assert(sizeof(PressureLoad)==96 && offsetof(PressureLoad,detail)==64);

// When supplied, clip the marker's physical velocity at the selected
// contact, independently of its transport velocity. Each marker is (position, weight, velocity, age).
struct ContactExchange {
  gpu::Page markers{}, loads{};
  float unitMass=0;
  // Optional tail on loads: count and three clock words, eight
  // words per receiver, two fixed-point wrenches per timed row,
  // then five words per recoil record (see liquid::ContactShare).
  uint32_t capacity=0;
  enum Inlet { none, start, end } inlet=none;
  uint32_t timedRows=0;
  uint32_t order=0; // Word offset of query indices following drift, zero for direct queries.
  uint32_t batch=UINT32_MAX; // Points between counter reads.
};

struct ContactBounds {
  core::Vec3 lo{}, hi{};
  uint32_t closed = 0;
  float interval = 0, elapsed = 0;
};

struct ColliderDemand {
  float h = 0;
  uint32_t local_tiles = 0, swept_tiles = 0, pairs = 0, points = 0;
  uint32_t deformation_vertices = 0, deformation_samples = 0;
  uint32_t thermal_surfaces = 0;
};
struct ColliderUploads {
  uint64_t bake, prepare, points, faces, host;
  uint64_t largest; // One upload for a reusable buffer, independent of pass totals.
};
struct ColliderTrack {
  core::Vec3 start,end;
  core::Hash from{},to{};
};
struct Solid {
  core::Id id;
  core::Hash shape;
  core::Vec3 scale;
  float thickness; // full shell width, zero for closed shapes
  bool emitter = false;
  bool active = false;
};
struct Deformation {
  core::Id id;
  float frac;
  gpu::View vertices; // f32x3 in asset order
};
struct Motion {
  const Poses &start, &end;
  float seconds;
  const std::vector<Deformation> &samples;
};
struct Contacts {
  gpu::View distance, normal, velocity, id;
  core::Id emitter = 0;
  const gpu::View *weights = nullptr;
  uint32_t corners = 0;
  // A finite reach returns id zero beyond the requested signed distance.
  float reach = std::numeric_limits<float>::max();
};
// In uint2 units. The per-face directory uses zero for uncached faces.
// Each cached link stores sixteen samples with two four-word patches each.
inline constexpr uint32_t patch_words=16*8;
struct Walls {
  // solid_vel holds normal speed, optionally followed on each page by
  // two cyclic tangent planes for covered faces (three times the stride).
  gpu::View solid_frac, solid_vel;
  // Zero initializes coverage. Later samples reuse these same columns and
  // directory within one prepare() interval, including across submissions.
  uint32_t substep = 0;
  // Coverage, speed and patch records all describe this same directory.
  bool retained = false;
};
// Collider voxel coordinates, inclusive. Read after the sweep status fence.
struct SweptBounds {
  core::Key lo;
  uint32_t flags;
  core::Key hi;
  uint32_t pad;
  std::optional<std::array<core::Key,2>> tiles(float spacing, const core::GridDecl &grid,
                                              float thickness) const;
};
static_assert(sizeof(SweptBounds)==32 && offsetof(SweptBounds,hi)==16);
struct Sweep {
  core::Candidates tiles;
  gpu::Page travel; // f32 maximum wall speed in cells per tick
  static uint32_t subdivisions(float cells) {
    if (!(cells>=0 && cells<0x1p32f)) return UINT32_MAX;
    return cells>1 ? uint32_t(std::ceil(cells)) : 1;
  }
  gpu::Page required;     // uint3 local tiles, swept candidates, pairs
  std::vector<std::pair<core::Id, const SweptBounds*>> emitters;
  bool obstacles = false;
};
class Colliders {
 public:
  virtual ~Colliders() = default;
  virtual gpu::Plan plan() const = 0;
  virtual uint32_t local_tiles() const = 0;
  // At least four triangles per leaf, fewer than two nodes per leaf.
  // Each triangle needs a four-byte corner index, each node 36 bytes.
  // The last node saved also covers rounding the order to triples.
  static constexpr uint64_t facet_bytes(uint64_t triangles) { return 22*triangles; }
  virtual ColliderUploads uploads(uint32_t grid_tiles) const = 0;
  static gpu::Kernel kernel();
  static gpu::Kernel face_kernel();
  static void warm(gpu::Device &device) { device.warm_group({kernel(), face_kernel()}); }
  virtual void bake(gpu::Step &, const gpu::Views &assets) const = 0;
  virtual Sweep prepare(gpu::Step &, const Motion &) const = 0;
  // Receiver-space increments to the prepared path for liquid substeps.
  // The page contains translation, rotation vector, velocity, spin and
  // local centre and initial orientation per receiver. A mobile receiver
  // carries an absolute centre and velocities at the sampled instant.
  // A zero quaternion leaves the prescribed track in charge. The last
  // float is one if the receiver retired after the path was prepared.
  virtual void correction(gpu::Page, float reach) const = 0;
  virtual void points(gpu::Step &, float frac, const gpu::View &positions,
                      uint32_t count, const Contacts &out) const = 0;
  // Project centres out of the union of solids at a prescribed clearance.
  // Offsets contain three vector planes, impact time, signed distance
  // and a counted list of points trapped between opposing walls.
  // Normals hold the first normal followed by a float4 per marker
  // for the third contact normal and its normal wall speed.
  // readCount fences the first pass before returning the list length.
  virtual void project(gpu::Step &,float frac,float clearance,uint32_t count,
                       gpu::Page positions,gpu::Page drift,gpu::Page offsets,gpu::Page normals,gpu::Page velocities,
                       const std::function<uint32_t(gpu::Page)> &readCount,ContactBounds bounds={},
                       ContactExchange exchange={}) const = 0;
  // One occlusion bit per corner of each negative-face and centre stencil.
  virtual void stencils(gpu::Step &, float frac, float pitch, gpu::Page markers,
                        uint32_t count, gpu::Page blocked, gpu::Page order={}) const = 0;
  // One pair of world-space endpoints per link. Return one blockage word per pair.
  virtual void segments(gpu::Step &, float frac, gpu::Page pairs, uint32_t count,
                        gpu::Page blocked) const = 0;
  virtual void track(const std::map<core::Id,ColliderTrack> &) = 0;
  virtual float radius(size_t receiver,core::Vec3 localCenter) const = 0;
  virtual const std::vector<core::Id>& receivers() const = 0;
  virtual void integrate(gpu::Step &, float frac, const core::DeviceGrid &, float dt,
                         const gpu::View &loads, const gpu::View *temperature) const = 0;
  virtual void faces(gpu::Step &, float frac, const core::DeviceGrid &, const Walls &out) const = 0;
};
std::unique_ptr<Colliders> colliders(const core::Assets &, const std::vector<Solid> &,
                                     ColliderDemand, const gpu::Limits &);
} // namespace physika::world
