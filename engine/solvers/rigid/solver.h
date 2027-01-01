// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/checkpoint.h"
#include "solvers/rigid/setup.h"
#include "solvers/rigid/mobility.h"
#include "solvers/dust/solids.h"
#include "solvers/dust/event.h"
#include <memory>
#include <map>
#include <set>

namespace physika::debris { class Population; }
namespace physika::rigid {
struct Stats {
  size_t constraints = 0, recoveries = 0;
  std::vector<size_t> emitted_chips;
  int broken = 0;
  float slop = 0;
  // Bound diagnostic output independently of scene size.
  struct Sample {
    std::set<size_t> ids;
    void add(size_t i) { if (ids.size() < 8) ids.insert(i); }
  };
  Sample capped_velocity, fast_kinematic, outside, moving;
};

struct Shard {
  size_t index, parent, root;
  float mass;
  fracture::Part solid;
};
class Solver {
 public:
  Solver(RigidSetup scene, int threads);
  ~Solver();
  const Settings &settings() const;
  // Zero-based interval from sample to sample + 1, then each substep in order.
  using Sample = std::function<void(int)>;
  void checkpoint(core::Checkpoint &, int tick, const Sample &);
  Mobility mobility(size_t piece) const;
  int contactSteps(size_t piece,float h) const;
  // Optional early start for a liquid boundary. Step consumes this
  // exact resize and motion sample before integrating the body.
  void prepare_water(int substep);
  dust::XYZ local_center(size_t piece) const;
  using Hit = std::function<void(size_t, float, dust::XYZ, dust::XYZ)>;
  struct Pose { dust::XYZ center; std::array<float,4> rotation; };
  struct Beam { int face; float u,v,half; };
  struct Front {
    size_t outlet;
    dust::XYZ origin;
    float strength, speed;
    double start;
    std::vector<Beam> open;
  };
  size_t blast_count() const;
  std::vector<Pose> blast_poses() const;
  static constexpr float blast_samples=16;
  bool blast(Front&, const std::vector<Pose>& before, double begin, double end,
             const Hit&, float samples=blast_samples, uint64_t budget=UINT64_MAX,
             uint64_t first_hit_bytes=0) const;
  void pressure(size_t piece, std::array<float,3> impulse, std::array<float,3> moment, double closing, double magnitude,
                      dust::XYZ blast, dust::XYZ spin_load);
  void begin_frame(int sample);
  using Exchange = std::function<void(Solver &)>;
  void step(int sample, int substep, const HostSampler &, float start, const Exchange &exchange = {},
            const Exchange &after_drift = {});
  std::vector<dust::Event> take_dust();
  std::vector<Shard> births();
  Frame shards() const;
  size_t live_shards() const;
  uint64_t shard_bytes() const;
  uint64_t contact_bytes() const;
  std::vector<dust::Event> &reports();
  void sample_pose(size_t i, Xform pose, Xform relative, int mode);
  void sample_inputs(int tick, Changes);
  struct Motion {
    std::array<float,7> pose;
    dust::XYZ v, w, scale;
    float mass;
    bool asleep, kinematic, alive;
  };
  Motion motion(size_t i, int tick);
  Motion predict(size_t i, float fraction = 1);

  // In the substep exchange callback, in constraint order. Local offsets are
  // metres from the object origin, after scale. Mobility columns map a
  // world impulse at this anchor to the change of world point velocity.
  struct Anchor {
    dust::XYZ position, velocity;
    std::array<dust::XYZ, 3> mobility;
  };
  // Predict joint-constrained velocity and impulse response in a trial
  // world with permanent bilateral joints and no rigid contacts.
  void project_joints(size_t row, dust::XYZ local, Anchor &response);
  dust::XYZ surface(size_t row, dust::XYZ from, dust::XYZ to) const;
  Anchor anchor(size_t row, dust::XYZ local, dust::XYZ origin = {}) const;
  // J is the impulse on the deformable. Commit its opposite at the anchor.
  void react(size_t row, dust::XYZ local, dust::XYZ J);

  struct Feature {
    uint32_t a, b, c;
    float radius, friction;
  };
  struct Skin {
    dust::XYZ origin;
    const float *inverseMass;
    const dust::XYZ *start;
    dust::XYZ *position, *velocity;
    std::vector<Feature> features;
    const uint32_t *offsets, *incident, *triangles;
    std::map<std::pair<size_t, uint32_t>, std::set<uint32_t>> attached;
    std::vector<Pose> before;
  };
  void couple(Skin &skin);
  bool separated(const Skin &skin) const;

  const Stats &stats() const;

 private:
  friend class debris::Population;
  struct State;
  std::unique_ptr<State> state;
};

}  // namespace physika::rigid
