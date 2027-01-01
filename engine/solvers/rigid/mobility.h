// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/grid.h"
#include <algorithm>
#include <cmath>

namespace physika::rigid {
struct Mobility {
  uint32_t group;
  float inverseMass;
  core::Vec3 arm;
  core::Vec3 center,linear,angular;
  std::array<float,4> orientation;
  float radius;
  bool retired;
  // A driven child has no inverse mass, but its parent can leave the
  // frame prediction. Use Jolt's prepared segment for both kinds.
  bool follower=false;
  // Dry partners contribute inertia but have no surface to sweep.
  bool followsDrift() const { return radius>0 && (inverseMass>0 || follower); }
  std::array<core::Vec3,3> inverseInertia;
  using Row=std::array<double,6>;
  // One signed row per locked direction. The partner is a Jolt group,
  // independent of the order in which dry and wet receivers are listed.
  struct Support {
    Row self, other;
    uint32_t peer;
    bool unilateral;
    double deficit;
  };
  std::vector<Support> supports;
  void constrain(Row self,uint32_t peer=core::absent,Row other={},bool unilateral=false,double deficit=0) {
    supports.push_back({self,other,peer,unilateral,deficit});
  }
};

// Joints, body pairs and fracture can exchange a water impulse at any
// rigid boundary. A lone body follows the liquid motion and wave clock.
// Jolt still integrates every authored step and resolves solid contacts.
template<class World>
int waterSteps(const World &solver,size_t authored,bool connected,float h) {
  if(!solver.settings().dt) return 1;
  if(connected || solver.live_shards()) return solver.settings().substeps;
  size_t moving=authored;
  for(size_t i=0;i<authored;++i) if(solver.mobility(i).inverseMass>0) {
    if(moving!=authored) return solver.settings().substeps;
    moving=i;
  }
  return moving==authored ? 1 : solver.contactSteps(moving,h);
}

// Pressure spans the overlap. A sweep reaction belongs to the drift
// containing its actual contact sample, including a coincident right edge.
inline float waterShare(int step,int steps,int interval,int intervals) {
  int left=step*intervals, right=left+intervals;
  int start=interval*steps, end=start+steps;
  return float(std::min(right,end)-std::max(left,start))/steps;
}
}
