// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "world/colliders.h"
#include "joint.h"
#include "solvers/smoke/module.h"

namespace physika::liquid {
// The projected path is piecewise only if an earlier domain has
// kicked a moving receiver. With several rigid boundaries, choose
// the clock once for the frame: a wet grid can still hit later.
inline uint32_t replaySteps(const smoke::Feedback &frame) {
  if(frame.drifts>1) for(auto grid=frame.preceding;grid;grid=grid->preceding) {
    if(grid->hits.empty()) continue;
    if(frame.substeps>1 || std::any_of(grid->hits.begin(),grid->hits.end(),[](const auto &hit) {
      return hit.total!=Mobility::Row{} || hit.late!=Mobility::Row{};
    })) return frame.substeps*frame.drifts;
    // Buoyancy or shear can drive the same trajectory without any
    // clearance hits. Jolt distributes those loads over all drifts.
    // More than one drift per boundary implies a lone mobile body.
    // Ignore loads on static walls in the same receiver table.
    auto row=grid->hits.front().receiver;
    for(auto &interval:grid->intervals) if(row<interval.size()) {
      auto &load=interval[row];
      if(load.impulse!=core::Vec3{} || load.moment!=core::Vec3{}) return frame.substeps*frame.drifts;
    }
  }
  return frame.substeps;
}

struct Transport {
  float steps, target;
  bool capped=false;
  // A retry can shorten the remaining intervals, never those already taken.
  void accept(int subdivisions) { capped |= target>subdivisions; }
};
inline Transport transportSteps(float travel,int clock,const core::LiquidTimesteps &timing) {
  if(!timing.adaptive) return {1,1};
  // Max can buy extra refinement in whole replay intervals. Keep the
  // automatic travel bound at every Max, including the factory value.
  int cap=timing.maximum/clock*clock;
  float target=travel/timing.cfl;
  float request=std::max({.5f*travel,float(timing.minimum),std::min(target,float(cap))});
  return {request,target};
}

struct ContactShare {
  uint32_t marker,receiver;
  core::Vec3 impulse;
  // Marker and receiver indices fit in 30 bits (the whole page fits
  // in 32-bit byte offsets). See contactShare in service.slang.
  enum Kind : uint32_t { refund, link, force, moment };
  Kind kind() const { return Kind(marker>>30); }
  uint32_t owner() const { return marker&0x3fffffffu; }
};
static_assert(sizeof(ContactShare)==20);

template<class Mass>
std::vector<double> contactFractions(const std::vector<Mobility> &bodies,const Wrenches &load,
                                    ContactShare *hits,uint32_t count,Mass mass) {
  // The sweep has projected onto the prescribed path. Scale that
  // impulse direction in the joint mass metric. With D=sum |j_i|²/m_i
  // and R=Jᵀ W J the stationary fraction is D/(D+R). For a packet
  // hitting a plate this gives the exact common normal speed. One
  // fraction per connected component keeps both sides in balance.
  std::vector<size_t> parent(bodies.size());
  auto root=[&](size_t i) {
    while(parent[i]!=i) { parent[i]=parent[parent[i]]; i=parent[i]; }
    return i;
  };
  auto join=[&](size_t i,size_t j) {
    i=root(i);
    j=root(j);
    parent[std::max(i,j)]=std::min(i,j);
  };
  std::map<uint32_t,size_t> group;
  for(size_t i=0;i<bodies.size();++i) {
    parent[i]=i;
    if(bodies[i].inverseMass) join(i,group.emplace(bodies[i].group,i).first->second);
  }
  for(size_t i=0;i<bodies.size();++i) for(auto &row:bodies[i].supports)
    if(row.peer!=core::absent) join(i,group.at(row.peer));
  std::sort(hits,hits+count,[](const auto &a,const auto &b) {
    // Repeated samples of a single collision share both keys. The
    // final marker receives their refunds as successive float adds.
    if(a.marker!=b.marker) return a.marker<b.marker;
    if(a.receiver!=b.receiver) return a.receiver<b.receiver;
    return a.impulse<b.impulse;
  });
  uint32_t markers=0;
  while(markers<count && hits[markers].kind()==ContactShare::refund) ++markers;
  for(uint32_t i=markers;i<count && hits[i].kind()==ContactShare::link;++i)
    join(hits[i].owner(),hits[i].receiver);
  // The same marker can reach several free bodies. Only projections
  // that exchange momentum along a common direction couple them.
  for(uint32_t i=0,start=0;i<markers;++i) {
    if(!i || hits[i].marker!=hits[i-1].marker || hits[i].receiver!=hits[i-1].receiver) start=i;
    for(uint32_t k=start;k && hits[k-1].marker==hits[i].marker;--k) {
      auto &a=hits[i],&b=hits[k-1];
      if(root(a.receiver)==root(b.receiver)) continue;
      double ab=0,aa=0,bb=0;
      for(int axis=0;axis<3;++axis) {
        double x=a.impulse[axis],y=b.impulse[axis];
        ab+=x*y; aa+=x*x; bb+=y*y;
      }
      if(ab*ab>1.e-12*aa*bb) join(a.receiver,b.receiver);
    }
  }
  std::vector<double> d(bodies.size()),r(bodies.size());
  Wrenches u(bodies.size());
  for(uint32_t i=0;i<markers;) {
    auto row=hits[i].marker,first=i;
    do {
      auto &j=u[root(hits[i].receiver)];
      for(int a=0;a<3;++a) j[a]+=hits[i].impulse[a];
      ++i;
    } while(i<markers && hits[i].marker==row);
    for(auto k=first;k<i;++k) {
      auto slot=root(hits[k].receiver);
      for(int a=0;a<3;++a) {
        auto &v=u[slot][a];
        d[slot]+=v*v/mass(row);
        v=0;
      }
    }
  }
  Response(bodies).apply(load,u);
  for(size_t i=0;i<bodies.size();++i)
    for(int a=0;a<6;++a) r[root(i)]+=load[i][a]*u[i][a];
  std::vector<double> result(bodies.size(),1);
  for(size_t i=0;i<bodies.size();++i) {
    auto id=root(i);
    if(r[id]>0) result[i]=d[id]/(d[id]+r[id]);
  }
  return result;
}

// Add an interval to both words of the signed fixed-point wrench.
inline void addContactLoad(world::PressureLoad &load,int a,double value) {
  auto &coarse=a<3 ? load.linear[a]:load.angular[a-3];
  double delta=value*0x1p32;
  double whole=std::floor(delta);
  uint64_t fine=load.detail[a]+std::llround((delta-whole)*0x1p32);
  coarse+=int64_t(whole)+int64_t(fine>>32);
  load.detail[a]=uint32_t(fine);
}

// A loaded floor may support many independent groups. Only the sum
// per pair is needed, even when the page is drained repeatedly. Add
// in fixed point so atomic reservation order cannot affect the sum.
struct WallReactions {
  static constexpr uint64_t nodeBytes=192; // wrench, key, tree links and allocator
  std::map<std::pair<uint32_t,uint32_t>,world::PressureLoad> pairs;
  bool take(const ContactShare &hit) {
    if(hit.kind()<ContactShare::force) return false;
    auto &sum=pairs[{hit.owner(),hit.receiver}];
    for(int a=0;a<3;++a)
      addContactLoad(sum,a+(hit.kind()==ContactShare::moment ? 3:0),hit.impulse[a]);
    return true;
  }
  void refund(world::PressureLoad *loads,const std::vector<double> &scale) const {
    for(auto &[key,sum]:pairs) for(int a=0;a<6;++a)
      addContactLoad(loads[key.first],a,(scale[key.second]-1)*sum.liquidImpulse(a));
  }
};
}
