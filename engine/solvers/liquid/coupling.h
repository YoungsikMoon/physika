// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "joint.h"
#include "solvers/smoke/module.h"
#include <cstring>

namespace physika::liquid {
using Twist=std::array<float,9>;
using Vector=std::vector<Twist>;

inline Mobility receiver(const world::Colliders &service,const smoke::Feedback &feedback,size_t index) {
  auto id=service.receivers()[index];
  auto body=feedback.mobility(id);
  if(!body.retired) body.radius=service.radius(index,feedback.local_center(id));
  return body;
}

// Free motion includes gravity and impulses from earlier intervals.
// The increment from this interval is solved together with pressure.
inline Vector recoil(const std::vector<Mobility> &bodies,const world::PressureLoad *loads,
                     const std::vector<smoke::Receiver> &other,float fraction,core::Vec3 gravity={},float duration=0) {
  Wrenches f(bodies.size()),u(bodies.size());
  for(size_t i=0;i<bodies.size();++i) for(int a=0;a<3;++a) {
    f[i][a]=loads[i].liquidImpulse(a)+fraction*other[i].impulse[a];
    f[i][a+3]=loads[i].liquidImpulse(a+3)+fraction*other[i].moment[a];
  }
  for(auto &v:gravity) v*=fraction*duration;
  Response(bodies).apply(f,u,gravity,true);
  Vector v(bodies.size());
  for(size_t i=0;i<bodies.size();++i) {
    for(int a=0;a<6;++a) v[i][a]=float(u[i][a]);
    for(int a=0;a<3;++a) v[i][a+6]=loads[i].center[a];
  }
  return v;
}

struct FaceMoment {
  uint32_t face,receiver;
  float area,b,c;
};
static_assert(sizeof(FaceMoment)==20);

struct ProjectionRows {
  const core::Grid &grid;
  const float *data,*wet;
  std::vector<uint32_t> index;
  uint32_t count=0;
  ProjectionRows(const core::Grid& grid,const void *data,const void *wet):
      grid(grid),data(static_cast<const float*>(data)),wet(static_cast<const float*>(wet)),
      index(grid.keys.count()*512,core::absent) {
    // Preserve tile and diagonal order in the exact residual. Each lower
    // neighbour has smaller x+y+z within a tile.
    static constexpr auto diagonal=[] {
      std::array<uint16_t,512> order{};
      unsigned n=0;
      for(int sum=0;sum<=21;++sum)
        for(int z=0;z<8;++z) for(int y=0;y<8;++y) {
          int x=sum-y-z;
          if(x>=0 && x<8) order[n++]=uint16_t(64*z+8*y+x);
        }
      return order;
    }();
    for(uint32_t base=0;base<index.size();base+=512)
      for(auto offset:diagonal) if(this->wet[base+offset]>0) index[base+offset]=count++;
  }

  std::vector<core::Key> coordinates() const {
    std::vector<core::Key> xyz(count);
    auto keys=grid.keys.get<int32_t>("keys",3);
    for(size_t i=0;i<index.size();++i) if(index[i]!=core::absent)
      for(int a=0;a<3;++a) xyz[index[i]][a]=keys[3*(i/512)+a]+int((i>>(3*a))&7);
    return xyz;
  }

  Joint assemble(const std::vector<Mobility> &bodies,double mass,
                 const FaceMoment *moments,uint32_t number) const {
    Joint system(count,bodies,mass);
    const uint32_t *nbr[]={grid.neighbours.get<uint32_t>("nbrs0",3),grid.neighbours.get<uint32_t>("nbrs1",3)};
    auto adjacent=[&](uint32_t i,uint32_t a,bool high) {
      uint32_t stride=1u<<(3*a),coord=i&(7*stride);
      if(coord!=(high ? 7*stride:0)) return high ? i+stride:i-stride;
      uint32_t side=2*a+high;
      uint32_t tile=nbr[side/3][3*(i/512)+side%3];
      return tile==core::absent ? core::absent : 512*tile+((i%512)^(7*stride));
    };
    for(uint32_t i=0;i<index.size();++i) if(index[i]!=core::absent) {
      auto row=index[i];
      system.rhs[row]=data[4*i+3];
      for(uint32_t a=0;a<3;++a) {
        float w=data[4*i+a];
        if(w>0) {
          auto low=adjacent(i,a,false);
          if(low==core::absent || index[low]==core::absent)
            throw core::Error("liquid.support","Wet face missing a neighbour","Check the pressure grid.");
          system.link(index[low],row,w);
        } else if(w<0) system.vent(row,-w);
        auto high=adjacent(i,a,true);
        if(high!=core::absent && data[4*high+a]<0) system.vent(row,-data[4*high+a]);
      }
    }
    if(number) {
      // Faces are compacted by atomic reservation. Sum in spatial order
      // so a replay cannot depend on the order of GPU workgroups.
      std::vector<FaceMoment> ordered(moments,moments+number);
      std::sort(ordered.begin(),ordered.end(),[](auto &a,auto &b) {
        return a.face!=b.face ? a.face<b.face:a.receiver<b.receiver;
      });
      for(auto &p:ordered) {
        uint32_t slot=p.face%core::face_slots,a=slot/512;
        uint32_t i=p.face/core::face_slots*512+slot%512;
        if(a>=3 || i>=index.size() || p.receiver>=bodies.size())
          throw core::Error("liquid.support","Invalid moving wall","Check the pressure grid.");
        auto j=adjacent(i,a,false);
        if(j!=core::absent && index[j]!=core::absent)
          system.moment(index[j],p.receiver,a,p.area,p.b,p.c);
        if(index[i]!=core::absent)
          system.moment(index[i],p.receiver,a,-p.area,-p.b,-p.c);
      }
    }
    return system;
  }
};
} // namespace physika::liquid
