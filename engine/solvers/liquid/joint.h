// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solvers/rigid/response.h"
#include "gpu/device.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace physika::liquid {
using Mobility=rigid::Mobility;
using Wrench=std::array<double,6>;
using Wrenches=std::vector<Wrench>;

using Response=rigid::Response;

// Pressure q is p dt/(rho h). With the free wall velocity already in
// rhs, the remaining flux is (A + cellMass J W J^T)q - rhs. Solve its
// complementarity with q >= 0. J contains only blocked-face moments.
struct Joint {
  using Field=std::vector<double>;
  struct Result {
    Field q,discarded;
    Wrenches impulse,velocity;
    unsigned iterations=0;
    double residual=0;
    Wrenches limitVelocity{};
  };
  // One open-face quadrature patch, shared by the pressure volume
  // balance and the two swept time samples.
  struct Port {
    uint32_t row=core::absent;
    float weight=0; // marker units for the interval
    float blocked=0, speed=0;
    int32_t normalCell=0;
    uint8_t mask=0; // crossing times rejected by the contact sweep
    bool sealed=false;
  };
  // On entry, signed excess in cell volumes. On return, the source
  // in flux units for the independent post-solve divergence check.
  struct Fill {
    Field volume;
    double speed,limit;
    std::vector<float> outlet; // sum of open areas facing air, in cell faces
    std::vector<Port> *ports=nullptr;
  };
  Field rhs;
 private:
  struct Graph;
  struct Card;
  struct Row {
    std::array<uint32_t,3> low{core::absent,core::absent,core::absent};
    // These links come directly from the float aperture buffer. Carry
    // those exact bits into the fine graph. The diagonal,
    // final products and accumulated pressures stay double precision.
    std::array<float,3> weight{};
    double diag=0;
    // Links are appended in order. A full row is common.
    unsigned count() const {
      return low[2]!=core::absent ? 3 : low[1]!=core::absent ? 2 : unsigned(low[0]!=core::absent);
    }
  };
  static_assert(sizeof(Row)==32);
  struct Patch {
    uint32_t cell,receiver,axis;
    double area,b,c;
  };
  std::vector<Row> rows;
  std::vector<unsigned char> air;
  std::vector<Patch> patches;
  size_t limits=0;
  uint32_t cells;
  Response response;
  double mass;

  static void add(const Patch &p,double q,Wrench &g) {
    g[p.axis]+=q*p.area;
    g[3+(p.axis+1)%3]+=q*p.b;
    g[3+(p.axis+2)%3]+=q*p.c;
  }
  static double flux(const Patch &p,const Wrench &v) {
    return v[p.axis]*p.area+v[3+(p.axis+1)%3]*p.b+v[3+(p.axis+2)%3]*p.c;
  }
  void multiply(const Field &x,Field &y,Result &r) {
    for(size_t i=0;i<x.size();++i) {
      auto &a=rows[i];
      double sum=a.diag*x[i];
      auto edge=[&](uint32_t k) {
        uint32_t j=a.low[k];
        sum-=a.weight[k]*x[j];
        y[j]-=a.weight[k]*x[i];
      };
      if(a.count()==3) { edge(0); edge(1); edge(2); }
      else for(uint32_t k=0;k<a.count();++k) edge(k);
      y[i]=sum;
    }
    std::fill(r.impulse.begin(),r.impulse.end(),Wrench{});
    for(auto &p:patches) add(p,x[p.cell]*mass,r.impulse[p.receiver]);
    response.apply(r.impulse,r.velocity);
    for(auto &p:patches) y[p.cell]+=flux(p,r.velocity[p.receiver]);
  }
 public:
  Joint(uint32_t n,const std::vector<Mobility>& bodies,double cellMass):
    rhs(n),rows(n),air(n),cells(n),response(bodies),mass(cellMass) {
    // Tension and pressure obey the same complementarity. Append a
    // signed relative-speed row at each active distance bound. A rope
    // at its maximum can pull the anchors together but cannot push.
    std::map<uint32_t,uint32_t> slot;
    for(uint32_t i=0;i<bodies.size();++i) if(bodies[i].inverseMass)
      slot.emplace(bodies[i].group,i);
    for(uint32_t i=0;i<bodies.size();++i) for(auto &row:bodies[i].supports) if(row.unilateral) {
      size_t peer=row.peer!=core::absent ? slot.at(row.peer):size_t(-1);
      if(!response.mobile(i,row,peer)) continue;
      auto k=uint32_t(rhs.size());
      rows.emplace_back();
      air.push_back(0);
      rhs.push_back(row.deficit);
      auto append=[&](uint32_t j,const Wrench &v) {
        // Joint frames use the body COM. Patches use the receiver centre.
        auto &r=bodies[j].arm;
        for(uint32_t a=0;a<3;++a) {
          int b=(a+1)%3,c=(a+2)%3;
          double torque=v[3+b]-r[c]*v[a]+r[a]*v[c];
          if(v[a] || torque) moment(k,j,a,v[a],torque,0);
        }
      };
      append(i,row.self);
      if(row.peer!=core::absent) append(peer,row.other);
    }
    limits=patches.size();
  }
  void link(uint32_t i,uint32_t j,float weight) {
    if(j<i) std::swap(i,j);
    auto &row=rows.at(j);
    unsigned slot=row.count();
    if(i==j || slot==3 || !(weight>0)) throw std::logic_error("invalid liquid edge");
    rows[i].diag+=weight;
    row.diag+=weight;
    row.low[slot]=i;
    row.weight[slot]=weight;
  }
  void vent(uint32_t i,double weight) {
    air[i]=true;
    rows[i].diag+=weight;
  }
  void wall(uint32_t i,uint32_t slot,uint32_t axis,double area,std::array<double,3> arm) {
    // (r cross e_axis) times the signed area.
    moment(i,slot,axis,area,area*arm[(axis+2)%3],-area*arm[(axis+1)%3]);
  }
  void moment(uint32_t i,uint32_t slot,uint32_t axis,double area,double b,double c) {
    patches.push_back({i,slot,axis,area,b,c});
  }

  void incident(const Wrenches& kick) {
    for(size_t i=limits;i<patches.size();++i) {
      auto &p=patches[i];
      rhs[p.cell]-=flux(p,kick[p.receiver]);
    }
  }

  template<class Twists>
  void limitMotion(const Twists &free) {
    // Water flux already contains these velocities. The constraint rows
    // start at the rigid sample and need the same incident increment.
    for(size_t i=0;i<limits;++i) {
      const auto &p=patches[i];
      const auto &v=free[p.receiver];
      rhs[p.cell]-=v[p.axis]*p.area+v[3+(p.axis+1)%3]*p.b;
    }
  }

  Result solve(double tolerance,gpu::Device &device,const std::vector<core::Key> &xyz,Fill *fill=nullptr);
};
gpu::Kernel liquidPressure();
} // namespace physika::liquid
