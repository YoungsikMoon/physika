// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "mobility.h"
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

namespace physika::rigid {
// For each independent joint direction c build a unit impulse u in
// the inverse mass metric W. Its velocity is v = W u. For all links
// together the allowed mobility is W - sum v v^T, and the part of a
// load delivered after drift is (I - sum u v^T) f. These two operations
// must agree, including on dry partners of a loaded body.
class Response {
  using Row=Mobility::Row;
  using Rows=std::vector<Row>;
  struct Term { size_t group; Row impulse,velocity; };
  using Mode=std::vector<Term>;
  std::vector<Mode> modes;
  struct Piece { size_t group; core::Vec3 arm; };
  std::vector<Piece> pieces;
  struct Body {
    size_t piece;
    double inverseMass;
    std::array<core::Vec3,3> inertia;
    unsigned fixed=0;

    Row change(const Row &load) const {
      Row v{};
      for(int a=0;a<3;++a) {
        v[a]=inverseMass*load[a];
        for(int b=0;b<3;++b) v[3+a]+=inertia[a][b]*load[3+b];
      }
      return v;
    }
    void clamp(Row &x) const {
      if(fixed) for(int a=0;a<6;++a) if(fixed&(1u<<a)) x[a]=0;
    }
  };
  std::vector<Body> groups;
  Rows force,speed,bias;
  static constexpr size_t none=size_t(-1);
  static double dot(const Row &x,const Row &y) {
    double total=0;
    for(int a=0;a<6;++a) total+=x[a]*y[a];
    return total;
  }
  static void subtract(Row &x,const Row &y,double k) {
    for(int a=0;a<6;++a) x[a]-=k*y[a];
  }
  // Convert piece loads to group wrenches about the common COM.
  void gather(const Rows &loads,core::Vec3 kick) {
    std::fill(force.begin(),force.end(),Row{});
    for(size_t i=0;i<pieces.size();++i) if(pieces[i].group!=none) {
      auto &g=force[pieces[i].group];
      auto &f=loads[i];
      auto &r=pieces[i].arm;
      for(int a=0;a<3;++a) {
        int b=(a+1)%3,c=(a+2)%3;
        g[a]+=f[a];
        g[a+3]+=f[a+3]+r[b]*f[c]-r[c]*f[b];
      }
    }
    for(size_t j=0;j<groups.size();++j) {
      if(kick!=core::Vec3{}) for(int a=0;a<3;++a) force[j][a]+=kick[a]/groups[j].inverseMass;
    }
  }
  void project(Rows &out,bool velocity) const {
    for(auto &mode:modes) {
      double x=0;
      for(auto &t:mode) x+=dot(t.velocity,force[t.group]);
      for(auto &t:mode) subtract(out[t.group],velocity ? t.velocity:t.impulse,x);
    }
    // A tilted body's free torque usually has a component along the
    // locked spin axis. Zero speed there does not mean zero torque.
    for(size_t i=0;i<groups.size();++i) {
      auto &g=groups[i];
      if(velocity || g.fixed==63) g.clamp(out[i]);
      else for(int a=0;a<3;++a)
        if(g.inertia[a][a]==0) out[i][a+3]=0; // intrinsically locked by Jolt
    }
  }
 public:
  explicit Response(const std::vector<Mobility> &input) {
    std::map<uint32_t,size_t> index;
    for(size_t i=0;i<input.size();++i) {
      auto &b=input[i];
      if(!b.inverseMass) { pieces.push_back({none,{}}); continue; }
      auto [it,first]=index.emplace(b.group,groups.size());
      if(first) groups.push_back({i,b.inverseMass,b.inverseInertia});
      pieces.push_back({it->second,b.arm});
    }
    force.resize(groups.size());
    speed.resize(groups.size());
    bias.resize(groups.size());
    std::vector<double> target;
    // Orthogonalize only against the connected rows of the two
    // endpoints. A common prescribed support does not connect islands.
    std::vector<size_t> parent(groups.size());
    std::iota(parent.begin(),parent.end(),0);
    auto root=[&](size_t i) {
      while(parent[i]!=i) { parent[i]=parent[parent[i]]; i=parent[i]; }
      return i;
    };
    std::vector<std::vector<size_t>> basis(groups.size());
    for(size_t i=0;i<groups.size();++i) {
      for(auto &row:input[groups[i].piece].supports) {
        if(row.unilateral) continue;
        std::map<size_t,Row> col;
        col[i]=row.self;
        auto id=root(i);
        if(row.peer!=core::absent) {
          auto j=index.at(row.peer);
          subtract(col[j],row.other,-1);
          auto other=root(j);
          if(id!=other) {
            if(basis[id].size()<basis[other].size()) std::swap(id,other);
            parent[other]=id;
            basis[id].insert(basis[id].end(),basis[other].begin(),basis[other].end());
            basis[other].clear();
          }
        }
        auto norm=[&]() {
          double sum=0;
          for(auto &[j,x]:col) sum+=dot(x,groups[j].change(x));
          return sum;
        };
        double original=norm(),deficit=row.deficit;
        // A closed chain can have many redundant pins. A second pass
        // removes cancellation from the first before testing the rank.
        for(int pass=0;pass<2;++pass) for(auto k:basis[id]) {
          double x=0;
          for(auto &t:modes[k]) {
            auto it=col.find(t.group);
            if(it!=col.end()) x+=dot(it->second,t.velocity);
          }
          deficit-=x*target[k];
          if(x) for(auto &t:modes[k]) subtract(col[t.group],t.impulse,x);
        }
        double n=norm();
        if(!(n>0 && n>1.e-12*original)) continue;
        basis[id].push_back(modes.size());
        auto &mode=modes.emplace_back();
        double length=std::sqrt(n);
        target.push_back(deficit/length);
        for(auto &[j,x]:col) if(x!=Row{}) {
          for(auto &a:x) a/=length;
          mode.push_back({j,x,groups[j].change(x)});
          subtract(bias[j],mode.back().velocity,-target.back());
        }
      }
    }
    // For a PSD operator a zero diagonal means the whole row and
    // column vanish. Enforce this on both sides. Even a positive ulp
    // of work gives a sealed room a fictitious escape mode.
    for(auto &mode:modes) for(auto &t:mode)
      for(int a=0;a<6;++a) speed[t.group][a]+=t.velocity[a]*t.velocity[a];
    for(size_t j=0;j<groups.size();++j) for(int a=0;a<6;++a) {
      auto &g=groups[j];
      double d=a<3 ? g.inverseMass:g.inertia[a-3][a-3];
      if(speed[j][a]>=(1-1.e-12)*d) g.fixed|=1u<<a;
    }
  }
  // Stop impulses lie in the complement of the bilateral modes.
  // A prescribed partner can drive a locked axis through a stop, but
  // no pressure impulse can enforce that row. Use the same rank test
  // as for a redundant pin, without locking out motion away from a stop.
  bool mobile(size_t piece,const Mobility::Support &row,size_t partner) const {
    auto i=pieces[piece].group;
    auto j=partner==none ? none:pieces[partner].group;
    Row x=row.self;
    if(j==i) { subtract(x,row.other,-1); j=none; }
    double original=dot(x,groups[i].change(x));
    if(j!=none) original+=dot(row.other,groups[j].change(row.other));
    // Match apply on both endpoints. Two individually clamped axes
    // can otherwise sum to a spurious free direction at a diagonal stop.
    auto y=row.other;
    groups[i].clamp(x);
    double work=dot(x,groups[i].change(x));
    if(j!=none) {
      groups[j].clamp(y);
      work+=dot(y,groups[j].change(y));
    }
    for(auto &mode:modes) {
      double a=0;
      for(auto &t:mode) {
        if(t.group==i) a+=dot(x,t.velocity);
        if(t.group==j) a+=dot(y,t.velocity);
      }
      work-=a*a;
    }
    return work>1.e-12*original;
  }
  size_t rank() const { return modes.size(); }
  size_t size() const { return pieces.size(); }
  // Only the incident velocity includes prescribed motion. Matrix
  // products and contact responses are strictly linear increments.
  void apply(const Rows &loads,Rows &v,core::Vec3 kick={},bool incident=false) {
    gather(loads,kick);
    for(size_t j=0;j<groups.size();++j) {
      groups[j].clamp(force[j]);
      speed[j]=groups[j].change(force[j]);
    }
    project(speed,true);
    for(size_t i=0;i<pieces.size();++i) {
      auto &[j,r]=pieces[i];
      if(j==none) { v[i]={}; continue; }
      auto &u=v[i];
      u=speed[j];
      if(incident) for(int a=0;a<6;++a) u[a]+=bias[j][a];
      for(int a=0;a<3;++a) {
        int b=(a+1)%3,c=(a+2)%3;
        u[a]+=u[b+3]*r[c]-u[c+3]*r[b];
      }
    }
  }
  // Return a per-piece load. Keep the input distribution on welded
  // members, applying the group reaction once at its representative.
  Rows freePart(const Rows &loads) {
    gather(loads,{});
    speed=force;
    project(speed,false);
    auto result=loads;
    for(size_t i=0;i<pieces.size();++i) {
      auto &[j,r]=pieces[i];
      if(j==none) { result[i]={}; continue; }
      if(groups[j].piece!=i) continue;
      auto &f=result[i];
      Row lost{};
      for(int a=0;a<6;++a) lost[a]=force[j][a]-speed[j][a];
      for(int a=0;a<3;++a) {
        int b=(a+1)%3,c=(a+2)%3;
        f[a]-=lost[a];
        f[a+3]-=lost[a+3]-r[b]*lost[c]+r[c]*lost[b];
      }
    }
    return result;
  }
};
}
