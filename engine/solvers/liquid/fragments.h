// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "inlet.h"
#include "queries.h"
#include <functional>
#include <limits>

namespace physika::liquid {
inline bool canLand(const std::vector<Marker> &points,const std::vector<uint8_t> &contact) {
  double touched=0;
  for(size_t i=0;i<contact.size();i++)
    if((contact[i]&64) && points[i][7]!=0 && points[i][3]>0) touched+=points[i][3];
  return touched>=4;
}

using BlockedLinks=std::function<const uint32_t*(const std::vector<std::array<int,2>>&)>;

// Eight unit markers fill one pressure cell. Classify after transport,
// before the next pressure solve, so a ballistic fragment never seeds a surface blob.
// Adjacent pressure samples can sustain a sheet even when they
// represent columns of unequal weights. Link up to one grid spacing.
inline void separate_fragments(std::vector<Marker> &points,float h,float dt,size_t inletBegin,
                               float density,float acceleration,const std::vector<uint8_t> &contact,
                               std::vector<uint32_t> *stretching=nullptr,
                               const std::vector<uint8_t> &hidden={},
                               const std::vector<float> &clearance={},const BlockedLinks &blocked={},
                               unsigned threads=1) {
  // A diameter below two pressure samples cannot resolve a neck. Leave
  // larger pieces, sheets connected to the pool and inflows on the grid.
  // A marker unit represents h^3/8, so V(sphere of radius h) = 32 pi/3.
  constexpr double pi=3.141592653589793, resolved=32*pi/3;
  using Bin=std::array<int64_t,3>;
  double reach=h*(1.+8*std::numeric_limits<float>::epsilon());
  std::vector<int> group;
  auto bin=[&](const Marker &p) {
    Bin key{};
    for(int a=0;a<3;++a) key[a]=int64_t(std::floor(double(p[a])/reach));
    return key;
  };
  // Keep bins contiguous. Each marker remembers its own bin, the first
  // one visited in every flood. Only the bin lookup follows hash chains,
  // so collisions cannot reorder the markers or change volume sums.
  struct Link { int next=-1, group=-2, cell=-1; };
  struct Cell { Bin key; int head,next; };
  std::vector<Link> links(points.size());
  std::vector<Cell> cells;
  cells.reserve(points.size()/8);
  size_t slots=1;
  while(slots<points.size()/4) slots*=2;
  std::vector<int> heads(slots,-1);
  auto bucket=[&](const Bin &b) -> int& {
    auto hash=b[0]*73856093ull ^ b[1]*19349663ull ^ b[2]*83492791ull;
    return heads[(hash^(hash>>32))&(slots-1)];
  };
  auto find=[&](const Bin &key) {
    int i=bucket(key);
    while(i>=0 && cells[i].key!=key) i=cells[i].next;
    return i;
  };
  auto link=[&](int i,const Bin &key,int tag) {
    int index=find(key);
    if(index<0) {
      auto &head=bucket(key);
      index=int(cells.size());
      cells.push_back({key,-1,head});
      head=index;
    }
    auto &cell=cells[index];
    links[i]={cell.head,tag,index};
    cell.head=i;
  };
  // Spray does not deposit in the pressure grid. A half cell of landings
  // can start a pool on a dry wall. Include contiguous *full* cells of
  // incoming water in that column: otherwise the next layer flies through
  // the first before pressure can support it. Sparse drops stay in flight.
  if(canLand(points,contact)) {
    // As in scatter, use the strongest visible centre at the endpoint.
    // Two sides of a plate cannot deposit into a shared hidden bin.
    for(int i=0;i<int(points.size());++i) {
      auto &p=points[i];
      if(p[3]<=0 || p[7]==0 || size_t(i)>=contact.size()) continue;
      Bin key{};
      int tag=-2;
      auto mask=hidden.empty() ? 0:hidden[i];
      for(int a=0;a<3;a++) key[a]=int64_t(std::ceil(double(p[a]/h)-.5));
      if(mask) {
        Bin lo;
        float t[3];
        for(int a=0;a<3;a++) {
          float q=p[a]/h;
          lo[a]=int64_t(std::floor(q));
          t[a]=q-float(lo[a]);
        }
        float peak=0;
        int owner=-1;
        for(int k=0;k<8;k++) if(!(mask&(1<<k))) {
          float w=1;
          for(int a=0;a<3;a++) w*=(k&(1<<a)) ? t[a]:1-t[a];
          if(w>peak) { peak=w; owner=k; }
        }
        if(owner<0) continue;
        for(int a=0;a<3;a++) {
          int64_t next=lo[a]+((owner>>a)&1);
          if(next!=key[a]) tag=-3;
          key[a]=next;
        }
      }
      link(i,key,tag);
    }

    auto seed=[&](int index,int incoming) {
      auto &cell=cells[index];
      if(cell.head<0) return;
      double total=0,landed=0;
      // The face mask is shared by the two pressure centres, but
      // belongs to the original bin. A moved marker supplies no
      // face information. Use the other end if it was not remapped.
      constexpr int unknown=64;
      int walls=unknown;
      for(int i=cell.head;i>=0;i=links[i].next) {
        total+=points[i][3];
        if(links[i].group!=-3) walls=(walls|contact[i])&63;
        if(contact[i]&64) landed+=points[i][3];
      }
      if(incoming ? (total<8 || (walls&incoming)) : landed<4) return;
      for(int i=cell.head;i>=0;i=links[i].next)
        if(total>=8 || (contact[i]&64)) points[i][7]=0;
      // A closed or cut pressure face stops the column here. Store
      // the six blocked directions in the visited bin itself.
      cell.head=-1-walls;
      group.push_back(index);
    };
    for(int i=0;i<int(cells.size());++i) seed(i,0);
    for(size_t i=0;i<group.size();++i) {
      auto key=cells[group[i]].key;
      for(int a=0;a<3;a++) for(int step:{-1,1}) {
        int walls=-1-cells[group[i]].head;
        if(walls&(1<<(2*a+(step>0)))) continue;
        auto other=key;
        other[a]+=step;
        int j=find(other);
        // With neither face sample available, do not infer a
        // passage through a solid from adjacent cell indices alone.
        if(j>=0) seed(j,(1<<(2*a+(step<0)))|(walls&64));
      }
    }
    // Reuse the sparse bins and links for the bulk component pass.
    for(auto &cell:cells) bucket(cell.key)=-1;
    cells.clear();
    for(auto &entry:links) entry.group=-2;
  }
  for(int i=0;i<int(points.size());++i) {
    auto &p=points[i];
    if(p[3]<=0 || p[7]!=0) continue;
    // Fresh bulk samples are connected to the inlet during this interval.
    link(i,bin(p),size_t(i)>=inletBegin ? int(points.size()) : -1);
  }
  // A sliding film is not in flight. A single accepted wall contact
  // supports its whole connected patch, just like an inlet sample.
  for(size_t i=0;i<contact.size();i++)
    if(contact[i]&64) links[i].group=int(points.size());
  auto clearLink=[&](int u,int v,float d2) {
    if(!blocked || d2==0) return true;
    float r=clearance[u]+clearance[v];
    return d2<r*r;
  };
  auto neighbours=[&](int u,auto visit,bool earlier=false) {
    auto &p=points[u];
    const auto &center=cells[links[u].cell].key;
    // Look for a shortcut in the home bin and across its six faces.
    // The actual flood retains its full 27-bin visit order.
    constexpr int faces[]={13,14,12,16,10,22,4};
    for(int k=0;k<(earlier ? 7:27);++k) {
      int offset=earlier ? faces[k]:(k+13)%27;
      int index=k ? find({center[0]+offset%3-1,center[1]+offset/3%3-1,center[2]+offset/9-1}) : links[u].cell;
      if(index<0) continue;
      int first=earlier && !k ? links[u].next : cells[index].head;
      // A crowded bin can contain many projected rows with no
      // clearance. Bound the shortcut to one cell's worth of probes
      // per bin. The ordered flood below must remain exhaustive.
      int probes=8;
      for(int v=first;v>=0;v=links[v].next) {
        if(earlier && !probes--) break;
        if(earlier ? v>=u : v==u) continue;
        auto &q=points[v];
        float x=p[0]-q[0],y=p[1]-q[1],z=p[2]-q[2];
        float d2=x*x+y*y+z*z;
        if(d2<=reach*reach && visit(v,d2)) return;
      }
    }
  };
  // Overlapping balls of free space certify the entire segment.
  // Flood those links first. A resolved component needs no further
  // tests, even if some alternative path would cross a wall.
  const int supported=int(points.size());
  std::vector<int> pending, uncertain;
  // An unresolved flood exhausts all clear links. If it started at
  // an earlier neighbour, it must therefore have claimed this row too.
  // Find such links independently, reading only immutable bin lists
  // and positions. A link alone says nothing about support yet.
  constexpr int predecessor=-4;
  queries(supported,8192,[&](int begin,int end) {
    for(int i=begin;i<end;++i) {
      if(links[i].group!=-1) continue;
      if(i && points[i-1][3]>0 && points[i-1][7]==0) {
        auto &p=points[i], &q=points[i-1];
        float x=p[0]-q[0],y=p[1]-q[1],z=p[2]-q[2];
        float d2=x*x+y*y+z*z;
        if(d2<h*h && clearLink(i,i-1,d2)) {
          links[i].group=predecessor;
          continue;
        }
      }
      neighbours(i,[&](int v,float d2) {
        if(!clearLink(i,v,d2)) return false;
        links[i].group=predecessor;
        return true;
      },true);
    }
  },threads);
  for(int i=0;i<supported;++i) {
    // Only now have all earlier roots run. An unclaimed row with
    // a clear predecessor belongs to an already supported component.
    if(links[i].group==predecessor) links[i].group=supported;
    if(links[i].group!=-1) continue;
    size_t start=uncertain.size();
    group.assign(1,i);
    links[i].group=i;
    double volume=points[i][3];
    for(size_t j=0;j<group.size() && volume<resolved;++j) {
      int u=group[j];
      bool check=false;
      neighbours(u,[&](int v,float d2) {
        if(links[v].group==i) return false;
        if(!clearLink(u,v,d2)) { check=true; return false; }
        if(links[v].group>=0) volume=resolved;
        else {
          links[v].group=i;
          group.push_back(v);
          volume+=points[v][3];
        }
        return volume>=resolved;
      });
      if(check) uncertain.push_back(u);
    }
    if(volume>=resolved) {
      uncertain.resize(start);
      for(int u:group) links[u].group=supported;
    } else pending.insert(pending.end(),group.begin(),group.end());
  }
  if(pending.empty()) return;
  // Only unresolved groups can change phase. Test their remaining
  // links against the endpoint pose in bounded batches. Union by
  // marker index keeps the result independent of dispatch order.
  if(!uncertain.empty()) {
    auto root=[&](int i) {
      while(i!=supported && links[i].group!=i) {
        int parent=links[i].group;
        if(parent==supported) return supported;
        i=links[i].group=links[parent].group;
      }
      return i;
    };
    std::vector<std::array<int,2>> pairs;
    auto join=[&] {
      if(pairs.empty()) return;
      auto mask=blocked(pairs);
      for(size_t j=0;j<pairs.size();++j) if(!mask[j]) {
        auto a=root(pairs[j][0]), b=root(pairs[j][1]);
        if(a!=b) links[std::min(a,b)].group=std::max(a,b);
      }
      pairs.clear();
    };
    for(int u:uncertain) {
      if(root(u)==supported) continue;
      neighbours(u,[&](int v,float) {
        int a=root(u), b=root(v);
        if(a==supported) return true;
        if(a!=b && (b==supported || u<v)) {
          pairs.push_back({u,v});
          if(pairs.size()==65536) join();
        }
        return false;
      });
    }
    join();
    for(int u:pending) links[u].group=root(u);
  }
  // Reuse the retired spatial links as component lists. Preserve
  // flood order for summation, including groups joined across batches.
  for(int u:pending) links[u].cell=-1;
  for(auto it=pending.rbegin();it!=pending.rend();++it) {
    int u=*it, id=links[u].group;
    if(id==supported) continue;
    links[u].next=links[id].cell;
    links[id].cell=u;
  }
  for(int id:pending) {
    if(links[id].cell<0) continue;
    group.clear();
    double volume=0;
    for(int u=links[id].cell;u>=0;u=links[u].next) {
      group.push_back(u);
      volume+=points[u][3];
    }
    if(volume>=resolved) continue;
    // Below one cell there is no pressure support even for a stable drop.
    // For the rest use a falling-water size bound (twice the capillary
    // length), or the wind load on the whole piece in still air. A fast
    // isolated tip must not atomize an otherwise slow component.
    double d=h*std::cbrt(.75*volume/pi);
    if(volume>=8 && density*acceleration*d*d<=4*.072) {
      double momentum[3]{};
      for(int u:group) for(int a=0;a<3;++a)
        momentum[a]+=double(points[u][3])*points[u][a+4];
      double speed=std::hypot(momentum[0],momentum[1],momentum[2])/volume;
      if(1.225*speed*speed*d<=12*.072) continue;
    }
    // A translating compact drop and a stretching rim have different
    // free areas. Only the latter can pay for independent recoil.
    // The trace of the second moment derivative is independent of
    // translation and rotation. Test the start of the relative
    // drift so pure tangential shear in this step cannot fund a
    // split. Differences remove the shared gravitational impulse.
    if(stretching && group.size()>1) {
      double spread=0, radius2=0, speed2=0;
      const auto &o=points[group.front()];
      for(int a=0;a<3;++a) {
        double x=0,v=0,xv=0;
        for(int u:group) {
          const auto &p=points[u];
          double dx=double(p[a])-o[a], dv=double(p[a+4])-o[a+4];
          dx-=dt*dv;
          x+=p[3]*dx;
          v+=p[3]*dv;
          xv+=p[3]*dx*dv;
          radius2+=p[3]*dx*dx;
          speed2+=double(p[3])*p[a+4]*p[a+4];
        }
        spread+=xv-x*v/volume;
        radius2-=x*x/volume;
      }
      // Interpolating a uniform velocity at eight float stencil taps
      // can leave a few ulps of apparent dilation in a falling drop.
      // Bound its contribution to the moment by Cauchy-Schwarz.
      double roundoff=8*std::numeric_limits<float>::epsilon()*std::sqrt(std::max(0.,radius2)*speed2);
      // Pressure expands a compressed parcel even without a neck.
      // A sphere minimizes the second moment at fixed volume. Include
      // the within-marker moment of the h/2 source cubes (3s^2/12)
      // before testing whether this much water even fits the footprint.
      double extent=radius2/volume+double(h)*h/16;
      if(spread>roundoff && extent>3*d*d/20)
        stretching->insert(stretching->end(),group.begin(),group.end());
    }
    // Change only ownership. Each donor keeps its own position, identity,
    // mass and velocity. Drop subdivision is shared with rim spray. A
    // wet grid or a new pool of landed drops can take them back.
    for(int u:group) points[u][7]=-dt;
  }
}
}
