// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "queries.h"
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace physika::liquid {

// Film disks inherit the attributes of one triangle, even on a shared
// edge. Match mathutils.BVHTree's binary32 distances, four-way partition
// and first-hit tie order. All packets and their draws query one tree.
class FilmSurface {
  using V=std::array<float,3>;

  static V difference(V a,V b) {return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
  static V step(V a,V d,float w) {return {a[0]+w*d[0],a[1]+w*d[1],a[2]+w*d[2]};}
  static float dot(V a,V b) {return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}

  struct Triangle {
    V a,b,c;

    // Voronoi regions of a triangle (Ericson, Real-Time Collision
    // Detection, §5.1.5). Keep each edge's own origin for rounding.
    V project(V p) const {
      V u=difference(b,a),v=difference(c,a);
      auto coordinates=[&](V origin) {
        auto d=difference(p,origin);
        return std::array<float,2>{dot(d,u),dot(d,v)};
      };
      auto [x,y]=coordinates(a);
      if(std::max(x,y)<=0) return a;
      auto [s,t]=coordinates(b);
      if(s>=0 && s>=t) return b;
      float z=x*t-s*y;
      if(x>=0 && s<=0 && z<=0) return x==s?a:step(a,u,x/(x-s));
      auto [m,n]=coordinates(c);
      if(n>=0 && n>=m) return c;
      float r=m*y-x*n;
      if(y>=0 && n<=0 && r<=0) return y==n?a:step(a,v,y/(y-n));
      float q=s*n-m*t;
      if(t>=s && m>=n && q<=0) {
        float length=(t-s)+(m-n);
        return length==0?b:step(b,difference(c,b),(t-s)/length);
      }
      float inv=1.f/(q+r+z);
      return step(step(a,u,r*inv),v,z*inv);
    }

    V normal() const {
      auto u=difference(c,b),v=difference(a,b);
      V n{u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]};
      float square=dot(n,n);
      if(square<=1.e-35f) return {};
      float scale=1.f/std::sqrt(square);
      for(float &x:n) x*=scale;
      return n;
    }
  };

  struct Node {
    V low,high;
    int face=-1,axis=0;
    float bound(V p) const {
      V d{};
      for(int k=0;k<3;++k) d[k]=p[k]-std::clamp(p[k],low[k],high[k]);
      return dot(d,d);
    }
  };
  std::vector<Triangle> triangles;
  std::vector<Node> nodes;

  // Partition by upper extent with median-of-three Hoare selection.
  // An arbitrary nth_element can assign equal keys to different children.
  static void split(Node *a,int count,int rank,int axis) {
    auto key=[&](int i){return a[i].high[axis];};
    int lo=0,hi=count;
    while(hi-lo>3) {
      float x=key(lo),y=key(hi-1);
      float pivot=std::clamp(key(lo+(hi-lo)/2),std::min(x,y),std::max(x,y));
      int left=lo,right=hi-1;
      for(;;) {
        while(key(left)<pivot) ++left;
        while(key(right)>pivot) --right;
        if(left>=right) break;
        std::swap(a[left++],a[right--]);
      }
      if(rank<left) hi=left;
      else lo=left;
    }
    for(int i=lo+1;i<hi;++i)
      for(int j=i;j>lo && key(j)<key(j-1);--j) std::swap(a[j],a[j-1]);
  }

  // A complete four-way heap. The last branch may be short. Count
  // leaves bottom up, then partition their boxes in spatial order.
  void build(size_t at,Node *items,const std::vector<int> &sizes) {
    auto &box=nodes[at];
    box=*items;
    if(sizes[at]==1) return;
    box.face=-1;
    for(int i=1;i<sizes[at];++i) for(int k=0;k<3;++k) {
      box.low[k]=std::min(box.low[k],items[i].low[k]);
      box.high[k]=std::max(box.high[k],items[i].high[k]);
    }
    auto length=difference(box.high,box.low);
    for(int k=1;k<3;++k) if(length[k]>=length[box.axis]) box.axis=k;
    int left=sizes[at];
    for(size_t child=4*at+1;left;child++) {
      int count=sizes[child];
      if(count<left) split(items,left,count,box.axis);
      build(child,items,sizes);
      items+=count;
      left-=count;
    }
  }

  struct Hit { float distance; int id=-1; V point{}; };
  void search(size_t at,V p,Hit &hit) const {
    const auto &box=nodes[at];
    if(box.face>=0) {
      V q=triangles[box.face].project(p),d=difference(q,p);
      float distance=dot(d,d);
      if(distance<hit.distance) hit={distance,box.face,q};
      return;
    }
    size_t first=4*at+1,limit=std::min(first+4,nodes.size());
    bool reverse=p[box.axis]>nodes[first].high[box.axis];
    for(size_t i=first;i<limit;++i) {
      size_t j=reverse?limit-1-(i-first):i;
      if(nodes[j].bound(p)<hit.distance) search(j,p,hit);
    }
  }

 public:
  FilmSurface(const float *xyz,int vertices,const int *faces,int count) {
    if(count<1 || vertices<1) throw std::invalid_argument("Empty film surface");
    std::vector<Node> items(count);
    triangles.resize(count);
    auto vertex=[&](int i) {
      if(i<0 || i>=vertices) throw std::invalid_argument("Invalid film vertex");
      auto p=xyz+3ll*i;
      if(!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
        throw std::invalid_argument("Invalid film position");
      return V{p[0],p[1],p[2]};
    };
    constexpr float pad=std::numeric_limits<float>::epsilon();
    for(int i=0;i<count;++i,faces+=3) {
      auto &tri=triangles[i];
      tri={vertex(faces[0]),vertex(faces[1]),vertex(faces[2])};
      items[i].face=i;
      for(int k=0;k<3;++k) {
        items[i].low[k]=std::min({tri.a[k],tri.b[k],tri.c[k]})-pad;
        items[i].high[k]=std::max({tri.a[k],tri.b[k],tri.c[k]})+pad;
      }
    }
    size_t branches=(size_t(count)+1)/3;
    nodes.resize(branches+count);
    std::vector<int> sizes(nodes.size(),1);
    std::fill_n(sizes.begin(),branches,0);
    for(size_t i=nodes.size()-1;i;i--) sizes[(i-1)/4]+=sizes[i];
    build(0,items.data(),sizes);
  }

  void project(const float *samples,int count,float radius,float *xyz,float *normals,int *ids) const {
    queries(count,512,[&](int begin,int end) {
      for(int i=begin;i<end;++i) {
        auto p=samples+3ll*i;
        Hit hit{radius*radius};
        search(0,{p[0],p[1],p[2]},hit);
        ids[i]=hit.id;
        V normal=hit.id<0 ? V{}:triangles[hit.id].normal();
        std::copy_n(hit.point.data(),3,xyz+3ll*i);
        std::copy_n(normal.data(),3,normals+3ll*i);
      }
    });
  }
};
}
