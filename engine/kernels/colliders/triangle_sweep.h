// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace physika::sweep {
struct V {
  float x, y, z;
  V operator+(V b) const { return {x+b.x,y+b.y,z+b.z}; }
  V operator-(V b) const { return {x-b.x,y-b.y,z-b.z}; }
  V operator*(float a) const { return {x*a,y*a,z*a}; }
  float axis(int i) const { return i==0 ? x : i==1 ? y : z; }
};
struct Triangle {
  V p[3], v[3];
  float bounce, friction, adhesion;
};
struct Box {
  V lo{INFINITY,INFINITY,INFINITY},hi{-INFINITY,-INFINITY,-INFINITY};
  void add(V p) {
    lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
    hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
  }
};
class Surface {
 public:
  struct Node { Box box; uint32_t first,last,skip; };
  const std::vector<Node> &nodes() const { return tree; }
  const std::vector<Triangle> &triangles() const { return faces; }
 private:
  std::vector<Node> tree;
  std::vector<Triangle> faces;
  void build(size_t first,size_t last,float dt) {
    Box box;
    for(size_t j=first;j<last;++j) for(int i=0;i<3;++i) {
      box.add(faces[j].p[i]); box.add(faces[j].p[i]+faces[j].v[i]*dt);
    }
    size_t index=tree.size();
    tree.push_back({box,uint32_t(first),uint32_t(last),0});
    if(last-first>6) {
      V span=box.hi-box.lo;
      int axis=span.x>span.y ? 0 : 1;
      if(span.z>span.axis(axis)) axis=2;
      size_t mid=(first+last)/2;
      std::nth_element(faces.begin()+first,faces.begin()+mid,faces.begin()+last,
        [axis](const Triangle &a,const Triangle &b){return a.p[0].axis(axis)<b.p[0].axis(axis);});
      tree[index].last=first;
      build(first,mid,dt); build(mid,last,dt);
    }
    tree[index].skip=uint32_t(tree.size());
  }
 public:
  Surface(std::vector<Triangle> data,float dt):faces(std::move(data)) {
    if(!faces.empty()) build(0,faces.size(),dt);
  }
};
}
