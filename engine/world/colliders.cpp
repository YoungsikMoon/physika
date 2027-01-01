// SPDX-License-Identifier: MIT OR Apache-2.0
#include "colliders.h"
#include "core/mesh_components.h"
#include "collider_service.h"
#include "collider_faces.h"
#include <manifold/manifold.h>
#include <cmath>
#include <cstring>
#include <set>
#include <algorithm>

namespace physika::world {
std::optional<std::array<core::Key,2>> SweptBounds::tiles(float spacing, const core::GridDecl &grid,
                                                         float thickness) const {
  if (!flags) return {};
  std::array<core::Key,2> range;
  for (int a=0; a<3; ++a) {
    // Include the surface band and both samples adjacent to a face.
    double margin = thickness / double(grid.h) + 1;
    double l = std::floor(double(lo[a])*spacing/grid.h - margin);
    double r = std::ceil(double(hi[a])*spacing/grid.h + margin);
    l = std::max(l, double(grid.clip ? (*grid.clip)[0][a] : INT32_MIN));
    r = std::min(r, double(grid.clip ? (*grid.clip)[1][a] : INT32_MAX));
    if (l>r) return {};
    range[0][a] = core::tile_origin(int32_t(l));
    range[1][a] = core::tile_origin(int32_t(r));
  }
  return range;
}
namespace {
using namespace gpu;
using namespace core;
constexpr uint32_t slots = gpu::collider_bindings, threads = 64;
enum Pass : uint32_t { Bake, SweepBounds, Scan, Emit, Pose, Points, Faces, Integrate, Exposure, Stencils, Project, Release, Segments, PassCount };
struct Params {
  uint32_t op, base, count, bodies;
  uint32_t starts, ends, knots, samples;
  uint32_t localCount, capacity, pairs, stride;
  float h, seconds, frac, spacing;
  uint32_t offset, pageBase, scanIn, scanOut, leaves, emitterLo, emitterHi, corners, groupFaces;
  float correctionReach=-1;
  ContactBounds bounds;
  float markerMass=-1;
};
struct Body {
  Id id;
  uint32_t kind, axis, first, triangles, tiles, tileCount;
  Vec3 scale;
  float thickness;
  Vec3 dimensions;  // primitive dimensions or mesh upper corner
  float radius;
  Vec3 shift;
  float pitch;
  Quat orientation;
  float margin;
  uint32_t boundsAndFlags, receiver;
  Vec3 lower;
  uint32_t boundary, plane;
};
struct Sample {
  Id id;
  float frac;
  uint32_t first;
};
struct Brick {
  Key key;
  uint32_t body;
};
static_assert(sizeof(Params) == 144 && sizeof(Body) == 128 && sizeof(Sample) == 16 &&
              sizeof(Brick) == 16);

void require(bool ok, const char *reason) {
  if (!ok)
    throw Error("world.colliders", reason, "Check motion, shape and device capacities", "colliders");
}
float norm(Vec3 v) { return std::hypot(v[0], v[1], v[2]); }
float largest(Vec3 v) { return std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])}); }
Page part(Page p, uint64_t off, uint64_t bytes) {
  require(off <= p.bytes && bytes <= p.bytes - off, "Short buffer");
  return {p.buffer, p.offset + off, bytes};
}
Page single(const View &v) {
  require(v.pages.size() == 1, "Random access column exceeds one binding");
  return v.pages.front();
}
const View &view(Step &s, const char *key) { return s.next.at(std::string("colliders/") + key); }

void transfer(Step &s, const View &v, uint64_t skip, Page dst) {
  for (auto p : v.pages) {
    if (skip >= p.bytes) {
      skip -= p.bytes;
      continue;
    }
    while (skip < p.bytes && dst.bytes) {
      auto n = std::min({p.bytes - skip, dst.bytes, uint64_t(1 << 20)});
      s.chunks.push_back(
          {"collider.copy", uint32_t(n), {Copy{part(p, skip, n), part(dst, 0, n)}, Barrier{}}});
      skip += n;
      dst = part(dst, n, dst.bytes - n);
    }
    skip = 0;
  }
  require(!dst.bytes, "Short vertex column");
}

struct Instance {
  Solid solid;
  Hash hash;
  Vec3 scale{1, 1, 1}, shift{};
  Quat rotation{0, 0, 0, 1};
  float margin = 0;
};
Quat multiply(Quat a, Quat b) {
  Quat q{};
  q[3] = a[3] * b[3];
  for (int i = 0; i < 3; ++i) {
    int j = (i + 1) % 3, k = (i + 2) % 3;
    q[i] = a[3] * b[i] + b[3] * a[i] + a[j] * b[k] - a[k] * b[j];
    q[3] -= a[i] * b[i];
  }
  return q;
}

// Slice each triangle into tile-wide strips, then columns. A convex
// polygon intersects every tile between the two remaining extrema.
// Keep coordinates in tile units until the final integer conversion.
using Corner=std::array<double,3>;
struct Polygon {
  std::array<Corner,9> p;
  int count=0;
  Polygon clip(int axis,double plane,double side) const {
    Polygon result;
    for(int i=0;i<count;++i) {
      auto a=p[i], b=p[(i+1)%count];
      double x=side*(a[axis]-plane),y=side*(b[axis]-plane);
      if(x>=0) result.p[result.count++]=a;
      if((x<0 && y>0) || (x>0 && y<0)) {
        for(int k=0;k<3;++k) a[k]+=(b[k]-a[k])*(x/(x-y));
        a[axis]=plane;
        result.p[result.count++]=a;
      }
    }
    return result;
  }
  void cover(int axis,Key key,std::set<Key> &tiles,size_t limit) const {
    if(!count) return;
    double lo=p[0][axis],hi=lo;
    for(int i=1;i<count;++i) {
      lo=std::min(lo,p[i][axis]);
      hi=std::max(hi,p[i][axis]);
    }
    lo=std::floor(lo);
    hi=std::floor(hi);
    require(lo>=INT32_MIN/8 && hi<=INT32_MAX/8,"Mesh outside lattice");
    require(hi-lo+1<=limit,"Local mesh exceeds device binding range");
    for(int i=int(lo);i<=int(hi);++i) {
      key[axis]=8*i;
      if(axis<2) clip(axis,i,1).clip(axis,i+1,-1).cover(axis+1,key,tiles,limit);
      else {
        tiles.insert(key);
        require(tiles.size()<=limit,"Local mesh exceeds device binding range");
      }
    }
  }
};
// Minimum width of a convex polytope occurs at a supporting face
// or a pair of antipodal edges. Keep the original two supporting
// edges and a tangent edge so the shader can follow the actual pose.
using V=manifold::vec3;
// Use the same box hierarchy for extreme points and for intersections
// between arcs of supporting normals. Keep the input order for ties.
struct SpanIndex {
  struct Box {
    V lo,hi;
    size_t id;
    bool opposite(const Box &b) const {
      for(int k=0;k<3;++k) if(lo[k]>-b.lo[k] || hi[k]<-b.hi[k]) return false;
      return true;
    }
  };
  struct Node {
    Box bounds;
    size_t begin,end,right=0;
  };
  std::vector<Node> nodes;
  std::vector<Box> items;

  void build(size_t first,size_t last) {
    if(first==last) return;
    auto box=items[first];
    for(size_t i=first+1;i<last;++i) for(int k=0;k<3;++k) {
      box.lo[k]=std::min(box.lo[k],items[i].lo[k]);
      box.hi[k]=std::max(box.hi[k],items[i].hi[k]);
    }
    auto index=nodes.size();
    nodes.push_back({box,first,last});
    if(last-first<=8) return;
    auto d=box.hi-box.lo;
    int k=d[0]>d[1] ? 0:1;
    if(d[2]>d[k]) k=2;
    auto mid=(first+last)/2;
    std::nth_element(items.begin()+first,items.begin()+mid,items.begin()+last,[&](auto &a,auto &b) {
      return a.lo[k]+a.hi[k]<b.lo[k]+b.hi[k];
    });
    build(first,mid);
    nodes[index].right=nodes.size();
    build(mid,last);
  }

  double extreme(V n,size_t j=0,double best=-INFINITY) const {
    auto &node=nodes[j];
    if(!node.right) {
      for(auto i=node.begin;i<node.end;++i) best=std::max(best,dot(n,items[i].lo));
      return best;
    }
    auto bound=[&](size_t i) {
      auto &b=nodes[i].bounds;
      V p{};
      for(int k=0;k<3;++k) p[k]=n[k]<0 ? b.lo[k]:b.hi[k];
      return dot(n,p);
    };
    size_t a=j+1,b=node.right;
    double x=bound(a),y=bound(b);
    if(x<y) { std::swap(a,b); std::swap(x,y); }
    if(x>best) best=extreme(n,a,best);
    if(y>best) best=extreme(n,b,best);
    return best;
  }

  void opposite(const Box &arc,std::vector<size_t> &out,size_t j=0) const {
    auto &node=nodes[j];
    if(!node.bounds.opposite(arc)) return;
    if(node.right) {
      opposite(arc,out,j+1);
      opposite(arc,out,node.right);
    } else for(auto i=node.begin;i<node.end;++i)
      if(items[i].id<arc.id && items[i].opposite(arc)) out.push_back(items[i].id);
  }
};

using SpanFrame=std::array<uint32_t,6>;
SpanFrame slab(const std::vector<float> &v,const std::vector<uint32_t> &corners,Vec3 scale) {
  auto point=[&](uint32_t i) {
    return V{double(v[3*i])*scale[0],double(v[3*i+1])*scale[1],double(v[3*i+2])*scale[2]};
  };
  std::map<Vec3,uint32_t> ids;
  for(auto i:corners) ids.emplace(Vec3{v[3*i],v[3*i+1],v[3*i+2]},i);
  std::vector<V> cloud;
  for(auto &[p,i]:ids) cloud.push_back({p[0],p[1],p[2]});
  auto hull=manifold::Manifold::Hull(cloud).GetMeshGL();
  std::vector<uint32_t> faces;
  for(auto i:hull.triVerts) {
    auto p=&hull.vertProperties[i*hull.numProp];
    faces.push_back(ids.at({p[0],p[1],p[2]}));
  }
  // Planar components have no volumetric hull. Project onto the
  // two most independent coordinates and build the convex rim there.
  // Its supporting chords need not be edges of a concave input mesh.
  bool planar=faces.empty();
  if(planar) {
    V normal{};
    for(size_t i=0;i<corners.size();i+=3) {
      auto a=point(corners[i]);
      auto n=cross(point(corners[i+1])-a,point(corners[i+2])-a);
      if(dot(n,n)>dot(normal,normal)) normal=n;
    }
    if(!(dot(normal,normal)>0)) return {corners[0],corners[1],corners[0],corners[2],corners[0],corners[1]};
    int k=0;
    for(int j=1;j<3;++j) if(std::abs(normal[j])>std::abs(normal[k])) k=j;
    std::map<std::pair<double,double>,uint32_t> xy;
    for(auto &[key,i]:ids) {
      auto p=point(i);
      xy.emplace(std::make_pair(p[(k+1)%3],p[(k+2)%3]),i);
    }
    std::vector<uint32_t> rim;
    auto chain=[&](auto begin,auto end) {
      auto start=rim.size();
      for(auto it=begin;it!=end;++it) {
        auto p=point(it->second);
        while(rim.size()>start+1) {
          auto a=point(rim[rim.size()-2]),b=point(rim.back());
          if(cross(b-a,p-a)[k]>0) break;
          rim.pop_back();
        }
        rim.push_back(it->second);
      }
      if(rim.size()>start) rim.pop_back();
    };
    chain(xy.begin(),xy.end());
    chain(xy.rbegin(),xy.rend());
    for(size_t i=2;i<rim.size();++i) faces.insert(faces.end(),{rim[0],rim[i-1],rim[i]});
  }
  auto &triangles=faces;
  struct Edge { uint32_t a,b,c,d; bool forward; };
  std::map<std::pair<uint32_t,uint32_t>,Edge> edges;
  SpanIndex points;
  std::set<uint32_t> seen;
  for(size_t i=0;i<triangles.size();i+=3) for(int k=0;k<3;++k) {
    auto a=triangles[i+k],b=triangles[i+(k+1)%3],c=triangles[i+(k+2)%3];
    if(seen.insert(a).second) points.items.push_back({point(a),point(a),a});
    bool forward=a<b;
    if(b<a) std::swap(a,b);
    auto entry=edges.try_emplace({a,b},Edge{a,b,c,c,forward});
    if(!entry.second) entry.first->second.d=c;
  }
  points.build(0,points.items.size());
  auto width=[&](V n) { return points.extreme(n)+points.extreme(-n); };
  double best=INFINITY;
  V normal{};
  SpanFrame frame{};
  auto consider=[&](uint32_t a,uint32_t b,uint32_t c,uint32_t d,bool edgeTie=false) {
    auto n=cross(point(b)-point(a),point(d)-point(c));
    if(!(dot(n,n)>0)) return;
    n=normalize(n);
    double w=width(n);
    SpanFrame candidate{a,b,c,d,a,b};
    if(w<best || (edgeTie && w==best && candidate<frame)) {
      best=w; normal=n; frame=candidate;
    }
  };
  for(size_t i=0;i<triangles.size() && best>0;i+=3)
    consider(triangles[i],triangles[i+1],triangles[i],triangles[i+2]);
  if(!planar && best>0) {
    // A supporting normal at an edge lies on the shorter great-circle
    // arc between the two outward face normals. Bound that arc by its
    // chord expanded by the sagitta. Opposite supports must overlap
    // after reflection through the origin.
    SpanIndex arcs;
    std::vector<Edge> rim;
    for(auto &[key,e]:edges) {
      auto a=point(e.a),x=point(e.b)-a;
      auto u=cross(x,point(e.c)-a),v=cross(point(e.d)-a,x);
      if(!(dot(u,u)>0 && dot(v,v)>0)) continue;
      // A triangulation diagonal has only a face normal, already tested.
      auto bend=cross(u,v);
      if(dot(bend,bend)==0 && dot(u,v)>0) continue;
      u=normalize(u);
      v=normalize(v);
      if(!e.forward) { u=-u; v=-v; }
      V mid=(u+v)*.5;
      double pad=1-std::sqrt(dot(mid,mid))+16*std::numeric_limits<double>::epsilon();
      SpanIndex::Box box{u,v,rim.size()};
      for(int k=0;k<3;++k) {
        box.lo[k]=std::min(u[k],v[k])-pad;
        box.hi[k]=std::max(u[k],v[k])+pad;
      }
      arcs.items.push_back(box);
      rim.push_back(e);
    }
    arcs.build(0,arcs.items.size());
    std::vector<size_t> candidates;
    auto faceWidth=best;
    for(auto &arc:arcs.items) {
      auto e=rim[arc.id];
      auto a=point(e.a),x=point(e.b)-a;
      candidates.clear();
      arcs.opposite(arc,candidates);
      for(auto j:candidates) {
        auto f=rim[j];
        auto b=point(f.a),n=cross(x,point(f.b)-b);
        double span=dot(n,b-a);
        if(span<0) { n=-n; span=-span; }
        if(span*span>best*best*dot(n,n)) continue;
        if(dot(n,point(e.c)-a)<0 || dot(n,point(e.d)-a)<0 ||
           dot(n,point(f.c)-b)>0 || dot(n,point(f.d)-b)>0) continue;
        consider(e.a,e.b,f.a,f.b,best<faceWidth);
      }
    }
  }
  double narrow=INFINITY;
  for(auto &[key,e]:edges) {
    auto t=cross(normal,point(e.b)-point(e.a));
    if(!(dot(t,t)>0)) continue;
    double w=width(normalize(t));
    if(w<narrow) { narrow=w; frame[4]=e.a; frame[5]=e.b; }
  }
  return frame;
}

struct Asset {
  uint32_t kind, first, vertices;
  float pitch;
  Boundaries open;
  Vec3 lo{},hi{};
  uint32_t firstTile=0,tiles=0;
  std::vector<float> hull;
  std::vector<std::array<uint32_t,3>> ranges;

  // Stackless traversal. Each node starts with the index past its
  // subtree and the range of original corners (empty for a branch).
  void indexFacets(const std::vector<float> &xyz) {
    uint32_t count=vertices/3;
    // Stencil rays win earlier, but the point query still regressed
    // on a 108-facet box. Both first won at 192 facets on the L4.
    // Separated pieces prune earlier. The 156-facet mill wheel
    // spends a tenth as long on stencil rays with the same tree.
    if(count<(open.components>1 ? 128u:192u)) return;
    // A separate open sheet may be nearer than the solid containing
    // the query. A single nearest-distance bound cannot prune both.
    if(!open.allOpen) for(const auto &keys:open.table)
      for(auto key:keys) if(key&0x80000000u) return;
    std::vector<uint32_t> order(count);
    for(uint32_t i=0;i<count;++i) order[i]=3*i;
    ranges.reserve(Colliders::facet_bytes(count)/12);
    ranges.resize((count+2)/3);
    struct Box {
      Vec3 lo{},hi{};
      uint32_t n=0;
      void add(const Box &b) {
        if(!b.n) return;
        for(int a=0;a<3;++a) {
          lo[a]=n ? std::min(lo[a],b.lo[a]):b.lo[a];
          hi[a]=n ? std::max(hi[a],b.hi[a]):b.hi[a];
        }
        n+=b.n;
      }
      double cost() const {
        double x=double(hi[0])-lo[0],y=double(hi[1])-lo[1],z=double(hi[2])-lo[2];
        return n*(x*y+y*z+z*x);
      }
    };
    auto bounds=[&](uint32_t j) {
      Box box;
      for(int k=0;k<3;++k) {
        auto p=xyz.data()+3*(j+k);
        Vec3 v{p[0],p[1],p[2]};
        box.add({v,v,1});
      }
      box.n=1;
      return box;
    };
    auto split=[&](auto &visit, uint32_t first, uint32_t end) -> void {
      Box box;
      for(auto i=first;i<end;++i) box.add(bounds(order[i]));
      auto node=ranges.size();
      ranges.resize(node+3);
      std::memcpy(ranges[node+1].data(),box.lo.data(),12);
      std::memcpy(ranges[node+2].data(),box.hi.data(),12);
      bool leaf=end-first<=8;
      if(!leaf) {
        // Long side triangles and short caps can overlap in every
        // median slice. Minimize area times facet count on both sides.
        constexpr int bins=16;
        auto center=[&](uint32_t j,int a) {
          return (double(xyz[3*j+a])+xyz[3*j+3+a]+xyz[3*j+6+a])/3;
        };
        auto bin=[&](uint32_t j,int a) {
          double span=double(box.hi[a])-box.lo[a];
          return std::clamp(int(bins*((center(j,a)-box.lo[a])/span)),0,bins-1);
        };
        // At least four facets per leaf for facet_bytes(), and
        // logarithmic depth even on coincident or skewed inputs.
        uint32_t minimum=std::max(4u,box.n/8);
        int axis=-1,cut=0;
        double best=INFINITY;
        for(int a=0;a<3;++a) if(box.hi[a]>box.lo[a]) {
          Box bucket[bins]{},suffix[bins]{},prefix;
          for(auto i=first;i<end;++i) bucket[bin(order[i],a)].add(bounds(order[i]));
          for(int i=bins-1;i>0;--i) {
            if(i+1<bins) suffix[i]=suffix[i+1];
            suffix[i].add(bucket[i]);
          }
          for(int i=1;i<bins;++i) {
            prefix.add(bucket[i-1]);
            if(prefix.n<minimum || suffix[i].n<minimum) continue;
            double cost=prefix.cost()+suffix[i].cost();
            if(cost<best) { best=cost; axis=a; cut=i; }
          }
        }
        auto mid=first+box.n/2;
        if(axis>=0) mid=uint32_t(std::partition(order.begin()+first,order.begin()+end,
            [&](auto j){return bin(j,axis)<cut;})-order.begin());
        else {
          // A lone outlier can put every other centre in one bin.
          // Keep a spatial median even when no bin cut is balanced.
          axis=0;
          for(int a=1;a<3;++a)
            if(box.hi[a]-box.lo[a]>box.hi[axis]-box.lo[axis]) axis=a;
          std::nth_element(order.begin()+first,order.begin()+mid,order.begin()+end,[&](auto a,auto b) {
            auto x=center(a,axis),y=center(b,axis);
            return x==y ? a<b:x<y;
          });
        }
        visit(visit,first,mid);
        visit(visit,mid,end);
      }
      ranges[node]={uint32_t(ranges.size()),first,leaf ? end-first:0};
    };
    split(split,0,count);
    for(uint32_t i=0;i<count;++i) ranges[i/3][i%3]=order[i];
  }
};
struct Recording {
  Params p{};
  Pages pages;
};
class Service final : public Colliders {
  const Assets &assets;
  ColliderDemand d;
  Limits limits;
  std::vector<Instance> instances;
  std::vector<Id> receivers_;
  struct Extent { Vec3 lo,hi,scale; float skin; bool circular=false; };
  std::vector<Extent> extents;
  std::map<Hash, Asset> shapes;
  uint32_t vertexCount = 0, leaves = 1;
  uint64_t work = 1, face_work = 1, max_body_work = 1;
  // Each disconnected component needs two frame axes and two
  // projected corners after the SDF bricks. Triangle keys are shared.
  uint64_t boundsWords = 0, indexRows = 0;
  std::vector<Brick> bricks;
  std::vector<SpanFrame> planes;
  uint32_t planeBase=0;
  struct Measurement {
    Hash from{},to{};
    Vec3 scale{};
    float fraction=-1;
    std::vector<SpanFrame> frames;
  };
  struct Moving {
    const Asset *asset;
    uint32_t first;
    ColliderTrack track;
    Measurement *last;
  };
  std::vector<Moving> moving;
  std::map<uint32_t,Measurement> changed;
  static void measure(const Asset &asset,const std::vector<float> &v,Vec3 scale,
                      std::vector<SpanFrame> &result) {
    auto &open=asset.open;
    std::vector<std::vector<uint32_t>> parts(std::max(1u,open.components));
    for(uint32_t j=0;j<v.size()/3;++j) {
      uint32_t index=open.components>1 ? open.table[j/9][j/3%3]&0x3fffffffu:0;
      parts[index].push_back(j);
    }
    for(auto &part:parts) result.push_back(slab(v,part,scale));
  }
  void samplePlanes(Step &s,const Recording &r,float frac) const {
    for(auto &x:moving) {
      auto &t=x.track;
      Vec3 scale{};
      for(int k=0;k<3;++k) scale[k]=t.start[k]+frac*(t.end[k]-t.start[k]);
      // Pose, pressure and clearance passes can sample the same shape.
      // Keep just the latest measurement per changing instance.
      auto &last=*x.last;
      float fraction=t.from==t.to ? 0:frac;
      if(last.from!=t.from || last.to!=t.to || last.scale!=scale || last.fraction!=fraction) {
        auto v=x.asset->kind==5 ? x.asset->hull:decode_shape(assets.at(t.from)).data;
        if(t.to!=t.from) {
          auto end=decode_shape(assets.at(t.to)).data;
          require(v.size()==end.size(),"Changed mesh topology");
          for(size_t i=0;i<v.size();++i) v[i]+=frac*(end[i]-v[i]);
        }
        Measurement next{t.from,t.to,scale,fraction,{}};
        measure(*x.asset,v,scale,next.frames);
        last=std::move(next);
      }
      auto &result=last.frames;
      uint64_t bytes=result.size()*sizeof(SpanFrame);
      View dst{{part(r.pages[2],12ull*planeBase+sizeof(SpanFrame)*x.first,bytes)},bytes/12,12,uint32_t(bytes/12)};
      s.upload(dst,{result.data(),bytes});
    }
  }
  mutable Recording current;
  mutable Page delta{};
  mutable float reach=0;
  void correction(Page data,float displacement) const override {
    delta=data;
    reach=displacement;
  }

  void add(Instance a, unsigned depth = 0) {
    auto it = shapes.find(a.hash);
    if (it == shapes.end()) {
      auto shape = decode_shape(assets.at(a.hash));
      if (shape.kind == "EMPTY") return;
      if (shape.kind == "COMPOUND") {
        require(depth < 63 && a.solid.thickness == 0, "Invalid compound depth or shell");
        for (auto &c : shape.children) {
          // Rigid compound translations and child dimensions are already in
          // metres. Only compose the rigid parent frames, never rescale them.
          const auto &q = a.rotation;
          auto p = multiply(multiply(q, {c.P[0], c.P[1], c.P[2], 0}), {-q[0], -q[1], -q[2], q[3]});
          auto rot = multiply(q, c.orient);
          float length = std::hypot(norm({rot[0], rot[1], rot[2]}), rot[3]);
          require(length > 0 && c.margin >= 0, "Invalid compound transform");
          for (auto &v : rot) v /= length;
          Vec3 offset = a.shift;
          for (int i = 0; i < 3; ++i) {
            require(c.scale[i] != 0, "Invalid compound scale");
            offset[i] += p[i];
          }
          add({a.solid, c.shape, c.scale, offset, rot, c.margin}, depth + 1);
        }
        return;
      }
      uint32_t kind = shape.kind == "BOX"           ? 1
                      : shape.kind == "SPHERE"      ? 2
                      : shape.kind == "CAPSULE"     ? 3
                      : shape.kind == "CYLINDER"    ? 4
                      : shape.kind == "CONVEX_HULL" ? 5
                                                    : 6;
      uint64_t n = kind < 5 ? 0 : shape.data.size() / 3 * (kind == 5 ? 6 : 1);
      require(n <= UINT32_MAX - vertexCount, "Too many mesh vertices");
      auto open = kind == 6 ? boundaries(shape.data) : Boundaries{};
      require(n + open.table.size() <= UINT32_MAX - vertexCount, "Too many mesh components");
      it = shapes
               .emplace(a.hash, Asset{kind, vertexCount, uint32_t(n),
                                      d.h / largest(a.solid.scale) / largest(a.scale), std::move(open)})
               .first;
      auto &box=it->second;
      if(kind>=5) {
        for(size_t i=0;i<shape.data.size();++i) {
          auto k=i%3;
          if(i<3) box.lo[k]=box.hi[k]=shape.data[i];
          box.lo[k]=std::min(box.lo[k],shape.data[i]);
          box.hi[k]=std::max(box.hi[k],shape.data[i]);
        }
      } else {
        std::copy(shape.data.begin(),shape.data.end(),box.hi.begin());
      }
      if(kind==6) box.indexFacets(shape.data);
      indexRows+=box.ranges.size();
      vertexCount+=uint32_t(n+box.open.table.size());
    }
    auto &asset = it->second;
    asset.pitch = std::min(asset.pitch, d.h / largest(a.solid.scale) / largest(a.scale));
    require(asset.pitch > 0 && std::isfinite(asset.pitch), "Invalid local spacing");
    require(!a.solid.thickness || asset.kind == 6, "Only meshes support shells");
    // Compound children share a slot, even if the first child was empty.
    if (receivers_.empty() || receivers_.back()!=a.solid.id) {
      receivers_.push_back(a.solid.id);
      // A compound is already expressed in metres, including its
      // child translations. Shell thickness is also a world length.
      extents.push_back({a.shift,a.shift,a.hash==a.solid.shape ? a.solid.scale:Vec3{1,1,1},
                         .5f*a.solid.thickness});
    }
    // Measure the water shape in the unscaled receiver frame, before
    // rotation. A compound child's shift already includes parent scale.
    auto &box=extents.back();
    auto scale=a.scale;
    box.circular=a.hash==a.solid.shape && asset.kind>=2 && asset.kind<=4;
    auto lo=asset.lo,hi=asset.hi;
    for(int k=0;k<3;++k) {
      if(asset.kind>=5) {
        lo[k]*=scale[k];
        hi[k]*=scale[k];
      } else {
        hi[k]=asset.kind==1 ? hi[k]*std::abs(scale[k]):norm(asset.hi)*largest(scale);
        lo[k]=-hi[k];
      }
    }
    for(int mask=0;mask<8;++mask) {
      Quat corner{};
      for(int k=0;k<3;++k) corner[k]=mask&(1<<k) ? hi[k]:lo[k];
      auto q=a.rotation;
      auto r=multiply(multiply(q,corner),{-q[0],-q[1],-q[2],q[3]});
      float pad=a.margin;
      for(int k=0;k<3;++k) {
        box.lo[k]=std::min(box.lo[k],a.shift[k]+r[k]-pad);
        box.hi[k]=std::max(box.hi[k],a.shift[k]+r[k]+pad);
      }
    }
    instances.push_back(a);
  }

  Recording record(Step &s) const {
    Recording r;
    r.p.h = d.h;
    r.p.leaves = leaves;
    r.p.bodies = uint32_t(instances.size());
    r.p.capacity = d.swept_tiles;
    r.p.pairs = d.pairs;
    r.p.localCount = uint32_t(bricks.size());
    r.pages.assign(slots, single(view(s, "dummy")));
    unsigned i = 0;
    for (auto name : {"params", "bodies", "geometry", "bricks", "sdf", "frames", "bounds", "scan",
                      "samples", "vertices"})
      r.pages[i++] = single(view(s, name));
    return r;
  }
  uint32_t group_size(Pass op) const {
    // A workgroup cannot be preempted by slicing the dispatch. Bound its
    // serial triangle traversal too. Each round samples four faces with
    // sixteen lanes each. Powers of two keep groups inside a tile.
    uint32_t n = op==Release ? threads/8 : threads;
    if (op == Faces || op == Integrate)
      while (n > 4 && face_work > 65536 / n) n /= 2;
    return n;
  }
  uint32_t batch(Pass op, uint64_t records=0) const {
    uint32_t count = 262144;
    // Bound triangle traversal while amortizing dispatches over simple solids.
    // Keep workgroups tile-aligned for swept coverage reuse.
    if (op == Faces || op == Integrate) {
      // Four faces already fill a group. Even there, charge both
      // centroid probes against the slice, one cap per traversal.
      auto cost = uint32_t(std::min<uint64_t>(face_work, 3*16384));
      count = std::min(count, 134217728u / cost) / threads * threads;
    }
    // Point queries traverse one hierarchy per thread. Bound their worst
    // case triangle work like face queries, which run 16 lanes per face.
    // Deforming meshes can reach every triangle, even on very dense assets.
    if (op == Points || op == Segments || op == Stencils || op == Project || op == Release) {
      // A stencil can test 32 segments. A pinched centre searches
      // up to 64 samples in eight directions. Each step may clip
      // against eight walls, test a segment and fit eight manifolds.
      // A motion record resamples its owner only, including every
      // child shape of a compound. Round up to equivalent tree probes.
      uint64_t fit=8*(4+(records*max_body_work+work-1)/work);
      uint64_t probes=op==Stencils ? 33 : op==Release ? 8*(11+64*(11+fit)) : op==Project ? 2+fit : 1;
      count=uint32_t(std::min<uint64_t>(count,134217728u/work/probes));
      // Budget in markers. A partial group may have only one active
      // marker, which takes eight lanes for the release search.
      auto rows=group_size(op);
      if(count<rows) return std::max(1u,count);
      count=count/rows*rows;
      return std::min<uint64_t>(uint64_t(limits.groups[0])*rows,count);
    }
    if (op == Bake || op == SweepBounds) count /= work;
    return std::min<uint64_t>(uint64_t(limits.groups[0]) * group_size(op), std::max(threads, count));
  }
  // Give consecutive slices disjoint, aligned parameter records. Only
  // the next block upload can overwrite them, after the last reader.
  static constexpr uint32_t blockBytes=16384;
  uint32_t paramStride=sizeof(Params), blockCount=1;
  uint32_t paramBytes(uint32_t records) const {
    return (records-1)*paramStride+sizeof(Params);
  }
  void dispatch(Step &s, Recording &r, Pass op, uint32_t count, uint32_t base = 0) const {
    static const char *names[] = {"bake", "bounds", "scan", "emit", "pose", "points", "faces", "integrate", "exposure", "stencils", "project", "release", "segments"};
    static_assert(sizeof(names)/sizeof(names[0])==PassCount);
    auto &p = r.p;
    p.op = op;
    p.groupFaces = group_size(op);
    auto slice=batch(op,uint64_t(p.knots)+p.samples);
    auto &dst=view(s,"params");
    std::array<std::byte,blockBytes> data;
    while(count) {
      uint32_t records=std::min(blockCount,1+(count-1)/slice);
      auto bytes=paramBytes(records);
      if(paramStride!=sizeof(Params)) std::memset(data.data(),0,bytes);
      for(uint32_t i=0;i<records;++i) {
        p.count=std::min(count,slice);
        p.base=base;
        std::memcpy(data.data()+i*paramStride,&p,sizeof p);
        count-=p.count;
        base+=p.count;
      }
      s.upload(dst,{data.data(),bytes});
      for(uint32_t i=0;i<records;++i) {
        auto n=i+1<records ? slice:p.count;
        r.pages[0]=part(single(dst),i*paramStride,sizeof p);
        Dispatch cmd{op == Faces || op == Integrate ? "collider_faces" : "collider_service",
                     {(n+p.groupFaces-1)/p.groupFaces,1,1},r.pages};
        // Each marker owns its mask, projection and exit. Shared counters
        // and impulse sums are atomic. Keep a cut after every dispatch for
        // the scheduler, but fence the slices together before reusing params.
        bool independent=op==Project || op==Stencils || op==Release;
        // A partial workgroup can still run the entire search.
        uint32_t units=op==Release ? cmd.groups[0]*p.groupFaces:n;
        s.chunks.push_back({std::string("collider.")+names[op],units,{},independent});
        auto &commands=s.chunks.back().commands;
        commands.push_back(std::move(cmd));
        if(!independent || i+1==records || (i+1)%8==0)
          commands.push_back(Barrier{});
      }
    }
  }
  // During face quadrature binding 7 is no longer needed by the pose
  // scan. Retain the first 16-sample geometry queries across wall trials.
  void patches(Recording &r,const DeviceGrid &grid) const {
    r.p.localCount=r.p.capacity=0;
    auto it=grid.fields.find("patches");
    if(it==grid.fields.end()) return;
    r.pages[7]=single(it->second);
    auto first=1+uint64_t(face_slots)*grid.directory.keys.capacity;
    auto words=r.pages[7].bytes/8;
    require(words<=UINT32_MAX && first+patch_words<=words && grid.fields.count("wall_distance"),
            "Invalid liquid quadrature storage");
    r.p.localCount=uint32_t(first);
    r.p.capacity=uint32_t((words-first)/patch_words);
  }
  Recording at(Step &s, float frac, float pressureSpacing=0) const {
    require(!current.pages.empty() && frac >= 0 && frac <= 1, "Prepare motion before sampling");
    auto r = current;
    r.p.frac = frac;
    r.p.spacing = pressureSpacing;
    if(pressureSpacing>0) samplePlanes(s,r,frac);
    if(delta.bytes) {
      r.p.correctionReach=reach;
      // Project and Release resample the pose during forward clearance.
      // Their marker velocity output owns 27. Lookup is idle in all
      // three passes and is rebound by the face and integration passes.
      r.pages[22]=delta;
    }
    dispatch(s, r, Pose, r.p.bodies);
    return r;
  }

 public:
  Service(const Assets &a, const std::vector<Solid> &list, ColliderDemand demand, const Limits &l)
      : assets(a), d(demand), limits(l) {
    require(d.h > 0 && std::isfinite(d.h) && l.bindings >= slots && l.groups[0],
            "Unsupported collider limits");
    auto alignment=std::max<uint64_t>(4,l.alignment);
    if(alignment<=blockBytes) {
      paramStride=uint32_t(((sizeof(Params)-1)/alignment+1)*alignment);
      blockCount=std::max(1u,uint32_t(std::min<uint64_t>(l.binding_bytes,blockBytes)/paramStride));
    }
    std::set<Id> ids;
    std::vector<Id> dry;
    for (auto &x : list) {
      require(x.id && ids.insert(x.id).second && x.thickness >= 0 && std::isfinite(x.thickness),
              "Invalid solid");
      for (auto v : x.scale) require(v != 0 && std::isfinite(v), "Invalid scale");
      add({x, x.shape});
      if (x.active && (receivers_.empty() || receivers_.back()!=x.id)) dry.push_back(x.id);
    }
    // A dry dynamic joint partner contributes inertia to the same response
    // even with no surface. Keep the GPU's contiguous surface indices first.
    receivers_.insert(receivers_.end(),dry.begin(),dry.end());
    extents.resize(receivers_.size());
    require(instances.size() <= UINT32_MAX / 2, "Too many solids");
    while (leaves < instances.size()) leaves *= 2;
    std::map<Id,uint64_t> body_work;
    uint64_t largestMesh=0;
    for (auto &x : instances) {
      auto &shape = shapes.at(x.hash);
      if (shape.open.components>1)
        boundsWords += 12ull*shape.open.components;
      uint64_t triangles = shape.vertices / 3;
      work += triangles ? triangles : 1;
      body_work[x.solid.id] += triangles ? triangles : 1;
      max_body_work = std::max(max_body_work, body_work[x.solid.id]);
      // The 4x4 footprint is parallel within a face. Analytic shapes
      // have constant cost, but each segment can scan the whole mesh.
      face_work += triangles ? 16 * triangles : 1;
      largestMesh=std::max(largestMesh,triangles);
    }
    // An uncached sample can resample deformation at two clipped
    // centroids. Each lookup traverses at most its owner's mesh.
    face_work+=16*2*largestMesh;
    // Shared shapes use the finest instance pitch. Measure once at
    // that pitch and reuse the exact sorted keys when baking the SDF.
    auto capacity=std::min<uint64_t>(UINT32_MAX,l.binding_bytes)/2048;
    for(uint32_t i=0;i<instances.size();++i) {
      auto &a=instances[i];
      auto &asset=shapes.at(a.hash);
      if(asset.kind<5 || asset.tiles) continue;
      auto v=decode_shape(assets.at(a.hash)).data;
      if(asset.kind==5) {
        std::vector<manifold::vec3> cloud;
        for (size_t i = 0; i < v.size(); i += 3) cloud.push_back({v[i], v[i + 1], v[i + 2]});
        auto hull = manifold::Manifold::Hull(cloud).GetMeshGL();
        v.clear();
        for (auto i : hull.triVerts)
          for (unsigned k = 0; k < 3; ++k) v.push_back(hull.vertProperties[i * hull.numProp + k]);
        require(!v.empty() && v.size() / 3 <= asset.vertices, "Invalid convex hull");
        asset.hull=v;
      }
      std::set<Key> keys;
      for(size_t j=0;j<v.size();j+=9) {
        Polygon triangle;
        triangle.count=3;
        for(int k=0;k<9;++k) triangle.p[k/3][k%3]=double(v[j+k])/asset.pitch/8;
        triangle.cover(0,{},keys,capacity-bricks.size());
      }
      asset.firstTile=uint32_t(bricks.size());
      asset.tiles=uint32_t(keys.size());
      for(auto key:keys) bricks.push_back({key,i});
    }
    planeBase=vertexCount;
    for(auto &a:instances) {
      auto &asset=shapes.at(a.hash);
      if(asset.kind<5) continue;
      auto v=asset.kind==5 ? asset.hull:decode_shape(assets.at(a.hash)).data;
      measure(asset,v,a.hash==a.solid.shape ? a.solid.scale:a.scale,planes);
    }
    require(vertexCount+2ull*planes.size()<=UINT32_MAX/3,"Too many mesh frames");
    vertexCount+=uint32_t(2*planes.size());
    require(d.local_tiles<=capacity-bricks.size(),"Local mesh and reserve exceed device binding range");
    d.local_tiles+=uint32_t(bricks.size());
    plan();
  }
  uint32_t local_tiles() const override { return d.local_tiles; }
  Plan plan() const override {
    Plan p;
    auto put = [&](const char *name, uint64_t n, uint32_t stride) {
      Array a{std::string("colliders/") + name, std::max<uint64_t>(1, n), stride};
      require(layout(a, limits, 0).pages == 1, "Collider array exceeds device binding range");
      p.push_back(a);
    };
    put("dummy", 1, 128);
    put("params", paramBytes(blockCount)/4, 4);
    put("bodies", instances.size(), sizeof(Body));
    put("geometry", vertexCount, 12);
    // Binding 3 holds the spatial index, separate from the vertices.
    // Brick keys cost 16 bytes per 2048-byte SDF tile, leaving room
    // for facet bounds without another Metal or Vulkan binding.
    put("bricks", d.local_tiles+(3*indexRows+3)/4, sizeof(Brick));
    put("sdf", d.local_tiles+(boundsWords+511)/512, 512 * 4);
    // std430 rounds internal vec3 records up to 16-byte alignment.
    put("frames", instances.size(), 128);
    put("bounds", 2ull * leaves, sizeof(SweptBounds));
    auto flows = std::count_if(instances.begin(), instances.end(), [](auto &a) { return a.solid.emitter; });
    if (d.thermal_surfaces) flows = instances.size();
    if (flows) {
      put("emitters", flows, sizeof(SweptBounds));
      p.back().memory = Memory::readback;
    }
    put("scan", 2 * instances.size(), 8);
    put("samples", d.deformation_samples, sizeof(Sample));
    put("vertices", d.deformation_vertices, 12);
    put("origins", d.swept_tiles, 12);
    put("pairs", d.pairs, 4);
    put("status", 4, 4);
    put("count", 1, 4);
    return p;
  }
  ColliderUploads uploads(uint32_t tiles) const override {
    auto bytes = [&](Pass pass, uint64_t n) {
      return paramStride * ((n + batch(pass) - 1) / batch(pass));
    };
    uint64_t n = instances.size(), levels = 0;
    for (uint64_t k = 1; k < n; k *= 2) ++levels;
    uint64_t hull = 0,host=bricks.capacity()*sizeof(Brick)+planes.capacity()*sizeof(SpanFrame);
    // The deformable solver drains its buffer between copies. Count
    // actual brick keys here, not unused SDF capacity or repeated blocks.
    uint64_t largest=std::max<uint64_t>({paramBytes(blockCount),n*sizeof(Body),
        planes.size()*sizeof(SpanFrame),bricks.size()*sizeof(Brick),
        uint64_t(d.deformation_samples)*sizeof(Sample)});
    for (auto &[hash, a] : shapes) {
      largest=std::max<uint64_t>({largest,a.hull.size()*sizeof(float),
          12ull*a.open.table.size(),12ull*a.ranges.size()});
      hull += 12ull * (a.kind == 5 ? a.vertices : a.open.table.size()+a.ranges.size());
      host+=a.hull.capacity()*sizeof(float)+12ull*(a.open.table.capacity()+a.ranges.capacity());
    }
    for(auto &[start,m]:changed) host+=m.frames.capacity()*sizeof(SpanFrame);
    auto pages = [&](uint64_t rows, uint32_t stride) {
      auto per = std::min<uint64_t>(limits.binding_bytes, UINT32_MAX) / stride;
      return rows ? (rows - 1) / per : 0;
    };
    // A substep may flush and refill staging, but one whole parameter
    // block must always fit, even when no face grid was requested.
    return {paramBytes(blockCount) + hull + planes.size()*sizeof(SpanFrame) + n * sizeof(Body) + uint64_t(d.local_tiles) * sizeof(Brick) +
                bytes(Bake, 512ull * d.local_tiles),
            sizeof(Sample) * uint64_t(d.deformation_samples) + bytes(SweepBounds, n) +
                levels * bytes(Scan, n) + bytes(Emit, std::max(1u, std::min(d.pairs, d.swept_tiles))),
            bytes(Pose, n) + bytes(Points, d.points) +
                paramStride * (pages(d.points, 12) + pages(d.points, 8) + pages(d.points, 4)),
            bytes(Pose, n) + bytes(Faces, 1728ull * tiles) + paramStride * pages(tiles, 6912)+planes.size()*sizeof(SpanFrame),host,largest};
  }
  void bake(Step &, const Views &) const override;
  Sweep prepare(Step &, const Motion &) const override;
  void project(Step &s,float frac,float clearance,uint32_t count,
               Page positions,Page drift,Page offsets,Page normals,Page velocities,
               const std::function<uint32_t(Page)> &readCount,ContactBounds bounds,
               ContactExchange exchange) const override {
    require(count<=d.points && clearance>0 && exchange.batch,"Invalid contact projection");
    for(auto p:{positions,drift,offsets,normals,velocities})
      require(p.bytes>=12ull*count,"Invalid projection column");
    require(normals.bytes>=28ull*count && offsets.bytes>=48ull*count+4,"Incomplete contact manifold");
    auto counter=part(offsets,44ull*count,4);
    uint32_t zero=0;
    auto r=at(s,frac);
    r.p.bounds=bounds;
    r.p.spacing=clearance;
    r.p.stride=count;
    r.pages[21]=positions;
    r.pages[23]=drift;
    r.p.offset=exchange.order;
    if(exchange.order)
      require(exchange.order>=3ull*count && (uint64_t(exchange.order)+count)*4<=drift.bytes,
              "Incomplete contact query order");
    r.pages[24]=offsets;
    r.pages[25]=normals;
    r.pages[27]=velocities;
    // Pose has consumed the scan and correction pages. Rebind them for
    // this query only. A geometric query has no marker page.
    if(exchange.markers.bytes) {
      require(exchange.markers.bytes>=32ull*count,"Incomplete contact markers");
      r.pages[7]=exchange.markers;
      r.p.markerMass=0;
      r.p.scanIn=exchange.inlet;
      if(exchange.loads.bytes) {
        require(exchange.loads.bytes>=sizeof(PressureLoad)*receivers_.size() && exchange.unitMass>0,
                "Invalid contact receivers");
        r.pages[26]=exchange.loads;
        r.p.markerMass=exchange.unitMass;
        r.p.localCount=uint32_t(receivers_.size());
        r.p.capacity=exchange.capacity;
        r.p.scanOut=exchange.timedRows;
        if(exchange.capacity) require(exchange.loads.bytes>=
          128ull*receivers_.size()+16+sizeof(TimedImpulse)*exchange.timedRows+20ull*exchange.capacity,"Incomplete liquid contact shares");
      }
    }
    // Only trapped points need the long tangent-plane exit search.
    // Retain the worst-case triangle budget for both dispatches.
    for(uint32_t first=0;first<count;) {
      auto n=std::min(count-first,exchange.batch);
      s.upload(View{{counter},1,4,1},{&zero,sizeof zero});
      dispatch(s,r,Project,n,first);
      auto trapped=readCount(counter);
      require(trapped<=n,"Invalid squeezed point count");
      if(trapped) {
        dispatch(s,r,Release,trapped);
        if(readCount(counter)!=trapped)
          throw Error("liquid.clearance","No connected clearance for trapped liquid",
                      "Check for sealed, collapsing cavities or refine the liquid grid.");
      }
      first+=n;
    }
  }
  void stencils(Step &s, float frac, float pitch, Page markers, uint32_t count, Page blocked, Page order) const override {
    require(count<=d.points && markers.bytes>=32ull*count && blocked.bytes>=4ull*count && pitch>0,
            "Invalid liquid transfer stencil");
    auto r=at(s,frac);
    r.p.spacing=pitch;
    r.pages[21]=markers;
    r.pages[24]=blocked;
    r.p.stride=0;
    if(order.bytes) {
      require(order.bytes>=4ull*count,"Incomplete stencil query order");
      r.pages[23]=order;
      r.p.stride=count;
    }
    dispatch(s,r,Stencils,count);
  }
  void segments(Step &s, float frac, Page pairs, uint32_t count, Page blocked) const override {
    require(pairs.bytes>=24ull*count && blocked.bytes>=4ull*count,"Invalid collider segments");
    auto r=at(s,frac);
    r.pages[21]=pairs;
    r.pages[24]=blocked;
    dispatch(s,r,Segments,count);
  }
  void points(Step &, float, const View &, uint32_t, const Contacts &) const override;
  void track(const std::map<Id,ColliderTrack> &samples) override {
    moving.clear();
    uint32_t first=0,index=0;
    for(auto &a:instances) {
      auto &asset=shapes.at(a.hash);
      while(receivers_[index]!=a.solid.id) ++index;
      auto start=first;
      if(asset.kind>=5) first+=std::max(1u,asset.open.components);
      auto it=samples.find(a.solid.id);
      if(it==samples.end() || a.hash!=a.solid.shape) continue;
      auto t=it->second;
      auto &b=extents[index];
      for(int k=0;k<3;++k) b.scale[k]=std::max(std::abs(t.start[k]),std::abs(t.end[k]));
      if(asset.kind<5) continue;
      if(t.from==Hash{}) t.from=t.to=a.hash;
      bool deformed=t.from!=a.hash || t.to!=a.hash;
      if(deformed || t.start!=a.solid.scale || t.end!=a.solid.scale) changed.try_emplace(start);
      if(auto m=changed.find(start);m!=changed.end()) moving.push_back({&asset,start,t,&m->second});
      b.lo=asset.lo;
      b.hi=asset.hi;
      if(deformed) for(auto h:{t.from,t.to}) {
        auto vertices=decode_shape(assets.at(h)).data;
        require(vertices.size()/3==asset.vertices,"Changed mesh topology");
        for(size_t i=0;i<vertices.size();++i) {
          b.lo[i%3]=std::min(b.lo[i%3],vertices[i]);
          b.hi[i%3]=std::max(b.hi[i%3],vertices[i]);
        }
      }
    }
  }
  float radius(size_t receiver,Vec3 center) const override {
    auto &b=extents.at(receiver);
    Vec3 reach{};
    for(int k=0;k<3;++k)
      reach[k]=std::max(std::abs(b.lo[k]-center[k]),std::abs(b.hi[k]-center[k]))*
               (b.circular ? largest(b.scale):std::abs(b.scale[k]));
    return norm(reach)+b.skin;
  }
  const std::vector<Id>& receivers() const override { return receivers_; }
  void integrate(Step &, float, const DeviceGrid &, float, const View &, const View *) const override;
  void faces(Step &, float, const DeviceGrid &, const Walls &) const override;
};

void Service::bake(Step &s, const Views &uploaded) const {
  auto r = record(s);
  std::vector<Body> bodies;
  std::map<Hash, Body> cache;
  uint64_t nextBounds = 512ull*d.local_tiles;
  uint32_t plane=3*planeBase;
  uint32_t spatial=4*d.local_tiles;
  if(!planes.empty()) {
    uint64_t bytes=planes.size()*sizeof(SpanFrame);
    View dst{{part(r.pages[2],12ull*planeBase,bytes)},bytes/12,12,uint32_t(bytes/12)};
    s.upload(dst,{planes.data(),bytes});
  }
  for (const auto &a : instances) {
    auto &asset = shapes.at(a.hash);
    if (!cache.count(a.hash)) {
      auto shape = decode_shape(assets.at(a.hash));
      Body b{};
      b.kind = asset.kind;
      b.boundary = asset.open.allOpen ? UINT32_MAX : 0;
      b.axis = shape.axis;
      b.first = asset.first;
      b.pitch = asset.pitch;
      if (b.kind < 5) {
        std::copy(shape.data.begin(), shape.data.end(), b.dimensions.begin());
        b.radius = norm(b.dimensions);
      } else {
        auto &v = shape.data;
        if (asset.kind == 5) {
          v=asset.hull;
          View dst{{part(r.pages[2], 12ull * b.first, v.size() * 4)},
                   v.size() / 3,
                   12,
                   uint32_t(v.size() / 3)};
          s.upload(dst, {v.data(), v.size() * 4});
        } else {
          transfer(s, uploaded.at(hex(a.hash)), 40, part(r.pages[2], 12ull * b.first, v.size() * 4));
          // Mesh bodies use the primitive axis for their tree.
          // The first brick precedes every tree, leaving zero for no tree.
          b.axis=0;
          if (!asset.ranges.empty()) {
            uint32_t n=uint32_t(asset.ranges.size());
            b.axis=spatial;
            View dst{{part(r.pages[3],4ull*spatial,12ull*n)},n,12,n};
            s.upload(dst,{asset.ranges.data(),12ull*n});
            spatial+=3*n;
          }
          if (!asset.open.table.empty()) {
            uint32_t first = asset.first + asset.vertices;
            uint32_t n = uint32_t(asset.open.table.size());
            b.boundary = 3*first;
            View dst{{part(r.pages[2], 12ull*first, 12ull*n)}, n, 12, n};
            s.upload(dst, {asset.open.table.data(), 12ull*n});
          }
        }
        b.triangles = uint32_t(v.size() / 9);
        for(size_t i=0;i<v.size();i+=3) {
          for(int k=0;k<3;++k) {
            b.lower[k]=i ? std::min(b.lower[k],v[i+k]):v[k];
            b.dimensions[k]=i ? std::max(b.dimensions[k],v[i+k]):v[k];
          }
          b.radius=std::max(b.radius,norm({v[i],v[i+1],v[i+2]}));
        }
        b.tiles=asset.firstTile;
        b.tileCount=asset.tiles;
      }
      cache.emplace(a.hash, b);
    }
    auto b = cache.at(a.hash);
    b.id = a.solid.id;
    b.receiver = bodies.empty() ? 0 : bodies.back().receiver + (bodies.back().id != b.id);
    b.thickness = a.solid.thickness;
    b.scale = a.scale;
    b.shift = a.shift;
    b.orientation = a.rotation;
    b.boundsAndFlags = (a.hash != a.solid.shape) | (a.solid.emitter ? 2u:0u);
    b.margin = a.margin;
    if(b.triangles) {
      b.plane=plane;
      plane+=6*std::max(1u,asset.open.components);
    }
    if (asset.open.components>1) {
      // Component records are 12 words, starting after whole 512-word
      // bricks. The low bits are free for compound and emitter flags.
      b.boundsAndFlags |= uint32_t(nextBounds);
      nextBounds += 12ull*asset.open.components;
    }
    b.radius = b.radius * largest(a.scale) + norm(a.shift);
    bodies.push_back(b);
  }
  if (!bodies.empty()) s.upload(view(s, "bodies"), {bodies.data(), bodies.size() * sizeof(Body)});
  if (!bricks.empty()) {
    s.upload(view(s, "bricks"), {bricks.data(), bricks.size() * sizeof(Brick)});
    dispatch(s, r, Bake, uint32_t(bricks.size() * 512));
  }
}

Sweep Service::prepare(Step &s, const Motion &m) const {
  require(m.seconds >= 0 && std::isfinite(m.seconds), "Invalid interval");
  auto r = record(s);
  auto &p = r.p;
  p.seconds = m.seconds;
  p.starts = m.start.pieces.count;
  p.ends = m.end.pieces.count;
  p.knots = m.end.knots.count;
  auto bind = [&](unsigned i, const Batch &b, const char *key) {
    if (b.count) {
      auto &v = b.columns.at(key);
      require(v.capacity >= b.count, "Short pose column");
      r.pages[i] = single(v);
    }
  };
  bind(10, m.start.pieces, "id");
  bind(11, m.start.pieces, "P");
  bind(12, m.start.pieces, "orient");
  bind(13, m.end.pieces, "id");
  bind(14, m.end.pieces, "P");
  bind(15, m.end.pieces, "orient");
  bind(16, m.end.pieces, "jump");
  bind(17, m.end.knots, "id");
  bind(18, m.end.knots, "frac");
  bind(19, m.end.knots, "P");
  bind(20, m.end.knots, "orient");
  bind(28, m.start.pieces, "scale");
  bind(29, m.end.pieces, "scale");
  std::vector<Sample> samples;
  uint32_t first = 0;
  require(m.samples.size() <= d.deformation_samples, "Insufficient deformation samples");
  for (auto &a : m.samples) {
    require(a.frac >= 0 && a.frac <= 1 &&
                (samples.empty() || samples.back().id < a.id ||
                 (samples.back().id == a.id && samples.back().frac < a.frac)),
            "Unordered deformation");
    auto it =
        std::find_if(instances.begin(), instances.end(), [&](auto &b) { return a.id == b.solid.id; });
    require(it != instances.end() && it->solid.shape == it->hash, "Unknown deforming mesh");
    auto &asset = shapes.at(it->hash);
    require(asset.kind == 6 && a.vertices.stride == 12 && a.vertices.capacity >= asset.vertices &&
                asset.vertices <= d.deformation_vertices - first,
            "Invalid deformation vertices");
    samples.push_back({a.id, a.frac, first});
    transfer(s, a.vertices, 0, part(r.pages[9], 12ull * first, 12ull * asset.vertices));
    first += asset.vertices;
  }
  p.samples = uint32_t(samples.size());
  if (p.samples) s.upload(view(s, "samples"), {samples.data(), samples.size() * sizeof(Sample)});
  current = r;
  dispatch(s, r, SweepBounds, p.bodies);
  for (p.stride = 1; p.stride < p.bodies; p.stride *= 2) {
    p.scanOut = p.bodies - p.scanIn;
    dispatch(s, r, Scan, p.bodies);
    p.scanIn = p.scanOut;
  }
  auto origins = view(s, "origins");
  auto status = single(view(s, "status"));
  r.pages[24] = single(origins);
  r.pages[25] = single(view(s, "pairs"));
  r.pages[26] = single(view(s, "count"));
  r.pages[27] = status;
  dispatch(s, r, Emit, std::max(1u, std::min(d.swept_tiles, d.pairs)));
  origins.capacity = d.swept_tiles;
  if (!origins.capacity) origins.pages.clear();
  Sweep sweep{{origins, r.pages[26]}, part(status, 12, 4), part(status, 0, 12), {}};
  sweep.obstacles = std::any_of(instances.begin(), instances.end(),
                                [](const auto &a) { return !a.solid.emitter; });
  // Thermal emitters remain obstacles. Their compact swept bounds seed
  // support even when a burning piece leaves the old gas grid.
  if (s.next.count("colliders/emitters")) {
    auto &out = view(s, "emitters");
    auto *mapped = static_cast<const SweptBounds*>(out.mapped.at(0));
    if (d.thermal_surfaces && !instances.empty()) {
      auto bytes = instances.size()*sizeof(SweptBounds);
      auto src = part(r.pages[6], leaves*sizeof(SweptBounds), bytes);
      s.chunks.push_back({"collider.surfaces",1,{Copy{src,part(single(out),0,bytes)}}});
      for (size_t i=0; i<instances.size(); ++i)
        sweep.emitters.emplace_back(instances[i].solid.id,mapped+i);
    } else for (size_t i=0; i<instances.size(); ++i) {
      auto &solid = instances[i].solid;
      if (!solid.emitter) continue;
      auto row = sweep.emitters.size();
      auto src = part(r.pages[6], (leaves+i)*sizeof(SweptBounds), sizeof(SweptBounds));
      auto dst = part(single(out), row*sizeof(SweptBounds), sizeof(SweptBounds));
      s.chunks.push_back({"collider.emitter",1,{Copy{src,dst}}});
      sweep.emitters.emplace_back(solid.id,mapped+row);
    }
  }
  return sweep;
}

void Service::points(Step &s, float frac, const View &positions, uint32_t count,
                     const Contacts &out) const {
  require(count <= d.points, "Too many contact samples");
  auto r = at(s, frac);
  if (out.weights) {
    require(out.emitter && out.corners && out.corners<=out.weights->capacity, "Invalid flow weights");
    auto it=std::find_if(instances.begin(),instances.end(),[&](auto &b){ return b.solid.id==out.emitter; });
    require(it!=instances.end() && shapes.at(it->hash).vertices==out.corners,"Flow weights do not match mesh");
    r.p.corners=out.corners;
    r.pages[23]=single(*out.weights);
  }
  require(out.reach >= 0 && std::isfinite(out.reach), "Invalid contact reach");
  r.p.spacing = out.reach;
  r.p.emitterLo = uint32_t(out.emitter);
  r.p.emitterHi = uint32_t(out.emitter >> 32);
  for (uint32_t base = 0; base < count;) {
    uint32_t n = count - base;
    auto page = [&](unsigned i, const View &v, uint32_t stride) {
      require(v.capacity >= count && v.stride == stride && v.per_page, "Invalid point column");
      n = std::min(n, v.per_page - base % v.per_page);
      r.pages[i] = v.pages.at(base / v.per_page);
      return base - base % v.per_page;
    };
    r.p.offset = page(21, positions, 12);
    r.p.stride = page(24, out.distance, 4);
    r.p.pageBase = page(25, out.normal, 12);
    require(page(26, out.velocity, 12) == r.p.pageBase, "Inconsistent point pages");
    r.p.scanIn = page(27, out.id, out.emitter ? 12 : 8);
    dispatch(s, r, Points, n, base);
    base += n;
  }
}
void Service::integrate(Step &s, float frac, const DeviceGrid &grid, float dt,
                        const View &loads, const View *temperature) const {
  auto r = at(s, frac, grid.fields.count("wall_distance") ? grid.h : 0);
  auto &dir = grid.directory;
  r.p.spacing = grid.h;
  patches(r,grid);
  r.p.capacity=0;
  r.p.seconds = dt;
  r.p.corners = temperature != nullptr;
  r.pages[21] = single(dir.keys);
  r.pages[22] = single(dir.lookup);
  r.pages[23] = dir.size;
  r.pages[24] = single(grid.fields.at("pressure"));
  r.p.scanOut = 0;
  if (temperature) r.pages[25] = single(*temperature);
  if (auto it=grid.fields.find("shear"); it!=grid.fields.end()) {
    require(!temperature && it->second.stride==16*face_slots,"Invalid shear field");
    r.pages[25]=single(it->second);
    r.p.scanOut=1;
  }
  r.pages[26] = single(loads);
  r.p.scanIn = grid.fields.count("wall_distance");
  // Reuse the pose position slots for projected flux during integration.
  auto &flux = grid.fields.at("volume");
  constexpr unsigned slots[] = {11,14,19};
  for (size_t i=0;i<flux.pages.size();++i) r.pages[slots[i]]=flux.pages[i];
  auto &coverage = grid.fields.at("fraction");
  for (uint32_t row = 0; row < dir.keys.capacity;) {
    auto n = std::min<uint32_t>(coverage.per_page, dir.keys.capacity - row);
    r.pages[27] = coverage.pages.at(row / coverage.per_page);
    r.p.offset = r.p.pageBase = row;
    dispatch(s, r, Integrate, n * face_slots);
    row += n;
  }
  if (temperature) dispatch(s, r, Exposure, uint32_t(receivers_.size()));
}

void Service::faces(Step &s, float frac, const DeviceGrid &grid, const Walls &out) const {
  auto r = at(s, frac, grid.fields.count("wall_distance") ? grid.h : 0);
  auto &dir = grid.directory;
  auto tiles = dir.keys.capacity;
  if (!tiles) return;
  require(grid.h >= d.h && tiles <= UINT32_MAX / 512, "Invalid grid");
  r.p.spacing = grid.h;
  patches(r,grid);
  if(r.p.localCount) {
    // Frozen geometry, changing trial twists. Even a motionless body
    // in the original swept bounds can have a new wall velocity.
    r.p.stride=0;
    if(out.substep) r.p.capacity=0;
    else {
      r.pages[26]=single(grid.fields.at("patch_count"));
      // First face pass only. The pose correction binding is now free.
      if(auto it=grid.fields.find("moments");it!=grid.fields.end()) {
        r.pages[27]=single(it->second);
        r.p.corners=it->second.capacity;
        require(r.pages[26].bytes>=8+16*receivers_.size() &&
                r.pages[27].bytes>=20ull*r.p.corners,"Invalid liquid moment storage");
      }
    }
  } else r.p.stride = out.substep;
  r.p.pairs=out.retained;
  r.p.scanIn = grid.fields.count("wall_distance");
  r.pages[21] = single(dir.keys);
  r.pages[22] = single(dir.lookup);
  r.pages[23] = dir.size;
  auto &a = out.solid_frac;
  auto &b = out.solid_vel;
  require(a.capacity >= tiles && b.capacity >= tiles && a.stride == face_slots * 4 &&
              (b.stride == a.stride || b.stride == 3 * a.stride) && a.per_page && a.per_page == b.per_page,
          "Invalid wall columns");
  for (uint32_t row = 0; row < tiles;) {
    auto n = std::min<uint32_t>(a.per_page, uint32_t(tiles - row));
    r.pages[24] = a.pages.at(row / a.per_page);
    r.pages[25] = b.pages.at(row / a.per_page);
    r.p.offset = r.p.pageBase = row;
    r.p.scanOut = b.stride == a.stride ? 0 : n * face_slots;
    dispatch(s, r, Faces, n * face_slots);
    row += n;
  }
}
}  // namespace
gpu::Kernel Colliders::face_kernel() {
  return {"collider_faces", embedded::collider_faces, {threads, 1, 1}, slots};
}
gpu::Kernel Colliders::kernel() {
  return {"collider_service", embedded::collider_service, {threads, 1, 1}, slots};
}

std::unique_ptr<Colliders> colliders(const Assets &a, const std::vector<Solid> &list, ColliderDemand d,
                                     const Limits &l) {
  return std::make_unique<Service>(a, list, d, l);
}
}  // namespace physika::world
