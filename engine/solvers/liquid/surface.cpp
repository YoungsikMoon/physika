// SPDX-License-Identifier: MIT OR Apache-2.0
// Surface nets on the shared marker density lattice. Each crossing contributes
// its interpolated position to all four incident cells and joins them by a quad.
#include "core/mesh_components.h"
#include <algorithm>
#include <array>
#include "film_surface.h"
#include "queries.h"
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_map>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using physika::liquid::queries;

using Point3=std::array<double,3>;
using Key=std::array<int64_t,3>;
struct Hash {
  size_t operator()(const Key &k) const {
    return uint64_t(k[0])*73856093u ^ uint64_t(k[1])*19349663u ^ uint64_t(k[2])*83492791u;
  }
};

Point3 clampPoint(Point3 p,const double *box) {
  for (int k=0;k<3;++k) p[k]=std::clamp(p[k],box[k],box[k+3]);
  return p;
}

double dot(const Point3 &a,const Point3 &b) {
  return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

Point3 offset(Point3 a,const Point3 &b,double t) {
  for (int k=0;k<3;++k) a[k]+=t*b[k];
  return a;
}

Point3 cross(Point3 a,Point3 b) {
  return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}

// The evaluated mesh may enclose a cavity. Use the local contact on
// the actual triangles for both contour fitting and ray visibility.
struct ContactMesh {
  static constexpr double edgeTolerance=1.e-13;
  struct Face {
    Point3 p[3],n;
    double height,overhang;
    bool closed;
    Point3 closest(Point3 x) const {
      Point3 q{};
      double best=std::numeric_limits<double>::infinity();
      bool inside=true;
      for(int i=0;i<3;++i) {
        auto a=p[i],edge=offset(p[(i+1)%3],a,-1),d=offset(x,a,-1);
        if(dot(cross(edge,d),n)<0) inside=false;
        auto point=offset(a,edge,std::clamp(dot(d,edge)/dot(edge,edge),0.,1.));
        auto delta=offset(point,x,-1);
        double r=dot(delta,delta);
        if(r<best) { q=point; best=r; }
      }
      return inside ? offset(x,n,height-dot(x,n)):q;
    }
  };
  struct Node {
    Point3 lo,hi;
    int start,end,next;
  };
  std::vector<Face> faces;
  std::vector<Node> nodes;
  double winding=1,padding=0;

  void build(int begin,int end) {
    int index=int(nodes.size());
    Node box{faces[begin].p[0],faces[begin].p[0],begin,end,0};
    for(int i=begin;i<end;++i) for(auto &p:faces[i].p) for(int k=0;k<3;++k) {
      box.lo[k]=std::min(box.lo[k],p[k]);
      box.hi[k]=std::max(box.hi[k],p[k]);
    }
    nodes.push_back(box);
    if(end-begin>4) {
      auto width=offset(box.hi,box.lo,-1);
      int axis=int(std::max_element(width.begin(),width.end())-width.begin());
      int mid=begin+(end-begin)/2;
      auto key=[&](const Face &f) { return f.p[0][axis]+f.p[1][axis]+f.p[2][axis]; };
      std::nth_element(faces.begin()+begin,faces.begin()+mid,faces.begin()+end,
                       [&](auto &a,auto &b){return key(a)<key(b);});
      nodes[index].end=begin;
      build(begin,mid);
      build(mid,end);
    }
    nodes[index].next=int(nodes.size());
  }

  void load(const double *data,int count,const Point3 *axis,double radius) {
    padding=radius;
    std::vector<double> xyz;
    xyz.reserve(9ll*count);
    for(int i=1;i<=count;++i) {
      auto p=data+16ll*i+6;
      xyz.insert(xyz.end(),p,p+9);
    }
    auto components=physika::core::boundaries(xyz);
    double volume=0;
    for(int i=1;i<=count;++i) {
      Face f{};
      auto v=data+16ll*i+6;
      for(auto &p:f.p) for(int k=0;k<3;++k) p=offset(p,axis[k],*v++*data[3+k]);
      auto n=cross(offset(f.p[1],f.p[0],-1),offset(f.p[2],f.p[0],-1));
      double area=std::sqrt(dot(n,n));
      if(!area) continue;
      f.closed=components.table.empty() ? !components.allOpen:
                 !(components.table[(i-1)/3][(i-1)%3]&0x80000000u);
      if(f.closed) volume+=dot(f.p[0],n);
      f.n=offset({},n,1/area);
      f.height=dot(f.p[0],f.n);
      // Each signed edge test in crossings allows a negative barycentric
      // weight of tolerance * edge length squared / twice the area.
      // Their sum times the diameter bounds the reach past the face.
      double sum=0,longest=0;
      for(int k=0;k<3;++k) {
        auto edge=offset(f.p[(k+1)%3],f.p[k],-1);
        sum+=dot(edge,edge);
        longest=std::max(longest,dot(edge,edge));
      }
      f.overhang=edgeTolerance*sum*std::sqrt(longest)/area;
      faces.push_back(f);
    }
    if(faces.empty()) throw std::invalid_argument("Empty liquid mesh");
    winding=volume<0 ? -1:1;
    build(0,int(faces.size()));
  }

  // As in the collider service, count half-open crossings on closed
  // components only. The nearest face alone cannot sign an edge tie.
  bool inside(Point3 x) const {
    bool result=false;
    for(int j=0;j<int(nodes.size());) {
      const auto &box=nodes[j++];
      if(x[0]>=box.hi[0] || x[1]<box.lo[1] || x[1]>=box.hi[1] ||
         x[2]<box.lo[2] || x[2]>=box.hi[2]) { j=box.next; continue; }
      for(int i=box.start;i<box.end;++i) {
        auto &f=faces[i];
        if(!f.closed || !f.n[0] || (f.height-dot(x,f.n))*f.n[0]<=0) continue;
        for(int k=0;k<3;++k) {
          auto a=offset(f.p[k],x,-1),b=offset(f.p[(k+1)%3],x,-1);
          if((a[2]>0)!=(b[2]>0) && (b[2]>a[2] ? a[1]*b[2]>b[1]*a[2]:a[1]*b[2]<b[1]*a[2]))
            result=!result;
        }
      }
    }
    return result;
  }

  struct Contact {
    const Face *face;
    Point3 delta;
    double gap;
  };

  // A film can use only a face aligned with its plane, including
  // when a bed and a side wall belong to the same evaluated mesh.
  Contact nearest(Point3 x,const Point3 *plane=nullptr,
                  double radius=std::numeric_limits<double>::infinity()) const {
    double best=radius*radius;
    Contact hit{};
    bool solid=inside(x);
    // Projecting onto a long edge can round an endpoint beyond the
    // vertex bounds, even to zero. Pad in coordinate space before
    // squaring so that the earlier face still wins a rounded tie.
    const auto &root=nodes.front();
    double scale=0;
    for(int k=0;k<3;++k)
      scale=std::max({scale,std::abs(x[k]),std::abs(root.lo[k]),std::abs(root.hi[k])});
    double pad=32*std::numeric_limits<double>::epsilon()*scale;
    auto lower=[&](int j) {
      const auto &box=nodes[j];
      double r=0;
      for(int k=0;k<3;++k) {
        double d=x[k]-std::clamp(x[k],box.lo[k]-pad,box.hi[k]+pad);
        r+=d*d;
      }
      return r;
    };
    // Tighten the radius on the near branch first. Keep the original
    // traversal's face order for equal-distance contacts at an edge.
    auto visit=[&](auto &self,int j) -> void {
      const auto &box=nodes[j];
      if(box.start==box.end) {
        int a=j+1,b=nodes[a].next;
        double u=lower(a),v=lower(b);
        if(u>v) {std::swap(a,b);std::swap(u,v);}
        if(u<=best) self(self,a);
        if(v<=best) self(self,b);
        return;
      }
      for(int i=box.start;i<box.end;++i) {
        auto &f=faces[i];
        if(solid && !f.closed) continue;
        if(plane && std::abs(dot(*plane,f.n))<=.90) continue;
        auto d=offset(x,f.closest(x),-1);
        double dist=dot(d,d);
        if(plane && std::abs(dot(*plane,d))<=.90*std::sqrt(dist)) continue;
        if(dist<best || (dist==best && hit.face && &f<hit.face)) {
          hit.face=&f;
          hit.delta=d;
          best=dist;
        }
      }
    };
    visit(visit,0);
    if(!hit.face && plane) return {};
    if(!hit.face) throw std::invalid_argument("No liquid mesh contact");
    hit.gap=(solid ? -1:1)*std::sqrt(best);
    return hit;
  }

  Point3 normalAt(const Contact &hit) const {
    return hit.gap ? offset({},hit.delta,1/hit.gap):offset({},hit.face->n,winding);
  }

  Point3 support(Point3 x,double &height) const {
    auto hit=nearest(x);
    auto normal=normalAt(hit);
    height=dot(normal,x)-hit.gap+padding;
    return normal;
  }

  bool onSurface(Point3 x,double epsilon=0) const {
    double reach=padding+epsilon;
    return anyFaceNear(x,reach,[&](const Face &f) {
      auto d=offset(x,f.closest(x),-1);
      return dot(d,d)<=reach*reach;
    });
  }

  template<class Accept>
  bool anyFaceNear(Point3 x,double reach,Accept accept) const {
    for(int j=0;j<int(nodes.size());) {
      const auto &box=nodes[j++];
      bool outside=false;
      for(int k=0;k<3;++k) outside|=x[k]<box.lo[k]-reach || x[k]>box.hi[k]+reach;
      if(outside) { j=box.next; continue; }
      for(int i=box.start;i<box.end;++i) if(accept(faces[i])) return true;
    }
    return false;
  }

  bool embedded(Point3 x) const {
    double h;
    auto n=support(x,h);
    double tolerance=32*std::numeric_limits<double>::epsilon()*
                     (std::sqrt(dot(x,x))+std::abs(h));
    return dot(n,x)<h-tolerance;
  }

  // A triangle crossing a face's infinite plane may be completely
  // outside the rim. Test both triangle normals and every edge pair.
  bool overlaps(const Point3 (&p)[3]) const {
    for(auto &v:p) if(inside(v) && embedded(v)) return true;
    auto n=cross(offset(p[1],p[0],-1),offset(p[2],p[0],-1));
    for(int j=0;j<int(nodes.size());) {
      const auto &box=nodes[j++];
      bool clear=false;
      for(int k=0;k<3;++k)
        if(std::min({p[0][k],p[1][k],p[2][k]})>=box.hi[k]+padding ||
           std::max({p[0][k],p[1][k],p[2][k]})<=box.lo[k]-padding) clear=true;
      if(clear) { j=box.next; continue; }
      for(int i=box.start;i<box.end;++i) {
        auto &f=faces[i];
        auto separated=[&](Point3 axis) {
          double square=dot(axis,axis);
          if(!square) return false;
          double a=dot(axis,p[0]),b=dot(axis,p[1]),c=dot(axis,p[2]);
          double u=dot(axis,f.p[0]),v=dot(axis,f.p[1]),w=dot(axis,f.p[2]);
          double gap=std::max(std::min({a,b,c})-std::max({u,v,w}),
                              std::min({u,v,w})-std::max({a,b,c}));
          return gap>=padding*std::sqrt(square);
        };
        if(separated(n) || separated(f.n)) continue;
        bool apart=false;
        for(int a=0;a<3 && !apart;++a) {
          auto e=offset(p[(a+1)%3],p[a],-1);
          // Parallel faces inside the rounding margin also need
          // in-plane edge normals.
          auto d=offset(f.p[(a+1)%3],f.p[a],-1);
          apart=separated(cross(n,e)) || separated(cross(f.n,d));
          for(int b=0;b<3 && !apart;++b)
            apart=separated(cross(e,offset(f.p[(b+1)%3],f.p[b],-1)));
        }
        if(!apart) return true;
      }
    }
    return false;
  }

  template<class F>
  void crossings(Point3 a,Point3 d,double enter,double leave,F visit) const {
    for(int j=0;j<int(nodes.size());) {
      const auto &box=nodes[j++];
      double low=enter,high=leave;
      for(int k=0;k<3;++k) {
        if(!d[k]) {
          if(a[k]<box.lo[k] || a[k]>box.hi[k]) { low=high+1; break; }
        } else {
          double l=(box.lo[k]-a[k])/d[k],h=(box.hi[k]-a[k])/d[k];
          low=std::max(low,std::min(l,h));
          high=std::min(high,std::max(l,h));
        }
      }
      if(low>high || high<=enter || low>=leave) { j=box.next; continue; }
      for(int i=box.start;i<box.end;++i) {
        auto &f=faces[i];
        double v=dot(d,f.n);
        if(!v) continue;
        double t=(f.height-dot(a,f.n))/v;
        if(t<=enter || t>=leave) continue;
        auto x=offset(a,d,t);
        bool inside=true;
        for(int k=0;k<3;++k) {
          auto base=f.p[k],edge=offset(f.p[(k+1)%3],base,-1);
          if(dot(cross(edge,offset(x,base,-1)),f.n)<-edgeTolerance*dot(edge,edge)) inside=false;
        }
        if(inside) visit(f,t);
      }
    }
  }

  const Face *exit(Point3 x,Point3 d) const {
    if(!dot(d,d) || !inside(x)) return nullptr;
    // Reserve the rounding clearance within the cell diagonal.
    double end=(std::sqrt(3.)-padding)/std::sqrt(dot(d,d));
    const Face *face=nullptr;
    crossings(x,d,0,end,[&](const Face &f,double t) {
      if(f.closed && t<end) { face=&f; end=t; }
    });
    return face;
  }

  bool hit(Point3 a,Point3 d,double &enter,double &leave) const {
    double nearest=std::numeric_limits<double>::infinity();
    std::vector<double> cuts;
    crossings(a,d,enter,leave,[&](const Face &f,double t) {
      if(f.closed) cuts.push_back(t);
      else nearest=std::min(nearest,std::abs(t));
    });
    // A chord grazing a shared edge can meet several closed faces
    // at the same time without entering the solid. Only occupied
    // intervals occlude light. Open sheets block at the crossing.
    std::sort(cuts.begin(),cuts.end());
    double low=enter;
    for(size_t i=0;i<=cuts.size();++i) {
      double high=i<cuts.size() ? cuts[i]:leave;
      double distance=std::max({0.,low,-high});
      if(high>low && distance<nearest) {
        auto sample=offset(a,d,.5*(low+high));
        if(inside(sample) && embedded(sample)) nearest=distance;
      }
      low=high;
    }
    if(!std::isfinite(nearest)) return false;
    enter=leave=nearest;
    return true;
  }
};

// A point on each side of a box edge, or two on a cylinder, can be
// outside while the joining chord still crosses the solid. Keep the
// whole quad in one exterior half-space. Otherwise clipping the
// second triangle can drag the shared diagonal back through a wall. A circular section uses
// the tangent at the mean radial direction, plus its two flat caps.
struct Hull {
  Point3 center,half,axis[3],extent{};
  bool cylinder,oriented=true;

  ContactMesh mesh;
  // Indexed by component lattice coordinates so adjacent tiles agree.
  struct Cut { int x,y,z,axis; double from,to; };
  std::vector<Cut> cuts;
  // A thin layer on the mesh borrows raster thickness for connectivity.
  // Restore its depth at the wet end of each incident crossing.
  struct Film { int x,y,z; Point3 normal; double gap, contraction; };
  std::vector<Film> films;
  Point3 wet{},boundsOffset{};
  double wetHeight=0;

  Hull(const double *data,double radius,int count) : cylinder(data[15]>0) {
    if(data[15]<0 && (!(data[15]>-count) || std::trunc(data[15])!=data[15]))
      throw std::invalid_argument("Truncated liquid mesh");
    if(data[15]<0) radius+=data[16+3];
    for (int k=0;k<3;++k) {
      center[k]=data[k];
      half[k]=data[3+k]+radius;
      for (int j=0;j<3;++j) {
        axis[k][j]=data[6+3*k+j];
        extent[j]+=half[k]*std::abs(axis[k][j]);
      }
    }
    if(data[15]<0) {
      mesh.load(data,int(-data[15]),axis,radius);
      std::copy_n(data+16,3,boundsOffset.begin());
      // The common wet half-space, if any, is a signed box axis.
      for(int k=0;k<3;++k) if(std::abs(data[20])==k+1) {
        wet=offset({},axis[k],std::copysign(1.,data[20]));
        wetHeight=half[k];
      }
    }
  }

  // Shortest world rotation from the old basis. The skew part
  // supplies twice the sine of the turn and the trace its cosine.
  Point3 turnFrom(const Hull &old) const {
    Point3 spin{};
    double cosine=-1;
    for(int k=0;k<3;++k) {
      spin=offset(spin,cross(old.axis[k],axis[k]),1);
      cosine+=dot(old.axis[k],axis[k]);
    }
    double sine=std::sqrt(dot(spin,spin));
    return sine ? offset({},spin,std::atan2(sine,cosine)/sine):Point3{};
  }

  Point3 transport(Point3 arm,const Hull &old) const {
    Point3 result{};
    for(int k=0;k<3;++k) result=offset(result,old.axis[k],dot(arm,axis[k]));
    return result;
  }

  explicit Hull(const double *box) : axis{{1,0,0},{0,1,0},{0,0,1}}, cylinder(false),oriented(false) {
    for (int k=0;k<3;++k) {
      center[k]=(box[k]+box[k+3])*.5;
      extent[k]=half[k]=(box[k+3]-box[k])*.5;
    }
  }

  // Intersect the open segment with the interior, so a donor on a
  // contact plane can still shade a point on that same face.
  bool blocks(const double *p,const double *q,double *contact=nullptr) const {
    Point3 a{},d{};
    for(int k=0;k<3;++k) {
      if(std::min(p[k],q[k])>=center[k]+extent[k] ||
         std::max(p[k],q[k])<=center[k]-extent[k]) return false;
      a[k]=p[k]-center[k];
      d[k]=q[k]-p[k];
    }
    double enter=0,leave=1;
    if(!interval(a,d,enter,leave)) return false;
    if(contact) *contact=enter;
    return true;
  }

  // Both contour interpolation and volume fitting start on the wet
  // side. Stop at the first triangle reached along that displacement.
  Point3 clipStep(Point3 a,Point3 b) const {
    double t;
    if(!blocks(a.data(),b.data(),&t)) return b;
    Point3 d=offset(b,a,-1);
    double length=std::sqrt(dot(d,d));
    return offset(a,d,std::max(0.,t-mesh.padding/length));
  }

  // Clip either a forward segment or both ends of a stretching film.
  // a is relative to the solid centre. Retain open contact planes.
  bool interval(const Point3 &a,const Point3 &d,double &enter,double &leave) const {
    if(!mesh.nodes.empty()) return mesh.hit(a,d,enter,leave);
    for(int j=cylinder?2:0;j<3;++j) {
      double x=dot(a,axis[j]),v=dot(d,axis[j]),r=half[j];
      if(!v) {
        if(std::abs(x)>=r) return false;
      } else {
        double lo=(-r-x)/v,hi=(r-x)/v;
        enter=std::max(enter,std::min(lo,hi));
        leave=std::min(leave,std::max(lo,hi));
        if(enter>=leave) return false;
      }
    }
    if(!cylinder) return true;
    // The cap interval must also intersect the radial interval.
    // Use perpendicular distance to avoid cancellation when the ray
    // starts a long way from a thin shaft.
    double x=dot(a,axis[0]),y=dot(a,axis[1]);
    double u=dot(d,axis[0]),v=dot(d,axis[1]);
    double speed2=u*u+v*v,r2=half[0]*half[0];
    if(!speed2) return x*x+y*y<r2;
    double cross=x*v-y*u,square=r2*speed2-cross*cross;
    if(square<=0) return false;
    double mid=-x*u-y*v,width=std::sqrt(square);
    enter=std::max(enter,(mid-width)/speed2);
    leave=std::min(leave,(mid+width)/speed2);
    return enter<leave;
  }

  Point3 slide(Point3 q,const double *box,const Point3 &n,double h) const {
    // A step along the normal may cross the wall. Slide on
    // active constraints until we reach the plane or run out
    // of free directions. At most three coordinates can bind.
    for (int step=0;step<3;++step) {
      auto t=n;
      for (int k=0;k<3;++k)
        if ((q[k]==box[k] && t[k]<0) || (q[k]==box[k+3] && t[k]>0)) t[k]=0;
      auto delta=offset(q,center,-1);
      if (cylinder && t!=n) {
        // Sliding on a wall at a rim must not undo a neighbouring
        // triangle's contact with the other face of the rim.
        double axial=dot(delta,axis[2]);
        auto m=offset(delta,axis[2],-axial);
        bool cap=std::abs(dot(n,axis[2]))>.5;
        bool pinned=cap ? dot(m,m)>=half[0]*half[0] : std::abs(axial)>=half[2];
        if (!cap) m=offset({},axis[2],axial);
        for (int k=0;k<3;++k) if (t[k]!=n[k]) m[k]=0;
        if (pinned && dot(t,m)<0) t=offset(t,m,-dot(t,m)/dot(m,m));
      }
      double gap=h-dot(delta,n);
      if (gap<=0 || dot(t,n)<=0) break;
      auto trial=offset(q,t,gap/dot(t,n));
      q=clampPoint(trial,box);
      if (q==trial) break;
    }
    return q;
  }

  // At a jam a vertex can belong to two contacts. Keep the plane
  // already reached while leaving the neighbouring shape. When the
  // normals oppose, the admissible motion runs along the first plane.
  void separate(Point3 &p,const Point3 &n,const double *box) const {
    auto delta=offset(p,center,-1);
    for (int k=0;k<3;++k) if (std::abs(delta[k])>=extent[k]) return;
    double best=std::numeric_limits<double>::infinity();
    Point3 result=p;
    auto plane=[&](Point3 m,double h) {
      double gap=h-dot(m,delta);
      if (gap<=0) { best=0; result=p; return; }
      auto t=offset(m,n,-std::min(0.,dot(m,n)));
      if (dot(t,m)<=0) return;
      auto q=offset(p,t,gap/dot(t,m));
      auto d=offset(q,p,-1);
      if (dot(d,d)<best && clampPoint(q,box)==q) {
        best=dot(d,d);
        result=q;
      }
    };
    planes(delta,plane);
    p=result;
  }

  template<class F>
  void planes(const Point3 &m,F plane) const {
    if(!mesh.nodes.empty()) {
      double h;
      auto normal=mesh.support(m,h);
      plane(normal,h);
      return;
    }
    for (int k=cylinder?2:0;k<3;++k) {
      plane(axis[k],half[k]);
      plane(offset({},axis[k],-1),half[k]);
    }
    if (cylinder) {
      auto radial=offset(m,axis[2],-dot(m,axis[2]));
      double r=std::sqrt(dot(radial,radial));
      plane(r ? offset({},radial,1/r):axis[0],half[0]);
    }
  }

  bool place(Point3 &point,const Point3 &n,double h,double depth,
             const double *slabs,int pieces,double &nearest,const std::vector<Hull> &hulls) const {
    auto p=point;
    bool found=false;
    for (int j=0;j<pieces;++j) {
      auto box=slabs+6*j;
      auto q=clampPoint(p,box);
      auto delta=offset(q,p,-1);
      if (dot(delta,delta)>=nearest) continue;
      q=slide(q,box,n,h);
      if (dot(offset(q,center,-1),n)<h-1.e-10) continue;
      for (auto &other:hulls)
        if (&other!=this && other.oriented) other.separate(q,n,box);
      delta=offset(q,p,-1);
      double move=dot(delta,delta);
      if (move<nearest) {
        nearest=move;
        point=q;
        found=true;
        if (move<=depth*depth) break;
      }
    }
    return found;
  }

  template<std::size_t N>
  bool project(std::array<Point3,N> &points,const double *slabs,int pieces,const std::vector<Hull> &hulls) const {
    for (int k=0;k<3;++k) {
      bool below=true,above=true;
      for (auto &p:points) {
        below &= p[k]<=center[k]-extent[k];
        above &= p[k]>=center[k]+extent[k];
      }
      if (below || above) return false;
    }
    std::array<Point3,N> local,result{};
    Point3 sum{};
    for (std::size_t i=0;i<N;++i) {
      local[i]=offset(points[i],center,-1);
      sum=offset(sum,local[i],1);
    }
    if constexpr (N==4) {
      // Either half can already be outside on its own plane at a rim.
      // Only require a common exit when there is a contact to correct.
      auto clear=[&](int middle) {
        // A tangent can clear one triangle even when the quad's
        // bounds overlap the cylinder and the mean radial normal
        // does not separate this half.
        for (int k=0;k<3;++k) {
          double x=points[0][k],y=points[middle][k],z=points[2][k];
          if (std::min({x,y,z})>=center[k]+extent[k] ||
              std::max({x,y,z})<=center[k]-extent[k]) return true;
        }
        auto b=local[middle];
        bool outside=false;
        auto a=local[0],c=local[2];
        if(!mesh.nodes.empty()) return !mesh.overlaps({a,b,c});
        planes(offset({},offset(offset(a,b,1),c,1),1./3),[&](Point3 n,double h) {
          if (dot(a,n)>=h && dot(b,n)>=h && dot(c,n)>=h) outside=true;
        });
        return outside;
      };
      if (clear(1) && clear(3)) return false;
    }
    bool radialContact=false,checkExit=false;
    double best=std::numeric_limits<double>::infinity();
    auto plane=[&](Point3 n,double h) {
      std::array<double,N> d;
      double cost=0;
      for (std::size_t i=0;i<N;++i) {
        d[i]=std::max(0.,h-dot(local[i],n));
        cost+=d[i]*d[i];
      }
      if (cost>=best) return;
      // Do not pick the underside of a crate resting on the floor.
      // Check the candidate against the free slabs before accepting
      // the plane. Another face may be the nearest reachable one.
      auto next=points;
      cost=0;
      for (std::size_t i=0;i<N;++i) {
        if (!d[i]) continue;
        double move=best-cost;
        if (!place(next[i],n,h,d[i],slabs,pieces,move,hulls)) return;
        cost+=move;
      }
      if(checkExit) for(auto &p:next)
        if(mesh.embedded(offset(p,center,-1))) return;
      best=cost;
      radialContact=cylinder && std::abs(dot(n,axis[2]))<.5;
      result=next;
    };
    auto mean=offset({},sum,1./N);
    if constexpr(N==4) {
      auto d=cross(offset(local[2],local[0],-1),offset(local[3],local[1],-1));
      if(dot(wet,wet)>0) plane(wet,wetHeight);
      else if(auto f=mesh.exit(mean,d))
        plane(offset({},f->n,mesh.winding),f->height*mesh.winding+mesh.padding);
      else planes(mean,plane);
    } else planes(mean,plane);
    // A floor may obstruct the closest exit from a closed mesh.
    // Compare the reachable boundary planes in the free slabs.
    if(!mesh.nodes.empty() && !std::isfinite(best)) {
      checkExit=true;
      for(auto &face:mesh.faces) {
        if(!face.closed) continue;
        auto n=offset({},face.n,mesh.winding);
        auto h=mesh.winding*face.height+mesh.padding;
        if(dot(sum,n)>=N*h) continue;
        plane(n,h);
      }
    }
    // A cylinder can span the entire tank. If the radial plane
    // faces the floor, compare the cap exits with a
    // reachable radial tangent. The farthest point of each slab
    // from the cylinder axis lies at one of its corners.
    if (cylinder && best>0 && !radialContact) {
      // A corner may be farther than the cap even though its
      // refined side exit is closer. Compare only after refinement.
      auto cap=result;
      auto capCost=best;
      best=std::numeric_limits<double>::infinity();
      for(int j=0;j<pieces;++j) for(int mask=0;mask<8;++mask) {
        Point3 corner{};
        for(int k=0;k<3;++k) {
          bool high=mask&(1<<k);
          auto bound=slabs[6*j+k+(high ? 3:0)];
          corner[k]=std::isfinite(bound) ? bound-center[k] : (high ? extent[k]:-extent[k]);
        }
        auto radial=offset(corner,axis[2],-dot(corner,axis[2]));
        double r=std::sqrt(dot(radial,radial));
        if(r>=half[0] && r>0) plane(offset({},radial,1/r),half[0]);
      }
      // The slab corners establish feasibility, not the closest
      // tangent. Re-evaluate at the reachable point until the
      // correction stops decreasing. An accessible distant cap
      // competes on travel with the same side exits.
      for(int j=0;radialContact && j<8;++j) {
        Point3 delta{};
        for (auto &p:result) delta=offset(delta,offset(p,center,-1),1);
        auto radial=offset(delta,axis[2],-dot(delta,axis[2]));
        double before=best, r=std::sqrt(dot(radial,radial));
        if(!(r>0)) break;
        plane(offset({},radial,1/r),half[0]);
        if(!(best<before)) break;
      }
      if (capCost<=best) {
        result=cap;
        best=capCost;
      }
    }
    if (!best || !std::isfinite(best)) return false;
    points=result;
    return true;
  }
};

void readCuts(std::vector<Hull> &result,const double *frames,int n,double radius=0) {
  for(int i=0;i<n;++i) {
    auto data=frames+16ll*i;
    result.emplace_back(data,radius,n-i);
    if(data[15]<0) i+=int(-data[15]);
  }
}

// A common exterior half-space certifies a clear chord. For a mesh,
// only faces reaching the stencil can cut the chord. The empty part of
// each half-space is convex: checking its far corner distinguishes the
// outside from a cell entirely inside a solid.
struct Screens {
  struct Plane { Point3 n; double height; };
  std::vector<Plane> planes;
  Point3 low{},high{};

  void build(const Hull &h,Point3 centre,double radius) {
    double scale=1.+radius;
    for(int a=0;a<3;++a) scale+=std::abs(h.center[a])+h.extent[a]+std::abs(centre[a]);
    double eps=1.e-10*scale;
    if(h.mesh.faces.empty()) {
      for(int a=0;a<3;++a) for(double sign:{1.,-1.})
        planes.push_back({offset({},h.axis[a],sign),h.half[h.cylinder && a<2 ? 0:a]+eps});
      return;
    }
    centre=offset(centre,h.center,-1);
    for(int a=0;a<3;++a) {
      low[a]=centre[a]-radius-eps;
      high[a]=centre[a]+radius+eps;
    }
    std::vector<const ContactMesh::Face*> near;
    for(int i=0;i<int(h.mesh.nodes.size());) {
      const auto &node=h.mesh.nodes[i++];
      bool outside=false;
      for(int a=0;a<3;++a) outside|=node.lo[a]>high[a] || node.hi[a]<low[a];
      if(outside) { i=node.next;continue; }
      for(int j=node.start;j<node.end;++j) {
        const auto &f=h.mesh.faces[j];
        // A thin triangle can accept a ray outside its own bounds.
        // Only certify a leaf when our padding contains that tolerance.
        if(!(f.overhang<=.5*eps)) return;
        bool apart=std::abs(dot(centre,f.n)-f.height)>(radius+eps)*(
          std::abs(f.n[0])+std::abs(f.n[1])+std::abs(f.n[2]));
        for(int a=0;a<3;++a) apart|=
          std::min({f.p[0][a],f.p[1][a],f.p[2][a]})>high[a] ||
          std::max({f.p[0][a],f.p[1][a],f.p[2][a]})<low[a];
        if(!apart) near.push_back(&f);
      }
    }
    if(near.empty()) {
      if(!h.mesh.inside(centre)) planes.push_back({{},-1});
      return;
    }
    int trials=0;
    for(auto f:near) for(double sign:{1.,-1.}) {
      auto n=offset({},f->n,sign);
      if(std::any_of(planes.begin(),planes.end(),[&](auto &p){return dot(p.n,n)>.999;})) continue;
      if(++trials>16) return;
      Point3 corner{};
      for(int a=0;a<3;++a) corner[a]=n[a]>0?high[a]:low[a];
      double height=-std::numeric_limits<double>::infinity();
      // A distant corner of a long triangle may stand well above the
      // local sheet. Bound its height on the stencil, too. On its plane
      // the normal component is constant, so only the tangent varies.
      for(auto other:near) {
        double along=dot(n,other->n);
        auto tangent=offset(n,other->n,-along);
        double upper=along*other->height+dot(tangent,centre);
        for(double t:tangent) upper+=(radius+eps)*std::abs(t);
        double tip=std::max({dot(n,other->p[0]),dot(n,other->p[1]),dot(n,other->p[2])});
        height=std::max(height,std::min(tip,upper));
      }
      if(dot(corner,n)>height+eps && !h.mesh.inside(corner))
        planes.push_back({n,height+eps});
    }
  }
  uint32_t outside(const Hull &h,const double *p) const {
    Point3 d{p[0]-h.center[0],p[1]-h.center[1],p[2]-h.center[2]};
    if(!h.mesh.faces.empty()) for(int a=0;a<3;++a)
      if(d[a]<low[a] || d[a]>high[a]) return 0;
    uint32_t mask=0;
    for(size_t i=0;i<planes.size();++i)
      mask|=uint32_t(dot(d,planes[i].n)>planes[i].height)<<i;
    return mask;
  }
};

// Scatter each parcel once per corner. Only gather individual terms at
// possible crossings, in exactly the original reverse scatter order.
// The mask accelerates one wall; the same chord must clear all of them.
struct Donors {
  struct Link { uint32_t outside; int packet; double weight; };
  struct Cache {
    int wall=-1;
    uint32_t common=~uint32_t(0);
    Screens screen;
  };
  struct List {
    Point3 lo{},hi{};
    int count=0,begin=-1;
    std::once_flag ready;
    std::unique_ptr<Cache> cache;

    bool overlaps(const Hull &h,const double *p) const {
      for(int a=0;a<3;++a)
        if(std::max(hi[a],p[a])<=h.center[a]-h.extent[a] ||
           std::min(lo[a],p[a])>=h.center[a]+h.extent[a]) return false;
      return true;
    }
  };
  const std::vector<Hull> &walls;
  const double *points;
  int stride;
  double pitch,reach;
  int total=0,cursor=0;
  std::vector<Link> links;

  Donors(const std::vector<Hull> &walls,const double *points,int stride,double pitch,int span=1)
      : walls(walls),points(points),stride(stride),pitch(pitch),reach(pitch*span) {}
  const double *point(int i) const {return points+size_t(i)*stride;}
  void count(List &list,int i) {
    auto p=point(i);
    for(int a=0;a<3;++a) {
      if(!list.count || p[a]<list.lo[a]) list.lo[a]=p[a];
      if(!list.count || p[a]>list.hi[a]) list.hi[a]=p[a];
    }
    if(total==std::numeric_limits<int>::max()) throw std::length_error("Too many liquid donors");
    ++list.count;
    ++total;
  }

  // Count first, then give each node exactly one contiguous range. Fill
  // backwards to keep the reverse scatter order without storing next links.
  void allocate() { links.resize(total); }
  void insert(List &list,int i,double weight) {
    if(list.begin<0) {
      cursor+=list.count;
      list.begin=cursor;
    }
    links[--list.begin]={0,i,weight};
  }

  // Several stencil corners see the same marker. Remember the exact
  // chord test within this worker's immutable sample range. Screen
  // masks and weights still belong to the individual corner.
  struct Chord {
    const double *sample=nullptr;
    int packet,wall;
    bool blocked;
  };
  using Chords=std::array<Chord,512>;

  template<class F>
  void gather(List &list,const Key &tile,int slot,const double *p,const std::vector<int> &candidates,
              Chords &chords,F add) {
    if(!list.count) return;
    auto first=links.data()+list.begin;
    auto last=first+list.count;
    std::call_once(list.ready,[&] {
      list.cache=std::make_unique<Cache>();
      auto &cache=*list.cache;
      Point3 centre{};
      for(int a=0;a<3;++a) centre[a]=(4.*tile[a]+((slot>>(4-2*a))&3))*pitch;
      // Choose by stencil bounds, independent of which query arrived first.
      for(int k=0;k<int(walls.size());++k) {
        bool overlaps=true;
        for(int a=0;a<3;++a)
          if(std::abs(centre[a]-walls[k].center[a])>reach+walls[k].extent[a]) overlaps=false;
        if(!overlaps) continue;
        if(cache.wall<0) cache.wall=k;
        if(!walls[k].mesh.faces.empty()) {cache.wall=k;break;}
      }
      int b=cache.wall;
      if(b>=0) cache.screen.build(walls[b],centre,reach);
      for(auto item=first;item!=last;++item) {
        item->outside=b<0?0:cache.screen.outside(walls[b],point(item->packet));
        cache.common&=item->outside;
      }
    });
    const auto &cache=*list.cache;
    int b=cache.wall;
    uint32_t mask=b<0?0:cache.screen.outside(walls[b],p);
    if(candidates.empty() || (candidates.size()==1 && b==candidates[0] && (mask&cache.common))) {
      for(auto item=first;item!=last;++item) add(point(item->packet),item->weight);
      return;
    }
    for(auto item=first;item!=last;++item) {
      auto q=point(item->packet);
      if(std::none_of(candidates.begin(),candidates.end(),[&](int k) {
        if(k==b && (mask&item->outside)) return false;
        auto &hit=chords[(item->packet+unsigned(k))%chords.size()];
        if(hit.sample!=p || hit.packet!=item->packet || hit.wall!=k)
          hit={p,item->packet,k,walls[k].blocks(q,p)};
        return hit.blocked;
      })) add(q,item->weight);
    }
  }
};

// The disjoint free slabs are computed once for the entire contour.
// Only vertices inside the solid union need a nearest-slab search.
struct Region {
  const double *domain, *solids, *slabs;
  int count, pieces;

  std::vector<Hull> hulls;

  void load(const double *frames,int n,double radius=0) {
    readCuts(hulls,frames,n,radius);
  }

  Point3 nearest(Point3 p) const {
    double best=std::numeric_limits<double>::infinity();
    Point3 result=p;
    for (int j=0;j<pieces;++j) {
      auto q=clampPoint(p,slabs+6*j);
      auto d=offset(q,p,-1);
      double distance=dot(d,d);
      if (distance<best) { best=distance; result=q; }
      if (!best) break;
    }
    return result;
  }

  Point3 project(Point3 p) const {
    p=clampPoint(p,domain);
    for (int i=0;i<count;++i) {
      auto b=solids+6*i;
      if (p[0]>b[0] && p[0]<b[3] && p[1]>b[1] && p[1]<b[4] && p[2]>b[2] && p[2]<b[5])
        return nearest(p);
    }
    return p;
  }

  // A second receiver can slide a wet point along its wall or
  // displace it. Only the latter releases the original contact.
  bool onWall(const Point3 &p,int wall) const {
    const auto &h=hulls[wall];
    auto x=offset(p,h.center,-1);
    // Reconstructing a slab from centre and half extent can round
    // an exact contact one step to either side of the plane.
    double scale=1;
    for(int k=0;k<3;++k) scale+=std::abs(h.center[k])+h.extent[k];
    double tolerance=32*std::numeric_limits<double>::epsilon()*scale;
    // At a rim the receiver alone no longer identifies the normal
    // for shutter motion. Do not transfer slip to an adjacent face.
    int touching=0;
    bool outside=false;
    h.planes(x,[&](Point3 n,double height) {
      double gap=dot(x,n)-height;
      if(gap>tolerance) outside=true;
      if(std::abs(gap)<=tolerance) ++touching;
    });
    return !outside && touching==1;
  }

  // Index the markers once. Keep only a bounded batch of proposals
  // even when many linked receivers occupy the same space.
  struct Search {
    std::vector<Point3> points,inward;
    std::unordered_map<Key,int,Hash> bins;
    std::vector<int> next;
    const double *markers,*velocity;
    double pitch;

    Search(int n,double h,const double *xyz,const double *v,int rows)
        : points(n),inward(n),next(rows),markers(xyz),velocity(v),pitch(h) {
      for(int i=0;i<rows;++i) {
        Key key;
        for(int k=0;k<3;++k) key[k]=int64_t(std::floor(markers[3ll*i+k]/(2*pitch)));
        auto &head=bins[key];
        next[i]=head;
        head=i+1;
      }
    }
  };

  int candidates(const Search &search,int first,int length,double *result) const {
    const auto &p=search.points;
    double pitch=search.pitch;
    auto slowest=[&](Point3 foot,Point3 normal) {
      double speed=std::numeric_limits<double>::infinity();
      // Reconstructing the foot can round it into the receiver.
      // Start on the outward side so the wall cannot hide its own donors.
      double scale=pitch;
      for(double x:foot) scale+=std::abs(x);
      auto start=offset(foot,normal,32*std::numeric_limits<double>::epsilon()*scale);
      Key low;
      for(int k=0;k<3;++k) low[k]=int64_t(std::floor(foot[k]/(2*pitch)-.5));
      for(int slot=0;slot<8;++slot) {
        auto it=search.bins.find({low[0]+(slot&1),low[1]+((slot>>1)&1),low[2]+(slot>>2)});
        if(it==search.bins.end()) continue;
        for(int j=it->second-1;j>=0;j=search.next[j]-1) {
          auto q=search.markers+3ll*j;
          Point3 d{q[0]-foot[0],q[1]-foot[1],q[2]-foot[2]};
          if(dot(d,normal)<=0 || dot(d,d)>=pitch*pitch) continue;
          auto u=search.velocity+3ll*j;
          double rate=dot(normal,{u[0],u[1],u[2]});
          if(rate>=speed) continue;
          if(std::none_of(hulls.begin(),hulls.end(),[&](const Hull &wall) {
            return wall.blocks(start.data(),q);
          })) speed=rate;
        }
      }
      return speed;
    };
    // A nearer wall can retreat while a second receiver stays wet.
    // Keep all facing proposals in vertex order until motion is known.
    using Row=std::array<double,7>;
    constexpr int grain=1024;
    std::vector<std::vector<Row>> blocks((size_t(length)+grain-1)/grain);
    queries(length,grain,[&](int begin,int end) {
      auto &out=blocks[begin/grain];
      for(int i=first+begin;i<first+end;++i) {
        size_t start=out.size();
        auto g=search.inward[i];
        double square=dot(g,g);
        if(!square) continue;
        const double reach=.22*pitch;
        for(int j=0;j<int(hulls.size());++j) {
          auto &h=hulls[j];
          auto x=offset(p[i],h.center,-1);
          if(std::abs(x[0])>h.extent[0]+reach || std::abs(x[1])>h.extent[1]+reach ||
             std::abs(x[2])>h.extent[2]+reach) continue;
          double gap=-std::numeric_limits<double>::infinity();
          Point3 normal{};
          if(!h.mesh.nodes.empty()) {
            auto hit=h.mesh.nearest(x);
            gap=hit.gap-h.mesh.padding;
            normal=h.mesh.normalAt(hit);
            // Beyond the rim of an open sheet, several points can
            // have the same edge as their foot. Do not fold them in.
            if(!hit.face->closed && std::abs(dot(normal,hit.face->n))<1-1.e-8) continue;
          } else {
            h.planes(x,[&](Point3 n,double height) {
              double d=dot(x,n)-height;
              if(d>gap) { gap=d; normal=n; }
            });
          }
          if(std::abs(gap)>reach) continue;
          double facing=dot(g,normal);
          if(facing<=0 || 2*facing*facing<square) continue;
          auto target=offset(x,normal,-gap);
          bool outside=false;
          if(h.mesh.nodes.empty()) h.planes(target,[&](Point3 n,double height) {
            if(dot(target,n)>height+1.e-10) outside=true;
          });
          if(outside) continue;
          auto foot=offset(p[i],normal,-gap);
          // At a box edge the shutter could select a different normal.
          if(h.mesh.nodes.empty() && !onWall(foot,j)) continue;
          double speed=slowest(foot,normal);
          if(!std::isfinite(speed)) continue; // No visible donor inside the support ball.
          out.push_back({double(i),double(j),foot[0],foot[1],foot[2],speed,std::abs(gap)});
        }
        if(out.size()>start+1) std::sort(out.begin()+start,out.end(),[](auto &a,auto &b) {
          return a[6]!=b[6] ? a[6]<b[6]:a[1]>b[1];
        });
      }
    });
    int count=0;
    for(auto &block:blocks) if(!block.empty()) {
      std::memcpy(result+7ll*count,block.data(),block.size()*sizeof(Row));
      count+=int(block.size());
    }
    return count;
  }

  void seat(std::vector<Point3> &p,const int *quads,int faces,
            const double *proposal,int *contact) const {
    std::vector<int> owner(contact,contact+p.size());
    std::fill_n(contact,p.size(),-1);
    for(int i=0;i<faces;++i) {
      auto q=quads+4ll*i;
      int wall=owner[q[0]];
      if(wall>=0 && owner[q[1]]==wall && owner[q[2]]==wall && owner[q[3]]==wall)
        for(int j=0;j<4;++j) contact[q[j]]=wall;
    }
    for(size_t i=0;i<p.size();++i) if(contact[i]>=0) {
      Point3 target;
      std::copy_n(proposal+3*i,3,target.begin());
      p[i]=project(target);
      if(p[i]!=target && !onWall(p[i],contact[i])) contact[i]=-1;
    }
  }

  // Surface nets emit adjacent faces in lattice order. Index runs
  // of quads by their actual bounds, preserving clipping order even
  // when one body moves a shared corner into another body's block.
  static constexpr int blockSize=64;
  struct Box {
    Point3 lo,hi;
    void include(Point3 p) {
      for(int k=0;k<3;++k) {
        lo[k]=std::min(lo[k],p[k]);
        hi[k]=std::max(hi[k],p[k]);
      }
    }
    bool outside(const Hull &h) const {
      for(int k=0;k<3;++k) if(hi[k]<=h.center[k]-h.extent[k] ||
                                lo[k]>=h.center[k]+h.extent[k]) return true;
      return false;
    }
  };
  std::vector<Box> bounds;
  std::vector<int> first,next;
  void clip(std::vector<Point3> &p,const int *quads,int faces,const std::vector<Point3> &accepted,int *contact) {
    if(hulls.empty() || !faces) return;
    if(bounds.empty()) {
      bounds.resize((faces-1)/blockSize+1);
      first.assign(p.size(),-1);
      next.resize(4ll*faces);
      for(int j=0;j<4*faces;++j) {
        int v=quads[j];
        next[j]=first[v];
        first[v]=j;
      }
    }
    for(int j=0;j<int(bounds.size());++j) {
      int start=4*j*blockSize;
      auto x=p[quads[start]];
      bounds[j]={x,x};
      for(int k=start+1;k<std::min(4*faces,start+4*blockSize);++k)
        bounds[j].include(p[quads[k]]);
    }
    // Keep at most 16K projections live even for a multi-million-face pool.
    constexpr int batch=256;
    struct Projection {
      std::array<Point3,4> face;
      enum { clear, moved, dirty } state;
    };
    std::unique_ptr<Projection[]> buffer;
    std::vector<Projection *> pending(bounds.size());
    std::vector<int> nearby;
    auto expand=[&](int v,const Point3 &old) {
      if(std::memcmp(&p[v],&old,sizeof(old))) for(int j=first[v];j>=0;j=next[j]) {
        bounds[j/(4*blockSize)].include(p[v]);
        if(auto block=pending[j/(4*blockSize)]) block[j/4%blockSize].state=Projection::dirty;
      }
    };
    auto corners=[&](int i) {
      auto q=quads+4ll*i;
      return std::array<Point3,4>{p[q[0]],p[q[1]],p[q[2]],p[q[3]]};
    };
    for(int pass=0;pass<2;++pass) for(const auto &h:hulls) {
      // Project nearby blocks in parallel. Commit in contour order,
      // redoing only projections invalidated by a shared corner.
      int end=0;
      for(int j=0;j<int(bounds.size());++j) {
        if(bounds[j].outside(h)) continue;
        if(j>=end && !h.mesh.nodes.empty()) {
          if(!buffer) buffer.reset(new Projection[std::min(faces,batch*blockSize)]);
          nearby.clear();
          for(end=j;end<int(bounds.size()) && int(nearby.size())<batch;++end) {
            if(bounds[end].outside(h)) continue;
            pending[end]=buffer.get()+nearby.size()*blockSize;
            nearby.push_back(end);
          }
          queries(int(nearby.size()),2,[&](int begin,int stop) {
            for(int k=begin;k<stop;++k) {
              int b=nearby[k];
              for(int i=b*blockSize;i<std::min(faces,(b+1)*blockSize);++i) {
                auto &item=pending[b][i%blockSize];
                item.face=corners(i);
                item.state=h.project(item.face,slabs,pieces,hulls) ? Projection::moved:Projection::clear;
              }
            }
          });
        }
        auto block=pending[j];
        for(int i=j*blockSize;i<std::min(faces,(j+1)*blockSize);++i) {
          auto item=block ? block+i%blockSize:nullptr;
          if(item && item->state==Projection::clear) continue;
          auto q=quads+4ll*i;
          std::array<Point3,4> face;
          if(item && item->state==Projection::moved) face=item->face;
          else {
            face=corners(i);
            h.project(face,slabs,pieces,hulls);
          }
          // A new rim contact must not jump across the mesh while
          // fitting volume. Keep that face at its last clear position.
          if(!accepted.empty() && !h.mesh.nodes.empty()) {
            for(int k=0;k<4;++k) {
              auto d=offset(face[k],p[q[k]],-1),step=offset(p[q[k]],accepted[q[k]],-1);
              if(dot(d,d)>dot(step,step)) {
                for(int l=0;l<4;++l) face[l]=accepted[q[l]];
                break;
              }
            }
          }
          for(int k=0;k<4;++k) {
            auto old=p[q[k]];
            // A different receiver can hide the original contact.
            // Never let the shutter pull it back through that wall.
            int &wall=contact[q[k]];
            if(wall>=0 && &hulls[wall]!=&h && old!=face[k] && !onWall(face[k],wall)) wall=-1;
            p[q[k]]=face[k];
            expand(q[k],old);
          }
        }
        pending[j]=nullptr;
      }
    }
  }
};

// The contour has only quads. Use playback's 0-2 diagonal even for
// nonplanar faces. Accumulate both triangles while their vertices are hot.
double measure(const std::vector<Point3> &p,const int *quads,int count,
               std::vector<Point3> &gradient) {
  std::fill(gradient.begin(),gradient.end(),Point3{});
  double sum=0;
  for (int i=0;i<count;++i) {
    auto q=quads+4ll*i;
    auto &a=p[q[0]], &b=p[q[1]], &c=p[q[2]], &d=p[q[3]];
    for (int k=0;k<3;++k) {
      int u=(k+1)%3,v=(k+2)%3;
      double x=c[u]-a[u],y=c[v]-a[v];
      double left=(b[u]-a[u])*y-(b[v]-a[v])*x;
      double right=x*(d[v]-a[v])-y*(d[u]-a[u]);
      sum+=(a[k]-p.front()[k])*(left+right);
      gradient[q[0]][k]+=(left+right)/6;
      gradient[q[1]][k]+=left/6;
      gradient[q[2]][k]+=(left+right)/6;
      gradient[q[3]][k]+=right/6;
    }
  }
  return sum/6;
}
}

// Assign foam and velocity once per cap without materialising three
// arrays of corners and their cross products for each batch.
API bool physika_liquid_cap_fields(const float *xyz,int n,const int *faces,int count,
                                    const double *caps,int rows,float *speed,float *foam) noexcept {
  try {
    // Preserve the two-lane scalar reduction of the array calculation.
    auto scalar=[](Point3 a,Point3 b) {return (a[0]*b[0]+a[2]*b[2])+a[1]*b[1];};
    queries(rows,2048,[&](int first,int stop) {
      for(int i=first;i<stop;++i) {
        auto p=caps+6ll*i;
        if(!(p[4]>=0 && p[4]<count && p[4]==std::trunc(p[4]))) throw std::invalid_argument("Invalid cap face");
        auto face=faces+3ll*int(p[4]);
        auto point=[&](int k) {
          if(k<0 || k>=n) throw std::invalid_argument("Invalid cap vertex");
          auto q=xyz+3ll*k;
          return Point3{q[0],q[1],q[2]};
        };
        int a=face[0],b=face[1],c=face[2];
        auto origin=point(a),x=offset(point(b),origin,-1),y=offset(point(c),origin,-1);
        auto d=offset({p[0],p[1],p[2]},origin,-1);
        auto normal=cross(x,y);
        double square=scalar(normal,normal);
        // A collapsed triangle has no unique coordinates. Use its first corner.
        if(square>0) for(double &q:normal) q/=square;
        double u=scalar(normal,cross(d,y)),v=scalar(normal,cross(x,d));
        Point3 weights{1-u-v,u,v};
        auto j=size_t(n)+i;
        foam[j]=float(scalar(weights,{foam[a],foam[b],foam[c]}));
        for(int k=0;k<3;++k)
          speed[3*j+k]=float(dot(weights,{speed[3ll*a+k],speed[3ll*b+k],speed[3ll*c+k]}));
      }
    });
    return true;
  } catch(...) { return false; }
}

using physika::liquid::FilmSurface;

API FilmSurface *physika_liquid_film_surface(const float *xyz,int n,const int *faces,int count) noexcept {
  try { return new FilmSurface(xyz,n,faces,count); }
  catch(...) { return nullptr; }
}

API void physika_liquid_release_surface(FilmSurface *surface) noexcept { delete surface; }

API bool physika_liquid_film_project(const FilmSurface *surface,const float *samples,int count,
                                     float radius,float *xyz,float *normals,int *ids) noexcept {
  try {
    surface->project(samples,count,radius,xyz,normals,ids);
    return true;
  } catch(...) { return false; }
}

// Project the centres of unresolved drops onto the same free region.
// The caller has already inset the slabs by each group's common radius.
API bool physika_liquid_project(double *xyz,int n,const double *slabs,int pieces,
                                const double *frames,int bodies,double radius) noexcept {
  try {
    if (n<0 || pieces<1 || bodies<0 || radius<0) return false;
    Region region{nullptr,nullptr,slabs,0,pieces,{},{},{},{}};
    region.load(frames,bodies,radius);
    for (int i=0;i<n;++i) {
      auto a=xyz+3ll*i;
      auto p=region.nearest({a[0],a[1],a[2]});
      for (int pass=0;pass<2;++pass) for (const auto &h:region.hulls) {
        std::array<Point3,1> point{p};
        h.project(point,slabs,pieces,region.hulls);
        p=point[0];
      }
      std::copy_n(p.begin(),3,a);
    }
    return true;
  } catch (...) { return false; }
}

// Hold the marker links and wall index through all contact batches.
struct ContactSearch {
  Region region;
  Region::Search search;
};

API ContactSearch *physika_liquid_contacts(const double *xyz,int n,const int *quads,int count,
                                 const double *domain,const double *solids,int boxes,
                                 const double *slabs,int pieces,const double *frames,int bodies,
                                 double pitch,const double *markers,const double *velocity,int rows) noexcept {
  try {
    if(n<=0 || count<0 || pieces<1 || boxes<0 || bodies<0 || rows<0 || !(pitch>0)) return nullptr;
    for(int64_t i=0;i<4ll*count;++i) if(quads[i]<0 || quads[i]>=n) return nullptr;
    std::unique_ptr<ContactSearch> job(new ContactSearch{
      {domain,solids,slabs,boxes,pieces,{},{},{},{}},{n,pitch,markers,velocity,rows}});
    auto &region=job->region;
    for(int i=0;i<boxes;++i) region.hulls.emplace_back(solids+6*i);
    region.load(frames,bodies);
    auto &search=job->search;
    for(int i=0;i<n;++i) {
      auto a=xyz+3ll*i;
      search.points[i]=region.project({a[0],a[1],a[2]});
    }
    measure(search.points,quads,count,search.inward);
    return job.release();
  } catch(...) { return nullptr; }
}

API int physika_liquid_candidates(const ContactSearch *job,int first,int length,
                                   double *rows,int capacity) noexcept {
  try {
    if(!job || first<0 || length<1 || size_t(first)+length>job->search.points.size() ||
       capacity<0 || size_t(capacity)/length<job->region.hulls.size()) return -1;
    return job->region.candidates(job->search,first,length,rows);
  } catch(...) { return -1; }
}

API void physika_liquid_release_contacts(ContactSearch *job) noexcept { delete job; }

// Fit the signed volume after wall clipping. Restrict movement to a
// quarter sample, halving rejected steps from the last accepted surface.
API bool physika_liquid_fit_region(double *xyz,int n,const int *quads,int count,double target,
                            const double *domain,const double *solids,int boxes,
                            const double *slabs,int pieces,const double *frames,int bodies,
                            int limit,double epsilon,const double *proposal,int *contact,
                            double *volume) noexcept {
  try {
    if (n<=0 || count<0 || count>(std::numeric_limits<int>::max()/4-Region::blockSize) || pieces<1 || boxes<0 || bodies<0 || limit<0) return false;
    for (int64_t i=0;i<4ll*count;++i) if (quads[i]<0 || quads[i]>=n) return false;
    Region region{domain,solids,slabs,boxes,pieces,{},{},{},{}};
    for (int i=0;i<boxes;++i) region.hulls.emplace_back(solids+6*i);
    region.load(frames,bodies);
    std::vector<Point3> p(n),gradient(n),accepted,normal;
    for (int i=0;i<n;++i) {
      auto a=xyz+3ll*i;
      p[i]=region.project({a[0],a[1],a[2]});
    }
    for(int i=0;i<n;++i) if(contact[i]>=int(region.hulls.size())) return false;
    region.seat(p,quads,count,proposal,contact);
    std::vector<int> acceptedContact;
    double previous=0,step=0,acceptedVolume=0;
    for (int it=0;;++it) {
      region.clip(p,quads,count,accepted,contact);
      double v=measure(p,quads,count,gradient);
      *volume=std::abs(v);
      double error=std::copysign(target,v)-v;
      if (std::abs(error)<=.003*target) break;
      if (it && std::abs(error)>=previous) {
        std::copy(acceptedContact.begin(),acceptedContact.end(),contact);
        step*=.5;
        if (it==limit || std::abs(step)<=epsilon) {
          p.swap(accepted);
          *volume=acceptedVolume;
          break;
        }
      } else {
        if (it==limit) break;
        double freeArea=0;
        for (int i=0;i<n;++i) {
          auto &g=gradient[i];
          auto &x=p[i];
          if(contact[i]>=0) {
            g={};
            continue;
          }
          // Keep contact vertices on the receiver while correcting
          // volume. Moving a rim corner can fold its two incident
          // sheets through one another even on a tangential step.
          for(auto &h:region.hulls) if(!h.mesh.nodes.empty() &&
              h.mesh.onSurface(offset(x,h.center,-1),epsilon)) {
            g={};
            break;
          }
          // Drop pinned components. Only a point on a solid face
          // can hit a wall in a one-ULP probe.
          for (int k=0;k<3;++k)
            if ((x[k]<=domain[k] && error*g[k]<0) ||
                (x[k]>=domain[k+3] && error*g[k]>0)) g[k]=0;
          for (int j=0;j<boxes;++j) {
            auto b=solids+6*j;
            if (x[0]<b[0] || x[0]>b[3] || x[1]<b[1] || x[1]>b[4] || x[2]<b[2] || x[2]>b[5])
              continue;
            auto probe=x;
            for (int k=0;k<3;++k)
              probe[k]=std::nextafter(x[k],x[k]+(error<0 ? -g[k]:g[k]));
            probe=region.project(probe);
            for (int k=0;k<3;++k) if (probe[k]==x[k]) g[k]=0;
            break;
          }
          double area=std::sqrt(g[0]*g[0]+g[1]*g[1]+g[2]*g[2]);
          freeArea+=area;
          if (area>0) for (double &a:g) a/=area;
        }
        if (!freeArea) break;
        step=std::clamp(error/freeArea,-.25,.25);
        previous=std::abs(error);
        acceptedVolume=*volume;
        accepted=p;
        acceptedContact.assign(contact,contact+n);
        normal.swap(gradient);
        gradient.resize(n);
      }
      for (int i=0;i<n;++i) {
        auto x=accepted[i];
        for (int k=0;k<3;++k) x[k]+=step*normal[i][k];
        x=region.project(x);
        for(auto &h:region.hulls) if(!h.mesh.nodes.empty()) x=h.clipStep(accepted[i],x);
        p[i]=x;
      }
    }
    for (int i=0;i<n;++i) std::copy_n(p[i].begin(),3,xyz+3ll*i);
    return true;
  } catch (...) { return false; }
}

// At birth the solver emits each fill in lattice order, omitting
// rejected sites. Link successive sites on each straight line once,
// before advection can bring unrelated parts of the surface together.
API bool physika_liquid_rows(const float *xyz, int n, double h, int *next) noexcept {
  try {
    if (!(h>0) || n<0) return false;
    std::fill_n(next,3ll*n,-1);
    for (int a=0;a<3;++a) {
      std::unordered_map<uint64_t,int> last;
      for (int i=0;i<n;++i) {
        auto p=xyz+3ll*i;
        uint32_t u,v;
        std::memcpy(&u,p+(a+1)%3,4);
        std::memcpy(&v,p+(a+2)%3,4);
        auto &slot=last[(uint64_t(u)<<32)|v];
        if (slot) {
          int j=slot-1;
          double pitch=(p[a]-xyz[3ll*j+a])/h;
          if (pitch>.4 && pitch<.55) next[3ll*j+a]=i;
        }
        slot=i+1;
      }
    }
    return true;
  } catch (...) { return false; }
}

// Measure each locally affine material axis in cells. Require
// agreement on both sides of its midpoint, including at inflections.
// A fold, a missing ID or a crest breaks the stencil.
API bool physika_liquid_pool_chords(const int *next, const uint64_t *initial, int count,
                                const uint64_t *ids, const float *xyz, int n,
                                double h, const int *pool, float *chords) noexcept {
  try {
    if (!(h>0) || n<0 || count<=0) return false;
    std::vector<int> row(count,-1);
    int cursor=0;
    for (int i=0;i<n;++i) {
      if (ids[i]>initial[count-1]) continue;
      if (cursor==count || initial[cursor]!=ids[i])
        cursor=int(std::lower_bound(initial,initial+count,ids[i])-initial);
      if (cursor<count && initial[cursor]==ids[i]) row[cursor++]=i;
    }
    std::fill_n(chords,9ll*n,0.f);
    std::vector<unsigned char> previous(count);
    for (int i=0;i<count;++i) {
      for (int a=0;a<3;++a) {
        int j=next[3ll*i+a];
        if (j>=0 && j<count) previous[j]|=1<<a;
      }
    }
    for (int i=0;i<count;++i) if (row[i]>=0) {
      for (int a=0;a<3;++a) {
        int chain[5]={i},k=1;
        for (;k<5;++k) {
          int j=next[3ll*chain[k-1]+a];
          if (j<0 || j>=count || row[j]<0 || pool[row[j]]!=pool[row[i]]) break;
          chain[k]=j;
        }
        if (k!=5) continue;
        auto point=[&](int index) {
          auto p=xyz+3ll*row[chain[index]];
          return Point3{p[0],p[1],p[2]};
        };
        // At a true end of the initial fill use the last complete
        // stencil. Never extend across a later loss of a neighbour.
        int first=(previous[i]&(1<<a)) ? 2:0;
        int last=next[3ll*chain[4]+a]<0 ? 4:2;
        auto span=offset(point(3),point(1),-1);
        double centre=.5*std::sqrt(dot(span,span))/h;
        if (first==last && !(centre>.55 && centre<3.6)) continue;
        Point3 step[4];
        double shortest=std::numeric_limits<double>::infinity(),longest=0;
        for (int j=0;j<4;++j) {
          step[j]=offset(point(j+1),point(j),-1);
          double d=dot(step[j],step[j]);
          shortest=std::min(shortest,d);
          longest=std::max(longest,d);
        }
        // A straight row can still have torn in two. Fade as the
        // longest interval grows from 1.25 to 1.5 times the shortest.
        if (!(shortest>0 && longest<2.25*shortest)) continue;
        double error=0;
        for (int j=1;j<=3;++j) {
          auto u=step[j-1],v=step[j];
          if (dot(u,v)<=0) { error=1; break; }
          auto tangent=offset(u,v,1),bend=offset(u,v,-1);
          bend=offset(bend,tangent,-dot(bend,tangent)/dot(tangent,tangent));
          // On a stretched row measure the change of direction per
          // interval. Keep the absolute tolerance below one cell.
          error=std::max(error,dot(bend,bend)/std::max(h*h,.25*dot(tangent,tangent)));
        }
        // Fade out over turns of roughly .03 to .15 radians.
        double regular=std::min({1.,(1.5-std::sqrt(longest/shortest))/.25,
                                  (.15-std::sqrt(error))/.12});
        if (!(regular>0)) continue;
        for (int j=first;j<=last;++j) {
          auto d=j==2 ? span : offset(step[std::max(j-1,0)],step[std::min(j,3)],1);
          double pitch=j==2 ? centre:.5*std::sqrt(dot(d,d))/h;
          double f=std::min({regular,(pitch-.55)/.35,(3.6-pitch)/.6});
          if (!(f>0)) continue;
          auto out=chords+9ll*row[chain[j]]+3*a;
          for (int b=0;b<3;++b) out[b]=float(d[b]*(.5*f/h));
        }
      }
    }
    return true;
  } catch (...) { return false; }
}

namespace {
// A thin film can contain many compressed layers. Test backing in
// physical space on the pressure lattice, independent of parcel count.
// Use the fullest four-cell cube beside the sample in any direction.
// Trilinear deposit and lookup keep this continuous across cell faces.
struct Backing {
  int size[3],stride[3];
  std::vector<float> grid;
  template<class F> void visit(const double *p,F fn) const {
    double t[3];
    int base=0;
    for (int a=0;a<3;++a) {
      int i=int(p[a]);
      t[a]=p[a]-i;
      base+=i*stride[a];
    }
    for (int k=0;k<8;++k)
      fn(base+(k>>2)*stride[0]+((k>>1)&1)*stride[1]+(k&1),
         (k&4?t[0]:1-t[0])*(k&2?t[1]:1-t[1])*(k&1?t[2]:1-t[2]));
  }
  void build(const int *dims,const double *xyz,const double *amount,int n) {
    int total=1;
    for (int a=2;a>=0;--a) {
      size[a]=dims[a];
      stride[a]=total;
      total*=size[a];
    }
    grid.resize(total);
    for (int i=0;i<n;++i)
      visit(xyz+3ll*i,[&](int j,double w){ grid[j]+=float(w*amount[i]); });
    // Separable box sum, then a maximum over boxes within one cell.
    std::vector<float> line;
    for (int op=0;op<2;++op) for (int a=0;a<3;++a) {
      int length=size[a],s=stride[a];
      line.assign(length+8,0);
      for (int block=0;block<total;block+=length*s) for (int j=block;j<block+s;++j) {
        for (int i=0;i<length;++i) line[4+i]=grid[j+i*s];
        for (int i=0;i<length;++i) {
          auto v=line.data()+i;
          grid[j+i*s]=op ? *std::max_element(v,v+6) : v[4]+v[5]+v[6]+v[7];
        }
      }
    }
  }
  double operator()(const double *p) const {
    double mass=0;
    visit(p,[&](int j,double w){ mass+=w*grid[j]; });
    return std::clamp((mass/64-.6)/.15,0.,1.);
  }
};
}

API bool physika_liquid_backing(const int *dims,const double *xyz,const double *mass,
                                int n,float *out) noexcept {
  try {
    if (n<0) return false;
    int64_t count=1;
    for (int a=0;a<3;++a)
      if (dims[a]<2 || (count*=dims[a])>32000000) return false;
    for (int i=0;i<n;++i) for (int a=0;a<3;++a) {
      double x=xyz[3ll*i+a];
      if (!(x>=0 && x<dims[a]-1)) return false;
    }
    Backing backing;
    backing.build(dims,xyz,mass,n);
    for (int i=0;i<n;++i) out[i]=float(backing(xyz+3ll*i));
    return true;
  } catch (...) { return false; }
}

// Reduce the eight offsets in the same order as the marker lattice.
// A single reusable bin array keeps duplicate destinations in input
// order and rounds only when adding an offset to the float density.
API bool physika_liquid_row_density(float *density, int nx, int ny, int nz,
                                 const double *xyz, const double *amount, int n,
                                 float *chords=nullptr, int samples=0, int smoothing=0) noexcept {
  try {
    if (nx<2 || ny<2 || nz<2 || int64_t(nx)*ny>32000000 ||
        int64_t(nx)*ny*nz>32000000 || n<0) return false;
    int dims[]={nx,ny,nz};
    for (int i=0;i<n;++i) for (int a=0;a<3;++a) {
      auto x=xyz[3ll*i+a];
      if (!(x>=0 && x<dims[a]-1)) return false;
    }
    // Keep a single pair except where material directions compete.
    // In the overlap mix symmetric pairs, so swapping their order
    // cannot rotate the whole reconstruction in a single frame.
    std::vector<std::array<float,3>> shares;
    if (chords) {
      if (samples<1) return false;
      shares.resize(n);
      for (int i=0;i<n;++i) {
        auto p=xyz+3ll*i;
        auto base=chords+9ll*i;
        double length[3],peak=0;
        for (int j=0;j<3;++j) {
          auto d=base+3*j;
          length[j]=std::sqrt(double(d[0])*d[0]+double(d[1])*d[1]+double(d[2])*d[2]);
          peak=std::max(peak,length[j]);
        }
        if (!peak) continue;
        double total=0;
        for (double &value:length) {
          value=std::max(0.,value-.8*peak);
          total+=value;
        }
        for (int j=0;j<3;++j) if (length[j]>0) {
          auto d=base+3*j;
          shares[i][j]=float(length[j]/total);
          // Two midpoint samples of the stretched parcel. The quarter
          // pitch cancels the row frequency, preserving mass and centroid.
          double scale=.25*samples;
          for (int a=0;a<3;++a) if (d[a]!=0) {
            double room=std::min(p[a],dims[a]-1-p[a])-smoothing;
            scale=std::min(scale,std::max(0.,room-.001)/std::abs(d[a]));
          }
          for (int a=0;a<3;++a) {
            d[a]=float(d[a]*scale);
            if (!(p[a]>=std::abs(d[a]) && p[a]+std::abs(d[a])<dims[a]-1)) return false;
          }
        }
      }
    }
    std::vector<double> bins(nx*ny*nz);
    for (int k=0;k<8;++k) {
      int offset=((k>>2)*ny+((k>>1)&1))*nz+(k&1);
      int low=nx*ny*nz,high=-1;
      for (int i=0;i<n;++i) {
        auto add=[&](double x,double y,double z,double mass) {
          int j=(int(x)*ny+int(y))*nz+int(z)+offset;
          double a=x-int(x),b=y-int(y),c=z-int(z);
          bins[j]+=mass*(k&4?a:1-a)*(k&2?b:1-b)*(k&1?c:1-c);
          low=std::min(low,j);
          high=std::max(high,j);
        };
        auto p=xyz+3ll*i;
        if (chords && (shares[i][0] || shares[i][1] || shares[i][2])) {
          for (int j=0;j<3;++j) if (shares[i][j]) {
            auto d=chords+9ll*i+3*j;
            double mass=.5*shares[i][j]*amount[i];
            add(p[0]-d[0],p[1]-d[1],p[2]-d[2],mass);
            add(p[0]+d[0],p[1]+d[1],p[2]+d[2],mass);
          }
        } else add(p[0],p[1],p[2],amount[i]);
      }
      for (int j=low;j<=high;++j) {
        density[j]=float(density[j]+bins[j]);
        bins[j]=0;
      }
    }
    return true;
  } catch (...) { return false; }
}

// Each pass consumes one layer of zero padding. Until the final pass
// the two outer planes on that axis are empty, so a flat sweep across
// rows gives the same filter without allocating shifted grids.
API int physika_liquid_smooth(float *density, int nx, int ny, int nz, int passes) noexcept {
  try {
    if (nx < 2 || ny < 2 || nz < 2 || int64_t(nx)*ny > 32000000 ||
        int64_t(nx)*ny*nz > 32000000)
      return 0;
    int n = nx*ny*nz;
    std::vector<float> scratch(n);
    float *src = density, *dst = scratch.data();
    for (int pass = 0; pass < passes; ++pass) {
      for (int step : {ny*nz, nz, 1}) {
        for (int i = 0; i < step; ++i)
          dst[i] = .5f*src[i] + .25f*src[i+step];
        for (int i = step; i < n-step; ++i)
          dst[i] = .5f*src[i] + .25f*(src[i-step]+src[i+step]);
        for (int i = n-step; i < n; ++i)
          dst[i] = .5f*src[i] + .25f*src[i-step];
        std::swap(src, dst);
      }
    }
    if (src != density)
      std::copy_n(src, n, density);
    return 1;
  } catch (...) {
    return 0;
  }
}

// A sparse rim needs a footprint even when its filtered density is below
// the contour. Estimate the tangent plane from nearby marker offsets.
// The second moment is about the deposited point, never a shifted centre.
namespace {
double inner(Point3 a, Point3 b) {
  return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

struct Footprint {
  Point3 axis{}, normal{};
  double thread=0, sheet=0;
};

Footprint footprint(const Point3 *moment,double mass,double pitch) {
  double support=mass*pitch*pitch/8;
  // A thin jet can have just one neighbour at its tip. The strongest
  // moment row estimates the thread direction. Require a 2:1 separation
  // from the transverse spread before stretching along that axis.
  Point3 axis{};
  for(int a=0;a<3;++a)
    if(inner(moment[a],moment[a])>inner(axis,axis)) axis=moment[a];
  double norm=std::sqrt(inner(axis,axis));
  if(!(norm>0)) return {};
  for(double &x:axis) x/=norm;
  double along=0, total=0;
  for(int a=0;a<3;++a) {
    along+=axis[a]*inner(moment[a],axis);
    total+=moment[a][a];
  }
  double across=std::max(0.,total-along);
  // A supported plane can also be elongated. Give the axial
  // component its share without switching off the tangent plane
  // when the aspect ratio just passes 2:1.
  double thread=std::max(0.,along-4*across)/std::max(along,support);

  // The longest row cross product gives a stable normal for a rank-two
  // moment. A line or an isolated point cannot establish a plane.
  Point3 n{};
  for(int a=0;a<3;++a) {
    auto &u=moment[(a+1)%3], &v=moment[(a+2)%3];
    Point3 w{u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]};
    if(inner(w,w)>inner(n,n)) n=w;
  }
  double length=std::sqrt(inner(n,n));
  if(!(length>0)) return {axis,{},thread,0};
  for(auto &x:n) x/=length;
  double trace=0, normal=0, squares=0, mixed=0;
  for(int a=0;a<3;++a) {
    double r=inner(moment[a],n);
    trace+=moment[a][a];
    normal+=n[a]*r;
    mixed+=r*r;
    squares+=inner(moment[a],moment[a]);
  }
  // Smaller eigenvalue of the restriction to the tangent plane.
  trace-=normal;
  squares+=normal*normal-2*mixed;
  double second=.5*(trace-std::sqrt(std::max(0.,2*squares-trace*trace)));
  // Require two supported directions and 2:1 separation of lengths.
  double sheet=std::clamp((second-4*std::max(0.,normal))/std::max(second,support),0.,1.);
  return {axis,n,thread,(1-thread)*sheet};
}

// Bound the receiver search independently of the number of markers.
// Expand the mesh roots by the contact reach, including collision pad.
// The tree carries mesh indices so a distance tie keeps receiver order.
struct FilmReceivers {
  struct Box { Point3 lo,hi; int wall,next; };
  std::vector<Box> nodes;

  FilmReceivers(Hull **meshes,int count,double reach,const int *origin,Point3 size) {
    if(!count) return;
    std::vector<Box> boxes;
    for(int m=0;m<count;++m) {
      auto &h=*meshes[m];
      auto &root=h.mesh.nodes.front();
      double r=reach+h.mesh.padding;
      Box b{root.lo,root.hi,m,0};
      bool local=true;
      for(int k=0;k<3;++k) {
        b.lo[k]+=h.center[k]-r;
        b.hi[k]+=h.center[k]+r;
        if(b.lo[k]>origin[k]+size[k] || b.hi[k]<origin[k]) local=false;
      }
      if(local) boxes.push_back(b);
    }
    if(boxes.empty()) return;
    nodes.reserve(2*boxes.size()-1);
    build(boxes.data(),int(boxes.size()));
  }

  void build(Box *boxes,int count) {
    Box b=boxes[0];
    int index=int(nodes.size());
    nodes.push_back(b);
    if(count>1) {
      Point3 lo=offset(b.lo,b.hi,1),hi=lo;
      for(int i=1;i<count;++i) for(int k=0;k<3;++k) {
        b.lo[k]=std::min(b.lo[k],boxes[i].lo[k]);
        b.hi[k]=std::max(b.hi[k],boxes[i].hi[k]);
        double key=boxes[i].lo[k]+boxes[i].hi[k];
        lo[k]=std::min(lo[k],key);
        hi[k]=std::max(hi[k],key);
      }
      auto span=offset(hi,lo,-1);
      int axis=int(std::max_element(span.begin(),span.end())-span.begin());
      int mid=count/2;
      std::nth_element(boxes,boxes+mid,boxes+count,[&](auto &a,auto &b) {
        return a.lo[axis]+a.hi[axis]<b.lo[axis]+b.hi[axis];
      });
      b.wall=-1;
      build(boxes,mid);
      build(boxes+mid,count-mid);
    }
    b.next=int(nodes.size());
    nodes[index]=b;
  }

  void candidates(Point3 p,std::vector<int> &ids) const {
    ids.clear();
    for(int i=0;i<int(nodes.size());) {
      auto &b=nodes[i++];
      if(p[0]<b.lo[0] || p[0]>b.hi[0] || p[1]<b.lo[1] || p[1]>b.hi[1] ||
         p[2]<b.lo[2] || p[2]>b.hi[2]) i=b.next;
      else if(b.wall>=0) ids.push_back(b.wall);
    }
  }
};

// Project the closed faces near a block and its entire donor stencil
// onto one local normal. Rays staying outside that band are clear.
struct WallPatch {
  const Hull &h;
  Point3 n{};
  double lo=0,hi=0;
  int axis=-1;

  bool collect(Point3 center,double reach,double thickness) {
    auto p=offset(center,h.center,-1);
    bool found=false;
    h.mesh.anyFaceNear(p,reach,[&](const auto &f) {
      if(!f.closed) return false;
      double width=reach*(std::abs(f.n[0])+std::abs(f.n[1])+std::abs(f.n[2]));
      if(std::abs(dot(p,f.n)-f.height)>width) return false;
      if(!found) {
        n=f.n;
        for(int k=0;k<3;++k) if(!n[(k+1)%3] && !n[(k+2)%3]) {
          axis=k;
          n[k]=1;
        }
        lo=hi=dot(f.p[0],n);
        found=true;
      }
      if(axis>=0 && (f.n[(axis+1)%3] || f.n[(axis+2)%3])) axis=-1;
      // Bound the face plane only over the stencil, even if the
      // triangle itself spans the entire tank.
      double along=dot(f.n,n);
      auto t=offset(n,f.n,-along);
      double depth=f.height*along+dot(p,t);
      double r=reach*(std::abs(t[0])+std::abs(t[1])+std::abs(t[2]));
      lo=std::min(lo,depth-r);
      hi=std::max(hi,depth+r);
      return false;
    });
    if(!found || axis<0) return found;
    // Parallel faces of a closed mesh cannot end within the block.
    // Cache a single grid-aligned slab, rejecting empty gaps.
    double first=reach,last=-reach;
    bool multiple=false;
    h.mesh.crossings(p,n,-reach,reach,[&](const auto &f,double) {
      if(!f.closed) return;
      double t=f.p[0][axis]-p[axis];
      if(t==first || t==last) return;
      if(first<last) multiple=true;
      first=std::min(first,t);
      last=std::max(last,t);
    });
    if(multiple) { axis=-1; return true; }
    lo=first;
    hi=last;
    if(hi<=lo || hi-lo>=thickness || !h.mesh.inside(offset(p,n,.5*(lo+hi)))) return false;
    lo+=p[axis];
    hi+=p[axis];
    return true;
  }

  bool separates(Point3 q,Point3 d,double thickness) const {
    auto a=offset(q,h.center,-1);
    double x=dot(a,n),y=x+dot(d,n);
    if(axis>=0) return (x<lo && y>hi) || (y<lo && x>hi);
    if((x<lo && y<lo) || (x>hi && y>hi)) return false;
    // A tangent edge may precede a real crossing, or two cuts
    // may bracket a coplanar face. Only solid intervals separate.
    std::vector<std::pair<double,double>> cuts;
    h.mesh.crossings(a,d,0,1,[&](const auto &f,double t) {
      if(f.closed) cuts.emplace_back(t,std::abs(dot(d,f.n)));
    });
    std::sort(cuts.begin(),cuts.end());
    for(size_t i=1;i<cuts.size();++i) {
      auto [t,slope]=cuts[i];
      double prev=cuts[i-1].first;
      if(t-prev<=ContactMesh::edgeTolerance || (t-prev)*slope>=thickness) continue;
      auto sample=offset(a,d,.5*(prev+t));
      if(h.mesh.inside(sample) && h.mesh.embedded(sample)) return true;
    }
    return false;
  }
};
}

API bool physika_liquid_rims(float *field,int nx,int ny,int nz,const double *xyz,
                             const double *amount,int n,double pitch,int passes,
                             Hull **meshes,int meshCount,const int *tile) noexcept {
  try {
    if(nx<2 || ny<2 || nz<2 || int64_t(nx)*ny>32000000 ||
       int64_t(nx)*ny*nz>32000000 || n<0 || !(pitch>0)) return false;
    const double reach=3*pitch;
    if(!std::isfinite(reach)) return false;
    const double cell=std::max(1.,reach);
    const int sx=int((nx-1)/cell)+1, sy=int((ny-1)/cell)+1, sz=int((nz-1)/cell)+1;
    std::vector<int> head(sx*sy*sz,-1),next(n);
    auto bin=[&](const double *p) {
      return (int(p[0]/cell)*sy+int(p[1]/cell))*sz+int(p[2]/cell);
    };
    for(int i=0;i<n;++i) if(amount[i]>0) {
      const double *p=xyz+3ll*i;
      if(!(p[0]>=0 && p[0]<nx-1 && p[1]>=0 && p[1]<ny-1 && p[2]>=0 && p[2]<nz-1))
        return false;
      int &index=head[bin(p)];
      next[i]=index;
      index=i;
    }
    auto neighbours=[&](const double *p,double radius,auto visit,const bool *done=nullptr) {
      int lo[3],hi[3],size[]={sx,sy,sz};
      for(int k=0;k<3;++k) {
        lo[k]=int(std::max(0.,(p[k]-radius)/cell));
        hi[k]=std::min(size[k],1+int((p[k]+radius)/cell));
      }
      auto scan=[&](int index) {
        for(int j=head[index];j>=0;j=next[j]) {
          auto q=xyz+3ll*j;
          visit(j,Point3{q[0]-p[0],q[1]-p[1],q[2]-p[2]});
          if(done && *done) return true;
        }
        return false;
      };
      // Visibility needs just one donor. Keep the original bin order
      // for sums, where reordering would affect rounding.
      int home=done ? bin(p):-1;
      if(done && scan(home)) return;
      for(int x=lo[0];x<hi[0];++x) for(int y=lo[1];y<hi[1];++y) for(int z=lo[2];z<hi[2];++z) {
        int index=(x*sy+y)*sz+z;
        if(index!=home && scan(index)) return;
      }
    };

    // A marker in contact sits about half a marker pitch from the
    // receiver, even when its water column is much thinner.
    auto contact=[&](double gap) { return std::clamp(3-4*gap/pitch,0.,1.); };
    auto kernel=[&](Point3 d,double axial) {
      // Unit integral over the tangent disk.
      double w=std::max(0.,1-(dot(d,d)-axial*axial)/(reach*reach));
      return 4*w*w*w/(3.141592653589793*reach*reach);
    };
    struct Layer {
      double amount=0,confidence=0,depth=0;
      Point3 normal{};
      int wall=-1;
    };
    std::unordered_map<int,Layer> layers;
    FilmReceivers receivers(meshes,meshCount,.75*pitch,tile,{double(nx),double(ny),double(nz)});
    std::vector<int> walls;
    auto nearby=[&](const double *p) {
      Point3 point{p[0]+tile[0],p[1]+tile[1],p[2]+tile[2]};
      receivers.candidates(point,walls);
      return point;
    };
    struct Sample { int id; bool stamp,near; };
    std::vector<Sample> sparse;
    // Select against the original density, independent of stamp order.
    const double sphere=4*3.141592653589793/3;
    const double support=sphere*std::pow(passes+1.,3);
    for(int i=0;i<n;++i) if(amount[i]>0) {
      const double *p=xyz+3ll*i;
      int base=(int(p[0])*ny+int(p[1]))*nz+int(p[2]);
      float peak=0;
      for(int x:{0,ny*nz}) for(int y:{0,nz}) for(int z:{0,1})
        peak=std::max(peak,field[base+x+y+z]);
      bool stamp=peak<.28f || amount[i]>support;
      bool near=false;
      // Reject distant markers with a bounded query. Only a planar
      // patch needs the closest face and its signed distance.
      if(meshCount && peak<1 && amount[i]<=support) {
        auto point=nearby(p);
        for(int m:walls) {
          auto &h=*meshes[m];
          if(h.mesh.onSurface(offset(point,h.center,-1),.75*pitch)) {
            near=true;
            break;
          }
        }
      }
      if(stamp || near) sparse.push_back({i,stamp,near});
    }
    double stampRadius=0;
    for(auto [i,stamp,near]:sparse) {
      auto p=xyz+3ll*i;
      Point3 moment[3]{};
      double mass=0;
      neighbours(p,reach,[&](int j,Point3 d) {
        double w=1-inner(d,d)/(reach*reach);
        if(w<=0) return;
        w=w*w*amount[j];
        mass+=w;
        for(int a=0;a<3;++a) for(int k=0;k<3;++k) moment[a][k]+=w*d[a]*d[k];
      });
      auto fit=footprint(moment,mass,pitch);
      // Only a sheet aligned with the receiver can use its tangent
      // plane. A jet, an airborne drop and a breaking crest retain
      // their own footprint. Fade across the angular shoulder.
      if(near && fit.sheet>0) {
        int wall=-1;
        double gap=.75*pitch,backed=0;
        Point3 normal{};
        auto point=nearby(p);
        for(int m:walls) {
          auto &h=*meshes[m];
          auto q=offset(point,h.center,-1);
          auto hit=h.mesh.nearest(q,&fit.normal,.75*pitch+h.mesh.padding);
          if(!hit.face) continue;
          double d=hit.gap-h.mesh.padding;
          if(d<=0 || d>=.75*pitch) continue;
          // A nearer side wall cannot support a horizontal sheet.
          // Rank only receivers that support this marker plane.
          auto n=h.mesh.normalAt(hit);
          double alignment=std::min(std::abs(dot(n,fit.normal)),std::abs(dot(hit.face->n,fit.normal)));
          double score=fit.sheet*std::clamp((alignment-.90)*20.,0.,1.)*contact(d);
          if(score>backed || (score==backed && (d<gap || (d==gap && m<wall)))) {
            wall=m;
            gap=d;
            normal=n;
            backed=score;
          }
        }
        if(backed>0) {
          for(int x=std::max(0,int(std::ceil(p[0]-reach)));x<nx && x<=p[0]+reach;++x)
            for(int y=std::max(0,int(std::ceil(p[1]-reach)));y<ny && y<=p[1]+reach;++y)
              for(int z=std::max(0,int(std::ceil(p[2]-reach)));z<nz && z<=p[2]+reach;++z) {
                Point3 d{x-p[0],y-p[1],z-p[2]};
                double axial=dot(d,normal),depth=gap+axial;
                if(depth<=0 || depth>2*pitch) continue;
                double height=amount[i]*kernel(d,axial);
                if(!(height>0)) continue;
                auto &l=layers[(x*ny+y)*nz+z];
                // At a seam choose the receiver nearest this lattice
                // node, independent of the order of its donors.
                if(l.wall>=0 && l.wall!=wall) {
                  auto distance=[&](int m) {
                    auto &h=*meshes[m];
                    Point3 node{double(x+tile[0]),double(y+tile[1]),double(z+tile[2])};
                    auto hit=h.mesh.nearest(offset(node,h.center,-1));
                    return std::abs(hit.gap-h.mesh.padding);
                  };
                  double a=distance(l.wall),b=distance(wall);
                  if(a<b || (a==b && l.wall<wall)) continue;
                  l={};
                }
                l.wall=wall;
                l.amount+=height;
                l.confidence+=height*backed;
                l.normal=offset(l.normal,normal,height);
                l.depth+=height*depth;
              }
          fit.sheet*=1-backed;
        }
      }
      if(!stamp) continue;
      // A dip between bulk samples has no preferred axis. Keep the
      // footprint for an isolated drop, a jet or a supported sheet.
      // Subtract the centre's own contribution. At one pitch a
      // neighbour with 1/8 of the weighted mass meets the directional
      // support scale above. Fade the lone stamp across that range,
      // starting at full strength when a neighbour just enters reach.
      double lone=std::clamp(1-8*(mass-amount[i])/mass,0.,1.);
      double strength=fit.sheet+fit.thread;
      double evidence=amount[i]>support ? 1 : lone+(1-lone)*strength;
      if(!(evidence>0)) continue;
      // Stretch only within a voxel. Narrow its normal section while
      // retaining half a sample of coverage for subpixel sheet edges.
      double r=std::cbrt(amount[i]/sphere);
      double stretch=1+strength*std::min(1.25,std::max(0.,2*pitch/r-1));
      double a=r*stretch+.5, b=r/std::sqrt(stretch)+.5;
      stampRadius=std::max(stampRadius,a);
      // Interpolate the two quadratic forms, so the footprint
      // follows the weighted evidence even away from its centre.
      double axial=strength>0 ? fit.thread/strength : 0;
      // A tilted film crosses samples that can miss the smooth radial
      // profile entirely. The projected half width of a lattice cube
      // gives the support needed on either side of the local plane.
      const auto &nrm=fit.normal;
      double half=.5*(std::abs(nrm[0])+std::abs(nrm[1])+std::abs(nrm[2]));
      for(int x=std::max(0,int(std::ceil(p[0]-a)));x<nx && x<=p[0]+a;++x)
        for(int y=std::max(0,int(std::ceil(p[1]-a)));y<ny && y<=p[1]+a;++y)
          for(int z=std::max(0,int(std::ceil(p[2]-a)));z<nz && z<=p[2]+a;++z) {
            Point3 d{x-p[0],y-p[1],z-p[2]};
            double r2=inner(d,d), t=inner(d,nrm), l=inner(d,fit.axis);
            double tangent2=std::max(0.,r2-t*t);
            double wide=axial*l*l+(1-axial)*tangent2;
            double distance=std::sqrt(wide/(a*a)+std::max(0.,r2-wide)/(b*b));
            auto &value=field[(x*ny+y)*nz+z];
            if(fit.sheet>0) {
              double tangent=std::sqrt(tangent2);
              double margin=std::max(std::abs(t)-half,tangent-(a-.5));
              value=std::max(value,float(fit.sheet*std::min(1.,1-2*margin)));
            }
            value=std::max(value,float(evidence*(r+.5)*(1-distance)));
          }
    }
    for(auto &[idx,l]:layers) {
      int x=idx/(ny*nz),y=idx/nz%ny,z=idx%nz;
      Point3 p{double(x),double(y),double(z)};
      auto normal=offset({},l.normal,1/l.amount);
      double gap=l.depth/l.amount;
      // The column must include the second layer where it meets the
      // pool. Only the single contact layer shares a footprint when
      // markers bunch up. A trace carries a fraction of a footprint.
      double height=0,wet=0,area=0;
      neighbours(p.data(),std::sqrt(2.)*reach,[&](int j,Point3 d) {
        double axial=dot(d,normal),depth=axial+gap;
        if(depth<=0 || depth>=reach) return;
        double k=kernel(d,axial);
        if(!k) return;
        double volume=k*amount[j];
        height+=volume*std::min(1.,(reach-depth)/pitch);
        wet+=volume*contact(depth);
        area+=contact(depth)*std::min(k*pitch*pitch,8*volume/pitch);
      });
      // Excess projected area means several markers represent the
      // same patch. Average their layer thickness there. At the
      // waterline partial coverage must run down to zero instead.
      height+=wet*(1/std::max(1.,area)-1);
      if(height>=2*pitch) continue;
      // A minimum footprint of one lattice diagonal keeps adjacent
      // samples connected at any tilt. A sixteenth pitch of supported
      // water suffices to turn on the correction at half coverage.
      // Fade back to bulk over the last half pitch of the column.
      double weight=std::min(1.,2*l.confidence/l.amount)*std::min(1.,16*l.amount/pitch);
      weight*=std::clamp(2*(2-height/pitch),0.,1.);
      double top=std::max(std::sqrt(3.),height);
      double cover=std::min(1.,8*wet/pitch);
      double value=std::clamp(.5+(top-gap)/std::sqrt(3.),0.,1.)*cover;
      auto &d=field[idx];
      d=float(d+weight*(value-d));
      if(height>=top || !d) continue;
      x+=tile[0]; y+=tile[1]; z+=tile[2];
      if(x>=tile[3] && y>=tile[4] && z>=tile[5] && x<tile[6] && y<tile[7] && z<tile[8])
        meshes[l.wall]->films.push_back({x,y,z,normal,gap,weight*(1-height/top)});
    }
    // Filtering and rim footprints can reach through both faces of a
    // thin shell. Cutting the solid cannot remove density on the far
    // side. A sample needs at least one unobstructed donor in reach.
    // The smoothing stencil grows by one site per pass. A supported
    // column extends three pitches tangentially and two normally.
    std::vector<Hull *> shells;
    for(int m=0;m<meshCount;++m) {
      auto &faces=meshes[m]->mesh.faces;
      if(std::any_of(faces.begin(),faces.end(),[](auto &f){return f.closed;}))
        shells.push_back(meshes[m]);
    }
    if(!shells.empty()) {
      const double supportRadius=std::max(1.+passes,layers.empty() ? 0.:std::sqrt(13.)*pitch);
      // Like the pressure solver, screen walls thinner than two cells.
      const double thickness=4*pitch;
      const double radius=std::max(supportRadius,stampRadius);

      constexpr int width=8;
      int bx=(nx+width-1)/width,by=(ny+width-1)/width,bz=(nz+width-1)/width;
      const double bound=radius+.5*width;
      FilmReceivers screen(shells.data(),int(shells.size()),bound,tile,{double(nx),double(ny),double(nz)});
      queries(bx*by*bz,8,[&](int first,int end) {
        std::vector<int> ids;
        std::vector<WallPatch> patches;
        for(int block=first;block<end;++block) {
          int i=block/(by*bz)*width,j=block/bz%by*width,k=block%bz*width;
          Point3 center{i+tile[0]+.5*width,j+tile[1]+.5*width,k+tile[2]+.5*width};
          screen.candidates(center,ids);
          patches.clear();
          for(int m:ids) {
            WallPatch patch{*shells[m]};
            if(patch.collect(center,bound,thickness)) patches.push_back(patch);
          }
          if(patches.empty()) continue;
          for(int x=i;x<std::min(i+width,nx);++x)
            for(int y=j;y<std::min(j+width,ny);++y)
              for(int z=k;z<std::min(k+width,nz);++z) {
                auto &value=field[(x*ny+y)*nz+z];
                if(value<=0) continue;
                Point3 p{double(x),double(y),double(z)};
                Point3 q{p[0]+tile[0],p[1]+tile[1],p[2]+tile[2]};
                bool visible=false,blocked=false;
                neighbours(p.data(),radius,[&](int donor,Point3 d) {
                  double delta=std::max({std::abs(d[0]),std::abs(d[1]),std::abs(d[2])});
                  if(delta>=supportRadius && (delta>=stampRadius ||
                      delta>=std::max(2*pitch,std::cbrt(amount[donor]/sphere))+.5)) return;
                  for(auto &patch:patches) if(patch.separates(q,d,thickness)) {
                    blocked=true;
                    return;
                  }
                  visible=true;
                },&visible);
                if(blocked && !visible) value=0;
              }
        }
      });
    }
    return true;
  } catch (...) { return false; }
}

// Grayscale area opening on the density lattice. Lower isolated peaks
// to the saddle where their superlevel component first occupies one
// pressure cell. A long connected sheet retains its ridge. The contour
// fit still uses the complete bulk volume.
API bool physika_liquid_open_regions(float *const *blocks,const int *layout,int n,int minimum) noexcept {
  try {
    if(n<1 || minimum<1) return false;
    // Each positive sample belongs to exactly one tile. Exchange indices
    // in the contour overlap so a one-sample-wide thread can run through
    // arbitrarily many tiles without duplicating its area.
    struct Sample { float value; int tile, offset; };
    std::vector<Sample> order;
    std::vector<std::vector<int>> ids(n);
    auto index=[](const int *t,int x,int y,int z) { return (x*t[1]+y)*t[2]+z; };
    for(int b=0;b<n;++b) {
      const int *t=layout+12*b;
      int count=1;
      for(int d=0;d<3;++d) {
        if(t[d]<1 || t[d]>32000000/count || t[d+6]<0 ||
           t[d+6]>=t[d+9] || t[d+9]>t[d]) return false;
        count*=t[d];
      }
      ids[b].resize(count,-1);
      for(int x=t[6];x<t[9];++x) for(int y=t[7];y<t[10];++y) for(int z=t[8];z<t[11];++z) {
        int i=index(t,x,y,z);
        if(blocks[b][i]>0) order.push_back({blocks[b][i],b,i});
      }
    }
    if(order.size()>size_t(std::numeric_limits<int>::max())) return false;
    // Positive IEEE floats sort as unsigned bits. Stable passes retain
    // the original tile and offset order at ties.
    {
      std::vector<Sample> scratch(order.size());
      std::vector<int> bucket(65536);
      for(int shift:{0,16}) {
        auto key=[&](float v) {
          uint32_t bits;
          std::memcpy(&bits,&v,sizeof(bits));
          return (~bits>>shift)&65535u;
        };
        std::fill(bucket.begin(),bucket.end(),0);
        for(auto &p:order) ++bucket[key(p.value)];
        int begin=0;
        for(int &size:bucket) {
          int end=begin+size;
          size=begin;
          begin=end;
        }
        for(auto &p:order) scratch[bucket[key(p.value)]++]=p;
        order.swap(scratch);
      }
    }
    int count=int(order.size());
    for(int i=0;i<count;++i) ids[order[i].tile][order[i].offset]=i;
    for(int b=0;b<n;++b) for(int a=0;a<n;++a) if(a!=b) {
      const int *src=layout+12*a, *dst=layout+12*b;
      int lo[3],hi[3],delta[3];
      for(int d=0;d<3;++d) {
        delta[d]=dst[d+3]-src[d+3];
        lo[d]=std::max(0,src[d+6]-delta[d]);
        hi[d]=std::min(dst[d],src[d+9]-delta[d]);
      }
      if(lo[0]>=hi[0] || lo[1]>=hi[1] || lo[2]>=hi[2]) continue;
      for(int x=lo[0];x<hi[0];++x) for(int y=lo[1];y<hi[1];++y)
        std::copy_n(ids[a].data()+index(src,x+delta[0],y+delta[1],lo[2]+delta[2]),hi[2]-lo[2],
                    ids[b].data()+index(dst,x,y,lo[2]));
    }
    // A negative root holds its area. Nonnegative entries link unresolved
    // samples to a later sample in descending order.
    std::vector<int> parent(count,-1);
    auto join=[&](int i,int j) {
      if(j<0 || j>=i) return;
      while(parent[j]>=0) j=parent[j];
      if(j==i) return;
      if(parent[j]<=-minimum) parent[i]=-minimum;
      else {
        parent[i]=std::max(-minimum,parent[i]+parent[j]);
        parent[j]=i;
      }
    };
    bool hasBulk=false;
    for(int i=0;i<count;++i) {
      auto [value,b,p]=order[i];
      const int *t=layout+12*b;
      auto &id=ids[b];
      int nz=t[2], nyz=t[1]*nz;
      if(p>=nyz) join(i,id[p-nyz]);
      if(p+nyz<int(id.size())) join(i,id[p+nyz]);
      if(p/nz%t[1]>0) join(i,id[p-nz]);
      if(p/nz%t[1]<t[1]-1) join(i,id[p+nz]);
      if(p%nz>0) join(i,id[p-1]);
      if(p%nz<nz-1) join(i,id[p+1]);
      hasBulk|=parent[i]<=-minimum;
    }
    // A concentrated stamp can hold a cell on fewer samples. Preserve
    // its original field when there is no resolved component anywhere.
    if(!hasBulk) return true;
    for(int i=count-1;i>=0;--i) {
      if(parent[i]>=0) order[i].value=order[parent[i]].value;
      else if(parent[i]>-minimum) order[i].value=0;
    }
    for(int b=0;b<n;++b) for(size_t p=0;p<ids[b].size();++p) {
      int i=ids[b][p];
      blocks[b][p]=i<0 ? 0 : order[i].value;
    }
    return true;
  } catch (...) { return false; }
}

// Cross a resolved density transition on the curve through its eight
// samples. With u=t-1/2 and v=t(t-1), the correction to the secant
// vanishes at both ends. The outer pairs determine its even and odd
// terms at v=2, 6 and 12.
static double crossing(const float *p,int stride,double level,int low,int high) {
  double a=p[0],b=p[stride],d=b-a;
  double t=(level-a)/d;
  double l=low<=-1 ? p[-stride]:0,r=high>=2 ? p[2*stride]:0;
  // A peak between two crossings can be the whole thickness of a
  // sheet. Ease the correction to zero as either shoulder flattens
  // over the last eighth of the central slope, in either direction.
  double shoulder=std::min((a-l)/d,(r-b)/d);
  if(shoulder<=0) return t;
  double w=std::min(1.,8*shoulder);
  // Both mesh cuts and cleared samples terminate a profile. Continue
  // zero through it instead of reading peaks on the far side.
  // A distant obstacle can truncate the kernel tail even for a
  // detached sheet. Fade the outer knots to zero in that tail.
  auto outerSample=[&](double y) {
    double w=std::clamp(8*y/level-1,0.,1.);
    return y*w*w*(3-2*w);
  };
  double lo=low<=-2 && l>0 ? outerSample(p[-2*stride]):0;
  double hi=high>=3 && r>0 ? outerSample(p[3*stride]):0;
  double left=(l-a+d)/2,right=(r-b-d)/2;
  double even=(left+right)/2,odd=(right-left)/3;
  left=(lo-a+2*d)/6;
  right=(hi-b-2*d)/6;
  double e=((left+right)/2-even)/4,o=((right-left)/5-odd)/4;
  left=((low<=-3 && lo>0 ? outerSample(p[-3*stride]):0)-a+3*d)/12;
  right=((high>=4 && hi>0 ? outerSample(p[4*stride]):0)-b-3*d)/12;
  double g=(((left+right)/2-even)/10-e)/6,h=(((right-left)/7-odd)/10-o)/6;
  // On [0,1] the basis derivatives are bounded in order by
  // 1, 1/2, 2, 1, 12 and 6. Keep at least a quarter of the secant
  // slope so a nearby extremum cannot introduce another crossing.
  double bound=std::abs(even)+.5*std::abs(odd)+2*std::abs(e)+std::abs(o)+12*std::abs(g)+6*std::abs(h);
  double scale=bound>.75*std::abs(d) ? .75*std::abs(d)/bound:1.;
  scale*=w*w*(3-2*w);
  for(int i=0;i<3;++i) {
    double u=t-.5,v=t*(t-1);
    double tail=g+u*h;
    double outer=e+u*o+(v-6)*tail;
    double q=even+u*odd+(v-2)*outer;
    double slope=d+scale*(2*u*(q+v*(outer+(v-2)*tail))+v*(odd+(v-2)*(o+(v-6)*h)));
    t=std::clamp(t-((a-level)+t*d+scale*v*q)/slope,0.,1.);
  }
  return t;
}

API char *physika_liquid_contour_regions(const float *const *blocks, const int *layout, int n,
                                 float level, double *volume,const Hull **meshes,int meshCount) noexcept {
  try {
    if (!(level > 0) || n < 1) return nullptr;
    // Lattice keys are global. Retain the fractional crossing even
    // when a long jet puts adjacent samples beyond float precision.
    using Quad = std::array<int, 4>;
    std::vector<Point3> vertices;
    std::vector<int> counts;
    struct Contact { Point3 inward{},rim{}; const Hull *h=nullptr; };
    std::vector<Contact> contact;
    bool compact=false;
    std::vector<Quad> faces;
    // Label closed contours on the six faces of a cell. On a face
    // with four crossings, pair the two around each wet corner. Both
    // neighbors therefore use the same arcs, even at a tile boundary.
    struct Fans {
      uint8_t label[8][3]{}, arc[8][3][3]{};
      int count = 0;
    };
    auto trace = [](int mask,unsigned cut) {
      Fans f;
      auto wet = [mask](int i) { return mask & (1 << i); };
      int parent[24];
      for (int i = 0; i < 24; ++i) parent[i] = i;
      auto root = [&](int i) {
        while (parent[i] != i) i = parent[i];
        return i;
      };
      auto boundary=[&](int i,int a) {
        return !wet(i^(1<<a)) || (cut & (1u<<(3*i+a)));
      };
      // Walk around each square on the wet side until the next
      // boundary. A cut link has two ends, even if both are wet.
      for(int i=0;i<8;++i) if(wet(i)) for(int a=0;a<3;++a) if(boundary(i,a))
        for(int b=0;b<3;++b) if(b!=a) {
          int j=i,u=b,v=a;
          while(!boundary(j,u)) {
            j^=1<<u;
            std::swap(u,v);
          }
          parent[root(3*i+a)]=root(3*j+u);
          // Both ends name their arc by the same wet corner on
          // this face, including when the two ends are distinct.
          int normal=3-a-b;
          f.arc[i][a][normal]=1+(std::min(i,j)&~(1<<normal));
        }
      int ids[24]{};
      for (int i = 0; i < 8; ++i) if (wet(i))
        for (int a = 0; a < 3; ++a) if (boundary(i,a)) {
          int &id = ids[root(3*i+a)];
          if (!id) id = ++f.count;
          f.label[i][a] = uint8_t(id-1);
        }
      // Each arc contributes two ends. Only loops visiting a
      // face more than once can produce duplicate dual edges.
      int ends[6][24]{};
      for(int i=0;i<8;++i) for(int a=0;a<3;++a) for(int n=0;n<3;++n)
        if(f.arc[i][a][n]) ++ends[2*n+((i>>n)&1)][f.label[i][a]];
      for(int i=0;i<8;++i) for(int a=0;a<3;++a) for(int n=0;n<3;++n)
        if(ends[2*n+((i>>n)&1)][f.label[i][a]]<=2) f.arc[i][a][n]=0;
      return f;
    };
    static const auto fans = [trace] {
      std::array<Fans,256> table{};
      for(int mask=1;mask<255;++mask) table[mask]=trace(mask,0);
      return table;
    }();
    std::unordered_map<unsigned,Fans> parted;
    struct Cell { int first = -1; const Fans *fans = nullptr; };
    std::map<std::array<int, 3>, Cell> seams;
    // If both adjacent cells rejoin the two fans, their two distinct
    // contour arcs would still have the same endpoints. Give each arc
    // its own interior vertices, shared by the quads around its wet end.
    std::map<std::array<int, 3>, int> arcs;
    // Adjacent tiles can own opposite ends of a crossing. Index
    // contractions once in component coordinates for all tiles.
    std::unordered_map<Key,const Hull::Film *,Hash> films;
    for(int j=0;j<meshCount;++j)
      for(auto &film:meshes[j]->films)
        films.emplace(Key{film.x,film.y,film.z},&film);
    for (int tile = 0; tile < n; ++tile, layout += 12) {
      auto density = blocks[tile];
      int nx = layout[0], ny = layout[1], nz = layout[2];
      auto origin = layout+3, low = layout+6, high = layout+9;
      if (nx < 2 || ny < 2 || nz < 2 || int64_t(nx)*ny > 32000000 ||
          int64_t(nx)*ny*nz > 32000000) return nullptr;
      for (int d = 0; d < 3; ++d)
        if (low[d] < -1 || high[d] > layout[d]) return nullptr;
      // Only adjacent X slices can share a vertex.
      const int row = nz + 1, slice = (ny + 1)*row;
      const int stride[] = {slice, row, 1};
      const int delta[] = {ny*nz, nz, 1};
      const int extent[] = {nx, ny, nz};
      // Only visit lattice links within each mesh footprint. A link
      // cut between two wet samples contributes a contact on each side.
      std::vector<uint8_t> cuts;
      struct Link { double t[2]={1.,1.}; const Hull *h; };
      std::unordered_map<int,Link> contacts;
      for(int j=0;j<meshCount;++j) {
        auto &h=*meshes[j];
        for(auto &link:h.cuts) {
          int x=link.x-origin[0],y=link.y-origin[1],z=link.z-origin[2],d=link.axis;
          if(x<0 || y<0 || z<0 || x+(d==0)>=nx || y+(d==1)>=ny || z+(d==2)>=nz) continue;
          int idx=(x*ny+y)*nz+z;
          // Even a link with two dry endpoints can separate samples
          // used to locate a nearby transition.
          if(cuts.empty()) cuts.resize(nx*ny*nz);
          cuts[idx]|=1<<d;
          if(density[idx]<level && density[idx+delta[d]]<level) continue;
          auto &edge=contacts[3*idx+d];
          edge.h=&h;
          edge.t[0]=std::min(edge.t[0],link.from);
          edge.t[1]=std::min(edge.t[1],link.to);
        }
      }
      std::vector<Cell> cells(2*slice);
      for (int x = low[0]; x < high[0]; ++x) {
        const int base = ((x+1)%2)*slice;
        std::fill_n(cells.begin()+base, slice, Cell{});
        for (int y = low[1]; y < high[1]; ++y) {
          // Classify a run of edges together so the compiler can vectorize
          // the interior scan. Visit crossings in the original XYZ order.
          int next=0;
          for (int z = low[2]; z < high[2]; ++z) {
            if (x>=0 && x+1<nx && y>=0 && y+1<ny && z>=next && z+8<high[2]) {
              next=z+8;
              const float *p=density+(x*ny+y)*nz+z;
              unsigned crossings=0;
              for (int k=0;k<8;++k) {
                bool a=p[k]>=level;
                crossings|=(a!=(p[k+ny*nz]>=level)) | (a!=(p[k+nz]>=level)) | (a!=(p[k+1]>=level));
              }
              if(!cuts.empty()) for(int k=0;k<8;++k) crossings|=cuts[(x*ny+y)*nz+z+k];
              if (!crossings) {
                z+=7;
                continue;
              }
            }
            const int pos[] = {x,y,z};
            const int idx = (x*ny+y)*nz+z;
            const bool valid = x >= 0 && y >= 0 && z >= 0;
            const float a = valid ? density[idx] : 0;
            for (int axis = 0; axis < 3; ++axis) {
              int u = (axis+1)%3, v = (axis+2)%3;
              if (pos[u] < 0 || pos[v] < 0)
                continue;
              const float b = pos[axis]+1 < extent[axis] ? density[idx+delta[axis]] : 0;
              bool cut=valid && !cuts.empty() && (cuts[idx]&(1<<axis));
              bool both=a>=level && b>=level;
              if((a<level && b<level) || (both && !cut)) continue;
              for(int side=0;side<(both?2:1);++side) {
                bool upper=both ? side : a<level;
                Point3 p{double(x+origin[0]),double(y+origin[1]),double(z+origin[2])};
                // Never interpolate across a receiver. Look at all
                // seven links, including those in the tile overlap.
                double t=both ? double(!upper):(level-a)/(b-a);
                if(!cut && pos[axis]>=3 && pos[axis]+4<extent[axis]) {
                  int first=-3,last=4;
                  if(!cuts.empty()) for(int k=3;k>0;--k) {
                    if(cuts[idx-k*delta[axis]]&(1<<axis)) first=1-k;
                    if(cuts[idx+k*delta[axis]]&(1<<axis)) last=k;
                  }
                  t=crossing(density+idx,delta[axis],level,first,last);
                }
                const Hull *wall=nullptr;
                if(cut) {
                  auto &edge=contacts.at(3*idx+axis);
                  wall=edge.h;
                  auto &pair=edge.t;
                  t=upper?std::max(t,1-pair[1]):std::min(t,pair[0]);
                }
                p[axis]+=t;
                // Contract before averaging the crossings and before
                // the volume search. At the wall the displacement is zero.
                if(!films.empty()) {
                  Key wet{x+origin[0],y+origin[1],z+origin[2]};
                  wet[axis]+=upper;
                  auto it=films.find(wet);
                  if(it!=films.end()) {
                    auto &film=*it->second;
                    double depth=film.gap+(t-upper)*film.normal[axis];
                    if(depth>0) p=offset(p,film.normal,-depth*film.contraction);
                  }
                }
                int c = base + (y+1)*row + z+1;
                const uint8_t *arc[4];
                int rim=0;
                Quad q{c,c-stride[u],c-stride[u]-stride[v],c-stride[v]};
                for (int j = 0; j < 4; ++j) {
                  int &i = q[j];
                  int corner = ((j == 1 || j == 2) << u) | ((j >= 2) << v);
                  // Only cubes on the cut planes can receive crossings
                  // from another tile. Identify those by global lattice cell.
                  std::array<int, 3> key;
                  bool seam = false;
                  for (int d = 0; d < 3; ++d) {
                    int value = pos[d] - ((corner >> d) & 1);
                    key[d] = origin[d] + value;
                    seam |= value < low[d] || value == high[d]-1;
                  }
                  auto &cell = n > 1 && seam ? seams[key] : cells[i < 0 ? i+2*slice : i];
                  if (cell.first < 0) {
                    int mask=0;
                    unsigned barriers=0;
                    for (int k = 0; k < 8; ++k) {
                      int index = 0, d = 0;
                      for (; d < 3; ++d) {
                        int value = pos[d] + ((k >> d) & 1) - ((corner >> d) & 1);
                        if (value < 0 || value >= extent[d]) break;
                        index += value * delta[d];
                      }
                      if(d!=3 || density[index]<level) continue;
                      mask|=1<<k;
                      if(!cuts.empty() && cuts[index]) for(int dir=0;dir<3;++dir) {
                        int bit=1<<dir;
                        if(!(k&bit) && (cuts[index]&bit) && density[index+delta[dir]]>=level)
                          barriers|=(1u<<(3*k+dir))|(1u<<(3*(k|bit)+dir));
                      }
                    }
                    cell.fans=&fans[mask];
                    if(barriers) {
                      auto [it,added]=parted.try_emplace((barriers<<8)|mask);
                      if(added) it->second=trace(mask,barriers);
                      cell.fans=&it->second;
                    }
                    if(vertices.size()+cell.fans->count>INT32_MAX) return nullptr;
                    cell.first = int(vertices.size());
                    for (int k = 0; k < cell.fans->count; ++k) {
                      vertices.push_back({});
                      counts.push_back(0);
                      if(meshCount) contact.push_back({});
                    }
                  }
                  if (upper) corner |= 1 << axis;
                  arc[j] = cell.fans->arc[corner][axis];
                  i = cell.first + cell.fans->label[corner][axis];
                  ++counts[i];
                  if(meshCount) {
                    if(wall) contact[i].h=wall;
                    // If both wet ends rejoin in this cell, their common
                    // vertex lies on the rim. Move across the cell toward
                    // the uncut links.
                    if(both && cell.fans->label[corner][axis]==cell.fans->label[corner^(1<<axis)][axis]) {
                      rim|=1<<j;
                      contact[i].rim[u]+=(corner>>u)&1 ? -1:1;
                      contact[i].rim[v]+=(corner>>v)&1 ? -1:1;
                    } else contact[i].inward[axis]+=upper?1:-1;
                  }
                  for (int k = 0; k < 3; ++k)
                    vertices[i][k] += p[k];
                }
                // Orient toward increasing density; the host reverses for
                // outward liquid normals when it assembles all components.
                if (!upper)
                  std::swap(q[1],q[3]);
                // Opposite quads meet along the rim. A diagonal between
                // two shared corners would belong to four triangles.
                // If all four coincide the link encloses no liquid.
                int split[4]{};
                for(int j=0;j<4;++j) {
                  int normal=j%2 ? v:u;
                  if(arc[(j+1)%4][normal]) split[j]=arc[j][normal];
                }
                bool shared=split[0] || split[1] || split[2] || split[3];
                if(rim==15 && !shared) {
                  compact=true;
                  continue;
                }
                if(!shared && (rim&5)==5) std::rotate(q.begin(),q.begin()+1,q.end());
                size_t first = faces.size();
                faces.push_back(q);
                if(!shared) continue;
                for (int j = 0; j < 4; ++j) if(split[j]) {
                  int edge = !upper ? 3-j : j;
                  int left = q[edge], right = q[(edge+1)%4];
                  std::array<int, 3> key{std::min(left,right),std::max(left,right),split[j]};
                  auto [it, added] = arcs.try_emplace(key, int(vertices.size()));
                  int m = it->second;
                  if (added) {
                    if(vertices.size()>INT32_MAX-2) return nullptr;
                    vertices.resize(vertices.size()+2);
                    counts.resize(counts.size()+2, 1);
                    if(meshCount) contact.resize(counts.size());
                  }
                  for (int d = 0; d < 3; ++d) {
                    vertices[m][d] += .5f*p[d];
                    vertices[m+1][d] += .5f*p[d];
                  }
                  // Split the incident quad across its new hexagon. An
                  // earlier arc may already have split another side.
                  for (size_t f = first; f < faces.size(); ++f) {
                    auto side = faces[f];
                    int e = 0;
                    while (e < 4 && (side[e] != left || side[(e+1)%4] != right)) ++e;
                    if (e == 4) continue;
                    int c = side[(e+2)%4], d = side[(e+3)%4];
                    int nearLeft = m + (left > right), nearRight = m + (left < right);
                    faces[f] = {left,nearLeft,c,d};
                    faces.push_back({nearRight,right,c,nearLeft});
                    break;
                  }
                }
              }
            }
          }
        }
      }
    }
    for (size_t i=0; i<vertices.size(); ++i)
      for (auto &p : vertices[i])
        p /= counts[i];
    for (auto &[key, m] : arcs)
      for (int j = 0; j < 2; ++j)
        for (int d = 0; d < 3; ++d)
          vertices[m+j][d] = .5f*(vertices[m+j][d]+vertices[key[j]][d]);
    // At a rim the same vertex belongs to both wet faces. The mean
    // of its crossing points can be inside the receiver. Exit towards
    // its incident wet samples before fitting either face.
    for(size_t i=0;i<contact.size();++i) if(contact[i].h) {
      auto &h=*contact[i].h;
      auto local=offset(vertices[i],h.center,-1);
      auto d=contact[i].inward,r=contact[i].rim;
      if(dot(r,r)>0) {
        double height;
        auto n=h.mesh.support(local,height);
        d=offset(r,n,-dot(r,n));
      }
      if(auto f=h.mesh.exit(local,d)) {
        // Travel to the triangle, then apply clearance along its normal.
        // Extending a nearly tangent ray to the offset plane is unbounded.
        double t=(f->height-dot(local,f->n))/dot(d,f->n);
        vertices[i]=offset(offset(vertices[i],d,t),f->n,h.mesh.winding*h.mesh.padding);
      }
    }
    if(compact) {
      // Drop vertices used exclusively by coincident faces.
      std::fill(counts.begin(),counts.end(),-1);
      for(auto &q:faces) for(int i:q) counts[i]=0;
      int n=0;
      for(size_t i=0;i<vertices.size();++i) if(counts[i]==0) {
        counts[i]=n;
        vertices[n++]=vertices[i];
      }
      vertices.resize(n);
      for(auto &q:faces) for(int &i:q) i=counts[i];
    }
    // Accumulate the two signed tetrahedra for each quad before
    // releasing the mesh. Playback uses the same 0-2 diagonal.
    double sum = 0;
    for (const auto &q : faces) {
      auto a = vertices[q[0]], b = vertices[q[1]], c = vertices[q[2]];
      // Take both diagonals locally before the cross product. The
      // enclosed volume is invariant to the reference vertex.
      for (int k = 0; k < 3; ++k) {
        b[k] -= vertices[q[3]][k];
        c[k] -= a[k];
        a[k] -= vertices.front()[k];
      }
      sum += a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2]) +
             a[2]*(b[0]*c[1]-b[1]*c[0]);
    }
    *volume = std::abs(sum)/6;
    if(faces.size()>INT32_MAX) return nullptr;
    const uint32_t sizes[] = {uint32_t(vertices.size()), uint32_t(faces.size())};
    size_t xyz = sizeof(Point3)*vertices.size(), quads = sizeof(Quad)*faces.size();
    auto *result = new char[sizeof(sizes)+xyz+quads];
    std::memcpy(result,sizes,sizeof(sizes));
    if (xyz)
      std::memcpy(result+sizeof(sizes),vertices.data(),xyz);
    if (quads)
      std::memcpy(result+sizeof(sizes)+xyz,faces.data(),quads);
    return result; // released by physika_free in the same library
  } catch (...) {
    return nullptr;
  }
}

// Find touching components of unresolved spray in the surface raster.
// A micro marker can join the bulk through a chain of other droplets.
// Return components in breadth-first order, with a negative first index
// encoding a component that touches the resolved surface.
API bool physika_liquid_visible_drops(const double *xyz, const double *radii,
                             const uint8_t *micro, int n, const int *roots,
                             int count, int *order, int *ends, const double *slabs, int boxes,
                             const double *frames, int bodies) noexcept {
  try {
    if (n<=0 || count<=0 || count>n || boxes<0 || bodies<0) return false;
    std::vector<Hull> walls;
    for(int i=0;i<boxes;++i) walls.emplace_back(slabs+6ll*i);
    readCuts(walls,frames,bodies);
    double width=std::max(1.,2.* *std::max_element(radii,radii+n));
    auto cell=[&](int i) {
      Key key;
      for (int d=0; d<3; ++d) key[d]=int64_t(xyz[3*i+d]/width);
      return key;
    };
    // Compact unvisited drops in each cell. Once a drop
    // has joined a component no later neighbour needs to inspect it.
    // Bulk donors are immutable and only needed until the first contact.
    struct Bin {
      int start=0,first=0,end=0;
      double moving=0,fixed=0;
    };
    struct Entry { Point3 p; double r; int id; };
    std::unordered_map<Key,Bin,Hash> bins;
    std::vector<uint8_t> seen(n);
    std::vector<Bin *> owner(n);
    std::vector<Key> occupied;
    for(int j=0;j<count;++j) {
      int i=roots[j];
      if(i<0 || i>=n || !micro[i] || (j && roots[j-1]>=i)) return false;
      auto key=cell(i);
      auto &b=bins[key];
      if(!b.end++) occupied.push_back(key);
      owner[i]=&b;
    }
    // Only bulk touching the one-cell halo of a live drop can join.
    // Mark the halo in coarse tiles to keep isolated drops sparse.
    std::unordered_map<Key,uint64_t,Hash> halo;
    auto tile=[](Key k) {return Key{k[0]>>2,k[1]>>2,k[2]>>2};};
    auto bit=[](Key k) {return uint64_t(1)<<((k[0]&3)*16+(k[1]&3)*4+(k[2]&3));};
    for(auto k:occupied)
      for(int x=-1;x<=1;++x) for(int y=-1;y<=1;++y) for(int z=-1;z<=1;++z) {
        Key q{k[0]+x,k[1]+y,k[2]+z};
        halo[tile(q)]|=bit(q);
      }
    for(int i=0;i<n;++i) if(!micro[i]) {
      auto k=cell(i);
      auto it=halo.find(tile(k));
      if(it==halo.end() || !(it->second&bit(k))) continue;
      auto &b=bins[k];
      ++b.end;
      owner[i]=&b;
    }
    int size=0;
    for(auto &[key,b]:bins) {
      b.start=size;
      size+=b.end;
      b.first=b.end=b.start;
    }
    std::vector<Entry> entries(size);
    auto insert=[&](int i,bool fixed) {
      auto &b=*owner[i];
      int k=b.end++;
      auto p=xyz+3ll*i;
      entries[k]={{p[0],p[1],p[2]},radii[i],i};
      auto &radius=fixed ? b.fixed:b.moving;
      radius=std::max(radius,radii[i]);
      if(fixed) b.first=b.end;
    };
    for(int i=0;i<n;++i) if(!micro[i] && owner[i]) insert(i,true);
    for(int j=0;j<count;++j) insert(roots[j],false);
    int end=0;
    for (int j=0;j<count;j++) {
      int root=roots[j];
      if (seen[root]) continue;
      int start=end;
      bool bulk=false;
      order[end++]=root;
      seen[root]=1;
      for (int cursor=start;cursor<end;cursor++) {
        int i=order[cursor];
        auto center=cell(i);
        double dist[3][3]{};
        // Truncation gives the cell at zero an extra width on the
        // negative side. Use only the nearer of the two boundaries.
        for(int d=0;d<3;++d) {
          double p=xyz[3ll*i+d];
          double left=p-width*(center[d]-(center[d]<=0));
          double right=width*(center[d]+(center[d]>=0))-p;
          double tol=8*std::numeric_limits<double>::epsilon()*(std::abs(p)+width);
          left=std::max(0.,left-tol);
          right=std::max(0.,right-tol);
          dist[d][0]=left*left;
          dist[d][2]=right*right;
        }
        double limit=radii[i]+width*.5;
        for (int x=-1;x<=1;x++) for (int y=-1;y<=1;y++) for (int z=-1;z<=1;z++) {
          double near=dist[0][x+1]+dist[1][y+1]+dist[2][z+1];
          if(near>limit*limit) continue;
          auto h=bins.find({center[0]+x, center[1]+y, center[2]+z});
          if(h==bins.end()) continue;
          auto &bin=h->second;
          auto touches=[&](const Entry &entry) {
            double distance=0;
            for(int a=0;a<3;++a) {
              double d=entry.p[a]-xyz[3ll*i+a];
              distance+=d*d;
            }
            double reach=radii[i]+entry.r;
            return distance<=reach*reach &&
              std::none_of(walls.begin(),walls.end(),[&](const Hull &wall) {
                return wall.blocks(xyz+3ll*i,entry.p.data());
              });
          };
          double range=radii[i]+bin.fixed;
          if(!bulk && near<=range*range) {
            for(int k=bin.start;k<bin.first;++k)
              if(touches(entries[k])) {bulk=true;break;}
          }
          range=radii[i]+bin.moving;
          if(near>range*range) continue;
          int before=end;
          for(int pos=bin.first;pos<bin.end;) {
            auto &entry=entries[pos];
            int k=entry.id;
            if(k!=i) {
              if(!touches(entry)) {++pos;continue;}
              seen[k]=1;
              order[end++]=k;
            }
            entry=entries[--bin.end];
          }
          // Swap removal scrambled the bin. Restore input order within
          // this frontier so that merging still sums in the same order.
          if(end>before+1) std::sort(order+before,order+end);
        }
      }
      ends[start]=bulk ? -end : end;
    }
    return end==count;
  } catch (...) {
    return false;
  }
}

namespace {
  template<class F>
  bool stencil(const double *p,double pitch,F visit) {
    Key base;
    double f[3];
    for(int a=0;a<3;++a) {
      double q=p[a]/pitch;
      if(!(std::abs(q)<0x1p52)) return false;
      base[a]=int64_t(std::floor(q));
      f[a]=q-base[a];
    }
    for(int k=0;k<8;++k) {
      double w=1;
      int slot=0;
      Key tile;
      for(int a=0;a<3;++a) {
        int bit=(k>>a)&1;
        auto x=base[a]+bit;
        tile[a]=x>>2;
        slot=4*slot+int(x&3);
        w*=bit ? f[a] : 1-f[a];
      }
      if(w>0) visit(tile,slot,w);
    }
    return true;
  }

  // Replay the same validated stencils once storage is sized. Adjacent
  // corners usually share a tile. No tile is inserted during this pass.
  template<class Tiles,class F>
  void fillDonors(Donors &donors,int n,Tiles &tiles,F put) {
    if(!donors.total) return;
    donors.allocate();
    Key previous{};
    typename Tiles::mapped_type *last=nullptr;
    for(int i=0;i<n;++i) {
      stencil(donors.point(i),donors.pitch,[&](const Key &key,int slot,double w) {
        if(!last || key!=previous) {
          last=&tiles.at(key);
          previous=key;
        }
        put(*last,slot,i,w);
      });
    }
  }

}

// Trace the finite interval between the two facing layers at each
// marker. Neither a hole nor the continuation past a rim is a cut.
API bool physika_liquid_crossings(const double *data,int rows,const double *xyz,int count,
                                  int axis,double low,double high,bool *covered) noexcept {
  try {
    if(rows<=0 || data[15]>=0 || axis<0 || axis>=3) return false;
    Hull body(data,0,rows);
    for(int i=0;i<count;++i) {
      Point3 x{};
      for(int k=0;k<3;++k) x[k]=xyz[3ll*i+k]-body.center[k];
      double t=dot(x,body.axis[axis]);
      Point3 p{xyz[3ll*i],xyz[3ll*i+1],xyz[3ll*i+2]};
      auto a=offset(p,body.axis[axis],low-t),b=offset(p,body.axis[axis],high-t);
      covered[i]=body.blocks(a.data(),b.data());
    }
    return true;
  } catch(...) { return false; }
}

// Cache exact intersections once, within the receiver footprint.
// A standalone density array has no edge storage. Its two incident
// samples carry the cut instead of the subcell contact coordinates.
API bool physika_liquid_cut_mesh(float *grid,int nx,int ny,int nz,const double *origin,
                                 Hull *mesh,const int *owned) noexcept {
  try {
    if(!mesh) return false;
    auto &body=*mesh;
    int size[]={nx,ny,nz},lo[3],hi[3];
    for(int k=0;k<3;++k) {
      double c=body.center[k]-origin[k],r=body.extent[k]+1;
      lo[k]=int(std::clamp(std::ceil(c-r),0.,double(size[k])));
      hi[k]=int(std::clamp(std::floor(c+r)+1,0.,double(size[k])));
    }
    // Clear both ends before testing a link. A wholly buried link
    // cannot contribute a contact to the contour.
    if(hi[0]<=lo[0] || hi[1]<=lo[1] || hi[2]<=lo[2]) return true;
    int rows=(hi[0]-lo[0])*(hi[1]-lo[1]);
    auto sweep=[&](int begin,int end,auto visit) {
      for(int r=begin;r<end;++r) {
        int i=lo[0]+r/(hi[1]-lo[1]),j=lo[1]+r%(hi[1]-lo[1]);
        for(int k=lo[2];k<hi[2];++k) visit(i,j,k);
      }
    };
    queries(rows,128,[&](int begin,int end) {
      sweep(begin,end,[&](int i,int j,int k) {
        auto &density=grid[(i*ny+j)*nz+k];
        Point3 x{i+origin[0],j+origin[1],k+origin[2]};
        if(density>0) {
          auto local=offset(x,body.center,-1.);
          if(body.mesh.inside(local) || body.mesh.onSurface(local)) density=0;
          // Screen a one-sided sheet's density tail through the
          // receiver, leaving samples past a rim or hole intact.
          double gap=body.wetHeight-dot(local,body.wet);
          if(gap>0) {
            auto y=offset(x,body.wet,gap);
            if(body.blocks(x.data(),y.data())) density=0;
          }
        }
      });
    });
    // Owned links only read the finished field. Merge their intersections
    // in lattice order. A standalone cut clears adjacent samples in place
    // and must visit all edges in sequence.
    int parts=owned ? std::min(64,1+(rows-1)/128):1;
    std::vector<std::vector<Hull::Cut>> cuts(parts);
    queries(parts,1,[&](int begin,int end) {
      for(int part=begin;part<end;++part) {
        int first=int(int64_t(part)*rows/parts),last=int(int64_t(part+1)*rows/parts);
        sweep(first,last,[&](int i,int j,int k) {
          int index=(i*ny+j)*nz+k,pos[]={i,j,k},stride[]={ny*nz,nz,1};
          auto &density=grid[index];
          Point3 x{i+origin[0],j+origin[1],k+origin[2]};
          if(owned && (x[0]<owned[0] || x[1]<owned[1] || x[2]<owned[2] ||
                       x[0]>=owned[3] || x[1]>=owned[4] || x[2]>=owned[5])) return;
          for(int d=0;d<3;++d) {
            if(pos[d]+1>=size[d]) continue;
            auto &other=grid[index+stride[d]];
            if(density<=0 && other<=0) continue;
            auto y=x;
            ++y[d];
            double t,u;
            if(!body.blocks(x.data(),y.data(),&t) || !body.blocks(y.data(),x.data(),&u)) continue;
            if(owned) cuts[part].push_back({int(x[0]),int(x[1]),int(x[2]),d,
                                           std::max(0.,t-body.mesh.padding),std::max(0.,u-body.mesh.padding)});
            else density=other=0;
          }
        });
      }
    });
    for(auto &piece:cuts) body.cuts.insert(body.cuts.end(),piece.begin(),piece.end());
    return true;
  } catch(...) { return false; }
}

API void *physika_liquid_support_mesh(const double *data,int rows) noexcept {
  try {
    if(rows<=0 || data[15]>=0) return nullptr;
    return new Hull(data,0,rows);
  } catch(...) { return nullptr; }
}

API void physika_liquid_release_mesh(void *mesh) noexcept {
  delete static_cast<Hull *>(mesh);
}

API bool physika_liquid_query_mesh(const void *mesh,const void *previous,const double *xyz,int count,double *out) noexcept {
  try {
    if(!mesh) return false;
    const auto &body=*static_cast<const Hull *>(mesh);
    const auto *old=static_cast<const Hull *>(previous);
    Point3 spin{},translation{},arc{};
    if(old) {
      spin=body.turnFrom(*old);
      auto shift=offset(body.boundsOffset,old->boundsOffset,-1);
      translation=offset(offset(body.center,old->center,-1),shift,-1);
      // The origin travels a chord too. The inverse right Jacobian
      // converts it to the tangent at the same pose as spin x arm.
      double angle2=dot(spin,spin);
      if(angle2>0) {
        double half=.5*std::sqrt(angle2);
        auto bend=cross(spin,translation);
        arc=offset(offset({},bend,.5),cross(spin,bend),(1-half/std::tan(half))/angle2);
      }
    }
    queries(count,1024,[&](int first,int stop) {
      for(int i=first;i<stop;++i) {
        Point3 x{};
        for(int k=0;k<3;++k) x[k]=xyz[3ll*i+k]-body.center[k];
        auto hit=body.mesh.nearest(x);
        auto normal=body.mesh.normalAt(hit);
        std::copy_n(normal.begin(),3,out+5ll*i);
        out[5ll*i+3]=hit.gap-body.mesh.padding;
        if(old) {
          // Follow the contact in object space. A thin blade can move
          // farther than its thickness between two samples.
          auto arm=offset(offset(x,hit.delta,-1),body.boundsOffset,1);
          auto &travel=out[5ll*i+4];
          travel=dot(normal,translation);
          if(dot(spin,spin)>0) {
            // A symmetry of the receiver can relabel a stationary face.
            // Compare contacts with the translation removed.
            auto contact=offset(arm,old->boundsOffset,-1);
            constexpr double tol=64*std::numeric_limits<double>::epsilon();
            double reach=tol*std::sqrt(dot(contact,contact)+dot(arm,arm));
            auto stationary=[&](const ContactMesh::Face &f) {
              auto turn=cross(hit.face->n,f.n);
              if(dot(turn,turn)>tol*tol) return false;
              auto d=offset(contact,f.closest(offset(contact,hit.delta,1)),-1);
              return dot(d,d)<=reach*reach;
            };
            if(old->mesh.anyFaceNear(contact,reach,stationary)) continue;
            travel+=dot(normal,offset(cross(spin,arm),arc,1));
          }
          auto prior=offset(body.transport(arm,*old),old->boundsOffset,-1);
          auto deformation=old->mesh.nearest(prior).delta;
          travel+=dot(body.transport(normal,*old),deformation);
        }
      }
    });
    return true;
  } catch(...) { return false; }
}

// Keep the centre of a stretching film fixed by clipping both
// ends to the nearer contact. A cut crossing the centre pins it.
API bool physika_liquid_clip_film(const double *centres,double *shifts,int count,
                                   const double *cuts,int walls) noexcept {
  try {
    std::vector<Hull> hulls;
    readCuts(hulls,cuts,walls);
    queries(count,2048,[&](int first,int stop) {
      for(const auto &body:hulls) {
        for(int i=first;i<stop;++i) {
          Point3 origin,step;
          for(int a=0;a<3;++a) {
            origin[a]=centres[3*i+a]-body.center[a];
            step[a]=shifts[3*i+a];
          }
          double enter=-1,leave=1;
          if(body.interval(origin,step,enter,leave)) {
            double scale=std::max(0.,std::max(enter,-leave));
            // Leave one single-precision ULP before the contact.
            scale=std::nextafter(float(scale),0.f);
            for(int k=0;k<3;++k) shifts[3*i+k]*=scale;
          }
        }
      }
    });
    return true;
  } catch(...) { return false; }
}

// The same pair of trilinear hats transfers mass and momentum. Cache
// their sums except at nodes within one hat of a wall. There we need
// the actual donor to test visibility to the sampled surface vertex.
API bool physika_liquid_velocity(const double *water,int n,const double *xyz,int count,
                                 double pitch,const double *frames,int bodies,float *out) noexcept {
  try {
    if(!(pitch>0) || n<0 || count<0 || bodies<0) return false;
    struct Node {
      std::array<double,4> sum{};
      Donors::List list;
    };
    struct Tile {
      std::array<Node,64> nodes;
      std::vector<int> candidates;
    };
    std::vector<Hull> walls;
    readCuts(walls,frames,bodies);
    Donors donors(walls,water,7,pitch);
    std::unordered_map<Key,Tile,Hash> tiles;
    auto accumulate=[](auto &sum,const double *row,double w) {
      for(int a=0;a<3;++a) sum[a]+=w*row[4+a];
      sum[3]+=w;
    };
    for(int i=0;i<n;++i) {
      auto row=water+7ll*i;
      if(!stencil(row,pitch,[&](const Key &key,int slot,double w) {
        auto [it,added]=tiles.try_emplace(key);
        auto &tile=it->second;
        if(added) for(int j=0;j<int(walls.size());++j) {
          // Four nodes per tile. Both ends of every possible ray
          // lie between the first node minus h and the last plus h.
          const auto &wall=walls[j];
          bool overlaps=true;
          for(int a=0;a<3;++a) {
            double center=(4.*key[a]+1.5)*pitch;
            if(std::abs(center-wall.center[a])>2.5*pitch+wall.extent[a]) overlaps=false;
          }
          if(overlaps) tile.candidates.push_back(j);
        }
        auto &node=tile.nodes[slot];
        if(tile.candidates.empty()) accumulate(node.sum,row,w*row[3]);
        else donors.count(node.list,i);
      })) return false;
    }
    fillDonors(donors,n,tiles,[&](Tile &tile,int slot,int i,double w) {
      if(!tile.candidates.empty()) donors.insert(tile.nodes[slot].list,i,w*water[7ll*i+3]);
    });
    queries(count,512,[&](int first,int stop) {
      Donors::Chords chords;
      std::vector<int> candidates;
      for(int i=first;i<stop;++i) {
        std::array<double,4> sum{};
        auto point=xyz+3ll*i;
        if(!stencil(point,pitch,[&](const Key &key,int slot,double w) {
          auto it=tiles.find(key);
          if(it==tiles.end()) return;
          auto &tile=it->second;
          auto &node=tile.nodes[slot];
          if(tile.candidates.empty()) {
            for(int k=0;k<4;++k) sum[k]+=w*node.sum[k];
            return;
          }
          candidates.clear();
          for(int k:tile.candidates)
            if(node.list.overlaps(walls[k],point)) candidates.push_back(k);
          donors.gather(node.list,key,slot,point,candidates,chords,[&](const double *row,double weight) {
            accumulate(sum,row,w*weight);
          });
        })) throw std::invalid_argument("Invalid liquid sample");
        for(int a=0;a<3;++a) out[3ll*i+a]=sum[3]>0 ? float(sum[a]/sum[3]):0.f;
      }
    });
    return true;
  } catch (...) { return false; }
}

// Partition occupied spatial bins before any dense raster is allocated.
// The hash table only locates neighbours. Input order determines labels.
API bool physika_liquid_components(const double *xyz,int n,double pitch,const double *radii,int *labels) noexcept {
  try {
    if(n<1 || !(pitch>0)) return false;
    std::unordered_map<Key,int,Hash> bins;
    auto root=[&](int i) {
      while(labels[i]!=i) {
        labels[i]=labels[labels[i]];
        i=labels[i];
      }
      return i;
    };
    for(int i=0;i<n;++i) {
      // Neighbour queries cover one half-cell from each marker.
      // Extend only the footprint of a parcel larger than this.
      double extra=std::max(0.,radii[i]-.5);
      if(!(extra<160)) return false; // Even its diameter exceeds the 32M raster.
      Key lo{},hi{};
      for(int a=0;a<3;++a) {
        double q=xyz[3*i+a]/pitch;
        if(!(std::abs(q)<0x1p52)) return false;
        lo[a]=int64_t(std::floor(q-extra));
        hi[a]=int64_t(std::floor(q+extra));
      }
      labels[i]=i;
      int r=i;
      auto join=[&](int j) {
        int b=root(j);
        labels[std::max(r,b)]=std::min(r,b);
        r=std::min(r,b);
      };
      for(auto x=lo[0];x<=hi[0];++x) for(auto y=lo[1];y<=hi[1];++y)
        for(auto z=lo[2];z<=hi[2];++z) {
          auto [it,first]=bins.emplace(Key{x,y,z},i);
          if(!first) { join(it->second); continue; }
          for(int dx=-1;dx<=1;++dx) for(int dy=-1;dy<=1;++dy) for(int dz=-1;dz<=1;++dz) {
            auto other=bins.find({x+dx,y+dy,z+dz});
            if(other!=bins.end()) join(other->second);
          }
        }
    }
    for(int i=0;i<n;++i) labels[i]=root(i);
    return true;
  } catch (...) { return false; }
}

// Retain packet identity until visibility is known. One scatter for
// the seven taps of film_depth. A tap is at most three pitches from
// its vertex and the two trilinear hats reach two pitches per axis.
template<int lanes> static bool filmCuts(const double *air,int n,const double *xyz,const double *normals,
                             int count,double pitch,const double *boxes,int walls,float *depth) noexcept {
  try {
    if(!(pitch>0)) return false;
    struct Node {
      double sum[lanes]={};
      Donors::List list;
    };
    using Tile=std::array<Node,64>;
    std::unordered_map<Key,Tile,Hash> nodes;
    // Stencil corners often share a tile. Rehashing does not invalidate
    // references to elements. Discard the cache before the read pass.
    Key previous{};
    Tile *last=nullptr;
    std::vector<Hull> hulls;
    readCuts(hulls,boxes,walls);
    Donors donors(hulls,air,3+lanes,pitch,normals?4:1);
    // All moments of the same parcel share a stencil and visibility
    // query. Keep the scalar scatter and gather order in each lane.
    auto add=[&](double *sum,const double *p,double w,double scale) {
      for(int k=0;k<lanes;++k) sum[k]+=scale*(-w*p[3+k]/(pitch*pitch));
    };
    for(int i=0;i<n;++i) {
      const auto *p=air+(3ll+lanes)*i;
      if(!stencil(p,pitch,[&](const Key &tile,int slot,double w) {
        if(!last || tile!=previous) {
          previous=tile;
          last=&nodes[tile];
        }
        auto &node=(*last)[slot];
        add(node.sum,p,w,1.);
        if(walls) donors.count(node.list,i);
      })) return false;
    }
    fillDonors(donors,n,nodes,[&](Tile &tile,int slot,int i,double w) {
      donors.insert(tile[slot].list,i,w);
    });
    // The hull of the sample and all donors bounds every chord.
    // Usually it clears all walls, even in the stencil touching the
    // bed. Visit individual droplets only at a possible crossing.
    queries(count,256,[&](int first,int stop) {
      Key previous{};
      Tile *last=nullptr;
      Donors::Chords chords;
      std::vector<int> candidates;
      constexpr int weights[]={1,2,3,3,3,2,1};
      for(int i=first;i<stop;++i) {
        const auto *p=xyz+3*i;
        double value[lanes]={};
        int extent=normals?3:0;
        for(int j=-extent;j<=extent;++j) {
          double tap[3];
          for(int a=0;a<3;++a) tap[a]=normals?p[a]+(j*pitch)*normals[3*i+a]:p[a];
          if(!stencil(tap,pitch,[&](const Key &tile,int slot,double w) {
            if(!last || tile!=previous) {
              auto it=nodes.find(tile);
              if(it==nodes.end()) return;
              previous=tile;
              last=&it->second;
            }
            auto &node=(*last)[slot];
            double factor=(normals?weights[j+3]:1)*w;
            candidates.clear();
            if(node.list.count) for(int b=0;b<int(hulls.size());++b)
              if(node.list.overlaps(hulls[b],p)) candidates.push_back(b);
            if(candidates.empty()) {
              for(int k=0;k<lanes;++k) value[k]+=factor*node.sum[k];
              return;
            }
            donors.gather(node.list,tile,slot,p,candidates,chords,[&](const double *donor,double weight) {
              add(value,donor,weight,factor);
            });
          })) throw std::invalid_argument("Invalid liquid sample");
        }
        for(int k=0;k<lanes;++k) depth[size_t(i)*lanes+k]=float(normals?value[k]*(3./15):value[k]);
      }
    });
    return true;
  } catch (...) {
    return false;
  }
}

// Distribute an exposed packet only over the free quadrature points
// reachable by cap projection. Two grid hats can share a node nearly
// two cells apart. Evaluate the one-cell hat directly on each chord.
API bool physika_liquid_aperture(const double *disks,int count,const double *patches,int n,
                                  double h,const double *boxes,int walls,double *keep) noexcept {
  try {
    if(!(h>0)) return false;
    std::vector<Hull> hulls;
    readCuts(hulls,boxes,walls);
    auto cell=[&](const double *point,Key &key) {
      for(int a=0;a<3;++a) {
        double q=point[a]/h;
        if(!(std::abs(q)<0x1p52)) return false;
        key[a]=int64_t(std::floor(q));
      }
      return true;
    };
    std::unordered_map<Key,int,Hash> head;
    std::vector<int> next(n);
    for(int j=0;j<n;++j) {
      Key key;
      if(!cell(patches+4ll*j,key)) return false;
      auto &first=head[key];
      next[j]=first;
      first=j+1;
    }
    // Revisit neighbours in the same order to avoid retaining a
    // potentially quadratic packet-to-patch link table.
    std::vector<double> demand(n);
    std::vector<std::pair<int,double>> links;
    // The packet and every patch it can reach lie in a three-cell
    // cube. Reuse the same separating planes for both passes.
    struct Candidate { int wall; const Screens *screen; uint32_t mask; };
    std::vector<Candidate> near;
    std::vector<std::unordered_map<Key,Screens,Hash>> screens(hulls.size());
    size_t cached=0;
    for(int pass=0;pass<2;++pass) for(int i=0;i<count;++i) {
      const double *p=disks+4ll*i;
      Key key;
      if(!cell(p,key)) return false;
      near.clear();
      // Bound retained planes even if many receivers overlap the
      // entire surface. No pointers survive a packet boundary.
      if(cached>=16384) {
        screens.clear();
        screens.resize(hulls.size());
        cached=0;
      }
      for(int b=0;b<int(hulls.size());++b) {
        bool overlaps=true;
        for(int a=0;a<3;++a)
          if(std::abs(p[a]-hulls[b].center[a])>h+hulls[b].extent[a]) overlaps=false;
        if(!overlaps) continue;
        if(hulls[b].mesh.faces.empty()) {
          near.push_back({b,nullptr,0});
          continue;
        }
        auto [it,added]=screens[b].try_emplace(key);
        auto &screen=it->second;
        if(added) {
          ++cached;
          Point3 centre{};
          for(int a=0;a<3;++a) centre[a]=(key[a]+.5)*h;
          screen.build(hulls[b],centre,1.5*h);
        }
        near.push_back({b,&screen,screen.outside(hulls[b],p)});
      }
      links.clear();
      double aperture=0,paid=0;
      for(int x=-1;x<=1;++x) for(int y=-1;y<=1;++y) for(int z=-1;z<=1;++z) {
        auto it=head.find({key[0]+x,key[1]+y,key[2]+z});
        if(it==head.end()) continue;
        for(int id=it->second;id;id=next[id-1]) {
          const int j=id-1;
          const double *q=patches+4ll*j;
          double u=p[0]-q[0],v=p[1]-q[1],w=p[2]-q[2],r2=u*u+v*v+w*w;
          if(r2>=h*h || std::any_of(near.begin(),near.end(),[&](Candidate c) {
            const auto &body=hulls[c.wall];
            return !(c.mask && (c.mask&c.screen->outside(body,q))) && body.blocks(p,q);
          })) continue;
          double weight=1-std::sqrt(r2)/h;
          aperture+=weight*q[3];
          if(!pass) links.emplace_back(j,weight);
          else paid+=weight*q[3]/std::max(1.,demand[j]/(std::acos(-1.)/std::sqrt(12.)));
        }
      }
      if(!pass && aperture>0)
        for(auto [j,weight]:links) demand[j]+=(-p[3])*weight/aperture;
      if(pass) keep[i]=aperture>0 ? std::min(1.,paid/aperture):0.;
    }
    return true;
  } catch (...) { return false; }
}

API bool physika_liquid_film_cuts(const double *air,int n,const double *xyz,const double *normals,
                             int count,double pitch,const double *boxes,int walls,float *depth) noexcept {
  return filmCuts<1>(air,n,xyz,normals,count,pitch,boxes,walls,depth);
}

API bool physika_liquid_film_moments(const double *air,int n,const double *xyz,int lanes,
                                    double pitch,const double *boxes,int walls,float *depth) noexcept {
  if(lanes==7) return filmCuts<7>(air,n,xyz,nullptr,n,pitch,boxes,walls,depth);
  if(lanes==6) return filmCuts<6>(air,n,xyz,nullptr,n,pitch,boxes,walls,depth);
  return false;
}

// Independent NumPy-compatible PCG64 streams keep cap positions stable
// when parcels expire. SeedSequence's four 32-bit words use the integer
// seed's low and high halves. Constants and ordering follow NumPy 2.2,
// random/bit_generator.pyx and random/src/pcg64, PCG XSL RR 128/64.
// Scalar implementation for identical streams without a Python generator
// and temporary arrays per parcel, including on hosts without uint128.
namespace {
struct CapStream {
  uint64_t hi,lo,stepHi,stepLo;

  void add(uint64_t h,uint64_t l) {
    lo+=l;
    hi+=h+(lo<l);
  }
  void advance() {
    constexpr uint64_t a=2549297995355413924ull, b=4865540595714422341ull;
    uint64_t x=lo>>32, y=uint32_t(lo), u=b>>32, v=uint32_t(b);
    uint64_t m=x*v+((y*v)>>32), n=y*u+uint32_t(m);
    hi=hi*b+lo*a+x*u+(m>>32)+(n>>32);
    lo*=b;
    add(stepHi,stepLo);
  }
  void seed(uint64_t key) {
    uint32_t salt=0x43b0d7e5u;
    auto fold=[](uint32_t x) {return x^(x>>16);};
    auto mix=[&](uint32_t x) {
      x^=salt;
      salt*=0x931e8875u;
      return fold(x*salt);
    };
    uint32_t words[]={mix(uint32_t(key)),mix(uint32_t(key>>32)),mix(0),mix(0)};
    for(int i=0;i<4;++i) for(int j=0;j<4;++j) if(i!=j)
      words[j]=fold(0xca01f9ddu*words[j]-0x4973f715u*mix(words[i]));
    salt=0x8b51f9ddu;
    uint64_t state[4]={};
    for(int i=0;i<8;++i) {
      uint32_t x=words[i%4]^salt;
      salt*=0x58f38dedu;
      state[i/2]|=uint64_t(fold(x*salt))<<(32*(i%2));
    }
    hi=stepHi=(state[2]<<1)|(state[3]>>63);
    lo=stepLo=(state[3]<<1)|1;
    add(state[0],state[1]);
    advance();
  }
  double uniform() {
    advance();
    auto x=lo^hi;
    int r=int(hi>>58);
    return double(((x>>r)|(x<<((64-r)&63)))>>11)*0x1p-53;
  }
};
}

// One bounded buffer for the whole batch. Carry a partly spent packet
// and its stream over a boundary without replaying earlier samples.
API int physika_liquid_film_draw(const uint64_t *keys,double *units,int count,
                                 const double *cdf,int bins,uint64_t *cursor,
                                 double *rows,int capacity) noexcept {
  if(count<0 || capacity<=0 || bins<=0 || cursor[0]>uint64_t(count)) return -1;
  CapStream stream{cursor[1],cursor[2],cursor[3],cursor[4]};
  int i=int(cursor[0]), n=0;
  while(i<count && n<capacity) {
    auto &left=units[i];
    if(!std::isfinite(left)) return -1;
    if(!stream.stepLo) stream.seed(keys[i]);
    while(left>0 && n<capacity) {
      auto k=std::lower_bound(cdf,cdf+bins,stream.uniform())-cdf;
      double diameter=2.*k+1.;
      double spend=std::min(left,diameter*diameter);
      auto *out=rows+5ll*n++;
      out[0]=i;
      for(int j=1;j<=3;++j) out[j]=stream.uniform();
      out[4]=spend;
      if(left-spend==left) return -1;
      left-=spend;
    }
    if(left<=0) { ++i; stream.stepLo=0; }
  }
  cursor[0]=i;
  cursor[1]=stream.hi;
  cursor[2]=stream.lo;
  cursor[3]=stream.stepHi;
  cursor[4]=stream.stepLo;
  return n;
}
