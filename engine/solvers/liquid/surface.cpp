// SPDX-License-Identifier: MIT OR Apache-2.0
// Surface nets on the shared marker density lattice. Each crossing contributes
// its interpolated position to all four incident cells and joins them by a quad.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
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
using Point3=std::array<double,3>;

Point3 clampPoint(Point3 p,const double *box) {
  for (int k=0;k<3;++k) p[k]=std::clamp(p[k],box[k],box[k+3]);
  return p;
}

// The disjoint free slabs are computed once for the entire contour.
// Only vertices inside the solid union need a nearest-slab search.
struct Region {
  const double *domain, *solids, *slabs;
  int count, pieces;

  Point3 project(Point3 p) const {
    p=clampPoint(p,domain);
    for (int i=0;i<count;++i) {
      auto b=solids+6*i;
      if (p[0]<=b[0] || p[0]>=b[3] || p[1]<=b[1] || p[1]>=b[4] || p[2]<=b[2] || p[2]>=b[5])
        continue;
      double best=std::numeric_limits<double>::infinity();
      Point3 result=p;
      for (int j=0;j<pieces;++j) {
        auto q=clampPoint(p,slabs+6*j);
        double d=0;
        for (int k=0;k<3;++k) d+=(q[k]-p[k])*(q[k]-p[k]);
        if (d<best) { best=d; result=q; }
      }
      return result;
    }
    return p;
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
      sum+=a[k]*(left+right);
      gradient[q[0]][k]+=(left+right)/6;
      gradient[q[1]][k]+=left/6;
      gradient[q[2]][k]+=(left+right)/6;
      gradient[q[3]][k]+=right/6;
    }
  }
  return sum/6;
}
}

// Fit the signed volume after wall clipping. Restrict movement to a
// quarter sample, halving rejected steps from the last accepted surface.
API bool physika_liquid_fit(double *xyz,int n,const int *quads,int count,double target,
                            const double *domain,const double *solids,int boxes,
                            const double *slabs,int pieces,int limit,double epsilon,
                            double *volume) noexcept {
  try {
    if (n<=0 || count<0 || pieces<1 || boxes<0 || limit<0) return false;
    for (int64_t i=0;i<4ll*count;++i) if (quads[i]<0 || quads[i]>=n) return false;
    Region region{domain,solids,slabs,boxes,pieces};
    std::vector<Point3> p(n),gradient(n),accepted,normal;
    for (int i=0;i<n;++i) {
      auto a=xyz+3ll*i;
      p[i]=region.project({a[0],a[1],a[2]});
    }
    double previous=0,step=0,acceptedVolume=0;
    for (int it=0;;++it) {
      double v=measure(p,quads,count,gradient);
      *volume=std::abs(v);
      double error=std::copysign(target,v)-v;
      if (std::abs(error)<=.003*target) break;
      if (it && std::abs(error)>=previous) {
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
        normal.swap(gradient);
        gradient.resize(n);
      }
      for (int i=0;i<n;++i) {
        auto x=accepted[i];
        for (int k=0;k<3;++k) x[k]+=step*normal[i][k];
        p[i]=region.project(x);
      }
    }
    for (int i=0;i<n;++i) std::copy_n(p[i].begin(),3,xyz+3ll*i);
    return true;
  } catch (...) { return false; }
}

// Reduce the eight offsets in the same order as the marker lattice.
// A single reusable bin array keeps duplicate destinations in input
// order and rounds only when adding an offset to the float density.
API bool physika_liquid_density(float *density, int nx, int ny, int nz,
                                 const double *xyz, const double *amount, int n) noexcept {
  try {
    if (nx<2 || ny<2 || nz<2 || int64_t(nx)*ny>32000000 ||
        int64_t(nx)*ny*nz>32000000 || n<0) return false;
    std::vector<double> bins(nx*ny*nz);
    for (int k=0;k<8;++k) {
      int offset=((k>>2)*ny+((k>>1)&1))*nz+(k&1);
      int low=nx*ny*nz,high=-1;
      for (int i=0;i<n;++i) {
        const double *p=xyz+3ll*i;
        if (!(p[0]>=0 && p[0]<nx-1 && p[1]>=0 && p[1]<ny-1 && p[2]>=0 && p[2]<nz-1))
          return false;
        int x=int(p[0]),y=int(p[1]),z=int(p[2]);
        int j=(x*ny+y)*nz+z+offset;
        double a=p[0]-x,b=p[1]-y,c=p[2]-z;
        bins[j]+=amount[i]*(k&4?a:1-a)*(k&2?b:1-b)*(k&1?c:1-c);
        low=std::min(low,j);
        high=std::max(high,j);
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

API char *physika_liquid_contour(const float *density, int nx, int ny, int nz,
                                 float level, double *volume) noexcept {
  try {
    if (nx < 2 || ny < 2 || nz < 2 || int64_t(nx)*ny > 32000000 ||
        int64_t(nx)*ny*nz > 32000000 || !(level > 0))
      return nullptr;
    using Point = std::array<float, 3>;
    using Quad = std::array<int, 4>;
    std::vector<Point> vertices;
    std::vector<int> counts;
    std::vector<Quad> faces;
    // Only adjacent X slices can share a vertex.
    const int row = nz + 1, slice = (ny + 1)*row;
    const int stride[] = {slice, row, 1};
    const int delta[] = {ny*nz, nz, 1};
    const int extent[] = {nx, ny, nz};
    std::vector<int> cells(2*slice, -1);
    for (int x = -1; x < nx; ++x) {
      const int base = ((x+1)%2)*slice;
      std::fill_n(cells.begin()+base, slice, -1);
      for (int y = -1; y < ny; ++y) {
        // Classify a run of edges together so the compiler can vectorize
        // the interior scan. Visit crossings in the original XYZ order.
        int next=0;
        for (int z = -1; z < nz; ++z) {
          if (x>=0 && x+1<nx && y>=0 && y+1<ny && z>=next && z+8<nz) {
            next=z+8;
            const float *p=density+(x*ny+y)*nz+z;
            unsigned crossings=0;
            for (int k=0;k<8;++k) {
              bool a=p[k]>=level;
              crossings|=(a!=(p[k+ny*nz]>=level)) | (a!=(p[k+nz]>=level)) | (a!=(p[k+1]>=level));
            }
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
            if ((a >= level) == (b >= level))
              continue;
            Point p{float(x),float(y),float(z)};
            p[axis] += (level-a)/(b-a);
            int c = base + (y+1)*row + z+1;
            Quad q{c,c-stride[u],c-stride[u]-stride[v],c-stride[v]};
            for (int &i : q) {
              auto &id = cells[i < 0 ? i+2*slice : i];
              if (id < 0) {
                id = int(vertices.size());
                vertices.push_back({});
                counts.push_back(0);
              }
              i = id;
              ++counts[i];
              for (int k = 0; k < 3; ++k)
                vertices[i][k] += p[k];
            }
            // Orient toward increasing density; the host reverses for
            // outward liquid normals when it assembles all components.
            if (a >= level)
              std::swap(q[1],q[3]);
            faces.push_back(q);
          }
        }
      }
    }
    for (size_t i=0; i<vertices.size(); ++i)
      for (auto &p : vertices[i])
        p /= counts[i];
    // Accumulate the two signed tetrahedra for each quad before
    // releasing the mesh. Playback uses the same 0-2 diagonal.
    double sum = 0;
    for (const auto &q : faces) {
      auto a = vertices[q[0]], b = vertices[q[1]], c = vertices[q[2]];
      for (int k = 0; k < 3; ++k)
        b[k] -= vertices[q[3]][k];
      sum += a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2]) +
             a[2]*(b[0]*c[1]-b[1]*c[0]);
    }
    *volume = std::abs(sum)/6;
    const uint32_t sizes[] = {uint32_t(vertices.size()), uint32_t(faces.size())};
    size_t xyz = sizeof(Point)*vertices.size(), quads = sizeof(Quad)*faces.size();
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
API bool physika_liquid_drops(const double *xyz, const double *radii,
                             const uint8_t *micro, int n, const int *roots,
                             int count, int *order, int *ends) noexcept {
  try {
    if (n<=0 || count<=0 || count>n) return false;
    double width=std::max(1.,2.* *std::max_element(radii,radii+n));
    int dims[3]={3,3,3};
    for (int i=0;i<n;i++) for (int a=0;a<3;a++) {
      double x=xyz[3*i+a]/width;
      if (!(x>=0 && x<32000000)) return false;
      dims[a]=std::max(dims[a],int(x)+3);
    }
    if (int64_t(dims[0])*dims[1]*dims[2]>32000000) return false;
    auto cell=[&](int i) {
      auto p=xyz+3*i;
      return ((int(p[0]/width)+1)*dims[1]+int(p[1]/width)+1)*dims[2]+int(p[2]/width)+1;
    };
    std::vector<int> head(dims[0]*dims[1]*dims[2],-1), next(n);
    std::vector<uint8_t> seen(n);
    auto insert=[&](int i) {
      auto &h=head[cell(i)];
      next[i]=h;
      h=i;
    };
    for (int j=count-1;j>=0;j--) {
      int i=roots[j];
      if (i<0 || i>=n || !micro[i] || (j && roots[j-1]>=i)) return false;
      insert(i);
    }
    for (int i=n-1;i>=0;i--) if (!micro[i]) insert(i);
    int end=0;
    for (int j=0;j<count;j++) {
      int root=roots[j];
      if (seen[root]) continue;
      int start=end;
      bool bulk=false;
      order[end++]=root;
      seen[root]=1;
      for (int cursor=start;cursor<end;cursor++) {
        int i=order[cursor], center=cell(i);
        for (int x=-1;x<=1;x++) for (int y=-1;y<=1;y++) for (int z=-1;z<=1;z++) {
          int h=center+(x*dims[1]+y)*dims[2]+z;
          for (int k=head[h];k>=0;k=next[k]) {
            if (seen[k] || (bulk && !micro[k])) continue;
            double distance=0;
            for (int a=0;a<3;a++) {
              double d=xyz[3*k+a]-xyz[3*i+a];
              distance+=d*d;
            }
            double reach=radii[i]+radii[k];
            if (distance>reach*reach) continue;
            if (!micro[k]) bulk=true;
            else {
              seen[k]=1;
              order[end++]=k;
            }
          }
        }
      }
      ends[start]=bulk ? -end : end;
    }
    return end==count;
  } catch (...) {
    return false;
  }
}

// Partition occupied spatial bins before any dense raster is allocated.
// The hash table only locates neighbours. Input order determines labels.
API bool physika_liquid_components(const double *xyz,int n,double pitch,const double *radii,int *labels) noexcept {
  using Key=std::array<int64_t,3>;
  struct Hash {
    size_t operator()(const Key &k) const {
      return uint64_t(k[0])*73856093u ^ uint64_t(k[1])*19349663u ^ uint64_t(k[2])*83492791u;
    }
  };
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
