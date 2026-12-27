// SPDX-License-Identifier: MIT OR Apache-2.0
// Incremental 3D Delaunay on normalized sites. A cell's conflicting sites
// lie on or below its supporting plane in lifted space.
#include "third_party/intx.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using Point = std::array<double,3>;
using Tet = std::array<int,4>;
using Face = std::array<int,3>;

template<class T>
T determinant(const std::array<std::array<T,3>,4>& v, bool sphere, T denominator, T shear) {
  auto triple = [](auto &a, auto &b, auto &c) {
    return a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2])
         + a[2]*(b[0]*c[1]-b[1]*c[0]);
  };
  auto lift = [&](auto &p) {
    auto &[x,y,z] = p;
    T l = x*x+y*y+z*z;
    return shear ? denominator*l-shear*(x*y+y*z+z*x) : l;
  };
  auto &[a,b,c,d] = v;
  T abc = triple(a,b,c);
  if (!sphere) return abc;
  return (lift(d)*abc-lift(c)*triple(a,b,d)) +
         (lift(b)*triple(c,d,a)-lift(a)*triple(c,d,b));
}

struct Sites {
  std::vector<Point> p;
  double shear;
  std::vector<int> precision;

  // Normalized binary64 sites and the enclosing simplex have differences
  // <=64. Clear a common power-of-two denominator. The shear (0 or
  // 2.5e-5) needs at most 68 fractional bits. With 144 quintic terms
  // the signed result fits in 5*(scale+6)+68+9 bits.
  template<unsigned Bits, size_t N>
  int exact(const std::array<int,N>& ids, int q, int scale) const {
    using T = intx::uint<Bits>;
    auto integer = [&](double x) {
      if (!x) return T{};
      int e;
      double m = std::frexp(std::abs(x), &e);
      T a = uint64_t(std::ldexp(m,53));
      int shift = e-53+scale;
      a = shift < 0 ? a >> -shift : a << shift;
      return x < 0 ? -a : a;
    };
    std::array<std::array<T,3>,4> v{};
    for (size_t k=0;k<3;++k) {
      T b = integer(p[q][k]);
      for (size_t i=0;i<N;++i) v[i][k] = integer(p[ids[i]][k])-b;
    }
    T d = determinant(v,N==4,T{1}<<68,T{uint64_t(std::ldexp(shear,68))});
    return !d ? 0 : (d >> (Bits-1) ? -1 : 1);
  }

  template<size_t N>
  int sign(const std::array<int,N>& ids, int q) const {
    std::array<Point,4> v{};
    double m=0;
    for (size_t i=0;i<N;++i)
      for (size_t k=0;k<3;++k) {
        v[i][k]=p[ids[i]][k]-p[q][k];
        m=std::max(m,std::abs(v[i][k]));
      }
    double d=determinant(v,N==4,1.,shear);
    // At most 16 rounded operations along any path in the expansion.
    double bound=(N==4 ? 144*m*m*m*m*m : 6*m*m*m)*16*std::numeric_limits<double>::epsilon();
    if (std::abs(d)>bound+std::numeric_limits<double>::min()) return d<0 ? -1 : 1;
    // All corners of an axis-aligned box are exactly cospherical.
    // Test equality on the original sites, never on rounded differences.
    if (N==4 && !shear) {
      bool corners=true;
      for (int k=0;k<3 && corners;++k) {
        double other=p[q][k];
        for (int id:ids) {
          double x=p[id][k];
          if (x==p[q][k]) continue;
          if (other!=p[q][k] && other!=x) { corners=false; break; }
          other=x;
        }
      }
      if (corners) return 0;
    }
    int scale=precision[q];
    for (int id:ids) scale=std::max(scale,precision[id]);
    if (scale<=80) return exact<512>(ids,q,scale);
    return exact<5504>(ids,q,scale);
  }
};

struct Cell {
  Tet v, neighbor;
  int birth, visited=-1;
  bool removed=false;
  Face face(int k) const {
    constexpr int order[4][3]={{1,2,3},{0,3,2},{0,1,3},{0,2,1}};
    auto j=order[k];
    return {v[j[0]],v[j[1]],v[j[2]]};
  }
};

struct Rim {
  Face key, face;
  int outside, slot;
};
struct Edge {
  int a,b,cell,slot;
  bool operator<(const Edge &e) const { return a==e.a ? b<e.b : a<e.a; }
};

int triangulate(Sites &sites, int n, int *output, int capacity, const int *shell, int faces, int first) {
  std::vector<Cell> cells{{{n,n+1,n+2,n+3},{-1,-1,-1,-1},0}};
  std::vector<int> free, todo, deferred, cavity;
  std::vector<Rim> rim;
  std::vector<Edge> edges;
  auto radial = [&](Face f,int j) {
    for (int k=0;k<3;++k) {
      int a=f[(k+1)%3],b=f[(k+2)%3];
      edges.push_back({std::min(a,b),std::max(a,b),j,k+1});
    }
  };
  auto connect = [&] {
    std::sort(edges.begin(),edges.end());
    if (edges.empty() || edges.size()%2) return false;
    for (size_t j=0;j<edges.size();j+=2) {
      auto &a=edges[j], &b=edges[j+1];
      if (a<b || (j && !(edges[j-1]<a))) return false;
      cells[a.cell].neighbor[a.slot]=b.cell;
      cells[b.cell].neighbor[b.slot]=a.cell;
    }
    return true;
  };
  int seed=0, birth=0;
  if (shell) {
    // A prescribed surface replaces the enclosing simplex. The first
    // interior site sees every face. Pair the radial faces by shell edge.
    if (faces<4 || faces>=capacity || first<4 || first>=n) return -1;
    cells.clear();
    for (int j=0;j<faces;++j) {
      Face f{shell[3*j],shell[3*j+1],shell[3*j+2]};
      for (int v:f) if (v<0 || v>=first) return -1;
      if (sites.sign(f,first)<=0) return -1;
      cells.push_back({{first,f[0],f[1],f[2]},{-1,-1,-1,-1},++birth});
      radial(f,j);
    }
    if (!connect()) return -1;
    ++first;
  }
  for (int i=first;i<n;++i) {
    // Walk toward the new point until inside a circumsphere. Retain
    // alternative exits so a degenerate walk cannot loop.
    todo.assign(1,seed);
    cavity.clear();
    deferred.clear();
    while (!todo.empty() || !deferred.empty()) {
      if (todo.empty()) todo.swap(deferred);
      int j=todo.back();
      todo.pop_back();
      auto &c=cells[j];
      // With forced faces a conflicting sphere need not be connected
      // to the containing cell. Start there and allow the expansion
      // to revisit cells crossed during point location.
      bool locate=shell && cavity.empty();
      int mark=locate ? -2-i : i;
      if (c.visited==mark) continue;
      c.visited=mark;
      if (locate || sites.sign(c.v,i)>0) {
        bool outside=false;
        if (cavity.empty())
          for (int k=0;k<4;++k) {
            int next=c.neighbor[k];
            if (sites.sign(c.face(k),i)<0) {
              if (next>=0) todo.push_back(next);
              outside=true;
            } else if (locate && next>=0 && cells[next].visited!=mark) {
              // In a concave shell a visible exit may lead into a
              // dead end. Keep the other neighbours at lower priority.
              deferred.push_back(next);
            }
          }
        if (!locate || outside) continue;
        c.visited=i;
      }
      // Visible facets of the lifted hull form one connected patch.
      // Include the entire coplanar patch for exact sphere ties.
      if (cavity.empty()) { todo.clear(); deferred.clear(); }
      cavity.push_back(j);
      c.removed=true;
      for (int other:c.neighbor) if (other>=0) todo.push_back(other);
    }
    if (cavity.empty()) return -1;
    if (shell) {
      // Forced diagonals need not be Delaunay. Peel invisible rim
      // faces until the cavity is star-shaped about the new site.
      todo=cavity;
      while (!todo.empty()) {
        int j=todo.back();
        todo.pop_back();
        auto &c=cells[j];
        if (!c.removed) continue;
        for (int k=0;k<4;++k) {
          int other=c.neighbor[k];
          if (other>=0 && cells[other].removed) continue;
          if (sites.sign(c.face(k),i)>0) continue;
          c.removed=false;
          for (int adj:c.neighbor) if (adj>=0) todo.push_back(adj);
          break;
        }
      }
      cavity.erase(std::remove_if(cavity.begin(),cavity.end(),
                   [&](int j){return !cells[j].removed;}),cavity.end());
      if (cavity.empty()) return -1;
    }
    rim.clear();
    for (int j:cavity) {
      auto &c=cells[j];
      for (int k=0;k<4;++k) {
        int other=c.neighbor[k], slot=0;
        if (other>=0) {
          if (cells[other].removed) continue;
          auto &adj=cells[other].neighbor;
          while (slot<4 && adj[slot]!=j) ++slot;
          if (slot==4) return -1;
        }
        Face f=c.face(k), key=f;
        std::sort(key.begin(),key.end());
        rim.push_back({key,f,other,slot});
      }
      free.push_back(j);
    }
    // Match lexsort on ascending face indices (last key primary).
    std::sort(rim.begin(),rim.end(),[](auto &a,auto &b) {
      return std::lexicographical_compare(a.key.rbegin(),a.key.rend(),b.key.rbegin(),b.key.rend());
    });
    edges.clear();
    for (auto &[key,f,other,slot]:rim) {
      int sign=sites.sign(f,i);
      if (!sign) return -1; // a coplanar neighbor must also be in the cavity
      if (sign<0) std::swap(f[0],f[1]);
      if (free.empty()) {
        if (int(cells.size())>=capacity-1) return -2;
        seed=int(cells.size());
        cells.emplace_back();
      } else {
        seed=free.back();
        free.pop_back();
      }
      cells[seed]={{i,f[0],f[1],f[2]},{other,-1,-1,-1},++birth};
      if (other>=0) cells[other].neighbor[slot]=seed;
      radial(f,seed);
    }
    if (!connect()) return -1;
  }
  std::sort(cells.begin(),cells.end(),[](auto &a,auto &b){return a.birth<b.birth;});
  int count=0;
  for (auto &c:cells)
    if (!c.removed && *std::max_element(c.v.begin(),c.v.end())<n)
      std::copy(c.v.begin(),c.v.end(),output+4*count++);
  return count;
}
}

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
static int fill(const double *xyz,int n,double shear,int *out,int capacity,
                const int *shell,int faces,int first) try {
  if (!xyz || !out || n<4 || n>100000 || capacity<2 || capacity>1000000 ||
      (shear!=0 && shear!=2.5e-5)) return -1;
  Sites sites{{},shear,{}};
  sites.p.resize(n);
  sites.precision.resize(n+4);
  for (int i=0;i<n;++i)
    for (auto &x:sites.p[i]) {
      x=*xyz++;
      if (!(x>=0 && x<=1)) return -1;
      if (x) {
        int e;
        auto m=uint64_t(std::ldexp(std::frexp(x,&e),53));
        while (!(m&1)) { m>>=1; ++e; }
        sites.precision[i]=std::max(sites.precision[i],53-e);
      }
    }
  sites.p.insert(sites.p.end(),{{-32,-32,-32},{32,-32,32},{32,32,-32},{-32,32,32}});
  return triangulate(sites,n,out,capacity,shell,faces,first);
} catch (...) { return -1; }

API int physika_delaunay(const double *xyz,int n,double shear,int *out,int capacity) {
  return fill(xyz,n,shear,out,capacity,nullptr,0,0);
}

API int physika_delaunay_shell(const double *xyz,int n,double shear,int *out,int capacity,
                               const int *shell,int faces,int first) {
  return shell ? fill(xyz,n,shear,out,capacity,shell,faces,first) : -1;
}
