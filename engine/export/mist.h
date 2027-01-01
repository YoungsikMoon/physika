// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/asset.h"
#include "core/grid.h"
#include "vdb.h"
#include <cmath>
#include <unordered_map>

namespace physika::vdb {
// Each row is the centre, extinction cross section, velocity and
// two clipping corners of one airborne water parcel.
inline void mist(const std::filesystem::path &path,double h,const double *rows,size_t count,
                 std::array<double,3> translation,unsigned velocityBytes) {
  if(velocityBytes!=sizeof(uint16_t) && velocityBytes!=sizeof(float))
    throw std::runtime_error("Invalid mist velocity precision");
  if(!(h>0) || !std::isfinite(h)) throw std::runtime_error("Invalid mist pitch");
  struct Hash {
    size_t operator()(const Key &key) const { return core::fingerprint(key); }
  };
  std::unordered_map<Key,size_t,Hash> tiles;
  size_t row=0;
  std::vector<Key> keys;
  std::vector<Field> fields{{"density",1,{}},{"velocity",3,{}}};
  fields[1].componentBytes=velocityBytes;
  auto &density=fields[0].values;
  auto &velocity=fields[1].values;
  for(size_t i=0;i<count;++i) {
    const double *p=rows+13*i;
    double weights[3][3];
    Key origin;
    // Quadratic B-spline. Preserve the cross section and its first
    // moment as the centre crosses voxel and negative tile boundaries.
    for(int a=0;a<3;++a) {
      double x=p[a]/h;
      if(!(std::abs(x)<2147483645.)) throw std::runtime_error("Invalid mist position");
      origin[a]=int(std::floor(x+.5))-1;
      double t=x-(origin[a]+1);
      weights[a][0]=.5*(.5-t)*(.5-t);
      weights[a][1]=.75-t*t;
      weights[a][2]=.5*(.5+t)*(.5+t);
      // Clip the kernel, not the parcel centre. Renormalize onto
      // reachable voxels so a nearby wall does not absorb the mist.
      double sum=0;
      for(int j=0;j<3;++j) {
        double centre=(origin[a]+j)*h;
        if(centre<=p[7+a] || centre>=p[10+a]) weights[a][j]=0;
        sum+=weights[a][j];
      }
      if(sum>0) for(double &w:weights[a]) w/=sum;
    }
    for(int z=0;z<3;++z) for(int y=0;y<3;++y) for(int x=0;x<3;++x) {
      float sigma=float(p[3]*weights[0][x]*weights[1][y]*weights[2][z]/(h*h*h));
      if(sigma==0) continue;
      int u=origin[0]+x,v=origin[1]+y,w=origin[2]+z;
      Key key{core::tile_origin(u),core::tile_origin(v),core::tile_origin(w)};
      // The 27 neighbours usually share one tile. Retain insertion
      // order for the writer and the original accumulation order.
      if(keys.empty() || key!=keys[row]) {
        auto [tile,fresh]=tiles.try_emplace(key,keys.size());
        row=tile->second;
        if(fresh) {
          keys.push_back(key);
          density.resize(512*keys.size());
          velocity.resize(3*density.size());
        }
      }
      size_t j=512*row+core::cell(u,v,w);
      density[j]+=sigma;
      for(int a=0;a<3;++a) velocity[3*j+a]+=sigma*float(p[4+a]);
    }
  }
  for(size_t j=0;j<density.size();++j) if(density[j]>0)
    for(int a=0;a<3;++a) velocity[3*j+a]/=density[j];
  auto signature=core::hex(core::hash({rows,13*count*sizeof(double)}));
  signature.append(reinterpret_cast<const char*>(&h),sizeof(h));
  signature.append(reinterpret_cast<const char*>(translation.data()),3*sizeof(double));
  if(velocityBytes==sizeof(float)) signature.append("vec3f");
  write(path,h,keys,fields,1,core::hex(core::hash({signature.data(),signature.size()})),UINT64_MAX,translation);
}
}
