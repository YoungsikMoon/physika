// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/intent.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace physika::liquid {
using Marker = std::array<float,8>;

// Eight rounded corners lose at most four quanta. Bound the resulting
// absolute momentum error per unit marker mass to 1 mm/s.
inline constexpr float transferMass=4.f*0x1p-44f/.001f;

// Match crossesBox in the outlet sweep for the final centroid shift.
inline bool crossesDrain(const Marker &p,const Marker &q,core::Vec3 center,core::Vec3 size) {
  float enter=0, leave=1;
  for(int a=0;a<3;++a) {
    float d=q[a]-p[a], lo=center[a]-.5f*size[a], hi=center[a]+.5f*size[a];
    if(d==0) {
      if(p[a]<lo || p[a]>hi) return false;
    } else {
      float u=(lo-p[a])/d, v=(hi-p[a])/d;
      enter=std::max(enter,std::min(u,v));
      leave=std::min(leave,std::max(u,v));
    }
  }
  return enter<=leave;
}

inline bool refillCrossesDrain(const Marker &p,const Marker &full,const Marker &packet,
                               const Marker &rest,core::Vec3 center,core::Vec3 size) {
  // The two centroids round independently. At large offsets a chord
  // between the extreme points can miss the actual parcel trajectory.
  return crossesDrain(p,full,center,size) || crossesDrain(full,packet,center,size) ||
         (rest[3]>0 && crossesDrain(packet,rest,center,size));
}

// Consecutive parts of one inlet column, after flight and contact.
// Fill the downstream parcel first. A partial transfer translates
// both centroids equally (the distance spans half the combined layer).
// Keep their first moment and mix only the momentum actually delivered.
inline bool fillParcel(Marker &p,Marker &feed,float capacity,float h,float wallDistance) {
  if(p[3]<=0 || p[7]!=0 || p[3]>=capacity) return false;
  float along=0, distance2=0;
  for(int a=0;a<3;++a) {
    along+=p[4+a]*feed[4+a];
    float d=feed[a]-p[a];
    distance2+=d*d;
  }
  // Both displacements lie in the ball about the incoming centre
  // reaching the old centre. Retain the contact skin throughout.
  float skin=.22f*h;
  float pad=8*std::numeric_limits<float>::epsilon()*
            (h+std::max({std::abs(feed[0]),std::abs(feed[1]),std::abs(feed[2])}));
  float radius=std::min(2*skin,wallDistance-skin-pad);
  if(along<=0 || radius<=0 || distance2>=radius*radius) return false;
  float total=p[3]+feed[3];
  float rest=total-capacity;
  // Avoid issuing an unresolved remainder at a rounded pitch boundary.
  if(rest<std::max(transferMass,128*std::numeric_limits<float>::epsilon()*capacity)) rest=0;
  float take=feed[3]-rest;
  float shift=take/total;
  if(take<=0 || shift*shift*distance2>=skin*skin) return false;
  p[3]+=take;
  feed[3]=rest;
  for(int a=0;a<3;++a) {
    float dx=shift*(feed[a]-p[a]);
    p[a]+=dx;
    feed[a]+=dx;
    p[4+a]+=take/p[3]*(feed[4+a]-p[4+a]);
  }
  return true;
}

inline float uniform(uint64_t &key) {
  uint64_t x=(key+=0x9e3779b97f4a7c15ull);
  x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
  x=(x^(x>>27))*0x94d049bb133111ebull;
  return float((x^(x>>31))>>40)*(1.f/16777216.f);
}

// Within one trilinear stencil take the tensor product of jittered
// pairs. The opposite offsets cancel on each axis, including in the
// mixed moments xy, yz, zx and xyz of a trilinear deposit. Independent
// jitter on parallel rows would seed pressure in a uniform fill.
// Reflect even boxes and centre any unpaired stratum. Units are pitches.
inline core::Vec3 stratum(std::array<uint32_t,3> counts,uint32_t index,core::Vec3 edge,
                          core::Vec3 first,core::Vec3 pitch) {
  std::array<uint32_t,3> j;
  for(int a=2;a>=0;--a) {
    j[a]=index%counts[a];
    index/=counts[a];
  }
  // first and pitch are in cells. A pair straddling a kernel knot
  // samples two different polynomials. Keep those rows independent.
  // In an even box, share only if the reflected pair also fits.
  auto width=[&](int a,uint32_t last) {
    return last==1 || last+1==counts[a] ? edge[a]:.18f;
  };
  std::array<uint32_t,3> row,phase{};
  for(int b=0;b<3;++b) {
    auto n=counts[b];
    auto k=n%2 ? j[b] : std::min(j[b],n-1-j[b]);
    auto together=[&](uint32_t last) {
      // Count the full jitter envelope. An unperturbed centre
      // arbitrarily close to a knot can cross it when jittered.
      float radius=width(b,last);
      return std::floor(first[b]+(last-1-radius)*pitch[b])==
             std::floor(first[b]+(last+radius)*pitch[b]);
    };
    // When a cell centre lies between the first two samples, pair
    // the two interior samples in each linear span instead. Leave
    // the first sample alone, and the last one too on an even row.
    // With uniform pitch the offset from consecutive linear spans
    // varies linearly. Check both ends of the interior run, plus
    // the last pair on its own if it uses narrower edge jitter.
    auto aligned=[&](uint32_t last) {
      return together(last) && std::floor(first[b]+(last-1)*pitch[b])-
             std::floor(first[b]+pitch[b])==float(last/2-1);
    };
    uint32_t last=(n-1)&~1u;
    phase[b]=(n>=3 && !together(1) && together(2) && aligned(last) &&
              (n%2==0 || last<=2 || aligned(last-2))) ? 1:0;
    if(k && ((k-phase[b])&1) && together(k) && (n%2 || together(n-k))) --k;
    row[b]=k;
  }
  core::Vec3 delta{};
  for(int a=0;a<3;++a) {
    if(j[a]<phase[a]) continue;
    auto mate=phase[a]+((j[a]-phase[a])^1u);
    if(mate>=counts[a]) continue;
    uint64_t key=a;
    for(int b=0;b<3;++b) {
      key=key*counts[b]+(a==b ? (row[b]-phase[b])/2:row[b]);
    }
    float spread=width(a,std::max(j[a],mate));
    delta[a]=(j[a]<mate ? spread:-spread)*(2*uniform(key)-1);
  }
  return delta;
}

struct Section {
  core::Vec3 center;
  float radius;
};

// The longitudinal acceleration stretches a free jet. Scale transverse
// offsets by the inverse square root of the end-to-start speed ratio.
// For a finite aperture the strain time cannot be shorter than the
// time to cross its radius. Blend the two squared time scales so the
// imposed lateral velocity vanishes continuously at stagnation.
inline void flight(Marker &m,core::Vec3 start,Section section,core::Vec3 g,float t) {
  float speed=std::hypot(m[4],m[5],m[6]);
  core::Vec3 dir{};
  float along=0,axial=0;
  for(int a=0;a<3;++a) {
    dir[a]=m[4+a]/speed;
    along+=dir[a]*g[a];
    axial+=dir[a]*(start[a]-section.center[a]);
  }
  double a=std::max(0.f,along),v2=double(speed)*speed;
  double head=a*section.radius;
  float strain=float(a*speed*v2/(v2*v2+head*head));
  // Contraction can lift one side of an oblique jet. Its cost in
  // squared speed is at most |g.radial| * strain * t. Free-flight
  // speed squared is at least 2 * speed * (|g| + along) * t.
  // Bound the rate on both sides of the axis before moving the parcel.
  double lift=0;
  for(int d=0;d<3;++d)
    lift+=double(g[d])*(start[d]-section.center[d]-dir[d]*axial);
  if(lift!=0)
    strain=std::min(strain,float(2.*speed*(std::hypot(g[0],g[1],g[2])+a)/std::abs(lift)));
  float stretch=1+strain*t;
  float scale=1/std::sqrt(stretch);
  double head2=v2, kinetic=0;
  for(int d=0;d<3;++d) {
    float radial=start[d]-section.center[d]-dir[d]*axial;
    float ds=(m[4+d]+.5f*g[d]*t)*t+(scale-1)*radial;
    m[d]=start[d]+ds;
    head2+=2.*g[d]*ds;
    m[4+d]+=g[d]*t-.5f*scale*radial*strain/stretch;
    kinetic+=double(m[4+d])*m[4+d];
  }
  // Convergence redirects the jet. Resolve the tangent speed from
  // Bernoulli head so radial motion spends the same energy as axial flow.
  if(kinetic>0 && strain>0) {
    float factor=float(std::sqrt(std::max(0.,head2)/kinetic));
    for(int d=0;d<3;++d) m[4+d]*=factor;
  }
}
}
