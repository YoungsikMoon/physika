// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>

namespace physika::liquid {
// Same Rayleigh wavelengths as the transport pass. Area per unit mass
// of a cloud of equal drops is 3/(rho*r), regardless of multiplicity.
inline float sprayRadius(float weight,float h,float inverseCapillary) {
  float neck=std::sqrt(weight/(8*3.14159265f));
  float pitch=h*inverseCapillary;
  float minimum=std::ceil(.02984155f*weight*pitch*pitch*pitch);
  float drops=std::clamp(std::max(minimum,std::floor(.5f+1/(9.02f*neck))),1.f,512.f);
  return h*std::cbrt(.02984155f*weight/drops);
}

struct Pinch {
  float satellite, speed;
};

// The device has funded the interfaces of equal strands and a maximum
// relative launch speed. A taper can shed a thinner end independently.
// Sample a neck radius, not a count of rendered points. Pay for the net
// increase in interface out of launch work, leaving recoil in the budget.
inline Pinch pinch(float weight,float speed,float h,float density,float inverseCapillary,
                   float draw,float minimum) {
  float r=sprayRadius(weight,h,inverseCapillary);
  float work=.5f*speed*speed;
  float surface=3*.072f/(density*r);
  // The thinnest tail has the least water. A weak stretch can only
  // afford that end of the distribution. The area of a cell-long
  // thread varies as sqrt(volume), up to wavelength rounding.
  float scale=std::min(.70710678f,work/surface)*draw;
  float tail=weight*scale*scale;
  if(tail>=minimum) {
    float body=weight-tail;
    float ratio=(body/sprayRadius(body,h,inverseCapillary)+tail/sprayRadius(tail,h,inverseCapillary))*r/weight;
    float extra=surface*std::max(0.f,ratio-1);
    if(extra<work) return {tail,std::sqrt(2*(work-extra))};
  }
  return {0,speed};
}

// A cylindrical segment of length 9.02 a pinches into a sphere of
// radius r = (3 * 9.02 / 4)^(1/3) a. Its excess area per unit volume
// (2/a - 3/r) pays for taper and then the kinetic energy of separation.
// q is the volume fraction in the narrow end. The centre of mass
// continues on the original trajectory, including for unequal drops.
inline Pinch retract(float weight,float h,float density,float inverseCapillary,
                     float draw,float minimum) {
  float pitch=h*inverseCapillary;
  float load=.02984155f*weight*pitch*pitch*pitch;
  float q;
  if(load>1) {
    // The falling-size bound already requires several full drops.
    // Separate the two ends of that train with their own trajectories.
    // Move the split within half a wavelength of the middle neck,
    // respecting each side's capacity. Near an integer load the
    // excess alone could be infinitesimal, giving unbounded recoil.
    float count=std::ceil(load), left=std::floor(count*.5f);
    float low=std::max((left-.5f)/count,1-(count-left)/load);
    float high=std::min((left+.5f)/count,left/load);
    q=low+draw*(high-low);
  } else {
    // Single primary. Sample the measured satellite / main radius
    // ratio near ka = .697 (Kim and Moin, TF-125, Fig. 3.5).
    float ratio=.30f+.10f*draw;
    q=ratio*ratio*ratio;
    q/=1+q;
  }
  float tail=weight*q, head=weight-tail;
  if(tail<minimum || head<minimum) return {};
  float r=sprayRadius(weight,h,inverseCapillary);
  float area=2*std::cbrt(3*9.02f/4)/r;
  area-=3*((1-q)/sprayRadius(head,h,inverseCapillary)+q/sprayRadius(tail,h,inverseCapillary));
  if(area<=0) return {};
  return {tail,std::sqrt((2*.072f/density)*area/(q*(1-q)))};
}
}
