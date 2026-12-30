// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solvers/deformable/solve.h"

// A tetrahedron of volume one. Compress its altitude a hundredfold
// without changing the bind mesh or its pressure target.
int main() {
  using namespace physika::deformable;
  Model m{};
  auto &p=m.points;
  p.position={{0,0,0},{2,0,0},{0,3,0},{0,0,1}};
  p.owner.resize(4);
  p.nodes.resize(4);
  p.pin.resize(4);
  p.inverseMass.assign(4,1);
  p.spacing.assign(4,1);
  auto &s=m.surface;
  s.materials.resize(1);
  s.materials[0].density=1;
  s.triangles={0,2,1,0,1,3,0,3,2,1,2,3};
  s.offsets={0,3,6,9,12};
  s.incident={0,1,2,0,1,3,0,2,3,1,2,3};
  double demand=0;
  buildChambers(m,{{true,1,1}},{4,4,4,4},demand);
  float pose[]={0,0,0,2,0,0,0,3,0,0,0,1};
  auto steps=[&] { return chamberSteps(m,m.chambers[0],pose,1,1,24); };
  double rest=steps();
  pose[11]=.01f;
  // The base and apex each contribute at least 1 to the volume mobility.
  // Gauge = 99 Pa, |dP/dV| = 10000 Pa/m³, fractional kick at most 1%.
  double compressed=steps();
  if (!(rest>0 && rest<1 && compressed>=std::sqrt(99.*2/.01/.01)/24)) return 1;
  pose[11]=1;
  if (steps()!=rest) return 2;
}
